# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The vLLM-aligned operators on one GPU with vLLM, at the shapes of Qwen3-30B-A3B.

For every operator: its forward (vLLM's kernel, BF16) against the float64 reference of the math,
and its gradients (what training uses) against float64 autograd of the reference, for a random
upstream gradient. The tolerances are fixed here, not tuned per run; scaling a gradient by 1.05 or
1.25 must fail them, so a wrong scale cannot pass. Packed batches include a one-token sequence;
the MoE batch includes an expert that gets no token. Then the properties zero mismatch rests on,
bit for bit: every operator's rows do not depend on the rest of the batch, attention does not
depend on the packing, log-probs do not depend on the chunking, and the rotary table and the
log-prob kernel are vLLM's.

vLLM is an optional dependency, and it must be imported with ``VLLM_BATCH_INVARIANT=1``: the
module sets it before anything imports vLLM, and skips if vLLM is missing or was imported without
it.
"""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from megatron.lite.primitive.ops.vllm_aligned import kernels, moe, ops, references  # noqa: E402

pytestmark = [pytest.mark.mlite, pytest.mark.gpus(1), pytest.mark.optional]

# Forward outputs (BF16 kernels) and gradients (BF16 with float32 accumulation) against float64.
FORWARD_REL_TOL = 1e-2
GRAD_REL_TOL = 2e-2
GRAD_COS_TOL = 0.9998

H, NQ, NKV, HD, E, INTER, TOP_K, EPS = 2048, 32, 4, 128, 128, 768, 8, 1e-6
MAX_POSITION, ROPE_THETA = 40960, 1e6
VOCAB, KEPT_VOCAB, LOGPROB_ROWS = 151936, 151669, 1000
SEQ_LENS = [1, 37, 300, 662]
ROWS = slice(300, 337)
DEVICE = "cuda"


@pytest.fixture(autouse=True, scope="module")
def _batch_invariant_vllm():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    pytest.importorskip("vllm.model_executor.determinism.batch_invariant")
    try:
        kernels.require_batch_invariant_vllm()
    except RuntimeError as exc:
        pytest.skip(str(exc))


def _rel_cos(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    got, ref = got.double().flatten(), ref.double().flatten()
    rel = ((got - ref).norm() / ref.norm()).item()
    cos = F.cosine_similarity(got, ref, dim=0).item()
    return rel, cos


def _passes(got: torch.Tensor, ref: torch.Tensor) -> bool:
    rel, cos = _rel_cos(got, ref)
    return rel <= GRAD_REL_TOL and cos >= GRAD_COS_TOL


def check_forward(name: str, got: torch.Tensor, ref: torch.Tensor) -> None:
    rel, _ = _rel_cos(got, ref)
    print(f"[vllm-aligned-ops] {name} forward rel={rel:.3e}")
    assert rel <= FORWARD_REL_TOL, f"{name} forward: relative error {rel:.3e} > {FORWARD_REL_TOL}"


def check_grad(name: str, got: torch.Tensor, ref: torch.Tensor) -> None:
    rel, cos = _rel_cos(got, ref)
    print(f"[vllm-aligned-ops] {name} grad rel={rel:.3e} cos={cos:.7f}")
    assert rel <= GRAD_REL_TOL and cos >= GRAD_COS_TOL, f"{name}: rel {rel:.3e}, cos {cos:.7f}"
    for scale in (1.05, 1.25):
        assert not _passes(got * scale, ref), f"{name}: the tolerance accepts the gradient x{scale}"


def _float64_grads(reference, inputs, grad_outputs):
    leaves = [x.detach().double().requires_grad_() if x.is_floating_point() else x for x in inputs]
    outputs = reference(*leaves)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    pairs = [(o, g.double()) for o, g in zip(outputs, grad_outputs, strict=True) if g is not None]
    wrt = [x for x in leaves if x.requires_grad]
    grads = torch.autograd.grad(
        [o for o, _ in pairs], wrt, [g for _, g in pairs], allow_unused=True
    )
    return outputs, grads


def _packed():
    lens = torch.tensor(SEQ_LENS, device=DEVICE)
    cu = torch.zeros(len(SEQ_LENS) + 1, dtype=torch.int32, device=DEVICE)
    cu[1:] = torch.cumsum(lens, 0)
    positions = torch.cat([torch.arange(n, device=DEVICE) for n in SEQ_LENS])
    return cu, positions, int(lens.sum())


def _randn(*shape, scale=1.0, requires_grad=True):
    return (torch.randn(*shape, device=DEVICE) * scale).bfloat16().requires_grad_(requires_grad)


def _rope_table():
    return ops.rope_cos_sin_cache(
        torch.empty(0, device=DEVICE).device, HD, MAX_POSITION, ROPE_THETA
    )


def _routing(num_tokens: int, empty_expert: int | None = None):
    logits = torch.randn(num_tokens, E, device=DEVICE)
    if empty_expert is not None:
        logits[:, empty_expert] = float("-inf")
    topk_weights, topk_ids = torch.softmax(logits, -1).topk(TOP_K, dim=-1)
    return topk_weights / topk_weights.sum(-1, keepdim=True), topk_ids.to(torch.int32)


def test_linear():
    torch.manual_seed(0)
    T = sum(SEQ_LENS)
    x, w = _randn(T, H), _randn((NQ + 2 * NKV) * HD, H, scale=0.02)
    out = ops.linear(x, w)
    g = torch.randn_like(out)
    out.backward(g)
    (ref,), (dx, dw) = _float64_grads(lambda x, w: x @ w.t(), (x, w), (g,))
    check_forward("linear", out, ref)
    check_grad("linear.x", x.grad, dx)
    check_grad("linear.weight", w.grad, dw)


@pytest.mark.parametrize("heads", [None, NQ])
def test_rms_norm(heads):
    torch.manual_seed(1)
    T = sum(SEQ_LENS)
    shape, dim = ((T, H), H) if heads is None else ((T, heads, HD), HD)
    x = _randn(*shape)
    w = (1 + 0.1 * torch.randn(dim, device=DEVICE)).bfloat16().requires_grad_()
    out = ops.rms_norm(x, w, EPS)
    g = torch.randn_like(out)
    out.backward(g)
    (ref,), (dx, dw) = _float64_grads(lambda x, w: references.rms_norm(x, w, EPS), (x, w), (g,))
    name = "rms_norm" if heads is None else "qk_norm"
    check_forward(name, out, ref)
    check_grad(f"{name}.x", x.grad, dx)
    check_grad(f"{name}.weight", w.grad, dw)


def test_add_rms_norm():
    torch.manual_seed(2)
    T = sum(SEQ_LENS)
    x, residual = _randn(T, H), _randn(T, H)
    w = (1 + 0.1 * torch.randn(H, device=DEVICE)).bfloat16().requires_grad_()
    x_before, residual_before = x.detach().clone(), residual.detach().clone()
    out, total = ops.add_rms_norm(x, residual, w, EPS)
    assert torch.equal(x, x_before) and torch.equal(residual, residual_before), "inputs written"
    g, g_total = torch.randn_like(out), torch.randn_like(total)
    torch.autograd.backward((out, total), (g, g_total))

    def reference(x, residual, w):
        s = x + residual
        return references.rms_norm(s, w, EPS), s

    (ref, ref_total), (dx, dres, dw) = _float64_grads(reference, (x, residual, w), (g, g_total))
    check_forward("add_rms_norm.out", out, ref)
    check_forward("add_rms_norm.sum", total, ref_total)
    check_grad("add_rms_norm.x", x.grad, dx)
    check_grad("add_rms_norm.residual", residual.grad, dres)
    check_grad("add_rms_norm.weight", w.grad, dw)


def test_rope_table_is_vllms():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding import get_rope

    device = torch.empty(0, device=DEVICE).device
    with set_current_vllm_config(VllmConfig()), torch.device(device):
        rope = get_rope(
            HD,
            max_position=MAX_POSITION,
            rope_parameters={"rope_theta": ROPE_THETA},
            dtype=torch.bfloat16,
        )
    assert torch.equal(_rope_table(), rope.cos_sin_cache)


def test_rotary_embedding():
    torch.manual_seed(3)
    _, positions, T = _packed()
    cache = _rope_table()
    q, k = _randn(T, NQ * HD), _randn(T, NKV * HD)
    q_out, k_out = ops.rotary_embedding(q, k, positions, cache, HD)
    gq, gk = torch.randn_like(q_out), torch.randn_like(k_out)
    torch.autograd.backward((q_out, k_out), (gq, gk))

    def reference(q, k):
        return (
            references.rotary_embedding(q, positions, cache, HD),
            references.rotary_embedding(k, positions, cache, HD),
        )

    (ref_q, ref_k), (dq, dk) = _float64_grads(reference, (q, k), (gq, gk))
    check_forward("rotary_embedding.q", q_out, ref_q)
    check_forward("rotary_embedding.k", k_out, ref_k)
    check_grad("rotary_embedding.q", q.grad, dq)
    check_grad("rotary_embedding.k", k.grad, dk)


def test_attention():
    torch.manual_seed(4)
    cu, _, T = _packed()
    q, k, v = _randn(T, NQ, HD), _randn(T, NKV, HD), _randn(T, NKV, HD)
    out = ops.attention(q, k, v, cu, SEQ_LENS, HD**-0.5)
    g = torch.randn_like(out)
    out.backward(g)
    (ref,), (dq, dk, dv) = _float64_grads(
        lambda q, k, v: references.attention(q, k, v, cu, SEQ_LENS, HD**-0.5), (q, k, v), (g,)
    )
    check_forward("attention", out, ref)
    check_grad("attention.q", q.grad, dq)
    check_grad("attention.k", k.grad, dk)
    check_grad("attention.v", v.grad, dv)


def test_topk_softmax():
    torch.manual_seed(5)
    T = sum(SEQ_LENS)
    logits = _randn(T, E)
    weights, ids = ops.topk_softmax(logits, TOP_K)
    chosen = logits.detach().gather(1, ids.long())
    others = logits.detach().scatter(1, ids.long(), float("-inf"))
    assert (
        chosen.min(1).values >= others.max(1).values
    ).all(), "the chosen experts are not the top k"
    g = torch.randn_like(weights)
    weights.backward(g)
    (ref,), (dlogits,) = _float64_grads(lambda z: references.topk_softmax(z, ids), (logits,), (g,))
    check_forward("topk_softmax", weights, ref)
    check_grad("topk_softmax.logits", logits.grad, dlogits)


@pytest.mark.parametrize("backend", ["default", "primus_turbo", "torch", "loop"])
def test_fused_moe(backend, monkeypatch):
    if backend == "primus_turbo" and (not torch.version.hip or moe._primus_turbo() is None):
        pytest.skip("needs ROCm and Primus-Turbo with grouped_gemm_variable_k")
    if backend == "torch" and not hasattr(torch, "_grouped_mm"):
        pytest.skip("needs torch._grouped_mm")
    if backend != "default":
        monkeypatch.setattr(moe, "expert_matmul_backend", lambda x: backend)
    torch.manual_seed(6)
    T = sum(SEQ_LENS)
    x = _randn(T, H)
    topk_weights, topk_ids = _routing(T, empty_expert=0)
    topk_weights.requires_grad_()
    w13 = [_randn(2 * INTER, H, scale=0.02) for _ in range(E)]
    w2 = [_randn(H, INTER, scale=0.02) for _ in range(E)]
    out = ops.fused_moe(x, topk_weights, topk_ids, w13, w2)
    g = torch.randn_like(out)
    out.backward(g)

    def reference(x, topk_weights, *weights):
        return references.fused_moe(x, topk_weights, topk_ids, weights[:E], weights[E:])

    (ref,), grads = _float64_grads(reference, (x, topk_weights, *w13, *w2), (g,))
    print(f"[vllm-aligned-ops] fused_moe backward on {moe.expert_matmul_backend(x)}")
    check_forward("fused_moe", out, ref)
    check_grad("fused_moe.x", x.grad, grads[0])
    check_grad("fused_moe.topk_weights", topk_weights.grad, grads[1])
    for w, ref_grad in ((w13[0], grads[2]), (w2[0], grads[E + 2])):
        assert w.grad is None or not w.grad.any(), "the expert with no token got a gradient"
        assert ref_grad is None or not ref_grad.any()
    check_grad(
        "fused_moe.w13", torch.stack([w.grad for w in w13[1:]]), torch.stack(grads[3 : E + 2])
    )
    check_grad("fused_moe.w2", torch.stack([w.grad for w in w2[1:]]), torch.stack(grads[E + 3 :]))


def test_token_logprobs():
    torch.manual_seed(7)
    hidden, lm_head = _randn(LOGPROB_ROWS, H), _randn(VOCAB, H, scale=0.02)
    targets = torch.randint(0, KEPT_VOCAB, (LOGPROB_ROWS,), device=DEVICE)
    lp, entropy = ops.token_logprobs(
        hidden, lm_head, targets, KEPT_VOCAB, calculate_entropy=True, chunk_rows=256
    )
    g = torch.randn_like(lp)
    lp.backward(g)
    (ref,), (dh, dw) = _float64_grads(
        lambda h, w: references.token_logprobs(h, w, targets, KEPT_VOCAB), (hidden, lm_head), (g,)
    )
    logits = hidden.detach().double() @ lm_head.detach().double().t()
    kept = logits[:, :KEPT_VOCAB]
    ref_entropy = -(torch.softmax(kept, -1) * torch.log_softmax(kept, -1)).sum(-1)
    check_forward("token_logprobs", lp, ref)
    check_forward("token_logprobs.entropy", entropy, ref_entropy)
    check_grad("token_logprobs.hidden", hidden.grad, dh)
    check_grad("token_logprobs.lm_head", lm_head.grad, dw)


def test_token_logprob_kernel_is_fp32_log_softmax():
    """vLLM's sampler kernel against its documented equivalent: ``log_softmax(logits.float())``
    with vLLM's batch-invariant log-softmax, bit for bit."""
    from vllm.model_executor.determinism.batch_invariant import log_softmax

    torch.manual_seed(8)
    logits = (torch.randn(256, VOCAB, device=DEVICE) * 4).bfloat16()
    logits[:, KEPT_VOCAB:] = float("-inf")
    targets = torch.randint(0, KEPT_VOCAB, (256,), device=DEVICE)
    expected = log_softmax(logits.float(), dim=-1).gather(1, targets[:, None]).squeeze(1)
    assert torch.equal(kernels.token_logprobs(logits, targets), expected)


def _linear_rows(T):
    w = _randn((NQ + 2 * NKV) * HD, H, scale=0.02, requires_grad=False)
    return (lambda x: ops.linear(x, w)), (_randn(T, H, requires_grad=False),)


def _rms_norm_rows(T):
    w = (1 + 0.1 * torch.randn(HD, device=DEVICE)).bfloat16()
    return (lambda x: ops.rms_norm(x, w, EPS)), (_randn(T, NQ, HD, requires_grad=False),)


def _add_rms_norm_rows(T):
    w = (1 + 0.1 * torch.randn(H, device=DEVICE)).bfloat16()
    inputs = (_randn(T, H, requires_grad=False), _randn(T, H, requires_grad=False))
    return (lambda x, r: ops.add_rms_norm(x, r, w, EPS)), inputs


def _rotary_embedding_rows(T):
    cache = _rope_table()
    positions = torch.randint(0, MAX_POSITION, (T,), device=DEVICE)
    inputs = (_randn(T, NQ * HD, requires_grad=False), _randn(T, NKV * HD, requires_grad=False))
    return (lambda q, k, p: ops.rotary_embedding(q, k, p, cache, HD)), (*inputs, positions)


def _topk_softmax_rows(T):
    return (lambda z: ops.topk_softmax(z, TOP_K)), (_randn(T, E, requires_grad=False),)


def _fused_moe_rows(T):
    w13 = [_randn(2 * INTER, H, scale=0.02, requires_grad=False) for _ in range(E)]
    w2 = [_randn(H, INTER, scale=0.02, requires_grad=False) for _ in range(E)]
    inputs = (_randn(T, H, requires_grad=False), *_routing(T))
    return (lambda x, w, ids: ops.fused_moe(x, w, ids, w13, w2)), inputs


def _token_logprobs_rows(T):
    lm_head = _randn(VOCAB, H, scale=0.02, requires_grad=False)
    targets = torch.randint(0, KEPT_VOCAB, (T,), device=DEVICE)
    inputs = (_randn(T, H, requires_grad=False), targets)
    return (lambda h, t: ops.token_logprobs(h, lm_head, t, KEPT_VOCAB)[0]), inputs


@pytest.mark.parametrize(
    "case",
    [
        _linear_rows,
        _rms_norm_rows,
        _add_rms_norm_rows,
        _rotary_embedding_rows,
        _topk_softmax_rows,
        _fused_moe_rows,
        _token_logprobs_rows,
    ],
    ids=lambda case: case.__name__.strip("_").removesuffix("_rows"),
)
def test_forward_rows_do_not_depend_on_the_batch(case):
    torch.manual_seed(9)
    fn, inputs = case(LOGPROB_ROWS)
    with torch.no_grad():
        whole = fn(*inputs)
        part = fn(*(t[ROWS] for t in inputs))
    whole = whole if isinstance(whole, tuple) else (whole,)
    part = part if isinstance(part, tuple) else (part,)
    for w, p in zip(whole, part, strict=True):
        assert torch.equal(w[ROWS], p), "rows computed within a larger batch differ"


def test_attention_does_not_depend_on_the_packing():
    torch.manual_seed(10)
    cu, _, T = _packed()
    q, k, v = (_randn(T, n, HD, requires_grad=False) for n in (NQ, NKV, NKV))
    with torch.no_grad():
        packed = ops.attention(q, k, v, cu, SEQ_LENS, HD**-0.5)
        for start, n in zip(cu[:-1].tolist(), SEQ_LENS, strict=True):
            alone_cu = torch.tensor([0, n], dtype=torch.int32, device=DEVICE)
            rows = slice(start, start + n)
            alone = ops.attention(q[rows], k[rows], v[rows], alone_cu, [n], HD**-0.5)
            assert torch.equal(packed[rows], alone), f"the sequence of {n} tokens differs alone"


def test_token_logprobs_do_not_depend_on_the_chunking():
    torch.manual_seed(11)
    hidden, lm_head = _randn(LOGPROB_ROWS, H), _randn(VOCAB, H, scale=0.02)
    targets = torch.randint(0, KEPT_VOCAB, (LOGPROB_ROWS,), device=DEVICE)
    with torch.no_grad():
        whole, _ = ops.token_logprobs(hidden, lm_head, targets, KEPT_VOCAB)
        chunked, _ = ops.token_logprobs(hidden, lm_head, targets, KEPT_VOCAB, chunk_rows=128)
    assert torch.equal(whole, chunked)
