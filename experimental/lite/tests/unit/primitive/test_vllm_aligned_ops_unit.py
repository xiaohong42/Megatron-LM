# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The vLLM-aligned operators on CPU, without vLLM.

With vLLM's kernels replaced by the float references, every operator's gradient in float32 must
match float64 autograd of its reference closely: this checks the backward formulas, what is saved,
the in-place kernels running on copies and the per-expert gradients, independently of the kernels
(the GPU test covers those). Also: the MoE backward's backends against the per-expert loop, the
QKV row re-layout, the rotary table, the packing container, and the calls ``kernels`` makes into
vLLM, against fake vLLM modules.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch
import torch.nn.functional as F

from megatron.lite.primitive.modules.gqa_utils import grouped_qkv_rows_to_flat
from megatron.lite.primitive.ops.vllm_aligned import kernels, moe, ops, references

pytestmark = [pytest.mark.mlite]

TOL = 1e-5


def _topk_softmax_kernel(logits, top_k):
    weights, ids = torch.softmax(logits.float(), -1).topk(top_k, dim=-1)
    return weights / weights.sum(-1, keepdim=True), ids.to(torch.int32)


def _add_rms_norm_kernel_(x, residual, weight, eps):
    residual.add_(x)
    x.copy_(references.rms_norm(residual, weight, eps))


def _rotary_embedding_kernel_(positions, q, k, head_size, cache):
    q.copy_(references.rotary_embedding(q, positions, cache, head_size))
    k.copy_(references.rotary_embedding(k, positions, cache, head_size))


def _fused_experts_kernel(x, w13, w2, topk_weights, topk_ids):
    return references.fused_moe(x, topk_weights, topk_ids, w13, w2)


def _token_logprobs_kernel(logits, targets):
    return torch.log_softmax(logits.float(), -1).gather(1, targets.long()[:, None])[:, 0]


@pytest.fixture
def reference_kernels(monkeypatch):
    monkeypatch.setattr(kernels, "linear", lambda x, w: x @ w.t())
    monkeypatch.setattr(kernels, "rms_norm", references.rms_norm)
    monkeypatch.setattr(kernels, "add_rms_norm_", _add_rms_norm_kernel_)
    monkeypatch.setattr(kernels, "rotary_embedding_", _rotary_embedding_kernel_)
    monkeypatch.setattr(kernels, "paged_attention", references.attention)
    monkeypatch.setattr(kernels, "topk_softmax", _topk_softmax_kernel)
    monkeypatch.setattr(kernels, "fused_experts", _fused_experts_kernel)
    monkeypatch.setattr(kernels, "token_logprobs", _token_logprobs_kernel)


def _leaf(*shape, scale=1.0):
    return (torch.randn(*shape, dtype=torch.float32) * scale).requires_grad_()


def _check(op_out, op_inputs, reference, grads=None):
    """Values and the backward of the operator against float64 autograd of the reference, for a
    random upstream gradient (``grads``: None for an output that gets none)."""
    outs = op_out if isinstance(op_out, tuple) else (op_out,)
    if grads is None:
        grads = [torch.randn_like(o) if o is not None and o.requires_grad else None for o in outs]
    used = [(o, g) for o, g in zip(outs, grads, strict=True) if g is not None]
    torch.autograd.backward([o for o, _ in used], [g for _, g in used])
    leaves = [x.detach().double().requires_grad_() for x in op_inputs]
    ref_outs = reference(*leaves)
    ref_outs = ref_outs if isinstance(ref_outs, tuple) else (ref_outs,)
    pairs = [(r, g.double()) for r, g in zip(ref_outs, grads, strict=True) if g is not None]
    ref_grads = torch.autograd.grad(
        [r for r, _ in pairs], leaves, [g for _, g in pairs], allow_unused=True
    )
    for o, r in zip(outs, ref_outs, strict=True):
        if o is not None:
            torch.testing.assert_close(o.double(), r.detach(), atol=TOL, rtol=TOL)
    for x, rg in zip(op_inputs, ref_grads, strict=True):
        if rg is None:
            assert x.grad is None or not x.grad.any()
        else:
            torch.testing.assert_close(x.grad.double(), rg, atol=TOL, rtol=TOL)


@pytest.mark.usefixtures("reference_kernels")
def test_linear():
    x, w = _leaf(7, 16), _leaf(12, 16)
    _check(ops.linear(x, w), [x, w], lambda x, w: x @ w.t())


@pytest.mark.usefixtures("reference_kernels")
def test_rms_norm_over_heads():
    x, w = _leaf(5, 3, 8), _leaf(8)
    _check(ops.rms_norm(x, w, 1e-6), [x, w], lambda x, w: references.rms_norm(x, w, 1e-6))


@pytest.mark.usefixtures("reference_kernels")
def test_add_rms_norm_keeps_inputs():
    x, r, w = _leaf(6, 16), _leaf(6, 16), _leaf(16)
    before = (x.detach().clone(), r.detach().clone())
    out = ops.add_rms_norm(x, r, w, 1e-6)
    assert torch.equal(x, before[0]) and torch.equal(r, before[1])

    def reference(x, r, w):
        return references.rms_norm(x + r, w, 1e-6), x + r

    _check(out, [x, r, w], reference)


@pytest.mark.usefixtures("reference_kernels")
@pytest.mark.parametrize("used", ["normalized", "sum"])
def test_add_rms_norm_with_one_output_used(used):
    x, r, w = _leaf(6, 16), _leaf(6, 16), _leaf(16)
    out, total = ops.add_rms_norm(x, r, w, 1e-6)

    def reference(x, r, w):
        return references.rms_norm(x + r, w, 1e-6), x + r

    grads = [torch.randn(6, 16), None] if used == "normalized" else [None, torch.randn(6, 16)]
    _check((out, total), [x, r, w], reference, grads)


@pytest.mark.usefixtures("reference_kernels")
def test_rotary_embedding_backward_is_inverse_rotation():
    head = 8
    positions = torch.tensor([0, 1, 2, 0, 1])
    cache = torch.randn(16, head)
    q, k = _leaf(5, 4 * head), _leaf(5, 2 * head)
    out = ops.rotary_embedding(q, k, positions, cache, head)

    def reference(q, k):
        return (
            references.rotary_embedding(q, positions, cache, head),
            references.rotary_embedding(k, positions, cache, head),
        )

    _check(out, [q, k], reference)


@pytest.mark.usefixtures("reference_kernels")
def test_attention_packed_with_a_one_token_sequence():
    lens = [1, 4, 6]
    cu = torch.tensor([0, 1, 5, 11], dtype=torch.int32)
    q, k, v = _leaf(11, 4, 8), _leaf(11, 2, 8), _leaf(11, 2, 8)

    def reference(q, k, v):
        outs = []
        for start, end in zip(cu[:-1].tolist(), cu[1:].tolist()):
            qs, ks, vs = (t[start:end].transpose(0, 1) for t in (q, k, v))
            scores = qs @ ks.repeat_interleave(2, dim=0).transpose(1, 2) * 8**-0.5
            causal = torch.ones(end - start, end - start, dtype=torch.bool).tril()
            probs = scores.masked_fill(~causal, float("-inf")).softmax(-1)
            outs.append((probs @ vs.repeat_interleave(2, dim=0)).transpose(0, 1))
        return torch.cat(outs)

    _check(ops.attention(q, k, v, cu, lens, 8**-0.5), [q, k, v], reference)


@pytest.mark.usefixtures("reference_kernels")
def test_topk_softmax():
    logits = _leaf(9, 16)
    weights, ids = ops.topk_softmax(logits, 4)
    assert not ids.requires_grad and ids.dtype == torch.int32
    _check(
        (weights, None),
        [logits],
        lambda z: (references.topk_softmax(z, ids), None),
        grads=[torch.randn_like(weights), None],
    )


@pytest.mark.usefixtures("reference_kernels")
@pytest.mark.parametrize("backend", ["loop", "torch"])
def test_fused_moe_per_expert_grads(backend, monkeypatch):
    monkeypatch.setattr(moe, "expert_matmul_backend", lambda x: backend)
    torch.manual_seed(0)
    T, hidden, inter, E, K = 10, 16, 8, 5, 2
    x = _leaf(T, hidden)
    logits = torch.randn(T, E)
    logits[:, 3] = float("-inf")  # expert 3 gets no token
    w, ids = _topk_softmax_kernel(logits, K)
    w = w.requires_grad_()
    w13 = [_leaf(2 * inter, hidden) for _ in range(E)]
    w2 = [_leaf(hidden, inter) for _ in range(E)]
    out = ops.fused_moe(x, w, ids, w13, w2)

    def reference(x, w, *weights):
        return references.fused_moe(x, w, ids, weights[:E], weights[E:])

    _check(out, [x, w, *w13, *w2], reference)
    assert not w13[3].grad.any() and not w2[3].grad.any()


def test_fused_moe_reference_matches_dense():
    torch.manual_seed(1)
    T, hidden, inter, E, K = 8, 12, 5, 4, 2
    x = torch.randn(T, hidden, dtype=torch.float64)
    w, ids = _topk_softmax_kernel(torch.randn(T, E), K)
    w13 = [torch.randn(2 * inter, hidden, dtype=torch.float64) for _ in range(E)]
    w2 = [torch.randn(hidden, inter, dtype=torch.float64) for _ in range(E)]
    dense = torch.zeros(T, hidden, dtype=torch.float64)
    for t in range(T):
        for j in range(K):
            e = int(ids[t, j])
            gate, up = (w13[e] @ x[t]).chunk(2)
            dense[t] += w[t, j].double() * (w2[e] @ (F.silu(gate) * up))
    torch.testing.assert_close(references.fused_moe(x, w, ids, w13, w2), dense)
    torch.testing.assert_close(
        references.fused_moe(x, w, ids, torch.stack(w13), torch.stack(w2)), dense
    )


def test_fused_moe_rejects_mismatched_experts():
    x, w = torch.randn(2, 4), torch.rand(2, 1)
    with pytest.raises(ValueError, match="2 w13 weights but 1 w2 weights"):
        ops.fused_moe(x, w, torch.zeros(2, 1, dtype=torch.int32), [x, x], [x])


class _FakePrimusTurbo:
    """Primus-Turbo's public grouped GEMMs and SwiGLU with probabilities, per their documented
    contracts, in plain PyTorch."""

    @staticmethod
    def _groups(group_lens, group_offs):
        assert group_lens.dtype == torch.int64 and group_lens.dim() == 1
        assert group_offs.dtype == torch.int64
        assert torch.equal(group_offs, F.pad(torch.cumsum(group_lens, 0), (1, 0)))
        return group_lens.tolist()

    def grouped_gemm(self, a, b, group_lens, group_offs=None, trans_b=False):
        sizes = self._groups(group_lens, group_offs)
        assert b.shape[0] == len(sizes) and a.shape[0] == sum(sizes)
        return torch.cat(
            [ag @ (b[g].t() if trans_b else b[g]) for g, ag in enumerate(a.split(sizes))]
        )

    def grouped_gemm_variable_k(self, a, b, group_lens, group_offs=None, trans_c=False):
        sizes = self._groups(group_lens, group_offs)
        assert a.dtype == b.dtype and a.shape[0] == b.shape[0] == sum(sizes)
        out = torch.stack([ag.t() @ bg for ag, bg in zip(a.split(sizes), b.split(sizes))])
        return out.transpose(1, 2) if trans_c else out

    @staticmethod
    def _swiglu(x, probs):
        gate, up = x.float().chunk(2, dim=-1)
        return F.silu(gate) * up * probs[:, None]

    def swiglu_with_probs(self, x, probs, row_mask, clamp_limit=None):
        assert probs.dtype == torch.float32 and row_mask is None and clamp_limit is None
        return self._swiglu(x, probs).to(x.dtype)

    def swiglu_with_probs_backward(self, grad_out, x, probs, row_mask=None, clamp_limit=None):
        assert x.is_contiguous() and grad_out.stride(-1) == 1 and grad_out.dtype == x.dtype
        assert probs.dtype == torch.float32 and row_mask is None and clamp_limit is None
        with torch.enable_grad():
            xf = x.detach().float().requires_grad_()
            pf = probs.detach().requires_grad_()
            dx, dprobs = torch.autograd.grad(self._swiglu(xf, pf), (xf, pf), grad_out.float())
        return dx.to(x.dtype), dprobs


@pytest.mark.parametrize("backend", ["torch", "primus_turbo"])
def test_fused_moe_backward_backends_match_loop(backend, monkeypatch):
    monkeypatch.setattr(moe, "_primus_turbo", _FakePrimusTurbo)
    torch.manual_seed(3)
    T, hidden, inter, E, K = 12, 16, 8, 6, 2
    logits = torch.randn(T, E)
    logits[:, 2] = float("-inf")  # expert 2 gets no token
    w, ids = _topk_softmax_kernel(logits, K)
    x = torch.randn(T, hidden).bfloat16()
    w13 = (torch.randn(E, 2 * inter, hidden) * 0.3).bfloat16()
    w2 = (torch.randn(E, hidden, inter) * 0.3).bfloat16()
    grad = torch.randn(T, hidden).bfloat16()

    def run(name):
        monkeypatch.setattr(moe, "expert_matmul_backend", lambda t: name)
        return moe.fused_moe_backward(grad, x, w, ids, w13, w2)

    grads_loop, grads_other = run("loop"), run(backend)
    for a, b in zip(grads_other, grads_loop, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        torch.testing.assert_close(a, b)
    assert not grads_other[2][2].any() and not grads_other[3][2].any()
    assert moe.fused_moe_backward(grad, x, w, ids, w13, w2, need_weight_grads=False)[2:] == (
        None,
        None,
    )


@pytest.fixture
def clean_backend_choice():
    moe._accelerator_backend.cache_clear()
    yield
    moe._accelerator_backend.cache_clear()


@pytest.mark.usefixtures("clean_backend_choice")
@pytest.mark.parametrize(
    ("hip", "primus_turbo", "grouped_mm", "expected", "warning"),
    [
        ("7.0", True, True, "primus_turbo", None),
        ("7.0", False, True, "torch", "Primus-Turbo"),
        (None, True, True, "torch", None),
        (None, False, False, "loop", "torch._grouped_mm"),
    ],
)
def test_expert_matmul_backend(
    monkeypatch, recwarn, hip, primus_turbo, grouped_mm, expected, warning
):
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(moe, "_primus_turbo", lambda: _FakePrimusTurbo() if primus_turbo else None)
    if not grouped_mm:
        monkeypatch.delattr(torch, "_grouped_mm")
    accelerator = torch.empty(2, 2, dtype=torch.bfloat16, device="meta")
    assert moe.expert_matmul_backend(torch.empty(2, 2, dtype=torch.bfloat16)) == "loop"
    assert moe.expert_matmul_backend(accelerator.float()) == "loop"
    assert moe.expert_matmul_backend(accelerator) == expected
    assert moe.expert_matmul_backend(accelerator) == expected
    messages = [str(w.message) for w in recwarn.list if "MoE backward" in str(w.message)]
    if warning is None:
        assert messages == []
    else:
        assert len(messages) == 1 and warning in messages[0]


def test_expert_groups_rejects_an_unknown_backend():
    with pytest.raises(ValueError, match="unknown expert backend 'cuda'"):
        moe.ExpertGroups(torch.tensor([1, 2]), "cuda")


def test_primus_turbo_needs_every_public_op(monkeypatch):
    def install(**ops_attrs):
        _install_modules(monkeypatch, {"primus_turbo.pytorch.ops": ops_attrs})
        moe._primus_turbo.cache_clear()

    public = {
        name: object()
        for name in (
            "grouped_gemm",
            "grouped_gemm_variable_k",
            "swiglu_with_probs",
            "swiglu_with_probs_backward",
        )
    }
    try:
        install(**{k: v for k, v in public.items() if k != "grouped_gemm_variable_k"})
        assert moe._primus_turbo() is None
        install(**public)
        found = moe._primus_turbo()
        assert {k: getattr(found, k) for k in public} == public
    finally:
        moe._primus_turbo.cache_clear()


@pytest.mark.usefixtures("reference_kernels")
def test_token_logprobs_chunked():
    torch.manual_seed(2)
    h, lm_head = _leaf(13, 8), _leaf(20, 8)
    targets = torch.randint(0, 17, (13,))
    lp, entropy = ops.token_logprobs(h, lm_head, targets, 17, calculate_entropy=True, chunk_rows=4)
    assert lp.dtype == entropy.dtype == torch.float32 and not entropy.requires_grad
    logits = h.detach().double() @ lm_head.detach().double().t()
    kept = logits[:, :17]
    expected_entropy = -(kept.softmax(-1) * kept.log_softmax(-1)).sum(-1)
    torch.testing.assert_close(entropy.double(), expected_entropy, atol=TOL, rtol=TOL)
    _check(lp, [h, lm_head], lambda h, w: references.token_logprobs(h, w, targets, 17))

    with torch.no_grad():
        whole, none = ops.token_logprobs(h, lm_head, targets, 17, chunk_rows=13)
        full_vocab, _ = ops.token_logprobs(h, lm_head, targets)
    assert none is None
    torch.testing.assert_close(whole, lp.detach(), atol=TOL, rtol=TOL)
    torch.testing.assert_close(
        full_vocab.double(),
        references.token_logprobs(h.detach().double(), lm_head.detach().double(), targets),
        atol=TOL,
        rtol=TOL,
    )


@pytest.mark.parametrize(("vocab_size", "chunk_rows"), [(0, 4), (21, 4), (17, 0)])
def test_token_logprobs_rejects_bad_arguments(vocab_size, chunk_rows):
    with pytest.raises(ValueError, match="token_logprobs"):
        ops.token_logprobs(
            torch.randn(3, 8),
            torch.randn(20, 8),
            torch.zeros(3, dtype=torch.long),
            vocab_size,
            chunk_rows=chunk_rows,
        )


def test_grouped_qkv_rows_to_flat_order_and_grad():
    nq, nkv, hd, hidden = 8, 2, 3, 4
    per_group = nq // nkv
    # row label: group * 100 + slot * 10 + dim; slots 0..per_group-1 are query heads, then key, value
    labels = torch.tensor(
        [g * 100 + s * 10 + d for g in range(nkv) for s in range(per_group + 2) for d in range(hd)],
        dtype=torch.float32,
    )
    weight = labels[:, None].repeat(1, hidden).requires_grad_()
    out = grouped_qkv_rows_to_flat(weight, num_heads=nq, num_kv_heads=nkv, head_dim=hd)[:, 0]
    expected_q = [
        g * 100 + s * 10 + d for g in range(nkv) for s in range(per_group) for d in range(hd)
    ]
    expected_k = [g * 100 + per_group * 10 + d for g in range(nkv) for d in range(hd)]
    expected_v = [g * 100 + (per_group + 1) * 10 + d for g in range(nkv) for d in range(hd)]
    assert out.tolist() == expected_q + expected_k + expected_v
    row_grad = torch.arange(out.shape[0], dtype=torch.float32)
    out.backward(row_grad)
    # each grouped row receives the gradient of the flat row it moved to
    moved_to = {label: i for i, label in enumerate(out.tolist())}
    assert weight.grad[:, 0].tolist() == [float(moved_to[int(label)]) for label in labels.tolist()]


def test_grouped_qkv_rows_to_flat_rejects_a_wrong_row_count():
    with pytest.raises(ValueError, match="has 36 rows, got 35"):
        grouped_qkv_rows_to_flat(torch.zeros(35, 4), num_heads=8, num_kv_heads=2, head_dim=3)


def test_rope_cos_sin_cache():
    device = torch.device("cpu")
    ops.rope_cos_sin_cache.cache_clear()
    with torch.inference_mode():
        table = ops.rope_cos_sin_cache(device, 16, 64, 1e6)
    assert not table.is_inference() and table.dtype == torch.bfloat16 and table.shape == (64, 16)
    assert ops.rope_cos_sin_cache(device, 16, 64, 1e6) is table
    inv_freq = 1.0 / (1e6 ** (torch.arange(0, 16, 2, dtype=torch.float64) / 16))
    freqs = torch.arange(64, dtype=torch.float64)[:, None] * inv_freq
    expected = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    torch.testing.assert_close(table.double(), expected, atol=4e-3, rtol=0)


def test_packed_sequences_from_cu_seqlens():
    table = torch.zeros(8, 4, dtype=torch.bfloat16)
    positions = torch.tensor([0, 1, 2, 0, 0, 1, 2, 3])
    cu = torch.tensor([0, 3, 4, 8], dtype=torch.int32)
    packed = ops.PackedSequences.from_cu_seqlens(positions, cu, table)
    assert packed.seq_lens == (3, 1, 4) and packed.max_seqlen == 4
    assert packed.positions is positions and packed.cu_seqlens is cu
    assert packed.cos_sin_cache is table
    with pytest.raises(AttributeError):
        packed.seq_lens = (8,)


@pytest.mark.parametrize(
    ("positions", "cu", "match"),
    [
        (torch.tensor([0, 1, 8]), torch.tensor([0, 3], dtype=torch.int32), "rotary table"),
        (torch.tensor([0, -1, 2]), torch.tensor([0, 3], dtype=torch.int32), "rotary table"),
        (torch.tensor([0, 1, 2]), torch.tensor([0, 2], dtype=torch.int32), "rise from 0"),
        (torch.tensor([0, 1, 2]), torch.tensor([1, 3], dtype=torch.int32), "rise from 0"),
        (torch.tensor([0, 1, 2]), torch.tensor([0, 2, 1, 3], dtype=torch.int32), "rise from 0"),
        (torch.tensor([0, 1, 2]), torch.tensor([0, 3]), "int32"),
        (
            torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.tensor([0, 3], dtype=torch.int32),
            "int64",
        ),
        (torch.tensor([], dtype=torch.long), torch.tensor([0, 0], dtype=torch.int32), "non-empty"),
    ],
)
def test_packed_sequences_rejects_bad_packing(positions, cu, match):
    with pytest.raises(ValueError, match=match):
        ops.PackedSequences.from_cu_seqlens(positions, cu, torch.zeros(8, 4))


def _install_modules(monkeypatch, modules):
    """Install fake modules, with their parent packages, in ``sys.modules`` for one test."""
    created = {}
    for name, attrs in modules.items():
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            prefix = ".".join(parts[:depth])
            if prefix not in created:
                created[prefix] = types.ModuleType(prefix)
                created[prefix].__path__ = []
                monkeypatch.setitem(sys.modules, prefix, created[prefix])
                if depth > 1:
                    setattr(
                        created[".".join(parts[: depth - 1])], parts[depth - 1], created[prefix]
                    )
        for attr, value in attrs.items():
            setattr(created[name], attr, value)


def test_paged_attention_cache_holds_the_sequences(monkeypatch):
    torch.manual_seed(5)
    lens = [1, 64, 65, 130]
    num_tokens, nq, nkv, hd = sum(lens), 4, 2, 8
    cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32)
    q, k, v = (
        torch.randn(num_tokens, nq, hd),
        torch.randn(num_tokens, nkv, hd),
        torch.randn(num_tokens, nkv, hd),
    )
    calls = []

    def unified_attention(**kwargs):
        calls.append(kwargs)
        k_cache, v_cache, table = kwargs["k"], kwargs["v"], kwargs["block_table"]
        bs = k_cache.shape[1]
        for i, n in enumerate(kwargs["seqused_k"].tolist()):
            start = int(kwargs["cu_seqlens_q"][i])
            rows, slots = slice(start, start + n), torch.arange(n)
            blocks = table[i, slots // bs].long()
            keys, values = k_cache[blocks, slots % bs], v_cache[blocks, slots % bs]
            assert torch.equal(keys, k[rows]) and torch.equal(values, v[rows])
            one = torch.tensor([0, n], dtype=torch.int32)
            kwargs["out"][rows] = references.attention(
                kwargs["q"][rows], keys, values, one, [n], kwargs["softmax_scale"]
            )

    module = "vllm.v1.attention.ops.triton_unified_attention"
    _install_modules(monkeypatch, {module: {"unified_attention": unified_attention}})
    out = kernels.paged_attention(q, k, v, cu, lens, 0.25)
    torch.testing.assert_close(out, references.attention(q, k, v, cu, lens, 0.25))
    (call,) = calls
    assert call["k"].shape == (1 + 1 + 2 + 3, kernels.KV_BLOCK_SIZE, nkv, hd)
    assert call["block_table"].dtype == torch.int32 and call["block_table"].shape == (4, 3)
    assert call["seqused_k"].dtype == torch.int32 and call["seqused_k"].tolist() == lens
    assert call["cu_seqlens_q"] is cu
    assert call["max_seqlen_q"] == call["max_seqlen_k"] == 130
    assert call["causal"] is True and call["window_size"] == (-1, -1) and call["softcap"] == 0
    assert call["q_descale"] is None
    for descale in (call["k_descale"], call["v_descale"]):
        assert descale.shape == (4, nkv) and descale.dtype == torch.float32
        assert bool((descale == 1).all())


def test_kernels_call_vllms_entry_points(monkeypatch):
    calls = {}

    def linear_batch_invariant(x, weight):
        calls["linear"] = (x, weight)
        return x @ weight.t()

    def rms_norm_batch_invariant(x, weight, eps, residual=None):
        calls.setdefault("rms_norm", []).append((eps, residual is None))
        if residual is None:
            return references.rms_norm(x, weight, eps)
        residual.add_(x)
        x.copy_(references.rms_norm(residual, weight, eps))
        return x, residual

    def rotary_embedding(positions, q, k, head_size, cos_sin_cache, is_neox):
        calls["rotary_embedding"] = (head_size, is_neox)
        q.copy_(references.rotary_embedding(q, positions, cos_sin_cache, head_size))
        k.copy_(references.rotary_embedding(k, positions, cos_sin_cache, head_size))

    def fused_topk(hidden_states, gating_output, topk, renormalize):
        calls["fused_topk"] = (hidden_states is gating_output, topk, renormalize)
        weights, ids = _topk_softmax_kernel(gating_output, topk)
        return weights, ids, torch.zeros_like(ids)

    def fused_experts(x, w13, w2, topk_weights, topk_ids):
        calls["fused_experts"] = (w13.shape, w2.shape)
        return references.fused_moe(x, topk_weights, topk_ids, w13, w2)

    def compute_token_logprobs(logits, token_ids):
        calls["compute_token_logprobs"] = tuple(token_ids.shape)
        return torch.log_softmax(logits.float(), -1).gather(1, token_ids.long())

    _install_modules(
        monkeypatch,
        {
            "vllm._custom_ops": {"rotary_embedding": rotary_embedding},
            "vllm.model_executor.determinism.batch_invariant": {
                "linear_batch_invariant": linear_batch_invariant,
                "rms_norm_batch_invariant": rms_norm_batch_invariant,
            },
            "vllm.model_executor.layers.fused_moe": {
                "fused_topk": fused_topk,
                "fused_experts": fused_experts,
            },
            "vllm.v1.worker.gpu.sample.logprob": {"compute_token_logprobs": compute_token_logprobs},
        },
    )
    x, w = torch.randn(3, 8), torch.randn(5, 8)
    torch.testing.assert_close(kernels.linear(x, w), x @ w.t())
    assert calls["linear"][0] is x and calls["linear"][1] is w

    norm_w = torch.randn(8)
    torch.testing.assert_close(
        kernels.rms_norm(x, norm_w, 1e-5), references.rms_norm(x, norm_w, 1e-5)
    )
    out, residual = x.clone(), torch.randn(3, 8)
    total = residual + x
    assert kernels.add_rms_norm_(out, residual, norm_w, 1e-5) is None
    torch.testing.assert_close(residual, total)
    torch.testing.assert_close(out, references.rms_norm(total, norm_w, 1e-5))
    assert calls["rms_norm"] == [(1e-5, True), (1e-5, False)]

    positions, table = torch.tensor([0, 2, 1]), torch.randn(4, 8)
    q, k = torch.randn(3, 16), torch.randn(3, 8)
    q_in, k_in = q.clone(), k.clone()
    kernels.rotary_embedding_(positions, q, k, 8, table)
    assert calls["rotary_embedding"] == (8, True)
    torch.testing.assert_close(q, references.rotary_embedding(q_in, positions, table, 8))
    torch.testing.assert_close(k, references.rotary_embedding(k_in, positions, table, 8))

    logits = torch.randn(4, 6)
    weights, ids = kernels.topk_softmax(logits, 2)
    assert calls["fused_topk"] == (True, 2, True) and ids.shape == weights.shape == (4, 2)

    w13, w2 = torch.randn(6, 4, 8), torch.randn(6, 8, 2)
    assert kernels.fused_experts(torch.randn(4, 8), w13, w2, weights, ids).shape == (4, 8)
    assert calls["fused_experts"] == (w13.shape, w2.shape)

    targets = torch.tensor([1, 0, 5, 2])
    expected = torch.log_softmax(logits, -1)[torch.arange(4), targets]
    torch.testing.assert_close(kernels.token_logprobs(logits, targets), expected)
    assert calls["compute_token_logprobs"] == (4, 1)


@pytest.mark.parametrize(
    ("variable", "imported_with_it"), [(True, True), (True, False), (False, True), (False, False)]
)
def test_require_batch_invariant_vllm(monkeypatch, variable, imported_with_it):
    _install_modules(
        monkeypatch,
        {
            "vllm.envs": {"VLLM_BATCH_INVARIANT": variable},
            "vllm.v1.attention.ops.triton_unified_attention": {
                "is_batch_invariant": imported_with_it
            },
        },
    )
    if variable and imported_with_it:
        kernels.require_batch_invariant_vllm()
    else:
        with pytest.raises(RuntimeError, match="VLLM_BATCH_INVARIANT=1"):
            kernels.require_batch_invariant_vllm()
