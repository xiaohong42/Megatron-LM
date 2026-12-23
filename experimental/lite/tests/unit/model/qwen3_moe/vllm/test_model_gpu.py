# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The vLLM-aligned Qwen3MoE model on one GPU with vLLM, at the layer shapes of Qwen3-30B-A3B.

Bit for bit, what zero mismatch rests on beyond the operators: a sequence's log-probs do not depend
on the sequences packed with it, and the forward computes the same log-probs with and without
gradients (the old log-probs are computed without, the actor update with). Then a one-layer
model's log-probs and parameter gradients against float64 autograd of vLLM's math on the same
weights, with the routing the model chose, under the operator tests' fixed tolerances; and the
parameter layout against the lite model built with Transformer Engine.

vLLM is an optional dependency, and it must be imported with ``VLLM_BATCH_INVARIANT=1``: the
module sets it before anything imports vLLM, and the tests that run vLLM's kernels skip if vLLM is
missing or was imported without it.
"""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from megatron.lite.model.qwen3_moe.config import Qwen3MoEConfig  # noqa: E402
from megatron.lite.model.qwen3_moe.lite.checkpoint import Qwen3MoEWeightSpec  # noqa: E402
from megatron.lite.model.qwen3_moe.vllm.model import Qwen3MoEModel  # noqa: E402
from megatron.lite.primitive.ops.vllm_aligned import kernels, ops  # noqa: E402
from megatron.lite.primitive.parallel import ParallelState  # noqa: E402
from megatron.lite.primitive.utils.packed_seq import PackedSeqParams  # noqa: E402

pytestmark = [pytest.mark.mlite, pytest.mark.gpus(1), pytest.mark.optional]

# Forward outputs (BF16 kernels) and gradients (BF16 with float32 accumulation) against float64.
FORWARD_REL_TOL = 1e-2
GRAD_REL_TOL = 2e-2
GRAD_COS_TOL = 0.9998

H, NQ, NKV, HD, E, INTER, TOP_K, EPS = 2048, 32, 4, 128, 128, 768, 8, 1e-6
MAX_POSITION, ROPE_THETA = 40960, 1e6
VOCAB, KEPT_VOCAB = 151936, 151669
SEQ_LENS = [1, 37, 300, 662]
DEVICE = "cuda"


@pytest.fixture(autouse=True, scope="module")
def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")


@pytest.fixture
def batch_invariant_vllm():
    pytest.importorskip("vllm.model_executor.determinism.batch_invariant")
    try:
        kernels.require_batch_invariant_vllm()
    except RuntimeError as exc:
        pytest.skip(str(exc))


def _config(num_layers: int) -> Qwen3MoEConfig:
    return Qwen3MoEConfig(
        num_hidden_layers=num_layers,
        hidden_size=H,
        num_attention_heads=NQ,
        num_key_value_heads=NKV,
        head_dim=HD,
        vocab_size=VOCAB,
        num_experts=E,
        num_experts_per_tok=TOP_K,
        moe_intermediate_size=INTER,
        max_position_embeddings=MAX_POSITION,
        rope_theta=ROPE_THETA,
        rms_norm_eps=EPS,
        layer_types=["full_attention"] * num_layers,
    )


def _model(num_layers: int, seed: int) -> Qwen3MoEModel:
    torch.manual_seed(seed)
    with torch.device(DEVICE):
        model = Qwen3MoEModel(_config(num_layers), ParallelState(), rollout_vocab_size=KEPT_VOCAB)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.add_(0.1 * torch.randn_like(param))
    return model


def _tokens(seq_lens, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    return torch.randint(0, KEPT_VOCAB, (sum(seq_lens),), device=DEVICE, generator=gen)


def _log_probs(model, sequences, **kwargs) -> torch.Tensor:
    """Log-probs ([T], float32) of the sequences packed into one micro-batch, each predicting its
    own next tokens."""
    seq_lens = [len(s) for s in sequences]
    tokens = torch.cat(sequences)
    targets = torch.cat([torch.cat([s[1:], s.new_zeros(1)]) for s in sequences])
    cu = torch.zeros(len(seq_lens) + 1, dtype=torch.int32, device=DEVICE)
    cu[1:] = torch.tensor(seq_lens, device=DEVICE).cumsum(0)
    positions = torch.cat([torch.arange(n, device=DEVICE) for n in seq_lens])
    out = model(
        input_ids=tokens[None],
        position_ids=positions[None],
        packed_seq_params=PackedSeqParams.from_cu_seqlens(cu, max_seqlen=max(seq_lens)),
        labels=targets[None],
        **kwargs,
    )
    return out["log_probs"][0]


@pytest.mark.usefixtures("batch_invariant_vllm")
def test_log_probs_do_not_depend_on_the_packing():
    model = _model(num_layers=2, seed=0)
    sequences = list(_tokens(SEQ_LENS, seed=1).split(SEQ_LENS))
    with torch.no_grad():
        packed = _log_probs(model, sequences).split(SEQ_LENS)
        for i, seq in enumerate(sequences):
            alone = _log_probs(model, [seq])
            assert torch.equal(alone, packed[i]), f"the sequence of {len(seq)} tokens differs alone"
        # the other way round, and in two micro-batches
        reordered = _log_probs(model, sequences[::-1]).split(SEQ_LENS[::-1])[::-1]
        halves = [*_log_probs(model, sequences[:2]).split(SEQ_LENS[:2])]
        halves += [*_log_probs(model, sequences[2:]).split(SEQ_LENS[2:])]
    for i in range(len(sequences)):
        assert torch.equal(reordered[i], packed[i]) and torch.equal(halves[i], packed[i])


@pytest.mark.usefixtures("batch_invariant_vllm")
def test_log_probs_with_and_without_gradients_are_equal():
    model = _model(num_layers=2, seed=2)
    sequences = list(_tokens(SEQ_LENS, seed=3).split(SEQ_LENS))
    with torch.no_grad():
        without = _log_probs(model, sequences)
        with_entropy = _log_probs(model, sequences, calculate_entropy=True)
    with_grad = _log_probs(model, sequences)
    assert torch.equal(with_grad.detach(), without)
    assert torch.equal(with_entropy, without)
    with_grad.mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name


def _rel_cos(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    got, ref = got.double().flatten(), ref.double().flatten()
    rel = ((got - ref).norm() / ref.norm()).item()
    cos = F.cosine_similarity(got, ref, dim=0).item()
    return rel, cos


def _passes(got: torch.Tensor, ref: torch.Tensor) -> bool:
    rel, cos = _rel_cos(got, ref)
    return rel <= GRAD_REL_TOL and cos >= GRAD_COS_TOL


def check_grad(name: str, got: torch.Tensor, ref: torch.Tensor) -> None:
    rel, cos = _rel_cos(got, ref)
    print(f"[qwen3-moe-vllm] {name} grad rel={rel:.3e} cos={cos:.7f}")
    assert rel <= GRAD_REL_TOL and cos >= GRAD_COS_TOL, f"{name}: rel {rel:.3e}, cos {cos:.7f}"
    for scale in (1.05, 1.25):
        assert not _passes(got * scale, ref), f"{name}: the tolerance accepts the gradient x{scale}"


def _rms_norm(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight


def _rotate(x, positions, table, heads):
    """NeoX rotary embedding of the heads of x with vLLM's table, as [T, heads * HD]."""
    x = x.reshape(-1, heads, HD)
    cos, sin = table[positions].double().unsqueeze(1).chunk(2, dim=-1)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).reshape(-1, heads * HD)


def _reference_one_layer(hf, tokens, positions, seq_lens, targets, table, expert_ids):
    """vLLM's Qwen3MoeForCausalLM with one layer, written out in float64 from the HF weights, the
    experts of every token given: log-probs of the targets under the logits masked from column
    KEPT_VOCAB on."""
    p = "model.layers.0"
    residual = hf["model.embed_tokens.weight"][tokens]
    x = _rms_norm(residual, hf[f"{p}.input_layernorm.weight"])
    q = x @ hf[f"{p}.self_attn.q_proj.weight"].t()
    k = x @ hf[f"{p}.self_attn.k_proj.weight"].t()
    v = x @ hf[f"{p}.self_attn.v_proj.weight"].t()
    q = _rms_norm(q.reshape(-1, NQ, HD), hf[f"{p}.self_attn.q_norm.weight"])
    k = _rms_norm(k.reshape(-1, NKV, HD), hf[f"{p}.self_attn.k_norm.weight"])
    q, k = _rotate(q, positions, table, NQ), _rotate(k, positions, table, NKV)
    outs = []
    for qs, ks, vs in zip(q.split(seq_lens), k.split(seq_lens), v.split(seq_lens)):
        n = qs.shape[0]
        qs = qs.reshape(n, NQ, HD).transpose(0, 1)
        ks = ks.reshape(n, NKV, HD).transpose(0, 1).repeat_interleave(NQ // NKV, dim=0)
        vs = vs.reshape(n, NKV, HD).transpose(0, 1).repeat_interleave(NQ // NKV, dim=0)
        scores = (qs @ ks.transpose(1, 2)) * HD**-0.5
        causal = torch.ones(n, n, dtype=torch.bool, device=scores.device).tril()
        probs = scores.masked_fill(~causal, float("-inf")).softmax(-1)
        outs.append((probs @ vs).transpose(0, 1).reshape(n, NQ * HD))
    residual = torch.cat(outs) @ hf[f"{p}.self_attn.o_proj.weight"].t() + residual
    x = _rms_norm(residual, hf[f"{p}.post_attention_layernorm.weight"])
    chosen = (x @ hf[f"{p}.mlp.gate.weight"].t()).gather(1, expert_ids)
    weights = chosen.softmax(-1)
    moe = torch.zeros_like(x)
    for e in range(E):
        token, slot = (expert_ids == e).nonzero(as_tuple=True)
        xe = x[token]
        up = xe @ hf[f"{p}.mlp.experts.{e}.up_proj.weight"].t()
        act = F.silu(xe @ hf[f"{p}.mlp.experts.{e}.gate_proj.weight"].t()) * up
        out = act @ hf[f"{p}.mlp.experts.{e}.down_proj.weight"].t()
        moe = moe.index_add(0, token, weights[token, slot, None] * out)
    x = _rms_norm(moe + residual, hf["model.norm.weight"])
    logits = x @ hf["lm_head.weight"].t()
    masked = torch.arange(VOCAB, device=logits.device) >= KEPT_VOCAB
    log_probs = torch.log_softmax(logits.masked_fill(masked, float("-inf")), -1)
    return log_probs.gather(1, targets[:, None]).squeeze(1)


@pytest.mark.usefixtures("batch_invariant_vllm")
def test_one_layer_log_probs_and_gradients_match_float64(monkeypatch):
    model = _model(num_layers=1, seed=4)
    sequences = list(_tokens(SEQ_LENS, seed=5).split(SEQ_LENS))
    chosen = []
    topk_softmax = kernels.topk_softmax

    def recording_topk_softmax(logits, top_k):
        weights, ids = topk_softmax(logits, top_k)
        chosen.append(ids)
        return weights, ids

    monkeypatch.setattr(kernels, "topk_softmax", recording_topk_softmax)
    log_probs = _log_probs(model, sequences)
    grad = torch.randn_like(log_probs)
    log_probs.backward(grad)

    spec = Qwen3MoEWeightSpec(model.config)
    hf = {}
    for name, param in model.named_parameters():
        hf.update(spec.native_to_hf(name, param.detach()))
    leaves = {name: w.double().requires_grad_() for name, w in hf.items()}
    tokens = torch.cat(sequences)
    targets = torch.cat([torch.cat([s[1:], s.new_zeros(1)]) for s in sequences])
    positions = torch.cat([torch.arange(n, device=DEVICE) for n in SEQ_LENS])
    table = ops.rope_cos_sin_cache(tokens.device, HD, MAX_POSITION, ROPE_THETA)
    (expert_ids,) = chosen
    ref = _reference_one_layer(
        leaves, tokens, positions, SEQ_LENS, targets, table, expert_ids.long()
    )
    rel, _ = _rel_cos(log_probs.detach(), ref.detach())
    print(f"[qwen3-moe-vllm] log_probs forward rel={rel:.3e}")
    assert rel <= FORWARD_REL_TOL, f"log_probs forward: relative error {rel:.3e}"
    ref_grads = torch.autograd.grad(ref, list(leaves.values()), grad.double(), allow_unused=True)
    # an expert without tokens is not in the reference's graph
    ref_grads = {
        name: torch.zeros_like(leaf) if g is None else g
        for (name, leaf), g in zip(leaves.items(), ref_grads, strict=True)
    }

    grads = {}
    for name, param in model.named_parameters():
        grads.update(spec.native_to_hf(name, param.grad))
    for name in hf:
        if ".mlp.experts." not in name:
            check_grad(name, grads[name], ref_grads[name])
    for proj in ("gate_proj", "up_proj", "down_proj"):
        names = [f"model.layers.0.mlp.experts.{e}.{proj}.weight" for e in range(E)]
        check_grad(
            f"experts.{proj}",
            torch.stack([grads[n] for n in names]),
            torch.stack([ref_grads[n] for n in names]),
        )


def test_parameters_are_the_lite_models():
    """The lite model built with Transformer Engine, on the meta device: the same parameters,
    in the same order (Megatron-Core's DDP lays out its buckets by it), and buffers."""
    pytest.importorskip("transformer_engine.pytorch")
    from megatron.lite.model.qwen3_moe.lite.model import Qwen3MoEModel as LiteQwen3MoEModel

    cfg = _config(num_layers=2)
    with torch.device("meta"):
        lite = LiteQwen3MoEModel(cfg, ParallelState(), use_thd=True)
        model = Qwen3MoEModel(cfg, ParallelState())

    def parameters(module: nn.Module):
        return [(name, tuple(p.shape)) for name, p in module.named_parameters()]

    def buffers(module: nn.Module):
        return [(name, b.dtype, tuple(b.shape)) for name, b in module.named_buffers()]

    assert parameters(model) == parameters(lite)
    assert buffers(model) == buffers(lite)
    lite_state = [key for key in lite.state_dict() if not key.endswith("_extra_state")]
    assert list(model.state_dict()) == lite_state
