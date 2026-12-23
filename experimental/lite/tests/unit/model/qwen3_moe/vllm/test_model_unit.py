# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The vLLM-aligned Qwen3MoE model on CPU, without vLLM.

Its parameters must be the lite impl's (names, shapes, order, buffers), which the checkpoint, HF
import and export and the rollout weight sync rely on. With vLLM's kernels replaced by the float
references, its float32 log-probs and every parameter's gradient must match float64 autograd of an
independent implementation of vLLM's Qwen3MoeForCausalLM on the same HF weights; this checks the
assembly (the QKV re-layout, the expert weight layout, the residual stream, packing, the vocabulary
mask), not the kernels (the GPU tests cover those).
"""

from __future__ import annotations

import importlib

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from megatron.lite.model.qwen3_moe.config import Qwen3MoEConfig
from megatron.lite.model.qwen3_moe.lite.checkpoint import Qwen3MoEWeightSpec
from megatron.lite.model.qwen3_moe.vllm.model import Qwen3MoEModel
from megatron.lite.primitive.ops.vllm_aligned import kernels, ops, references
from megatron.lite.primitive.parallel import ParallelState
from megatron.lite.primitive.utils.packed_seq import PackedSeqParams
from megatron.lite.runtime.contracts.data import PackedBatch
from megatron.lite.runtime.contracts.loss import LossContext, use_loss_context

pytestmark = [pytest.mark.mlite]

TOL = 1e-5
NQ, NKV, HD, HIDDEN, E, TOP_K, INTER, VOCAB, LAYERS = 4, 2, 16, 64, 8, 2, 32, 256, 2
MAX_POSITION, ROPE_THETA = 128, 10000.0
SEQ_LENS = [1, 5, 9]


def _config() -> Qwen3MoEConfig:
    return Qwen3MoEConfig(
        num_hidden_layers=LAYERS,
        hidden_size=HIDDEN,
        num_attention_heads=NQ,
        num_key_value_heads=NKV,
        head_dim=HD,
        vocab_size=VOCAB,
        num_experts=E,
        num_experts_per_tok=TOP_K,
        moe_intermediate_size=INTER,
        max_position_embeddings=MAX_POSITION,
        rope_theta=ROPE_THETA,
        layer_types=["full_attention"] * LAYERS,
    )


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


def _expected_parameters(cfg: Qwen3MoEConfig) -> dict[str, tuple[int, ...]]:
    """Parameter names from the lite WeightSpec (experts under their module-local names), with
    their shapes."""
    spec = Qwen3MoEWeightSpec(cfg)
    qkv_rows = (NQ + 2 * NKV) * HD
    shapes = {
        "embed.embedding.weight": (VOCAB, HIDDEN),
        "norm.weight": (HIDDEN,),
        "head.col.linear.weight": (VOCAB, HIDDEN),
        "attn.qkv.linear.layer_norm_weight": (HIDDEN,),
        "attn.qkv.linear.weight": (qkv_rows, HIDDEN),
        "attn.q_norm.weight": (HD,),
        "attn.k_norm.weight": (HD,),
        "attn.proj.linear.weight": (HIDDEN, NQ * HD),
        "mlp_norm.weight": (HIDDEN,),
        "moe.router.gate.weight": (E, HIDDEN),
        "fc1": (2 * INTER, HIDDEN),
        "fc2": (HIDDEN, INTER),
    }
    expected = {}
    for name in spec.weight_map():
        expert = spec.expert_global_id(name)
        if expert is not None:
            name = spec.expert_local_name(name, expert)
            key = name.split(".")[-2]
        else:
            key = name if not name.startswith("layers.") else name.split(".", 2)[2]
        expected[name] = shapes[key]
    return expected


@pytest.mark.parametrize("device", ["meta", "cpu"])
def test_parameters_are_the_lite_weight_spec(device):
    cfg = _config()
    with torch.device(device):
        model = Qwen3MoEModel(cfg, ParallelState())
    params = dict(model.named_parameters())
    expected = _expected_parameters(cfg)
    assert params.keys() == expected.keys()
    for name, param in params.items():
        assert tuple(param.shape) == expected[name], name
        assert param.dtype == torch.bfloat16 and param.device.type == device, name
    buffers = dict(model.named_buffers())
    assert buffers.keys() == {f"layers.{i}.moe.router.expert_bias" for i in range(LAYERS)}
    for buffer in buffers.values():
        assert buffer.dtype == torch.float32 and buffer.shape == (E,)
        assert device == "meta" or not buffer.any()
    # the buffers are not persistent: the state dict holds the parameters only
    assert list(model.state_dict()) == list(params)
    assert model.layer_indices == list(range(LAYERS)) and isinstance(model.ps, ParallelState)


class _CpuTELinear(nn.Module):
    def __init__(self, in_features, out_features, *, bias=True, **_kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None


class _CpuTELayerNormLinear(nn.Module):
    def __init__(self, in_features, out_features, *, bias=True, normalization=None, **_kwargs):
        super().__init__()
        self.layer_norm_weight = nn.Parameter(torch.empty(in_features))
        if normalization != "RMSNorm":
            self.layer_norm_bias = nn.Parameter(torch.empty(in_features))
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None


class _CpuTERMSNorm(nn.Module):
    def __init__(self, hidden_size, **_kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden_size))


class _CpuTEDotProductAttention(nn.Module):
    def __init__(self, *_args, **_kwargs):
        super().__init__()


class _CpuTEGroupedLinear(nn.Module):
    def __init__(self, num_gemms, in_features, out_features, *, bias=True, **_kwargs):
        super().__init__()
        for index in range(num_gemms):
            self.register_parameter(
                f"weight{index}", nn.Parameter(torch.empty(out_features, in_features))
            )
            if bias:
                self.register_parameter(f"bias{index}", nn.Parameter(torch.empty(out_features)))


def _lite_model_with_cpu_te_stand_ins(cfg, monkeypatch, transformer_engine_import_stub):
    """The lite impl's model on the meta device, its Transformer Engine modules replaced by
    stand-ins with Transformer Engine's parameter names (Transformer Engine needs a GPU)."""
    transformer_engine_import_stub()
    # the Transformer Engine module lite's constructors read
    te = importlib.import_module("megatron.lite.primitive.transformer_engine")._TE
    stand_ins = {
        "Linear": _CpuTELinear,
        "LayerNormLinear": _CpuTELayerNormLinear,
        "RMSNorm": _CpuTERMSNorm,
        "DotProductAttention": _CpuTEDotProductAttention,
        "GroupedLinear": _CpuTEGroupedLinear,
    }
    for name, stand_in in stand_ins.items():
        monkeypatch.setattr(te, name, stand_in, raising=False)
    from megatron.lite.model.qwen3_moe.lite.model import Qwen3MoEModel as LiteQwen3MoEModel

    with torch.device("meta"):
        return LiteQwen3MoEModel(cfg, ParallelState(), use_thd=True)


def test_parameters_and_buffers_are_the_lite_models(monkeypatch, transformer_engine_import_stub):
    cfg = _config()
    lite = _lite_model_with_cpu_te_stand_ins(cfg, monkeypatch, transformer_engine_import_stub)
    with torch.device("meta"):
        model = Qwen3MoEModel(cfg, ParallelState())

    def parameters(module):
        return [(name, tuple(p.shape)) for name, p in module.named_parameters()]

    def buffers(module):
        return [(name, b.dtype, tuple(b.shape)) for name, b in module.named_buffers()]

    # in order: Megatron-Core's DDP lays out its buckets by the declaration order
    assert parameters(model) == parameters(lite)
    assert buffers(model) == buffers(lite)
    lite_state = [key for key in lite.state_dict() if not key.endswith("_extra_state")]
    assert list(model.state_dict()) == lite_state


def _hf_weights(cfg: Qwen3MoEConfig, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random float64 weights under their HF names."""
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape, scale=0.2):
        return torch.randn(*shape, generator=gen, dtype=torch.float64) * scale

    def norm(dim):
        return 1 + 0.1 * torch.randn(dim, generator=gen, dtype=torch.float64)

    w = {
        "model.embed_tokens.weight": randn(VOCAB, HIDDEN, scale=1.0),
        "model.norm.weight": norm(HIDDEN),
        "lm_head.weight": randn(VOCAB, HIDDEN),
    }
    for li in range(cfg.num_hidden_layers):
        p = f"model.layers.{li}"
        w[f"{p}.input_layernorm.weight"] = norm(HIDDEN)
        w[f"{p}.self_attn.q_proj.weight"] = randn(NQ * HD, HIDDEN)
        w[f"{p}.self_attn.k_proj.weight"] = randn(NKV * HD, HIDDEN)
        w[f"{p}.self_attn.v_proj.weight"] = randn(NKV * HD, HIDDEN)
        w[f"{p}.self_attn.q_norm.weight"] = norm(HD)
        w[f"{p}.self_attn.k_norm.weight"] = norm(HD)
        w[f"{p}.self_attn.o_proj.weight"] = randn(HIDDEN, NQ * HD)
        w[f"{p}.post_attention_layernorm.weight"] = norm(HIDDEN)
        w[f"{p}.mlp.gate.weight"] = randn(E, HIDDEN)
        for e in range(E):
            w[f"{p}.mlp.experts.{e}.gate_proj.weight"] = randn(INTER, HIDDEN)
            w[f"{p}.mlp.experts.{e}.up_proj.weight"] = randn(INTER, HIDDEN)
            w[f"{p}.mlp.experts.{e}.down_proj.weight"] = randn(HIDDEN, INTER)
    return w


def _load(model: Qwen3MoEModel, hf: dict[str, torch.Tensor]) -> None:
    """Copy HF weights into the model with the lite checkpoint conversion."""
    spec = Qwen3MoEWeightSpec(model.config)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, hf_names in spec.weight_map().items():
            expert = spec.expert_global_id(name)
            target = spec.expert_local_name(name, expert) if expert is not None else name
            params.pop(target).copy_(spec.hf_to_native(name, [hf[n] for n in hf_names]))
    assert not params, f"parameters without HF weights: {sorted(params)}"


def _rms_norm(x, weight, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def _rotate(x, positions, table, heads):
    """NeoX rotary embedding of the heads of x with vLLM's table, as [T, heads * HD]."""
    x = x.reshape(-1, heads, HD)
    cos, sin = table[positions].double().unsqueeze(1).chunk(2, dim=-1)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).reshape(-1, heads * HD)


def _reference(hf, tokens, positions, seq_lens, targets, table, vocab_size=None):
    """vLLM's Qwen3MoeForCausalLM, written out in float64 from the HF weights: log-probs of the
    targets and the entropies, under the logits from column ``vocab_size`` on masked."""
    h, residual = hf["model.embed_tokens.weight"][tokens], None
    for li in range(LAYERS):
        p = f"model.layers.{li}"
        residual = h if residual is None else h + residual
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
            causal = torch.ones(n, n, dtype=torch.bool).tril()
            probs = scores.masked_fill(~causal, float("-inf")).softmax(-1)
            outs.append((probs @ vs).transpose(0, 1).reshape(n, NQ * HD))
        residual = torch.cat(outs) @ hf[f"{p}.self_attn.o_proj.weight"].t() + residual
        x = _rms_norm(residual, hf[f"{p}.post_attention_layernorm.weight"])
        weights, ids = torch.softmax(x @ hf[f"{p}.mlp.gate.weight"].t(), -1).topk(TOP_K, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        rows = []
        for t in range(x.shape[0]):
            row = 0
            for j in range(TOP_K):
                e = f"{p}.mlp.experts.{int(ids[t, j])}"
                gate, up = hf[f"{e}.gate_proj.weight"] @ x[t], hf[f"{e}.up_proj.weight"] @ x[t]
                row = row + weights[t, j] * (hf[f"{e}.down_proj.weight"] @ (F.silu(gate) * up))
            rows.append(row)
        h = torch.stack(rows)
    x = _rms_norm(h + residual, hf["model.norm.weight"])
    logits = x @ hf["lm_head.weight"].t()
    if vocab_size is not None:
        masked = torch.arange(VOCAB) >= vocab_size
        logits = logits.masked_fill(masked, float("-inf"))
    log_probs = torch.log_softmax(logits, -1)
    kept = log_probs[:, :vocab_size]
    entropy = -(kept.exp() * kept).sum(-1)
    return log_probs.gather(1, targets[:, None]).squeeze(1), entropy


def _packing(seq_lens):
    cu = torch.tensor([0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32)
    positions = torch.cat([torch.arange(n) for n in seq_lens])
    return cu, positions


def _table():
    return ops.rope_cos_sin_cache(torch.device("cpu"), HD, MAX_POSITION, ROPE_THETA)


def _float32_model(hf, **kwargs) -> Qwen3MoEModel:
    model = Qwen3MoEModel(_config(), ParallelState(), **kwargs).float()
    _load(model, hf)
    return model


def _forward(model, tokens, positions, cu, targets, **kwargs):
    return model(
        input_ids=tokens[None],
        position_ids=positions[None],
        packed_seq_params=PackedSeqParams.from_cu_seqlens(cu, max_seqlen=max(SEQ_LENS)),
        labels=targets[None],
        **kwargs,
    )


def _hf_grads(model: Qwen3MoEModel) -> dict[str, torch.Tensor]:
    """The parameters' gradients under their HF names, with the lite checkpoint conversion."""
    spec = Qwen3MoEWeightSpec(model.config)
    grads = {}
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} has no gradient"
        grads.update(spec.native_to_hf(name, param.grad))
    return grads


@pytest.mark.usefixtures("reference_kernels")
@pytest.mark.parametrize("rollout_vocab_size", [None, VOCAB - 7])
def test_forward_and_gradients_match_float64_vllm_math(rollout_vocab_size):
    torch.manual_seed(0)
    hf = _hf_weights(_config())
    model = _float32_model(hf, rollout_vocab_size=rollout_vocab_size)
    cu, positions = _packing(SEQ_LENS)
    tokens = torch.randint(0, VOCAB, (sum(SEQ_LENS),))
    targets = torch.randint(0, rollout_vocab_size or VOCAB, (sum(SEQ_LENS),))
    out = _forward(model, tokens, positions, cu, targets)
    log_probs = out["log_probs"]
    assert log_probs.shape == (1, sum(SEQ_LENS)) and log_probs.dtype == torch.float32
    assert set(out) == {"loss", "log_probs"}
    torch.testing.assert_close(out["loss"], -log_probs.mean())
    grad = torch.randn_like(log_probs)
    log_probs.backward(grad)

    leaves = {name: w.clone().requires_grad_() for name, w in hf.items()}
    ref, _ = _reference(leaves, tokens, positions, SEQ_LENS, targets, _table(), rollout_vocab_size)
    ref_grads = torch.autograd.grad(ref, list(leaves.values()), grad[0].double(), allow_unused=True)
    torch.testing.assert_close(log_probs[0].double(), ref.detach(), atol=TOL, rtol=TOL)
    grads = _hf_grads(model)
    assert grads.keys() == leaves.keys()
    for (name, leaf), ref_grad in zip(leaves.items(), ref_grads, strict=True):
        expected = torch.zeros_like(leaf) if ref_grad is None else ref_grad
        torch.testing.assert_close(grads[name].double(), expected, atol=TOL, rtol=TOL, msg=name)


@pytest.mark.usefixtures("reference_kernels")
def test_vocabulary_mask_ignores_the_masked_rows():
    torch.manual_seed(1)
    hf = _hf_weights(_config())
    kept = VOCAB - 7
    cu, positions = _packing(SEQ_LENS)
    tokens = torch.randint(0, VOCAB, (sum(SEQ_LENS),))
    targets = torch.randint(0, kept, (sum(SEQ_LENS),))
    model = _float32_model(hf, rollout_vocab_size=kept)
    with torch.no_grad():
        masked = _forward(model, tokens, positions, cu, targets)["log_probs"]
        model.head.col.linear.weight[kept:] = 100.0
        assert torch.equal(_forward(model, tokens, positions, cu, targets)["log_probs"], masked)
        model.rollout_vocab_size = None
        assert not torch.equal(_forward(model, tokens, positions, cu, targets)["log_probs"], masked)


def _batch(seq_lens, seed):
    gen = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, VOCAB, (sum(seq_lens),), generator=gen)
    return PackedBatch(
        input_ids=input_ids, labels=input_ids.clone(), seq_lens=torch.tensor(seq_lens)
    )


@pytest.mark.usefixtures("reference_kernels")
def test_forward_step_shifts_labels_within_each_sequence(transformer_engine_import_stub):
    transformer_engine_import_stub()
    protocol = importlib.import_module("megatron.lite.model.qwen3_moe.vllm.protocol")
    hf = _hf_weights(_config(), seed=2)
    model = _float32_model(hf)
    batch = _batch(SEQ_LENS, seed=3)
    with torch.no_grad(), use_loss_context(LossContext(calculate_entropy=True)):
        out = protocol._forward_step(model, batch)
    # each sequence's next tokens; its last position, which predicts no token, gets label 0
    targets = torch.cat(
        [torch.cat([seq[1:], seq.new_zeros(1)]) for seq in batch.input_ids.split(SEQ_LENS)]
    )
    cu, positions = _packing(SEQ_LENS)
    ref, ref_entropy = _reference(hf, batch.input_ids, positions, SEQ_LENS, targets, _table())
    torch.testing.assert_close(out["log_probs"][0].double(), ref, atol=TOL, rtol=TOL)
    torch.testing.assert_close(out["entropy"][0].double(), ref_entropy, atol=TOL, rtol=TOL)
    nested = protocol.unpack_forward_output(model, batch, out["log_probs"])
    for seq, expected in zip(nested.unbind(), ref.split(SEQ_LENS), strict=True):
        torch.testing.assert_close(seq.double(), expected, atol=TOL, rtol=TOL)


@pytest.mark.usefixtures("reference_kernels")
def test_forward_rejects_what_it_does_not_reproduce():
    model = _float32_model(_hf_weights(_config()))
    cu, positions = _packing(SEQ_LENS)
    tokens = torch.randint(0, VOCAB, (sum(SEQ_LENS),))
    packed = PackedSeqParams.from_cu_seqlens(cu, max_seqlen=max(SEQ_LENS))
    kwargs = dict(input_ids=tokens[None], position_ids=positions[None], packed_seq_params=packed)
    cases = [
        ({"labels": tokens[None], "temperature": 0.7}, "temperature"),
        ({"labels": tokens[None], "temperature": torch.tensor(0.5)}, "temperature"),
        ({"labels": tokens[None], "calculate_entropy": True}, "entropy's gradient"),
        ({"labels": None}, "labels"),
        ({"labels": tokens[None], "packed_seq_params": None}, "packed_seq_params"),
        ({"labels": tokens[None], "hidden_states": torch.zeros(1)}, "hidden_states"),
    ]
    for changes, reason in cases:
        with pytest.raises(NotImplementedError, match=reason):
            model(**{**kwargs, **changes})
    with pytest.raises(ValueError, match="position_ids"):
        model(**{**kwargs, "labels": tokens[None], "position_ids": None})
    with pytest.raises(ValueError, match=r"\[1, T\]"):
        model(**{**kwargs, "input_ids": tokens[None].expand(2, -1), "labels": tokens[None]})
    with torch.no_grad():
        out = model(**kwargs, labels=tokens[None], temperature=torch.tensor(1.0))
        out_entropy = model(
            **kwargs, labels=tokens[None], calculate_entropy=True, return_log_probs=False
        )
    assert set(out_entropy) == {"loss", "entropy"}
    torch.testing.assert_close(out_entropy["loss"], out["loss"])


def test_hf_weights_round_trip(tmp_path, transformer_engine_import_stub):
    transformer_engine_import_stub()
    protocol = importlib.import_module("megatron.lite.model.qwen3_moe.vllm.protocol")
    cfg = _config()
    hf = {name: w.to(torch.bfloat16) for name, w in _hf_weights(cfg, seed=4).items()}
    save_file(hf, str(tmp_path / "model.safetensors"))
    model = Qwen3MoEModel(cfg, ParallelState())
    ps = ParallelState()
    protocol.load_hf_weights(model, str(tmp_path), cfg, ps)
    exported = dict(protocol.export_hf_weights([model], cfg, ps))
    assert exported.keys() == hf.keys()
    for name, tensor in hf.items():
        assert torch.equal(exported[name].cpu(), tensor), name


def test_reset_parameters_after_deferred_initialization():
    from megatron.lite.runtime.backends.mlite.runtime import _reset_parameters

    with torch.device("meta"):
        model = Qwen3MoEModel(_config(), ParallelState())
    model.to_empty(device="cpu")
    model.apply(_reset_parameters)
    for name, param in model.named_parameters():
        assert torch.isfinite(param).all(), name
        if name.endswith("norm.weight") or name.endswith("layer_norm_weight"):
            assert torch.equal(param, torch.ones_like(param)), name
        else:
            assert 0.01 < param.float().std() < 2.0, name
