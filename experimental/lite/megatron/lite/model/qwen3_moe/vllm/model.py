# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Qwen3MoE whose log-probs are bitwise equal to a vLLM rollout's.

The forward takes the steps of vLLM's ``Qwen3MoeForCausalLM`` (the residual added inside the next
RMSNorm, BF16 logits, float32 log-softmax), each through the operator of
:mod:`megatron.lite.primitive.ops.vllm_aligned` that runs vLLM's kernel for it.

The parameters are those of the lite implementation (``qwen3_moe/lite``): same names, shapes,
declaration order and buffers, so that checkpoints, HF import and export, and the weights synced to
the rollout are the same for both; no Transformer Engine module is built. Every parameter is read in
the forward of the module that owns it: Megatron-Core's DDP waits for a parameter's all-gather in
the forward pre-hook of its owner (``overlap_param_gather``), and FSDP2 unshards a layer's
parameters in the layer's forward.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from megatron.lite.model.qwen3_moe.config import Qwen3MoEConfig
from megatron.lite.primitive.modules.gqa_utils import grouped_qkv_rows_to_flat
from megatron.lite.primitive.ops import vllm_aligned as ops
from megatron.lite.primitive.ops.vllm_aligned import PackedSequences, rope_cos_sin_cache
from megatron.lite.primitive.parallel import ParallelState

_INIT_STD = 0.02


def _parameter(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=torch.bfloat16))


class _Path(nn.Module):
    """A parameterless step of lite's module tree, so that the parameters below it get lite's names
    (``attn.proj.linear.weight``); calling it calls the one module it holds."""

    def __init__(self, **child: nn.Module):
        super().__init__()
        ((self._child, module),) = child.items()
        self.add_module(self._child, module)

    def forward(self, *args, **kwargs):
        return getattr(self, self._child)(*args, **kwargs)


class Linear(nn.Module):
    """``x @ weight.T``, without bias."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = _parameter(out_features, in_features)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, std=_INIT_STD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ops.linear(x, self.weight)


class RMSNorm(nn.Module):
    """RMSNorm over the last dimension. Given the residual stream, as vLLM's RMSNorm, it normalizes
    ``x + residual`` and also returns that sum, the new residual stream."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = _parameter(dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return ops.rms_norm(x, self.weight, self.eps)
        return ops.add_rms_norm(x, residual, self.weight, self.eps)


class NormQKVLinear(nn.Module):
    """The attention input RMSNorm, then the fused QKV projection.

    ``weight`` holds lite's grouped (MCore) row layout, KV group by KV group; the forward reorders
    its rows to vLLM's q | k | v in the autograd graph, which moves rows but changes no value.
    """

    def __init__(self, config: Qwen3MoEConfig):
        super().__init__()
        self.eps = config.rms_norm_eps
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.layer_norm_weight = _parameter(config.hidden_size)
        self.weight = _parameter(config.qkv_size, config.hidden_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.layer_norm_weight)
        nn.init.normal_(self.weight, std=_INIT_STD)

    def forward(
        self, h: torch.Tensor, residual: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The projection of the normalized ``h + residual`` (of ``h`` without a residual stream,
        before the first layer), and the residual stream."""
        if residual is None:
            x, residual = ops.rms_norm(h, self.layer_norm_weight, self.eps), h
        else:
            x, residual = ops.add_rms_norm(h, residual, self.layer_norm_weight, self.eps)
        weight = grouped_qkv_rows_to_flat(
            self.weight,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )
        return ops.linear(x, weight), residual


class Attention(nn.Module):
    """vLLM's ``Qwen3MoeAttention`` of packed sequences: QKV, per-head RMSNorm of q and k, NeoX
    rotary embedding, causal grouped-query attention and the output projection."""

    def __init__(self, config: Qwen3MoEConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        q_size = self.num_heads * self.head_dim
        # lite's order (that of Megatron-Core's SelfAttention), which lays out DDP's buckets
        self.proj = _Path(linear=Linear(q_size, config.hidden_size))
        self.qkv = _Path(linear=NormQKVLinear(config))
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(
        self, h: torch.Tensor, residual: torch.Tensor | None, seqs: PackedSequences
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nq, nkv, hd = self.num_heads, self.num_kv_heads, self.head_dim
        qkv, residual = self.qkv(h, residual)
        num_tokens = qkv.shape[0]
        q, k, v = qkv.split([nq * hd, nkv * hd, nkv * hd], dim=-1)
        q = self.q_norm(q.reshape(num_tokens, nq, hd)).reshape(num_tokens, nq * hd)
        k = self.k_norm(k.reshape(num_tokens, nkv, hd)).reshape(num_tokens, nkv * hd)
        q, k = ops.rotary_embedding(q, k, seqs.positions, seqs.cos_sin_cache, hd)
        o = ops.attention(
            q.view(num_tokens, nq, hd),
            k.view(num_tokens, nkv, hd),
            v.reshape(num_tokens, nkv, hd).contiguous(),
            seqs.cu_seqlens,
            seqs.seq_lens,
            hd**-0.5,
        )
        return self.proj(o.view(num_tokens, nq * hd)), residual


class Router(nn.Module):
    """Softmax top-k routing, the weights renormalized over the chosen experts."""

    def __init__(self, config: Qwen3MoEConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.gate = Linear(config.hidden_size, config.num_experts)
        # lite's router buffer: unused here, as expert-bias balancing is not supported, but
        # distributed checkpoints of either implementation hold it
        self.register_buffer(
            "expert_bias", torch.zeros(config.num_experts, dtype=torch.float32), persistent=False
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The routing weights (float32) and the chosen experts (int32) of every token."""
        return ops.topk_softmax(self.gate(x), self.top_k)


class ExpertWeights(nn.Module):
    """One projection's weights of every expert, ``weight0`` ... ``weight{E-1}`` ([out, in] each,
    named as lite's grouped linear names them). Calling it returns them all, as the routed experts'
    operator reads them at once."""

    def __init__(self, num_experts: int, in_features: int, out_features: int):
        super().__init__()
        self.num_experts = num_experts
        for e in range(num_experts):
            self.register_parameter(f"weight{e}", _parameter(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for weight in self.parameters(recurse=False):
            nn.init.normal_(weight, std=_INIT_STD)

    def forward(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, f"weight{e}") for e in range(self.num_experts))


class Experts(nn.Module):
    """The routed experts: SwiGLU MLPs whose ``fc1`` rows hold the gate projection, then the up
    projection (vLLM's w13), and whose outputs are summed with the routing weights."""

    def __init__(self, config: Qwen3MoEConfig):
        super().__init__()
        num_experts, hidden = config.num_experts, config.hidden_size
        inter = config.moe_intermediate_size
        self.fc1 = ExpertWeights(num_experts, hidden, 2 * inter)
        self.fc2 = ExpertWeights(num_experts, inter, hidden)

    def forward(
        self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> torch.Tensor:
        return ops.fused_moe(x, topk_weights, topk_ids, self.fc1(), self.fc2())


class MoE(nn.Module):
    def __init__(self, config: Qwen3MoEConfig):
        super().__init__()
        self.router = Router(config)
        self.experts = Experts(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.experts(x, *self.router(x))


class LogProbHead(nn.Module):
    """The output projection, ``weight`` [vocab, hidden], computing the log-probs of the targets
    rather than the logits."""

    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        self.weight = _parameter(vocab_size, hidden_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, std=_INIT_STD)

    def forward(
        self,
        h: torch.Tensor,
        targets: torch.Tensor,
        rollout_vocab_size: int | None,
        calculate_entropy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return ops.token_logprobs(h, self.weight, targets, rollout_vocab_size, calculate_entropy)


class TransformerLayer(nn.Module):
    """vLLM's ``Qwen3MoeDecoderLayer``: it takes and returns the hidden states and the residual
    stream apart, the layer's output being their sum; the residual stream is None before the first
    layer."""

    def __init__(self, config: Qwen3MoEConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        # lite's order (that of Megatron-Core's TransformerLayer), which lays out DDP's buckets
        self.attn = Attention(config)
        self.mlp_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.moe = MoE(config)

    def forward(
        self, h: torch.Tensor, residual: torch.Tensor | None, seqs: PackedSequences
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.attn(h, residual, seqs)
        x, residual = self.mlp_norm(x, residual)
        return self.moe(x), residual


class Qwen3MoEModel(nn.Module):
    """Qwen3MoE computing the log-probs of packed sequences bitwise equal to a vLLM rollout's.

    The parameters are created in BF16 on the default device (build under ``torch.device("meta")``
    for deferred initialization). The logits from column ``rollout_vocab_size`` on are masked out,
    as the rollout masks the tokenizer's tail of the vocabulary; None keeps the whole vocabulary.
    """

    def __init__(
        self, config: Qwen3MoEConfig, ps: ParallelState, *, rollout_vocab_size: int | None = None
    ):
        super().__init__()
        self.config = config
        self.ps = ps
        self.rollout_vocab_size = rollout_vocab_size
        self.layer_indices = list(range(config.num_hidden_layers))
        self.pre_process = True
        self.post_process = True
        self.share_embeddings_and_output_weights = False
        self.embed = _Path(
            embedding=nn.Embedding(config.vocab_size, config.hidden_size, dtype=torch.bfloat16)
        )
        self.layers = nn.ModuleList(TransformerLayer(config, idx) for idx in self.layer_indices)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.head = _Path(col=_Path(linear=LogProbHead(config.vocab_size, config.hidden_size)))

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        packed_seq_params=None,
        labels: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        temperature: float | torch.Tensor = 1.0,
        use_fused_kernels: bool = False,
        calculate_entropy: bool = False,
        return_log_probs: bool = True,
    ) -> dict[str, torch.Tensor]:
        """The lite model's forward, for packed sequences ([1, T] token rows) with labels: the
        log-probs of the labels ([1, T], float32), their mean negated as ``loss``, and the entropy
        if asked (without a gradient). ``loss_mask`` and ``use_fused_kernels`` do not change the
        result."""
        entropy_grad = calculate_entropy and torch.is_grad_enabled()
        unsupported = {
            "pipeline parallel input (hidden_states)": hidden_states is not None,
            "unpacked batches (no packed_seq_params)": packed_seq_params is None,
            "logits output (no labels)": labels is None,
            f"temperature {temperature}": float(temperature) != 1.0,
            "the entropy's gradient (calculate_entropy with grad enabled)": entropy_grad,
        }
        found = [name for name, bad in unsupported.items() if bad]
        if found:
            raise NotImplementedError(f"Qwen3MoE impl='vllm' does not support: {'; '.join(found)}")
        if input_ids is None or position_ids is None:
            raise ValueError("Qwen3MoE impl='vllm' needs input_ids and position_ids")
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError(
                f"expected packed token rows [1, T], got input_ids of shape {tuple(input_ids.shape)}"
            )
        cfg = self.config
        tokens, positions, targets = input_ids[0], position_ids[0], labels[0]
        cos_sin_cache = rope_cos_sin_cache(
            tokens.device, cfg.head_dim, cfg.max_position_embeddings, float(cfg.rope_theta)
        )
        seqs = PackedSequences.from_cu_seqlens(
            positions, packed_seq_params.cu_seqlens_q, cos_sin_cache
        )
        h, residual = self.embed(tokens), None
        for layer in self.layers:
            h, residual = layer(h, residual, seqs)
        h, _ = self.norm(h, residual)
        log_probs, entropy = self.head(h, targets, self.rollout_vocab_size, calculate_entropy)
        log_probs = log_probs.unsqueeze(0)
        output = {"loss": -log_probs.mean()}
        if return_log_probs:
            output["log_probs"] = log_probs
        if entropy is not None:
            output["entropy"] = entropy.unsqueeze(0)
        return output


__all__ = [
    "Attention",
    "ExpertWeights",
    "Experts",
    "Linear",
    "LogProbHead",
    "MoE",
    "NormQKVLinear",
    "Qwen3MoEModel",
    "RMSNorm",
    "Router",
    "TransformerLayer",
]
