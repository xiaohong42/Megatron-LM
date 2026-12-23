# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Training operators whose forward is a vLLM rollout's kernel, bit for bit.

Each operator's forward calls the kernel vLLM runs for the same step under
``VLLM_BATCH_INVARIANT=1`` (:mod:`.kernels`), so its output is the rollout's whatever the batch
composition. The backward is the gradient of the PyTorch implementation of the same math
(:mod:`.references`): recomputed and differentiated by autograd (RMSNorm, attention, router
top-k), or in closed form (linear, rotary embedding, routed experts, log-probs). Only the forward
log-probs must match the rollout: the backward is neither batch invariant nor bitwise equal to any
other implementation.

Operators keep their inputs for the backward, except where noted. vLLM's fused add + RMSNorm and
rotary embedding write in place, so they run on copies: autograd may still hold the originals.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from megatron.lite.primitive.ops.visible_vjp import visible_forward
from megatron.lite.primitive.ops.vllm_aligned import kernels, moe, references


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return kernels.linear(x, weight)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.reshape(-1, grad.shape[-1])
        dx = (grad @ weight).view(x.shape) if ctx.needs_input_grad[0] else None
        dw = grad.t() @ x.reshape(-1, x.shape[-1]) if ctx.needs_input_grad[1] else None
        return dx, dw


class _AddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        out, total = x.clone(), residual.clone()
        kernels.add_rms_norm_(out, total, weight, eps)
        ctx.eps = eps
        ctx.set_materialize_grads(False)
        # the backward needs the sum only, which is the second output
        ctx.save_for_backward(total, weight)
        return out, total

    @staticmethod
    def backward(ctx, grad_out, grad_total):
        total, weight = ctx.saved_tensors
        need_x, need_residual, need_weight = ctx.needs_input_grad[:3]
        need_total = need_x or need_residual
        dtotal = dweight = None
        if grad_out is not None and (need_total or need_weight):
            with torch.enable_grad():
                s = total.detach().requires_grad_(need_total)
                w = weight.detach().requires_grad_(need_weight)
                out = references.rms_norm(s, w, ctx.eps)
            wrt = [t for t in (s, w) if t.requires_grad]
            grads = iter(torch.autograd.grad(out, wrt, grad_out))
            dtotal = next(grads) if need_total else None
            dweight = next(grads) if need_weight else None
        if grad_total is not None and need_total:
            dtotal = grad_total if dtotal is None else dtotal + grad_total
        return dtotal if need_x else None, dtotal if need_residual else None, dweight, None


class _RotaryEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, positions, cos_sin_cache, head_size):
        q_out = q.clone(memory_format=torch.contiguous_format)
        k_out = k.clone(memory_format=torch.contiguous_format)
        kernels.rotary_embedding_(positions, q_out, k_out, head_size, cos_sin_cache)
        ctx.head_size = head_size
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(positions, cos_sin_cache)
        return q_out, k_out

    @staticmethod
    def backward(ctx, grad_q, grad_k):
        positions, cos_sin_cache = ctx.saved_tensors

        def rotate_back(grad, need):
            if grad is None or not need:
                return None
            return references.rotary_embedding(
                grad, positions, cos_sin_cache, ctx.head_size, inverse=True
            )

        need_q, need_k = ctx.needs_input_grad[:2]
        return rotate_back(grad_q, need_q), rotate_back(grad_k, need_k), None, None, None


class _TopKSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, router_logits, top_k):
        weights, ids = kernels.topk_softmax(router_logits, top_k)
        ctx.mark_non_differentiable(ids)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(router_logits, ids)
        return weights, ids

    @staticmethod
    def backward(ctx, grad_weights, grad_ids):
        router_logits, ids = ctx.saved_tensors
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None
        with torch.enable_grad():
            logits = router_logits.detach().requires_grad_()
            weights = references.topk_softmax(logits, ids)
        (dlogits,) = torch.autograd.grad(weights, logits, grad_weights)
        return dlogits, None


class _FusedMoE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, topk_weights, topk_ids, *expert_weights):
        num_experts = len(expert_weights) // 2
        # the stacked weights only live for the kernel; the backward stacks the experts' again
        w13 = torch.stack(expert_weights[:num_experts])
        w2 = torch.stack(expert_weights[num_experts:])
        out = kernels.fused_experts(x, w13, w2, topk_weights, topk_ids)
        ctx.num_experts = num_experts
        ctx.save_for_backward(x, topk_weights, topk_ids, *expert_weights)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, topk_weights, topk_ids, *expert_weights = ctx.saved_tensors
        n = ctx.num_experts
        needs = ctx.needs_input_grad
        dx, dweights, dw13, dw2 = moe.fused_moe_backward(
            grad,
            x,
            topk_weights,
            topk_ids,
            torch.stack(expert_weights[:n]),
            torch.stack(expert_weights[n:]),
            need_weight_grads=any(needs[3:]),
        )
        expert_grads = (None,) * (2 * n) if dw13 is None else (*dw13.unbind(), *dw2.unbind())
        return (
            dx if needs[0] else None,
            dweights if needs[1] else None,
            None,
            *(g if need else None for g, need in zip(expert_grads, needs[3:], strict=True)),
        )


class _TokenLogprobs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, lm_head, targets, vocab_size, calculate_entropy, chunk_rows):
        num_rows = hidden.shape[0]
        logprobs = hidden.new_empty(num_rows, dtype=torch.float32)
        entropy = hidden.new_empty(num_rows, dtype=torch.float32) if calculate_entropy else None
        for start in range(0, num_rows, chunk_rows):
            end = min(start + chunk_rows, num_rows)
            logits = kernels.linear(hidden[start:end], lm_head)
            logits[:, vocab_size:] = float("-inf")
            logprobs[start:end] = kernels.token_logprobs(logits, targets[start:end])
            if entropy is not None:
                kept = logits[:, :vocab_size].float()
                probs = torch.softmax(kept, -1)
                entropy[start:end] = -(probs * torch.log_softmax(kept, -1)).sum(-1)
        ctx.vocab_size, ctx.chunk_rows = vocab_size, chunk_rows
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(hidden, lm_head, targets)
        if entropy is None:
            return logprobs, None
        ctx.mark_non_differentiable(entropy)
        return logprobs, entropy

    @staticmethod
    def backward(ctx, grad_logprobs, grad_entropy):
        hidden, lm_head, targets = ctx.saved_tensors
        need_h, need_w = ctx.needs_input_grad[:2]
        if grad_logprobs is None or not (need_h or need_w):
            return None, None, None, None, None, None
        num_rows = hidden.shape[0]
        dh = torch.empty_like(hidden) if need_h else None
        dw = (
            torch.zeros(lm_head.shape, dtype=torch.float32, device=lm_head.device)
            if need_w
            else None
        )
        rows = torch.arange(min(ctx.chunk_rows, num_rows), device=hidden.device)
        for start in range(0, num_rows, ctx.chunk_rows):
            end = min(start + ctx.chunk_rows, num_rows)
            h = hidden[start:end]
            g = grad_logprobs[start:end].float()
            logits = (h @ lm_head.t()).float()
            logits[:, ctx.vocab_size :] = float("-inf")
            # d log_softmax(z)[y] / dz = onehot(y) - softmax(z)
            dlogits = torch.softmax(logits, dim=-1).mul_(-g[:, None])
            dlogits[rows[: end - start], targets[start:end]] += g
            dlogits = dlogits.to(hidden.dtype)
            if need_h:
                dh[start:end] = dlogits @ lm_head
            if need_w:
                dw += (dlogits.t() @ h).float()
        return dh, None if dw is None else dw.to(lm_head.dtype), None, None, None, None


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` with vLLM's batch-invariant persistent matmul."""
    return _Linear.apply(x, weight)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dimension, times ``weight``, with vLLM's batch-invariant kernel."""
    return visible_forward(kernels.rms_norm, references.rms_norm, x, weight, eps)


def add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(RMSNorm(x + residual) * weight, x + residual)`` with vLLM's fused add + RMSNorm. Keeps
    the sum, not the inputs, for the backward."""
    return _AddRMSNorm.apply(x, residual, weight, eps)


def rotary_embedding(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """NeoX-style rotary embedding of q [T, Hq * D] and k [T, Hkv * D] at ``positions`` (int64),
    with vLLM's kernel and table (:func:`rope_cos_sin_cache`). Keeps only the positions and the
    table for the backward."""
    return _RotaryEmbedding.apply(q, k, positions, cos_sin_cache, head_size)


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_lens: Sequence[int],
    softmax_scale: float,
) -> torch.Tensor:
    """Causal grouped-query attention of packed sequences, q [T, Hq, D], k and v [T, Hkv, D]
    contiguous, with vLLM's Triton unified attention; the result does not depend on how the
    sequences are packed. ``cu_seqlens`` are the int32 sequence offsets, ``seq_lens`` the
    lengths."""
    return visible_forward(
        kernels.paged_attention,
        references.attention,
        q,
        k,
        v,
        cu_seqlens,
        tuple(seq_lens),
        softmax_scale,
    )


def topk_softmax(router_logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``top_k`` experts of every token (int32, not differentiable) and their softmax
    weights renormalized over them (float32), through vLLM's router top-k. The backward
    differentiates the softmax over the chosen logits, with the experts the forward chose."""
    return _TopKSoftmax.apply(router_logits, top_k)


def fused_moe(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: Sequence[torch.Tensor],
    w2: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Routed experts (:func:`references.fused_moe`) with vLLM's Triton fused MoE. ``w13``
    ([2 I, H], gate rows then up rows) and ``w2`` ([H, I]) are the experts' own weights, each of
    which gets its own gradient; they are stacked for the kernel only. The backward is
    :func:`moe.fused_moe_backward`."""
    if len(w13) != len(w2):
        raise ValueError(f"fused_moe: {len(w13)} w13 weights but {len(w2)} w2 weights")
    return _FusedMoE.apply(x, topk_weights, topk_ids, *w13, *w2)


def token_logprobs(
    hidden: torch.Tensor,
    lm_head: torch.Tensor,
    targets: torch.Tensor,
    vocab_size: int | None = None,
    calculate_entropy: bool = False,
    chunk_rows: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Log-probs (float32 [T]) of ``targets`` under the logits ``hidden @ lm_head.T``, as vLLM's
    sampler computes them: BF16 logits from vLLM's batch-invariant matmul, the columns from
    ``vocab_size`` on (the tokenizer's tail, which the rollout masks) set to -inf, then vLLM's
    log-softmax kernel. The rows are processed ``chunk_rows`` at a time in both directions, so the
    full logits never exist and the result does not depend on ``chunk_rows``. The entropy, if
    asked, is that of the same masked logits, without a gradient."""
    vocab = lm_head.shape[0]
    vocab_size = vocab if vocab_size is None else vocab_size
    if not 0 < vocab_size <= vocab:
        raise ValueError(f"token_logprobs: vocab_size={vocab_size} is not in [1, {vocab}]")
    if chunk_rows <= 0:
        raise ValueError(f"token_logprobs: chunk_rows={chunk_rows} must be positive")
    return _TokenLogprobs.apply(hidden, lm_head, targets, vocab_size, calculate_entropy, chunk_rows)


@functools.cache
def rope_cos_sin_cache(
    device: torch.device, head_dim: int, max_position: int, base: float
) -> torch.Tensor:
    """vLLM's default rotary table [max_position, head_dim] (cos, then sin, BF16), as the rollout
    computes it: in float32 on the device it builds the model on, since host and device round a
    few entries differently. Cached per arguments."""
    # outlives the caller's grad mode, and the rotary embedding saves it for the backward
    with torch.inference_mode(False):
        exponents = torch.arange(0, head_dim, 2, dtype=torch.float, device=device) / head_dim
        inv_freq = 1.0 / (base**exponents)
        t = torch.arange(max_position, dtype=torch.float, device=device)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(torch.bfloat16)


@dataclass(frozen=True, eq=False)
class PackedSequences:
    """One micro-batch of ``N`` sequences packed end to end into ``T`` tokens, in the form every
    layer's operators take it.

    Build it once per forward with :meth:`from_cu_seqlens`, which reads the lengths to the host
    (the attention kernel's launch needs them) and checks the positions against the rotary table,
    which the rotary kernel indexes unchecked.
    """

    positions: torch.Tensor
    """[T] int64 position of every token in its sequence."""
    cu_seqlens: torch.Tensor
    """[N + 1] int32 sequence offsets, from 0 to T."""
    seq_lens: tuple[int, ...]
    """The N sequence lengths."""
    cos_sin_cache: torch.Tensor
    """The rotary table the positions index (:func:`rope_cos_sin_cache`)."""

    @property
    def max_seqlen(self) -> int:
        return max(self.seq_lens)

    @classmethod
    def from_cu_seqlens(
        cls, positions: torch.Tensor, cu_seqlens: torch.Tensor, cos_sin_cache: torch.Tensor
    ) -> PackedSequences:
        """Check and complete the packing, with one device-to-host copy."""
        if positions.dim() != 1 or positions.dtype != torch.int64 or positions.numel() == 0:
            raise ValueError(
                f"positions must be a non-empty 1-D int64 tensor, got {positions.dtype} "
                f"{tuple(positions.shape)}"
            )
        if cu_seqlens.dim() != 1 or cu_seqlens.dtype != torch.int32 or cu_seqlens.numel() < 2:
            raise ValueError(
                f"cu_seqlens must be 1-D int32 with at least 2 offsets, got {cu_seqlens.dtype} "
                f"{tuple(cu_seqlens.shape)}"
            )
        extremes = torch.stack([positions.min(), positions.max()])
        *offsets, min_position, max_position = torch.cat([cu_seqlens.long(), extremes]).tolist()
        num_tokens = positions.numel()
        seq_lens = tuple(end - start for start, end in zip(offsets[:-1], offsets[1:]))
        if offsets[0] != 0 or offsets[-1] != num_tokens or min(seq_lens) < 0:
            raise ValueError(f"cu_seqlens must rise from 0 to the {num_tokens} tokens")
        if min_position < 0 or max_position >= cos_sin_cache.shape[0]:
            raise ValueError(
                f"positions span [{min_position}, {max_position}], beyond the rotary table's "
                f"{cos_sin_cache.shape[0]} positions"
            )
        return cls(positions, cu_seqlens, seq_lens, cos_sin_cache)


__all__ = [
    "PackedSequences",
    "add_rms_norm",
    "attention",
    "fused_moe",
    "linear",
    "rms_norm",
    "rope_cos_sin_cache",
    "rotary_embedding",
    "token_logprobs",
    "topk_softmax",
]
