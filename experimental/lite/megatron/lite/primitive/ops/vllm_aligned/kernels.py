# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The vLLM kernels the aligned operators run forward; the only module that calls vLLM.

Each function runs, as a plain function, the kernel a vLLM rollout runs for the same step under
``VLLM_BATCH_INVARIANT=1``. vLLM is imported on first use. It reads ``VLLM_BATCH_INVARIANT`` once,
when first imported, and its attention and MoE kernels only take their batch-invariant
configurations under it, so the variable must be set before the process first imports vLLM:
:func:`require_batch_invariant_vllm` checks that it was.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

# Block size of the paged KV cache built for the attention kernel, which walks the keys in tiles of
# its own size: the result does not depend on this value.
KV_BLOCK_SIZE = 64


def require_batch_invariant_vllm() -> None:
    """Raise ``RuntimeError`` unless this process imported vLLM with ``VLLM_BATCH_INVARIANT=1``."""
    import vllm.envs as envs
    from vllm.v1.attention.ops import triton_unified_attention

    if not (envs.VLLM_BATCH_INVARIANT and triton_unified_attention.is_batch_invariant):
        raise RuntimeError(
            "the vLLM-aligned operators need VLLM_BATCH_INVARIANT=1 in the training process "
            "before vLLM is first imported (and in the rollout)"
        )


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` with vLLM's batch-invariant persistent matmul."""
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    return linear_batch_invariant(x, weight)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dimension with vLLM's batch-invariant kernel."""
    from vllm.model_executor.determinism.batch_invariant import rms_norm_batch_invariant

    return rms_norm_batch_invariant(x, weight, eps)


def add_rms_norm_(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> None:
    """In place: ``residual <- x + residual``, then ``x <- RMSNorm(residual) * weight``."""
    from vllm.model_executor.determinism.batch_invariant import rms_norm_batch_invariant

    rms_norm_batch_invariant(x, weight, eps, residual=residual)


def rotary_embedding_(
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    head_size: int,
    cos_sin_cache: torch.Tensor,
) -> None:
    """In place: NeoX-style rotary embedding of every head of ``q`` and ``k``."""
    from vllm import _custom_ops

    _custom_ops.rotary_embedding(positions, q, k, head_size, cos_sin_cache, True)


def paged_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_lens: Sequence[int],
    softmax_scale: float,
) -> torch.Tensor:
    """Causal attention of packed sequences through vLLM's Triton unified attention, which reads
    the keys and values from a paged cache: the cache is built here for the whole micro-batch, one
    sequence after another."""
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    bs = KV_BLOCK_SIZE
    device = q.device
    num_tokens, num_kv_heads, head_size = q.shape[0], k.shape[1], k.shape[2]
    # sizes from the host lengths, so that building the cache does not wait on the device
    blocks_per_seq = [-(-n // bs) for n in seq_lens]
    lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    num_blocks = (lens + bs - 1) // bs
    first_block = torch.cumsum(num_blocks, 0) - num_blocks
    seq_of_token = torch.repeat_interleave(
        torch.arange(len(seq_lens), device=device), lens.long(), output_size=num_tokens
    )
    slot = (
        first_block[seq_of_token] * bs
        + torch.arange(num_tokens, device=device)
        - cu_seqlens[seq_of_token]
    )
    k_cache = k.new_zeros(sum(blocks_per_seq), bs, num_kv_heads, head_size)
    v_cache = torch.zeros_like(k_cache)
    k_cache.view(-1, num_kv_heads, head_size).index_copy_(0, slot.long(), k)
    v_cache.view(-1, num_kv_heads, head_size).index_copy_(0, slot.long(), v)
    columns = torch.arange(max(blocks_per_seq), dtype=torch.int32, device=device)
    in_seq = columns < num_blocks[:, None]
    block_table = torch.where(in_seq, first_block[:, None] + columns, 0).to(torch.int32)
    out = torch.empty_like(q)
    descale = torch.ones((), dtype=torch.float32, device=device).expand(len(seq_lens), num_kv_heads)
    max_seqlen = max(seq_lens)
    unified_attention(
        q=q,
        k=k_cache,
        v=v_cache,
        out=out,
        cu_seqlens_q=cu_seqlens,
        max_seqlen_q=max_seqlen,
        seqused_k=lens,
        max_seqlen_k=max_seqlen,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        softcap=0,
        q_descale=None,
        k_descale=descale,
        v_descale=descale,
    )
    return out


def topk_softmax(router_logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``top_k`` experts of every token (int32) and their softmax weights renormalized over
    them (float32), through vLLM's router top-k, which takes the implementation vLLM's environment
    selects for the rollout too (AITER's when vLLM's AITER MoE is enabled)."""
    import vllm.model_executor.layers.fused_moe as fused_moe

    weights, ids, _ = fused_moe.fused_topk(router_logits, router_logits, top_k, renormalize=True)
    return weights, ids


def fused_experts(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """vLLM's Triton fused MoE of the routed experts, ``w13`` [E, 2 I, H] and ``w2`` [E, H, I]."""
    import vllm.model_executor.layers.fused_moe as fused_moe

    return fused_moe.fused_experts(x, w13, w2, topk_weights, topk_ids)


def token_logprobs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """``log_softmax(logits.float())[i, targets[i]]`` with vLLM's sampler kernel (float32)."""
    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    return compute_token_logprobs(logits, targets[:, None])[:, 0]


__all__ = [
    "KV_BLOCK_SIZE",
    "add_rms_norm_",
    "fused_experts",
    "linear",
    "paged_attention",
    "require_batch_invariant_vllm",
    "rms_norm",
    "rotary_embedding_",
    "token_logprobs",
    "topk_softmax",
]
