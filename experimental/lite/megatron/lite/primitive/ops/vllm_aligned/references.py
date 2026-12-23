# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""PyTorch implementations of the aligned operators' math.

The operators differentiate these in the backward, and the tests evaluate them in float64 as the
oracle. 16-bit inputs compute in float32 and return in their own dtype; float32 and float64 inputs
compute in their dtype.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F


def upcast(x: torch.Tensor) -> torch.Tensor:
    """``x`` in float32 if it is a 16-bit tensor, else ``x`` itself."""
    return x if x.dtype in (torch.float32, torch.float64) else x.float()


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dimension, times ``weight``."""
    xf = upcast(x)
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.to(xf.dtype)
    return y.to(x.dtype)


def rotary_embedding(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_size: int,
    inverse: bool = False,
) -> torch.Tensor:
    """NeoX-style rotary embedding of ``x`` [T, heads * head_size] with vLLM's table
    [max_position, head_size] (cos, then sin). ``inverse`` rotates the other way, which is the
    transpose: the backward of the forward rotation."""
    xf = upcast(x).reshape(x.shape[0], -1, head_size)
    cos, sin = cos_sin_cache[positions].to(xf.dtype).unsqueeze(1).chunk(2, dim=-1)
    if inverse:
        sin = -sin
    x1, x2 = xf.chunk(2, dim=-1)
    rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    return rotated.reshape(x.shape).to(x.dtype)


@functools.cache
def _flash_attn_varlen_func() -> Callable[..., torch.Tensor | tuple[torch.Tensor, ...]] | None:
    """AITER's varlen flash attention on ROCm (where flash-attn's backward is many times slower),
    else flash-attn's, else None."""
    if torch.version.hip:
        try:
            from aiter import flash_attn_varlen_func
        except ImportError:
            pass
        else:
            # AITER keeps the log-sum-exp for its backward only when asked to return it
            return functools.partial(flash_attn_varlen_func, return_lse=True)
    try:
        from flash_attn import flash_attn_varlen_func
    except ImportError:
        return None
    return flash_attn_varlen_func


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_lens: Sequence[int],
    softmax_scale: float,
) -> torch.Tensor:
    """Causal grouped-query attention of packed sequences: q [T, Hq, D], k and v [T, Hkv, D],
    ``cu_seqlens`` the int32 offsets of the sequences and ``seq_lens`` their lengths. 16-bit
    tensors on an accelerator go through a varlen flash attention kernel when one is installed,
    the others through ``scaled_dot_product_attention`` one sequence at a time."""
    flash = None
    if q.device.type != "cpu" and q.dtype in (torch.float16, torch.bfloat16):
        flash = _flash_attn_varlen_func()
    if flash is not None:
        max_seqlen = max(seq_lens)
        out = flash(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            dropout_p=0.0,
            softmax_scale=softmax_scale,
            causal=True,
        )
        return out[0] if isinstance(out, tuple) else out
    groups = q.shape[1] // k.shape[1]
    out = []
    for qs, ks, vs in zip(q.split(seq_lens), k.split(seq_lens), v.split(seq_lens), strict=True):
        ks = ks.transpose(0, 1).repeat_interleave(groups, dim=0)
        vs = vs.transpose(0, 1).repeat_interleave(groups, dim=0)
        o = F.scaled_dot_product_attention(
            qs.transpose(0, 1), ks, vs, is_causal=True, scale=softmax_scale
        )
        out.append(o.transpose(0, 1))
    return torch.cat(out)


def topk_softmax(router_logits: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    """Routing weights of the chosen experts: the softmax over all experts renormalized over the
    chosen ones, which is the softmax over the chosen logits."""
    return torch.softmax(upcast(router_logits).gather(1, topk_ids.long()), dim=-1)


def fused_moe(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor | Sequence[torch.Tensor],
    w2: torch.Tensor | Sequence[torch.Tensor],
) -> torch.Tensor:
    """Routed experts: ``out[t] = sum_k topk_weights[t, k] * w2[e] @ silu_and_mul(w13[e] @ x[t])``
    with ``e = topk_ids[t, k]``. ``w13[e]`` [2 I, H] holds the gate rows, then the up rows;
    ``w2[e]`` is [H, I]; either is stacked or one tensor per expert. The expert matmuls run in the
    input dtype, the activation and the weighted sum in float32 for 16-bit inputs."""
    num_tokens, top_k = topk_ids.shape
    acc = upcast(x).dtype
    flat = topk_ids.reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    token = order // top_k
    counts = torch.bincount(flat, minlength=len(w13))
    outputs = []
    for e, xe in enumerate(x[token].split(counts.tolist())):
        gate, up = (xe @ w13[e].t()).chunk(2, dim=-1)
        act = (F.silu(upcast(gate)) * upcast(up)).to(x.dtype)
        outputs.append(act @ w2[e].t())
    weighted = upcast(torch.cat(outputs)) * topk_weights.reshape(-1)[order].to(acc).unsqueeze(1)
    summed = x.new_zeros(num_tokens, x.shape[1], dtype=acc).index_add(0, token, weighted)
    return summed.to(x.dtype)


def token_logprobs(
    hidden: torch.Tensor,
    lm_head: torch.Tensor,
    targets: torch.Tensor,
    vocab_size: int | None = None,
) -> torch.Tensor:
    """``log_softmax(hidden @ lm_head.T)[i, targets[i]]``, the logits from column ``vocab_size``
    on masked to -inf; float32 for 16-bit inputs."""
    hf = upcast(hidden)
    logits = hf @ lm_head.to(hf.dtype).t()
    if vocab_size is not None and vocab_size < logits.shape[1]:
        keep = torch.arange(logits.shape[1], device=logits.device) < vocab_size
        logits = logits.masked_fill(~keep, float("-inf"))
    return torch.log_softmax(logits, dim=-1).gather(1, targets.long()[:, None]).squeeze(1)


__all__ = [
    "attention",
    "fused_moe",
    "rms_norm",
    "rotary_embedding",
    "token_logprobs",
    "topk_softmax",
    "upcast",
]
