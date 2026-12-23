# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Closed-form backward of the routed experts, and the grouped expert GEMMs it runs on.

The routing weight scales each row before the down projection, so the backward recomputes the
gate/up projection, but not the down projection, and gets the routing weights' gradient from the
backward of the weighted SwiGLU.
"""

from __future__ import annotations

import functools
import warnings
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from megatron.lite.primitive.ops.vllm_aligned.references import upcast

BACKENDS = ("primus_turbo", "torch", "loop")


@functools.cache
def _primus_turbo() -> SimpleNamespace | None:
    """Primus-Turbo's public grouped GEMMs and SwiGLU with probabilities, forward and backward,
    or None when the installed Primus-Turbo lacks one of them."""
    try:
        from primus_turbo.pytorch.ops import (
            grouped_gemm,
            grouped_gemm_variable_k,
            swiglu_with_probs,
            swiglu_with_probs_backward,
        )
    except ImportError:
        return None
    return SimpleNamespace(
        grouped_gemm=grouped_gemm,
        grouped_gemm_variable_k=grouped_gemm_variable_k,
        swiglu_with_probs=swiglu_with_probs,
        swiglu_with_probs_backward=swiglu_with_probs_backward,
    )


@functools.cache
def _accelerator_backend() -> str:
    if torch.version.hip:
        if _primus_turbo() is not None:
            return "primus_turbo"
        warnings.warn(
            "Primus-Turbo with grouped_gemm_variable_k and swiglu_with_probs_backward is not "
            "installed: the vLLM-aligned MoE backward falls back to torch._grouped_mm, which is "
            "slower on ROCm",
            stacklevel=2,
        )
    if hasattr(torch, "_grouped_mm"):
        return "torch"
    warnings.warn(
        "torch._grouped_mm is unavailable: the vLLM-aligned MoE backward runs one matmul per expert",
        stacklevel=2,
    )
    return "loop"


def expert_matmul_backend(x: torch.Tensor) -> str:
    """The backend :func:`fused_moe_backward` runs the experts on, for rows like ``x``.

    ``"primus_turbo"`` for BF16 on ROCm: Primus-Turbo's grouped GEMMs and fused SwiGLU with
    probabilities. ``"torch"`` for BF16 on other accelerators, or on ROCm without them:
    ``torch._grouped_mm``. ``"loop"`` for other dtypes and on the CPU: one matmul per expert, which
    is the tests' reference.
    """
    if x.device.type == "cpu" or x.dtype != torch.bfloat16:
        return "loop"
    return _accelerator_backend()


class ExpertGroups:
    """Rows sorted by expert, ``counts[e]`` of them for expert ``e``, and the experts'
    computations over them on one of :data:`BACKENDS`."""

    def __init__(self, counts: torch.Tensor, backend: str):
        self.backend = backend
        if backend == "primus_turbo":
            self.lens = counts.to(torch.int64)
            self.offsets = F.pad(torch.cumsum(self.lens, 0), (1, 0))
        elif backend == "torch":
            self.ends = torch.cumsum(counts, 0, dtype=torch.int32)
        elif backend == "loop":
            self.sizes = counts.tolist()
        else:
            raise ValueError(f"unknown expert backend {backend!r}, expected one of {BACKENDS}")

    def matmul(self, a: torch.Tensor, w: torch.Tensor, transpose_w: bool) -> torch.Tensor:
        """``out[rows of e] = a[rows of e] @ (w[e].T if transpose_w else w[e])``; ``w`` stacks the
        experts' weights."""
        if self.backend == "primus_turbo":
            return _primus_turbo().grouped_gemm(a, w, self.lens, self.offsets, trans_b=transpose_w)
        if self.backend == "torch":
            return torch._grouped_mm(a, w.transpose(1, 2) if transpose_w else w, offs=self.ends)
        return torch.cat(
            [ae @ (w[e].t() if transpose_w else w[e]) for e, ae in enumerate(a.split(self.sizes))]
        )

    def weight_grad(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """``out[e] = a[rows of e].T @ b[rows of e]``, zero for an expert without rows."""
        if self.backend == "primus_turbo":
            return _primus_turbo().grouped_gemm_variable_k(a, b, self.lens, self.offsets)
        if self.backend == "torch":
            return torch._grouped_mm(a.t(), b, offs=self.ends)
        return torch.stack(
            [ae.t() @ be for ae, be in zip(a.split(self.sizes), b.split(self.sizes), strict=True)]
        )

    def weighted_swiglu(self, h: torch.Tensor, row_weight: torch.Tensor) -> torch.Tensor:
        """``silu(gate) * up * row_weight`` of every row of ``h`` (gate columns, then up), in
        ``h``'s dtype."""
        if self.backend == "primus_turbo":
            return _primus_turbo().swiglu_with_probs(h, row_weight, None)
        gate, up = upcast(h).chunk(2, dim=-1)
        return (F.silu(gate) * up * row_weight.unsqueeze(1)).to(h.dtype)

    def weighted_swiglu_backward(
        self, grad: torch.Tensor, h: torch.Tensor, row_weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gradients of :meth:`weighted_swiglu` for ``grad``: ``h``'s, in its dtype, and
        ``row_weight``'s."""
        if self.backend == "primus_turbo":
            return _primus_turbo().swiglu_with_probs_backward(grad, h, row_weight)
        gate, up = upcast(h).chunk(2, dim=-1)
        sig = torch.sigmoid(gate)
        silu = gate * sig
        g = upcast(grad)
        grad_row_weight = (g * silu * up).sum(-1)
        g = g * row_weight.unsqueeze(1)
        dh = torch.cat([g * up * sig * (1 + gate * (1 - sig)), g * silu], dim=-1)
        return dh.to(h.dtype), grad_row_weight


def fused_moe_backward(
    grad: torch.Tensor,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    need_weight_grads: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Gradients of :func:`references.fused_moe` for the upstream gradient ``grad``, in closed
    form: those of ``x``, ``topk_weights``, and the stacked expert weights ``w13`` [E, 2 I, H] and
    ``w2`` [E, H, I] (zero for an expert without tokens; None unless ``need_weight_grads``).

    The activation and the sums over a token's experts run in float32 for 16-bit inputs, the
    matmuls and the activation on :func:`expert_matmul_backend`.
    """
    num_tokens, top_k = topk_ids.shape
    acc = upcast(x).dtype
    flat = topk_ids.reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    groups = ExpertGroups(torch.bincount(flat, minlength=w13.shape[0]), expert_matmul_backend(x))
    token = order // top_k
    xs = x[token]
    h = groups.matmul(xs, w13, transpose_w=True)
    row_weight = topk_weights.reshape(-1)[order].to(acc)
    g = grad[token].to(x.dtype)
    dw2 = dw13 = None
    if need_weight_grads:
        dw2 = groups.weight_grad(g, groups.weighted_swiglu(h, row_weight))
    dact = groups.matmul(g, w2, transpose_w=False)
    dh, grad_rows = groups.weighted_swiglu_backward(dact, h, row_weight)
    if need_weight_grads:
        dw13 = groups.weight_grad(dh, xs)
    # every token has top_k rows: sum them in the token's order rather than scatter-adding
    unsort = torch.empty_like(order)
    unsort[order] = torch.arange(len(order), device=order.device)
    dx_rows = groups.matmul(dh, w13, transpose_w=False)[unsort]
    dx = dx_rows.view(num_tokens, top_k, -1).sum(1, dtype=acc)
    grad_topk_weights = grad_rows[unsort].view(num_tokens, top_k).to(topk_weights.dtype)
    return dx.to(x.dtype), grad_topk_weights, dw13, dw2


__all__ = ["BACKENDS", "ExpertGroups", "expert_matmul_backend", "fused_moe_backward"]
