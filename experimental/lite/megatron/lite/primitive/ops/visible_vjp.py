# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Forward through one implementation of a function, backward through another.

``visible_forward(visible, native, *inputs)`` returns ``visible(*inputs)``: the values a consumer
must see bit for bit, for example those of the kernel an inference engine runs. Its gradient is that
of ``native(*inputs)``, an autograd-traceable implementation of the same math, recomputed in the
backward from the saved inputs. The forward builds no graph and keeps only its inputs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def _tensors(outputs: Any, producer: str) -> tuple[torch.Tensor, ...]:
    outs = (outputs,) if isinstance(outputs, torch.Tensor) else outputs
    if not isinstance(outs, tuple) or not all(isinstance(o, torch.Tensor) for o in outs):
        raise TypeError(
            f"visible_forward: {producer} must return a tensor or a tuple of tensors, "
            f"got {type(outputs).__name__}"
        )
    return outs


def _describe(single: bool, specs: tuple[tuple[torch.Size, torch.dtype], ...]) -> str:
    listed = ", ".join(f"{dtype} {tuple(shape)}" for shape, dtype in specs)
    return listed if single else f"({listed})"


class _VisibleForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, visible, native, *inputs):
        outputs = visible(*inputs)
        outs = _tensors(outputs, "visible")
        ctx.native = native
        ctx.single = isinstance(outputs, torch.Tensor)
        ctx.specs = tuple((o.shape, o.dtype) for o in outs)
        ctx.slots = tuple(i for i, x in enumerate(inputs) if isinstance(x, torch.Tensor))
        ctx.constants = tuple(None if isinstance(x, torch.Tensor) else x for x in inputs)
        ctx.save_for_backward(*(inputs[i] for i in ctx.slots))
        ctx.mark_non_differentiable(*(o for o in outs if not o.is_floating_point()))
        ctx.set_materialize_grads(False)
        return outputs

    @staticmethod
    def backward(ctx, *grad_outputs):
        needs = ctx.needs_input_grad[2:]
        args = list(ctx.constants)
        wrt = []
        for slot, saved in zip(ctx.slots, ctx.saved_tensors, strict=True):
            args[slot] = saved.detach().requires_grad_(needs[slot])
            if needs[slot]:
                wrt.append(args[slot])
        with torch.enable_grad():
            outputs = ctx.native(*args)
        outs = _tensors(outputs, "native")
        specs = tuple((o.shape, o.dtype) for o in outs)
        single = isinstance(outputs, torch.Tensor)
        if (single, specs) != (ctx.single, ctx.specs):
            raise RuntimeError(
                "visible_forward: native returned "
                f"{_describe(single, specs)} where visible returned "
                f"{_describe(ctx.single, ctx.specs)}"
            )
        used = [o.requires_grad and g is not None for o, g in zip(outs, grad_outputs, strict=True)]
        grads = [None] * len(wrt)
        if wrt and any(used):
            grads = torch.autograd.grad(
                [o for o, u in zip(outs, used, strict=True) if u],
                wrt,
                [g for g, u in zip(grad_outputs, used, strict=True) if u],
                allow_unused=True,
            )
        grads = iter(grads)
        return None, None, *(next(grads) if need else None for need in needs)


def visible_forward(visible: Callable[..., Any], native: Callable[..., Any], *inputs: Any) -> Any:
    """``visible(*inputs)`` as the value, with the gradient of ``native(*inputs)``.

    ``visible`` runs with gradients off and must not write into its inputs: an in-place kernel runs
    on copies the caller makes. It returns a tensor or a tuple of tensors, whose structure, shapes
    and dtypes ``native`` reproduces; the backward raises otherwise. Floating-point outputs are
    differentiable, the others are not.

    Every tensor input is saved. The backward calls ``native`` on the saved tensors, detached, with
    those that need a gradient as leaves, and on the non-tensor inputs as given; it returns the
    gradients of ``native``'s outputs for the upstream ones, so their precision and cost are
    ``native``'s.
    """
    return _VisibleForward.apply(visible, native, *inputs)


__all__ = ["visible_forward"]
