# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Contract of ``visible_forward``: the value is ``visible``'s, the gradient ``native``'s."""

from __future__ import annotations

import pytest
import torch

from megatron.lite.primitive.ops.visible_vjp import visible_forward

pytestmark = [pytest.mark.mlite]


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def _rounded_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Differs from ``_rms_norm`` in value, and autograd of it would give zero gradients."""
    return (_rms_norm(x, weight, eps) * 4).round() / 4


def test_value_is_visibles_and_gradient_is_natives_float64_autograd():
    x = torch.randn(5, 3, 8, requires_grad=True)
    weight = torch.randn(8, requires_grad=True)
    out = visible_forward(_rounded_rms_norm, _rms_norm, x, weight, 1e-6)
    assert torch.equal(out, _rounded_rms_norm(x.detach(), weight.detach(), 1e-6))
    assert out.requires_grad

    grad = torch.randn_like(out)
    out.backward(grad)
    xr = x.detach().double().requires_grad_()
    wr = weight.detach().double().requires_grad_()
    _rms_norm(xr, wr, 1e-6).backward(grad.double())
    torch.testing.assert_close(x.grad.double(), xr.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(weight.grad.double(), wr.grad, atol=1e-5, rtol=1e-5)


def test_visible_runs_without_grad_on_the_inputs_themselves():
    x = torch.randn(4, 6, requires_grad=True)
    before = x.detach().clone()
    seen = {}

    def visible(t: torch.Tensor) -> torch.Tensor:
        seen["grad_enabled"] = torch.is_grad_enabled()
        seen["input"] = t
        return t * 2

    out = visible_forward(visible, lambda t: t * 2, x)
    assert seen["grad_enabled"] is False and seen["input"] is x
    assert torch.equal(x, before)
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))


def test_integer_tensors_and_non_tensors_pass_through_without_gradients():
    x = torch.randn(6, 4, requires_grad=True)
    ids = torch.tensor([5, 0, 2, 2])
    lens = (1, 3)
    calls = []

    def native(t, index, lengths, scale):
        calls.append((index, lengths, scale, torch.is_grad_enabled(), t.requires_grad))
        return t[index] * scale

    out = visible_forward(native, native, x, ids, lens, 0.5)
    grad = torch.randn_like(out)
    out.backward(grad)
    forward_call, backward_call = calls
    assert forward_call[3:] == (False, True)
    assert backward_call[1] is lens and backward_call[2] == 0.5
    assert torch.equal(backward_call[0], ids) and not backward_call[0].requires_grad
    assert backward_call[3:] == (True, True)
    expected = torch.zeros_like(x).index_add_(0, ids, grad * 0.5)
    torch.testing.assert_close(x.grad, expected)


def test_tuple_outputs_integer_outputs_and_unused_outputs():
    x = torch.randn(5, 7, requires_grad=True)

    def fn(t):
        return t.sin(), t.argmax(-1), t * 3

    sin, index, triple = visible_forward(fn, fn, x)
    assert sin.requires_grad and triple.requires_grad
    assert not index.requires_grad and index.dtype == torch.int64
    # only the first output reaches the loss: the others get no upstream gradient
    sin.sum().backward()
    torch.testing.assert_close(x.grad, x.detach().cos())


def test_inputs_without_grad_get_none():
    x = torch.randn(3, 4, requires_grad=True)
    weight = torch.randn(4)
    out = visible_forward(_rms_norm, _rms_norm, x, weight, 1e-6)
    out.sum().backward()
    assert x.grad is not None and weight.grad is None


def test_no_grad_returns_visibles_value_without_graph():
    x = torch.randn(3, 4, requires_grad=True)
    with torch.no_grad():
        out = visible_forward(lambda t: t + 1, lambda t: t + 1, x)
    assert not out.requires_grad and out.grad_fn is None
    torch.testing.assert_close(out, x.detach() + 1)


@pytest.mark.parametrize(
    "native",
    [
        pytest.param(lambda t: t[:-1] * 2, id="shape"),
        pytest.param(lambda t: (t * 2).double(), id="dtype"),
        pytest.param(lambda t: (t * 2,), id="structure"),
    ],
)
def test_native_that_does_not_match_visible_raises(native):
    x = torch.randn(4, 3, requires_grad=True)
    out = visible_forward(lambda t: t * 2, native, x)
    with pytest.raises(RuntimeError, match="native returned"):
        out.sum().backward()


def test_visible_must_return_tensors():
    x = torch.randn(2, requires_grad=True)
    with pytest.raises(TypeError, match="visible must return a tensor or a tuple of tensors"):
        visible_forward(lambda t: [t * 2], lambda t: [t * 2], x)
