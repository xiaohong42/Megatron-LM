# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""``run_microbatch_loop`` lets an overlapping DDP reduce the gradients at the last microbatch only.

``_OverlappingDDP`` follows Megatron-Core's bucket groups: outside ``no_sync``, every backward counts
the gradient as ready, and from the second step on the reduction starts when the count reaches the
first step's. Steps with other numbers of microbatches must still reduce all of their gradients.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from megatron.lite.primitive.train_step import run_microbatch_loop


class _OverlappingDDP(nn.Module):
    def __init__(self, overlap: bool = True):
        super().__init__()
        self.ddp_config = SimpleNamespace(overlap_grad_reduce=overlap)
        self.weight = nn.Parameter(torch.ones(()))
        self.weight.register_hook(self._grad_ready)
        self.main_grad = 0.0
        self.last_microbatch = True
        self.golden = None
        self.ready = 0
        self.reduced = None

    @contextmanager
    def no_sync(self):
        self.last_microbatch = False
        try:
            yield
        finally:
            self.last_microbatch = True

    def _grad_ready(self, grad):
        self.main_grad += grad.item()
        if self.last_microbatch:
            self.ready += 1
            if self.golden is not None and self.ready == self.golden:
                self.reduced = self.main_grad

    def finish_step(self) -> float:
        """The gradient that was reduced, as ``finish_grad_sync`` leaves it."""
        if self.golden is None:
            self.golden, self.reduced = self.ready, self.main_grad
        assert self.reduced is not None, "Communication call has not been issued for this bucket"
        reduced = self.reduced
        self.main_grad, self.ready, self.reduced = 0.0, 0, None
        return reduced


def _step(model: nn.Module, inputs: list[float], *, external_loss: bool) -> None:
    def forward(m, batch):
        return {"loss": m.weight * batch}

    run_microbatch_loop(
        model,
        iter(inputs),
        len(inputs),
        forward,
        optimizer=SimpleNamespace(),
        dist_opt=True,
        loss_fn=(lambda out, batch: (out["loss"], {})) if external_loss else None,
    )


@pytest.mark.parametrize("external_loss", [True, False])
@pytest.mark.parametrize("counts", [(2, 3), (3, 2), (1, 4), (4, 1), (2, 2)])
def test_every_microbatch_is_reduced_whatever_the_first_step_had(counts, external_loss) -> None:
    model = _OverlappingDDP()

    for count in (*counts, counts[0]):
        inputs = [float(i + 1) for i in range(count)]
        _step(model, inputs, external_loss=external_loss)
        assert model.finish_step() == pytest.approx(sum(inputs) / count)


def test_ddp_without_the_overlap_keeps_its_own_schedule() -> None:
    model = _OverlappingDDP(overlap=False)

    _step(model, [1.0, 2.0, 3.0], external_loss=True)

    assert model.ready == 3
