# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Reads of the parameters outside a forward complete the overlapped all-gather first.

With ``overlap_param_gather``, Megatron-Core's optimizer step leaves the other ranks' shards of the
parameters stale until the next forward's pre-hooks. The fake chunk below does the same: its weight
is stale until ``start_param_sync``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from megatron.lite.runtime.backends.mlite.runtime import MegatronLiteRuntime
from megatron.lite.runtime.contracts.config import ParallelConfig
from megatron.lite.runtime.contracts.handle import ModelHandle
from megatron.lite.runtime.megatron_utils import sync_overlapped_params

STALE, SYNCED = 0.0, 1.0


class _Chunk(nn.Module):
    def __init__(self, overlap: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.full((2,), STALE))
        self.ddp_config = SimpleNamespace(overlap_param_gather=overlap)
        self.calls = []

    def start_param_sync(self, *, force_sync: bool = False):
        assert not torch.is_grad_enabled()
        self.calls.append(force_sync)
        self.weight.fill_(SYNCED)


def _handle(chunks: list[nn.Module], protocol=None) -> ModelHandle:
    return ModelHandle(
        model=chunks,
        optimizer=None,
        parallel_state=SimpleNamespace(),
        config=SimpleNamespace(parallel=ParallelConfig()),
        _extras={"model_chunks": chunks, "protocol": protocol},
    )


def _runtime() -> MegatronLiteRuntime:
    return MegatronLiteRuntime.__new__(MegatronLiteRuntime)


@pytest.mark.parametrize("with_protocol", [True, False])
def test_export_weights_reads_synced_parameters(with_protocol: bool) -> None:
    def export_hf_weights(chunks, model_cfg, ps, **kwargs):
        for i, chunk in enumerate(chunks):
            yield f"{i}.weight", chunk.weight.detach().clone()

    protocol = SimpleNamespace(export_hf_weights=export_hf_weights) if with_protocol else None
    chunks = [_Chunk(overlap=True), _Chunk(overlap=True)]

    exported = [w.detach().clone() for _, w in _runtime().export_weights(_handle(chunks, protocol))]

    assert [chunk.calls for chunk in chunks] == [[True], [True]]
    assert len(exported) == 2
    assert all(torch.equal(w, torch.full((2,), SYNCED)) for w in exported)


def test_save_checkpoint_reads_synced_parameters(tmp_path) -> None:
    chunk = _Chunk(overlap=True)
    saved = []

    def save(model, *args, **kwargs):
        saved.append(chunk.weight.detach().clone())

    with patch("megatron.lite.primitive.ckpt.save_training_checkpoint", save):
        _runtime().save_checkpoint(_handle([chunk]), str(tmp_path), step=1)

    assert chunk.calls == [True]
    assert torch.equal(saved[0], torch.full((2,), SYNCED))


@pytest.mark.parametrize("container", [list, tuple, nn.ModuleList])
def test_every_chunk_of_a_container_is_synced(container) -> None:
    chunks = [_Chunk(overlap=True), _Chunk(overlap=True)]

    sync_overlapped_params(container(chunks))

    assert [chunk.calls for chunk in chunks] == [[True], [True]]


def test_chunks_without_the_overlap_are_left_alone() -> None:
    plain = nn.Linear(2, 2)
    not_overlapped = _Chunk(overlap=False)

    sync_overlapped_params([plain, not_overlapped])
    sync_overlapped_params(plain)

    assert not_overlapped.calls == []
