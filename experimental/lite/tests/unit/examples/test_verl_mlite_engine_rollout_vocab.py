# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""rollout_vocab_size wiring from VERL's tokenizer into an implementation's ImplConfig."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

VERL_EXAMPLE_ROOT = Path(__file__).resolve().parents[3] / "examples" / "verl"
if str(VERL_EXAMPLE_ROOT) not in sys.path:
    sys.path.insert(0, str(VERL_EXAMPLE_ROOT))

from megatron.lite.model import registry

pytestmark = pytest.mark.optional

# len(tokenizer) of Qwen3-30B-A3B; its checkpoint vocabulary has 151936 rows.
TOKENIZER_LEN = 151669
ALIGNED_IMPL = "rollout_vocab_test"


class _Tokenizer:
    def __len__(self) -> int:
        return TOKENIZER_LEN


@dataclass(frozen=True)
class _AlignedImplConfig:
    parallel: object = None
    use_thd: bool = True
    optimizer: str | None = "dist_opt"
    rollout_vocab_size: int | None = None


@pytest.fixture(autouse=True)
def _require_verl() -> None:
    pytest.importorskip("verl", reason="VERL is required for this optional example test.")


@pytest.fixture
def aligned_protocol(monkeypatch):
    """Register a qwen3 implementation whose ImplConfig declares rollout_vocab_size."""
    protocol = ModuleType("_verl_mlite_rollout_vocab_test_protocol")
    protocol.ImplConfig = _AlignedImplConfig
    runtime_key = f"qwen3_{ALIGNED_IMPL}"
    monkeypatch.setitem(sys.modules, protocol.__name__, protocol)
    monkeypatch.setitem(registry._IMPL_TO_RUNTIME_MODEL, ("qwen3", ALIGNED_IMPL), runtime_key)
    monkeypatch.setitem(registry.TRAIN_RUNTIME_MODULES, runtime_key, protocol.__name__)
    return protocol


def _optimizer_config() -> SimpleNamespace:
    return SimpleNamespace(
        optimizer="adam",
        lr=1e-6,
        min_lr=None,
        min_lr_ratio=None,
        clip_grad=1.0,
        weight_decay=0.1,
        lr_warmup_steps_ratio=0.0,
        total_training_steps=10,
        lr_warmup_steps=0,
        override_optimizer_config={},
    )


def _engine(*, impl: str, processor=None, tokenizer=None, **engine_kwargs):
    from verl_mlite.engine.config import MegatronLiteEngineConfig
    from verl_mlite.engine.mlite_engine import MegatronLiteEngine

    engine_kwargs.setdefault("impl_cfg", {"use_thd": True})
    return MegatronLiteEngine(
        model_config=SimpleNamespace(
            local_path="/tmp/qwen3-30b-a3b",
            hf_config={"model_type": "qwen3_moe"},
            mtp=None,
            tokenizer=tokenizer if tokenizer is not None else _Tokenizer(),
            processor=processor,
        ),
        engine_config=MegatronLiteEngineConfig(
            custom_backend_module=None, impl=impl, **engine_kwargs
        ),
        optimizer_config=_optimizer_config(),
        checkpoint_config={},
    )


@pytest.mark.parametrize("forward_only", [False, True])
def test_impl_declaring_rollout_vocab_size_receives_tokenizer_length(
    aligned_protocol, forward_only
) -> None:
    from megatron.lite.runtime.backends.mlite.runtime import _build_impl_cfg

    config = _engine(impl=ALIGNED_IMPL, forward_only=forward_only)._build_mlite_config()

    assert config.impl_cfg["rollout_vocab_size"] == TOKENIZER_LEN
    impl_cfg = _build_impl_cfg(aligned_protocol, config)
    assert impl_cfg.rollout_vocab_size == TOKENIZER_LEN
    assert impl_cfg.optimizer == (None if forward_only else "dist_opt")


def test_lite_impl_does_not_receive_rollout_vocab_size(transformer_engine_import_stub) -> None:
    transformer_engine_import_stub()

    config = _engine(impl="lite")._build_mlite_config()

    assert "rollout_vocab_size" not in config.impl_cfg


def test_explicit_rollout_vocab_size_is_kept(aligned_protocol) -> None:
    config = _engine(
        impl=ALIGNED_IMPL, impl_cfg={"use_thd": True, "rollout_vocab_size": 151936}
    )._build_mlite_config()

    assert config.impl_cfg["rollout_vocab_size"] == 151936


def test_vision_placeholder_mask_is_rejected(aligned_protocol) -> None:
    pytest.importorskip("vllm", reason="verl's vLLM rollout helpers import vLLM.")
    processor = SimpleNamespace(image_token_id=151655, video_token_id=151656)

    with pytest.raises(NotImplementedError, match=r"placeholder token ids \[151655, 151656\]"):
        _engine(impl=ALIGNED_IMPL, processor=processor)._build_mlite_config()


def test_lite_impl_accepts_vision_processor(transformer_engine_import_stub) -> None:
    transformer_engine_import_stub()
    processor = SimpleNamespace(image_token_id=151655, video_token_id=151656)

    config = _engine(impl="lite", processor=processor)._build_mlite_config()

    assert "rollout_vocab_size" not in config.impl_cfg


def test_missing_tokenizer_skips_protocol_lookup(monkeypatch) -> None:
    import verl_mlite.engine.mlite_engine as engine_module

    def unexpected_lookup(*_args, **_kwargs):
        raise AssertionError("protocol looked up without a tokenizer")

    monkeypatch.setattr(engine_module, "get_train_runtime_module", unexpected_lookup)
    engine = _engine(impl="lite")
    engine.model_config.tokenizer = None

    assert "rollout_vocab_size" not in engine._build_mlite_config().impl_cfg
