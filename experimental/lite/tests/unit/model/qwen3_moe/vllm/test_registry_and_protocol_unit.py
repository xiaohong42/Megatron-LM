# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Registration and protocol of the vLLM-aligned Qwen3MoE (``impl="vllm"``), on CPU.

The impl must reject what it does not reproduce with ``NotImplementedError``: every field of the
lite ``ImplConfig`` it inherits is classified here, with values it accepts and values it rejects,
so that a field the lite impl adds fails this test until it is classified.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import re
import sys
import types

import pytest
import torch

from megatron.lite.model import protocol_utils
from megatron.lite.model.qwen3_moe.config import Qwen3MoEConfig
from megatron.lite.model.registry import (
    TRAIN_RUNTIME_MODULES,
    get_train_runtime_module,
    resolve_model_type_from_hf,
    resolve_runtime_model_name,
)
from megatron.lite.runtime.contracts import OptimizerConfig, ParallelConfig

pytestmark = [pytest.mark.mlite]

LITE_PROTOCOL = "megatron.lite.model.qwen3_moe.lite.protocol"
VLLM_PROTOCOL = "megatron.lite.model.qwen3_moe.vllm.protocol"
VOCAB = 256

# config.json of Qwen3-30B-A3B
QWEN3_30B_A3B = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "decoder_sparse_step": 1,
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "intermediate_size": 6144,
    "max_position_embeddings": 40960,
    "max_window_layers": 48,
    "mlp_only_layers": [],
    "model_type": "qwen3_moe",
    "moe_intermediate_size": 768,
    "norm_topk_prob": True,
    "num_attention_heads": 32,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 48,
    "num_key_value_heads": 4,
    "output_router_logits": False,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 1000000.0,
    "router_aux_loss_coef": 0.001,
    "sliding_window": None,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.51.0",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 151936,
}

# Every ImplConfig field: values build_model accepts, and values it rejects with
# NotImplementedError naming the field.
FIELDS = {
    "parallel": (
        [ParallelConfig(), ParallelConfig(etp=1)],
        [
            ParallelConfig(tp=2),
            ParallelConfig(ep=2),
            ParallelConfig(etp=2),
            ParallelConfig(pp=2),
            ParallelConfig(vpp=2),
            ParallelConfig(cp=2),
            ParallelConfig(pp_layout="E,t|t,L"),
        ],
    ),
    "optimizer": (["dist_opt", "fsdp2", None], []),
    "recompute": ([[]], [["moe"], ["moe_act"]]),
    "offload": ([[]], [["experts"]]),
    "use_deepep": ([False], [True]),
    "use_thd": ([True], [False]),
    # log-probs are always computed chunk by chunk, without the full logits
    "cross_entropy_fusion": ([False, True], []),
    # Qwen3MoE trains without the auxiliary loss, as in the lite impl
    "router_aux_loss_coef": ([None, 0.0, 0.001], []),
    "router_bias_rate": ([0.0], [0.001]),
    "optimizer_config": ([None, OptimizerConfig(lr=1e-6)], []),
    "mtp_enable": ([False], [True]),
    # read only with mtp_enable
    "mtp_enable_train": ([False, True], []),
    "mtp_detach_encoder": ([False, True], []),
    "mtp_loss_scaling_factor": ([0.1, 0.3], []),
    "mtp_use_repeated_layer": ([None, True], []),
    "deterministic": ([True, False], []),
    "lora": ([None, {"rank": 0}, {"enabled": False, "rank": 8}], [{"rank": 8}]),
    # the other backends only select Transformer Engine's attention
    "attention_backend_override": ([None, "flash", "auto"], ["magi"]),
    "qat": ([None, {"enabled": False, "format": "mxfp4"}], [{"enabled": True, "format": "mxfp4"}]),
    "rollout_vocab_size": ([None, 1, VOCAB - 1, VOCAB], []),
    "runtime_plugins": (
        [{}, {"dynamic_context_parallel": None}],
        [{"dynamic_context_parallel": {"enabled": True}}],
    ),
}
VALUE_ERRORS = {"optimizer": ["adam"], "rollout_vocab_size": [0, -1, VOCAB + 1]}


@pytest.fixture
def protocol(transformer_engine_import_stub):
    transformer_engine_import_stub()
    return importlib.import_module(VLLM_PROTOCOL)


def _model_config() -> Qwen3MoEConfig:
    return Qwen3MoEConfig(
        num_hidden_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=VOCAB,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        max_position_embeddings=128,
        layer_types=["full_attention"] * 2,
    )


def test_registry_resolves_the_vllm_impl():
    assert resolve_runtime_model_name("qwen3", "vllm") == "qwen3_vllm"
    assert resolve_runtime_model_name("qwen3_moe", "vllm") == "qwen3_moe_vllm"
    assert TRAIN_RUNTIME_MODULES["qwen3_vllm"] == VLLM_PROTOCOL
    assert TRAIN_RUNTIME_MODULES["qwen3_moe_vllm"] == VLLM_PROTOCOL
    # lite stays the first impl, which also owns the bare names
    assert resolve_runtime_model_name("qwen3", "lite") == "qwen3"
    assert resolve_runtime_model_name("qwen3_moe", "lite") == "qwen3_moe"
    assert TRAIN_RUNTIME_MODULES["qwen3"] == TRAIN_RUNTIME_MODULES["qwen3_moe"] == LITE_PROTOCOL
    assert resolve_model_type_from_hf({"model_type": "qwen3_moe"}) == "qwen3"


def test_protocol_reuses_the_lite_checkpoint_and_thd_unpacking(protocol):
    lite = importlib.import_module(LITE_PROTOCOL)
    assert get_train_runtime_module("qwen3_moe_vllm") is protocol
    assert all(hasattr(protocol, name) for name in protocol.__all__)
    assert issubclass(protocol.ImplConfig, lite.ImplConfig)
    assert protocol.load_hf_weights is lite.load_hf_weights
    assert protocol.export_hf_weights is lite.export_hf_weights
    assert protocol.vocab_size is lite.vocab_size
    assert protocol.PLACEMENT_FN is lite.PLACEMENT_FN
    assert protocol.EXPERT_CLASSIFIER is lite.EXPERT_CLASSIFIER
    assert protocol.unpack_forward_output is protocol_utils.unpack_thd_forward_output


def test_save_hf_weights_delegates_every_argument(protocol, monkeypatch):
    checkpoint = importlib.import_module("megatron.lite.model.qwen3_moe.lite.checkpoint")
    calls = []
    monkeypatch.setattr(checkpoint, "save_hf_weights", lambda *a, **k: calls.append((a, k)))
    chunks, model_cfg, ps = object(), object(), object()
    protocol.save_hf_weights(chunks, "/tmp/hf-save", model_cfg, ps, export_dtype="bfloat16")
    assert calls == [((chunks, "/tmp/hf-save", model_cfg, ps), {"export_dtype": "bfloat16"})]


def test_every_impl_config_field_is_classified(protocol):
    lite = importlib.import_module(LITE_PROTOCOL)
    lite_fields = {f.name for f in dataclasses.fields(lite.ImplConfig)}
    fields = {f.name for f in dataclasses.fields(protocol.ImplConfig) if f.init}
    assert fields == lite_fields | {"rollout_vocab_size", "runtime_plugins"}
    assert set(FIELDS) == fields
    assert set(VALUE_ERRORS) <= fields


def test_impl_config_declares_the_rollout_fields(protocol):
    impl_cfg = protocol.ImplConfig()
    assert impl_cfg.rollout_vocab_size is None and impl_cfg.runtime_plugins == {}


def test_runtime_hands_the_declared_keys_to_impl_config(protocol):
    from megatron.lite.runtime.backends.mlite.config import MegatronLiteConfig
    from megatron.lite.runtime.backends.mlite.runtime import _build_impl_cfg

    rt_cfg = MegatronLiteConfig(
        model_name="qwen3_moe",
        impl="vllm",
        impl_cfg={
            "use_thd": True,
            "optimizer": None,
            "rollout_vocab_size": 151669,
            "runtime_plugins": {},
            "not_a_field": 1,
        },
    )
    impl_cfg = _build_impl_cfg(protocol, rt_cfg)
    assert isinstance(impl_cfg, protocol.ImplConfig)
    assert impl_cfg.rollout_vocab_size == 151669 and impl_cfg.runtime_plugins == {}
    assert impl_cfg.use_thd and impl_cfg.optimizer is None
    assert impl_cfg.attention_backend_override == "flash"


def _accepted():
    return [(name, value) for name, (accepted, _) in FIELDS.items() for value in accepted]


def _rejected():
    return [(name, value) for name, (_, rejected) in FIELDS.items() for value in rejected]


@pytest.mark.parametrize(("name", "value"), _accepted())
def test_supported_impl_config(protocol, name, value):
    impl_cfg = dataclasses.replace(protocol.ImplConfig(use_thd=True), **{name: value})
    protocol._check_supported(_model_config(), impl_cfg)


@pytest.mark.parametrize(("name", "value"), _rejected())
def test_unsupported_impl_config(protocol, name, value):
    impl_cfg = dataclasses.replace(protocol.ImplConfig(use_thd=True), **{name: value})
    expected = "pp_layout" if getattr(value, "pp_layout", None) else name
    with pytest.raises(NotImplementedError, match=re.escape(expected)):
        protocol._check_supported(_model_config(), impl_cfg)


@pytest.mark.parametrize(
    ("name", "value"), [(name, value) for name, values in VALUE_ERRORS.items() for value in values]
)
def test_invalid_impl_config(protocol, name, value):
    impl_cfg = dataclasses.replace(protocol.ImplConfig(use_thd=True), **{name: value})
    with pytest.raises(ValueError, match=name):
        protocol._check_supported(_model_config(), impl_cfg)


def test_unsupported_impl_config_lists_every_reason(protocol):
    impl_cfg = protocol.ImplConfig(use_thd=False, recompute=["moe"], mtp_enable=True)
    with pytest.raises(NotImplementedError) as error:
        protocol._check_supported(_model_config(), impl_cfg)
    for reason in ("use_thd", "recompute", "mtp_enable"):
        assert reason in str(error.value)


def _install_vllm_envs(monkeypatch, batch_invariant: bool) -> None:
    modules = {
        "vllm": {},
        "vllm.envs": {"VLLM_BATCH_INVARIANT": batch_invariant},
        "vllm.v1": {},
        "vllm.v1.attention": {},
        "vllm.v1.attention.ops": {},
        "vllm.v1.attention.ops.triton_unified_attention": {"is_batch_invariant": batch_invariant},
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__path__ = []
        for attr, value in attrs.items():
            setattr(module, attr, value)
        monkeypatch.setitem(sys.modules, name, module)
    for name in modules:
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, sys.modules[name])


def _must_not_run(*_args):
    raise AssertionError("build_model went past a failed check")


def test_build_model_checks_the_config_first(protocol, monkeypatch):
    monkeypatch.setattr(protocol, "require_batch_invariant_vllm", _must_not_run)
    monkeypatch.setattr(protocol, "init_parallel", _must_not_run)
    with pytest.raises(NotImplementedError, match="use_thd"):
        protocol.build_model(_model_config(), impl_cfg=protocol.ImplConfig())


def test_build_model_needs_batch_invariant_vllm(protocol, monkeypatch):
    _install_vllm_envs(monkeypatch, batch_invariant=False)
    monkeypatch.setattr(protocol, "init_parallel", _must_not_run)
    with pytest.raises(RuntimeError, match="VLLM_BATCH_INVARIANT=1"):
        protocol.build_model(_model_config(), impl_cfg=protocol.ImplConfig(use_thd=True))


def test_build_model_for_fsdp2_defers_the_parameters(protocol, monkeypatch):
    from megatron.lite.primitive.parallel import ParallelState

    _install_vllm_envs(monkeypatch, batch_invariant=True)
    monkeypatch.setattr(protocol, "init_parallel", lambda parallel: ParallelState())
    model_cfg = _model_config()
    model_cfg.num_nextn_predict_layers = 1
    impl_cfg = protocol.ImplConfig(use_thd=True, optimizer="fsdp2", rollout_vocab_size=VOCAB - 3)
    bundle = protocol.build_model(model_cfg, impl_cfg=impl_cfg)
    (chunk,) = bundle.chunks
    assert isinstance(chunk, protocol.Qwen3MoEModel)
    assert chunk._mlite_meta_init and chunk.rollout_vocab_size == VOCAB - 3
    assert all(p.is_meta and p.dtype == torch.bfloat16 for p in chunk.parameters())
    assert bundle.optimizer is None and bundle.finalize_grads is None
    assert bundle.forward_step is protocol._forward_step
    assert bundle.extras["optimizer_backend"] == "fsdp2"
    assert callable(bundle.extras["post_model_load_hook"])
    assert bundle.extras["model_cfg"] is model_cfg and model_cfg.num_nextn_predict_layers == 0


_ABSENT = object()


def _hf_config(**changes):
    """Qwen3-30B-A3B's config with ``changes``; a key changed to ``_ABSENT`` is removed."""
    hf = dict(QWEN3_30B_A3B, **changes)
    return {key: value for key, value in hf.items() if value is not _ABSENT}


def test_build_model_config_reads_qwen3_30b_a3b(protocol, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(QWEN3_30B_A3B))
    for source in (tmp_path, str(tmp_path / "config.json"), QWEN3_30B_A3B):
        cfg = protocol.build_model_config(source)
        assert (cfg.num_hidden_layers, cfg.hidden_size, cfg.head_dim) == (48, 2048, 128)
        assert (cfg.num_attention_heads, cfg.num_key_value_heads) == (32, 4)
        assert (cfg.num_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size) == (
            128,
            8,
            768,
        )
        assert (cfg.vocab_size, cfg.max_position_embeddings, cfg.rope_theta) == (151936, 40960, 1e6)
    assert protocol.build_model_config(QWEN3_30B_A3B, vocab_size=1024).vocab_size == 1024


def test_build_model_config_reads_the_rope_parameters_form(protocol):
    hf = _hf_config(
        rope_scaling=_ABSENT,
        rope_theta=_ABSENT,
        rope_parameters={"rope_theta": 5e5, "rope_type": "default"},
    )
    assert protocol.build_model_config(hf).rope_theta == 5e5


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"model_type": "qwen2_moe"}, "model_type"),
        ({"norm_topk_prob": False}, "norm_topk_prob"),
        ({"norm_topk_prob": _ABSENT}, "norm_topk_prob"),
        ({"decoder_sparse_step": 2}, "decoder_sparse_step"),
        ({"mlp_only_layers": [3]}, "mlp_only_layers"),
        ({"shared_expert_intermediate_size": 4096}, "shared expert"),
        ({"attention_bias": True}, "attention bias"),
        ({"tie_word_embeddings": True}, "embedding"),
        ({"use_sliding_window": True}, "sliding window"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "rotary"),
        ({"rope_scaling": {"type": "linear", "factor": 2.0}}, "rotary"),
        ({"rope_parameters": {"rope_theta": 1e6, "rope_type": "dynamic"}}, "rotary"),
        ({"rope_parameters": {"rope_theta": 1e6, "partial_rotary_factor": 0.5}}, "rotary"),
        ({"partial_rotary_factor": 0.5}, "rotary"),
        ({"vocab_size": 151930}, "divisible by 128"),
    ],
)
def test_build_model_config_rejects_what_vllm_runs_differently(protocol, changes, reason):
    with pytest.raises(NotImplementedError, match=reason):
        protocol.build_model_config(_hf_config(**changes))


def test_build_model_config_checks_the_overridden_vocabulary(protocol):
    with pytest.raises(NotImplementedError, match="not 1000"):
        protocol.build_model_config(QWEN3_30B_A3B, vocab_size=1000)
