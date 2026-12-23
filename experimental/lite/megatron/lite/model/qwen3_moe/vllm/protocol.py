# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Qwen3MoE vLLM-aligned impl — model protocol for Megatron Lite runtime.

Builds :class:`~megatron.lite.model.qwen3_moe.vllm.model.Qwen3MoEModel`, whose log-probs are
bitwise equal to those of a vLLM rollout run with ``VLLM_BATCH_INVARIANT=1``. The model has the lite
impl's parameters, so HF weight import and export, distributed checkpoints and both optimizers are
the lite impl's. What the model does not reproduce raises ``NotImplementedError`` when it is built
or run; see ``docs/vllm_aligned.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from megatron.lite.model.protocol_utils import add_loss_context_kwargs, pack_thd_forward_kwargs
from megatron.lite.model.protocol_utils import unpack_thd_forward_output as unpack_forward_output
from megatron.lite.model.qwen3_moe.common import is_expert_param
from megatron.lite.model.qwen3_moe.config import Qwen3MoEConfig
from megatron.lite.model.qwen3_moe.lite import protocol as lite_protocol
from megatron.lite.model.qwen3_moe.lite.checkpoint import EXPERT_CLASSIFIER, PLACEMENT_FN
from megatron.lite.model.qwen3_moe.lite.protocol import export_hf_weights as export_hf_weights
from megatron.lite.model.qwen3_moe.lite.protocol import load_hf_weights as load_hf_weights
from megatron.lite.model.qwen3_moe.lite.protocol import vocab_size as vocab_size
from megatron.lite.model.qwen3_moe.vllm.model import Qwen3MoEModel, TransformerLayer
from megatron.lite.primitive.bundle import ModelBundle
from megatron.lite.primitive.config import load_hf_config_dict
from megatron.lite.primitive.modules.lora import normalize_lora_config
from megatron.lite.primitive.ops.vllm_aligned import require_batch_invariant_vllm
from megatron.lite.primitive.parallel import ParallelState, init_parallel
from megatron.lite.primitive.quantization import normalize_qat_spec
from megatron.lite.runtime.contracts.data import PackedBatch

__all__ = [
    "EXPERT_CLASSIFIER",
    "ImplConfig",
    "PLACEMENT_FN",
    "build_model",
    "build_model_config",
    "export_hf_weights",
    "load_hf_weights",
    "save_hf_weights",
    "unpack_forward_output",
    "vocab_size",
]


@dataclass(frozen=True)
class ImplConfig(lite_protocol.ImplConfig):
    """The lite impl's knobs, and the vLLM rollout this impl reproduces.

    ``rollout_vocab_size``: the rollout samples from the token ids below it (verl's vLLM rollout
    masks the logits from ``len(tokenizer)`` on); None for the whole vocabulary.
    ``runtime_plugins``: declared so that a plugin the impl does not support is rejected.
    """

    rollout_vocab_size: int | None = None
    runtime_plugins: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Required: build_model_config
# ---------------------------------------------------------------------------


def _default_full_rope(hf: dict[str, Any]) -> bool:
    for key in ("rope_scaling", "rope_parameters"):
        rope = hf.get(key) or {}
        if rope.get("rope_type", rope.get("type", "default")) != "default":
            return False
        if rope.get("partial_rotary_factor", 1.0) != 1.0:
            return False
    return hf.get("partial_rotary_factor", 1.0) == 1.0


def _unsupported_hf_config(hf: dict[str, Any], cfg: Qwen3MoEConfig) -> list[str]:
    # absent keys take the defaults of transformers' Qwen3MoeConfig, with which vLLM reads them
    every_layer_moe = hf.get("decoder_sparse_step", 1) == 1 and not hf.get("mlp_only_layers")
    vocab = cfg.vocab_size
    requirements = {
        "model_type 'qwen3_moe'": hf.get("model_type") == "qwen3_moe",
        "top-k weights renormalized (norm_topk_prob)": bool(hf.get("norm_topk_prob", False)),
        "MoE in every layer (decoder_sparse_step 1, no mlp_only_layers)": every_layer_moe,
        "no shared expert": not hf.get("shared_expert_intermediate_size"),
        "no attention bias": not hf.get("attention_bias", False),
        "separate embedding and output weights": not hf.get("tie_word_embeddings", False),
        "no sliding window attention": not hf.get("use_sliding_window", False),
        "SiLU experts (hidden_act 'silu')": hf.get("hidden_act", "silu") == "silu",
        "the default rotary embedding of whole heads": _default_full_rope(hf),
        # lite pads the vocabulary to a multiple of 128, and the parameters must have the
        # rollout's rows
        f"a vocabulary size divisible by 128, not {vocab}": vocab % 128 == 0,
    }
    return [name for name, ok in requirements.items() if not ok]


def build_model_config(source: str | Path | dict, **overrides) -> Qwen3MoEConfig:
    """Build the Qwen3MoE architecture config from an HF source, which this impl must support."""
    hf = dict(source) if isinstance(source, dict) else load_hf_config_dict(str(source))
    cfg = lite_protocol.build_model_config(hf, **overrides)
    missing = _unsupported_hf_config(hf, cfg)
    if missing:
        raise NotImplementedError(f"Qwen3MoE impl='vllm' requires {'; '.join(missing)}")
    return cfg


# ---------------------------------------------------------------------------
# Required: build_model
# ---------------------------------------------------------------------------


def _unsupported_impl_config(impl_cfg: ImplConfig) -> list[str]:
    p = impl_cfg.parallel
    data_parallel_only = (p.tp, p.ep, p.pp, p.vpp, p.cp) == (1, 1, 1, 1, 1) and p.etp in (None, 1)
    magi = impl_cfg.attention_backend_override == "magi"
    requirements = {
        "data parallelism only (tp, ep, etp, pp, vpp, cp of 1)": data_parallel_only,
        "no custom pipeline layout (pp_layout)": p.pp_layout is None,
        "packed sequences (use_thd=True)": impl_cfg.use_thd,
        "no activation recomputation (recompute)": not impl_cfg.recompute,
        "no activation offloading (offload)": not impl_cfg.offload,
        "no DeepEP token dispatch (use_deepep)": not impl_cfg.use_deepep,
        "no expert-bias balancing (router_bias_rate 0)": impl_cfg.router_bias_rate == 0,
        "no multi-token prediction (mtp_enable)": not impl_cfg.mtp_enable,
        "no LoRA (lora)": not normalize_lora_config(impl_cfg.lora).enabled,
        "no quantization-aware training (qat)": not normalize_qat_spec(impl_cfg.qat).enabled,
        "no MagiAttention (attention_backend_override 'magi')": not magi,
        "no runtime plugins (runtime_plugins)": not any(impl_cfg.runtime_plugins.values()),
    }
    return [name for name, ok in requirements.items() if not ok]


def _check_supported(model_cfg: Qwen3MoEConfig, impl_cfg: ImplConfig) -> None:
    missing = _unsupported_impl_config(impl_cfg)
    if missing:
        raise NotImplementedError(f"Qwen3MoE impl='vllm' requires {'; '.join(missing)}")
    if impl_cfg.optimizer not in ("dist_opt", "fsdp2", None):
        raise ValueError(f"Unknown qwen3_moe vllm optimizer: {impl_cfg.optimizer!r}.")
    rollout_vocab_size = impl_cfg.rollout_vocab_size
    if rollout_vocab_size is not None and not 0 < rollout_vocab_size <= model_cfg.vocab_size:
        raise ValueError(
            f"rollout_vocab_size={rollout_vocab_size} is not in [1, {model_cfg.vocab_size}]"
        )


def _forward_step(model: nn.Module, batch: PackedBatch) -> dict:
    kwargs = pack_thd_forward_kwargs(model, batch)
    add_loss_context_kwargs(kwargs, include_return_log_probs=True)
    return model(**kwargs)


def build_model(model_cfg: Qwen3MoEConfig, *, impl_cfg: ImplConfig) -> ModelBundle:
    """Build the vLLM-aligned Qwen3MoE, its parallel state and optimizer.

    The training process must have imported vLLM with ``VLLM_BATCH_INVARIANT=1``. The parameters
    are built in BF16 on the GPU, or on the meta device for FSDP2, which materializes them.
    """
    _check_supported(model_cfg, impl_cfg)
    require_batch_invariant_vllm()
    # without MTP, the lite weight spec must not map a checkpoint's MTP layers
    model_cfg.num_nextn_predict_layers = 0

    ps = init_parallel(impl_cfg.parallel)
    meta_init = impl_cfg.optimizer == "fsdp2"
    with torch.device("meta" if meta_init else "cuda"):
        chunk = Qwen3MoEModel(model_cfg, ps, rollout_vocab_size=impl_cfg.rollout_vocab_size)
    chunk._mlite_meta_init = meta_init
    chunks = [chunk]

    optimizer = None
    finalize_grads = None
    post_model_load_hook = None
    if impl_cfg.optimizer == "dist_opt":
        from megatron.lite.primitive.ckpt import attach_model_sharded_state_dict
        from megatron.lite.primitive.optimizers.megatron_wrap import (
            build_dist_opt_training_optimizer,
        )

        # wraps the chunks in Megatron-Core's DDP in place
        optimizer, finalize_grads = build_dist_opt_training_optimizer(
            chunks,
            model_cfg=model_cfg,
            impl_cfg=impl_cfg,
            ps=ps,
            model_name="qwen3_moe",
            is_expert=is_expert_param,
            deterministic=impl_cfg.deterministic,
        )
        attach_model_sharded_state_dict(
            chunks, ps, get_placements=PLACEMENT_FN, is_expert=is_expert_param
        )
        optimizer_backend = "dist_opt"
    elif impl_cfg.optimizer == "fsdp2":
        optimizer_backend = "fsdp2"

        def _post_model_load_hook():
            from megatron.lite.primitive.optimizers.fsdp2 import build_fsdp2_training_optimizer

            return {
                "optimizer": build_fsdp2_training_optimizer(
                    chunks,
                    impl_cfg.optimizer_config,
                    ps,
                    unit_modules=(TransformerLayer,),
                    expert_classifier=is_expert_param,
                    deterministic=impl_cfg.deterministic,
                    vpp=impl_cfg.parallel.vpp,
                    leaf_module_names=(),
                )
            }

        post_model_load_hook = _post_model_load_hook
    else:
        optimizer_backend = "none"

    return ModelBundle(
        chunks=chunks,
        parallel_state=ps,
        optimizer=optimizer,
        finalize_grads=finalize_grads,
        forward_step=_forward_step,
        extras={
            "model_cfg": model_cfg,
            "optimizer_backend": optimizer_backend,
            "post_model_load_hook": post_model_load_hook,
        },
    )


# ---------------------------------------------------------------------------
# Optional: save_hf_weights (load_hf_weights, export_hf_weights and vocab_size are the lite impl's)
# ---------------------------------------------------------------------------


def save_hf_weights(
    chunks: list[nn.Module], path: str, model_cfg: Qwen3MoEConfig, ps: ParallelState, **kwargs
) -> None:
    lite_protocol.save_hf_weights(chunks, path, model_cfg, ps, **kwargs)
