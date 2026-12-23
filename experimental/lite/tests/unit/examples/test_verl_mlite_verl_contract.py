# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The verl_mlite configs and engine module against the pinned VERL release."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

LITE_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = LITE_ROOT.parents[1]
VERL_EXAMPLE_ROOT = LITE_ROOT / "examples" / "verl"
if str(VERL_EXAMPLE_ROOT) not in sys.path:
    sys.path.insert(0, str(VERL_EXAMPLE_ROOT))

pytestmark = pytest.mark.optional


@pytest.fixture(autouse=True)
def _require_verl() -> None:
    pytest.importorskip("verl", reason="VERL is required for this optional example test.")


def _compose_ppo_trainer(*overrides: str):
    from hydra import compose, initialize_config_module

    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        return compose(
            config_name="ppo_trainer",
            overrides=[
                "hydra.searchpath=[pkg://verl_mlite.config]",
                "actor@actor_rollout_ref.actor=mlite_actor",
                "ref@actor_rollout_ref.ref=mlite_ref",
                "actor_rollout_ref.rollout.name=vllm",
                *overrides,
            ],
        )


def _ref_config(config):
    """Instantiate the ref like ActorRolloutRefWorker.init_model, which first renames its log_prob_* keys."""
    from omegaconf import open_dict
    from verl.utils.misc.config import omega_conf_to_dataclass

    ref = config.actor_rollout_ref.ref
    with open_dict(ref):
        ref.ppo_mini_batch_size = config.actor_rollout_ref.actor.ppo_mini_batch_size
        ref.ppo_micro_batch_size = ref.pop("log_prob_micro_batch_size", None)
        ref.ppo_micro_batch_size_per_gpu = ref.pop("log_prob_micro_batch_size_per_gpu", None)
        ref.use_dynamic_bsz = ref.pop("log_prob_use_dynamic_bsz", True)
        ref.ppo_max_token_len_per_gpu = ref.pop("log_prob_max_token_len_per_gpu", None)
    return omega_conf_to_dataclass(ref)


def test_actor_and_ref_configs_instantiate_with_mlite_engine() -> None:
    from verl.utils.misc.config import omega_conf_to_dataclass
    from verl_mlite.engine.config import MegatronLiteEngineConfig

    config = _compose_ppo_trainer(
        "actor_rollout_ref.actor.engine.impl=lite",
        "actor_rollout_ref.actor.engine.param_offload=True",
        "+actor_rollout_ref.actor.engine.impl_cfg.optimizer=fsdp2",
    )

    actor = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    ref = _ref_config(config)

    assert isinstance(actor.engine, MegatronLiteEngineConfig)
    assert isinstance(ref.engine, MegatronLiteEngineConfig)
    assert actor.engine.param_offload is True
    assert actor.engine.impl_cfg["optimizer"] == "fsdp2"
    assert ref.engine.forward_only is True
    assert ref.engine.impl == actor.engine.impl == "lite"


def test_disabled_qat_export_reads_as_no_qat_for_verl() -> None:
    from verl.utils.misc.config import omega_conf_to_dataclass
    from verl.workers.qat import dispatch_rollout_weight_quantizer

    config = _compose_ppo_trainer()
    actor = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    rollout = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)

    assert actor.engine.qat is None
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3_moe"), local_path="/tmp/qwen3-30b-a3b"
    )
    assert (
        dispatch_rollout_weight_quantizer(
            model_config=model_config,
            rollout_config=rollout,
            qat_config=getattr(actor.engine, "qat", None),
        )
        is None
    )


@pytest.mark.parametrize(
    ("qat", "expected"),
    [
        ({}, None),
        ({"enable": False, "mode": "mxfp4"}, None),
        ({"enable": True, "mode": "mxfp4"}, {"enable": True, "mode": "mxfp4"}),
    ],
)
def test_qat_export_config_is_none_unless_enabled(qat, expected) -> None:
    from verl_mlite.engine.config import MegatronLiteEngineConfig

    assert MegatronLiteEngineConfig(custom_backend_module=None, qat=qat).qat == expected


def test_engine_import_installs_no_runtime_patch() -> None:
    script = (
        "import sys\n"
        "import verl_mlite.engine.mlite_engine\n"
        "from verl.workers.rollout.vllm.utils.bucketed_weight_transfer import BucketedWeightSender\n"
        "assert not any(getattr(f, '_mlite_weight_sync_probe_finder', False) for f in sys.meta_path)\n"
        "assert not getattr(BucketedWeightSender, '_mlite_weight_prefetch_patch', False)\n"
    )
    pythonpath = [str(VERL_EXAMPLE_ROOT), str(LITE_ROOT), str(REPO_ROOT)]
    if os.environ.get("PYTHONPATH"):
        pythonpath.insert(0, os.environ["PYTHONPATH"])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(pythonpath),
        "VERL_MLITE_SKIP_RUNTIME_PATCHES": "1",
    }

    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr[-4000:]
