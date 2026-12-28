# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Zero mismatch end to end, at a small scale: the vLLM-aligned Qwen3MoE computes the log-probs a
vLLM rollout returned for the tokens it sampled, bit for bit.

A small random Qwen3MoE is written as an HF checkpoint through the protocol's weight export (the
one that syncs the rollout's weights). vLLM's offline engine samples responses to random prompts,
with the FP32 log-prob of every sampled token. The model, loaded from the same checkpoint through
the protocol, scores the prompts and responses packed into one micro-batch: every response token's
log-prob must be the rollout's, bit for bit.

The engine runs eagerly, so that it runs the rotary embedding kernel the trainer runs (compiled,
vLLM may generate its own, see ``docs/vllm_aligned.md``), with Triton attention, and samples from
the whole vocabulary. vLLM is an optional dependency, imported with ``VLLM_BATCH_INVARIANT=1``.
"""

from __future__ import annotations

import gc
import importlib
import json
import os

os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
# the engine runs in this process, which has initialized CUDA already
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
# vLLM's ROCm default (4 GiB, in KB), which it sets too late for a process that has initialized HIP:
# after a pinned host copy, HIP fails to create the large physical chunks of vLLM's KV cache
os.environ.setdefault("GPU_PINNED_MIN_XFER_SIZE", str(4 * 1024 * 1024))

import pytest  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from megatron.lite.model.qwen3_moe.vllm.model import Qwen3MoEModel  # noqa: E402
from megatron.lite.primitive.ops.vllm_aligned import require_batch_invariant_vllm  # noqa: E402
from megatron.lite.primitive.parallel import ParallelState  # noqa: E402
from megatron.lite.runtime.contracts.data import PackedBatch  # noqa: E402

pytestmark = [pytest.mark.mlite, pytest.mark.smoke, pytest.mark.gpus(1), pytest.mark.optional]

HF_CONFIG = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "model_type": "qwen3_moe",
    "hidden_size": 512,
    "intermediate_size": 1024,
    "moe_intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    # vLLM's top-k softmax kernel takes a power of two experts
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "norm_topk_prob": True,
    "decoder_sparse_step": 1,
    "mlp_only_layers": [],
    "vocab_size": 4096,
    "max_position_embeddings": 4096,
    "rope_theta": 1000000.0,
    "rope_scaling": None,
    "rms_norm_eps": 1e-06,
    "hidden_act": "silu",
    "attention_bias": False,
    "tie_word_embeddings": False,
    "use_sliding_window": False,
    "torch_dtype": "bfloat16",
}
PROMPT_LENS = [1, 7, 33, 120]
MAX_TOKENS = 48


@pytest.fixture(scope="module")
def protocol():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    pytest.importorskip("vllm")
    try:
        require_batch_invariant_vllm()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    # the protocol imports the lite impl's, which imports Transformer Engine
    pytest.importorskip("transformer_engine.pytorch")
    return importlib.import_module("megatron.lite.model.qwen3_moe.vllm.protocol")


def _write_checkpoint(protocol, path) -> None:
    cfg = protocol.build_model_config(HF_CONFIG)
    torch.manual_seed(0)
    with torch.device("cuda"):
        model = Qwen3MoEModel(cfg, ParallelState())
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.add_(0.1 * torch.randn_like(param))
    weights = {
        name: tensor.contiguous().cpu()
        for name, tensor in protocol.export_hf_weights([model], cfg, ParallelState())
    }
    save_file(weights, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(HF_CONFIG))


def _rollout(path, prompts):
    """The sampled responses, and the FP32 log-prob vLLM returned for each of their tokens."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=str(path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enforce_eager=True,
        attention_config={"backend": "TRITON_ATTN"},
        gpu_memory_utilization=0.2,
        max_model_len=1024,
        seed=0,
    )
    params = [
        SamplingParams(
            temperature=1.0,
            max_tokens=MAX_TOKENS,
            logprobs=0,
            seed=seed,
            ignore_eos=True,
            detokenize=False,
        )
        for seed in range(len(prompts))
    ]
    outputs = llm.generate(
        [TokensPrompt(prompt_token_ids=p) for p in prompts], params, use_tqdm=False
    )
    responses, log_probs = [], []
    for prompt, output in zip(prompts, outputs, strict=True):
        assert list(output.prompt_token_ids) == prompt
        completion = output.outputs[0]
        ids = list(completion.token_ids)
        responses.append(ids)
        log_probs.append([completion.logprobs[i][token].logprob for i, token in enumerate(ids)])
    del llm, outputs
    gc.collect()
    torch.cuda.empty_cache()
    return responses, log_probs


def test_training_log_probs_are_the_rollouts(protocol, tmp_path):
    _write_checkpoint(protocol, tmp_path)
    gen = torch.Generator().manual_seed(1)
    vocab = HF_CONFIG["vocab_size"]
    prompts = [torch.randint(0, vocab, (n,), generator=gen).tolist() for n in PROMPT_LENS]
    responses, rollout = _rollout(tmp_path, prompts)

    cfg = protocol.build_model_config(tmp_path)
    with torch.device("cuda"):
        model = Qwen3MoEModel(cfg, ParallelState())
    protocol.load_hf_weights(model, str(tmp_path), cfg, ParallelState())
    sequences = [torch.tensor(p + r, device="cuda") for p, r in zip(prompts, responses)]
    input_ids = torch.cat(sequences)
    batch = PackedBatch(
        input_ids=input_ids,
        labels=input_ids.clone(),
        seq_lens=torch.tensor([len(s) for s in sequences], device="cuda"),
    )
    with torch.no_grad():
        out = protocol._forward_step(model, batch)
    trained = protocol.unpack_forward_output(model, batch, out["log_probs"]).unbind()

    mismatches, total = 0, 0
    for prompt, response, sampled, scores in zip(prompts, responses, rollout, trained):
        # the log-prob of response token j comes from position len(prompt) + j - 1
        got = scores[len(prompt) - 1 : len(prompt) - 1 + len(response)].cpu()
        want = torch.tensor(sampled, dtype=torch.float32)
        mismatches += int((got.view(torch.int32) != want.view(torch.int32)).sum())
        total += len(response)
    print(f"[qwen3-moe-vllm] rollout parity: {mismatches} of {total} log-probs differ")
    assert total == len(PROMPT_LENS) * MAX_TOKENS
    assert mismatches == 0, f"{mismatches} of {total} response log-probs differ from the rollout's"
