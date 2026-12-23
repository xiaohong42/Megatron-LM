# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Training operators whose forward is bitwise equal to a vLLM rollout's.

Their forward runs the kernels vLLM runs under ``VLLM_BATCH_INVARIANT=1``, through
:mod:`.kernels`, the only module that calls vLLM; their backward is the gradient of the same math
in PyTorch (:mod:`.references`, and :mod:`.moe` for the routed experts). A model built from them
computes log-probs bitwise equal to the rollout's, whatever the batch composition. Importing this
package does not import vLLM.
"""

from megatron.lite.primitive.ops.vllm_aligned.kernels import require_batch_invariant_vllm
from megatron.lite.primitive.ops.vllm_aligned.ops import (
    PackedSequences,
    add_rms_norm,
    attention,
    fused_moe,
    linear,
    rms_norm,
    rope_cos_sin_cache,
    rotary_embedding,
    token_logprobs,
    topk_softmax,
)

__all__ = [
    "PackedSequences",
    "add_rms_norm",
    "attention",
    "fused_moe",
    "linear",
    "require_batch_invariant_vllm",
    "rms_norm",
    "rope_cos_sin_cache",
    "rotary_embedding",
    "token_logprobs",
    "topk_softmax",
]
