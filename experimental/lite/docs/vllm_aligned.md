# vLLM-aligned Qwen3 MoE (`impl="vllm"`)

`qwen3_moe` has a second implementation, `impl="vllm"`, whose log-probs are
bitwise equal to those of a [vLLM](https://github.com/vllm-project/vllm)
rollout of the same weights: for RL, the training process recomputes exactly
the log-probs the rollout sampled with (zero mismatch), for every batch
composition and packing.

Every forward step is vLLM's kernel for the same step under
`VLLM_BATCH_INVARIANT=1`, called through
`megatron.lite.primitive.ops.vllm_aligned`: the batch-invariant matmul for every
projection, the router and the LM head, batch-invariant RMSNorm and fused
add + RMSNorm, the rotary embedding kernel with vLLM's rotary table, Triton
unified attention over a paged KV cache, the router top-k, the Triton fused
MoE, and vLLM's sampler kernel for the log-probs. The steps follow vLLM's
`Qwen3MoeForCausalLM`: the residual stream is added inside the next RMSNorm,
the logits are BF16, the log-softmax is float32. The backward is that of the
same math in PyTorch, in closed form or recomputed; it is neither batch
invariant nor bitwise equal to the lite implementation's. On ROCm the attention
backward runs AITER's varlen flash attention and the MoE backward Primus-Turbo's
grouped GEMMs when they are installed.

The model has the lite implementation's parameters (names, shapes, order and
buffers) but builds no Transformer Engine module. Checkpoints, HF import and
export, the rollout weight sync, and the `dist_opt` and `fsdp2` optimizers are
those of `impl="lite"`, on the same parameter names.

```python
from megatron.lite.runtime import MegatronLiteConfig, RuntimeConfig, create_runtime

hf_path = "/models/Qwen3-30B-A3B"
backend_cfg = MegatronLiteConfig(
    model_name="qwen3_moe",
    impl="vllm",
    hf_path=hf_path,
    impl_cfg={"use_thd": True, "optimizer": "dist_opt", "rollout_vocab_size": 151669},
)
runtime = create_runtime(RuntimeConfig(backend="mlite", hf_path=hf_path, backend_cfg=backend_cfg))
handle = runtime.build_model()
```

`rollout_vocab_size` is the number of leading token ids the rollout samples
from: verl's vLLM rollout sets the logits of every id from `len(tokenizer)` on
to -inf, so the trainer masks the same columns. The default, `None`, keeps the
whole vocabulary.

## The rollout and the training process

Both must run the same vLLM build, with the same kernels:

- `VLLM_BATCH_INVARIANT=1` in every process, set before vLLM is first
  imported. `build_model` raises otherwise.
- The rollout uses the Triton attention backend (`TRITON_ATTN`).
- The rollout runs the RMSNorm and rotary embedding kernels the trainer calls,
  vLLM's custom ops. A compiled rollout runs them when its compilation config
  enables them: `compilation_config={"custom_ops": ["+rms_norm",
  "+rotary_embedding"]}`.
- On ROCm with `VLLM_ROCM_USE_AITER=1`, set `VLLM_ROCM_USE_AITER_MOE=0`: the
  router top-k then runs vLLM's own kernel in both processes, which does not
  depend on the batch, rather than AITER's, which changes with the number of
  tokens.

The vLLM functions called are internal to vLLM; all of them are in
`primitive/ops/vllm_aligned/kernels.py`.

## Supported scope

The initial scope is BF16 Qwen3-MoE training and log-prob scoring with packed
THD batches, data parallelism through `dist_opt` or `fsdp2`, temperature 1, and
the HF configurations vLLM runs as Qwen3-MoE without shared experts:
`model_type="qwen3_moe"`, `norm_topk_prob=True`, MoE in every layer, no
attention bias, untied embeddings, no sliding window, SiLU, the default rotary
embedding of whole heads, and a vocabulary of a multiple of 128 tokens.

Rejected with `NotImplementedError`: tensor, expert, pipeline, virtual
pipeline and context parallelism; custom pipeline layouts; unpacked batches
(`use_thd=False`); activation recomputation and offloading; DeepEP; expert-bias
balancing; MTP; LoRA; QAT; MagiAttention; runtime plugins such as dynamic
context parallelism; temperatures other than 1; the entropy's gradient (the
entropy is computed without one); and outputs other than log-probs. Router
replay (R3) is not available: the model has no replayable router, so the
runtime refuses it.

Accepted and ignored: `cross_entropy_fusion` (the log-probs are always computed
chunk by chunk, without the full logits), `router_aux_loss_coef` (no auxiliary
loss, as in the lite implementation), the Transformer Engine attention
backends, and the MTP knobs when MTP is off.

## Tests

The CPU tests run with vLLM's kernels replaced by PyTorch references: the
parameter layout against the lite model and its weight spec, the protocol's
checks, and the log-probs and every parameter's gradient against float64
autograd of an independent implementation of vLLM's Qwen3-MoE.

```bash
experimental/lite/tests/run_tests.sh \
  experimental/lite/tests/unit/primitive/test_visible_vjp_unit.py \
  experimental/lite/tests/unit/primitive/test_vllm_aligned_ops_unit.py \
  experimental/lite/tests/unit/model/qwen3_moe/vllm/test_registry_and_protocol_unit.py \
  experimental/lite/tests/unit/model/qwen3_moe/vllm/test_model_unit.py
```

The GPU tests need vLLM and are optional: the operators at the shapes of
Qwen3-30B-A3B against float64 with fixed tolerances and bitwise batch
invariance (`unit/primitive/test_vllm_aligned_ops_gpu.py`); the model's packing
invariance, its equal log-probs with and without gradients, and a layer's
gradients against float64 (`unit/model/qwen3_moe/vllm/test_model_gpu.py`); and
the log-probs of a small model against those a vLLM engine returned for its own
samples, bit for bit (`smoke/model/qwen3_moe/vllm/test_rollout_parity_smoke.py`).

```bash
experimental/lite/tests/run_tests.sh \
  experimental/lite/tests/unit/primitive/test_vllm_aligned_ops_gpu.py \
  experimental/lite/tests/unit/model/qwen3_moe/vllm/test_model_gpu.py \
  experimental/lite/tests/smoke/model/qwen3_moe/vllm/test_rollout_parity_smoke.py
```
