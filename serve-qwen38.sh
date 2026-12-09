#!/bin/bash
# Serving recipes for Qwen3.8-Flash-Next W4A16 (see README.md).
# Both recipes run TP2 x PP4 with expert parallelism, MTP2, prefix caching and CPU KV offload; they differ only in
# context length (and offload size).
# Usage: serve-qwen38 [tp2pp4|tp2pp4-yarn] [extra vllm serve arguments]
set -euo pipefail

# Hugging Face model ID (downloaded on first start into $HF_HOME) or a local model directory.
MODEL=${MODEL:-Intel/Qwen3.8-Flash-Next-W4A16-AutoRound}
RECIPE=${1:-tp2pp4}
[ $# -gt 0 ] && shift

# Layers per pipeline stage: the last stage also samples and drafts, so it gets fewer layers.
export VLLM_PP_LAYER_PARTITION=${VLLM_PP_LAYER_PARTITION:-14,14,15,5}
# Spread decodes evenly over the in-flight pipeline microbatches.
export VLLM_PP_DECODE_BALANCE_MIN_REQS=${VLLM_PP_DECODE_BALANCE_MIN_REQS:-2}
# CPU KV offload: host memory the model already pins outside offload (~200 GiB). Start-up refuses offload sizes
# that do not fit the amdgpu TTM limit together with this reserve.
export VLLM_ROCM_OFFLOAD_PINNED_RESERVE_GIB=${VLLM_ROCM_OFFLOAD_PINNED_RESERVE_GIB:-190}

# TunableOp: pre-tuned dense GEMM results for the TP2 x PP4 layout (one file per GPU). Untuned shapes use the
# default kernels. QWEN38_TUNABLEOP=0 turns it off.
if [ "${QWEN38_TUNABLEOP:-1}" = 1 ]; then
  export PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0
  export PYTORCH_TUNABLEOP_FILENAME=${PYTORCH_TUNABLEOP_FILENAME:-/opt/vllm/docker/tunableop-mi100-qwen38-tp2pp4/tunableop_results%d.csv}
fi

# Image input: up to 4 images per prompt, with Triton ViT attention (the default, PyTorch SDPA, runs out of memory
# at start-up on MI100 while profiling the largest allowed image). Video is not tested and stays off.
# QWEN38_IMAGES=0 turns images off, which gives back the ~3% of GPU KV cache they reserve.
MM=(--limit-mm-per-prompt '{"image":4,"video":0}' --mm-encoder-attn-backend TRITON_ATTN)
if [ "${QWEN38_IMAGES:-1}" = 0 ]; then
  MM=(--limit-mm-per-prompt '{"image":0,"video":0}')
fi

SPEC='{"method":"mtp","num_speculative_tokens":2,"use_local_argmax_reduction":true}'
# Static YaRN for 1M context (Qwen model card), plus max_position_embeddings set to the extended length.
YARN='{"text_config": {"max_position_embeddings": 1048576, "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "yarn", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "factor": 4.0, "original_max_position_embeddings": 262144}}}'

# CPU KV offload size in GiB of host RAM: 300 (tp2pp4) / 280 (tp2pp4-yarn, which pins ~7.5 GiB more), the validated
# maxima. QWEN38_KV_OFFLOAD_GIB=<n> sets another size, 0 turns offload off.
case "$RECIPE" in
  tp2pp4)
    CONTEXT=(--max-model-len 262144); OFFLOAD_GIB=${QWEN38_KV_OFFLOAD_GIB:-300}
    ;;
  tp2pp4-yarn)
    CONTEXT=(--max-model-len 1000000 --hf-overrides "$YARN"); OFFLOAD_GIB=${QWEN38_KV_OFFLOAD_GIB:-280}
    ;;
  *)
    echo "unknown recipe '$RECIPE' (tp2pp4 | tp2pp4-yarn)" >&2
    exit 2
    ;;
esac
OFFLOAD=()
[ "$OFFLOAD_GIB" != 0 ] && OFFLOAD=(--kv-offloading-size "$OFFLOAD_GIB")

exec vllm serve "$MODEL" --served-model-name qwen38-flash-next \
  --tensor-parallel-size 2 --pipeline-parallel-size 4 --enable-expert-parallel "${CONTEXT[@]}" \
  "${OFFLOAD[@]}" "${MM[@]}" --max-num-seqs 64 --gpu-memory-utilization 0.94 \
  --enable-prefix-caching --enable-prompt-tokens-details --speculative-config "$SPEC" \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder --enable-auto-tool-choice \
  --trust-remote-code --host 0.0.0.0 --port 8000 "$@"
