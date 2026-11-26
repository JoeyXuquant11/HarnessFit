#!/usr/bin/env bash
set -euo pipefail

IMAGE="harbor.mthreads.com:4433/liwenhao/vllm-musa-qwen38-27b:s5000_4.3.5_d0430"
MODEL="/datapool/xuyijie/models/Qwen3.5-9B"
PATCH_DIR="/datapool/xuyijie/harnessfit/opt_s5000/patch_mp31"
TRITON_SEED_CACHE="${HFIT_TRITON_SEED_CACHE:-/datapool/xuyijie/harnessfit/triton_cache_s5000_qwen35_9b_64k_mtp}"
# Production default HFIT_MTP_K=0 avoids vLLM 0.19.1 MTP + mamba-cache-mode align long-run freeze.
MTP_K="${HFIT_MTP_K:-0}"
MAX_MODEL_LEN="${HFIT_MAX_MODEL_LEN:-65536}"
MAX_NUM_SEQS="${HFIT_MAX_NUM_SEQS:-32}"
MAX_BATCHED="${HFIT_MAX_BATCHED:-16384}"
GPUS="${HFIT_GPUS:-0 1 2 3 4 5 6 7}"

echo "Deploying optimized Qwen3.5-9B (MP31 MUSA C++ + MTP K=${MTP_K}, ctx=${MAX_MODEL_LEN}) on GPUs: ${GPUS}"

# Clean any prior hfit-vllm-* containers
for c in $(docker ps -aq --filter "name=^hfit-vllm-"); do
  docker rm -f "$c" >/dev/null 2>&1 || true
done

for g in $GPUS; do
  port=$((18000 + g))
  name="hfit-vllm-g${g}"
  util="0.85"
  if [ "$g" = "0" ]; then
    util="0.75"
  fi
  tcache="/tmp/hfit_triton_opt_g${g}"
  icache="/tmp/hfit_inductor_opt_g${g}"
  mkdir -p "$tcache" "$icache"
  if [ -d "$TRITON_SEED_CACHE" ] && [ -z "$(ls -A "$tcache" 2>/dev/null)" ]; then
    cp -a "$TRITON_SEED_CACHE/." "$tcache/"
  fi

  SPEC_ARGS=()
  if [ "$MTP_K" != "0" ]; then
    SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_K}}")
  fi

  docker run -d --name "$name" \
    --device "mthreads.com/gpu=gpu${g}" \
    -p "127.0.0.1:${port}:8000" \
    -v /datapool:/datapool \
    -v "${tcache}:/tmp/triton_cache" \
    -v "${icache}:/tmp/inductor_cache" \
    -e MKL_NUM_THREADS=1 \
    -e PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True \
    -e TRITON_CACHE_DIR=/tmp/triton_cache \
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache \
    -e PYTHONPATH="${PATCH_DIR}" \
    -e HFIT_PATCH_MTP=1 \
    -e HFIT_PATCH_MP31=1 \
    "$IMAGE" \
    python3 -m vllm.entrypoints.openai.api_server \
      --model "$MODEL" \
      --served-model-name qwen9b \
      --host 0.0.0.0 --port 8000 \
      --dtype bfloat16 \
      --max-model-len "$MAX_MODEL_LEN" \
      --gpu-memory-utilization "$util" \
      --max-num-batched-tokens "$MAX_BATCHED" \
      --max-num-seqs "$MAX_NUM_SEQS" \
      --enable-prefix-caching \
      --mamba-cache-mode align \
      --no-async-scheduling \
      --language-model-only \
      --reasoning-parser qwen3 \
      --generation-config vllm \
      --enforce-eager \
      "${SPEC_ARGS[@]}" >/dev/null
  echo "  started $name on gpu${g} -> 127.0.0.1:${port} (util=${util}, MTP=${MTP_K})"
done

echo "Waiting for all endpoints to become healthy..."
for i in $(seq 1 180); do
  ready=0
  total=0
  for g in $GPUS; do
    total=$((total + 1))
    port=$((18000 + g))
    if curl -sS -m 2 "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      ready=$((ready + 1))
    fi
  done
  if [ "$ready" -eq "$total" ]; then
    echo "ALL ${ready}/${total} ENDPOINTS READY at $((i*2))s!"
    exit 0
  fi
  sleep 2
done
echo "ERROR: timed out waiting for endpoints (${ready}/${total} ready)"
exit 1
