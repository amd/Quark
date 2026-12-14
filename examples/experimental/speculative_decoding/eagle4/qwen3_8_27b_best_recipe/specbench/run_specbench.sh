#!/usr/bin/env bash
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Spec-Bench for one EAGLE-4 draft (or none) on one GPU: start SGLang in the EAGLE-4 harness image, wait for it, run
# specbench.py against it, stop it. The server flags are the harness's single-GPU MI355X recipe.
#
# usage: TARGET=<Qwen3.8-27B dir> OUT_DIR=<dir> bash run_specbench.sh <label> <draft dir|none> [extra specbench.py args]
#   GPU (default 0), PORT (default 30000) and IMG (default eagle-4-sglang-rocm:0.1.0) are optional.
# Writes <OUT_DIR>/<label>.json and <OUT_DIR>/<label>.log; the server log goes to <OUT_DIR>/<label>.server.log on failure.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '6,12p' "$0" >&2; exit 2; }
LABEL="$1"; DRAFT="$2"; shift 2
: "${TARGET:?set TARGET to the Qwen3.8-27B model directory}" "${OUT_DIR:?set OUT_DIR}"
read -r -a GPU_ARGS <<< "${QSD_DOCKER_GPU_ARGS:---device=/dev/kfd --device=/dev/dri --group-add video}"
GPU="${GPU:-0}"; PORT="${PORT:-30000}"; IMG="${IMG:-eagle-4-sglang-rocm:0.1.0}"
HERE="$(cd "$(dirname "$0")" && pwd)"
TARGET="$(cd "$TARGET" && pwd)"
mkdir -p "$OUT_DIR"; OUT_DIR="$(cd "$OUT_DIR" && pwd)"
NAME="qsd-specbench-$LABEL"

# Every directory is mounted at its host path, so the paths below mean the same inside and outside the container.
SPEC=(); DRAFT_MOUNT=()
if [ "$DRAFT" != none ]; then
  DRAFT="$(cd "$DRAFT" && pwd)"
  DRAFT_MOUNT=(-v "$DRAFT":"$DRAFT":ro)
  SPEC=(--speculative-algorithm EAGLE_HARNESS --speculative-draft-model-path "$DRAFT"
        --speculative-draft-model-quantization unquant --speculative-draft-attention-backend triton
        --speculative-attention-mode prefill --speculative-num-steps 12 --speculative-eagle-topk 4
        --speculative-num-draft-tokens 32 --speculative-algorithm-config '{"mode":"serve"}')
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
trap 'docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$NAME" "${GPU_ARGS[@]}" --ipc host --network host \
  -e HIP_VISIBLE_DEVICES="$GPU" -e OMP_NUM_THREADS=4 -e AITER_USE_SYSTEM_TRITON=1 -e HIP_FORCE_DEV_KERNARG=1 \
  -e HSA_NO_SCRATCH_RECLAIM=1 -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
  -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 -e SGLANG_DISABLE_CUDNN_CHECK=1 -e SGLANG_SET_CPU_AFFINITY=1 \
  -e SGLANG_INT4_WEIGHT=0 -e SGLANG_USE_ROCM700A=1 -e SGLANG_ROCM_DISABLE_LINEARQUANT=0 -e SGLANG_USE_AITER=1 \
  -e SGLANG_MOE_PADDING=1 -e SGLANG_ROCM_FUSED_DECODE_MLA=1 -e SGLANG_SPLITKV_VERIFY_FLYDSL=0 \
  -e SGLANG_SPLITKV_VERIFY_FLYDSL_COMBINE=0 \
  -v "$TARGET":"$TARGET":ro ${DRAFT_MOUNT[@]+"${DRAFT_MOUNT[@]}"} \
  --entrypoint python "$IMG" -m sglang.launch_server --model-path "$TARGET" --tp-size 1 --dtype bfloat16 \
  --host 127.0.0.1 --port "$PORT" --trust-remote-code --attention-backend aiter --page-size 1 \
  --disable-overlap-schedule --disable-cuda-graph-padding --disable-prefill-cuda-graph \
  --cuda-graph-backend-decode full --cuda-graph-bs-decode 1 2 3 4 5 6 7 8 \
  --max-running-requests 8 --max-mamba-cache-size 8 --mem-fraction-static 0.90 \
  --context-length 32768 --chunked-prefill-size 8192 --max-total-tokens 65536 \
  --mamba-ssm-dtype bfloat16 --disable-radix-cache --reasoning-parser qwen3 --random-seed 721 --skip-server-warmup \
  ${SPEC[@]+"${SPEC[@]}"} >/dev/null

echo "waiting for $NAME on port $PORT (GPU $GPU)"
for _ in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
  if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then break; fi
  sleep 10
done
if ! curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
  docker logs "$NAME" > "$OUT_DIR/$LABEL.server.log" 2>&1 || true
  echo "the server did not start; see $OUT_DIR/$LABEL.server.log" >&2
  exit 1
fi

docker run --rm --network host -v "$HERE":"$HERE":ro -v "$OUT_DIR":"$OUT_DIR" -v "$TARGET":"$TARGET":ro \
  --entrypoint python "$IMG" "$HERE/specbench.py" --port "$PORT" --tokenizer "$TARGET" \
  --questions "$OUT_DIR/question.jsonl" --label "$LABEL" --out "$OUT_DIR/$LABEL.json" "$@" 2>&1 | tee "$OUT_DIR/$LABEL.log"
