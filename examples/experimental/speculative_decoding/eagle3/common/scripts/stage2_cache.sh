#!/usr/bin/env bash
# Fill TorchSpec's eval cache with target hidden states for N stage-1 training rows (EAGLE-4 stage-2 training data).
#
#   EX_DIR=<stage-1 run dir> DATA_DIR=<dir with onpolicy_train.jsonl> CACHE_DIR=<eagle4 cache> \
#     RUNNER_PROFILE=qwen3_8_27b_best_recipe BASE_MODEL=Qwen/Qwen3.8-27B bash stage2_cache.sh <name> <count> [seed]
#
# Uses 2 GPUs for target extraction and 2 for TorchSpec's trainer (GPUs 0-3), writes the cache under
# $EX_DIR/stage2/cache/eval_cache/<key> and prints that directory.
set -euo pipefail
ASSET_DIR="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${1:?name for this cache, e.g. train4096}"; COUNT="${2:?number of rows}"; SEED="${3:-7}"
: "${EX_DIR:?stage-1 run directory}"; : "${DATA_DIR:?directory with onpolicy_train.jsonl}"; : "${CACHE_DIR:?}"
: "${RUNNER_PROFILE:?}"; : "${BASE_MODEL:?}"
export EX_DIR DATA_DIR CACHE_DIR RUNNER_PROFILE BASE_MODEL
export WORLD_SIZE=4 TRAINING_NUM_GPUS=2 INFERENCE_NUM_GPUS=2 TARGET_TP_SIZE="${TARGET_TP_SIZE:-1}"
export TRAIN_GPUS=0,1,2,3 QSD_SITECUSTOMIZE=0
CONTAINER="qsd-stage2cache-$NAME"
[ ! -f "$EX_DIR/stage2/cachegen_$NAME.yaml" ] || { echo "ERROR: $NAME already exists under $EX_DIR/stage2" >&2; exit 1; }

CFG="$(python3 "$ASSET_DIR/scripts/stage2_cache_config.py" --stage1-config "$EX_DIR/training/config.yaml" \
  --source "$DATA_DIR/onpolicy_train.jsonl" --count "$COUNT" --seed "$SEED" --work-dir "$EX_DIR/stage2" --name "$NAME")"
bash "$ASSET_DIR/scripts/train.sh" "$CFG" "$CONTAINER" >/dev/null
echo "caching $COUNT rows; logs: docker logs -f $CONTAINER" >&2
code="$(docker wait "$CONTAINER")"
if [ "$code" != 0 ]; then docker logs --tail 60 "$CONTAINER" >&2; echo "ERROR: cache run exited $code" >&2; exit 1; fi
docker logs "$CONTAINER" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -aoE "Eval cache save started \(async\) to [^ ]+" | tail -1 | sed 's/.* to //'
docker rm "$CONTAINER" >/dev/null
