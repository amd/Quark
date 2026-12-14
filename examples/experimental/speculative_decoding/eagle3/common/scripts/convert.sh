#!/usr/bin/env bash
# Convert an FSDP checkpoint to a vLLM-loadable EAGLE-3 draft.
set -euo pipefail
ASSET_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export ASSET_DIR
source "$ASSET_DIR/scripts/_common.sh"
ITER="${1:?checkpoint iter dir (relative to run root)}"; OUT="${2:?output dir}"
DRAFT_CONFIG="${DRAFT_CONFIG:-$EX_DIR/runtime/draft_config.json}"
EMBEDDING_PREFIX="${TARGET_EMBEDDING_KEY:-model.embed_tokens.weight}"
EMBEDDING_PREFIX="${EMBEDDING_PREFIX%.weight}"
# `--vllm` rewrites the draft into vLLM's EAGLE-3 layout. An EAGLE-4 draft keeps its native export (its serving
# adapter reads that layout, and TorchSpec's converter refuses `--vllm` for it), so the profile turns this off.
VLLM_FLAG=()
[ "${EXPORT_VLLM:-1}" = "1" ] && VLLM_FLAG=(--vllm)

docker run --rm --network=host -v "$MODELS":"$MODELS" -v "$EX_DIR":"$EX_DIR" \
  -v "$TORCHSPEC_DIR":"$TORCHSPEC_DIR":ro -w "$EX_DIR" \
  -e PYTHONPATH="$TORCHSPEC_DIR" --entrypoint python3 "$IMG" \
  "$TORCHSPEC_DIR/tools/convert_to_hf.py" \
    --input-dir "$EX_DIR/$ITER/model" \
    --output-dir "$EX_DIR/$OUT" \
    --config "$DRAFT_CONFIG" \
    --target-model-path "$MODEL" \
    --embedding-key "$EMBEDDING_PREFIX" \
    --trust-remote-code ${VLLM_FLAG[@]+"${VLLM_FLAG[@]}"} --force
echo "converted -> $OUT"
