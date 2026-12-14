#!/usr/bin/env bash
# Thin wrapper for the DSpark Qwen3.8-27B best recipe: selects it and forwards all arguments to the Quark CLI.
#   bash run.sh setup --base_model <QWEN3_8_27B_DIR>
#   bash run.sh --base_model <QWEN3_8_27B_DIR> training.output_dir=<RUN_ROOT> training.n_epoch=3
set -euo pipefail
PROFILE_DIR="$(cd "$(dirname "$0")" && pwd)"
# In a source checkout, import the quark package that sits next to these
# assets rather than whichever amd-quark is installed. An installed wheel has
# no such directory and resolves itself.
SOURCE_ROOT="$(cd "$PROFILE_DIR/../../../../.." && pwd)"
if [ -f "$SOURCE_ROOT/quark/experimental/speculative_decoding/run.py" ]; then
    export PYTHONPATH="$SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
PYTHON="${PYTHON:-python3}"
if [ "${1:-}" = "setup" ]; then
    shift
    exec "$PYTHON" -m quark.experimental.speculative_decoding.setup --method dspark "$@"
fi
exec "$PYTHON" -m quark.experimental.speculative_decoding.run --config recipes/dspark_qwen3_8_27b_tulu3.yaml "$@"
