#!/usr/bin/env bash
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Run one mixed precision planner experiment and record it.
#
#   ./run_experiment.sh <name> [--use <run_id>]... [--note <text>] '<command>'
#
# The command runs with `bash -c` from this directory, so paths such as qwen3_5_moe/strategy.json work as written.
# Records go outside the Quark checkout, to $QUARK_MIXED_PRECISION_PLANNER_RUNS_DIR (default:
# <parent of the Quark checkout>/mixed_precision_planner_runs). Each run gets a <run_id> of the form
# YYYYMMDD-HHMMSS_<name> (UTC, so ids from different machines and containers sort together) and two directories:
#   run/<run_id>/      the record: cmd.sh, meta.json, log.txt, quark.diff, quark_files.txt, pip_freeze.txt
#   outputs/<run_id>/  the files the run produces; read-only after the run, removed if empty
# The command sees these variables:
#   RUNS_ROOT  the records root
#   RUN_DIR    run/<run_id>/      write metrics to $RUN_DIR/results.json
#   OUT_DIR    outputs/<run_id>/  write new files here (pass it as the planner's --output-dir)
#
# meta.json is written with "status": "running" before the command starts and completed when it ends, so a run whose
# wrapper was killed stays marked as running. Ctrl-C and a terminal hangup stop the command and the record is still
# completed. A SIGTERM sent to the wrapper alone does not stop the command: the wrapper waits for it, then completes
# the record. To stop a detached run, signal the command's processes. Start long runs in tmux or with nohup.
#
# Earlier outputs that the command uses (outputs/<run_id> in the command, or --use <run_id>) must come from a run
# that finished successfully. Quark files that changed since that run are listed as a warning.
set -euo pipefail

# Containers often run as root on a checkout owned by the host user; git would refuse it as "dubious ownership".
git() { command git -c safe.directory='*' "$@"; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
QUARK=$(git -C "$HERE" rev-parse --show-toplevel)
RUNS_ROOT=${QUARK_MIXED_PRECISION_PLANNER_RUNS_DIR:-$(dirname "$QUARK")/mixed_precision_planner_runs}

die() { echo "run_experiment.sh: $*" >&2; exit 1; }
usage() { die "usage: ./run_experiment.sh <name> [--use <run_id>]... [--note <text>] '<command>'"; }

# Print "<hash> <path>" for every Quark file that is tracked, or untracked but not ignored.
quark_files() {
    local paths
    paths=$(cd "$QUARK" && git ls-files -z -co --exclude-standard |
        while IFS= read -r -d '' f; do if [ -f "$f" ]; then printf '%s\n' "$f"; fi; done)
    paste -d ' ' <(cd "$QUARK" && git hash-object --no-filters --stdin-paths <<<"$paths") \
        <(printf '%s\n' "$paths") | LC_ALL=C sort -k 2
}

# Arguments.
[ $# -ge 2 ] || usage
NAME=$1
shift
[[ $NAME =~ ^[A-Za-z0-9._-]+$ ]] || die "the name may only use letters, digits, '.', '_' and '-'"
USES=()
NOTE=
while [ $# -gt 1 ]; do
    case $1 in
        --use) [ $# -ge 3 ] || usage; USES+=("$2"); shift 2 ;;
        --note) [ $# -ge 3 ] || usage; NOTE=$2; shift 2 ;;
        *) usage ;;
    esac
done
[ $# -eq 1 ] || usage
CMD=$1

# Python must import quark from this checkout, otherwise code changes have no effect.
PY=$(command -v python || command -v python3) || die "python not found"
QUARK_INIT=$(cd / && "$PY" -c 'import importlib.util as u; s = u.find_spec("quark"); print(s.origin if s else "")') || true
[ -n "$QUARK_INIT" ] && [ "$(realpath "$QUARK_INIT")" = "$(realpath "$QUARK/quark/__init__.py")" ] ||
    die "$PY imports quark from '${QUARK_INIT:-nowhere}', not $QUARK/quark/.
Install it in editable mode (cd $QUARK && pip install --no-build-isolation -e .) and remove other copies."

# Earlier outputs used by the command: the run that made them must have succeeded.
mapfile -t REFS < <({
    printf '%s\n' "${USES[@]}"
    grep -oE 'outputs/[0-9]{8}-[0-9]{6}_[A-Za-z0-9._-]+' <<<"$CMD" | cut -d / -f 2
} | grep . | sort -u)
FILES=$(quark_files)
for ref in "${REFS[@]}"; do
    [ -f "$RUNS_ROOT/run/$ref/meta.json" ] || die "run $ref has no record: unknown id"
    state=$("$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])); print(m["status"], m["exit_code"])' \
        "$RUNS_ROOT/run/$ref/meta.json")
    [ "${state% *}" = finished ] || die "run $ref has not finished: still running, or its wrapper was killed"
    [ "${state#* }" = 0 ] || die "run $ref failed (exit code ${state#* }); do not reuse its outputs"
    [ -d "$RUNS_ROOT/outputs/$ref" ] || die "run $ref has no outputs"
    changed=$(diff <(LC_ALL=C sort -k 2 "$RUNS_ROOT/run/$ref/quark_files.txt") <(printf '%s\n' "$FILES") |
        sed -n 's/^[<>] [0-9a-f]* //p' | sort -u) || true
    if [ -n "$changed" ]; then
        echo "run_experiment.sh: WARNING: these Quark files changed after run $ref made its outputs:" >&2
        sed 's/^/    /' <<<"$changed" >&2
    fi
done

# Create the run and record the code state before it starts.
ID=$(date -u +%Y%m%d-%H%M%S)_$NAME
RUN_DIR=$RUNS_ROOT/run/$ID
OUT_DIR=$RUNS_ROOT/outputs/$ID
mkdir -p "$RUNS_ROOT/run" "$RUNS_ROOT/outputs"
mkdir "$RUN_DIR" "$OUT_DIR" || die "run $ID already exists"
printf '%s\n' "$CMD" >"$RUN_DIR/cmd.sh"
printf '%s\n' "$FILES" >"$RUN_DIR/quark_files.txt"
COMMIT=$(git -C "$QUARK" rev-parse HEAD)
BRANCH=$(git -C "$QUARK" rev-parse --abbrev-ref HEAD)
{
    git -C "$QUARK" diff HEAD
    git -C "$QUARK" ls-files -z -o --exclude-standard |
        while IFS= read -r -d '' f; do git -C "$QUARK" diff --no-index -- /dev/null "$f" || true; done
} >"$RUN_DIR/quark.diff"
# Full Python environment, in case the few package versions in meta.json are not enough.
"$PY" -m pip freeze --all >"$RUN_DIR/pip_freeze.txt" 2>/dev/null ||
    echo "run_experiment.sh: WARNING: pip freeze failed; pip_freeze.txt may be incomplete" >&2

# meta.json: written as "running" now, completed after the command.
write_meta() {
    STATUS=$1 EXIT_CODE=$2 END=$3 RUN_ID=$ID START=$START INPUTS="${REFS[*]}" NOTE=$NOTE CWD=$HERE COMMIT=$COMMIT \
        BRANCH=$BRANCH IMPORT_ORIGIN=$QUARK_INIT "$PY" - "$RUN_DIR/meta.json" <<'EOF'
import json, os, platform, socket, sys
from importlib import metadata


def version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def rocm_version():
    try:
        with open("/opt/rocm/.info/version") as f:
            return f.read().strip()
    except OSError:
        pass
    try:
        import torch

        return torch.version.hip
    except ImportError:
        return None


# Environment variables that select kernels or change results on ROCm; names that look like credentials are dropped.
ENV_PREFIXES = (
    "PYTHONPATH", "AITER_", "VLLM_", "HIP_", "ROCR_", "HSA_", "PYTORCH_", "TORCH_",
    "HF_", "TRANSFORMERS_", "QUARK_", "NCCL_", "RCCL_",
)
SECRET_MARKERS = ("TOKEN", "KEY", "SECRET", "PASSWORD")


def recorded_env(env):
    return {
        name: value
        for name, value in sorted(env.items())
        if name.startswith(ENV_PREFIXES) and not any(marker in name.upper() for marker in SECRET_MARKERS)
    }


env = os.environ
meta = {
    "run_id": env["RUN_ID"],
    "status": env["STATUS"],
    "exit_code": int(env["EXIT_CODE"]) if env["EXIT_CODE"] else None,
    "note": env["NOTE"],
    "start": env["START"],
    "end": env["END"] or None,
    "cwd": env["CWD"],
    "inputs": env["INPUTS"].split(),
    "quark_commit": env["COMMIT"],
    "quark_branch": env["BRANCH"],
    "quark_import": env["IMPORT_ORIGIN"],
    "host": socket.gethostname(),
    "gpus": env.get("HIP_VISIBLE_DEVICES") or env.get("CUDA_VISIBLE_DEVICES") or "all",
    "python": platform.python_version(),
    "rocm": rocm_version(),
    "packages": {p: version(p) for p in ("torch", "transformers", "vllm", "accelerate", "datasets")},
    "env": recorded_env(env),
}
tmp = sys.argv[1] + ".tmp"
with open(tmp, "w") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
os.replace(tmp, sys.argv[1])
EOF
}
START=$(date -Iseconds)
write_meta running "" ""

# Run the command. Ctrl-C and a terminal hangup stop it; the wrapper survives them and completes the record.
echo "run_experiment.sh: run $ID" >&2
export RUNS_ROOT RUN_DIR OUT_DIR PYTHONUNBUFFERED=1
trap : INT HUP TERM
set +e
(cd "$HERE" && bash -c "$CMD") 2>&1 | tee -i "$RUN_DIR/log.txt"
RC=${PIPESTATUS[0]}
set -e
trap - INT HUP TERM
write_meta finished "$RC" "$(date -Iseconds)"

# Outputs stay read-only. Drop the directory if this run made nothing new.
if rmdir "$OUT_DIR" 2>/dev/null; then
    OUTPUTS="no new outputs"
else
    chmod -R a-w "$OUT_DIR"
    OUTPUTS="outputs: $OUT_DIR"
fi
echo "run_experiment.sh: run $ID finished with exit code $RC; log: $RUN_DIR/log.txt; $OUTPUTS" >&2
exit "$RC"
