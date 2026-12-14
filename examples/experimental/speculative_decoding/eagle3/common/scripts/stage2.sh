#!/usr/bin/env bash
# Run one EAGLE-4 stage-2 tool (stage2_eval.py, stage2_train.py or stage2_export.py) under torchrun in the runner image.
#
#   EX_DIR=<stage-1 run dir> CACHE_DIR=<eagle4 cache> bash stage2.sh stage2_eval.py --config ... --draft ... [tool args]
#
# The run dir, the target models, TorchSpec and these scripts are mounted at their host paths, so every path argument is
# the same inside and outside the container. GPUS (default 0,1,2,3) picks the devices; the default leaves the other
# four of an eight-GPU node free.
set -euo pipefail
ASSET_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TOOL="${1:?tool script name, e.g. stage2_eval.py}"; shift
: "${EX_DIR:?run directory of the stage-1 run}"
: "${CACHE_DIR:?cache directory holding models/ and TorchSpec/}"
: "${IMG:=quark-specdec-rocm:latest}"
: "${GPUS:=0,1,2,3}"
: "${MODELS:=$CACHE_DIR/models}"
: "${TORCHSPEC_DIR:=$CACHE_DIR/TorchSpec}"
: "${CHAT_TEMPLATE:=qwen3.8-thinking}"
: "${MASTER_PORT:=29531}"
# The tools log through quark.common.utils.log.ScreenLogger; only that stdlib-only module is needed, so mount the package.
: "${QUARK_ROOT:=$(cd "$ASSET_DIR/../../../../.." && pwd)}"
[ -f "$QUARK_ROOT/quark/common/utils/log.py" ] || { echo "ERROR: no quark package under QUARK_ROOT=$QUARK_ROOT" >&2; exit 1; }
read -r -a GPU_ARGS <<< "${QSD_DOCKER_GPU_ARGS:---device=/dev/kfd --device=/dev/dri --group-add video --group-add render}"
NPROC="$(awk -F, '{print NF}' <<<"$GPUS")"
[ "$NPROC" -le 4 ] || { echo "ERROR: stage2.sh uses at most 4 GPUs (GPUS=$GPUS)" >&2; exit 1; }
[ -f "$ASSET_DIR/scripts/$TOOL" ] || { echo "ERROR: no such tool: $ASSET_DIR/scripts/$TOOL" >&2; exit 1; }
# STAGE2_MOUNT: extra "host:container[:ro]" mounts, separated by spaces.
EXTRA_MOUNTS=()
for mount in ${STAGE2_MOUNT:-}; do EXTRA_MOUNTS+=(-v "$mount"); done

docker run --rm --network=host --ipc=host --shm-size 64G \
  "${GPU_ARGS[@]}" \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -v "$MODELS":"$MODELS":ro -v "$EX_DIR":"$EX_DIR" -v "$TORCHSPEC_DIR":"$TORCHSPEC_DIR":ro \
  -v "$ASSET_DIR":"$ASSET_DIR":ro -v "$QUARK_ROOT/quark":"$QUARK_ROOT/quark":ro ${EXTRA_MOUNTS[@]+"${EXTRA_MOUNTS[@]}"} -w "$EX_DIR" \
  -e "HIP_VISIBLE_DEVICES=$GPUS" -e "CUDA_VISIBLE_DEVICES=$GPUS" \
  -e "TORCHSPEC_CHAT_TEMPLATE_PROFILE=$CHAT_TEMPLATE" -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH="$ASSET_DIR/python:$TORCHSPEC_DIR:$QUARK_ROOT" \
  --entrypoint python3 "$IMG" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
  "$ASSET_DIR/scripts/$TOOL" "$@"
