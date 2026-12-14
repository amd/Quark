#!/usr/bin/env bash
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Run one end-to-end case (tests/e2e/test_e2e_backends.py) inside the ROCm vLLM container, from the
# repository root. Usage: run_in_container.sh <case> <serve: true|false> [<api key: true|false>]
#
# Environment: E2E_ROOT (scratch dir), PORT, HIP_VISIBLE_DEVICES, MODEL_ID, MODEL_REVISION;
# optional HF_HOME and HF_HUB_OFFLINE / HF_TOKEN (Hugging Face cache and access),
# QUARK_EVAL_E2E_OUT (where results and logs go), UV_CACHE_DIR (download cache),
# CUDA_VISIBLE_DEVICES (NVIDIA GPUs), QUARK_EVAL_ACCELERATOR (the backends' venv flavour) and
# QUARK_EVAL_E2E_ONNX_PROVIDER (the ONNX cases' execution provider).
#
# Reproducible: the model is pinned to a commit, the backends' packages to their locks, the
# server is seeded and every case decodes greedily.
set -euo pipefail

case_name=$1
serve=$2
require_key=${3:-true}  # false for bfcl, whose readiness probe sends no key
: "${E2E_ROOT:?}" "${PORT:?}" "${HIP_VISIBLE_DEVICES:?}" "${MODEL_ID:?}" "${MODEL_REVISION:?}"

# HF_HOME: the shared, seeded Hugging Face cache in CI (read offline); a scratch one otherwise.
export HOME="$E2E_ROOT/home" HF_HOME="${HF_HOME:-$E2E_ROOT/hf}" QUARK_EVAL_CACHE="$E2E_ROOT/quark-eval-cache"
mkdir -p "$HOME"
# OpenMP starts one thread per core (256 on some runners) in every process, and under rootless
# Docker they all count against the runner user's process limit, shared by every job on the host.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
logs="${QUARK_EVAL_E2E_OUT:-$E2E_ROOT/out}"
mkdir -p "$logs"
# On an NVIDIA host the selected GPUs go through CUDA_VISIBLE_DEVICES. Only there: HIP applies
# CUDA_VISIBLE_DEVICES on top of HIP_VISIBLE_DEVICES, so setting both on ROCm hides the GPU.
if [[ "${QUARK_EVAL_ACCELERATOR:-}" == cuda ]]; then
  export CUDA_VISIBLE_DEVICES="$HIP_VISIBLE_DEVICES"
fi

# A plain pip install of quark-eval, as a user would do: it brings everything each backend
# needs (it builds their venvs with the uv it depends on). huggingface_hub is only for this
# script's downloads; the image's own `python3` is not the interpreter vLLM is in. --clear: a
# venv a previous job left half-built (no bin/pip) would otherwise be kept as-is and fail here.
python3 -m venv --clear "$E2E_ROOT/venv"
"$E2E_ROOT/venv/bin/pip" install --quiet -e ".[dev]" huggingface_hub
export PATH="$E2E_ROOT/venv/bin:$PATH"

# The model's snapshot in the Hugging Face cache, after checking the datasets the cases read.
model="$(python tests/e2e/hf_cache.py)"
export QUARK_EVAL_E2E_MODEL="$model"

if [[ "$serve" == "true" ]]; then
  # Served from its path, so the served model name is "$model", which bfcl also sends. The model
  # is 21 MB: reserve a sliver of the GPU (vLLM's default is 92%) and skip graph capture. The
  # server requires a key, so every case proves its backend sends the service's api_key; bfcl's
  # does not (bfcl polls /v1/models without its key, so it would wait forever).
  key_flags=() api_key=""
  if [[ "$require_key" == true ]]; then
    api_key="quark-eval-e2e-key"  # not a secret: it guards a loopback server for this job only
    key_flags=(--api-key "$api_key")
  fi
  vllm serve "$model" --port "$PORT" --max-model-len 8192 --seed 0 "${key_flags[@]}" \
    --gpu-memory-utilization 0.05 --enforce-eager >"$logs/vllm.log" 2>&1 &
  server=$!
  trap 'kill "$server" 2>/dev/null || true' EXIT
  # vLLM logs the root cause first and a long traceback after it, so a tail hides the cause:
  # print the whole log (small for this model), then its error lines again.
  vllm_failed() {
    echo "::group::vllm.log"
    cat "$logs/vllm.log"
    echo "::endgroup::"
    echo "vllm $1; its errors:"
    grep -E "Error|error:|Exception|CUDA|HIP|out of memory" "$logs/vllm.log" | grep -v "^\s*File " | head -40 || true
    exit 1
  }
  auth=()
  if [[ -n "$api_key" ]]; then auth=(-H "Authorization: Bearer $api_key"); fi
  for _ in $(seq 300); do
    curl -sf "${auth[@]}" "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
    kill -0 "$server" 2>/dev/null || vllm_failed exited
    sleep 2
  done
  curl -sf "${auth[@]}" "http://127.0.0.1:$PORT/v1/models" >/dev/null || vllm_failed "not ready"
  export QUARK_EVAL_E2E_URL="http://127.0.0.1:$PORT/v1"
  if [[ -n "$api_key" ]]; then
    # A request without the key must be refused, or the cases would pass without sending it.
    status="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/v1/models")"
    [[ "$status" == 401 ]] || { echo "vllm answered $status without the api key, expected 401"; exit 1; }
    export QUARK_EVAL_E2E_API_KEY="$api_key"
  fi
fi

# quark-eval runs as on a user's machine: a clean environment with only what the test needs.
# The image's settings (its Python 3.14, its ROCm 10.1 SDK in ROCM_PATH/HIP_*/LD_LIBRARY_PATH,
# UV_PYTHON, UV_LINK_MODE=copy, ...) are for vLLM; reaching lm-eval's venv, whose torch ships its
# own ROCm, they mix two ROCm versions.
# A user's machine has amd-smi on PATH, which the run's machine record uses to name a GPU that sysfs
# does not (a Radeon has no product_name); the image keeps it with its ROCm SDK, off the clean PATH.
# Only the tool comes along: a wrapper that runs it in the image's own environment.
tools="$E2E_ROOT/tools"
rm -rf "$tools" && mkdir -p "$tools"
if smi="$(command -v amd-smi)"; then
  printf '#!/bin/bash\nexec env PATH=%q LD_LIBRARY_PATH=%q ROCM_PATH=%q %q "$@"\n' "${PATH#"$E2E_ROOT/venv/bin:"}" \
    "${LD_LIBRARY_PATH:-}" "${ROCM_PATH:-}" "$smi" > "$tools/amd-smi"
  chmod +x "$tools/amd-smi"
fi
clean=(HOME="$HOME" USER="${USER:-runner}" PATH="$E2E_ROOT/venv/bin:$tools:/usr/local/bin:/usr/bin:/bin"
  HF_HOME="$HF_HOME" QUARK_EVAL_CACHE="$QUARK_EVAL_CACHE" QUARK_EVAL_E2E_MODEL="$QUARK_EVAL_E2E_MODEL"
  HIP_VISIBLE_DEVICES="$HIP_VISIBLE_DEVICES" OMP_NUM_THREADS="$OMP_NUM_THREADS")
for name in QUARK_EVAL_E2E_URL QUARK_EVAL_E2E_API_KEY QUARK_EVAL_E2E_OUT UV_CACHE_DIR HF_HUB_OFFLINE HF_TOKEN \
  CUDA_VISIBLE_DEVICES QUARK_EVAL_ACCELERATOR QUARK_EVAL_E2E_ONNX_PROVIDER; do
  if [[ -n "${!name:-}" ]]; then clean+=("$name=${!name}"); fi
done
# lm-eval's ROCm build comes partly from pypi.quark.amd.com (quark-hip-ep), whose AMD-IAM
# certificate an AMD machine's store trusts but the image's may not: add the AMD CA chain this
# repository carries (ci/amd-ca-bundle.pem) to the image's bundle, as an AMD machine would have it.
ca_bundle="$E2E_ROOT/ca-bundle.pem"
cat /etc/ssl/certs/ca-certificates.crt ci/amd-ca-bundle.pem > "$ca_bundle"
clean+=(SSL_CERT_FILE="$ca_bundle")

if [[ "$case_name" == lmeval_onnx* ]]; then
  # A Model Builder export of the same model, for lm-eval's onnxruntime backend, with the pinned
  # toolchain in onnx_builder.txt so reruns get the same graph.
  onnx="$E2E_ROOT/onnx"
  env -i "${clean[@]}" uv run --quiet --no-project --python 3.12 \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
    --with-requirements tests/e2e/onnx_builder.txt \
    python -I -m onnxruntime_genai.models.builder -m "$model" -o "$onnx" -p fp32 -e cpu -c "$E2E_ROOT/onnx-cache"
  clean+=(QUARK_EVAL_E2E_ONNX="$onnx")
fi
# log_cli: what the tests log (the provider proof, the run's own provider lines) goes into the job log.
env -i "${clean[@]}" python -m pytest -p no:cacheprovider -v -o log_cli=true --log-cli-level=INFO \
  "tests/e2e/test_e2e_backends.py::test_backend[$case_name]"
