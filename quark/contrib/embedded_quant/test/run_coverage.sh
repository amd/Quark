# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

#!/bin/bash
# run_coverage.sh
# Usage: ./run_coverage.sh [options] [pytest_filter]
#
# Options:
#   --with-system-test    Run unit tests + system test, combine coverage
#   --system-test-only    Run system test only
#   --unit-only           Run unit tests only (default)
#   --timm-system-tests   Run predefined resnet34 and mobilenetv2_100 MX6_BF16 tests
#
# Environment variables for the system test (--with-system-test / --system-test-only):
#   SYSTEM_OUTPUT_MODEL       Path for the output deep-quantized ONNX model (required)
#
#   Input model (one of the two must be provided):
#   SYSTEM_INPUT_MODEL        Path to the input ONNX model
#                             (optional if SYSTEM_MODEL_NAME is set)
#   SYSTEM_MODEL_NAME         timm model name (e.g. resnet50, mobilenetv2_100).
#                             If set, takes priority over SYSTEM_INPUT_MODEL.
#
#   Calibration data:
#   SYSTEM_CALIB_DATA         Path to the calibration images folder
#                             (optional if SYSTEM_MODEL_NAME is set — synthetic data used)
#
# Optional environment variables for system test (with defaults):
#   SYSTEM_IRIZ_WORKSPACE     Iriz workspace dir (default: auto temp dir)
#   SYSTEM_NB_IMAGES          Number of calibration images (default: 3)
#   SYSTEM_IMAGE_DIM          Image spatial dimension H=W (default: 224)
#   SYSTEM_VINT8_QUANT        'true' to activate VINT8 quantization (default: true)
#   SYSTEM_MX6_QUANT          'true' to activate MX6 BFP quantization (default: false)
#                             SYSTEM_VINT8_QUANT and SYSTEM_MX6_QUANT are mutually exclusive.
#
# Optional environment variables for system test evaluation:
#   SYSTEM_EVAL               'true' to evaluate top-1/top-5 accuracy (default: false)
#   SYSTEM_EVAL_DATA          Path to ImageNet validation folder (ImageFolder layout).
#                             When omitted, HuggingFace imagenet-1k is used automatically
#                             (requires 'pip install datasets' and 'huggingface-cli login').
#   SYSTEM_EVAL_HF_CACHE_DIR  HuggingFace dataset cache dir (default: ~/.cache/huggingface)
#   SYSTEM_EVAL_BATCH_SIZE    Batch size for evaluation inference (default: 32)
#   SYSTEM_EVAL_MAX_SAMPLES   Maximum number of validation images (default: all)
#   SYSTEM_EVAL_PRINT_FREQ    Log progress every N batches (default: 10)
#   SYSTEM_EVAL_FLOAT_MODEL   'true' to also evaluate the float model (default: false)
#   SYSTEM_EVAL_USE_GPU       'true' to use GPU for evaluation inference (default: false)
#
# Optional environment variables for --timm-system-tests:
#   TIMM_OUTPUT_DIR           Output directory for timm system test models
#                             (default: /tmp/embedded_quant_timm_tests)
#   TIMM_NB_IMAGES            Number of calibration images for timm tests (default: 200)
#   TIMM_NB_EPOCHS            Number of Deep Quantization epochs (default: 100)
#   TIMM_EVAL                 'true' to evaluate top-1/top-5 for each timm test (default: true)
#   TIMM_EVAL_DATA            Path to ImageNet validation folder for timm tests.
#                             When omitted, HuggingFace imagenet-1k is used automatically.
#   TIMM_EVAL_HF_CACHE_DIR    HuggingFace dataset cache dir for timm tests
#   TIMM_EVAL_BATCH_SIZE      Batch size for timm evaluation inference (default: 20)
#   TIMM_EVAL_MAX_SAMPLES     Maximum number of validation images for timm tests (default: 50000)
#   TIMM_EVAL_PRINT_FREQ      Log progress every N batches for timm tests (default: 50)
#   TIMM_EVAL_FLOAT_MODEL     'true' to also evaluate the float model in timm tests (default: true)
#   TIMM_EVAL_USE_GPU         'true' to use GPU for timm evaluation inference (default: true)
#   TIMM_EVAL_BACKEND         Evaluation backend: 'ort' or 'iriz' (default: iriz)
#   TIMM_EVAL_DEVICE          Optional explicit PyTorch device for Iriz evaluation
#   SCRATCH_DIR               Root scratch directory to redirect HuggingFace cache and temp files.
#                             Useful when home or /tmp quota is exceeded.
#                             e.g. SCRATCH_DIR=/scratch/$USER
#
# Example — ONNX model + real calibration images, VINT8:
#   SYSTEM_INPUT_MODEL=/data/resnet50.onnx \
#   SYSTEM_OUTPUT_MODEL=/data/resnet50_deep_quant.onnx \
#   SYSTEM_CALIB_DATA=/data/images/ \
#   ./run_coverage.sh --with-system-test
#
# Example — timm model + synthetic calibration, VINT8 + evaluation (local ImageNet):
#   SYSTEM_MODEL_NAME=resnet50 \
#   SYSTEM_OUTPUT_MODEL=/data/resnet50_deep_quant.onnx \
#   SYSTEM_EVAL=true \
#   SYSTEM_EVAL_DATA=/data/imagenet/val \
#   SYSTEM_EVAL_MAX_SAMPLES=500 \
#   ./run_coverage.sh --with-system-test
#
# Example — timm model + synthetic calibration, VINT8 + evaluation (HuggingFace):
#   SYSTEM_MODEL_NAME=resnet50 \
#   SYSTEM_OUTPUT_MODEL=/data/resnet50_deep_quant.onnx \
#   SYSTEM_EVAL=true \
#   SYSTEM_EVAL_MAX_SAMPLES=500 \
#   ./run_coverage.sh --with-system-test
#
# Example — predefined timm system tests with evaluation:
#   TIMM_EVAL=true \
#   TIMM_EVAL_MAX_SAMPLES=200 \
#   ./run_coverage.sh --timm-system-tests
#
# Example — predefined timm system tests with custom output dir:
#   TIMM_OUTPUT_DIR=/scratch/$USER/timm_tests \
#   ./run_coverage.sh --timm-system-tests

set -e

# ── Parse arguments ────────────────────────────────────────────────────────────
RUN_UNIT=true
RUN_SYSTEM=false
RUN_TIMM_SYSTEM_TESTS=false
TESTS_FILTER=""

for arg in "$@"; do
    case "$arg" in
        --with-system-test)
            RUN_SYSTEM=true
            ;;
        --system-test-only)
            RUN_UNIT=false
            RUN_SYSTEM=true
            ;;
        --unit-only)
            RUN_UNIT=true
            RUN_SYSTEM=false
            RUN_TIMM_SYSTEM_TESTS=false
            ;;
        --timm-system-tests)
            RUN_TIMM_SYSTEM_TESTS=true
            RUN_UNIT=false
            ;;
        --help|-h)
            echo "Usage: $0 [--with-system-test|--system-test-only|--unit-only|--timm-system-tests] [pytest_filter]"
            echo ""
            echo "  (no flag)               Run unit tests only"
            echo "  --with-system-test      Run unit tests + system test, combine coverage"
            echo "  --system-test-only      Run system test only"
            echo "  --unit-only             Run unit tests only (explicit)"
            echo "  --timm-system-tests     Run predefined timm system tests:"
            echo "                          resnet34, mobilenetv2_100 (MX6_BF16)"
            echo ""
            echo "Required environment variables for --with-system-test and --system-test-only:"
            echo "  SYSTEM_OUTPUT_MODEL       Path for the output deep-quantized ONNX model"
            echo ""
            echo "  Input model (one of the two must be provided):"
            echo "  SYSTEM_INPUT_MODEL        Path to the input ONNX model"
            echo "  SYSTEM_MODEL_NAME         timm model name (e.g. resnet50)"
            echo "                            Takes priority over SYSTEM_INPUT_MODEL."
            echo ""
            echo "  Calibration data:"
            echo "  SYSTEM_CALIB_DATA         Path to the calibration images folder"
            echo "                            Optional if SYSTEM_MODEL_NAME is set"
            echo "                            (synthetic data generated from timm config)."
            echo ""
            echo "Optional environment variables for system test:"
            echo "  SYSTEM_IRIZ_WORKSPACE     Iriz workspace dir (default: auto temp dir)"
            echo "  SYSTEM_NB_IMAGES          Number of calibration images (default: 3)"
            echo "  SYSTEM_IMAGE_DIM          Image spatial dimension H=W (default: 224)"
            echo "  SYSTEM_VINT8_QUANT        'true' to activate VINT8 quant (default: true)"
            echo "  SYSTEM_MX6_QUANT          'true' to activate MX6 BFP quant (default: false)"
            echo "                            Mutually exclusive with SYSTEM_VINT8_QUANT."
            echo ""
            echo "Optional environment variables for system test evaluation:"
            echo "  SYSTEM_EVAL               'true' to evaluate top-1/top-5 (default: false)"
            echo "  SYSTEM_EVAL_DATA          Local ImageNet validation folder."
            echo "                            Omit to use HuggingFace imagenet-1k automatically."
            echo "  SYSTEM_EVAL_HF_CACHE_DIR  HuggingFace dataset cache dir"
            echo "  SYSTEM_EVAL_BATCH_SIZE    Batch size for evaluation (default: 32)"
            echo "  SYSTEM_EVAL_MAX_SAMPLES   Max validation images (default: all)"
            echo "  SYSTEM_EVAL_PRINT_FREQ    Log every N batches (default: 10)"
            echo "  SYSTEM_EVAL_FLOAT_MODEL   'true' to also evaluate float model (default: false)"
            echo "  SYSTEM_EVAL_USE_GPU       'true' to use GPU for evaluation (default: false)"
            echo ""
            echo "Optional environment variables for --timm-system-tests:"
            echo "  TIMM_OUTPUT_DIR           Output dir for timm test models"
            echo "                            (default: /tmp/embedded_quant_timm_tests)"
            echo "  TIMM_NB_IMAGES            Number of calibration images (default: 200)"
            echo "  TIMM_NB_EPOCHS            Number of Deep Quantization epochs (default: 100)"
            echo "  TIMM_EVAL                 'true' to evaluate each timm test (default: true)"
            echo "  TIMM_EVAL_DATA            Local ImageNet validation folder."
            echo "                            Omit to use HuggingFace imagenet-1k automatically."
            echo "  TIMM_EVAL_HF_CACHE_DIR    HuggingFace dataset cache dir for timm tests"
            echo "  TIMM_EVAL_BATCH_SIZE      Batch size for timm evaluation (default: 20)"
            echo "  TIMM_EVAL_MAX_SAMPLES     Max validation images for timm tests (default: 50000)"
            echo "  TIMM_EVAL_PRINT_FREQ      Log every N batches for timm tests (default: 50)"
            echo "  TIMM_EVAL_FLOAT_MODEL     'true' to also evaluate float model (default: true)"
            echo "  TIMM_EVAL_USE_GPU         'true' to use GPU for timm evaluation (default: true)"
            echo "  TIMM_EVAL_BACKEND         Evaluation backend: ort or iriz (default: iriz)"
            echo "  TIMM_EVAL_DEVICE          Optional explicit PyTorch device for Iriz evaluation"
            echo "  SCRATCH_DIR               Root scratch dir to redirect HuggingFace cache"
            echo "                            and temp files. e.g. SCRATCH_DIR=/scratch/\$USER"
            echo ""
            echo "Example — ONNX model + real calibration images, VINT8:"
            echo "  SYSTEM_INPUT_MODEL=/data/resnet50.onnx \\"
            echo "  SYSTEM_OUTPUT_MODEL=/data/resnet50_deep_quant.onnx \\"
            echo "  SYSTEM_CALIB_DATA=/data/images/ \\"
            echo "  $0 --with-system-test"
            echo ""
            echo "Example — timm + synthetic calib + evaluation (local ImageNet):"
            echo "  SYSTEM_MODEL_NAME=resnet50 \\"
            echo "  SYSTEM_OUTPUT_MODEL=/data/resnet50_deep_quant.onnx \\"
            echo "  SYSTEM_EVAL=true \\"
            echo "  SYSTEM_EVAL_DATA=/data/imagenet/val \\"
            echo "  SYSTEM_EVAL_MAX_SAMPLES=500 \\"
            echo "  $0 --with-system-test"
            echo ""
            echo "Example — timm + synthetic calib + evaluation (HuggingFace):"
            echo "  SYSTEM_MODEL_NAME=resnet50 \\"
            echo "  SYSTEM_OUTPUT_MODEL=/data/resnet50_deep_quant.onnx \\"
            echo "  SYSTEM_EVAL=true \\"
            echo "  SYSTEM_EVAL_MAX_SAMPLES=500 \\"
            echo "  $0 --with-system-test"
            echo ""
            echo "Example — predefined timm system tests with evaluation:"
            echo "  TIMM_EVAL=true \\"
            echo "  TIMM_EVAL_MAX_SAMPLES=200 \\"
            echo "  $0 --timm-system-tests"
            echo ""
            echo "Example — predefined timm system tests with custom output dir:"
            echo "  TIMM_OUTPUT_DIR=/scratch/\$USER/timm_tests \\"
            echo "  $0 --timm-system-tests"
            exit 0
            ;;
        *)
            TESTS_FILTER="$arg"
            ;;
    esac
done

# ── System test parameters ─────────────────────────────────────────────────────
SYSTEM_NB_IMAGES="${SYSTEM_NB_IMAGES:-3}"
SYSTEM_IMAGE_DIM="${SYSTEM_IMAGE_DIM:-224}"
SYSTEM_VINT8_QUANT="${SYSTEM_VINT8_QUANT:-true}"
SYSTEM_MX6_QUANT="${SYSTEM_MX6_QUANT:-false}"
SYSTEM_EVAL="${SYSTEM_EVAL:-false}"

# ── Timm system test parameters ────────────────────────────────────────────────
TIMM_OUTPUT_DIR="${TIMM_OUTPUT_DIR:-/tmp/embedded_quant_timm_tests}"
TIMM_NB_IMAGES="${TIMM_NB_IMAGES:-200}"
TIMM_NB_EPOCHS="${TIMM_NB_EPOCHS:-100}"
TIMM_EVAL="${TIMM_EVAL:-true}"
TIMM_EVAL_DATA="/proj/zebra/QA/datasets/imagenet/val"
TIMM_CALIB_DATA=/proj/zebra/QA/datasets/imagenet/val
TIMM_EVAL_BATCH_SIZE="${TIMM_EVAL_BATCH_SIZE:-20}"
TIMM_EVAL_MAX_SAMPLES="${TIMM_EVAL_MAX_SAMPLES:-50000}" # ← 50k images per default
TIMM_EVAL_PRINT_FREQ="${TIMM_EVAL_PRINT_FREQ:-50}"     # ← log every 50 batches
TIMM_EVAL_FLOAT_MODEL="${TIMM_EVAL_FLOAT_MODEL:-true}" # ← float is evaluated too
TIMM_EVAL_USE_GPU="${TIMM_EVAL_USE_GPU:-true}"
TIMM_EVAL_BACKEND="${TIMM_EVAL_BACKEND:-iriz}"
TIMM_EVAL_DEVICE="${TIMM_EVAL_DEVICE:-}"
TIMM_TRAINING_DEVICE="${TIMM_TRAINING_DEVICE:-cuda:0}"

# ── Find root project ──────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QUARK_ROOT="$SCRIPT_DIR"

while [ "$QUARK_ROOT" != "/" ]; do
    if [ -f "$QUARK_ROOT/setup.py" ] || [ -f "$QUARK_ROOT/pyproject.toml" ]; then
        break
    fi
    QUARK_ROOT="$(dirname "$QUARK_ROOT")"
done

if [ "$QUARK_ROOT" = "/" ]; then
    echo "ERROR: cannot find root project (setup.py or pyproject.toml not found)"
    exit 1
fi

# ── Paths ──────────────────────────────────────────────────────────────────────
CONTRIB_ROOT="$QUARK_ROOT/quark/contrib/embedded_quant"
COVERAGE_XML_PATH="$CONTRIB_ROOT/coverage.xml"
HTML_DIR="htmlcov_embedded_quant"

COVERAGE_DATA_UNIT="$CONTRIB_ROOT/.coverage.unit"
COVERAGE_DATA_SYSTEM="$CONTRIB_ROOT/.coverage.system"
COVERAGE_DATA_TIMM="$CONTRIB_ROOT/.coverage.timm"
COVERAGE_DATA_COMBINED="$CONTRIB_ROOT/.coverage"

echo "=== Script launched in        : $SCRIPT_DIR"
echo "=== Root project detected     : $QUARK_ROOT"
echo "=== Run unit tests            : $RUN_UNIT"
echo "=== Run system test           : $RUN_SYSTEM"
echo "=== Run timm system tests     : $RUN_TIMM_SYSTEM_TESTS"
echo "=== Pytest filter             : ${TESTS_FILTER:-<none>}"
echo "=== coverage.xml will be      : $COVERAGE_XML_PATH"
echo ""

cd "$QUARK_ROOT"

# Test the current checkout even when another Quark build is installed.
# pytest's importlib mode does not add the repository to sys.path.
export PYTHONPATH="$QUARK_ROOT${PYTHONPATH:+:$PYTHONPATH}"

export SCRATCH_DIR="${SCRATCH_DIR:-/scratch}"

# ── Optional: redirect temp dir to avoid disk quota issues ────────────────────
# Auto-detect a writable scratch directory.
# Priority: explicit SCRATCH_DIR > /scratch/$USER > /proj fallback
_find_writable_scratch() {
    local candidates=(
        "${SCRATCH_DIR:-}"          # explicit user override
        "/scratch/$USER"            # per-user scratch (writable on most machines)
        "/scratch"                  # shared scratch (may not be writable)
        "$QUARK_ROOT/.cache/scratch" # last resort: inside the project
    )
    for candidate in "${candidates[@]}"; do
        [ -z "$candidate" ] && continue
        # Resolve symlinks to check the real target
        local real
        real="$(readlink -f "$candidate" 2>/dev/null || echo "$candidate")"
        if mkdir -p "$real/tmp" 2>/dev/null && [ -w "$real" ]; then
            echo "$real"
            return 0
        fi
    done
    # Absolute fallback: system tmp
    echo "/tmp"
}

SCRATCH_DIR="$(_find_writable_scratch)"
echo "=== Scratch dir               : $SCRATCH_DIR ==="

mkdir -p "$SCRATCH_DIR/tmp"
mkdir -p "$SCRATCH_DIR/huggingface_cache"
mkdir -p "$SCRATCH_DIR/torch_extensions"

export TMPDIR="$SCRATCH_DIR/tmp"
export TMP="$SCRATCH_DIR/tmp"
export TEMP="$SCRATCH_DIR/tmp"
export HF_HOME="$SCRATCH_DIR/huggingface_cache"
export HUGGINGFACE_HUB_CACHE="$SCRATCH_DIR/huggingface_cache"
export TORCH_EXTENSIONS_DIR="$SCRATCH_DIR/torch_extensions"

echo "=== HF cache                  : $HF_HOME ==="
echo "=== Torch extensions dir      : $TORCH_EXTENSIONS_DIR ==="

# ── Detect GPU device ──────────────────────────────────────────────────────────
# Auto-detect ROCm vs CUDA vs CPU
_detect_training_device() {
    # ROCm GPU detected via /dev/kfd
    if [ -e "/dev/kfd" ]; then
        if python3 -c "
    import torch
    try:
        torch.zeros(1).cuda()
        exit(0)
    except Exception:
        exit(1)
    " 2>/dev/null; then
                echo "cuda:0"
            else
                echo "cpu"
                # PyTorch CUDA build on ROCm machine — GPU won't be accessible
                echo "[WARNING] ROCm GPU detected but PyTorch is not built for ROCm." >&2
                echo "[WARNING] Install PyTorch ROCm: pip install torch --index-url https://download.pytorch.org/whl/rocm6.2" >&2
            fi
        elif python3 -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
            echo "cuda:0"
        else
            echo "cpu"
        fi
    }

TIMM_TRAINING_DEVICE="${TIMM_TRAINING_DEVICE:-$(_detect_training_device)}"
echo "=== Training device           : $TIMM_TRAINING_DEVICE ==="

# ── Invalidate custom_ops cache if torch version changed ──────────────────────
_TORCH_VERSION=$(python3 -c "import torch; print(torch.__version__)" 2>/dev/null)
_VERSION_FILE="$SCRATCH_DIR/torch_extensions/.torch_version"

if [ -f "$_VERSION_FILE" ]; then
    _CACHED_VERSION=$(cat "$_VERSION_FILE")
    if [ "$_CACHED_VERSION" != "$_TORCH_VERSION" ]; then
        echo "=== PyTorch version changed ($_{CACHED_VERSION} → $_TORCH_VERSION) ==="
        echo "=== Clearing custom_ops cache to force recompilation ==="
        rm -rf "$SCRATCH_DIR/torch_extensions/custom_ops"
    fi
fi
echo "$_TORCH_VERSION" > "$_VERSION_FILE"

# ── Clean previous coverage data ───────────────────────────────────────────────
echo "=== Cleaning previous coverage data ==="
rm -f "$COVERAGE_DATA_UNIT" "$COVERAGE_DATA_SYSTEM" "$COVERAGE_DATA_TIMM" "$COVERAGE_DATA_COMBINED"

# ── Step 1: Unit tests ─────────────────────────────────────────────────────────
if [ "$RUN_UNIT" = true ]; then
    echo ""
    echo "=== Step 1: Running unit tests ==="

    COVERAGE_FILE="$COVERAGE_DATA_UNIT" python -m pytest \
        quark/contrib/embedded_quant/test/ \
        --import-mode=importlib \
        --cov=quark/contrib/embedded_quant \
        --cov-report="" \
        -W "ignore:builtin type SwigPy.* has no module attribute:DeprecationWarning" \
        -W "ignore:isinstance\\(treespec, LeafSpec\\) is deprecated:FutureWarning" \
        -W "ignore::DeprecationWarning:importlib" \
        -v \
        ${TESTS_FILTER:+-k "$TESTS_FILTER"}

    echo "=== Unit tests complete. Coverage saved to $COVERAGE_DATA_UNIT ==="
fi

# ── Step 2: System test ────────────────────────────────────────────────────────
if [ "$RUN_SYSTEM" = true ]; then
    echo ""
    echo "=== Step 2: Running system test (deep_quantization) ==="

    # ── Validate required variables ────────────────────────────────────────────
    MISSING_VARS=()

    [ -z "$SYSTEM_OUTPUT_MODEL" ] && MISSING_VARS+=("SYSTEM_OUTPUT_MODEL")

    if [ -z "$SYSTEM_MODEL_NAME" ] && [ -z "$SYSTEM_INPUT_MODEL" ]; then
        MISSING_VARS+=("SYSTEM_INPUT_MODEL or SYSTEM_MODEL_NAME")
    fi

    if [ -z "$SYSTEM_MODEL_NAME" ] && [ -z "$SYSTEM_CALIB_DATA" ]; then
        MISSING_VARS+=("SYSTEM_CALIB_DATA")
    fi

    if [ "$SYSTEM_EVAL" = "true" ] && [ -z "$SYSTEM_MODEL_NAME" ]; then
        MISSING_VARS+=("SYSTEM_MODEL_NAME (required when SYSTEM_EVAL=true)")
    fi

    if [ ${#MISSING_VARS[@]} -gt 0 ]; then
        echo "[WARNING] The following environment variables must be set to run the system test:"
        for var in "${MISSING_VARS[@]}"; do
            echo "          $var"
        done
        echo ""
        echo "        Run '$0 --help' for usage instructions."
        RUN_TIMM_SYSTEM_TESTS=true
    fi

    if [ "$SYSTEM_VINT8_QUANT" = "true" ] && [ "$SYSTEM_MX6_QUANT" = "true" ]; then
        echo "[ERROR] SYSTEM_VINT8_QUANT and SYSTEM_MX6_QUANT are mutually exclusive."
        echo "        Set at most one of them to 'true'."
        exit 1
    fi

    if [ -z "$SYSTEM_MODEL_NAME" ] && [ -n "$SYSTEM_INPUT_MODEL" ] && [ ! -f "$SYSTEM_INPUT_MODEL" ]; then
        echo "[ERROR] Input model not found: $SYSTEM_INPUT_MODEL"
        exit 1
    fi

    if [ -z "$SYSTEM_MODEL_NAME" ] && [ -n "$SYSTEM_CALIB_DATA" ] && [ ! -d "$SYSTEM_CALIB_DATA" ]; then
        echo "[ERROR] Calibration data folder not found: $SYSTEM_CALIB_DATA"
        exit 1
    fi

    if [ "$SYSTEM_EVAL" = "true" ] && [ -n "$SYSTEM_EVAL_DATA" ] && [ ! -d "$SYSTEM_EVAL_DATA" ]; then
        echo "[ERROR] Evaluation data folder not found: $SYSTEM_EVAL_DATA"
        exit 1
    fi

    mkdir -p "$(dirname "$SYSTEM_OUTPUT_MODEL")"
    [ -n "$SYSTEM_IRIZ_WORKSPACE" ] && mkdir -p "$SYSTEM_IRIZ_WORKSPACE"

    echo "=== System test parameters ==="
    echo "  Input model        : ${SYSTEM_INPUT_MODEL:-<from timm: ${SYSTEM_MODEL_NAME}>}"
    echo "  Output model       : $SYSTEM_OUTPUT_MODEL"
    echo "  Calib data         : ${SYSTEM_CALIB_DATA:-<synthetic from timm>}"
    echo "  Nb images          : $SYSTEM_NB_IMAGES"
    echo "  Image dim          : $SYSTEM_IMAGE_DIM"
    echo "  Model name         : ${SYSTEM_MODEL_NAME:-<none>}"
    echo "  VINT8 quant        : $SYSTEM_VINT8_QUANT"
    echo "  MX6 quant          : $SYSTEM_MX6_QUANT"
    echo "  Iriz workspace     : ${SYSTEM_IRIZ_WORKSPACE:-<auto temp dir>}"
    echo "  Eval               : $SYSTEM_EVAL"
    echo "  Eval data          : ${SYSTEM_EVAL_DATA:-<HuggingFace imagenet-1k>}"
    echo "  Eval HF cache dir  : ${SYSTEM_EVAL_HF_CACHE_DIR:-<default>}"
    echo "  Eval batch size    : ${SYSTEM_EVAL_BATCH_SIZE:-32}"
    echo "  Eval max samples   : ${SYSTEM_EVAL_MAX_SAMPLES:-<all>}"
    echo "  Eval print freq    : ${SYSTEM_EVAL_PRINT_FREQ:-10}"
    echo "  Eval float model   : ${SYSTEM_EVAL_FLOAT_MODEL:-false}"
    echo "  Eval use GPU       : ${SYSTEM_EVAL_USE_GPU:-false}"
    echo ""

    OPTIONAL_ARGS=()
    [ -n "$SYSTEM_MODEL_NAME" ] && OPTIONAL_ARGS+=("--model_name" "$SYSTEM_MODEL_NAME")

    if [ -z "$SYSTEM_MODEL_NAME" ] && [ -n "$SYSTEM_INPUT_MODEL" ]; then
        OPTIONAL_ARGS+=("--input_model_path" "$SYSTEM_INPUT_MODEL")
    fi

    if [ -z "$SYSTEM_MODEL_NAME" ] && [ -n "$SYSTEM_CALIB_DATA" ]; then
        OPTIONAL_ARGS+=("--calib_data_path" "$SYSTEM_CALIB_DATA")
    fi

    [ -n "$SYSTEM_IRIZ_WORKSPACE" ]  && OPTIONAL_ARGS+=("--iriz_workspace" "$SYSTEM_IRIZ_WORKSPACE")
    [ "$SYSTEM_VINT8_QUANT" = "true" ] && OPTIONAL_ARGS+=("--vint8_quant")
    [ "$SYSTEM_MX6_QUANT"   = "true" ] && OPTIONAL_ARGS+=("--mx6_quant")

    # ── Evaluation optional arguments ──────────────────────────────────────────
    if [ "$SYSTEM_EVAL" = "true" ]; then
        OPTIONAL_ARGS+=("--eval")
        [ -n "$SYSTEM_EVAL_DATA" ]           && OPTIONAL_ARGS+=("--eval_data_path"    "$SYSTEM_EVAL_DATA")
        [ -n "$SYSTEM_EVAL_HF_CACHE_DIR" ]   && OPTIONAL_ARGS+=("--eval_hf_cache_dir" "$SYSTEM_EVAL_HF_CACHE_DIR")
        [ -n "$SYSTEM_EVAL_BATCH_SIZE" ]     && OPTIONAL_ARGS+=("--eval_batch_size"   "$SYSTEM_EVAL_BATCH_SIZE")
        [ -n "$SYSTEM_EVAL_MAX_SAMPLES" ]    && OPTIONAL_ARGS+=("--eval_max_samples"  "$SYSTEM_EVAL_MAX_SAMPLES")
        [ -n "$SYSTEM_EVAL_PRINT_FREQ" ]     && OPTIONAL_ARGS+=("--eval_print_freq"   "$SYSTEM_EVAL_PRINT_FREQ")
        [ "$SYSTEM_EVAL_FLOAT_MODEL" = "true" ] && OPTIONAL_ARGS+=("--eval_float_model")
        [ "$SYSTEM_EVAL_USE_GPU"     = "true" ] && OPTIONAL_ARGS+=("--eval_use_gpu")
    fi

    python -m coverage run \
        --source=quark/contrib/embedded_quant \
        --branch \
        --data-file="$COVERAGE_DATA_SYSTEM" \
        -m examples.contrib.embedded_quant.deep_quantization \
        --output_model_path "$SYSTEM_OUTPUT_MODEL" \
        --nb_images         "$SYSTEM_NB_IMAGES" \
        --image_dim         "$SYSTEM_IMAGE_DIM" \
        "${OPTIONAL_ARGS[@]}"

    echo "=== System test complete. Coverage saved to $COVERAGE_DATA_SYSTEM ==="
fi

# ── Step 3: Timm system tests ──────────────────────────────────────────────────
if [ "$RUN_TIMM_SYSTEM_TESTS" = true ]; then
    echo ""
    echo "=== Step 3: Running predefined timm system tests ==="
    echo "  Output dir         : $TIMM_OUTPUT_DIR"
    echo "  Nb images          : $TIMM_NB_IMAGES"
    echo "  Nb epochs          : $TIMM_NB_EPOCHS"
    echo "  Models             : resnet34, mobilenetv2_100"
    echo "  Quant modes        : MX6_BF16"
    echo "  Eval               : $TIMM_EVAL"
    echo "  Eval data          : ${TIMM_EVAL_DATA:-<HuggingFace imagenet-1k>}"
    echo "  Eval HF cache dir  : ${TIMM_EVAL_HF_CACHE_DIR:-<default>}"
    echo "  Eval batch size    : $TIMM_EVAL_BATCH_SIZE"
    echo "  Eval max samples   : $TIMM_EVAL_MAX_SAMPLES"
    echo "  Eval print freq    : $TIMM_EVAL_PRINT_FREQ"
    echo "  Eval float model   : $TIMM_EVAL_FLOAT_MODEL"
    echo "  Eval use GPU       : $TIMM_EVAL_USE_GPU"
    echo "  Eval backend       : $TIMM_EVAL_BACKEND"
    echo "  Eval device        : ${TIMM_EVAL_DEVICE:-<derived from TIMM_EVAL_USE_GPU>}"
    echo ""

    # ── Validate eval arguments when TIMM_EVAL is enabled ─────────────────────
    if [ "$TIMM_EVAL" = "true" ] && [ -n "$TIMM_EVAL_DATA" ] && [ ! -d "$TIMM_EVAL_DATA" ]; then
        echo "[ERROR] TIMM_EVAL_DATA folder not found: $TIMM_EVAL_DATA"
        exit 1
    fi

    mkdir -p "$TIMM_OUTPUT_DIR"

    # ── Helper: run a single timm system test ──────────────────────────────────
    # Usage: _run_timm_test <model_name> <quant_mode>
    #   model_name  : timm model name (e.g. "resnet34", "mobilenetv2_100")
    #   quant_mode  : "vint8", "mx6", or "mx6_bf16"
    _run_timm_test() {
        local model_name="$1"
        local quant_mode="$2"
        local output_model="$TIMM_OUTPUT_DIR/${model_name}_${quant_mode}_deep_quant.onnx"

        # ── Iriz workspace ─────────────────────────────────────────────────────────
        local iriz_workspace_args=()
        local iriz_workspace="$SCRATCH_DIR/iriz_workspace/${model_name}_${quant_mode}"
        mkdir -p "$iriz_workspace" 2>/dev/null || true
        if [ -w "$iriz_workspace" ]; then
            iriz_workspace_args+=("--iriz_workspace" "$iriz_workspace")
            echo "    Iriz workspace : $iriz_workspace"
        fi

        echo "--- [TIMM] model=${model_name}  quant=${quant_mode^^}  output=${output_model} ---"

        local quant_args=()
        if [ "$quant_mode" = "vint8" ]; then
            quant_args+=("--vint8_quant")
        elif [ "$quant_mode" = "mx6_bf16" ]; then
            quant_args+=("--mx6_bf16_quant")
        else
            quant_args+=("--mx6_quant")
        fi

        # ── Calibration arguments ──────────────────────────────────────────────
        local calib_args=()
        if [ -n "$TIMM_CALIB_DATA" ] && [ -d "$TIMM_CALIB_DATA" ]; then
            calib_args+=("--calib_data_path" "$TIMM_CALIB_DATA")
            echo "    Calib data : $TIMM_CALIB_DATA"
        else
            echo "    Calib data : Tiny-ImageNet (auto fallback)"
        fi

        # ── Evaluation arguments ───────────────────────────────────────────────
        local eval_args=()
        if [ "$TIMM_EVAL" = "true" ]; then
            eval_args+=("--eval")
            [ -n "$TIMM_EVAL_DATA" ]             && eval_args+=("--eval_data_path"    "$TIMM_EVAL_DATA")
            [ -n "$TIMM_EVAL_HF_CACHE_DIR" ]     && eval_args+=("--eval_hf_cache_dir" "$TIMM_EVAL_HF_CACHE_DIR")
            eval_args+=("--eval_batch_size"       "$TIMM_EVAL_BATCH_SIZE")
            eval_args+=("--eval_max_samples"      "$TIMM_EVAL_MAX_SAMPLES")
            eval_args+=("--eval_print_freq"       "$TIMM_EVAL_PRINT_FREQ")
            [ "$TIMM_EVAL_FLOAT_MODEL" = "true" ] && eval_args+=("--eval_float_model")
            [ "$TIMM_EVAL_USE_GPU"     = "true" ] && eval_args+=("--eval_use_gpu")
            eval_args+=("--eval_backend" "$TIMM_EVAL_BACKEND")
            [ -n "$TIMM_EVAL_DEVICE" ] && eval_args+=("--eval_device" "$TIMM_EVAL_DEVICE")
        fi

        # ── Training device ────────────────────────────────────────────────────
        local device_args=()
        if [ -n "$TIMM_TRAINING_DEVICE" ]; then
            device_args+=("--training_device" "$TIMM_TRAINING_DEVICE")
            echo "    Training device : $TIMM_TRAINING_DEVICE"
        fi

        python -m coverage run \
            --source=quark/contrib/embedded_quant \
            --branch \
            --data-file="$COVERAGE_DATA_TIMM" \
            --append \
            -m examples.contrib.embedded_quant.deep_quantization \
            --model_name        "$model_name" \
            --output_model_path "$output_model" \
            --nb_images         "$TIMM_NB_IMAGES" \
            --nb_epochs         "$TIMM_NB_EPOCHS" \
            "${quant_args[@]}" \
            "${calib_args[@]}" \
            "${iriz_workspace_args[@]}" \
            "${device_args[@]}" \
            "${eval_args[@]}"

        echo "--- [TIMM] ${model_name} ${quant_mode^^} complete ---"
        echo ""
    }

    # ── resnet34 VINT8 ────────────────────────────────────────────────────────
    # _run_timm_test "resnet34" "vint8"

    # ── vgg16 VINT8 ───────────────────────────────────────────────────────────
    # _run_timm_test "vgg16" "vint8"

    # ── resnet34 MX6_BF16 ───────────────────────────────────────────────────
    # _run_timm_test "resnet34" "mx6_bf16"

    # ── mobilenetv2_100 MX6_BF16 ──────────────────────────────────────────────
    _run_timm_test "mobilenetv2_100" "mx6_bf16"

    echo "=== Timm system tests complete. Coverage saved to $COVERAGE_DATA_TIMM ==="
fi

# ── Step 4: Combine coverage data ─────────────────────────────────────────────
echo ""
echo "=== Step 4: Combining coverage data ==="

DATA_FILES=()
[ "$RUN_UNIT"              = true ] && [ -f "$COVERAGE_DATA_UNIT"   ] && DATA_FILES+=("$COVERAGE_DATA_UNIT")
[ "$RUN_SYSTEM"            = true ] && [ -f "$COVERAGE_DATA_SYSTEM" ] && DATA_FILES+=("$COVERAGE_DATA_SYSTEM")
[ "$RUN_TIMM_SYSTEM_TESTS" = true ] && [ -f "$COVERAGE_DATA_TIMM"   ] && DATA_FILES+=("$COVERAGE_DATA_TIMM")

if [ ${#DATA_FILES[@]} -eq 0 ]; then
    echo "[ERROR] No coverage data files found."
    exit 1
fi

if [ ${#DATA_FILES[@]} -eq 1 ]; then
    cp "${DATA_FILES[0]}" "$COVERAGE_DATA_COMBINED"
    echo "Single coverage source — no combination needed."
else
    python -m coverage combine \
        --data-file="$COVERAGE_DATA_COMBINED" \
        "${DATA_FILES[@]}"
    echo "Combined: ${DATA_FILES[*]} -> $COVERAGE_DATA_COMBINED"
fi

# ── Step 5: Generate reports ───────────────────────────────────────────────────
echo ""
echo "=== Step 5: Generating coverage reports ==="

python -m coverage report \
    --data-file="$COVERAGE_DATA_COMBINED" \
    --include="quark/contrib/embedded_quant/*" \
    --show-missing

python -m coverage html \
    --data-file="$COVERAGE_DATA_COMBINED" \
    --include="quark/contrib/embedded_quant/*" \
    -d "$HTML_DIR"

python -m coverage xml \
    --data-file="$COVERAGE_DATA_COMBINED" \
    --include="quark/contrib/embedded_quant/*" \
    -o "$COVERAGE_XML_PATH"

echo ""
echo "=== Coverage reports generated ==="
echo "  HTML : $HTML_DIR/index.html"
echo "  XML  : $COVERAGE_XML_PATH"
echo ""
echo "=== In VSCode: Ctrl+Shift+P -> 'Coverage Gutters: Display Coverage' ==="
