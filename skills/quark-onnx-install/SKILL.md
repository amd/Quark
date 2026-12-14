---
name: quark-onnx-install
description: >
  Install or verify the correct ONNX Runtime build (and the matching `onnx` package) for a user's
  accelerator backend before Quark ONNX-flow usage. Trigger for "install onnxruntime",
  "pip install onnxruntime", "set up onnxruntime for ROCm", "set up onnxruntime for CUDA",
  "onnxruntime-gpu vs onnxruntime", "onnx version mismatch", "CPU-only onnxruntime installed",
  "onnxruntime providers list missing CUDAExecutionProvider/ROCMExecutionProvider", failures importing
  `onnxruntime`, or any request to get the correct ONNX Runtime build running. Also trigger when
  quark-install reports that ONNX Runtime is missing or mismatched before proceeding with the
  ONNX-to-ONNX flow.
---

# Quark ONNX Install

## Purpose

Install the correct ONNX Runtime build for the user's accelerator backend, plus the matching `onnx`
package and supporting tooling (`onnxslim`, `onnxscript`). ONNX Runtime must be installed before
Quark's ONNX-to-ONNX flow because Quark uses ORT as the calibration / inference engine and registers
custom ops (`BFPQuantizeDequantize`, `MXQuantizeDequantize`, `Extended*`) into it. Getting this wrong —
installing the CPU build on a GPU machine, or installing both `onnxruntime` and `onnxruntime-gpu`
side-by-side — causes EP-not-available errors, silent CPU fallback, or import-time DLL conflicts that
are hard to diagnose later.

This skill handles ONNX Runtime setup only. It does not install `amd-quark` itself, analyze or
quantize a model, or modify Quark package/source files.

## Scope and self-sufficiency

Detect the hardware, choose one ONNX Runtime variant, obtain approval, execute, and verify. Do not
require a Quark source checkout, another skill, or pre-generated workflow artifacts: everything
needed to decide is gathered by the read-only commands in Step 1.

## Inputs

- The exact Python interpreter to modify.
- Accelerator facts: CPU-only, CUDA major+minor, or ROCm major+minor. If not supplied, detect them
  in Step 1 rather than assuming.
- Optional: whether the OGA / GenAI LLM flow is needed.

## Outputs: onnx_install_result.json

Records the installed ONNX Runtime build, accelerator backend tag, the `onnx` package version, and
verification status. Write it into the user's working directory, validated against
[`references/contracts/onnx_install_result.schema.json`](references/contracts/onnx_install_result.schema.json).

```json
{
  "status": "ok",
  "onnxruntime_package": "onnxruntime-gpu",
  "onnxruntime_version": "1.23.2",
  "accelerator_tag": "cuda-12",
  "onnx_version": "1.18.0",
  "onnxslim_version": "0.1.84",
  "onnxscript_version": "0.1.0",
  "verification": {
    "import_onnx_ok": true,
    "import_onnxruntime_ok": true,
    "available_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "expected_provider_present": true,
    "custom_ops_compile_ok": true
  }
}
```

On failure, set `status: "failed"` and include a `failure_reason` with the exact failing verification
command.

## Python Version Requirements

- **Supported**: Python 3.11, 3.12, 3.13
- **Not supported**: Python 3.14+
- **Recommended for new setups**: Python 3.13 via Miniforge/Miniconda

## Package Version Matrix

These are the ranges this skill installs within:

| Package | Range |
|---------|-------|
| `onnx` | `>=1.21.0, <=1.22.0` |
| `onnxruntime*` | `>=1.22.2, <=1.25.1` |
| `onnxslim` | `>=0.1.84` |
| `onnxscript` | unpinned |

The matrix moves with each Quark release. Treat the installed `amd-quark` as the authority when the
two disagree, and resolve the actual constraint from the installed distribution rather than guessing:

```bash
"<PYTHON>" -m pip show amd-quark
"<PYTHON>" -m pip install --dry-run "amd-quark[onnx]"   # surfaces the real pins without installing
```

If a Quark source checkout happens to be available, `tools/ci/install_onnxruntime.sh`,
`docs/source/install.rst`, and `requirements.txt` carry the same matrix and can be cross-checked —
but a checkout is **not** required to run this skill, and its absence is not a blocker.

### Accelerator → variant mapping

| Detected accelerator | Variant to install | Expected execution provider |
|---|---|---|
| CPU only | `onnxruntime` | `CPUExecutionProvider` |
| CUDA 12.x / 13.x | `onnxruntime-gpu` (default PyPI build) | `CUDAExecutionProvider` |
| CUDA 11.x | `onnxruntime-gpu` from the CUDA-11 index | `CUDAExecutionProvider` |
| ROCm 6.x | `onnxruntime_rocm` (AMD Artifactory wheel) | `ROCMExecutionProvider` |
| ROCm 7.x and above | `onnxruntime` (CPU variant) | `CPUExecutionProvider` only — ROCm EP unavailable by design |

### Install command patterns

#### CPU

```bash
pip install "onnxruntime>=1.22.2,<=1.25.1"
pip install "onnx>=1.21.0,<=1.22.0" "onnxslim>=0.1.84" onnxscript
```

#### CUDA 12.x / 13.x

```bash
pip install onnxruntime-gpu                # default pypi build targets recent CUDA
pip install "onnx>=1.21.0,<=1.22.0" "onnxslim>=0.1.84" onnxscript
```

#### CUDA 11.x

```bash
pip install --no-cache-dir onnxruntime-gpu \
  --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-11/pypi/simple/
pip install "onnx>=1.21.0,<=1.22.0" "onnxslim>=0.1.84" onnxscript
```

#### ROCm 6.x

Internal `onnxruntime_rocm` wheel from AMD Artifactory (no pypi build):

```bash
# Wheel pattern: onnxruntime_rocm-<ort_ver>-cp<py_ver>-*.whl
# Base URL:      https://xcoartifactory.xilinx.com/artifactory/uai-pip-local/onnxruntime/rocm-<ver>
```

This host is on the AMD internal network. If the user cannot reach
`xcoartifactory.xilinx.com`, **stop** and surface the gap — do not silently fall back to a CPU
build.

#### ROCm 7.x and above

Build incompatibilities mean the CPU variant is used:

```bash
pip install "onnxruntime>=1.22.2,<=1.25.1"   # CPU variant; ROCm EP not available in this case
pip install "onnx>=1.21.0,<=1.22.0" "onnxslim>=0.1.84" onnxscript
```

Make this trade-off explicit to the user (no `ROCMExecutionProvider`, calibration runs on CPU).

#### Optional: ONNX Runtime GenAI (OGA flow for LLM models)

```bash
pip install onnxruntime-genai
```

#### Optional: ONNX Runtime Extensions

```bash
pip install onnxruntime-extensions
```

**Critical**: Never install both `onnxruntime` and `onnxruntime-gpu` (or `onnxruntime_rocm`) into the
same environment — pip allows it but the imports collide and ORT may load the wrong shared library.
If a different variant is already installed, **uninstall it first** (`pip uninstall -y onnxruntime
onnxruntime-gpu onnxruntime_rocm onnxruntime-genai`).

## C++ Compiler Requirement

Quark's ONNX custom-ops library (`quark.onnx.operators.custom_ops`, providing `BFPQuantizeDequantize`,
`MXQuantizeDequantize`, `Extended*`) is **compiled on first import** using the local toolchain. This
must succeed for any BFP / MX / Extended quant scheme to work.

| OS | Required compiler |
|----|-------------------|
| Linux | `g++` (`apt install g++` on Ubuntu) |
| Windows | Visual Studio 2022+ with the *Desktop development with C++* workload (use the Developer Command Prompt) |

For GPU kernels, set the corresponding env var so the compiler can find headers:

- ROCm: `export ROCM_PATH=/opt/rocm`
- CUDA: `export CUDA_HOME=/usr/local/cuda`

Verify the compile by running:

```bash
python -c "import quark.onnx.operators.custom_ops"
```

This check requires `amd-quark` to already be installed. If it is not, record
`custom_ops_compile_ok` as `null` with a note, rather than reporting a failure that is really a
missing Quark install.

## Rules

- **Always detect the accelerator before choosing the ORT variant.** The entire install plan depends
  on getting this right (CPU `onnxruntime`, CUDA `onnxruntime-gpu`, ROCm 6.x `onnxruntime_rocm`,
  ROCm 7.x falls back to CPU `onnxruntime`). Detect it with Step 1; do not assume.
- **Bind ORT variant and accelerator to the same backend.** Never mix `onnxruntime-gpu` (CUDA) with a
  ROCm environment or vice versa. If multiple `onnxruntime*` variants are detected installed,
  uninstall all of them before installing the correct one.
- **Pin within the supported ranges.** Versions outside these ranges silently break Quark's QDQ
  insertion or custom-op registration.
- **Never skip verification.** After installation, always run the verification commands below,
  including the custom-ops compile check when `amd-quark` is present.
- **If the accelerator or AMD Artifactory access is unclear, stop after the plan.** Present the
  install plan, state the specific unknown, and ask the user to confirm. Do not execute, and do not
  silently pick CPU to get unblocked.
- **Show exact commands before execution.** The user should see every `pip uninstall` /
  `pip install` command, every version, and every `--extra-index-url` before anything runs.

## Interaction Flow

### Step 1 — Inspect the environment (read-only)

Resolve `<PYTHON>` to the exact interpreter that would be modified. Quote paths containing spaces.

```bash
"<PYTHON>" -c "import platform, sys; print('executable:', sys.executable); print('python:', platform.python_version()); print('os:', platform.platform()); print('machine:', platform.machine())"
"<PYTHON>" -m pip --version
"<PYTHON>" -m pip list | grep -Ei "^(onnx|onnxruntime|onnxruntime-gpu|onnxruntime_rocm|onnxruntime-genai|onnxslim|onnxscript|amd-quark) "
"<PYTHON>" -c "import onnx; print('onnx:', onnx.__version__)"
"<PYTHON>" -c "import onnxruntime as ort; print('ORT:', ort.__version__); print('EPs:', ort.get_available_providers())"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
nvcc --version
rocm-smi --showproductname
hipcc --version
```

Run only the hardware commands available on the host; command-not-found is evidence, not permission
to install utilities. A failing `import onnx` / `import onnxruntime` is also evidence — record it
and continue the intake.

#### Checkpoint — Confirm the target backend

Stop and ask before planning if Python is unsupported (3.14+), the accelerator is ambiguous, more
than one `onnxruntime*` variant is installed, or ROCm 6.x is detected but Artifactory reachability
is unknown.

Ask: "I found `<EVIDENCE>`. Shall I install the matching `<VARIANT>` build, or do you explicitly
want the CPU variant?"

### Step 2 — Plan

Present the accelerator-specific ONNX Runtime install command, the `onnx` / `onnxslim` /
`onnxscript` commands, the C++ compiler check, and (if relevant) the GenAI add-on. Justify each
version against the matrix above and against what Step 1 found installed.

### Step 3 — Confirm

Required before any package change. Show: what will be uninstalled, what will be installed, which
`--extra-index-url` will be used, and which environment will be modified.

### Step 4 — Execute

Run uninstall (if a conflicting variant is present), then the install commands.

### Step 5 — Verify

Run all verification commands. Report pass/fail for each, especially the expected EP being present
in `get_available_providers()` and the custom-ops compile succeeding. Write
`onnx_install_result.json`.

## Verification Commands

```bash
# onnx package check
python -c "import onnx; print('onnx:', onnx.__version__)"

# onnxruntime check + EP list
python -c "import onnxruntime as ort; print('ORT:', ort.__version__); print('EPs:', ort.get_available_providers())"

# Expected EPs (assert at least one of these is in the list):
#   CPU:       'CPUExecutionProvider'
#   CUDA:      'CUDAExecutionProvider' (and 'CPUExecutionProvider')
#   ROCm 6.x:  'ROCMExecutionProvider' (and 'CPUExecutionProvider')
#   ROCm 7.x:  'CPUExecutionProvider' only (no ROCm EP — by design)

# Exactly one onnxruntime variant must be present
python -m pip list | grep -Ei "^onnxruntime"

# Quark ONNX custom-ops compile (first run triggers compilation; needs amd-quark installed)
python -c "import quark.onnx.operators.custom_ops"

# Optional: GenAI for LLM OGA flow
python -c "import onnxruntime_genai; print('GenAI:', onnxruntime_genai.__version__)"
```

## Recovery

- **If `get_available_providers()` does not include the expected accelerator EP**: The CPU build of
  `onnxruntime` was installed instead of the GPU build (or both variants are present). Show the
  exact uninstall + reinstall commands.
- **If both `onnxruntime` and `onnxruntime-gpu` are installed**: Uninstall both (`pip uninstall -y
  onnxruntime onnxruntime-gpu onnxruntime_rocm`), then reinstall only the correct variant.
- **If `import quark.onnx.operators.custom_ops` fails to compile**: Check `g++` (Linux) or VS 2022
  (Windows) is installed and on PATH; for GPU builds, check `ROCM_PATH` / `CUDA_HOME` is set.
- **If `import quark.onnx...` raises `ModuleNotFoundError: No module named 'quark'`**: `amd-quark`
  is not installed. That is outside this skill's scope — install Quark first, then re-run the
  custom-ops check.
- **If `onnx` import succeeds but Quark complains about a schema mismatch**: `onnx` version is
  outside `>=1.21.0,<=1.22.0`. Reinstall to a pinned version inside the range.
- **If on ROCm 6.x and the Artifactory wheel is unreachable**: The user is off the AMD internal
  network. Surface the gap — do not silently install the CPU variant. Document the ROCm-EP loss
  before proceeding if the user accepts CPU fallback.
- **If Python version is wrong**: Recommend creating a new conda environment with a supported
  version (3.11, 3.12, or 3.13).

## Windows-Specific Notes

- ROCm is not supported on Windows — only CUDA and CPU variants of ONNX Runtime are available.
- The custom-ops library compile requires Visual Studio 2022+ with the *Desktop development with
  C++* workload. Use the Developer Command Prompt or set the build-tool paths via the developer
  command file.
- If pip fails with long path errors when installing `onnx` / `onnxruntime`: enable Win32 long
  paths via Group Policy Editor (Computer Configuration > Administrative Templates > System >
  Filesystem > Enable Win32 long paths).
- WSL2 with Ubuntu is recommended as an alternative for Windows users who need ROCm.

## Provenance

Maintainer drift-check references into the Quark source tree. These are **not** runtime
dependencies of this skill:

- `tools/ci/install_onnxruntime.sh`
- `docs/source/install.rst`
- `requirements.txt`
- `quark/onnx/operators/custom_ops/build_custom_ops.py`
