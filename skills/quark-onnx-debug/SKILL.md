---
name: quark-onnx-debug
description: >
  Diagnose failed Quark ONNX installation, calibration, quantization, custom-op compilation, or
  export attempts. Use when the user reports an error, stack trace, invalid artifact, missing
  dependency, ORT execution-provider mismatch, silent CPU fallback, OOM during calibration,
  custom-op load failure (BFPQuantizeDequantize / MXQuantizeDequantize / Extended*), or unexpected
  quantization results from the ONNX flow. Trigger for "Quark ONNX error", "onnxruntime error",
  "quantize_static failed", "calibration crashed", "CUDAExecutionProvider not available",
  "ROCMExecutionProvider not available", "custom op library load failed", "model.onnx larger than
  2GB", "external data not found", "AdaRound diverged", "GPTQ ONNX failed", "QuaRot failed",
  "NPU power-of-2 scale", any Python traceback mentioning quark.onnx / onnxruntime / onnx.
---

# Quark ONNX Debug

## Purpose

Convert ONNX-flow failures into a structured diagnostic report with the smallest safe recovery path.
Debugging Quark ONNX issues is tricky because errors can originate from many layers — Python
environment, the `onnx` package version, the installed `onnxruntime*` variant, custom-op
compilation, CUDA / ROCm / NPU EPs, calibration data plumbing, graph optimization, or the chosen
quantization config itself. This skill systematically narrows down the root cause.

This skill diagnoses and proposes fixes. It does not reinstall packages, rebuild custom ops, or
re-run quantization without explicit user approval, and it never modifies Quark package/source
files.

## Inputs

- **Required**: the error message and full stack trace from the failing run.
- **Required**: the exact command or `ModelQuantizer` / `quantize_static` invocation that triggered it.
- **Helpful**: the model path and size, the `QuantizationConfig` / preset name, the chosen
  `execution_providers`, and the calibration data reader class.

Do not require pre-existing workflow artifacts. Gather environment state directly with the
Diagnostic Commands below.

## Supported version ranges

Several failure modes are version mismatches. The supported ranges move with each Quark release, so
read them from the installed `amd-quark` instead of asserting them from memory. `onnx` is a base
requirement; `onnxruntime` is declared only by the `cli` extra, and its range applies to every
variant (`onnxruntime`, `onnxruntime-gpu`, `onnxruntime_rocm`):

```bash
python3 - <<'PY'
import re
from importlib.metadata import PackageNotFoundError, metadata, requires

try:
    print("Requires-Python:", metadata("amd-quark")["Requires-Python"])
    lines = requires("amd-quark") or []
except PackageNotFoundError:
    lines = []
    print("amd-quark: not installed")
for line in lines:
    if re.split(r"[^\w.-]", line, maxsplit=1)[0].lower() in {"onnx", "onnxruntime"}:
        print(line)
PY
```

"Within the declared range" below means these ranges. When `amd-quark` is not installed, read the
same metadata from the release that would be installed, without changing anything:
`python3 -m pip install --dry-run --no-deps --ignore-installed --quiet --report - "amd-quark"`
prints JSON whose `install[0].metadata` holds `requires_python` and `requires_dist`. On an
unsupported Python that dry run fails instead, and pip's error names the `Requires-Python` it
rejected. Do not substitute a range from memory.

## Outputs

Two files, both written into the user's working directory:

1. `validation_report.md` — the human-readable diagnosis, in the shape below.
2. `validation_report.json` — the same finding in machine-readable form, validated against
   [`references/contracts/validation_report.schema.json`](references/contracts/validation_report.schema.json).
   The schema is a JSON object contract, so it describes this file and not the markdown one.

```json
{
  "status": "failed",
  "summary": "CPU-only onnxruntime is installed on a CUDA host, so CUDAExecutionProvider is unavailable during calibration.",
  "evidence": [
    "pip list | grep onnxruntime -> onnxruntime 1.23.2 only, no -gpu variant",
    "ort.get_available_providers() -> ['CPUExecutionProvider']",
    "nvidia-smi -> NVIDIA A100, driver 550.54, CUDA 12.4, GPU idle"
  ],
  "applied_fixes": [],
  "next_actions": [
    "Uninstall every onnxruntime variant, then install exactly one onnxruntime-gpu build.",
    "Re-import quark.onnx.operators.custom_ops to rebuild custom ops against the new runtime.",
    "Confirm CUDAExecutionProvider appears in get_available_providers() before re-running calibration."
  ]
}
```

`status` is one of `success`, `partial`, or `failed`. Leave `applied_fixes` empty until the user
has approved and the fix has actually run.

The markdown report:

```text
# Debug Report

## Error Summary
<exact error, and the call that produced it>

## Classification
<install | ort-runtime | custom-op | model-loading | calibration | config | algorithm | npu | export>

## Root Cause
<one or two sentences>

## Evidence
- <command run> → <output that confirms the cause>

## Fix
<smallest safe change, as exact commands>

## Prevention
<what would have avoided this>
```

## Common Error Patterns

### Installation Errors

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| `ModuleNotFoundError: No module named 'quark'` | Quark not installed or wrong Python env | `pip install amd-quark` or activate correct conda env |
| `ModuleNotFoundError: No module named 'onnxruntime'` | ONNX Runtime not installed | Install the single ORT variant matching the accelerator (see the EP table below) |
| `ModuleNotFoundError: No module named 'onnx'` | `onnx` package not installed | Install `onnx` within the declared range |
| `ImportError: quark.onnx.operators.custom_ops` / compile failure | Missing C++ compiler (Linux `g++`, Windows VS 2022) or `ROCM_PATH`/`CUDA_HOME` unset for GPU build | `apt install g++` (Linux), install VS 2022 (Windows), `export ROCM_PATH=/opt/rocm` or `export CUDA_HOME=/usr/local/cuda` |
| Both `onnxruntime` and `onnxruntime-gpu` (or `_rocm`) installed | Variant collision — wrong EP loads | `pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime_rocm`, then reinstall the single correct variant |
| `onnx` schema / `opset` errors at import | `onnx` outside the supported range | Reinstall `onnx` within the declared range |
| `onnxruntime` ABI / symbol errors when loading custom ops | ORT version outside the supported range (custom ops built against a different ABI) | Reinstall ORT within the declared range, then re-trigger custom-ops compile |

### ONNX Runtime / Execution Provider Errors

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| `get_available_providers()` lacks `CUDAExecutionProvider` | CPU `onnxruntime` installed on a CUDA box | Reinstall `onnxruntime-gpu` |
| `get_available_providers()` lacks `ROCMExecutionProvider` on ROCm 6.x | Wrong variant (need `onnxruntime_rocm`, which has no PyPI build) | Reinstall `onnxruntime_rocm` |
| `ROCMExecutionProvider` missing on ROCm 7.x | **By design** — ROCm 7.x falls back to CPU `onnxruntime` (build incompatibility) | Document the CPU-only fallback; do not attempt a ROCm wheel install |
| Silent CPU fallback (no GPU utilization during calibration) | EP not requested or unavailable | Pass `execution_providers=['CUDAExecutionProvider']` / `['ROCMExecutionProvider']` explicitly; verify with `get_available_providers()` |
| `Failed to load library libonnxruntime_providers_cuda.so` | CUDA toolkit version mismatch with `onnxruntime-gpu` build, or CUDA / cuDNN missing from the system when it was installed without its `[cuda,cudnn]` extras | Match `onnxruntime-gpu` to the system CUDA major (PyPI wheels target CUDA 12 up to 1.26.x and CUDA 13 from 1.27.0; other CUDA majors come from the `onnxruntime-cuda-<MAJOR>` feeds) |
| `RuntimeError: ... onnxruntime::rocm::...` | ROCm driver / library mismatch | Verify `rocm-smi` matches the wheel's ROCm version |

### Custom Op Errors

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| `RuntimeError: Failed to load custom op library` | Custom-ops library was not compiled, or compiled against a different ORT version | Re-run `python -c "import quark.onnx.operators.custom_ops"` and inspect the compile output |
| `Op (BFPQuantizeDequantize) ... is not a registered function/op` | The session was created without registering Quark's custom-op library | Use `quark.onnx.ModelQuantizer` / `quantize_static`, or pass the custom-op `.so`/`.dll` via `SessionOptions.register_custom_ops_library()` |
| Custom-op symbol-not-found on GPU but works on CPU | GPU kernel of the custom op was not built (missing `ROCM_PATH` / `CUDA_HOME` at compile time) | Set the env var, delete the cached `.so`/`.dll`, re-import to recompile |

### Model Loading / Shape Errors

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| `FileNotFoundError: Input model file ... does not exist.` | Wrong `model_input` path | Check absolute path to `model.onnx` |
| `onnx.onnx_cpp2py_export.checker.ValidationError` | Model fails ONNX schema check | Run `onnx.checker.check_model()` to localize; rebuild the model with a compatible opset |
| `Message ... exceeds 2GB` / ProtoBuf size error | Model > 2 GB without external data | Save with `save_as_external_data=True`; pass `use_external_data_format=True` to the quantizer |
| `external data file not found` | `.onnx` moved but `.onnx_data` / weight blobs left behind | Move the model directory as a whole, or re-export with external data adjacent |
| Shape-inference failure | Incomplete shapes in the model | Run `quark.onnx.tools.fix_shapes` / `onnx.shape_inference.infer_shapes` before quantization |

### Calibration Errors

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| `ValueError: The data reader should implement the '__len__' method to provide the data size.` | Custom `CalibrationDataReader` missing `__len__` | Implement `__len__` returning sample count |
| `ValueError: No data is collected.` | Data reader yielded zero batches before exhaustion | Check reader's `get_next()` returns at least one batch |
| `TypeError: compute_data must return a TensorsData not <...>` | Custom calibrator subclass returned wrong type | Return `onnxruntime.quantization.calibrate.TensorsData` |
| `ValueError: No collector created and can't generate calibration data.` | `collect_data()` never called before `compute_data()` | Call `collect_data()` first, or use `ModelQuantizer.quantize_model()` which handles the order |
| `ValueError: Invalid averaging constant, which should not be < 0 or > 1.` | `moving_average=True` with out-of-range constant | Use a value in `[0, 1]`, typically `0.01` |
| `ValueError: Unsupported calibration method` | Typo or unsupported `CalibrationMethod` | Check the `CalibrationMethod` enum in `quark.onnx.quantization.config.config` |
| OOM during calibration | Activation cache too large | Set `optimize_mem=True` (disk cache) and/or `optimize_disk=True`; reduce `worker_num` if memory bound; reduce calibration sample count |

### Quantization Config Errors

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| `ValueError: Only ExtendedQuantFormat.QDQ supports wide bits quantization types.` | INT16/UINT16/INT32 with `QuantFormat.QOperator` | Switch to `ExtendedQuantFormat.QDQ` |
| `ValueError: Fast finetune does not support int4 or uint4.` | AdaRound/AdaQuant + INT4 weights | Disable fast-finetune for INT4, or use GPTQ instead |
| `ValueError: Invalid quant overrides ... for tensor ...` | Tensor name in `extra_options['QuantOverrides']` not in the graph | Verify tensor name with `onnx.load(...).graph` |
| `ValueError: The per-channel quant override ... can not be applied on <quant_type>` | Per-channel override on a quant type that doesn't support it (e.g., FP types, block formats) | Remove per-channel from that override |
| `ValueError: For the crypto mode, the input model should be in onnx.ModelProto format.` | `crypto_mode=True` with a file path | Load model first: `model = onnx.load(path)` |
| `ValueError: quantization config must be one of Config and QConfig.` | Passed a dict or wrong type | Build a `quark.onnx.quantization.config.Config` or `QConfig` |
| `ValueError: Unexpected config name: <X>` | Typo in `get_default_config(<X>)` preset name | Pick from `DefaultConfigMapping` (XINT8, S8S8_AAWS, A8W8, A16W8, BF16, BFP16, MX4/6/9, MXFP8/6/4, …) |
| `nodes_to_quantize` ignored | Node names don't match graph after pre-processing (NCHW→NHWC, BN folding) | Run pre-processing first, dump the post-preprocess graph, then re-select node names |

### Algorithm Errors

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| AdaRound / AdaQuant device mismatch | `optim_device='cuda:0'` but no `CUDAExecutionProvider` available | Either set `optim_device='cpu'` or fix the ORT install |
| AdaRound / AdaQuant divergence (loss → NaN/Inf) | LR too high for the model, or activation outliers | Lower `learning_rate`, enable `CLE` pre-processing first |
| GPTQ shape mismatch | Group-size doesn't divide the weight dimension | Pick a `group_size` that divides the weight's reduction dim (commonly 32, 64, 128) |
| SmoothQuant alpha range | `SmoothAlpha` outside `[0, 1]` | Use a value in `[0.5, 0.85]` for LLMs |
| QuaRot rotation config invalid | Missing rotation pair definitions | Provide the rotation pairs in the algorithm config |
| `AutoSearchPro: 'model_input' can not be None.` | Search invoked without a model | Pass the model path or `ModelProto` |
| `AutoSearchPro: 'calib_data_reader' can not be None.` | Search invoked without calibration data | Provide a `CalibrationDataReader` |
| `AutoSearchPro: Unsupported search_algo` | Sampler typo | Use `'TPE'` or `'Grid'` |

### NPU-Specific Errors (Ryzen AI / VAI)

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| Power-of-2 scale validation failure | Non-PoF2 scale produced for an NPU target | Use a PoF2 calibrator (`PowOfTwoCalibrater` MinMSE / NonOverflow); confirm `enable_npu_cnn=True` |
| `enable_npu_cnn=True` but model has unsupported ops | NPU CNN backend doesn't support the op | Fold / replace via `quark.onnx.tools.*` |
| NCHW vs NHWC mismatch | NPU expects NHWC but model is NCHW | Run `quark.onnx.tools.convert_nchw_to_nhwc` before quantization |
| `enable_dpu` deprecated warning | Old API | Switch to `enable_npu_cnn=True` |

### Export / Post-quantization Errors

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| `PermissionError` on output dir | No write permission | Check output directory permissions |
| Quantized model > 2 GB and external data not written | `use_external_data_format=False` on a large model | Set `use_external_data_format=True` |
| Inference using the quantized model errors on a custom op | Deployment env missing Quark's custom-ops library | Ship the compiled `.so`/`.dll` and register via `SessionOptions.register_custom_ops_library()` |

## Accelerator → ORT variant reference

Several fixes above end in "install the correct variant". That mapping is:

| Detected accelerator | Variant | Expected EP |
|---|---|---|
| CPU only | `onnxruntime` | `CPUExecutionProvider` |
| CUDA 13.x | `onnxruntime-gpu` 1.27.0 or newer from PyPI | `CUDAExecutionProvider` |
| CUDA 12.x | `onnxruntime-gpu` up to 1.26.x from PyPI, or 1.27.0 or newer from the `onnxruntime-cuda-12` feed | `CUDAExecutionProvider` |
| CUDA 11.x | `onnxruntime-gpu` from the `onnxruntime-cuda-11` feed | `CUDAExecutionProvider` |
| ROCm 6.x on Linux | `onnxruntime_rocm`; no PyPI build, only a wheel or index the user supplies | `ROCMExecutionProvider` |
| ROCm 7.x+, or an AMD GPU on Windows | `onnxruntime` (CPU variant) | `CPUExecutionProvider` only, by design |

The feeds are `https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-<MAJOR>/pypi/simple/`.
Pick the version within the declared range.

Never leave two `onnxruntime*` variants installed at once.

## Diagnostic Process

1. **Read the error** — capture the exact error message, full stack trace, and the command or
   `quantize_static` / `ModelQuantizer` call that triggered it.
2. **Identify the layer** — installation / ORT runtime / custom-op / model loading / calibration /
   config validation / algorithm / NPU-specific / export.
3. **Check the environment** — Python version, `onnx` version, installed `onnxruntime*` variants
   and versions, available EPs, Quark version, accelerator (CUDA major / ROCm major), whether the
   custom-ops library compiled.
4. **Match against known patterns** — use the tables above.
5. **Propose the fix** — smallest change that resolves the issue without side effects.

## Diagnostic Commands

```bash
# Environment snapshot
python -c "
import sys; print('Python:', sys.version.split()[0])
try:
    import onnx; print('onnx:', onnx.__version__)
except Exception as e: print('onnx: not installed', e)
try:
    import onnxruntime as ort
    print('onnxruntime:', ort.__version__)
    print('EPs:', ort.get_available_providers())
except Exception as e: print('onnxruntime: not installed', e)
try:
    import quark; print('Quark:', quark.__version__)
except Exception as e: print('Quark: not installed', e)
try:
    import quark.onnx; print('quark.onnx loaded from', quark.onnx.__file__)
except Exception as e: print('quark.onnx: load failed', e)
"

# Confirm only ONE onnxruntime variant is installed
pip list 2>/dev/null | grep -iE '^(onnx|onnxruntime|onnxslim|onnxscript|onnxruntime-genai|onnxruntime_rocm|onnxruntime-extensions)\b'

# Force custom-ops compile (first import) and capture failures
python -c "import quark.onnx.operators.custom_ops" 2>&1 | tail -30

# Model sanity check
python -c "
import onnx, sys
m = onnx.load(sys.argv[1])
print('opset:', [(o.domain or 'ai.onnx', o.version) for o in m.opset_import])
print('inputs:', [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
onnx.checker.check_model(m, full_check=False)
print('checker: OK')
" path/to/model.onnx

# GPU memory status
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null
rocm-smi --showmemuse 2>/dev/null
```

## Rules

- **Always ask for the full error message and the call that was run.** Partial errors lead to wrong
  diagnoses. For ONNX, also ask for: the `QuantizationConfig` / preset name, the model path and
  size, the chosen `execution_providers`, and the calibration data reader class.
- **Do not guess the fix.** Narrow down the root cause first, then propose a specific solution.
- **Distinguish "EP not available" from "EP available but not requested".** Both cause silent CPU
  fallback. Check `ort.get_available_providers()` *and* the providers actually passed to the
  session.
- **Confirm before mutating.** If the fix involves reinstalling `onnxruntime*`, rebuilding the
  custom-ops library, or re-running an hour-long calibration, present the plan and get
  confirmation.
- **Consider cascading effects.** Bumping `onnxruntime` may force a custom-ops rebuild and may break
  ABI with the current `onnx` pin. Bumping `onnx` outside the supported range may break Quark's QDQ
  insertion. Always check both ranges together before proposing a version change.
- **For ROCm 7.x with no ROCM EP, this is by design.** Do not propose a "fix" that downgrades to
  ROCm 6.x unless the user asks; instead document the CPU-fallback trade-off.

## Interaction Flow

1. **Gather evidence**: error message, stack trace, exact call, model size, config, EPs.
2. **Classify**: install / custom-op / ORT runtime / model / calibration / config / algorithm /
   NPU / export.
3. **Diagnose**: match against known patterns and run diagnostic commands if needed.
4. **Propose fix**: present the smallest change that resolves the issue.
5. **Confirm**: get user approval before reinstalls, custom-ops rebuilds, or long recalibrations.
6. **Verify**: after the fix, re-run the failing step (or a smaller smoke variant) to confirm
   resolution.

## Worked Example: CUDA EP missing during calibration

**Error Summary** — `onnxruntime.capi.onnxruntime_pybind11_state.RuntimeException: ...
CUDAExecutionProvider is not in the list of available providers` raised from
`ModelQuantizer.quantize_model()` on a CUDA 12 box.

**Root Cause** — CPU `onnxruntime` was installed instead of `onnxruntime-gpu`;
`get_available_providers()` returns `['CPUExecutionProvider']` only.

**Evidence** — three read-only checks, each contradicting the error's surface reading:

- `pip list | grep onnxruntime` shows `onnxruntime 1.23.2` only (no `-gpu` variant).
- `python -c "import onnxruntime as ort; print(ort.get_available_providers())"` →
  `['CPUExecutionProvider']`.
- `nvidia-smi` reports a healthy CUDA 12.4 driver and an idle GPU.

**Fix** — reinstall the correct variant for the CUDA 12 path. Pin a version within the declared
range: 1.23.2 here, which as a release before 1.27.0 has a PyPI wheel that targets CUDA 12. An
unpinned install would pull a CUDA 13 wheel that cannot load on this driver:

```bash
pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime_rocm
pip install --no-cache-dir "onnxruntime-gpu==1.23.2"
python -c "import onnxruntime as ort; print(ort.get_available_providers())"   # expect CUDAExecutionProvider present
python -c "import quark.onnx.operators.custom_ops"                            # confirm the custom ops still load
```

**Prevention** — detect the accelerator and pick the ORT variant from it before the first
quantization on a fresh environment, instead of letting `pip install onnxruntime` default to CPU.

## Recovery

- If the fix requires an `onnxruntime*` or `onnx` package change (wrong variant, version
  mismatch, missing variant), present the exact uninstall + install commands from the accelerator
  table above and get approval before running them.
- If the fix requires an `amd-quark` package change, state the specific requirement (version,
  extra, index) and get approval before changing the environment.
- If the fix requires a C++ compiler install or `ROCM_PATH`/`CUDA_HOME` setup, surface the
  environment gap and let the user resolve it before re-running custom-ops compile.
- If the root cause appears to be upstream (an ORT API change, an `onnx` schema change) rather
  than the user's setup, say so explicitly, record the evidence in the report, and recommend
  filing it against Quark rather than proposing a local workaround that masks it.
- If the error is in a custom config or unsupported op for an NPU target, suggest the relevant
  pre-processing tool from `quark.onnx.tools` (e.g. `convert_nchw_to_nhwc`,
  `convert_qdq_to_qop`, `convert_a8w8_npu_to_a8w8_cpu`).
- If the issue cannot be reproduced from the supplied evidence, ask for the minimum repro
  (model, calibration data sample, config) before guessing.

## Provenance

Maintainer drift-check references into the Quark source tree. These are **not** runtime
dependencies of this skill:

- `quark/onnx/quantization/quantize.py`
- `quark/onnx/quantization/api.py`
- `quark/onnx/quantization/input_check.py`
- `quark/onnx/calibration/calibrators.py`
- `quark/onnx/operators/custom_ops/build_custom_ops.py`
- `quark/onnx/quantizers/registry.py`
- `docs/source/install.rst`
- `tools/ci/install_onnxruntime.sh`
- `docs/source/onnx/basic_usage_onnx.rst`
- `docs/source/onnx/gpu_usage_guide.rst`
