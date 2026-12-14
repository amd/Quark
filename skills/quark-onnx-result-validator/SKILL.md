---
name: quark-onnx-result-validator
description: >
  Validate Quark ONNX quantization output using four lightweight checks:
  auxiliary file copy alignment, expected non-quantized initializer MD5 byte-identity
  (inline `raw_data` + external-data byte ranges), model metadata equality after stripping
  quantization-only opset entries / Quark domains, and fuzzy node-pattern + op-type + dtype
  summaries with QDQ / `com.amd.quark` custom-op presence. Intended for post-quantization
  inspection of `model.onnx` (with or without `model.onnx_data`). Trigger for
  "validate ONNX quantization result", "check quantized .onnx output", "verify ONNX initializers",
  "did QDQ insertion happen", "are the non-quantized weights byte-identical".
---

# Quark ONNX Result Validator

## Purpose

Run four lightweight checks on a completed Quark ONNX quantization output. Reads only ONNX graph
headers (`onnx.load(..., load_external_data=False)`), initializer metadata, and small auxiliary
files. Raw payload bytes are only touched for the bounded MD5 spot-check (and only for tensors
matched by the user's exclude rules). Results feed a structured `validation_report.md`.

This skill inspects an existing quantized model. It does not quantize, re-quantize, repair, or
modify any model, and it does not modify Quark package/source files.

## Prerequisites

- The `onnx` Python package. When `amd-quark` is installed, the supported range is the `onnx`
  range it declares, which the script below prints; without `amd-quark` there is no declared range,
  and any `onnx` that imports and loads both models will do.
- Read access to the quantized `.onnx` and, for steps 2 and 3, the source `.onnx` — plus their
  sibling external-weights files (`<name>.onnx_data`) when present.

Neither `onnxruntime` nor `amd-quark` needs to be installed: every check parses the graph proto
and file bytes directly.

```bash
python3 - <<'PY'
import re
from importlib.metadata import PackageNotFoundError, requires

import onnx

print("onnx:", onnx.__version__)
try:
    print("declared:", [r for r in requires("amd-quark") or [] if re.match(r"onnx\b", r)])
except PackageNotFoundError:
    print("declared: none (amd-quark is not installed)")
PY
```

If the `onnx` import fails, install `onnx` in the supported range before running any step; do not run a
step against a partially working environment and report its result as a pass.

## Bundled scripts

Both scripts ship with this skill, in its own `scripts/` directory. Set `SKILL_DIR` to the
directory containing this `SKILL.md`:

```bash
SKILL_DIR=<absolute path to this skill directory>
```

`run_validation.py` prepends its own directory to `sys.path`, so it imports
`quant_validation_onnx.py` without any `PYTHONPATH` setup and can be invoked from any working
directory.

`run_validation.py` writes JSON to **stdout**; `quant_validation_onnx.py` diagnostics go to
**stderr** with the prefix `[quant-validation-onnx][tag]`. Never treat stderr as structured output.

## Contracts

- Input: the model paths and exclude/op-type filters below, supplied by the user directly or read
  from a `quant_plan.json` / `run_manifest.yaml` the user already has. None of these files are
  required — ask for the paths if they are not provided.
- Output: `validation_report.md` (human-readable, templated below) and `validation_report.json`
  (machine-readable), both written to the user's working directory.
- Schema: [`references/contracts/validation_report.schema.json`](references/contracts/validation_report.schema.json)
  — a JSON object contract, so it governs `validation_report.json`, not the markdown.

## Inputs

| Field | Source | Required |
|-------|--------|----------|
| `source_model_path` | user, or a `quant_plan.json` the user supplies | Step 2 + Step 3 |
| `quantized_model_path` | user, or a `run_manifest.yaml` the user supplies | All steps |
| `source_model_dir` | parent dir of source model | Step 1 |
| `quantized_model_dir` | parent dir of quantized model | Step 1 |
| `quant_config` | user-supplied JSON, or the quantization config that produced the model | Step 2 only |

`quant_config` for step 2 supports the following keys (all optional unless noted):

| Key | Purpose | Default |
|-----|---------|---------|
| `exclude` | Glob list of initializer names expected to remain unchanged | — |
| `exclude_initializers` | Alias of `exclude` | — |
| `nodes_to_exclude` | Node names whose initializer inputs should remain unchanged | — |
| `op_types_to_quantize` | When set, any initializer **not** wired into one of these op types becomes an implicit exclude | — |
| `max_samples` | Random spot-check cap for large models | `200` |
| `random_seed` / `seed` | Deterministic sampling seed | `None` |

At least one of `exclude` / `exclude_initializers` / `nodes_to_exclude` / `op_types_to_quantize`
**must** be provided; otherwise step 2 is marked skipped.

## Outputs

`validation_report.md` with one section per executed step. Unexecuted steps are marked **skipped**.

Alongside it, `validation_report.json` in the schema's shape — `status` (`success` / `partial` /
`failed`), a one-line `summary`, an `evidence` array naming each step and its result, and a
`next_actions` array. `status` is `partial` whenever any of the four steps was skipped:

```json
{
  "status": "partial",
  "summary": "QDQ insertion confirmed and auxiliary files aligned; the initializer byte-identity check was skipped.",
  "evidence": [
    "step 4 fuzzy: ok, 12 op types, 10 QuantizeLinear/DequantizeLinear nodes, 0 com.amd.quark nodes",
    "step 1 auxiliary: ok, 0 missing, 0 mismatched, 0 extra",
    "step 3 metadata: ok, ir_version 9/9, ai.onnx opset 17/17, no input/output signature diffs",
    "step 2 md5: skipped, no exclude rules supplied in quant_config"
  ],
  "next_actions": [
    "Supply exclude or op_types_to_quantize rules to enable the initializer byte-identity check."
  ]
}
```

## Interaction Flow

1. Confirm `SKILL_DIR`, `source_model_path` (if available), and `quantized_model_path` are
   resolvable.
2. Run the self-test to verify scripts are intact:
   `python3 "$SKILL_DIR/scripts/run_validation.py" self-test`
3. Execute steps in cheap-to-expensive order (**4 → 1 → 3 → 2**).
4. Collect JSON from stdout for each step; write `validation_report.md`.
5. Surface any `ok: false` steps with their `errors` / `mismatches`.

## Four Validation Steps

| Order | Function | CLI subcommand | Purpose |
|-------|----------|----------------|---------|
| 1 | `check_auxiliary_files_copied` | `auxiliary` | Compare non-`.onnx`/non-`.onnx_data` auxiliary files between source and quantized directories |
| 2 | `check_non_quantized_initializers_md5_unchanged` | `md5` | MD5 spot-check initializer payload bytes (inline `raw_data` or external-data byte ranges) for tensors expected to remain non-quantized |
| 3 | `check_model_metadata_equal_except_quantization` | `metadata` | Compare IR version, producer, default-domain opset, and graph input/output signatures after stripping Quark-injected custom-op domains |
| 4 | `get_fuzzy_node_op_summary` | `fuzzy` | Header-only summary: op-type histogram, canonical node-name patterns, initializer dtype counts per pattern, QDQ / `com.amd.quark` custom-op presence |

Run in cost order: **4 → 1 → 3 → 2**.

## Agent Execution Contract

### Self-Test

```bash
SKILL_DIR=<absolute path to this skill directory>
python3 "$SKILL_DIR/scripts/run_validation.py" self-test
```

Exits `0` and prints `exported symbols self-test (__all__): ok` on success.

### CLI Commands

```bash
SKILL_DIR=<absolute path to this skill directory>

# 4. get_fuzzy_node_op_summary (cheapest — header only)
python3 "$SKILL_DIR/scripts/run_validation.py" fuzzy \
  --model-path ./quantized/model.onnx

# 1. check_auxiliary_files_copied
python3 "$SKILL_DIR/scripts/run_validation.py" auxiliary \
  --source-model-dir ./source-dir --quantized-model-dir ./quantized-dir \
  --ignore 'README*'

# 3. check_model_metadata_equal_except_quantization
python3 "$SKILL_DIR/scripts/run_validation.py" metadata \
  --source-model-path ./source/model.onnx \
  --quantized-model-path ./quantized/model.onnx

# 2. check_non_quantized_initializers_md5_unchanged (most expensive)
python3 "$SKILL_DIR/scripts/run_validation.py" md5 \
  --source-model-path ./source/model.onnx \
  --output-model-path ./quantized/model.onnx \
  --quant-config '{"exclude":["*.bias","embeddings.*.weight"],"max_samples":50}'
```

For `md5`, `--quant-config` accepts a JSON string or a path to a JSON file.
If `SKILL_DIR` or model paths cannot be resolved, mark the affected step **skipped**.

## Public API (for direct Python import)

```python
import sys
sys.path.insert(0, "<SKILL_DIR>/scripts")

from quant_validation_onnx import (
    check_auxiliary_files_copied,
    check_non_quantized_initializers_md5_unchanged,
    check_model_metadata_equal_except_quantization,
    get_fuzzy_node_op_summary,
)
```

All four functions are in `__all__`. Other public-named helpers are internal utility surface.

## Recovery

| Failure | Recovery |
|---------|----------|
| Self-test exits non-zero | Report script integrity failure; do not run further steps |
| `onnx` import fails | Install `onnx`, within the range `amd-quark` declares when it is installed; do not run any step until it imports |
| `onnx` installed but outside the supported range | Report the version; results may be unreliable — align the version before trusting a pass |
| `source_model_path` missing | Mark steps 2, 3 as skipped; run steps 1, 4 if quantized path is available |
| `quant_config` missing exclude rules | Mark step 2 as skipped |
| External-data file missing alongside `.onnx` | Recorded under `external_data_missing`; affected tensors marked `read_error` in step 2; step 4 still runs against the graph proto |
| Quantized model has zero QDQ / Quark-custom nodes | Step 4 emits a high-severity warning (`quantization_did_not_run`) |

## Report Template

```text
## Validation Report — quark-onnx-result-validator

**Step 4 — fuzzy node / op summary**: ok / FAIL / skipped
  - op types: <count>, QDQ nodes: <count>, com.amd.quark nodes: <count>
  - Notable: <pattern> → <op_type_counts>
  - Quantization signal: present / **MISSING** / partial

**Step 1 — auxiliary files**: ok / FAIL / skipped
  - missing: <count>, mismatched: <count>, extra: <count>

**Step 3 — model metadata**: ok / FAIL / skipped
  - ir_version: <source> / <quantized>
  - opset_import (default domain): <source> / <quantized>
  - input/output signature diffs: <count>
  - Quark-injected opset domains: <list>

**Step 2 — MD5 spot-check (initializers)**: ok / FAIL / skipped
  - candidates: <count>, checked: <count>, sampled: true/false
  - mismatches: <count>
  - external_data_missing: <count>
```

## Canonical Name Rules

- Replace only **pure numeric path segments** with `*`: `Conv_12` → `Conv_*`, `model.layer.3.Conv` →
  `model.layer.*.Conv`
- Do not alter digits embedded in non-numeric names: `Conv1`, `MatMul_w2` stay unchanged
- `op_type_counts` and `dtype_counts` are aggregated per pattern; multiple op types / dtypes in one
  pattern signals partial or mixed-precision quantization

## Optional Dtype Hints

Heuristics only — not mandatory pass/fail rules:

- **INT8 QDQ**: initializers with `INT8` / `UINT8`; nodes `QuantizeLinear` / `DequantizeLinear`
- **INT4 MatMulNBits**: initializers with `UINT8` packed-low-nibble shape; `MatMulNBits` op
- **BFP16 / MX / MXFP**: `com.amd.quark` opset domain present; nodes
  `BFPQuantizeDequantize` / `MXQuantizeDequantize` / `ExtendedQuantizeLinear`
- **FP16 / BF16 keep**: initializers with `FLOAT16` / `BFLOAT16` and no QDQ neighbors

## ONNX-vs-Torch Behavioural Notes

- Step 2 walks **initializers** (the ONNX analog of safetensors tensors), not safetensors entries.
  Inline tensors are read via `tensor.raw_data`; external-data tensors are read by `(offset,
  length)` from the external-data file declared in `tensor.external_data`.
- Step 3 compares model-level metadata (IR / producer / opset) and graph I/O signature. ONNX has
  no `config.json` equivalent — opset comparison strips Quark's custom domains before equality so
  the only allowed diff is the addition of `com.amd.quark` (or similar) on the quantized side.
- Step 4 is structurally similar to the Torch fuzzy summary: it groups nodes / initializers by
  canonical name pattern and reports `op_type_counts` / `dtype_counts`. Additionally surfaces
  whether quantization actually ran (`QuantizeLinear` / `com.amd.quark` presence).

## Provenance

Maintainer drift-check references into the Quark source tree. These are **not** runtime
dependencies of this skill:

- `examples/onnx/language_models/opt/quantize_model.py`
- `examples/onnx/weights_only_quantization/int4_matmul_nbits/llama2/quantize_model.py`
- `quark/onnx/quantization/api.py`
- `quark/onnx/quantization/config/custom_config.py`
- `quark/onnx/operators/custom_ops/__init__.py`
