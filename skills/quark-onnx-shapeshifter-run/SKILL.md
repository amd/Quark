---
name: quark-onnx-shapeshifter-run
description: >
  Apply existing ShapeShifter graph passes to an .onnx model via the quark-cli shapeshifter CLI or
  a ShapeShifter YAML. Trigger for "run ShapeShifter on my .onnx", "apply an onnx_ pass", "fold
  batch norm / simplify / convert opset / fuse LayerNorm on my ONNX model", "preprocess my .onnx
  before quantization", "postprocess my quantized .onnx for XINT8/NPU". Operates on .onnx only. NOT
  authoring a new pass (use quark-create-shapeshifter-pass), NOT full quantization (use
  quark-onnx-ptq), NOT PyTorch models.
---

# Quark ONNX ShapeShifter Run

## Purpose

Apply one or more **existing** ShapeShifter ONNX passes to an `.onnx` model by authoring a
ShapeShifter YAML config and running the `quark-cli shapeshifter` CLI. ShapeShifter is Quark's
pass-based graph-transformation framework; this skill covers *invoking* its built-in `onnx_*`
passes (fold BatchNorm, simplify, convert opset, fuse LayerNorm/GELU, align scales, XINT8/NPU
adaptation, etc.) as a standalone file→file transform — separate from authoring a new pass and
from a full quantization run. It exists so graph preprocessing/postprocessing can be run and
inspected on its own, and so the driving YAML is a reusable, reviewable artifact.

This skill stops at the transformed `.onnx`. It does not author a new pass, quantize a model, or
modify Quark package/source files.

## Inputs

- **Required**: path to an `.onnx` model (optionally with an adjacent `.onnx_data` external-weights
  file).
- **Required**: the pass(es) to apply and their config keys. If the user names an effect ("fold
  batch norm") rather than a pass name, map it to a pass via the Pass Selection table below.
- **Required**: an output `.onnx` path.
- **Optional**: whether these are preprocessing (float model) or postprocessing (quantized Q/DQ
  model) passes — affects which passes are valid and the recommended order.

## Prerequisites

- A compatible `amd-quark`. `quark-cli shapeshifter` ships with the base package; the `[cli]` extra
  is not needed.
- Exactly one `onnxruntime` variant installed, matching the host accelerator. Base `amd-quark` does
  not install one. The `[cli]` extra installs the CPU `onnxruntime` package, which becomes a second
  variant next to `onnxruntime-gpu` or a ROCm build, so do not propose it on an accelerator host.
- `onnx` importable at a version compatible with the installed `amd-quark`.

Verify before planning:

```bash
quark-cli shapeshifter --help
python3 -c "import onnx, onnxruntime; print(onnx.__version__, onnxruntime.__version__)"
python3 -c "import onnxruntime; print(onnxruntime.get_available_providers())"
```

These checks are read-only. If `quark-cli` is missing, first check whether `amd-quark` is installed
in the active environment (`python3 -m pip show amd-quark`) and whether that environment's scripts
directory is on `PATH`. If `amd-quark` or `onnxruntime` is missing, mismatched, or `onnxruntime` is
installed as more than one variant, the fix is a package change: propose the exact command and wait
for approval (see **When blocked** below). Never install on your own.

## Outputs: shapeshifter_config.yaml

The primary artifact is the ShapeShifter YAML config that drives the run — reusable and reviewable.
Side effect: the transformed model written to the user's output `.onnx` path.

```yaml
input_model_path: /path/to/model.onnx
passes:
  onnx_convert_opset_version:
    target_opset_version: 21
  onnx_simplify:
    simplify: true
output_model_path: /path/to/model_out.onnx
```

No JSON schema — this is a ShapeShifter CLI config, not a cross-skill contract artifact.

Write the config and the output model into the user's working directory. Never write into an
installed Quark package, a Quark source checkout, or anything under `examples/` or `tutorials/`.

## Interaction Flow

1. **Intake** — check whether the input `.onnx` path exists, capture the requested
   transformation(s) and the output path. Map effect words to concrete pass names, and state
   whether the model is float or quantized (Q/DQ). If you cannot read the model, say that this
   comes from the user's words and is not verified yet.
2. **Route** — verify every requested pass is an ONNX pass (`onnx_*`). If the user asked to
   *create* a pass, this is the wrong skill; if they asked to *quantize*, so is this.
3. **Plan** — present the YAML config (input path, pass order with each pass's enable flag set
   explicitly, output path) before writing anything. Most passes do nothing without their enable
   flag — see Recovery.
4. **Confirm** — ask for approval to write `shapeshifter_config.yaml` and run the CLI, as its own
   question, and name both files this writes (and overwrites, if they exist): the config and the
   output model. Approval to install a package or to use a different input file does not cover
   running the CLI; ask again.
5. **Execute or Summarize** — after approval, first check that the input model matches the plan:
   a quantized model has `QuantizeLinear` / `DequantizeLinear` nodes, a float model has none. If it
   does not match, stop, re-plan, and ask again. Otherwise write `shapeshifter_config.yaml`, run the
   CLI, then verify the output model loads and the transformation took effect. Summarize what
   changed.

**When blocked** (input model missing, `quark-cli` missing, `onnxruntime` wrong): do not stop at the
blocker. Still finish steps 2–3, then reply in this order, in about 1,200 characters or fewer:

1. The YAML config, then one line naming the pass group (preprocessing for a float model,
   postprocessing for a quantized one) and whether the model type is verified or assumed. For a
   quantized model, add that float-model passes such as BatchNorm folding, `onnx_simplify` or
   `onnx_optimize_with_ort` must not be run on it.
2. The approvals, each as its own numbered question:
   - the fix for each blocker, e.g. "Can I run `pip install amd-quark`?" and which single
     `onnxruntime` variant matches the host;
   - running the CLI: "Can I write `shapeshifter_config.yaml` and run `quark-cli shapeshifter
     shapeshifter_config.yaml`? It writes `<output path>`, overwriting either file if it exists.
     Afterwards I'll check the output graph for `<the expected change>`."
3. What is missing, one line each: the command you ran and its output.
4. At most one sentence on why you chose each pass, and the step you will resume from.

Questions come before evidence and rationale, so the decision is the first thing the user reads.
Use the same order when nothing is blocked: the YAML, then the run question, then any detail.

## Invoking the CLI

Write the YAML (see Outputs), then:

```bash
quark-cli shapeshifter shapeshifter_config.yaml
```

The CLI loads the model, runs each pass **in the order listed** (each on the previous pass's
output), and writes `output_model_path`. JSON configs also work. An explicit model config is
equivalent to the flat form and clearer when in doubt:

```yaml
input_model_config:
  model_type: onnx        # discriminator
  input_model_path: /path/to/model.onnx
passes: { ... }
output_model_path: /path/to/model_out.onnx
```

## Pass Selection

Common choices:

| Intent | Pass | Config key |
|--------|------|-----------|
| Constant-fold / clean graph | `onnx_simplify` | `simplify: true` |
| Upgrade opset | `onnx_convert_opset_version` | `target_opset_version: 21` |
| Fold BatchNorm into a preceding Conv | `onnx_optimize_with_ort` (or `onnx_simplify`) | `optimize_with_ort: true` (or `simplify: true`) |
| Fold BatchNorm into a preceding Gemm or 2-D ConvTranspose (limits below) | `onnx_fold_batch_norm` | `fold_batch_norm: true` |
| Fuse LayerNorm / GELU | `onnx_fuse_layer_norm` / `onnx_fuse_gelu` | `fuse_layer_norm: true` / `fuse_gelu: true` |
| Layout NCHW→NHWC | `onnx_convert_nchw_to_nhwc` | `convert_nchw_to_nhwc: true` |
| Cross-layer equalization | `onnx_cross_layer_equalization` | `cross_layer_equalization: true` |
| Align Q/DQ scales (quantized) | `onnx_align_scale` | `align_scale: [Concat, MaxPool]` |
| XINT8/NPU adapt (quantized) | `onnx_xint8_adjust` / `onnx_xint8_simulate` | `xint8_adjust: true` / `xint8_simulate: true` |

**BatchNorm folding** — pick the pass by the op that feeds the BatchNorm:

- **Conv**: `onnx_fold_batch_norm` skips Conv; it leaves the BatchNorm in place and still exits 0.
  Use `onnx_optimize_with_ort` (ONNX Runtime's Conv + BatchNorm fusion, which Quark's own quantizer
  uses) or `onnx_simplify` (onnxslim). Both also apply their other optimizations, such as constant
  folding; say so. Neither folds a BatchNorm when the Conv output also feeds another node, or when
  the Conv weights come through `DequantizeLinear`.
- **Gemm or ConvTranspose**: `onnx_fold_batch_norm` is correct only for a Gemm with `transB=1`,
  `beta=1` and a 1-D bias, and for a 2-D ConvTranspose with `group=1`. On a Gemm with another
  `beta` it silently changes the outputs, with a broadcast bias such as shape `(1, N)` it fails,
  and on a ConvTranspose that is not 2-D it can write a model ONNX Runtime cannot load. Check these
  attributes before proposing it, and compare outputs afterwards (see Verifying the result).

For the authoritative catalog of pass names and config keys for the installed version, consult the
Quark ShapeShifter ONNX-passes documentation for that release. When a pass name is uncertain, run a
single-pass config first and confirm the pass registered before building a longer pipeline.

**Preprocessing** passes (simplify, `onnx_optimize_with_ort`, opset conversion, BatchNorm folding,
LayerNorm / GELU fusion, equalization) run on the **float** model, before quantization.
**Postprocessing** passes (`onnx_align_scale`, `onnx_adjust_bias_scale`, `onnx_xint8_*`, bfloat16
passes) expect a **quantized Q/DQ** model. The Quark ONNX-passes docs for the installed version put
each pass in one of these groups; follow them, and say which group each proposed pass belongs to:

- Do not run postprocessing passes on a float model.
- Do not run preprocessing passes such as BatchNorm folding, `onnx_simplify` or
  `onnx_optimize_with_ort` on a quantized model. In a Q/DQ graph the weights arrive through
  `DequantizeLinear` and Q/DQ pairs separate the ops these passes match, so they leave a Conv →
  BatchNorm pair unfolded and still exit 0. Fold BatchNorm before quantization instead.
- Some passes are documented for quantized models too: `onnx_convert_nchw_to_nhwc`,
  `onnx_fix_shapes` and `onnx_convert_fp16_to_fp32`. Newer Quark versions also add postprocessing
  fusions that run on the quantized model, such as `onnx_fuse_grid_sample`. When the docs say a pass
  accepts quantized models, follow them.

**Ordering tip:** put opset conversion and `onnx_simplify` first (some fusions require a newer
opset and a cleaner graph), then folding/fusion, then per-node initializer passes.

## Verifying the result

After the CLI returns, confirm the transform actually happened — do not report success from a
zero exit code alone:

```bash
python3 - <<'PY'
import collections, onnx
before = onnx.load("/path/to/model.onnx", load_external_data=False)
after = onnx.load("/path/to/model_out.onnx", load_external_data=False)
for tag, m in (("before", before), ("after", after)):
    ops = collections.Counter(n.op_type for n in m.graph.node)
    opset = {o.domain or "ai.onnx": o.version for o in m.opset_import}
    print(tag, "nodes:", len(m.graph.node), "opset:", opset)
    print(tag, "top ops:", ops.most_common(10))
PY
```

Expect the node count, op histogram, or opset to move in the direction the chosen passes imply
(e.g. no `BatchNormalization` left after BatchNorm folding). If nothing changed, treat it as the
silent no-op case in Recovery rather than a success.

For passes that rewrite weights but keep the model's inputs and outputs (BatchNorm folding,
`onnx_simplify`, `onnx_optimize_with_ort`), also compare outputs on the same random input. A
float model should match to within float rounding; a large difference means the pass broke it:

```bash
python3 - <<'PY'
import numpy as np, onnxruntime as ort
a = ort.InferenceSession("/path/to/model.onnx", providers=["CPUExecutionProvider"])
b = ort.InferenceSession("/path/to/model_out.onnx", providers=["CPUExecutionProvider"])
rng = np.random.default_rng(0)
shape = lambda i: [d if isinstance(d, int) else 1 for d in i.shape]
feeds = {i.name: rng.standard_normal(shape(i)).astype(np.float32) for i in a.get_inputs()}
for x, y in zip(a.run(None, feeds), b.run(None, feeds)):
    print("max abs diff:", float(np.abs(x - y).max()))
PY
```

## Relationship to quantization

If the goal is to run these passes **as part of** quantization rather than standalone, they can be
driven from the quantizer instead via `extra_options={"ShapeShifterYaml": "config.yaml"}` with
`preprocess_passes:` / `postprocess_passes:` groups — that is the PTQ path, not this one. Use this
skill only for the standalone file→file transform.

## Recovery

- **Pass ran but nothing changed (silent no-op)** — most passes need their enable flag; e.g.
  `onnx_convert_clip_to_relu` needs `convert_clip_to_relu: true`. What a missing flag does varies
  by pass: most log a warning and return the model unchanged with exit 0; `onnx_simplify` and
  `onnx_convert_nchw_to_nhwc` fail with `UnboundLocalError`; `onnx_cross_layer_equalization` runs
  anyway, because its flag defaults to on. Set every flag explicitly and re-check the key against
  the table above.
- **`BatchNormalization` still present after folding** — `onnx_fold_batch_norm` skips Conv, a Gemm
  with `transB=0`, and a grouped ConvTranspose; for Conv use `onnx_optimize_with_ort` or
  `onnx_simplify`. Those two skip a BatchNorm whose Conv output also feeds another node, or whose
  Conv weights come through `DequantizeLinear`. Report which BatchNorm nodes remain and why; this
  is not a missing flag. On a quantized model, fold BatchNorm on the float model before quantizing.
- **Outputs differ after `onnx_fold_batch_norm`, or the output model will not load** — the Gemm
  has `beta` other than 1 or a broadcast bias, or the ConvTranspose is not 2-D. Discard the output
  and leave that BatchNorm unfolded.
- **`Pass '<name>' is not registered`** — misspelled pass name or a `pytorch_*` name. This skill is
  ONNX-only; every pass in the config must start with `onnx_`.
- **`ValueError: ... is not an ONNX pass`** — a `pytorch_*` pass slipped into the config. All passes
  in one run must be ONNX.
- **Postprocessing pass errors on a float model** — `onnx_align_scale` / `onnx_xint8_*` need a
  quantized Q/DQ model. Quantize first, then apply.
- **`quark-cli: command not found`** — `quark-cli` ships with `amd-quark`. Check
  `python3 -m pip show amd-quark` and whether that environment's scripts directory is on `PATH`. If
  `amd-quark` is not installed, propose `pip install amd-quark` plus the one `onnxruntime` variant
  for the host, and install only after approval. Do not propose `amd-quark[cli]` on an accelerator
  host: it adds the CPU `onnxruntime` package as a second variant.
- **`ModuleNotFoundError: No module named 'onnxruntime'`, or a provider list missing the expected
  execution provider** — the ONNX Runtime install is missing or is the wrong variant. Propose the
  single correct variant for the host accelerator and install it only after approval.
- **Output opset too low for a fusion** — `onnx_fuse_gelu` (opset ≥ 20) and `onnx_fuse_layer_norm`
  (opset ≥ 17) auto-skip on lower opsets; add `onnx_convert_opset_version` earlier in the list.
- **Model larger than 2 GB / external data not found** — keep the `.onnx_data` sibling next to the
  input model, and use absolute paths in the config so the CLI resolves external data correctly.

## Notes

- The deprecated `onnx-adapter` CLI alias still works; prefer `quark-cli shapeshifter`.
- The config loader accepts a dict, a JSON string, or a YAML/JSON file path.
- Passes run sequentially in listed order; there is no parallelism (deterministic by design).
- For an in-memory (no-disk) transform in Python, the `shapeshifter()` API takes a `model=` arg and
  returns the transformed `ModelProto` — but this skill is the CLI file→file path.
- Do not silently skip output verification; confirm the model loads and the intended nodes changed.

## Provenance

Maintainer drift-check references into the Quark source tree. These are **not** runtime
dependencies of this skill:

- `docs/source/quark_shapeshifter.rst`
- `docs/source/quark_shapeshifter_onnx_passes.rst`
- `quark/shapeshifter/engine.py`
- `quark/shapeshifter/utils.py`
- `quark/shapeshifter/passes/onnx_fold_batch_norm.py` (`TARGET_OPS`: Gemm, ConvTranspose; 2-D
  ConvTranspose reshape; Gemm `beta` not applied)
- `quark/shapeshifter/passes/onnx_optimize_with_ort.py`
- `quark/shapeshifter/passes/onnx_simplify.py`
- `quark/shapeshifter/passes/onnx_convert_nchw_to_nhwc.py`
- `quark/shapeshifter/passes/onnx_cross_layer_equalization.py`
- `quark/onnx/quantization/quant_utils.py` (Conv + BatchNorm folded via `onnx_optimize_with_ort`)
- `pyproject.toml` and `requirements.txt` (`[cli]` extra adds CPU `onnxruntime`; base does not)
- `quark/experimental/cli/shapeshifter.py`
