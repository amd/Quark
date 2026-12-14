# Quant-Perf Pipeline

`quark.experimental.torch.quant_perf` is an experimental, CLI-first pipeline
for quantizing PyTorch and Hugging Face LLM checkpoints, validating the
exported model's accuracy, and optionally measuring or optimizing inference
performance.

For a container-based walkthrough with automatic performance optimization,
start with the [ROCm Quick Start](QUICKSTART.md). For a browser form and live
run dashboard, see the [Web UI](../../../../examples/torch/experimental/quant_perf/webui/README.md).

By default, Quant-Perf searches for a mixed-precision configuration.
`--quant-strategy` selects direct PTQ. vLLM is the default inference framework;
Atom is available as an experimental framework.

## Managed workflow

```text
input and runtime validation
  -> baseline framework health
  -> quantization or mixed-precision search
  -> exported-checkpoint accuracy gate
  -> [measure or optimize] baseline and quantized throughput
  -> [optimize, when the target is missed]
       TraceLens / vendor GEMM tuning / kernel optimization
       (Claude Code by default; GEAK optional)
       -> candidate validation and retention
  -> FINAL cleanup and reports
```

The accuracy path is required unless `--quantize-only` selects fixed-recipe
export without evaluation. Performance stages are selected with `--performance-mode`:

| Mode | Behavior |
|---|---|
| `off` | Stop after the exported-checkpoint accuracy gate. This is the default. |
| `measure` | Measure baseline and quantized throughput without running performance optimization. |
| `optimize` | Check the throughput target and, when needed, run the available performance-optimization stages. |

Final reports are written after completion or a terminal failure. Use `report`
to regenerate them without rerunning GPU work.

## Installation

Install the PyTorch build that matches the target accelerator first, following
the repository-level [installation instructions](../../../../README.md#installation).
Then install Quark with the Quant-Perf dependencies.

From a released package:

```bash
python -m pip install "amd-quark[quant_perf]"
```

From a Quark source checkout:

```bash
python -m pip install --no-build-isolation ".[quant_perf]"
```

Verify that the CLI is available:

```bash
quark-quant-perf --help
```

The `quant_perf` extra installs the common Python dependencies used by the
managed workflow. It does not install or replace accelerator-specific vLLM or
AITER builds. Install a compatible vLLM build and, when the selected backend
requires it, a compatible AITER build for the target ROCm environment.

Automatic mixed-precision search runs from the installed package. The direct
PTQ route selected by `--quant-strategy` also requires a discoverable Quark
source checkout containing the `quark-torch-ptq` skill. Set `QUARK_ROOT` only
when automatic checkout discovery fails or when a specific checkout must be
selected.

The `cli` and `quant_perf` extras may be installed together. The `cli` extra
retains its Transformers range; `quant_perf` has no fixed version ceiling.

### Runtime components

The following versions provide the runtime reference stack:

| Component | Required when | Reference version |
|---|---|---|
| vLLM | The managed vLLM workflow | `v0.25.0` |
| AITER | A selected backend requires AITER | Minimum `0.1.15`; example pairing: `0.1.16` |
| FlyDSL | Required by the selected AITER build | `0.2.0` for AITER `0.1.16` |
| PyTorch/Kineto and ROCm profiling runtime | Default `profile_roofline` search, including `off` and `measure` runs | Supplied by the compatible PyTorch/vLLM/ROCm stack |
| TraceLens | Bottleneck analysis when a missed optimization target enters PerfOpt | `v1.0.0` |
| GEAK | Optional `--kernel-optimizer geak` or `--geak-mode e2e` | `v4.1.0` |
| Claude CLI | Default kernel optimization; GEAK workflows also use it | `>= 2.1.177` |
| Forge | Vendor GEMMs that AITER does not dispatch are tuned | Hyperloom `kernelforge` `1.1.4` |

Reuse compatible vLLM and AITER packages already installed for the target ROCm
runtime. Check their package metadata without importing AITER or triggering JIT:

```bash
python - <<'PY'
from importlib.metadata import version

for package in ("vllm", "amd-aiter", "flydsl"):
    print(package, version(package))
PY
```

Upgrade AITER when it is below `0.1.15`; older releases may compile slowly on
first use. Install a wheel matching ROCm, Python and the platform, with its
compatible FlyDSL version:

```bash
python -m pip install "/path/to/amd_aiter-0.1.16-<matching-build>.whl" "flydsl==0.2.0"
```

Use each AITER release's declared FlyDSL version rather than upgrading FlyDSL
independently. If first-use JIT exceeds vLLM's execution deadline, use
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 quark-quant-perf ...` for that
invocation without changing the accuracy or workload settings.

Install TraceLens before an `optimize` run that may enter PerfOpt after missing
its throughput target:

```bash
python -m pip install "git+https://github.com/AMD-AGI/TraceLens.git@v1.0.0"
```

### Kernel optimization

Kernel optimization uses Claude Code by default (`--kernel-optimizer claude`),
and requires Claude CLI >= 2.1.177 and the [Gateway configuration](#environment).
GEAK is optional.
`--kernel-optimizer-model` changes the model (default `claude-opus-5-5`).
`--geak-timeout` bounds each kernel session for either optimizer (default 5400 seconds).
Kernel patches are limited to tracked source files in the kernel directory and
its launcher or configuration. Changes must pass correctness, accuracy and
throughput checks before retention.

Select `--kernel-optimizer geak` for GEAK's per-kernel workflow, or
`--geak-mode e2e` for whole-stack optimization. E2E requires vLLM with tensor
parallelism only (`PP=DP=1`). `--geak-e2e-timeout` bounds the E2E run
(default 12 hours).

For either GEAK mode, prepare the checkout below; the `geak` Python package
is not required. A checkout can also supply trace-derived workload cases for
Claude mode.

```bash
git clone --depth 1 --branch v4.1.0 https://github.com/AMD-AGI/GEAK.git /path/to/GEAK
export GEAK_ROOT=/path/to/GEAK
export CLAUDE_BIN="$(command -v claude)"
test -f "$GEAK_ROOT/kernel_workflow/kernel_workflow.js"
test -f "$GEAK_ROOT/e2e_workflow/scripts/parse_profile.py"
claude --version  # Requires >= 2.1.177.
```

Forge ships in Hyperloom as `kernelforge gemm-tune`:

```bash
git clone https://github.com/AMD-AGI/Hyperloom.git /path/to/Hyperloom
python -m pip install -e "/path/to/Hyperloom[forge]"
kernelforge gemm-tune --help
```

AITER's tuners handle GEMMs dispatched by AITER; Forge handles supported vendor
GEMMs outside AITER. Without Forge, its tuning is skipped and the main workflow
continues. Set `QUARK_QUANT_PERF_FORGE_GEMM_TUNE=off` to disable Forge explicitly.

Advanced FlyDSL and ASM paths are capability-gated at runtime. A newer package
version alone does not guarantee compatibility with the selected GPU and
backend.

## Environment

Set an AMD LLM Gateway key when using direct PTQ, LLM-assisted runtime repair,
kernel optimization (Claude Code or GEAK), or FP8 KV-cache source analysis.
Optional evaluation-profile discovery can also use the Gateway; without a key,
it keeps the packaged evaluation policy:

```bash
export AMD_LLM_API_KEY=<your-key>
```

`AMD_LLM_GATEWAY_KEY` and `LLM_GATEWAY_KEY` are also accepted. Common optional
variables are:

| Variable | Purpose |
|---|---|
| `AMD_LLM_USER` / `AMD_LLM_BASE_URL` | AMD Gateway identity and endpoint |
| `QUARK_ROOT` | Explicit Quark checkout for the direct PTQ skill |
| `ATOM_ROOT` | Atom checkout when `--framework atom` is selected |
| `GEAK_ROOT` | Optional GEAK checkout for its optimizer or trace-derived workload cases |
| `GEAK_MODEL` | GEAK model override (default `claude-opus-5-5`) |
| `QUARK_QUANT_PERF_KERNEL_OPTIMIZER_MODEL` | Model of the Claude Code kernel optimizer, the kernel-mode default (default `claude-opus-5-5`) |
| `QUARK_QUANT_PERF_LLM_CODEGEN_MODEL` | Model for repair code generation (default `claude-opus-5-5`) |
| `QUARK_QUANT_PERF_LLM_DECISION_MODEL` | Model for decision points such as accuracy-failure classification and evaluation-profile discovery (default `claude-sonnet-5-5`) |
| `CLAUDE_BIN` | Explicit Claude CLI used by the Agent SDK |
| `QUARK_QUANT_PERF_LLM_CODEGEN_EFFORT` | Explicit repair effort; default `high`, complex callers may select `xhigh` |
| `QUARK_QUANT_PERF_EXPERIENCE_STORE_PATH` | Cross-session experience database |
| `QUARK_QUANT_PERF_FORGE_GEMM_TUNE` | Forge command override, or `off` to disable Forge |
| `QUARK_QUANT_PERF_MXFP4_MOE_BACKEND` | Default MXFP4 MoE backend override |
| `QUARK_QUANT_PERF_MXFP4_GEMM_BACKEND` | Default dense MXFP4 backend override |
| `QUARK_QUANT_PERF_W4A8_GEMM_BACKEND` | Default dense W4A8 backend override |
| `AITER_CONFIG_FMOE` | AITER tuned fused MoE configuration for FlyDSL |

The accepted gateway variables may instead be stored in the Quark checkout's
gitignored `.env` file. Never commit a real key.

### Day 0 support

Day 0 support is disabled by default. Use `--day0-support` to explore
compatibility for new or unsupported models: bounded runtime version selection
in isolated environments, model implementation repair, and compatibility export
fallback. It includes baseline repair; `--fix-base-framework` enables baseline
repair separately for ordinary runs. Source repair follows the workspace-source
policy and uses the Gateway configuration above. Automated repair never edits
Quark source or original checkpoint weights.

A compatibility fallback may change the export recipe. Producing such an
artifact does not make a failed accuracy or performance workflow successful;
check the terminal result and validation evidence in the session reports.

## CLI usage

The examples below use:

- vLLM on one MI355X GPU;
- the GPU-supported default layer-precision search space;
- native KV cache;
- 100 GSM8K samples for search and exported-checkpoint validation;
- a maximum relative accuracy degradation of `0.03`.

The CLI default for `--gsm8k-num-samples` is 1319.

`native` preserves the model's existing KV precision. On ROCm, DeepSeek V4
uses its native `fp8_ds_mla` storage automatically. Explicit `--kv-cache-scheme`
or `--vllm-extra-arg '--kv-cache-dtype=...'` settings apply to search, accuracy,
throughput and serving; conflicting settings are rejected before execution.

The current GPU-specific defaults are:

- MI300X / MI325X: `native`, `fp8`, `ptpc_fp8`
- MI350X / MI355X: `native`, `ptpc_fp8`, `mxfp4`

On MI350X / MI355X, `fp8` and `mxfp4_fp8` are supported opt-in modes.
`mxfp6_e2m3` is also excluded from automatic defaults and may be requested
explicitly on supported hardware.

Adjust the model path, GPU selection, tensor parallelism, sequence lengths, and
concurrency for the target system.

Configure TP/PP/DP through `--vllm-extra-arg`. On a single node, Quant-Perf
selects `TP * PP * DP` GPUs starting at the physical `--gpu-id`, within the
inherited device allocation. Offline accuracy, throughput, search and repair
require `DP=1`. Native vLLM serving supports local DP; ATOM serving supports TP only.

### Fixed-recipe export

Use `--quant-strategy` with `--quantize-only` to export a fixed recipe through
the common session interface without accuracy or throughput evaluation:

```bash
quark-quant-perf --model Qwen/Qwen3-0.6B --quant-strategy fp8 --quantize-only \
  --num-calib-data 128 --calib-seqlen 512 --gpu-id 0 \
  --no-hf-trust-remote-code --session-dir /workspace/runs/qwen3-export
```

The session produces `quant_ckpt/` and FINAL reports. Direct PTQ requires the
Quark checkout described under [Installation](#installation).

### Accuracy only

Use `off` when the quantized checkpoint only needs to satisfy the accuracy
requirement:

```bash
quark-quant-perf \
  --model /models/Qwen3.5-35B-A3B \
  --framework vllm \
  --gpu-type mi355x \
  --gpu-id 0 \
  --kv-cache-precision-candidates native \
  --gsm8k-num-samples 100 \
  --accuracy-gap 0.03 \
  --performance-mode off
```

### Accuracy plus throughput measurement

Use `measure` to record baseline and quantized throughput without performance
optimization. Default profile-guided search still collects a baseline profile:

```bash
quark-quant-perf \
  --model /models/Qwen3.5-35B-A3B \
  --framework vllm \
  --gpu-type mi355x \
  --gpu-id 0 \
  --kv-cache-precision-candidates native \
  --gsm8k-num-samples 100 \
  --accuracy-gap 0.03 \
  --performance-mode measure \
  --isl 1024 \
  --osl 1024 \
  --bench-concurrency 64
```

### Accuracy and automatic performance optimization

Use `optimize` to measure throughput after the accuracy gate and automatically
optimize kernels when the resolved roofline target is missed. Claude Code is
the default kernel optimizer; no numeric target is needed:

```bash
quark-quant-perf \
  --model /models/Qwen3.5-35B-A3B \
  --framework vllm \
  --gpu-type mi355x \
  --gpu-id 0 \
  --kv-cache-precision-candidates native \
  --gsm8k-num-samples 100 \
  --accuracy-gap 0.03 \
  --performance-mode optimize \
  --isl 1024 \
  --osl 1024 \
  --bench-concurrency 64
```

An explicit minimum is optional: `--target-gain 1.55` requires 1.55 times the
baseline throughput. It also selects `optimize` and keeps that target unchanged.
Without a numeric target, `--performance-mode optimize` uses the accepted
candidate's roofline gain `R`: the target is `max(1.0, R / 1.10)`. Measured
gain meeting this target skips optimization. Missing or incompatible roofline
estimates fall back to `1.2x`; input-checkpoint optimization keeps `1.01x`.

Managed search defaults to `profile_roofline`; `--roofline-method op_roofline`
remains available. Predictions currently cover decode, so the automatic target
is an estimate for full-generation throughput. Performance remains off unless
requested. Default profile-guided search
requires PyTorch/Kineto GPU tracing and the ROCm profiling runtime even in `off`
or `measure` mode. TraceLens is used for PerfOpt analysis, not profile scoring.
Fixed PTQ/export and input-checkpoint paths do not collect this search profile.

### Profile-guided KV-cache search

KV-cache search defaults to `native fp8`. With `profile_roofline`, changing KV
precision requires LLM-assisted analysis and a Gateway key. Unsupported analysis
fails explicitly. Use
`--kv-cache-precision-candidates native` to search native KV only.

Evidence is saved under `<session>/baseline_roofline/kv_cache/` and checked
before reuse. See [KV_CACHE_ANALYSIS.md](agent-instructions/KV_CACHE_ANALYSIS.md)
for request inputs and source-evidence requirements. Replay analysis on saved
native evidence without running GPU inference:

```bash
quark-quant-perf kv-cache-analysis --request /absolute/path/request.json \
  --output-dir /absolute/path/analysis_output
```

### Automatic source discovery

Use `auto` when framework and kernel repository paths are not supplied.
Quant-Perf discovers editable installations or creates session-local source
overlays when possible:

```bash
quark-quant-perf \
  --model /models/Qwen3.5-35B-A3B \
  --framework vllm \
  --gpu-type mi355x \
  --gpu-id 0 \
  --kv-cache-precision-candidates native \
  --gsm8k-num-samples 100 \
  --accuracy-gap 0.03 \
  --performance-mode optimize \
  --target-gain 1.55 \
  --isl 1024 \
  --osl 1024 \
  --bench-concurrency 64 \
  --workspace-source auto
```

`auto` is the default workspace-source policy. It is shown explicitly here to
make the source-selection behavior clear.

The workspace-source policy applies to every performance mode because it also
controls runtime source activation and eligible repair work. TraceLens, vendor
tuning, kernel optimization, and candidate retention remain specific to `optimize`.

### Optimizing an existing checkpoint

`--skip-quantization` skips Quark PTQ and search and runs PerfOpt directly on
`--model` with `--framework vllm` or `--framework atom`. The input checkpoint
is the 1.0x baseline: accuracy and throughput are measured on the server that
kernel patches change, and `--target-gain` defaults to 1.01. Native engine
options, including the tensor-parallel size, are passed with the repeatable
`--vllm-extra-arg` for vLLM and `--server-extra-arg` for Atom:

```bash
quark-quant-perf \
  --model /path/to/checkpoint \
  --framework vllm \
  --skip-quantization \
  --vllm-extra-arg=--tensor-parallel-size=2
```

```bash
quark-quant-perf \
  --model /path/to/checkpoint \
  --framework atom \
  --skip-quantization \
  --server-extra-arg="-tp 8" \
  --server-extra-arg="--max-num-seqs 64" \
  --server-extra-arg="--online_quant_config '{\"global_quant_config\":\"ptpc_fp8\"}'"
```

Atom throughput measurements have no drift compensation. Resume requires the
same `AITER_*`, `ATOM_*`, `FLYDSL_*`, `HIP_*`, `HSA_*`, `ROCR_*` and `VLLM_*`
settings; changing them is rejected.

Framework repair is not supported in this mode yet: `--fix-base-framework` and
`--day0-support` are rejected, and load, accuracy or throughput failures are
reported instead of repaired.

### Kernel fusion after large-kernel optimization

Fusion is disabled by default. In `optimize` mode, `--kernel-fusion` enables
small-kernel fusion when large-kernel optimization misses the target;
`--no-kernel-fusion` disables it explicitly.

Retained patches must pass correctness, the session accuracy gate, and measured
end-to-end throughput non-regression. `--fusion-max-absolute-accuracy-drop`
defaults to 0.005 (0.5 percentage points) relative to the fixed pre-fusion stack.
Accepted patches accumulate, and the final stack receives a measured check.

Resume preserves the saved setting when neither flag is supplied. Changing it
only takes effect before the fusion decision. To enable fusion after PerfOpt
has finished, use `--retry-perfopt --kernel-fusion`; this also reruns large-kernel
optimization.

### Explicit framework and kernel repositories

Use `explicit` when performance work must use specific writable source
checkouts:

```bash
quark-quant-perf \
  --model /models/Qwen3.5-35B-A3B \
  --framework vllm \
  --gpu-type mi355x \
  --gpu-id 0 \
  --kv-cache-precision-candidates native \
  --gsm8k-num-samples 100 \
  --accuracy-gap 0.03 \
  --performance-mode optimize \
  --target-gain 1.55 \
  --isl 1024 \
  --osl 1024 \
  --bench-concurrency 64 \
  --workspace-source explicit \
  --framework-repo /path/to/vllm \
  --kernel-repo /path/to/aiter
```

Full source repositories are normally needed for compiled C++/HIP changes,
rebuilds, formal patches, or a specific branch or tag. Use
`--workspace-source readonly` only when source modification must be disabled.

### Accuracy context

Accuracy evaluation uses the configured output budget or a matching model-card
recipe; otherwise the default is up to 32768 output tokens, adjusted to the
model's supported context. Explicit conflicting lengths are rejected. Baseline
and exported models use the same evaluation requests and settings.

Thinking controls require support from the model's chat template. Reasoning
models need a recognized end marker so evaluation can score the final answer;
missing markers or empty final answers count as incorrect.

Evaluation settings and `context_diagnostics.json` are saved under `evaluation/`.
Check these for truncated outputs; budgets are not automatically increased or
retried. Search and performance measurements use their own context settings.

### Search-space notes

- Omit `--layer-precision-candidates` to use the GPU default search space
  listed above.
- Set `--layer-precision-candidates` only when the search must be restricted or
  extended explicitly.
- `native` is always retained as the layer-precision fallback, including when
  an explicit list is supplied.
- KV-cache candidates do not add an implicit fallback. Include `native`
  explicitly when it should be searched.
- `--max-search-candidates 20` is the default. Use
  `--max-search-candidates 0` to remove the candidate-attempt limit.
- Search prioritizes Roofline scores and may stop before all configurations
  are evaluated.
- Supplying `--quant-strategy` switches from mixed-precision search to the
  direct PTQ route.
- The resolved configuration is printed before execution and persisted in the
  session state.

### Custom precision search space

The following example explicitly searches FP8, MXFP4, and W4A8 layer
configurations, together with native and FP8 KV cache:

```bash
quark-quant-perf \
  --model /models/Qwen3.5-35B-A3B \
  --framework vllm \
  --gpu-type mi355x \
  --gpu-id 0 \
  --layer-precision-candidates fp8 mxfp4 mxfp4_fp8 \
  --kv-cache-precision-candidates native fp8 \
  --gsm8k-num-samples 100 \
  --accuracy-gap 0.03 \
  --performance-mode off
```

The explicit layer list replaces the automatically selected quantized modes;
`native` is still added as the fallback. Use a smaller list to narrow the
search or add another mode only when it is supported by the selected GPU.

### Optional backend overrides

`--search-moe-backend` and `--inference-moe-backend` control search and
exported-checkpoint inference separately; both default to `auto`. Normally omit
these flags. Incompatible overrides are rejected; consult the search log for
the selected backend and rejection reasons.

Without an override, MXFP4 MoE inference uses `aiter`, dense MXFP4 uses `triton`,
and dense W4A8 uses `triton`. Corresponding environment variables can change
these defaults.

Select FlyDSL only when it is an explicit requirement and the installed AITER
runtime supports it:

```bash
quark-quant-perf \
  --model /models/Qwen3.5-35B-A3B \
  --framework vllm \
  --gpu-type mi355x \
  --gpu-id 0 \
  --layer-precision-candidates mxfp4 mxfp4_fp8 \
  --kv-cache-precision-candidates native \
  --gsm8k-num-samples 100 \
  --accuracy-gap 0.03 \
  --performance-mode optimize \
  --target-gain 1.55 \
  --isl 1024 \
  --osl 1024 \
  --bench-concurrency 64 \
  --mxfp4-moe-backend flydsl \
  --mxfp4-gemm-backend flydsl \
  --w4a8-gemm-backend flydsl
```

`--mxfp4-moe-backend` selects the MXFP4 MoE backend,
`--mxfp4-gemm-backend` selects the dense W4A4 backend, and
`--w4a8-gemm-backend` selects the dense W4A8 backend. Each flag affects only
candidates that use the corresponding scheme; backend selection does not add
or remove layer-precision candidates.

`--mxfp4-moe-backend triton` selects AITER Triton W4A4 kernels;
`--inference-moe-backend triton` selects native vLLM Triton and takes precedence.

With `--inference-moe-backend auto`, supported MoE models use AITER for both the
original and exported checkpoints. Dense models and unsupported expert activations
(such as Gemma 4's `gelu_pytorch_tanh`) are unaffected. If AITER is slower, select
`triton` when the checkpoint supports it (for example FP8). MXFP4 MoE checkpoints
do not support native vLLM Triton; use AITER or the slower `emulation` backend.

## Natural-language requests

The following prompts are intended for a coding agent with the
`quark-torch-quant-perf` skill. They are not arguments passed directly to the
CLI.

### Accuracy only

```text
Run the managed Quant-Perf workflow for /models/Qwen3.5-35B-A3B.

Requirements:
- Objective: satisfy the accuracy requirement only; do not run throughput
  measurement or performance optimization.
- Framework: vLLM.
- Layer precision search space: use the defaults supported by the selected GPU.
- KV-cache precision candidates: native.
- GSM8K samples for search and exported-checkpoint validation: 100.
- Maximum relative accuracy degradation: 0.03.
```

### Accuracy plus throughput measurement

```text
Run the managed Quant-Perf workflow for /models/Qwen3.5-35B-A3B.

Requirements:
- Objective: satisfy the accuracy requirement and measure baseline versus
  quantized throughput; do not run performance optimization.
- Framework: vLLM.
- Layer precision search space: use the defaults supported by the selected GPU.
- KV-cache precision candidates: native.
- GSM8K samples for search and exported-checkpoint validation: 100.
- Maximum relative accuracy degradation: 0.03.
- Performance mode: measure.
- Benchmark workload: ISL 1024, OSL 1024, concurrency 64.
```

### Accuracy and automatic performance optimization

```text
Run the complete managed Quant-Perf workflow for
/models/Qwen3.5-35B-A3B.

Requirements:
- Objective: satisfy the accuracy requirement.
- Optimize throughput after the accuracy gate.
- Framework: vLLM.
- Layer precision search space: use the defaults supported by the selected GPU.
- KV-cache precision candidates: native.
- GSM8K samples for search and exported-checkpoint validation: 100.
- Maximum relative accuracy degradation: 0.03.
- Performance mode: optimize.
- Benchmark workload: ISL 1024, OSL 1024, concurrency 64.
```

### Automatic source discovery

```text
Run the complete managed Quant-Perf workflow for
/models/Qwen3.5-35B-A3B.

Requirements:
- Objective: satisfy a 0.03 maximum relative accuracy degradation and a 1.55x
  end-to-end throughput target.
- Framework: vLLM.
- Layer precision search space: use the defaults supported by the selected GPU.
- KV-cache precision candidates: native.
- GSM8K samples for search and exported-checkpoint validation: 100.
- Benchmark workload: ISL 1024, OSL 1024, concurrency 64.
- Workspace source policy: auto; discover or materialize the required sources
  without pre-supplied repository paths.
```

### Explicit source repositories

```text
Run the complete managed Quant-Perf workflow for
/models/Qwen3.5-35B-A3B.

Requirements:
- Objective: satisfy a 0.03 maximum relative accuracy degradation and a 1.55x
  end-to-end throughput target.
- Framework: vLLM.
- Layer precision search space: use the defaults supported by the selected GPU.
- KV-cache precision candidates: native.
- GSM8K samples for search and exported-checkpoint validation: 100.
- Benchmark workload: ISL 1024, OSL 1024, concurrency 64.
- Workspace source policy: explicit.
- Framework repository: /path/to/vllm.
- Kernel repository: /path/to/aiter.
```

### Custom precision and backend selection

```text
Run the complete managed Quant-Perf workflow for
/models/Qwen3.5-35B-A3B.

Requirements:
- Objective: satisfy a 0.03 maximum relative accuracy degradation and a 1.55x
  end-to-end throughput target.
- Framework: vLLM.
- Layer precision candidates: FP8, MXFP4, and MXFP4 weights with FP8
  activations; retain native as the fallback.
- KV-cache precision candidates: native and FP8.
- GSM8K samples for search and exported-checkpoint validation: 100.
- Benchmark workload: ISL 1024, OSL 1024, concurrency 64.
- MXFP4 MoE backend: AITER FlyDSL.
- Dense MXFP4 x MXFP4 backend: FlyDSL.
- Dense MXFP4 weights with FP8 activations backend: FlyDSL.
```

## Session status and outputs

Operational commands:

```bash
quark-quant-perf status --session runs/<session>
quark-quant-perf report --session runs/<session>
quark-quant-perf bottlenecks --session runs/<session>
quark-quant-perf eval --help
quark-quant-perf backend-probe --help
quark-quant-perf knowledge --help
quark-quant-perf gc --dry-run
```

Each run writes its outputs beneath `--session-dir`:

| Output | Purpose |
|---|---|
| `quant_ckpt/` | Selected quantized checkpoint and its `config.json`; this is the primary model artifact. |
| `reports/final.md` | Short human-readable terminal result. |
| `reports/final.json` | Machine-readable terminal result. |
| `session_report.md` | Detailed execution report, including stages, warnings, and optimization attempts. |
| `session_breakdown.json` | Complete structured evidence used to generate the reports. |
| `llm_usage.jsonl` / `llm_pricing.json` | Canonical usage events and the frozen rate card. |
| `reports/llm_usage.json` / `reports/llm_usage.md` | Structured and readable LLM token/cost details. |
| `reports/patches/` | Patch manifest and retained framework or kernel diffs from managed workspace directories. |
| `state.json` / `progress.json` | Resume state and live progress. |
| `repair/` | Full repair diagnostics, per-round agent output, and rejected candidate patches. |

During repair, `status` shows the current round, phase and elapsed time.
Elapsed time alone does not show whether a worker is progressing.

Use `status` while a session is active. Use `report` to regenerate the final
artifacts after the session reaches a terminal state.

Common terminal states:

| State | Meaning |
|---|---|
| `done` | Accuracy passed and all requested performance work completed. |
| `perf_failed` | Accuracy passed, but the final gain remained below the requested target. |
| `failed` | Quantization, exported-checkpoint accuracy, or required throughput measurement failed. |
| `base_unhealthy` | The unquantized model was unhealthy in the selected runtime. |

Terminal run state and report-generation status are tracked separately. A
reporting failure does not replace the run result; use `report` to retry
terminal artifact generation.

For normal result handoff, keep `quant_ckpt/`, `reports/final.*`, and any files
under `reports/patches/`. Trace and intermediate evaluation directories are
mainly useful for diagnosis or further optimization.

Sessions created by earlier standalone versions are intentionally not
compatible with this in-tree module.

## LLM usage and estimated cost

Pipeline LLM calls, including PTQ, repair and kernel optimization, are recorded
in `llm_usage.jsonl`. Session reports show stage totals; `reports/llm_usage.md`
and `reports/llm_usage.json` provide token and cost details. Parent interactive
agent usage and GPU inference costs are excluded.

Costs are estimates from rates frozen in `llm_pricing.json`. The default uses
public rates; Gateway contract charges may differ. Missing usage or rates leave
costs partial or unavailable, rather than zero.

For custom rates, set `QUARK_QUANT_PERF_LLM_PRICING_FILE` before starting a new
session. Use a JSON rate card like this, with rates per million tokens and model
keys matching the served models. Resume keeps the session's frozen rates.

```json
{
  "currency": "USD",
  "models": {"anthropic/claude-opus-5-5": {
    "input_uncached_tokens": 4, "output_tokens": 20, "cache_read_tokens": 0.2,
    "cache_write_5m_tokens": 5, "cache_write_1h_tokens": 8
  }}
}
```

`quark-quant-perf report --session ...` regenerates reports from saved evidence
without calling an LLM or rerunning GPU stages.
