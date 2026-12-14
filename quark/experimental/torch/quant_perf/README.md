# Quant-Perf Pipeline

With `--roofline-method profile_roofline --kv-cache-precision-candidates native fp8`,
search invokes a bounded source-analysis LLM task after native profile
validation and before candidate scoring. Instructions are in
[KV_CACHE_ANALYSIS.md](agent-instructions/KV_CACHE_ANALYSIS.md). It must confirm
target attention dispatch, analyze new kernel code when dispatch changes, and
separate cache storage precision from matrix operand precision. Unsupported
analysis fails explicitly; it does not use target performance to fit estimates.

Artifacts live in `<session>/baseline_roofline/kv_cache/`. An optional prepared
`request.json` can supply compiled sources, exact workloads and additional
hardware issue capacities. Framework/kernel source roots are discovered from
the runtime when no request exists. Source collection, work extraction and
capacity coverage can still be insufficient for unfamiliar implementations.
Saved evidence is checked again before reuse and search resume.
Hardware rates describe the entire GPU by default. Requests with compiled
execution evidence may specify `required_cost_rates` by native kernel name
to prevent omitting vector, scalar or LDS work from either cost tree.

Replay just this analysis stage on saved native evidence:

```bash
quark-quant-perf kv-cache-analysis --request /absolute/path/request.json \
    --output-dir /absolute/path/analysis_output
```

Use `--previous-analysis /absolute/path/analysis.json` to recheck a saved
source-only candidate and repair validation failures. Native evidence is
reparsed and costs are reevaluated before reuse; a saved prediction is not
taken as input.

The request supplies `native_trace_path`, `scenario`, `runtime`,
`baseline_time_s`, `rates`, source paths/roots, and optional per-call
`event_workloads`. FP8 source/compiled artifacts are allowed; FP8 timing traces
and benchmark results are excluded. This command does not run GPU inference.

The native packet retains every call's ID, duration, stream order and available
annotation context. Source analysis supplies invocation selectors and workload
expressions; the program validates their coverage and recorded values before
aggregating equal configurations. Same-name attention specializations therefore
retain separate timings even without prepared `event_workloads`. The prompt
uses a compact call index, while the saved packet and prediction preserve the
individual-call provenance. Unverifiable bindings fail explicitly. Earlier
aggregated analyses must be regenerated for the updated packet protocol.

`quark.experimental.torch.quant_perf` is an experimental, CLI-first pipeline
for quantizing PyTorch and Hugging Face LLM checkpoints, validating the
exported model's accuracy, and optionally measuring or optimizing inference
performance.

For a container-based walkthrough with accuracy-only and accuracy-plus-performance
examples, start with the [ROCm Quick Start](QUICKSTART.md).

The default quantization route uses
`quark.experimental.torch.mix_precision`. Supplying `--quant-strategy` selects
the direct PTQ route. vLLM is the supported default inference framework; Atom
is available as an experimental framework.

## Managed workflow

```text
input and runtime validation
  -> baseline framework health
  -> quantization or mixed-precision search
  -> exported-checkpoint accuracy gate
  -> [measure or optimize] baseline and quantized throughput
  -> [optimize, when the target is missed]
       TraceLens / vendor GEMM tuning / GEAK
       -> candidate validation and retention
  -> FINAL cleanup and reports
```

The accuracy path is always required. Performance stages are selected with
`--performance-mode`:

| Mode | Behavior |
|---|---|
| `off` | Stop after the exported-checkpoint accuracy gate. This is the default. |
| `measure` | Measure baseline and quantized throughput without running performance optimization. |
| `optimize` | Check the throughput target and, when needed, run the available performance-optimization stages. |

There is one FINAL stage in the managed run. It runs after the selected stages
finish, or after a terminal failure. The `report` subcommand may explicitly
regenerate those terminal artifacts later without rerunning GPU work.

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
Day 0 candidates use isolated environments and are accepted by runtime checks.

### Runtime components

The following versions provide the runtime reference stack:

| Component | Required when | Reference version |
|---|---|---|
| vLLM | The managed vLLM workflow | `v0.25.0` |
| AITER | A selected backend requires AITER | Minimum `0.1.15`; example pairing: `0.1.16` |
| FlyDSL | Required by the selected AITER build | `0.2.0` for AITER `0.1.16` |
| TraceLens | A missed optimization target enters PerfOpt | `v1.0.0` |
| GEAK | Source-level kernel optimization is required | `v4.1.0` |
| Claude CLI | GEAK drives its `kernel_workflow` and `e2e_workflow` through it | `>= 2.1.177` |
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

Upgrade AITER only when it is below `0.1.15`; older releases can suffer a long
FP8 block-scale dispatch-table compilation. For example, install an AITER
`0.1.16` wheel matching the ROCm, Python, and platform together with FlyDSL:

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

Prepare a GEAK source checkout when source-level kernel optimization is needed.
Quant-Perf invokes its Workflow files directly, so the `geak` Python package
does not need to be installed:

```bash
git clone --depth 1 --branch v4.1.0 https://github.com/AMD-AGI/GEAK.git /path/to/GEAK
export GEAK_ROOT=/path/to/GEAK
export CLAUDE_BIN="$(command -v claude)"
test -f "$GEAK_ROOT/kernel_workflow/kernel_workflow.js"
test -f "$GEAK_ROOT/e2e_workflow/scripts/parse_profile.py"
claude --version  # Requires >= 2.1.177.
```

`--geak-timeout` bounds each kernel's GEAK run. When it expires before GEAK's
final validation, the last round winner GEAK committed (`current_best.diff`)
is re-checked with GEAK's correctness command on exactly those bytes and, if
it passes, validated end to end like a finished result; a patch from an
unfinished round is discarded.

Each kernel's GEAK harness reproduces the end-to-end benchmark that the patch
must speed up. Trace case counts are scaled to one serving wave of
`--bench-concurrency` requests with `--isl` input and `--osl` output tokens,
and the profiling server records the launches of the selected Triton kernels,
with their arguments and bounded tensor values, as fixtures that GEAK replays.
When framework code launches the kernel, as vLLM's Triton attention backend
does, the patch may change that launcher together with the kernel.

`--kernel-optimizer claude` replaces GEAK in kernel mode with one Claude Code
session per ranked kernel, using `--kernel-optimizer-model` (default
`claude-opus-5-5`) at the repair effort. The session gets the same task and
serving workload as GEAK, edits the kernel in its candidate worktree, and writes
its own correctness and timing harness. The harness loads the baseline and the
edited code side by side through `kernel_views`, a loader that Quant-Perf
provides: each side imports the kernel with the editable modules it uses, the
baseline from a pristine copy of every file the session may edit. Quant-Perf
then keeps only the edits a kernel patch may contain, which are modifications
of tracked source files in the kernel's directory and of its launcher or
config, and re-runs the harness on them in its own process group. The run
counts only when the harness exits 0, gives every case an explicit verdict,
reproduces the traced workload cases one to one with their dims, dtypes and
call counts, and imports every edited module through both sides. The harness
must also leave the repository unchanged, and each side must have run the
pristine copy or the saved edits byte for byte, so the verified code is the
delivered patch. With the edits reverted the harness must report parity, and
the patch then goes through the same patch checks, accuracy gate and throughput
retention as a GEAK patch.
`--geak-timeout` bounds each session, and edits left by a stopped session are
measured the same way. The mode needs the Claude CLI but not GEAK; the
workload cases come from GEAK's `parse_profile.py` when `GEAK_ROOT` is set.

`--geak-mode e2e` hands the whole vLLM serving stack to GEAK's `e2e_workflow`
instead of optimizing the selected kernels one at a time. GEAK profiles the
server, optimizes its dominant kernels, and integrates each change that raises
the server's throughput into a `PYTHONPATH` overlay. Quant-Perf validates that
overlay like any other candidate, with its accuracy gate and ABBA throughput
retention. `--geak-e2e-timeout` bounds the GEAK run (12 hours by default). If
GEAK stops before its final deliverable, for example because that budget
expires, Quant-Perf validates the last overlay that GEAK accepted. A kernel
rewrite that GEAK's director validated but that never reached GEAK's serving
A/B goes through the same retention as a source patch, on top of that overlay.
GEAK's Claude usage is recorded as in kernel mode. The mode requires
`--framework vllm` with tensor parallelism only: GEAK serves the model on the
first tensor-parallel-size GPUs it is given, so a session with a pipeline or data
parallel size above 1 stops at startup. It also requires GEAK's E2E entry point:

```bash
test -f "$GEAK_ROOT/interface/run_e2e.py"
```

Forge ships in Hyperloom as `kernelforge gemm-tune`:

```bash
git clone https://github.com/AMD-AGI/Hyperloom.git /path/to/Hyperloom
python -m pip install -e "/path/to/Hyperloom[forge]"
kernelforge gemm-tune --help
```

Vendor GEMM tuning routes each GEMM to the tuner of the library that
dispatches it. GEMMs that AITER dispatches, which under Atom are all linear
layers, are retuned with AITER's own tuners from the shapes the server reports
as untuned: BF16 with hipBLASLt candidates, A4W4 ASM, and A8W8 preshuffled
FlyDSL. Other vendor GEMMs selected from the trace go to Forge, which supports
vLLM and SGLang; a Forge result that would override an AITER table is dropped.
Without Forge only the AITER lanes run, and the main workflow does not fail.

Advanced FlyDSL and ASM paths are capability-gated at runtime. A newer package
version alone does not guarantee compatibility with the selected GPU and
backend.

## Environment

Set an AMD LLM Gateway key when using direct PTQ, LLM-assisted runtime repair, or
GEAK. Evaluation-profile discovery may also use the gateway to extract settings
from unstructured evidence, but that optional call fails open to the packaged
evaluation policy when no usable key is available:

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
| `GEAK_ROOT` | GEAK source checkout |
| `GEAK_MODEL` | GEAK model override (default `claude-opus-5-5`) |
| `QUARK_QUANT_PERF_KERNEL_OPTIMIZER_MODEL` | Model for `--kernel-optimizer claude` (default `claude-opus-5-5`) |
| `QUARK_QUANT_PERF_LLM_CODEGEN_MODEL` | Model for repair code generation (default `claude-opus-5-5`) |
| `QUARK_QUANT_PERF_LLM_DECISION_MODEL` | Model for decision points such as accuracy-failure classification and evaluation-profile discovery (default `claude-sonnet-5-5`) |
| `CLAUDE_BIN` | Explicit Claude CLI used by the Agent SDK |
| `QUARK_QUANT_PERF_LLM_CODEGEN_MODEL` | Shared repair model; default `claude-opus-5-5` |
| `QUARK_QUANT_PERF_LLM_CODEGEN_EFFORT` | Explicit repair effort; default `high`, complex callers may select `xhigh` |
| `QUARK_QUANT_PERF_EXPERIENCE_STORE_PATH` | Cross-session experience database |
| `QUARK_QUANT_PERF_FORGE_GEMM_TUNE` | Forge command override, or `off` to disable Forge |
| `QUARK_QUANT_PERF_MXFP4_MOE_BACKEND` | Default MXFP4 MoE backend override |
| `QUARK_QUANT_PERF_MXFP4_GEMM_BACKEND` | Default dense MXFP4 backend override |
| `QUARK_QUANT_PERF_W4A8_GEMM_BACKEND` | Default dense W4A8 backend override |
| `AITER_CONFIG_FMOE` | AITER tuned fused MoE configuration for FlyDSL |

The accepted gateway variables may instead be stored in the Quark checkout's
gitignored `.env` file. Never commit a real key.

`--day0-support` includes managed baseline repair, bounded bidirectional runtime
version selection, pinned upstream model implementations and compatibility
export fallback. Released
versions are ranked using author-tested environments and model support evidence;
checkpoint version hints do not prove support. The isolated vLLM installer
records and relaxes its Quark and Transformers pins, then validates the actual
runtime without replacing the task's Quark implementation.

Ordinary repair can restore model-declared missing dependencies and broken
installed native dependency providers in an isolated environment. New architecture
adaptation requires Day 0 support; `--fix-base-framework` opts ordinary runs into
baseline repair. Framework and kernel source repair remain constrained by the
source policy and failure evidence. Automated repair never edits
Quark source or original checkpoint weights. Accepted environments and patches
must be bound to the actual execution workers.

Baseline and quantized accuracy repairs share the managed repair service.
Day 0 can additionally repair the selected Transformers source or generate a
checkpoint adapter containing canonical geometry, partition patterns and existing
weight-conversion operations. The adapter is validated against checkpoint headers
and bound by its content hash; it never changes the original config or weights.

Baseline scores below 50% trigger evidence-based diagnosis and easy model-card
reference lookup. Low scores alone do not authorize repair. Baseline acceptance
uses the configured health floor and verifies that established evaluation faults
are gone; quantized acceptance uses the relative accuracy gap against a healthy
baseline. Loading and short generation
are preliminary checks. Both accuracy checks use `--gsm8k-num-samples`; changing
the runtime or evaluation profile invalidates affected evidence. The default is
1319 samples. Tests may explicitly select 200 samples and `--performance-mode off`.

When an ordinary export fails, Day 0 first preserves the exact recipe through
file2file if it needs no calibration. Otherwise, its independent artifact export
selects a compatible calibration-free recipe from the requested precision modes.
The same failed route is skipped while source, recipe, adapter and execution
bindings match. Storage errors and stale export plans do not trigger fallback.
Changing the recipe discards the original simulation score.

Independent file2file artifacts retain separate file-validation, load-validation
and accuracy-validation results. A missing or stale baseline skips accuracy
comparison. Exporting an artifact never replaces the primary terminal outcome.

## CLI usage

The examples below use:

- vLLM on one MI355X GPU;
- the GPU-supported default layer-precision search space;
- native KV cache;
- 100 GSM8K samples for search and exported-checkpoint validation;
- a maximum relative accuracy degradation of `0.03`.

`native` preserves the model's existing KV precision. On ROCm, DeepSeek V4
uses its native `fp8_ds_mla` storage automatically. Explicit `--kv-cache-scheme`
or `--vllm-extra-arg '--kv-cache-dtype=...'` settings apply to search, accuracy,
throughput and serving; conflicting settings are rejected before execution.

The current GPU-specific defaults are:

- MI300X / MI325X: `native`, `fp8`, `ptpc_fp8`
- MI350X / MI355X: `native`, `fp8`, `ptpc_fp8`, `mxfp4`,
  `mxfp4_fp8`

`mxfp6_e2m3` is excluded from the automatic defaults but may be requested
explicitly on supported hardware.

Adjust the model path, GPU selection, tensor parallelism, sequence lengths, and
concurrency for the target system.

Configure TP/PP/DP through `--vllm-extra-arg`. On a single node, Quant-Perf
selects `TP * PP * DP` GPUs starting at the physical `--gpu-id`, within the
inherited device allocation. Offline accuracy, throughput, search and repair
require `DP=1`. Native vLLM serving supports local DP; ATOM serving supports TP only.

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

Use `measure` to record baseline and quantized throughput without running
TraceLens, vendor tuning, or GEAK:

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

### Accuracy and performance targets

Use `optimize` when both the accuracy requirement and a minimum end-to-end
throughput gain must be met. A target of `1.55` means 1.55 times the baseline
throughput, or a 55% gain:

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
  --bench-concurrency 64
```

Supplying `--target-gain` without `--performance-mode` also selects
`optimize`. Using `--performance-mode optimize` without a target uses the
default target of `1.2`.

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
tuning, GEAK, and candidate retention remain specific to `optimize`.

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

For Atom, the baseline is measured once. The final gain compares two measurements
of the optimized server with it, so it has no ABBA drift compensation, and a resumed
session reuses it, so a resume must inherit the same `AITER_*`, `ATOM_*`,
`FLYDSL_*`, `HIP_*`, `HSA_*`, `ROCR_*` and `VLLM_*` settings or Quant-Perf
rejects it.

Framework repair is not supported in this mode yet: `--fix-base-framework` and
`--day0-support` are rejected, and load, accuracy or throughput failures are
reported instead of repaired.

### Kernel fusion after large-kernel optimization

Fusion is disabled by default. Use `--kernel-fusion` to enable it, or
`--no-kernel-fusion` to disable it explicitly. Resuming without either flag
preserves the session's saved fusion setting. A flag supplied on resume only
takes effect if the session has not yet reached the fusion decision; to add
fusion to a session that already finished PerfOpt, use
`--retry-perfopt --kernel-fusion`, which reruns large-kernel optimization too.

When enabled and large-kernel optimization misses the target, the fusion stage
authors and locally checks a patch against the accepted source stack. Shared
verification then checks full accuracy, matched traces and kernel-count
transitions, and fresh-process ABBA throughput without editing the candidate.
`--fusion-max-absolute-accuracy-drop` defaults to 0.005 (0.5 percentage points)
relative to the fixed pre-fusion stack; the overall session accuracy gate also
applies. Fusion retention requires measured end-to-end non-regression, while
large-kernel retention keeps its positive-gain threshold. Accepted fusion
patches accumulate on the stack, which receives a final measured check.

Fusion keeps separate persistent planner, fixture-engineer and production-author
conversations per candidate. The fixture engineer prepares the harness first;
the parent executes every frozen baseline case, including TP ranks and production
compile/graph paths, before the author edits production code. The author reuses
the frozen harness and receives parent validation feedback in the same conversation.
`agent-state/` stores conversations, `harness/` stores baseline fixture evidence,
and `revisions/` preserves failed implementations and verdicts. Interrupted author
deliveries save their latest owned patch. `--fusion-max-delivery-retries` defaults
to 2 resumed deliveries within a phase, before spending an outer repair round;
`--fusion-max-repair-rounds` remains the limit on reviewed/native revisions.
Neither delivery continuation nor baseline fixture qualification substitutes for
candidate verification.

Instrument checks keep frozen fixtures and measurements honest:

- Incomplete review deliveries (missing obligations or citation roles) are
  redelivered to a fresh independent reviewer within the delivery-retry bound.
- B0 qualification runs each case twice. Nondeterministic inputs return the
  harness to its engineer; outputs that B0 cannot reproduce under the frozen
  policy reopen planning before any candidate result exists.
- The candidate run must execute the changed function-body lines of every changed
  file, and eager fused/fallback cases must launch the kernel families predicted
  by the frozen count contract.
- Verification runs the matched graph profile before full accuracy. Kernel counts
  cover graph-replay kernels; eager kernels outside the window are reported, and
  a newly launched eager family fails.
- Throughput warms up until two consecutive generations agree within 1% (2-4
  runs). An inconclusive ABBA is replaced once in-process; the final stack reuses
  an identical cumulative receipt, and an unverified final stack is never reported
  as meeting the target.

`perfopt/fusion_generation.py` owns fusion planning, harness preparation,
implementation and local checks, returning a frozen `FusionCandidate` to the
shared retention service. `FusionStage` owns the baseline, repair budget and
restoration. The single-kernel generator retains its GEAK/vendor-specific flow.
Both generators query `build_optimization_knowledge` through the existing
`kernel_optimization` domain. Structured `optimization_kind` and phase filters
route cards to kernel or fusion consumers; legacy cards default to kernel.
Fusion uses curated cards and its campaign/revision history. Single-op experience
matching is not applied to multi-op fusion candidates. Successful role deliveries
are recorded under `evidence/knowledge/`; resumed conversations receive only new
or changed cards and execution facts. Invalid execution remains distinct from a
measured candidate failure, and all retrieved guidance is advisory.

Fusion source snapshots, Python inventories and fixture discovery use the common
`workspace/source_tree.py` cache rules and prune generated directories. Tracked
or previously bound source remains checked even in a normally excluded directory.
Runtime libraries such as `.so` files are preserved outside generated directories;
native dependency binding continues to check required libraries independently.
Parent evidence directories remain separate from candidate-authored fixtures.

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

The real accuracy gate resolves output budgets from explicit evaluation
settings, a matching model-card lm-eval command, or the task's generation
settings. Otherwise it allows up to 32768 output tokens; normal EOS and stop
conditions still end generation early. Only this fallback budget may be reduced
to fit the model's supported context.

Before loading weights, lm-eval prepares and caches the selected samples using
the source tokenizer, chat template, and few-shot settings. Automatic context
sizing covers every actual prompt plus its output budget, with up to 256 tokens
of margin. Explicit conflicting lengths fail before inference. The baseline and
exported model reuse the frozen requests and lengths; changed requests invalidate
cached scores, and an incompatible exported tokenizer is rejected.

The finalized profile and request manifest are saved under `evaluation/`.
Each evaluation attempt writes `context_diagnostics.json`, including the number
of outputs that ended at the length limit. This is diagnostic evidence, not an
automatic retry or a guarantee that the output budget is sufficient. There is
no pilot inference or automatic budget escalation. Performance and search keep
their own context settings.

Thinking controls use the template's declared `enable_thinking` or `thinking`
variable. Unsupported explicit switches fail before loading weights. Confirmed
native reasoning protocols, including DeepSeek-R1-0528, are labelled `native`;
unknown defaults are not labelled `nothink`. Active reasoning requires an end
marker from the template or a matching evaluation recipe, verified against the
tokenizer. lm-eval scores the final answer after this marker; empty final answers
count as incorrect. Missing markers also count as incorrect, with the original
output and stop details saved in `context_diagnostics.json`. This adds no pilot inference or
automatic rerun; the frozen protocol is shared by baseline and exported models.

### Search-space notes

- Omit `--layer-precision-candidates` to use the complete supported default
  search space for the selected GPU.
- Set `--layer-precision-candidates` only when the search must be restricted or
  extended explicitly.
- `native` is always retained as the layer-precision fallback, including when
  an explicit list is supplied.
- KV-cache candidates do not add an implicit fallback. Include `native`
  explicitly when it should be searched.
- `--max-search-candidates 20` is the default. Use
  `--max-search-candidates 0` to remove the candidate-attempt limit.
- A passing start searches higher Roofline scores. A failing start searches
  lower scores until the first passing candidate or exhaustion of that
  direction, then switches to higher scores. Once searching higher scores,
  accuracy failures do not reverse the direction. Search stops at the attempt
  limit or when no higher-score candidates remain; remaining lower-score
  candidates are not evaluated.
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

`--search-moe-backend` and `--inference-moe-backend` independently control search
and exported-checkpoint inference (both default to `auto`). Search isolates
AITER MoE settings and negotiates each layer's implementation from the plugin
QDQ adapter registry and vLLM's compatibility checks. Users normally omit
`--search-moe-backend`. The filtered candidate set determines the weight and
activation requirements; selection runs during layer construction, before its
weights are created. Known paths include generic Triton, unfused Triton with
packed MXFP4 weights, and AITER W4A16 two-stage with matching source weights.
New models sharing these implementations need no model-name rule. Explicit
incompatible overrides fail with concrete rejection reasons. Inference keeps
its separate defaults.

The search log records the requested and selected backends with the reason.
`state.json` also retains `mix_precision_search.moe_backend_resolution` and
`resolved_runtime_args` when search returns or raises, including engine errors.
If engine startup fails before the worker report is available, the decision can
remain `pending`; consult the worker log for detailed rejection reasons.

The general examples intentionally omit MXFP4 backend flags. Without explicit
overrides, exported-checkpoint inference uses `aiter` for MXFP4 MoE, `triton` for dense MXFP4
GEMM, and `triton` for dense W4A8, unless the corresponding environment
variables select another backend. These defaults are the normal supported
path.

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

With the default `--inference-moe-backend auto`, the AITER runtime is enabled for every
MoE model, quantized or not, so the original and the exported model of a session run with
the same kernels. Dense models are not affected. MoE models whose experts use
`gelu_pytorch_tanh`, such as Gemma 4, are not affected either, because AITER's MoE
kernels do not implement that activation. An explicit `--inference-moe-backend`
keeps the previous AITER policy, so a model that runs slower with AITER can select
`triton` when the exported checkpoint supports it (for example FP8); MXFP4 checkpoints
support only `emulation`, which is much slower.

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

### Accuracy and performance targets

```text
Run the complete managed Quant-Perf workflow for
/models/Qwen3.5-35B-A3B.

Requirements:
- Objective: satisfy both the accuracy and end-to-end performance targets.
- Framework: vLLM.
- Layer precision search space: use the defaults supported by the selected GPU.
- KV-cache precision candidates: native.
- GSM8K samples for search and exported-checkpoint validation: 100.
- Maximum relative accuracy degradation: 0.03.
- Performance mode: optimize.
- Minimum end-to-end throughput multiplier: 1.55x, corresponding to a 55%
  gain over the baseline.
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
| `reports/llm_usage.json` / `reports/llm_usage.md` | Structured and readable token/cost details from the same accounting snapshot as FINAL. |
| `reports/patches/` | Patch manifest and retained framework or kernel diffs from managed workspace directories. |
| `state.json` / `progress.json` | Resume state and live progress, including repair rounds, generation/verification phases, timestamps, and final status. |
| `repair/` | Full repair diagnostics, per-round agent output, and rejected candidate patches. |

During repair, `status` shows the current round, phase, and elapsed times.
These times are calculated when read and are not a worker heartbeat. The Repair
Journey summarizes per-round and total timing; older sessions without timing
records show missing values.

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

## Code layout

```text
orchestration/  run intake, specification construction, and orchestration
evaluation/     accuracy profiles, GSM8K, and throughput measurement
knowledge/      reusable runtime experience, review, and audit records
landing/        framework adapters and managed model serving
llm/            audited direct LLM calls
perfopt/        trace analysis, source resolution, GEAK, and vendor GEMM tuning
pipeline/       reusable accuracy, benchmark, landing, and retention stages
quantize/       mixed-precision search and direct PTQ delegation
repair/         failure classification and bounded repair workflows
reporting/      FINAL structured and Markdown report generation
runtime/        backend environment, recovery policy, and inventory
session/        persisted contracts, checkpoints, locks, and progress
workspace/      source discovery and managed Git worktrees
```

The console entry point is
`quark.experimental.torch.quant_perf.cli:main`.

## LLM usage and estimated cost

Quant-Perf records API decisions, PTQ agents, repair CLI rounds, and GEAK's Claude
Workflow usage in `llm_usage.jsonl`. Session/final reports show stage totals and link to
`reports/llm_usage.md`. That readable detail and `reports/llm_usage.json` show usage by
stage, served model, source and call type, plus invocation status and frozen rates.
Parent interactive Agent usage and GPU inference costs are outside this scope.

Native response IDs prevent duplicate counting. Interrupted or incomplete calls retain
known subtotals; unknown complete totals remain null. Input includes cache reads/writes,
and output follows provider normalization. Reasoning detail is informational and is
not added to output or cost again. Native reported costs remain separate from estimates;
request and summary cost observations can overlap and are not summed.

While GEAK runs, owned native transcripts are collected every 30 seconds, and only
new or improved usage records are saved. Final collection waits for the reader to
stop. Workflow completion is checked against the owned Claude session and evaluation
directory; missing, running, or conflicting receipts keep coverage partial. Older
ledgers containing a background task ID as `workflow_id` can still use matching receipts.
In e2e mode, `run_e2e.py` does not report its Claude session. Quant-Perf pins the
evaluation directory that GEAK uses (`GEAK_EVAL_DIR`) and owns the driver session
whose launching prompt passes that directory to the workflow, so usage is collected
while GEAK runs and after it stops at its budget. The Workflow receipt, written when
the workflow ends, confirms completion.

The detail report separates uncached input, cache reads, cache writes at 5-minute and
1-hour lifetimes, and output. Those five disjoint estimated costs reconcile to the
known subtotal. Unclassified cache writes are visible without inventing a rate.
`invocation_count` counts task-level invocations; `observed_request_count` counts
deduplicated, selected native request records. `request_count` stays null until
request coverage is complete. Unknown rates display as unavailable, not zero cost.

Costs use frozen `llm_pricing.json` rates, defaulting to public rates from GEAK v4.2.0.
Missing usage, prices, cache-write lifetimes, or unsupported charges leave cost partial.
Set `QUARK_QUANT_PERF_LLM_PRICING_FILE` before launch for contract rates per million tokens:

```json
{
  "currency": "USD",
  "basis": "Your gateway contract, effective date",
  "source": "Your rate-card reference",
  "models": {
    "anthropic/your-model": {
      "input_uncached_tokens": "2", "output_tokens": "10", "cache_read_tokens": "0.2",
      "cache_write_5m_tokens": "2.5",
      "cache_write_1h_tokens": "4"
    }
  }
}
```

Resume recovers only registered native sessions; reporting reuses saved usage and prices.
All report views use one aggregation snapshot. `accounting_snapshot_id` fingerprints
the parsed ledger, audit, frozen pricing and read warnings; the pricing file also has
its own `snapshot_id`. Re-running `quark-quant-perf report --session ...` regenerates
these projections without collecting usage, calling an LLM, or rerunning GPU stages.

The layout follows GEAK v4.2.0's separate readable/structured accounting artifacts and
Hyperloom's distinction between task invocations and provider costs. Quark retains
its native event identities for deduplication and replay rather than adding external
summary totals to already captured requests.
