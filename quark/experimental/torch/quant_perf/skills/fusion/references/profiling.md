# Profiling Inference Kernel Fusion

Read for trace intake or matched before/after capture. Use the pinned framework's
public profiler interface; inspect installed help/API schema and capabilities
before choosing flags. Save exact server/client commands and complete logs.

## Intake and source identity

Preserve original captures and record known/unknown framework commit/import path,
model/revision, dtype/quantization, GPU/driver/runtime, topology/backend, graph/
compile flags, phase, token lengths, batch/concurrency, requests, warmup/window,
rank and device. Exact producing source is required for source-edge proof;
similar code at another revision may dispatch differently.

Analyze prefill/extend and decode separately. Rank-qualified traces aid discovery;
full TP acceptance requires every rank's matched evidence. TraceLens `.xlsx`
provides aggregate hotspots, but raw Chrome traces are needed for adjacency and
stream proof. Save `git status` and preserve user changes. Separate baseline and
candidate sources non-destructively; a modified branch with its feature flag
disabled is not the exact pre-change baseline.

## SGLang capture

Set an absolute server output path:

```bash
export SGLANG_TORCH_PROFILER_DIR="$PROFILE_DIR"
```

Warm the matched workload until compilation, autotuning and graph capture finish.
A fixed request count is only a starting point; graph-mode stability is the gate.
During sustained serving, request a short stage-separated profile using supported options:

```bash
curl http://127.0.0.1:PORT/start_profile \
  -H 'Content-Type: application/json' \
  -d '{"num_steps": 5, "profile_by_stage": true, "merge_profiles": true}'
```

Keep decode and extend traces and use the same request stream for both arms.
If CPU/Python stack capture fails, retain the failure and try supported minimal
GPU-only capture with shapes/stacks disabled. Keep working options identical
across arms and verify post-export health; a file alone does not qualify baseline.

## vLLM capture

After checking the installed interface, use `--profiler-config`, for example:

```bash
vllm serve "$MODEL" \
  --profiler-config '{
    "profiler":"torch",
    "torch_profiler_dir":"/absolute/profile_dir",
    "torch_profiler_use_gzip":true,
    "torch_profiler_record_shapes":false,
    "torch_profiler_with_stack":false,
    "ignore_frontend":true,
    "delay_iterations":2,
    "max_iterations":5
  }' \
  <unchanged-server-args>
```

After warmup, use `vllm bench serve ... --profile` or a fixed window:

```bash
curl -X POST http://127.0.0.1:PORT/start_profile
# send the fixed workload
curl -X POST http://127.0.0.1:PORT/stop_profile
```

Wait for flush completion; do not redundantly stop a completed automatic capture.
Enable shapes/stacks only when supported and needed. Lower-overhead follow-up
may use Nsight Systems on CUDA or supported rocprofv3 on ROCm; probe installed
versions rather than supplying CUDA-only options to ROCm.

## Trace qualification

```bash
python3 "$SKILL_DIR/scripts/analyze_trace.py" "$TRACE" \
  --output-json "$OUT/trace-analysis.json" \
  --output-csv "$OUT/kernel-summary.csv" \
  --output-md "$OUT/trace-analysis.md"
```

Reject/recapture absent phases/ranks, JIT/autotuning in the window, insufficient
repeated sequences, or mismatched stages/workload/topology/clocks/flags. A
production graph path requires nonzero `graph_launches` or an annotation proving
replay. Hundreds of device kernels may belong to one `hipGraphLaunch`/
`cudaGraphLaunch`; nearby eager launches alone do not prove ramp-up. Graph replay
does not inherently hide device kernels. Eager auxiliary captures can localize
source but cannot replace production graph-mode validation.

Trace `dur` is microseconds; summed event time is not wall time when streams
overlap. Use timeline/counter tools for critical path, occupancy and dispatch.
The analyzer reports graph/eager activity and repeated device nodes, without
estimating launch savings or speedup. Profiling instrumentation is excluded
from unprofiled timing.

## Match complete windows and localize changes

Keep raw files/hashes, identity, phase/rank, JSON/gzip completion, freshness,
expected coverage and post-capture health. Stale files cannot satisfy a new run.
Match graph/step instances by correlation IDs or explicit ranges scoped to
rank/process/device; host GraphLaunch duration is not the device window.

Select **all complete instances** of the predeclared graph/phase. Preserve draft
graphs and incomplete/eager tails and explain exclusions. Different tails prevent
whole-window subtraction but may leave a separately proven matched region.
Record expected/observed graph counts, target/draft roles, shapes, exclusions and
all changed families. Count agreement cannot establish window comparability;
recapture unmatchable regions rather than trimming to expected counts.

Keep per-instance spans and summed event time for every rank, full family and
exact-name counts. Use `all_kernel_deltas`, including small omitted families;
`kernel_deltas` is the display subset. Report displayed/omitted family counts
or use `--threshold-pct 0` for a complete table.

Retain the first slow complete graph and all other valid samples. Compare the
same structural instance across ranks and attribute by family/event; unchanged
collective counts may hide time regression. Do not trim/recapture for favorable
timing. Distinguish mechanism engagement, profiled time change and unprofiled
E2E verdict. Cross-rank coincidence localizes symptoms, not causality; record
`unknown` unless a bounded controlled diagnostic establishes the cause.

## Exact raw comparison

Use raw summaries and a predeclared exact count contract for mechanism checks:

```bash
python3 "$SKILL_DIR/scripts/compare_trace_summaries.py" \
  "$BEFORE_JSON" "$AFTER_JSON" \
  --count-contract "$RUN_ROOT/expected-counts.json" \
  --output-json "$RUN_ROOT/trace-comparison.json" \
  --output-md "$RUN_ROOT/trace-comparison.md"
```

See [experiment-contract.md](experiment-contract.md) for the contract. Copy/layout
elimination may have no NEW kernel. Capture both arms in the same validation
session; unrelated historical traces cannot serve as the control. TraceLens
reports can supplement hotspot analysis, but do not supply exact raw counts.
