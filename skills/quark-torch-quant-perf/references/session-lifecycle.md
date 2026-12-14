# Quant-Perf Session Lifecycle

## Canonical phases

1. Validate inputs and environment.
2. Check baseline framework health.
3. Quantize or search configurations.
4. Load the exported checkpoint and run the real quantized accuracy gate.
5. If performance mode is `measure` or `optimize`, benchmark baseline and
   quantized throughput.
6. If performance mode is `optimize`, decide whether PerfOpt is required.
7. Run TraceLens bottleneck analysis when optimization is required.
8. Optimize eligible kernels with Claude Code (the default) or GEAK, or with
   vendor tuning.
9. Validate and retain accepted changes.
10. When `--kernel-fusion` is set, run small-kernel fusion after large-kernel
    retention/reconciliation.
    Author and locally check a frozen numerical/state/graph-correct candidate.
    The shared verify/retention service then runs full accuracy, matched kernel
    counts and fresh-process ABBA measured non-regression. It never edits source
    implementation or fixtures; bounded repairs return to fusion authoring.
11. Run terminal cleanup and generate FINAL reports.

Steps 5-10 are optional according to the selected performance mode and whether
the target is already met. Every terminal path runs the same FINAL stage once.
With `--quantize-only`, only quantization, artifact validation and FINAL apply;
accuracy and performance are `not_requested`. A completed PTQ session is reused
only for the same request with valid artifacts; a different scope needs a new session.

## Session artifacts

Inspect these files in priority order:

```text
<session>/state.json
<session>/progress.json
<session>/reports/final.json
<session>/session_breakdown.json
<session>/session_report.md
<session>/kernel_source_resolution.json
<session>/geak/
```

`state.json` owns resumable state. `progress.json` is a live human-facing
projection and may retain historical warnings. FINAL reports own the terminal
summary.

## Common terminal states

| State | Meaning |
|---|---|
| `done` | All requested work completed; output-only scope validates artifacts without accuracy evaluation |
| `perf_failed` | Accuracy passed, but final gain remained below target |
| `failed` | Quantization, quantized accuracy, or required throughput measurement failed |
| `execution_failed` | A required execution stage failed; saved search scores may still be usable |
| `compatibility_blocked` | Required original-model support could not be verified |
| `base_unhealthy` | The unquantized model was unhealthy in the selected runtime |

Terminal stage and `report_status` are independent. A reporting failure
preserves the terminal run result; use `quark-quant-perf report` to retry
artifact generation.

## Resume decisions

- Reuse the session without a retry flag when it stopped at a resumable
  non-terminal stage.
- Use `status` for a running session. Use `report` only after a terminal state
  has been recorded.
- Use `--retry-accuracy-gate` to reopen a terminal accuracy failure or when the
  runtime/source fingerprint changed.
  A failed mixed-precision search without a usable candidate also reopens at
  quantization with this flag. Matching healthy baseline evidence is reused;
  the normal runtime fingerprint checks still apply.
- Use `--retry-perfopt` to reopen `perf_failed` only when accuracy and the
  baseline/quantized throughput pair remain reusable.
- Use `--retry-compatibility` after resolving original-model support or changing
  the selected stable runtime. Resume keeps the original source and request,
  preserves valid evidence and artifacts, and reruns only invalidated stages.
  An unchanged successful session remains complete. An explicitly different
  search budget for a completed or exportable search requires a new session;
  omitting the budget preserves the executed cap.
- A `temporary_start` checkpoint is an unscored, calibration-free export
  saved by Day 0 after a support or initialization failure, including an
  unhealthy baseline. An `artifact_only` checkpoint may preserve the best
  valid scored candidate after a search crash. Neither completes
  the original request or replaces the original model on resume.
- Simulation score, real exported-checkpoint accuracy and measured throughput
  are separate evidence. A metric without its own execution is `not_evaluated`.
  Custom library search exclusions must keep `lm_head` native when vLLM cannot
  simulate that projection; Quant-Perf includes this exclusion automatically.
- Do not edit `state.json` manually to bypass fingerprint or stage checks.
- If source repositories change, rerun every gate invalidated by the new
  runtime fingerprint.

## Performance interpretation

```text
accuracy gap = (baseline score - quantized score) / baseline score
quant-only gain = quantized TPS / baseline TPS
final gain = retained-patch TPS / baseline TPS
```

Microbenchmark speedup is candidate evidence only. Large-kernel KEEP requires
managed correctness checks and real end-to-end gain above its retention floor.
Fusion KEEP uses a separate frozen policy: numerical/state/graph correctness,
full-suite accuracy drop within the predeclared absolute accuracy-drop tolerance (default 0.005), separate from A/A stability, exact predicted kernel-count
reduction, and stable complete ABBA measured multiplier >=1.0. A retained fusion
may still miss the session's global target. Noise is reported separately; this
is measured non-regression rather than a statistical confidence guarantee.
Rejected candidates remain diagnostics and are not final artifacts.

## Fusion ownership and budgets

`--fusion-max-candidates` counts distinct mechanisms. Each owns one attempt with
preserved failures and `revisions/`; `--fusion-max-repair-rounds` bounds repairs.
Planner, fixture engineer and production author resume separate candidate-local
conversations in `agent-state/`; reviewers are independent.
`--fusion-max-delivery-retries` bounds interrupted/transport continuations within
a phase before an outer repair, never measured-gate retries. Preserve the latest
owned patch even on delivery failure; `repair-context.json` gives current source
and failure history rather than a recalled pre-rollback state.

The parent owns runtime/device/source isolation, tensor snapshots and native
verification. B0 receipts in `harness/` qualify every frozen case/rank/graph replay
for executability only. The production author reuses that harness. Reopen it only
for explicit source-cited fixture defects with fresh B0 qualification; production
defects and review delivery errors leave it frozen. Verify may apply/restore/save
exact candidate bytes, but cannot edit implementation, fixtures or contracts.

Bootstrap, worker-launch and missing/malformed/mismatched parent receipts return
pending for infrastructure repair without spending automatic author revisions.
Retain all rank/process receipts. An external environment repair may resume the
bound attempt; protected verifier changes require a new qualified experiment,
with old failure/budget preserved. Never rewrite hashes to reuse stale evidence.
A started unit command is not a numerical verdict. Invalid execution remains
`awaiting_repair`; valid failed comparisons require changed implementation before
validation. Unchanged failures cannot be resampled. Diagnose from native receipts
and version history, which take precedence over historical planner summaries.

Starting with the second retained fusion, cumulative ABBA against initial B0
must pass before saving, alongside incremental comparison. Its receipts own
fusion attribution. Shared final-stack verification owns FINAL throughput/gain;
do not multiply historical gains. Earlier accepted candidates remain intact
while the current candidate is repaired.
When the last retained candidate's comparable cumulative ABBA (or, for a single
fusion, its own ABBA) measured exactly the campaign B0 against the final stack
bytes, final-stack verification reuses that receipt. Otherwise it measures a
fresh ABBA with one in-process replacement if inconclusive. A final-stack gate
that does not pass leaves the reported target unmet.

## Fusion continuation

A pending attempt leaves stage `perfopt`, performance status
`awaiting_fusion_repair` and cleanup deferred. Resume its saved pipeline context
directly after large-kernel retention with original cases, runtime binding and
consumed budgets; do not rerun PTQ/search or kernel optimization. Source/evidence
drift blocks reuse. Budget exhaustion without valid evidence remains pending,
never success. A/A and initial profile are reused only while bindings remain
valid; each candidate needs full accuracy against campaign A0, matched traces
and E2E ABBA. A terminal PerfOpt retry archives closed fusion evidence along with
other PerfOpt artifacts.
