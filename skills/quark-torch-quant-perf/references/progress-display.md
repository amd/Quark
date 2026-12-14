# Progress Display

Use this format for new runs, progress updates, and resumed sessions in the
conversation and any agent-rendered terminal task lists. The skill's Plan and
Monitor and summarize sections define task selection and update timing.

## Layout

1. Lead with the model and current action or blocker, stating when execution
   has not started. Summarize framework, GPU type/index, TP, precision modes,
   and KV cache; keep full paths in the launch command and final links.
2. Show all applicable tasks in an English `Task | Status` table. Put sample
   counts, search budget, accuracy threshold, input/output lengths, concurrency,
   and target gain in the relevant rows. Directly below it, show a compact
   `Usage | Tokens | Estimated cost` table and refresh it on every task-list
   update. Only the usage table needs token and cost columns.
3. Enrich the active task with observed progress and its latest result. Put
   longer configuration, score, export, or blocker details below the table.
4. Put the exact shell-quoted launch command in a separate `bash` block after
   the initial panel. Repeat it only when changed or needed for resume.

Use plain-text status labels, with status last and no icons or emoji. In a
terminal, use `Task description — Status`, one task per line, followed by
`Usage stage | Tokens: value | Cost: value` lines. Avoid decorative borders
or padded columns. Between table updates, use one short progress line, such
as `Loading baseline model; elapsed 2 min.`

## Status Labels

| Status | Meaning |
|---|---|
| Completed | Evidence confirms this task is complete. |
| In progress | Work is currently executing. |
| Not started | A required task has not begun. |
| Waiting: reason | The current task depends on an unavailable resource or input. |
| Conditional | The task runs only if its condition is met. |
| Skipped: reason | The workflow has determined that the task is unnecessary. |
| Failed: reason | A required task failed; state the observed cause briefly. |

Show the current task while work is active and no active task after the
process stops. Use `Waiting` for resource dependencies, even if an internal
plan keeps that task active. Derive completion, failure, and skipped work
from evidence; never assume earlier tasks succeeded.

## Tokens and Cost

- Use the existing read-only
  `quark.experimental.torch.quant_perf.llm.usage.summarize_usage(session_dir)`
  to refresh usage from the ledger and frozen pricing. Read it once per panel
  so every row uses the same accounting snapshot. Saved usage reports are a
  fallback; label their values as the last saved snapshot if a fresh read fails.
- Show cumulative usage from `by_stage`, with one row per stage that has saved
  invocation or usage evidence. Include a `Session total` row from `total` on
  every update. This keeps tasks without tracked LLM calls out of the usage
  table and avoids duplicating costs across subtasks.
- For tokens and cost, show `complete_total` when available. Otherwise show
  the `known_subtotal` with `partial` when captured usage or priced usage exists.
  Use `Unavailable` for missing usage or rates. Do not turn missing data into
  zero or a full total.
- Label costs with the currency and as frozen-rate estimates. Keep any
  provider-reported cost separate from estimates. Use the same accounting
  scope as the report: tracked Quant-Perf LLM calls; parent interactive Agent
  usage and GPU inference costs are excluded unless separately measured.

## Results

- For `--quantize-only`, show `Accuracy: not_requested. Performance: not_requested.`
- Before requested measurements exist, use one line: `Accuracy: Pending. Throughput:
  Pending.` Omit throughput when performance mode is `off`.
- Label measured values and roofline estimates separately. Report screening as count/budget,
  configuration, score, and outcome, separately from full exported-model accuracy.
- During execution, surface concrete steps such as loading, calibration,
  candidate evaluation, export, full accuracy evaluation, and profiling when
  session evidence shows they are active. Include elapsed time or sample
  progress when available. Add repair or retry subtasks only when observed.
- Report full accuracy with baseline and exported-model scores, relative loss,
  the allowed loss, and pass/fail.
- Report throughput with baseline and quantized tokens/s, measured gain,
  the target, and met/missed. Separate quantization-only and final retained
  results when optimization changes the measurement.
  Read the effective target from `runtime_context.performance_target.gain`.
  Add the roofline estimate and its method/scope to this same task row; keep
  the existing Task/Status and Usage layout. Use `Unavailable` for missing
  estimates and `not_requested` for unrequested measurements. An automatic
  skip can say `Skipped: predicted remaining gain <= 10%`; distinguish meeting
  that condition from reaching the full roofline prediction in the report.
- Distinguish local kernel speedup from retained end-to-end gain. Keep complete
  logs in the session; surface milestones, blockers, and actionable errors.
- In the final response, prioritize the outcome, selected configuration,
  accuracy and throughput results, and model/report links. Include failed
  targets and skipped stages explicitly when they explain the outcome.

## Example Display

This example illustrates a waiting optimization run, not default parameters
or a fixed checklist. Use the actual specification and evidence; measurement
and accuracy-only runs have fewer applicable tasks.

**Model:** Gemma-4-31B-it

Runtime: vLLM, MI350X GPU 0, TP 1.

Precision modes: MXFP4, MXFP4-FP8, PTPC-FP8, FP8. KV cache: native.

Current step: Waiting for GPU 0 availability; execution has not started.

Accuracy: Pending. Throughput: Pending.

Token and cost evidence is unavailable before launch. Cost values will be
shown as frozen-rate estimates in USD.

| Task | Status |
|---|---|
| Validate model, runtime, and GPU availability | Waiting: GPU unavailable |
| Evaluate original model on all 1,319 GSM8K samples | Not started |
| Search up to 30 configurations, 200 GSM8K samples each, and export | Not started |
| Evaluate exported model on all 1,319 samples; relative accuracy loss ≤3% | Not started |
| Benchmark throughput at input/output length 1024/1024, concurrency 64 | Not started |
| Check throughput gain ≥1.6× | Not started |
| Analyze bottlenecks with TraceLens if the target is missed | Conditional |
| Optimize kernels with Claude Code/vendor tuning | Conditional |
| Validate accuracy and throughput; retain qualifying optimizations | Conditional |
| Generate final reports and model artifact links | Not started |

| Usage | Tokens | Estimated cost (USD) |
|---|---:|---:|
| Session total | Unavailable | Unavailable |
