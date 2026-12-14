# Experiment State and Artifact Contract

Read before creating, resuming or reporting a standalone run. The state audit
checks evidence integrity and gate consistency; it cannot independently verify
model accuracy or speedup. Managed workers follow the parent-owned contract in
[managed-handoff.md](managed-handoff.md).

## Freeze the contract and stages

Keep `experiment.json` as the immutable workload, commands, quality protocol and
budget manifest from [baseline-and-quality.md](baseline-and-quality.md). Save
baseline qualification and dependency revisions; hash exact file bytes. Changed
workloads require a new matched experiment, not rewritten historical evidence.
For standalone manifests set `schema_version: 1`, a unique `experiment_id` and
`model`, plus `runtime`, `environment`, `workload`, `quality_policy` and
`performance_policy` objects. Managed runs use the parent-supplied equivalent.

New `fusion-plan.json` files use schema 3: set run-relative `experiment_contract`
and `validation_state`, a nonempty `candidate.benefit_kind` subset of `launch`,
`traffic`, `redundant_compute`, and `validation.negative_control`. Populate
`contract.quantization` from the pinned producer/consumer ABI; only unquantized
paths use an empty list. Historical schema-2 plans remain readable.

Create `run-state.json` against [run-state.schema.json](contracts/run-state.schema.json):

| Stage | Required executed evidence |
|---|---|
| `baseline` | Bring-up, effective imports/config, full quality floor and declared A/A qualification |
| `unit` | Exact unfused reference, shapes/fallbacks, side effects and production process model |
| `quality` | Full paired model quality, real acceptance and frozen protocol |
| `mechanism` | Paired complete graph/step windows, engagement and complete count diff |
| `performance` | Unprofiled paired benchmark, workload/phase audit, repeats and metric verdict |

Follow this gate order. A baseline profile may precede implementation, but paired
mechanism proof follows quality. Failed quality leaves downstream gates `not_run`.
Set `validation_mode: standalone` (the default for older states). The managed
parent records `validation_mode: managed` and checks baseline, unit, mechanism,
quality, then performance. A managed mechanism failure leaves quality and
performance `not_run`; a later quality failure preserves the passing mechanism
evidence. Both rejected states may pass integrity without passing acceptance.
Proposal-only work retains trace/plan/ledger without executing missing stages.
Microbenchmarks are local evidence. `performance.scope` is `target` only for the
requested workload and full protocol; otherwise use `diagnostic`.

Each stage records `status`, `reason`, `artifacts`; statuses are `not_run`,
`running`, `pass`, `fail`, `inconclusive`. Artifact references are run-relative
paths with exact-byte SHA256. Copy external evidence into the run root rather
than linking mutable files. Unexecuted stages have empty artifact lists.
Preserve failed attempts separately; this state describes one candidate/protocol.

Executed quality records `acceptance_mode: real | not_applicable`. Count-based
paired accuracy also records `paired_accuracy` with `baseline_correct`,
`candidate_correct`, `total`, `minimum_pct`, `max_drop_pp`; the auditor recomputes
percentages and rejects contradictory statuses. Other metrics need the declared
task-specific validator and complete result; do not encode perplexity/SNR as accuracy.

Use Python with `jsonschema`:

```bash
python3 "$SKILL_DIR/scripts/audit_run_state.py" "$RUN_ROOT/run-state.json"
python3 "$SKILL_DIR/scripts/audit_run_state.py" "$RUN_ROOT/run-state.json" \
  --require-stage quality
python3 "$SKILL_DIR/scripts/audit_run_state.py" "$RUN_ROOT/run-state.json" \
  --final --output-json "$RUN_ROOT/artifact-audit.json"
```

An honest quality FAIL with downstream `not_run` can pass integrity, but cannot
pass `--require-stage quality`. `validated` requires all gates passing and target
performance; `local_only` records a local result without a target serving win,
`not_proven` unresolved evidence, and `rejected` a rejected candidate.
`--final` rejects any stage still `running`.

## Provenance and continuation

Snapshot the exact entry, routed references, schemas and helpers under
`evidence/skill/`. In `skill-provenance.json` record origin, commit, dirty diff
when applicable and per-file SHA256. Invoke copied helpers by absolute path;
index command, cwd, helper hash, attempt ID, timestamps, exit status and outputs.
A snapshot identifies retained instructions; invocations and outcomes prove use.

Before resume or context compaction recovery:

1. Read latest scope/overrides, pinned skill, contract, plan, ledger, state,
   failure history and live owned-process/queue status.
2. Recover completed gates, failures, consumed/remaining budgets and next action;
   audit bindings before scheduling. Resume healthy jobs without duplication.
3. Save a checkpoint with these paths/hashes. Use one atomic state writer;
   report rendering reads state and never replaces terminal results with old
   `running`/`not_run` values. Queue completion requires stages and postflight.
4. Keep the pinned skill. A prospective version change records old/new hashes
   and a checkpoint; it cannot claim new rules were followed historically.

Each round owns its source identity, contract, state and terminal verdict. Reuse
qualified baseline evidence only with matching identity/workload. Independent
candidates share that baseline; managed incremental candidates use the retained
stack. Combined sources need declared ablations and their own validation, not
summed gains. Recompute completed/adopted counts from terminal states and list
round IDs. Preserve budgets across resumptions; CPU preparation may overlap an
owned run, while GPU measurements remain serialized.

## Exact kernel-count contracts

Predeclare counts using exact `analyze_trace.py` family names. Layout reuse may
remove a copy without introducing a new family:

```json
{"transitions": [{"family": "layout_copy", "before": 390, "after": 0}], "unchanged_others": true}
```

```bash
python3 "$SKILL_DIR/scripts/compare_trace_summaries.py" \
  "$RUN_ROOT/before/trace-analysis.json" "$RUN_ROOT/after/trace-analysis.json" \
  --count-contract "$RUN_ROOT/expected-counts.json" \
  --output-json "$RUN_ROOT/trace-comparison.json" \
  --output-md "$RUN_ROOT/trace-comparison.md"
```

Match graph/phase/rank/workload windows first: count checks do not prove
comparability. Contracts use complete, exact family names and before/after
counts. Missing expectations produce `expectations_passed: null`, not PASS.
Review `all_kernel_deltas` for complete counts/time; `kernel_deltas` is only the
thresholded display. `--threshold-pct 0` displays all families. Thresholds must
never remove count evidence. Summed GPU event time is not overlapping-stream wall time.

## Target measurement and postflight

Use fresh balanced/interleaved processes, measured warmup and the frozen recipe.
Keep device/NUMA placement fixed; record clocks and lock them when authorized.
Include repeated controls for contention and classify deltas within run noise as neutral.
Retain all controls and ablations from [candidate-selection.md](candidate-selection.md).
Derive limits from the benchmark contract; a smoke duration cannot become a
canonical run or a universal gain threshold. Before performance PASS verify:

- duration, warmup/formal/drain phases, dataset/tokenizer revision, request
  encoding, context, concurrency, speculation and generated workload;
- independent process IDs, order, no profiler or overlapping GPU measurement;
- stable request-ID phase membership, visible incomplete/error records and no
  double deduction where warmup and parser-error counts overlap;
- units, exact numerator/denominator, duration coverage and required server/power
  data; completion span may differ from request-issuance duration;
- the primary metric and secondary regression guards at every intended point;
  interactivity targets cannot be replaced by output throughput;
- all repeats, center and spread; request variance does not estimate independent
  process noise. Keep recipe-specific parser checks and tests task-local.

Record workload completion, raw validity, config/phase checks, post-run health
and owned cleanup separately. Positive TPS or request counts do not establish
trial PASS. Run postflight/cleanup independently in `finally`-style paths so
parser errors cannot skip them; retain all errors. Later health checks cannot
supply missing historical evidence.

Use the benchmark's native result parser. Retain raw UTF-8 JSONL bytes and
parse physical LF records: generated strings may contain U+0085, U+2028 or
U+2029. Malformed/blank records, duplicate keys and non-finite metrics remain
visible failures; framing alone cannot establish phase validity or run health.

After a timing infrastructure failure, preserve bytes/hashes, commands, versions,
queue state and errors before repair. Classify independently of favorable TPS.
Test the correction on those same bytes plus an unaffected control with unchanged
thresholds; label it passive re-audit, never promotion of missing postflight.
A budgeted replacement must predeclare ID, replaced slot, retained controls,
remaining order and config equality. Preserve original queues and the complete
replacement chain; do not cherry-pick faster samples or let old report helpers
select failed queues. Source/workload/quality changes require a new experiment.

## Final report

In `validation_report.md` connect the source/workload, sequence and predicted/
observed counts, design/alternatives, exact patch and guards to unit/state/graph,
quality, profiles and unprofiled E2E evidence. Include repeats/noise, memory and
compile behavior, supported/fallback scope, unresolved failures and attribution
limits. Finalize every ledger entry with artifact paths, measurements and a
proven cause or `unknown`; report the applicable verdict above without hiding
quality failures or global target misses.
