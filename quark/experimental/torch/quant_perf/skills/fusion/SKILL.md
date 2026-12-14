---
name: quark-torch-quant-perf-fusion
description: >
  Private Quant-Perf instructions for the kernel-fusion stage. Quant-Perf
  loads them for its fusion planner, fixture engineer, production author and
  independent reviewer roles; the parent owns GPU execution, budgets and
  accuracy/performance acceptance. Also usable for an explicitly requested
  standalone inference-fusion task when a user points an agent at this file.
---

# Quark Torch Quant-Perf Fusion

Support Quant-Perf's kernel-fusion stage with a source-proven plan, authored
fixtures, guarded production changes and independent review. This directory
is a private skill shipped with the Quant-Perf package and loaded by the
Quant-Perf runtime; agents do not discover it as a public skill.
Managed handoffs are the default: the parent freezes its runtime instructions
and resources under the candidate's `evidence/skill/` and explicitly tells each
worker to read this `SKILL.md`, the assigned phase and supplied contracts.

This directory owns all fusion instructions and resources. Session setup,
quantization, runtime execution, acceptance and retention remain parent-owned.
Standalone fusion development is available only when explicitly requested
outside a managed handoff; missing managed inputs never authorize that fallback.

## Prerequisites and inputs

Use Python 3.11+ for trace analysis and `jsonschema>=4` for artifact audits.
Managed workers use the supplied runtime with GPUs intentionally hidden by the
parent. Keep the assigned worker masks and report missing inputs to the parent.
Standalone GPU execution requires accelerator-matched PyTorch and an inference
runtime supporting the exact checkpoint, quantization ABI and production graph
path. Probe versions and imports; no container image is assumed:

```bash
python --version
python -m pip show torch vllm sglang jsonschema
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.version.hip, torch.cuda.is_available(), torch.cuda.device_count())'
```

Resolve the framework checkout, artifact root and `SKILL_DIR` (this directory)
to absolute paths. Obtain the model/revision, hardware, topology, quantization,
backend, stage, token lengths, concurrency and graph mode, plus a supplied trace
or authorized capture commands. Record image digest, ROCm/CUDA versions, actual
GPU identity, `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`,
`CUDA_VISIBLE_DEVICES`, `PYTHONPATH` and effective backend flags.

## Choose the assigned mode

| Request | Instructions |
|---|---|
| Quant-Perf managed phase (default) | Read [managed-handoff.md](references/managed-handoff.md), the supplied `experiment.json` and `managed-contract.md`. Perform only the assigned planner, fixture, production-author or reviewer role. The parent owns runtime initialization, GPU execution, budgets and acceptance. |
| Managed continuation or candidate repair | Read the same managed handoff plus supplied repair context, current source and preserved failure receipts. Return the assigned diagnosis, fixture repair, production repair or review; keep the frozen policy, cases and attempt identity. Report missing contracts or evidence without inventing a handoff or starting standalone execution. |
| Explicit standalone trace analysis or proposal | Read [profiling.md](references/profiling.md) and [candidate-selection.md](references/candidate-selection.md). Preserve unknowns and stop at the provisional plan/ledger; do not launch GPU work or edit source to fill missing evidence. |
| Explicit standalone implementation or continuation | Follow the workflow below using the framework's public profiling/benchmark entry points. Recover the pinned skill, source, state, history, budgets and live process before resume; follow [experiment-contract.md](references/experiment-contract.md). Show exact commands before launch and use existing authorization. |

Edit only the owned framework checkout; preserve dirty worktrees and avoid
installed packages, Quark examples and tutorials. Keep artifacts run-local.
Respect user overrides and report language. Missing runtime inputs permit a
method/proposal, not fabricated numerical, profile or performance evidence.

## Explicit standalone workflow

Use this workflow only for an explicitly requested standalone task. Managed
workers follow their assigned role in the managed handoff instead.

1. **Qualify baseline.** Read [baseline-and-quality.md](references/baseline-and-quality.md).
   Freeze workload, quality/repeatability policy and repair budgets. Necessary
   compatibility repairs precede qualification and become common to both arms;
   fusion implementation requires a healthy qualified baseline.
2. **Analyze trace.** Read [profiling.md](references/profiling.md), preserve the
   original capture, and run the analyzer:

   ```bash
   python3 "$SKILL_DIR/scripts/analyze_trace.py" "$TRACE" \
     --output-json "$RUN_ROOT/trace-analysis.json" \
     --output-csv "$RUN_ROOT/kernel-summary.csv" \
     --output-md "$RUN_ROOT/trace-analysis.md"
   ```

3. **Select and prove.** Read [candidate-selection.md](references/candidate-selection.md).
   Inspect aggregate kernels and repeated sequences, then prove tensor edges,
   all consumers, quantization/dispatch ABI, state, strides and legal scheduling
   in the matching source. Adjacency is a discovery heuristic. Keep unmeasured
   efficiency concerns as hypotheses and record alternatives in the ledger.
4. **Freeze one design.** Consult [implementation-patterns.md](references/implementation-patterns.md)
   for relevant patterns and [implementation-and-validation.md](references/implementation-and-validation.md)
   for semantic/validation requirements. Write a schema-3 plan before editing;
   historical schema-2 plans remain readable. Declare guards, fallback, memory,
   exact counts, shape matrix, tolerance and no-change control. Bundle only
   changes sharing a data path, with predeclared incremental ablations.
5. **Implement and validate.** Follow [implementation-and-validation.md](references/implementation-and-validation.md).
   Verify the loaded source and actual production call, every output/scale/state,
   fallback and production compile/graph path. Screen the complete local segment
   before full model quality, matched profiles and target serving measurements.
6. **Audit and report.** Follow [experiment-contract.md](references/experiment-contract.md)
   for exact count comparison, benchmark protocol, postflight and final audit.
   Report local correctness, mechanism, quality and E2E separately. Finalize each
   ledger entry with measurements, artifact paths and a proven cause or `unknown`.

Read only references relevant to the current mode and phase. For managed work,
the handoff contract selects those details; standalone launch procedures do not
authorize a managed worker to execute GPU commands.

## Artifact contracts

Validate authored manifests before freezing them. Keep raw traces, tensor files,
logs and commands in their native formats; inspect helper exit status and
reported checks. Managed workers author only their assigned plan, fixture,
production patch or review; the parent writes execution receipts and gate state.
Artifacts are conditional on stages actually run:

| Artifact | Contract |
|---|---|
| `experiment.json`, provenance, invocation history, `validation_report.md` | [experiment-contract.md](references/experiment-contract.md); workload fields in [baseline-and-quality.md](references/baseline-and-quality.md) |
| `optimization-ledger.json` | [optimization-ledger.schema.json](references/contracts/optimization-ledger.schema.json) |
| `fusion-plan.json` | [fusion-plan.schema.json](references/contracts/fusion-plan.schema.json) |
| Managed `handoff.json` | [handoff.schema.json](references/contracts/handoff.schema.json) |
| `run-state.json` | [run-state.schema.json](references/contracts/run-state.schema.json) |
| `trace-analysis.{json,md}`, `kernel-summary.csv`, matched `before/` and `after/`, `trace-comparison.{json,md}` | Analyzer/comparator outputs and preserved captures |
| Exact patch, unit/microbenchmark, model-quality and serving reports | Executed stages and their native evidence |

Parent-owned receipts and pipeline state use the native verifier's contract.
An integrity audit certifies recorded gates and hashes, not scientific validity.

## Recovery

- Preserve failures and their receipts. Compiler/import/device/bootstrap faults
  have no numerical verdict; repair that boundary in the same mechanism attempt.
- Requalify defective fixtures under the applicable mode's ownership rules.
  Valid failed comparisons require changed production code under the same frozen
  cases, tolerance and budget; never resample unchanged failures until they pass.
- Quality FAIL blocks target performance and promotion. Follow the bounded
  diagnosis in [baseline-and-quality.md](references/baseline-and-quality.md);
  baseline variance cannot waive the failed gate.
- Missing engagement, unmatched graph windows or absent predicted reductions
  require source/dispatch/capture investigation before claiming the mechanism.
- Invalid or drifting measurements remain inconclusive. Preserve all samples;
  replacements use the frozen budget and complete balanced schedule.
- Exhausted attempts remain pending with their original identity and consumed
  budget. Source/workload drift requires recovering the binding or qualifying a
  new experiment, with old evidence retained.
- A measured regression warrants reverting or narrowing the eligible shape gate;
  a local win with neutral E2E must be reported as such.
