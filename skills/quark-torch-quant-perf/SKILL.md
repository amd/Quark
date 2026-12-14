---
name: quark-torch-quant-perf
description: >
  Runs managed Quant-Perf sessions for PyTorch and HuggingFace models, with
  configuration search, baseline-versus-quantized accuracy acceptance,
  throughput measurement, performance optimization, and persistent execution
  records. Covers session creation, continuation, status, diagnosis, and final
  reports, including fixed-recipe checkpoint export within a requested managed
  session. Preserves requested calibration, precision, GPU allocation, and
  framework or kernel source policy. Not for ONNX models.
---

# Quark Torch Quant-Perf

## Purpose

Manage a PyTorch or HuggingFace quantization session through the current
`quark-quant-perf` CLI and its Orchestrator. A session binds the source request,
configuration, attempts, live progress, accepted results, and terminal reports.
Its stages cover configuration search, baseline comparisons, accuracy
acceptance, and performance work within the requested scope. Preserve the
user's accuracy, workload, source, and performance requirements throughout.

For a managed export session that ends at checkpoint export, use a fixed
`--quant-strategy` with `--quantize-only`. This runs PTQ and artifact
validation followed by FINAL, without an inference runtime or accuracy/performance
evaluation. Ordinary requests keep the pipeline below, including the accuracy gate
when performance is `off`.

Use the managed pipeline:

```text
input and runtime validation
→ baseline health
→ quantize or mixed-precision search
→ real quantized accuracy gate
→ [measure or optimize] baseline and quantized throughput
→ [optimize, when the target is missed] conditional TraceLens / vendor tuning /
  kernel optimization (Claude Code by default, or GEAK) → shared candidate verification and retention → optional small-kernel fusion
  authoring/local checks → shared verification with matched kernel-count and measured non-regression validation
→ FINAL reports
```

Performance modes skip inapplicable optional stages; they do not create
separate FINAL stages. The Orchestrator enters FINAL after the selected stages
complete or a terminal failure is recorded. The `report` subcommand may later
regenerate terminal artifacts without rerunning GPU work.

Do not replace a stage with a custom evaluation, benchmark, or proxy metric.

## Inputs

- Model path or HuggingFace model ID.
- Requested session lifecycle, configuration search, baseline comparison, or
  measured accuracy/performance acceptance.
- Accuracy-gap requirement and optional performance intent.
- GPU type, GPU index, TP, ISL, OSL, and concurrency when specified.
- Fixed quantization intent, or a mixed-precision search space.
- Framework and kernel source policy: explicit, auto, or readonly.
- A discoverable Quark checkout containing `quark-torch-ptq` for fixed direct
  PTQ; `QUARK_ROOT` may select one explicitly.
- Existing session directory when resuming.
- Optional TraceLens architecture JSON and backend overrides.
- Fusion instructions packaged with Quant-Perf and loaded by its runtime, with an optional complete directory override (`--fusion-skill-dir`).

Only `--model` is required by the CLI. Preserve CLI defaults for omitted
options rather than inventing values.

Before constructing a command:

1. Run `quark-quant-perf --help` for the installed CLI options and defaults.
2. Read [CLI mapping](references/cli-mapping.md) for intent-to-option mapping.
3. Read [session lifecycle](references/session-lifecycle.md) before resume,
   monitoring, diagnosis, or final reporting.
4. Inspect the session's `state.json` and `progress.json` when resuming or
   reporting.

Treat the installed CLI help as authoritative if a local reference differs.

## Outputs: session_report.md

The managed FINAL stage produces:

```text
<session>/reports/final.json
<session>/reports/final.md
<session>/reports/llm_usage.json
<session>/reports/llm_usage.md
<session>/session_breakdown.json
<session>/session_report.md
```

Treat `session_breakdown.json` as the complete structured fact source and
`session_report.md` as the detailed human-readable result. A terminal failure
may still have complete reports and useful quantized artifacts.
The LLM usage artifacts provide token/cost details from the same saved accounting
snapshot; session/final Markdown reports contain a compact summary and detail links.

## Interaction Flow

1. **Intake**
   - Resolve local paths to absolute paths.
   - Preserve the requested model, accuracy gap, performance mode, target gain,
     workload, GPU, tensor parallelism, search modes, and repository policy.
   - Treat explicitly named quantized precision modes as a closed set, separate
     from any runtime-required `native` fallback. Do not infer compound modes
     from their components. Normalize aliases one-to-one; for example, use
     `mxfp4_fp8` only when the user explicitly requests that mode, W4A8, or
     MXFP4 weights with FP8 activations.
   - If the user does not name precision modes, omit
     `--layer-precision-candidates` and preserve the GPU-specific automatic
     search space.
   - If the user does not request throughput or performance optimization,
     leave performance at the default `off`.
   - Precision choices, GPU allocation, and a model output directory are task
     parameters; they do not add session management, search, evaluation, or
     optimization to the requested deliverables.
   - Inspect existing session state before creating a duplicate run.

2. **Route**
   - Fusion is disabled by default; use `--kernel-fusion` when the user requests it.
     When enabled, it runs after PTQ/search or input-checkpoint selection, accuracy and large-kernel
     retention/reconciliation when the optimization target is missed. Eligible
     mechanisms include shared input quantization and compatible sibling GEMMs;
     unmeasured shape/tiling concerns cannot prove rejection. Managed scope is
     single-node vLLM TP>=1, PP=1, DP=1, with tracked Python dispatch changes
     using existing device primitives. Other scopes keep existing optimization.
   - Use `--no-kernel-fusion` to disable it explicitly. On resume, omit both fusion
     policy flags to preserve the saved setting. To add fusion after PerfOpt already
     finished, use `--retry-perfopt --kernel-fusion` (reruns large-kernel optimization
     too); `--kernel-fusion` alone does not reopen a finished stage. `--fusion-skill-dir` or
     `QUARK_QUANT_PERF_FUSION_SKILL_DIR` overrides the packaged instructions; a
     missing override directory is an input failure.
     `--fusion-context-dir PREVIOUS_FUSION_DIR` imports historical
     proposals/ledgers/failure diagnostics only; new acceptance runs fresh.
   - The parent owns runtime execution and verifies a frozen candidate: complete
     numerical/state/fallback/production-graph correctness, full accuracy within
     `--fusion-max-absolute-accuracy-drop` (default 0.005), exact per-rank count
     reductions, and fresh stable ABBA multiplier >=1.0. A/A stability has its
     own tolerance. Repeat-arm drift must be <=1.5% and adjacent directions must
     agree; inconclusive controls remain pending. Later retained candidates also
     require cumulative ABBA against the initial B0. Global target misses remain
     visible; local wins cannot substitute for target verification.
   - `--fusion-max-candidates` counts mechanisms; repairs keep the same attempt.
     `--fusion-max-repair-rounds` (default 5) bounds repairs, while
     `--fusion-max-delivery-retries` (default 2) bounds SDK continuations within a
     phase. `--fusion-max-turns 0` removes turn/background-wait limits without
     relaxing gates. Valid failed comparisons require changed implementation;
     unchanged failures cannot be resampled or their frozen contracts relaxed.
   - Inspect `<session>/fusion/` for pinned instructions, plans, ledgers, native
     receipts, revisions and verification. Pending attempts retain identity,
     source bindings and consumed budgets. Follow
     [session lifecycle](references/session-lifecycle.md) for ownership, failure
     diagnosis and continuation after saved large-kernel retention.
   - For an already exported vLLM or Atom checkpoint, use `--skip-quantization --model PATH`
     with `--framework vllm` or `--framework atom` and optimize against that checkpoint as
     the 1.0x input baseline. Exported-checkpoint framework repair remains unsupported.
     vLLM fusion follows the managed accuracy, throughput and large-kernel stages.
   - Omit `--quant-strategy` for mixed-precision search.
   - Use `--quant-strategy "<normalized intent>"` for one fixed PTQ recipe.
   - Add `--quantize-only` when a managed session's requested stages end at
     model export and artifact validation.
     Omit search, inference, accuracy, and performance options for this scope;
     retain model, calibration, exclusions, GPU, and session choices.
   - Report unrequested checks as `not_requested`; artifact validity does not
     establish accuracy. Changing a saved PTQ recipe or scope requires a new session.
   - For fixed PTQ, use the automatically discovered Quark checkout when
     available. Set `QUARK_ROOT` only when discovery fails or the user selects
     a specific checkout.
   - When writable framework or kernel repositories are supplied, use
     `--workspace-source explicit` with those repositories.
   - When repositories are not supplied, use `--workspace-source auto` so
     runtime repair and PerfOpt can discover or materialize writable sources.
   - Use `--workspace-source readonly` only when the user explicitly requests
     evaluation or inspection without source modification.
   - Treat fresh or no-history execution as an experience-store policy, not a
     source policy. It never implies `readonly`; keep `auto` unless the user
     separately prohibits source modification.
   - Before launch, if the command contains `--workspace-source readonly`,
     identify the user's explicit no-source-modification request. If there is
     none, remove the option and use the default `auto`.
   - Apply the source policy to every run. It governs runtime activation and
     eligible repair work even when performance mode is `off` or `measure`;
     PerfOpt source modification remains specific to `optimize`.

3. **Plan**
   - Maintain a conversation panel using [progress display](references/progress-display.md)
     for layout, status labels, and metrics. Also use native task tools when
     available; do not depend on CLI task output or open a separate terminal
     just for the display.
   - Derive the complete task list from the requested work and actual session.
     Group or split tasks as needed; include only applicable work, and mark
     conditional work skipped with a reason when it becomes unnecessary.
   - Before launch, show the panel and exact shell-quoted command. An explicit
     request to execute that workflow authorizes launch; planning-only requests
     stop after the command is shown.
   - After resume or context compaction, reconstruct the panel from the saved
     specification, session evidence, and process handle. Continue monitoring
     an active session without launching a competing run.

4. **Execute**
   - Launch through `quark-quant-perf`; do not call internal stage functions as
     a replacement pipeline.
   - Keep long runs in a managed terminal or tool session that can be polled;
     do not detach them with `nohup` or shell `&`.
   - Keep the exact command, session directory, and process handle visible.
   - Do not pause, signal, or terminate an active process without explicit user
     approval unless immediate system safety or data loss is at risk.

5. **Monitor and summarize**
   - Poll the managed process and read `state.json` and `progress.json` about
     every 30 seconds while it is active, including when logs are quiet.
     Refresh the evidence before a status response, wait, or yield.
   - Update the conversation panel when current work, candidates, attempts,
     repair phases, or measured results change. Keep unchanged updates brief;
     show the current panel when the user asks for status or context is restored.
     Refresh the accompanying usage table's Tokens and Estimated cost columns
     and session total on every task-list update, following the progress
     display guide.
   - Use `progress.json` for live detail and `state.json` for accepted results
     and lifecycle facts. Discard stale details or warnings when newer session
     evidence contradicts them. If a file is temporarily unreadable, label the
     last known status and retry on the next poll without disturbing the run.
   - During search, use the saved evaluated/available counts and queue/cursor;
     report timeouts and termination reasons when relevant. Present results
     using the progress display guide.
   - Keep failures visible while FINAL runs. Check the workflow outcome and
     report status separately before declaring completion; include relevant
     results, retained changes, and artifact paths in the final summary.
   - Maintain the display through existing read-only status information and
     agent task tools. Do not modify source code, rewrite session artifacts,
     or send input to the running process merely to display progress.

## Command Rules

Use current canonical option names:

```text
--max-search-candidates
--search-timeout
--layer-precision-candidates
--kv-cache-precision-candidates
--search-gsm8k-num-samples
--geak-direction-budget
```

Do not emit removed historical names:

```text
--max-rounds
--layer-mode
--kv-cache-mode
--geak-budget
```

Convert percentages to ratios:

- 3% maximum accuracy drop → `--accuracy-gap 0.03`
- 35% target speedup → `--target-gain 1.35`
- 2x throughput target → `--target-gain 2.0`

Performance intent:

- No performance request → omit both options; the effective mode is `off`.
- Throughput measurement only → `--performance-mode measure`.
- Optimization target → `--target-gain MULTIPLIER`; this implies
  `--performance-mode optimize`.
- Optimize without a numeric target → `--performance-mode optimize`; omit
  `--target-gain` and let the accepted candidate's roofline prediction resolve it.
  The automatic target is `max(1.0, predicted_speedup / 1.10)`: skip kernel
  optimization when measured gain meets it. Missing or incompatible predictions
  use the legacy `1.2x` target; exported-checkpoint optimization keeps its `1.01x` default.
- Explicit numeric targets take precedence and are never relaxed or capped.
- Mixed-precision search defaults to `profile_roofline`, requiring vLLM and
  PyTorch/Kineto GPU tracing with the ROCm profiling runtime, even in `off` or
  `measure` mode. It uses the session's GPU, TP, concurrency, ISL and OSL.
  `--roofline-method op_roofline` selects the
  analytical method with the same workload. Profile failures remain failures.
  Current predictions cover decode and are used directly against complete
  generation measurements; prefill prediction is deferred. The 10% tolerance
  is a stopping policy, not an error bound for this scope difference.
- Performance remains `off` unless requested. Baseline profiling belongs to
  profile-guided search; fixed PTQ/export and input-checkpoint paths do not
  acquire profiling merely because profile scoring is the search default.

Precision and backend intent:

- No requested layer modes → omit `--layer-precision-candidates` and use the
  GPU-specific defaults.
- Explicit layer modes → pass only the named quantized modes; `native` remains
  an implicit fallback.
- No requested backend → omit the MXFP4/W4A8 backend flags and preserve their
  CLI or environment defaults.
- Explicit backend → pass only the corresponding backend option; backend
  selection does not add a precision mode to the search space.

Use `--tracelens-gpu-arch-json` when the installed TraceLens package lacks the
requested GPU architecture data. Do not copy architecture data into
site-packages.

Use `--retry-accuracy-gate` when the real accuracy gate must be reopened. Use
`--retry-perfopt` only when reusable accuracy and quant-only throughput
evidence still match the current runtime fingerprint.

## Monitoring Rules

- A status request, parameter correction, turn interruption, or new message is
  not permission to stop an active task.
- Do not infer current state from old warnings in logs.
- Use `state.json`, terminal command output, and FINAL reports for conclusions.
- A local Claude Code or GEAK kernel result is not a final performance result.
- A patch is retained only after the managed correctness, accuracy, and
  end-to-end performance gates accept it.
- Preserve unrelated user changes and dirty worktrees.

## Recovery

- New sessions default to Day 0 support disabled. Use `--day0-support` only
  when the user requests new-model compatibility exploration. It controls
  extra implementations, released runtime versions, managed repair and
  compatibility-driven file2file fallback. `--day0-support` includes baseline
  repair; `--fix-base-framework` enables it separately for ordinary runs.
- Ordinary managed repair may restore author-declared missing dependencies in
  an isolated environment without Day 0. Automated model repair must never
  modify Quark source or checkpoint weights. Accepted dependency environments
  and framework/kernel patches must be used by the real workers.
- Day 0 version exploration is bidirectional and not capped by the reference
  stack. vLLM's Quark and Transformers pins are advisory for these isolated
  candidates; actual runtime, accuracy and identity checks determine acceptance.
- Baseline and quantized accuracy repair use the configured formal sample count.
  Short generation alone does not accept an accuracy repair.
- `--no-day0-support` prohibits further automatic support exploration on
  resume while preserving already accepted runtime facts. Omitted policy
  flags reuse the saved policy. `--retry-compatibility` does not authorize
  Day 0 actions or custom model code.
- A normal explicit or preplanned file2file export remains available with
  Day 0 disabled. An independent unscored fallback is a partial artifact,
  never a completed accuracy/performance workflow.

- Reuse the same session when the user asks to continue or resume.
- Diagnose the failing boundary before changing code or configuration.
- Use `--recheck-baseline` only to bypass an exact cached baseline failure.
- Use `--retry-accuracy-gate` after a failed accuracy stage or after a runtime
  change invalidates the saved accuracy fingerprint.
- Use `--retry-perfopt` after `perf_failed` only when upstream evidence remains
  reusable.
- Do not silently change TP, model, ISL, OSL, concurrency, quantization modes,
  KV-cache modes, or benchmark implementation during recovery.
- If source paths or runtime identity change, expect fingerprints to invalidate
  cached measurements and rerun the required managed gates.
- Preserve failure logs and candidate evidence even when the candidate source
  change is reverted.

## Provenance

Maintainer drift-check references into the Quark source tree. These are **not** runtime
dependencies of this skill:

- `quark/experimental/torch/quant_perf/README.md`
- `quark/experimental/torch/quant_perf/cli.py`
- `quark/experimental/torch/quant_perf/orchestration/orchestrator.py`
- `quark/experimental/torch/quant_perf/quantize/search.py`
- `quark/experimental/torch/quant_perf/reporting/service.py`
- `quark/experimental/torch/quant_perf/workspace/sources.py`
