# Managed Quant-Perf handoff

The parent runs PTQ/search, quantized accuracy and throughput, large-kernel
optimization and retention, then this fusion campaign when the target is missed. Authoring produces a
locally checked immutable candidate against the accepted stack. The shared
Quant-Perf verify/retention service owns formal accuracy, trace and ABBA gates
and exact-byte saving. It cannot repair source or fixtures; failures return to
authoring within the existing mechanism/revision budget.
Read the run's `experiment.json` and `managed-contract.md` first. They freeze the
actual runtime, scope, workload, tolerances, count contract and budgets. The
experiment's `native_verifier` binds the actual parent driver by absolute path
and SHA256; use that script for fixture authoring and review. Its import path
and bytes must remain bound during continuation. The
managed integration supports single-node vLLM TP>=1 with PP=1 and DP=1,
tracked Python dispatch changes and existing device primitives. General standalone skill patterns can have a wider
scope; they do not expand a managed run's allowed files or hardware. Applying
the reviewed patch to the owned worktree is the opt-in; use narrow guards and
unchanged fallback without requiring new environment flags. Workers must not
run GPU workloads, background commands, commits, evaluations or benchmarks,
or edit parent contracts and historical evidence.

Authoring contract 3 calls `ClaudeSDKClient.query()` and `receive_messages()`
directly, as does the single-kernel workflow. Each workflow owns its client
lifetime and completion conditions. Planner, Benchmark/Fixture Engineer and production
Engineer each keep their own candidate-local conversation in `agent-state/`.
The parent resumes it after delivery faults, local feedback and process restarts;
reviewers remain independent. `repair-context.json` supplies the current source
identity and preserved failure history: a recalled pre-rollback state is not the
current working tree. Older attempts without conversation IDs start one on their
next delivery; no historical conversation is fabricated.

After plan approval, the Benchmark/Fixture Engineer writes the fixture without
editing production source. Independent review precedes the parent's execution
of every frozen B0 case, including all TP ranks and production graph replays.
These `harness/preparation-N/` receipts establish fixture executability only;
they never satisfy candidate numerical or performance acceptance. The production
Engineer then changes only approved source files, reusing the qualified frozen
harness. Parent local checks and independent reviews feed the same author
conversation in the bounded repair loop. An invalid execution or review may
return the harness to its own engineer for repair and fresh B0 qualification;
a valid failed candidate cannot be made to pass by changing its frozen harness.

Every author delivery checkpoints the latest owned patch, including when the
SDK returns an error after editing. `--fusion-max-delivery-retries` (default 2)
bounds resumed deliveries within a phase, separately from implementation repair
rounds. These continuations run no acceptance gates. Once exhausted they return
to the ordinary repair budget. The same bound applies to incomplete review
deliveries (a missing obligation, citation role or required runtime-log
citation): a fresh independent reviewer receives the parent's completeness
feedback. Substantive rejections are not redelivered. There is no additional fixed three-review loop:
`--fusion-max-repair-rounds` bounds reviewed/native revisions. Production HEAD,
index, source scope, frozen fixtures and contracts remain checked before saving
an interrupted delivery.

## Planning

Read the campaign index and actual command/review receipts before selecting the
best untried mechanism; native failure evidence takes precedence over ledger
paraphrases. Consider shared input quantization and compatible sibling GEMM
merging separately. Check quantization ABI, weight loading, output splits and
strides and supported combined shapes before rejection; a small diff may guide
priority but does not prove a wider GEMM slower. Keep one complete ledger and
never repeat a retained mechanism under a new candidate ID.

Write a schema-3 `fusion-plan.json`, schema-1 `optimization-ledger.json`, and
`handoff.json`. The handoff contains `status: candidate`, a stable `candidate_id`,
`reason`, exact tracked `changed_files`, tracked `source_evidence_files`, a
run-relative Python `verifier`, `verifier_contract_version: 2`, and `cases`.

Put the verifier and its Python helpers at the run root or in a fixture directory
such as `fixtures/`. The parent reserves `evidence/`, `revisions/`, `before/`,
`after/`, `quality/`, `commands/`, `performance/`, `stack-performance/` and
`verifier-artifacts/`, `harness/` and `agent-state/` for generated runners,
qualified harness evidence and conversations. The parent checks the
verifier location before freezing the plan. Repairs restore candidate fixture
files for editing; generated runners remain in immutable revision history and
are generated afresh for the revised source.

An independent source reviewer checks the plan before implementation. Once
reviewed, its cases, tolerance, workload and expected counts stay frozen across
repairs. Candidate count means distinct mechanisms; environment, fixture,
review-delivery and implementation repairs keep the same attempt and history.
Valid numerical/accuracy/performance failures may be repaired with changed
production bytes, using the remaining repair budget. An unchanged valid failed
implementation cannot be resampled. Exhausted invalid executions stay pending.

The parent uses a shared TCPStore rendezvous for TP workers, preserving production
collectives. Bootstrap or worker-launch faults return pending for infrastructure
repair immediately; authors must not change fixtures or disable collectives to
work around parent initialization. Failed B0 qualification retains the attempted
case and every available rank's native/process receipt. A qualified fixture can
be reopened only by explicit review `fixture_findings` containing a defect reason
and citation indices into the bound fixture source. An execution error or input
mismatch alone does not identify a fixture defect; independent diagnosis must
establish it. Production defects and review delivery errors keep the harness frozen.
Parent receipt faults (missing/malformed results, serialization or process identity
mismatches) also return pending for infrastructure repair without author retries.
Worker and launcher receipts record the same complete command, including the Python
interpreter and flags, and each TP completion is checked before B0 qualification.
An external environment repair can resume the bound attempt. Changing protected
verifier source invalidates that binding; preserve the attempt and requalify a new
experiment rather than rewriting its hashes or reusing stale acceptance evidence.

The complete approved plan, handoff and ledger stay immutable, including their
implementation and memory descriptions. Before approval, declare any allowed
internal layout or padding repair variants as explicit alternatives or bounded
ranges, with consistent shapes, strides, logical output slices and memory
costs. Set `memory_tradeoff.extra_persistent_bytes` and `extra_peak_bytes` to
cover the maximum permitted costs; document initial and alternative costs
separately. Logical outputs, quantization ABI, cases, tolerances, workload and
count expectations stay fixed. A promise to declare new layout or memory facts
in a future repair revision is a blocking planning inconsistency. A single
example does not authorize an unspecified range or contradict a zero-memory
declaration. Reviewers must resolve this before freezing; implementation repair
cannot re-freeze the plan after observing results.

Every implementation delivery and internal re-review must compare with all
preserved valid failures of that mechanism. The parent binds each archived
`decision.json`, `candidate.diff` and native failed-gate receipt separately.
The `production_entry` check must cite every failed revision and identify how
the current production change addresses its failure cause. Comparing only with
current B0 or the latest failed revision can miss a return to an older failed
implementation. Changed file bytes alone are insufficient: comments, dead or
unrelated code, and equivalent slices at the frozen shapes do not repair an
unchanged computation or dispatch. Reject such a return before GPU validation.
Citation coverage makes the evidence available; the reviewer still must assess
the source behavior. No automatic semantic-equivalence proof is implied.

The parent validates the plan's count transition before implementation and
generates `expected-counts.json` with only `transitions` and `unchanged_others`;
each transition has only `family`, `before` and `after`. Explanatory `window` and
`verification` annotations may remain in the plan. A declared `delta` must agree
with its before/after counts. Do not add annotations to the generated contract.
For TP>1 the plan and generated contract use `{"ranks": {"0": contract,
"1": contract, ...}}`, covering exactly every rank in the frozen experiment.
Each rank's contract has its own `transitions` and `unchanged_others: true`.
Inspect `before/trace-analysis.json` for rank 0 and
`before/rank-N/trace-analysis.json` for every other rank; counts can differ.
At least one rank must predict a reduction. A rank that does not execute fusion
can declare an observed family with equal before/after counts and keep all
other families unchanged. Do not multiply rank-0 counts by TP or waive missing
ranks. The parent compares every rank independently and requires all to pass.

Formatting repairs are recognized as evidence changes and rebound before native
validation, while the frozen family names, counts and unchanged-family policy
remain immutable. A JSON-only repair never reopens a valid failed implementation.

For every `contract.quantization` boundary, declare `native_observations`: one
entry per original consumer slot, with nonempty `baseline_producer`,
`candidate_producer`, `consumer`, `quantized_tensor` and `scale_tensor` strings.
The producer and consumer bindings identify the actual source operations, not
an independently recomputed reference. Give each slot distinct tensor names;
in the candidate arm those names may return aliases of the same shared data
and scale, while B0 must return each original producer's real outputs passed
to its consumer. Declare both names in `side_outputs`, with native roles
`output` and `scale` respectively. Reviewers must verify that all source
producer/consumer slots are represented and that the runtime dtype is correct.

Declare `side_output_comparisons`
keyed by exactly its `side_outputs` names. Each entry has `comparison` and a
source-based numerical `rationale`. A comparison is either `{"mode": "bitwise"}`
or `{"mode": "tolerance", "rtol": ..., "atol": ...}`. Bind those names to actual
case tensors with role `output`, `scale` or `state_output`. Every side output
must be present in every applicable case, including full forward and every
production graph replay. Successful zero-row cases execute and expose the
native empty outputs. Expected-error cases are exempt but cannot establish
successful fused-path coverage. A fallback that still quantizes must expose
its actual quantized data/scales too. For a fallback that does not execute this
boundary, declare `case_exemptions: {case_id: {reason, source}}` with concrete
source evidence; fused cases cannot be exempted. Final-output agreement or
one projection scale cannot waive any shape/replay observation.

Read the parent-bound `before/stdout.log` and
`before/managed-source-and-workload.json` for the observed runtime backend and
source stack. The `production_entry` review must cite the actual baseline log.
Kernel family names and backend priority lists do not override observed
selection. A source allowlist that misses the actual consumer is a blocking
plan defect; leaving the optimization dormant behind a fallback does not make
that plan valid. Do not postpone this check until the allowlist is frozen.

After source review and before freezing cases, the parent checks these bindings
and their comparison policies. Missing or inconsistent observations require a
plan repair in the same mechanism attempt. Repairs cannot rename an admitted
mechanism. Historical plans remain readable, but missing observations cannot
satisfy this managed preflight.

For `status: no_candidate`, no plan or fixture is required, but provide a reason,
source evidence files and the complete ledger. Untried rejections need
`rejection_basis: source_inapplicable` with concrete source evidence. The parent
checks previous measured outcomes and independently reviews omitted opportunities.
Predicted small gain, unequal widths and speculative tile inefficiency cannot
close a viable mechanism.

## Numerical fixture contract 2

Give each production shape and edge condition a separate case. Required `kind`
values are `projection`, `fallback`, `zero_rows`, `single_row`, `odd_rows`,
`noncontiguous`, `full_forward`, and `production_graph`. More cases may share a
kind. Each case freezes:

- unique `id`, `rows`, and `layout: contiguous | noncontiguous`;
- `expected_path: fused | fallback` and `stateful: true | false`;
- `steps`: unique execution step IDs, at least two for `production_graph`;
  expanded `step/output` snapshot names must also be unique;
- `outputs`: every named tensor to capture, including actual input views;
- `tensor_roles`: a mapping from every output name to `input`, `output`, `scale`,
  `state_input` or `state_output`;
- comparison is bitwise by default; optional `comparison: {rtol, atol}`
  must be justified before implementation;
- optional `output_comparisons`, keyed by declared tensor name, using the
  structured policies above. These override the case-wide tolerance for that
  tensor on every execution step. Use them to compare quantized values/scales
  bitwise while allowing justified floating-point tolerances on primary outputs;
- optional `expected_error_parity: true` plus the exact frozen
  `expected_error: {error_type, error_message}` for a native unsupported case.

Every case exposes input and output. Stateful cases also expose all state before
and after execution. Name tensors by their actual semantics; include all scales,
side outputs and cache/conv/SSM state required by the source. The reviewer must
verify completeness against both production implementations.

The fixture exports `build_case(case, context)`, which constructs modules and
checkpoint weights and returns `operation(step_id)`. The callable executes one
declared step and returns exactly the named tensors. The parent initializes the
VllmConfig and model-parallel runtime, owns source isolation/device masks, and
executes B0 and candidate in separate processes. For TP>1 it starts all ranks
concurrently in a shared process group; every rank inherits the complete GPU
allocation. Context includes `device`, `rank`, `local_rank`,
`tensor_parallel_rank`, `tensor_parallel_size` and `world_size`, as well as
`model`, `arm` and `vllm_config`. Construct actual rank-local modules/weights,
preserve production collectives and return that rank's actual tensors. Compare
the same rank across arms; every rank must pass every case. Fresh-process ABBA
microbenchmarks synchronize each iteration and use its maximum rank latency.
Warmed worker source/device observations and graph traces must cover all ranks.
Missing, duplicate or mismatched rank evidence is an invalid execution. Use context.device and the assigned rank, never physical GPU IDs or new GPU
masks. Do not initialize distributed state, remap GPUs, launch subprocesses,
time or serialize outputs in the fixture. The parent constructs VllmConfig and
enters set_current_vllm_config before dependent initialization, module
construction and weight processing; fixtures preserve that context. Review both
the fixture and bound parent driver. Successful native and microbenchmark
receipts require nonempty hashed output evidence; diagnostic counters are not
cross-arm output tensors.

The parent checks that the fixture exercises production rather than a copy of it.
B0 qualification runs every successful case twice in fresh processes: input or
state snapshots that differ are a fixture defect, and outputs that differ under
the frozen policy reopen planning for the comparison policy before any candidate
result exists. In the candidate run, at least one frozen case must execute the
candidate's changed function-body lines in every changed file; otherwise the run
is a fixture defect. Eager `projection` and `fallback` cases also record launched
kernel families: a fused case must launch more of an added family or fewer of a
removed family from the frozen count contract than B0, and a fallback case must
launch the same declared families. Equal outputs alone cannot show engagement.

Every baseline case must execute the actual producer/consumer call sequence of
the current retained B0, including earlier accepted fusions. Importing B0
operations and obtaining equivalent outputs is insufficient if the fixture
bypasses shared quantization or adds work already removed from production.
Never call candidate-only symbols from the baseline arm. Projection, compiled
graph and timing callables must capture the quantized data
and scales actually consumed; do not recompute them only for observation.
Correct full-forward coverage does not excuse a different baseline in other
cases. These mismatches are implementation-blocking defects.

Check each frozen guard at the decision that constructs or dispatches the
fusion. A later guard for shared quantization cannot disable a projection
merge already selected at construction. Fallback cases must trigger the real
production decision through incompatible inputs or configuration; changing
engagement flags, replacing modules or rebuilding B0 after fusion selection
does not test that guard. Review `guards_fallback` against the plan's complete
guard list, the production selector and the fixture's actual trigger.

Implementation reviews keep the existing eight checks. `production_entry`,
`compile_graph` and `microbenchmark` each require citations from current B0,
candidate source and fixture; `guards_fallback` requires the frozen plan,
candidate selector and fixture trigger. The parent records these bound source
roles in the review request and rejects approvals missing a role. The reviewer
must still verify the cited behavior; satisfying citation coverage alone does
not establish correctness.

For each step the parent snapshots tensors before invoking the next step. Thus
every replay receives its own B0/candidate comparison, including the first one.
Reset inputs and state appropriately on repeated calls. Return a cloned
pre-mutation state plus actual post-mutation state. Return actual
input views so the parent can check rows/strides; an internal finite-value check
does not replace cross-arm output comparison. Graph steps must change input and,
for stateful cases, input state. Assert the compile/graph path actually observed
in the bound baseline runtime logs. Require Inductor only when production uses
it. Models that disable torch.compile must exercise their actual model entry
and production HIP graph capture/replay, without introducing a compiled
surrogate. Put engagement assertions outside compiled regions. Cite the actual production context; the
parent's current VllmConfig context cannot prove config-free execution.

Use a stable seed derived from fixed bytes or explicit integers; Python's
process-randomized `hash()` cannot reproduce inputs in independent arms. If
captured `input` or `state_input` snapshots differ beyond their frozen policy,
the parent records an invalid comparison and preserves both native receipts.
Diagnose fixture generation, snapshot timing and possible production mutation;
input mismatch alone does not identify the cause or establish a candidate
numerical failure. Equal inputs followed by failed output comparisons remain
valid failures and require changed production bytes before revalidation.

Zero rows must execute the native production operations in both arms. Do not
manufacture empty outputs. An expected error passes only when both native calls
fail during execution with the same returncode and exact frozen error. Bootstrap failures never
establish error parity.

## Accuracy, mechanism and performance

The parent records `validation_mode: managed` in `run-state.json`, so the artifact
audit requires mechanism PASS before quality and both gates before performance.

The shared verify service qualifies full A/A accuracy and a baseline trace, then requires each
candidate's numerical PASS, exact predicted kernel reductions in matched graph
windows, then full paired accuracy within the declared absolute accuracy-drop
tolerance (`--fusion-max-absolute-accuracy-drop`, default 0.005) and session
accuracy limit. The count contract applies to GPU kernels bound to the window's
graph replays; eager kernels outside them are reported per family, and a family
newly launched outside the window after the change fails. Later candidates use the current retained stack's trace;
accuracy still compares with the campaign's first A0 to prevent cumulative loss.
A/A repeatability uses its separate `--fusion-aa-max-absolute-difference` threshold.
After local checks, `verification-candidate.json` freezes the patch hash, repository
heads, fixture/plan/count/evidence hashes, revision and quality tolerance.

E2E measurement uses fresh unprofiled processes A1, B1, B2, A2 and the geometric
ratio `sqrt(B1 * B2 / (A1 * A2))`. All samples and source receipts are retained.
In addition to stable individual arms, policy version 4 requires both A repeats
and B repeats to differ by at most 1.5% (the existing measurement stability
limit), and both adjacent B/A ratios to agree on the direction relative to 1.
These checks are conservative validity guards, not confidence intervals or a
minimum positive-gain requirement. Drifting controls or disagreeing directions
are inconclusive, never evidence against the mechanism. Only a comparable ratio
at least 1.0 permits retention. An inconclusive ABBA (unstable arm, drifting
controls or disagreeing directions) is replaced once in-process by a complete
new ABBA; all samples are preserved and only a comparable attempt yields a
verdict. A second inconclusive result returns pending for repair.

The microbenchmark covers the full producer/quantizer/consumer segment, including
all sibling projections, and is
diagnostic. Matched kernel elimination with neutral E2E is eligible; a local win
cannot substitute for the target E2E non-regression gate. Keep global target
misses visible even when fusion passes. No goal-specific debug bypass is part
of the public workflow.

When an earlier fusion is retained, the parent also runs a required cumulative
ABBA against the campaign's starting B0 before saving the next candidate. Both
the incremental and cumulative comparisons must pass the frozen non-regression
policy. A combined-stack regression is a valid failure of the current candidate
revision, eligible for implementation repair in the same attempt. Inconclusive
controls remain pending; previously accepted candidates remain intact. The
cumulative receipts live in that candidate's `stack-performance/` directory and
`stack-performance.json` and are archived with the revision on repair.
