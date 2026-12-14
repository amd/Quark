# Baseline Qualification and Quality Gates

Use for standalone execution and baseline diagnosis. Managed runs inherit the
parent's frozen workload and acceptance policy.

## Freeze the effective workload

Record model/draft/checkpoint revisions, quantization, image digest, framework/
backend/driver versions, actual GPU SKU, topology and imported source. Preserve
exact launch/client commands and effective device masks, backend, compile/graph,
cache, sampling, tokenizer/dataset, context/token limits, request/concurrency and
speculative flags. Separate quality's real speculative acceptance from any
synthetic throughput mode. Task-local debug proxies do not replace the requested
benchmark, including its context, duration and warmup/formal phase definitions.

Declare quality metric/floor/drop tolerance, paired full-suite protocol, baseline
A/A repeatability, independent performance repeats/aggregation, secondary guards
and bounded diagnosis/infrastructure retries before inspecting candidate results.
Use the user's recipe and actual CLI/API; no universal SNR, GSM8K or noise limit.

## Make the baseline runnable

Verify checkpoint completeness, native imports and quantization/loader ABI,
startup, real requests, graph warmup and post-request health. Directory existence
or a container tag does not prove compatibility. Necessary reversible repairs
within existing authorization are baseline work: preserve the unmodified failure,
fix the owned source and qualify both arms with the same tested repair. Do not
count successful bring-up as fusion gain or require qualification before writing
the repair needed to obtain it.

For a rejected Quark scheme:

1. Save traceback, quantization metadata, framework/backend revisions and actual
   imported paths. Locate recognition, loading, dispatch or capability rejection.
2. Establish weight/activation formats, packing, block/group axes, static/dynamic
   scales, zero points, scale/inverse-scale semantics, rounding and TP shard layout.
   An equivalent backend must represent that contract, not merely a similar name.
3. Apply the smallest registration/adapter/loader/runtime fix in a task-local
   source checkout or overlay. Preserve checkpoint bytes and requested scheme;
   disabling Quark, suppressing rejection or switching to BF16 changes the task.
4. Test scheme selection, unsupported cases, native tensor/scale loading and math,
   then real requests, graph execution, health and full quality/A/A qualification.
   Preserve failures and consumed budget; report the missing capability if still
   unsupported rather than replacing the workload.
5. Bind the tested repair into both source arms. If a frozen baseline changes,
   qualify a new identity and retain old evidence; old timings are not reusable.

## Qualify quality and repeatability

Use preselected prompts, fixed seed/sampling, request order, concurrency and cache
policy for an initial probe. Save text/token IDs and available first-token logits/
logprobs. This probe detects problems; it cannot certify full-suite accuracy.

Run independent baseline-versus-baseline repeats at the fidelity needed by the
metric. Record token equality, answer equality and score stability separately:
fixed seed/temperature zero does not guarantee deterministic serving, and token
identity on easy examples does not establish full score stability. Statistical
policies need not require identical text. Fusion implementation waits for the
baseline's declared quality floor and repeatability policy to pass.

The candidate still needs the same complete paired model-quality protocol after
local unit PASS. Preserve stalls, empty outputs, incomplete requests and parsing
failures; classify/exclude them only under the frozen protocol.

## Diagnose a quality failure

Keep the quality gate FAIL and block target performance/promotion. Neither
baseline variability nor unknown attribution waives it. Within the frozen budget:

1. Compare untouched baseline A/A, candidate A/A and A/B using the same harness.
2. Isolate one factor in both arms: request concurrency, cache, speculation,
   graph/eager execution or a source-localized operation. Do not attribute serial
   nondeterminism to dynamic batching without evidence.
3. Preselect cases or retain all disagreements in both directions. Mark any
   outcome-selected subset as biased; it cannot stand in for full-suite accuracy.
4. Distinguish observed failure stage from proven cause. Bootstrap, device-switch
   or profiler faults alone neither reject fusion nor establish successful checks.
5. Revalidate only after a recorded correction or an independently justified
   protocol revision, keeping mechanism identity, history and consumed budget.
   New workload/protocol requires a separately qualified experiment; managed
   repairs cannot alter frozen cases, tolerances or policy.

Never rerun until a lucky pass, relax tolerance or drop hard cases. Report
root_cause: unknown when unresolved, even alongside a definite gate FAIL.

## Owned execution

Within authorized scope use unique run labels, GPU reservations, health checks,
bounded subprocess timeouts and persisted progress. GPU measurements remain
serialized; do not restart a healthy slow job. Manage only owned containers,
processes and files; preserve worktrees/checkpoints and shared caches. Reuse
session authority for routine repairs; new external/system actions need their
own authorization. Keep postflight and owned-service cleanup independent of
parser/report exceptions, save artifacts and explain every not_run stage.
