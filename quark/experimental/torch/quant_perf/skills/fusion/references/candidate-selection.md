# Selecting a Kernel-Fusion Candidate

Use after trace analysis. For concrete designs, read the relevant
[implementation patterns](implementation-patterns.md).

## Search and source proof

Inspect aggregate hot kernels and repeated same-stream sequences. Favor work
repeated per layer/token/expert, single-consumer intermediates, shared activation
quantization, redundant packing/copies and producers whose layouts are immediately
converted again. A large producer followed by a tiny quantizer can be an epilogue
candidate even when the producer is not launch-bound.

The analyzer lists repeated adjacent sequences containing at least one short
kernel, ordered by potential node reduction and aggregate component time.
Temporal adjacency does not prove a tensor dependency, and the highest-ranked
sequence may cross an incompatible collective, atomic or sort boundary.
First examine graph/model rewrites, load-time transformations and legal overlap;
tune an individual kernel only when still material or needed by a selected fusion.

Map kernels to CPU ops/custom ops, model forward and backend dispatch using
correlation IDs, stacks, source/FX graphs or narrow NVTX/record_function ranges.
Recover the exact source revision that produced the trace before proving an edge.
For each shortlisted sequence record:

| Question | Evidence |
|---|---|
| Which production code launches it? | Source/correlation anchor, actual loader and call site |
| Producer and consumers? | Tensor/storage edge, all aliases and side consumers |
| Applicable workload? | Stage, eligible layers/shapes, counts, topology and backend |
| Exact semantics? | Dtype, accumulation/rounding, scale/packing ABI, state and operation order |
| Legal execution? | Streams, synchronization/collectives, pointer lifetime and capture support |
| Engaged path? | Actual selected dispatch, distinctive kernel/op, pass counter or one-time log |

Search existing fused markers and verify the active branch. A symbol elsewhere,
a successful import or an enabled flag is insufficient. If correlation is
missing, recapture with narrow annotations rather than guessing from a generic
kernel name. Check actual storage: contiguous() may be a no-op, and a transpose
plus flatten may be a view at M=1 but a copy at larger M.

## Cost and rejection

Estimate removed launches, intermediate bytes and redundant computation, then
account for extra outputs, duplicated work, tiling, occupancy, spills and layout
conversions. Record measured versus assumed quantities. Shape-derived bytes
estimate traffic; caches, views and overlapping streams can defeat a naive sum.

For eager execution use the appropriate host launch cost. With graph replay,
default host-launch benefit to zero; justify any graph-node dispatch saving with
measurement. Rank by eligible calls and expected saved microseconds over the
actual workload, with baseline noise and critical-path uncertainty. Aggregate GPU
time share is not an Amdahl bound when streams overlap. Do not exclude MoE
metadata/layout work merely because its coarse category appears compute-heavy.

A source-inapplicable rejection requires revision-qualified proof that semantics
cannot be preserved: incompatible quant schemes/consumers, ordering/RNG or atomic
state, unsupported collectives, illegal scheduling, or an unrepresentable backend
contract. Multiple consumers require checking whether legal side outputs suffice.
Projected occupancy, different GEMM widths, extra outputs, downstream conversion,
implementation size and small expected E2E gain remain hypotheses until measured.
No universal percentage floor or graph discount from another model is a gate.

## Candidate ledger and bounded designs

Create schema-1 optimization-ledger.json using
[optimization-ledger.schema.json](contracts/optimization-ledger.schema.json).
For every serious candidate record trace/count evidence, model/kernel track,
source dependencies, benefit and memory estimates, blockers, selected pattern,
status/reason, experiment/artifact paths and measured kernel/E2E results.

Bind candidates to model/checkpoint, hardware/software, stage/shape range,
topology, quantization, backend/compile/graph flags, quality mode and tolerance.
A specialized decode fusion needs explicit range guards and fallback; it is not
a global default. Derived layouts include persistent and fallback peak memory.

Default to one fusion. Bundle changes only along one data path or representation
and freeze the incremental order, such as baseline, A, A+B, A+B+C. For each arm
retain exact patch/features, expected/observed counts, correctness/quality,
complete-segment timing, E2E dispersion and memory/compile behavior. This exposes
contributions, synergy, regressions and a small change useful only in a bundle.
Do not combine unrelated mechanisms or report only the final bundle.

Consult prior attempts before selection. An unimplemented rejection needs
rejection_basis: source_inapplicable, concrete source_evidence and a semantic or
backend blocker. Measured rejection links actual gate receipts; unfinished viable
work stays shortlisted/pending. A no-candidate handoff needs the complete ledger,
source evidence and independent review of omitted opportunities; an empty ledger
or speculative efficiency concern cannot close the search.

At completion use validated, rejected or inconclusive, with exact patch/tests,
measurements, supported/fallback scope, evidence paths and a proven cause or
unknown. Keep a quality FAIL visible even when attribution is inconclusive.
Record what changed before retrying a rejected path. Retain knowledge run-locally;
shared publication requires separate authorization. Campaign identity, recovery
and measurement rules are in [experiment-contract.md](experiment-contract.md).
