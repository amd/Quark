# Implementing and Validating a Fusion

Use for plan design, production edits and local validation. Managed fixture API
and ownership are defined in [managed-handoff.md](managed-handoff.md); standalone
benchmark/state mechanics are in [experiment-contract.md](experiment-contract.md).

## Freeze semantics before editing

In a schema-3 fusion-plan.json record production workload/quality, every input's
logical shape, physical stride, dtype, device, alignment and quantization; every
output/scale/cache/residual/index/workspace mutation; operation order, accumulation,
epsilon/clamp/saturation/rounding; all consumers, aliases and pointer lifetimes;
backend/topology, stage, LoRA, compile/graph branches; guards and fallback; memory,
shape matrix, no-change control and incremental ablations. Historical schema-2
plans remain readable. Missing controls need an explicit explanation.

Prefer existing fused ops/passes and producer/consumer boundaries before new
kernels. Keep model/checkpoint names in model/loader code, generic math in ops,
and capability/backend selection outside the kernel body.

## Quantization and dispatch ABI

Populate contract.quantization from the pinned producer, quantizer and consumer:

| Field | Required fact |
|---|---|
| value_dtype / range_bound | Logical/storage/packing format, native bound/floor, saturation and zeros |
| rounding | Accumulation and every cast, contraction, clamp and rounding point |
| scale_semantics | Axis/group size, dtype, physical layout and scale versus inverse |
| consumer / dispatch_key | Actual Tensor/tuple/packed ABI and tuned platform/shape/bias/layout signature |
| side_outputs | Every live BF16 activation, residual, cache, index/recorder output |
| source | Revision-qualified producer, quantizer and consumer anchors |

Same dtype and shape do not prove equal bytes or ABI. A PTPC path can quantize an
already BF16-rounded norm with bound 224 while another helper uses unrounded FP32
and bound 448; inspect the actual versions, as neither value is a universal default.
Preserve live BF16 side consumers and compare packed values plus every scale.

Likewise BF16(BF16(silu(gate))*up) may differ from BF16(silu(gate)*up). Preserve
native exponential/division math, contraction and intermediate casts. Logical
scales [M,G] with stride (1,M) differ from row-major storage. A helper with matching
algebra is not automatically a lossless replacement. Finite-domain enumeration
must state which operands/multipliers were covered; it does not exhaust all pairs
or replace production-shape, graph and model-quality tests.

Check downstream tuned dispatch after adding bias or changing shapes/layout.
Prove the loaded tree and actual call site; import/flag/fused-branch logging alone
cannot show that the consumer still uses the intended backend.

## Guard the production fast path

- Gate platform, quant/dtype, shape/alignment, topology, consumer/backend, side
  outputs, LoRA/adapters and compile/capture support. Validate original metadata
  before derived-buffer cache lookup: short/offset/strided aliases may share a
  pointer/version with a valid input. Test those aliases and replay lifetimes.
- Keep the original path as observable fallback. Catch expected capability
  failures narrowly; blanket exception fallback can hide an ABI bug and a dormant
  optimization. Keep experimental deployment opt-in until target gates pass.
- Resolve imports/JIT/autotuning/persistent workspaces before capture. Avoid lazy
  mutable initialization, device-dependent host reads or synchronization inside
  capture. Supported graph-pool temporaries still need correct ownership and
  stable replay pointers; respect capture sizes, padding and live-token masks.
- Prepack constants at load time, use reconstructible non-persistent buffers where
  appropriate and update them in place for offload/graph pointer identity. Record
  retained fallback and persistent/peak memory. Pass real sliced/padded strides;
  mask zero/odd tails and initialize padded weights/scales deterministically.
- Audit register use, spills, shared memory and occupancy. Custom ops need correct
  schemas, fake/meta, mutation/alias, functionalization and backend registration.
  Compiler passes register specific patterns first and test match/non-match.

## Local correctness and timing

Compare the exact native unfused sequence, using independent algebra only as an
additional reference. Cover production/small/large/zero/odd rows, groups, padding,
noncontiguous/dynamic shapes, supported schemes and every real fallback guard.
Compare every output/scale/mutation; justify tolerance before execution and use
bitwise checks for lossless quantized boundaries.

Match serving's process/device ownership and all TP ranks. A failing single-
process GPU switch calls for a baseline-only probe and the actual per-rank model,
not immediate blame on fusion. Reproduce the baseline's real compile/HIP graph
path, pointer/alias invariants and changed-input/state replay; finite checks alone
cannot replace cross-arm comparisons.

If arbitrary packed synthetic weights/scales make native B0/B1 consumers fail,
preserve that fixture and native-only results. Diagnose suitability independently
of candidate success. Justified actual checkpoint shards or valid distributions
must retain hashes, all TP slices and tolerance; keep adversarial cases separate.
A fixture replacement or native nondeterminism does not prove a model-quality fix.
Managed qualified-fixture repairs require their own source-backed review.

After unit PASS, measure the complete producer/representation/quant/consumer
segment over the frozen shape matrix, including sibling GEMMs. Warm to observed
steady state, interleave arms, synchronize appropriately and retain repetitions,
spread and a no-change path control. A single-row view may already eliminate the
copy: do not count noise on that fallback as gain, and narrow losing/no-op shapes
before serving. Cold/compiled behavior is measured only when relevant.

Then run custom-op/compiler checks, real-model smoke and the complete declared
paired model-quality gate. On quality failure use
[baseline-and-quality.md](baseline-and-quality.md); local bitwise PASS cannot
waive full quality. After quality PASS collect matched graph profiles and fresh
unprofiled target benchmarks using [profiling.md](profiling.md) and
[experiment-contract.md](experiment-contract.md). Fewer launches or a faster
producer alone does not establish an E2E improvement.
