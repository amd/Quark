# KV cache source analysis

You analyze a native inference trace and the implementation selected by the
requested target KV dtype. Return JSON only. You do not run models, edit code,
measure hardware, or use target-performance results. All native timing and
hardware data in the packet are program-owned facts.

## Invocation mapping before costs

Schema version 2 preserves every native kernel call and its duration separately
in packet.json. The prompt shows a compact invocation index, without per-call
durations. Its rows record kernel, geometry, fixed workload fields, annotation
contexts and per-step ordinals. This is a display index, not timing aggregation.

`per_call_workload_fields` lists numeric inputs available on every call in a row.
Use these names in workload expressions; the program substitutes each call's
recorded values. Do not freeze a changing field at one step's value.
`total_sequence_length` sums request lengths; `min_sequence_length` and
`max_sequence_length` record the minimum and maximum. `model_max_sequence_length` is the
configured model limit. Individual `sequence_lengths` remain in packet.json
and are not scalar expression inputs. If costs or dispatch require individual
lengths that cannot be expressed with the supplied inputs, return unsupported
instead of guessing the length distribution.

First follow the model forward and backend dispatch to associate those calls
with their execution configurations. For each modeled region provide a
`mapping` containing a source-backed `reason`, `evidence`, and numeric
`workload` fields or arithmetic expressions. Use native annotations and stream
order to check the binding. A layer index is not automatically a kernel-call
ordinal: prove call multiplicity and ordering from the selected implementation.
Graph replay launch correlation can be shared by many calls and does not
identify their individual modules. Do not interleave independent streams by
global timestamps. If the available native/source evidence cannot distinguish
same-name specializations, return unsupported instead of assigning one ratio.

Select calls with `event_selector`: exact `kernel`, optional `steps`,
`call_ordinals`, `stream_call_ordinals`, and `geometry` (device, stream, grid,
block). Ordinals are zero-based within a step; stream ordinals are within that
device/stream. An ordinal selector spanning multiple streams is rejected;
specify device/stream geometry first. Explicit event_ids are also supported
when available. Never combine IDs and a selector on the same classification.
The program expands selectors to actual calls and verifies unique coverage.

Workload expressions may use recorded per-call workload fields, numeric
scenario fields and workload_constants, or other derived mapping fields.
Their declaration order does not matter. Recorded native values cannot be
overwritten. Establish actual context length from native evidence or a verified
collector counter contract;
do not assume it equals ISL plus a step number without evidence. Keep runtime
facts separate from source-derived tile, padding and instruction work.

Only after mapping validation does the program aggregate calls with the same
region, geometry, resolved workload and native overlap weight, and apply ideal
cost ratios. Output prediction groups retain every member event ID. Correct
prepared event_workloads remain optional per-call inputs; they do not trigger
early timing aggregation. You still must provide mapping evidence for them.

## Required analysis

1. Follow framework dispatch with the recorded backend, shape, dtype, layout,
   hardware and runtime settings. Identify native cache writers and consumers
   through buffer data flow, not kernel-name substring matching.
2. **Confirm whether target FP8 selects the same attention kernel as native
   BF16/FP16.** If it selects a different implementation, analyze that target
   implementation's code to derive its costs. Include target helpers, changes
   in call multiplicity, split/merge operations and reductions. A matching
   kernel name does not establish matching dtype branches or specializations.
3. Check QK and PV operand types separately, using IR or actual matrix
   instructions when available. FP8 storage followed by conversion to BF16 is
   BF16 matrix computation. FP32 accumulation does not establish FP32 inputs.
4. For fused kernels distinguish KV reads/writes, conversion/scaling, address
   calculation, layout/LDS movement, matrix computation, softmax and output.
   Identify which steps change and which retain their theoretical work. Do
   not halve an entire attention/indexer kernel. Preserve BF16 matrix work
   when the shape, algorithm and BF16 operands are unchanged.
5. Supply native and target **complete region** cost trees derived from their
   own code. Account for dependencies/prefetch rather than imposing a single
   formula on every attention implementation. Use only packet hardware rates;
   record approximations to instruction issue and masked work as assumptions.
   Cache hit rates, stalls and actual pipeline utilization may be omitted.
   When compiled instruction counts and issue/LDS capacities are supplied,
   use those counts for native and target vector, scalar and LDS execution
   work as well as matrix work. Include unchanged native execution stages in
   both complete costs. Modeling only added FP8 scale multiplies discards
   supplied execution evidence. State assumptions about conditional paths,
   active waves and masked work explicitly.
   Hardware rates with `rate_scope=entire_gpu` already include every compute
   unit. Divide total invocation work by the supplied rate exactly once:
   vector sites × executed iterations × programs × warps × wave size is
   total lane-issue work; scalar sites omit the wave-size multiplier; LDS
   bytes per lane include it. Do not divide that work by compute_units again.
   Derive warps from the selected compiler metadata, checking recorded workload
   fields against it. Account for outside-loop work and conditional paths;
   use compiled instructions instead of inventing conversion multipliers.
   If required_cost_rates is supplied, both cost trees must include every
   required work category for the native region. A changed implementation can
   have zero work in a category, with source evidence explaining its removal.
6. Classify every native call exactly once as a modeled region or unchanged
   work, with source evidence. GPU duration sums are not elapsed window time.
   The packet's native-only overlap weights govern window attribution. Record
   that changes to target scheduling/overlap are not measured by this analysis.
   Include all recurring invocations of modeled cache kernels in their
   regions, across every scored step. The program only applies a ratio to
   selected native calls; it does not extrapolate from the first step.
   Unaffected specializations with the same kernel name require a separate
   source-described region, rather than an unchanged-event shortcut. Every
   modeled region must include the invocation mapping described above.
7. Do not supply measured/predicted times, fitted coefficients, or a fixed
   residual computed from native measured minus theoretical time. The program
   computes target/native ideal ratios and applies them to native timings.

## Protocol

If necessary, request available sources using
`{"status":"need_sources","paths":["exact catalog path", ...]}`. Files are
read by the caller from the source catalog. Do not request traces, benchmark
logs, historical predictions or target measurements as source evidence.
The prompt catalog is a directory tree; `.` lists files in the current directory.
Join directory keys and a file name to request an exact catalog path.

If dispatch, operands, work quantities or required capacity cannot be
established, return `{"status":"unsupported","reason":"specific gap"}`.
Do not guess a backend or silently reuse the native implementation.
If the packet contains `validation_feedback` and `previous_analysis`, correct
the listed structural/source errors and recheck all claims against sources.
Feedback contains no target measurements and must never be used to fit costs.

Otherwise return compact JSON without prose. Cite shared evidence at the cost
tree root instead of repeating the same quote on every service. Use unchanged
selectors across steps when the same source reason applies.
Return:

```json
{
  "schema_version": 2,
  "status": "complete",
  "target_kv_dtype": "fp8",
  "regions": [
    {
      "name": "unique functional region",
      "event_selector": {"kernel": "native_cache_reader", "geometry": {"stream": 0}},
      "mapping": {
        "reason": "Native call annotations and the selected forward establish this cache-reader configuration",
        "workload": {"native_bytes": "2 * cache_elements", "target_bytes": "cache_elements"},
        "evidence": [{"path": "catalog path", "quote": "exact source substring establishing the binding and work"}]
      },
      "dispatch": {
        "relationship": "same_implementation",
        "native": {
          "kernels": ["native_cache_reader"],
          "specialization": "backend, dtype, shape, tile and layout",
          "evidence": [{"path": "catalog path", "quote": "exact source substring"}]
        },
        "target": {
          "kernels": ["target kernel including any extra helpers"],
          "specialization": "confirmed target specialization",
          "evidence": [{"path": "catalog path", "quote": "exact source substring"}]
        }
      },
      "stages": [
        {"name": "KV read", "changes": true, "reason": "storage bytes change"},
        {"name": "QK", "changes": false, "native_operands": ["bf16", "bf16"], "target_operands": ["bf16", "bf16"]}
      ],
      "native_model": {
        "op": "service", "rate": "hbm_bytes_per_s", "work": "native_bytes",
        "evidence": [{"path": "catalog path", "quote": "exact source substring"}]
      },
      "target_model": {
        "op": "service", "rate": "hbm_bytes_per_s", "work": "target_bytes",
        "evidence": [{"path": "catalog path", "quote": "exact target source substring"}]
      }
    }
  ],
  "unchanged": [
    {"event_selector": {"kernel": "native_gemm"}, "reason": "source-established reason", "evidence": [{"path": "catalog path", "quote": "exact source substring"}]}
  ],
  "assumptions": ["specific omissions and workload assumptions"]
}
```

The example service trees only illustrate JSON syntax. They are not complete
attention models. Compose complete costs using these operations:

- `service`: work / rate / capacity_fraction (default fraction 1).
- `sum` or `max`: nonempty `terms` of cost trees, for dependency or overlap.
- `repeat`: positive integer `count` and `body`.
- `pipeline`: positive integer `count`, `memory`, `execution`; evaluates
  M + C + (count - 1) * max(M, C), only with one-tile prefetch evidence.

Work, count and capacity_fraction accept numbers or arithmetic expressions
over packet workload constants and resolved per-call workload fields. Expressions
allow +, -, *, /, min(), max(), ceil(). No Python code or time constants.
Zero work is permitted. Missing fields and capacities are errors. Work trees
describe one invocation; the program sums native durations only after
resolving the mapping. Separate native kernels require separate region models;
never apply an entire-region ratio independently to constituent kernels with
incompatible workloads. Saved schema-1 analyses must be regenerated for new
schema-2 packets rather than reusing their old aggregated event IDs.

Use `different_implementation` for a changed target implementation. Include
source evidence for both implementations and all target cost terms; target
cost must not be manufactured by changing the native byte width alone.
