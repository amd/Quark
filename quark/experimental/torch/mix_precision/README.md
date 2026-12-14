# Mixed Precision Quantization - Design Document

## 1. Design Goals

### 1.1 Primary Goals

1. **Automatic Optimization**: Automatically find optimal quantization configurations without manual tuning
2. **Accuracy Preservation**: Maintain model accuracy within user-specified thresholds
3. **Hardware Awareness**: Generate only valid configurations for target hardware
4. **Extensibility**: Support multiple search granularities and evaluation metrics

### 1.2 Design Principles

- **Separation of Concerns**: Each module handles a single responsibility
- **Configuration-Driven**: All behavior controlled through configuration objects
- **Lazy Evaluation**: Only load data and create objects when needed
- **Fail-Safe Search**: Early stopping when accuracy threshold exceeded

---

## 2. Architecture

### 2.1 Module Dependency Graph

```text
                    ┌─────────────────────┐
                    │   MixPrecisionConfig │ ◄── User Configuration
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │ MixPrecisionQuantizer│ ◄── Main Entry Point
                    └──────────┬──────────┘
                               │
          ┌────────────────────┼────────────────────┐
          │                    │                    │
          ▼                    ▼                    ▼
   ┌─────────────┐    ┌──────────────┐    ┌──────────────┐
   │ConfigSearcher│    │   Switcher   │    │  Evaluation  │
   │ (searcher.py)│    │(switcher.py) │    │(external)    │
   └──────┬──────┘    └──────┬───────┘    └──────────────┘
          │                  │
          │                  ▼
          │           ┌─────────────┐
          │           │    Utils    │
          │           │  (utils.py) │
          └──────────►└─────────────┘
```

### 2.2 Component Responsibilities

| Component | File | Responsibility |
|-----------|------|----------------|
| `MixPrecisionQuantizer` | quantizer.py | Orchestrates search workflow |
| `MixPrecisionConfig` | config.py | Holds all configuration parameters |
| `ConfigSearcher` | searcher.py | Generates and ranks configurations |
| `Switcher` | switcher.py | Applies quantization to model |
| `Utils` | utils.py | Layer categorization and pattern matching |
| `Evaluation` | (external) | Model quality evaluation |

---

## 3. Core Design Decisions

### 3.1 Search Granularity

**Decision**: Support three granularity levels with MODULE as initial implementation.

| Granularity | Scope | Config Space | Status |
|-------------|-------|--------------|--------|
| MODULE | All layers share same config per partition | O(modes^partitions) | ✅ Implemented |
| DECODER_LAYER | Per-layer or layer-group config | O(modes^partitions × layers) | 🔲 Planned |
| LINEAR_LAYER | Per-linear-layer config | O(modes^linear_layers) | 🔲 Planned |

**Rationale**: MODULE granularity provides fast search with reasonable accuracy. Finer granularities increase search space exponentially.

### 3.2 Layer Partitioning

**Decision**: Partition layers by module type. The core partitions are
`self_attn` and `dense_mlp`; hybrid and MoE models add `linear_attn`,
`routed_moe`, and `shared_expert` when present.

```text
self_attn:     q_proj, k_proj, v_proj, o_proj (attention projections)
linear_attn:   linear attention projections (Qwen 3.5, etc.)
dense_mlp:     dense gate_proj, up_proj, down_proj feed-forward layers
routed_moe:    routed expert projections / fused expert containers
shared_expert: always-active shared experts in MoE models
```

**Rationale**:

- Attention and MLP have different sensitivity to quantization
- Module-type partitions balance configuration space vs. flexibility
- Pattern-based matching handles different model architectures
- `shared_expert` is a dependent partition: its mode is constrained to
  native or the current `routed_moe` mode, so it does not add an
  independent Cartesian dimension to the search space
- Keeping `dense_mlp` separate from `routed_moe` gives prequantized expert
  weights their own source-precision floor without restricting BF16 dense MLPs

### 3.3 Roofline-Guided Search

**Decision**: Generate valid configurations with the sensitivity-weighted
precision constraints, then evaluate them using a hardware-aware decode
Roofline order.

```python
score = Σ(sensitivity[partition] × precision_score[mode])
```

Both `op_roofline` and `profile_roofline` use the same hardware-specific
starting recipe:

- MI300/MI325: `routed_moe=ptpc_fp8`, or `dense_mlp=ptpc_fp8` for dense models,
  with other partitions native.
- MI350X/MI355X: `routed_moe=mxfp4` when routed experts are present;
  `linear_attn`, `self_attn`, and `dense_mlp` start at `ptpc_fp8`.
  Shared experts, KV cache, and attention operations remain native.
  Dense models start with both attention projections and dense MLP at `ptpc_fp8`.

Only detected, non-excluded partitions participate. If the preferred recipe is
unavailable in the requested precision modes or export-compatible candidates,
search uses the fastest feed-forward-only candidate, or the lowest Roofline
score if none is available, and logs the fallback. The hardware policy is
included in preparation identity so a changed starting recipe cannot reuse
an incompatible saved preparation.

The evaluation engine preserves vLLM's default ``auto`` MoE backend selection.
Explicit ``auto``, standard ``triton``, ``emulation``, ``aiter``, and
``aiter_mxfp4_bf16`` selections are accepted. For prequantized
``AITER_MXFP4_BF16`` sources, Quark retains the packed source weights and
injects target activation QDQ between the two AITER MoE stages. AITER one-stage
execution fails closed when target a2 QDQ is required. ``triton_unfused`` and
prequantized Quark W4A8 MoE sources that require inverse conversion remain out
of scope.

The performance score is bottom-up: exact Linear shapes from the meta-device
model feed GEMM formulas, routed experts feed a gated FusedMoE formula, and
full-attention layers feed SDPA. Each operator contributes the slower of its
compute and HBM times. This per-op result is the ranking throughput;
the aggregate weight/KV memory formula is retained as a diagnostic. The legacy
`perf_roofline` adapter also retains the aggregate fallback for manually built
metadata without operator geometry.

The shared implementation is [`quark.experimental.torch.roofline`](../roofline/README.md).
Module search converts every candidate through `create_qconfig_from_quant_config`,
the same builder used for actual quantization. The shared calculator accepts
standard `QConfig` objects, JSON dictionaries or JSON files with
`global_quant_config` and `layer_quant_config`. It resolves full layer names
before aggregating operator time, including independent precisions for MoE
blocks and their expert projections. Future layer-wise searches can pass their
standard configs directly; no partition-mode dictionary is required.

Roofline ranking is decode-only and uses the already-loaded Transformers meta
model; it does not import vLLM or predict runtime projection fusion. HF
projections are scored as separate logical GEMMs. Config-invariant Conv1D,
normalization/gating are omitted. Full-attention layers include SDPA, while
hybrid models also include an ideal Gated-Delta decode/prefill core with BF16
Q/K/V and FP32 recurrent-state traffic. Excluded modules retain their loaded
native dtype, including excluded routed-expert weights inside FusedMoE.

For op traffic, each module's effective ``QLayerConfig`` supplies independent
weight, input-compute, and output dtypes. HBM input traffic follows Hyperloom's
ideal policy and reads the source activation once at a minimum of bf16. Thus
W4A4O16 records ``W/Aread/Acompute/O = 0.5/2/0.5/2`` BPE while W4A8O16 records
``0.5/2/1/2``. It does not additionally charge the input-quant kernel's
low-precision buffer write/read. Both the shared operator estimate and aggregate
diagnostic use the resolved standard tensor specifications. The legacy adapter
retains its mode-to-weight-BPE map for compatibility with older callers.

The default estimate uses ``ISL=8192`` and ``OSL=1024``. A separate batch-1
prefill report is printed after the decode table with per-op, memory-only, and
aggregate compute-only tok/s. Prefill values are diagnostic and never change
candidate ordering.

Every decode, prefill, and normalized-score table starts with the original
model at **rank 0**. This is a reference row, outside the candidate search
space. For FP8 source checkpoints, the meta-model roofline preserves declared
FP8 weight/activation precision and source exclusions; `native` does not mean
an unconditional BF16 baseline.

The final accuracy table includes `Theo speedup@bs128`, calculated as candidate
decode tok/s divided by original-model decode tok/s with the same GPU, TP,
batch, ISL and OSL. The original row is `1.000x`; unavailable or nonpositive
ceilings display an em dash. The decode sweep also shows the ratio at each
batch, and prefill has its own ratio. These are theoretical projections, not
measured vLLM speedups. The candidate-only min/max normalized `roofline_score`
still controls search traversal; it is not a speedup ratio.

`SearchResult.baseline_roofline` and each `ConfigEvalResult.roofline` retain
the absolute decode ceilings and ratios. `SearchResult.roofline_context`
records their GPU and workload. Quant-Perf persists these fields in search
state and includes the accuracy/speedup table in `session_report.md`.

A valid anchor starts searching higher Roofline scores. An invalid anchor
starts searching lower scores until the first valid candidate or exhaustion
of lower neighbours, then switches to higher scores. The direction switches
at most once: subsequent invalid candidates do not cause another descent.
Already-tested candidates are skipped in both directions. With explicit
``early_stop=True``, accuracy-frontier stopping still applies.

``max_configs`` limits quantization/evaluation attempts, not Roofline
pre-ranking. All generated candidates are scored first so the hardware anchor
and neighbour order are selected from the complete search space. Search ends
at the evaluation budget or exhaustion of higher-score candidates. Even with
no candidate limit, lower-score candidates may remain untested after a valid
fallback has been found.

**Rationale**:

- The precision score constrains sensible mode combinations.
- The Roofline score directly represents the performance objective.
- Finding a valid fallback before exploring higher scores protects the available
  accuracy result without assuming accuracy is monotonic in Roofline score.

### 3.4 Precision Hierarchy Constraint

**Decision**: Enforce that higher-sensitivity partitions have >= precision than lower-sensitivity ones.

```text
If sensitivity(self_attn) > sensitivity(dense_mlp):
    precision(self_attn) >= precision(dense_mlp)
```

**Rationale**: Invalid to quantize sensitive layers more aggressively than less sensitive ones.

### 3.5 Evaluation Strategy

**Decision**: Use external evaluation module (`quark.contrib.llm_eval.evaluation`).

**Rationale**:

- Reuse existing, well-tested evaluation code
- Consistent evaluation across Quark projects
- Easy to extend with new metrics

---

## 4. Data Flow

Export routing is resolved before search and when resuming a completed search.
File-to-file export is enabled explicitly, for unsupported packed MXFP4 source
weights, or when `2 × restored weight bytes` exceeds available memory across
visible GPUs. The estimate reads safetensors headers, expands compressed weights
to the model compute dtype, and budgets for resident weights plus a working copy.
Available memory includes this process's unused PyTorch cache; CPU RAM is not
counted. The memory rule applies only with GPUs and safetensors. For
compressed-tensors sources, the wrapper supports `mxfp4-pack-quantized`, preserving
native experts without dequantization. Automatic routing warns and removes
calibration-dependent candidates; resumed search results retain their
configurations, scores, and order.

### 4.1 Search Workflow

```text
┌──────────────────────────────────────────────────────────────────┐
│                        Search Workflow                           │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. Initialize                                                   │
│     ├─ Validate MixPrecisionConfig                              │
│     ├─ Create ConfigSearcher with hardware constraints           │
│     └─ Prepare evaluation data (tokenize wikitext)               │
│                                                                  │
│  2. Baseline Evaluation                                          │
│     └─ ppl_eval(model) → baseline_metrics                        │
│                                                                  │
│  3. Configuration Generation                                     │
│     ├─ Generate all mode combinations                            │
│     ├─ Filter by hardware support                                │
│     ├─ Filter by constraints (hierarchy, not-all-bf16)           │
│     └─ Sort by score (conservative → aggressive)                 │
│                                                                  │
│  4. Roofline Search Loop                                        │
│     ├─ apply_quant_config(model, config)                         │
│     ├─ ppl_eval(model) → metrics                                 │
│     ├─ Check: metrics within threshold?                          │
│     │   ├─ Yes: update best_config, search higher scores         │
│     │   └─ No: descend only until a valid fallback is found      │
│     ├─ Lower direction exhausted? Switch to higher scores       │
│     ├─ Once moving higher, do not reverse on accuracy failures   │
│     └─ reset_to_bf16(model)                                      │
│                                                                  │
│  5. Return SearchResult                                          │
│     └─ best_config, all_results, baseline_metrics, stats         │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

### 4.2 Quantization Application Flow

```text
┌─────────────────────────────────────────────────────────────────┐
│                   apply_quant_config()                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Input: model, QuantConfig                                      │
│                                                                 │
│  1. Check: needs_calibration(config)?                           │
│     │                                                           │
│     ├─ Static modes (fp8, mxfp4_fp8):                          │
│     │   └─ apply_static_config()                                │
│     │       ├─ create_qconfig_from_quant_config()               │
│     │       ├─ get_calib_dataloader()                           │
│     │       └─ ModelQuantizer.quantize_model()                  │
│     │                                                           │
│     └─ Dynamic modes (ptpc_fp8, mxfp4, mxfp6_e2m3):            │
│         └─ apply_dynamic_config()                               │
│             ├─ categorize_layers()                              │
│             │    → {self_attn, dense_mlp, routed_moe}           │
│             └─ For each layer:                                  │
│                 ├─ get_layer_mode() → mode                      │
│                 └─ QuantLinear.from_float() or init_quantizer() │
│                                                                 │
│  Output: quantized model                                        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 5. Key Data Structures

### 5.1 QuantConfig

Type alias for quantization configuration dictionary.

```python
QuantConfig = dict[str, str]

# Structure:
{
    "self_attn_mode": "fp8" | "ptpc_fp8" | "mxfp4" | ...,
    "dense_mlp_mode": "native" | "fp8" | ...,
    "routed_moe_mode": "native" | "mxfp4" | ...,
    "shared_expert_mode": "native" | <same as routed_moe_mode>,  # MoE only, dependent
    "kv_cache_mode": "bf16" | "fp8",
    "attention_mode": "bf16",
}
```

### 5.2 Configuration Score

Used for ranking configurations in search.

```python
# Precision scores (higher = more conservative)
PRECISION_SCORES = {
    "bf16": 10,
    "ptpc_fp8": 9,
    "fp8": 8,
    "mxfp6_e2m3": 6,
    "mxfp4_fp8": 4,
    "mxfp4": 2,
}

# Default sensitivity (higher = more sensitive to quantization)
DEFAULT_PARTITION_SENSITIVITY = {
    "linear_attn": 3,
    "self_attn": 3,
    "dense_mlp": 1,
    "routed_moe": 1,
    "shared_expert": 1,  # inherits routed_moe sensitivity when present
}
```

### 5.3 Layer Categories

Output of `categorize_layers()` function.

```python
# Structure:
{
    "self_attn": {"layer.0.self_attn.q_proj", "layer.0.self_attn.k_proj", ...},
    "dense_mlp": {"layer.0.mlp.gate_proj", "layer.0.mlp.up_proj", ...},
    "routed_moe": {"layer.1.mlp.experts.0.gate_proj", ...},
    "shared_expert": {"layer.0.mlp.shared_experts.gate_proj", ...},  # MoE only
}
```

---

## 6. Extension Points

### 6.1 Adding New Hardware Target

1. Add enum value to `HardwareTarget`
2. Add supported modes to `HARDWARE_SCHEMES`

```python
# In config.py
class HardwareTarget(Enum):
    MI400 = "mi400"  # New hardware


HARDWARE_SCHEMES[HardwareTarget.MI400] = ["bf16", "fp8", "new_mode"]
```

### 6.2 Adding New Quantization Mode

1. Add mode to type alias and constants
2. Add scheme mapping in `get_layer_config()`
3. Classify as static or dynamic in switcher.py

```python
# In config.py
QuantMode = Literal[..., "new_mode"]
ALL_QUANT_MODES.append("new_mode")
PRECISION_SCORES["new_mode"] = 5


def get_layer_config(mode):
    if mode == "new_mode":
        return NewModeScheme().config
```

### 6.3 Adding New Search Granularity

1. Add enum value to `SearchGranularity`
2. Create new `*SearchConfig` dataclass
3. Implement search logic in `MixPrecisionQuantizer`
4. Update `validate()` to allow new granularity

### 6.4 Adding New Model Architecture

Add pattern mapping to `LAYER_PATTERNS` in utils.py:

```python
LAYER_PATTERNS["new_model"] = {
    "self_attn": ["*custom_attn*", "*q_proj*", ...],
    "dense_mlp": ["*custom_ffn*", ...],
    "routed_moe": ["*experts*", ...],  # optional, MoE models
    "shared_expert": ["*shared_expert*", ...],  # optional, MoE models
}
```

---

## 7. Constraints and Limitations

### 7.1 Current Constraints

| Constraint | Description |
|------------|-------------|
| Not-all-bf16 | At least one partition must be quantized |
| Precision hierarchy | self_attn.precision >= dense_mlp/routed_moe precision according to sensitivity |
| Shared-expert dependency | shared_expert mode must be native or equal to routed_moe mode (not an independent search dimension) |
| Hardware modes | Only modes supported by target hardware |

### 7.2 Current Limitations

| Limitation | Impact | Future Work |
|------------|--------|-------------|
| MODULE granularity only | Cannot optimize per-layer | Implement DECODER_LAYER, LINEAR_LAYER |
| PPL metric only in loop | GSM8K evaluated separately | Integrate GSM8K return values |
| Sequential search | Slow for large config space | Parallel evaluation |
| No sensitivity analysis | Uses fixed sensitivity weights | Gradient/Hessian-based sensitivity |

---

## 8. Future Design Considerations

### 8.1 DECODER_LAYER Granularity

**Design Approach**:

- Group layers by position (early, middle, late) or sensitivity
- Each group can have different quantization config
- Config space: O(modes^partitions × groups)

```python
@dataclass
class DecoderLayerSearchConfig:
    layer_groups: list[list[int]]  # e.g., [[0-10], [11-20], [21-31]]
    sensitivity_method: str = "gradient"  # or "activation"
```

### 8.2 LINEAR_LAYER Granularity

**Design Approach** (Reference: NVIDIA Model-Optimizer):

- Compute sensitivity score per linear layer
- Rank layers by sensitivity
- Assign modes based on ranking

```python
@dataclass
class LinearLayerSearchConfig:
    sensitivity_method: str = "hessian"  # or "weight", "activation"
    top_k_sensitive: int = None  # Keep top-k in high precision
    candidate_modes: list[str] = ["bf16", "fp8", "mxfp4"]
```

### 8.3 Multi-Objective Optimization

**Design Approach**:

- Consider both accuracy and latency
- Pareto-optimal configuration selection

```python
@dataclass
class MultiObjectiveConfig:
    accuracy_weight: float = 0.7
    latency_weight: float = 0.3
    latency_estimator: Callable  # Model latency estimation
```

## Roofline scoring modes

`MixPrecisionConfig.roofline_method` selects `op_roofline` (the existing default)
or `profile_roofline`. The latter keeps measured non-GEMM costs, including MLA,
and scales each mapped GEMM by its target/native analytical time ratio.

In `profile_roofline` mode, candidate ranking uses the measured-calibrated
prediction: each original measured GEMM time is multiplied by the target/native
ideal-time ratio, then the original fixed residual is added. The resulting
`predicted_tok_per_sec` is normalized across candidates to form the search score;
higher is better. This score drives search traversal and selection of the best
accuracy-valid evaluated candidate. Direct substitution of ideal GEMM times is a
reporting comparison only and is not used for ranking. Target-checkpoint measured
times are validation evidence and do not enter the score.

The result's `rank` field remains the original candidate number, not its position
in performance order. Use `roofline.decode_tok_per_sec` or
`roofline.predicted_speedup` to order profile-scored candidates; the complete
three-time evidence is retained in `roofline.profile_prediction`.

Each GEMM detail also records `is_quantized`, resolved from the candidate's
QConfig, including exclusions and native partitions. The prediction separates
`quantized_gemm_time_s` and `non_quantized_gemm_time_s`; both are original measured
times. `fixed_time_s` remains the residual outside mapped GEMMs, and
`unchanged_time_s` adds the non-quantized GEMMs to that residual. The residual may
include quantizable work with ambiguous attribution, so it is not a measurement
of purely non-quantizable operators. For Qwen shared experts,
`mlp.shared_expert_gate` is excluded by default, while the internal gate/up and
down projections follow `shared_expert_mode`. A fused gate/up region is scored
only when its attribution is reliable. Quantization status is independent of
whether the ideal time ratio predicts an improvement.

```python
config = MixPrecisionConfig(
    hardware="mi355",
    roofline_method="profile_roofline",
    kv_cache_quant=False,
    roofline_scenario={
        "gpu_type": "mi355x", "num_gpus": 8, "batch_size": 64,
        "isl": 1024, "osl": 1024, "include_prefill": False,
        "kv_cache_dtype": "auto",
    },
    roofline_profile_dir="/absolute/path/to/baseline-profile",
)
```

Search collects the original checkpoint in an isolated vLLM process before
initializing the fake-quant evaluation engine. A retry can reuse a compatible
accepted profile in `roofline_profile_dir`.
Model/workload/runtime mismatches are errors. The profile must be collected on
the `gpu_type` GPU: the captured architecture (and product name, when the driver
reports one) is checked before collection and on reuse, because measured times
are scaled by that target's roofline ratios. `roofline_runtime_args`
can specify deployment vLLM arguments separately from accuracy-search arguments.
`roofline_runtime_env` restores deployment environment values in the collector
subprocess (`None` removes a variable) without modifying the search process.
Quant-Perf preserves and resolves these settings using its serving environment.

The collector preserves deployment graph/compile settings and supports ordinary
tensor parallelism, fixed KV precision and steady decode. It measures all TP ranks without a
profiler, then captures the slowest rank as a representative to limit tracing
contention. A separate auxiliary forward supplies module/shape provenance;
strict structural matching transfers that provenance to graph replay kernels.
GEMM times come from graph replay; the total window is anchored by unprofiled
CUDA events. The collector and throughput measurement share deployment defaults,
and Quant-Perf supplies its effective memory budget and runtime arguments.
Window agreement does not verify that profiling leaves every kernel's timing
share unchanged. Mismatched structural sequences and unsupported multi-stream
structures are errors. Equal signatures on different modules within one layer
retain their entire affected invocations as fixed cost, without inferring
dependencies from module names. Anonymous compiler-generated fused kernels also remain
fixed: no source parsing or hardcoded source digests determine their type.
The structural report and profile notes record this attribution coverage.
These regions' potential speedup is not included in candidate ranking. Models
with many equal-signature kernels can have low attribution coverage; fixed
cost can still contain quantizable work. A trace with no exclusively attributed
GEMMs is rejected; use `op_roofline` for workloads without sufficient evidence.
Explicit `--enforce-eager` remains available for eager diagnostics.
This prediction is distinct from end-to-end
throughput; unmodeled quantization overhead and routing assumptions are recorded
in each result. Profile scoring does not extrapolate to unprofiled batch sizes.
Changed target compute widths are marked `target_compute_assumed` in each GEMM
prediction because QConfig does not establish target backend dispatch.
When a packed source is measured to use a wider GEMM compute format, that compute floor
is retained for candidates keeping its weight payload unchanged.

Cache identity includes execution-related runtime environment, framework versions
and the contents of AITER GEMM/MoE tuning files. Older collector identities are
rejected on reuse; collect a new profile for the updated protocol.

The example script exposes `--roofline-method`, `--roofline-isl`,
`--roofline-osl` and `--roofline-concurrency`.
Quant-Perf exposes `--roofline-method` and uses its ISL/OSL/concurrency for the
profile workload. Its baseline profile is managed in the session directory.
