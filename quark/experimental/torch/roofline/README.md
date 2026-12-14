# Reusable roofline calculator

Profile scoring can optionally replace source-identified cache regions using
native measured time multiplied by target/native ideal cost. The shared
`kv_cache.py` evaluator accepts work and dependency trees without framework or
kernel-name rules. A source-analysis provider must confirm both native and
target dispatch, including different kernels and dtype specializations. QK/PV
operand precision is separate from cache storage precision.

Unknown implementations, incomplete event coverage, absent capacities and
incompatible cache configurations raise errors. Native overlapping calls are
reported with zero timeline attribution; target scheduling is an explicit
unchanged assumption. Source quotes and artifact identities validate
provenance and structure; they do not prove every semantic claim made by an LLM.
Code excerpts match exactly; JSON statistics ignore formatting whitespace
outside quoted strings while preserving field names and values.

Native calls remain separate until source-backed invocation/workload mapping
has been validated. Call selectors cannot resolve same-name kernels across
independent streams by global order. Equal mapped configurations may then be
aggregated; predictions retain all member event IDs and resolved workloads.

Calculate original and quantized model ceilings from a model path, a standard
Quark quantization config, and an explicit workload. The calculator loads and
preprocesses the model on **meta**, without reading checkpoint weight tensors.
It is independent of search granularity, candidate ranking, vLLM and Quant-Perf.

```python
from quark.experimental.torch.roofline import (
    RooflineCalculator,
    RooflineScenario,
    calculate_roofline,
)

scenario = RooflineScenario(
    gpu_type="mi355x",
    num_gpus=1,
    batch_size=128,
    isl=8192,
    osl=1024,
    prefill_batch_size=1,
)
result = calculate_roofline(
    "/models/Qwen3.5-35B-A3B",
    "quant_config.json",
    scenario=scenario,
)
print(result.baseline.peak_tok_per_sec)
print(result.quantized.peak_tok_per_sec)
print(result.theoretical_speedup)
report = result.to_dict()  # JSON-serializable, including per-operator details

# Search callers load structure once, then reuse it for any layer assignments.
calculator = RooflineCalculator.from_model_path("/models/Qwen3.5-35B-A3B")
for qconfig in candidate_qconfigs:
    result = calculator.calculate(qconfig, scenario=scenario)

# Batch sweeps can also reuse the resolved per-layer precision assignment.
resolved = calculator.resolve_config("quant_config.json")
for batch in (4, 8, 16, 32, 64, 128, 256):
    score = calculator.score(resolved, RooflineScenario(batch_size=batch))
```

`quant_config` accepts a `QConfig`, a dictionary returned by `QConfig.to_dict()`,
a path to that JSON, or `None` for the original model. A Hugging Face JSON
containing a standard Quark `quantization_config` is also accepted. Module-mode
dictionaries such as `{"self_attn_mode": "fp8"}` are not standard configs.

For example, construct a standard config with global PTPC-FP8 and one native
decoder layer using only Quark's quantization API:

```python
import json
from quark.torch.quantization.config.config import (
    QConfig,
    QLayerConfig,
)
from quark.torch.quantization.config.template import PTPCFP8Scheme

qconfig = QConfig(
    global_quant_config=PTPCFP8Scheme().config,
    layer_quant_config={"model.language_model.layers.0.*": QLayerConfig()},
    exclude=["lm_head", "model.visual.*", "*mlp.gate", "*shared_expert_gate*"],
)
with open("quant_config.json", "w") as output:
    json.dump(qconfig.to_dict(), output, indent=2)
```

This preset uses dynamic per-token activation quantization and static
per-channel weight quantization, matching mix precision's `ptpc_fp8` mode.

Layer names refer to the model after Quark's normal structural preprocessing,
as they do in actual quantization. The resolver follows `setup_config_per_layer`:
exclude first, exact layer name, first matching glob, first matching layer type,
then global config. A layer override replaces the whole `QLayerConfig`; an empty
layer config keeps native tensors. Exclusion patterns are matched verbatim with
`fnmatch` and do not implicitly expand to descendants. KV-cache configs are
applied afterward with Quark's override semantics, without mutating the input.

For prequantized sources, native means the checkpoint's existing precision.
The supported source formats are HF FP8 and standard Quark configs, including
MXFP4. Weight, input and output specs are resolved independently, with source
layer overrides and exclusions retained. Exported source configs can also use
vLLM's `re:` patterns. Empty or excluded target configs preserve source precision;
a wider requested weight format does not undo source quantization. Materialized
BF16 weights do not inherit stale low-precision source declarations.

Geometry grouping retains every complete layer name. The calculator resolves
those names individually and sums `max(compute_time, memory_time)` for each
operator. Each MoE block keeps all projection precisions: a native projection
does not acquire a faster quantized compute rate from neighboring projections.
Packed experts use their actual container target; unsupported per-expert
subtargets on a packed container raise an error, as they do in quantization.

Each modeled full-attention core keeps its decoder layer index, head geometry
and K/V projection names. Hybrid models resolve KV precision only against the
corresponding full layers; omitted sliding layers cannot change those cores.
Gemma full attention uses its global head geometry. When K and V share one
projection, both logical cache tensors use that projection's output spec and
are counted separately. Operator details retain full attention module names.

`RooflineResult` contains the original and requested ceilings for the **same**
scenario. Decode uses average KV length `isl + osl // 2`; prefill has an explicit
batch size and separate ratio. `theoretical_speedup` is requested decode tok/s
divided by original decode tok/s. The calculator never normalizes against other
candidates. Module search owns min/max score normalization, rank 0 display and
accuracy table formatting.

| Module | Responsibility |
| --- | --- |
| `model.py` | Meta structure, full layer names, native storage, MoE and attention geometry |
| `quant_config.py` | Standard JSON loading, Quark precedence, tensor payload widths |
| `hardware.py` | Bandwidth and achievable compute profiles |
| `operators.py` | Shared pure GEMM, MoE, SDPA and linear-attention formulas |
| `estimator.py` | Workload, resolved configurations, per-op time, baselines and ratios |
| `mix_precision/perf_roofline.py` | Compatibility for historical module-mode callers |

The model is an ideal ceiling: it covers logical Linear GEMMs, gated routed
MoE, full-attention SDPA, supported DeepSeek compressed MLA and the supported
Gated-Delta linear-attention core. Apart from the MLA A-projection fusion below,
it does not model runtime projection fusion, TP communication, launch latency, calibration overhead, or extra
quantization-buffer/scale traffic. Conv, embedding lookup, normalization and
unrecognized attention implementations are not separately timed. Supported
FP8/Quark source declarations and exclusions are retained; arbitrary packed
checkpoint formats are not inferred from their weights on meta. In particular,
Quark MXFP4 has a logical payload of 0.5 bytes per weight even when packed into
U8 containers. Its E8M0 scales add 1/32 byte per weight for group size 32; this
scale traffic is outside the ideal payload estimate.
Multi-stage tensor specs and unknown hardware profiles are rejected. Hardware
profile values are theoretical inputs, not measurements of the current machine.

Attention projection coverage and functional attention-core coverage are
independent. Every discovered `nn.Linear` projection retains its full module
name and is resolved against standard QConfig before runtime placement, including MLA projections,
DSA indexer projections and projections in sliding-attention layers. A layer
type that the native attention-core formula does not recognize does not remove
its projection GEMMs. For example, `deepseek_sparse_attention` and
`sliding_attention` currently receive projection timing but no separate native
core timing. Quantizing their projections does not quantize sparse selection,
softmax or KV cache. Ratios for these architectures apply to the modeled
operators and should not be read as complete end-to-end speedups.

## DeepSeek compressed MLA

Dense `deepseek_v2` and `deepseek_v3` full-attention layers use compressed MLA
when their actual Q/KV/O projection shapes match the config. This includes
DeepSeek-R1-0528 and the V2 direct `q_proj` variant. Sparse/indexer variants,
DeepSeek V4 and other MLA architectures are not selected by this rule.
Older manually constructed metadata without MLA fields retains its existing
expanded-attention behavior; reload model metadata to obtain the new layout.

For decode, let `B` be batch size, `S = isl + osl // 2`, `L = kv_lora_rank`,
`R = qk_rope_head_dim`, and `h = num_attention_heads / num_gpus`. On each TP rank:

- The core performs `2 * B * h * S * (2 * L + R)` FLOPs: QK uses `L + R`,
  and PV uses `L`.
- Historical cache traffic is `B * S * (L * latent_bpe + R * rope_bpe)`.
  The compressed cache is replicated across TP ranks; it is not divided by TP.
  This ideal ceiling assumes one read shared by QK/PV and all local heads.
- Query reads and latent output writes add `B * h * (2 * L + R) * native_bpe`.
  Writing the new compressed cache entry is a separate `mla_cache_write` row.
- `kv_b_proj` is replaced by two local-head BMMs: query-to-latent (`P -> L`)
  and latent-to-value (`L -> V`), where `P = qk_nope_head_dim` and `V = v_head_dim`.
  The `mla_bmm` rows use native activation/weight precision (normally BF16),
  modeling the runtime fallback with dequantized weights. An FP8/MXFP4 weight
  config alone does not select an optional quantized BMM kernel.
- `q_a_proj` and `kv_a_proj_with_mqa` are replicated, fused only when their
  resolved configs, dtypes and partition labels agree. `q_b_proj` (or `q_proj`)
  is column-sharded; `o_proj` is row-sharded. Activation traffic follows these
  local shapes, rather than dividing every projection operand by TP.

Fresh causal prefill keeps expanded QK (`P + R`) and V (`V`), including
`kv_b_proj`, and writes the compressed cache. Prefill and decode are explicit
phases, including when `isl=1`. The absorbed form preserves the original
attention softmax scale; the larger latent dot-product dimension does not
redefine that scale. Softmax and normalization are not separately timed.

By default, the latent and RoPE cache use the output spec resolved for the
`kv_a_proj_with_mqa` of that layer as an analytical cache assignment. Quantizing
only `kv_b_proj`, or only weights, does not quantize the compressed cache.
The legacy `kv_cache_mode=fp8` adapter also assigns that cache source.

Runtime cache settings are independent of projection QDQ. To analyze a vLLM
cache override without changing projection outputs or A-projection fusion, use:

```python
calculator = RooflineCalculator.from_model_path("/models/DeepSeek-R1-MXFP4")
auto_cache = calculator.calculate(None, scenario=RooflineScenario(num_gpus=8, kv_cache_dtype="auto"))
fp8_cache = calculator.calculate(None, scenario=RooflineScenario(num_gpus=8, kv_cache_dtype="fp8"))
```

`kv_cache_dtype=None` follows resolved QConfig output specs; `"auto"` uses the
native activation dtype for all modeled caches; `"fp8"` uses one byte per cached
element. It affects storage traffic, while the core compute remains native.
It does not establish a valid scale calibration or measure runtime accuracy.
Special formats such as `fp8_ds_mla` are not modeled by this uniform-byte option.

The mixed-precision search/export path currently supports FP8 KV calibration
through ordinary K/V projections only. MLA writes the compressed cache after
`kv_a_layernorm` and RoPE; calibrating the raw A-projection output is insufficient.
Search therefore omits MLA FP8 KV candidates with a warning, and direct creation
of such a candidate QConfig raises `NotImplementedError`. Analytical runtime
FP8-cache estimates remain available through the scenario option above.

`OpBreakdown.flops` and `bytes_moved` are group-wide totals, including replicated
MLA work. Divide them by `num_gpus` to inspect work per rank; operator time uses
the corresponding group-wide bandwidth and compute. `tp_layout` records the
placement. `kv_bytes_per_token` is the logical cache size before replication;
the aggregate memory diagnostic includes MLA cache replication and runtime
weight placement. `effective_weight_bytes` includes the replicated A weights
and native BMM weights for decode.

This estimates ordinary TP without decode context parallelism (DCP). It omits
extra reads from kernel tiling/split-K and communication, and retains the
existing ideal MoE model. Its speedups are analytical ceilings, not measured
end-to-end performance. The native BMM assumption matches vLLM 0.25 with
`VLLM_ROCM_USE_AITER=0`. Enabling AITER can select optional FP8/FP4 BMM paths;
those paths require a different runtime model and are not inferred solely from
the checkpoint quantization config.
