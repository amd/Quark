# Kernel-Fusion Implementation Patterns

These upstream designs are search references. Inspect the pinned runtime source;
PR examples do not freeze its current ABI or promise a performance result.

## Existing designs

| Pattern | Example and requirements |
|---|---|
| Collective + residual/norm/quant | [SGLang #29723](https://github.com/sgl-project/sglang/pull/29723): reuse a primitive owning the collective protocol, topology and size restrictions; preserve residual/BF16 side outputs and consumer values/scales. Distinguish one-kernel fusion from partial fallback. |
| Shared-input projections | [SGLang #33068](https://github.com/sgl-project/sglang/pull/33068): merge Qwen3.5 qkvz/ba with compatible quant methods and TP shards; update packed-module loaders, pad/zero rows, return views and pass their real strides. Guard LoRA/adapters and mixed-precision shards. |
| Activation + quant | [SGLang #28932](https://github.com/sgl-project/sglang/pull/28932): emit the consumer's FP8/scale tuple directly; preserve native intermediate rounding. |
| Hadamard + block quant | [SGLang #30715](https://github.com/sgl-project/sglang/pull/30715): retain row data in registers and emit required decode rescale side outputs. |
| Attention + quant | [vLLM #45151](https://github.com/vllm-project/vllm/pull/45151): handle prefill and decode segment-reduction paths separately; quantize after the final combined value and preserve stage-specific tiling. |
| GEMM + SwiGLU + quant | [SGLang #37096](https://github.com/sgl-project/sglang/pull/37096): audit derived load-time weights, non-persistent buffers, pointer-stable reloads and retained fallback memory. |
| Platform enablement | [SGLang #37113](https://github.com/sgl-project/sglang/pull/37113): reuse dormant device-agnostic kernels; audit HIP empty-batch/tuple guards and register tests on the new backend. |
| Consumer layout | [SGLang #34624](https://github.com/sgl-project/sglang/pull/34624): emit consumer scale layout directly; inspect VGPR/occupancy changes, conversions and downstream dispatch. |
| Redundant work | [SGLang #37124](https://github.com/sgl-project/sglang/pull/37124): reuse already-concatenated data, move constant conversions to load time and enable supported metadata kernels. |
| Model rewrite/compiler pass | [vLLM #53273](https://github.com/vllm-project/vllm/pull/53273) replaces add + RMSNorm; [#50317](https://github.com/vllm-project/vllm/pull/50317) fuses MLA Q/KV norms including asymmetric quant outputs. Prove exact per-layer count changes and pass engagement. |

Consult the current [vLLM fusion catalog](https://github.com/vllm-project/vllm/blob/main/docs/design/fusions.md)
before adding a duplicate model-local path. Prefer an existing supported fused
op/pass, then producer epilogue or consumer prologue, compatible sibling merge,
and finally a new kernel when existing primitives cannot express the contract.
A Python wrapper around separate launches does not fuse their device work.

## Pattern-card evidence

For each card retain the trace signal/repetitions and target stage/shapes, benefit
kind, revision-qualified source anchors and active fused markers, tensor edges and
all consumers, exact unfused reference, quantization/dispatch ABI, state/alias/
pointer requirements, guards/fallback/no-op control, expected counts, complete
segment to measure, memory and known failures. Label its outcome as discovery,
local-only or target validated. Cards guide search; current source and native
measurements decide eligibility.

### Reuse an already-packed tensor

Signal: callers split a packed activation into views and concatenate the same
bytes for a consumer. Check every forward stage; decode reuse alone does not
prove target verification uses it. Pass the original buffer only when the slices
cover the same storage order and consumers preserve mutations/cache side effects.
Compare packed bytes and downstream graph results against the native split/cat
path. Expect copy removal with unchanged producers/consumers and no new kernel;
fewer temporaries do not prove lower reserved graph-pool memory.

### Write the consumer's layout directly

Signal: output is transposed/flattened into a materialized buffer before quant or
GEMM. Use supported producer layout or consumer stride controls, preserving math,
rounding and scale semantics. Check downstream dispatch even when producer ISA
is identical. Measure the whole producer/view/copy/quant/consumer segment; a
single-row no-copy shape is a negative control. Narrow losing/no-op shapes before
serving. Prepack constants at load time and account for fallback memory.

### Emit final MoE routing metadata

Signal: routed top-k IDs/weights are widened before shared experts and sorting.
A supported producer can write final storage only while preserving top-k order/
ties, sigmoid/bias precision, normalization, routed/shared scaling, padding,
EPLB/remapping and each rank's shared slots. Routed-only recorders are additional
consumers. MXFP4 expert GEMMs or a fused_append name do not establish that this
boundary is fused; benchmark actual small-M decode rather than relying on a
large-M helper result.

When the native router supports strides, test writing the [M,K] prefix into final
[M,K+S] storage. Initialize constant shared columns before capture, preserve
pointers, check the real sorter/MoE consumer and count persistent buffers.

### Preserve norm-to-quant rounding

Signal: a BF16 norm result feeds dynamic quant and possibly another BF16 consumer.
Retain the native BF16 rounding before absmax/quant and emit every live side output.
Do not substitute group quant for PTPC or dtype max for the native bound. For a
lossless contract compare packed bytes and all scales; SNR alone is insufficient.
Detailed rounding and stride checks are in
[implementation-and-validation.md](implementation-and-validation.md).
