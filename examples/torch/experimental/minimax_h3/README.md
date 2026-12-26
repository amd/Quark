<!-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved. -->

# MiniMax-H3 W4A8 SVDQuant for vLLM-Omni

> **Experimental -- external dependency not yet merged.**
> The serving step (step 3) requires `quark_w4a8` / `quark_svdquant` quantization methods
> in vLLM-Omni, proposed in [vllm-project/vllm-omni#6527](https://github.com/vllm-project/vllm-omni/pull/6527).
> Calibration and export work today; serving will work once that PR lands.

A recipe for serving [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) audio-video
generation through [vLLM-Omni](https://github.com/vllm-project/vllm-omni) with **W4A8** —
MXFP4 weights and MXFP8 activations on AMD Instinct MI350-series GPUs (`gfx950`) — using
Quark's **SVDQuant** low-rank error correction to recover the quality that plain
round-to-nearest W4A8 loses.

On the three-way benchmark below — 300 timed videos and 540 VBench-scored ones — calibrated
SVDQuant matched BF16 quality across all 16 VBench dimensions while running 3.0 % faster and
using 24.5 GB less memory, whereas the same W4A8 kernels without SVD correction lost 12 % of
the VBench score.

## Why H3 needs its own export path

The usual SVDQuant flow — `SVDQuantProcessor.apply()` on a diffusers pipeline, then
`ModelQuantizer.quantize_model()` — does not apply here:

- MiniMax-H3 has **no diffusers implementation**. The Hugging Face repository ships no
  modeling code, so there is no `pipe.transformer` to hand to the processor.
- vLLM-Omni builds the DiT out of vLLM `LinearBase` subclasses, not `nn.Linear`, and
  `SVDQuantProcessor` rewrites `nn.Linear` modules in place.
- The checkpoint stores **pre-fused** projections: `attn.qkv_proj` is one grouped-QKV
  tensor and `mlp.fc1` is a merged gate/up tensor. Each logical projection needs its own
  factorization, assembled so that vLLM-Omni's fused-linear loader can narrow it back.

So this recipe keeps Quark's algorithm and replaces only its plumbing: it applies the same
smoothing and `_svd_decompose` to the transformer's safetensors, layer by layer, and writes
a checkpoint that vLLM-Omni's `quark_svdquant` loader reads directly. `verify_export_math.py`
asserts the two agree.

## Files

| File | Role |
|---|---|
| `calibrate.py` | Runs the BF16 pipeline over held-out prompts to collect activation statistics |
| `calib_hook/sitecustomize.py` | The capture hook, injected into vLLM-Omni's diffusion worker |
| `calib_prompts.txt` | Default held-out calibration prompt pool |
| `export_minimax_h3_svdquant.py` | Smooths, factorizes and writes the calibrated checkpoint |
| `verify_export_math.py` | Checks the export math against Quark's own SVDQuant implementation |

## Prerequisites

- **Hardware:** one or more MI350-series GPUs (`gfx950`). The W4A8 kernel path is gfx950-only.
  The measured numbers below are single-GPU MI355X.
- **Quark** with the FlyDSL A8W4 native-inference backend and its fused SVD epilogue
  (Quark PR #6079). The epilogue is what makes the low-rank branch nearly free at runtime;
  without it the correction still runs, but as a separate GEMM. The export step below does
  not need it -- only serving does.
- **vLLM-Omni** with `quark_w4a8` / `quark_svdquant` quantization methods and MiniMax-H3
  support.
- The **BF16 MiniMax-H3 checkpoint**, at the partition level (`.../MiniMax-H3/FL2VA`). The
  H3 pipeline strips a trailing `FL2VA` / `Ref2VA` to find the repository root and then
  re-appends it, so pass the partition directory, not its parent.

Only the DiT is quantized. The text encoder and both VAEs stay BF16, matching the scope of
the online FP8 path.

## What W4A8 covers on H3

Measured from the shard headers of `FL2VA/transformer` — 33.12 B parameters, 66.2 GB BF16:

| pattern | n | params | shape (out x in) | W4A8 | SVD |
|---|---|---|---|---|---|
| `blocks.N.adaln_proj.linear.weight` | 50 | 13.01 B | 96768 x 2688 | no | no |
| `blocks.N.mlp.fcN.weight` | 100 | 11.56 B | 5376 x 14336 | yes | yes |
| `blocks.N.attn.qkv_proj.weight` | 50 | 5.78 B | 21504 x 5376 | yes | yes |
| `blocks.N.attn.out_proj.weight` | 50 | 1.93 B | 5376 x 7168 | yes | yes |
| token refiner + `condition_proj` + others | 14 | 0.84 B | — | mostly | mostly |

**60.6 % of the transformer is W4A8-eligible**, and the 39 % that is not is a single layer
type. `adaln_proj` has `K = 2688`, and `2688 % 256 = 128`, so it fails the kernel's
K-multiple-of-256 tiling gate and its weights stay BF16. Two consequences:

- **Speed is barely affected by the exclusion.** adaLN is evaluated once per timestep on a
  single token, not per video token, so its FLOPs are negligible. Every token-wise GEMM
  (`qkv_proj`, `out_proj`, `fc1`, `fc2`) passes both gates.
- **The memory saving is ~45 %, not ~75 %** — 66.2 GB BF16 down to ~36 GB.

Zero-padding K from 2688 to 2816 would bring adaLN in and take coverage to ~99 %; that is a
kernel-gate change on the serving side, not an export change, and it is not part of the
measured configuration here.

H3's checkpoint already stores attention as a fused `attn.qkv_proj`, so no `to_q`/`to_k`/`to_v`
fusion step is needed and the exported key names already match what vLLM-Omni expects.

## Recipe

Verify the math first — a few seconds, no model needed:

```bash
python verify_export_math.py
```

### 1. Collect activation statistics (BF16, ~40 min for 25 prompts)

```bash
PYTHONPATH=calib_hook H3_CALIB_OUT=calib/absmax \
    python calibrate.py --model /models/MiniMax-H3/FL2VA \
        --prompt-file calib_prompts.txt --steps 8 --trust_remote_code
```

The hook has to be reachable as `sitecustomize`, because vLLM-Omni runs the transformer in a
`multiproc_executor` worker process and hooks registered from the driver never see it. Python
imports `sitecustomize` in every interpreter it starts, which makes it the one injection
point that works regardless of process topology. It is inert unless `H3_CALIB_OUT` is set.

With `use_gptq=False` and `search_alpha=False`, `SVDQuantProcessor` consumes exactly one
statistic: `ActivationSmoother.activation_max`, the per-input-channel absmax of each linear's
input, max-reduced over calibration batches. So that is all the hook records — one K-vector
per layer, a few MB in total, rather than the gigabytes of cached activations an `alpha`
search would need. It checkpoints every 7 forwards, because the engine tears the worker down
with a signal and `atexit` is not guaranteed to fire.

Two things matter for the statistics to transfer:

- **Calibrate in BF16.** Collecting statistics from an already-quantized model would fold
  quantization error into the smoothing factors.
- **Calibrate at the serving operating point** — same resolution, step count and task. An
  activation channel's absmax depends on sequence length and on the timestep schedule.

Use a prompt pool disjoint from whatever you evaluate on, so the factors are not fit on the
evaluation prompts.

### 2. Export the calibrated checkpoint (~34 min, GPU, writes ~62 GB)

```bash
python export_minimax_h3_svdquant.py \
    --model /models/MiniMax-H3/FL2VA \
    --calib 'calib/absmax.rank*.pt' \
    --out /models/MiniMax-H3-svdquant \
    --rank 32 --alpha 0.5
```

Per layer, reproducing Quark unchanged:

```text
s   = clamp(act_max^alpha / colmax(|W|)^(1-alpha), 1e-5, 1e5)
Ws  = W * s
L1, L2, Rw = _svd_decompose(Ws, rank)
Rw  = Rw / s          # -> .weight,     quantized to MXFP4 at load
L1  = L1 / s          # -> .proj_down
                      # -> .proj_up = L2
```

so `Rw @ x + L2 @ (L1 @ x) == W @ x` exactly and nothing is needed at runtime — Quark sets
`smooth_factor=None` on the wrapped module. Smoothing is the only place calibration enters,
and it is what makes the residual quantize well.

**Fused layers** get one *shared* smoothing vector, since all partitions see the same input,
but an *independent* rank-32 factorization per partition, assembled block-diagonally. That
is what the loader unpacks: it sizes `proj_up` as
`(sum(output_partition_sizes), svd_rank * len(output_partition_sizes))` and narrows it back
along the output axis.

**QKV row order.** The loader reorders `.attn.qkv_proj.weight` from the checkpoint's grouped
layout to `[Q; K; V]`, but does not reorder `proj_up`. So the exporter writes the residual
back in grouped order — the loader's reorder restores it — and `proj_up` directly in
`[Q; K; V]` order, which is the order the fused-module loader splits it in.

**Layer selection** mirrors vLLM-Omni's `get_quant_method` exactly. Layers built with
`quant_config=None` (`time_embedder`, `final_layer.{video,audio}_out`, both `*_patch_proj`)
pass through untouched; shape-rejected layers keep their stock BF16 weight; the rest get
factors. The exporter exits non-zero if any SVD-eligible layer had no calibration statistics,
so a partial capture cannot silently produce an incomplete checkpoint.

The output reproduces the *partition* level (`<out>/FL2VA/`) and symlinks every non-DiT
component at that level, so the exported directory is loadable as-is.

### 3. Serve

```bash
vllm serve /models/MiniMax-H3-svdquant/FL2VA \
    --omni --trust-remote-code --quantization quark_svdquant
```

`svd_rank` and `quark_export_format` must match what the exporter wrote to
`transformer/quant_config.json`, or `proj_up` / `proj_down` come out the wrong shape. Plain
W4A8 without calibration is `--quantization quark_w4a8` and needs no export step.

## Measured results

One MI355X (`gfx950`, 252 GiB), FL2VA partition, `t2va` at 1344x768, 209 frames (8.7 s),
8 denoise steps, no CPU offload, regional `torch.compile` active. Three schemes: BF16,
W4A8 round-to-nearest, and calibrated W4A8 SVDQuant at rank 32 with `alpha` 0.5.

### Speed and memory

100 videos per scheme — 10 prompts x 2 seed groups x 5 videos:

| quantization | mean/video | min-max | peak VRAM | vs BF16 |
|---|---|---|---|---|
| BF16 | 84.17 s | 83.85-86.52 | 135.4 GB | — |
| W4A8 RTN | 80.25 s | 79.73-81.32 | 107.1 GB | 1.049x, -28.3 GB |
| W4A8 SVDQuant | 81.73 s | 81.28-82.73 | 110.9 GB | 1.030x, -24.5 GB |

Within-scheme spread is under 1 s, so both speedups are real. The low-rank branch costs
1.48 s/video (1.8 %) and 3.8 GB over RTN. At load, the 209 rank-32 factor pairs add
0.59 GiB (93.19 vs 92.60 GiB of weights).

W4A8 is only ~5 % faster rather than the ~2x a 4-bit GEMM suggests, for the two reasons in
the coverage table: 39 % of the parameters stay BF16, and at 8 steps the workload is not
purely GEMM-bound.

### Quality

VBench, 18 prompts x 2 seed groups x 5 videos = 180 scored videos per scheme, all 16 dimensions.
The ratio column is the mean of each dimension's ratio to BF16, which is scale-independent
and the one to compare on. `spread` is each scheme's own seed-to-seed gap, below which a
difference is not resolvable:

| dimensions | quantization | score | spread | ratio to BF16 |
|---|---|---|---|---|
| all 16 | BF16 | 0.6538 | 0.0105 | 1.000 |
| all 16 | W4A8 RTN | 0.6072 | 0.0206 | **0.878** |
| all 16 | W4A8 SVDQuant | 0.6665 | 0.0268 | **1.003** |
| imaging quality only | BF16 | 0.6756 | 0.0190 | 1.000 |
| imaging quality only | W4A8 RTN | 0.5082 | 0.0733 | **0.752** |
| imaging quality only | W4A8 SVDQuant | 0.7052 | 0.0033 | **1.044** |

`imaging_quality` is the best-conditioned dimension here — a continuous MUSIQ score rather
than a 0/1 vote, and the tightest noise floor of the semantically meaningful ones. RTN drops
0.167 below BF16, a 25 % relative loss and more than twice the noise floor; calibrated
SVDQuant recovers it and lands slightly above BF16, on both seed groups independently.
`aesthetic_quality` shows the same ordering with a tighter noise floor (0.017): RTN below
BF16, SVDQuant above.

**Do not read RTN's wins on the consistency dimensions as quality.** RTN scores highest on
`subject_consistency`, `motion_smoothness`, `temporal_flickering` and
`background_consistency` — and also has the lowest `dynamic_degree` by a wide margin (0.467
against 0.667 for BF16, a 30 % relative drop). Those four metrics reward frames that resemble
each other, so a model that moves less scores higher on all of them for free. RTN produces
less motion and softer detail; the consistency metrics are measuring the reduced motion and
`imaging_quality` is measuring the softness. SVDQuant sits between BF16 and RTN on
`dynamic_degree`, consistent with partial recovery of motion.

### That the calibration is doing real work

Per-input-channel absmax ratios over the 25 calibration prompts are far larger than any
single prompt suggests: `blocks.0.attn.qkv_proj` measures 11.6x on one prompt but **62x**
over 25, and the worst layer, `condition_proj`, reaches **6494x**. After factorization that
layer's residual carries only **0.28x** the original dynamic range — the rank-32 branch
absorbed 72 % of what MXFP4 would otherwise have had to represent. That is the mechanism
this recipe is exploiting.

The export itself: 175 forwards captured (25 prompts x 7 denoise iterations), 266 linears
hooked, **209** SVD-eligible layers factorized with correct K, 51 shape-rejected weights
written untouched, 275 tensors passed through, and **0** layers left without calibration.
15 shards, 62 GB, 34 minutes — I/O bound on the shards rather than on the SVDs.

## Verification

`verify_export_math.py` runs in seconds and checks six properties against Quark's own
implementation: partition splitting, the QKV permutation and its inverse, `smooth_factor`
versus `ActivationSmoother.compute_smooth_factors`, the capture hook versus
`ActivationSmoother.activation_max`, the single-partition path versus Quark's
smoothing + `_svd_decompose` + fold-back, and that a fused `proj_up` comes out block
diagonal.

On a real checkpoint, `residual + proj_up @ proj_down` reconstructs the source weight to
BF16 storage precision (relative error 1.4e-3 to 3.4e-3 across sampled layers, in the row
order the model sees after the loader's reorder). End to end, one generation is the last
check: a wrong `proj_up` shape or a missing factor shows up as noise, and the load log warns
on any exported key the model does not have.

## Notes and limitations

- **Turn CPU offload off.** With offload enabled, staging the video VAE back onto the GPU for
  decode overruns vLLM-Omni's 30 s asynchronous-output timeout and the request fails. A 252 GiB card
  holds the whole pipeline resident, so offload buys nothing at this scale.
- **Leave `enforce_eager` off.** Regional `torch.compile` covers the H3 DiT blocks and is
  part of every measured number here.
- **`adaln_proj` stays BF16** in this configuration; see the coverage table.
- **`alpha` is fixed at 0.5**, not searched per layer. A per-layer search
  (`SVDQuantConfig(search_alpha=True)`) needs cached activations rather than absmax vectors
  alone, so it would require a heavier capture hook.
- **GPTQ residual quantization is not used.** It needs Hessians (`X^T X`); RTN on the residual
  is the recommended default for MXFP4 anyway.
- **Exact SVD needs a GPU.** ~365 decompositions of up to 21504 x 5376 are roughly 100x
  faster there, and some PyTorch builds ship without CPU LAPACK entirely.
- **One export per partition.** FL2VA and Ref2VA are separate checkpoints; run the recipe
  once per partition you serve.

## Related

- [SVD-Based Error Correction (SVDQuant)](https://quark.docs.amd.com/latest/pytorch/svdquant.html) —
  the algorithm, its configuration, and the diffusers-based flow
- `examples/torch/diffusers/svdquant_calibrate.py` — `alpha` / GPTQ / sample-count grid
  search for models that *do* have a diffusers pipeline
- [SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models](https://arxiv.org/abs/2411.05007)
