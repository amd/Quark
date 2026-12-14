<!-- Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved. -->

# Release Notes

## Release 0.14

AMD Quark 0.14 is tested against PyTorch 2.15.0, with compatibility testing on PyTorch 2.14.1. Linux CI moves to ROCm 7.14 and CUDA 13.2; Windows CUDA CI stays on PyTorch 2.14.1 (CUDA 12.6), and Windows ROCm CI moves to PyTorch 2.15.0 on ROCm 10.2, the latest releases those wheel indexes publish. ONNX Runtime testing moves to 1.31.1, with compatibility testing on 1.30.0; Windows CUDA 12.6 CI uses ONNX Runtime 1.29.0, the latest release on the CUDA 12 feed. Transformers testing moves to 5.22.2, with compatibility testing on 5.21.1; `transformers` 4.x is no longer tested, except in the model lanes that require it (Kimi, chatglm3, and the `llm_eval` contrib example).

- **Windows with AMD GPUs.** AMD Quark now runs on Windows with ROCm, as well as with CUDA and on the CPU. Install PyTorch 2.14 or 2.15 for ROCm 10.2 from AMD's package index (it needs AMD Software: Adrenalin Edition 26.10.41.05 or later), then either:
  - the pre-built ROCm 10.2 wheel from the AMD package index, which ships the kernels compiled for the GPUs listed in the installation guide, or
  - the universal wheel from PyPI, which compiles them the first time they are imported, using the ROCm SDK installed with PyTorch (`rocm[devel]`).

  CI builds and tests Quark on a Radeon AI PRO R9700 (`gfx1201`) and a Ryzen AI Max (Strix Halo, `gfx1151`).

- Pre-built wheels are published on the AMD package index for these platforms and PyTorch versions, each for Python 3.11, 3.12 and 3.13 (see Supported Platforms in the installation guide):

  | OS      | CPU                  | NVIDIA GPUs                            | AMD GPUs                                        |
  | ------- | -------------------- | -------------------------------------- | ----------------------------------------------- |
  | Linux   | `cpu`: PyTorch 2.14, 2.15 | CUDA 13.2 (`cu132`): PyTorch 2.14, 2.15 | ROCm 7.14 (`rocm714`): PyTorch 2.14, 2.15; ROCm 10.2 (`rocm102`), new: PyTorch 2.14, 2.15 |
  | Windows | `cpu`: PyTorch 2.14, 2.15 | CUDA 12.6 (`cu126`): PyTorch 2.13, 2.14 | ROCm 10.2 (`rocm102`), new: PyTorch 2.14, 2.15 |

  The Linux GPU wheels move from CUDA 13.0 (`cu130`) and ROCm 7.2 (`rocm72`), last published for 0.13, to CUDA 13.2 and ROCm 7.14. CUDA 12.8 (`cu128`) and ROCm 7.1 (`rocm71`) wheels were last published for 0.12. On a platform no longer listed, upgrade to one of the versions above, or use the universal wheel from PyPI, which compiles its kernels for the PyTorch you have.

  On Linux, the ROCm 10.2 wheels are for AMD's own builds of PyTorch (TheRock, from AMD's package index), the builds Windows ROCm uses; the ROCm 7.14 wheels stay for PyTorch's own ROCm builds. CI tests both.

### AMD Quark for PyTorch

#### Breaking Changes

- A contributed algorithm is now the processor class itself: subclass `QuarkAlgorithm` from `quark.common.algorithm` (which requires a `name`, a `config_class` and a `backend`, with optional `presets`), implement `apply`, and pass the class to `ALGORITHM_REGISTRY.register`. The registry is shared with the ONNX backend and keyed by `(backend, name)`. See the "How to Add a New contrib Algorithm" guide.
- `LSQObserver` scales now train. Previously the observer re-initialized its scale from the input on every training step (`2 * mean(|x|) / sqrt(quant_max)`), so the optimizer's updates were discarded and, per channel, the scale was replaced by a new `nn.Parameter` the optimizer did not hold. The scale is now initialized from the first training batch only and then learned, so LSQ training results, such as those of `examples/torch/vision/quantize.py`, differ from earlier releases. The LSQ kernel itself (forward, input gradient and scale gradient) is unchanged. A checkpoint saved before the first training step, holding the old placeholders `scale=[1.0]` and `zero_point=[0]`, loads as uninitialized and is initialized by the next training batch.
- The minimum supported `compressed-tensors` version is now 0.19 (previously 0.15), matching the version CI tests. Loading, inverse quantization and file-to-file quantization of compressed-tensors checkpoints raise an `ImportError` on older versions. Checkpoints quantized with `actorder="group"` or `actorder="dynamic"` (for example some GPTQ checkpoints) can no longer be loaded: `compressed-tensors` 0.19 removed these options and rejects them in `QuantizationArgs` validation, before any Quark code runs.
- Removed the legacy `QADTrainer` and `QADSFTTrainer` of `quark.torch.algorithm.qad_trainer`, with the `masked_kd_loss` function. Use `quark.torch.training.QADTrainer`, which subclasses `transformers.Trainer`: pass `loss_fn=KDLoss.KL`, `KDLoss.JSD` or a `QADLoss`, and `kd_alpha` for a mix with the model's own loss. The built-in `KDLoss.KL` averages over tokens, while the legacy trainer summed over the sequence and averaged over the batch; `KDLoss.KL_BATCHMEAN` is the legacy reduction. See the QAT and QAD guide.
- Removed the deprecated `"quarot"` algorithm name for the PyTorch backend. It had been accepted as an alias that rewrote the config to `"rotation"`, enabling `r1` through `r4` unless the config set them explicitly, and dropping `optimized_rotation_path`. A config file still naming it now fails to load with `Unknown algorithm name quarot` (or `Unsupported algorithm type: quarot` when passed to `get_algo_config`). Replace it with `"rotation"` and state the rotations explicitly — note that the alias defaulted to **all four** rotations, so a bare `{"name": "quarot"}` is equivalent to:

  ```json
  {"name": "rotation", "r1": true, "r2": true, "r3": true, "r4": true}
  ```

  A `quarot` config that already set `r1`–`r4` itself keeps exactly those values; only the name changes.

- Removed the deprecated `random` field of `RotationConfig`. It used to be auto-converted to `random_r1` and `random_r2` with a warning; a config still using it now fails with a `TypeError` naming the unexpected `random` argument. Set `random_r1` and `random_r2` directly:

  ```json
  {"name": "rotation", "random_r1": true, "random_r2": true}
  ```

- Removed `quark.torch.algorithm.qad_trainer.datasets` and the `WikiTextLMDataset`, `PileLMDataset` and `TaskMixDataset` re-exports from `quark.torch.algorithm.qad_trainer`. Use `quark.torch.datasets` instead. `MixtureDataset.for_distillation` produces the same samples as `TaskMixDataset` for the same seed when the tasks are passed in `TaskMixDataset`'s load order (the `TASK_ORDER` list in the QAD examples). A task whose dataset fails to load now raises; pass `skip_failed=True` to skip it as `TaskMixDataset` did:

  ```python
  from quark.torch.datasets import PILE, MixtureDataset, PackedDataset

  ds = MixtureDataset.for_distillation(tokenizer, 1024, tasks=["math", "arc"], lm_ratio=0.5, seed=0)  # was TaskMixDataset
  ds = PackedDataset.from_source(tokenizer, PILE, 1024)  # was PileLMDataset
  ```

#### New Features

- Added `quark.torch.training` for training models quantized with `ModelQuantizer`. `QATTrainer` subclasses `transformers.Trainer`, and `QADTrainer` adds a distillation loss from a full-precision teacher: `loss_fn=KDLoss.KL`, `KDLoss.JSD` or a `QADLoss` subclass, and `kd_alpha` for a mix with the model's own loss.

  ```python
  from quark.torch import ModelQuantizer
  from quark.torch.training import KDLoss, QADTrainer

  model = ModelQuantizer(quant_config).quantize_model(model, calib_loader)
  trainer = QADTrainer(model=model, teacher_model=teacher, args=args, train_dataset=ds, loss_fn=KDLoss.KL)
  trainer.train()
  model = ModelQuantizer.freeze(trainer.model)
  ```

- Added `quark.torch.datasets`, an object-oriented package of QAT/QAD training datasets. Each data producer is a `TextSource`. A `Task` pairs a raw source with a formatter, and transforms such as `Cap`, `NormalizeMath` and `FewShot` wrap a task. Built-in tasks are selected by name or tag from the `tasks` registry. `PackedDataset` packs sources into fixed-length token windows, and `MixtureDataset` blends packed datasets by weight. A new task is a `@register`-decorated `Task` subclass.

  Example usage:

  ```python
  from quark.torch.datasets import PILE, MixtureDataset, PackedDataset, tasks

  ds = MixtureDataset(
      [
          (PackedDataset.from_sources(tokenizer, tasks.select("math", "arc"), 1024, seed=0), 0.5),
          (PackedDataset.from_source(tokenizer, PILE, 1024), 0.5),
      ]
  )
  ```

- Documented QAT and QAD: the QAT and QAD guide, the API reference of `quark.torch.training` and `quark.torch.datasets`, and two tutorial notebooks in `tutorials/torch/llm_qat_qad/`, one for QAT and one for QAD.
- Learned scales and zero points in `ScaledFakeQuantize`: set `observer_cls=LearnedAffineObserver` and `qat_spec=QATSpec(learn_scale=..., learn_zero_point=...)` on a `QTensorConfig` to train the scale and/or zero point per tensor, channel or group, initialized by calibration. `quark.torch.quantization.observer.get_learnable_qparams(model)` returns them for the optimizer, and `ModelQuantizer.freeze` bakes the trained values into a plain `FrozenScaledFakeQuantize` for export. `LSQObserver` is now a subclass of the new `LearnedQParamsObserver` base.
- Added `QTensorConfig(clipped_ste=True)`: during QAT, the straight-through estimator zeroes the gradient of values outside the quantization range, so that they cannot drift further out and make training diverge. The default is `False`.
- Added `OverthinkingLoss`, a `QADLoss` for reasoning models that hesitate after low-bit quantization: it lowers the teacher's logits of hesitation tokens, and a frozen copy of the quantized student anchors the answers it already gets right. See `tutorials/torch/llm_overthinking_qad/`.
- Added the `TQTThresholdInitMeth._MAX` threshold initialization for `TQTObserver`, which starts the threshold from the range of the tensor, with the one-step margin of the positive side of the signed grid, so nothing is clipped at initialization. With `--tqt`, `examples/torch/vision/quantize.py` now uses it for the classifier output, whose largest values decide the prediction, and initializes all TQT thresholds once from `--tqt_init_size` (default 128) training images instead of the first 24-image training batch. Before, the KL-J threshold on the logits fell on either side of a power-of-2 boundary depending on that batch, so MobileNet-V2 runs ended at about 70.9 or 71.5 Acc@1.

  Example usage:

  ```python
  from quark.torch.quantization.config.config import TQTSpec
  from quark.torch.quantization.config.type import TQTThresholdInitMeth

  qat_spec = TQTSpec(threshold_init_meth=TQTThresholdInitMeth._MAX)
  ```

- Added optional FX subpixel convolution conversion with `QConfig(enable_subpixel_conv=True, quant_mode=QuantizationMode.fx_graph_mode)`. Quark rewrites supported nearest x2 upsampling and 3x3 convolutions before calibration and QAT, including replicate padding and grouped/depthwise convolutions. It is disabled by default and requires no changes to model source code.
- In FX graph mode, constant folding before quantization now also folds pure constant subgraphs, such as static grid and position-encoding computations.
- Added GGUF 4-bit and 2-bit weight quantization: Quark quantizes a model to the GGUF formats and `export_gguf` writes the GGUF file.
  - Formats: 4-bit `gguf_q4_0`, `gguf_q4_1`, `gguf_q4_k`, `gguf_iq4_nl` and `gguf_iq4_xs`, 2-bit `gguf_iq2_xxs`, `gguf_iq2_xs` and `gguf_iq2_s`, and also `gguf_q5_0`, `gguf_q5_1`, `gguf_q5_k`, `gguf_q6_k` and `gguf_q8_0`, as weight-only data types selected with `LLMTemplate.get_config(scheme="gguf_...")`. `LLMTemplate.get_gguf_recipe_config` builds the mixed-precision configuration of the GGUF file types (`q4_k_m`, `q4_k_s`, `q4_0`, `q4_1`, `iq4_nl`, `iq4_xs`, `q5_k_m`, `q5_k_s`, `q5_0`, `q5_1`, `q6_k`, `q8_0`).
  - Supported models: Qwen3.8-27B, Qwen3.6-35B-A3B and Qwen3.8-Flash-Next. Each has a JSON architecture config that describes its GGUF file (metadata, tensor names and layout), `qwen35.json`, `qwen35moe.json` and `qwen4exp.json` in `examples/torch/language_modeling/llm_ptq/gguf/architectures/`, passed as `export_gguf(..., architecture_config=...)`.

- Added the GGUF block formats to GPTQ: it encodes one GGUF block of input channels at a time, weighted by the diagonal of its Hessian, the importance matrix of the layer input, so GPTQ alone can also quantize to `gguf_iq2_xxs` and `gguf_iq2_xs`. With the new `GPTQConfig(importance_weighting=True)`, GPTQ also weights the choice of the group scales of per-group integer weights. See the GGUF Exporting guide.
- Added **imatrix** support (`quark.torch.algorithm.imatrix`, via `ImatrixConfig` and `ImatrixApplyConfig`), the importance matrix of [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix): the mean squared activation of each input channel, which weights the quantization error when the weight scales are chosen. The `imatrix` algorithm writes it for the calibration data, and `imatrix_apply` applies it, or a llama.cpp imatrix file (GGUF or `.dat`), to per-group integer weights, to MXFP4 and NVFP4 weights, and to the GGUF formats (`gguf_iq2_xxs` and `gguf_iq2_xs` require it). Both run without a configuration of their own, e.g. `--quant_algo imatrix,imatrix_apply`. `quark.torch.algorithm.imatrix.io.export_llamacpp_imatrix` writes a Quark imatrix as a llama.cpp GGUF imatrix for `llama-quantize --imatrix`. See the [imatrix documentation](https://quark.docs.amd.com/latest/pytorch/imatrix.html).
- Added Local-Hessian calibration (`LocalHessianConfig`, `--quant_algo local_hessian`), which chooses the scale of each static MXFP4 or NVFP4 weight block by minimizing the Hessian-weighted output reconstruction error on the calibration data. For MXFP4, it can be followed by GPTQ (`--quant_algo local_hessian,gptq`).
- GPTQ, GPTAQ, Qronos, AWQ, AutoSmoothQuant and SmoothQuant now log a warning at startup, before calibration, when their config selects nothing: an `inside_layer_modules` pattern that matches no module, or a `scaling_layers` group that is dropped because a module it names is missing. Each warning names the pattern or group and the decoder layers it applies to nothing in. Layers that have none of a block of patterns, such as dense layers in a MoE model, are not reported. Before, a selection that matched nothing was skipped without a message and the checkpoint matched plain RTN while carrying the algorithm's name. The warnings do not change which modules are quantized. Algorithms without this check, such as OSSCAR and SVDQuant, now log a warning that no check is done; processors declare support with the `supports_selection_check` class attribute.
- `QuantFlow.per_block` (`--quant_flow per_block`) now also runs on models that Accelerate dispatched over several devices or offloaded to the CPU (`--multi_gpu`, `--multi_device`): preprocessing, weight calibration, freeze and packing operate one decoder block at a time. Calibration with advanced algorithms is not supported on this path.
- File-to-file quantization now recovers ``mxfp8`` checkpoints with E8M0-scaled FP8 weights and optional NVFP4 experts, including scales in separate shards. Excluded quantized layers retain their weight values and receive matching Quark scale metadata. See the file-to-file quantization guide.
- Added the `bf16` scheme for file-to-file quantization (`--quant_scheme bf16`), which writes the selected layers of a pre-quantized checkpoint as their recovered bfloat16 weights, for example to run calibration-based algorithms on a checkpoint that Transformers cannot load as stored.
- File-to-file quantization now recovers FP8 checkpoints that declare a `weight_block_size`.
- Added `weight_scale_groups` for file-to-file quantization, set on `QConfig` (via `LLMTemplate.get_config(..., weight_scale_groups=[...])`). It quantizes a weight stored as many high-precision shards (`<module>.shard_<i>.weight`) with a single shared per-tensor scale, exported once as `<module>.weight_scale` instead of an independent scale per shard. An example use case is quantization of the sharded PLE n-gram embedding of `Qwen3.8-Flash-Next` to per-tensor FP8. Note: `weight_scale_groups` supports only high-precision source weights and per-tensor schemes, on a single device.
- An explicitly-named non-Linear weight (e.g. an embedding named in `layer_quant_config`) can now be quantized in the File-to-file path.
- Added MX6 and MX9 packed weight export support for PyTorch, including uint8 packed layouts, real-quantizer export/import handling, and pack/unpack validation.
- Added support for reloading exported models with MX6 and MX9 quantized linear inputs, an MX6/MX9 ResNet18 and LLM example with export and reload, and MX6/MX9 end-to-end tests.
- Added a **MiniMax-H3 W4A8 SVDQuant** recipe for vLLM-Omni serving on AMD Instinct MI350-series GPUs (`examples/torch/experimental/minimax_h3/`). Models without a diffusers pipeline cannot go through `SVDQuantProcessor`, so the example applies the same smoothing and `_svd_decompose` to the transformer's safetensors offline and writes a calibrated checkpoint that vLLM-Omni's `quark_svdquant` loader reads directly, handling pre-fused grouped-QKV and merged gate/up projections.

  Example usage:

  ```bash
  cd examples/torch/experimental/minimax_h3

  # Capture per-input-channel activation absmax from the BF16 pipeline
  PYTHONPATH=calib_hook H3_CALIB_OUT=calib/absmax \
      python calibrate.py --model /models/MiniMax-H3/FL2VA --steps 8

  # Smooth, factorize and write the calibrated W4A8 SVDQuant checkpoint
  python export_minimax_h3_svdquant.py \
      --model /models/MiniMax-H3/FL2VA \
      --calib 'calib/absmax.rank*.pt' \
      --out /models/MiniMax-H3-svdquant --rank 32
  ```

- Added Skip-Softmax Attention ([BLASST](https://arxiv.org/abs/2512.12087)) calibration to `quark.contrib.attention_sparsity`, a block-sparse attention technique that skips key blocks whose contribution to the softmax normalizer is negligible. Calibration fits, per model, the relationship between the skip threshold and the resulting sparsity, so a serving kernel can derive the threshold that hits a given target sparsity. See `examples/contrib/attention_sparsity/README.md` for a Quick Start.

#### quark-cli

- `quark-cli` now imports a subcommand only when it is selected, so `quark-cli --help` and any one subcommand no longer need the packages of every other subcommand. A subcommand whose packages are missing reports them in one line (exit code 1) instead of a traceback, and Ctrl-C ends with "Aborted." (exit code 130). The `cli` extra adds `uv`, `packaging` and `pydantic>=2` for the upcoming per-recipe environments (QUARK-681), which are built from each recipe family's `pyproject.toml` + `uv.lock` and run on Linux and Windows; existing subcommands and their flags are unchanged.
- New `quark-cli torch-llm-ptq llama`: post-training quantization of Llama-family checkpoints with typed, kebab-case flags (`--quant-scheme`, `--algo`, `--kv-cache-dtype`, ...), a list of validated scheme / algorithm / KV-cache combinations (`--list-supported`, `--check`), JSON output for scripts and agents (`--describe`, `--format json`), and by default a pinned environment built from the family's `uv.lock` on first use (`--yes` to skip the question); `--no-venv` runs in the current environment as it is, installing nothing. `quark-cli torch-llm-ptq --help` now lists the recipes. For models that have no recipe yet, `quark-cli torch-llm-ptq --model_dir ...` still runs the previous command; a model that has a recipe has only that path, so the previous command refuses Llama checkpoints (exit 3) and names the recipe. The recipe keeps the previous command's `--layer-quant-scheme` (as `PATTERN=SCHEME`) and `--multi-device`.
- `quark-cli torch-llm-ptq llama` takes every option the previous command took for a Llama model, so a Llama checkpoint loses nothing now that the previous command refuses it: every built-in `LLMTemplate` scheme, several algorithms in the order given (`--algo rotation gptq`), the `cnn_dailymail` and `HuggingFaceH4/ultrachat_200k` calibration datasets, `--exclude-layers` with no pattern (every layer quantized) and `--template-file` (the template applies to that run only). `--algo awq,gptq` is refused with the space-separated form to use. Its supported combinations list what was validated; `--algo awq` and `algo="awq"` in the Python API still take a single algorithm.
- The Quark CLI guide describes recipes: finding them, running them, where they run, their JSON output and exit codes, and how to write one. The APIs menu has a new CLI APIs section for the Python API and the classes a recipe is made of.
- The `quark-torch-ptq` agent skill runs a model through the `quark-cli torch-llm-ptq` recipe of its model type when the installed Quark has one (`llama` for Llama models; the recipe is named after `model_type`): the skill reads the supported combinations, checks the plan and previews the command from the recipe's JSON answers, and reads the result from its exit code and JSON result. Models without a recipe keep the flat command.
- New `quark-cli skill <skill-name>-<command>`: an agent skill can ship `quark-cli` commands in its own `cli/` directory, with the same typed flags, `--format json`, exit codes and environments as any recipe, and the commands are copied with the skill. The first is `quark-cli skill quark-torch-ptq-validate`, which runs the four result-validation checks of the `quark-torch-ptq` skill and writes one JSON report per check. A recipe parameter can no longer take the name of a `quark-cli` option such as `check` or `format`.
- A recipe's pinned environment holds exactly the requirements of the Quark release it ships in, plus that `amd-quark`, so every user of a release gets the same packages. A recipe that a later release stops updating can be frozen on the release it was validated with: its environment keeps that `amd-quark`, whichever Quark is installed.
- Added `quark-cli gguf-to-safetensors`, which converts a GGUF checkpoint into a Safetensors Hugging Face model (bfloat16 by default) for tools such as vLLM and lm-eval.
- Added `quark-cli eval`, which evaluates models on benchmarks with Quark Eval (`quark.eval`). Install its dependencies with the `eval` extra; it runs without PyTorch and ONNX Runtime.

#### Agent Skills

- `quark-torch-ptq` is now the single entry point for PyTorch LLM PTQ: it also quantizes file-to-file, writes algorithm configurations and validates an existing quantized checkpoint. It replaces the `quark-torch-file2file-quantization`, `quark-torch-result-validator` and `quark-torch-model-intake` skills, and `quark-install` replaces `quark-torch-install`.
- Added the `quark-torch-qat-qad` agent skill, which writes QAT and QAD training code on `quark.torch.training` from a request or a paper. See the "Using Quark Agent Skills for PyTorch" page.

#### Mixed-Precision Planner

**Note:** The mixed-precision planner is an experimental feature. Its Strategy format and Python APIs may change in future releases.

The planner (`quark.experimental.torch.mixed_precision_planner`, `quark-cli torch-mixed-precision`) chooses a quantization scheme per layer, or per MoE layer, under a fixed effective-bit budget, gated by quality metrics, and compiles the result into an exact `QConfig`. It targets MI355X. In 0.13 it covered dense Qwen3 and Llama models with the `native`, `fp8` and `ptpc_fp8` schemes, Weight-MSE sensitivity and a PPL gate. This release adds:

- The schemes `mxfp4`, `mxfp4_fp8` and `mxfp8_e4m3`. `decision_space.quantization_formats` selects the candidate schemes, and `module_search_spaces` rules set them per module pattern.
- Models: dense Qwen3.5 (for example Qwen3.8-27B), Qwen3.5-MoE (for example Qwen3.5-35B-A3B), with the routed experts of each MoE layer searched as one unit, and MiniMax-M3, end to end to a checkpoint that vLLM loads.
- The sensitivity methods `output_fisher` and `logit_kl`, next to `weight_mse`.
- The quality metrics `kl` and `gsm8k`, next to `ppl`, and tensor parallelism in the vLLM evaluator for the MX schemes.
- The Strategy file is now at `schema_version` 2, and a 0.13 Strategy (version 1) is rejected: `sensitivity_profile.methods` becomes `sensitivity_profile.method`, and `plan_selection.quality_gate` becomes `plan_selection.eval_tokens` and `plan_selection.quality_metrics`.

See `examples/torch/experimental/mixed_precision_planner/README.md`.

#### Quant-Perf

**Note:** Quant-Perf is an experimental feature. Its Python APIs and CLI options may change in future releases.

- Changed the MI350X/MI355X starting recipe for module-based mixed-precision search: routed MoE experts start at `mxfp4`, other layer partitions at `ptpc_fp8`, and shared experts, KV cache and attention operations remain native. Both Roofline scoring methods use this recipe, and preparation identity now includes the hardware search policy.
- Added LLM token usage and estimated costs for Quant-Perf API decisions, PTQ agents, repair CLI rounds, and GEAK's Claude Workflow, with stage/model/source/call-type totals and frozen pricing. Final reports link to `reports/llm_usage.md` for cache token/cost details and preserve partial or unavailable data.
- Fixed Direct PTQ rejecting the run of a Llama model: the PTQ agent now runs it with the `quark-cli torch-llm-ptq llama` recipe, since the previous command refuses Llama checkpoints, and the check of the recorded command accepts the recipe form as well as the previous command. It reads the command as `quark-cli` does (the last of a repeated flag, an abbreviated flag, the defaults), so `--no-evaluate --evaluate` counts as evaluating, and a recipe must run in the session's environment (`--no-venv`), not in its own managed one with a released Quark.
- Fixed GEAK usage completion checks to use the owned Claude session and evaluation directory, and added periodic collection of child-agent usage during execution without duplicating saved observations.
- Fixed the re-check of a timed-out GEAK run's committed round winner when GEAK's COMMANDMENT names the workspace with a placeholder of its own, such as `<your workspace>`. The winner was discarded instead of re-checked.
- Added `profile_roofline` scoring for mixed-precision search. It collects a baseline decode profile and scales mapped GEMM times by target/native Roofline ratios while retaining fixed costs. Anonymous compiled kernels and ambiguous module invocations stay fixed. Target backend dispatch and additional quantization overhead remain prediction assumptions. The initial collector supports vLLM, ordinary tensor parallelism and native-only KV-cache search. Existing collector profiles must be collected again after the identity protocol update.

  Example usage:

  ```bash
  quark-quant-perf --model /path/to/checkpoint --framework vllm \
    --roofline-method profile_roofline --performance-mode measure \
    --isl 1024 --osl 1024 --bench-concurrency 64
  ```

- With the default `--inference-moe-backend auto`, Quant-Perf now enables the AITER runtime for every MoE model, quantized or not. Previously it was enabled only for MXFP4 MoE checkpoints and architectures that require AITER, so the original model of other MoE sessions ran without it and the reported throughput gain included a kernel difference. Dense models and explicit `--inference-moe-backend` choices are unchanged, and so are MoE models whose experts use `gelu_pytorch_tanh`, such as Gemma 4, because AITER's MoE kernels do not implement that activation and vLLM would fail to start. Their AITER MoE switch is set off explicitly, so a dense FlyDSL or ASM GEMM backend that enables the AITER runtime does not route their experts to AITER either. Sessions created before this change keep their saved baseline measurements, which were taken without AITER for these models.
- Added Day-0 compatibility recovery with verified stable runtime releases, checkpoint metadata fallback, and independent artifacts without scores. Use `--retry-compatibility` with the original model and session to resume; reports keep simulation scores, exported accuracy, and measured throughput separate.
- Added performance-only Quant-Perf runs on ATOM (`--skip-quantization`) that optimize the kernels of an already quantized checkpoint, with accuracy and throughput measured on the ATOM server that kernel patches change. Native ATOM server options, including the tensor-parallel size, are passed with the repeatable `--server-extra-arg`.
- Added tuning of the BF16, A4W4 and FP8 bpreshuffle GEMM shapes that the AITER-dispatched server reports as untuned, with AITER's own tuners next to Forge tuning of the remaining vendor GEMMs.

  Example usage:

  ```bash
  quark-quant-perf --model /path/to/checkpoint --framework atom --skip-quantization \
    --server-extra-arg="-tp 8" --server-extra-arg="--max-num-seqs 64"
  ```

- Added performance-only Quant-Perf runs on vLLM (`--skip-quantization` with `--framework vllm`), with accuracy and throughput measured on the vLLM server that kernel patches change. Native vLLM engine options are passed with the repeatable `--vllm-extra-arg`.
- Added serving-faithful GEAK kernel harnesses, so that a kernel patch is judged on the workload that sets end-to-end throughput: trace case counts are scaled to one serving wave of prefill and decode passes, the profiling server records the launches of the selected Triton kernels as replayable fixtures, and a patch may change the framework code that launches the kernel, such as vLLM's Triton attention backend.
- Added a GEAK end-to-end mode for vLLM (`--geak-mode e2e`) that hands the whole serving stack to GEAK's `e2e_workflow` and validates the overlay it delivers with Quant-Perf's accuracy gate and ABBA throughput retention. `--geak-e2e-timeout` bounds the GEAK run; if GEAK stops before its final deliverable, the last overlay it accepted is validated, together with any kernel rewrite GEAK validated but did not integrate, as a source patch. GEAK's Claude usage in this mode is recorded with the other Quant-Perf LLM usage. The mode supports tensor parallelism only: a session with a pipeline or data parallel size above 1 stops at startup.

  Example usage:

  ```bash
  quark-quant-perf --model /path/to/checkpoint --framework vllm --skip-quantization \
    --vllm-extra-arg=--tensor-parallel-size=2 --geak-mode e2e --geak-e2e-timeout 43200
  ```

- Added `--kernel-optimizer claude`, which in kernel mode optimizes each ranked kernel with one Claude Code session instead of GEAK's `kernel_workflow`, using `--kernel-optimizer-model` (default `claude-opus-5-5`). The session writes its own correctness and timing harness, which loads the baseline from a pristine copy of every file the session may edit and the edited code from the candidate, each side with the editable modules it imports. Quant-Perf keeps only the edits a kernel patch may contain and re-runs the harness on them. The run counts only when the harness exits 0, gives every case an explicit verdict, reproduces the traced workload cases one to one, imports every edited module from both sides, and leaves the repository unchanged with both sides running exactly the pristine copy and the saved edits. With the edits reverted the harness must report parity, and the patch then goes through the same patch checks, accuracy gate and throughput retention as a GEAK patch.

  Example usage:

  ```bash
  quark-quant-perf --model /path/to/model --framework vllm --target-gain 1.2 \
    --bottleneck-mode absolute --kernel-optimizer claude --geak-timeout 7200
  ```

- GEAK runs and repair code generation now default to `claude-opus-5-5` instead of `claude-opus-4-8`, and the Quant-Perf decision points (the classification of accuracy failures during repair and the evaluation-profile discovery) default to `claude-sonnet-5-5` instead of `claude-haiku-4-5`. Set `GEAK_MODEL` (or `--geak-model`), `QUARK_QUANT_PERF_LLM_CODEGEN_MODEL` and `QUARK_QUANT_PERF_LLM_DECISION_MODEL` to keep the previous models.
- Added optional small-kernel fusion to Quant-Perf when large-kernel optimization misses the throughput target. Writable single-node vLLM tensor-parallel workspaces support trace-guided proposals, local correctness checks, full accuracy validation, matched kernel-count checks, and fresh ABBA throughput validation before retaining source changes. Fusion supports multiple candidates and resumable repairs, is disabled by default, and can be enabled with `--kernel-fusion` or explicitly disabled with `--no-kernel-fusion`.

  Example usage:

  ```bash
  quark-quant-perf --model /path/to/model --framework vllm --target-gain 1.2 --kernel-fusion
  ```

- Added `--quantize-only`, which exports one fixed PTQ recipe without inference or evaluation.
- Added a local web UI for `quark-quant-perf` (`examples/torch/experimental/quant_perf/webui/`).

#### Speculative Decoding

**Note:** Speculative decoding is an experimental feature. Its Python APIs, recipes, CLI flags and measured performance may change in future releases.

- Added EAGLE-4 draft training on the TorchSpec backend. The pipeline trains the dense, single-layer EAGLE-4 draft (one sliding-window attention layer, three tapped target hidden states fused through `fc`, the full vocabulary) and exports it in the native EAGLE-4 layout to `release/draft_hf`. Two runner profiles are provided: `qwen3_5_4b_quick_start` (`recipes/eagle4_qwen3_5_4b.yaml`) as the small entry point for `Qwen/Qwen3.5-4B`, and `qwen3_8_27b_best_recipe` (`recipes/eagle4_qwen3_8_27b.yaml`) for `Qwen/Qwen3.8-27B`. vLLM's `eagle3` method cannot load an EAGLE-4 draft, so the run skips the vLLM benchmark phase. See the "EAGLE-4 Quick Start for Qwen3.5-4B" and "EAGLE-4 Best Recipe for Qwen3.8-27B" guides.
  Example usage:

  ```bash
  python3 -m quark.experimental.speculative_decoding.setup \
    --base_model Qwen/Qwen3.5-4B --runner-profile qwen3_5_4b_quick_start
  python3 -m quark.experimental.speculative_decoding.run --config recipes/eagle4_qwen3_5_4b.yaml
  ```

- Added an optional second EAGLE-4 stage: a low-rank candidate head, initialized from a truncated SVD of the dense head and trained by Quark on cached target hidden states, that shortlists candidate tokens for the unchanged dense head. Enable it with `candidate_head.enabled: true` in the recipe (or `STAGE2=1` with `run.sh`); it writes `release/draft_hf_stage2`, adds a held-out evaluation to `report.json`, and leaves `release/draft_hf` unchanged.
- The speculative decoding `setup` CLI gained `--runner-profile`, which prepares the dependencies of a named runner profile. A profile that pins its own TorchSpec revision, as the EAGLE-4 profiles do, defaults `--torchspec-commit` to that revision and `--cache-dir` to `~/.cache/amd-quark/eagle4`, so it never moves the TorchSpec checkout the EAGLE-3 profiles use. The Qwen3.8-27B profile moved from `eagle3/` to `eagle4/qwen3_8_27b_best_recipe`; its previous name, `qwen3_8_27b_eagle4`, still works.
- Added `eagle4/qwen3_8_27b_best_recipe/specbench/run_specbench.sh`, which serves one EAGLE-4 draft with SGLang and measures accepted length and throughput on Spec-Bench (480 questions, both MT-Bench turns).
- TorchSpec runs that resume from a checkpoint now restore the AdamW moments and step counter (`QSD_SITECUSTOMIZE=1`); the pinned TorchSpec revision dropped them and still reported the optimizer as loaded.
- Added DFlash2 draft training on the TorchSpec backend for a local BF16 Qwen3-4B target: `recipes/dflash2_qwen3_4b.yaml` trains a cold-start block draft for vLLM's `dflash` method at K=7 through data generation, controls, and training for `training.n_epoch` epochs over the whole data pool; export and evaluation are separate commands on the trained run. Evaluation runs on Spec-Bench by default and the suite is selectable with `gate.suite`; acceptance length is reported without a pass/fail threshold.
  Example usage:

  ```bash
  python3 -m quark.experimental.speculative_decoding.setup --method dflash2 --base_model <QWEN3_4B_DIR>
  python3 -m quark.experimental.speculative_decoding.run \
    --config recipes/dflash2_qwen3_4b.yaml --base_model <QWEN3_4B_DIR> \
    training.output_dir=<RUN_ROOT> training.n_epoch=2
  ```

- Added DSpark draft training on the TorchSpec backend for a local BF16 Qwen3-4B target: `recipes/dspark_qwen3_4b.yaml` trains a cold-start block draft for vLLM's `dspark` method at K=7 and is evaluated against its own autoregressive baseline. `recipes/dspark_qwen3_8_27b_tulu3.yaml` applies it to the hybrid Qwen3.8-27B target on the whole Tulu 3 SFT mixture.
- Added a DFlash2 recipe for a local BF16 Qwen3.8-27B target: `recipes/dflash2_qwen3_8_27b.yaml` selects its target by pinned revision and reuses the Qwen3-4B pipeline.

#### Model Support

- Replaced the YOLO-NAS FX graph mode detection example, whose pre-trained weights are no longer downloadable, with an Ultralytics YOLO26 example (`examples/torch/vision/detection/yolo26/`). It covers INT8 power-of-2 PTQ, QAT, and batch-1 ONNX export, and needs no changes to third-party source code.
- Added a built-in `muse_spark` template for Muse-Spark-Open, so it no longer has to be registered by hand for quantization.
- Added a built-in `exaone` template and AWQ scaling map for EXAONE-3.5. The model's own modeling file is not modified. A compatibility dry-run failure is reported as a warning with the original exception, and quantization continues.
- Added a built-in `deepseek_v41` template for DeepSeek-V4.1.
- Added algorithm configurations: AWQ, GPTQ and Qronos for `glm5_next` (GLM-5.3-Flash), whose checkpoints are now loaded with `AutoModelForImageTextToText`; AutoSmoothQuant, GPTAQ and Qronos for `gemma4`; GPTAQ for `qwen3_5_moe`. The `gemma4` template now also excludes the `per_layer_input_gate` and `per_layer_projection` layers, which are too small for per-group quantization.
- Added a tutorial that replaces the large hashed n-gram embedding table of Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash with a small per-token table (`tutorials/torch/llm_ptq/per_token_table/`).

#### Bug Fixes

- NaN, ±Inf and values beyond the 64-bit integer range now saturate in Quark's `fake_quantize_per_tensor_affine` kernel (all round modes) as in PyTorch's `fake_quantize_per_tensor_affine`: NaN and -Inf to the lowest quantized value, +Inf to the highest. The kernel converted such values to an integer before clamping, which C++ leaves undefined: on ROCm, it mapped NaN to 0 in every round mode, and in round modes 3 and 8 mapped +Inf to the lowest value and -Inf to the highest. Finite inputs in range give the same results as before.
- `LLMTemplate.get_config()` returned a config whose `exclude`, `kv_cache_group` and (for `nvfp4`) `shared_scale_groups` held the template's own lists. Editing a returned config, e.g. `config.exclude.append(...)`, therefore changed the template, and every later `get_config()` for that model type in the same process: it then excluded more layers than asked for, quantizing less. It now returns copies.
- The TQT backward on GPU returned wrong gradients, so `TQTObserver` thresholds were trained in the wrong direction and TQT QAT could diverge, for example `examples/torch/vision/quantize.py --qat --tqt` on MobileNet-V2. It decided whether a value was clipped from its gradient rather than from `round(x / scale)`, used the lower bound for values clipped at the upper bound, and rounded ties up while the forward rounds half to even. The backward now matches the CPU path, and both round half to even (the CPU path rounded negative ties up). On GPU, it also reads non-contiguous inputs correctly, no longer writes into the incoming gradient, and raises an error for non-float32 inputs instead of reading them as float32.
- Quantizing a compressed-tensors checkpoint with a scheme that shares observers between parallel layers (for example `nvfp4` on Kimi-K2.6) no longer fails with `ValueError: Attempted to offload a module twice` on `compressed-tensors>=0.19`. Quark now converts the loaded model to compressed-tensors offloading before observers are shared, and releases the original tensors of pre-quantized modules with `del` instead of assigning `None`, which compressed-tensors offloaded modules reject. This also fixes RTN quantization of compressed-tensors checkpoints loaded across several devices (`--multi_gpu`, `--multi_device`), which failed on `compressed-tensors>=0.19` with any scheme. Algorithms that update weights through accelerate's offload hooks (for example GPTQ, AWQ) are not covered by this fix: the conversion above drops `_hf_hook`, which those algorithms still read directly, so `--multi_device`/`--multi_gpu` with compressed-tensors and one of these algorithms remains untested and is not claimed to work here.
- `import quark.torch` and non-LLM quantization work again without `transformers` installed, as the peer-dependency contract intends. Four modules used `transformers` at import time (an unconditional import, annotations evaluated at import, and a DBRX replacement class registered at import); they now use it only when an LLM feature needs it. Likewise, `safetensors` (an optional dependency) is now imported only when a checkpoint is read, so `import quark.torch` works without it too.
- The universal wheel (`py3-none-any`, what PyPI ships) now builds its kernels on Windows with a ROCm build of PyTorch. The build failed with `'cuda.h' file not found` because PyTorch's hipify skipped every source on Windows. On Windows ROCm, Quark now:
  - **patches PyTorch's hipify** with the upstream Windows fixes [pytorch/pytorch#194641](https://github.com/pytorch/pytorch/pull/194641) and [#199665](https://github.com/pytorch/pytorch/pull/199665), on PyTorch 2.9.0 to 2.15.x; PyTorch 2.16 is expected to ship them. Before its first kernel build, Quark replaces `torch.utils.hipify.hipify_python.hipify` and `preprocessor` in the running process (nothing on disk changes), and only when their source is one of the PyTorch releases the patch was checked against; any other source is left as is, with a warning.
  - **uses the ROCm SDK installed with PyTorch** (`rocm[devel]`) while it builds its kernels: it sets `ROCM_HOME`, `ROCM_PATH`, `HIP_PATH` and `HIP_DEVICE_LIB_PATH` to it, overriding an older Windows HIP SDK's `HIP_PATH`. The previous values are restored after the build. Install it with `pip install "rocm[devel]==<your PyTorch's ROCm version>"` from the index you installed PyTorch from, then run `rocm-sdk init`; without it, Quark warns with that command.
  - **passes host flags that hipcc also accepts** (`-O2` rather than `/O2 /std:c++17`).

- `TQTObserver` now trains bfloat16 models, and float16 models on GPU. The threshold initialization failed on bfloat16 inputs with `TypeError: Got unsupported ScalarType BFloat16`. On GPU, the TQT kernels raised `RuntimeError: Unsupported input data type` for bfloat16 and read float16 inputs as float32, which gave wrong outputs and threshold gradients. The TQT forward and backward now run in float32 and return the input dtype, so bfloat16 and float16 give the same outputs and gradients as float32 for the same values.
- Setting `TQTObserver.log_threshold` raised `AttributeError: 'TQTObserver' object has no attribute 'bitwidth'`; it now sets the threshold of the given scale.
- `TQTObserver` raises a `ValueError` for unsigned dtypes. It quantizes on the signed grid `[-2^(b-1), 2^(b-1) - 1]`, so an unsigned dtype such as `Dtype.uint8` silently used half of its levels.
- Exporting a model with a quantized KV cache no longer drops `v_scale` for templates whose `kv_layers_name` scopes the text decoder with an inner wildcard (e.g. `"*language_model.*k_proj", "*language_model.*v_proj"`). Each `*` of a sibling pattern now takes what the same `*` of the first pattern matched.
- `import quark.torch` no longer fails when `compressed-tensors<0.19` is installed, as in vLLM images that pin an older version. Features that work on compressed-tensors checkpoints still require `compressed-tensors>=0.19` and now report a clear version error.
- Per-channel and per-group fake quantization with a float zero point (`zero_point_type="float32"`) now adds the zero point before rounding, as PyTorch and Quark's export do; it was added after. Integer zero points are unchanged.
- `export_gguf` no longer writes a Q4_1 code of -1 as 15: the codes are clamped before the `uint8` cast.
- `ptpc_fp8` now quantizes activations with one scale per token on every input layout (new `QTensorConfig.per_token`). Before, only `[1, seq, hidden]` inputs got one scale per token: batched inputs and the `[tokens, hidden]` inputs of MoE experts shared scales between tokens.
- With a float zero point (`zero_point_type="float32"`), the zero point of a signed asymmetric dtype no longer assumes an unsigned range, and safetensors export no longer truncates the calibrated zero point to an integer.
- `PerTensorPercentileObserver` computed both bounds near the data minimum in its asymmetric branch, and a per-channel `LSQObserver` with `ch_axis=0` initialized one scalar scale instead of one per channel.
- GPTQ no longer aborts the run when the Hessian factorization of a layer fails: it logs a warning and uses an identity inverse Hessian for that layer. Qronos no longer zeroes the weights of MoE experts that received no calibration tokens.
- `export_onnx` no longer fails with `ValueError: remove(x): x not in container` on a model whose `forward` reuses one module instance.
- Pre-quantized checkpoints: fixed the E8M0 scales of MXFP8 `FP8Linear` layers on export, `FP8Linear` layers that hold non-FP8 weights, and AWQ and GPTQ on pre-quantized weights. File-to-file quantization now keeps the `*.scale` tensors of non-Linear FP8 weights and lists excluded fused-MoE experts in the exported `config.json`.
- The per-block flow now streams the quantizer buffers of each decoder block with the block, and keeps static calibration statistics whose shape changes between forwards. `--multi_gpu auto` no longer caps the memory of each GPU, and when a model such as Qwen3.8-Flash-Next runs out of memory under it, the error recommends `--multi_gpu balanced`.
- `import quark.torch` no longer fails on PyTorch builds without the `DTensor` APIs.
- Depth pruning now keeps `hf_device_map` in sync with the pruned layers, which fixes a device mismatch on models spread over several GPUs.

### AMD Quark for ONNX

#### Breaking Changes

- Removed the function-style entry points to the built-in ONNX algorithms, which `quantize_static` no longer goes through: `apply_CLE`, `apply_SmoothQuant`, `apply_QuaRot`, `apply_pre_quant_algorithms`, `apply_BiasCorrection`, `apply_AutoMixedPrecision`, `apply_GPTQ` and `apply_post_quant_algorithms` of `quark.onnx.algorithm`, `apply_pre_process` and `apply_pre_quantization_algorithms` of `quark.onnx.preprocess`, `apply_post_process` and `apply_post_quantization_algorithms` of `quark.onnx.postprocess`, and `create_static_quantizer`, `create_dynamic_quantizer` and `create_matmul_nbits_quantizer` of `quark.onnx.quantizers`. Request the algorithms through `QConfig.algo_config` instead, and quantize with the `run_*_quantization` functions rather than a quantizer instance. The implementations they called (`cle_transforms`, `smooth_transforms`, `rotation_transforms`, `bias_correction`, `auto_mixprecision`, `fast_finetune`, `GptqProcessor`) are still exported from `quark.onnx.algorithm`, and `apply_FastFinetune`, which fine-tunes a model that is already quantized, is kept.

  Before (removed):

  ```python
  from quark.onnx.algorithm import apply_CLE

  float_model = apply_CLE(float_model, op_types_to_quantize=["Conv"], extra_options={"CLESteps": 1})
  ```

  After:

  ```python
  from quark.onnx import CLEConfig, Int8Spec, ModelQuantizer, QConfig, QLayerConfig, UInt8Spec

  config = QConfig(
      global_config=QLayerConfig(input_tensors=UInt8Spec(), weight=Int8Spec()),
      algo_config=[CLEConfig(cle_steps=1)],
  )
  ModelQuantizer(config).quantize_model(input_model_path, quantized_model_path, calib_data_reader)
  ```

- `quantize_static` no longer writes the settings it derives back into the caller's `extra_options` (for example the `FastFinetune` settings implied by `QuantizationPreference`, or `AddQDQPairToWeight`). A dict reused across several calls now starts each call from what the caller wrote.

#### New Features

- A contributed algorithm can now target the ONNX backend: subclass `QuarkAlgorithm` from `quark.common.algorithm` (which requires a `name`, a `config_class`, a `backend` and a `stage`), implement `apply`, and pass the class to `ALGORITHM_REGISTRY.register`. The registry is shared with the PyTorch backend and keyed by `(backend, name)`. Registered algorithms are configured through `QConfig.algo_config` alongside the built-in ones.
- The built-in ONNX algorithms now run through `ALGORITHM_REGISTRY`, the same way as contributed ones. They are registered as `legacy_cle`, `legacy_smooth_quant`, `legacy_quarot`, `legacy_gptq`, `legacy_bias_correction`, `legacy_auto_mixprecision` and `legacy_fast_finetune`, and run the same implementations, with the same options and in the same order as before, so quantized models are unchanged. An ONNX algorithm can declare `dependencies`, the names of the algorithms it must run after: each pass of `quantize_static` runs the algorithms a config requests, built-in or contributed, in an order their dependencies allow, and `ALGORITHM_REGISTRY.register` rejects dependencies that leave no valid order. An ONNX algorithm's `model` argument is now an `OnnxPipelineModel` in both passes, which carries the model with the float model, calibration ranges and settings the pipeline produced for it. See the "How to Add a New contrib Algorithm" guide.

  Example usage:

  ```python
  class MyPostQuantProcessor(QuarkAlgorithm):
      name = "mypostalgo"
      config_class = MyPostAlgoConfig
      backend = Backend.ONNX
      stage = AlgorithmStage.POST_QUANT
      # Runs after GPTQ and bias correction whenever the config requests them too.
      dependencies = ("legacy_gptq", "legacy_bias_correction")
  ```

- Added the `FP8` preset (`FP8_QCONFIG`) for FP8 + FP16 mixed precision: `Conv`, `ConvTranspose`, `Gemm` and `MatMul` are quantized to FP8 E4M3FN with per-channel weights, and the rest of the graph runs in FP16. It takes an ordinary FP32 model. Custom configurations can use the new `FP8E4M3FNSpec`. See the Ryzen AI-Specific Tutorials for an example on ResNet50.
- `VINT8_CONFIG` and `VINT8_QCONFIG` now fold the scalar attention-scaling `Div` into the upstream `MatMul` or `Gemm` projection, controlled by the new `FoldDivIntoMatMul` extra option (default `False`).
- Supported new BF16 rounding modes in `ExtendedQuantizeLinear`/`ExtendedDequantizeLinear` and `BFPQuantizeDequantize`.
- Introduced two new post-processing options for ONNX BFP16/MX4/MX6/MX9 quantization:
  - `RefineBF16RoundingMode` (controlled by `extra_options["RefineBF16RoundingMode"] = True`) adjusts the `convert_to_bfloat_before_bfp` and `convert_to_bfloat_with_rounding_mode` attributes on `BFPQuantizeDequantize` nodes surrounding compute nodes (`Conv`, `ConvTranspose`) to match the hardware's expectation.
  - `RemoveQDQConvSilu` (controlled by `extra_options["RemoveQDQConvSilu"] = True`) removes `BFPQuantizeDequantize` (or Q/DQ) nodes inserted inside the `Sigmoid` branch of a SiLU (`Mul(x, Sigmoid(x))`) activation that immediately follows a `Conv` or `ConvTranspose`.
- Added `OpTypeValidationMode`, a new `extra_options` key that validates operator type names in list-valued quantization config fields before quantization begins.
- Added the ShapeShifter pass `onnx_convert_fp32_to_fp16`, and an `upgrade_only` option for the `onnx_convert_opset_version` pass and the `convert_opset_version` tool that raises a model to a minimum opset without lowering it.
- Added the community ShapeShifter pass `onnx_convert_upsample_conv_to_subpixel_conv`, the ONNX counterpart of the FX subpixel convolution conversion. It rewrites a nearest ×2 `Resize` followed by a 3×3 `Conv` into a 2×2 `Conv` at the input resolution plus `DepthToSpace` and `Slice`, with up to about 55% fewer multiply-accumulate operations. Run it on the float model before quantization.

#### Agent Skills

- Added the `quark-onnx-accuracy-tuning` agent skill, which tunes an ONNX quantization against the user's own accuracy metric and target: it reproduces the float accuracy, searches configurations cheapest first with early stopping, and delivers the tuned model with a script that reproduces it.

#### The embedded_quant Workflow

- Added a new workflow embedded_quant for embedded quantization and enabled MX6 Deep Quantization. The example now accepts `--mx6_quant` through fine-tuning and ONNX export, with a regression test covering inference of the exported BFP model.

#### Bug Fixes

- On Windows, Quark's ONNX custom ops failed whenever they were compiled on first import rather than shipped pre-built, which is always the case with the `py3-none-any` wheel PyPI ships for 0.12 and 0.13 (with PyTorch 2.10 or later). Registering them in an ONNX Runtime session raised a `RuntimeError` saying the "Stable-ABI ONNX custom ops library [was] not found", because Quark looked for a `.dll` where PyTorch builds a `.pyd`. Quark now looks for the file PyTorch builds.
- Fixed edge cases in the ONNX graph passes: cross-layer equalization now skips a node pair whose weight lookup is empty (not only `None`), `get_clip_min_max` returns a scalar for a size-1 `Clip` bound, and `skip_node_with_inf_tensor` handles an `inf`/`-inf` initializer that no node consumes.
- `PathDataReader` now reliably casts calibration data to the model input dtype, which a dtype identity check could previously skip.
- Quantization-position refinement now writes the new scale to the correct node of a `QuantizeLinear`/`DequantizeLinear` pair.
- The `FuseL2Norm` optimization no longer fuses graphs that only partially match its pattern.
- NaN, ±Inf and values beyond the 64-bit integer range now saturate in the `ExtendedQuantizeLinear` custom op, on CPU and GPU, as in ONNX Runtime's `QuantizeLinear`: NaN and -Inf to the lowest quantized value, +Inf to the highest. The op converted such values to an integer before clamping, which C++ leaves undefined: on CPU (x86), it mapped +Inf to the lowest value, and on NVIDIA GPUs it saturated at the int32 range, so `uint32` outputs above 2³¹ were wrong. Finite inputs in range give the same results as before.

## Release 0.13

AMD Quark 0.13 supports Python 3.11-3.13, is tested against PyTorch 2.12.1 and 2.13.0, and ONNXRuntime 1.27.0 and 1.28.0, and is compatible with upstream `transformers==4.57.6` and `transformers==5.15`.

### AMD Quark for PyTorch

#### Mixed-Precision Search, Export, and Quant-Perf

This release improves mixed-precision search and export and introduces Quant-Perf for managed quantization and accuracy validation.

**Note:** Mixed-precision search and the Quant-Perf workflow are experimental features. Their Python APIs and CLI options may change in future releases.

Key updates:

- New Quant-Perf workflow (`quark-quant-perf`) for mixed-precision search quantization, with exported-checkpoint accuracy validation and optional throughput benchmarking and performance optimization.
- Hardware-aware mixed-precision search guided by operator-level Roofline estimates to select configurations within a user-defined accuracy budget.
- Finer module-level search for dense layers and routed MoE experts, with shared-expert handling and source-aware filtering for pre-quantized models.
- Low-memory file-to-file export for calibration-free mixed-precision configurations, without loading the full model for export.
- Improved vLLM compatibility for MoE and pre-quantized models, avoiding redundant re-quantization when source and target formats match.
- Resumable sessions, runtime recovery support, live progress, and structured reports for long-running quantization workflows.

#### Breaking Changes

- `QConfig.exclude` patterns are no longer expanded implicitly. Previously, an entry that did not end in `.*` was silently duplicated as `[entry, entry + ".*"]`, so excluding a parent module also excluded everything under it. Patterns are now matched verbatim with `fnmatch` against the full module name: `exclude=["*.mlp.gate"]` excludes only the `gate` module itself, and quantizable children such as `*.mlp.gate.wg` are quantized. To keep the old behavior, list the descendant pattern explicitly:

  ```python
  QConfig(global_quant_config=..., exclude=["*.mlp.gate", "*.mlp.gate.*"])
  ```

  This also removes the `x` / `x.*` pairs that the expansion used to write into the exported `config.json` `exclude` list.

- Moved the experimental mixed-precision and vLLM plugin modules to `quark.experimental.torch.mix_precision` and `quark.experimental.torch.plugin`. Update imports from `quark.experimental.torch.llm.mix_precision` and `quark.experimental.plugin`, respectively.

#### New Features

- Added optional multi-GPU parallelism to file-to-file quantization. The existing `device` parameter of `ModelQuantizer.direct_quantize_checkpoint` and `quantize_model_per_safetensor` now also accepts a list of devices (for example `device=["cuda:0", "cuda:1"]`), and `quantize_quark.py` enables it via the existing `--multi_gpu` flag (uses all visible GPUs). When a device list is given, safetensors shards are distributed across the listed devices and processed in parallel, one worker process per device. Passing a single device is unchanged, so existing behavior is preserved. Note: multi-device quantization of FP8 source models is not yet supported.
- Added quantization support for the `qwen4_exp` architecture (`Qwen3.8-Flash-Next`), covering AWQ, AutoSmoothQuant, GPTQ, GPTAQ and Qronos. Both `model_type` spellings are registered: file-to-file mode reads the top-level `qwen4_exp`, while live model loading resolves the nested text config to `qwen4_exp_text`. Quantization targets the MoE experts, routed and shared; attention, the routers and the multimodal, MTP and PLE components stay excluded.

  ```bash
  quark-cli torch-llm-ptq --model_dir $MODEL_DIR --output_dir $OUTPUT_DIR \
      --quant_scheme uint4_wo_128 --quant_algo awq
  ```

- Added `qwen3_5` GPTAQ and AutoSmoothQuant configurations, completing its algorithm coverage alongside the existing AWQ, GPTQ, Qronos and SmoothQuant entries.
- Added the `QuantFlow.per_block` execution flow and the `quantize_quark.py --quant_flow per_block` CLI option for large-model activation calibration. This flow keeps the model on CPU, performs weight calibration there, and streams decoder blocks to the accelerator for activation calibration. `--gpu_resident_blocks` can keep selected leading decoder blocks on GPU to trade memory for fewer transfers.
- Added AutoRound post-training quantization support for LLMs. AutoRound optimizes weight rounding with calibration data and supports INT4/UINT4 weight-only, MXFP4 weight-only, and MXFP4 weight-plus-activation quantization.
- Added the `torch-llm-ptq --template_file` option to register a custom LLM template from JSON. This enables CLI quantization of models whose Hugging Face `model_type` does not have a built-in template, including custom per-algorithm configurations.

  ```bash
  quark-cli torch-llm-ptq --model_dir $MODEL_DIR --output_dir $OUTPUT_DIR \
      --template_file my_template.json --quant_scheme fp8 --quant_algo awq
  ```

- Added the experimental `quark.experimental.torch.quant_perf` pipeline and
  `quark-quant-perf` CLI for managed quantization, exported-checkpoint accuracy
  validation, optional throughput benchmarking, and optional trace-guided
  kernel optimization. Its common Python dependencies are available through
  the `quant_perf` optional dependency group; accelerator-specific vLLM,
  AITER, and optional optimization tools are installed separately as
  documented in the module README.
- Added the [MINCE](https://arxiv.org/abs/2606.22826) evaluation subsetting
  evaluation subsetting to `quark.contrib` via the `quark.contrib.mince`
  pipeline. MINCE creates reproducible, smaller evaluation subsets while maintaining accuracy comparable to the full dataset, reducing evaluation time and supporting reuse across Quark-quantized model variants.

- Fixed RMSNorm fusion for architectures that parameterize the norm as `normalize(x) * (1.0 + weight)` (Qwen3.5, Gemma family, Muse-Glimmer). Only `weight` was folded into the following linear layers instead of the full `1.0 + weight`, degrading accuracy with offline rotation, which fuses normalization before rotation. Fusion now folds `weight + c` and resets the norm to `1.0 - c`, consistently with AWQ / SmoothQuant scale folding.

- Extended file-to-file quantization to support Hadamard rotation (online R1, R2, R4) via `RotationConfig`. Combined with `layer_quant_config` / `exclude`, this enables mixed quantization of large MoE models such as Qwen3.5-397B-A17B in a single pass — rotation plus MXFP4 on the outlier-prone attention projections, plain MXFP4 on the routed experts that provide most of the memory savings. Rotation modes the model-free flow cannot reconstruct (trainable/SpinQuant, offline R1, R3, random rotations) raise an actionable error instead of producing wrong weights.

- Added a [Composed Quantization tutorial](https://quark.docs.amd.com/latest/pytorch/tutorial_composed_quantization.html) for combining Rotation, AutoSmoothQuant, and GPTQ in one pass. The three algorithms address different sources of low-bit error, so they compose; the tutorial covers the `Rotation → ASQ → GPTQ` ordering and a runnable configuration.
- Added packed MXFP4 support for Wan2.2 text-to-video transformers (Wan2.2-T2V-A14B and Wan2.2-TI2V-5B) with three native inference modes: **w4a4 RTN**, **w4a8 RTN**, and **w4a8 SVDQuant**. Export, reload, native FlyDSL / aiter usage, and VBench results are in `examples/torch/diffusers/wan2.2_mxfp4/README.md` and Example 6 of `examples/torch/diffusers/example_quark_torch_diffusers.rst`.

#### Model Support

Supported out-of-box model architectures added in this release:

- Gemma4-E2B-it, Gemma4-E4B-it, Gemma4-12B-it, Gemma4-26B-A4B-it, Gemma4-31B-it
- GLM-5.3-Flash
- Hunyuan-0.5B-Instruct, Hunyuan-1.8B-Instruct, Hunyuan-4B-Instruct, Hunyuan-7B-Instruct, HY-MT1.5-1.8B, HY-MT1.5-7B
- Kimi-K3
- LFM2-2.6B, LFM2-2.6B-Exp, LFM2.5-1.2B-Instruct, LFM2.5-1.2B-Thinking, LFM2.5-350M
- Muse-Glimmer-30B
- Qwen3.5-0.8B, Qwen3.5-2B, Qwen3.5-4B
- Qwen3.8-Flash-Next
- Wan2.2-TI2V-5B, Wan2.2-T2V-A14B (MXFP4 w4a4 RTN, w4a8 RTN, w4a8 SVDQuant)

#### Speculative Decoding

- Added experimental speculative decoding support through `quark.experimental.speculative_decoding`, including an EAGLE-3 workflow for creating and evaluating draft models. The workflow provides on-policy data generation, draft-model training, export in vLLM-compatible `LlamaForCausalLMEagle3` format, and evaluation utilities for served acceptance length and throughput. It also includes a configuration-driven `setup` / `run` CLI, a validated Qwen3-8B quick-start workflow for AMD Instinct/ROCm, and a large-model recipe template based on `amd/MiniMax-M3-MXFP4`.

  **Note:** Speculative decoding is an experimental feature. Its Python APIs, recipes, CLI flags, execution backends, and measured performance may change in future releases. Validate performance with your own model, workload, and serving environment.

#### Quark Agent Skills

- Expanded Quark Agent Skills beyond Claude Code to Cursor and Codex, added the bundled `quark-skills` installer, and packaged self-contained skills for installation, PyTorch PTQ.

### Quark Shapeshifter

- **Security (CWE-502) / behavior change:** `PytorchModelConfig.weights_only` now defaults to `True`, matching PyTorch 2.6+'s secure default that refuses to unpickle arbitrary objects, and the legacy top-level config format no longer forces `weights_only=False`. Previously Shapeshifter always loaded PyTorch model files with `weights_only=False`, which executes arbitrary code on load and exposed a deserialization-of-untrusted-data vulnerability. Loading a full `nn.Module` (as Shapeshifter's PyTorch passes require) now needs an explicit opt-in: set `weights_only: false` in `input_model_config` (or `weights_only=False` on `PytorchModelConfig`) — only do so for model files you trust. When a load fails under the safe default, Shapeshifter raises a `ValueError` explaining how to opt in.

  Before (implicitly unsafe):

  ```yaml
  input_model_config:
    model_type: pytorch
    input_model_path: /path/to/model.pt
  passes:
    pytorch_remove_dropout: {}
  output_model_path: /path/to/output.pt
  ```

  After (explicit opt-in required to load full nn.Module objects):

  ```yaml
  input_model_config:
    model_type: pytorch
    input_model_path: /path/to/model.pt
    weights_only: false  # runs pickle on load; only for trusted files
  passes:
    pytorch_remove_dropout: {}
  output_model_path: /path/to/output.pt
  ```

### AMD Quark for ONNX

#### Release Highlights

This release delivers a fully redesigned Automatic Mixed Precision (AMP) pipeline. Starting from a uniformly quantized baseline, AMP automatically identifies which layers or subgraphs benefit most from a precision change and applies upgrades or downgrades where they matter, guided by a configurable accuracy metric. It runs in two phases: sensitivity analysis ranks every candidate by how much a precision switch closes the gap to the float model, then a greedy mixing executor walks the ranked list and stops as soon as the accuracy threshold is met. The improved automatic mixed precision can be used together with manual mixed precision to achieve more diverse precision settings.

#### Breaking Changes

- **The Automatic Mixed Precision and `AutoMixprecisionConfig` API redesigned**
  The Automatic Mixed Precision (AMP) and its configuration class have been fully redesigned in this release. There is no backward compatibility and no automatic migration path: all existing `AutoMixprecisionConfig` call sites must be updated manually before upgrading to 0.13.

  - **Supports more precision formats and multiple precision targets**
    The `target_layer_config` previously accepted only a single `QLayerConfig` and was limited in practice to integer data types. It now accepts three forms and supports the full range of Quark ONNX precision specs, including bfloat16, float16, BFP(block floating-point), microexponents, and microscaling formats:

    - A plain `QLayerConfig` — applied uniformly to every candidate (the most common form; a plain `QLayerConfig` from 0.12 continues to work here).
    - A `dict[QLayerConfig, list[str]]` — maps each precision config to a specific list of candidate node names, allowing different layers to be promoted to different precisions in a single AMP run. One entry may map to `[]` to serve as the global fallback for any node not listed elsewhere.
    - A `list[QLayerConfig]` — multi-target mode where sensitivity analysis scores every config in the list against every candidate and automatically selects the precision that yields the smallest distance from float for each layer.

  - **Supports subgraph-level mixed precision**
    The new `subgraph_json` parameter accepts a path to a JSON file that groups model nodes into named functional blocks (e.g. backbone stages, detection heads, self-attention sublayers, FFN blocks). When provided, sensitivity scoring and precision promotion operate on entire subgraphs as a unit rather than individual ops, producing more semantically coherent mixed-precision models.

  - **Improved sensitivity analysis**

    - `sensitivity_cache_file` (new) — path to a JSON file where per-candidate sensitivity scores are persisted after the first run. Subsequent runs with the same path load the cache and skip re-analysis entirely, making iterative threshold tuning much faster. The cache is automatically invalidated when the model topology or the AMP configuration (target op types, layer filters, target config) changes. The cache file is human-editable: individual candidates can be disabled or reordered before the mixing step is re-run.
    - `worker_num` (new, default `1`) — number of parallel workers for sensitivity analysis. Each worker scores one candidate independently using a thread-based backend, reducing wall-clock time proportionally to the number of available CPU cores.

  - **Flexible metric design**

    - `metric_default` (new, default `"l2"`) — selects the built-in distance metric when no custom function is provided. Available options: `"l2"` (mean L2 norm of element-wise differences), `"kl"` (mean KL divergence), `"cosine"` (mean cosine distance), `"sqnr"` (mean negative SQNR in dB — use a negative `metric_threshold`, e.g. `-30`), `"psnr"` (mean negative PSNR in dB).
    - `metric_distance_fn` — a callable `(float_output, quant_output) -> float` where a lower value indicates the quantized output is closer to float. Takes priority over `metric_default` when provided.
    - `metric_evaluate_fn` — a callable `(model_output) -> float` where a higher value is better (e.g. top-1 accuracy). Internally converted to a distance by subtracting the quantized score from the float score. Takes priority over `metric_default` when provided. Mutually exclusive with `metric_distance_fn`.
    - `metric_threshold` default changed from `0.5` to `0`, and its type is now `float | None` (previously `float`). `0` promotes all candidates unconditionally; `None` runs sensitivity analysis only and skips mixing entirely. Pass `metric_threshold=0.5` explicitly to restore the old behaviour.

#### New Features

- Exposed a standalone API for finetuning models that have already been quantized.
- Added a new extra option `QuantizationPreference` that automatically adjusts advanced options toward one of the goals "accuracy", "speed" and "resource_efficiency".
- Added stem equalization to Cross-Layer Equalization (CLE), covering the stem convolution followed by a BatchNorm fan-out that pairwise Conv->Conv equalization skips. Enabled automatically with `include_cle`.
- Added support for the standard FP8 data types `FLOAT8E4M3FN` and `FLOAT8E5M2`, which use the native `QuantizeLinear` / `DequantizeLinear` operators instead of a custom operator. Models below opset 21 are converted automatically before Q/DQ insertion.

#### Enhancements

- Enhanced [Quark ShapeShifter](https://quark.docs.amd.com/latest/quark_shapeshifter.html) integration: a new `ShapeShifterYaml` extra option drives both preprocessing and postprocessing graph transformations from a single YAML file via its `preprocess_passes` and `postprocess_passes` groups; a new postprocessing pass `onnx_constrain_per_channel_weight_scale` bounds the ratio between the largest and smallest per-channel weight scales of `Conv`, `ConvTranspose`, and `Gemm` nodes.
- Sped up `LayerWisePercentile` calibration and reduced its peak memory by selecting percentiles from the calibration histogram in a single pass, removing the second inference pass.

#### Bug Fixes

- Fixed Cross-Layer Equalization failing on `Gemm` nodes whose `transB` attribute is not at the expected position.
- Fixed several latent bugs in the ONNX backend.

#### Deprecations

- The `PreprocessYAML` extra option is deprecated in favor of `ShapeShifterYaml` and will be removed in a future release.

## Release 0.12

AMD Quark 0.12 supports Python 3.11-3.13, is tested against PyTorch 2.10 and 2.11, ONNXRuntime 1.23.2, 1.24.2, and 1.25.1, and is compatible with upstream `transformers==4.57.6` and `transformers==5.2`. It bumps the minimum required `numpy` to `>= 2.0` across both PyTorch and ONNX flows, and supports `onnx` version `>=1.21.0,<=1.22.0`.

Note: `0.12.post1` is a packaging-only re-release identical to `0.12` (the original `0.12` wheel was removed from the index and its filename cannot be reused). No functional changes.

As of this release, Quark provides **Pre-built wheels** for various environments, available on the **AMD package index** for PyTorch 2.10+ (CPU, CUDA 12.8, ROCm 7.1, ROCm 7.2; Linux/Windows; Python 3.11–3.13). They ship pre-compiled C++ extensions, so no C++ compiler is needed and the first `import quark` no longer triggers a one-time kernel/custom-op build. To fetch a pre-built wheel, point `pip` at the matching index:

  ```bash
  pip install amd-quark --extra-index-url https://pypi.amd.com/quark/cpu/simple    # CPU
  pip install amd-quark --extra-index-url https://pypi.amd.com/quark/cu128/simple  # CUDA 12.8
  pip install amd-quark --extra-index-url https://pypi.amd.com/quark/rocm71/simple # ROCm 7.1 (Linux only)
  pip install amd-quark --extra-index-url https://pypi.amd.com/quark/rocm72/simple # ROCm 7.2 (Linux only)
  ```

### AMD Quark for PyTorch

#### Release Highlights

This release expands quantization format coverage, adds native diffusion model support, and brings Quark's quantization flow into vLLM for online inference.

Key updates:

- New FP4 quantization formats: NVFP4, AMDFP4, and global-scale variants.
- SVDQuant for low-bit quantization of diffusion models and LLMs with low-rank error correction.
- Native Hugging Face Diffusers integration for saving and reloading quantized diffusion models.
- vLLM online quantization support at model load time.
- Added PyTorch-focused Claude Code agent skills for end-to-end PTQ, evaluation, export, and debugging.

#### New Features

- Support for NVFP4 quantization (scheme: `nvfp4`).
- Support for FP4 quantization with E5M3 per-block scales, called AMDFP4 quantization (`amdfp4`, `amdfp4_g32`).
- Support for FP4 quantization with E5M3 per-block scales and a global FP32 scale (schemes: `amdfp4_global16`, `amdfp4_global32`).
- Support for native inference for xDiT and Diffusers workflows.
- Pre-quantized layers excluded from quantization (`FP8Linear`, compressed-tensors, HF-dequantized MXFP4) are now preserved in their original format on export instead of being dequantized to bf16/fp16.
- Support for `compressed-tensors==0.15` in PyTorch export/import and file-to-file quantization flows.
- Added **SVDQuant** support (`quark.torch.algorithm.svdquant`, via `SVDQuantConfig`), from [SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models](https://arxiv.org/abs/2411.05007). Pairs SmoothQuant-style smoothing with a high-precision low-rank correction branch for INT4 / MXFP4 / NVFP4 weight quantization (optionally with 4-bit activations), applicable to both diffusion models and LLMs. Native ROCm inference is supported via `quark.torch.enable_native_inference`.
- Added **Hugging Face Diffusers integration**: importing `quark.integrations.diffusers` self-registers Quark into the diffusers quantizer registry, enabling quantized diffusion models to be saved and reloaded via the standard `save_pretrained` / `from_pretrained` APIs. Supports on-the-fly quantization, calibration utilities (`quark.torch.utils.diffusers.get_calib_dataloader`), and works with round-to-nearest, SmoothQuant, and SVDQuant.

#### Model Support

Supported out-of-box model architectures:

- DeepSeek-V4-Pro, DeepSeek-V4-Flash
- GLM-5, GLM-5.1, GLM-5.2
- Kimi-K2.5, Kimi-K2.6 ([Reference](https://quark.docs.amd.com/latest/pytorch/quantizing_large_models.html))
- MiniMax-M2.5, MiniMax-M2.7, MiniMax-M3
- Qwen3.5-397B-A17B, Qwen3.5-35B-A3B

#### Agent Skills

Added a Claude Code skill suite for the PyTorch flow, auto-discovered from `.claude/skills/` and routed by file type (HuggingFace / safetensors / PyTorch checkpoints → Torch skills, never silently mixed with the ONNX flow):

- `quark-torch-ptq` — end-to-end PTQ pipeline for HF / safetensors models (FP8, INT4, MXFP4, etc.), stopping at the quantized output.
- `quark-torch-llm-ptq-eval` — PTQ plus validation and perplexity evaluation in one flow.
- `quark-torch-llm-eval` — end-to-end LLM accuracy evaluation via vLLM / SGLang / ATOM serving and lm-eval / lighteval / evalscope benchmarks (e.g. GSM8K, MMLU, AIME, GPQA).
- `quark-torch-result-validator` — validates HuggingFace safetensors output via four checks: auxiliary file alignment, excluded tensor MD5 byte-identity, `config.json` deep comparison, and safetensors header pattern/dtype summary.
- `quark-torch-file2file-quantization` — file-to-file quantization for ultra-large models.
- `quark-torch-model-intake` — inspects a model and assesses quantization support.
- `quark-torch-export` — exports quantized models (e.g. GGUF, ONNX).
- `quark-torch-install` / `quark-torch-debug` — set up the matching PyTorch build and diagnose failed PTQ runs.

The backend-neutral `quark-env-preflight` and `quark-install` skills apply to both the Torch and ONNX flows.

#### vLLM Online Quantization

Added `quark.online_quantization.vllm` (tested against vLLM 0.21), bringing Quark's powerful online quantization flow into vLLM at load time. It extends vLLM's built-in online quantization and is designed to map Quark online quantization configs rather than being limited to a fixed list of schemes. The current release supports three schemes: per-channel FP8 (`ptpc_fp8`), MXFP4 (`mxfp4`), and a mixed linear-FP8/MoE-MXFP4 scheme (`linear_ptpc_fp8_moe_mxfp4`). It also supports re-quantizing offline-quantized checkpoints (e.g., DeepSeek-R1 FP8 block-scale) to a different online scheme at load time. Online versions of more Quark quantization algorithms are planned for future updates. See [the runnable example](../../examples/online_quantization/vllm_online_quantization.py).

#### Bug fixes and minor improvements

- Fixed MXFP4 dequantization kernel failures for large tensor shapes.
- Fixed E5M3 Triton kernel dispatch on the correct device in a multi-device setting.
- Fixed `LLMTemplate` validation to raise a clear error when a required algorithm configuration is missing.
- Fixed a bug where MOE calibration diagnostics did not warn when static activation quantizers were not receiving calibration tokens.
- Fixed AWQ scaling for Qwen3.5-style RMSNorm.

### AMD Quark for ONNX

#### Release Highlights

This release focuses on making ONNX quantization faster, lighter, easier to resume, and more compatible with downstream deployment tools.

Key updates:

- Faster calibration with lower memory and disk usage.
- Better FastFinetune reliability and resume support.
- Improved Q/DQ (Quantize/DeQuantize) quantization behavior for mixed-precision models.
- Quark ONNX Adapter is now renamed to Quark Shapeshifter.
- Added ONNX-focused agent skills to guide installation, quantization, debugging, and validation.

#### New Features

- Added additional quantization node pairs at mixed-precision tensor boundaries to simulate node-wise quantization in QDQ format.
- Added support for excluding specific nodes' outputs from quantization via the new extra option `NodesToExcludeOutputQuantization`.
- Refined the block axis of BFP and MX to ensure it is always on the reduction dimension in matrix multiplication operations.

#### Enhancements

Enhancements for calibration:

- Added Selective Calibration Propagation (SCP) via the `CalibPassthroughOpTypes` extra option. Distribution-preserving operators (e.g., `Reshape`, `Transpose`, `Gather`) are skipped during calibration, reducing calibration time and memory.
- Reduced the peak memory of `MinMax` and `NonOverflow` calibration methods by disabling the CPU memory arena (only available for the CPU Execution Provider).
- Reduced the peak memory of `Percentile`, `Entropy`, and `Distribution` calibration methods by removing references to outputs during session runs.
- Reduced the peak memory of `LayerwisePercentile` calibration method by processing activation tensors in chunks rather than accumulating them in full. A new option, `CalibOptimizeDisk` (True by default), has been introduced for this method. It processes activations on the fly so they are never written to disk or held in memory, eliminating disk usage with a small runtime overhead.
- Reduced the disk usage of `MinMSE` calibration method (`All` mode) by replacing raw data accumulation with a fixed-size per-tensor histogram built online as each inference batch arrives.

Enhancements for fast fine-tuning:

- Skipped layers with dynamic weights during fine-tuning because they have no static weights to tune.
- Added support for inferring kernel size from weights when the `kernel_shape` attribute is absent from `Conv` nodes during fine-tuning.

Other important enhancements:

- Added support for converting float16 subgraphs to float32 with Cast nodes at the subgraph boundaries to ensure the converted model is runnable.
- Enabled the `ForceQuantizeNoInputCheck` option by default in built-in configurations to ensure op types like `Resize`, `Transpose` can be quantized even when their inputs are not quantized.
- Extended `SaveAndRestore` to cover FastFinetune checkpointing. Calibration ranges, the intermediate quantized model, and selected layer indices are persisted to a `.json` file and automatically reloaded on resume, avoiding redundant calibration passes.
- Added `FillAllValueInfo` option to post-processing. When set to `True`, missing `graph.value_info` entries are populated for all intermediate tensors (activations, weights, biases) using one ORT inference pass, which is required by many downstream compilers to infer tensor shapes. The default is `False`.
- Improved the parameter summary printed by `ModelQuantizer` on the `QConfig` path: it now shows the effective options actually used for quantization (grouped by category) and flags any user-set options that do not apply to the selected quantizer, making it easier to spot incorrect settings.

#### Quark Shapeshifter

The former Quark ONNX Adapter has been renamed as Quark Shapeshifter, and the `quark-cli onnx-adapter` command is deprecated and will be removed in a future release. Please use `quark-cli shapeshifter` instead. Both commands are functionally identical during this release to provide backward compatibility.

- Added support for Quark ONNX post-processing workflows, including Q/DQ cleanup, scale alignment, bfloat16 adaptation, and XINT8/NPU simulation.
- Added support for Quark Torch workflows through PyTorch model transformation passes, including dropout removal and model tracing.
- Added automatic pass discovery and registration for official passes in `quark/shapeshifter/passes/` and optional community passes in `quark/contrib/shapeshifter_community_passes/`. Shapeshifter validates pass types so that each workflow contains either ONNX passes or PyTorch passes, but not both.

#### Agent Skills

Introduced a Claude Code skill suite for the ONNX flow, auto-discovered from `.claude/skills/` and routed by file type (`.onnx` inputs → ONNX skills, never silently mixed with the Torch flow):

- `quark-onnx-install` — installs and verifies the correct `onnxruntime` / `onnxruntime-gpu` / ROCm build and matching `onnx` package for the user's accelerator before any quantization step.
- `quark-onnx-model-intake` — inspects a `.onnx` model (opset / IR version, I/O shapes and dtypes, op-type histogram, quantizable-op count, >2 GB external-data check) and assesses compatibility with CPU / CUDA / ROCm / AMD NPU CNN / AMD NPU Transformer targets.
- `quark-onnx-ptq` — end-to-end ONNX PTQ workflow for `.onnx` inputs (with optional sibling `.onnx_data`): intake, quantization planning, calibration-script generation, manifest, and confirmed execution for schemes such as XINT8, A8W8, BFP16, MXFP*, and weights-only INT4 for ONNX LLMs.
- `quark-onnx-autosearch-pro` — drives `quark.onnx.AutoSearchPro` (Optuna-based hyperparameter search) to find the best activation / weight spec, calibration method, CLE, AdaRound / AdaQuant, and FastFinetune params, including built-in `ADVANCED_SEARCH`, `XINT8_SEARCH`, `A8W8_SEARCH`, and `A16W8_SEARCH` presets.
- `quark-onnx-debug` — diagnoses failed installation, calibration, quantization, custom-op compilation, or export attempts, including ORT execution-provider mismatches, silent CPU fallback, calibration OOM, `BFPQuantizeDequantize` / `MXQuantizeDequantize` / `Extended*` custom-op load failures, >2 GB external-data issues, and AdaRound / GPTQ ONNX / QuaRot divergence.
- `quark-onnx-result-validator` — post-quantization inspection of `model.onnx` (and `model.onnx_data`) via four lightweight checks: auxiliary file copy alignment, expected non-quantized initializer MD5 byte-identity (inline `raw_data` and external-data byte ranges), model metadata equality after stripping quantization-only opset entries and Quark domains, and fuzzy node-pattern / op-type / dtype summaries with QDQ and `com.amd.quark` custom-op presence checks.

#### Bug Fixes

- Fixed a `TensorQuantOverrides` validation error that could prevent quantization (for example on the YOLO12 head) when pre-processing folded or fused away tensors referenced by the overrides.
- Fixed several Cross-Layer Equalization (CLE) edge cases on graphs with missing weight initializers or non-standard `Clip`/`Relu` patterns.

#### Deprecations

- Support for ONNXRuntime 1.20.1, 1.21.1, and 1.22.2 has been deprecated and is no longer tested.
- The `LogSeverityLevel` extra option has been removed. Use the `QUARK_LOG_LEVEL` environment variable instead.

## Release 0.11.1

### AMD Quark for PyTorch

#### Model Support

Supported out-of-box model architectures:

- Kimi-K2-Thinking, Kimi-K2-Instruct, Kimi-K2.5
- Qwen3 MoE, Qwen3 Coder, Qwen3 Coder-Next
- DeepSeek-V3.2, DeepSeek-OCR
- GLM-4.7
- Minimax-M2.1

#### New Features

- Added File-to-File quantization for ultra-large models. This mode supports **weight-only quantization** and **dynamic activation quantization + weight quantization**, exports **hf_format** only, and can also accept pre-quantized inputs (deepseek-style FP8, compressed-tensors) and re-quantize them to a different format.

  For example, the command below runs file-to-file quantization to MXFP4:

  ```bash
  python3 quantize_quark.py --model_dir [model checkpoint folder] \
                            --output_dir [output folder] \
                            --quant_scheme mxfp4 \
                            --file2file_quantization \
                            --skip_evaluation
  ```

- Added a pre-quantization compatibility check for `transformers` in LLM PTQ workflows, and enabled dry-run compatibility checking by default with clearer error messages when model loading fails.

#### Bug fixes and minor improvements

- Fixed weight calibration coverage to ensure complete calibration even for weights outside the forward path, and added token distribution coverage warnings during calibration.

### AMD Quark for ONNX

#### New Features

- Support using a YAML file as input to perform custom preprocessing for float models before quantization.

#### Enhancements

- Memory optimization has been extended to all calibration methods, particularly further reducing memory usage during activation data collection.

#### Bug fixes and minor improvements

- Infer kernel size from weights if the attribute `kernel_shape` of Conv nodes are not presented explicitly during fast finetuning.
- Fix scale extraction to handle int32_data in ONNX initializers.
- Add optional config parameter to onnxslim optimization.
- Update requirements.txt for onnxslim from 0.1.77 to 0.1.84.
- Handle NaN and Inf values in model inference output.

## Release 0.11

### AMD Quark for PyTorch

AMD Quark 0.11 is tested against PyTorch 2.9, and compatible with upstream `transformers==4.57`.

#### Fused "rotation" and "quarot" algorithms in a single interface

The pre-quantization algorithms "rotation" and "quarot" are fused together into a single rotation algorithm. It can be configured using `RotationConfig`. By default, only `R1` rotation is applied, corresponding to the previous `quant_algo="rotation"` behavior.

#### Quark Torch Quantization Config Refactor

- The quantization configuration classes have been renamed for better clarity and consistency:

  - `QuantizationSpec` is deprecated in favor of `QTensorConfig`.
  - `QuantizationConfig` is deprecated in favor of `QLayerConfig`.
  - `Config` is deprecated in favor of `QConfig`.

- The deprecated class names (`QuantizationSpec`, `QuantizationConfig`, `Config`) are still available as aliases for backward compatibility, but will be removed in a future release.

- Before Refactor:

  ```python
  from quark.torch.quantization.config.config import Config, QuantizationConfig, QuantizationSpec

  quant_spec = QuantizationSpec(dtype=Dtype.int8, ...)
  quant_config = QuantizationConfig(weight=quant_spec, ...)
  config = Config(global_quant_config=quant_config, ...)
  ```

- After Refactor:

  ```python
  from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig

  quant_spec = QTensorConfig(dtype=Dtype.int8, ...)
  quant_config = QLayerConfig(weight=quant_spec, ...)
  config = QConfig(global_quant_config=quant_config, ...)
  ```

#### `quark torch-llm-ptq` CLI Refactor and Simplification

The CLI has been significantly refactored to use the new `LLMTemplate` interface and remove redundant features:

- Removed model-specific algorithm configuration files (e.g., `awq_config.json`, `gptq_config.json`, `smooth_config.json`). Algorithm configurations are now automatically handled by `LLMTemplate`.
- Removed unnecessary CLI arguments, retaining only a dozen or so essential arguments.
- Simplified export: The CLI now only exports to Hugging Face safetensors format.
- Simplified evaluation: Evaluation now uses perplexity (PPL) on wikitext-2 dataset instead of the previous multi-task evaluation framework.

#### Code Organization and Examples Refactor

Moved common utilities to `quark.torch.utils`:

- `model_preparation.py` and `data_preparation.py` are now available in `quark.torch.utils` for easier reuse across examples and applications.
- `module_replacement` utilities are now located in `quark.torch.utils.module_replacement`.

Moved LLM evaluation code to `quark.contrib`:

- The `llm_eval` module has been moved to `quark.contrib.llm_eval` and `examples/contrib/llm_eval`.
- Perplexity evaluation (`ppl_eval`) is now shared between CLI and examples via `quark.contrib.llm_eval`.

Reorganized example scripts:

- Removed model-specific algorithm configuration files (e.g., `awq_config.json`, `gptq_config.json`, `smooth_config.json`). Algorithm configurations are now automatically handled by `LLMTemplate`.

Extended `quantize_quark.py` example script and `quark torch-llm-ptq` CLI with new features:

- Support for custom model templates and quantization schemes registration (example script only).
- Support for per-layer quantization scheme configuration via `--layer_quant_scheme` argument.
- Support for custom algorithm configurations via `--quant_algo_config_file` argument (example script only).
- Simplified quantization scheme naming, directly use the built-in scheme names (see breaking changes below).

#### Setting log level with `QUARK_LOG_LEVEL`

Logging level can now be set with the environment variable `QUARK_LOG_LEVEL`, e.g. `QUARK_LOG_LEVEL=debug` or `QUARK_LOG_LEVEL=warning` or `QUARK_LOG_LEVEL=error` or `QUARK_LOG_LEVEL=critical`.

#### Support for online rotations (online hadamard transform)

The rotation algorithm supports online rotations, such that:

$$y = xRR^TW$$

where $x$ is the input activation, $W$ the weight, and $R$ an orthogonal matrix (e.g. hadamard transform). With the quantization operator $\mathcal{Q}$ added, this becomes $\mathcal{Q}(xR) \times \mathcal{Q}(WR)^T$. The activation quantization $\mathcal{Q}(xR)$ is done **online**, that is the rotation is applied during inference and is not fused in a preceding layer.

Online rotations can be enabled using `online_r1_rotation=True` in `RotationConfig`. Please refer to its documentation and to [the user guide](https://quark.docs.amd.com/latest/pytorch/tutorial_rotation.html) for more details.

#### Support for rotation / SmoothQuant scales fine-tuning (SpinQuant/OSTQuant)

We support fine-tuning joint rotations and smoothing scales as a non-destructive transformation $O = DR$, where $R$ is an orthogonal matrix and $D$ is a diagonal matrix (SmoothQuant scales), such that:

$$y = xOO^{-1}W$$
$$= xDRR^TD^{-1}W^T$$
$$= xDR \times (WD^{-1}R)^T$$
$$= ... x'R \times (WD^{-1}R)^T$$

The support is well tested for `llama`, `qwen3`, `qwen3_moe` and `gpt_oss` architectures.

Rotation fine-tuning and online rotations are compatible with other algorithms as GPTQ or Qronos.

Please refer to the documentation of `RotationConfig`, [the example](https://github.com/amd/Quark/tree/release/0.11/examples/torch/language_modeling/rotation) and [the user guide](https://quark.docs.amd.com/latest/pytorch/tutorial_rotation.html) for more details.

#### Minor changes and bug fixes

- Fix memory duplication and OOM issues when loading `gpt_oss` models for quantization.
- `ModelQuantizer.freeze` behavior is changed to permanently quantize weights. Weights are still in high precision, but QDQ (quantize + dequantize) is run on them. This allows to avoid to rerun QDQ on static weights at each subsequent call.
- `scaled_fake_quantize` operator, which is used for QDQ, is now by default compiled with `torch.compile`, allowing significant speedups depending on the quantization scheme (1x - 8x).
- An efficient MXFP4 dynamic quantization kernel is used for activations when quantizing models, fusing scale computation and QDQ operations.
- Batching support is fixed in `lm-evaluation-harness` integration in the examples, correctly passing the user-provided `--eval_batch_size`.
- CPU/GPU communication is removed in quantization observers, allowing for faster quantization and runtime during e.g. the evaluation of models.

#### Deprecations and breaking changes

- Quantization scheme names in `examples/torch/language_modeling/llm_ptq/quantize_quark.py` and `quark torch-llm-ptq` CLI have been simplified and renamed:

  - `w_int4_per_group_sym` is deprecated in favor of `int4_wo_32`, `int4_wo_64`, `int4_wo_128` (depending on group size).
  - `w_uint4_per_group_asym` is deprecated in favor of `uint4_wo_32`, `uint4_wo_64`, `uint4_wo_128` (depending on group size).
  - `w_int8_a_int8_per_tensor_sym` is deprecated in favor of `int8`.
  - `w_fp8_a_fp8` is deprecated in favor of `fp8`.
  - `w_mxfp4_a_mxfp4` is deprecated in favor of `mxfp4`.
  - `w_mxfp4_a_fp8` is deprecated in favor of `mxfp4_fp8`.
  - `w_mxfp6_e3m2_a_mxfp6_e3m2` is deprecated in favor of `mxfp6_e3m2`.
  - `w_mxfp6_e2m3_a_mxfp6_e2m3` is deprecated in favor of `mxfp6_e2m3`.
  - `w_bfp16_a_bfp16` is deprecated in favor of `bfp16`.
  - `w_mx6_a_mx6` is deprecated in favor of `mx6`.

- The `--group_size` and `--group_size_per_layer` arguments in `examples/torch/language_modeling/llm_ptq/quantize_quark.py` and `quark torch-llm-ptq` CLI have been removed. Group size is now embedded in the scheme name (e.g., `int4_wo_32`, `int4_wo_64`, `int4_wo_128`).

- The `--layer_quant_scheme` argument format in `examples/torch/language_modeling/llm_ptq/quantize_quark.py` and `quark torch-llm-ptq` CLI has changed to repeated arguments with pattern and scheme pairs (e.g., `--layer_quant_scheme lm_head int8 --layer_quant_scheme '*down_proj' fp8`).

- The token counter used count the number of tokens seen by each expert during calibration is now disabled by default, and requires the environment variable `QUARK_COUNT_OBSERVED_SAMPLES=1`.

- The export format `"quark_format"` is removed, following deprecation in AMD Quark 0.10. Additionally, `quark.torch.export.api.ModelExporter` and `quark.torch.export.api.ModelImporter` are removed, please refer to the [0.10 release notes](https://quark.docs.amd.com/latest/release_notes.html#release-0-10) and to [the documentation](https://quark.docs.amd.com/latest/pytorch/export/quark_export.html) for the current API.

### AMD Quark for ONNX

#### New Features

- Auto Search Pro

  - Hierarchical Search: Support for conditional and nested hyperparameter trees for advanced search strategies.
  - Custom Objectives: Support custom evaluation logic that perfectly aligns with specific needs.
  - Sampler Flexibility: Various samplers ('TPE', 'Grid Search', etc) are available .
  - Parallel search: Take advantage of parallelization to run multiple searches simultaneously, reducing time to solution.
  - Checkpoint: Resume interrupted hyperparameter optimization from the last checkpoint.
  - Visualization: View real-time visualizations that show your optimization performance and feature importance, making it easier to interpret results.
  - Output Saving: Automatically save the best configuration, study database, and generated plots for your analysis.

- Latency and memory usage profiling

  - Latency Profiling: Each quantization stage performs specific operations that contribute to the overall quantization pipeline, and their individual latency are reported in the profiling results.
  - Memory profiling

    - CPU Memory Profiling: By wrapping the Python script with mprof, we can record detailed memory traces during execution.
    - ROCM GPU Memory Profiling: For workflows involving ROCMExecutionProvider or any GPU-based quantization step, Quark ONNX offers a lightweight tool to monitor ROCm GPU memory usage in real time.

- ONNX Adapter: It is a graph transformation tool that can perform graph transformation of preprocessing like constant folding, operator fusion, removal of redundant nodes, streamlining input and output nodes, and optimizing the graph structure.

  - Support 20 preprocessing features

    - Convert BatchNormalization operations to Conv operations.
    - Convert Clip operations to Relu operations.
    - Convert models from FP16 to FP32.
    - Convert models from NCHW to NHWC.
    - Convert opset version of models.
    - Convert ReduceMean operations to GlobalAveragePool operations.
    - Convert Split operations to Slice operations.
    - Duplicate initializers for shared Bias.
    - Duplicate initializers for shared ones.
    - Fix shapes for models with dynamic shapes.
    - Fold BatchNormalization operations.
    - Fold BatchNormalization operations after Concat operations.
    - Fuse Gelu operations.
    - Fuse InstanceNormalization operations.
    - Fuse LpNormalization operations.
    - Fuse LayerNormalization operations.
    - Optimize models with ONNXRuntime.
    - Remove initializers from model inputs.
    - Simplify models with OnnxSlim.
    - Split GlobalAveragePool operations.

#### Enhancements

- Support Python 3.12 for Quark ONNX and remove dependency on CMake < 4.0.

- Enhance tensor-wise mixed precision for integer quantization data types

  - Enable the option `TensorQuantOverrides` to replace original `MixedPrecisionTensor`.
  - Add support for setting per-tensor or per-channel quantization.
  - Add support for setting symmetric or asymmetric quantization.
  - Add support for setting more parameters, such as scale, zero_point and etc.
  - Prioritize the mixed precision setting when there are multiple settings on the same tensor.

- Refactor the codebase to make the quantizer easier to maintain and more reliable in operation

- Replace ONNX Simplifier with OnnxSlim in preprocessing process before quantization.

- Allow specific inputs or outputs to be converted from NCHW to NHWC.

- Refactor the import paths

  - Before refactor:

    ```python
    from quark.onnx import ModelQuantizer
    from quark.onnx.quantization import QConfig
    from quark.onnx.quantization.config.spec import QLayerConfig, Int8Spec
    from quark.onnx.quantization.config.algorithm import CLEConfig, AdaRoundConfig

    quantization_config = QConfig(
        # This is a global quantization configuration example using Int8 for activation, weight and bias. If the quantization for the bias is not specified, it will automatically follow the same quantization as the weights.
        global_config=QLayerConfig(activation=Int8Spec(), weight=Int8Spec()),
        # For example, quantize the activation, weight, and bias of the two specified nodes using Int16.
        specific_layer_config={Int16: ["/layer.0/Conv_0", "/layer.11/Conv_2"]},
        # For example, quantize the activation, weight, and bias of the all MatMul nodes using Int16 and exclude all Gemm nodes to quantize.
        layer_type_config={Int16: ["MatMul"], None: ["Gemm"]},
    )
    ```

  - After refactor:

    ```python
    # All configurations are now imported uniformly from quark.onnx
    from quark.onnx import ModelQuantizer, QConfig, QLayerConfig, Int8Spec, CLEConfig, AdaRoundConfig

    quantization_config = QConfig(
        # Rename activation to input_tensors in QLayerConfig
        global_config=QLayerConfig(input_tensors=Int8Spec(), weight=Int8Spec()),
        # Compared to before, it is now to specify the quantization for each tensor of a node.
        # For example, keep the input_tensors as Int8, quantize the weight and bias using Int16 for two specified nodes.
        specific_layer_config={QLayerConfig(weight=Int16Spec(), bias=Int16Spec()): ["/layer.0/Conv_0", "/layer.11/Conv_2"]},
        # Compared to before, it is now to specify the quantization for each tensor of all nodes of specific operation types.
        # For example, keep the input_tensors and bias as Int8, only quantize the weight using Int16 for all MatMul nodes and exclude all Gemm nodes to quantize.
        layer_type_config={QLayerConfig(weight=Int16Spec()): ["MatMul"], None: ["Gemm"]},
    )
    ```

- Reduce the memory consumption of the default mode of MinMSE to prevent OOM

- Significantly speedup the calibration process using parallel computation

- Fixed seed for Fast Finetune

#### Documentation

- Removed ONNXRuntime dependency from Quark for simplified environment setup.

#### Bug fixes and minor improvements

- Fixed percentile value selection for LayerwisePercentile

- Fixed the out-of-bounds axis issue when weight or bias is a scalar in BFP and MX quantization

- Fixed bug for replacing clip with ReLU operator.

## Release 0.10

- **AMD Quark for PyTorch**

  - New Features

    - Support PyTorch 2.7.1.
    - Support for int3 quantization and exporting of models.
    - Support the AWQ algorithm with Gemma3 and Phi4.
    - Support Qronos advanced quantization algorithm.
    - Applying the [GPTQ algorithm](https://quark.docs.amd.com/latest/pytorch/quark_torch_best_practices.html#apply-quantization-algorithms) runs x3-x4 faster compared to AMD Quark 0.9, using [CUDA/HIP Graph](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graph-semantics) by default. If requirement, CUDA Graph for GPTQ can be disabled using the environment variable `QUARK_GRAPH_DEBUG=0`.
    - [Quarot](https://quark.docs.amd.com/latest/pytorch/tutorial_quarot.html) algorithm supports a new configuration parameter `rotation_size` to define custom hadamard rotation sizes. Please refer to [QuaRotConfig documentation](https://quark.docs.amd.com/latest/autoapi/quark/torch/quantization/config/config/index.html#quark.torch.quantization.config.config.QuaRotConfig).
    - Support the Qronos post-training quantization algorithm. Please refer to the [arXiv paper](https://arxiv.org/abs/2505.11695) and [Quark documentation](https://quark.docs.amd.com/latest/autoapi/quark/torch/quantization/config/config/index.html#quark.torch.quantization.config.config.QronosConfig).

  - QuantizationSpec check:

    - Every time user finishes init `QuantizationSpec` will automatically perform config check. If any invalid config is supplied, a warning or error message will be given to user for better correction. In this way, find potential error as early as possible rather than cause a runtime error during quantization process.

  - LLM Depth-Wise Pruning tool:

    - Depth-wise pruning tool that can decrease the LLM model size. This tool deletes the consecutive decode layers in LLM under a certain supplied pruning ratio.
    - Based on PPL influence, the consecutive layers that have less influence on PPL will be regarded as having less influence on LLM and can be deleted.

  - Model Support:

    - Support OCP MXFP4, MXFP6, MXFP8 quantization of new models: DeepSeek-R1, Llama4-Scout, Llama4-Maverick, gpt-oss-20b, gpt-oss-120b.

  - Deprecations and breaking changes

    - OCP MXFP6 weight packing layout is modified to fit the expected layout by [CDNA4](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf) `mfma_scale` instruction.

    - In the `examples/language_modeling/llm_ptq/quantize_quark.py` example, the quantization scheme `"w_mxfp4_a_mxfp6"` is removed and replaced by `"w_mxfp4_a_mxfp6_e2m3"` and `"w_mxfp4_a_mxfp6_e3m2"`.

  - Important bug fixes

    - A bug in [Quarot](https://quark.docs.amd.com/latest/pytorch/tutorial_quarot.html) and [Rotation](https://quark.docs.amd.com/latest/pytorch/tutorial_rotation.html) algorithms where fused rotations were wrongly applied twice on input embeddings / LM head weights is fixed.

    - Reduce the slowness of the reloading of large quantized models as DeepSeek-R1 using Transformers + Quark.

- **AMD Quark for ONNX**

  - New Features:

    - API Refactor (Introduced the new API design with improved consistency and usability)

      - Supported class-based algorithm usage.
      - Aligned data type both for Quark Torch and Quark ONNX.
      - Refactored quantization configs.

    - Auto Search Enhancements

      - Two-Stage Search: First identifies the best calibration config, then searches for the optimal FastFinetune config based on it. Expands the search space for higher efficiency.
      - Advanced-Fastft Search: Supports continuous search spaces, advanced algorithms (e.g., TPE), and parallel execution for faster, smarter searching.
      - Joint-Parameter Search: Combines coupled parameters into a unified space to avoid ineffective configurations and improve search quality.

    - Added support for ONNX 1.19
    - Added support for ONNXRuntime 1.22.2
    - Added optimized weight-scale calculation with the MinMSE method to improve quantization accuracy.
    - Accelerated calibration with multi-process support, covering algorithms such as MinMSE, Percentile, Entropy, Distribution, and LayerwisePercentile.
    - Added progress bars for Percentile, Entropy, Distribution, and LayerwisePercentile algorithms.
    - Supported users to specify a directory for saving cache files.

  - Enhancements:

    - Significantly reduced memory usage across various configurations, including calibration and FastFinetune stages, with optimizations for both CPU and GPU memory.
    - Improved clarity of error and warning outputs, helping users select better parameters based on memory and disk conditions.

  - Bug fixes and minor improvements:

    - Provided actionable hints when OOM or insufficient disk space issues occur in calibration and fast fine-tuning.
    - Fixed multi-GPU issues during FastFinetune.
    - Fixed a bug related to converting BatchNorm to Conv.
    - Fixed a bug in BF16 conversion on models larger than 2GB.

- **Quark Torch API Refactor**

  - LLMTemplate for simplified quantization configuration:

    - Introduced `LLMTemplate` class for convenient LLM quantization configuration
    - Built-in templates for popular LLM architectures (Llama4, Qwen, Mistral, Phi, DeepSeek, GPT-OSS, etc.)
    - Support for multiple quantization schemes: int4/uint4 (group sizes 32, 64, 128), int8, fp8, mxfp4, mxfp6e2m3, mxfp6e3m2, bfp16, mx6
    - Advanced features: layer-wise quantization, KV cache quantization, attention quantization
    - Algorithm support: AWQ, GPTQ, SmoothQuant, AutoSmoothQuant, Rotation
    - Custom template and scheme registration capabilities for users to define their own template and quantization schemes

      ```python
      from quark.torch import LLMTemplate

      # List available templates
      templates = LLMTemplate.list_available()
      print(templates)  # ['llama', 'opt', 'qwen', 'mistral', ...]

      # Get a specific template
      llama_template = LLMTemplate.get("llama")

      # Create a basic configuration
      config = llama_template.get_config(scheme="fp8", kv_cache_scheme="fp8")
      ```

  - Export and import APIs are deprecated in favor of new ones:

    - `ModelExporter.export_safetensors_model` is deprecated in favor of `export_safetensors`:

      Before:

      ```python
      from quark.torch import ModelExporter
      from quark.torch.export.config.config import ExporterConfig, JsonExporterConfig

      export_config = ExporterConfig(json_export_config=JsonExporterConfig())
      exporter = ModelExporter(config=export_config, export_dir=export_dir)
      exporter.export_safetensors_model(model, quant_config)
      ```

      After:

      ```python
      from quark.torch import export_safetensors
      export_safetensors(model, output_dir=export_dir)
      ```

    - `ModelImporter.import_model_info` is deprecated in favor of `import_model_from_safetensors`:

      Before:

      ```python
      from quark.torch.export.api import ModelImporter

      model_importer = ModelImporter(
         model_info_dir=export_dir,
         saved_format="safetensors"
      )
      quantized_model = model_importer.import_model_info(original_model)
      ```

      After:

      ```python
      from quark.torch import import_model_from_safetensors
      quantized_model = import_model_from_safetensors(
         original_model,
         model_dir=export_dir
      )
      ```

- **Quark ONNX API Refactor**

  - Before:

    - Basic Usage:

      ```python
      from quark.onnx import ModelQuantizer
      from quark.onnx.quantization.config.config import Config
      from quark.onnx.quantization.config.custom_config import get_default_config

      input_model_path = "demo.onnx"
      quantized_model_path = "demo_quantized.onnx"
      calib_data_path = "calib_data"
      calib_data_reader = ImageDataReader(calib_data_path)

      a8w8_config = get_default_config("A8W8")
      quantization_config = Config(global_quant_config=a8w8_config )
      quantizer = ModelQuantizer(quantization_config)
      quantizer.quantize_model(input_model_path, quantized_model_path, calib_data_reader)
      ```

    - Advanced Usage:

      ```python
      from quark.onnx import ModelQuantizer
      from quark.onnx.quantization.config.config import Config, QuantizationConfig
      from onnxruntime.quantization.calibrate import CalibrationMethod
      from onnxruntime.quantization.quant_utils import QuantFormat, QuantType, ExtendedQuantType

      input_model_path = "demo.onnx"
      quantized_model_path = "demo_quantized.onnx"
      calib_data_path = "calib_data"
      calib_data_reader = ImageDataReader(calib_data_path)

      DEFAULT_ADAROUND_PARAMS = {
          "DataSize": 1000,
          "FixedSeed": 1705472343,
          "BatchSize": 2,
          "NumIterations": 1000,
          "LearningRate": 0.1,
          "OptimAlgorithm": "adaround",
          "OptimDevice": "cpu",
          "InferDevice": "cpu",
          "EarlyStop": True,
      }

      quant_config = QuantizationConfig(
          calibrate_method=CalibrationMethod.Percentile,
          quant_format=QuantFormat.QDQ,
          activation_type=QuantType.QInt8,
          weight_type=QuantType.QInt8,
          nodes_to_exclude=["/layer.2/Conv_1", "^/Conv/.*"],
          subgraphs_to_exclude=[(["start_node_1", "start_node_2"], ["end_node_1", "end_node_2"])],
          include_cle=True,
          include_fast_ft=True,
          specific_tensor_precision=True,
          use_external_data_format=False,
          extra_options={
              "MixedPrecisionTensor": {ExtendedQuantType.QInt16: ["/layer.0/Conv_0", "/layer.11/Conv_2"]},
              "CLESteps": 2,
              "FastFinetune": DEFAULT_ADAROUND_PARAMS
          }
      )

      quantization_config = Config(global_quant_config=quant_config)
      quantizer = ModelQuantizer(quantization_config)
      quantizer.quantize_model(input_model_path, quantized_model_path, calib_data_reader)
      ```

  - After:

    - Basic Usage:

      ```python
      from quark.onnx import ModelQuantizer
      from quark.onnx.quantization import QConfig

      input_model_path = "demo.onnx"
      quantized_model_path = "demo_quantized.onnx"
      calib_data_path = "calib_data"
      calib_data_reader = ImageDataReader(calib_data_path)

      quantization_config = QConfig.get_default_config("A8W8")
      quantizer = ModelQuantizer(quantization_config)
      quantizer.quantize_model(input_model_path, quantized_model_path, calib_data_reader)
      ```

    - Advanced Usage:

      ```python
      from quark.onnx import ModelQuantizer
      from quark.onnx.quantization import QConfig
      from quark.onnx.quantization.config.spec import QLayerConfig, Int8Spec
      from quark.onnx.quantization.config.data_type import Int16
      from quark.onnx.quantization.config.algorithm import CLEConfig, AdaRoundConfig

      input_model_path = "demo.onnx"
      quantized_model_path = "demo_quantized.onnx"
      calib_data_path = "calib_data"
      calib_data_reader = ImageDataReader(calib_data_path)

      int8_config = QLayerConfig(activation=Int8Spec, weight=Int8Spec)
      cle_algo = CLEConfig(cle_steps=2)
      adaround_algo = AdaRoundConfig(learning_rate=0.1, num_iterations=1000)

      quantization_config = QConfig(
          global_config=int8_config,
          specific_layer_config={Int16: ["/layer.0/Conv_0", "/layer.11/Conv_2"]},
          layer_type_config={Int16: ["MatMul"], None: ["Gemm"]},
          exclude=["/layer.2/Conv_1", "^/Conv/.*", (["start_node_1", "start_node_2"], ["end_node_1", "end_node_2"])],
          algo_config=[cle_algo, adaround_algo],
          use_external_data_format=False,
          **kwargs
      )
      quantizer = ModelQuantizer(quantization_config)
      quantizer.quantize_model(input_model_path, quantized_model_path, calib_data_reader)
      ```

## Release 0.9

- **AMD Quark for PyTorch**

  - New Features

    - OCP MXFP4 fake quantization and dequantization kernels

      - Efficient kernels are added to Quark's `torch/kernel/hw_emulation/csrc` for OCP MXFP4 quantization and dequantization. They are useful to simulate OCP MXFP4 workload on hardware that does not support natively this data type (e.g. MI300X GPUs).

  - Quantized models can be reloaded with no memory overhead

    - The method `ModelImporter.import_model_info` used to reload a quantized model checkpoint now supports using a non-quantized backbone placed on `torch.device("meta")` ([see PyTorch reference](https://docs.pytorch.org/docs/stable/meta.html)) device, avoiding the memory overhead of instantiating the non-quantized model on device. More details are available in the [Loading Quantized Models documentation](https://quark.docs.amd.com/latest/pytorch/export/quark_export_hf.html#loading-quantized-models-saved-in-hugging-face-format-safetensors-format).

      ```python
      from quark.torch.export.api import ModelImporter
      from transformers import AutoConfig, AutoModelForCausalLM
      import torch

      model_importer = ModelImporter(
         model_info_dir="./opt-125m-quantized",
         saved_format="safetensors"
      )

      # We only need the backbone/architecture of the original model,
      # not its weights, as weights are loaded from the quantized checkpoint.
      config = AutoConfig.from_pretrained("facebook/opt-125m")
      with torch.device("meta"):
         original_model = AutoModelForCausalLM.from_config(config)

      quantized_model = model_importer.import_model_info(original_model)
      ```

  - Deprecations and breaking changes

    - Some quantization schemes in AMD Quark LLM PTQ example are deprecated ([see torch LLM PTQ reference](https://quark.docs.amd.com/latest/pytorch/example_quark_torch_llm_ptq.html)):

      - `w_mx_fp4_a_mx_fp4_sym` is deprecated in favor of: `w_mxfp4_a_mxfp4`,
      - `w_mx_fp6_e3m2_sym` in favor of `w_mxfp6_e3m2`,
      - `w_mx_fp6_e2m3_sym` in favor of `w_mxfp6_e2m3`,
      - `w_mx_int8_per_group_sym` in favor of `w_mxint8`,
      - `w_mxfp4_a_mxfp4_sym` in favor of `w_mxfp4_a_mxfp4`,
      - `w_mx_fp6_e2m3_a_mx_fp6_e2m3` in favor of `w_mxfp6_e2m3_a_mxfp6_e2m3`,
      - `w_mx_fp6_e3m2_a_mx_fp6_e3m2` in favor of `w_mxfp6_e3m2_a_mxfp6_e3m2`,
      - `w_mx_fp4_a_mx_fp6_sym` in favor of `w_mxfp4_a_mxfp6`,
      - `w_mx_fp8_a_mx_fp8` in favor of `w_mxfp8_a_mxfp8`.

  - Bug fixes and minor improvements

    - Fake quantization methods for FP4 and FP6 are made compatible with CUDA Graph.
    - A summary of replaced modules for quantization is displayed when calling `ModelQuantizer.quantize_model` for easier inspection.

  - Model Support:

    - Support Gemma2 in OGA flow.

  - Quantization and Export:

    - Support quantization and export of models in MXFP settings, e.g. MXFP4, MXFP6.
    - Support sequential quantization, e.g. W-A-MXFP4+Scale-FP8e4m3.
    - Support more models with FP8 attention: OPT, LLaMA, Phi, Mixtral.

  - Algorithms:

    - Support GPTQ for MXFP4 Quantization.
    - QAT Enhancements using huggingface Trainer.
    - Fix AWQ implementation for qkv-packed MHA model (e.g., microsoft/Phi-3-mini-4k-instruct) and raise warning to users if using incorrect or unknown AWQ configurations.

  - Performance:

    - Speedup model export.
    - Accelerate FP8 inference acceleration.
    - Tensor parallelism for evaluation of quantized model.
    - Multi-device quantization as well as export.

  - FX Graph quantization:

    - Improve efficiency of power-of-2 scale quantization for less memory and faster computation.
    - Support channel-wise power-of-2 quantization by using per-channel MSE/NON-overflow observer.
    - Support Conv's Bias for int32 power-of-2 quantization, where bias's scale = weight's scale * activation's scale.
    - Support export of INT16/INT32 quantization model to ONNX format and the corresponding ONNXRuntime.

- **AMD Quark for ONNX**

  - New Features:

    - Introduced an encrypted mode for scenarios demanding high model confidentiality.
    - Supported fixing the shape of all tensors.
    - Supported quantization with int16 bias.

  - Enhancements:

    - Supported compatibility with ONNX Runtime version 1.21.x and 1.22.0.
    - Reduced CPU/GPU memory usage to prevent OOM.
    - Improved auto search efficiency by utilizing a cached datareader.
    - Enhanced multi-platform support: now supports Windows (CPU/CUDA) and Linux (CPU/CUDA/ROCm).

  - Examples:

    - Provided quantization examples of TIMM models.

  - Documentation:

    - Added specifications for all custom operators.
    - Improved FAQ documentation.

  - Custom Operations:

    - Renamed custom operation types and updated their domain to the com.amd.quark:

      - BFPFixNeuron → BFPQuantizeDequantize.
      - MXFixNeuron → MXQuantizeDequantize.
      - VitisQuantFormat and VitisQuantType → ExtendedQuantFormat and ExtendedQuantType.

  - Bug fixes and minor improvements

    - Fixed the issue where extremely large or small values caused -inf/inf during scale calculation.

## Release 0.8.2

### New Features

#### AMD Quark for PyTorch

- Added support for ONNX Runtime 1.22.0

## Release 0.8.1

### Bug Fixes and Enhancements

#### AMD Quark for ONNX

- Fixed BFP Kernel compilation issue for GCC 13

## Release 0.8

- **AMD Quark for PyTorch**

  - Model Support:

    - Supported SD3.0 quantization with W-INT4, W-INT8-A-INT8, and W-FP8-A-FP8.
    - Supported FLUX.1 quantization with W-INT4, W-INT8-A-INT8, and W-FP8-A-FP8.
    - Supported DLRM embedding-bag UINT4 weight quantization.

  - Quantization Enhancement:

    - Supported fp8 attention quantization of Llama Family.
    - Integrated SmoothQuant algorithm for SDXL.
    - Enabled quantization for all SDXL components (UNet, VAE, text_encoder, text_encoder_2), supporting both W-INT8-A-INT8 and W-FP8-A-FP8 formats.

  - Model Export:

    - Exported diffusion models (SDXL, SDXL-Turbo and SD1.5) to ONNX format via optimum.

  - Model Evaluation:

    - Added Rouge and Meteor evaluation metrics for LLMs.
    - Supported evaluating ONNX models exported using torch.onnx.export for LLMs.
    - Supported offline evaluation mode (evaluation without generation) for LLMs.

- **AMD Quark for ONNX**

  - Model Support:

    - Provided more ONNX quantization examples of detection models such as yolov7/yolov8.

  - Data Types:

    - Supported Microexponents (MX) data types, including MX4, MX6 and MX9.
    - Enhanced BFloat16 with more implementation formats suitable for deployment.

  - ONNX Quantizer Enhancements:

    - Supported compatibility with ONNX Runtime version 1.20.0 and 1.20.1.
    - Supported quantization with excluding subgraphs.
    - Enhanced mixed precision to support quantizing a model with any two data types.

  - Documentation Enhancements:

    - Supported Best Practice for Quark ONNX.
    - Supported documentation of converting from FP32/FP16 to BF16.
    - Supported documentation of XINT8, A8W8 and A16W8 quantization.

  - Custom Operations:

    - Optimized the customized "QuantizeLinear" and "DequantizeLinear" to support running on GPU.

  - Advanced Quantization Algorithms:

    - Supported Quarot Rotation R1 algorithm.
    - Improved AdaQuant algorithm to support Microexponents and Microscaling data types.
    - Added auto-search algorithm to automatically find the optimal quantized model with the best accuracy within the search space.
    - Enhanced the LLM quantization by using EMA algorithm.

  - Model Evaluation:

    - Supported evaluation of L2/PSNR/VMAF/COS.

## Release 0.7

### New Features

#### PyTorch

- Added quantization error statistics collection tool.
- Added support for reloading quantized models using `load_state_dict`.
- Added support for W8A8 quantization for the Llama-3.1-8B-Instruct example.
- Added option of saving metrics to CSV in examples.
- Added support for HuggingFace integration.
- Added support for more models

  - Added support for Gemma2 quantization using the OGA flow.
  - Added support for Llama-3.2 with FP8 quantization (weight, activation and KV-Cache) for the vision and language components.
  - Added support for Stable Diffusion v1-5 and Stable Diffusion XL Base 1.0

#### ONNX

- Added a tool to replace BFloat16 QDQ with Cast op.
- Added support for rouge and meteor evaluation metrics.
- Added a feature to fuse Gelu ops into a single Gelu op.
- Added the HQQ algorithm for MatMulNBits.
- Added a tool to convert opset version.
- Added support for fast fine-tuning BF16 quantized models.
- Added U8U8_AAWA and some other built-in configurations.

### Bug Fixes and Enhancements

#### PyTorch

- Enhanced LLM examples to support layer group size customization.
- Decoupled model inference from LLM evaluation harness.
- Fixed OOM issues when quantizing the entire SDXL pipeline.
- Fixed LLM eval bugs caused by export and multi-gpu usage.
- Fixed QAT functionality.
- Addressed AWQ preparation issues.
- Fixed mismatching QDQ implementation compared to Torch.
- Enhanced readability and added docstring for graph quantization.
- Fixed config retrieval by name pattern.
- Supported more Torch versions for auto config rotation.
- Refactored dataloader of algorithms.
- Fixed accuracy issues with Qwen2-MOE.
- Fixed upscaling of scales during the export of quantized models.
- Added support for reloading per-layer quantization config.
- Fixed misleading code in `ModelQuantizer._do_calibration` for weight-only quantization.
- Implemented transpose scales for per-group quantization for int8/uint8.
- Implemented export and load for compressed models.
- Fixed auto config rotation compatibility for more PyTorch versions.
- Fixed bug in input of get_config in exporter.
- Fixed bug in input of the eval_model function.
- Refactored LLM PTQ examples.
- Fixed infer_pack_shape function.
- Documented smoothquant alpha and warned users about possible undesired values.
- Fixed slightly misleading code in `ModelQuantizer._do_calibration`.
- Aligned ONNX mean 2 GAP.

#### ONNX

- Refactored documentation for LLM evaluations.
- Fixed NaN issues caused by overflow for BF16 quantization.
- Fixed an issue where trying to fast fine-tune the MatMul layers without weights.
- Updated ONNX unit tests to use temporary paths.
- Removed generated model "sym_shape_infer_temp.onnx" on infer_shape failure.
- Fixed error in mixed-precision weights calculation.
- Fixed a bug when simplifying Llama2-7b without kv_cache.
- Fixed import path and add parent directory to system path in BFP quantize_model.py example.

## Release 0.6

- **AMD Quark for PyTorch**

  - Model Support:

    - Provided more examples of LLM PTQ, such as Llama3.2 and Llama3.2-Vision models (only quantizing the language part).
    - Provided examples of Phi and ChatGLM for LLM QAT.
    - Provided examples of LLM pruning for Qwen2.5, Llama, OPT, CohereForAI/c4ai-command models.
    - Provided an example of YOLO-NAS, a detection model PTQ/QAT, which can partially quantize the model using your configuration under FX mode.
    - Provided an example of SDXL v1.0 with weight INT8 activation INT8 under Eager Mode.
    - Supported more models for rotation, such as Qwen models under Eager Mode.

  - PyTorch Quantizer Enhancements:

    - Supported partially quantizing the model by your config under FX mode.
    - Supported quantization of `ConvTranspose2d` in Eager Mode and FX mode.
    - Advanced Quantization Algorithms: Improved rotation by auto-generating configurations.
    - Optimized Configuration with DataTypeSpec for ease of use.
    - Accelerated in-place replacement under Eager Mode.
    - Supported loading configuration from a file of algorithms and pre-optimizations under Eager Mode.

  - Evaluation:

    - Provided LLM evaluation method of quantized models on benchmark tasks: Open LLM Leaderboard and more such.

  - Export Capabilities:

    - Integrated the export configurations into the Quark format export content, standardizing the pack method for per-group quantization.

  - PyTorch Pruning:

    - Supported LLM pruning algorithm.

- **AMD Quark for ONNX**

  - Model Support:

    - Provided more ONNX quantization examples of LLM models such as Llama2.

  - Data Types:

    - Supported int4 and uint4 data types.
    - Supported Microscaling (MX) data types with `int8`, `fp8_e4m3fn`, `fp8_e5m2`, `fp6_e3m2`, `fp6_e2m3`, and `fp4 elements`.

  - ONNX Quantizer Enhancements:

    - Supported compatibility with ONNX Runtime version 1.19.
    - Supported MatMulNBits quantization for LLM models.
    - Supported fast fine-tuning on the MatMul operator.
    - Supported quantizing specified operators.
    - Supported quantization type alignment of element-wise operators.
    - Supported ONNX graph cleaning for Ryzen AI workflow.
    - Supported int32 bias quantization for Ryzen AI workflow.
    - Enhanced support for Windows systems and ROCm GPU.
    - Optimized the quantization of FP16 models to save memory.
    - Optimized the custom operator compilation process.
    - Optimized the default parameters for auto mixed precision.

  - Advanced Quantization Algorithms:

    - Supported GPTQ for both QDQ format and MatMulNBits format.

## Release 0.5.1

- **AMD Quark for PyTorch**

  - Export Modifications:

    - Ignore the configuration of preprocessing algorithms when exporting JSON-safetensors format
    - Remove sub-directory in the exporting path.

- **AMD Quark for ONNX**

  - ONNX Quantizer Enhancements:

    - Supported compatibility with onnxruntime version 1.19.

## Release 0.5.0

- **AMD Quark for PyTorch**

  - Model Support:

    - Provided more examples of LLM models quantization:

      - INT/OCP_FP8E4M3: Llama-3.1, gpt-j-6b, Qwen1.5-MoE-A2.7B, phi-2, Phi-3-mini, Phi-3.5-mini-instruct, Mistral-7B-v0.1
      - OCP_FP8E4M3: mistralai/Mixtral-8x7B-v0.1, hpcai-tech/grok-1, CohereForAI/c4ai-command-r-plus-08-2024, CohereForAI/c4ai-command-r-08-2024, CohereForAI/c4ai-command-r-plus, CohereForAI/c4ai-command-r-v01, databricks/dbrx-instruct, deepseek-ai/deepseek-moe-16b-chat

    - Provided more examples of diffusion model quantization:

      - Supported models: SDXL, SDXL-Turbo, SD1.5, Controlnet-Canny-SDXL, Controlnet-Depth-SDXL, Controlnet-Canny-SD1.5
      - Supported schemes: FP8, W8, W8A8 with and without SmoothQuant

  - PyTorch Quantizer Enhancements:

    - Supported more CNN models for graph mode quantization.

  - Data Types:

    - Supported BFP16, MXFP8_E5M2.
    - Supported MX6 and MX9. (experimental)

  - Advanced Quantization Algorithms:

    - Supported Rotation for Llama models.
    - Supported SmoothQuant and AWQ for models with GQA and MQA (for example, Llama-3-8B, QWen2-7B).
    - Provided scripts for generating AWQ configuration automatically.(experimental)
    - Supported trained quantization thresholds (TQT) and learned step size quantization (LSQ) for better QAT results. (experimental)

  - Export Capabilities:

    - Supported reloading function of JSON-safetensors export format.
    - Enhanced quantization configuration in JSON-safetensors export format.

- **AMD Quark for ONNX**

  - ONNX Quantizer Enhancements:

    - Supported compatibility with onnxruntime version 1.18.
    - Enhanced quantization support for LLM models.

  - Quantization Strategy:

    - Supported dynamic quantization.

  - Custom operations:

    - Optimized "BFPFixNeuron" to support running on GPU.

  - Advanced Quantization Algorithms:

    - Improved AdaQuant to support BFP data types.

## Release 0.2.0

- **AMD Quark for PyTorch**

  - **PyTorch Quantizer Enhancements**:

    - Post Training Quantization (PTQ) and Quantization-Aware Training (QAT) are now supported in FX graph mode.
    - Introduced quantization support of the following modules: torch.nn.Conv2d.

  - **Data Types**:

    - OCP Microscaling (MX) is supported. Valid element data types include INT8, FP8_E4M3, FP4, FP6_E3M2, and FP6_E2M3.

  - **Export Capabilities**:

    - Quantized models can now be exported in GGUF format. The exported GGUF model is runnable with llama.cpp. Only Llama2 is supported for now.
    - Introduced Quark's native JSON-safetensors export format, which is identical to AutoFP8 and AutoAWQ when used for FP8 and AWQ quantization.

  - **Model Support**:

    - Added support for SDXL model quantization in eager mode, including fp8 per-channel and per-tensor quantization.
    - Added support for PTQ and QAT of CNN models in graph mode, including architectures like ResNet.

  - **Integration with other toolkits**:

    - Provided the integrated example with APL (AMD Pytorch-light, internal project name), supporting the invocation of APL's INT-K, BFP16, and BRECQ.
    - Introduced the experimental Quark extension interface, enabling seamless integration of Brevitas for Stable Diffusion and Imagenet classification model quantization.

- **AMD Quark for ONNX**

  - **ONNX Quantizer Enhancements**:

    - Multiple optimization and refinement strategies for different deployment backends.
    - Supported automatic mixing precision to balance accuracy and performance.

  - **Quantization Strategy**:

    - Supported symmetric and asymmetric quantization.
    - Supported float scale, INT16 scale and power-of-two scale.
    - Supported static quantization and weight-only quantization.

  - **Quantization Granularity**:

    - Supported for per-tensor and per-channel granularity.

  - **Data Types**:

    - Multiple data types are supported, including INT32/UINT32, Float16, Bfloat16, INT16/UINT16, INT8/UINT8 and BFP.

  - **Calibration Methods**:

    - MinMax, Entropy and Percentile for float scale.
    - MinMax for INT16 scale.
    - NonOverflow and MinMSE for power-of-two scale.

  - **Custom operations**:

    - "BFPFixNeuron" which supports block floating-point data type. It can run on the CPU on Windows, and on both the CPU and GPU on Linux.
    - "VitisQuantizeLinear" and "VitisDequantizeLinear" which support INT32/UINT32, Float16, Bfloat16, INT16/UINT16 quantization.
    - "VitisInstanceNormalization" and "VitisLSTM" which have customized Bfloat16 kernels.
    - All custom operations support running on the CPU on both Linux and Windows.

  - **Advanced Quantization Algorithms**:

    - Supported CLE, BiasCorrection, AdaQuant, AdaRound and SmoothQuant.

  - **Operating System Support**:

    - Linux and Windows.

## Release 0.1.0

- **AMD Quark for PyTorch**

  - **Pytorch Quantizer Enhancements**:

    - Eager mode is supported.
    - Post Training Quantization (PTQ) is now available.
    - Automatic in-place replacement of nn.module operations.
    - Quantization of the following modules is supported: torch.nn.linear.
    - The customizable calibration process is introduced.

  - **Quantization Strategy**:

    - Symmetric and asymmetric quantization are supported.
    - Weight-only, dynamic, and static quantization modes are available.

  - **Quantization Granularity**:

    - Support for per-tensor, per-channel, and per-group granularity.

  - **Data Types**:

    - Multiple data types are supported, including float16, bfloat16, int4, uint4, int8, and fp8 (e4m3fn).

  - **Calibration Methods**:

    - MinMax, Percentile, and MSE calibration methods are now supported.

  - **Large Language Model Support**:

    - FP8 KV-cache quantization for large language models (LLMs).

  - **Advanced Quantization Algorithms**:

    - Support SmoothQuant, AWQ (uint4), and GPTQ (uint4) for LLMs. (Note: AWQ/GPTQ/SmoothQuant algorithms are currently limited to single GPU usage.)

  - **Export Capabilities**:

    - Export of Q/DQ quantized models to ONNX and vLLM-adopted JSON-safetensors format now supported.

  - **Operating System Support**:

    - Linux (supports ROCM and CUDA)
    - Windows (supports CPU only).
