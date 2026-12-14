# Mixed Precision Planner

The mixed precision planner chooses a quantization scheme per layer (or per MoE layer) under a fixed bit budget,
gated by quality metrics, and compiles the result into an exact QConfig. It targets MI355X.

Supported:

- Models:
  - Dense Qwen3 and Llama ([`Qwen/Qwen3-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-0.6B-Base) is the reference
    model): every Linear is searched.
  - Dense Qwen3.5 (`qwen3_5`, for example Qwen3.8-27B): every decoder Linear of both attention kinds (Gated DeltaNet
    and full attention) and the MLPs, grouped as vLLM fuses them.
  - Qwen3.5-MoE (`qwen3_5_moe`, for example Qwen3.5-35B-A3B): routed experts only, one unit per MoE layer.
  - MiniMax-M3 (`minimax_m3_vl`, for example MiniMax-M3.1-Flash): routed experts only, one unit per MoE layer, end to
    end to a vLLM-loadable checkpoint.
  - Other MoE models and Qwen3-Next are not supported yet.
- Schemes: `native`, `fp8`, `ptpc_fp8`, `mxfp4_fp8`, `mxfp4`, `mxfp8_e4m3`.
- Sensitivity: output-Fisher (default in the examples), Weight-MSE and logit-KL.
- Search: fixed-budget Top-K with the HiGHS solver in SciPy (`scipy.optimize.milp`).
- Plan selection: gated by PPL, KL and GSM8K.

## Directory layout

- [`run_experiment.sh`](run_experiment.sh): runs one command and records it (see [Recording runs](#recording-runs)).
- [`run_planner.py`](run_planner.py): loads the HF model with Transformers, runs every planner stage in one
  process, and with `--export` quantizes and exports the selected Plan with Quark. Used for Qwen3, Llama, Qwen3.5
  and Qwen3.5-MoE.
- One folder per model, holding its Strategy and any model-specific scripts:
  - [`qwen3/`](qwen3/): the Qwen3 reference Strategy, also the starting point for Llama.
  - [`qwen3_5/`](qwen3_5/): the dense Qwen3.5 Strategy.
  - [`qwen3_5_moe/`](qwen3_5_moe/): the Qwen3.5-MoE Strategy.
  - [`minimax_m3/`](minimax_m3/): the MiniMax-M3 Strategy, its single-process planner, vLLM checkpoint writer and
    scorer.

## Quick start

The examples are tested on MI355X in `vllm/vllm-openai-rocm:nightly-rocm100-77154ca6116ae34cbfe314beef1016bde9b63989` (vLLM `0.32.0rc1`, Transformers 5.19, PyTorch 2.12 with ROCm). Start the
container as yourself, with the workspace (the directory that holds the Quark checkout; run records go to its
`mixed_precision_planner_runs/`) and the model directories mounted at the same paths as on the host:

```bash
IMAGE=vllm/vllm-openai-rocm:nightly-rocm100-77154ca6116ae34cbfe314beef1016bde9b63989
mkdir -p /path/to/workspace/.container-home
docker run -d --name mixed-precision-planner \
  --device=/dev/kfd --device=/dev/dri \
  --group-add $(getent group video | cut -d: -f3) --group-add $(getent group render | cut -d: -f3) \
  --user $(id -u):$(id -g) -e USER=$(id -un) -e HOME=/path/to/workspace/.container-home \
  -e QUARK_DOCKER_IMAGE=$IMAGE \
  --ipc=host --network=host --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -v /path/to/workspace:/path/to/workspace -v /path/to/models:/path/to/models:ro \
  --entrypoint /bin/bash $IMAGE -c "sleep infinity"
docker exec -it mixed-precision-planner bash
```

- Running as your own user keeps every file in the checkout and the run records owned by you, and avoids the `git`
  "dubious ownership" check.
- The container has no entry for your user ID, so `USER` and a writable `HOME` must be set: PyTorch looks up the user name
  for its cache directory, and pip, Hugging Face and Triton write under `HOME`. The `HOME` directory persists across
  containers.
- Add both the `video` and the `render` group by number, so that your user can open the GPU devices.
- `QUARK_DOCKER_IMAGE` has no effect on the run; it only makes `meta.json` record which image the run used, because
  a container cannot see its own image name. To use another image, change `IMAGE`.

Inside the container, install Quark from this checkout in editable mode, so that code changes take effect and runs can
be recorded:

```bash
cd /path/to/workspace/Quark
pip install --user --no-build-isolation -e . accelerate --config-settings editable_mode=compat
```

- `--user` installs into `HOME`, because the image's `site-packages` is not writable. `editable_mode=compat` puts the
  checkout ahead of the Quark that the image ships; the default editable mode would still import the image's copy.
  The warning that vLLM requires a different `amd-quark` version is expected.
- The planner only needs `accelerate` on top of Quark's base dependencies. Do not install the `[cli]` extra
  into a vLLM image: it pulls in `opencv-python`, which overwrites the image's `opencv-python-headless` and makes vLLM
  fail to start (`libGL.so.1: cannot open shared object file`).

Then run the reference example:

```bash
cd examples/torch/experimental/mixed_precision_planner
./run_experiment.sh qwen3-0.6b \
  'python run_planner.py --model-dir Qwen/Qwen3-0.6B-Base --strategy qwen3/strategy.json --output-dir "$OUT_DIR" --export --verify-reload'
```

## Recording runs

[`run_experiment.sh`](run_experiment.sh) runs one command from this directory and records it, so a result can be
traced back to the exact code and environment that produced it:

```bash
./run_experiment.sh <name> [--use <run_id>]... [--note <text>] '<command>'
```

Records go outside the Quark checkout, to `$QUARK_MIXED_PRECISION_PLANNER_RUNS_DIR` (default:
`<parent of the Quark checkout>/mixed_precision_planner_runs`). Each run gets the id `YYYYMMDD-HHMMSS_<name>` (UTC):

- `run/<run_id>/`: the command, `log.txt`, `meta.json` (exit code, note, host, GPUs, Quark commit, package
  versions, and the `PYTHONPATH`, `AITER_*`, `VLLM_*`, `HIP_*`, `ROCR_*`, `HSA_*`, `PYTORCH_*`, `TORCH_*`, `HF_*`,
  `TRANSFORMERS_*`, `QUARK_*`, `NCCL_*` and `RCCL_*` environment variables, without names that contain `TOKEN`, `KEY`,
  `SECRET` or `PASSWORD`), `quark.diff` and `quark_files.txt` (the uncommitted Quark changes and every file's hash), and
  `pip_freeze.txt`.
- `outputs/<run_id>/`: the files the run writes to `$OUT_DIR`; pass it as the planner's `--output-dir`. Read-only
  after the run.

Write metrics to `$RUN_DIR/results.json`. Refer to an earlier run's outputs by absolute path,
`$RUNS_ROOT/outputs/<run_id>/...`, and never write into them. A command that reads them (`outputs/<run_id>` in the
command, or `--use <run_id>`) is rejected unless that run finished successfully, and the Quark files changed since
that run are listed as a warning. Quark must be installed in editable mode from this checkout.

`meta.json` is written with `"status": "running"` when the run starts and completed when it ends; a run whose wrapper
was killed stays `running`. Start long runs in `tmux` or with `nohup`. Outputs can be large (a MiniMax-M3 checkpoint is
about 400 GB), so point `QUARK_MIXED_PRECISION_PLANNER_RUNS_DIR` at a disk with enough space.

## Models

### Qwen3 and Llama

[`qwen3/strategy.json`](qwen3/strategy.json) searches every Linear of `Qwen/Qwen3-0.6B-Base` with all six
schemes, a `no_fusion` deployment backend and the HF evaluator. Use it as the starting point for Llama.

```bash
./run_experiment.sh qwen3-0.6b \
  'python run_planner.py --model-dir Qwen/Qwen3-0.6B-Base --strategy qwen3/strategy.json --output-dir "$OUT_DIR" --export --verify-reload'
```

The planner ends at `qconfig.json`. `--export` then quantizes and exports the selected assignment with Quark's own
`ModelQuantizer` and `export_safetensors` (Quark safetensors in `exported_model/`). The optional `--verify-reload`
reloads the export with `import_model_from_safetensors`, checks that its QConfig matches the Plan and has no `meta`
tensors, and compares its HF PPL on the eval tokens with the source model against the Plan's `ppl` gate.

### Qwen3.5

[`qwen3_5/strategy.json`](qwen3_5/strategy.json) searches a dense `qwen3_5` checkpoint, for example Qwen3.8-27B,
with the scope of [`amd/Qwen3.8-27B-Quark-AWQ-MXFP4`](https://huggingface.co/amd/Qwen3.8-27B-Quark-AWQ-MXFP4):
every decoder Linear is quantized, and only `lm_head`, the vision tower and the MTP head stay native (the `qwen3_5`
template excludes them). Each unit chooses `mxfp4` or `mxfp8_e4m3`:

- `deployment_backend: vllm` gives the units vLLM serves: `qkv_proj` and `o_proj` in full-attention layers,
  `in_proj_qkvz` (`in_proj_qkv` + `in_proj_z`), `in_proj_ba` (`in_proj_b` + `in_proj_a`) and `out_proj` in Gated
  DeltaNet layers, and `gate_up_proj` and `down_proj` in every MLP.
- A `module_search_spaces` rule with `"allow_no_quant": false` keeps every decoder unit quantized, so all-`mxfp4` is
  the cheapest assignment, as in the released checkpoint.
- `budget.value: 4.65` over the searchable units: `mxfp4` costs 4.25 and `mxfp8_e4m3` 8.25 effective bits, so about
  `(4.65 - 4.25) / 4 = 10%` of the searchable weights can take `mxfp8_e4m3`.
- `plan_selection` uses the HF evaluator with a `ppl` gate of 5% over 8 Wikitext-2 chunks. On Qwen3.8-27B the five
  candidates at this budget degrade PPL by 3.5% to 5.4%, so a 3% gate passes none of them.
- The planner does not run AWQ: the candidates are plain MXFP4 and MXFP8 weights and dynamic activations.

```bash
./run_experiment.sh qwen3.8-27b \
  'python run_planner.py --model-dir /path/to/Qwen3.8-27B --strategy qwen3_5/strategy.json --output-dir "$OUT_DIR"'
```

### Qwen3.5-MoE

[`qwen3_5_moe/strategy.json`](qwen3_5_moe/strategy.json) searches only the routed experts of a `qwen3_5_moe`
checkpoint, for example Qwen3.5-35B-A3B:

- `deployment_backend: vllm` groups all routed experts of one MoE layer into one Decision Unit.
- The `qwen3_5_moe` template excludes both attention kinds (Gated DeltaNet and full attention), the shared experts,
  the routers and the vision tower.
- Candidates are `native`, `mxfp4_fp8` and `mxfp4`, under a budget of 6.0 effective bits over the routed experts
  (`budget.scope: searchable`).
- `plan_selection` uses the HF evaluator with a `ppl` gate of 3% over 8 Wikitext-2 chunks.
- `calibration.sync_moe_expert_input_amax: true` gives the routed experts of each MoE layer one static input scale, as
  vLLM deploys them, so that the HF evaluator scores `mxfp4_fp8` correctly (see [Calibration](#calibration)).

```bash
./run_experiment.sh qwen3.5-35b-a3b \
  'python run_planner.py --model-dir /path/to/Qwen3.5-35B-A3B --strategy qwen3_5_moe/strategy.json --output-dir "$OUT_DIR"'
```

This README does not cover exporting Qwen3.5-MoE yet.

### MiniMax-M3

[`minimax_m3/strategy.json`](minimax_m3/strategy.json) searches only the routed experts of a
`minimax_m3_vl` checkpoint, choosing `mxfp4` or `mxfp8_e4m3` per MoE layer; a `module_search_spaces` rule with
`"allow_no_quant": false` keeps every routed-expert layer quantized:

- `deployment_backend: vllm` groups all routed experts of one MoE layer into one Decision Unit, because vLLM's
  FusedMoE applies one scheme to the whole layer.
- `exclude_patterns` keeps the shared experts and the dense MLPs native; the `minimax_m3_vl` template already
  excludes attention, the router, the vision tower, the projector, and `lm_head`.
- `budget.scope: searchable` measures `effective_bits` over the routed experts only, so it is unaffected by the
  modules that stay native or are pre-quantized.
- `budget.value: 4.68`: on MiniMax-M3.1-Flash's 57 equally sized MoE layers `mxfp4` costs 4.25 and `mxfp8_e4m3` 8.25
  effective bits, so at most `floor(57 * (4.68 - 4.25) / 4) = 6` layers (about 10%) can take `mxfp8_e4m3`.
- `num_candidates: 1` returns only the top-1 assignment.
- `plan_selection` uses the vLLM evaluator with a `ppl` gate of 3% (see the note on noise below).

[`minimax_m3/strategy_hf_kl.json`](minimax_m3/strategy_hf_kl.json) is the same search with 5 candidates, and
plan selection with the HF evaluator and a `kl` gate of 1.0 nats (`kl` is an absolute value, not a relative one like
`ppl`). `run_minimax_m3_planner.py` only supports the vLLM evaluator, so run it with `run_planner.py`.

The search starts from `native` (BF16) routed experts, so the checkpoint must store them in BF16. The released
MiniMax-M3.1-Flash stores its routed experts in NVFP4: dequantize them to BF16 first and keep every other layer in its
released MXFP8 format, so that the routed experts and the router are listed in `quantization_config.ignored_layers`.
The commands and numbers below use such a dequantized checkpoint, referred to as `MiniMax-M3.1-Flash-deNvfp4`.

Run the whole flow in one process with [`minimax_m3/run_minimax_m3_planner.py`](minimax_m3/run_minimax_m3_planner.py),
then score the written checkpoint in plain vLLM with [`minimax_m3/score_vllm_checkpoint.py`](minimax_m3/score_vllm_checkpoint.py):

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3
./run_experiment.sh minimax-m3 \
  'python minimax_m3/run_minimax_m3_planner.py --model-dir /path/to/MiniMax-M3.1-Flash-deNvfp4 --output-dir "$OUT_DIR" --tensor-parallel-size 4 --gpu-memory-utilization 0.75'
# <run_id> is the id the first command printed.
./run_experiment.sh minimax-m3-score \
  'python minimax_m3/score_vllm_checkpoint.py --run-dir "$RUNS_ROOT/outputs/<run_id>" --checkpoint "$RUNS_ROOT/outputs/<run_id>/vllm_checkpoint" --tensor-parallel-size 4 --output "$OUT_DIR/score.json"'
```

`score_vllm_checkpoint.py` writes `score.json` into `--run-dir` by default; pass `--output` so it goes to the new
run's `$OUT_DIR`, because the planner run's outputs are read-only.

The two commands need different vLLM builds. The planner selects the Plan with Quark's fake-quant plugin, which needs
vLLM 0.32.0 or earlier (see below), so run it in the container above. The written checkpoint has `mxfp8_e4m3` routed
experts, which only a vLLM whose Quark MoE loader supports MXFP8 can load (for example vLLM `main` 3b95523ed, with its
`TRITON_MXFP8` backend), so run `score_vllm_checkpoint.py` in an environment with such a build.

`run_minimax_m3_planner.py` loads the HF model once for the Decision Space, the Sensitivity Profile and search,
frees it, selects the Plan with the vLLM evaluator, and writes `vllm_checkpoint/` with
[`minimax_m3/write_minimax_m3_vllm_checkpoint.py`](minimax_m3/write_minimax_m3_vllm_checkpoint.py). Unlike
`run_planner.py`, it does not load the HF model a second time to fingerprint the checkpoint vLLM reads: the profile's
fingerprints come from the same checkpoint directory in the same process, and a second in-process load of this model
is not robust. Every artifact, the eval tokens and `run_info.json` (package versions, Quark commit, GPUs, arguments,
stage timings) are written to `--output-dir`, so a run can be compared with another machine's. Compare runs by their
Decision Space, candidates and Plan, not by `model_state_fingerprint`: Transformers wraps this checkpoint's BF16
vision Linears as `FP8Linear` with an uninitialized scale (its FP8 skip-list does not match them), so the fingerprint
differs between loads. The vision tower is outside the search, so the Plan is not affected.

`write_minimax_m3_vllm_checkpoint.py` is a stopgap until Quark's safetensors export writes checkpoint-format names
for Transformers 5 models. It patches the source checkpoint shard by shard without loading the model: it quantizes
the routed experts of the selected MoE layers to their scheme (`mxfp4` or `mxfp8_e4m3`) with Quark's own weight
quantizer and packing, keeps the source's MXFP8 layers byte for byte, and writes a Quark `quantization_config` that vLLM's Quark loader reads. Quark's
`import_model_from_safetensors` cannot reload that checkpoint, so `--verify-reload` does not apply; score it in vLLM.
`run_planner.py --export` rejects MiniMax-M3 for the same reason.

Reference numbers for `MiniMax-M3.1-Flash-deNvfp4` (about 790 GiB on disk) on 4 MI355X GPUs with
vLLM `0.32.0rc1` (`77154ca`):

| Stage | Time | Result |
| --- | --- | --- |
| HF load | About 6 minutes | About 786 GiB over 4 GPUs with the default `--multi-gpu auto` |
| Decision Space | Seconds | 57 Decision Units, one per MoE layer |
| Sensitivity Profile | About 11 minutes | |
| Search | About 1 minute | Top-1: `mxfp4` in 39 MoE layers, `native` in 18; 7.96 effective bits |
| Plan selection (vLLM, TP 4) | About 3 minutes | Longer when the checkpoint is not in the page cache |
| vLLM checkpoint | About 35-40 minutes | About 400 GB |

These numbers were measured with an earlier strategy that chose `native` or `mxfp4` per layer. With this strategy the
search assigns `mxfp8_e4m3` to 6 of the 57 MoE layers and `mxfp4` to the others (4.67 effective bits), and the
checkpoint is about 242 GB. Its `mxfp8_e4m3` routed experts need a vLLM with Quark MXFP8 MoE support (for example
the `TRITON_MXFP8` backend of vLLM `main` 3b95523ed). Older builds, including vLLM `0.32.0rc1`, cannot load the
checkpoint at all: their Quark MoE loader rejects the `mxfp8_e4m3` layers.

Load the HF model on GPUs: Transformers keeps the checkpoint's pre-quantized MXFP8 layers as FP8 only on GPU, and the
planner records them as pre-quantized. With the vLLM evaluator, the fake-quantized forward pass needs memory beyond
the weights and KV cache: at `--tensor-parallel-size 4`, `--gpu-memory-utilization 0.9` ran out of memory while
`0.75` left enough headroom. The Quark fake-quant plugin needs a vLLM build whose `reshape_and_cache` matches it;
vLLM 0.32.1 and later do not.

PPL of MiniMax-M3 in vLLM varies by several percent between runs, even within one engine: the baseline and the
top-1 candidate have measured from 76.1 against 70.8 to 68.5 against 69.4, and the written checkpoint from 61.3 to
65.6 in plain vLLM. That noise is larger than the expected loss of the top-1 assignment (about 1%), so the `ppl` gate
does not measure the real quantization loss on this model yet. Greedy generation repeats after a correct start with
both the source and the quantized checkpoint.

## Strategy reference

### Schemes and budget

By default every searchable unit considers all six schemes; see [Decision Space](#decision-space) to search a
subset. The planner reuses Quark's quantization templates and follows their underscore naming (`mxfp4_fp8`,
corresponding to Quasar's `mxfp4-fp8`).

| Scheme | Weight | Input activation |
| --- | --- | --- |
| `native` | Original BF16/FP16 | Unquantized |
| `fp8` | Static per-tensor FP8 | Static per-tensor FP8 |
| `ptpc_fp8` | Static per-channel FP8 | Dynamic per-token FP8 |
| `mxfp4_fp8` | Static MXFP4 | Static per-tensor FP8 |
| `mxfp4` | Static MXFP4 | Dynamic MXFP4 |
| `mxfp8_e4m3` | Static MXFP8 (E4M3) | Dynamic MXFP8 (E4M3) |

The `effective_bits` budget includes packed weights and scales. Both MXFP4 schemes use 4.25 bits per weight and
`mxfp8_e4m3` uses 8.25 bits per weight, each including one 8-bit E8M0 scale per 32 weights. The planner offers the MX
schemes only to Decision Units whose Linear input dimensions are divisible by 32, as required by Quark's MX
export/reload layout. MXFP4 activation quantization requires a GPU; MXFP8 also runs on CPU.

### Decision Space

`native` leaves a module unquantized, keeping its weights in the model's original dtype, and is always a candidate for
every searchable unit. By default each unit also considers every MI355 scheme the planner supports (`fp8`,
`ptpc_fp8`, `mxfp4_fp8`, `mxfp4`, `mxfp8_e4m3`). To search a subset, list the schemes in
`decision_space.quantization_formats`; the order does not matter, and `native` is included whether or not it is listed:

```json
"decision_space": {
  "exclude_patterns": [],
  "quantization_formats": ["fp8", "mxfp4"]
}
```

Unsupported or misspelled schemes are rejected when the Strategy is loaded.

To give some modules their own candidates, add `decision_space.module_search_spaces`. Each rule matches modules by name
(the same patterns as `exclude_patterns`) and replaces the global set for them; modules no rule matches are still
searched with the global `quantization_formats`. `native` is a candidate of every rule unless the rule sets
`"allow_no_quant": false`, in which case search must pick one of the rule's schemes (one scheme then fixes the matched
modules to it). Exclusions always win, so to search only some modules, match them with a rule and exclude the rest; a
rule that also matches excluded modules logs a warning naming them. For example, to search only the attention of a
Qwen3 model, with FP8 as the only quantized candidate:

```json
"decision_space": {
  "exclude_patterns": ["*.mlp.*"],
  "module_search_spaces": [
    {"module_name_patterns": ["*.self_attn.*"], "quantization_formats": ["fp8"]}
  ]
}
```

`decision_space.json` records each rule with its resolved schemes and the Decision Units it decides. Patterns must
each match at least one Linear, every rule must decide at least one searchable module (a rule whose modules are all
excluded, or whose schemes none of its modules' shapes support, is an error), no module may be matched by two rules,
and with `deployment_backend: vllm` the members of a fused group (`q/k/v_proj`, `gate/up_proj`) must be matched by the
same rule or by none.

### Calibration

`calibration.sync_moe_expert_input_amax` (default `false`, as in Quark) gives the routed experts of one MoE layer one
static input scale per projection after calibration (the max over the experts), which is what vLLM's FusedMoE deploys.
Only the HF evaluator needs it. Set it to `true` when all of these hold:

- `plan_selection.evaluator.backend` is `hf`;
- the target deployment is vLLM (`deployment_backend.name` is `vllm`);
- the model is a MoE whose routed experts are searched (validated on `qwen3_5_moe`);
- the candidate schemes include a static-activation scheme (`fp8`, `mxfp4_fp8`).

Without it, the HF evaluator calibrates each expert's static input scale on only the calibration tokens routed to it,
so it does not evaluate what vLLM deploys and overstates the error of those schemes. The planner rejects the field
with any other `deployment_backend.name` (with `no_fusion` the sync would merge the scales of experts that got
different schemes); it does not check the other conditions for you. With `plan_selection.evaluator.backend: vllm` the field is not needed, because vLLM itself shares the scale
per layer. The field has no effect on dense models or on dynamic (`mxfp4`, `mxfp8_e4m3`, `ptpc_fp8`) and weight-only schemes. When
set, the QConfig (`qconfig.json`, `--export`) also carries the synced scales.

### Sensitivity profile

`sensitivity_profile.method` selects exactly one sensitivity method:

- `output_fisher` (default in the examples): the Fisher-weighted output perturbation `sum((dL/dy * (y_q - y)) ** 2)`
  over the calibration tokens. It runs one forward and backward pass per batch of calibration sequences; profiling
  `mxfp4` needs a GPU.
- `weight_mse`: the relative weight QDQ error of each unit. It does not run the model.
- `logit_kl`: the mean per-token `KL(native || quantized)` of the logits on the calibration tokens, with only that unit's
  weights and inputs quantized. It runs one forward per calibration sequence for every quantized `(unit, scheme)` pair, and keeps
  the native logits (`num_samples * max_length * vocab_size * 2` bytes for BF16; about 2.5 GB for Qwen3 at 16 x 512
  tokens) on the GPU when they fit in half of its free memory, else in host memory, which is several times slower.

Methods live in `quark/experimental/torch/mixed_precision_planner/sensitivity_methods/` and are listed in its
`SENSITIVITY_METHODS` mapping. A method that runs the model on data declares `requires_calibration`; the
`sensitivity-profile` stage then also loads or writes `calibration_tokens.json` and binds the profile to those tokens.
`sensitivity_profile.batch_size` (default 1) sets how many calibration sequences such a method runs per pass; a larger
batch is faster and uses more activation memory, and does not change the scores. `output_fisher` also runs on models
with pre-quantized FP8 Linears, such as MiniMax-M3's MXFP8 layers: they keep their forward and pass the gradient of
their dequantized weight in backward.

### Search

Top-K search requires candidates to differ on the configured highest-impact Decision Space units. The selected unit IDs
and minimum difference count are recorded in `candidates.json`.

### Plan selection

The deployment backend alone defines the Decision Space; changing the evaluator does not rewrite its units or
invalidate profiling and search artifacts. A vLLM evaluator currently requires a Decision Space built for the vLLM
deployment backend because its fused QKV and gate/up modules do not preserve the independent schemes and scale domains
of `no_fusion`. Its profile scores those physical fused tensors. `--tensor-parallel-size` above 1 is accepted only when
every candidate scheme keeps its scales when the weights are sharded (MX formats such as `mxfp4`, with block-aligned shards); other
schemes are rejected so the scale domains remain exact. Incompatible bindings fail before evaluation instead of
silently shrinking the search space or rewriting an assignment.

The HF evaluator reuses the profiling model for its baseline and loads one fresh model per candidate.

`plan_selection.quality_metrics` lists the quality gates; a candidate is eligible only if it passes all of them, and
`selection_policy` (`lowest_effective_bits`) picks among the eligible ones. Each entry has a `name`, a
`max_degradation`, and metric-specific `options`:

| Metric | Degradation | Evaluators | Inputs |
| --- | --- | --- | --- |
| `ppl` | Relative PPL increase | `hf`, `vllm` | `eval_tokens` (`eval_tokens.json`) |
| `kl` | Mean full-vocabulary KL(baseline \|\| candidate) per position, in nats | `hf` | `eval_tokens` |
| `gsm8k` | Relative drop of greedy few-shot accuracy | `vllm` | `options.num_questions` (and `num_shots`, `max_new_tokens`, `revision`), `gsm8k_prompts.json` |

```json
"quality_metrics": [
  {"name": "ppl", "max_degradation": 0.02},
  {"name": "gsm8k", "max_degradation": 0.03, "options": {"num_questions": 500}}
]
```

`ppl` and `kl` share the Wikitext-2 manifest configured by `eval_tokens`; every chunk starts with the `bos_token` of the
tokenizer when it has one. `kl` keeps the baseline's logits in host memory in the model's dtype (about 0.8 GB per
2048-token BF16 chunk for a 200k vocabulary). Pairing a metric with an evaluator that cannot run it is rejected when the Strategy loads.
Metrics live in `quark/experimental/torch/mixed_precision_planner/quality_metrics/` and are listed in its
`QUALITY_METRICS` mapping.

## Running stages with `quark-cli`

The planning workflow, up to `qconfig.json`, is also available through `quark-cli`:

```bash
quark-cli torch-mixed-precision run \
  --model-dir Qwen/Qwen3-0.6B-Base \
  --strategy examples/torch/experimental/mixed_precision_planner/qwen3/strategy.json
```

Replace `run` with one of these stages that can be replayed independently:

- `decision-space`
- `sensitivity-profile`
- `search`
- `select-best-plan`
- `build-qconfig`

## Model loading and reproducibility

Hub model IDs are resolved once to a commit-specific local snapshot shared by profiling and evaluation.
Use `--model-revision` to request a particular Hub revision.
The saved token and prompt manifests are directly replayable; set the calibration, `eval_tokens`, and metric `revision`
fields to concrete dataset revisions when they must also be regenerated from Strategy alone.

On a GPU `--device`, every HF load of the source model (profiling, HF evaluation, and the pre-vLLM model check) shards
the model by layer over the visible GPUs; select GPUs with `HIP_VISIBLE_DEVICES` (expose one GPU to run on a single
card). `--multi-gpu auto` (default) uses the Transformers `device_map="auto"` placement and `--multi-gpu balanced` uses
Quark's auto-adjusted map. `--device` only chooses where inputs go; `--device cpu` keeps the whole model on the CPU.
CPU offload is not supported: offloaded weights are `meta`, so a model that does not fit on the visible GPUs is
rejected when the Decision Space is built.

## Relation to the Roofline search

The existing `experimental/torch/mix_precision` package remains the Roofline search implementation. Both paths reuse
Quark's vLLM fake-quant worker, but they do not share planner artifacts or runtime state.
