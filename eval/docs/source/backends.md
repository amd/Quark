# Backends

Each backend's `args` mirror its own command line at the version quark-eval pins (see
[Backend args](overview.md#backend-args) for the rules), and they are checked against that
version (see [Args match the backend version that runs](overview.md#args-match-the-backend-version-that-runs)). A key is the backend's long option
name without `--`, exactly as the backend spells it; anything not listed here is rejected
before the run starts. The **Refused** tables list option names the backend has but quark-eval
will not pass, with the reason. An option a newer release of the backend added, not listed
here yet, can go in the workload's [`extra_args`](overview.md#extra_args-the-unvalidated-escape-hatch),
unvalidated.

The same information, for the backends installed where you run it (plugins included), comes
from the command line: `quark-eval ls` lists them, and `quark-eval <backend> info` shows one
backend's upstream project, documentation, license, the exact version its `uv.lock` pins and
the version installed in the interpreter it will run in, the command it runs, whether it needs a served endpoint, notes, and these tables (`--json` for a
script).

## Platforms

quark-eval runs on Linux and Windows ([Platforms](install.md#platforms)); a backend runs where
its evaluator does. CI runs each one's end-to-end case (`tests/e2e`, a tiny model) on Linux
and, on CPU, on Windows. A workload for a backend that does not run on the host fails
before anything runs (dry runs included), saying why; `quark-eval <backend> info` shows it
too. A backend declares it with `unsupported_hosts`, the same way every pluggable part of
quark-eval does ([Adding a backend](adding_a_backend.md)).

| Backend | Linux | Windows | Notes |
|---|---|---|---|
| lm-eval | yes | yes | in-process, served and ONNX; on Windows on CPU or an AMD GPU (ROCm), see [Backend environments](install.md#backend-environments) |
| nemo | yes | **no** | NeMo Evaluator imports the POSIX-only `fcntl` module (`nemo_evaluator/engine/checkpoint.py`), so `nel` fails at start on Windows |
| bfcl | yes | yes | |
| evalscope | yes | yes | its code-execution sandboxes (humaneval, live_code_bench) import the POSIX-only `resource` module when they run, so those benchmarks fail on Windows; the others run |
| echo | yes | yes | |

## lm-eval

[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), run as
`python -m lm_eval run`. The keys are the options of `lm_eval run` declared in
`lm_eval/_cli/run.py` at the commit pinned in `src/quark_eval/backends/lmeval/pyproject.toml`.
A workload with an `api` service runs served (`--model local-completions`, or the engine's
`source`); one with a `pytorch` service, or with no service, runs in-process (`--model hf`).
lm-eval posts to its `base_url` as given, so a base URL (`.../v1`) gets the model's route
(`/completions`, or `/chat/completions` for a chat model); a full route is kept as is. The
service's `api_key` reaches lm-eval as `OPENAI_API_KEY`, never on its command line.

### lm-eval args

| Key | Type | What it does |
|---|---|---|
| `model` | string | Model name (default: hf); quark-eval picks it from the service engine when unset. |
| `model_args` | mapping | Model arguments, merged over what the service supplies (base_url and model, or pretrained). |
| `apply_chat_template` | true/false or string | Apply chat template to prompts (optional template name). |
| `limit` | number | Limit examples per task (integer count or fraction). |
| `use_cache` | string | Path to cache model responses (skips repeated inference). |
| `num_fewshot` | integer | Number of examples in few-shot context. |
| `batch_size` | integer or string | Batch size: 'auto', 'auto:N' (auto-tune N times), or integer (default: 1). |
| `max_batch_size` | integer | Maximum batch size when using batch_size auto. |
| `device` | string | Device to use (e.g. cuda, cuda:0, cpu, mps); quark-eval sets cpu for an in-process model when unset. |
| `gen_kwargs` | mapping | Generation arguments (temperature, max_gen_toks, until, ...). |
| `log_samples` | true/false | Save all model outputs and documents for post-hoc analysis. |
| `samples` | mapping of task to list of integer, or string | Task names mapped to sample indices, e.g. {task1: [0, 1, 2]}. Incompatible with limit. |
| `cache_requests` | true/false, `refresh` or `delete` | Cache preprocessed prompts: true, refresh or delete. |
| `check_integrity` | true/false | Run task test suite validation. |
| `system_instruction` | string | Add custom system instruction. |
| `fewshot_as_multiturn` | true/false | Use fewshot as multi-turn conversation. Auto-enabled with apply_chat_template; false disables it. |
| `include_path` | string | Additional directory for external tasks. |
| `plugins` | list of string | Plugin modules to import before evaluation so their @register_* decorators run. |
| `verbosity` | string | (Deprecated) Log level. Use the LMEVAL_LOG_LEVEL environment variable instead. |
| `write_out` | true/false | Print prompts for first few documents. |
| `show_config` | true/false | Display full task configuration after evaluation. |
| `wandb_args` | mapping | Weights & Biases init arguments. |
| `wandb_config_args` | mapping | Weights & Biases config arguments. |
| `trackio_args` | mapping | Trackio init arguments (e.g. project: my-evals). |
| `hf_hub_log_args` | mapping | Hugging Face Hub logging arguments. |
| `predict_only` | true/false | Save predictions only, skip metric computation. |
| `seed` | integer or string | Random seeds: one integer for all four, or 'python,numpy,torch,fewshot' with None to leave one unset. |
| `trust_remote_code` | true/false | Allow executing remote code from Hugging Face Hub. |
| `confirm_run_unsafe_code` | true/false | Confirm understanding of unsafe code execution risks. |
| `metadata` | mapping | Arguments merged with model_args; required for some tasks such as RULER. |

### lm-eval refused

| Refused key | Why |
|---|---|
| `tasks` | is set by quark-eval from the workload's tasks. |
| `output_path` | is set by quark-eval: results go under output_dir. |
| `config` | is lm-eval's own config file; quark-eval builds the lm_eval command from its own config, so put those settings in args. |

## nemo

[NeMo Evaluator](https://github.com/NVIDIA-NeMo/Evaluator), run as `nel eval run`. quark-eval
pins a fork that adds an entry-point plugin system
([thiagocrepaldi/NVIDIA-Nemo-Evaluator](https://github.com/thiagocrepaldi/NVIDIA-Nemo-Evaluator)).
It needs an `api` service. Like `nel eval run` itself, it has two modes:

- **Config mode** (the default). quark-eval writes NeMo's own config file
  (`nemo_eval.yaml` in the workdir: the `model` service pointed at the workload's endpoint,
  one `benchmarks` entry per task with `solver: {type: simple, service: model}` (a solver
  you set keeps its own `type`; `service: model` is added unless it is an `oracle`, which
  takes none), `output.dir`, a local cluster) and runs every task in one
  `nel eval run nemo_eval.yaml`. The NeMo sections you put in `args` (`services`,
  `benchmarks`, `sandboxes`, `output`) are merged into that file under NeMo's own key names,
  as written: an explicit `null` reaches NeMo (`shuffle_seed: null` keeps the dataset order).
  `override` reaches nel as `--override`, which works here.
  - **`config_file`**: your own NeMo config file is the base, layered under quark-eval's
    through NeMo's `defaults:` composition. quark-eval only points its `model` service at the
    workload's endpoint, sets the output directory and runs on the local cluster; it clears
    the fields of a server `model` service (a `vllm` one's `port`, ...) and of a docker or
    slurm cluster, which the `api` service and the local cluster reject. A `conf/` directory
    next to your file is linked into the workdir, so its `defaults:` fragments resolve as when
    you run the file yourself. The file's benchmarks run as written: a custom benchmark from
    `ext` is rejected here, since quark-eval does not rewrite them to `<file>:<name>`.
- **Quick mode** (`bench` set). `nel eval run --bench <bench>` with nel's quick-mode flags
  under their command-line names; the workload runs that one benchmark. nel ignores
  `--override` here, so it is refused.

A setting of the other mode is rejected with where it lives in yours (`max-problems` →
`benchmarks[].max_problems` in config mode). The API key reaches nel through its environment
(`${QUARK_EVAL_NEMO_API_KEY}` in the config file, `NEMO_API_KEY` in quick mode), never its
command line or the config file.

```yaml
- backend: nemo                         # config mode
  tasks: [gsm8k, mmlu]
  args:
    services:
      model: { generation: { temperature: 0.0, max_tokens: 512 } }
    benchmarks:
      - { name: gsm8k, max_problems: 20, fewshot: 5 }
    override: ["benchmarks.1.repeats=3"]
- backend: nemo                         # quick mode
  tasks: [gsm8k]
  args: { bench: gsm8k, max-problems: 20, temperature: 0.0 }
```

### nemo args

| Key | Type | What it does |
|---|---|---|
| `bench` | string | Quick mode: run this one benchmark with nel's --bench flags. Leave out for config mode. |
| `repeats` | integer | Quick mode: number of times each problem is run. |
| `max-problems` | integer | Quick mode: run at most this many problems. |
| `system-prompt` | string | Quick mode: system prompt sent with every problem. |
| `temperature` | number | Quick mode: sampling temperature (nemo's default: 0.0). |
| `max-tokens` | integer | Quick mode: maximum tokens to generate per response. |
| `config_file` | string | Config mode: your own NeMo config file; quark-eval points its model service at the workload's endpoint. |
| `services` | mapping (NeMo services) | Config mode: NeMo's services; services.model is the workload's endpoint (set generation, proxy, ...). |
| `benchmarks` | list of NeMo benchmarks | Config mode: per-task NeMo benchmark settings, matched to tasks by name. |
| `sandboxes` | mapping | Config mode: NeMo's named sandboxes. Checked by NeMo. |
| `output` | mapping (NeMo output) | Config mode: NeMo's output settings (report, export, trajectories, ...). |
| `override` | list of string | Config mode: NeMo config overrides in dot notation, key=value; each item becomes one --override. |
| `resume` | true/false | Resume a partially completed evaluation. |
| `verbose` | true/false | Verbose output. |

### nemo refused

| Refused key | Why |
|---|---|
| `model-url`, `model-id`, `api-key` | is set by quark-eval from the workload's service. |
| `output-dir` | is set by quark-eval: results go under output_dir. |
| `dry-run` | is quark-eval's own: run quark-eval with --dry-run. |
| `submit`, `background` | would run nemo outside quark-eval, which waits for it and then reads its results. |
| `cluster` | is set by quark-eval: nemo runs locally (NEL_INNER_EXECUTION=1). |

### nemo config sections

Inside the config-mode sections, quark-eval checks these NeMo fields by name and type (NeMo's
`extra="forbid"` models in `nemo_evaluator/config/`); the deeper sections marked *NeMo* are
passed through and checked by NeMo itself when `nel` starts, before any request.

| Section | Fields |
|---|---|
| `services.model` | `generation` (`temperature` 0–2, `top_p` 0–1, `max_tokens` > 0, `seed`, `stop`, `frequency_penalty` / `presence_penalty` −2–2), `max_input_tokens`, `max_output_tokens`, `tokenizer`, `health_path`, `proxy` (*NeMo*). `type`, `url`, `protocol`, `model`, `api_key` are set by quark-eval. |
| `services.<other>` | any NeMo service (a judge, ...), *NeMo* |
| `benchmarks[]` | `name` (a task), `repeats`, `max_problems`, `max_concurrent`, `fewshot`, `context_window`, `timeout`, `skip_failed`, `max_system_retries`, `instruction_template`, `verifier`, `shuffle_seed`; `solver`, `sandbox`, `scoring`, `params` (*NeMo*) |
| `output` | `timestamped`, `progress_interval`, `report`, `export`, `export_config`, `trajectories` (*NeMo*). `dir` is set by quark-eval. |

## bfcl

The [Berkeley Function Calling Leaderboard](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard)
(`bfcl-eval`), run as `bfcl generate` then `bfcl evaluate` (see
[Getting started with BFCL](getting_started_bfcl.md)). The flag keys are the options declared
in `bfcl_eval/__main__.py` of the release pinned in
`src/quark_eval/backends/bfcl/pyproject.toml`; `test_case_ids_to_generate` and
`REMOTE_OPENAI_TOKENIZER_PATH` are the file and environment variable bfcl reads. It needs an
`api` service.

bfcl sends the service's `api_key` with its requests, but before generating it waits for the
server by polling `<url>/models` without it, and keeps polling until that answers 200. So bfcl
never starts against a server that requires a key on `/models` (vLLM or SGLang started with
`--api-key`): the run waits with no error. Evaluate such a model through a server that does not
require one for `/models`.

### bfcl args

| Key | Type | What it does |
|---|---|---|
| `model` | string | BFCL model name (`bfcl models` lists them); defaults to the service's engine.id. |
| `temperature` | number | The temperature parameter for the model (bfcl's default: 0.001). |
| `include-input-log` | true/false | Include the fully-transformed model input in the inference log. |
| `exclude-state-log` | true/false | Exclude the per-turn API state from the inference log (multi-turn categories). |
| `num-threads` | integer | The number of parallel requests to the server. |
| `local-model-path` | string | Local directory with the model's config/tokenizer/weights. |
| `allow-overwrite` | true/false | Allow overwriting existing results for regeneration. |
| `run-ids` | true/false | Also run the entries in test_case_ids_to_generate.json; on whenever test_case_ids_to_generate is set. |
| `partial-eval` | true/false | Grade only the entries present in the result files (evaluate); defaults to run-ids. |
| `test_case_ids_to_generate` | mapping of category to list of string | Contents of bfcl's test_case_ids_to_generate.json: a category mapped to its test ids. |
| `REMOTE_OPENAI_TOKENIZER_PATH` | string | bfcl's environment variable: the tokenizer self-hosted handlers use. |

### bfcl refused

| Refused key | Why |
|---|---|
| `limit`, `num_fewshot` | is not a bfcl option; select test entries with test_case_ids_to_generate. |
| `backend`, `num-gpus`, `gpu-memory-utilization`, `enable-lora`, `max-lora-rank`, `lora-modules` | configures the server bfcl would launch; quark-eval always passes --skip-server-setup and uses your running server, so set it on that server. |
| `test-category` | is set by quark-eval from the workload's tasks. |
| `skip-server-setup` | is always set by quark-eval. |
| `result-dir`, `score-dir` | is set by quark-eval: results go under output_dir. |

## evalscope

[EvalScope](https://github.com/modelscope/evalscope), run as `evalscope eval` (see
[the EvalScope page](evalscope.md)). The keys are the options of `evalscope eval` declared in
`evalscope/arguments.py` of the release pinned in `src/quark_eval/backends/evalscope/pyproject.toml`,
with EvalScope's hyphens (`eval-batch-size`). It needs an `api` service.

### evalscope args

| Key | Type | What it does |
|---|---|---|
| `eval-batch-size` | integer | Number of requests in flight. |
| `generation-config` | mapping | Sampling settings sent with every request, as JSON. Keep one key: an empty one makes EvalScope greedy. |
| `dataset-hub` | string | Where datasets come from: modelscope (EvalScope's default) or huggingface. |
| `dataset-args` | mapping | Per-dataset settings in EvalScope's shape: {dataset: {...}}. |
| `limit` | integer or number | Maximum samples per subset; a value below 1 is a fraction. |
| `repeats` | integer | Times each sample runs. |
| `seed` | integer | Seed of EvalScope's own random number generators; use generation-config.seed per request. |
| `ignore-errors` | true/false | Drop samples that fail instead of stopping the run. |
| `rerun-review` | true/false | Re-score the cached predictions. |
| `debug` | true/false | EvalScope's debug mode. |
| `use-cache` | string | An earlier run's runs/<timestamp> directory, relative to the work directory; reuses its predictions. |

### evalscope refused

| Refused key | Why |
|---|---|
| `model`, `model-id` | is set by quark-eval from services.<name>.engine.id. |
| `eval-type` | is fixed to openai_api: quark-eval runs against a served endpoint. |
| `api-url` | is set by quark-eval from services.<name>.engine.url. |
| `api-key` | is set by quark-eval from services.<name>.engine.api_key. |
| `datasets` | is set by quark-eval from workloads[].tasks. |
| `work-dir` | is set by quark-eval: results go under output_dir. |
| `no-timestamp` | is not allowed: quark-eval reads the report from the <timestamp>/ directory. |
| `eval-backend` | is fixed to EvalScope's Native backend, whose reports quark-eval reads. |
| `eval-config` | configures EvalScope's other eval backends, which quark-eval does not run. |

## echo

A dependency-free demo backend: it runs a real subprocess that scores each task
deterministically from its name. It needs no service and takes no `args`.
