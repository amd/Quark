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
| evalscope | yes | yes | its code-execution sandboxes (humaneval, live_code_bench) import the POSIX-only `resource` module when they run, so those benchmarks fail on Windows; the others run, except `scicode_verified`, which grades in Docker sandboxes and has been run on Linux only ([EvalScope page](evalscope.md#scicode-verified)) |
| harbor | yes | **no** | Harbor runs every trial as Linux containers through `docker compose`, on the host's Docker daemon |
| pier | yes | **no** | Pier, a Harbor fork, runs every trial as Linux containers through `docker compose`, on the host's Docker daemon |
| swe-bench | yes | **no** | the SWE-bench harness imports the POSIX-only `resource` module (`swebench/harness/run_evaluation.py`); both tools also need a Docker daemon on the host |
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
  runtime: { kind: subprocess }
  tasks: [gsm8k, mmlu]
  args:
    services:
      model: { generation: { temperature: 0.0, max_tokens: 512 } }
    benchmarks:
      - { name: gsm8k, max_problems: 20, fewshot: 5 }
    override: ["benchmarks.1.repeats=3"]
- backend: nemo                         # quick mode
  runtime: { kind: subprocess }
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
| `judge` | mapping | The LLM judge of the benchmarks that have one: {strategy, models, contract, repeats, ...}; each model's key from the environment variable its api_key_env names. EvalScope's `--judge` keys, but a model's `api_key`, which is refused: quark-eval passes the key in `evalscope eval`'s environment, never on its command line, and fails a run whose reviews show a judge request left unanswered ([AA-LCR](evalscope.md#aa-lcr)). |
| `sandbox` | mapping | The sandbox code benchmarks grade in: {enabled, engine, default_config, manager_config, pool_size}, EvalScope's `--sandbox` keys. With the Docker engine and no `manager_config.base_url` (a remote ms-enclave server), quark-eval pings the daemon before the run; with the sandbox on, it fails a run whose log shows a step left ungraded, and `use-cache` needs `rerun-review: true`. |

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
| `use-sandbox`, `sandbox-type`, `sandbox-manager-config` | is deprecated in EvalScope for --sandbox: set args.sandbox. |
| `judge-strategy`, `judge-model-args` | is deprecated in EvalScope for --judge: set args.judge. |

## harbor

[Harbor](https://github.com/harbor-framework/harbor), run as `harbor download` per registry
dataset, then one `harbor run --config job.yaml` over all the workload's datasets (see the
[execution workflow](harbor_workflow.md)). An agent drives the workload's served model inside
per-task Docker containers, so it needs a served endpoint and a Docker daemon. quark-eval writes
Harbor's job config (`job.yaml`), the full record of the run: the keys use the `JobConfig` names
of `harbor/models/` at the release pinned in `src/quark_eval/backends/harbor/pyproject.toml`, and
the dataset filters the `DatasetConfig` names, applied to each of the workload's datasets. CI
checks every key, and every section's, against the pinned Harbor's own models and `harbor run`'s
options (`python -m quark_eval.upstream harbor`). A `harbor run` flag that sets one of these keys
(`-k`, `--ak`, `--ae`, `--n-tasks`, `--extra-docker-compose`, ...) is refused in `extra_args`,
naming the key that sets it. quark-eval rewrites
no path in `args`: Harbor resolves a relative one (`environment.extra_docker_compose`,
`environment.mounts`, ...) from its working directory, `<output_dir>/workloads/<id>/`, so use
absolute paths. Any `extra_args` make a run not `leaderboard_comparable`. The trial containers
do not carry the run's `containers.labels` yet, so a run that sets them refuses a harbor workload
before any work (see [Labels](services.md#labels)); label the server quark-eval launches with its
`runtime.labels`.

### harbor args

| Key | Type | Description |
|---|---|---|
| `n_attempts` | integer | Trials per task (at least 1). |
| `n_concurrent_trials` | integer | Trials run at once (at least 1); each task's CPU/memory limits times this must fit the host. |
| `quiet` | true/false | Suppress Harbor's per-trial progress output. |
| `debug` | true/false | Harbor debug logging. |
| `skip_credential_checks` | true/false | Defer the agent's credential checks to when it runs. |
| `timeout_multiplier` | number | Scales every task timeout. |
| `agent_timeout_multiplier` | number | Scales the agent timeout only. |
| `verifier_timeout_multiplier` | number | Scales the verifier timeout only. |
| `agent_setup_timeout_multiplier` | number | Scales the agent setup timeout only. |
| `environment_build_timeout_multiplier` | number | Scales the environment build timeout only. |
| `retry` | HarborRetry | Harbor's RetryConfig. |
| `environment` | HarborEnvironment | Harbor's EnvironmentConfig. |
| `verifier` | HarborVerifier | Harbor's VerifierConfig. |
| `agents` | list of Terminus2Agent or MiniSweAgent or OracleAgent | Exactly one agent: terminus-2 (the default), mini-swe-agent or oracle, with its options. |
| `n_tasks` | integer | Run only the first this many tasks of each dataset (at least 1). |
| `task_names` | list of string | Run only the tasks matching these names (globs), in each dataset. |
| `exclude_task_names` | list of string | Skip the tasks matching these names (globs), in each dataset. |
| `yes` | true/false | Answer Harbor's prompts with yes (harbor run --yes), e.g. to pass a task's host variables in. |

### harbor refused

| Refused key | Why |
|---|---|
| `config` | is the job.yaml quark-eval generates. |
| `job_name`, `job-name` | is set by quark-eval: one job per workload. |
| `jobs_dir`, `jobs-dir` | is set by quark-eval: results go under output_dir. |
| `datasets`, `tasks`, `path`, `name`, `version`, `ref`, `registry_url`, `registry_path`, `repo`, `dataset`, `task`, `registry-url`, `registry-path`, `task-git-url`, `task-git-commit` | is set by quark-eval from the workload's tasks. |
| `overwrite`, `download_dir` | is set by quark-eval: datasets go under the workdir. |
| `model`, `base-url`, `api-key-name`, `skip-model-parsing-and-provider-mapping`, `sm` | is set by quark-eval from the workload's service. |
| `agent`, `agent-import-path` | replaces the generated agent and drops its endpoint; set agents[0].name. |
| `environment-import-path`, `verifier-import-path`, `plugin`, `pk`, `plugin-kwarg` | loads custom code by import path; quark-eval's Harbor backend does not support it, and a quark_ext bundle cannot supply it. |
| `dry-run`, `print-config` | is quark-eval's own: run quark-eval with --dry-run. |
| `disable-verification`, `install-only`, `install_only` | would leave nothing to score. |
| `upload`, `launch`, `public`, `private`, `share`, `share-user`, `org`, `use-static-ip`, `credential-mode`, `one-off-secret`, `stored-secret`, `no-secrets`, `registry-secret` | is a Harbor Hub setting; quark-eval keeps results local. |
| `extra_instructions`, `extra_instruction_paths`, `extra-instruction`, `extra-instruction-path` | changes every task's instruction; quark-eval's Harbor backend does not support it. |
| `metrics` | replaces Harbor's score; quark-eval reports Harbor's own. |
| `diff`, `source_jobs` | derives the job from another job; quark-eval's Harbor backend does not support it. |
| `user_agent`, `user-agent`, `user-model`, `uk`, `user-agent-kwarg`, `user-persona-path`, `user-prompt-template-path`, `bridge`, `bridge-prompt-path`, `bk`, `bridge-kwarg` | runs a simulated user, which Terminal-Bench does not use; quark-eval's Harbor backend does not support it. |
| `resume-trajectory`, `load-trajectory` | starts the agent from another run's session; quark-eval's Harbor backend does not support it. |
| `mcp-config`, `skill`, `skills` | gives the agent tools the benchmark does not define; quark-eval's Harbor backend does not support it. |
| `n-concurrent-agents` | caps one agent among several; a workload runs one agent: set n_concurrent_trials. |
| `artifacts`, `artifact` | copies files out of the trial containers; quark-eval's Harbor backend does not support it. |
| `export-traces`, `no-export-traces`, `export-sharegpt`, `no-export-sharegpt`, `export-episodes`, `export-push`, `no-export-push`, `export-repo`, `export-instruction-metadata`, `no-export-instruction-metadata`, `export-verifier-metadata`, `no-export-verifier-metadata` | exports the job's traces as a dataset; quark-eval's Harbor backend does not support it. |
| `env-file` | is a file outside the run's config, so the result could not reproduce it: set args.environment.env. |
| `stream`, `no-stream` | opens an editor into a running trial; quark-eval runs unattended. |
| `ek`, `environment-kwarg` | configures another environment than Docker's; quark-eval's Harbor backend does not support it. |
| `override-tpu` | is a cloud environment's; quark-eval runs Harbor on the local Docker daemon. |
| `verifier-kwarg` | configures a custom verifier; quark-eval's Harbor backend does not support it. |
| `n-attempts` | is args.n_attempts here: set it there. |
| `n-concurrent` | is args.n_concurrent_trials here: set it there. |
| `silent` | is args.quiet here: set it there. |
| `skip-credential-checks` | is args.skip_credential_checks here: set it there. |
| `timeout-multiplier` | is args.timeout_multiplier here: set it there. |
| `agent-timeout-multiplier` | is args.agent_timeout_multiplier here: set it there. |
| `verifier-timeout-multiplier` | is args.verifier_timeout_multiplier here: set it there. |
| `agent-setup-timeout-multiplier` | is args.agent_setup_timeout_multiplier here: set it there. |
| `environment-build-timeout-multiplier` | is args.environment_build_timeout_multiplier here: set it there. |
| `max-retries` | is args.retry.max_retries here: set it there. |
| `retry-include` | is args.retry.include_exceptions here: set it there. |
| `retry-exclude` | is args.retry.exclude_exceptions here: set it there. |
| `ak`, `agent-kwarg` | is args.agents[0].kwargs here: set it there. |
| `effort` | is args.agents[0].kwargs.reasoning_effort here: set it there. |
| `api-format` | is args.agents[0].model_api_format here: set it there. |
| `ae`, `agent-env` | is args.agents[0].env here: set it there. |
| `allow-agent-host` | is args.agents[0].extra_allowed_hosts here: set it there. |
| `agent-include-logs` | is args.agents[0].include_logs here: set it there. |
| `agent-exclude-logs` | is args.agents[0].exclude_logs here: set it there. |
| `env` | is args.environment.type here: set it there. |
| `allow-environment-host` | is args.environment.extra_allowed_hosts here: set it there. |
| `force-build`, `no-force-build` | is args.environment.force_build here: set it there. |
| `delete`, `no-delete` | is args.environment.delete here: set it there. |
| `cpus` | is args.environment.cpu_enforcement_policy here: set it there. |
| `memory` | is args.environment.memory_enforcement_policy here: set it there. |
| `override-cpus` | is args.environment.override_cpus here: set it there. |
| `override-memory-mb` | is args.environment.override_memory_mb here: set it there. |
| `override-storage-mb` | is args.environment.override_storage_mb here: set it there. |
| `override-gpus` | is args.environment.override_gpus here: set it there. |
| `mounts`, `mounts-json` | is args.environment.mounts here: set it there. |
| `extra-docker-compose` | is args.environment.extra_docker_compose here: set it there. |
| `ve`, `verifier-env` | is args.verifier.env here: set it there. |
| `verifier-include-logs` | is args.verifier.include_logs here: set it there. |
| `verifier-exclude-logs` | is args.verifier.exclude_logs here: set it there. |
| `allow-verifier-host` | is args.verifier.extra_allowed_hosts here: set it there. |
| `enable-verification` | is Harbor's default; verification always runs. |
| `n-tasks` | is args.n_tasks here: set it there. |
| `include-task-name` | is args.task_names here: set it there. |
| `exclude-task-name` | is args.exclude_task_names here: set it there. |

### harbor sections

Each section is closed and typed, and checked against the Harbor model it mirrors at the pinned
release, so a misspelled key fails before any work instead of being ignored by Harbor.

| Section (Harbor model) | Keys | Refused |
|---|---|---|
| `retry` (`RetryConfig`) | `max_retries`, `include_exceptions`, `exclude_exceptions`, `wait_multiplier`, `min_wait_sec`, `max_wait_sec` |  |
| `environment` (`EnvironmentConfig`) | `type`, `force_build`, `delete`, `cpu_enforcement_policy`, `memory_enforcement_policy`, `override_cpus`, `override_memory_mb`, `override_storage_mb`, `override_gpus`, `mounts`, `extra_docker_compose`, `env`, `extra_allowed_hosts` | `import_path` loads custom code by import path; quark-eval's Harbor backend does not support it, and a quark_ext bundle cannot supply it.<br>`kwargs` configures another environment than Docker's; quark-eval's Harbor backend does not support it.<br>`stream` opens an editor into a running trial; quark-eval runs unattended.<br>`override_tpu` is a cloud environment's; quark-eval runs Harbor on the local Docker daemon.<br>`suppress_override_warnings` is deprecated in Harbor and has no effect. |
| `verifier` (`VerifierConfig`) | `override_timeout_sec`, `max_timeout_sec`, `include_logs`, `exclude_logs`, `env`, `extra_allowed_hosts` | `import_path` loads custom code by import path; quark-eval's Harbor backend does not support it, and a quark_ext bundle cannot supply it.<br>`kwargs` configures a custom verifier; quark-eval's Harbor backend does not support it.<br>`disable` would leave nothing to score. |
| `agents[0]`, every agent (`AgentConfig`) | `env`, `override_timeout_sec`, `override_setup_timeout_sec`, `max_timeout_sec`, `model_api_format`, `include_logs`, `exclude_logs`, `extra_allowed_hosts` | `model_name` is set by quark-eval from services.<name>.engine.id (engine.served_model_name for a server quark-eval launches) and engine.source.<br>`import_path` loads custom code by import path; quark-eval's Harbor backend does not support it, and a quark_ext bundle cannot supply it.<br>`base_url`, `model_api_key_name`, `skip_model_parsing` is set by quark-eval from the workload's service.<br>`n_concurrent`, `concurrency_group` caps one agent among several; a workload runs one agent: set n_concurrent_trials.<br>`skills`, `mcp_servers` gives the agent tools the benchmark does not define; quark-eval's Harbor backend does not support it.<br>`resume_trajectory`, `load_trajectory` starts the agent from another run's session; quark-eval's Harbor backend does not support it. |
| `agents[0].kwargs` of `terminus-2` (`Terminus2Options`) | `max_turns`, `parser_name`, `temperature`, `reasoning_effort`, `max_thinking_tokens`, `model_info`, `llm_kwargs`, `llm_call_kwargs`, `use_responses_api`, `enable_summarize`, `proactive_summarization_threshold`, `interleaved_thinking`, `disable_web_search`, `collect_rollout_details`, `store_all_messages`, `record_terminal_session`, `trajectory_config`, `tmux_pane_width`, `tmux_pane_height`, `suppress_max_turns_warning`, `session_id`, `session_id_headers` | `base_url`, `api_base` is set by quark-eval from the workload's service.<br>`llm_backend` is litellm, which reaches the workload's service; the tinker backend does not. |
| `agents[0].kwargs` of `mini-swe-agent` (`MiniSweAgentOptions`) | `version`, `config`, `cost_limit`, `max_tokens`, `reasoning_effort`, `disable_web_search`, `litellm_model_registry`, `session_id_headers` | `base_url` is set by quark-eval from the workload's service.<br>`skip_install` would run whatever mini-swe-agent the image has, not the release kwargs.version names.<br>`config_file` is a file outside the run's config, so the result could not reproduce it: inline it as kwargs.config.<br>`prompt_template_path` is a file outside the run's config, so the result could not reproduce it: inline it.<br>`litellm_model_registry_file` is a file outside the run's config, so the result could not reproduce it: inline it as litellm_model_registry. |
| `agents[0].name` | `terminus-2` (default), `mini-swe-agent`, `oracle` | another agent: none has a section yet. The oracle takes no `kwargs` and no `model_api_format`: it calls no model. |

Three of these hold another tool's settings, which quark-eval passes as given and does not check,
apart from the model and endpoint keys it sets itself: Terminus-2's `llm_kwargs` and
`llm_call_kwargs` (litellm's arguments, which have no closed set to check them against) and
mini-swe-agent's `config` (its own YAML). A misspelled key in them reaches litellm or
mini-swe-agent as written.

## pier

[Pier](https://github.com/datacurve-ai/pier), DeepSWE's harness, run as `pier run` with mini-swe-agent (see
[the Pier page](pier.md)). The keys are the options of `pier run` declared in `pier/cli/jobs.py` of the
commit pinned in `src/quark_eval/backends/pier/pyproject.toml`. It needs an `api` service (a server quark-eval
launches is refused: it listens on 127.0.0.1 only, which a task container cannot reach), except for the
`oracle` agent, which calls no model. `tasks` is one local dataset directory: Pier cannot download datasets.

### pier args

| Key | Type | What it does |
|---|---|---|
| `agent` | mini-swe-agent / oracle | The agent: mini-swe-agent (the default) calls the service's model; oracle applies each task's reference solution, calls no model and needs none. |
| `n-attempts` | integer | Number of attempts per trial (Pier's default: 1). |
| `timeout-multiplier` | number | Multiplier for task timeouts (Pier's default: 1.0). |
| `agent-timeout-multiplier` | number | Multiplier for agent execution timeout (overrides timeout-multiplier). |
| `verifier-timeout-multiplier` | number | Multiplier for verifier timeout (overrides timeout-multiplier). |
| `agent-setup-timeout-multiplier` | number | Multiplier for agent setup timeout (overrides timeout-multiplier). |
| `environment-build-timeout-multiplier` | number | Multiplier for environment build timeout (overrides timeout-multiplier). |
| `quiet` | true/false | Suppress individual trial progress displays. |
| `debug` | true/false | Enable debug logging. |
| `n-concurrent` | integer | Number of concurrent trials to run (Pier's default: 4). |
| `max-retries` | integer | Maximum number of retry attempts (Pier's default: 0). |
| `retry-include` | list of string | Exception types to retry on. If not specified, all exceptions except those in retry-exclude are retried. |
| `retry-exclude` | list of string | Exception types to NOT retry on. |
| `artifact` | list of string | Environment path to download as an artifact after the trial. |
| `verifier-env` | list of string | Environment variable to pass to the verifier, as KEY=VALUE. |
| `agent-kwarg` | list of string | Additional mini-swe-agent kwarg as key=value (for example version=2.4.6 or reasoning_effort=high); refused with the oracle, which ignores it. |
| `agent-env` | list of string | Environment variable to pass to the agent, as KEY=VALUE. The endpoint and key are quark-eval's. |
| `env` | docker | Environment type (Pier's default: docker, the only one that reaches a model server on this host). |
| `force-build` | true/false | Force rebuild of the environment; local Docker builds use --no-cache. |
| `delete` | true/false | Delete the environment after completion. Only false is accepted: Pier's default is true. |
| `cpus` | auto / limit / request / guarantee / ignore | How to apply task CPU resources. |
| `memory` | auto / limit / request / guarantee / ignore | How to apply task memory resources. |
| `override-cpus` | integer | Override the number of CPUs for the environment. |
| `override-memory-mb` | integer | Override the memory (in MB) for the environment. |
| `override-storage-mb` | integer | Override the storage (in MB) for the environment. |
| `override-gpus` | integer | Override the number of GPUs for the environment. |
| `mounts-json` | string | JSON array of volume mounts for the environment container (Docker Compose service volume format). Host paths you choose are mounted into every task container. |
| `environment-kwarg` | list of string | Environment kwarg in key=value format. |
| `include-task-name` | list of string | Task name to include from the dataset (supports glob patterns). |
| `exclude-task-name` | list of string | Task name to exclude from the dataset (supports glob patterns). |
| `n-tasks` | integer | Maximum number of tasks to run (applied after other filters). |
| `sample-seed` | integer | Seed for deterministic random task sampling/order, applied after include/exclude filters and before n-tasks. |

### pier refused

| Refused key | Why |
|---|---|
| `config` | is not allowed: quark-eval builds the job from args, and a job file would bypass them. |
| `path` | is set by quark-eval from the workload's tasks. |
| `agent-import-path` | is not allowed: the agent is mini-swe-agent or oracle, set as args.agent. |
| `model` | is set by quark-eval from services.<name>.engine.id (sent as openai/<id>); the oracle takes none. |
| `jobs-dir`, `job-name` | is set by quark-eval: results go under output_dir. |
| `env-file` | is not allowed: it loads variables over the endpoint and key quark-eval sets. |
| `environment-import-path` | is not allowed: quark-eval runs Pier's own environments. |
| `disable-verification`, `enable-verification` | is not allowed: the task verifier is the score. |
| `silent` | is an alias of --quiet: set args.quiet. |
| `ak` | is an alias of --agent-kwarg: set args.agent-kwarg. |
| `ae` | is an alias of --agent-env: set args.agent-env. |
| `ve` | is an alias of --verifier-env: set args.verifier-env. |
| `ek` | is an alias of --environment-kwarg: set args.environment-kwarg. |
| `no-delete` | is the negative form of --delete: set args.delete: false. |
| `no-force-build` | is the negative form of --force-build: set args.force-build: false. |
| `yes` | is not allowed: it auto-confirms tasks that read variables from the host, and Pier's process carries the host environment, keys included. |

## swe-bench

[SWE-bench](https://www.swebench.com/), run per task (see
[Getting started with SWE-bench](getting_started_swebench.md)) as the task's dataset at a pinned
commit, [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent)'s own SWE-bench runner
(`python -m minisweagent.run.benchmarks.swebench`), then the official harness (`swebench eval`).
Both tools are pinned in `src/quark_eval/backends/swebench/pyproject.toml`. The top-level keys
are the runner's options (the command `extra_args` go to), plus `instance`, which quark-eval
gives to both tools (and `split`, which both take) so the grader counts exactly what the agent
ran. `eval` holds `swebench eval`'s options, declared in `swebench/cli/evaluate.py`. CI checks
all of them, and the `config` keys below, against the pinned tools (`tests/test_upstream.py`).
The agent needs a served model, an `api` service (its `engine.id` is the served model name) or a
server quark-eval launches (`engine.served_model_name`), and both tools need a Docker daemon on
this host. The agent runs on this host, so a server on `127.0.0.1` works. litellm names the model by
quark-eval's one rule (see [Reaching the model](adding_a_backend.md#reaching-the-model)):
`hosted_vllm/<name>` for a vLLM server quark-eval launches, `openai/<name>` for an `api`
service, unless `engine.source` names another provider. `eval.gold` and
`eval.predictions` leave the agent out and need no service: with either, a named service,
`extra_args` and the agent's options (`workers`, `shuffle`, `model-class`, `config`) are
errors, not ignored. The agent's commands run in Docker and the harness grades on this host's
Docker daemon; mini-swe-agent's other environments and Modal grading are not supported. Relative paths (`config` files,
`eval.predictions`) resolve from the workload's directory. Those containers do not carry the run's
`containers.labels` yet, so a run that sets them refuses a swe-bench workload before any work
(see [Labels](services.md#labels)); label the server quark-eval launches with its `runtime.labels`.

### swe-bench args

| Key | Type | What it does |
|---|---|---|
| `split` | string | Dataset split, for the agent and the grader alike (default test). |
| `instance` | list of string | Run and grade only these instance ids (the agent's --filter, the grader's --instance). |
| `workers` | integer | Agent containers run in parallel (mini-swe-agent's default: 1). |
| `config` | list of string | mini-swe-agent configs (-c), merged in order: a config file first (swebench.yaml), then key=value entries. |
| `shuffle` | true/false | Shuffle the order instances are run in. |
| `redo-existing` | true/false | Run and grade every selected instance again, over an earlier run in the same directory. |
| `model-class` | litellm / litellm_textbased / litellm_response | mini-swe-agent model class: one that calls the service's endpoint (default litellm). |
| `eval` | SweBenchEval | swebench eval options: workers, timeout, task-repo, open-file-limit, gold, predictions. |

`eval` takes `workers` (graded in parallel, `-j`), `timeout` (seconds per instance), `task-repo`
(build images from this repo instead of pulling them; those builds are not pinned), `open-file-limit`,
`gold` (grade the reference patches, without the agent) and `predictions` (grade this file,
without the agent). It refuses `run-id` and `report-dir` (quark-eval sets them), `dataset`
(from the tasks), `split` / `instance` (the shared keys above) and `modal` (the grade runs in
Docker, on this host's daemon).

### swe-bench refused

| Refused key | Why |
|---|---|
| `subset` | is set by quark-eval from the workload's tasks. |
| `output` | is set by quark-eval: results go under output_dir. |
| `model` | is set by quark-eval from the workload's service. |
| `filter`, `slice` | would make the agent and the grader see different instances; select instances with `instance`, which both get, so the report counts exactly what ran. |
| `limit`, `num_fewshot` | is not a SWE-bench option; select instances with `instance`. |
| `environment-class` | is not supported: the agent's commands run in Docker, on this host's daemon. |

### swe-bench config

Every `key=value` entry of `config`, and every config file of yours it names, is checked against
mini-swe-agent's own config sections before anything runs, so a misspelled key fails instead of
being ignored. Of mini-swe-agent's built-in configs, which the lock pins, a `config` entry may name
`swebench.yaml` and `swebench_backticks.yaml` (as `swebench`, `swebench.yml` or under `benchmarks/`
too): their environment is Docker and they set no model class. The others are refused, as is a name
that is no file: `swebench_modal.yaml` selects the `swerex_modal` environment and the `portkey` model
class, `swebench_xml.yaml` the `openrouter` one, and neither is overridden by the command quark-eval
builds; `programbench.yaml` is for another benchmark, and `default.yaml`, `mini.yaml` and
`mini_textbased.yaml` are not SWE-bench configs (the last two set an `agent.mode` the batch runner's
agent does not take). A name is looked up in the workload's directory first, as mini-swe-agent does,
so a `swebench.yaml` there replaces the built-in one, whether `config` names it or leaves it out
(the agent then gets `swebench.yaml` as its default): that file is checked like any other of yours.
Values are read as mini-swe-agent reads them: JSON when they are, else a string.

| Section | Keys | Mirrors |
|---|---|---|
| `agent` | `system_template`, `instance_template`, `step_limit`, `cost_limit`, `wall_time_limit_seconds`, `max_consecutive_format_errors` | `minisweagent.agents.default.AgentConfig` |
| `model` | `model_kwargs` (any litellm argument: `temperature`, `top_p`, `seed`, `max_tokens`, `timeout`, ...), `litellm_model_registry`, `set_cache_control`, `format_error_template`, `observation_template`, `multimodal_regex`, `action_regex` (`model-class: litellm_textbased` only) | the litellm model classes' configs |
| `environment` | `cwd`, `env`, `forward_env`, `timeout`, `executable`, `run_args`, `container_timeout`, `pull_timeout`, `interpreter` | `DockerEnvironmentConfig` |

Refused there: `model.model_name`, `model.model_kwargs.api_base`, `base_url` and `api_key` (from
the workload's service), `model.model_class` (`model-class`), `model.cost_tracking` (quark-eval
sets `ignore_errors`: a served model has no price), `environment.environment_class`
(the agent runs in Docker), `environment.image` (the instance's, from the dataset),
`agent.output_path` (the runner's), `agent.agent_class` (it loads custom code by import path; a `quark_ext` bundle cannot supply it either), and
the `run` section (its `env_startup_command` changes the instance before the agent starts).

A rerun into the same directory must have the same inputs: the whole service config (a launched
server's model, image and arguments included; not its port), the workload's `args`, `extra_args`
and `env`, the datasets and the lock. Secrets are not inputs. Both tools reuse what an earlier
run left there, so a rerun with other inputs is refused before anything runs, dry runs
included. `redo-existing: true` runs and grades every selected instance again instead.

## echo

A dependency-free demo backend: it runs a real subprocess that scores each task
deterministically from its name. It needs no service and takes no `args`.
