# EvalScope backend

```{warning}
`quark.experimental.eval` is an **experimental** feature of AMD Quark: its Python API, command line (`quark-cli eval`), configuration and result formats may change or be removed at any time, without notice. It is provided "as is", without warranty of any kind, and you use it at your own risk.
```

`backend: evalscope` runs the upstream [`evalscope eval`](https://github.com/modelscope/evalscope)
CLI against a model server you already run (`services.<name>.engine.type: api`). EvalScope owns the
prompt, sampling, answer extraction and scoring; quark-eval builds the command and reads the
score from EvalScope's report. It does not re-score.

```yaml
services:
  model:
    engine: { type: api, url: http://localhost:8000/v1, id: Qwen3.8-Flash-Next }
workloads:
  - backend: evalscope
    runtime: { kind: subprocess }
    service: model
    tasks: [gpqa_diamond]
    args:
      eval-batch-size: 32
      generation-config: { max_tokens: 100000, timeout: 7200 }
```

is the same as

```bash
evalscope eval --model Qwen3.8-Flash-Next --eval-type openai_api --api-url http://localhost:8000/v1 \
  --api-key EMPTY --datasets gpqa_diamond --eval-batch-size 32 \
  --generation-config '{"max_tokens": 100000, "timeout": 7200}' --work-dir <output_dir>/workloads/evalscope/runs
```

`quark-cli eval run --dry-run` prints the exact command. A complete config is in
`eval/examples/evalscope.yaml`.

## Install

Installing quark-eval is all you need. The first real run builds EvalScope's own virtualenv
under `~/.cache/quark-eval/envs/` from the lock file quark-eval ships
(`eval/src/quark_eval/backends/evalscope/uv.lock`), which pins `evalscope` and every package it needs
(`evalscope` 1.15.0 plus the open pull request that adds SciCode-Verified, see
[SciCode-Verified](#scicode-verified), with its `sandbox` and `ifbench` extras), so they never meet quark-eval's
or another backend's. Later runs reuse it; a dry run never builds it.

If you must use a virtualenv you prepared yourself (offline machines, pre-built images), install
the same locked packages into it and set `QUARK_EVAL_EVALSCOPE_PYTHON` to its `bin/python`.
quark-eval checks it when the run starts, warns that such a run is outside its pinned environment
and may not be reproducible, and records the interpreter in the result
(`provenance.unmanaged_interpreter`); see [Installation](install.md#using-an-interpreter-you-prepared):

```bash
UV_PROJECT_ENVIRONMENT=~/venvs/evalscope uv sync --frozen --project eval/src/quark_eval/backends/evalscope
export QUARK_EVAL_EVALSCOPE_PYTHON=~/venvs/evalscope/bin/python
```

> In an installed AMD Quark there is no checkout: `eval/src/quark_eval` is the package's own directory, printed by `python -c "import quark.experimental.eval, pathlib; print(pathlib.Path(quark.experimental.eval.__file__).parent)"`.


## Run

With the model server up, run a config (here the example, from the repo root):

```bash
quark-cli eval run --config eval/examples/evalscope.yaml --dry-run   # print the evalscope command only
quark-cli eval run --config eval/examples/evalscope.yaml
```

The result is written to `<output_dir>/quark_eval_result.yaml`.

## `services`

The fields below belong to `services.<name>.engine` (with `type: api`).

| Field | Used as |
|---|---|
| `url` | `--api-url`. A `/v1` root or a full `/v1/chat/completions` both work. Required. |
| `id` | `--model`, the name sent in every request. Required. |
| `api_key` | `--api-key`. Without one, `--api-key EMPTY` is passed. |

## `workloads[].tasks` and `args`

Each task is an `evalscope eval --datasets` name, not a path: quark-eval finds each task's report
by its name. For data of your own, use the benchmark's name (e.g. `general_qa`) as the task and
point `dataset-args` at the data: `{general_qa: {local_path: /abs/dir}}`.

All tasks of a workload run in one `evalscope eval`, in `<output_dir>/workloads/<id>/runs/` (`workloads/evalscope/`
for a config's only, unnamed evalscope workload). Several evalscope workloads in one config each get their own
directory, named by their `id` (see [Workload ids and the output layout](overview.md#workload-ids-and-the-output-layout)):
that is how tasks that need different `repeats`, sampling or `dataset-hub` (EvalScope takes them per run, not per
benchmark) run from one config. `args` use EvalScope's own option names; an unknown key
is an error, and nothing is defaulted for you. EvalScope runs from `<output_dir>/workloads/<id>/`, so a
relative path in `args` (e.g. a local dataset path) resolves there: write absolute paths.

| `args` | Flag | Notes |
|---|---|---|
| `eval-batch-size` | `--eval-batch-size` | requests in flight |
| `generation-config` | `--generation-config` | mapping, sent as JSON |
| `dataset-hub` | `--dataset-hub` | where datasets come from: `modelscope` (EvalScope's default) or `huggingface` |
| `dataset-args` | `--dataset-args` | EvalScope's own shape: `{<dataset>: {...}}` |
| `limit` | `--limit` | max samples **per subset**; a value below 1 is a fraction |
| `repeats` | `--repeats` | times each sample runs |
| `seed` | `--seed` | seeds EvalScope's own RNGs; use `generation-config.seed` per request |
| `ignore-errors`, `rerun-review`, `debug` | `--ignore-errors` … | switches |
| `use-cache` | `--use-cache` | path of an earlier run's `runs/<timestamp>` directory (relative to `<output_dir>/workloads/evalscope/`); reuses its predictions |

quark-eval sets `--model`, `--eval-type`, `--api-url`, `--api-key`, `--datasets` and `--work-dir`
itself; passing them in `args` is an error. `--no-timestamp` is rejected too:
quark-eval reads the report from the `<timestamp>/` directory EvalScope creates. So are
`--eval-backend` and `--eval-config`: quark-eval runs EvalScope's Native backend and reads its
reports, while the other backends (OpenCompass, VLMEvalKit, RAGEval) write their own.

With `use-cache`, EvalScope writes the resumed run back into that directory instead of a new
`<timestamp>/`, and quark-eval reads the report from there. With the sandbox on (`args.sandbox.enabled`),
`use-cache` needs `rerun-review: true`, see the pitfalls of [SciCode-Verified](#scicode-verified).

**Sampling.** With an empty `generation-config`, EvalScope substitutes its own
`{"temperature": 0.0}` (greedy). With any key set (say only `max_tokens`), the sampling keys you
left out are not sent, and the server uses the model's own `generation_config.json`. The
per-request `generation-config.timeout` is unrelated to a run-level limit: quark-eval puts no time
limit on the `evalscope` process.

## Result

One `TaskResult` per task: every metric EvalScope reports, the one it marks primary first, with
`n_samples.effective` the primary metric's sample count. `n_samples.original` and `n_shot` are
left out: EvalScope's report gives neither the dataset's full size nor the few-shot count it used
(each benchmark has its own default, e.g. 4-shot for gsm8k), and quark-eval does not guess them. Two metrics sharing a name (e.g. `acc` as
mean and pass@k under `repeats`) get the aggregation in the name. No confidence interval is given:
EvalScope's metrics are not all per-sample means. `extensions.evalscope.<task>` carries the
subset breakdown (when there are several), each metric's aggregation, the review files, EvalScope's
`execution_summary` and `perf_metrics` summary. When `execution_summary.incomplete` is true
(failed samples dropped, e.g. with `ignore-errors`), the score covers only the samples that
succeeded; this is flagged and warned about, not hidden.

`raw_backend_output_ref` points at an untouched copy of EvalScope's report: the task's own file
for one task, or `<output_dir>/workloads/evalscope/_raw/`, with one per task, for several.

EvalScope's own files stay under `<output_dir>/workloads/evalscope/runs/<timestamp>/` (`reports/`,
`reviews/`, `predictions/`, `logs/eval_log.log`); the run is silent while it works, so follow
`logs/eval_log.log` there.

## GPQA Diamond, AIME26 and MMLU-Pro

`tasks: [gpqa_diamond]`, `[aime26]` or `[mmlu_pro]` run EvalScope's built-in benchmarks of those names; nothing
else is needed besides the config. Each has an example with the eval team's protocol, which quark-eval does not
default (see [Sampling](#workloadstasks-and-args)):

| Task | Data | Scored by | Example |
|---|---|---|---|
| `gpqa_diamond` | 198 four-option graduate-level questions (ModelScope `AI-ModelScope/gpqa_diamond`), 0-shot | the answer letter EvalScope extracts from the reply | `eval/examples/evalscope_gpqa_diamond.yaml`: 8 repeats, 200,000 tokens |
| `aime26` | 30 problems of AIME I and II 2026 (ModelScope `evalscope/aime26`), integer answers | the integer in the reply's `\boxed{}`, compared by program (EvalScope's judge options are not passed) | `eval/examples/evalscope_aime26.yaml`: 16 repeats, 200,000 tokens |
| `mmlu_pro` | 12,032 ten-option questions of 14 subjects (ModelScope `TIGER-Lab/MMLU-Pro`), 5-shot | the `ANSWER: <letter>` line EvalScope extracts from the reply | `eval/examples/evalscope_mmlu_pro.yaml`: 1 repeat, 200,000 tokens |

Each task has one metric, `accuracy`. With `repeats`, it is the mean over every question and repeat (mean@N),
and `n_samples.effective` is the number of questions times `repeats`. `mmlu_pro` also reports its 14 subjects under
`extensions.evalscope.mmlu_pro.categories`. The datasets come from ModelScope, EvalScope's default hub, without a
pinned revision (the result's `benchmark` pin says so).

Pitfalls:

- **Serve a reasoning model with its reasoning parser** (`vllm serve --reasoning-parser <parser>`). EvalScope
  extracts the answer from the reply text; with the trace in it, the extraction can read a draft answer from the
  trace instead of the final one.
- **Set the sampling.** An empty `generation-config` makes EvalScope greedy, and long reasoning traces loop under
  greedy decoding. Answers cut at `max_tokens` count as wrong: check that few stop there.
- **The settings are the eval team's.** The repeats, sampling and token budgets are those of the team's EvalScope
  runs of MiniMax-M3.1-Flash. Replace temperature and top_p with the served model's card if it differs.

## SciCode-Verified

`tasks: [scicode_verified]` runs SciCode-Verified, an expert correction of the SciCode test set: 64 problems with
287 scored steps (a main problem passes when every one of its steps does). The model writes one Python function
per step and never sees test results; each step is graded by running its unit tests in a Docker sandbox, with no
judge. A complete config is
`eval/examples/evalscope_scicode_verified.yaml`:
8 repeats, greedy decoding (temperature 0.0, as the eval team runs it), 200,000 tokens per step, the
scientist-written background in the prompt. Greedy decoding can loop: check how many steps stop at `max_tokens`.

**It comes from a pinned git commit, not from a release.** EvalScope 1.15.0 has no `scicode_verified`. The
lock pins `evalscope[sandbox]` to a commit of
[`amd-dlimpus/evalscope`](https://github.com/amd-dlimpus/evalscope) (see the `pyproject.toml` next to the lock
for the commit): the 1.15.0 release plus the three commits of the open, draft pull request
[modelscope/evalscope#1978](https://github.com/modelscope/evalscope/pull/1978) (add SciCode-Verified, by
fxmarty-amd), rebased onto 1.15.0 and otherwise unchanged. That pull request seeks to merge the benchmark into
EvalScope; once it is merged and released, the lock goes back to the release. The other benchmarks of this page
are the 1.15.0 release's own.

What it needs:

- **Docker on the machine running quark-eval.** EvalScope builds a grading image (Python 3.11 and 3.12 environments
  with numpy and scipy, about a minute to ten on the first run, then cached by Docker) and runs each step in a
  container of its own, through the Docker SDK's defaults (`DOCKER_HOST`, or the local socket). Inside a container,
  that means mounting the host's Docker socket, which is root-equivalent access to the host. quark-eval does not
  check for Docker before the run. This has been run on Linux only; EvalScope's Docker access on Windows is not
  tested here.
- **Network access** to Hugging Face (the dataset, the only hub that has it: EvalScope uses it whatever
  `dataset-hub` says, so the example sets `huggingface` to make the recorded pin say so), Docker Hub and PyPI (the
  image build). The grading containers themselves run with the network off.
- **`args.sandbox`.** EvalScope runs no code unless its `--sandbox` option turns the sandbox on. quark-eval
  takes it as `args.sandbox`, with EvalScope's keys (`enabled`, `engine`, `default_config`, `manager_config`,
  `pool_size`), checks it, and passes the keys set as `--sandbox` JSON. The example sets
  `sandbox: {enabled: true, engine: docker, pool_size: 128, default_config: {network_enabled: false}}`
  (one grading container per step in flight; keep `pool_size` at most `eval-batch-size` and the free CPU cores,
  at about one core and up to 4 GB each). `--sandbox` and EvalScope's deprecated `--use-sandbox`,
  `--sandbox-type` and `--sandbox-manager-config` are refused in `extra_args`, naming `args.sandbox`.
- **Benchmark options under `extra_params`.** `dataset-args: {scicode_verified: {extra_params: {...}}}`; a key
  next to `extra_params` is silently ignored by EvalScope. The example sets `provide_background: true`,
  `prompt_mode: official` and `grading_envs: "or"` (a step passes if it passes in the 2024 or the 2025
  environment, as in the SciCode-Verified paper; each environment has a 1,800 s limit, so a step can hold a
  sandbox for an hour).

The result has two metrics, `main_problem_pass_rate` (the headline) and `subproblem_pass_rate`. Both are ratios
over all problems or steps (EvalScope reports them as `identity` aggregations), and with `repeats` they pool every
repeat. `n_samples.effective` counts the problems.

Pitfalls:

- **A missing Docker is not an error to EvalScope, but it is one to quark-eval.** Without a reachable daemon
  EvalScope logs `Code execution in sandbox failed`, grades every step as failed, and exits 0 with a report of 0.0
  scores and no errored samples. quark-eval guards against it twice:
  - **Before the run.** When `args.sandbox` turns the sandbox on with the Docker engine, quark-eval first pings the
    Docker daemon the evalscope process reaches (`DOCKER_HOST`), in the evalscope venv. With
    `manager_config.base_url` set, the sandboxes run on that remote ms-enclave server instead, which needs no local
    Docker, so there is no ping; the check after the run still applies. If it does not answer, the
    workload fails at once (exit code 3) with the reason, before anything is sent to the model.
  - **After the run.** For a workload whose `args.sandbox` turns the sandbox on (any engine), quark-eval reads
    EvalScope's own `runs/<timestamp>/logs/eval_log.log` and fails the
    workload (exit code 3) when it holds `Code execution in sandbox failed` or a graded line without a verdict per
    environment (`per_env {}`, where a healthy run has `per_env {'2024': ..., '2025': ...}`). This catches what the
    ping cannot: a daemon that answers but cannot build or start the sandbox image, or one that goes away during
    the run. The error carries the last such lines of the log as EvalScope wrote them, and the cause EvalScope
    recorded in the run's `reviews/`. Nothing is re-scored.
  - Both checks are unit-tested against EvalScope's own log lines; no e2e case runs them against a real daemon
    yet (QUARK-1950).
  - **Resuming.** `use-cache` with the sandbox on is refused without `rerun-review: true`. Without it, EvalScope
    keeps the cached grades, the 0.0 of every step a broken sandbox did not grade included, and starts its log
    afresh, so the check after the run would see nothing. `rerun-review` grades the cached answers again in the
    sandbox, without asking the model again.
- **Serve the model with its reasoning parser.** The code is read from the reply text; with the trace in it, a
  code draft from the trace can be graded instead of the final answer.
- **A step at the grading limit counts as failed.** A few per run are normal (heavy or wrong code). Count them;
  do not re-grade with another limit for one model only.
- **Sandbox leftovers.** EvalScope deletes its containers at the end, but a failure at shutdown can leave some:
  `docker ps` lists them by the image `scicode-verified-benchmark:<hash>`.
- **The dataset has no pinned revision.** The first line of the run's log prints the Hugging Face revision it used
  (`SciCode-Verified dataset: {...}`), and every line of `reviews/` records it as `dataset_info`; the result's
  `benchmark` pin only says that no revision is set.

## IFBench

`tasks: [ifbench]` runs EvalScope's built-in IFBench: 300 single-turn prompts (HF `allenai/IFBench_test`),
each with one or more verifiable constraints, scored by a program and no judge. A complete config with the
eval team's protocol (5 repeats, prompt-level loose as the headline, 200,000 tokens) is
`eval/examples/evalscope_ifbench.yaml`.
That protocol lives in the example only: quark-eval defaults none of it.

**Not leaderboard-comparable.** EvalScope's checker is a port of AllenAI's, not the official code. On 1,500
answers (300 prompts x 5 repeats, Mistral Large 4 FP8), the official package agreed with it on 1,497 prompts
(strict) and 1,495 (loose). Every difference has EvalScope failing a prompt the official checker passes, so
EvalScope can read up to about 0.3 points low. A baseline and its quantized model share that bias; an absolute
score quoted next to NVIDIA's or Artificial Analysis's is not like for like (they also use 5 repeats).

Pitfalls:

- **Serve a reasoning model with its reasoning parser** (`vllm serve --reasoning-parser <parser>`). The checker
  runs on the answer text, and nearly every constraint fails if the reasoning trace is in it.
- **Set `primary_metric`.** `dataset-args: {ifbench: {primary_metric: prompt_level_loose}}` makes the loose
  prompt-level score the headline (EvalScope's own is `prompt_level_strict`). All four metrics
  (`prompt_level_strict`, `prompt_level_loose`, `inst_level_strict`, `inst_level_loose`) are computed and
  reported either way.
- **The checker needs NLTK data.** The locked environment carries `emoji`, `nltk` and `syllapy` (the `ifbench`
  extra of EvalScope), but the checker downloads NLTK's `punkt_tab` and `averaged_perceptron_tagger_eng` the
  first time a constraint needs them: the machine running `quark-eval` needs network access, or the data
  pre-downloaded into `~/nltk_data`
  (`python -c "import nltk; nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger_eng')"`).
- **A checker exception gives an empty score, not a 0.** EvalScope logs `Error calculating ifbench metrics`
  and drops the score. Search `runs/<timestamp>/logs/eval_log.log` for it, and check that the task's
  `n_samples.effective` is 300 x `repeats`.
- **`inst_level_*` is a micro average** over all instructions (`weighted_mean`), as in the official code. A mean
  of per-prompt values differs; pool several runs with the micro average too.
- **The per-sample review score is `prompt_level_strict`** whatever `primary_metric` says: read the loose value
  from its own field in `reviews/`.
- **Set the sampling.** An empty `generation-config` makes EvalScope greedy; see [Sampling](#workloadstasks-and-args).
  Answers cut at `max_tokens` fail most constraints: check that fewer than about 1% stop there.

## AA-LCR

`tasks: [aa_lcr]` runs EvalScope's built-in AA-LCR (Artificial Analysis Long Context Reasoning): 100 questions,
each over a set of documents, in prompts of up to about 140k tokens. An LLM judge compares each answer with the
reference; the metric is `accuracy`, the share judged correct (mean@N with `repeats`). A complete config with
the eval team's protocol (AA-LCR v1.1 at a pinned revision, 16 repeats, 200,000 tokens, judged by `gpt-5.6-luna`
at medium reasoning effort through a local forwarder on `127.0.0.1:18300`) is `eval/examples/evalscope_aa_lcr.yaml`.

```{warning}
The model under test gets every question with its documents, in prompts of up to about 140k tokens,
once per repeat: 100 questions × 16 repeats is on the order of 200M input tokens. A model under test
behind a hosted API bills all of them. The judge gets much less: each question, the official answer
and the model's answer, without the documents. The spend is neither capped nor recorded by
quark-eval. See [Data sent to models, and costs](backends.md#data-sent-to-models-and-costs).
```

**The judge, `args.judge`.** EvalScope's `--judge`, typed: its `JudgeConfig` keys (`strategy`, `models`,
`contract`, `repeats`, `position_swap`, `aggregation`, `min_valid_judges`), each model with its
`JudgeModelConfig` keys but `api_key`. `--judge` (and EvalScope's deprecated `--judge-strategy` and
`--judge-model-args`) in `extra_args` are refused, naming `args.judge`.

```yaml
args:
  judge:
    strategy: llm
    models:
      - model_id: gpt-5.6-luna
        api_url: http://127.0.0.1:18300/v1
        # api_key_env: JUDGE_API_KEY      # a judge that takes a Bearer key: the variable that holds it
        generation_config: { reasoning_effort: medium, max_completion_tokens: 4096, timeout: 7200 }
```

- **`"strategy": "llm"`**: every answer goes to the judge model.
- **`api_url` is required.** Without one, EvalScope sends the answers to ModelScope's hosted judge.
- **The key is never in the config.** `api_key` is refused. A judge that takes a Bearer key names the
  environment variable that holds it in `api_key_env`; quark-eval reads it when the run is planned (an unset or
  empty variable stops the run before any work) and hands it to `evalscope eval` in its environment, as
  `MODELSCOPE_SDK_TOKEN`, the variable EvalScope's judge reads when the JSON has no key (only the judge reads it;
  ModelScope's hub reads `MODELSCOPE_API_TOKEN`). The key is in no command line, log or file quark-eval or
  EvalScope writes, and `provenance.environment` masks it. The variable's name must say it is a secret (`KEY`,
  `TOKEN`, `SECRET` or `PASSWORD` in it, as in `JUDGE_API_KEY`): evalscope inherits it, and quark-eval masks a
  variable only by its name where it records the environment. All the models that set `api_key_env` must name the
  same variable: EvalScope reads one judge key from the environment.
- **A model without `api_key_env` gets no key** (`EMPTY` in the `--judge` JSON), so EvalScope never sends it a
  `MODELSCOPE_SDK_TOKEN` of quark-eval's own environment.
- **`max_completion_tokens`, not `max_tokens`, for a gpt-5.x judge**: those models refuse `max_tokens`.

**A gateway that wants its key in a header of its own, through a local forwarder.** EvalScope's judge posts to
`<api_url>/chat/completions` with a Bearer key, and could send any other header only from the JSON, that is with
the key in the command line. For a judge behind such a gateway (the eval team's is; the repository's README has its
route and a forwarder), point `api_url` at a forwarder you start on the same machine before the run; it is not part
of quark-eval. It must:

- listen on `127.0.0.1` only (it adds your key to whatever reaches it);
- forward `POST /v1/chat/completions` to the gateway's route for the request's `model`;
- add the gateway's key header from the environment or a file only you can read (mode 600), never from its
  command line;
- return the gateway's status and body unchanged.

Pitfalls:

- **The model's context must hold the longest prompt plus `max_tokens`.** That is about 140k plus the budget
  (about 340k for the example's 200,000); a request that does not fit is refused by the server (HTTP 400).
- **A judge that does not answer is not an error to EvalScope, but it is one to quark-eval.** When the judge is
  down, or refuses its key, EvalScope records the request as `transport_error` in the run's `reviews/`
  (`judge_attempts`), scores the answer without a verdict and exits 0. For a workload with `args.judge`, quark-eval
  reads those reviews after the run and fails the workload (exit code 3) when any request went unanswered, quoting
  the errors EvalScope recorded (`AuthenticationError: Error code: 401 ...`, `APIConnectionError: Connection
  error.`). Nothing is re-scored, and a verdict the judge gave in a form EvalScope cannot parse is EvalScope's to
  score. Start the forwarder first.
- **The revision is pinned to v1.1** (`hf_dataset_revision`), as in the eval team's runs and Artificial Analysis's
  published scores (with its own judge). v1.0.0 has no system prompt or JSON verdict, so its scores do not compare.

## MMMU-Pro

`tasks: [mmmu_pro]` runs EvalScope's built-in MMMU-Pro: 1,730 college-level multimodal questions of 30 subjects
(Hugging Face `MMMU/MMMU_Pro`), 0-shot, scored by the answer letter EvalScope extracts from the reply. It is Stage
1's metric for a vision-language model, as MMLU-Pro is for a text-only one, and is reported in two formats, one
workload each:

| Format (`dataset_format`) | What the model sees | Example |
|---|---|---|
| `standard (10 options)` | the question's text and options, its images beside them | `eval/examples/evalscope_mmmu_pro_standard.yaml`: 1 repeat, 200,000 tokens |
| `vision` | one image with the question and options rendered in it; the text only asks for a letter | `eval/examples/evalscope_mmmu_pro_vision.yaml`: 1 repeat, 200,000 tokens |

The metric is `accuracy`, as for MMLU-Pro, with the 30 subjects under `extensions.evalscope.mmmu_pro.categories`.

Pitfalls:

- **The format goes under `extra_params`** (`dataset-args: {mmmu_pro: {extra_params: {dataset_format: ...}}}`).
  A key next to `extra_params` is silently ignored, as for SciCode-Verified, and EvalScope then runs
  `standard (4 options)`, whose scores do not compare with the 10-option ones.
- **Serve the model with image input.** A vision-language model's vLLM recipe may serve it text-only
  (`--language-model-only`); drop that flag, or the server cannot take the questions' images.
- **The dataset is on Hugging Face** (`dataset-hub: huggingface`), unpinned; the result's `benchmark` pin says so.

## Stage 1 frontier preset

`eval/examples/frontier_stage1.yaml` runs the Stage 1 frontier metrics on one model, in one run and one result file:
GPQA Diamond, AIME26, MMLU-Pro, SciCode-Verified, IFBench, AA-LCR and MMMU-Pro (standard and vision). MMLU-Pro is
Stage 1's metric for a text-only model and MMMU-Pro for a vision model: drop the workloads that do not apply to the
served model. It has one `vllm` service that quark-eval starts in a
container and stops when the run is over (see [the docker runtime](services.md#the-docker-runtime)), and one
evalscope workload per benchmark, each the benchmark's own example from the sections above (a test keeps them
equal). With the model's weights at hand, edit the lines marked `CHANGE` (the model, the name it is served under,
the tensor parallelism and the GPUs it uses), then:

```bash
quark-cli eval run --config eval/examples/frontier_stage1.yaml --dry-run   # the server's and the eight evalscope commands
quark-cli eval run --config eval/examples/frontier_stage1.yaml
```

`<output_dir>/quark_eval_result.yaml` then has one run per benchmark, with the benchmark's name as its `id`, and
EvalScope's own files under `<output_dir>/workloads/<benchmark>/runs/`. A workload that fails does not stop the
others; the result names it and the run exits 3.

What it needs, beyond each benchmark's own needs above:

- **A model whose context fits the longest request.** The preset sets no `--max-model-len`, so the server uses the
  model's own context (1,048,576 tokens for MiniMax-M3.1-Flash). AA-LCR's ~140k-token prompts plus the
  200,000-token budget need about 340k; a model with a shorter context cannot run the protocol as written.
- **AA-LCR's judge**: its forwarder on `127.0.0.1:18300`, started before the run (see [AA-LCR](#aa-lcr)).
- **The model's reasoning parser.** The preset serves with `--reasoning-parser minimax_m3`: replace it with the
  served model's (the model card's or its vLLM recipe's), and add the recipe's other flags to `engine.args`.
- **Docker for both the server and SciCode-Verified's sandboxes**, on the same daemon, and network access to
  ModelScope (GPQA Diamond, AIME26, MMLU-Pro), Hugging Face (SciCode-Verified, IFBench, AA-LCR, MMMU-Pro), Docker
  Hub and PyPI.

The settings are the eval team's protocol, not validated against reference numbers in this repository (see the
pitfalls of each benchmark above).

## Limits

What this backend does not cover, and what to use instead:

- **Served OpenAI-compatible endpoints only.** quark-eval always runs `--eval-type openai_api`
  against the service's `url`. EvalScope's other eval types are not wired: loading a checkpoint in
  EvalScope's own process (`checkpoint`), other API protocols (`openai_responses_api`,
  `anthropic_api`, `litellm`, …) and the image and speech types. `eval-type` is refused; serve the
  model behind an OpenAI-compatible server (vLLM, SGLang, …) instead.
- **EvalScope's Native evaluator only.** `eval-backend` (OpenCompass, VLMEvalKit, RAGEval) and
  `eval-config` are refused, since quark-eval reads the Native evaluator's reports.
- **No `quark_ext` extensions yet.** A config's `ext` bundle is not registered into EvalScope. For
  data of your own, use a benchmark's `local_path` (see [tasks and args](#workloadstasks-and-args)).
