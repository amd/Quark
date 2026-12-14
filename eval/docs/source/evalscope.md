# EvalScope backend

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

`quark-eval run --dry-run` prints the exact command. A complete config is in
`examples/evalscope.yaml`.

## Install

Installing quark-eval is all you need. The first real run builds EvalScope's own virtualenv
under `~/.cache/quark-eval/envs/` from the lock file quark-eval ships
(`src/quark_eval/backends/evalscope/uv.lock`), which pins `evalscope` 1.14.1 and every package
it needs, so they never meet quark-eval's or another backend's. Later runs reuse it; a dry run never
builds it.

If you must use a virtualenv you prepared yourself (offline machines, pre-built images), install
the same locked packages into it and set `QUARK_EVAL_EVALSCOPE_PYTHON` to its `bin/python`.
quark-eval checks it when the run starts, warns that such a run is outside its pinned environment
and may not be reproducible, and records the interpreter in the result
(`provenance.unmanaged_interpreter`); see [Installation](install.md#using-an-interpreter-you-prepared):

```bash
UV_PROJECT_ENVIRONMENT=~/venvs/evalscope uv sync --frozen --project src/quark_eval/backends/evalscope
export QUARK_EVAL_EVALSCOPE_PYTHON=~/venvs/evalscope/bin/python
```

## Run

With the model server up, run a config (here the example, from the repo root):

```bash
quark-eval run --config examples/evalscope.yaml --dry-run   # print the evalscope command only
quark-eval run --config examples/evalscope.yaml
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

All tasks of a workload run in one `evalscope eval`, in `<output_dir>/workloads/evalscope/runs/`. Use one `evalscope` workload per config for
now: two would write to the same directory (tracked in QUARK-1521). `args` use EvalScope's own option names; an unknown key
is an error, and nothing is defaulted for you. EvalScope runs from `<output_dir>/workloads/evalscope/`, so a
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
`<timestamp>/`, and quark-eval reads the report from there.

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
- **One `evalscope` workload per config** for now: two would write to the same directory
  (QUARK-1521).
