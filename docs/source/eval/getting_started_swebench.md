# Getting started with SWE-bench

```{warning}
`quark.experimental.eval` is an **experimental** feature of AMD Quark: its Python API, command line (`quark-cli eval`), configuration and result formats may change or be removed at any time, without notice. It is provided "as is", without warranty of any kind, and you use it at your own risk.
```

This page runs [SWE-bench](https://www.swebench.com/) Lite through quark-eval, against a model
server you already run or one quark-eval starts for the run.

```{warning}
The agent calls the model many times per instance. A model behind a hosted API gets every request,
the task's environment included (the issue's text, the repository's code and the output of every
command the agent runs in the instance's container), and its provider bills every call; the spend is
neither capped nor recorded by quark-eval. See [Data sent to models, and
costs](backends.md#data-sent-to-models-and-costs).
```

## What it measures

Each instance is a real GitHub issue. An agent reads the repository, edits it, and submits a
patch. The official SWE-bench harness then applies the patch in the instance's container and
runs the repository's tests. An instance is resolved when the tests that the fix should make
pass do, and the ones that passed before still pass.

The metric is `resolved`: resolved instances divided by the instances in the harness report.
quark-eval reads the harness's own counts and does not re-score them. With `instance` set, the
report holds those instances; without it, the whole split, where an instance with no patch
counts as unresolved, as on the leaderboard.

| Task | Dataset (pinned commit) | Test instances |
| --- | --- | --- |
| `lite` | `SWE-bench/SWE-bench_Lite` | 300 |
| `verified` | `SWE-bench/SWE-bench_Verified` | 500 |
| `full` | `SWE-bench/SWE-bench` | 2,294 |
| `multimodal` | `SWE-bench/SWE-bench_Multimodal` | 480 |
| `multilingual` | `SWE-bench/SWE-bench_Multilingual` | 300 |

## How a run works

One `quark-cli eval run` runs these steps per task:

1. It checks that the task's directory holds no earlier run with other inputs (below).
2. It fetches the task's dataset at the commit quark-eval pins, through the Hugging Face cache,
   so every run reads the same instances.
3. [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent), with its own SWE-bench runner
   and config, works on each instance in a container and asks your server for every step. It
   writes the patches to `preds.json`.
4. It checks how the agent ended each instance. One it ended on an exception (a server that
   dropped a connection or is down, a wrong model name or key, a container that did not start),
   not on the model's own work, has an empty patch that would grade as a model that resolves
   nothing. Those instances are taken out of `preds.json` and the agent runs once more, on them
   only. What ends on an exception again fails the workload here, before any grade (see
   Troubleshooting).
5. `swebench eval`, the official harness, grades the patches.
6. It records the digest of each graded instance's image, since the dataset names the images by
   tag.

A failure of the agent's infrastructure therefore never becomes part of the score: the workload
fails instead, with what to fix. The Harbor backend handles the same case differently, because
there quark-eval cannot step in between the agent and the grade (Harbor runs both in one job and
its score is Harbor's own): its trials that failed on the host count as 0 in Harbor's score, a
`PartialResultWarning` says so, and the result lists them under `not_scorable`.

Docker is yours: both tools start each instance's container on the daemon this host's `docker`
reaches. The model server can be yours (an `api` service) or one quark-eval starts
(`runtime.kind: docker`, below). To grade patches you already have, set `eval.predictions`; to
check the harness and your Docker setup without a model, set `eval.gold` (the reference
patches, which should resolve every instance). Either leaves step 3 out, so the workload needs no
model server: it names no `service`, and sets none of what only the agent uses (`workers`,
`shuffle`, `model-class`, `config` and `extra_args`). quark-eval refuses
those, saying which one and why, instead of ignoring them.

Both tools reuse what an earlier run left in a task's directory: mini-swe-agent skips instances
that already have a patch, and the harness keeps an instance's earlier grade. So a run records
its inputs in `runs/<task>/inputs.json`: the whole service config (for a server quark-eval starts, its
model, image and arguments, but not its port), the workload's `args`, `extra_args` and `env`, the
datasets and the lock; secrets are not inputs. A rerun in the same directory with other inputs
is refused before anything runs, dry runs included, naming what changed. Two models served
under one name are two runs, so comparing a model with its quantized copy cannot mix their
patches. Use another `output_dir` or workload `id`, or set `redo-existing: true` to run and grade
every selected instance again.

## Prerequisites

- A host where `docker ps` works, with disk for the instance images (2 to 3 GB each, pulled on
  first use).
- A model served with tool calling, as an OpenAI-compatible endpoint: yours, or one quark-eval
  starts. For Qwen3 on vLLM: `--enable-auto-tool-choice --tool-call-parser hermes`. The agent's
  prompts grow with every step, so serve a long context (vLLM `--max-model-len`).
- Linux: the harness does not run on Windows (it imports the POSIX-only `resource` module).
- Internet access on first use: PyPI, the Hugging Face hub (the dataset) and Docker Hub (the
  images). Without the hub, seed the dataset into your Hugging Face cache (`HF_HOME`) at the
  pinned commit and set `HF_HUB_OFFLINE=1`.

## Install

Install quark-eval only ([Install](install.md)); it installs mini-swe-agent and SWE-bench
itself. Then check the backend:

```bash
quark-cli eval swe-bench info
```

The first real run builds the backend's own virtualenv under `~/.cache/quark-eval/envs/` from
the lock quark-eval ships (`eval/src/quark_eval/backends/swebench/uv.lock`), which pins
`mini-swe-agent`, `swebench` and every package they need. `quark-cli eval swe-bench info` shows the
pinned and installed versions of both tools, and the pins the backend's args were checked against
(`swebench 5.0.2 + mini-swe-agent 2.4.6`). An interpreter of your own (`QUARK_EVAL_SWE_BENCH_PYTHON`)
must have both installed: quark-eval refuses one that lacks either, and warns when either
differs from those pins.

## Pinning

| What | Pinned by | Recorded in the result |
| --- | --- | --- |
| The harness (`swebench`), the agent (`mini-swe-agent`, litellm, its built-in `swebench.yaml`) | the backend's `uv.lock`; the agent runs on this host, so nothing is installed at run time | `provenance.pins.harness` and `provenance.pins.agent` (`lock`: the lock's digest; the agent's with `mini-swe-agent` and its version), and `provenance.environment.versions`, the versions of both tools; a run with `eval.gold` or `eval.predictions` runs no agent and has no agent pin |
| The dataset | a Hugging Face commit per task, in the adapter; both tools read that one copy | `provenance.pins.benchmark` (`ref`: `<dataset>@<commit>`, one per task) |
| The instance images | not pinned: the dataset names them by tag (`:latest`), and neither tool takes a digest | `provenance.pins.images`: each graded instance's digest (`digest`), or `recorded` with the reason when one is missing |
| The model server | yours (`api`); for one quark-eval starts, its image, which you can name by digest | for one quark-eval starts, `provenance.server` (image and digest) |

Not pinned, and said so in `extensions.swe-bench.tasks.<task>.grader`: `eval.task-repo` builds
the instance images instead of pulling them. The agent and the harness always run in Docker, on
this host's daemon. A dataset commit moves only in a change to quark-eval (`_DATASETS` in
`eval/src/quark_eval/backends/swebench/__init__.py`), and the tools only with their lock: the "Bump
a backend pin" workflow (`swebench`) or Dependabot. `QUARK_EVAL_SWE_BENCH_PYTHON` runs another
environment instead (warned about and recorded); quark-eval checks it has `swebench` and
`mini-swe-agent`, so install the lock's packages into it.

## Making a run repeatable

A seed alone does not make two runs of a served model match (continuous batching changes the
arithmetic).
What you can set:

- sampling, in `config`: `model.model_kwargs.temperature=0.0`, `model.model_kwargs.seed=0`;
- the load on the server: `workers: 1` (one agent at a time);
- the server, when quark-eval starts it: `VLLM_BATCH_INVARIANT=1` in `runtime.env`, and
  `--no-enable-prefix-caching` (and a batch-invariant attention backend) in `engine.args`.

What stays variable: commands that hit a timeout (`environment.timeout`, `eval.timeout`), and
repository tests that are flaky by themselves.

## Config

```bash
cp eval/examples/swebench_lite.yaml my_swebench.yaml
```

Set `services.main.engine.url` to your server and `engine.id` to its served model name. The
copy runs two Lite instances:

- `instance` picks instances for the agent and the grader alike. Leave it out to run the
  whole split.
- `workers` is how many agent containers run at once; `eval.workers` how many instances are
  graded at once.
- `config` is mini-swe-agent's: its config files and `key=value` overrides, merged in order.
  It replaces mini-swe-agent's default, so it starts with `swebench.yaml` (or `swebench_backticks.yaml`; its
  other built-in configs are refused). quark-eval adds the
  model and endpoint itself, so neither `config` nor a config file it names may set them. Every
  key is checked against mini-swe-agent's own config before anything runs, so a misspelled one
  (`agent.step_limt`) fails instead of being ignored ([the keys](backends.md#swe-bench-config)).
- Variables in your shell that would change mini-swe-agent's run (its global cost and call
  limits, its retries, `~/.config/mini-swe-agent/.env`) are set to its defaults; set them in the
  workload's `env` to change them, so the config records it.

The [reference](backends.md#swe-bench) lists every key. Change one for a run without editing the
file, with `-O`: `-O 'workloads[0].args.instance=["django__django-11099"]'`.

To have quark-eval start the server (in a container, for the run only), replace the service, as `eval/examples/swebench_lite_docker.yaml` does:

```yaml
services:
  main:
    engine:
      type: vllm
      model: Qwen/Qwen3-8B
      served_model_name: Qwen3-8B
      args: ["--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--max-model-len", "32768"]
    runtime:
      kind: docker
      image: rocm/vllm@sha256:<digest>   # by digest, so the server is pinned too
      env: { HIP_VISIBLE_DEVICES: "0" }
```

The agent runs on this host, so it reaches that server on `127.0.0.1`, where quark-eval
publishes it. See [Services](services.md).

## Dry run

```bash
quark-cli eval run --config my_swebench.yaml --dry-run
```

You should see six commands per task: `_steps.py guard`, `_steps.py dataset`, `python -m
minisweagent.run.benchmarks.swebench ...`, `_steps.py check-agent`, `swebench eval ...` (run as
`python -c "...main()" eval`), then `_steps.py images`. A gold or predictions run has four: no agent,
no `check-agent`. The API key is not on any command line.

## Run

```bash
quark-cli eval run --config my_swebench.yaml
```

Success ends with `quark-cli eval: wrote ./out/swebench_lite/quark_eval_result.yaml`.

## Results

In `quark_eval_result.yaml`:

- `runs[0].results[0].metrics` holds `resolved`.
- `runs[0].extensions.swe-bench.tasks.lite` holds the harness report's counts and ids
  (`resolved_ids`, `unresolved_ids`, `error_ids`, ...), the paths of the report and the
  per-instance logs, and `agent_retried`: the instances the agent ended on an exception and ran
  once more, with how each ended the first time.
- `runs[0].provenance.pins` says how each layer was pinned: `benchmark` (the dataset at its
  commit), `agent` (mini-swe-agent from the backend's lock, with its version; absent with
  `eval.gold` or `eval.predictions`) and `images` (each graded instance's digest).
- `leaderboard_comparable` is false: no reproduction run has yet shown which setup matches a
  published leaderboard score.
- `runs[0].provenance.environment` has the interpreter, the lock it was built from and the `swebench`
  and `mini-swe-agent` versions that ran (see [What each run ran from](overview.md#what-each-run-ran-from)).
- `n_samples` is the split's instances (`original`) and the ones graded (`effective`).
- `extensions.swe-bench.tasks.lite.grader` says where the grade's images came
  from; `extensions.swe-bench.agent` the agent's model class.

The tools' own files are under `./out/swebench_lite/workloads/swe-bench/`: `runs/lite/inputs.json`
(the run's inputs), `runs/lite/dataset.json`, `runs/lite/agent/` (the patches and the agent's
trajectories), `runs/lite/grade/` (the harness report) and `logs/run_evaluation/quark-lite-<id>/` (per
instance: the patch, the test output, the report).

The `<id>` in `quark-lite-<id>` is the harness's run id: eight hex digits of a digest of the workload's
directory. The harness names its containers `sweb.eval.<instance>.quark-lite-<id>` and removes any
of that name before it starts one, so two workloads grading the same task on one Docker daemon (two
jobs on a node, two variants of a model) each get their own. The id is the same on every run in a
directory, which is how a rerun finds the grades the harness kept. A directory that is moved or
copied has another id and is graded again.

## Clean up

```bash
docker ps -a --filter name=sweb.eval   # containers the harness left, if a run was interrupted
docker images 'swebench/sweb.eval*'     # instance images; docker rmi the ones you do not need
```

## Troubleshooting

| What you see | What to do |
| --- | --- |
| `requires a served endpoint for the agent` | Set `services.main.engine.url`, let quark-eval start the server, or set `eval.gold` or `eval.predictions` to grade without one. |
| `... is ignored: eval.gold leaves the agent out` | An option only the agent uses (a service, `workers`, `shuffle`, `model-class`, `config`, `extra_args`) next to `eval.gold` or `eval.predictions`; remove it. |
| `... is not a key of mini-swe-agent's ... config` | A `config` key mini-swe-agent does not have; the message lists the ones it has. |
| Every instance unresolved with an empty patch | The agent never got a usable answer: check the server's tool-call parser and context length in `runs/lite/agent/`. |
| `mini-swe-agent ended N of M instances on an exception, ..., and again when it ran them once more` | The workload failed before grading: those instances ended on an exception twice (`APIConnectionError`, `NotFoundError` for a wrong model name, `AuthenticationError` for a bad key, a container that did not start), not on the model's own work, so their empty patches would have scored as a model that resolves nothing. The message names each exception and its instances; all are in `runs/lite/agent/agent_errors.json`, and `runs/lite/agent/minisweagent.log` has the detail. They are removed from `preds.json`: fix the cause and run the same command again, and only those instances run. |
| An instance in `error_ids` | The harness could not run it; read `logs/run_evaluation/quark-lite-<id>/<model>/<instance>/run_instance.log`. A Docker credential-helper error there means the harness cannot read your Docker config. |
| `lchown /tmp/patch.diff ... invalid argument` in `run_instance.log` | The harness copies each patch into the container with your user's id, which rootless Docker cannot map when it is above 65535. Run quark-eval as root in a container that has the Docker socket and CLI (under rootless Docker, root there is your own user), or use a rootful daemon. The e2e job in `.github/workflows/e2e-weekly.yml` does the former. |
| A gold run with unresolved instances | Those instances' tests reach the network (e.g. `psf__requests`); check proxies and certificates on this host. |
| `holds a run with other inputs` | The task's directory has a run with another service, `args`, `env` or lock (the message names which). Use another `output_dir` or workload `id`, delete the directory, or set `redo-existing: true`. |
| Every agent step fails with `No module named 'mcp'` | An interpreter other than quark-eval's venv (`QUARK_EVAL_SWE_BENCH_PYTHON`) without `mcp`, which litellm needs; install the lock's packages into it. |
| `no swebench report for lite` | Read the failing phase's log in `<output_dir>/workloads/swe-bench/_logs/`. |
