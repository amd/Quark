# Harbor backend: execution workflow

```{warning}
`quark.experimental.eval` is an **experimental** feature of AMD Quark: its Python API, command line (`quark-cli eval`), configuration and result formats may change or be removed at any time, without notice. It is provided "as is", without warranty of any kind, and you use it at your own risk.
```

This page runs Terminal-Bench through quark-eval's `harbor` backend: [Terminal-Bench
2.1](https://www.tbench.ai/) with Harbor's Terminus-2 agent, and Terminal-Bench 4.0 with
mini-swe-agent (the [last section](#terminal-bench-40-with-mini-swe-agent)). It covers the model
server, the config, a dry run, the run, the results and the trajectories. The backend runs on
Linux only: Harbor runs every trial as Linux containers through `docker compose`, and quark-eval
refuses it on Windows.

```{warning}
The agent calls the model many times per task. A model behind a hosted API gets every request, the
task's environment included (the task's instructions and the output of every command the agent runs
in the task's container), and its provider bills every call; the spend is neither capped nor
recorded by quark-eval. See [Data sent to models, and
costs](backends.md#data-sent-to-models-and-costs).
```

## Metrics

Each Terminal-Bench task is a container with a goal in plain language ("compile this project",
"fix the failing git repository"). The agent drives the model in a loop of shell commands inside
the task's container until it finishes or runs out of time; then the task's own tests, the
verifier, give a reward of 1 (solved) or 0.

The metrics are Harbor's own, unchanged:

- `mean`: the mean reward over every trial (a task times `n_attempts`). A trial that ended
  without a reward counts as 0, as in Harbor.
- `pass@k`: for `n_attempts` > 1, the share of tasks solved in at least one of `k` attempts.

A trial that failed on the host before a reward (a container that did not start, a cancelled
setup) also counts as 0 there. quark-eval does not correct the score for it: it lists those
trials in `extensions.harbor.datasets.<task>.not_scorable` and issues a warning, because they
describe the host, not the model. Rerun them, or the job, after fixing the host.

`n_samples.original` is the number of tasks in the dataset, `n_samples.effective` the number of
them that ran (each once, whatever `n_attempts`).

## How a run works

One `quark-cli eval run` runs `harbor download` for each registry dataset, which fetches the task files
before any model time is spent (the version `@<ref>` names; without one, the registry's latest: see
[Pinning](#pinning)), then one `harbor run` over all the workload's datasets, in the
workload's directory `<output_dir>/workloads/<id>/`. Harbor starts one set of containers per
trial on your Docker daemon. The model server is either one you run (`engine.type: api`) or one
quark-eval starts for the run and stops after it (`engine.type: vllm` with `runtime.kind:
docker` or `subprocess`).

## Agents

| Agent | Runs | Reaches the model at | Pinned by |
| --- | --- | --- | --- |
| `terminus-2` (the default) | in Harbor's own process, on this host | any address, `127.0.0.1` included | the backend's `uv.lock` |
| `oracle` | in Harbor's process; applies each task's reference solution, calls no model | none | the backend's `uv.lock` |
| `mini-swe-agent` | installed by Harbor into each trial container, and run there | the same server, from Docker's bridge network (see [Networking](#networking)) | `agents[0].kwargs.version` only: the packages Harbor installs with it are not pinned |

Another Harbor agent is refused: each agent's options are checked against Harbor's own model of
them, so quark-eval takes only agents it has a section for. See [Networking](#networking) for an
installed agent's address.

## Pinning

| Layer | Terminal-Bench 2.1, Terminus-2 | Terminal-Bench 4.0, mini-swe-agent |
| --- | --- | --- |
| Harbor and its packages | the backend's `uv.lock` (Harbor at commit `00dc6a7`) | the same |
| The agent | Terminus-2 runs from the same lock | not pinned: Harbor installs the release `agents[0].kwargs.version` names, with the latest litellm, `uv` and Python 3.12 patch, in each trial container; the version Harbor found there is recorded (QUARK-1704) |
| The tasks | `@<ref>` on a registry dataset pins it; without one, the registry's latest | `terminal-bench/terminal-bench@4.0.0` |
| The task images | not recorded by digest | pre-built and pinned by digest in the tasks; not recorded by quark-eval |
| The model server | yours with `engine.type: api`; a server quark-eval starts records its image and digest | the same |

Every result records how each layer was pinned in `provenance.pins`: `benchmark` is `ref` for a
registry dataset at `@<ref>`, `digest` for a dataset directory (over its task digests) and
`unpinned` without `@<ref>`, with the digest and git commit of every task that ran in
`detail.tasks`; `agent` is the backend's lock for Terminus-2 and the oracle, and `unpinned` for
mini-swe-agent, with the release asked for and the one Harbor found installed in each trial
container; `images` is `unpinned`.

## Determinism

quark-eval sets no sampling of its own: the agent's settings are in its `kwargs`. For the most
repeatable runs:

- Sampling: Terminus-2's `kwargs.temperature` and `kwargs.llm_kwargs` (`seed`, `top_p`);
  mini-swe-agent's `kwargs.config.model.model_kwargs` (`temperature`, `seed`, `top_p`).
- Load on the server: `n_concurrent_trials: 1` removes most batching effects.
- The server: with a server quark-eval starts, `VLLM_BATCH_INVARIANT=1` in `runtime.env`, a
  batch-invariant attention backend and `--no-enable-prefix-caching` in `engine.args`.
- Still not deterministic: the agent and verifier timeouts are wall-clock time, and some tasks use
  the network. Use `n_attempts` and `pass@k` to measure the spread.

## Prerequisites

- Linux, and a Docker daemon this user can use: `docker ps` must work. Each task's CPU/memory
  limits times `n_concurrent_trials` must fit the host.
- An OpenAI-compatible server with tool calling serving the model under a name without `/`, or a
  model quark-eval can serve (`engine.type: vllm`).
- Internet access on first use: PyPI, the Harbor registry for the tasks, and Docker Hub for the
  task images; for mini-swe-agent, the trial containers download `uv`, Python and its packages.

## Install

Install quark-eval ([Install](install.md)); it installs Harbor itself, so do not install Harbor
next to it.

The first real run builds Harbor's own virtualenv under `~/.cache/quark-eval/envs/` from the lock
file quark-eval ships. `quark-cli eval harbor info` shows the pinned Harbor version. To run another
Harbor release or a fork, point quark-eval at your own environment with
`export QUARK_EVAL_HARBOR_PYTHON=/path/to/env/bin/python`; the result records the Harbor build
that ran (`runs[0].backend.version`, and the interpreter in `provenance.pins.harness`).

## 1. The model server

### A server you run

Any OpenAI-compatible server works. The settings Terminus-2 needs on any setup:

- `--served-model-name`: becomes `services.main.engine.id`. Harbor rejects names containing `/`.
- `--max-model-len`: the context length; set the same value as
  `agents[0].kwargs.model_info.max_input_tokens`. Terminus-2 summarizes its history before it.
- `--enable-auto-tool-choice --tool-call-parser <parser>`: the parser for the model family
  (`hermes` for Qwen3). Agents that call tools need it; without it every request fails with 400.
- The address: Terminus-2 runs in Harbor's process on this host, so `127.0.0.1` works. An agent
  installed into the trial container (mini-swe-agent) needs an address the containers can reach;
  see [Networking](#networking).

One example, Qwen3-8B on a ROCm vLLM image (its YaRN override extends Qwen3's native 32k context;
drop it for another model):

```bash
docker run -d --name vllm-qwen3-8b \
  --network host --ipc host --group-add video \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES=<gpu> \
  -v /path/to/Qwen/Qwen3-8B:/model:ro \
  vllm/vllm-openai-rocm:<tag> \
  serve /model --served-model-name Qwen3-8B --dtype bfloat16 \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 131072 --gpu-memory-utilization 0.85 --seed 0 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --hf-overrides '{"max_position_embeddings": 131072, "rope_parameters": {"rope_theta": 1000000, "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}}'
```

Check it before spending container time:

```bash
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do sleep 5; done
curl -s http://127.0.0.1:8000/v1/models
```

### A server quark-eval starts

quark-eval can start the server for the run and stop it after (see
[services](services.md)); the service is then the config, and the result records the image and
its digest. The same server as above, as a service:

```yaml
services:
  main:
    engine:
      type: vllm
      model: /path/to/Qwen/Qwen3-8B
      served_model_name: Qwen3-8B      # Harbor allows no '/' in it
      args: [--dtype, bfloat16, --max-model-len, "131072", --seed, "0", --reasoning-parser, qwen3,
             --enable-auto-tool-choice, --tool-call-parser, hermes]
    runtime:
      kind: docker
      image: vllm/vllm-openai-rocm:<tag>
      env: { HIP_VISIBLE_DEVICES: "0" }
```

Terminus-2 reaches it on `127.0.0.1`; for mini-swe-agent quark-eval starts it beyond loopback (see
[Networking](#networking)).

## 2. Define the run config

The YAML is the record of the run. Start from `eval/examples/harbor_terminal_bench_2_1.yaml`:

```yaml
api_version: quark-eval/v1
services:
  main:
    engine:
      type: api                        # a server you already run
      id: Qwen3-8B                     # vllm --served-model-name
      source: hosted_vllm              # it is a vLLM server (below)
      url: http://127.0.0.1:8000/v1
output_dir: ./out/harbor_tb21
workloads:
- backend: harbor
  runtime: { kind: subprocess }
  service: main
  tasks:
  - terminal-bench/terminal-bench-2-1  # Harbor registry dataset; append @<ref> to pin a version
  args:
    n_attempts: 1
    n_concurrent_trials: 8
    agents:
    - name: terminus-2
      kwargs:
        model_info:                    # all four required by Harbor for hosted_vllm
          max_input_tokens: 131072
          max_output_tokens: 32768
          input_cost_per_token: 0.0
          output_cost_per_token: 0.0
    # task_names: [fix-git]            # a quick first run
```

The agents call the model through litellm, whose provider prefix changes what the server
receives (litellm's `hosted_vllm` drops `strict` and `additionalProperties` from tool schemas and
non-string reasoning from the conversation; `openai` sends them as given). quark-eval names it by
one rule for every backend (see [Reaching the model](adding_a_backend.md#reaching-the-model)):
`engine.source` when set, else `hosted_vllm` for a vLLM server quark-eval starts, else `openai`.
So a vLLM server you run says so with `source: hosted_vllm`, as the examples do; Harbor then
requires the four `model_info` fields for Terminus-2 and a served name without `/`, and the key
goes to the agent as `HOSTED_VLLM_API_KEY`.

quark-eval owns the model, URL, API key, tasks and output directory. Every `args` key is a
Harbor `JobConfig` name; the dataset filters (`n_tasks`, `task_names`, `exclude_task_names`) are
`DatasetConfig` names and apply to each dataset. Every key and every section (`retry`,
`environment`, `verifier`, `agents[0]` and its `kwargs`) is checked against the pinned Harbor's
own models, so a misspelled key fails before any work instead of doing nothing; the [Harbor args
reference](backends.md#harbor) lists them all. A `harbor run` flag that sets one of them is
refused in `extra_args`, naming the key to set instead. Put an API key in
`services.main.engine.api_key`, never on the command line: Harbor gets it in the run's
environment, and `job.yaml` holds only the reference (`${HOSTED_VLLM_API_KEY}` for `hosted_vllm`). A variable of `environment.env`,
`verifier.env` or `agents[0].env` whose name looks like a secret (it contains `KEY`, `SECRET`,
`TOKEN`, `PASSWORD`, `CREDENTIAL` or `AUTH`, as Harbor tests it) must be a reference such as
`GITHUB_TOKEN: ${GITHUB_TOKEN}`, with the value exported where quark-eval runs: `job.yaml` and the
dry run print every other value as written, so a literal one is refused.

Change a setting for one run with `-O`, without editing the file; the result records it:

```bash
quark-cli eval run --config eval/examples/harbor_terminal_bench_2_1.yaml \
  -O 'workloads[0].args.n_attempts=5' -O 'workloads[0].args.task_names=[fix-git]'
```

quark-eval rewrites no path in `args`: Harbor resolves a relative one
(`environment.extra_docker_compose`, `environment.mounts`, ...) from its working directory,
the workload's `<output_dir>/workloads/<id>/`. Use absolute paths.

## 3. Dry run

Shows the plan and the generated `job.yaml` without spending model or container time:

```bash
quark-cli eval run --config eval/examples/harbor_terminal_bench_2_1.yaml --dry-run
```

Check for `harbor download terminal-bench/terminal-bench-2-1 ...`, then `harbor run --config .../job.yaml`,
and in `job.yaml` the dataset under `datasets[]` with any filters, and the agent's `model_name`
and `api_base`. A dry run only prints `job.yaml`; the real run writes it.

## 4. Run

```bash
quark-cli eval run --config eval/examples/harbor_terminal_bench_2_1.yaml
```

For long runs, launch inside `tmux`. Harbor exits 0 even when trials error; quark-eval reads every
trial's result.

Re-running the same config in the same `output_dir` resumes the job and keeps finished trials.
After a config change Harbor refuses to resume ("resume with a different config"): use a new
`output_dir`, or remove that job's directory, `<output_dir>/workloads/<id>/jobs/<id>/` (its
path is `extensions.harbor.job_dir` in the last result).

## 5. Results

```bash
cat out/harbor_tb21/quark_eval_result.yaml
```

- `runs[0].results[<n>].metrics`: Harbor's `mean` (and `pass@k`) for each dataset.
- `runs[0].extensions.harbor`: the agent, `n_attempts`, token totals, `job_dir`, the viewer
  command, a `warning` if trials failed on the host, and `datasets`, keyed by task: `counts` per
  outcome, `passed_trials`, `not_scorable` (trial to exception type), `exception_stats` and
  `leaderboard_comparable`.
- `runs[0].provenance.pins`: how each layer was pinned (see [Pinning](#pinning)); `runs[0].backend`
  has the Harbor version from the job's `lock.json`.

`leaderboard_comparable` is an allowlist. It is true only for a registry dataset at a `@<ref>`
whose Harbor numbers were reproduced against a published model card, run by Terminus-2 with
nothing changed: at least 5 attempts, no `extra_args`, and no `args` but `n_attempts`,
`n_concurrent_trials`, `quiet`, `debug`, `yes` and Terminus-2's `model_info`. No dataset has been
reproduced yet, so it is false for every run: label every number provisional.

| Path under `out/harbor_tb21/workloads/harbor/` | Contents |
| --- | --- |
| `datasets/` | Downloaded task files |
| `job.yaml` | Generated Harbor job config |
| `jobs/harbor/<trial>/` | Per-trial `result.json`, logs, `agent/trajectory.json` |

## 6. Browse trajectories

Harbor's viewer shows each trial's trajectory. The exact command, with the `harbor` binary in
`~/.cache/quark-eval/envs/`, is `runs[0].extensions.harbor.viewer.command`:

```bash
harbor view out/harbor_tb21/workloads/harbor/jobs --jobs -p 8080 --host 127.0.0.1
```

Open `http://127.0.0.1:8080`. From a remote laptop, forward the port
(`ssh -L 8080:127.0.0.1:8080 <host>`) or bind all interfaces with `--host 0.0.0.0`.

## Terminal-Bench 4.0 with mini-swe-agent

`eval/examples/harbor_terminal_bench_4_0.yaml` is the eval team's protocol for Terminal-Bench 4.0,
which follows Artificial Analysis: mini-swe-agent 2.4.6 (500 steps, temperature 1.0, top_p 0.95),
3 attempts per task, and the three tasks that need an H100 (`jax-speedrun-gpu`,
`fp8-rmsnorm-gemm`, `math-eval-grader`) excluded, so 63 of the 66 tasks. The dataset is the
Harbor Hub package `terminal-bench/terminal-bench@4.0.0`: the tasks of the `v4.0.0` tag (the same
instructions, tests, solutions and Dockerfiles), with the task images pre-built and pinned by digest.

- The metrics are Harbor's, as above, and the run is not `leaderboard_comparable`: label every
  number provisional.
- mini-swe-agent runs inside each trial container and reaches the model from Docker's bridge
  network (see [Networking](#networking)).
- `agents[0].kwargs.version` is required: it is the release Harbor installs and the one the result
  records. The packages Harbor installs with it (litellm and the rest) are not pinned (QUARK-1704).
- `agents[0].kwargs.config` is mini-swe-agent's own config, layered over its built-in one. It
  can set limits and sampling, never the model or the endpoint.
- Fixing the tasks or the host is yours and stays outside quark-eval: pre-built images and
  registry access, Docker address pools for `n_concurrent_trials` networks, `/dev/kvm` for the
  tasks that need a VM. A patched copy of the tasks goes in `tasks` as a local path (absolute,
  `~/...`, `./...` or `../...`: any other name is a registry dataset), and a
  patched Harbor in `QUARK_EVAL_HARBOR_PYTHON`; either makes the run non-comparable, as any
  change to the tasks does.

## Networking

Terminus-2 and the oracle run in Harbor's process on the host and use the model's URL as it is.
mini-swe-agent is installed into each trial container and calls the model from there, on Docker's
bridge network, where `127.0.0.1` is the container itself. The backend declares that network, so:

- a server quark-eval starts listens beyond loopback, and the agent gets its address as the
  container sees it: `host.docker.internal` on a rootful daemon, this machine's own address on a
  rootless one;
- an `engine.url` of this machine (`127.0.0.1`, `localhost`, `0.0.0.0`) is rewritten the same way,
  with a warning: your server must listen beyond loopback (`vllm --host 0.0.0.0`);
- another machine's URL is used as it is.

quark-eval adds a compose overlay (`compose_host_gateway.yaml` in the workdir) that makes
`host.docker.internal` resolve in the trial container, and adds the model's host to
`agents[0].extra_allowed_hosts`, which Harbor merges into the agent phase's network allowlist.
Docker refuses that overlay for a task whose network policy is not public (Harbor then puts the
container in its egress sidecar's network namespace, and Docker allows no host entry there).

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `args.<key>: not an option of this backend` | A misspelled or unknown key; the [reference](backends.md#harbor) lists every key per section |
| `extra_args '--x' sets --x, which is args.<key> here` | The flag sets a key `args` covers: set that key |
| `served model name ... is not a valid Harbor hosted_vllm model name` | Serve under a name without `/` (`--served-model-name`, or `engine.served_model_name`) and set it as `engine.id` |
| `terminus-2 with hosted_vllm needs model_info fields` | Set all four `model_info` fields; costs are 0.0 for a self-hosted model |
| `conflicting options: custom host-to-IP mapping and the network mode` | mini-swe-agent on a task whose network policy is not public; see [Networking](#networking) |
| `NanoCPUs can not be set, as your kernel does not support CPU CFS scheduler` | a Docker daemon without the CPU controller, common with rootless Docker; set `args.environment.cpu_enforcement_policy: ignore` (and `memory_enforcement_policy`), and the task's limits are not applied |
| `warning: N trial(s) failed on the host` | Containers did not start (Docker Hub rate limit, disk, network); fix the host and rerun |
| Harbor refuses to resume | Config changed; use a new `output_dir` or remove the job directory (Section 4) |
| Viewer cannot bind port 8080 | Another process holds it; pass another `-p` to `harbor view` |
