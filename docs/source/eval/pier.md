# Pier backend (DeepSWE)

```{warning}
`quark.experimental.eval` is an **experimental** feature of AMD Quark: its Python API, command line (`quark-cli eval`), configuration and result formats may change or be removed at any time, without notice. It is provided "as is", without warranty of any kind, and you use it at your own risk.
```

`backend: pier` runs [Pier](https://github.com/datacurve-ai/pier), the harness of
[DeepSWE](https://github.com/datacurve-ai/deep-swe), with the mini-swe-agent agent against a model
server you already run (`services.<name>.engine.type: api`), or its `oracle` agent, which needs no model.
Pier is a Harbor fork and writes Harbor's job layout, which quark-eval reads with the
[Harbor backend](backends.md#harbor)'s own parsing. Pier owns the tasks, the agent run and
the grading: each task's own verifier writes `reward.json`. quark-eval builds one `pier run` command
and reports Pier's aggregate from the job's `result.json`. It never drops a trial or re-scores.

Pier is used rather than Harbor because DeepSWE's tasks are air-gapped: Harbor blocks all outbound
traffic there, and Pier adds a per-agent network allowlist (an egress proxy per trial) that lets the
agent in the task container reach your model server.

```{warning}
The agent calls the model many times per task. A model behind a hosted API gets every request, the
task's environment included (the task's instructions, the repository's code and the output of every
command the agent runs in the task's container), and its provider bills every call; the spend is
neither capped nor recorded by quark-eval. See [Data sent to models, and
costs](backends.md#data-sent-to-models-and-costs).
```

```yaml
services:
  model:
    engine: { type: api, url: "http://172.17.0.1:443/v1", id: MiniMax-M3.1-Flash-mxfp4 }
workloads:
  - backend: pier
    runtime: { kind: subprocess }
    service: model
    tasks: [/data/deep-swe/tasks]
    args:
      n-concurrent: 32
      agent-kwarg: [version=2.4.6]
```

is the same as

```bash
OPENAI_API_KEY=EMPTY pier run --path /data/deep-swe/tasks --agent mini-swe-agent \
  --model openai/MiniMax-M3.1-Flash-mxfp4 --agent-env OPENAI_BASE_URL=http://172.17.0.1:443/v1 \
  --agent-env 'OPENAI_API_KEY=${OPENAI_API_KEY}' --jobs-dir jobs --job-name pier \
  --n-concurrent 32 --agent-kwarg version=2.4.6
```

`quark-cli eval run --dry-run` prints the exact command. A complete config with the eval team's DeepSWE
settings is `eval/examples/pier_deepswe.yaml`.

## What is pinned

| | Pin |
|---|---|
| Pier | `datacurve-pier` at git commit `b26211ed2bbee6d145f6b8c5b80e39f18b296f08` (0.3.1 plus 8 commits; PyPI's 0.3.1 predates the ones that change what the result files hold). DeepSWE v1.1 needs Pier newer than 0.3.0. The result's `backend.version` records the commit: `0.3.1+gb26211e`. Move the pin with the `bump-pin.yml` workflow (`datacurve-pier@<rev>`): Dependabot does not bump a git commit. |
| DeepSWE | A checkout you make: `git checkout 0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea` (v1.1, 113 tasks). Pier cannot download datasets, so `tasks` is one local directory, the checkout's `tasks/` (a relative path starts with `./` or `../`, from where quark-eval runs). Pier's `lock.json` records every task's content digest, which identifies the task files that ran; quark-eval keeps them in the benchmark pin, `provenance.pins.benchmark.detail.tasks`. |
| mini-swe-agent | Pier installs the latest release into each task image unless you set it: `agent-kwarg: [version=2.4.6]`. |

## What it measures

The headline metric is `reward`, the mean over all trials of the verifier's binary reward, as Pier
computes it in `result.json` (`stats.evals[...].metrics[0]`). An errored trial counts as 0. The
other keys of the verifier's `reward.json` (`f2p`, `p2p`, `partial` and the raw counts) are reported
under their own names as Pier averages them; Pier's `pass_at_k` is empty for a multi-key reward.

Two things to know:

- A verifier whose own grader crashed writes `reward.txt = -1`. Pier does not special-case it, so it
  enters the mean as -1. quark-eval reports Pier's number, lists those trials under
  `extensions.pier.negative_reward_trials` and warns (`PartialResultWarning`), naming them.
- `mean@3` is the average of three rounds. quark-eval runs one workload per backend per config, so run
  the config three times into three `output_dir`s (`n-attempts: 1` each) and average the three
  `reward` values. One job with `n-attempts: 3` gives the same mean over 339 trials but no
  per-round summary and no guarantee that rounds run in sequence.

`leaderboard_comparable` is always `false`: no run of this backend has been reproduced against a
published DeepSWE entry. The DeepSWE leaderboard lists open models run with mini-swe-agent, such as
GLM-5.3-flash (63% +-4) and DeepSeek-v4-flash (53% +-4); either is the reference a future
reproduction would use (their harness version and number of runs are not published). Until then,
treat every number from this backend as provisional.

## The model server

- **A server you run.** `services.<name>.engine.type: api` names it. A server quark-eval launches
  (`engine.type: vllm` with a runtime) is refused: Pier's egress proxy lets a task container reach only ports 80
  and 443, and quark-eval does not launch servers there.
- **An address the task containers reach.** The docker0 address (usually `172.17.0.1`), not loopback or
  `0.0.0.0`, and port 80 or 443: Pier's egress proxy allows no other port. `check` refuses the rest,
  saying why. A route in the url (`/v1/chat/completions`) is cut back to the `/v1` root for the agent.
- **The key.** It reaches Pier through its process environment, never the command line. With no
  `api_key` set, `OPENAI_API_KEY=EMPTY` is sent, which a keyless server ignores.

## Smoke run without a model

`args.agent: oracle` applies each task's reference solution: no `--model`, no endpoint, no key, so it checks
Docker, the images and the parsing alone. The workload still names a service (the core requires one of a
backend that serves a model); the oracle never calls it. `agent-kwarg` is refused with the oracle: Pier's
oracle agent ignores its kwargs, so a `version=...` there would pin nothing. `agent-env` still reaches the
reference solution.

```yaml
workloads:
  - backend: pier
    runtime: { kind: subprocess }
    service: model
    tasks: [/data/deep-swe/tasks]
    args: { agent: oracle, n-tasks: 1 }
```

## Options that are the user's responsibility

- `mounts-json` mounts the host paths you list into every task container. It is your own setting, as
  Pier's `--mounts-json` is.
- `yes` is refused. It auto-confirms tasks that read variables from the host, and Pier's process carries
  the host environment, keys included, so a task could read them.
- `delete: false` keeps the environments after the run; `delete: true` is refused, since it is Pier's
  default and would add nothing.
- `env` accepts only `docker`.

## Host prerequisites

quark-eval starts no containers and sets no site policy; the node that runs `quark-cli eval run` needs:

- **Docker** with access to the DeepSWE task images (`public.ecr.aws`), and, while each agent image is
  built, to apt, PyPI and astral.sh (Pier installs mini-swe-agent into the task image).
- **A model server on the docker0 address (not loopback) at port 80 or 443.** Pier's egress proxy only lets
  an agent reach those two ports; `check` refuses any other. Pier allowlists the host of
  `OPENAI_BASE_URL` itself; with the `openai/` model prefix it also allows `api.openai.com`.
- **Docker address pools.** Each trial creates two networks, so 32 concurrent trials exhaust Docker's
  default pool. Widen `default-address-pools` in the daemon's configuration, or run a patched Pier
  through `QUARK_EVAL_PIER_PYTHON`; quark-eval then warns the run left its pinned environment.
- One Pier job per node when the server's port is 443 on the docker0 address.
- **Docker without user-namespace remapping.** Pier copies a task's files into its container with
  `docker compose cp`, which keeps their owner; on a user-namespaced (or rootless) daemon that owner may not
  be mapped, and the copy fails with `failed to Lchown ... invalid argument`. Harbor 0.25 falls back to a tar
  stream there; Pier at the pinned commit does not, so its oracle e2e case runs on CI's rootful Docker
  runners only, and the DeepSWE case by hand.

## Not supported

`pier job resume` is not driven: retry a failed run into a fresh `output_dir`. Agents other than
mini-swe-agent and the oracle, `modal`/`daytona` environments (they cannot reach a server on this host),
servers quark-eval launches and dataset downloads are out of scope. Pier does not run on
Windows: quark-eval refuses it there, saying why. Patches to Pier, tasks or verifiers are site-side; a Pier other than
the pinned commit makes the run non-comparable.
