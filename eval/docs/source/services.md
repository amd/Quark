# Model services: engine, runtime, execution

A workload evaluates a model that a **service** provides. A service is one entry of the
config's `services:` map, and it answers three independent questions:

```yaml
services:
  model:
    engine:    { type: vllm, model: Qwen/Qwen3-0.6B }      # WHAT provides the model
    runtime:   { kind: docker, image: "rocm/vllm:<tag>" }  # HOW it runs
    execution: { where: local }                            # WHERE it runs
workloads:
  - { backend: lm-eval, service: model, tasks: [gsm8k], runtime: { kind: subprocess } }
```

Keeping the three apart means a new way of running a model changes one axis only: the same
`vllm` engine runs from a vendor image (`runtime.kind: docker`) or from a virtualenv quark-eval builds from its
own lock (`runtime.kind: subprocess`), without any change to the engine or the workloads.

A config may define several services, and one run may launch several servers. A launched service
can name the ones that must be up before it with `depends_on`; see
[Several servers in one run](#several-servers-in-one-run).

## The three axes

| Axis | Key | Question | Values today |
|---|---|---|---|
| `engine` | `type` | What provides the model, and with which settings? | `api`, `vllm`, `sglang`, `pytorch`, `onnxruntime`, `onnxruntime-genai` |
| `runtime` | `kind` | How does the engine run: who starts it, from what? | `in_process`, `docker`, `subprocess` |
| `execution` | `where` | On which machine, and how does quark-eval reach it? | `local` |

Each axis is a registry, so a package can add a value (see [Extending](#extending)).

## Valid combinations

| `engine.type` | `runtime.kind` | `execution.where` | Who starts the model | How a backend reaches it |
|---|---|---|---|---|
| `api` | none | none | you, before the run | the `url` you give |
| `vllm` | `docker` or `subprocess` (required) | `local` (default) | quark-eval, for the run | the URL of the server quark-eval started |
| `sglang` | `docker` (required) | `local` (default) | quark-eval, for the run | the URL of the server quark-eval started |
| `pytorch`, `onnxruntime`, `onnxruntime-genai` | `in_process` (default) | `local` (default) | the evaluation backend | it loads the model in its own process |

Any other combination is an error when the config loads, with the fix in the message
(`a vllm engine is a server, not loaded in-process; use kind: docker or subprocess`). An engine
may also declare runtimes it does not run on (`unsupported_runtimes`, each with the reason); such
a combination is accepted by the schema but refused before any work, dry runs included. Today
one: `engine.type: sglang` with `runtime.kind: subprocess` (SGLang ships no lock, because PyPI has
no ROCm build of its kernels, so quark-eval has no environment to build for it; run it from an
image with `runtime.kind: docker`).

## Engines

### `api`: a server someone else runs

| Field | Required | Meaning |
|---|---|---|
| `url` | yes | The OpenAI-compatible endpoint, e.g. `http://127.0.0.1:8000/v1`. |
| `id` | no | The model name the server answers to. |
| `source` | no | A backend-specific model type (lm-eval's `--model`). |
| `api_key` | no | Sent to the server. |
| `health_path` | no | Only when another service `depends_on` this one: the path checked, once, before that service starts or runs; default the models route under the API root (`/v1/models`). See [Several servers in one run](#several-servers-in-one-run). |

An `api` service takes no `runtime` and no `execution`: quark-eval only connects to it.

### `vllm`: a server quark-eval launches

| Field | Default | Meaning |
|---|---|---|
| `model` | required | Weights to serve: a local directory or a Hugging Face repo id. |
| `served_model_name` | `model` | The name the server answers to, which the workloads send. |
| `startup_timeout` | `1800` | Seconds the server has, from its launch, to load the model and answer. Preparing the launch (pulling a docker image) does not count. |
| `health_path` | the engine's (`/health`) | The path polled for readiness: a GET that answers 200 once the model is loaded. Then `/v1/models` must list the served name. |
| `monitor_interval` | `30` | Seconds between the checks of the server while a workload runs on it: that its process or container still runs, and that `health_path` answers within 10 seconds. More than 0, at most 86400 (a day). See [When a launched server is lost](overview.md#when-a-launched-server-is-lost). |
| `monitor_failures` | `3` | How many checks of `health_path` in a row must fail before the server counts as lost and the workload on it is stopped; at least 1. Fewer are a short outage, which is recorded and warned about. A process or container that ended is lost at the first check that finds it, whatever this is. |
| `args` | `[]` | The engine's own flags, appended verbatim: `["--tensor-parallel-size", "2"]`. |
| `source` | none | A backend-specific model type (lm-eval's `--model`). |
| `api_key` | none | A key the server requires on every request; the workloads send it. |

`monitor_interval` times `monitor_failures` is about how long a server that runs may fail to answer
its health path before its workload is stopped: 60 to 100 seconds with the defaults. Raise either for a server that is
expected not to answer its health path for that long while it is busy (a very long generation
on an engine that answers health checks from the same loop), or its workloads are stopped for
nothing; lower them to give up on a dead server sooner.

`args` may not carry the flags quark-eval generates, in full or abbreviated (vLLM takes any
unambiguous prefix, and `_` for `-`): `--model`, `--served-model-name`, `--host`, `--port` and
`--api-key`. Set `model`, `served_model_name`, `runtime.port` and `api_key` instead. Two more
are refused outright: `--uds` (vLLM then listens on a Unix socket and ignores `--host` and
`--port`, so quark-eval would poll a port nothing listens on) and `--config` (its file can set the
model, the served name, the port or any other flag, outside the quark-eval config). A longer flag
that only starts with one of these (`--config-format`) is fine. All this is checked before any
work. The key reaches vLLM as `VLLM_API_KEY`, never on its command line.
Leave `api_key` unset for a server a bfcl workload uses: bfcl waits for its server by polling
`/v1/models` without the key, so it would wait forever.

The workloads reach the server at its `/v1` root, under `served_model_name`. lm-eval's
OpenAI-compatible models post to a full URL, so lm-eval gets `…/v1/completions`
(`local-completions`, the default) or `…/v1/chat/completions` (`local-chat-completions`).

### `sglang`: a server quark-eval launches in a container

Fields as for [`vllm`](#vllm-a-server-quark-eval-launches), except `api_key`. The image provides
SGLang: quark-eval builds no environment for it, because PyPI has no ROCm build of `sgl-kernel`, the
kernels SGLang needs, so `runtime.kind: subprocess` is refused before any work. For a reproducible
run name the image as `image@sha256:<digest>`. A complete config is in `examples/sglang_docker.yaml`.

SGLang publishes two Docker Hub repositories:

- `lmsysorg/sglang`: release tags. On AMD GPUs a `-rocm…-mi35x` tag (MI350 / MI355) or a `-mi30x` tag
  (MI300 / MI325), one per GPU generation, so the tag must match the GPU: an image built for the
  other generation does not run. On NVIDIA GPUs a plain tag (`v0.5.20`, or `-cu130`).
- `lmsysorg/sglang-rocm`: dated builds of the ROCm images, such as
  `v0.5.20-rocm720-mi35x-20260922`.

Run so far: the end-to-end cases `lmeval_sglang_docker` (lm-eval on `/v1/completions`) and
`lmeval_sglang_docker_chat` (`/v1/chat/completions`, with a `served_model_name`) run in CI on an
MI325 (`lmsysorg/sglang-rocm:v0.5.20-rocm720-mi30x-20260922`) and on an H200 (`lmsysorg/sglang:v0.5.20`).
The MI355 image (`…-mi35x-20260922`) has no CI job and was run by hand: the case passed, and a full
lm-eval gsm8k on it gave 0.4193 (strict) and 0.4162 (flexible) over 1319 requests.

The container runs `python3 -m sglang.launch_server --model-path <model> --host 0.0.0.0 --port <port>`
(the launcher module every SGLang release has; the image's own log calls `sglang serve` the
recommended entry point, which quark-eval does not use), then `served_model_name` and `args`.
quark-eval polls `GET /health` (or `engine.health_path`): SGLang answers 503 while it loads the model
and 200 once it is ready. It then checks that `GET /v1/models` lists the name the workloads send
(`served_model_name`, else the model path, which is what SGLang lists).

`args` may not carry `--model-path`, `--served-model-name`, `--host` or `--port`, in full or
abbreviated (`--model` counts, and `_` for `-`); set `model`, `served_model_name` and
`runtime.port` instead. `--api-key`, `--admin-api-key` and `--ssl-keyfile-password` are refused:
each carries a secret that SGLang reads from the command line only (no environment variable sets
them, v0.5.20), so it would show in `ps`, `docker inspect` and the server's log. `--config` is
refused outright, as for vLLM. A longer flag that only starts with one of these is fine.

Known limits:

- **No `api_key`.** SGLang reads its key from `--api-key` only, which would put the key on the command
  line (`ps`, `docker inspect` and the server's log), and quark-eval passes a key only through the
  environment. A config with `engine.type: sglang` and `api_key` is refused before any work (dry
  runs included).
- **Loopback only**, unless a backend's client runs in a container ([Clients in
  containers](#clients-in-containers)): then the container publishes the port on every interface,
  as for any engine on the docker runtime, and, since SGLang takes no key, quark-eval warns that the
  host's network must be trusted or restricted instead of asking for an `api_key`. It is a warning,
  not a refusal. (No test publishes an SGLang server this way yet.)
- **`QUARK_EVAL_SGLANG_PYTHON` is an error**: there is no interpreter of its own, SGLang runs from the
  image.
- **Small-model flags are not a recipe for long runs.** The end-to-end case runs a 21 MB model for two
  samples with `["--mem-fraction-static", "0.05", "--random-seed", "0", "--cuda-graph-backend-decode=disabled",
  "--cuda-graph-backend-prefill=disabled"]` (these replace the deprecated `--disable-cuda-graph`, which
  v0.5.20 still accepts with a warning). A full lm-eval gsm8k with `--disable-cuda-graph --mem-fraction-static 0.3 --random-seed 0` crashed
  the server after about 500 requests (`Memory access fault by GPU`, MI355, the image above); the
  same run with `["--tp-size", "1"]` only completed. Which flag caused it is not known; start from
  the defaults for a real evaluation.

### `pytorch`, `onnxruntime`, `onnxruntime-genai`: a model the backend loads itself

No server, no URL, nothing for quark-eval to launch. Backends that need a served endpoint
(nemo, bfcl, evalscope) reject it. See the [overview](overview.md#input-schema-lean-v1) for
their fields and [Served and in-process models side by side](overview.md#served-and-in-process-models-side-by-side).

## Runtimes

### `in_process`

The runtime of an in-process engine, filled in when omitted. It has no fields: the backend's
own process loads the model.

### `subprocess`

The server runs as a child process of quark-eval, from a virtualenv quark-eval builds from the
engine's pinned lock file (vLLM's, in `src/quark_eval/engines/vllm`), or from the interpreter
`QUARK_EVAL_VLLM_PYTHON` names. That variable is for this runtime only: with `docker` the server
runs from the image. A run that sets it is refused before any work when no vLLM service of the run
runs as a process here, naming the server; when one does, the variable applies to it, and the plan
warns that the server in a container does not use it. It has the fields docker's has in common, `gpus` (see
[Choosing GPUs](#choosing-gpus)), `env` (the server's environment) and `port` (a number, or
`auto` for a free one); the server
listens on loopback, or on every interface when a backend's client runs in a container (see
[Clients in containers](#clients-in-containers)). It runs on Linux x86_64 with a GPU: quark-eval refuses it on Windows
before any work, and on a machine with no GPU or too old a glibc a dry run warns and a real run
fails before building anything. The first run builds the virtualenv (about 20 GB), which
`engine.startup_timeout` does not count. [Installation](install.md#model-servers) has the rest.

```yaml
services:
  model:
    engine: { type: vllm, model: Qwen/Qwen3-0.6B, args: ["--max-model-len", "8192"] }
    runtime: { kind: subprocess, gpus: [0] }
workloads:
  - { backend: lm-eval, service: model, tasks: [gsm8k], runtime: { kind: subprocess } }
```

### Choosing GPUs

A launched server (`runtime.kind: subprocess` or `docker`) gets every GPU the quark-eval process
sees, unless `runtime.gpus` lists the ones it gets:

```yaml
runtime:
  kind: docker            # or subprocess
  image: rocm/vllm:<tag>
  gpus: [2, 3]
```

`gpus` is a list of indices, the way Docker's `--gpus '"device=2,3"'`, Docker Compose's
`device_ids` and NeMo Evaluator's `gpus: [2, 3]` name GPUs; it is not a count. The list is of
distinct indices, at least one; leave `gpus` out for every GPU. On a machine detected as having
no GPU, `gpus` is an error.

**An index counts among the GPUs the quark-eval process sees**, as a CUDA or HIP program counts
them: after the `*_VISIBLE_DEVICES` quark-eval inherits, in the order the vendor's runtime
numbers them (HIP on ROCm, the driver on NVIDIA). With `CUDA_VISIBLE_DEVICES=4,5` exported,
`cuda:0` is GPU 4 in PyTorch, and `gpus: [0]` is GPU 4 here; with nothing exported, `gpus: [4]`
is GPU 4. So either way of choosing works, and they compose:

```bash
# a shared machine: the GPUs you were given, by the variable you already use
export HIP_VISIBLE_DEVICES=4,5     # CUDA_VISIBLE_DEVICES on NVIDIA
quark-eval run -C served.yaml      # gpus left out: GPUs 4 and 5; gpus: [1] would be GPU 5
```

An index past what the inherited variables leave (`gpus: [2]` with `HIP_VISIBLE_DEVICES=4,5`) is
an error before any work, a dry run included: quark-eval never falls back to another GPU, which
on a shared machine could be someone else's. The same holds for both runtimes and both vendors:

| | ROCm | NVIDIA |
|---|---|---|
| `subprocess` | `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` set to the selected GPUs, named as the inherited variable names them; `ROCR_VISIBLE_DEVICES` is inherited and still filters first | `CUDA_VISIBLE_DEVICES` set to the selected GPUs, named as the inherited one names them (an index or a UUID) |
| `docker` | every GPU node the process can open (see [GPUs](#gpus)), and, when that is more than the selection, `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` in the container, as positions among those nodes | `--gpus '"device=…"'` with the selected GPUs, named as `CUDA_VISIBLE_DEVICES` names them; the container numbers them from 0 and gets no variable |

On ROCm, `runtime.gpus` sets `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` to the same GPUs:
HIP reads `HIP_VISIBLE_DEVICES` first, and vLLM refuses to start when the two differ. Three
variables select AMD GPUs, in two steps: `ROCR_VISIBLE_DEVICES` (the ROCm runtime's) filters
the GPUs first, then `HIP_VISIBLE_DEVICES` (or, when it is not set, `CUDA_VISIBLE_DEVICES`)
indexes among those that remain. So with `ROCR_VISIBLE_DEVICES=2,3,4` and
`HIP_VISIBLE_DEVICES=1,2`, `gpus: [1]` is the machine's GPU 4.

A container does not get the host's `*_VISIBLE_DEVICES` as they are: they number the host's
GPUs, not the container's. What they select reaches it instead, as the table says. On ROCm the
host's variables must name GPUs by index for that (a UUID is an error that says so).

`runtime.env` may not set `HIP_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES` when `runtime.gpus`
is set: both select the GPUs, and quark-eval refuses the pair before any work. Without
`runtime.gpus`, `runtime.env` may set them, and then they are the server's selection as written
(in a container, among the GPUs it gets). `--gpus`, `--device`, `--runtime` and `--privileged`
are reserved in a docker runtime's `runtime.args`.

The dry run shows the selection (`gpus: [1] (HIP_VISIBLE_DEVICES=5 CUDA_VISIBLE_DEVICES=5)`), and
the result records `gpus` as written and the variables quark-eval set for it (`gpu_env`;
none on NVIDIA's docker runtime, whose `--gpus` is in the server's command).

#### On Spur

A Spur job sees only its own GPUs: inside the job, `/dev/dri` lists only the job's nodes, and
Spur exports `ROCR_VISIBLE_DEVICES` (the job's GPUs, by their ids on the machine). So:

- a `subprocess` server gets the job's GPUs, and `runtime.gpus` indexes among them;
- a `docker` container gets the job's GPU nodes only, since quark-eval passes the nodes it can
  open one by one (`--device /dev/dri` would pass every GPU of the machine: the Docker daemon
  runs outside the job). `ROCR_VISIBLE_DEVICES` names as many GPUs as there are nodes, so
  quark-eval takes it as the confinement the nodes already are: the container gets no variable,
  and `runtime.gpus` (`[0]` for the job's first GPU) counts among the job's GPUs.

Never write a machine id from `ROCR_VISIBLE_DEVICES` in `gpus`: in a one-GPU job, `[0]` is the
job's GPU, and `[6]` is an error. Whether Spur's `docker-authz` plugin also restricts the devices
a container may be given has not been verified; quark-eval does not rely on it.

### The docker runtime

`runtime.kind: docker` runs the engine in a container of an image you name, with the image's
own engine and accelerator stack. quark-eval builds no virtualenv for it: the image is the
environment. Images are usually the vendor's (`rocm/vllm`, `vllm/vllm-openai`) or the one a
customer mandates; keeping them current is the image owner's business, not quark-eval's.

```yaml
services:
  model:
    engine:
      type: vllm
      model: Qwen/Qwen3-0.6B
      args: ["--max-model-len", "8192"]
    runtime:
      kind: docker
      image: rocm/vllm:rocm10.1.0_ubuntu24.04_py3.14-pytorch_2.13.0_vllm-0.29.0
      gpus: [0]
      volumes: ["/data/eval:/data/eval:ro"]
      shm_size: 16g
workloads:
  - { backend: lm-eval, service: model, tasks: [gsm8k], runtime: { kind: subprocess } }
```

A complete config is in `examples/vllm_docker.yaml`.

#### Fields

| Field | Default | Meaning |
|---|---|---|
| `image` | required | The image to run, `repo:tag` or `repo@sha256:<digest>`. Pulled when it is not present. |
| `gpus` | every GPU | The GPUs the server gets, by index: `[0, 1]`. See [Choosing GPUs](#choosing-gpus). |
| `volumes` | `[]` | More files for the container, each `host:container[:ro\|rw]`. See [Files](#files). |
| `shm_size` | the host's shared memory | The size of a `/dev/shm` of the container's own: `16g`. See [Shared memory](#shared-memory). |
| `env` | `{}` | Extra environment for the container. |
| `port` | `auto` | The server's port, the same inside and outside the container; `auto` picks a free one. |
| `args` | `[]` | Extra `docker run` options, placed before the image. See [Extra docker options](#extra-docker-options). |
| `labels` | `{}` | Labels for this service's containers, on top of the top-level `containers.labels`. See [Labels](#labels). |
| `environment` | `image` | A workload's runtime only (`workloads[].runtime`, see the [overview](overview.md)): which packages the backend runs with, `image` or `managed`. A server runs the image's own engine, so a service with another value is an error. |

#### What a run does

1. **Planning, before any work** (`--dry-run` and `Evaluator.plan` stop here): every launched
   service a workload uses, and every service those reach through `depends_on`, gets its server
   runtime, so an engine or runtime quark-eval cannot launch, or an `engine.args` flag it
   generates, fails the run before anything starts. Any other service is never launched. The
   plan holds them in the order they will start in (`Plan.servers`).
2. **Every workload is built** against the server's placeholder endpoint
   (`http://127.0.0.1:<auto>/v1`), so a bad backend arg fails before a server loads weights.
3. **The backends are prepared**: each workload's backend venv is built and its extensions
   installed (`backend '<name>': environment ready` in the log). A backend that cannot be
   prepared fails its own workload; the others still run, and a server that only failed
   workloads need is never prepared or started.
4. **The servers are prepared**, one per service, in the order they start in (a topological
   order of `depends_on`; without it, the order of first use): the engine's venv is
   built from its lock, an image is pulled, the machine is checked. This happens before the
   first server starts, so a broken lock or a missing image fails in seconds with the GPUs free.
   Each server first removes what a killed quark-eval left running (an orphan, see
   [Concurrent runs](#concurrent-runs)), so the checks and the build do not run while it still
   holds the GPUs. A server that cannot be prepared is not started and fails its own workloads,
   which never run; the others are prepared, start and run theirs (see
   [When a server does not start](#when-a-server-does-not-start)).
5. **The servers start**, one at a time, one per service even when several workloads use it,
   each after the servers it `depends_on` (see [Several servers in one run](#several-servers-in-one-run)).
   Each must answer before the next one starts, and all of them before the first workload runs.
   One that does not (it exits before it is ready, or is not ready in time) fails its own
   workloads, which never run, and the others start and run theirs.
6. **The workloads run** against the live endpoints, each built again for them. The service
   stays as you configured it; the endpoint is handed to the backends beside it.
7. **The servers stop**, the last started first, however the run ends: success, a failing
   workload, an error, Ctrl-C. One that fails to stop never keeps the others up.
8. **The result records how each server ran**, in `quark_eval_result.yaml`: every run's
   `provenance.server` names the server that run used, so a config with several launched
   services records each of them; `model.url` and `model.server` repeat the first workload's.
   They appear only for a server that started: when every workload using it failed to prepare,
   the header has `id` and `source` only:

   ```yaml
   model:
     id: Qwen/Qwen3-0.6B
     url: http://127.0.0.1:41715/v1
     server:
       service: model
       runtime: docker
       image: rocm/vllm:rocm10.1.0_ubuntu24.04_py3.14-pytorch_2.13.0_vllm-0.29.0
       image_id: sha256:…                    # the image the container actually ran
       image_digest: rocm/vllm@sha256:…      # its registry digest, for the repository named
       log: results/vllm_docker/logs/server-model.log
       container: quark-eval-model-c4d86100
   ```

`--dry-run` prints all of it and starts nothing (from Python, `str(plan)` or
`plan.commands()`):

```text
── dry-run: server 'model' (engine.type=vllm, runtime.kind=docker) ──
  image: rocm/vllm:rocm10.1.0_ubuntu24.04_py3.14-pytorch_2.13.0_vllm-0.29.0
  container: quark-eval-model-c4d86100
  gpus: [0]
  container env: HF_TOKEN HF_HOME (on the CLI's stdin)
  mount /home/me/.cache/huggingface: from /home/me/.cache/huggingface, rw (runtime.volumes)
  mount /data/eval: from /data/eval, ro (runtime.volumes)
  shm_size: 16g (its own /dev/shm, in place of --ipc host)
  start: docker run --rm --name quark-eval-model-c4d86100 --label quark-eval.service=model
         --publish 127.0.0.1:<auto>:<auto> --shm-size 16g
         --device /dev/kfd --device /dev/dri/card1 --device /dev/dri/renderD128
         --group-add 44 --group-add 992 --security-opt seccomp=unconfined
         --env-file /dev/stdin
         --volume /home/me/.cache/huggingface:/home/me/.cache/huggingface:rw
         --volume /data/eval:/data/eval:ro
         --entrypoint vllm rocm/vllm:rocm10.1.0_ubuntu24.04_py3.14-pytorch_2.13.0_vllm-0.29.0
         serve Qwen/Qwen3-0.6B --host 0.0.0.0 --port <auto> --max-model-len 8192 --seed 0
  ready: GET http://127.0.0.1:<auto>/health (timeout 1800s after the launch)
  then: GET http://127.0.0.1:<auto>/v1/models must list 'Qwen/Qwen3-0.6B'
  log: results/vllm_docker/logs/server-model.log

── dry-run: backend 'lm-eval' ── (1 phase(s), cwd=results/vllm_docker/lm-eval)
  [phase 1] argv: …/bin/python -m lm_eval run --model local-completions
            --model_args base_url=http://127.0.0.1:<auto>/v1/completions,model=Qwen/Qwen3-0.6B …
```

(The `start:` and `argv:` lines are one line each; they are wrapped here.)

#### When a server does not start

A server that cannot be prepared (its engine's venv cannot be built, its image pulled, a check
before its launch fails) or does not start (it exits before it is ready, or is not ready in time)
does not stop the run (QUARK-1735). The run writes its result as always, with exit code 3:

- **Each workload of that server** is a failed run that never ran, with
  `error: "server 'model' did not start: <why> (log: <output_dir>/logs/server-model.log)"`
  and the server in `provenance.server`: how it was to run, as far as it is known (a container
  that never started has no image digest), and `start_error`, why it did not start.
- **The workloads of the other servers run**; those servers start and stop as usual.
- **The output folder** has the effective config, the server log and `quark_eval_result.yaml`.
- **A Ctrl-C, SIGTERM or SIGHUP during a start** is not a failed start: the servers are stopped
  and no result is written.
- **From Python**, `Evaluator.run()` returns that result instead of raising `ServerStartError`;
  `result.raise_for_failures()` raises `BackendRunError` for the failed runs. `ServerStartError`
  stays for servers started on their own (`LaunchedServers` used as a context manager).

#### The command, piece by piece

- **`--rm --name … --label quark-eval.service=<service>`**: a container per run with a unique
  name, removed when it stops. The label finds any that were left behind:
  `docker ps --filter label=quark-eval.service`.
- **`--label quark-eval.owner=<host>:<pid>:<start time>`**: the quark-eval process that started
  it, so a later run can tell a container that process left behind (see the end of
  [Lifecycle of one server](#lifecycle-of-one-server)).
- **`--label <key>=<value>`**, after quark-eval's own: yours, from `containers.labels` and
  `runtime.labels`; see [Labels](#labels).
- **`--entrypoint vllm <image> serve …`**: the engine's own command from the image's `PATH`.
  The image's own entrypoint is not used.
- **`--publish 127.0.0.1:<port>:<port>`** and **`--host 0.0.0.0`**: see [Network](#network).
- **`--ipc host`**, or **`--shm-size <size>`** with `runtime.shm_size`: see
  [Shared memory](#shared-memory).
- **`--device …`, `--gpus …`**: see [GPUs](#gpus).
- **`--env-file`**: see [Environment](#environment).
- **`--volume`**: see [Files](#files).

#### Network

The server listens on every interface *of the container* (`--host 0.0.0.0`), which is how a
containerized server becomes reachable at all, and the container publishes that port on the
execution's address: `127.0.0.1` by default, so nothing outside the machine can reach the
server. The port is the same inside and outside, so the server's log shows the port quark-eval
uses. When a backend's client runs in a container of its own, the port is published on every
interface instead (`--publish 0.0.0.0:<port>:<port>`): see
[Clients in containers](#clients-in-containers).

The container is on Docker's default bridge network, which also works under rootless Docker.
`--network` is reserved: host networking would expose the server on every interface of the
machine.

#### GPUs

The container gets the GPUs `runtime.gpus` selects, or every GPU the quark-eval process sees,
counted after the `*_VISIBLE_DEVICES` it inherits, the way each vendor's containers take them
(see [Choosing GPUs](#choosing-gpus)):

| Accelerator (as detected) | `docker run` options |
|---|---|
| ROCm (`/dev/kfd` present) | `--device /dev/kfd` and `--device` for each `card*` and `renderD*` node in `/dev/dri`, one by one and in natural order (`card2` before `card10`; never `/dev/dri` whole); `--group-add <gid>` for the groups that own those nodes; and `--security-opt seccomp=unconfined`, as ROCm's container documentation runs it |
| CUDA (NVIDIA driver loaded) | `--gpus all`, or `--gpus '"device=…"'` with the GPUs selected: `device=0,1` for `gpus: [0, 1]`, `device=5` for `gpus: [1]` with `CUDA_VISIBLE_DEVICES=4,5` (needs the NVIDIA Container Toolkit) |
| CPU | none |

`--gpus`, `--device` and `--runtime` are reserved in `runtime.args`: set `runtime.gpus`.

The groups are numbered as the container sees them, which is not always as the host does:
rootless Docker maps the host's groups to other ids inside its user namespace (on our CI
runners, the host's `video` group is `2` there). So before the server starts, quark-eval reads
them from the image itself: it runs `stat -c %g` on the device nodes in a throwaway container
with the same devices. With a rootful daemon this gives the host's ids. If the image cannot say
(no `stat`), quark-eval uses the host's ids and warns. The probe runs once the image is here, so
it is quick, and a hung daemon cannot hold it longer than `startup_timeout`. The probe container
is named `<container>-probe` and labelled like the server's, so one left behind is found and
removed the same way. A dry run shows the host's ids.

`QUARK_EVAL_ACCELERATOR` overrides the detection. The e2e suite checks `runtime.gpus` by what
torch sees inside the container.

#### Environment

The container gets nothing of quark-eval's environment: an image sets its own `PATH`,
library paths and accelerator variables, and the host's would break them; and what a container
gets is the config's to say. It gets:

1. on ROCm, `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` with the selected GPUs as positions
   among the nodes passed, when the selection is fewer than those nodes (nothing on NVIDIA, whose
   `--gpus` passes only the selected GPUs; see [Choosing GPUs](#choosing-gpus));
2. the engine's key, `VLLM_API_KEY`, when `engine.api_key` is set;
3. `runtime.env`. It may not set a variable the engine sets from its
   own settings (`VLLM_API_KEY` when `engine.api_key` is set, which the workloads send too):
   quark-eval refuses that before any work, as it does for every server runtime.

A Hugging Face token, offline mode or cache the engine needs is set in `runtime.env`, `${VAR}`
taking this machine's value, and the cache is mounted with `runtime.volumes`
(see [Files](#files)):

```yaml
    runtime:
      kind: docker
      image: rocm/vllm:latest
      env:
        HF_TOKEN: "${HF_TOKEN}"           # recorded masked in the snapshot
        HF_HOME: /data/hf
        HF_HUB_OFFLINE: "1"
      volumes:
        - /data/hf:/data/hf:rw
```

The values reach the docker CLI on its stdin, as an env file (`--env-file /dev/stdin`), so a
token never appears on the command line, in the process list, in a log, in a dry run (which
names the variables only) or in the run's snapshot. The daemon does keep the container's
environment in its configuration while the container exists, so `docker inspect` shows it to
anyone who may use that daemon (the `docker` group, or your user for rootless Docker). A value with a line break cannot be passed this way and fails the
start.

The docker CLI itself runs in quark-eval's environment, not the container's: a `PATH` or
`DOCKER_HOST` in `runtime.env` is the container's, and the CLI still reaches the daemon it
would without it, so every `docker` call quark-eval makes (the device-group probe, the launch,
the image inspection, the cleanup) reaches the same daemon.

#### Files

quark-eval mounts nothing into a server's container by itself: what it sees of this machine is
`runtime.volumes`, a list of `host:container[:ro|rw]` entries (read-write when no mode is named).
A path of this machine the server reads must be among them at the same path, so a path in the
config or in the environment means the same thing in both places; otherwise the run is refused
when it is planned, `--dry-run` included, naming the entry to add:

| Checked | When | Mode it needs |
|---|---|---|
| The cache `runtime.env`'s `HF_HOME` names | it is an absolute directory of this machine | read-write, so a model is downloaded once and shared with the host |
| The cache `runtime.env`'s `HF_HUB_CACHE` names | the same, outside a mounted `HF_HOME` | read-write |
| `engine.model` | it is a local path | read-only |

```text
server 'model': its model, engine.model, /data/models/qwen, is not in its container; add
'/data/models/qwen:/data/models/qwen:ro' to runtime.volumes.
```

A relative `engine.model` (`./models/qwen`) also sets the container's working directory to
quark-eval's, so it resolves as on the host and the server answers to the name as written. A
Hugging Face repo id is not a path: it is read from (or downloaded into) the cache the
container's `HF_HOME` names, the image's own when `runtime.env` names none.

With the default image user (often `root`) and a rootful Docker daemon, files the server
downloads into a mounted cache are owned by that user; rootless Docker maps them to you.

```yaml
    runtime:
      kind: docker
      image: rocm/vllm:latest
      volumes:
        - /data/eval:/data/eval:ro
        - "${HOME}/adapters:/adapters"      # at another path inside
```

Both paths must be absolute, and a container path takes one mount: two entries at the same
path are an error. A host path that does not exist is an error when the run is planned,
`--dry-run` included; Docker would create it as an empty directory and mount that. The dry run
lists every mount, and the result records the ones the container started with
(`provenance.server.mounts`). With the docker daemon on another machine (`DOCKER_HOST`) the
host paths are that machine's: quark-eval checks neither them nor the cache and model above,
and warns that it did not.

#### Shared memory

By default the container shares the host's IPC namespace (`--ipc host`, as vLLM's own Docker
instructions run it), and with it the host's `/dev/shm`, which tensor-parallel workers need.
`runtime.shm_size` gives the container a `/dev/shm` of its own instead, in Docker's size syntax
(`--shm-size 16g` in place of `--ipc host`; Docker ignores the size in the host's IPC
namespace). A size Docker would refuse, or a `0`, which it reads as its default, is an error
when the config is loaded, and so is `--ipc` in `runtime.args` next to `shm_size`. The result
records the size (`provenance.server.shm_size`).

#### Extra docker options

`runtime.args` holds any other `docker run` option, placed before the image:
`--cap-add SYS_PTRACE`, `--user 1000:1000`, `--ulimit …`. The options quark-eval sets itself,
or has a field for, are rejected when the config loads, whether written long, short, or inside a
cluster of short options (`-td`). An option's value is read as its value (`--hostname -d` sets
the hostname), not as another option:

| Option | Why |
|---|---|
| `--name` | quark-eval names the container |
| `--rm` | quark-eval removes the container |
| `--detach`, `-d` | quark-eval owns the container's lifecycle |
| `--entrypoint` | the engine's command is the entrypoint |
| `--publish`, `-p`, `--publish-all`, `-P`, `--network`, `--net` | quark-eval publishes `runtime.port` itself: on the execution's address, or on every interface when a client of the server runs in a container |
| `--env`, `-e`, `--env-file` | set `runtime.env` instead |
| `--interactive`, `-i` | quark-eval writes the container's environment to the docker CLI's stdin |
| `--sig-proxy` | quark-eval stops the server gracefully through the docker CLI, which must forward SIGTERM |
| `--label`, `-l`, `--label-file` | set `runtime.labels` or `containers.labels` instead, so the labels are checked and recorded |
| `--gpus`, `--device`, `--runtime` | set `runtime.gpus` instead: quark-eval passes the GPUs the way the machine's vendor needs |
| `--privileged` | it passes every device of the machine, which undoes `runtime.gpus` and a Spur job's confinement |
| `--volume`, `-v`, `--mount` | set `runtime.volumes` instead |
| `--shm-size` | set `runtime.shm_size` instead |

A `runtime.env` key must be one an env file can carry: not empty, not starting with `#` (a
comment there), and without `=` or whitespace.

#### Labels

Every container a run creates carries the labels in the top-level `containers.labels`: today
that is each docker server and the short-lived probe that reads the GPUs' device groups. A
scheduler or a cleanup script finds a run's containers by them (`docker ps --filter
label=spur_job_id=4242`). A `${VAR}` takes its value from the environment quark-eval runs in, so
one config labels every job with its own id (see
[Environment variables in the config](overview.md#environment-variables-in-the-config)):

```yaml
containers:
  labels:
    spur_job_id: "${SPUR_JOB_ID}"   # an error if SPUR_JOB_ID is not set
services:
  model:
    engine: {type: vllm, model: Qwen/Qwen3-0.6B}
    runtime:
      kind: docker
      image: rocm/vllm:latest
      labels: {team: eval}          # this service's containers only
```

`runtime.labels` adds labels for one service's containers. A key in both takes the service's
value, with an `OverrideReplacedWarning`, and the result records the replacement next to the
labels the container carried (`provenance.server.labels`, `labels_replaced`). A key must not be
empty, hold `=`, or start with `quark-eval.` (quark-eval's own labels, above); a value must
not hold a line break.

A label is not private: its value is on the `docker run` command line (`ps` shows it), on the
container for everyone who can reach the docker daemon (`docker inspect`), in the plan
`--dry-run` prints and in the result. Do not put a secret in one. A label whose value takes a
variable named like a secret (`${HF_TOKEN}`: `KEY`, `TOKEN`, `SECRET` or `PASSWORD` in the
name) is refused when the config is loaded; a secret written out in the config, or in a
variable with another name, is not recognized. `runtime.env` is how a secret reaches the
container: its values go to the docker CLI on stdin.

Every backend declares whether it starts containers of its own (`Capabilities.creates_containers`,
required) and, when it does, whether they carry these labels (`honors_container_labels`). With
`containers.labels` set, a workload whose backend starts containers without them is refused when
the run is planned (`--dry-run` too), as is a service whose runtime does: no container of the
run goes unlabeled. swe-bench starts a container per instance (its agent and its harness) and
harbor one per trial, which do not carry them yet, so both are refused in such a run. The other built-in backends
start none, with one known gap: a NeMo config with a `type: docker` sandbox makes NeMo start
sandbox containers, which take no labels; quark-eval does not refuse it yet (QUARK-1930), so keep
such configs out of runs whose containers must be labeled.

On Spur, run quark-eval inside the job (`sbatch`, `srun`): `SPUR_JOB_ID` exists only there, and
quark-eval starts its containers through the docker daemon of the machine it runs on. On a login
node `${SPUR_JOB_ID}` is not set, and the config does not load.

#### Lifecycle of one server

1. **Prepare.** The docker CLI must be on `PATH`; containers a killed quark-eval left are
   removed; a missing image is pulled, its progress in `<output_dir>/logs/server-<service>.log`,
   with no time limit (a large image can take long, and `docker pull` it beforehand to keep a
   run short); on ROCm, the device groups are read from the image (see [GPUs](#gpus)); then
   `runtime.port` must be free on `127.0.0.1` (or, for `auto`, a free port is picked). None of
   this counts against `engine.startup_timeout`.
2. **Start.** `docker run` runs in the foreground: its output (the server's log) goes on in the
   same file, and its exit is the server's. `engine.startup_timeout` counts from here.
3. **Ready.** quark-eval polls the engine's readiness check (vLLM: `GET /health`) until it
   answers while the container runs, the container exits (an error naming the log), or
   `startup_timeout` passes. Then `GET /v1/models` must list the name the workloads send
   (`engine.served_model_name`, else `engine.model`); a server that lists other names fails the
   start at once, naming them, since waiting would not change it; so does a refusal (HTTP 401
   or 403, a wrong `engine.api_key`). A list it cannot give yet is waited for, and the timeout's
   message says why it could not. It asks only while the container runs: until then the port may be
   another process's, which must not get `engine.api_key` (the request carries it), and an
   answer from it would not count. The wait never outlasts `startup_timeout`, whatever the poll
   interval.
4. **Pinned.** Once ready, quark-eval resolves the image the container runs to
   `repo@sha256:<digest>` (its local image id for an image that never came from a registry),
   which the result records. A failure or a Ctrl-C while it does stops the server too.
5. **Watched.** While a workload runs on it, quark-eval checks the server every
   `engine.monitor_interval` seconds: the container still runs, and the readiness check still
   answers. A container that ended is the loss of the server at the check that finds it, and so
   are `engine.monitor_failures` failed readiness checks in a row; either stops that workload
   ([When a launched server is lost](overview.md#when-a-launched-server-is-lost)). The
   subprocess runtime's server is watched the same way.
6. **Stop.** quark-eval sends SIGTERM to the docker CLI, which forwards it to the server for a
   graceful shutdown, then SIGKILL after 30 seconds, then `docker rm --force` on the
   container. That last step matters: a docker CLI that is killed leaves its container
   running, and still holding the GPUs. If even that fails (the daemon is gone), quark-eval
   warns (`ServerWarning`) with the `docker rm -f <container>` to run.

#### Concurrent runs

Several runs on one machine may each launch servers. Each `port: auto` server gets a port that
is free when it starts, but another process can take it in the moment before the container
publishes it. Docker then refuses the container, and quark-eval launches it again on another
free port, up to three times; the server's log keeps every attempt. A fixed `runtime.port`
another process holds fails the run instead (see [Troubleshooting](#troubleshooting)), so give
concurrent runs `port: auto` or different ports. The GPUs are not arbitrated: pin each run's
devices in `runtime.env`.

A SIGTERM to quark-eval (`kill <pid>`, a job scheduler's timeout) stops the servers like a
Ctrl-C does, then quark-eval exits with code 143; so does a SIGHUP (a closed terminal, a dropped
SSH session), with code 129 (POSIX only: Windows has no SIGHUP). In a run that launches servers,
quark-eval handles both itself from the moment it starts preparing (so a backend or engine venv
build, or an image pull, in progress is stopped too and leaves nothing writing into the venv cache)
until the servers are down, and restores the handlers it found afterwards (a signal that was
ignored stays ignored: under `nohup`, a closed terminal does not stop the run). From Python, the
run raises `SystemExit(128 + signal)` once the servers are down; the handlers are only set in the
main thread. A Ctrl-C, SIGTERM or SIGHUP during the teardown itself does not cut it short either:
every server is stopped first. To keep a run going when your session ends, start it detached
([Running detached](install.md#running-detached)).

If quark-eval itself is killed (SIGKILL, a crash), none of the teardown runs and the container
keeps the GPUs. The next run that launches a docker server removes it before it prepares its own, with
a warning naming it: a container whose `quark-eval.owner` ran on this machine and no longer
runs (its pid gone, or reused by a later process) is an orphan. Containers of a quark-eval that
still runs (a concurrent run, another user's) and of other machines sharing the daemon are left
alone. To remove one sooner, `docker ps --filter label=quark-eval.service` lists every
quark-eval container; `docker ps --format '{{.Names}} {{.Label "quark-eval.owner"}}'` shows which
process (`<host>:<pid>:<start time>`, so one run) started each, which tells concurrent runs
apart; and `docker rm -f <name>` removes one.

#### Reproducibility

quark-eval pins nothing inside the image: the engine, the accelerator stack and their versions
are the image's. A tag can move, so for a run you mean to reproduce, name the image by digest
(`rocm/vllm@sha256:…`). Either way, each run's `provenance.server` records the image the container
it used actually ran, so a tagged run can be repeated on the same image later:

- `image_id`: the image's id (`sha256:…`), whatever its origin; it pins the image on that daemon.
- `image_digest`: `repo@sha256:…`, the registry digest for the repository `image` names (written
  with or without `docker.io/` and `library/`). An image only another repository has a digest
  for (a retag), or none (a local build), has no `image_digest`: the id is all there is.

#### Requirements

- A POSIX host (Linux). The docker runtime mounts host paths into the container at the same
  path, which a Windows path is not inside a Linux container, finds the containers a killed
  quark-eval left by POSIX process ids, and is not tested with Docker Desktop. On Windows,
  quark-eval refuses a docker service before any work, dry runs included:
  `runtime 'docker' does not run on Windows: …`. (The teardown itself goes through quark-eval's
  `Host`, which stops a process group on Windows too.)
- The `docker` CLI on `PATH`, and a daemon you may use: membership of the `docker` group, or
  [rootless Docker](https://docs.docker.com/engine/security/rootless/).
- On ROCm, access to `/dev/kfd` and the nodes in `/dev/dri` for your user, as for any ROCm
  workload.
- On NVIDIA, the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).
- An image that has the engine's command on its `PATH` (`vllm` for a vLLM engine): the
  `rocm/vllm` and `vllm/vllm-openai` images do.

#### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `runtime.kind 'docker' needs the docker CLI on PATH` | Install Docker, or start the server yourself and use an `api` service. |
| `exited with code 125 before it was ready` | Docker refused the container: the log shows why (no access to the daemon, an unknown image, a bad option in `runtime.args`). |
| `exited with code 127 before it was ready` | The image has no `vllm` on its `PATH`. |
| `was not ready 1800s after its launch` | A slow model load: raise `engine.startup_timeout`. (An image pull happens before the launch and does not count.) |
| A workload is `interrupted` with `GET …/health did not answer within 10s; 3 checks in a row failed, 30s apart`, and the server's log shows it was only busy | The server did not answer its health path for over a minute while it was loaded: raise `engine.monitor_failures` (or `engine.monitor_interval`). |
| `ServerWarning`: `server 'model' was unreachable for 31 s during workload 'gsm8k'` | The server failed some checks and then answered again, so the workload went on. Its requests may have failed meanwhile: look at the workload's logs before trusting its score. |
| The server sees no GPU (`No CUDA GPUs are available`) | Check `runtime.env` and the `*_VISIBLE_DEVICES` quark-eval runs with (`-1` selects none); on ROCm, look for the device-group warning (an image without `stat`); on NVIDIA, check the Container Toolkit. |
| `runtime.gpus [2] asks for GPU 2, past the 2 GPU(s) HIP_VISIBLE_DEVICES=4,5 leaves this process` | An index counts among the GPUs quark-eval sees: use `[0]` or `[1]` for GPUs 4 and 5, or unset the variable and name the machine's GPUs. See [Choosing GPUs](#choosing-gpus). |
| `Inconsistent GPU visibility env vars: HIP_VISIBLE_DEVICES=… vs CUDA_VISIBLE_DEVICES=…` in the server log | vLLM on ROCm refuses the two differing. With `runtime.gpus` quark-eval sets both; without it, set only one in `runtime.env` or in the environment quark-eval runs in. |
| `runtime.port 8000 on 127.0.0.1: [Errno 98] Address already in use` | Another server has that port: use `port: auto` or another number. |
| `exited with code 125` and `Bind for 127.0.0.1:<port> failed` in the log, three times | Other processes keep taking the free ports picked (see [Concurrent runs](#concurrent-runs)); retry, or set a `runtime.port` you reserve. |
| lm-eval gets HTTP 404 | With `args.model` set to a model other than `local-completions` / `local-chat-completions`, give the full URL in `args.model_args.base_url`. |
| A container is left after a crash | The next docker run removes it (a warning names it). Sooner: `docker ps --filter label=quark-eval.service`, then `docker rm -f <name>`. |

## A backend in a container

A workload's own `runtime: {kind: docker, image: ..., environment: image}` runs its backend's
evaluator in a container of the image, with the image's own Python and packages, instead of
quark-eval's managed venv (design: container customization, section 4.2). The image must already
have the evaluator installed. quark-eval stays on this machine: it builds the commands, runs each of
the backend's phases in a container of its own (`docker run --rm`, the image's `python` on its
`PATH`), and reads the output here. A backend's container is built the way a launched server's is
(one container builder), with the same fields:

| Field | Meaning for a backend's container |
|---|---|
| `image` | The image; each phase runs the image the run pulled, by its id, so a tag that moves during the run does not change what runs. |
| `environment` | `image`, the image's own packages (`managed`, a venv built from the backend's lock inside the image, is not available yet). |
| `env` | Its environment: the only way to set one (a workload's own `env` is refused). |
| `gpus` | The GPUs it gets, by index among the GPUs the quark-eval process sees; left out, every one of them. Passed as for a launched server (see [GPUs](#gpus)): a backend may compute on the GPU itself even when its model is served elsewhere. |
| `volumes` | `host:container[:ro\|rw]`, as for a server: everything the container sees besides what quark-eval mounts itself (below). |
| `shm_size` | A `/dev/shm` of its own of that size (`--shm-size`); else Docker's default. |
| `labels` | On top of the run's `containers.labels`; for a key both set, the workload's wins, and the run warns. |

`port` and raw docker `args` do not apply to a backend and are refused.

**Files.** quark-eval mounts only what the feature cannot work without, each at the same path: the
output directory (with the workload's working directory and the configs quark-eval writes for it,
read-write) and quark-eval's own package (whose scripts a phase may run, read-only). Everything else
reaches the container only through `runtime.volumes`, mounted where the entry says; a path the
backend uses must be mounted at the same path. A path the container would not see is refused when
the run is planned, dry runs included, naming the entry to add:

- quark-eval's own inputs: the Hugging Face cache the container's environment names (`HF_HOME` and
  `HF_HUB_CACHE` in `runtime.env`, read-write),
  the local model directory of the workload's service, and the `ext` bundle (read-only);
- the paths a backend's own arguments name, checked by the backend: a NeMo `args.config_file` and
  the `conf/` beside it, an EvalScope `args.dataset-args.<task>.local_path` that is absolute.

```text
workload 'nemo': args.config_file /home/u/conf/eval.yaml is not in the backend's container
(/home/u/conf/eval.yaml is not mounted); add "/home/u/conf:/home/u/conf:ro" to runtime.volumes.
```

A `runtime.volumes` host path that does not exist (Docker would create it as an empty directory),
or a container path quark-eval mounts itself, is refused too. A file the backend reads from
anywhere else is not in the container, and the backend fails on it.

**Environment**: what the backend sets, the workload's `runtime.env` and quark-eval's UTF-8
settings, passed on the docker CLI's stdin: no value is on the command line. Nothing of this
machine's environment reaches the container, the Hugging Face settings included; the image's
`PATH` and `HOME` stay its own. A token or cache the backend needs is set in `runtime.env`,
`${VAR}` taking this machine's value (`HF_TOKEN: "${HF_TOKEN}"`, recorded masked), and a cache it
names is mounted, above.

**User**: the container runs as the image's own user. On a rootless daemon (the ROCm CI runners)
that is this machine's user; on a rootful one, the files the backend writes in the output directory
belong to the image's user (root for most images), and an image whose user is another, unprivileged
one cannot write there. Mapping the container to this machine's user is a follow-up.

**Network**: the workload is built against its endpoints as its container reaches them (see
[clients in containers](#clients-in-containers)): a server quark-eval launches listens beyond
loopback, and one you run yourself must too (the run warns).

**Labels**: each phase's container and the throwaway one that lists the image's packages carry
quark-eval's own labels (`quark-eval.workload`, the owner), then the run's `containers.labels` and
the workload's `runtime.labels` (see [Labels](#labels)).

**What it records**: the run warns (`ImageEnvironmentWarning`) that the backend is outside its
pinned venv. The result's `environment` records the image, its id and its digest (`image`,
`image_id`, `image_digest`; the digest is the workload's `harness` pin), what the image has
installed (`installed.txt`, read in a throwaway container of it), the environment the container got
(`environment.txt`; values of secret-named variables masked, everything else as it was), and, as a
launched server's provenance does, `gpus` and the variables that select them inside (`gpu_env`),
every mount (both paths, the mode, and who asked for it), `labels`, `labels_replaced` and
`shm_size`. The dry run shows every mount, the labels, the GPUs and the shared memory. A rerun in the
same `output_dir` compares the image the tag names on this machine now with the one the finished
run recorded, as for a launched server's image.

**Stopping**: Ctrl-C, a signal or a cancel stop the phase and remove its container. A container a
killed run left is removed by the next run that runs a backend in a container (or launches a docker
server), with a warning.

Refused before anything runs, dry runs included:

- `environment: managed`: not available yet;
- `QUARK_EVAL_<BACKEND>_PYTHON` for that backend: it names an interpreter of this machine, which a
  container does not use;
- a backend that starts containers of its own on the host's daemon (its `unsupported_runtimes`:
  Harbor and Pier, whose trials are docker compose projects, and SWE-bench, whose agent and harness
  start one container per instance);
- an `ext` extension that registers through entry points (lm-eval models, filters, metrics and
  aggregations; NeMo scorers and environments): it would have to be installed into the image.
  Files-only extensions (task YAMLs, `--bench` files) are used from a `runtime.volumes` entry;
- a docker daemon on another machine (`DOCKER_HOST`, or the endpoint of the selected docker
  context: `DOCKER_CONTEXT`, `docker context use`), which cannot mount this machine's files;
- a NeMo sandbox (`args.sandboxes`, a benchmark's `sandbox`, an `override` that sets one, or one in
  the `config_file`): NeMo starts its containers on the host's daemon, which the backend's container
  does not reach;
- `runtime.gpus` on a machine with no GPU, a GPU past the ones the process sees, or a GPU selection
  made twice (`runtime.gpus` and the workload's `env` both selecting them);
- a Windows host, for now: the files are mounted at the same path, and a Windows path is not a path
  in a Linux container.

**Migrating a config.** Before this, a container, a backend's or a launched server's, also got
this machine's Hugging Face settings (`HF_*`, `HF_HOME`), and the Hugging Face cache, the model
directory and (for a backend) the `ext` bundle mounted on its own. Set the settings in
`runtime.env` (`HF_TOKEN: "${HF_TOKEN}"`, `HF_HOME: /data/hf`, `HF_HUB_OFFLINE: "1"`); a path that
is then not mounted is refused with the entry to add to `runtime.volumes`, for example
`volumes: ["/data/hf:/data/hf:rw", "/data/models/qwen:/data/models/qwen:ro"]`.

## Several servers in one run

A run launches one server for each launched service a workload uses. They start one at a time,
each answering its readiness check before the next one starts; all of them are up while the
workloads run; and they stop in the reverse order, the last started first. The engines may
differ: one workload can use a `vllm` service and another an `sglang` one.

`depends_on` is for a service that needs another one up first:

```yaml
services:
  reference:
    engine:  { type: vllm, model: Qwen/Qwen3-0.6B }
    runtime: { kind: docker, image: "rocm/vllm:<tag>" }
  candidate:
    depends_on: [reference]            # started once `reference` is ready, stopped before it
    engine:  { type: sglang, model: Qwen/Qwen3-0.6B }
    runtime: { kind: docker, image: "lmsysorg/sglang-rocm:<tag>" }
workloads:
  - { backend: lm-eval, service: reference, tasks: [gsm8k], runtime: { kind: subprocess } }
  - { backend: lm-eval, service: candidate, tasks: [gsm8k], runtime: { kind: subprocess } }
```

A complete config is in `examples/two_servers.yaml`.

| Field | Default | Meaning |
|---|---|---|
| `depends_on` | `[]` | The names of the services that must be ready before this one is started or used. |
| `engine.health_path` (an `api` service) | the models route of its API | The path checked when another service depends on this one: ready means `GET` on it answers 200. |

`depends_on` means "must be ready first". Who makes a dependency ready does not change:

- **A service quark-eval launches** (any `runtime.kind: subprocess` or `docker`) is prepared,
  started and waited for, as when a workload uses it: its readiness check and model list, within
  `engine.startup_timeout`.
- **An `api` service**, which quark-eval never starts, is checked once, right before what depends
  on it starts or runs: `GET` on `engine.health_path` must answer 200, with `engine.api_key` sent
  as a bearer token when set. The default is the models route under the endpoint's API root:
  `/v1/models` for `url: http://host:8021/v1/completions`, `/openai/v1/models` behind a prefixed
  gateway. An endpoint that is not OpenAI-style sets its own path. There is no waiting and no
  timeout to set: quark-eval does not own that service's lifecycle.
- **An in-process model** cannot be a dependency: it exists only inside its own workload's
  process. Its workload's model can depend on other services (a judge server, say), which are
  started or checked before that workload runs.

Nothing is assumed to be running already.

The services become a dependency graph, and a run sorts it topologically:

- **What is launched:** the services the workloads use and every service they reach through
  `depends_on`, directly or through another, even one no workload uses (`--dry-run` marks it
  `(dependency only: no workload uses it)`, and the log says so when it starts). Nothing else.
- **Start order:** a topological order of that graph, so each service starts after everything it
  depends on is ready. Without any `depends_on` it is the order the workloads first use the
  services. With it, only "dependencies first" is promised; `--dry-run` prints the order.
- **Stop order:** the reverse, however the run ends: success, a failing workload, a server that
  does not start, Ctrl-C, SIGTERM.
- **A dependency that is not ready** (a launched one that cannot be prepared, exits before it is
  ready or is not ready in time; an `api` one whose check fails) fails what depends on it: every
  service that depends on it, directly or through another, is neither prepared nor started, and
  its workloads fail with `… its dependency, service '<dependency>', is not ready: …`. The other
  services start and their workloads run, the result is written, the exit code is 3, and the
  summary line names the dependency: `1 of 2 workload(s) failed: candidate-gsm8k (its
  dependency, service 'reference', was not ready); …`. Running the same command again in the same
  `output_dir` reuses what finished and runs those workloads again
  (see [Running again in the same output_dir](overview.md#running-again-in-the-same-output_dir-resume)).

It does not pass anything from one server to another: a server is not given the endpoint of the
service it depends on. A server lost while the workloads run does not stop the ones that depend on
it.

**What a run records.** A dependency can shape the results without any workload using it (a tool
server, a judge, a server that prepares a dataset). So each run records, in
`provenance.depends_on`, every service its own service depends on, directly or through another, by
name: a launched server's record (as `provenance.server` gives it: image and digest or venv, log,
GPUs), an `api` service's URL, model id, the URL checked and when it answered (`ready_at`), and for
one that was not ready, why (`start_error`). A rerun compares them too: a finished workload whose
dependency is configured otherwise, or whose image changed on this machine, stops the run, naming
the difference and `--fresh`.

The config is refused when it loads, so `--dry-run` refuses it too, when a `depends_on`:

| `depends_on` | Error |
|---|---|
| names a service that is not defined | `service 'candidate' depends_on unknown service 'nope'; defined services: […]` |
| forms a cycle (a service naming itself is one) | `depends_on has a cycle: reference -> candidate -> reference. …` |
| names a service twice | `depends_on names ['reference'] more than once; name each service once` |
| names an in-process model | `service 'candidate' depends_on 'local', an in-process model: it runs inside its own workload's process, so there is nothing to wait for or reach; …` |

Every service is checked, including one no workload uses. An `api` service's `engine.health_path`
is refused when no service depends on it: nothing would read it.

`--dry-run` prints the servers in the order they will start in, with a first line that states it
when there is more than one, and a `depends_on:` line for each server that has one:

```text
── dry-run: 2 servers, started in this order and stopped in the reverse: reference, candidate ──

── dry-run: server 'reference' (engine.type=vllm, runtime.kind=docker) ──
  …
── dry-run: server 'candidate' (engine.type=sglang, runtime.kind=docker) ──
  …
  depends_on: reference (ready before this server starts)
  start: docker run …
```

From Python, `list(plan.servers)` is the same order.

## Clients in containers

quark-eval reaches a server it launches on `127.0.0.1`. A backend whose model client runs in a
container of its own (an agent a harness starts in each trial container) finds that container at
`127.0.0.1`, not the host. Such a backend says so (`BackendAdapter.client_networks`, see
[Reaching the model](adding_a_backend.md#reaching-the-model)), and then:

- the server listens on every interface (`--publish 0.0.0.0:<port>:<port>` for docker,
  `--host 0.0.0.0` for the subprocess runtime), and quark-eval still reaches it on `127.0.0.1`;
  a dry run shows the bind in the server's `start:` line;
- the backend gives each client the URL as its network reaches it (`DockerBridgeNetwork`: the
  host is `host.docker.internal`, which the container resolves with
  `--add-host host.docker.internal:host-gateway`, Docker 20.10 or newer). On a **rootless**
  Docker daemon that name leads to the daemon's own bridge, where a published port does not
  answer, so the network gives the container this machine's own address instead (the one a
  connection to another machine leaves from, else the hostname). quark-eval asks `docker info`
  which it is, once, and takes a machine without Docker for rootful;
- a server listening on every interface can be used by anyone who can reach the machine, other
  users of a shared host included, so quark-eval warns once when `engine.api_key` is unset (for an
  engine that takes no key, SGLang, the warning says the network must be trusted or restricted).
  With a key set it says nothing: the server asks for it, and the clients send it. A key covers the
  model routes only: vLLM (0.33.0) guards `/v1`, `/v2`, `/inference` and `/cohere`, so `/health`,
  `/metrics` and `/tokenize` answer anyone who reaches the port. Docker publishes a port through
  its own firewall rules, which the host's firewall policy (ufw, firewalld) does not apply to.
  quark-eval does not refuse, because how a server authenticates is up to its engine, and a site
  may trust its network.

A server you run yourself (an `api` service) is reached at the URL you gave. When that is this
machine's own address (`127.0.0.1`, `localhost`, `0.0.0.0`), a container client reaches it as
`host.docker.internal` instead and the plan says so: your server must listen beyond loopback.
Clients in the backend's own process, or in a container that shares the host's network, change
nothing: the server stays on loopback.

## Execution

### `local`

The server runs on this machine, listens (or is published) on `127.0.0.1`, and quark-eval
reaches it there (`Execution.server_address()`). It listens on every interface instead when a
backend's client runs in a container ([Clients in containers](#clients-in-containers)); quark-eval
still reaches it on `127.0.0.1`. It is the default and, for now, the only execution: anything
else (`where: slurm`, …) is rejected when the config loads.

## Extending

Each axis is a registry, keyed by its discriminator (`type`, `kind`, `where`). A spec joins
with a decorator, and a package outside quark-eval adds one through an entry point, so adding a
variant edits no central list:

| Axis | Spec registry (`quark_eval.config`) | Entry point group | Code that runs it |
|---|---|---|---|
| engine | `@engines.register` | `quark_eval.engines` | `@EngineServer.register` (`quark_eval.servers`), for a server engine |
| runtime | `@runtimes.register` | `quark_eval.runtimes` | `@ServiceRuntime.register` (`quark_eval.runtime`) |
| execution | `@executions.register` | `quark_eval.executions` | its `server_address()` |

A new runtime kind that launches a server subclasses `ServerRuntime` (`quark_eval.servers`),
which owns the port, the log, the readiness wait and the teardown, and implements `env`,
`command`, `describe` and `port_setting`, plus `_prepare` (what must hold first) and `_cleanup`
(what outlives the process, as a container does) when it needs them. A new server engine's
`EngineServer` gives its `command_name`, its `server_args`, the flags it `reserved`, its `url`
and its readiness check (`is_ready`), which is also how a started server is checked while
workloads run on it; `api_key_env` names the environment variable the engine reads its key
from, which is how `engine.api_key` reaches it (None: it has no channel off the command line, and
`engine.api_key` is refused); `unsupported_runtimes` names the
`runtime.kind` values it does not run on, each with the reason, as a runtime names its
`unsupported_hosts` (an engine with no `lock` names `subprocess`, which would build its venv from
it); `result_env` lists the environment variables, as upper-case glob patterns, that change what
the engine computes (`("VLLM_*",)`; SGLang `("SGLANG_*", "SGL_*")`), so a re-run of a snapshot warns
when one differs from the run that wrote it. Say in a comment why each is there; a location
(`*_DIR`, `*_PATH`, `*_HOME`, `*_ROOT`, anything with `CACHE` in it) is never compared. The same
attribute on a GPU vendor's `GpuSupport` (`NvidiaGpus`: `CUDA_*`, `NVIDIA_*`,
`*_VISIBLE_DEVICES`) declares what that vendor's runtime reads. See
[the environment a re-run compares](overview.md#the-environment-a-re-run-compares) and the
[API reference](api.md#model-servers--quark_evalservers).
