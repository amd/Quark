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
  - { backend: lm-eval, service: model, tasks: [gsm8k] }
```

Keeping the three apart means a new way of running a model changes one axis only: the same
`vllm` engine runs from a vendor image (`runtime.kind: docker`) or from a virtualenv quark-eval builds from its
own lock (`runtime.kind: subprocess`), without any change to the engine or the workloads.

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

An `api` service takes no `runtime` and no `execution`: quark-eval only connects to it.

### `vllm`: a server quark-eval launches

| Field | Default | Meaning |
|---|---|---|
| `model` | required | Weights to serve: a local directory or a Hugging Face repo id. |
| `served_model_name` | `model` | The name the server answers to, which the workloads send. |
| `startup_timeout` | `1800` | Seconds the server has, from its launch, to load the model and answer. Preparing the launch (pulling a docker image) does not count. |
| `health_path` | the engine's (`/health`) | The path polled for readiness: a GET that answers 200 once the model is loaded. Then `/v1/models` must list the served name. |
| `args` | `[]` | The engine's own flags, appended verbatim: `["--tensor-parallel-size", "2"]`. |
| `source` | none | A backend-specific model type (lm-eval's `--model`). |
| `api_key` | none | A key the server requires on every request; the workloads send it. |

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
- **A server that dies mid-run is not noticed.** The workload keeps waiting for it and quark-eval
  does not exit by itself (send it SIGTERM; the container is then removed).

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
`QUARK_EVAL_VLLM_PYTHON` names. It has the fields docker's has in common, `env` (the server's
environment: pin its GPUs there) and `port` (a number, or `auto` for a free one); the server
listens on loopback, or on every interface when a backend's client runs in a container (see
[Clients in containers](#clients-in-containers)). It runs on Linux x86_64 with a GPU: quark-eval refuses it on Windows
before any work, and on a machine with no GPU or too old a glibc a dry run warns and a real run
fails before building anything. The first run builds the virtualenv (about 20 GB), which
`engine.startup_timeout` does not count. [Installation](install.md#model-servers) has the rest.

```yaml
services:
  model:
    engine: { type: vllm, model: Qwen/Qwen3-0.6B, args: ["--max-model-len", "8192"] }
    runtime: { kind: subprocess, env: { HIP_VISIBLE_DEVICES: "0" } }
workloads:
  - { backend: lm-eval, service: model, tasks: [gsm8k] }
```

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
      env: { HIP_VISIBLE_DEVICES: "0" }
      args: ["--shm-size", "16g"]
workloads:
  - { backend: lm-eval, service: model, tasks: [gsm8k] }
```

A complete config is in `examples/vllm_docker.yaml`.

#### Fields

| Field | Default | Meaning |
|---|---|---|
| `image` | required | The image to run, `repo:tag` or `repo@sha256:<digest>`. Pulled when it is not present. |
| `env` | `{}` | Extra environment for the container. Pin devices here. |
| `port` | `auto` | The server's port, the same inside and outside the container; `auto` picks a free one. |
| `args` | `[]` | Extra `docker run` options, placed before the image. See [Extra docker options](#extra-docker-options). |

#### What a run does

1. **Planning, before any work** (`--dry-run` and `Evaluator.plan` stop here): every launched
   service a workload uses gets its server runtime, so an engine or runtime quark-eval cannot
   launch, or an `engine.args` flag it generates, fails the run before anything starts. A
   service no workload uses is never launched. The plan holds them (`Plan.servers`).
2. **Every workload is built** against the server's placeholder endpoint
   (`http://127.0.0.1:<auto>/v1`), so a bad backend arg fails before a server loads weights.
3. **The backends are prepared**: each workload's backend venv is built and its extensions
   installed (`backend '<name>': environment ready` in the log). A backend that cannot be
   prepared fails its own workload; the others still run, and a server that only failed
   workloads use is never prepared or started.
4. **The servers are prepared**, one per service, in order of first use: the engine's venv is
   built from its lock, an image is pulled, the machine is checked. This happens before the
   first server starts, so a broken lock or a missing image fails in seconds with the GPUs free.
   Each server first removes what a killed quark-eval left running (an orphan, see
   [Concurrent runs](#concurrent-runs)), so the checks and the build do not run while it still
   holds the GPUs. A server that cannot be prepared fails the run with a `ServerStartError` (the
   CLI's `Error: server '<name>': …`) before any server starts. No workload runs and **no
   `quark_eval_result.yaml` is written**; the effective-config snapshot and the server log
   (`logs/server-<name>.log`, with what the preparation printed) are. A backend that cannot be
   prepared (step 3) is different: it is recorded as a failed run, and the result is written.
5. **The servers start**, one per service even when several workloads use it. Each must
   answer before the first workload runs; one that does not fails the run with a
   `ServerStartError`, after stopping the ones already started.
6. **The workloads run** against the live endpoints, each built again for them. The service
   stays as you configured it; the endpoint is handed to the backends beside it.
7. **The servers stop**, however the run ends: success, a failing workload, an error, Ctrl-C.
   One that fails to stop never keeps the others up.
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
  env: HIP_VISIBLE_DEVICES=0
  image: rocm/vllm:rocm10.1.0_ubuntu24.04_py3.14-pytorch_2.13.0_vllm-0.29.0
  container: quark-eval-model-c4d86100
  container env: HF_TOKEN HF_HOME HIP_VISIBLE_DEVICES (on the CLI's stdin)
  start: docker run --rm --name quark-eval-model-c4d86100 --label quark-eval.service=model
         --publish 127.0.0.1:<auto>:<auto> --ipc host
         --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined
         --env-file /dev/stdin
         --volume /home/me/.cache/huggingface:/home/me/.cache/huggingface:rw
         --shm-size 16g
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

#### The command, piece by piece

- **`--rm --name … --label quark-eval.service=<service>`**: a container per run with a unique
  name, removed when it stops. The label finds any that were left behind:
  `docker ps --filter label=quark-eval.service`.
- **`--label quark-eval.owner=<host>:<pid>:<start time>`**: the quark-eval process that started
  it, so a later run can tell a container that process left behind (see the end of
  [Lifecycle of one server](#lifecycle-of-one-server)).
- **`--entrypoint vllm <image> serve …`**: the engine's own command from the image's `PATH`.
  The image's own entrypoint is not used.
- **`--publish 127.0.0.1:<port>:<port>`** and **`--host 0.0.0.0`**: see [Network](#network).
- **`--ipc host`**: shared memory for tensor-parallel workers, as vLLM's own Docker
  instructions run it.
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

The container gets every GPU of the machine, the way each vendor's containers take them:

| Accelerator (as detected) | `docker run` options |
|---|---|
| ROCm (`/dev/kfd` present) | `--device /dev/kfd --device /dev/dri`, `--group-add <gid>` for the groups that own those device nodes, and `--security-opt seccomp=unconfined`, as ROCm's container documentation runs it |
| CUDA (NVIDIA driver loaded) | `--gpus all` (needs the NVIDIA Container Toolkit), unless `runtime.args` sets `--gpus` |
| CPU | none |

The groups are numbered as the container sees them, which is not always as the host does:
rootless Docker maps the host's groups to other ids inside its user namespace (on our CI
runners, the host's `video` group is `2` there). So before the server starts, quark-eval reads
them from the image itself: it runs `stat -c %g` on the device nodes in a throwaway container
with the same devices. With a rootful daemon this gives the host's ids. If the image cannot say
(no `stat`), quark-eval uses the host's ids and warns. The probe runs once the image is here, so
it is quick, and a hung daemon cannot hold it longer than `startup_timeout`. The probe container
is named `<container>-probe` and labelled like the server's, so one left behind is found and
removed the same way. A dry run shows the host's ids.

`QUARK_EVAL_ACCELERATOR` overrides the detection. To give the server some of the GPUs only,
pin them in `runtime.env`; quark-eval sets no device variable itself. On NVIDIA, `--gpus` in
`runtime.args` (`["--gpus", "device=0,1"]`) pins them too: it then replaces quark-eval's
`--gpus all`, since the docker CLI adds repeated `--gpus` up rather than taking the last one. The
e2e suite checks the pinning by what torch sees inside the container.

```yaml
runtime:
  kind: docker
  image: rocm/vllm:<tag>
  env:
    HIP_VISIBLE_DEVICES: "2,3"   # CUDA_VISIBLE_DEVICES on NVIDIA
```

#### Environment

The container does not inherit quark-eval's environment: an image sets its own `PATH`,
library paths and accelerator variables, and the host's would break them. It gets:

1. the host's Hugging Face settings, every variable starting with `HF_` or `HUGGING_FACE_`
   (`HF_TOKEN`, `HF_HUB_OFFLINE`, `HF_ENDPOINT`, …);
2. `HF_HOME`, set to the host's Hugging Face home when it exists, which is mounted at the
   same path (see [Files](#files));
3. the engine's key, `VLLM_API_KEY`, when `engine.api_key` is set;
4. `runtime.env`, which overrides the first two. It may not set a variable the engine sets from its
   own settings (`VLLM_API_KEY` when `engine.api_key` is set, which the workloads send too):
   quark-eval refuses that before any work, as it does for every server runtime.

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

Paths inside the container are the host's paths: every mount is at the same path, so a path in
the config or in the environment means the same thing in both places.

| Mounted | When | Mode |
|---|---|---|
| The container's `HF_HOME`: `runtime.env`'s, else the host's Hugging Face home (`HF_HOME`, else `$XDG_CACHE_HOME/huggingface`, else `~/.cache/huggingface`) | it is an absolute path that exists on the host | read-write, so a model is downloaded once and shared with the host |
| The container's `HF_HUB_CACHE` (`runtime.env`'s, else the host's) | it is an absolute path that exists on the host, outside the mounted `HF_HOME` | read-write |
| `engine.model` | it is a local path | read-only |

A relative `engine.model` (`./models/qwen`) also sets the container's working directory to
quark-eval's, so it resolves as on the host and the server answers to the name as written. A
Hugging Face repo id is not mounted: it is read from (or downloaded into) the shared cache.

quark-eval does not create a missing cache directory. With the default image user (often
`root`) and a rootful Docker daemon, files the server downloads into the shared cache are owned
by that user; rootless Docker maps them to you.

Mount anything else with `args`: `["--volume", "/data/eval:/data/eval:ro"]`.

#### Extra docker options

`runtime.args` holds any other `docker run` option, placed before the image: `--shm-size 16g`,
`--volume …`, `--cap-add SYS_PTRACE`, `--user 1000:1000`, `--ulimit …`. The options quark-eval
sets itself are rejected when the config loads, whether written long, short, or inside a
cluster of short options (`-td`). An option's value is read as its value (`--label -d` sets a
label), not as another option:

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

A `runtime.env` key must be one an env file can carry: not empty, not starting with `#` (a
comment there), and without `=` or whitespace.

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
5. **Stop.** quark-eval sends SIGTERM to the docker CLI, which forwards it to the server for a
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
Ctrl-C does, then quark-eval exits with code 143: in a run that launches servers, quark-eval
handles SIGTERM itself from the moment it starts preparing (so a backend or engine venv build, or
an image pull, in progress is stopped too and leaves nothing writing into the venv cache) until
the servers are down, and restores the handler it found afterwards (a SIGTERM that was ignored stays
ignored). From Python, the run raises `SystemExit(143)` once the servers are down; the handler
is only set in the main thread. A Ctrl-C or SIGTERM during the teardown itself does not cut it
short either: every server is stopped first.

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
- On ROCm, access to `/dev/kfd` and `/dev/dri` for your user, as for any ROCm workload.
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
| The server sees no GPU (`No CUDA GPUs are available`) | Check `HIP_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` in `runtime.env`; on ROCm, look for the device-group warning (an image without `stat`); on NVIDIA, check the Container Toolkit. |
| `runtime.port 8000 on 127.0.0.1: [Errno 98] Address already in use` | Another server has that port: use `port: auto` or another number. |
| `exited with code 125` and `Bind for 127.0.0.1:<port> failed` in the log, three times | Other processes keep taking the free ports picked (see [Concurrent runs](#concurrent-runs)); retry, or set a `runtime.port` you reserve. |
| lm-eval gets HTTP 404 | With `args.model` set to a model other than `local-completions` / `local-chat-completions`, give the full URL in `args.model_args.base_url`. |
| A container is left after a crash | The next docker run removes it (a warning names it). Sooner: `docker ps --filter label=quark-eval.service`, then `docker rm -f <name>`. |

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
and its readiness check; `api_key_env` names the environment variable the engine reads its key
from, which is how `engine.api_key` reaches it (None: it has no channel off the command line, and
`engine.api_key` is refused); `unsupported_runtimes` names the
`runtime.kind` values it does not run on, each with the reason, as a runtime names its
`unsupported_hosts` (an engine with no `lock` names `subprocess`, which would build its venv from
it). See the [API reference](api.md#model-servers--quark_evalservers).
