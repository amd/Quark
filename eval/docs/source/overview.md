# Overview

## What it is

`quark-eval` is a thin broker. It owns **orchestration, translation, and normalization**
— not evaluation. Every headline number comes from a backend; the broker's value is the
uniform, versioned interface around those backends plus out-of-band customization.

## Input schema (lean v1)

Only genuine broker concepts live at the top level:

- **`services:`** — a map of named model sources. Each has an `engine` (what provides
  the model; `engine.type` is required), a `runtime` (how it runs) and an `execution`
  (where); [Model services](services.md) explains the three and every value in detail:
  - `engine.type: api` (`url` required; `id`, `source`, `api_key`) connects to an already-served
    OpenAI-compatible URL; it takes no `runtime` or `execution`.
  - `engine.type: vllm` (`model`, `served_model_name`, `startup_timeout`, `args`, `api_key`)
    with `runtime.kind: docker` (`image`, `env`, `port`, `args`) and `execution.where: local`
    is a server quark-eval starts in a container of the image you name, before the workloads
    that use it, and stops after them; the result records the image digest it ran. See
    [The docker runtime](services.md#the-docker-runtime). With `runtime.kind: subprocess` (`env`,
    `port`) the server runs as a child process from the venv quark-eval builds from its vLLM lock
    (see [Installation](install.md#model-servers)). `engine.type: sglang` runs from an image only
    (`runtime.kind: docker`; see [Model services](services.md#sglang-a-server-quark-eval-launches-in-a-container)):
    with `runtime.kind: subprocess` it is refused before any work.
  - `engine.type: pytorch` (`model`, `load_options`) is a model the evaluation backend loads in
    its own process: no server, no URL, nothing for quark-eval to launch. Its `runtime.kind` is
    `in_process` and its `execution.where` is `local`; both are filled in when omitted. lm-eval
    runs it as `--model hf` with `pretrained` set to `model`, and passes `load_options` into its
    `--model_args` (the workload's own `args.model_args` win). Device and dtype are lm-eval's
    defaults, the GPU when the machine has one and the model's own dtype, unless the workload
    sets `args.device` or the engine sets `load_options.dtype`. Backends that need a served
    endpoint (nemo, bfcl, evalscope) reject an in-process service.
  - `engine.type: onnxruntime` / `onnxruntime-genai` (`model`, `load_options`, `provider`) is
    an ONNX model the evaluation backend loads the same way, with ONNX Runtime or ONNX Runtime
    GenAI. lm-eval runs it as `--model onnxruntime` / `--model onnxruntime-genai` with
    `pretrained` set to `model`, a local Model Builder export (its directory or its `.onnx`
    file), and `execution_provider` set to `provider`; see [ONNX models](#onnx-models).
  - Each axis (`engine`, `runtime`, `execution`) is a registry: a spec joins with a decorator
    (`@engines.register`, …), and an out-of-tree package adds one through the
    `quark_eval.engines` / `quark_eval.runtimes` / `quark_eval.executions` entry points.
    A runtime spec says how a model runs; the code that brings it up and down is a
    `ServiceRuntime` subclass registered for that spec (`@ServiceRuntime.register`, in the same
    entry-point module for a plugin), which declares the hosts it does not run on with
    `unsupported_hosts`, as a backend does. `in_process` and `docker` are implemented today. Every execution
    says where a server it places listens and is reached (`server_address()`); `local` is
    `127.0.0.1` for both.
- **`workloads:`** — a list; each binds a `backend` to its `tasks` and the `service` it uses,
  with the backend's own `args` and, optionally, `env` (environment variables for its process)
  and an `id` naming it (see [Workload ids](#workload-ids-and-the-output-layout)).
- **`output_dir`**, **`ext`** — where results are written; optional custom-extension bundle.

Backend-native knobs (sampling, few-shot, example/problem limits) are **not** normalized —
they live in each workload's `args`, in that backend's own vocabulary (see
[Backend args](#backend-args) and the per-backend [reference](backends.md)).

### Served and in-process models side by side

Each workload runs where its own service says, so one config can mix a served endpoint and a
model a backend loads itself:

```yaml
services:
  served: { engine: { type: api, url: http://127.0.0.1:8000/v1, id: Qwen/Qwen3-8B } }
  local:  { engine: { type: pytorch, model: Qwen/Qwen3-8B } }
workloads:
  - { backend: nemo,    service: served, tasks: [gsm8k] }      # needs a served endpoint
  - { backend: lm-eval, service: local,  tasks: [hellaswag] }  # --model hf --model_args pretrained=Qwen/Qwen3-8B
```

The `local` model loads on the GPU when the machine has one, in the model's own dtype. A
workload with no service at all (a config with an empty `services:`) runs lm-eval in-process
on a tiny demo model, `EleutherAI/pythia-14m`, on CPU in float32.

### ONNX models

An ONNX model is a local Model Builder export (not a Hugging Face repo id), run by one of two
engines; lm-eval loads each with its model of the same name:

| `engine.type` | Runs on | lm-eval |
| --- | --- | --- |
| `onnxruntime` | ONNX Runtime's session API | `--model onnxruntime` |
| `onnxruntime-genai` | ONNX Runtime GenAI | `--model onnxruntime-genai` |

```yaml
services:
  onnx:
    engine: { type: onnxruntime, model: /exports/qwen3-8b-fp16, provider: cuda }
workloads:
  - { backend: lm-eval, service: onnx, tasks: [hellaswag] }
    # --model onnxruntime --model_args pretrained=/exports/qwen3-8b-fp16,execution_provider=cuda
```

The workload's `args.model` still picks another lm-eval model with the same `model_args`, e.g.
`winml` on Windows. `provider` is required and names the execution provider, in any case: `cpu`
or `cuda`, and `amdgpu` for `onnxruntime-genai`, the ones its end-to-end tests run. Any other name
(`migraphx`, `tensorrt`, `dml`, a typo such as `cuda0`) fails when the config is loaded, listing
the accepted ones.

The provider picks the ONNX Runtime build in lm-eval's virtualenv: `cpu` always runs on the CPU
build (`onnxruntime`, `onnxruntime-genai`), on any machine, so a CUDA or ROCm server can run a
model on its CPU with no setting; `cuda` runs on the CUDA build (`onnxruntime-gpu`,
`onnxruntime-genai-cuda`) of a CUDA machine, or on a `cuda12` machine on ONNX Runtime's CUDA 12
build (a Turing or newer GPU: ONNX Runtime has no Volta kernels); ONNX Runtime GenAI has no CUDA
12 build, so it is refused there before any work; `amdgpu` runs `onnxruntime-genai` on the GPU of a
ROCm machine.

| Provider | `onnxruntime` engine | `onnxruntime-genai` engine |
| --- | --- | --- |
| `cpu` | `onnxruntime` | `onnxruntime-genai` |
| `cuda` | `onnxruntime-gpu` (CUDA 13; 1.27.1 on CUDA 12 for `cuda12`) | `onnxruntime-genai-cuda` (not on `cuda12`) |
| `amdgpu` | (none) | `onnxruntime-genai` with `quark-hip-ep` |

`amdgpu` is ONNX Runtime GenAI's AMD GPU provider. It loads [hip-ep](https://github.com/ROCm/hip-ep),
AMD's execution provider for ONNX Runtime, which lm-eval's ROCm virtualenv installs as the
`quark-hip-ep` wheel (`tools/hip_ep` builds it, with fixes hip-ep needs here). The wheel runs on
the ROCm that PyTorch's ROCm wheel bundles and has kernels for MI210 / MI250 (`gfx90a`),
MI300X / MI325X (`gfx942`), MI350X / MI350P / MI355X (`gfx950`) and Radeon AI PRO R9700
(`gfx1201`). hip-ep compiles the model for the GPU when it loads, which takes a while the first
time. `--model onnxruntime` cannot load hip-ep, so the `onnxruntime` engine has no ROCm GPU build.
On Windows the `quark-hip-ep` wheel carries the ROCm it needs (TheRock's SDK, there being no ROCm
torch to borrow it from) and hipBLASLt kernels for `gfx1151` and `gfx1201`.
On `amdgpu`, ONNX Runtime GenAI captures HIP graphs for its decode steps, which keep static
buffers on the GPU: leave memory beyond the model's weights when sizing `max_length`.

A model never runs on another provider than the one asked for, because a different provider gives
different numbers:

- A provider the build does not run, as the command gets it (the engine's `provider`, overridden by
  `load_options.execution_provider`, then by `args.model_args.execution_provider`), is refused when
  the run starts (also on a dry run), naming the build and its provider, instead of failing inside
  lm-eval after its virtualenv is built: `cuda` on a CPU machine, or a name from `args.model_args`
  such as `tensorrt`. With `QUARK_EVAL_LM_EVAL_PYTHON` set, quark-eval does not know that
  interpreter's build and does not check.
- On a ROCm machine, `cuda`, or the `onnxruntime` engine (or `winml`) on its GPU, is refused when the
  run starts (also on a dry run), rather than running on the CPU: use `onnxruntime-genai` with
  `provider: amdgpu`, or `provider: cpu`.
- ONNX Runtime falls back to its CPU provider, with only a log line, when the requested one cannot
  initialize (for instance when the CUDA libraries are missing). On the CUDA build, quark-eval
  starts lm-eval through a small launcher (`backends/lmeval/scripts/onnx_launch.py`, run with
  lm-eval's interpreter) that first has ONNX Runtime preload the CUDA libraries from the venv's
  `nvidia-*` wheels, and then, for `--model onnxruntime`, builds a session on a tiny model and
  stops the run if the provider is not the one in use. ONNX Runtime GenAI raises by itself. On the
  ROCm build the launcher instead imports `quark_hip_ep.lm_eval_plugin`, which points ONNX Runtime
  GenAI at hip-ep (an `AMDGPU_EP_PATH` already set stays, with a warning) and frees the model
  before ONNX Runtime GenAI unloads hip-ep at exit, which would otherwise crash the process after
  the results are written.

`load_options` reach lm-eval's `--model_args` (e.g. `max_length`, `max_gen_toks`,
`provider_options`); these models score one request at a time, whatever `batch_size` says.

### Workload ids and the output layout

Every workload has an `id`, unique within the config. It names the workload's working
directory, `<output_dir>/workloads/<id>/`, where its backend runs and leaves its native output
(and each phase's logs, under `_logs/`), and it is the `id` of the workload's run in
`quark_eval_result.yaml`, so you can find a workload's results by name. The workloads have
`workloads/` to themselves, apart from the files quark-eval writes into `output_dir` itself, so an
`id` never takes one of their places:

```text
<output_dir>/
  quark_eval_result.yaml      # the result: one run per workload
  workloads/
    <id>/                     # one per workload: the backend's native output, _logs/
```

The `id` is optional. A workload without one is named after its backend when it is the only
workload of that backend, and `<backend>-<n>` when the backend appears in several workloads,
`n` counting that backend's workloads in config order from 1. Give an `id` when one backend
runs more than once, so directories and results say which run is which:

| Workloads (`backend`, `id`) | Their ids and working directories, under `workloads/` |
|---|---|
| `lm-eval`; `nemo` | `lm-eval/`, `nemo/` |
| `lm-eval`, `id: llama-8b` | `llama-8b/` |
| `lm-eval`; `lm-eval`; `nemo` | `lm-eval-1/`, `lm-eval-2/`, `nemo/` |
| `lm-eval`, `id: llama-8b`; `lm-eval`, `id: qwen-8b` | `llama-8b/`, `qwen-8b/` |
| `lm-eval`, `id: llama-8b`; `lm-eval` | `llama-8b/`, `lm-eval-2/` |

One backend on two models, each workload named:

```yaml
services:
  llama: { engine: { type: api, url: http://localhost:8000/v1, id: meta-llama/Llama-3.1-8B } }
  qwen:  { engine: { type: api, url: http://localhost:8001/v1, id: Qwen/Qwen3-8B } }
workloads:
  - { backend: lm-eval, id: llama-8b, service: llama, tasks: [gsm8k] }   # <output_dir>/workloads/llama-8b/
  - { backend: lm-eval, id: qwen-8b,  service: qwen,  tasks: [gsm8k] }   # <output_dir>/workloads/qwen-8b/
```

```yaml
# quark_eval_result.yaml
runs:
  - id: llama-8b
    backend: { name: lm-eval, ... }
    raw_backend_output_ref: <output_dir>/workloads/llama-8b/...
  - id: qwen-8b
    backend: { name: lm-eval, ... }
    raw_backend_output_ref: <output_dir>/workloads/qwen-8b/...
```

- **What an id may be.** Letters, digits, `.`, `_` and `-`, starting with a letter or digit and
  at most 128 characters long, so it is always a plain directory name. It also must not:
  - end with `.` (Windows drops it, so `a.` and `a` would be one directory);
  - be a device name Windows reserves (`CON`, `PRN`, `AUX`, `NUL`, `COM1`–`COM9`,
    `LPT1`–`LPT9`), with or without an extension (`nul.txt`).
- **Unique, ignoring case.** Two workloads whose ids differ only in case (`Foo`, `foo`) are an
  error like two with the same `id`: on a case-insensitive filesystem (macOS, Windows) they
  would share one directory.
- **Defaults never collide.** A default id skips any name another workload already holds,
  whether given as an `id` (in any case) or a backend's own name: a workload `id: lm-eval-1`
  pushes the unnamed `lm-eval` workloads on to `lm-eval-2`,
  `lm-eval-3`.
- **Adding a workload can rename the default.** A config with one unnamed `lm-eval` workload
  writes to `workloads/lm-eval/`; add a second and they become `workloads/lm-eval-1/` and
  `workloads/lm-eval-2/`. Set `id` when the names matter to you (scripts, dashboards), and to
  select the workload with `-O 'workloads[id=…]'`, which refuses a numbered default.

`examples/repeated_backend.yaml` runs one backend on two models this way.

### What each run ran from

quark-eval records, in every run's `provenance`, what its backend ran from, so a result says what
produced its numbers without asking whoever ran it. It writes this itself, for every backend; no
backend records it:

```yaml
runs:
  - id: lm-eval
    backend: { name: lm-eval, version: 0.4.14.dev0, argv_sha256: … }
    provenance:
      env_spec: ~/.cache/quark-eval/envs/lm-eval-9eb04b44290e-rocm/bin/python
      environment:
        python: ~/.cache/quark-eval/envs/lm-eval-9eb04b44290e-rocm/bin/python
        managed: true                    # quark-eval's venv; false for QUARK_EVAL_<BACKEND>_PYTHON
        venv: lm-eval-9eb04b44290e-rocm
        lock_digest: 9eb04b44290e        # of the backend's pyproject.toml and uv.lock
        versions: { lm-eval: …, torch: 2.14.1+rocm7.2, transformers: … }
        installed: <output_dir>/workloads/lm-eval/_logs/installed.txt   # uv pip freeze
        environ: <output_dir>/workloads/lm-eval/_logs/environment.txt   # every variable it got
        set: { PYTHONIOENCODING: utf-8 }                 # what quark-eval set for the process
        removed: { PYTHONPATH: /home/me/lib }            # and what it took away
        phase_env: [{ HF_HUB_OFFLINE: "0" }]             # what the backend set for each phase
```

- **`versions`**: the backend's own packages (its evaluators) and, when it has them, `torch` and
  `transformers`, the libraries most results depend on beneath it. Everything else is in
  `installed`, every package with its version, kept next to the phase logs.
- **`backend.version`** is the installed version of the backend's evaluator when the backend's
  own output does not say.
- **The environment**: `set`, `removed` and `phase_env` are what quark-eval and the backend
  changed, not what the workload's own `env` sets back (that is in the config). `environ` is the
  whole environment the backend's process received, inherited variables included, one
  `NAME=value` per line: any of them can change what a backend does (`CUDA_VISIBLE_DEVICES`,
  `HF_HUB_OFFLINE`, `PYTORCH_TUNABLEOP_ENABLED`, …), and which ones it reads cannot be known.
- **The run's `QUARK_EVAL_*` variables** (`QUARK_EVAL_ACCELERATOR`, `QUARK_EVAL_CACHE`, an
  interpreter override, …) are in the result's `config.quark_eval_variables`.
- **A launched server** that runs from an interpreter records the same under
  `provenance.server.environment`, with its lists next to its log (`server-<name>.installed.txt`,
  `server-<name>.environment.txt`);
  one run from an image records the image and its digest instead.
- When uv cannot list the packages, `installed_error` says why, and the run goes on.

```{warning}
Values of variables named like a secret (`*_KEY`, `*_TOKEN`, `*_SECRET`, `*_PASSWORD`) are
`<not recorded>`, in the result and in `environment.txt`; nothing else is masked. A secret under
another name (a password inside a `DATABASE_URL`), and your user name, host names and paths, are
written as they are. Check `environment.txt` before you share an output folder or cite it
publicly. Full secret redaction is its own design (QUARK-1497).
```

#### The machine a run ran on

Two runs of the same config, lock and environment can still differ because they ran on different
GPUs or drivers. The result says which, once for the whole run, in its own `provenance`. It is the
machine quark-eval runs on, so it is left out when no model ran there: every service is an
`engine.type: api` one, or a container's Docker daemon is on another machine (`DOCKER_HOST`):

```yaml
provenance:
  machine:
    accelerator: rocm              # what quark-eval detects here (or QUARK_EVAL_ACCELERATOR)
    os: { name: Ubuntu 24.04.3 LTS, kernel: 6.8.0-79-generic, arch: x86_64, libc: glibc 2.39 }
    cpu: { model: AMD EPYC 9654 96-Core Processor, logical_cores: 384 }
    memory_gib: 1511.4
    gpus:
      - { vendor: AMD, model: AMD Instinct MI300X, memory_gib: 192.0, pci: "0000:05:00.0", target: gfx942, driver: amdgpu }
      # … one entry per AMD or NVIDIA GPU
    drivers: { amdgpu: 6.12.12, rocm: 7.0.2-56 }   # NVIDIA: nvidia, cuda_toolkit
runs: …
```

- **`gpus`** lists every AMD and NVIDIA GPU on the machine. Which ones a backend or a server saw
  is in its `environ` file (`HIP_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`). An AMD GPU's `target`
  is its gfx architecture. On Windows each GPU carries its own `driver_version`, since one
  machine can hold more than one adapter (a GPU and the CPU's graphics).
- **`drivers`** (Linux): the kernel driver's version (`amdgpu`, `in-tree` when it is the kernel's
  own; `nvidia`), and the ROCm or CUDA toolkit installed on the host, if any. A managed venv
  brings its own ROCm or CUDA libraries, recorded in its `installed` list. Windows has none: the
  version is in each GPU's `driver_version`, and it is a display driver's, not a kernel module's.
- It is read from sysfs and `/proc` on Linux (the KFD topology gives the gfx target);
  `amd-smi` and `nvidia-smi` fill in what those do not say, when they are installed. On Windows
  it comes from WMI, and a GPU's memory is not recorded (Windows reports at most 4 GiB of it).
- `logical_cores` and `memory_gib` are the machine's totals, not what a container, a CPU affinity
  or a scheduler's allocation leaves the run.
- What could not be read is named in `unread`, with the reason; it never fails the run. The read
  happens before the first workload and is given 30 seconds in all (a hung `nvidia-smi` is
  recorded as unread). An accelerator detected with no GPU found (WSL2, a vGPU guest, a sandbox
  that hides the PCI bus) is named in `unread.gpus`, not recorded as a machine with no GPU.
- A container a runtime starts on this machine's Docker daemon shares the host's GPUs and
  driver, so this covers it too.
- The host name and serial numbers are not recorded.
- An older quark-eval refuses to load a result that has `provenance` (its result model forbids
  unknown keys), though `api_version` is still `quark-eval/v1`.

### How each layer of a run is pinned

What a result depends on is more than the evaluator: the model server, the model's weights, the
benchmark's data, the images a harness starts, the agent of an agent benchmark and the
`quark_ext` extensions each change it. A **layer** is one of those categories (it has nothing to
do with Docker image layers). quark-eval records, for every layer a run has, how it was pinned,
under `provenance.pins`, with the same keys for every backend:

```yaml
runs:
  - id: lm-eval
    provenance:
      pins:
        harness:   { kind: lock,     value: 9eb04b44290e }
        server:    { kind: digest,   value: "sha256:e0ea9a10..." }
        model:     { kind: unpinned, reason: "the model is named, but its revision is not recorded",
                     detail: { id: Qwen/Qwen3-8B } }
        benchmark: { kind: unpinned, reason: "datasets are downloaded from the Hugging Face hub by name
                     when the run starts; no revision is set" }
```

| `kind` | Meaning | Has |
|---|---|---|
| `lock` | Comes from a lock file: quark-eval's venv, or data a locked package ships. | `value`: the lock's digest |
| `ref` | A dataset commit or tag, a Hugging Face revision. | `value`: `name@commit` |
| `digest` | An image or a bundle by its content digest. | `value`: the digest |
| `recorded` | Not pinned, but what ran is recorded. | `reason`, `detail` with what was recorded, and a `value` when something identifies what ran (a digest over the images a job used) |
| `unpinned` | Neither; the reason says why. | `reason` |

The layers, and who fills them:

- **harness** (the evaluator and its venv): `lock` by the digest of the lock its venv was built
  from, `unpinned` for an interpreter of your own (`QUARK_EVAL_<BACKEND>_PYTHON`). The core fills it.
- **server**: `digest` for a server quark-eval launches from an image (`recorded` when the
  image has no registry digest, a local build), `lock` for one it runs from its venv, and
  `recorded` for a server it does not launch (`engine.type: api`): it cannot be pinned, and the
  record keeps its URL (without user info, query or fragment) and model id. No layer when the
  backend loads the model in its own process. The core fills it.
- **model** (the weights): the model the workload's service names, not pinned to a revision yet;
  unknown behind an external server. The core fills it from the service: a backend option that
  replaces the service's model (lm-eval's `args.model_args`) is not reflected here, and a workload
  with no service has no model layer (the backend's own output names what it loaded).
- **extensions**: `digest` of the `ext` bundle's files, when a run uses one. The core fills it.
- **benchmark**, **images** and **agent**: only the backend knows them, so it declares which it
  uses and how each is pinned (see [adding a backend](adding_a_backend.md#layers-and-pins)). A
  layer a backend does not use is absent, never `unpinned`.

`--dry-run` prints the same table under each workload before anything runs (a `ref` or `digest`
whose value only the run knows shows as "known when the run starts"). The table declares the
strongest kind each layer can guarantee; the run may report a weaker one (a `digest` that turned
out to be a local build is `recorded`, with the reason), never a stronger one, and never another
value than the declared one. A completed run whose backend declared a `lock`, `ref` or `digest`
and returned no value for it fails, with the layer named in its `error`: a pin that cannot be read
from the result must not look like one. An `ext` bundle edited between the plan and the run fails
the workload the same way (the declared digest no longer matches).

A layer made of several items pinned the same way (several datasets in one workload, one image
per task) is one pin: `value` is `sha256:` over the sorted `name=value` lines of the items, and
`detail.items` keeps each item's own value. Items pinned in different ways, or some not at all,
make the layer `recorded`, with the items in `detail`.

`pins` is the summary of how each layer was pinned. It does not replace `provenance.environment`
and `provenance.server`, the detailed record: `pins.harness.value` is `environment.lock_digest`.

### Server environment and devices

When quark-eval launches a server, the server gets `runtime.env` (in a container, on top of
the host's `HF_*` settings; see [Environment](services.md#environment)). There is no `gpus`
field and quark-eval sets no device variable itself, so pin the server's devices there:

```yaml
services:
  model:
    engine:
      type: vllm
      model: /models/Qwen3.8-Flash-Next
      args: ["--tensor-parallel-size", "2"]
    runtime:
      kind: docker
      image: rocm/vllm:rocm10.1.0_ubuntu24.04_py3.14-pytorch_2.13.0_vllm-0.29.0
      env:
        HIP_VISIBLE_DEVICES: "0,1"   # CUDA_VISIBLE_DEVICES on NVIDIA
```

- Values are strings: write `"0,1"`, not `[0, 1]`.
- List as many devices as the engine's tensor parallelism (`--tensor-parallel-size` for vLLM,
  `--tp-size` for SGLang); quark-eval does not check that they match.
- Use the HIP device numbering, which can differ from the one `rocm-smi` prints.
- `runtime.env` reaches only the server. A variable the evaluation backend needs (e.g.
  `HF_ALLOW_CODE_EVAL: "1"` for humaneval) goes in `workloads[].env` instead.

## Backend args

A workload's `args` hold the options of its backend's own command line, so what you read in
the backend's documentation is what you write:

```yaml
workloads:
  - backend: lm-eval
    tasks: [gsm8k]
    args: { num_fewshot: 5, gen_kwargs: { temperature: 0.0 } }   # lm_eval run --num_fewshot 5 --gen_kwargs ...
  - backend: bfcl
    tasks: [simple_python]
    args: { num-threads: 8, allow-overwrite: true }   # bfcl generate --num-threads 8 --allow-overwrite
  - backend: nemo
    tasks: [gsm8k]
    args: { bench: gsm8k, max-problems: 20 }          # nel eval run --bench gsm8k --max-problems 20
```

- **Exact native names.** A key is the backend's long flag without its leading `--`, spelled
  exactly as the backend spells it: lm-eval's `num_fewshot` (underscores), nemo's, bfcl's and
  evalscope's `max-problems` / `num-threads` / `eval-batch-size` (hyphens). quark-eval never
  renames an option, and short forms (`-O`, `-n`) are not accepted. nemo's default config mode takes NeMo's own config
  file sections under their YAML key names (`benchmarks: [{name: gsm8k, max_problems: 20}]`),
  merged into the file quark-eval writes; see the [nemo reference](backends.md#nemo). A few
  bfcl inputs are not flags: they keep the name of the file or environment variable bfcl
  reads (`test_case_ids_to_generate`,
  `REMOTE_OPENAI_TOKENIZER_PATH`).
- **A closed, typed schema per backend.** Each backend declares every option it accepts with
  its type, mirroring the pinned version of the backend. An unknown key, a misspelled one or a
  wrong type (`num_fewshot: "5"`, `num-threads: true`) is an error that names the key, lists
  the supported ones, and suggests the hyphenated spelling when you used underscores. Values
  are not coerced: write a number as a number and a flag as `true` / `false`.
- **Checked before anything runs.** Every workload is checked when the run starts, before any
  workload runs and before any virtualenv is built, so a mistake in the last workload never
  costs you the first one. `--dry-run` runs the same checks.
- **Options quark-eval owns are refused.** Options quark-eval sets itself (the tasks, the
  model endpoint, the output directory) or that would take the run out of its hands (nemo's
  `submit` / `background`, the backend's own `dry-run`) are rejected with the reason. Use the
  workload's `tasks`, its `service`, `output_dir` and quark-eval's `--dry-run` instead.
- **Unset means the backend's default.** quark-eval passes only the options you set, so an
  option you leave out keeps the backend's own default.

How values reach the command line:

| Value | Rendered as |
|---|---|
| `true` | the bare switch: `--log_samples` |
| `false`, unset | nothing (lm-eval's `fewshot_as_multiturn` is the exception: `false` is passed, since it turns an automatic default off) |
| a number or string | `--flag value` |
| a list | `--flag a b`, or `--flag a --flag b` for an option the backend takes once per value (nemo `override`); an empty list, nothing |
| a mapping | one JSON value: `--gen_kwargs '{"temperature": 0.0}'` |

Side effects worth knowing:

- **lm-eval** fills in `--model` and `--model_args` from the workload's service (`base_url`,
  the full route under a base URL, and `model` for an `api` engine; `pretrained`, `dtype` and `load_options` for a `pytorch`
  one). What you write in `args.model` / `args.model_args` wins. An in-process model runs
  with `--device cpu` unless you set `device`.
- **nemo** in config mode writes NeMo's config file (`nemo_eval.yaml` in the workdir) and runs
  every task in one `nel eval run`; in quick mode (`bench`) it runs `nel eval run --bench`.
- **bfcl** writes `test_case_ids_to_generate` to bfcl's `test_case_ids_to_generate.json` and
  then also passes `--run-ids` to `bfcl generate` and `--partial-eval` to `bfcl evaluate`
  (set `partial-eval: false` to grade the whole category). `REMOTE_OPENAI_TOKENIZER_PATH` is
  set in bfcl's environment, not on its command line.

### Args match the backend version that runs

**By default, there is nothing to do.** Every backend's `args` are checked against the exact
release of the backend that quark-eval pins, and the backend's virtualenv is built from that
same pin. quark-eval's CI runs that check on every change to quark-eval and on every
backend upgrade. So the keys quark-eval accepts are exactly the options that release has:

- every key in a backend's `args` is a real option of the release that runs;
- every option that release has is either a key in `args` or listed in its **Refused** table
  in the [reference](backends.md), with the reason.

`quark-eval <backend> info` shows the three versions involved. In the default setup, all
three are the same release:

```text
  pinned       lm-eval 0.4.14.dev0 from git https://github.com/EleutherAI/lm-evaluation-harness.git @ d6de81643928 (uv.lock)
  installed    0.4.14.dev0
  args checked against lm-eval 0.4.14.dev0 @ d6de81643928
```

Only the option *names* are checked (with their short forms and abbreviations, which the
[`extra_args`](#extra_args-the-unvalidated-escape-hatch) check uses), not what an option
does. What an option does is up to the backend: read its documentation for the pinned release.

**Your own interpreter.** When a backend runs in an interpreter you prepared
(`QUARK_EVAL_<BACKEND>_PYTHON`, see [Backend environments](install.md#backend-environments)),
it can hold any release of the backend. quark-eval reads which release is installed there
(one quick call to that interpreter, on `--dry-run` too) and compares it with the one the
`args` were checked against. A git-installed backend is compared by its commit too, so the
same version string from another commit counts as different.

- **The same release:** you get only the usual warning that the run is outside the pinned
  virtualenv.
- **Another release:** quark-eval also warns, then runs anyway:

  ```text
  quark-eval: warning: backend 'lm-eval' runs in QUARK_EVAL_LM_EVAL_PYTHON=/opt/py/bin/python, not its pinned quark-eval venv; this run may not be reproducible.
  quark-eval: warning: backend 'lm-eval': its args were checked against lm-eval 0.4.14.dev0 @ d6de81643928, but /opt/py/bin/python has lm-eval 0.4.15; an option they take or refuse may be missing or named differently there.
  ```

  quark-eval's checks still run, but against the checked release's options, not the
  installed one's. A key that release renamed or removed passes quark-eval's check, and then
  the backend rejects it with its own error after the run starts. An option it added is not in
  `args`; pass it in `extra_args`.
- **The backend is missing:** the warning says the interpreter `has no lm-eval that
  quark-eval can read`. The backend is not installed there, or not under that name, so the
  run will most likely fail.

To make the warning go away, unset the variable so the backend runs in its pinned
virtualenv, or install the release `info` shows under `pinned` into your interpreter.

The evalscope backend's `args` are not checked against its pinned release yet: its `info`
has no `args checked` line, and it gets no version warning. A plugin backend gets the check
and the warning only when its `args` record the release they were checked against (see
[Adding a backend](adding_a_backend.md#checking-args-against-the-evaluator-upstream)).

## extra_args: the unvalidated escape hatch

`args` cover what each backend's pinned version offers. When you need an option they do not
have yet — typically a flag a newer release of the backend added — put the raw command-line
tokens in the workload's `extra_args`:

```yaml
workloads:
  - backend: lm-eval
    tasks: [gsm8k]
    args: { num_fewshot: 5 }
    extra_args: ["--brand_new_flag", "7"]   # appended verbatim to `lm_eval run`
```

- **Appended verbatim, in order, to the backend's main command**, after everything quark-eval
  and `args` put there:

  | Backend | Command that gets them |
  |---|---|
  | lm-eval | `lm_eval run` |
  | nemo | `nel eval run` (one run for every task) |
  | bfcl | `bfcl generate` only (`bfcl evaluate` takes different options) |
  | evalscope | `evalscope eval` (one run for every task) |
  | echo | none: `extra_args` is rejected |

- **Not validated.** quark-eval does not check the tokens; the backend accepts or rejects
  them, and its error is relayed as is. Every run that uses `extra_args`, real or `--dry-run`,
  prints a warning listing the exact tokens:

  ```text
  quark-eval: warning: lm-eval: 2 extra_args passed to the backend UNVALIDATED:
      --brand_new_flag 7
    quark-eval does not check them; lm-eval accepts or rejects them.
  ```

  The result records them too: each run that used them carries the exact tokens in its
  `provenance.extra_args`, since they were part of the command that ran, and they count in
  the run's `backend.argv_sha256` (the hash of every phase's argv as it ran, and of the files
  quark-eval generated for them).

- **Not a second way to set what `args` cover.** A token that sets an option `args` accept is
  rejected with a pointer to `args.<option>`, and one that sets an option quark-eval sets
  itself is rejected with the reason, before anything runs. Since the backend reads the tokens
  after quark-eval's own and the last value wins, the check reads them the way the backend's
  parser does, so every spelling counts:

  | Spelling | Example (lm-eval) | Accepted by |
  |---|---|---|
  | long, with or without `=` | `--num_fewshot 0`, `--num_fewshot=0` | every backend |
  | short, separate or attached, or first in a group of short flags | `-f 0`, `-f0`, `-f=0`, `-sf0` | lm-eval, nemo, bfcl `generate` (evalscope has no short options) |
  | abbreviated long | `--num_few 0`, `--output /tmp/x` | lm-eval and evalscope; nemo and bfcl reject abbreviations themselves |
- Prefer `args` whenever they cover the option: they are typed, checked before the run, and
  documented in the [reference](backends.md). An option you keep needing in `extra_args`
  belongs in the backend's schema.

## Overriding the config on the command line: `-O`

`-O <path>=<value>` (`--override`) changes any field of the config for one run, without
editing the file. It works on `quark-eval run` and `quark-eval <backend> run`, and can be
repeated; a later one wins, and quark-eval warns (`OverrideReplacedWarning`) which value it
replaced: an earlier `-O`, or a flag that set the same field (`--output-dir`, `--model-url`,
`--tasks` on `<backend> run`). Setting a field inside one an earlier value set
(`-O workloads.0.args.limit=5` after `-O 'workloads.0.args={num_fewshot: 0}'`, say) refines it
and is not a replacement.

Nothing on the command line is silently ignored: `--tasks` without a backend, `--model-*` when no
workload uses the service `main` they set (or it is not an `api` service), and a
`--backend-plugin` the command does not run are usage errors (exit 2), each naming where the
value belongs instead. A workload with no tasks is refused, since it would run nothing; nemo's
quick mode, whose `args.bench` is the benchmark, is the exception.

```bash
# a backend arg, a nested one, and one the YAML does not set
quark-eval run -C gsm8k.yaml -O workloads.0.args.num_fewshot=0
quark-eval run -C gsm8k.yaml -O workloads.0.args.gen_kwargs.temperature=0.7
quark-eval run -C gsm8k.yaml -O workloads.0.args.limit=10

# any other field: a service's engine, runtime or execution, output_dir, a workload's tasks or env
quark-eval run -C served.yaml \
  -O services.main.engine.model=/models/Qwen3-14B \
  -O 'services.main.runtime.env.HIP_VISIBLE_DEVICES="2,3"' \
  -O output_dir=./runs/qwen3-14b

# one workload among several, by position, backend or id
quark-eval run -C exp.yaml -O 'workloads[backend=nemo].args.max-problems=20'
quark-eval run -C exp.yaml -O 'workloads[id=qwen-8b].tasks=[gsm8k, mmlu]'
```

- **Paths** follow the config: `output_dir`, `services.main.engine.url`,
  `workloads.0.args.num_fewshot`. A missing mapping on the way is created.
- **A list item** is picked by position, `workloads.0` or `workloads[0]`, or by a field,
  `workloads[backend=lm-eval]` or `workloads[id=qwen-8b]`. A field must match exactly one
  item; otherwise the error lists the matches. `[id=…]` takes an `id` the config gives, or a
  backend's own name for its only workload (`workloads[id=nemo]`). It refuses a numbered
  default such as `lm-eval-2` ([Workload ids](#workload-ids-and-the-output-layout)): that one
  follows config order like an index, so adding or reordering lm-eval workloads would quietly
  retarget the override. Give the workload an `id`, or pick it by position.
- **The value is inline YAML**: `0.7`, `true`, `[a, b]`, `{k: v}`. A list or mapping
  replaces the old one whole; to change one entry, put it in the path. Quote a value that
  must stay a string but reads as a number or boolean: `-O 'workloads.0.env.X="0"'`. YAML
  reads `yes`, `no`, `on` and `off` as booleans too, and an empty value as nothing (`null`).
  When a string field gets one of these unquoted, the error shows the `-O` to type instead.
- **Splitting**: the first `=` outside brackets ends the path, so `[backend=nemo]` stays in it
  and the value can hold `=`. Quote the whole argument for the shell when it has brackets,
  spaces or shell characters.
- **Precedence**: defaults < the config file < the uniform flags (`--model-url`,
  `--output-dir`, …) < `-O`.
- **Checked like the file.** The overrides change the loaded config, which is then validated
  as a whole: an unknown field or a wrong type fails with the same message as in the YAML.
  Switching `engine.type` or `runtime.kind` selects the new spec, so fields it does not have
  fail too. A key under `args` is checked by the backend's own schema, which runs before any
  workload (and on `--dry-run`), so `-O workloads.0.args.limt=10` fails there.
- **Not the interpreter.** `-O` sets fields of the config. The Python a backend runs in is
  chosen by the environment variable `QUARK_EVAL_<BACKEND>_PYTHON`
  ([Backend environments](install.md#backend-environments)), which is not a config field, so
  `-O` cannot set it.

The run lists what the command line changed, with the plan (also on `--dry-run`):

```text
quark-eval: the command line changed the config:
  workloads[1].args.max-problems: 200 → 20
  output_dir: ./runs/baseline → ./runs/gpu7
```

A run writes the effective config to `<output_dir>/_eval_request.snapshot.yaml`, next to the
results, and never changes the input file: the config as validated, with every override
applied, and the changes under `_provenance` (`path`, `from`, `to`, `source: cli`).
`quark-eval run --config <output_dir>/_eval_request.snapshot.yaml` runs the same commands
again; give the re-run its own `-O output_dir=<dir>` to keep the first run's files. A
snapshot's `_provenance` is carried forward: the re-run's snapshot lists it, then the re-run's
own changes. A run warns when its `output_dir` already holds files, since it replaces the
ones it writes too.

What the snapshot leaves out:

- **Secrets.** A service's `api_key` and the `env` entries named like secrets (with `KEY`,
  `TOKEN`, `SECRET` or `PASSWORD` in the name) are not written, and show as `<not recorded>`
  in the list of changes. The snapshot's header names each one; add them back, or have them
  in your environment, to re-run. A secret inside a verbatim list, such as `--api-key` in a
  served engine's `args` or in `extra_args`, is not found and is written as given.
- **The interpreter.** When a backend ran in an interpreter of your own instead of its
  managed venv, the snapshot records it under `_interpreters`; set the same
  `QUARK_EVAL_<BACKEND>_PYTHON` again to re-run the same way. The snapshot does not set it for
  you, but a re-run whose interpreter differs from the recorded one says so, with the variable
  to set.

The result names the snapshot, with a hash of the config it holds:

```yaml
# quark_eval_result.yaml
config:
  output_dir: ./runs/gpu7
  eval_request_ref: runs/gpu7/_eval_request.snapshot.yaml
  config_hash: sha256:3b1f…
```

`config_hash` covers the effective config without `_provenance`, `_interpreters` and
`output_dir`, so two runs of the same evaluation have the same hash, whether the file or `-O`
set its fields, and wherever they wrote. The secrets the snapshot leaves out are not in it.

## Exit codes

`quark-eval --help` lists them, and so does every `run --help`:

| Code | Meaning |
| --- | --- |
| `0` | Done: every workload completed, or the dry run planned them. |
| `1` | quark-eval refused the request, so nothing ran: a config, override, backend or plugin error, printed as `Error: …`. Also an interrupted command (Ctrl-C, a declined prompt). |
| `2` | The command line is wrong: an unknown command or option, or a missing argument. |
| `3` | The run finished, but one or more workloads failed. The result file is written and has `status: failed` and the error for each; quark-eval names them on stderr. |

Exit code `1` covers the first two tiers of the error model below (nothing runs); `3` is the
third, a backend failing at run time.

## Two-tier error model

1. Before any workload runs, the broker checks every workload: its `args` against the
   backend's schema and its `extra_args` against the options `args` cover (plus any other
   check the backend declares on the workload and its service, such as bfcl's task names or
   lm-eval's ONNX refusals on ROCm), and the one universal requirement, `Capabilities.needs_url`.
2. Run-level checks a backend can only make from the resolved config are raised in
   `build_invocation`. Every workload's invocation is built, against placeholder URLs for the
   servers quark-eval launches, before the first one runs, so these too stop the run before any
   work. The order of a run is then: build the invocations, prepare the backend environments
   (a failure fails that workload alone), prepare the servers (the engine venv, an image pull; a
   failure raises `ServerStartError` before any server starts), start the servers (a failure
   raises `ServerStartError`), run the workloads, stop the servers.
3. Anything neither catches — a genuine backend failure — is relayed **verbatim** from the
   subprocess (stderr tail, stdout fallback), with the full logs persisted.

## Execution staging

The `Invocation` contract (a `phases` list + a reserved `services` hook) is fixed in v1;
execution mechanisms phase in: **v1** single-phase served endpoints, **v2** multi-phase
(BFCL generate then evaluate, SWE-bench), **v3** broker-launched services/sandboxes. The `bfcl`
backend runs two phases: `bfcl generate` writes model responses, then `bfcl evaluate`
grades them, under one `quark-eval run`. The model server is one the user already started.
