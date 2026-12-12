# Installation

```{warning}
`quark.experimental.eval` is an **experimental** feature of AMD Quark: its Python API, command line (`quark-cli eval`), configuration and result formats may change or be removed at any time, without notice. It is provided "as is", without warranty of any kind, and you use it at your own risk.
```

quark-eval ships inside AMD Quark as the `quark.experimental.eval` package, so there is nothing separate to install: install
AMD Quark with the extra that carries its dependencies.

```bash
pip install "amd-quark[eval]"
```

Then the Python API is `from quark.experimental.eval import EvalRequest, Evaluator`, and the command line is `quark-cli eval`
(`quark-cli eval --help`).

## Requirements

- Python 3.11 to 3.14, the versions AMD Quark supports
- Linux or Windows (x86-64); see [Platforms](#platforms)

## Backend environments

Installing quark-eval installs **no evaluator**. Its own dependencies are `click`,
`pyyaml`, `pydantic` and `uv`; lm-eval, BFCL, EvalScope, Harbor, Pier,
SWE-bench and the vLLM server quark-eval can launch are not among them. quark-eval ships a lock
file for each instead, and installs a backend **on demand, and only with your consent**.

A run that needs a backend in its managed virtualenv (`runtime: {kind: subprocess}`), or launches
the vLLM server from its own (`runtime: {kind: subprocess}` on the service), whose virtualenv is
not built yet, lists everything it would install before anything runs. Only the backends of the
workloads it runs count: a workload it reuses from an earlier run installs nothing. Then:

- **on a terminal**, the command asks, `Install them? [y/N]`; anything but yes stops the run
  (exit code 1), with nothing installed;
- **without a terminal** (CI, a script, piped input), the run is refused, exit code 1, naming
  what it would install and how to accept;
- **from Python**, `Evaluator.run` raises `InstallNotAcceptedError`, before anything runs.

Accept ahead, for scripts and CI, with any of:

- `--accept-backend-install` on `quark-cli eval run` or `quark-cli eval <backend> run` (with `--dry-run`
  it is a usage error: a dry run installs nothing);
- `QUARK_EVAL_ACCEPT_BACKEND_INSTALL=1` in the environment (`0` or unset: not accepted; any other
  value is an error), for wrappers and CI jobs whose command lines you do not control;
- `Evaluator(accept_backend_install=True)` in Python (`False` refuses whatever the variable says;
  the default, `None`, reads the variable).

`quark-cli eval envs build` (Python: `Evaluator.prepare`) installs the backends it names, every
installed backend when it names none (vLLM only when named): running it is the consent. For
contributors, the args check against the real evaluators (`python -m quark.experimental.eval.upstream`, see
CONTRIBUTING) builds the backends it checks too.

Nothing is installed by a dry run (it lists what a run would install), `quark-cli eval ls`,
`quark-cli eval <backend> info`, or a workload that runs in a container (`runtime: {kind: docker}`,
with the image's own packages) or in an interpreter you prepared (`QUARK_EVAL_<BACKEND>_PYTHON`,
below). The built-in `echo` demo needs nothing beyond Python, so it never asks. You never install
the backends, or uv, yourself.

Each backend runs in its own virtualenv under
`~/.cache/quark-eval/envs/` (`%USERPROFILE%\.cache\quark-eval\envs\` on Windows), or
`$QUARK_EVAL_CACHE/envs/`. quark-eval builds it from the backend's lock file with the uv it
depends on, so every package version is pinned and backends never share packages; when the
machine has no Python the lock asks for (3.12 for most backends), uv downloads one, unless uv is
configured not to (`UV_PYTHON_DOWNLOADS=never`). The install says so as it starts, with a
`BackendInstallWarning`:

```text
warning: installing 'evalscope' and its dependencies, as its lock pins them (and the Python it needs, if
this machine has none), into ~/.cache/quark-eval/envs/evalscope-<digest>, as accepted. Later runs reuse it while its
lock is unchanged; `quark-cli eval envs clean` removes what no run uses.
```

Later runs reuse the virtualenv and install nothing, so they do not ask, until a quark-eval
upgrade changes the backend's lock (or, for lm-eval and vLLM, the machine's accelerator changes):
that builds a new one, after asking again. A run's `ext` bundle that registers lm-eval extensions
through entry points is installed, too, into the interpreter lm-eval runs in, with the dependencies
it declares, without asking: you name the bundle yourself in `ext:`, and it is your own code, so
naming it is the consent.

lm-eval runs models itself, so its virtualenv gets the PyTorch build for the machine's GPU:
on Linux, ROCm when the AMD GPU driver is loaded (`/dev/kfd`), CUDA when the NVIDIA one is,
CPU otherwise; on Windows, ROCm when AMD's driver brings its HIP 7 runtime
(`System32\amdhip64_7.dll`), CPU otherwise. Set `QUARK_EVAL_ACCELERATOR` to `rocm`, `cuda`,
`cuda12` or `cpu` to choose it yourself.

Its ROCm build also gets hip-ep (its `hip-ep` extra), which runs ONNX models on the AMD GPU, when the
index that has it, AMD's own, answers from the machine. Where it does not, the build is
the same without it (its virtualenv is `lm-eval-<digest>-rocm`, not `lm-eval-<digest>-rocm+hip-ep`),
and the plan says so with a `ReducedBuildWarning` (so does `quark-cli eval envs build`): every model still runs on
ROCm, except ONNX models on the AMD GPU (`provider: amdgpu`, or no provider), which are refused before any work. A
virtualenv built with it is kept and used, even when the index cannot be reached later.

quark-eval asks the index once per process (a command line run asks it once), giving it 5 seconds. A name that
does not resolve, no route, no answer in time, or a server error (HTTP 5xx, from the index or a proxy in front
of it) means it does not answer. Any other HTTP answer means it does, and so does a certificate the machine
does not trust: the index is there, so the build goes ahead with hip-ep, and fails if uv cannot trust
it either, saying how to fix that (`SSL_CERT_FILE`). A backend that runs in an image
(`runtime: {kind: docker, environment: image}`), or in an interpreter you set (`QUARK_EVAL_LM_EVAL_PYTHON`),
builds no virtualenv: the index is not asked.

- ROCm on Windows is AMD's build of PyTorch (2.14.0, ROCm 10.2, from AMD's index; PyTorch
  publishes none), with every AMD GPU's kernels and the ROCm runtime as packages: the machine
  needs only AMD's driver, recent enough for ROCm 10.2 (AMD recommends the latest Adrenalin; the
  driver 32.0.31021.6002 of Quark's Windows runners runs it). It is a large download (several GB).
- CUDA (`cuda`) is the CUDA 13 build, which needs a Turing or newer NVIDIA GPU and a driver
  recent enough for CUDA 13. Otherwise choose `cuda12`: PyTorch's CUDA 12.6 build, which runs on
  Volta (such as the V100) too, and ONNX Runtime's CUDA 12 build (1.27.1). ONNX Runtime's CUDA
  builds have no Volta kernels, and ONNX Runtime GenAI has no `cuda12` build: there, run ONNX
  models with `provider: cpu`. `cuda12` is never detected, and on Windows neither is `cuda`:
  choose either with `QUARK_EVAL_ACCELERATOR`.

Every backend runs in its own pinned virtualenv by default, and that is what makes a run
reproducible. To use an interpreter you prepared yourself instead, see
[Using an interpreter you prepared](#using-an-interpreter-you-prepared).

A quark-eval upgrade that changes a backend's lock builds a new virtualenv and leaves the
old one in the cache. To see them and reclaim the space:

```bash
quark-cli eval envs list            # every cached virtualenv: current, stale, incomplete, ...
quark-cli eval envs clean           # remove stale and incomplete ones, after asking
quark-cli eval envs clean lm-eval   # only lm-eval's
quark-cli eval envs clean --all     # also the current ones; the next run rebuilds them
quark-cli eval envs clean --force   # do not ask (scripts)
```

`clean` asks only on a terminal; with piped input or in CI it refuses unless given `--force`.
A virtualenv another run is building is never removed. Packages stay in uv's own cache;
`uv cache prune` frees those no other environment uses.

### Using an interpreter you prepared

For offline machines or pre-built images, point quark-eval at a Python environment you built
yourself with an environment variable, `QUARK_EVAL_<NAME>_PYTHON`, set to that environment's
interpreter (`bin/python`, or `Scripts\python.exe` on Windows). A relative path is taken from the
directory quark-eval was started in. `<NAME>` is the name uppercased with `-` written as `_`:

| Variable | Interpreter it sets | Example |
| --- | --- | --- |
| `QUARK_EVAL_<BACKEND>_PYTHON` | the evaluator's: every backend runs as its own process | `QUARK_EVAL_LM_EVAL_PYTHON`, `QUARK_EVAL_BFCL_PYTHON` |
| `QUARK_EVAL_<ENGINE>_PYTHON` | the model server quark-eval starts as a process, for an engine that is a server of its own (`vllm`) | `QUARK_EVAL_VLLM_PYTHON` |

An engine has an interpreter of its own only when quark-eval starts a server process for it
(`vllm` with `runtime.kind: subprocess`). A server that runs from a docker image has none: the
image provides the engine, so `QUARK_EVAL_SGLANG_PYTHON` (SGLang runs from an image only) is an
error. So is `QUARK_EVAL_VLLM_PYTHON` when every vLLM service of the run has `runtime.kind: docker`,
rather than being ignored:

```text
Error: server 'main': QUARK_EVAL_VLLM_PYTHON is set, but the server runs from its image
(vllm/vllm-openai:latest), not from an interpreter of this machine: QUARK_EVAL_VLLM_PYTHON applies
to runtime.kind: subprocess only. Unset it.
```

When another vLLM service of the same run is `runtime.kind: subprocess` (a patched vLLM against the
stock image, say), the variable applies to that one: the run goes ahead, and the plan warns that the
server in a container does not use it.

`api` is a server you run yourself, and `pytorch`, `onnxruntime` and `onnxruntime-genai` load the
model inside the backend's own process, so the backend's variable covers them. Setting `QUARK_EVAL_<ENGINE>_PYTHON` for any
of these is an error, even if the config does not use that engine:

```text
Error: QUARK_EVAL_PYTORCH_PYTHON is set, but the 'pytorch' engine has no interpreter of its own: it
loads the model inside the evaluation backend's own process, so it runs in the backend's interpreter;
set the backend's variable instead (QUARK_EVAL_<BACKEND>_PYTHON, e.g. QUARK_EVAL_LM_EVAL_PYTHON
for lm-eval). Unset it.
```

When the variable is set quark-eval uses that interpreter as it is and builds or installs
nothing, and checks it, so a wrong path fails with a message naming the variable, not an import
error in the evaluator's log. Every run is planned first, and so is a dry run (or `Evaluator.plan`
from Python). Planning checks what the file system shows: the interpreter exists, is an
executable file (on Windows, one whose extension `PATHEXT` lists, such as `.exe`) and, in a
virtualenv, its `pyvenv.cfg` records Python 3. A wrong one stops the plan, so nothing runs:

```text
Error: QUARK_EVAL_BFCL_PYTHON=/venvs/x/bin/python does not exist.
```

What only running the interpreter shows, that it runs as Python 3 and (for a backend) has the
evaluator's package installed (every one of them, for a backend that runs several tools, such as
mini-swe-agent and `swebench`), is checked when its backend's first workload starts, in the
environment the workload gets (without another Python's `PYTHONPATH` or `PYTHONHOME`). A failure
fails that backend's workloads, and the others still run:

```text
QUARK_EVAL_BFCL_PYTHON=/venvs/x/bin/python does not have bfcl-eval installed; install the backend's
locked packages into that environment.
```

Install the backend's locked packages into the environment yourself (each backend's guide shows
the `uv sync --frozen` command). When the variable is not set, quark-eval builds the pinned
virtualenv on the first real run, and the run fails if it cannot be built.

Such a run is outside the pinned environment, so quark-eval warns that it may not be
reproducible (on a dry run too, which builds nothing), records the interpreter
in the result (`provenance.unmanaged_interpreter`) and in the effective-config snapshot
(`_interpreters`, so a re-run of it in another interpreter warns), and `quark-cli eval <backend> info`
shows `set by QUARK_EVAL_<BACKEND>_PYTHON`. It also warns when that interpreter has another
release of the backend (or another git commit) than the one its `args` were checked against; see
[Args match the backend version that runs](overview.md#args-match-the-backend-version-that-runs)
for what that means and what to do about it. The variable is read from quark-eval's own environment,
for the CLI and the Python API alike. It is not a config field, so `-O` cannot set it:
`-O` overrides fields of the request for one run, while this chooses which Python runs a
backend.

## Platforms

quark-eval itself runs on Linux and Windows, with every Python it supports, and CI tests both.
Whether a backend runs on Windows depends on its evaluator; [Backends](backends.md#platforms)
lists which do. On Windows:

- quark-eval prints UTF-8 when its output goes to a pipe or a file, and runs every backend in
  Python's UTF-8 mode, so files and output are read and written the same on both systems.
- On a machine with more than 61 logical CPUs, lm-eval computes its standard errors serially
  (`DISABLE_MULTIPROC`): its process pool, one process per CPU, would deadlock there.
- Windows limits a path to 260 characters unless [long paths are enabled](https://learn.microsoft.com/windows/win32/fileio/maximum-file-path-limitation#enable-long-paths-in-windows-10-version-1607-and-later),
  and lm-eval's virtualenv nests files 178 deep (its task files): in the default cache that is
  about 240 characters plus your user name, at the limit. Enable long paths (once, as an
  administrator) to run lm-eval, or keep `QUARK_EVAL_CACHE` short. quark-eval turns on Git's own
  `core.longpaths` while it builds a virtualenv, so fetching a backend pinned to a commit works
  either way.

## Model servers

A service with `engine.type: vllm` and `runtime.kind: subprocess` describes a vLLM server that
quark-eval starts itself: `quark-cli eval run` starts it before the first workload that uses it,
hands its URL to the backends and stops it afterwards, however the run ends. Nothing is left
for you to start (see [Model services](services.md) for the config and the docker runtime, which
runs a vendor's image instead).

The server runs in its own virtualenv under `~/.cache/quark-eval/envs/` (or
`$QUARK_EVAL_CACHE/envs/`), built the first time a real run needs it from the lock quark-eval
ships (`eval/src/quark_eval/engines/vllm/uv.lock`), so the vLLM and PyTorch versions are pinned. The
first run builds it before the server starts (about 20 GB; its output is in the server's log), and
that build does not count against `engine.startup_timeout`, which starts when the server is
launched. `quark-cli eval envs build vllm` builds it ahead of a run, for container images and CI
caches (a plain `envs build` builds the backends' only). A dry run builds nothing.
`quark-cli eval envs list` shows the virtualenv alongside the backends', and
`quark-cli eval envs clean vllm --all` removes it (without `--all` only a stale or incomplete one goes).

### What the machine needs

vLLM needs a GPU and Linux x86_64: the virtualenv gets vLLM's ROCm build when the AMD GPU driver is
loaded and its CUDA build when the NVIDIA one is (`QUARK_EVAL_ACCELERATOR` overrides the
detection), and its lock has no Windows build, so `runtime.kind: subprocess` is refused on
Windows before any work. The glibc a machine needs is read from the lock's wheels: with the lock
today, 2.35 for the ROCm build (Ubuntu 22.04 has it) and 2.31 for the CUDA build. A dry run on a
machine with no GPU or an older glibc still succeeds, with a warning saying what a real run would
fail on; the run fails before the venv is built. Which ROCm and CUDA versions and which drivers are
supported is not decided yet (QUARK-1648).

The virtualenv brings its own GPU libraries, so the server does not depend on a ROCm or CUDA
toolkit installed on the machine:

- **ROCm**: the server finds the virtualenv's ROCm runtime first in `LD_LIBRARY_PATH`, so a
  system ROCm (in `/opt/rocm`, or in the loader's cache) is not loaded in its place. quark-eval
  does the same for any venv it builds from AMD's `rocm-sdk` wheels, a backend's too, logs it, and
  the result records it (`environment.set`); `runtime.env` still overrides it.
- **CUDA**: the lock includes FlashInfer's prebuilt kernels (`flashinfer-cubin` and
  `flashinfer-jit-cache`, built for CUDA 13.0, the CUDA of the locked torch), so FlashInfer
  compiles nothing while the server starts and needs no `nvcc`; every machine samples the same way.

Neither applies to an interpreter of your own (`QUARK_EVAL_VLLM_PYTHON`), whose environment is
yours to set up.

### The config

The server listens on `127.0.0.1` only, whatever the port. Its port is `runtime.port`: `auto` (the
default) picks a free one, and a number fixes it. `runtime.gpus` lists the GPUs it gets (see
[Choosing GPUs](services.md#choosing-gpus)), and `runtime.env` is its environment; it comes after
what quark-eval provides, so it overrides, for example, the ROCm library path, but it may not set a
variable the engine sets from its own settings (`VLLM_API_KEY` when `engine.api_key` is set):
quark-eval refuses that before any work, a dry run included. `engine.health_path` (default
`/health`) is polled until it answers 200, and then the server's `GET /v1/models` must list the name
the workloads send (`engine.served_model_name`, else `engine.model`): one that does not fails the
start, naming the models it lists, instead of every request failing later. A server that refuses the
request (HTTP 401 or 403: check `engine.api_key`) fails it at once too; one that cannot answer yet is
waited for, and `startup_timeout` says why it could not if it runs out. Its output goes to `<output_dir>/logs/server-<name>.log`.
`engine.args` may not carry the flags quark-eval generates (`--model`, `--served-model-name`,
`--host`, `--port`, `--api-key`, in any spelling vLLM accepts), nor `--uds` and `--config`; the
server's key is `engine.api_key`, which reaches it in `VLLM_API_KEY`, not on its command line.

### Using your own vLLM

If you must use a vLLM you installed yourself (offline machines, pre-built images, a patched
build), set `QUARK_EVAL_VLLM_PYTHON` to the `bin/python` of its virtualenv. quark-eval then runs
that server as-is and warns that the run is outside the pinned environment and may not be
reproducible; the snapshot (`_interpreters`) and the result (`unmanaged_interpreter` in the
server's record) name it, and a re-run of that snapshot warns when its interpreter differs. The
override must exist, be an executable Python 3, and have the `vllm` command next to it;
quark-eval checks that without starting anything, so a dry run fails on it too. That vLLM imports
and that its torch is the machine's build are checked when the server starts, with the
interpreter's own error if not. Its Python version is not judged.

### Stopping, and what can go wrong

At the end of a run, or on a Ctrl-C, a SIGTERM to quark-eval (a cancelled CI job, `kill`) or a
SIGHUP (a closed terminal, a dropped SSH session; not on Windows, which has none), quark-eval
sends SIGTERM to the server's whole process group, then SIGKILL, so its workers go too. A run
that stops this way is lost all the same, so start a long one detached
([Running detached](#running-detached)).

If quark-eval is killed with SIGKILL or crashes, none of that runs, and the server and its workers
keep the GPUs. So that a later run can deal with it, every server is recorded while it runs in
`servers/` in quark-eval's cache directory (`$QUARK_EVAL_CACHE`, else `~/.cache/quark-eval`, next to
`envs/`), whatever its `output_dir`; a clean stop removes the record. When a later run prepares a
server, it first reads the records, before it checks or builds anything for that server. For each
whose quark-eval is gone it stops the server's process group (SIGTERM, then SIGKILL, workers
included) and warns, naming the service, pid, process group and log. It stops a server only when it is verifiably the recorded one: the process has the start
time that was recorded (a pid the system has reused does not), leads the recorded process group, and
its command line names `vllm`. Once the leader has ended, nothing more is sent to the group if the
system has given its pid to another process. A quark-eval that ended without its parent reaping it
counts as gone. The records of a quark-eval that still runs, and of other machines (a cache on a
home directory several machines share), are left alone, and so are those of a quark-eval in another
PID namespace on this machine (a container that shares the node's host name, which numbers its own
processes): its pid says nothing here, so it is never taken for gone. A file in `servers/` that is
not a record (including one whose fields have the wrong type, or a pid or process group no signal
may go to) is reported and kept, and a leftover that cannot be checked or stopped is warned about
without keeping the start from going on. The docker runtime does the same for the containers it
started.

Known limits, each marked in the code with its ticket:

- **A server a killed quark-eval left runs until a later run prepares a server** (QUARK-1645): until
  then it keeps the GPUs, and nothing is watching. What cannot be verified is not stopped:
  the run warns and says why (its leader is gone but a worker may still run, the machine has no
  `/proc`, the command line cannot be read, with how to read it as the process's owner or as root,
  or does not name `vllm`, the process no longer leads the group) and **keeps the record**, so every later run that prepares a server says so again until it is
  dealt with: stop the server by hand, and the next run finds nothing left and removes the record
  itself (or remove the file in `servers/`). Only a record that certainly names nothing of ours is
  dropped, with a warning: the pid now belongs to another process, or the leader and its whole group
  are gone. `logs/server-<name>.pid`, in the output directory of the run, is
  written while the server runs and removed once it is down, so one that is still there names it.
  To get the GPUs back, read `pgid` from it (or find the server with
  `ps -eo pid,pgid,cmd | grep "vllm serve"`), then `kill -TERM -- -<pgid>`, and `kill -KILL -- -<pgid>`
  if it is still alive, and check the GPUs are free (`amd-smi process` or `rocm-smi --showpids` on
  ROCm, `nvidia-smi` on CUDA). The server has no parent-death signal (`PR_SET_PDEATHSIG`): Linux
  sends it when the thread that started the server ends, not the process, so a Python caller that
  starts it from a worker thread would lose its server with the thread, and it reaches the server's
  own process only, not its workers.
- **A process-group id can be reused.** Recovering a server checks the recorded start time and
  command first, so it does not hit another process. The last group kill of a normal stop, after
  the server exited, could still, rarely, hit another process that got the id meanwhile
  (QUARK-1645).
- **The free port can be taken.** With `port: auto`, another process can take the port between
  picking and binding; the start then launches the server again on another port.
- **One build per accelerator** in the lock: one ROCm and one CUDA build (QUARK-1648).

### Running detached

A run lives only as long as the quark-eval process that started it, and that process is only
as reliable as the machine and the session it runs in. A broker started from a workstation
stops when the workstation sleeps, reboots or loses its connection; started in an SSH session,
it stops when the terminal closes or the connection drops (SIGHUP: the servers are stopped and
quark-eval exits with code 129). Either way the run is lost, and a launched model server takes
30 to 60 minutes to load again. Start a long run so that your session does not matter:

- **`tmux`** keeps the shell, and the run in it, on the machine when you disconnect:
  `tmux new -s eval`, start the run, `Ctrl-b d` to detach, `tmux attach -t eval` to come back.
- **`setsid nohup`** when there is no tmux:
  `setsid nohup quark-cli eval run config.yaml > run.log 2>&1 &`. `nohup` makes SIGHUP ignored,
  and quark-eval leaves a signal that is ignored alone, so the run goes on.
- **`sbatch`** on a Slurm cluster: the job does not depend on your session at all, for example
  `sbatch -t 8:00:00 -o eval-%j.out --wrap 'quark-cli eval run config.yaml'`. When the job reaches its
  time limit, Slurm sends SIGTERM, which stops the servers like a Ctrl-C (exit code 143).

On a cluster, run the broker beside its servers, inside the job or on the reserved host, not
on a workstation that reaches them. With Slurm, submit the run with `sbatch` as above; for an
interactive allocation, start `tmux` before `salloc`, so a dropped connection keeps it. A job
that is preempted or reaches its time limit ends everything in it, the run included: the run has
to be started again.

## The vLLM lock

quark-eval runs vLLM servers in an environment of its own. Its definition is committed
in `eval/src/quark_eval/engines/vllm/` (`pyproject.toml` and `uv.lock`), the same layout as a
backend's lock, with one extra per accelerator: `cuda` (vLLM and its torch from PyPI) and
`rocm` (vLLM and everything it needs, the ROCm runtime included, from vLLM's per-release ROCm
index). The [subprocess runtime](#model-servers) builds a virtualenv from it.

### Changing the vLLM pin

The vLLM release is pinned exactly in both extras (`vllm==X`) and named in the URL of the ROCm
index, so the two change together:

```toml
[project.optional-dependencies]
cuda = ["vllm==0.33.0"]
rocm = ["vllm==0.33.0", "..."]   # == matches the build: 0.33.0+rocm100

[[tool.uv.index]]
name = "vllm-rocm"
url = "https://wheels.vllm.ai/rocm/0.33.0/rocm100/"
explicit = true
```

A test checks that both extras pin the same release, that `uv.lock` locked it for both, and that
the index URL names it. `tools/ci/check_pins.py` (it runs in CI) holds every other requirement of
the lock that defines the results to the same rule: pinned with `==`, unless `UNPINNED` in that
script says why it is left bare (the packages vLLM or torch require at an exact version, listed
only so the ROCm index applies to them). Dependabot does not bump `vllm` here (it cannot bump
the index URL), so the pin is moved by hand:

1. Change the version in both extras (`vllm==X`) and the release in the ROCm index URL
   (`/rocm/X/<rocm build>/`), together. The index for a release lists its ROCm builds
   (`https://wheels.vllm.ai/rocm/<release>/`).
2. Run `uv lock --project eval/src/quark_eval/engines/vllm`. With the new `==` it moves vLLM and
   what vLLM needs moved, and keeps every other locked version. Never delete `uv.lock`: that
   re-resolves every package and moves each transitive version with the bump.
3. `uv lock` names any package the new release needs from the index that is not listed in the
   `rocm` extra (the device packages, one per GPU family). Add it, with its entry in
   `[tool.uv.sources]`, and lock again.
4. Run `python tools/ci/check_pins.py`. For each requirement it reports, read the `Requires-Dist`
   lines in the `METADATA` of the new `vllm`, `torch`, `torchvision` and `rocm` builds (`unzip -p
   <wheel> '*.dist-info/METADATA'`). One that a build requires at an exact version stays bare, with
   an `UNPINNED` entry that names that build; one that changes what the server computes
   (`torch*`, `triton`, `amd-aiter`, `flash-attn`, `rocm-sdk-*`) is pinned with `==` at the
   version `uv.lock` resolved, and moves with the release; one that cannot change a score
   (`amdsmi`) stays bare, with an `UNPINNED` entry that says so.
5. The `cuda` extra also pins FlashInfer's prebuilt kernels (`flashinfer-cubin`,
   `flashinfer-jit-cache` and its per-architecture `flashinfer-jit-cache-sm*` packages) at the
   FlashInfer release the new vLLM requires (`flashinfer-python` in `uv.lock`), with the CUDA
   build of the locked torch in the `+cuXXX` suffix and index URL. Move them with it, and check
   that the CUDA server's log does not say FlashInfer kernels are disabled.
6. Commit both files (CI checks they match) and run an evaluation end to end on the venv the
   lock builds.

The versions and the commit below are examples, not the current pin: read the pin in
`pyproject.toml`.

When no release has what an evaluation needs yet, typically day-0 support for a new model
that has landed on vLLM's `main`, pin a commit instead. vLLM publishes prebuilt wheels for
every commit on `main`, so this is still a wheel install, not a source build. Both extras pin the
commit's version with `==`, as for a release, and the index URLs name the commit:

```toml
[project.optional-dependencies]
cuda = ["vllm==0.31.1rc1.dev294+gbfa7e5b7a"]
rocm = ["vllm==0.31.1rc1.dev294+gbfa7e5b7a.rocm100", "torch==<the version uv.lock resolves>", "...pinned as for a release"]

[tool.uv.sources]
vllm = [{ index = "vllm-cuda", extra = "cuda" }, { index = "vllm-rocm", extra = "rocm" }]
# every other package of the rocm extra: vllm-rocm, as for a release

[[tool.uv.index]]
name = "vllm-cuda"
url = "https://wheels.vllm.ai/bfa7e5b7afe40ebe48288801a2baf5c1135cd881/"
explicit = true

[[tool.uv.index]]
name = "vllm-rocm"
url = "https://wheels.vllm.ai/rocm/bfa7e5b7afe40ebe48288801a2baf5c1135cd881/rocm100/"
explicit = true
```

- The index URLs take the full commit SHA. The version to pin is in the wheel file name on
  that commit's index. Don't copy the version a local source build prints: it depends on the
  tags in that checkout.
- Never `vllm @ git+https://github.com/vllm-project/vllm@<sha>`: that builds vLLM from source.
- Say in the `pyproject.toml` comment why the commit is pinned (day-0 support for which model)
  and which release should replace it. Move back to a release as soon as one has it: vLLM
  doesn't promise to keep per-commit wheels, and if they go, `uv sync --frozen` fails on any
  machine that doesn't have them cached.

The ROCm build needs glibc 2.35 or newer: most of its wheels are tagged `manylinux_2_34`, but
the ROCm triton is `manylinux_2_35`. The venv is about 20 GB (it carries the device libraries for
every GPU family vLLM supports).

## Verify

```bash
quark-cli eval ls      # lists the discovered evaluation backends
quark-cli eval bfcl info   # one backend: upstream, pinned version, its args
```
