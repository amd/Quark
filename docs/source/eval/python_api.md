# Python API

```{warning}
`quark.experimental.eval` is an **experimental** feature of AMD Quark: its Python API, command line (`quark-cli eval`), configuration and result formats may change or be removed at any time, without notice. It is provided "as is", without warranty of any kind, and you use it at your own risk.
```

Everything the `quark-eval` command does is available from `import quark.experimental.eval`, and returns
typed values instead of printing. The command line is a thin layer over it: each command parses
its flags into the calls below and prints what they return, so the two cannot drift.

```python
from quark.experimental.eval import EvalRequest, Evaluator

# A run may install the backends it needs only with your consent (--accept-backend-install, or
# QUARK_EVAL_ACCEPT_BACKEND_INSTALL=1); without it, a run that would install one raises InstallNotAcceptedError.
ev = Evaluator(accept_backend_install=True)

# quark-cli eval run -C run.yaml -O 'workloads[id=gsm8k].args.limit=10'
request = EvalRequest.load("run.yaml", overrides={"workloads[id=gsm8k].args.limit": 10})
request.changes                   # what the overrides changed, as `path: from → to`

plan = ev.plan(request)           # --dry-run: checks every workload, builds every command, runs nothing
print(plan)                       # the dry-run text
plan.workload("gsm8k").phases[0].argv
plan.workload("gsm8k").pins       # how each layer of the run is pinned, before it runs (a PinTable)
plan.resume.summary()             # what a run in this output_dir reuses and what it runs
plan.workload("gsm8k").argv_sha256  # the hash the run records as backend.argv_sha256

plan.servers["main"].argv         # a model server the run launches: its start command,
plan.servers["main"].probe        # readiness check, timeout, log path, ... (a PlannedServer)

result = ev.run(request)          # writes the effective config and quark_eval_result.yaml
result.metric("gsm8k", "gsm8k", "exact_match")
result.records()                  # one row per metric: pandas.DataFrame(result.records())
result.raise_for_failures()       # a failed or interrupted workload becomes a BackendRunError
result.provenance["run_id"]       # which run it was; a re-run of the same config has its own
result.provenance["timing"]       # when it ran: started, finished (UTC) and duration_seconds
result.run("gsm8k").provenance    # the same for one workload, with what its backend ran from
```

The one-backend form, `quark-cli eval <backend> run`, is `EvalRequest.for_backend`:

```python
from quark.experimental.eval import ApiEngine, EvalRequest, ServiceConfig, SubprocessRuntimeSpec

# quark-cli eval lm-eval run --runtime subprocess --tasks gsm8k --model-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B
request = EvalRequest.for_backend(
    "lm-eval",
    ["gsm8k"],
    runtime=SubprocessRuntimeSpec(),
    service=ServiceConfig(engine=ApiEngine(url="http://127.0.0.1:8000/v1", id="Qwen/Qwen3-8B")),
    args={"num_fewshot": 5},
)
```

## From the command line to Python

| Command line | Python |
| --- | --- |
| `quark-cli eval run -C run.yaml` | `ev.run(EvalRequest.load("run.yaml"))` |
| `quark-cli eval <backend> run --runtime subprocess --tasks a,b` | `ev.run(EvalRequest.for_backend(backend, ["a", "b"], runtime=SubprocessRuntimeSpec()))` |
| `--runtime docker --runtime-image I` | `for_backend(..., runtime=DockerRuntimeSpec(image=I))`; its `env` (`DockerRuntimeSpec(image=I, env={...})`) is the backend's environment |
| `--model-url U --model-id M --model-source S` | `for_backend(..., service=ServiceConfig(engine=ApiEngine(url=U, id=M, source=S)))`; over a config, the overrides `services.main.engine.url` … |
| `--output-dir D`, `--ext E` | `for_backend(..., output_dir=D, ext=E)`, or `overrides={"output_dir": D, "ext": E}` |
| `-O path=value` (repeatable) | `overrides={"path": value}`, or `[("path", a), ("path", b)]` to set one path twice; `request.with_overrides({...})` adds more |
| `--dry-run` | `ev.plan(request)`; `str(plan)` is the text |
| `--backend-plugin module:Class` | `Evaluator(plugins=["module:Class"])` |
| `quark-cli eval ls` | `ev.backends()` |
| `quark-cli eval <backend> info [--json]` | `ev.backend(name)`; `str()` is the text, `.to_dict()` the JSON |
| `quark-cli eval envs list` | `ev.environments()` |
| `quark-cli eval envs clean [names] [--all] --force` | `ev.clean_environments(names, everything=...)`; the API never asks |
| `quark-cli eval envs build [names]` | `ev.prepare(names)` |
| `QUARK_EVAL_CACHE=dir` | `Evaluator(cache_dir=dir)` |
| `Error: …`, exit code 1 | a `QuarkEvalError` |
| exit code 2 (a bad option) | none: argument parsing is the command line's own |
| exit code 3 (a workload failed) | `result.failed` is not empty; `result.raise_for_failures()` raises `BackendRunError` |
| exit code 4 (a workload was interrupted: its server was lost) | `result.interrupted` is not empty; `result.raise_for_failures()` raises `BackendRunError` |
| a launched server that does not start: its workloads fail, the others run, exit code 3 | `run()` returns the result, its servers stopped: the server's workloads are in `result.failed`, each error naming the server, why and its log; `result.raise_for_failures()` raises `BackendRunError` |
| Ctrl-C: the servers are stopped, `Aborted!`, exit code 1 | `KeyboardInterrupt` (a notebook's interrupt button) reaches the caller once the run's servers are stopped |

A plan holds the servers a run would launch (`runtime.kind: docker` or `subprocess`) in
`plan.servers`: a read-only mapping in which `plan.servers["main"]` is a `PlannedServer`, built
once when the plan is made (a run of the plan changes nothing in it), and empty (and false) when
the run launches none. Nothing is started to plan it. A server
whose `runtime.port` is `auto` is planned against the placeholder `<auto>`, as the workloads that
use it are. A planned workload's `argv_sha256` still equals the run's: the hash takes
`<server:NAME>` in place of the address (`http://host:port`) of the server quark-eval launches for
it, so it is the same in the plan, in a run on any port, and on any node the server was placed
on. An `api` service's URL is the user's, and counts in the hash as written. A `PlannedServer`'s
`env` is what the user set, as written; `str(plan)` masks the secret values.

`quark.experimental.eval.run(request)` and `quark.experimental.eval.plan(request)` are shortcuts over a default `Evaluator`.
The examples import names from `quark.experimental.eval` (`from quark.experimental.eval import EvalRequest, Evaluator`).

Values in `overrides` are Python values, used as they are: a string that looks like a number
(`"services.main.runtime.env.HIP_VISIBLE_DEVICES": "0"`) needs no quoting, unlike on the
command line, where `-O` values are YAML.

## Output, warnings and errors

The library never prints. Progress (the plan, what the overrides changed, the files written)
goes to the `quark_eval` logger; `logging.basicConfig(level=logging.INFO)` shows it. These
warnings go through Python's `warnings` module, and are also kept in `plan.warnings`:

- `UnvalidatedArgsWarning`: a workload's `extra_args` reach the backend unchecked.
- `UnmanagedInterpreterWarning`: a backend runs outside its pinned venv, through a
  `QUARK_EVAL_<BACKEND>_PYTHON` override.
- `ImageEnvironmentWarning` (an `UnmanagedInterpreterWarning`): a backend runs in a container
  with the image's own Python and packages (`workloads[].runtime: {kind: docker}`).
- `EvaluatorMismatchWarning`: under such an override, the interpreter's evaluator is not the
  version the backend's `args` were checked against.
- `InterpreterChangedWarning`: a re-run of a snapshot runs a backend in another interpreter
  than the snapshot's run did (its `_interpreters`).
- `EnvironmentChangedWarning`: a re-run of a snapshot has an environment variable that changes results
  (one its components declare, or the config's `compare_env`) added, removed or changed since the
  snapshot's run (its `_env`); a secret's value is never shown, only `set` or `unset`.
- `OutputDirInUseWarning`: the run replaces what is in the request's `output_dir`: a finished
  workload run `fresh`, files no workload record vouches for, or, in an `output_dir` with no
  workload records, files the run writes too.
- `MovedOutputDirWarning`: a workload this run reuses finished in another `output_dir` (the
  directory was moved or copied), so the paths in its run point to where it ran.
- `FreshUnusedWarning`: `fresh=True` (`--fresh`) where no workload has finished yet, so every
  workload runs anyway. Naming a workload in `fresh` that has not finished is a `ConfigError`.
- `ExperimentalWarning`: raised once, when the package is imported, by a host that ships it as an
  experimental feature (Quark: `quark.experimental.eval`): its API, command line and formats may
  change at any time. The standalone package raises none.
- `BackendInstallWarning`: a run you accepted the install for (or `prepare`) is installing a
  backend, or an engine it launches a server with, and its dependencies into its managed
  virtualenv, not built yet ([Backend environments](install.md#backend-environments)). Raised
  when the virtualenv is built, not when the plan is, so it is not in `plan.warnings`.
- `ReducedBuildWarning`: a backend's virtualenv is built without an optional extra of its lock,
  because the index the extra comes from does not answer from this machine: lm-eval's ROCm build
  without hip-ep, whose build is only on AMD's own index for now, so ONNX models cannot run on the AMD GPU
  ([ONNX models](overview.md#onnx-models)); every other model runs as usual. Also raised by
  `Evaluator.prepare` (`quark-cli eval envs build`) for such a virtualenv.
- `OverrideReplacedWarning`: an override sets a field an earlier override, or a field of
  `EvalRequest.for_backend`, already set; the later one wins. Raised when the request is built,
  and kept in `request.warnings` and `plan.warnings`. Also when a service's `runtime.labels`
  sets a label the run's `containers.labels` sets too: the service's wins, and the warning is
  raised when the plan is built, kept in `plan.warnings`.

A backend can also warn:

- `UnvalidatedDatasetWarning`: a workload runs a dataset its backend was not validated for (a
  Harbor adapter of a benchmark other than Terminal-Bench), so its score may not compare with the
  benchmark's native harness. The backend returns it with the workload's invocation
  (`Invocation.warnings`), so it is raised while planning and kept in `plan.warnings`, like the
  warnings above.
- `PartialResultWarning`: a result stands for less than the workload asked, or assumes something
  it could not read: Harbor trials that failed on the host before a reward (counted as 0), or a
  dataset whose task count could not be read. Issued when the run's output is parsed, so only the
  run meets it and `plan.warnings` does not hold it; the result keeps it too
  (`extensions.harbor.warning`).

A run that launches a model server can also warn with `ServerWarning`. When the plan is built,
kept in `plan.warnings`: a machine a subprocess server's locked environment cannot run on, or a
server that listens beyond loopback without an API key. Only during the run, so not in
`plan.warnings`: the GPU device groups could not be read in the image, a server could not be
stopped or its container removed, a container that a killed quark-eval left behind was removed,
or the server stopped answering for a while during a workload and answered again
(`server 'model' was unreachable for 31 s during workload 'gsm8k'; …`, see
[When a launched server is lost](overview.md#when-a-launched-server-is-lost)). A `runtime.gpus`
index past the GPUs the process sees is an error when the plan is built, not a warning.

`warnings.simplefilter("error", UnvalidatedArgsWarning)` (from `quark.experimental.eval`) turns one into an error.

Every error is a `QuarkEvalError` and also the built-in it replaces, so `except ValueError`
still catches a `ConfigError`:

| Error | Also a | Raised for |
| --- | --- | --- |
| `ConfigError` (and `OverrideError`) | `ValueError` | A request that does not load or validate, or that a backend rejects. |
| `UnknownBackendError` | `KeyError` | A backend no installed backend or plugin provides. |
| `PluginError` | `ImportError` | A backend plugin that does not load. |
| `UnsupportedError` | `NotImplementedError` | A valid request quark-eval cannot run yet (a server engine it cannot launch the way asked, such as `engine.type: sglang` with `runtime.kind: subprocess`). |
| `EnvironmentBuildError` | `RuntimeError` | A venv that cannot be built by `prepare` (in a run, the workload fails alone). |
| `ServerStartError` | `RuntimeError` | A model server could not be prepared (its engine venv cannot be built, its image pulled) or did not start (the message names its log), when you start servers yourself (`LaunchedServers` on its own; `ServerRuntime.start()` raises the `RuntimeError` underneath). `run()` raises none: the server's workloads are failed runs in the result, with its error and log, and the others still run. |
| `InterpreterOverrideError` | `RuntimeError` | A `QUARK_EVAL_<NAME>_PYTHON` interpreter that cannot run what it is for, an `EnvironmentBuildError`: `plan` raises it when the file system shows it (missing, not executable, a Python 2 virtualenv); in a run, one that does not run Python 3 or lacks the evaluator fails its workload alone. |
| `InstallNotAcceptedError` | — | `run()` would install backends (`plan.installs`) that are not installed yet, and neither `Evaluator(accept_backend_install=True)` nor `QUARK_EVAL_ACCEPT_BACKEND_INSTALL=1` accepts it; raised before anything runs, `names` lists them ([Backend environments](install.md#backend-environments)). |
| `PinError` | `ValueError` | A backend's declaration of how its layers are pinned breaks the contract: it does not declare `layers`, returns pins for other layers, or a completed run declared a `lock`, `ref` or `digest` and returned no value for it (that one fails the workload; the others stop the plan). |
| `BackendRunError` | — | `result.raise_for_failures()`, with the failed and the interrupted runs; the message gives each one's status. |

A `ConfigError` about fields a schema refused (quark-eval's, or a backend's for its `args`)
lists them in `errors`, one `FieldError` per field: its `path` as the config writes it
(`workloads[0].args.model`), the `message`, pydantic's error `types`, and `set_by`, the override
that set the field (`"override 'workloads.0.args.model'"`; None when the config gave it). It never
holds the value, which may be a secret. `request.set_by(path)` answers the same for a request that
loaded. The command line adds to such an error the `-O` to type when YAML read a value as a number
or a boolean; for overrides parsed from `-O` texts, `Overrides.quote_hint(err.errors)` gives that
advice in Python:

```python
from quark.experimental.eval import ConfigError, EvalRequest, Evaluator

try:
    Evaluator().plan(EvalRequest.load("exp.yaml", overrides={"workloads.0.args.model": 123}))
except ConfigError as err:
    for field in err.errors:
        print(field.path, field.message, field.set_by)
        # workloads[0].args.model Input should be a valid string override 'workloads.0.args.model'
```

## Reference

`Evaluator`, `Plan`, `QuarkResult`, `EvalRequest`, the errors and the rest of `quark.experimental.eval` are
documented in the [API reference](api.md).
