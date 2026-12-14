# Python API

Everything the `quark-eval` command does is available from `import quark_eval`, and returns
typed values instead of printing. The command line is a thin layer over it: each command parses
its flags into the calls below and prints what they return, so the two cannot drift.

```python
from quark_eval import EvalRequest, Evaluator

ev = Evaluator()

# quark-eval run -C run.yaml -O 'workloads[id=gsm8k].args.limit=10'
request = EvalRequest.load("run.yaml", overrides={"workloads[id=gsm8k].args.limit": 10})
request.changes                   # what the overrides changed, as `path: from → to`

plan = ev.plan(request)           # --dry-run: checks every workload, builds every command, runs nothing
print(plan)                       # the dry-run text
plan.workload("gsm8k").phases[0].argv
plan.workload("gsm8k").pins       # how each layer of the run is pinned, before it runs (a PinTable)

result = ev.run(request)          # writes the effective config and quark_eval_result.yaml
result.metric("gsm8k", "gsm8k", "exact_match")
result.records()                  # one row per metric: pandas.DataFrame(result.records())
result.raise_for_failures()       # a failed workload becomes a BackendRunError
```

The one-backend form, `quark-eval <backend> run`, is `EvalRequest.for_backend`:

```python
from quark_eval import ApiEngine, EvalRequest, ServiceConfig

# quark-eval lm-eval run --tasks gsm8k --model-url http://127.0.0.1:8000/v1 --model-id Qwen/Qwen3-8B
request = EvalRequest.for_backend(
    "lm-eval",
    ["gsm8k"],
    service=ServiceConfig(engine=ApiEngine(url="http://127.0.0.1:8000/v1", id="Qwen/Qwen3-8B")),
    args={"num_fewshot": 5},
)
```

## From the command line to Python

| Command line | Python |
| --- | --- |
| `quark-eval run -C run.yaml` | `ev.run(EvalRequest.load("run.yaml"))` |
| `quark-eval <backend> run --tasks a,b` | `ev.run(EvalRequest.for_backend(backend, ["a", "b"]))` |
| `--model-url U --model-id M --model-source S` | `for_backend(..., service=ServiceConfig(engine=ApiEngine(url=U, id=M, source=S)))`; over a config, the overrides `services.main.engine.url` … |
| `--output-dir D`, `--ext E` | `for_backend(..., output_dir=D, ext=E)`, or `overrides={"output_dir": D, "ext": E}` |
| `-O path=value` (repeatable) | `overrides={"path": value}`, or `[("path", a), ("path", b)]` to set one path twice; `request.with_overrides({...})` adds more |
| `--dry-run` | `ev.plan(request)`; `str(plan)` is the text |
| `--backend-plugin module:Class` | `Evaluator(plugins=["module:Class"])` |
| `quark-eval ls` | `ev.backends()` |
| `quark-eval <backend> info [--json]` | `ev.backend(name)`; `str()` is the text, `.to_dict()` the JSON |
| `quark-eval envs list` | `ev.environments()` |
| `quark-eval envs clean [names] [--all] --force` | `ev.clean_environments(names, everything=...)`; the API never asks |
| `quark-eval envs build [names]` | `ev.prepare(names)` |
| `QUARK_EVAL_CACHE=dir` | `Evaluator(cache_dir=dir)` |
| `Error: …`, exit code 1 | a `QuarkEvalError` |
| exit code 2 (a bad option) | none: argument parsing is the command line's own |
| exit code 3 (a workload failed) | `result.failed` is not empty; `result.raise_for_failures()` raises `BackendRunError` |

`quark_eval.run(request)` and `quark_eval.plan(request)` are shortcuts over a default `Evaluator`.
The examples import names from `quark_eval` (`from quark_eval import EvalRequest, Evaluator`).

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
- `EvaluatorMismatchWarning`: under such an override, the interpreter's evaluator is not the
  version the backend's `args` were checked against.
- `InterpreterChangedWarning`: a re-run of a snapshot runs a backend in another interpreter
  than the snapshot's run did (its `_interpreters`).
- `OutputDirInUseWarning`: the request's `output_dir` already holds files, which the run
  replaces where it writes the same ones.
- `OverrideReplacedWarning`: an override sets a field an earlier override, or a field of
  `EvalRequest.for_backend`, already set; the later one wins. Raised when the request is built,
  and kept in `request.warnings` and `plan.warnings`.

A run that launches a model server (`runtime.kind: docker`) can also warn with
`ServerWarning`, which `plan.warnings` does not hold since only the run meets it: the GPU
device groups could not be read in the image, a server could not be stopped or its
container removed, or a container that a killed quark-eval left behind was removed.

`warnings.simplefilter("error", UnvalidatedArgsWarning)` (from `quark_eval`) turns one into an error.

Every error is a `QuarkEvalError` and also the built-in it replaces, so `except ValueError`
still catches a `ConfigError`:

| Error | Also a | Raised for |
| --- | --- | --- |
| `ConfigError` (and `OverrideError`) | `ValueError` | A request that does not load or validate, or that a backend rejects. |
| `UnknownBackendError` | `KeyError` | A backend no installed backend or plugin provides. |
| `PluginError` | `ImportError` | A backend plugin that does not load. |
| `UnsupportedError` | `NotImplementedError` | A valid request quark-eval cannot run yet (a server engine it cannot launch the way asked, such as `engine.type: sglang` with `runtime.kind: subprocess`). |
| `EnvironmentBuildError` | `RuntimeError` | A venv that cannot be built by `prepare` (in a run, the workload fails alone). |
| `ServerStartError` | `RuntimeError` | A model server the run launches could not be prepared (its engine venv cannot be built, its image pulled), which stops the run before any server starts, or did not start (the message names its log); nothing ran, the servers already started were stopped, and no result file is written (the snapshot and the server logs are). |
| `InterpreterOverrideError` | `RuntimeError` | A `QUARK_EVAL_<NAME>_PYTHON` interpreter that cannot run what it is for, an `EnvironmentBuildError`: `plan` raises it when the file system shows it (missing, not executable, a Python 2 virtualenv); in a run, one that does not run Python 3 or lacks the evaluator fails its workload alone. |
| `PinError` | `ValueError` | A backend's declaration of how its layers are pinned breaks the contract: it does not declare `layers`, returns pins for other layers, or a completed run declared a `lock`, `ref` or `digest` and returned no value for it (that one fails the workload; the others stop the plan). |
| `BackendRunError` | — | `result.raise_for_failures()`, with the failed runs. |

## Reference

`Evaluator`, `Plan`, `QuarkResult`, `EvalRequest`, the errors and the rest of `quark_eval` are
documented in the [API reference](api.md).
