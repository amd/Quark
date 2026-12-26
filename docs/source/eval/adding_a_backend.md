# Adding a backend

```{warning}
`quark.experimental.eval` is an **experimental** feature of AMD Quark: its Python API, command line (`quark-cli eval`), configuration and result formats may change or be removed at any time, without notice. It is provided "as is", without warranty of any kind, and you use it at your own risk.
```

A backend is an adapter: a `BackendAdapter` subclass that turns a workload into the
evaluator's own command line, runs it in the evaluator's own virtualenv, and reads the
evaluator's own output back into quark-eval's result schema. quark-eval never imports the
evaluator; it only runs it as a subprocess. This page is the contract an adapter implements,
what quark-eval assumes and guarantees around it, and the checklist for a new one.

## Where things live

Everything a backend owns sits in `eval/src/quark_eval/backends/<backend>/`:

- `__init__.py` — the adapter and its `args` schema.
- `pyproject.toml` + `uv.lock` — the locked environment its virtualenv is built from (see
  [Installation](install.md)). Pin every top-level requirement that
  defines the results (the evaluator, and the runtime it runs models with), extras included,
  with `==` (or a git URL at a full commit SHA); a test fails on a bare name or a range. A
  package listed only to select an index or supply an undeclared import stays bare, with a
  comment saying what requires it, and goes in `UNPINNED` in `tools/ci/check_pins.py`, which
  CI runs to flag each one on every build. Then
  `uv lock --project eval/src/quark_eval/backends/<backend>`.

A built-in backend is listed in `_BUILTIN` in `eval/src/quark_eval/registry.py`: its name, which is the one users
write in `workloads[].backend` and `quark-cli eval <backend> run`, and the adapter's path relative to the
package, so it is found whatever the package is mounted as:

```python
_BUILTIN = {
    ...
    "mybench": ".backends.mybench:MyBenchBackend",
}
```

An out-of-tree package registers its adapter as an entry point of the `quark_eval.backends` group in its own
`pyproject.toml`; a plugin named like a built-in is an error. Unpublished code can be loaded for one run with
`--backend-plugin module.path:ClassName`:

```toml
[project.entry-points."quark_eval.backends"]
mybench = "my_package.mybench:MyBenchBackend"
```

The adapter subclasses `quark.experimental.eval.backend.BackendAdapter` (`quark.experimental.eval.backend.BackendAdapter` where quark-eval is
mounted in Quark): the class of the package that loads it, so a plugin written for one name works under that one.

## The adapter

```python
from pathlib import Path
from typing import ClassVar

from pydantic import Field

from quark.experimental.eval.backend import BackendAdapter, BackendArgs, BackendInfo, Capabilities, Invocation, Phase
from quark.experimental.eval.config import EvalRequest, Workload
from quark.experimental.eval.endpoint import ServedEndpoint
from quark.experimental.eval.pins import Layer, Pin
from quark.experimental.eval.result import BackendRun, Metric, TaskResult


class MyBenchArgs(BackendArgs):
    """`mybench run` options at the pinned mybench release."""

    refused: ClassVar[dict[str, str]] = {
        "output-dir": "is set by quark-eval: results go under output_dir.",
    }

    max_samples: int | None = Field(None, alias="max-samples")
    """Evaluate at most this many samples per task."""
    temperature: float | None = None
    """Sampling temperature."""


class MyBenchBackend(BackendAdapter):
    name = "mybench"
    lock = Path(__file__).parent
    args_model = MyBenchArgs
    layers = frozenset({Layer.BENCHMARK})
    info = BackendInfo(
        summary="MyBench: what it measures, in one line.",
        homepage="https://github.com/example/mybench",
        docs="https://example.github.io/mybench/cli.html",
        license="Apache-2.0",
        package="mybench",
        command="python -m mybench run",
    )

    def capabilities(self) -> Capabilities:
        return Capabilities(creates_containers=False, needs_url=True)

    def pins(self, request: EvalRequest, wl: Workload) -> dict[Layer, Pin]:
        return {Layer.BENCHMARK: Pin.unpinned("the dataset is downloaded by name when the run starts")}

    def build_invocation(self, request: EvalRequest, wl: Workload, workdir: Path) -> Invocation:
        args = MyBenchArgs.parse(wl)
        endpoint = request.endpoint_for(wl)
        if not isinstance(endpoint, ServedEndpoint):
            raise ValueError("mybench needs a served model: set services.<name>.engine.url.")
        argv = [str(self.native_env().python), "-m", "mybench", "run", "--url", endpoint.url,
                "--model", endpoint.model, "--tasks", ",".join(wl.tasks), "--output-dir", "out", *args.flags()]
        phase = Phase(argv=argv, output_glob="out/*.json", takes_extra_args=True)
        return Invocation(phases=[phase], cwd=workdir, output_glob="out/*.json")

    def parse_output(self, request: EvalRequest, wl: Workload, run_dir: Path) -> BackendRun:
        ...
```

### Class attributes

| Attribute | Meaning |
|---|---|
| `name` | The backend's name; must equal its entry point name. |
| `lock` | The directory with `pyproject.toml` + `uv.lock`, normally `Path(__file__).parent`. A backend with no dependencies overrides `native_env()` instead (see `echo`). |
| `accelerated` | `True` when the evaluator runs models itself and its lock has `cpu` / `cuda` / `rocm` extras, one torch build each; the virtualenv then gets the machine's accelerator. |
| `unsupported_hosts` | The hosts the evaluator does not run on (`"Windows"`, `"POSIX"`, spelt so: another name fails when the class is defined), each with the reason, for example Harbor's `{"Windows": "Harbor runs every trial as Linux containers through docker compose, ..."}`. A workload for the backend fails there before anything runs, dry runs included, and `info` shows it. The default: it runs everywhere quark-eval does. Every pluggable part of quark-eval declares its hosts this way (`HostSupport`), so a combination that cannot run here fails in one place, before any work. |
| `result_env` | The environment variables that change this backend's results, as upper-case glob patterns: `("LMEVAL_*",)`, `("BFCL_*",)`. A re-run of a snapshot compares the ones the run's components declare and warns when one differs from the run that wrote it, so two runs of the same snapshot cannot differ with nothing saying why. Declare the prefixes of the variables your evaluator (or the libraries only it uses) reads and that can change a score, and say why in a comment; not a variable that only says where something is (`*_DIR`, `*_PATH`, `*_HOME`, `*_ROOT` and anything with `CACHE` in it are never compared, whoever declares them). The core adds the ones every backend has (`QUARK_EVAL_ACCELERATOR` and the model stack's `HF_*`, `TORCH_*`, ...). A backend that reads none declares `()`; every built-in backend declares its own, which a test checks. See [the environment a re-run compares](overview.md#the-environment-a-re-run-compares). |
| `unsupported_runtimes` | The `workloads[].runtime` kinds the backend cannot run in, each with the reason. A backend that starts containers of its own on the host's docker daemon sets `{"docker": "..."}`: it cannot run in a container itself (mounting the daemon's socket into it would give it root on the host). A workload that names one fails before anything runs, and `info` shows it. The default: none. |
| `args_model` | The `BackendArgs` subclass describing `args`. The default accepts no keys. |
| `layers` | The layers only a backend knows that this one uses: any of `Layer.BENCHMARK` (its dataset or tasks), `Layer.AGENT` (the software of an agent benchmark) and `Layer.IMAGES` (the containers its harness starts); `frozenset()` for one with none. Required: a backend that does not declare it is refused. See [Layers and pins](#layers-and-pins). |
| `info` | A `BackendInfo`: a one-line `summary`, the upstream `homepage`, `docs` and `license` (SPDX id), the `package` whose pinned version `info` reads from the backend's `uv.lock` (or `packages`, the main one first, for a backend that runs several tools from its venv; see below), the native `command`, and `notes` worth knowing before a run. `quark-cli eval ls` and `quark-cli eval <backend> info` show it. |

### Methods

| Method | Must | When it runs |
|---|---|---|
| `capabilities()` | Return `Capabilities(creates_containers=..., needs_url=...)`. `creates_containers` is required: `True` when the evaluator or its harness starts containers of its own (a sandbox, a judge server, a task environment), and then `honors_container_labels=True` once every one of them carries the run's `containers.labels`, which the backend reads from the request and passes on. With `containers.labels` set, a backend that creates containers without them is refused before any work, since a scheduler that removes unlabelled containers would remove them mid-run. `needs_url`: `True` when the evaluator can only reach a served endpoint. | Up front, for every workload. |
| `check(wl, svc)` | Raise `ValueError` for a workload the backend cannot run on its service `svc` (`None` when it has none). The default validates `args` and `extra_args`; override it (calling `super().check(wl, svc)`) to check other fields, such as task names or the service's engine on this machine. | Up front, for every workload, before any runs; dry runs too. |
| `pins(request, wl)` | Return a `Pin` for exactly each layer in `layers`: how it is pinned for this workload, or `None` for one this workload does not use. See [Layers and pins](#layers-and-pins). | Up front, for every workload, after `check`; dry runs too. |
| `build_invocation(request, wl, workdir)` | Return the `Invocation`: the native argv of each phase, generated files, environment. Read where the model is from `request.endpoint_for(wl)` (see [Reaching the model](#reaching-the-model)), never from the service's config. Raise `ValueError` for anything only the resolved config reveals. Must not run anything or write files. | Up front, for every workload, after all checks. |
| `client_networks(wl)` | Optional. Return the `ClientNetwork`s the model clients of `wl` run in; the default is the host's own network (`HostNetwork()`: the backend's process calls the model). A backend whose client runs in a container of its own returns `DockerBridgeNetwork()`, and gives that client `network.resolve(request.endpoint_for(wl))` (see [Clients in containers](services.md#clients-in-containers)). Must not run anything. | Up front, for every workload, dry runs too. |
| `register_extensions(manifest, inv)` | Optional. Wire a `quark_ext` bundle into the evaluator (e.g. lm-eval `--include_path` and `--plugins`). The default changes nothing. | Before the workload runs, when the request has `ext`. |
| `parse_output(request, wl, run_dir)` | Read the evaluator's own output under `run_dir` and return a `BackendRun`. `request` is the same one `build_invocation` got, with the launched servers' endpoints, so `request.endpoint_for(wl)` gives the same answer. | After every phase exited 0. |
| `native_env()` | Optional override. Return the `EnvSpec` of the evaluator's interpreter; the default builds the locked virtualenv. | When building the invocation (path only) and before running (built if missing). |
| `describe()` | Inherited; rarely overridden. Everything `quark-cli eval <backend> info` prints, as a dict: `info`, the main package as pinned in the `uv.lock` (`pinned`) and as installed in the interpreter (`installed`), each package's name, pin and installed version (`packages`, one entry per `info.packages`), what `args` were checked against (`checked_against`), the interpreter (`python`: its path, whether it is quark-eval's venv, an override or the adapter's own, and whether it is ready), `needs_url`, and each `args` key with its type and description. | On `quark-cli eval <backend> info`. |

## args: the backend's own options

`args_model` is the contract users read in the [reference](backends.md), so it follows the
[Backend args](overview.md#backend-args) rules exactly:

- **One field per option of the evaluator's command line**, at the pinned version, under the
  evaluator's exact long name without `--`. A hyphenated option is a field with an alias:
  `max_samples: int | None = Field(None, alias="max-samples")`. Never rename an option, and do
  not add short forms. An input the evaluator reads that is not a flag (a file, an
  environment variable) keeps the name the evaluator gives it.
- **Every field is optional and defaults to `None`.** An unset option is not passed, so the
  evaluator's own default applies. Use the evaluator's types: `int`, `float`, `str`, `bool`,
  `list[...]`, `dict[str, Any]`, a `Literal[...]` for a closed set of values, a union where
  the evaluator accepts several (lm-eval `batch_size: int | str`).
- **A docstring under each field** becomes its description; take it from the evaluator's own
  help text.
- **`refused`** maps the options quark-eval sets itself (tasks, endpoint, output directory)
  or that would take the run out of quark-eval's hands (launching elsewhere, running in the
  background, the evaluator's own dry run) to the reason shown to the user.
- **`short_options`** maps every short form of the main command (the phase with
  `takes_extra_args`) to its long name, and **`abbreviations`** is `True` when that command
  accepts a prefix of a long option (an `argparse` parser does by default; click and typer
  do not). Copy both from the pinned version: the `extra_args` check reads `-f0` and
  `--num_few` as `--num_fewshot` only through them.
- **Cross-field rules** go in a `model_validator(mode="after")`; the workload's tasks are in
  `info.context["tasks"]` (see `BfclArgs`).
- **`upstream`** says where these names come from in the pinned evaluator, so CI can compare
  them with it (below).

The schema is closed and strict: an unknown key or a wrong type fails with a message that
names the key, lists the supported ones and suggests the hyphenated spelling.

### Checking args against the evaluator: `upstream`

Every evaluator quark-eval runs is a Python package, so its own parser and config models are
the reference for `args`. Each schema lists them in `upstream` (`quark.experimental.eval.upstream`):

| Source | For | Example |
|---|---|---|
| `ArgparseCommand(module, parser, command)` | an argparse command; `parser` is evaluated in `module` | lm-eval: `ArgparseCommand("lm_eval._cli.harness", "HarnessCLI()._parser", ("run",))` |
| `ClickCommand(module, app, command)` | a click command or a typer app | pier: `ClickCommand("pier.cli.main", "app", ("run",), prog="pier")` |
| `PydanticModel(module, model)` | a config model's fields | evalscope: `PydanticModel("evalscope.config", "JudgeConfig")` |
| `SourceLiterals(package, {field: literal})` | an input that is not an option (a file, an environment variable) the package's source reads by that literal | bfcl: `{"REMOTE_OPENAI_TOKENIZER_PATH": "REMOTE_OPENAI_TOKENIZER_PATH"}` |

A command is the main one (`main=True`, the default) unless it is another phase's, such as
bfcl's `evaluate` (`main=False`). A nested section of `args` that mirrors one of the
evaluator's models subclasses `NativeSchema` and declares its own `upstream` and `refused`
(evalscope's `EvalScopeJudge`, `EvalScopeSandbox`). A schema for values that are not fields of their own,
such as the `key=value` entries of a list that the evaluator reads as config, goes in the parent
schema's `sections`: the parent's validator checks the values against it, and the upstream check
compares it with the evaluator like a nested section (swe-bench's `config` entries, checked
against mini-swe-agent's `AgentConfig`, model and environment configs). A field that only groups
options for another phase, and is not a name in the evaluator, is declared with
`SourceLiterals` on the literal that phase's command is called by (swe-bench's `eval`).

`UpstreamCheck(adapter).problems()` builds the backend's venv, reads each source with its
interpreter and lists every difference: a field the evaluator does not have, an evaluator
option `args` neither take nor refuse, and `short_options` or `abbreviations` that differ from
the main command's. CI runs it for the built-in backends (`QUARK_EVAL_CHECK_UPSTREAM=1 pytest
tests/test_upstream.py`), so a lock bump that renames or adds an upstream option fails there;
a plugin can call it from its own tests.

`checked_against` records the evaluator's pin in the backend's `uv.lock` (`info.package`'s
version, and the commit of a git source) that `upstream` was last checked against.
For a backend that runs several evaluators from its one venv, it records each one's, after its
name (below).
`UpstreamCheck(adapter).stale()` reports a lock that pins another one, and CI fails on it, so
every bump of the evaluator is checked. `python -m quark.experimental.eval.upstream --record [backend ...]`
checks each stale backend and, when nothing differs, writes the new pin into its args' source.
On Dependabot PRs, CI runs it and pushes the commit.

### A backend that runs several tools: `packages`

A backend is one venv built from one lock, but it may run more than one evaluator from it. The
swe-bench backend runs mini-swe-agent (the agent) and `swebench` (the official grader). Name them
all in `packages`, the main one first:

```python
info = BackendInfo(
    summary="SWE-bench: mini-swe-agent writes the patches, the official harness grades them.",
    packages=("swebench", "mini-swe-agent"),   # both pinned in the backend's one uv.lock
)
```

It is still one `pyproject.toml` + `uv.lock` and one venv; `packages` only says which
distributions in it are evaluators. `package` is then the first one, whose version is the
backend's. With several:

- `QUARK_EVAL_<BACKEND>_PYTHON` must have every one installed, or the run is refused before any
  work: `QUARK_EVAL_SWE_BENCH_PYTHON=/venvs/x/bin/python does not have mini-swe-agent installed`.
- `checked_against` records each pin, after its package's name, joined by ` + `:
  `checked_against: ClassVar[str] = "swebench 5.0.2 + mini-swe-agent 2.4.6"`. A bump of either
  makes the args stale, and `--record` writes both. One package keeps the plain form (`"5.0.2"`).
- `quark-cli eval <backend> info` lists each package as pinned and installed; `info --json` has them
  under `packages`, and `pinned` / `installed` stay the main one's.

`args.flags(*exclude)` renders the set fields as native flags; pass the field names
(not aliases) your adapter places itself, such as `model`. The rendering is: `True` → the
bare switch, `False` / unset → nothing, a dict → one JSON value, a list → the values after
one flag, anything else → one value. Two markers change it for one field:

- `Annotated[list[str] | None, RepeatFlag()]` — the flag once per item, for an option the
  evaluator takes repeatedly (`--override a --override b`).
- `Annotated[bool | None, BoolValue()]` — `--flag true` / `--flag false`, for an option whose
  `false` must reach the evaluator (it turns a default off).

## Invocation and phases

An `Invocation` is a list of `Phase`s run in order, all in `cwd`:

| Field | Meaning |
|---|---|
| `Phase.argv` | The command; `argv[0]` is the evaluator's interpreter (`self.native_env().python`). |
| `Phase.generated_files` | `{path: contents}` written just before the phase runs (a config file the evaluator reads). |
| `Phase.env` / `Invocation.env` | Environment for one phase / for every phase. |
| `Phase.output_glob` / `Invocation.output_glob` | Where the phase's / the run's results appear. |
| `Phase.takes_extra_args` | Marks the phase(s) running the evaluator's main command: the workload's `extra_args` are appended to its argv. With no such phase, `extra_args` is rejected. |
| `Invocation.cwd` | Use the `workdir` you were given: `<output_dir>/workloads/<id>`, the workload's id. |
| `Invocation.warnings` | What the backend has to say about the workload before it runs, as `QuarkEvalWarning`s (a typed subclass for each kind, such as `UnvalidatedDatasetWarning`): the plan keeps them in `plan.warnings` and issues them with its own. Never call `warnings.warn` in `check` or `build_invocation`: `plan.warnings` would not hold it. |

## Reaching the model

A workload's service says which model runs and how quark-eval provides it; `request.endpoint_for(wl)`
says where the backend reaches it:

| Endpoint | When | Fields |
|---|---|---|
| `ServedEndpoint` | an `engine.type: api` service, or a server quark-eval launches once it is up | `url` (a launched server's base URL, `.../v1`; an api service's URL as configured, which may already be a full route), `model` (the name requests send), `source`, `api_key`. `route("/completions")` gives the URL of a route: `url` itself when it already names one. |
| `InProcessEndpoint` | a model the backend loads in its own process (`pytorch`, `onnxruntime`, ...) | `engine` (the model and how to load it) |
| `None` | the workload has no service | |

Build the command from the endpoint, not from the service's config: a server quark-eval
launches gets its address only once it is up, and its configured service is never rewritten (the
config stays the record of the run). `check(wl, svc)` and the virtualenv still read the
configured service: they decide what runs, not where it is reached.

The endpoint's URL is where the broker reaches the model. A client that runs in a container of
its own may need another one: declare its network in `client_networks(wl)` and give it
`network.resolve(endpoint)`, which turns a host that is this machine itself (loopback, or
`0.0.0.0`) into the name that network uses for the host (`host.docker.internal` for
`DockerBridgeNetwork`, which the container must be told to resolve with
`DockerBridgeNetwork.HOSTS_ENTRY`; this machine's own address when the Docker daemon is rootless,
where that name does not reach a published port). Declaring it is also what makes quark-eval
launch the server beyond loopback so that client reaches it. Never test the URL for loopback
yourself, and always add `HOSTS_ENTRY` to the container: it is harmless where the address is used.

A client that calls the model through [litellm](https://docs.litellm.ai/) (an agent such as
mini-swe-agent or Terminus-2) names it with `LiteLLM(endpoint)` (`quark.experimental.eval.endpoint`): `model`
(`<provider>/<served model name>`), `api_base` (the API's root, `endpoint.base`) and `key_env`
(the variable litellm reads the key from, `<PROVIDER>_API_KEY`). The provider prefix changes what
the server receives, not only where it goes (litellm's `hosted_vllm` drops `strict` and
`additionalProperties` from tool schemas and non-string reasoning from the conversation;
`openai` sends them as given), so every backend follows one rule: the service's `engine.source`
when it sets one, else `hosted_vllm` for a vLLM server quark-eval launches, else `openai`, the
plain OpenAI-compatible client, for an endpoint of unknown kind (`engine.type: api`, SGLang).

## Layers and pins

A result depends on layers: the evaluator, the model server, the model's weights, the benchmark's
data, the images a harness starts, the agent of an agent benchmark and the `quark_ext` bundle.
quark-eval records how each was pinned, with the same keys for every backend
(`provenance.pins`; see [How each layer of a run is pinned](overview.md#how-each-layer-of-a-run-is-pinned)).
The core fills the harness, server, model and extensions layers. **You declare the other three
that your backend uses**, and you do not invent `provenance` keys for them.

- **`layers`**: which of `Layer.BENCHMARK`, `Layer.AGENT` and `Layer.IMAGES` the backend uses.
  A backend with a dataset has `Layer.BENCHMARK`; one that starts containers also
  `Layer.IMAGES`; an agent benchmark `Layer.AGENT`, wherever its agent comes from: installed in
  a container, or from the backend's own lock (`Pin.lock` with the venv's lock digest, the same
  value as the harness, and the agent's `package` and `version` in its detail), so every agent
  benchmark's result says which agent ran. A layer you do not use is absent from the result, so
  never declare it as `unpinned` to be safe.
- **`pins(request, wl)`** runs before anything does (a dry run too) and returns one `Pin` per
  declared layer, and the answer can depend on the workload (a dataset with or without a
  `@ref`, an agent run on the host or installed in a container). A layer only some workloads use
  is declared, and `pins()` gives `None` for it where a workload does not (swe-bench's agent,
  which `eval.gold` leaves out): it is then absent from that result. Leaving a declared layer out
  of the returned dict is refused, so a forgotten layer is never mistaken for an unused one:

  | Pin | Use it when |
  |---|---|
  | `Pin.lock(value)` | The data or software comes from a lock file (BFCL's data ships in its locked package: its venv's lock digest). |
  | `Pin.ref(value)` | A dataset commit, tag or Hugging Face revision. |
  | `Pin.digest(value)` | An image or a bundle by its content digest. |
  | `Pin.recorded(reason, **detail)` | It is not pinned, but what ran is recorded (versions, per-task digests). |
  | `Pin.unpinned(reason, **detail)` | Neither. Say why; most layers are, today. |

  Declare the strongest kind the backend can guarantee before the run. A `lock`, `ref` or
  `digest` whose value only the run knows (an image digest the daemon reports once the container
  ran, a digest over the task files a job used) is declared without it, `Pin.digest()`, and
  `parse_output` returns the value in `BackendRun.observed_pins` (a `dict[Layer, Pin]`, not part
  of the result file): the core merges it into `provenance.pins`. The run may also report a
  weaker kind than declared, `Pin.recorded(reason)` or `Pin.unpinned(reason)`, for what it could
  not pin after all; never a stronger one, and never another value than the declared one. A
  completed run that declared a pinned layer and returned no value for it, or returned a layer it
  did not declare, another pinned kind, a stronger kind or another value, fails with the reason in
  its `error`.
- **A layer made of several items** pinned the same way (several datasets, one image per task)
  is one pin: `Pin.combined(PinKind.DIGEST, {name: digest, ...})` makes its `value` a `sha256:`
  over the sorted `name=value` lines and keeps the items in `detail.items`. Items pinned in
  different ways, or some not at all, make the layer `Pin.recorded(reason, items=...)`.
- **Don't put a secret in a pin's `detail`**, and don't record what the core records (the
  interpreter, a server: a version Harbor's lock.json reports is already in
  `provenance.environment.versions`).

## What quark-eval assumes and guarantees

- **Order of a run.** Every workload is resolved and checked (`check`, then the
  `needs_url` and container-label gates), then every invocation is built, and only then does the first workload
  run. Any error up to that point stops the run with nothing executed and no virtualenv
  built. A dry run stops after printing each invocation.
- **Isolation.** The evaluator runs in its own virtualenv, built from the lock on first use
  and reused after. Never import the evaluator in the adapter; it is not installed in
  quark-eval's environment.
- **Working directory.** Every phase runs with `cwd` = `<output_dir>/workloads/<id>`, where `id`
  is the workload's (the backend's name unless the backend appears in several workloads or the
  workload sets one). Several workloads may use your backend, each in its own directory, so
  never derive a path from the backend's name or `output_dir`: pass relative output paths to
  the evaluator so its files land in the working directory, and read them from `run_dir` (the
  same directory) in `parse_output`. The orchestrator sets the run's `id`; leave it unset.
- **Environment.** A phase's environment is, in increasing precedence: quark-eval's own
  (without settings that point at another Python), `Invocation.env`, `Phase.env`, the
  workload's `runtime.env`, then the workload's `env`, which always wins.
- **Secrets.** Prefer passing a service's `api_key` through the environment: a dry run prints
  every command line as it is.
- **Logs.** quark-eval keeps every phase's stdout and stderr, whether it succeeded or not, as
  `_logs/phase-<n>.stdout.log` / `phase-<n>.stderr.log` under the backend's output directory, and
  names that directory in the run's `provenance.phase_logs`. They are written as the phase prints,
  so a running phase can be followed, and they hold whatever the evaluator prints: log what proves
  a run (the device it used, say) instead of leaving it out.
- **How a phase runs.** Through a `PhaseRunner` (`quark.experimental.eval.phase_runner`): `HostPhaseRunner`
  starts it as a process of this machine, in a process group of its own, so that cancelling it,
  Ctrl-C, a SIGTERM or a closed terminal (SIGHUP) stops the evaluator's children too and none is
  left holding a GPU. Your adapter does not see the runner: build the command, and the core runs it.
- **In a container.** A workload's `runtime: {kind: docker, image: ...}` runs the same command in a
  container of the image, which sees only the output directory, quark-eval's package and the
  workload's `runtime.volumes` (see [A backend in a container](services.md#a-backend-in-a-container)).
  When your `args` name a file of this machine (a config file, a local dataset), check it in `check`:
  for a `DockerRuntimeSpec` runtime, `wl.runtime.missing_volume(path)` gives the `runtime.volumes`
  entry it needs, or None; raise a `ValueError` that names it, as EvalScope does.
- **Failures.** A phase that exits non-zero stops the workload: the tail of its error becomes the
  run's `error`, verbatim, and `raw_backend_output_ref` points at its stderr log. Other workloads
  still run. Do not re-word the evaluator's errors.
- **Results.** `parse_output` returns a `BackendRun` with `status="completed"` and one
  `TaskResult` per task (`task`, `metrics` as `Metric(name, value, stderr, higher_is_better,
  filter)`, `n_samples`, `n_shot`, `request_type`), `backend={"name", "version"}` (the version
  the evaluator's own output reports, if it does), anything else worth keeping under `provenance`
  or `extensions[<backend>]`, and `raw_backend_output_ref` pointing at the evaluator's own file.
  Don't record what the backend ran from: quark-eval records its interpreter (`env_spec`), its
  venv and lock digest, its packages' versions, everything installed and the environment it
  chose, for every backend, and fills `backend.version` from the installed evaluator when the
  output has none (see [What each run ran from](overview.md#what-each-run-ran-from)). It also
  sets `provenance.run_id` and `provenance.timing`, replacing whatever is under those two names:
  keep an id or a duration of the evaluator's own under another name, or under
  `extensions[<backend>]`. How each
  layer is pinned is `provenance.pins`, which you declare through `layers` and `pins()` (see
  [Layers and pins](#layers-and-pins)).
  Report the evaluator's own numbers; quark-eval never re-scores. Return `status="failed"`
  with an `error` when the expected output is missing. Those are the two statuses a backend
  returns; the third, `interrupted`, is set by quark-eval alone, when the server it launched for
  the workload was lost (see
  [When a launched server is lost](overview.md#when-a-launched-server-is-lost)). The statuses are
  `RunStatus`, a closed set: any other value is refused, and the workload fails (exit code 3).
  quark-eval adds `backend.argv_sha256` itself, to every run that ran a command: the SHA-256 of each
  phase's argv as it ran (`extra_args` and extension flags included) and of the files it
  generated for them, with `<server:NAME>` in place of the address of a server quark-eval
  launched for it, as the broker and each of your `client_networks` reach it (quark-eval picks
  that host and port), so the plan's hash is the run's.

## Checklist

- [ ] `eval/src/quark_eval/backends/<backend>/`: adapter, `pyproject.toml`, `uv.lock`.
- [ ] The backend's name and adapter path in `_BUILTIN` in `eval/src/quark_eval/registry.py`.
- [ ] The backend's name in `BACKENDS` in `docs/embed.py` (the docs a host project builds; a test fails until it is there).
- [ ] `args_model` mirrors the pinned evaluator's options under their exact names, with a
  docstring per field, `refused` for what quark-eval owns, the main command's
  `short_options` and `abbreviations`, `upstream`, and `checked_against` (written by
  `python -m quark.experimental.eval.upstream --record <backend>`); the backend is in `BACKENDS` in
  `tests/test_upstream.py`.
- [ ] The main command's phase has `takes_extra_args=True`.
- [ ] `capabilities()` says whether the backend starts containers (`creates_containers`, required),
  and, when it does, passes the run's `containers.labels` to every one of them (`honors_container_labels`).
- [ ] `layers` and `pins()`: every layer your backend uses declared, each with an honest kind and
  reason (`tests/test_pins.py` checks every built-in backend declares exactly its `layers`).
- [ ] `result_env`: the prefixes of the variables the evaluator reads that can change a score,
  each with a comment saying why, or `()` (a test checks every built-in backend declares it, and the
  table in [the environment a re-run compares](overview.md#the-environment-a-re-run-compares)).
- [ ] `info` filled in from the upstream's own pages (homepage, docs, license), with `package`
  naming the evaluator in the lock; check `quark-cli eval <backend> info` shows the pinned version.
- [ ] Unit tests (`tests/test_<backend>.py`): the argv for typical and edge `args`, refused
  and mistyped keys, and `parse_output` against a fixture copied from a real run.
- [ ] A section in [Backends](backends.md) with its `args` and refused tables, and the
  backend added to `tests/test_for_ci/test_docs.py`, which keeps those tables equal to the schema.
- [ ] An example in `eval/examples/` (checked by `tests/test_examples.py`).
- [ ] An end-to-end case: `tests/e2e/configs/<case>.yaml`, an entry in `CASES` in
  `tests/e2e/test_e2e_backends.py` (for a served backend, with the URL forms it accepts as its
  `variants`), and a matrix entry in `.github/workflows/e2e-weekly.yml`.
- [ ] The README's backends table.
- [ ] A row in the [Platforms](backends.md#platforms) table (`tests/test_for_ci/test_docs.py` checks it).
  The end-to-end case runs on Windows too (an `os: windows` matrix entry); when the evaluator
  does not run there, set `unsupported_hosts` with the reason, and the case passes when
  quark-eval refuses it, saying why.
