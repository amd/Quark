# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""quark-eval CLI — ``quark-eval <backend> <verb>`` (plus top-level ``run`` / ``ls`` / ``envs``).

A thin layer over the Python API (``quark_eval.Evaluator``): each command parses its flags
into the same calls a Python user makes and prints what they return, so the two cannot
drift. Two entry shapes, both producing one EvalRequest:
  • ``quark-eval <backend> run [flags]``  — ``EvalRequest.for_backend``: one workload for
    that backend (the common single-backend case), plus a one-entry services map.
  • ``quark-eval run --config file.yaml``  — ``EvalRequest.load``: a config file that may
    hold several workloads.
The uniform flags (``--model-url`` …) and ``-O <path>=<value>`` are overrides of the
config, in that order. ``--dry-run`` prints the plan (``Evaluator.plan``) without executing.
Progress the API logs and the warnings it issues are printed to stderr as ``quark-eval: …``.
The exit codes are ``ExitCode``; every command's ``--help`` lists them.
"""

from __future__ import annotations

import json
import logging
import sys
import textwrap
import warnings
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from enum import IntEnum
from typing import Any, cast

import click

from .command import Command
from .config import EvalRequest
from .envs import CachedVenv, EnvStatus
from .errors import QuarkEvalError, QuarkEvalWarning
from .evaluator import Evaluator
from .host import Host
from .overrides import Override, OverrideError, Overrides


class ExitCode(IntEnum):
    """What a ``quark-eval`` command's exit code means; ``describe()`` is the table every
    ``--help`` ends with."""

    OK = 0
    ERROR = 1
    USAGE = 2
    FAILED = 3

    @property
    def meaning(self) -> str:
        return {
            ExitCode.OK: "Done: every workload completed, or the dry run planned them.",
            ExitCode.ERROR: f"{Command.name} refused the request, so nothing ran (a config, override, backend or "
            "plugin error, printed as 'Error: ...'); or the command was interrupted (Ctrl-C, a declined prompt).",
            ExitCode.USAGE: "The command line is wrong: an unknown command or option, a missing argument, or "
            "an option that would change nothing (--tasks without a backend, say).",
            ExitCode.FAILED: "The run finished, but one or more workloads failed: the result file was written "
            "and has status: failed and the error for each.",
        }[self]

    @classmethod
    def describe(cls) -> str:
        """The exit codes as a ``--help`` epilog; ``\\b`` keeps click from rewrapping it."""
        lines = ["\b", "Exit codes:"]
        for code in cls:
            lines += textwrap.wrap(
                code.meaning, width=76, initial_indent=f"  {code.value}  ", subsequent_indent="     "
            )
        return "\n".join(lines)


class _Console:
    """Prints what the API logs and warns on stderr, as ``quark-eval: …`` lines (the name is the
    :py:class:`Command`'s), and turns its errors into ``Error: …`` and exit code 1."""

    @staticmethod
    def prefix() -> str:
        return f"{Command.name}: "

    class _Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            click.echo(_Console.prefix() + record.getMessage(), err=True)

    @staticmethod
    def _show(message: Warning | str, *_: Any, **__: Any) -> None:
        click.echo(f"{_Console.prefix()}warning: {message}", err=True)

    @classmethod
    @contextmanager
    def attached(cls) -> Iterator[None]:
        logger = logging.getLogger("quark_eval")
        handler, level = cls._Handler(), logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("always", QuarkEvalWarning)  # every one, every run
                warnings.showwarning = cls._show
                yield
        except QuarkEvalError as exc:
            raise click.ClickException(str(exc)) from exc
        finally:
            logger.removeHandler(handler)
            logger.setLevel(level)


def _split(csv: str | None) -> list[str]:
    return [s.strip() for s in (csv or "").split(",") if s.strip()]


def _uniform_flags(
    model_url: str | None, model_id: str | None, model_source: str | None, output_dir: str | None, ext: str | None
) -> Overrides:
    """The uniform flags as the overrides they are, applied before ``-O``."""
    engine = f"services.{EvalRequest.MAIN_SERVICE}.engine"
    model = {
        "url": (model_url, "--model-url"),
        "id": (model_id, "--model-id"),
        "source": (model_source, "--model-source"),
    }
    items = []
    if any(value for value, _ in model.values()):
        items.append(Override.at(f"{engine}.type", "api", label="--model-*"))
    items += [Override.at(f"{engine}.{key}", value, label=flag) for key, (value, flag) in model.items() if value]
    for path, value, flag in (("output_dir", output_dir, "--output-dir"), ("ext", ext, "--ext")):
        if value:
            items.append(Override.at(path, value, label=flag))
    return Overrides(items)


class _ServicesAsRun:
    """The ``services`` and ``workloads`` of a config as the run will see them once its ``-O``
    overrides are applied, read before validation, to tell whether the ``--model-*`` flags can
    apply. A node that is not what a config holds there (``services: null``, a service that is
    not a mapping) reads as empty: building the request then reports it, or an override repairs
    it, as it would without these flags."""

    MAIN = EvalRequest.MAIN_SERVICE

    def __init__(self, config: str | None, overrides: Overrides) -> None:
        data = EvalRequest.read_config(config)
        for item in overrides:
            # One at a time: a path that needs the one-backend form's workload, or a wrong one,
            # must not hide the services the others change. The build says which path is wrong.
            with suppress(OverrideError):
                data = Overrides([item]).apply(data)
        self.services = self._mapping(data.get("services"))
        workloads = data.get("workloads")
        self.workloads = [wl for wl in workloads if isinstance(wl, dict)] if isinstance(workloads, list) else []

    @staticmethod
    def _mapping(node: Any) -> dict[str, Any]:
        return node if isinstance(node, dict) else {}

    def main_engine_type(self) -> Any:
        """The ``type`` of the ``main`` service's engine; ``api``, the default, when it has none."""
        engine = self._mapping(self._mapping(self.services.get(self.MAIN)).get("engine"))
        return engine.get("type", "api")

    def services_used(self) -> list[str] | None:
        """The service each workload uses once the ``--model-*`` flags add ``main`` (a workload
        that names none uses the only service, or ``main`` when there is none); None when a
        workload's service cannot be told (several services and none named, or no workload: the build says so)."""
        if not self.workloads:
            return None  # the build says so: "No workloads specified"
        used = []
        for wl in self.workloads:
            name = wl.get("service")
            if name is None:
                if len(self.services) > 1:
                    return None
                name = next(iter(self.services), self.MAIN)
            used.append(str(name))
        return used


def _request(
    backend: str | None,
    *,
    config: str | None,
    tasks: str | None,
    model_url: str | None,
    model_id: str | None,
    model_source: str | None,
    output_dir: str | None,
    ext: str | None,
    override: tuple[str, ...],
) -> EvalRequest:
    """The request the flags describe: ``EvalRequest.for_backend`` for ``<backend> run``,
    ``EvalRequest.load`` for ``run``. A flag that would change nothing is an error, never
    ignored: ``--tasks`` without a backend, and ``--model-*`` when no workload uses the service
    they set or that service is not an ``api`` one."""
    if backend is None and tasks is not None:  # given, even as ''
        raise click.UsageError(
            f"--tasks applies to '{Command.of('<backend> run')}'. A config's workloads keep their own tasks; "
            "change them with -O 'workloads[id=<id>].tasks=[a, b]'."
        )
    typed = Overrides.parse(override)
    model = model_url or model_id or model_source
    main = EvalRequest.MAIN_SERVICE
    if model:
        # Before the request is built: the flags' service is checked against the config as the
        # overrides leave it, so a flag that cannot apply is a usage error, not the validation
        # error of the service it would have made.
        config_as_run = _ServicesAsRun(config, typed)
        kind = config_as_run.main_engine_type()
        if kind != "api":
            raise click.UsageError(
                f"--model-url / --model-id / --model-source describe an api service, but the config's "
                f"services.{main} is a {kind!r} engine. Set its fields with "
                f"-O 'services.{main}.engine.<field>=<value>'."
            )
        used = config_as_run.services_used() if backend is None else None
        if used is not None and main not in used:
            names = sorted(set(used))
            raise click.UsageError(
                f"--model-url / --model-id / --model-source set the service {main!r}, but no workload uses it "
                f"(they use {', '.join(names)}). Set that service's fields instead, e.g. "
                f"-O 'services.{names[0]}.engine.url=<url>'."
            )
    overrides = _uniform_flags(model_url, model_id, model_source, output_dir, ext) + typed
    if backend is None:
        return EvalRequest.load(config, overrides=overrides, source="cli")
    return EvalRequest.for_backend(
        backend, _split(tasks), config=config, service=main if model else None, overrides=overrides, source="cli"
    )


# Shared option decorators for the run verbs.
_NO_EMPTY = ("model_url", "model_id", "model_source", "output_dir", "ext")


def _run_options(f: Callable[..., None]) -> Callable[..., None]:
    opts = [
        click.option("--config", "-C", type=click.Path(exists=True), help="YAML config file."),
        click.option("--tasks", "-t", help="Comma-separated task list (single-backend sugar)."),
        click.option("--model-url", help="OpenAI-compatible served endpoint URL."),
        click.option("--model-id", help="Model identifier (HF repo / served model name)."),
        click.option("--model-source", help="Backend model type (e.g. lm-eval --model value)."),
        click.option("--output-dir", "-o", help="Output directory."),
        click.option("--ext", help="Path to a quark_ext/ custom-extension dir."),
        click.option("--dry-run", is_flag=True, help="Print resolved plan + native argv; don't run."),
        click.option("--backend-plugin", help="Load an external adapter 'module:Class'."),
        click.option(
            "--override",
            "-O",
            multiple=True,
            metavar="PATH=VALUE",
            help="Set any config field for this run, e.g. -O workloads.0.args.limit=10 or "
            "-O 'workloads[backend=lm-eval].args.num_fewshot=0'. The value is inline YAML. Repeatable.",
        ),
    ]
    for o in reversed(opts):
        f = o(f)
    return f


def _refuse_empty(options: dict[str, str | None]) -> None:
    """A flag given empty (``--model-url ''``) sets nothing, so the run would keep what the config
    says without a word: a usage error, like any flag that would change nothing."""
    for flag, value in options.items():
        if value is not None and not value.strip():
            raise click.UsageError(f"{flag} is empty, so it would change nothing: give it a value or leave it out.")


def _execute(backend: str | None, *, dry_run: bool, backend_plugin: str | None, **flags: Any) -> None:
    _refuse_empty(
        {
            "--backend-plugin": backend_plugin,
            **{f"--{name.replace('_', '-')}": flags[name] for name in _NO_EMPTY if name in flags},
        }
    )
    with _Console.attached():
        ev = Evaluator(plugins=[backend_plugin] if backend_plugin else [])
        if backend is None and ev.plugin_backends and flags["config"] is None:
            backend = ev.plugin_backends[0]  # `run --backend-plugin` without a config runs that backend
        request = _request(backend, **flags)
        _check_plugins_used(ev, request.backends())
        if dry_run:
            click.echo(ev.plan(request).commands())
            return
        result = ev.run(request)
    if result.failed:
        ids = ", ".join(str(run.id) for run in result.failed)
        click.echo(
            f"{_Console.prefix()}{len(result.failed)} of {len(result.runs)} workload(s) failed: {ids}; "
            f"their errors are under runs[] in {result.path}",
            err=True,
        )
        click.get_current_context().exit(ExitCode.FAILED)


def _check_plugins_used(ev: Evaluator, backends: Iterable[str]) -> None:
    """``--backend-plugin`` loads a backend for this command to use: one it does not use would be
    loaded for nothing, so it is an error."""
    unused = [name for name in ev.plugin_backends if name not in backends]
    if unused:
        raise click.UsageError(
            f"--backend-plugin loads the backend {unused[0]!r}, but this command runs "
            f"{', '.join(sorted(set(backends))) or 'nothing'}."
        )


class _Hosted:
    """A click command whose ``help`` and ``epilog`` may be functions that make the text: they are called when the
    help is shown, so the help names the command (``Command``) as it is then, however late a host set it."""

    _help: str | Callable[[], str] | None
    _epilog: str | Callable[[], str] | None

    @staticmethod
    def _text(value: str | Callable[[], str] | None) -> str | None:
        return value() if callable(value) else value

    @property
    def help(self) -> str | None:
        return self._text(self._help)

    @help.setter
    def help(self, value: str | Callable[[], str] | None) -> None:
        self._help = value

    @property
    def epilog(self) -> str | None:
        return self._text(self._epilog)

    @epilog.setter
    def epilog(self, value: str | Callable[[], str] | None) -> None:
        self._epilog = value


class _Command(_Hosted, click.Command):
    pass


# Dynamic ``quark-eval <backend> run`` — register a group per discovered backend.
class _BackendGroup(_Hosted, click.Group):
    def get_command(self, ctx: click.Context, name: str) -> click.Command | None:
        cmd = super().get_command(ctx, name)
        if cmd is not None:
            return cmd
        # Treat an unknown first token as a backend name → give it a `run` subcommand.
        backend = name

        @click.group(name=backend, help=f"Run evaluations on the '{backend}' backend.")
        def bg() -> None:
            pass

        @bg.command("info")
        @click.option("--json", "as_json", is_flag=True, help="Print it as JSON.")
        @click.option("--backend-plugin", help="Load an external adapter 'module:Class' first, as run does.")
        def _bg_info(as_json: bool, backend_plugin: str | None) -> None:
            """Show what the backend is: upstream, pinned and installed versions, requirements and its args."""
            _refuse_empty({"--backend-plugin": backend_plugin})
            with _Console.attached():
                ev = Evaluator(plugins=[backend_plugin] if backend_plugin else [])
                _check_plugins_used(ev, [backend])
                described = ev.backend(backend)
            click.echo(json.dumps(described.to_dict(), indent=2) if as_json else str(described))

        @bg.command("run", cls=_Command, epilog=ExitCode.describe)
        @_run_options
        def _bg_run(dry_run: bool, backend_plugin: str | None, **flags: Any) -> None:
            _execute(backend, dry_run=dry_run, backend_plugin=backend_plugin, **flags)

        return bg


@click.group("cli", cls=_BackendGroup, invoke_without_command=False, epilog=ExitCode.describe)
def cli() -> None:
    Host.current().configure_console()


# The help functions are set after the commands are made: click 8.0's decorators clean a ``help`` up as text when
# the command is defined, and a function there fails at import.
cli.help = lambda: f"{Command.name} — a backend-neutral evaluation broker."


@cli.command("ls", cls=_Command)
def ls_cmd() -> None:
    with _Console.attached():
        found = Evaluator().backends()
    width = max((len(d.name) for d in found), default=0)
    for d in found:
        click.echo(f"{d.name:<{width}}  {d.headline}".rstrip())


cast(_Command, ls_cmd).help = (
    lambda: f"List discovered backends, one line each; `{Command.of('<backend> info')}` tells more."
)


def _human(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB"):
        if value < 1024:
            return f"{value:.0f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def _rows(found: list[CachedVenv]) -> None:
    for e in found:
        click.echo(f"{e.status:<10} {e.backend:<10} {e.accelerator or '-':<5} {_human(e.size):>8}  {e.path}")


@click.group("envs")
def envs_group() -> None:
    """Inspect, build and clean the backends' cached virtualenvs."""


@envs_group.command("list")
def envs_list() -> None:
    """List the cached backend virtualenvs and what `envs clean` would remove."""
    with _Console.attached():
        ev = Evaluator()
        found = ev.environments()
    if not found:
        click.echo(f"no backend virtualenvs in {ev.cache.root}")
        return
    _rows(found)
    removable = [e for e in found if e.status in EnvStatus.removable()]
    click.echo(
        f"\n{len(found)} virtualenv(s), {_human(sum(e.size for e in found))}. `{Command.of('envs clean')}` removes "
        f"the {len(removable)} stale or incomplete one(s), {_human(sum(e.size for e in removable))}."
    )


@envs_group.command("clean")
@click.argument("backends", nargs=-1)
@click.option(
    "--all",
    "remove_all",
    is_flag=True,
    help="Also remove current virtualenvs (rebuilt on the next run) and those of backends not installed.",
)
@click.option("--force", "-f", is_flag=True, help="Remove without asking for confirmation (for scripts).")
def envs_clean(backends: tuple[str, ...], remove_all: bool, force: bool) -> None:
    """Remove stale and incomplete backend virtualenvs, only BACKENDS' if any are given.

    Lists what it will remove and asks first, on a terminal only: without one (piped input,
    CI), pass --force. A virtualenv being built is never removed.
    """
    with _Console.attached():
        ev = Evaluator()
        cached = ev.environments()  # measuring every venv is the slow part: once, for both uses
        known = set(ev.registry.available()) | {e.backend for e in cached}
        unknown = [name for name in backends if name not in known]
        if unknown:
            raise click.UsageError(
                f"no backend and no cached virtualenv named {', '.join(map(repr, unknown))}; "
                f"known: {', '.join(sorted(known)) or 'none'}."
            )
        doomed = ev.removable_environments(backends, everything=remove_all, environments=cached)
    if not doomed:
        click.echo("nothing to remove")
        return
    _rows(doomed)
    total = _human(sum(e.size for e in doomed))
    if not force:
        if not _interactive():
            raise click.UsageError("no terminal to confirm on; pass --force to remove without asking.")
        click.confirm(f"Remove {len(doomed)} virtualenv(s), {total}?", abort=True)
    report = ev.remove_environments(doomed)
    for e in report.skipped:
        click.echo(f"skipped {e.path}: a run started building it")
    click.echo(
        f"removed {len(report.removed)} virtualenv(s), {_human(report.size)}. Their packages stay "
        "in uv's cache; `uv cache prune` frees what no other environment uses."
    )


@envs_group.command("build")
@click.argument("backends", nargs=-1)
def envs_build(backends: tuple[str, ...]) -> None:
    """Build the virtualenvs of BACKENDS (every installed backend if none are given) for this
    machine's accelerator, as a run would, ahead of it: for container images and CI caches.
    An engine quark-eval launches (`vllm`) is built when named: its venv is about 20 GB."""
    with _Console.attached():
        built = Evaluator().prepare(backends)
    for name, python in built.items():
        click.echo(f"{name}: {python}")


def _interactive() -> bool:
    return sys.stdin.isatty()


@cli.command("run", cls=_Command, epilog=ExitCode.describe)
@_run_options
def run_top(dry_run: bool, backend_plugin: str | None, **flags: Any) -> None:
    """Run from a --config (may hold several workloads)."""
    _execute(None, dry_run=dry_run, backend_plugin=backend_plugin, **flags)


cli.add_command(envs_group, "envs")


if __name__ == "__main__":
    cli()
