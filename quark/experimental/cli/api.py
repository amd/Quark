#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Python API for quark-cli recipes: everything ``quark-cli <subcommand> <recipe>`` does, from Python.

The command line is a thin layer over this module (QUARK-681 D11): it turns flags into keyword
arguments, calls these functions, prints their answers and maps their exceptions to exit codes.
Use it from scripts, notebooks, tests and agent tools that want typed answers instead of text.

The steps, in the order a caller takes them:

1. **Find a recipe**: :py:func:`subcommands`, :py:func:`recipes`, :py:func:`describe` (``--describe``).
2. **Check a combination**: :py:func:`supported` (``--list-supported``), :py:func:`check` (``--check``).
3. **Plan**: :py:func:`plan` validates the request and says where it would run (``--dry-run``).
   Nothing is installed or run.
4. **Run**: :py:func:`run` prepares the environment (asking first when it must install) and runs the
   recipe; the answer is a :py:class:`~quark.experimental.cli.core.runner.RunResult`.

>>> from quark.experimental.cli import api as qcli
>>> "llama" in qcli.recipes("torch-llm-ptq")
True
>>> qcli.check("torch-llm-ptq", "llama", quant_scheme="fp8", kv_cache_dtype="fp8").ok
True
>>> import tempfile
>>> work = tempfile.mkdtemp()
>>> plan = qcli.plan(
...     "torch-llm-ptq", "llama", environment="current",
...     model_dir=work, output_dir=f"{work}/out", quant_scheme="fp8",
... )
>>> plan.environment.kind, plan.argv[:3]
('current', ('quark-cli', 'torch-llm-ptq', 'llama'))

``qcli.run(plan)`` would then quantize the checkpoint in ``model_dir``.

Keyword arguments are the recipe's ``Params`` field names (``--quant-scheme`` is
``quant_scheme=``). Nothing here prints or prompts: errors are exceptions from
:py:mod:`quark.experimental.cli.core.errors`, progress goes to the ``quark.cli`` logger and
the run directory (with what the installer and the recipe print: ``output.log``, unless
``run(output=...)`` says otherwise), and confirmation is the caller's (``yes=`` or a ``confirm``
callback). The module-level functions use one shared :py:class:`QuarkCLI`; build your own to choose
the registry, the cache directory or, in tests, fakes.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from quark.experimental.cli.core.environment import (
    CurrentInterpreter,
    Environment,
    EnvPlan,
    ExistingVenv,
    ManagedVenv,
    default_cache_root,
)
from quark.experimental.cli.core.errors import ConfirmationRequired, LockBusyError, QuarkCLIError
from quark.experimental.cli.core.host import HostProbe
from quark.experimental.cli.core.installer import Installer, UvInstaller
from quark.experimental.cli.core.lock import FileLock
from quark.experimental.cli.core.output import OutputMode, RunOutput
from quark.experimental.cli.core.params import Params, parse_params, parse_some_params, to_argv
from quark.experimental.cli.core.registry import LoadedRecipe, RecipeRegistry, default_registry
from quark.experimental.cli.core.runner import RunResult
from quark.experimental.cli.core.support_matrix import CheckResult

EnvironmentChoice = Literal["managed", "current"] | Path
"""Where :py:meth:`QuarkCLI.plan` runs a recipe: ``"managed"`` (the recipe's pinned venv, built from its
family's ``uv.lock``; ``quark-cli``'s default), ``"current"`` (this interpreter as it is,
``--no-venv``) or the path of a venv the user prepared (``--venv PATH``)."""


@dataclass(frozen=True)
class Plan:
    """A validated, allowed request and the environment it will run in.

    Returned by :py:meth:`QuarkCLI.plan` and passed to :py:meth:`QuarkCLI.run`. Building one never creates
    a venv or runs anything; :py:meth:`to_dict` is what ``--dry-run --format json`` prints under
    ``data``, and the run directory keeps it as ``plan.json``, so a caller can show what it approves
    and later check that it ran.
    """

    subcommand: str
    """The subcommand, e.g. ``"torch-llm-ptq"``."""
    recipe: str
    """The recipe, e.g. ``"llama"``."""
    params: Params
    """The validated parameters, defaults filled in (an instance of the recipe's ``Params``)."""
    environment: EnvPlan
    """Where the recipe will run and whether that needs installing first (``needs_confirmation``)."""
    argv: tuple[str, ...]
    """The equivalent command line; empty when flags cannot express the values (e.g. ``None`` over a
    non-``None`` default, which only the Python API can give)."""
    _loaded: LoadedRecipe = field(repr=False, compare=False)
    _env: Environment = field(repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """The plan as JSON-serializable data: ``subcommand``, ``recipe``, ``params``,
        ``environment`` and ``argv``."""
        return {
            "subcommand": self.subcommand,
            "recipe": self.recipe,
            "params": self.params.model_dump(mode="json"),
            "environment": self.environment.to_dict(),
            "argv": list(self.argv),
        }


class QuarkCLI:
    """The service behind the module-level functions and the command line.

    The module-level functions (:py:func:`plan`, :py:func:`run`, ...) and ``quark-cli`` itself use one
    shared instance with the defaults. Build your own to choose where recipes come from
    (``registry``), where venvs and logs go (``cache_root``), or, in tests, to replace the host
    probe and the installer so nothing is detected or installed.

    :param registry: where recipes are found; default: Quark's own (``subcommands/``) and the
        commands of its agent skills (``quark-cli skill``).
    :param probe: facts about this machine (accelerator, uv, the installed amd-quark).
    :param installer: what builds a managed venv; default: uv.
    :param cache_root: where managed venvs and run logs go; default: ``~/.cache/quark-cli``
        (``%LOCALAPPDATA%\\quark-cli`` on Windows, ``QUARK_CLI_CACHE`` overrides both).
    :param lock_timeout: seconds to wait for another process building the same venv.

    >>> import tempfile
    >>> service = QuarkCLI(cache_root=tempfile.mkdtemp())
    >>> service.subcommands()
    ['skill', 'torch-llm-ptq']
    """

    def __init__(
        self,
        registry: RecipeRegistry | None = None,
        probe: HostProbe | None = None,
        installer: Installer | None = None,
        cache_root: Path | None = None,
        lock_timeout: float = 3600.0,
    ) -> None:
        self.registry = registry or default_registry()
        self.lock_timeout = lock_timeout
        self.probe = probe or HostProbe()
        self._installer = installer
        self.cache_root = cache_root or default_cache_root()

    def subcommands(self) -> list[str]:
        """The subcommands that have recipes, sorted."""
        return self.registry.subcommands()

    def recipes(self, subcommand: str) -> list[str]:
        """The recipes of ``subcommand``, sorted; ``[]`` for an unknown one."""
        return self.registry.recipes(subcommand)

    def describe(self, subcommand: str, recipe: str) -> dict[str, Any]:
        """What ``--describe`` prints: the recipe's summary, the JSON Schema of its parameters,
        its allowlist, examples and the models it was validated on.

        >>> d = QuarkCLI().describe("torch-llm-ptq", "llama")
        >>> d["name"], sorted(d["params_schema"]["required"])
        ('llama', ['model_dir', 'output_dir', 'quant_scheme'])
        """
        return {"subcommand": subcommand, **self.registry.load(subcommand, recipe).recipe.describe()}

    def supported(self, subcommand: str, recipe: str) -> list[dict[str, Any]]:
        """The allowlist (``--list-supported``): one dict per supported combination.

        >>> {"quant_scheme": "fp8", "algo": None, "kv_cache_dtype": "fp8"} in QuarkCLI().supported(
        ...     "torch-llm-ptq", "llama")
        True
        """
        return self.registry.load(subcommand, recipe).recipe.support.rows

    def check(self, subcommand: str, recipe: str, **values: Any) -> CheckResult:
        """Is this combination allowed? Only the support-matrix columns matter; missing ones
        take the ``Params`` defaults. The given values are validated as :py:meth:`plan` would
        (``"false"`` is ``False``), so an invalid one raises ``ValidationError``; an unsupported
        combination never raises.

        >>> result = QuarkCLI().check("torch-llm-ptq", "llama", quant_scheme="nvfp4", algo="awq")
        >>> result.ok, result.near_matches[0]
        (False, {'quant_scheme': 'nvfp4', 'algo': None, 'kv_cache_dtype': None})
        """
        loaded = self.registry.load(subcommand, recipe)
        fields = loaded.recipe.params.model_fields
        defaults = {  # a factory that needs the other fields' values cannot give a default here
            k: f.get_default(call_default_factory=True)
            for k, f in fields.items()
            if not f.is_required() and not getattr(f, "default_factory_takes_validated_data", False)
        }
        return loaded.recipe.support.check({**defaults, **parse_some_params(loaded.recipe.params, values)})

    def plan(self, subcommand: str, recipe: str, *, environment: EnvironmentChoice = "managed", **values: Any) -> Plan:
        """Validate ``values``, the allowlist and the recipe's own checks (its ``validate``), and
        describe the environment. Raises ``ValidationError`` (2) or ``UnsupportedError`` (3).
        Installs and runs nothing; see the module's example.

        :param environment: where to run, see :py:data:`EnvironmentChoice`.
        :param values: the recipe's parameters, by field name.
        """
        loaded = self.registry.load(subcommand, recipe)
        params = parse_params(loaded.recipe.params, values)
        # The answer --check gives for this request's supported-combination columns: what check()
        # calls unsupported, plan() refuses (exit 3, with the same near matches).
        self.check(
            subcommand, recipe, **{k: getattr(params, k) for k in loaded.recipe.support.keys}
        ).raise_if_unsupported()
        if loaded.recipe.validate is not None:
            loaded.recipe.validate(params)
        env = self._environment(loaded, environment)
        env_plan = env.plan()
        if not env_plan.in_process:
            _ = loaded.import_root  # raises when its import root would shadow the venv's packages
        try:
            argv: tuple[str, ...] = ("quark-cli", subcommand, recipe, *to_argv(params, values))
        except ValueError:  # a value only the Python API can give (e.g. None over a default)
            argv = ()
        if argv and env_plan.kind != "managed":  # so the command runs where the plan says
            argv += ("--no-venv",) if env_plan.kind == "current" else ("--venv", str(env_plan.venv_dir))
        return Plan(subcommand, recipe, params, env_plan, argv, loaded, env)

    def run(
        self,
        plan: Plan,
        *,
        yes: bool = False,
        confirm: Callable[[Plan], bool] | None = None,
        output: OutputMode = "log",
    ) -> RunResult:
        """Prepare the environment and run. Raises ``ConfirmationRequired`` (4) when packages must
        be installed and neither ``yes`` nor ``confirm`` approved it; that is decided again when
        the environment is prepared, so a venv removed since the plan is never rebuilt unasked.
        ``output`` is where the installer's and the recipe's own output goes: ``log``
        (``output.log`` in the run directory), ``stderr`` or ``inherit``. Recipe failures are
        returned in the :py:class:`RunResult` (call ``raise_for_status()`` to raise them).

        :param plan: from :py:meth:`plan`.
        :param yes: approve installing the environment (``--yes``).
        :param confirm: asked with the plan when the environment must be installed; returns
            whether to go ahead. The CLI asks on the terminal this way.
        :param output: ``log``, ``stderr`` or ``inherit``, see above.
        """
        answers: list[bool] = []

        def approve() -> None:
            if not answers:  # ask once, however many times approval is needed
                answers.append(yes or bool(confirm is not None and confirm(plan)))
            if not answers[0]:
                raise ConfirmationRequired(
                    "Installing the recipe environment needs approval: re-run with --yes (yes=True).",
                    plan=plan.to_dict(),
                )

        if plan._env.plan().needs_confirmation:  # now, not when planned: another run may have built it since
            approve()  # before anything is written; asked again under the environment's lock if still needed
        with ExitStack() as stack:
            output_dir = getattr(plan.params, "output_dir", None)
            if output_dir is not None:
                stack.push(self._output_lock(Path(output_dir)))  # already acquired; released on exit
            run_dir = self._run_dir(plan)
            plan_json = json.dumps(plan.to_dict(), indent=2, default=str) + "\n"
            (run_dir / "plan.json").write_text(plan_json, encoding="utf-8")
            out = stack.enter_context(RunOutput(output, run_dir / "output.log"))
            installer = self._installer or UvInstaller(lambda: self.probe.uv, out)
            python = stack.enter_context(plan._env.session(installer, approve))
            return plan._env.runner(python, out).run(plan._loaded, plan.params, run_dir)

    @staticmethod
    def _output_lock(output_dir: Path) -> FileLock:
        """Fail at once if another run is writing to the same output directory."""
        lock = FileLock(output_dir / ".quark-cli" / "output.lock", timeout=0)
        try:
            return lock.__enter__()
        except LockBusyError as e:
            holder = e.details.get("holder") or {}
            who = f" (pid {holder['pid']} on {holder['host']})" if holder else ""
            raise QuarkCLIError(
                f"Another quark-cli run{who} is writing to {output_dir}. Wait for it or use another output directory.",
                holder=holder,
            ) from None

    def _environment(self, loaded: LoadedRecipe, choice: EnvironmentChoice) -> Environment:
        if choice == "current":
            return CurrentInterpreter(self.probe)
        if choice == "managed":
            return ManagedVenv(
                self.cache_root,
                loaded.subcommand,
                loaded.project,
                loaded.recipe.extras,
                self.probe,
                self.lock_timeout,
            )
        return ExistingVenv(Path(choice), self.probe)

    def _run_dir(self, plan: Plan) -> Path:
        """A new directory per run; ``exist_ok=False`` guarantees two runs never share one."""
        output_dir = getattr(plan.params, "output_dir", None)
        base = Path(output_dir) / ".quark-cli" if output_dir else self.cache_root / "runs" / plan.subcommand
        run_dir = base / f"{plan.recipe}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        run_dir.mkdir(parents=True, exist_ok=False)
        return run_dir


_default: QuarkCLI | None = None


def _api() -> QuarkCLI:
    global _default
    if _default is None:
        _default = QuarkCLI()
    return _default


def subcommands() -> list[str]:
    """The subcommands that have recipes. See :py:meth:`QuarkCLI.subcommands`."""
    return _api().subcommands()


def recipes(subcommand: str) -> list[str]:
    """The recipes of a subcommand (``quark-cli <subcommand> --help``). See :py:meth:`QuarkCLI.recipes`."""
    return _api().recipes(subcommand)


def describe(subcommand: str, recipe: str) -> dict[str, Any]:
    """``--describe``. See :py:meth:`QuarkCLI.describe`."""
    return _api().describe(subcommand, recipe)


def supported(subcommand: str, recipe: str) -> list[dict[str, Any]]:
    """``--list-supported``. See :py:meth:`QuarkCLI.supported`."""
    return _api().supported(subcommand, recipe)


def check(subcommand: str, recipe: str, **values: Any) -> CheckResult:
    """``--check``. See :py:meth:`QuarkCLI.check`."""
    return _api().check(subcommand, recipe, **values)


def plan(subcommand: str, recipe: str, *, environment: EnvironmentChoice = "managed", **values: Any) -> Plan:
    """``--dry-run``. See :py:meth:`QuarkCLI.plan`."""
    return _api().plan(subcommand, recipe, environment=environment, **values)


def run(
    plan: Plan, *, yes: bool = False, confirm: Callable[[Plan], bool] | None = None, output: OutputMode = "log"
) -> RunResult:
    """Run a plan. See :py:meth:`QuarkCLI.run`."""
    return _api().run(plan, yes=yes, confirm=confirm, output=output)
