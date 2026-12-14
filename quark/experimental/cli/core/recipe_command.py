#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""CLI adapter for recipe subcommands: flags in, API call, presenter out (QUARK-681 D7).

A subcommand's ``command.py`` is a few lines::

    class TorchLLMPTQCommand(RecipeCommand):
        name = "torch-llm-ptq"
        help = "PyTorch LLM post-training quantization"
        legacy = "quark.experimental.cli.torch_llm_ptq:TorchLLM_PTQ_CLI"

All orchestration lives in :py:mod:`quark.experimental.cli.api`; this class only builds the
nested recipe parsers, maps flags to API calls, renders results (text or ``--format
json``) and maps errors to exit codes. Framework flags use ``_qcli_`` destinations, and
``core/recipe.py`` reserves their names, so a recipe field can never take one.

>>> from quark.experimental.cli.main import main
>>> main(["torch-llm-ptq", "llama", "--quant-scheme", "fp8", "--check", "--format", "json"])
{"schema_version": 1, "kind": "check", "data": {"ok": true, ...}}
"""

from __future__ import annotations

import argparse
import os
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from quark.experimental.cli import api
from quark.experimental.cli.base_cli import BaseQuarkCLICommand
from quark.experimental.cli.core.environment import default_cache_root
from quark.experimental.cli.core.errors import EXIT_INTERRUPTED, QuarkCLIError, UnsupportedError, ValidationError
from quark.experimental.cli.core.output import OutputMode
from quark.experimental.cli.core.params import Params, add_arguments, parse_params, values_from_namespace
from quark.experimental.cli.core.presenters import Presenter, TextPresenter, presenter_for
from quark.experimental.cli.core.prompts import confirm, interactive
from quark.experimental.cli.core.recipe import Recipe
from quark.experimental.cli.core.validation import QuarkArgumentParser


def _epilog(recipe: Recipe[Any]) -> str | None:
    parts = []
    if recipe.examples:
        parts.append("examples:\n" + "\n".join(f"  {e}" for e in recipe.examples))
    if recipe.validated_on:
        parts.append("validated on: " + ", ".join(recipe.validated_on))
    return "\n\n".join(parts) or None


def _add_framework_flags(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("quark-cli options")
    where = group.add_mutually_exclusive_group()
    where.add_argument(
        "--venv", dest="_qcli_venv", type=Path, metavar="PATH", help="run in this venv as it is; installs nothing"
    )
    where.add_argument(
        "--no-venv", dest="_qcli_no_venv", action="store_true", help="run in the current interpreter; installs nothing"
    )
    group.add_argument("--dry-run", dest="_qcli_dry_run", action="store_true", help="print the plan; install nothing")
    group.add_argument("-y", "--yes", dest="_qcli_yes", action="store_true", help="approve installing the environment")
    group.add_argument("--list-supported", dest="_qcli_list_supported", action="store_true", help="print the allowlist")
    group.add_argument("--check", dest="_qcli_check", action="store_true", help="check the combination; exit 0 or 3")
    group.add_argument("--describe", dest="_qcli_describe", action="store_true", help="print the recipe description")
    group.add_argument("--format", dest="_qcli_format", choices=("text", "json"), default="text", help="output format")
    group.add_argument("--debug", dest="_qcli_debug", action="store_true", help="show full tracebacks")


def _environment(args: argparse.Namespace) -> api.EnvironmentChoice:
    return "current" if args._qcli_no_venv else args._qcli_venv if args._qcli_venv else "managed"


@dataclass(frozen=True)
class RecipeRequest:
    """A ``quark-cli <subcommand> <recipe> ...`` command line as quark-cli reads it, without running it
    (:py:meth:`RecipeCommand.parse_request`): for a tool that checks a recorded command."""

    recipe: str
    """The recipe's name."""
    params: Params
    """The validated parameters: the last of a repeated flag, an abbreviated flag and the defaults
    count as they do when the command runs."""
    environment: api.EnvironmentChoice
    """Where it would run: ``managed``, ``current`` (``--no-venv``) or a venv path (``--venv``)."""


class RecipeCommand(BaseQuarkCLICommand):
    """Base class of a subcommand made of recipes (``quark-cli torch-llm-ptq <recipe> ...``).

    ``main.py`` registers each subclass; :py:meth:`register_subcommand` gives the subcommand one
    parser per recipe, with the recipe's ``Params`` flags and the quark-cli options (``--dry-run``,
    ``--check``, ``--format``, ...), and :py:meth:`run` calls :py:mod:`~quark.experimental.cli.api` and
    prints its answer. A subclass only names itself (see the module's example).
    """

    name: ClassVar[str]
    """The subcommand, e.g. ``"torch-llm-ptq"``; its recipes live in ``subcommands/<name with _>/``."""
    help: ClassVar[str]
    """One line for ``quark-cli --help``."""
    legacy: ClassVar[str | None] = None
    """``module:Class`` of the flat command that still serves the models without a recipe, if any:
    ``quark-cli <subcommand> --<flag> ...`` runs it. Deleted once every model has a recipe."""

    def __init__(
        self, parser: argparse.ArgumentParser, args: argparse.Namespace, unknown_args: list[str] | None = None
    ) -> None:
        # A recipe that cannot be loaded has no flags: its load error, not its flags, is the one to report.
        super().__init__(parser, args, None if getattr(args, "_qcli_unloadable", False) else unknown_args)

    @classmethod
    def service(cls) -> api.QuarkCLI:
        """The API service the command calls; tests override it to use fixture recipes."""
        return api._api()

    # Migration only: what follows serves the family's flat command (``legacy``) while its models move
    # to recipes, and is deleted with it.
    migrated: ClassVar[dict[str, str]] = {}
    """The checkpoint ``model_type`` values the flat command no longer takes, each with the recipe
    that quantizes them: a model has one path, the flat command until its recipe exists, then the
    recipe."""

    @classmethod
    def flat_model_type(cls, flat_args: argparse.Namespace) -> str | None:
        """The checkpoint ``model_type`` the flat command's parsed arguments name, or ``None`` when
        the family cannot tell (the default). A family with ``migrated`` model types overrides it."""
        return None

    @classmethod
    def refuse_flat(cls, argv: Sequence[str], flat: type[BaseQuarkCLICommand]) -> None:
        """One path per model: raise ``UnsupportedError`` (3) when ``argv`` would run the flat command
        ``flat`` on a model type that ``migrated`` sends to a recipe.

        ``argv`` is read with ``flat``'s own parser, so this sees what the flat command would run: the
        last of a repeated option, an abbreviated one. Help is never refused, nor arguments the flat
        command would reject (it reports them), nor a model whose type cannot be read.
        """
        if {"-h", "--help"} & set(argv):
            return
        parser = QuarkArgumentParser(prog=f"quark-cli {cls.name}", add_help=False)
        flat.register_subcommand(parser)
        try:
            flat_args, _ = parser.parse_known_args(list(argv))
        except ValidationError:
            return
        model_type = cls.flat_model_type(flat_args)
        if model_type in cls.migrated:
            name = cls.migrated[model_type]
            raise UnsupportedError(
                f"'{model_type}' checkpoints are quantized by the '{name}' recipe: "
                f"run 'quark-cli {cls.name} {name} --help' for its flags (kebab-case, e.g. --model-dir)."
            )

    @classmethod
    def parse_request(cls, argv: Sequence[str]) -> RecipeRequest:
        """What ``quark-cli <subcommand> <argv>`` would run, read with the parsers it runs with. Raises
        ``ValidationError`` (2) for arguments it would reject, as the command would.

        >>> from quark.experimental.cli.subcommands.torch_llm_ptq.command import TorchLLMPTQCommand
        >>> request = TorchLLMPTQCommand.parse_request(
        ...     ["llama", "--model-dir", "m", "--output-dir", "o", "--quant-scheme", "fp8", "--no-eval", "--no-venv"]
        ... )
        >>> request.recipe, request.params.evaluate, request.params.num_calib_data, request.environment
        ('llama', False, 512, 'current')
        """
        parser = QuarkArgumentParser(prog=f"quark-cli {cls.name}", add_help=False)
        cls.register_subcommand(parser)
        args = parser.parse_args(list(argv))
        if not getattr(args, "recipe", None):
            raise ValidationError(f"Choose a recipe: {', '.join(cls.service().recipes(cls.name)) or 'none available'}.")
        recipe = cls.service().registry.load(cls.name, args.recipe).recipe
        return RecipeRequest(
            args.recipe, parse_params(recipe.params, values_from_namespace(args, recipe.params)), _environment(args)
        )

    @classmethod
    def register_subcommand(cls, parser: argparse.ArgumentParser) -> None:  # type: ignore[override]
        """Give ``parser`` one sub-parser per recipe, with the recipe's flags and the quark-cli
        options. A recipe that cannot be loaded is still listed, with the reason."""
        service = cls.service()
        parser.set_defaults(func=cls)
        recipes = parser.add_subparsers(
            dest="recipe", metavar="<recipe>", title="recipes", parser_class=QuarkArgumentParser
        )
        for name in service.recipes(cls.name):
            try:
                recipe = service.registry.load(cls.name, name).recipe
            except QuarkCLIError as e:
                # One broken recipe must not take its family down: it is listed, and selecting it reports why.
                broken = recipes.add_parser(name, help=f"(cannot be loaded: {e.user_message})")
                broken.set_defaults(_qcli_unloadable=True)
                _add_framework_flags(broken)
                continue
            sub = recipes.add_parser(
                name,
                help=recipe.summary,
                description=recipe.summary,
                epilog=_epilog(recipe),
                formatter_class=argparse.RawDescriptionHelpFormatter,
            )
            add_arguments(sub, recipe.params)
            _add_framework_flags(sub)

    def run(self) -> None:
        """Answer the parsed command through the API and print it; exit with the answer's code."""
        presenter = presenter_for(getattr(self.args, "_qcli_format", "text"))
        try:
            code = self._dispatch(presenter)
        except QuarkCLIError as e:
            presenter.error(e)
            code = e.exit_code
        except KeyboardInterrupt:
            presenter.error(QuarkCLIError("Aborted."))
            code = EXIT_INTERRUPTED
        except Exception as e:
            if getattr(self.args, "_qcli_debug", False):
                raise
            # One file per process, so concurrent failures never overwrite each other's traceback.
            log = default_cache_root() / "errors" / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(traceback.format_exc(), encoding="utf-8")
            presenter.error(QuarkCLIError(f"Unexpected error: {type(e).__name__}: {e}\nTraceback saved to {log}."))
            code = 1
        if code:
            raise SystemExit(code)

    def _dispatch(self, presenter: Presenter) -> int:
        args, service = self.args, self.service()
        if not getattr(args, "recipe", None):
            raise ValidationError(f"Choose a recipe: {', '.join(service.recipes(self.name)) or 'none available'}.")
        loaded = service.registry.load(self.name, args.recipe)
        values = values_from_namespace(args, loaded.recipe.params)

        if args._qcli_describe:
            presenter.show("describe", service.describe(self.name, args.recipe))
            return 0
        if args._qcli_list_supported:
            presenter.show("supported", service.supported(self.name, args.recipe))
            return 0
        if args._qcli_check:
            checked = service.check(self.name, args.recipe, **values)
            presenter.show("check", {**checked.to_dict(), "message": checked.message()})
            return 0 if checked.ok else UnsupportedError.exit_code

        plan = service.plan(self.name, args.recipe, environment=_environment(args), **values)
        if args._qcli_dry_run:
            presenter.show("plan", plan.to_dict())
            return 0

        ask = None
        if isinstance(presenter, TextPresenter) and interactive():

            def ask(p: api.Plan) -> bool:
                env = p.environment
                return confirm(
                    f"Install into {env.venv_dir}?\n  locked packages: {env.project}/uv.lock, extras {', '.join(env.extras)}"
                    f" ({env.accelerator})\n  amd-quark: {' '.join(env.quark)}\nProceed?"
                )

        # A JSON result must be the only thing on stdout: uv and the recipe print to stderr then.
        output: OutputMode = "inherit" if isinstance(presenter, TextPresenter) else "stderr"
        result = service.run(plan, yes=args._qcli_yes, confirm=ask, output=output)
        presenter.show("result", result.to_dict())
        return result.exit_code
