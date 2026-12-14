#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""
========================================================
quark-cli - AMD Quark Command Line Interface
========================================================

SYNOPSIS
    quark-cli [SUBCOMMAND] [ARGUMENTS ...] ...
    quark-cli onnx-ptq [ARGUMENTS ...] ...
    quark-cli torch-ptq [ARGUMENTS ...] ...
    quark-cli shapeshifter [ARGUMENTS ...] ...
    quark-cli onnx-adapter [ARGUMENTS ...] ...  (deprecated alias for shapeshifter)

DESCRIPTION
    quark-cli is the main command-line interface to the AMD Quark quantizer.
    List available subcommands with:

    quark-cli -h

    Subcommands are followed by arguments that specify configuration options for a particular quantization recipe.
    Moving the help option, -h, after the subcommand lists available arguments for each subcommand. e.g.

    quark-cli torch-llm-ptq -h    Help menu for torch-llm-ptq subcommand.

    Recipe suggestion for different models may be found in Quark's documentation at https://quark.docs.amd.com/.

REQUIREMENTS
    AMD Quark must already be installed in a Python environment.

    pip3 install amd-quark

    This requires installation of PyTorch for either CPU and GPU.
    See https://quark.docs.amd.com/ for detailed Quark installation instructions.

    Additionally, Quark-CLI has its own dependencies. From a local copy of Quark:

    pip install amd-quark[cli]

EXAMPLES
    Replace with input and output directories of your choice:

    MODEL_DIR=dev/models/Llama-3.1-8b/
    OUTPUT_DIR=dev/models_output/

    MX Quantization:

    quark-cli torch-llm-ptq --model_dir $MODEL_DIR --output_dir $OUTPUT_DIR --quant_scheme w_mxfp8 --num_calib_data 32 --group_size 32
"""

# Note that this file doesn't have a dash in its name because it needs to be easily importable as a module.
# The dash is retained in the name of the command however, to align with popular tools' name convention.

from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from quark.experimental.cli.base_cli import BaseQuarkCLICommand
from quark.experimental.cli.core.errors import EXIT_INTERRUPTED, QuarkCLIError
from quark.experimental.cli.core.host import Host
from quark.experimental.cli.core.presenters import presenter_for
from quark.experimental.cli.core.validation import QuarkArgumentParser


@dataclass(frozen=True)
class _Command:
    """A subcommand registered by name. Its module is imported only when it is selected, so
    ``quark-cli --help`` and unrelated subcommands never need another subcommand's packages."""

    name: str
    help: str
    target: str  # "module:Class"
    needs_backends: bool = True
    """Whether the command imports torch and onnxruntime, which installing amd-quark does not bring in."""

    def load(self) -> type[BaseQuarkCLICommand]:
        if self.needs_backends:
            _require_backends()
        return _import_class(self.target, self.name)


def _require_backends() -> None:
    """Stop with a clear message when torch or onnxruntime, which installing amd-quark does not bring in, is missing."""
    if missing := [name for name in ("torch", "onnxruntime") if importlib.util.find_spec(name) is None]:
        sys.exit(
            f"quark-cli needs {' and '.join(missing)}, which must be installed separately. "
            "See https://quark.docs.amd.com/ for the installation instructions."
        )


class MissingPackagesError(QuarkCLIError, ImportError):
    """A subcommand's packages are not installed: one line and exit 1 from quark-cli, and still an
    ``ImportError`` for code that builds the whole parser with ``get_cli_parser()``, as before."""


def _import_class(target: str, name: str) -> type[BaseQuarkCLICommand]:
    module_name, _, attr = target.partition(":")
    try:
        cls = getattr(importlib.import_module(module_name), attr)
    except ImportError as e:
        missing = f" ('{e.name}')" if e.name else ""
        raise MissingPackagesError(
            f"'quark-cli {name}' needs packages that are not installed{missing}: {e}.\n"
            "Install them with `pip install amd-quark[cli]`."
        ) from e
    assert isinstance(cls, type) and issubclass(cls, BaseQuarkCLICommand)
    return cls


_LEGACY_SHAPESHIFTER = "quark.experimental.cli.shapeshifter:Shapeshifter_CLI"

# quark-eval needs neither torch nor onnxruntime, so `quark-cli eval` runs with only the `eval` extra installed.
_EVAL = _Command(
    "eval",
    "Evaluate models on benchmarks (quark-eval)",
    "quark.experimental.cli.quark_eval:QuarkEval_CLI",
    needs_backends=False,
)

# Static registration, as in the original design: one entry per subcommand. Recipe
# subcommands (subclasses of core.recipe_command.RecipeCommand) are listed here too.
COMMANDS: tuple[_Command, ...] = (
    _Command(
        "onnx-ptq", "ONNX workflow Post-Training Quantization", "quark.experimental.cli.quark_onnx.onnx_ptq:OnnxPTQ_CLI"
    ),
    _Command(
        "onnx-autosearch",
        "Automatically sample config space to quantize ONNX models",
        "quark.experimental.cli.quark_onnx.onnx_ptq_autosearch:OnnxAutoSearch_CLI",
    ),
    _Command("export-onnx", "Create ONNX model", "quark.experimental.cli.quark_onnx.export_onnx:ExportONNX_CLI"),
    _Command(
        "export-oga", "Create AWQ-quantized ONNX model", "quark.experimental.cli.quark_onnx.export_oga:ExportOGA_CLI"
    ),
    _Command(
        "onnx-validate",
        "Test the accuracy of the ONNX model",
        "quark.experimental.cli.quark_onnx.onnx_validate:ONNXValidate_CLI",
    ),
    _Command(
        "onnx-prepare-data",
        "Prepare data for ONNX model",
        "quark.experimental.cli.quark_onnx.onnx_prepare_data:ONNXPrepareData_CLI",
    ),
    _Command(
        "torch-llm-ptq",
        "PyTorch LLM Post-Training Quantization",
        "quark.experimental.cli.subcommands.torch_llm_ptq.command:TorchLLMPTQCommand",
        needs_backends=False,  # its recipes run in their own environment; the flat form checks for them itself
    ),
    _Command(
        "torch-mixed-precision",
        "Experimental PyTorch mixed-precision planning",
        "quark.experimental.torch.mixed_precision_planner.cli:MixedPrecisionPlannerCLI",
    ),
    _Command(
        "gguf-to-safetensors",
        "Convert a GGUF checkpoint to a Safetensors Hugging Face model",
        "quark.experimental.cli.gguf_to_safetensors:GgufToSafetensors_CLI",
    ),
    _Command("shapeshifter", "Shapeshifter workflows", _LEGACY_SHAPESHIFTER),
    _Command(
        "skill",
        "Run the commands that Quark's agent skills ship",
        "quark.experimental.cli.subcommands.skill.command:SkillCommand",
        needs_backends=False,  # a skill's command runs in its own environment and declares what it needs
    ),
    # Backward compatibility alias: onnx-adapter -> shapeshifter
    _Command("onnx-adapter", "ONNX Adapter workflows (deprecated alias for shapeshifter)", _LEGACY_SHAPESHIFTER),
    _EVAL,
)


def _selected(argv: Sequence[str]) -> tuple[str | None, list[str]]:
    """The subcommand token and the arguments after it (the top level only has -h)."""
    for i, token in enumerate(argv):
        if not token.startswith("-"):
            return token, list(argv[i + 1 :])
    return None, []


def _resolve(command: _Command, rest: Sequence[str]) -> type[BaseQuarkCLICommand]:
    """Load the selected command. A recipe subcommand whose arguments start with a flag runs its
    flat command (``torch-llm-ptq --model_dir ...``), which serves only the models that have no
    recipe yet: one whose recipe exists is refused (exit 3) and pointed to it. A first word that is
    not one of its recipes is a mistyped recipe name: a ``ValidationError`` (exit 2) that names the
    close ones, not the flat command."""
    from quark.experimental.cli.core.recipe_command import RecipeCommand

    cls = command.load()
    if issubclass(cls, RecipeCommand) and cls.legacy:
        token = rest[0] if rest else None
        if token is None or token in ("-h", "--help") or token in cls.service().recipes(cls.name):
            return cls
        if not token.startswith("-"):
            cls.service().registry.load(cls.name, token)  # raises: unknown recipe, did you mean ...
        flat = _legacy(cls.legacy, command.name)
        cls.refuse_flat(rest, flat)  # a model whose recipe exists has no flat path
        return flat
    return cls


def _legacy(target: str, name: str) -> type[BaseQuarkCLICommand]:
    """A recipe subcommand's flat command, which imports torch and onnxruntime like the other flat commands."""
    _require_backends()
    return _import_class(target, name)


def get_cli_parser(raw_args: Sequence[str] | None = None) -> argparse.ArgumentParser:
    """Build the top-level parser.

    With ``raw_args`` only the selected subcommand is imported (what :py:func:`main` uses);
    without it every subcommand is loaded, as before.
    """
    # A usage error, an unknown flag included, raises ValidationError: one line, or one JSON object with --format json.
    parser = QuarkArgumentParser(prog="quark-cli", description="AMD Quark Model Optimizer CLI")
    subparsers = parser.add_subparsers(
        required=True,
        title="subcommands",
        description="Available Quark CLI commands",
        help="-h after command for additional help",
    )
    selected, rest = _selected(raw_args) if raw_args is not None else (None, [])
    for command in COMMANDS:
        # add_help=False: `eval -h` is quark-eval's own help, not argparse's.
        sub = subparsers.add_parser(command.name, help=command.help, add_help=command is not _EVAL)
        if raw_args is None or command.name == selected:
            cls = _resolve(command, rest) if raw_args is not None else command.load()
            cls.register_subcommand(sub)
            sub.set_defaults(func=cls)
    return parser


def _requested_format(argv: Sequence[str]) -> str:
    """``--format``'s value, for errors raised before a command has parsed it (a bad flag)."""
    for i, token in enumerate(argv):
        if token == "--format" and i + 1 < len(argv):
            return argv[i + 1]
        if token.startswith("--format="):
            return token.split("=", 1)[1]
    return "text"


def main(raw_args: list[str] | None = None) -> None:
    """
    The entry-point to the Quark CLI. This function globally captures a list of user-provided command-line arguments,
    and feeds those forward into the appropriate subcommand's parser.
    """
    argv = list(sys.argv[1:] if raw_args is None else raw_args)
    Host.current().configure_console()
    try:
        # quark-eval has its own parser, which gets everything after `eval` as typed: argparse would take a
        # leading option (`eval -h`) for its own. The subparser in get_cli_parser() only lists it in `quark-cli -h`.
        if argv[:1] == [_EVAL.name]:
            _EVAL.load()(argparse.ArgumentParser(prog="quark-cli"), argparse.Namespace(eval_args=argv[1:])).run()
            return
        parser = get_cli_parser(argv)
        args, unknown_args = parser.parse_known_args(argv)
        args.func(parser, args, unknown_args).run()
    except QuarkCLIError as e:
        presenter_for(_requested_format(argv)).error(e)
        raise SystemExit(e.exit_code) from None
    except KeyboardInterrupt:
        presenter_for(_requested_format(argv)).error(QuarkCLIError("Aborted."))
        raise SystemExit(EXIT_INTERRUPTED) from None


if __name__ == "__main__":
    main()
