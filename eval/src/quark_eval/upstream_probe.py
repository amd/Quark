# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Read the names one part of an evaluator accepts, in the backend's own venv.

``quark_eval.upstream`` runs this file with the backend's interpreter:
``python -I upstream_probe.py '<query>'``, where the query is a JSON object naming a probe in
``kind`` and giving its arguments. It prints the probe's result as JSON: for a part of the
evaluator, its ``UpstreamOptions`` (``{"names": {name: [short forms]}, "abbreviations": bool}``);
for ``installed``, the pin of the evaluator installed there.

Standard library only: quark-eval is not installed in the backend's venv, and ``-I`` keeps this
file's directory off ``sys.path``, so quark-eval's own modules cannot shadow the evaluator's.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.metadata
import importlib.util
import json
import pathlib
import sys
from collections.abc import Callable, Sequence
from typing import Any

Options = dict[str, Any]
"""``{"names": {name: [short forms]}, "abbreviations": bool}``."""


def _names(forms: Sequence[str], names: dict[str, list[str]]) -> None:
    """Add the long options among ``forms`` to ``names``; the first one gets the short forms."""
    longs = [o[2:] for o in forms if o.startswith("--")]
    shorts = [o[1:] for o in forms if not o.startswith("--")]
    for i, name in enumerate(longs):
        names[name] = shorts if i == 0 else []


def argparse_command(module: str, parser: str, command: list[str]) -> Options:
    """The argparse parser ``parser`` evaluates to in ``module``, then its sub-command ``command``."""
    found: argparse.ArgumentParser = eval(parser, vars(importlib.import_module(module)))
    for name in command:
        sub = next(a for a in found._actions if isinstance(a, argparse._SubParsersAction))
        found = sub.choices[name]
    names: dict[str, list[str]] = {}
    for action in found._actions:
        if isinstance(action, argparse._HelpAction | argparse._VersionAction | argparse._SubParsersAction):
            continue
        if action.option_strings:
            _names(action.option_strings, names)
        else:
            names[action.dest] = []
    return {"names": names, "abbreviations": found.allow_abbrev}


def click_command(module: str, app: str, command: list[str]) -> Options:
    """The click command or typer app ``app`` in ``module``, then its sub-command ``command``."""
    found: Any = getattr(importlib.import_module(module), app)
    # Duck-typed: typer ships its own copy of click (typer._click), whose classes are not click's.
    if not hasattr(found, "params"):
        found = importlib.import_module("typer.main").get_command(found)
    for name in command:
        found = found.commands[name]
    names: dict[str, list[str]] = {}
    for param in found.params:
        if param.param_type_name != "option":
            names[param.name] = []
            continue
        _names(param.opts, names)
        _names(param.secondary_opts, names)  # the `--no-color` of `--color/--no-color`
    return {"names": names, "abbreviations": False}


def pydantic_model(module: str, model: str) -> Options:
    """The fields of the pydantic model ``model`` in ``module``, by alias where it has one."""
    found: Any = getattr(importlib.import_module(module), model)
    return {"names": {info.alias or name: [] for name, info in found.model_fields.items()}, "abbreviations": False}


def source_literals(package: str, names: dict[str, str]) -> Options:
    """The fields in ``names`` whose literal is a string constant in ``package``'s source."""
    spec = importlib.util.find_spec(package)
    if spec is None or spec.submodule_search_locations is None:
        raise ModuleNotFoundError(f"no package named {package!r}")
    literals: set[str] = set()
    for root in spec.submodule_search_locations:
        for path in pathlib.Path(root).rglob("*.py"):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError):
                continue
            literals |= {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    return {"names": {name: [] for name, literal in names.items() if literal in literals}, "abbreviations": False}


def installed_pin(package: str) -> dict[str, str]:
    """``{"pin": ...}``: the installed ``package`` as ``LockedPackage.pin`` spells a locked one
    (its version, and the commit of a git install)."""
    dist = importlib.metadata.distribution(package)
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    commit = str((direct.get("vcs_info") or {}).get("commit_id", ""))[:12]
    return {"pin": f"{dist.version} @ {commit}" if commit else dist.version}


PROBES: dict[str, Callable[..., dict[str, Any]]] = {
    "argparse": argparse_command,
    "click": click_command,
    "pydantic": pydantic_model,
    "source": source_literals,
    "installed": installed_pin,
}


def main(argv: list[str]) -> None:
    query = json.loads(argv[1])
    print(json.dumps(PROBES[query.pop("kind")](**query)))


if __name__ == "__main__":
    main(sys.argv)
