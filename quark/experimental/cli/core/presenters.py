#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""How results reach the terminal: text for humans, JSON for agents (QUARK-681 D8).

The JSON presenter writes exactly one object per command to stdout with a
``schema_version`` so agents can depend on it; human logs and prompts go to stderr.
``RecipeCommand`` picks one with :py:func:`presenter_for` from ``--format``.

>>> presenter_for("json").show("check", {"ok": True})
{"schema_version": 1, "kind": "check", "data": {"ok": true}}
"""

from __future__ import annotations

import json
import sys
from abc import ABC, abstractmethod
from typing import Any, TextIO

from quark.experimental.cli.core.errors import QuarkCLIError
from quark.experimental.cli.core.prompts import echo_error

SCHEMA_VERSION = 1


class Presenter(ABC):
    """Renders one command's answer, or its error, for the terminal."""

    def __init__(self, out: TextIO | None = None) -> None:
        self.out = out or sys.stdout

    @abstractmethod
    def show(self, kind: str, data: Any) -> None:
        """Render a successful outcome: ``describe``, ``supported``, ``check``, ``plan`` or ``result``."""

    @abstractmethod
    def error(self, error: QuarkCLIError) -> None:
        """Render a refused or failed command."""


class TextPresenter(Presenter):
    """The default: tables and one-line answers for a person at a terminal; errors on stderr."""

    def show(self, kind: str, data: Any) -> None:
        if kind == "supported":
            rows: list[dict[str, Any]] = data
            keys = list(rows[0]) if rows else []
            print("  ".join(keys), file=self.out)
            for row in rows:
                print("  ".join(str(row[k]) for k in keys), file=self.out)
        elif kind == "check":
            print(data["message"], file=self.out)
        elif kind == "plan":
            env = data["environment"]
            command = " ".join(data["argv"]) or "(these values cannot be written as quark-cli flags)"
            print(f"Command:     {command}", file=self.out)
            print(f"Environment: {env['kind']} ({env['venv_dir'] or env['python']})", file=self.out)
            if env["kind"] != "current":
                extras = ", ".join(env["extras"])
                print(
                    f"  locked packages: {env['project']}/uv.lock, extras {extras} ({env['accelerator']})",
                    file=self.out,
                )
                action = (
                    "reuse existing"
                    if env["reuse"]
                    else "install the locked packages + amd-quark " + " ".join(env["quark"])
                )
                print(f"  {action}", file=self.out)
            print("Nothing was installed or run (--dry-run).", file=self.out)
        elif kind == "result":
            print(f"Run {data['status']} in {data['duration_s']}s; details in {data['run_dir']}", file=self.out)
            for name, path in data["artifacts"].items():
                print(f"  {name}: {path}", file=self.out)
            for name, value in data["metrics"].items():
                print(f"  {name} = {value}", file=self.out)
            if data["error"]:
                echo_error(data["error"]["message"])
        else:
            print(json.dumps(data, indent=2, default=str), file=self.out)

    def error(self, error: QuarkCLIError) -> None:
        echo_error(error.user_message)


class JsonPresenter(Presenter):
    """``--format json``: one ``{"schema_version", "kind", "data" | "error"}`` object per command."""

    def show(self, kind: str, data: Any) -> None:
        self._write({"schema_version": SCHEMA_VERSION, "kind": kind, "data": data})

    def error(self, error: QuarkCLIError) -> None:
        self._write({"schema_version": SCHEMA_VERSION, "kind": "error", "error": error.to_dict()})

    def _write(self, payload: dict[str, Any]) -> None:
        print(json.dumps(payload, default=str), file=self.out)


def presenter_for(fmt: str) -> Presenter:
    """The presenter for ``--format``: ``json`` or ``text``."""
    return JsonPresenter() if fmt == "json" else TextPresenter()
