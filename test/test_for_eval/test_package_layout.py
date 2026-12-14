# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The package imports itself only relatively, so the same sources work as ``quark_eval`` or
``quark.experimental.eval``."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

SRC = Path(__file__).parent.parent / "src" / "quark_eval"


def _absolute_self_imports(path: Path) -> list[int]:
    lines = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "quark_eval":
            lines.append(node.lineno)
        elif isinstance(node, ast.Import):
            lines.extend(node.lineno for alias in node.names if alias.name.split(".")[0] == "quark_eval")
    return lines


def test_the_package_imports_itself_only_relatively():
    found = {str(p.relative_to(SRC)): lines for p in SRC.rglob("*.py") if (lines := _absolute_self_imports(p))}
    assert not found, (
        f"use relative imports (from .x import y) so the package can be mounted as quark.experimental.eval: {found}"
    )


def _installed(monkeypatch, *entry_points):
    from importlib import metadata

    monkeypatch.setattr(metadata, "entry_points", lambda group: list(entry_points))


def _entry_point(name, value):
    from importlib import metadata

    from quark_eval.registry import ENTRY_POINT_GROUP

    return metadata.EntryPoint(name, value, ENTRY_POINT_GROUP)


def test_an_installed_plugin_named_like_a_builtin_backend_is_an_error(monkeypatch):
    from quark_eval.errors import PluginError
    from quark_eval.registry import BackendRegistry

    _installed(monkeypatch, _entry_point("echo", "my_plugin:MyEcho"))
    with pytest.raises(PluginError, match=r"'echo' is registered twice.*my_plugin:MyEcho"):
        BackendRegistry().available()


def test_a_backend_plugin_named_like_a_builtin_backend_is_an_error(monkeypatch):
    """``--backend-plugin`` is the other way to register a plugin; it may not take a built-in's name either."""
    from quark_eval.backends.echo import EchoBackend
    from quark_eval.errors import PluginError
    from quark_eval.registry import BackendRegistry

    _installed(monkeypatch)
    monkeypatch.setitem(sys.modules, "my_echo_module", types.SimpleNamespace(MyEcho=EchoBackend))
    with pytest.raises(PluginError, match=r"'my_echo_module:MyEcho' is named 'echo'.*already registered as"):
        BackendRegistry().register_plugin("my_echo_module:MyEcho")


def test_a_backend_plugin_named_like_an_installed_one_is_an_error(monkeypatch):
    from quark_eval.backends.echo import EchoBackend
    from quark_eval.errors import PluginError
    from quark_eval.registry import BackendRegistry

    class Other(EchoBackend):
        name = "other"

    _installed(monkeypatch, _entry_point("other", "installed_plugin:Other"))
    monkeypatch.setitem(sys.modules, "my_other_module", types.SimpleNamespace(Other=Other))
    with pytest.raises(PluginError, match=r"is named 'other'.*installed_plugin:Other"):
        BackendRegistry().register_plugin("my_other_module:Other")


def test_two_backend_plugins_with_one_name_are_an_error(monkeypatch):
    import types

    from quark_eval.backends.echo import EchoBackend
    from quark_eval.errors import PluginError
    from quark_eval.registry import BackendRegistry

    module = types.ModuleType("two_plugins")

    class First(EchoBackend):
        name = "mine"

    class Second(EchoBackend):
        name = "mine"

    module.First, module.Second = First, Second
    monkeypatch.setitem(sys.modules, "two_plugins", module)
    registry = BackendRegistry()
    registry.register_plugin("two_plugins:First")
    with pytest.raises(PluginError, match=r"'mine', like another backend plugin of this run"):
        registry.register_plugin("two_plugins:Second")


def test_a_backend_plugin_with_a_free_name_registers(monkeypatch):
    from quark_eval.backends.echo import EchoBackend
    from quark_eval.registry import BackendRegistry

    class Free(EchoBackend):
        name = "free"

    _installed(monkeypatch)
    monkeypatch.setitem(sys.modules, "my_free_module", types.SimpleNamespace(Free=Free))
    registry = BackendRegistry()
    assert registry.register_plugin("my_free_module:Free") == "free"
    assert "free" in registry.available()


@pytest.mark.parametrize("name", ["echo", "lm-eval", "evalscope", "bfcl"])
def test_the_metadata_of_a_quark_eval_from_before_the_builtins_moved_is_not_a_plugin(monkeypatch, name):
    """An editable install made before this change, or an older quark-eval beside the mounted package, still
    lists the built-ins as entry points; they are the same backends, not a second registration."""
    from quark_eval.registry import _BUILTIN, BackendRegistry

    legacy = f"quark_eval{_BUILTIN[name]}"
    current = f"{BackendRegistry.__module__.rpartition('.')[0]}{_BUILTIN[name]}"
    _installed(monkeypatch, _entry_point(name, legacy), _entry_point(name, current))
    assert name in BackendRegistry().available()


def test_a_third_party_entry_point_still_loads_beside_the_legacy_metadata(monkeypatch):
    from quark_eval.registry import BackendRegistry

    _installed(monkeypatch, _entry_point("echo", "quark_eval.backends.echo:EchoBackend"), _entry_point("mine", "m:C"))
    assert {"echo", "mine"} <= set(BackendRegistry().available())


def test_every_backend_directory_is_listed_as_a_builtin_and_the_reverse():
    """Forgetting the line in ``_BUILTIN`` would leave a new backend silently absent."""
    from quark_eval.registry import _BUILTIN

    listed = {spec.partition(":")[0].rpartition(".")[2] for spec in _BUILTIN.values()}
    on_disk = {p.parent.name for p in (SRC / "backends").glob("*/__init__.py")}
    assert on_disk == listed


def test_every_logger_is_the_one_the_cli_console_shows():
    """A logger named after its module is ``quark.experimental.eval.<module>`` when mounted, outside the ``quark_eval``
    logger the console handler is attached to, so its lines would never be shown."""
    wrong = {}
    for path in SRC.rglob("*.py"):
        if "scripts" in path.relative_to(SRC).parts:
            continue  # run by a backend's own interpreter, outside the package
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "getLogger"
                and not (node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "quark_eval")
            ):
                wrong[f"{path.relative_to(SRC)}:{node.lineno}"] = ast.unparse(node)
    assert not wrong, wrong


_EMBEDDED = """
import json, sys, warnings
sys.path.insert(0, sys.argv[1])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    from quark.experimental.eval import EvalRequest, Evaluator, SubprocessRuntimeSpec
from click.testing import CliRunner
from quark.experimental.eval.cli import cli
import logging
records = []
handler = logging.Handler()
handler.emit = records.append
logging.getLogger("quark_eval").addHandler(handler)
logging.getLogger("quark_eval").setLevel(logging.INFO)
from quark.experimental.eval import docker_runtime
docker_runtime.log.info("pulling an image")
ev = Evaluator()
adapter = ev.registry.resolve("echo")
request = EvalRequest.for_backend("echo", ["hellaswag"], runtime=SubprocessRuntimeSpec(), output_dir=sys.argv[2])
plan = ev.plan(request)
import quark.experimental.eval.upstream
print(json.dumps({
    "backends": ev.registry.available(),
    "adapter": type(adapter).__module__,
    "workloads": [w.id for w in plan.workloads],
    "has_version": hasattr(sys.modules["quark.experimental.eval"], "__version__"),
    "snapshot_header": [line for line in request.snapshot().splitlines() if "--config" in line],
    "upstream": sys.modules["quark.experimental.eval.upstream"]._MODULE,
    "logged": [r.getMessage() for r in records],
    "self_named_quark_eval": [m for m in sys.modules if m == "quark_eval" or m.startswith("quark_eval.")],
    "warned": [[type(w.message).__name__, str(w.message)] for w in caught],
    "help": " ".join(CliRunner().invoke(cli, ["--help"]).output.split()),
}))
"""

EXPERIMENTAL = (
    "quark.experimental.eval is an experimental feature: its Python API, command line (quark-cli eval), configuration "
    'and result formats may change or be removed at any time, without notice. It is provided "as is", without '
    "warranty of any kind, and you use it at your own risk."
)


def test_the_package_works_when_mounted_as_quark_experimental_eval(tmp_path):
    host = tmp_path / "host"
    shutil.copytree(SRC, host / "quark" / "experimental" / "eval", ignore=shutil.ignore_patterns("__pycache__"))
    for parent in (host / "quark", host / "quark" / "experimental"):
        (parent / "__init__.py").write_text("", encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-c", _EMBEDDED, str(host), str(tmp_path / "out")],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout.splitlines()[-1])
    assert seen["adapter"].startswith("quark.experimental.eval.backends.echo")
    assert {"echo", "lm-eval", "evalscope", "bfcl"} <= set(seen["backends"])
    assert seen["workloads"] == ["echo"]
    assert seen["snapshot_header"] == ["# quark-cli eval run --config _eval_request.snapshot.yaml"]
    assert seen["upstream"] == "quark.experimental.eval.upstream"
    assert seen["has_version"] is False, "quark.experimental.eval ships with Quark's version and has none of its own"
    assert seen["self_named_quark_eval"] == []
    assert "pulling an image" in seen["logged"], "a mounted module's log lines reach the quark_eval logger"
    # Quark ships it as an experimental feature: importing it says so, once, and so does the command line's help.
    assert seen["warned"] == [["ExperimentalWarning", EXPERIMENTAL]]
    assert EXPERIMENTAL in seen["help"]
