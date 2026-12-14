# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""BackendArgs: a backend's args schema is closed, strict, named as the backend spells its
options, and checked for every workload before any workload runs."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, ClassVar

import pytest
from pydantic import Field

from quark_eval.backend import (
    BackendAdapter,
    BackendArgs,
    BoolValue,
    Capabilities,
    EnvSpec,
    Invocation,
    Phase,
    RepeatFlag,
)
from quark_eval.backends.bfcl import BfclArgs
from quark_eval.backends.evalscope import EvalScopeArgs
from quark_eval.backends.lmeval import LmEvalArgs
from quark_eval.config import EvalRequest, Workload
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.registry import BackendRegistry


def _plan(registry, request):
    """``--dry-run``: the request checked and built, nothing run."""
    return RunOrchestrator(registry).plan(request)


def _run(registry, request):
    orchestrator = RunOrchestrator(registry)
    return orchestrator.run(orchestrator.plan(request))


class _Args(BackendArgs):
    refused: ClassVar[dict[str, str]] = {"out": "is set by quark-eval."}

    count: int | None = None
    """How many."""
    rate: float | None = None
    dash_name: str | None = Field(None, alias="dash-name")
    switch: bool | None = None
    explicit: Annotated[bool | None, BoolValue()] = None
    each: Annotated[list[str] | None, RepeatFlag()] = None
    several: list[str] | None = None
    mapping: dict[str, int] | None = None


def _wl(**args):
    return Workload(runtime={"kind": "subprocess"}, backend="toy", tasks=["t"], args=args)


def test_flags_render_by_type_under_native_names():
    args = _Args.parse(
        _wl(
            count=3,
            rate=2,
            **{"dash-name": "x"},
            switch=True,
            explicit=False,
            each=["a", "b"],
            several=["c", "d"],
            mapping={"k": 1},
        )
    )
    assert args.flags() == [
        "--count", "3", "--rate", "2.0", "--dash-name", "x", "--switch", "--explicit", "false",
        "--each", "a", "--each", "b", "--several", "c", "d", "--mapping", '{"k": 1}',
    ]  # fmt: skip
    assert _Args.parse(_wl(switch=False)).flags() == []  # false and unset → nothing
    assert _Args.parse(_wl(each=[], several=[])).flags() == []  # an empty list → nothing, not a bare flag
    assert args.flags("count", "mapping")[:2] == ["--rate", "2.0"]


def test_unknown_keys_fail_with_the_supported_names_and_a_spelling_hint():
    with pytest.raises(ValueError) as err:
        _Args.parse(_wl(dash_name="x", nope=1))
    message = str(err.value)
    assert message.startswith("toy: invalid args:")
    assert "args.dash_name: not an option of this backend (did you mean 'dash-name'?)" in message
    assert "args.nope: not an option of this backend; supported: count, rate, dash-name" in message


@pytest.mark.parametrize("bad", [{"count": "3"}, {"count": True}, {"rate": "1.0"}, {"switch": "yes"}])
def test_types_are_strict(bad):
    with pytest.raises(ValueError, match=f"args.{next(iter(bad))}"):
        _Args.parse(_wl(**bad))


def test_a_value_matching_no_union_member_is_one_line():
    with pytest.raises(ValueError) as err:
        LmEvalArgs.parse(Workload(runtime={"kind": "subprocess"}, backend="lm-eval", tasks=["t"], args={"limit": True}))
    assert str(err.value) == "lm-eval: invalid args:\n  args.limit: Input should be a valid integer or a valid number"


def test_refused_keys_name_the_reason():
    with pytest.raises(ValueError, match="'out' is set by quark-eval."):
        _Args.parse(_wl(out="/x"))


def test_the_default_schema_accepts_no_args():
    assert BackendArgs.parse(_wl()).flags() == []
    with pytest.raises(ValueError, match="supported: none"):
        BackendArgs.parse(_wl(anything=1))


def test_field_docstrings_become_descriptions():
    assert _Args.model_fields["count"].description == "How many."


@pytest.mark.parametrize("schema", [LmEvalArgs, EvalScopeArgs, BfclArgs])
def test_builtin_schemas_never_both_accept_and_refuse_a_name(schema):
    assert not set(schema.native_names()) & set(schema.refused)


@pytest.mark.parametrize("schema", [LmEvalArgs, EvalScopeArgs, BfclArgs])
def test_builtin_short_forms_name_options_args_cover_or_refuse(schema):
    assert set(schema.short_options.values()) <= set(schema.native_names()) | set(schema.refused)


class _Recorder(BackendAdapter):
    """Writes a marker file when it runs, so a test can tell whether it ran."""

    layers = frozenset()

    def pins(self, request, wl):
        return {}

    args_model = _Args

    def __init__(self, name: str, marker: Path):
        self.name = name
        self._marker = marker

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self):
        return Capabilities(creates_containers=False)

    def build_invocation(self, request, wl, workdir):
        code = f"open({str(self._marker)!r}, 'w').close()"
        return Invocation(phases=[Phase(argv=[sys.executable, "-c", code])], cwd=workdir)

    def parse_output(self, request, wl, run_dir):  # pragma: no cover - never reached here
        raise AssertionError


def test_a_bad_workload_stops_the_run_before_any_workload_runs(tmp_path):
    marker = tmp_path / "ran"
    reg = BackendRegistry()
    reg._extra["good"] = lambda: _Recorder("good", marker)
    reg._extra["bad"] = lambda: _Recorder("bad", marker)
    request = EvalRequest.model_validate(
        {
            "output_dir": str(tmp_path / "out"),
            "workloads": [
                {"runtime": {"kind": "subprocess"}, "backend": "good", "tasks": ["t"], "args": {"count": 1}},
                {"runtime": {"kind": "subprocess"}, "backend": "bad", "tasks": ["t"], "args": {"count": "one"}},
            ],
        }
    )
    with pytest.raises(ValueError, match="bad: invalid args"):
        _plan(reg, request)
    with pytest.raises(ValueError, match="bad: invalid args"):
        _run(reg, request)
    assert not marker.exists()
