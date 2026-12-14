# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``-O <path>=<value>``: parsing, paths and selectors, precedence, the recorded changes and
the effective-config snapshot."""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from quark_eval.cli import cli
from quark_eval.config import EvalRequest
from quark_eval.errors import (
    ConfigError,
    InterpreterChangedWarning,
    OutputDirInUseWarning,
    OverrideReplacedWarning,
    UnmanagedInterpreterWarning,
)
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.overrides import REDACTED, Change, Index, Key, Match, Override, OverrideError, Overrides, Secrets


def _plan(registry, request):
    """``--dry-run``: the request checked and built, nothing run."""
    return RunOrchestrator(registry).plan(request)


def _run(registry, request):
    orchestrator = RunOrchestrator(registry)
    return orchestrator.run(orchestrator.plan(request))


CONFIG = {
    "services": {"main": {"engine": {"type": "api", "url": "http://h/v1", "id": "M"}}},
    "output_dir": "out",
    "workloads": [
        {"backend": "lm-eval", "tasks": ["gsm8k"], "args": {"num_fewshot": 5, "gen_kwargs": {"temperature": 0.0}}},
        {"backend": "nemo", "tasks": ["gsm8k"], "args": {"bench": "gsm8k", "max-problems": 200}},
    ],
}


def _apply(*texts: str, data: dict | None = None) -> dict:
    return Overrides.parse(texts).apply(data if data is not None else CONFIG)


# ---- parsing -----------------------------------------------------------------------------


def test_the_first_equals_outside_brackets_splits_key_from_value():
    item = Override.parse("workloads[backend=nemo].args.max-problems=20")
    assert item.path == (Key("workloads"), Match("backend", "nemo"), Key("args"), Key("max-problems"))
    assert item.value == 20
    assert Override.parse("a.b=x=y; z").value == "x=y; z"


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("a=0.7", 0.7),
        ("a=true", True),
        ("a=0", 0),
        ('a="0"', "0"),
        ("a=[x, y]", ["x", "y"]),
        ("a={k: v}", {"k": "v"}),
        ("a=./runs/x", "./runs/x"),
    ],
)
def test_values_are_inline_yaml(text, value):
    assert Override.parse(text).value == value


def test_positions_dotted_or_bracketed():
    assert Override.parse("workloads.0.args.x=1").path[1] == Key("0")
    assert Override.parse("workloads[0].args.x=1").path[:3] == (Key("workloads"), Index(0), Key("args"))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("output_dir", "expected <path>=<value>"),
        ("=x", "expected <path>=<value>"),
        ("workloads[0.args.x=1", "unclosed"),
        ("workloads[nemo].x=1", r"\[nemo\] .* is not \[<n>\] or \[<field>=<value>\]"),
        ("a..b=1", "empty key"),
        ("a=[1", "-O 'a=\\[1'"),
    ],
)
def test_malformed_overrides_are_rejected(text, message):
    with pytest.raises(OverrideError, match=message):
        Override.parse(text)


@pytest.mark.parametrize(
    ("text", "label"),
    [
        (r"output_dir=C:\runs\a", r"-O 'output_dir=C:\runs\a'"),  # not repr: one backslash each
        ("args.prompt=it's", '-O "args.prompt=it\'s"'),
        ("a=1", "-O 'a=1'"),
    ],
)
def test_an_override_is_named_as_typed(text, label):
    assert Override.parse(text).label == label
    with pytest.raises(OverrideError) as caught:
        Override.parse(text.replace("=", "[", 1))
    assert str(caught.value).startswith(Override.shown(text.replace("=", "[", 1)))


# ---- applying ----------------------------------------------------------------------------


def test_a_nested_path_changes_one_leaf_and_keeps_its_siblings():
    out = _apply("workloads.0.args.gen_kwargs.max_gen_toks=512", "workloads[0].args.num_fewshot=0")
    assert out["workloads"][0]["args"] == {"num_fewshot": 0, "gen_kwargs": {"temperature": 0.0, "max_gen_toks": 512}}
    assert CONFIG["workloads"][0]["args"]["num_fewshot"] == 5  # the input is not touched


def test_missing_mappings_are_created_and_lists_are_replaced_whole():
    out = _apply("services.main.runtime.env.X=1", "workloads[backend=nemo].tasks=[a, b]")
    assert out["services"]["main"]["runtime"] == {"env": {"X": 1}}
    assert out["workloads"][1]["tasks"] == ["a", "b"]


def test_an_override_reaches_one_workload_even_when_yaml_aliases_share_its_args(tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text(
        "workloads:\n"
        "  - {backend: lm-eval, tasks: [a], args: &shared {limit: 2}}\n"
        "  - {backend: nemo, tasks: [a], args: *shared}\n"
    )
    out = _apply("workloads[0].args.limit=1", data=yaml.safe_load(config.read_text()))
    assert [wl["args"] for wl in out["workloads"]] == [{"limit": 1}, {"limit": 2}]


def test_a_later_override_wins():
    assert _apply("output_dir=a", "output_dir=b")["output_dir"] == "b"


def test_selectors_pick_the_same_workload():
    expected = _apply("workloads.1.args.max-problems=20")
    for path in ("workloads[1]", "workloads[backend=nemo]", "workloads[id=nemo]"):
        assert _apply(f"{path}.args.max-problems=20") == expected


def test_an_id_selector_takes_a_given_id_and_a_backends_own_name():
    data = {"workloads": [{"backend": "echo"}, {"backend": "echo", "id": "second"}, {"backend": "nemo"}]}
    out = _apply("workloads[id=second].tasks=[y]", "workloads[id=nemo].tasks=[z]", data=data)
    assert [wl.get("tasks") for wl in out["workloads"]] == [None, ["y"], ["z"]]


def test_an_id_selector_refuses_a_numbered_default_id():
    # echo-3 is the third echo workload only until one is added or moved: as fragile as an index.
    data = {"workloads": [{"backend": "echo"}, {"backend": "echo", "id": "second"}, {"backend": "echo"}]}
    message = (
        r"workloads\[id=echo-3\] is a default id: it follows config order, like workloads\[2\], so adding or "
        r"reordering echo workloads retargets it\. Give the workload an id: in the config, or pick it by "
        r"position: workloads\[2\]"
    )
    with pytest.raises(OverrideError, match=message):
        _apply("workloads[id=echo-3].tasks=[x]", data=data)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "workloads[backend=bfcl].args.x=1",
            r"workloads\[backend=bfcl\] matches nothing; backend values: lm-eval, nemo",
        ),
        ("workloads[5].tasks=[x]", r"workloads\[5\] is out of range: workloads has 2"),
        ("workloads.args.x=1", r"workloads is a list: pick an item with \[<n>\]"),
        ("services[0].x=1", r"services is a mapping: use .<key>, not \[0\]"),
        ("output_dir.sub=1", r"output_dir is 'out', which has no sub"),
        ("workloads[0].args.missing[0]=1", r"workloads\[0\].args.missing is not set"),
    ],
)
def test_a_path_that_reaches_no_node_names_where_it_stopped(text, message):
    with pytest.raises(OverrideError, match=message):
        _apply(text)


def test_an_ambiguous_selector_lists_the_candidates():
    data = {"workloads": [{"backend": "echo"}, {"backend": "nemo"}, {"backend": "echo"}]}
    with pytest.raises(OverrideError, match=r"matches workloads\[0\], workloads\[2\]; use an index or \[id=…\]"):
        _apply("workloads[backend=echo].tasks=[x]", data=data)


# ---- in the request: precedence, validation, changes -------------------------------------


def _config(tmp_path: Path, data: dict | None = None) -> Path:
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(data or CONFIG, sort_keys=False))
    return path


def _cli(config: str | Path, *texts: str) -> EvalRequest:
    """What ``quark-eval run -C config -O text ...`` loads."""
    return EvalRequest.load(config, overrides=Overrides.parse(texts), source="cli")


def test_a_later_override_wins_and_python_values_are_used_as_is(tmp_path):
    config = str(_config(tmp_path))
    with pytest.warns(OverrideReplacedWarning, match="-O 'output_dir=b' replaces -O 'output_dir=a'"):
        assert _cli(config, "output_dir=a", "output_dir=b").output_dir == "b"
    with pytest.warns(OverrideReplacedWarning, match="override 'output_dir' replaces override 'output_dir'"):
        assert EvalRequest.load(config, overrides=[("output_dir", "a"), ("output_dir", "b")]).output_dir == "b"
    env = EvalRequest.load(config, overrides={"workloads.0.env.HIP_VISIBLE_DEVICES": "0"})
    assert env.workloads[0].env == {"HIP_VISIBLE_DEVICES": "0"}  # a str needs no YAML quoting


def test_the_merged_config_is_validated(tmp_path):
    with pytest.raises(ConfigError, match=r"services.main.engin\n\s+Extra inputs are not permitted"):
        _cli(str(_config(tmp_path)), "services.main.engin.url=http://x")
    with pytest.raises(ValueError, match=r"engine.vllm.model\n\s+Field required"):
        EvalRequest.load(str(_config(tmp_path)), overrides={"services.main.engine.type": "vllm"})


def test_a_python_override_that_reaches_no_node_is_named_by_its_path(tmp_path):
    with pytest.raises(
        OverrideError, match=r"^override 'workloads\[backend=x\].tasks': workloads\[backend=x\] matches"
    ):
        EvalRequest.load(str(_config(tmp_path)), overrides={"workloads[backend=x].tasks": ["a"]})


def test_changes_list_each_field_the_command_line_set(tmp_path):
    request = _cli(
        str(_config(tmp_path)),
        "output_dir=runs/x",
        "workloads[backend=nemo].args.max-problems=20",
        "workloads.0.args.limit=10",
        "services.main.engine.api_key=k",
    )
    assert [str(c) for c in request.changes] == [
        "services.main.engine.api_key: (unset) → <not recorded>",
        "output_dir: out → runs/x",
        "workloads[0].args.limit: (unset) → 10",
        "workloads[1].args.max-problems: 200 → 20",
    ]
    assert request.changes[0].record() == {
        "path": "services.main.engine.api_key",
        "from": None,
        "to": REDACTED,
        "source": "cli",
    }


def test_with_overrides_adds_to_a_request_as_more_dash_o_would(tmp_path):
    config = str(_config(tmp_path))
    chained = _cli(config, "output_dir=a").with_overrides({"workloads.0.args.limit": 10})
    once = _cli(config, "output_dir=a", "workloads.0.args.limit=10")
    assert chained.model_dump() == once.model_dump()
    assert [str(c) for c in chained.changes] == [str(c) for c in once.changes]
    assert [c.source for c in chained.changes] == ["cli", "api"]  # each change keeps who made it
    built = EvalRequest.model_validate(CONFIG).with_overrides({"output_dir": "b"})  # built in Python
    assert built.output_dir == "b" and [str(c) for c in built.changes] == ["output_dir: out → b"]


def test_a_list_whose_length_changed_is_one_change():
    [change] = Change.between({"tasks": ["a"]}, {"tasks": ["a", "b"]})
    assert str(change) == "tasks: [a] → [a, b]"


@pytest.mark.parametrize(("before", "after"), [(1, 1.0), (0, False), ([1], [1.0]), ({"k": 1}, {"k": True})])
def test_a_change_of_type_is_a_change(before, after):
    assert len(Change.between({"x": before}, {"x": after})) == 1
    assert Change.between({"x": before}, {"x": before}) == []


SERVED = {
    "services": {
        "m": {
            "engine": {"type": "vllm", "model": "/m", "api_key": "sk-FILE"},
            "runtime": {"kind": "subprocess", "env": {"HF_TOKEN": "hf_FILE", "HIP_VISIBLE_DEVICES": "0"}},
        }
    },
    "workloads": [{"backend": "echo", "tasks": ["a"], "env": {"OPENAI_API_KEY": "sk-WL", "X": "1"}}],
}


def test_secret_env_values_are_not_shown_in_the_changes(tmp_path):
    request = _cli(
        _config(tmp_path, SERVED),
        "services.m.runtime.env.HF_TOKEN=hf_CLI",
        "services.m.runtime.env.HIP_VISIBLE_DEVICES='1'",
        'workloads.0.env.X="2"',
    )
    assert [str(c) for c in request.changes] == [
        "services.m.runtime.env.HF_TOKEN: <not recorded> → <not recorded>",
        "services.m.runtime.env.HIP_VISIBLE_DEVICES: '0' → '1'",
        "workloads[0].env.X: '1' → '2'",
    ]


def test_secrets_inside_a_mapping_set_whole_are_not_shown(tmp_path):
    new = '{engine: {type: api, url: "http://g/v1", api_key: sk-NEW}}'
    request = _cli(_config(tmp_path), f"services.other={new}", "workloads.0.service=main", "workloads.1.service=main")
    added = request.changes[0]
    assert added.after == {"engine": {"type": "api", "url": "http://g/v1", "api_key": REDACTED}}
    assert "sk-NEW" not in str(added)


def test_secret_names():
    assert Secrets.at(("services", "m", "engine", "api_key"))
    assert Secrets.at(("workloads", "[0]", "env", "HF_TOKEN"))
    assert not Secrets.at(("workloads", "[0]", "env", "HIP_VISIBLE_DEVICES"))
    assert not Secrets.at(("workloads", "[0]", "args", "token_limit"))  # only env names go by their markers


def test_a_string_field_given_a_number_says_to_quote_it(tmp_path):
    with pytest.raises(ValueError, match="Input should be a valid string") as exc:
        _cli(_config(tmp_path, SERVED), "services.m.runtime.env.HIP_VISIBLE_DEVICES=0")
    assert (
        "-O 'services.m.runtime.env.HIP_VISIBLE_DEVICES=0' gave the int 0, not a string: -O values are YAML, so "
        """quote one that must stay a string: -O 'services.m.runtime.env.HIP_VISIBLE_DEVICES="0"'"""
    ) in str(exc.value)
    with pytest.raises(ValueError, match=r"gave the bool true, .* -O 'workloads.0.env.X=\"yes\"'"):
        _cli(_config(tmp_path, SERVED), "workloads.0.env.X=yes")


def test_an_override_from_python_gets_no_yaml_quoting_hint(tmp_path):
    with pytest.raises(ConfigError, match="Input should be a valid string") as exc:
        EvalRequest.load(_config(tmp_path, SERVED), overrides={"workloads.0.env.X": 0})
    assert "-O values are YAML" not in str(exc.value)


def test_a_type_error_the_overrides_did_not_cause_has_no_hint(tmp_path):
    with pytest.raises(ValueError) as exc:
        _cli(_config(tmp_path, SERVED), "workloads.0.env.X=[1]")
    assert "-O values are YAML" not in str(exc.value)


def test_no_overrides_no_changes(tmp_path):
    assert EvalRequest.load(str(_config(tmp_path))).changes == []


# ---- the effective-config snapshot -------------------------------------------------------


@pytest.fixture
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)


def _echo(tmp_path: Path) -> Path:
    return _config(
        tmp_path,
        {
            "services": {"main": {"engine": {"type": "api", "url": "http://h/v1", "id": "M", "api_key": "sk-1"}}},
            "output_dir": str(tmp_path / "out"),
            "workloads": [{"backend": "echo", "service": "main", "tasks": ["a"]}],
        },
    )


def test_a_run_writes_the_effective_config_and_the_input_stays_untouched(tmp_path, _cache, caplog):
    config = _echo(tmp_path)
    original = config.read_bytes()
    request = _cli(config, "workloads.0.tasks=[a, b]")
    with caplog.at_level("INFO", logger="quark_eval"):
        result = _run(None, request)
    assert config.read_bytes() == original
    snapshot = tmp_path / "out" / EvalRequest.SNAPSHOT
    assert result.snapshot_path == snapshot
    text = snapshot.read_text()
    assert text == request.snapshot()
    assert "sk-1" not in text and "add them back to re-run: services.main.engine.api_key." in text
    body = yaml.safe_load(text)
    assert body["workloads"][0]["tasks"] == ["a", "b"]
    assert body["_provenance"] == [{"path": "workloads[0].tasks", "from": ["a"], "to": ["a", "b"], "source": "cli"}]
    assert f"effective config in {snapshot}" in caplog.text


def test_the_snapshot_re_runs_to_the_same_commands(tmp_path, _cache):
    config = _echo(tmp_path)
    request = _cli(config, "workloads.0.tasks=[a, b]")
    _run(None, request)
    with pytest.warns(OutputDirInUseWarning):  # the run's own files
        first = _plan(None, request).commands()
    again = _cli(tmp_path / "out" / EvalRequest.SNAPSHOT, "services.main.engine.api_key=sk-1")
    assert again.model_dump(exclude={"services"}) == request.model_dump(exclude={"services"})
    with pytest.warns(OutputDirInUseWarning):
        argv = [line for line in _plan(None, again).commands().splitlines() if "argv:" in line]
    assert argv and argv == [line for line in first.splitlines() if "argv:" in line]


def test_the_snapshot_does_not_write_secrets_and_names_them(tmp_path):
    request = _cli(_config(tmp_path, SERVED), "services.m.runtime.env.HF_TOKEN=hf_CLI")
    text = request.write_snapshot(tmp_path / "out").read_text()
    for secret in ("sk-FILE", "hf_FILE", "hf_CLI", "sk-WL"):
        assert secret not in text
    assert (
        "add them back to re-run: services.m.engine.api_key, services.m.runtime.env.HF_TOKEN, "
        "workloads[0].env.OPENAI_API_KEY."
    ) in text
    body = yaml.safe_load(text)
    assert body["services"]["m"]["runtime"]["env"] == {"HIP_VISIBLE_DEVICES": "0"}
    assert body["workloads"][0]["env"] == {"X": "1"}


def test_re_running_a_snapshot_carries_its_provenance_forward(tmp_path, _cache):
    first = _cli(_echo(tmp_path), "workloads.0.tasks=[a, b]")
    assert not [w for w in _plan(None, first).warnings if isinstance(w, OutputDirInUseWarning)]
    _run(None, first)
    snapshot = tmp_path / "out" / EvalRequest.SNAPSHOT
    again = _cli(snapshot, "workloads.0.tasks=[c]")
    assert again.earlier_changes == [{"path": "workloads[0].tasks", "from": ["a"], "to": ["a", "b"], "source": "cli"}]
    message = re.escape(f"output_dir {tmp_path / 'out'} already holds files") + r".*-O output_dir=<dir>"
    with pytest.warns(OutputDirInUseWarning, match=message):
        _run(None, again)
    assert yaml.safe_load(snapshot.read_text())["_provenance"] == [
        {"path": "workloads[0].tasks", "from": ["a"], "to": ["a", "b"], "source": "cli"},
        {"path": "workloads[0].tasks", "from": ["a", "b"], "to": ["c"], "source": "cli"},
    ]


def test_provenance_that_is_not_a_list_of_changes_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="_provenance must be the list of changes a snapshot holds"):
        EvalRequest.load(str(_config(tmp_path, {**CONFIG, "_provenance": {"path": "x"}})))


def test_the_snapshot_records_an_interpreter_override(tmp_path, _cache, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", sys.executable)
    with pytest.warns(UnmanagedInterpreterWarning):
        _run(None, _cli(_echo(tmp_path)))
    text = (tmp_path / "out" / EvalRequest.SNAPSHOT).read_text()
    assert yaml.safe_load(text)["_interpreters"] == {"echo": sys.executable}
    assert "set\n# QUARK_EVAL_ECHO_PYTHON to them again." in text
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON")
    again = _cli(tmp_path / "out" / EvalRequest.SNAPSHOT)  # describes that run only
    assert again.earlier_interpreters == {"echo": sys.executable}
    assert "_interpreters" not in again.write_snapshot(tmp_path / "again").read_text()


def _snapshot_that_ran_echo_in(tmp_path: Path, python: str) -> str:
    data = yaml.safe_load(_echo(tmp_path).read_text())
    path = tmp_path / "snapshot.yaml"
    path.write_text(yaml.safe_dump({**data, "_interpreters": {"echo": python}}))
    return str(path)


def _changed_interpreters(request: EvalRequest) -> list[str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = _plan(None, request)
    return [str(w) for w in plan.warnings if isinstance(w, InterpreterChangedWarning)]


def test_re_running_a_snapshot_without_its_interpreter_warns(tmp_path, _cache):
    request = _cli(_snapshot_that_ran_echo_in(tmp_path, "/venvs/x/bin/python"))
    with pytest.warns(InterpreterChangedWarning, match="To re-run it the same way, set QUARK_EVAL_ECHO_PYTHON="):
        _plan(None, request)
    [warning] = _changed_interpreters(request)
    assert warning.startswith(
        "the snapshot's run ran backend 'echo' in /venvs/x/bin/python; this run uses its managed venv ("
    )
    assert warning.endswith("To re-run it the same way, set QUARK_EVAL_ECHO_PYTHON=/venvs/x/bin/python.")


def test_re_running_a_snapshot_with_another_interpreter_warns(tmp_path, _cache, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", sys.executable)
    [warning] = _changed_interpreters(_cli(_snapshot_that_ran_echo_in(tmp_path, "/venvs/x/bin/python")))
    assert f"this run uses QUARK_EVAL_ECHO_PYTHON={sys.executable}." in warning


def test_re_running_a_snapshot_with_its_interpreter_says_nothing_more(tmp_path, _cache, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", sys.executable)
    assert _changed_interpreters(_cli(_snapshot_that_ran_echo_in(tmp_path, sys.executable))) == []


def test_interpreters_that_are_not_names_to_paths_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="_interpreters must map names to interpreter paths"):
        EvalRequest.load(str(_config(tmp_path, {**CONFIG, "_interpreters": ["/x/python"]})))


def test_the_result_names_the_snapshot_and_hashes_the_effective_config(tmp_path, _cache):
    result = _run(None, _cli(_echo(tmp_path), "workloads.0.tasks=[a, b]"))
    assert result.config["eval_request_ref"] == str(tmp_path / "out" / EvalRequest.SNAPSHOT)
    written = yaml.safe_load((tmp_path / "out" / "quark_eval_result.yaml").read_text())["config"]
    assert written["eval_request_ref"] == result.config["eval_request_ref"]
    assert written["config_hash"] == result.config["config_hash"]
    assert written["config_hash"].startswith("sha256:") and len(written["config_hash"]) == len("sha256:") + 64


def test_the_same_evaluation_hashes_the_same_however_it_was_reached(tmp_path):
    config = _echo(tmp_path)
    by_dash_o = _cli(config, "workloads.0.tasks=[a, b]", "output_dir=elsewhere")
    data = yaml.safe_load(config.read_text())
    data["workloads"][0]["tasks"] = ["a", "b"]
    (tmp_path / "edited").mkdir()
    from_file = EvalRequest.load(_config(tmp_path / "edited", data))
    assert by_dash_o.config_hash() == from_file.config_hash()  # output_dir is not part of it
    changed = _cli(config, "workloads.0.tasks=[a, c]")
    assert changed.config_hash() != from_file.config_hash()


def test_a_dry_run_writes_nothing_but_shows_the_changes(tmp_path, _cache, caplog):
    request = _cli(_echo(tmp_path), "workloads.0.tasks=[z]")
    with caplog.at_level("INFO", logger="quark_eval"):
        plan = _plan(None, request)
    assert not (tmp_path / "out").exists()
    text = "the command line changed the config:\n  workloads[0].tasks: [a] → [z]"
    assert plan.changes_text() == text and text in caplog.text


# ---- the command line --------------------------------------------------------------------


def test_run_takes_repeated_overrides(tmp_path, _cache):
    config = _echo(tmp_path)
    result = CliRunner().invoke(
        cli,
        [
            "run",
            "-C",
            str(config),
            "--dry-run",
            "-O",
            "workloads.0.tasks=[x]",
            "--override",
            "workloads[id=echo].tasks=[y]",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "workloads[0].tasks: [a] → [y]" in result.output


def test_backend_run_takes_overrides_too(tmp_path, _cache):
    result = CliRunner().invoke(
        cli,
        [
            "echo",
            "run",
            "--tasks",
            "a",
            "--dry-run",
            "-O",
            f"output_dir={tmp_path / 'o'}",
            "-O",
            "workloads.0.tasks=[b]",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "tasks=['b']" in result.output


def test_a_bad_override_is_a_clean_error(tmp_path):
    result = CliRunner().invoke(
        cli, ["run", "-C", str(_echo(tmp_path)), "--dry-run", "-O", "workloads[backend=x].tasks=[a]"]
    )
    assert result.exit_code != 0
    assert "Error: -O 'workloads[backend=x].tasks=[a]': workloads[backend=x] matches nothing" in result.output
