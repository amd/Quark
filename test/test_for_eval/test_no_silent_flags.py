# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Nothing on the command line or in a request is silently ignored or replaced: a flag that
would change nothing is a usage error (exit 2), a workload with no tasks is refused, and a value
that replaces one set earlier says so."""

from __future__ import annotations

import warnings

import pytest
import yaml
from click.testing import CliRunner

from quark_eval import ApiEngine, ConfigError, EvalRequest, Evaluator, ServiceConfig
from quark_eval.backends.nemo import NemoBackend
from quark_eval.cli import ExitCode, cli
from quark_eval.config import DockerRuntimeSpec, SubprocessRuntimeSpec
from quark_eval.errors import OverrideReplacedWarning
from quark_eval.overrides import Overrides


@pytest.fixture
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)


def _config(tmp_path, services, workloads):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"services": services, "output_dir": str(tmp_path / "out"), "workloads": workloads}))
    return str(path)


def _invoke(*args):
    return CliRunner().invoke(cli, [str(a) for a in args])


_API = {"engine": {"type": "api", "url": "http://h/v1", "id": "M"}}


def _usage_error(result, message):
    assert result.exit_code == ExitCode.USAGE, result.output
    assert message in result.output, result.output


# ---- flags that would change nothing -------------------------------------------------------


def test_the_one_backend_form_requires_a_runtime_naming_its_kinds(tmp_path):
    _usage_error(
        _invoke("echo", "run", "--tasks", "a", "-o", tmp_path / "o", "--dry-run"),
        "--runtime is required: subprocess runs the backend in its managed venv, docker (with --runtime-image) "
        "in a container of the image.",
    )
    _usage_error(_invoke("echo", "run", "--runtime", "podman", "--tasks", "a"), "'podman' is not one of")


def test_a_docker_runtime_needs_its_image_and_a_subprocess_takes_none(tmp_path):
    out = ("-o", tmp_path / "o", "--dry-run")
    _usage_error(
        _invoke("echo", "run", "--runtime", "docker", "--tasks", "a", *out),
        "--runtime docker needs --runtime-image: the image the backend runs in.",
    )
    for given in (("--runtime", "subprocess", "--runtime-image", "i:1"), ("--runtime-image", "i:1")):
        result = _invoke("echo", "run", *given, "--tasks", "a", *out)
        expected = "--runtime-image applies to --runtime docker" if "--runtime" in given else "--runtime is required"
        _usage_error(result, expected)
    _usage_error(_invoke("echo", "run", "--runtime", "docker", "--runtime-image", " ", "--tasks", "a", *out), "empty")


def test_runtime_flags_on_a_config_are_a_usage_error(tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text(
        yaml.safe_dump({"workloads": [{"backend": "echo", "tasks": ["a"], "runtime": {"kind": "subprocess"}}]})
    )
    for given in (
        ("--runtime", "subprocess"),
        ("--runtime-image", "i:1"),
        ("--runtime", "docker", "--runtime-image", "i:1"),
    ):
        _usage_error(
            _invoke("run", "-C", config, *given, "--dry-run"),
            "--runtime and --runtime-image apply to 'quark-eval <backend> run'. A config's workloads say their own "
            "runtime; change it with -O 'workloads[id=<id>].runtime.kind=docker'",
        )


def test_the_runtime_flags_build_the_runtime_for_backend_takes(tmp_path):
    out = str(tmp_path / "o")
    result = _invoke("echo", "run", "--runtime", "subprocess", "--tasks", "a", "-o", out, "--dry-run")
    assert result.exit_code == 0, result.output
    assert "  runtime: subprocess" in result.output
    docker = EvalRequest.for_backend("echo", ["a"], runtime=DockerRuntimeSpec(image="i:1"), output_dir=out)
    assert docker.workloads[0].runtime == DockerRuntimeSpec(image="i:1")
    snapshot = yaml.safe_load(docker.snapshot())
    assert (
        snapshot["workloads"][0]["runtime"]["kind"] == "docker"
        and snapshot["workloads"][0]["runtime"]["image"] == "i:1"
    )
    sub = EvalRequest.for_backend("echo", ["a"], runtime=SubprocessRuntimeSpec(env={"A": "1"}))
    assert sub.workloads[0].backend_env == {"A": "1"}
    with pytest.raises(TypeError, match="runtime"):
        EvalRequest.for_backend("echo", ["a"])  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="env"):
        EvalRequest.for_backend("echo", ["a"], runtime=SubprocessRuntimeSpec(), env={"A": "1"})  # type: ignore[call-arg]


def test_tasks_without_a_backend_is_a_usage_error(tmp_path):
    config = _config(
        tmp_path, {"local": _API}, [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]}]
    )
    _usage_error(
        _invoke("run", "-C", config, "--tasks", "b", "--dry-run"), "--tasks applies to 'quark-eval <backend> run'"
    )


def test_model_flags_need_a_workload_on_their_service(tmp_path):
    config = _config(
        tmp_path,
        {"local": _API},
        [{"runtime": {"kind": "subprocess"}, "backend": "echo", "service": "local", "tasks": ["a"]}],
    )
    result = _invoke("run", "-C", config, "--model-url", "http://other/v1", "--dry-run")
    _usage_error(result, "set the service 'main', but no workload uses it (they use local)")
    assert "-O 'services.local.engine.url=<url>'" in result.output


@pytest.mark.parametrize("empty", ["", " "])
def test_an_empty_tasks_value_is_still_given_so_still_a_usage_error(tmp_path, empty):
    config = _config(
        tmp_path, {"local": _API}, [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]}]
    )
    _usage_error(_invoke("run", "-C", config, "--tasks", empty, "--dry-run"), "--tasks applies to")


@pytest.mark.parametrize("flag", [["--model-id", "M"], ["--model-source", "S"], ["--model-url", "http://o/v1"]])
def test_model_flags_are_a_usage_error_when_the_only_workload_binds_to_another_service(tmp_path, _cache, flag):
    # With no `main`, --model-id and --model-source would make an api service with no url (a
    # validation error), and --model-url would make the implicit sole service ambiguous: neither
    # is what is wrong, which is that no workload uses `main`.
    config = _config(
        tmp_path, {"local": _API}, [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]}]
    )
    result = _invoke("run", "-C", config, *flag, "--dry-run")
    _usage_error(result, "set the service 'main', but no workload uses it (they use local)")
    assert "-O 'services.local.engine.url=<url>'" in result.output


def test_a_later_override_that_binds_a_workload_to_main_makes_the_model_flags_apply(tmp_path, _cache):
    config = _config(
        tmp_path, {"local": _API}, [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]}]
    )
    result = _invoke("run", "-C", config, "--model-url", "http://o/v1", "-O", "workloads.0.service=main", "--dry-run")
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("services", [None, {}, "x"], ids=["null", "empty", "a string"])
def test_a_config_whose_services_are_not_a_mapping_is_reported_or_repaired_not_a_traceback(tmp_path, _cache, services):
    path = tmp_path / "c.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "services": services,
                "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]}],
            }
        )
    )
    result = _invoke("run", "-C", path, "--model-url", "http://o/v1", "-o", tmp_path / "o", "--dry-run")
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == (ExitCode.ERROR if services == "x" else 0), result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    "flag", ["--model-url", "--model-id", "--model-source", "--output-dir", "--ext", "--backend-plugin"]
)
def test_a_flag_given_empty_would_change_nothing_so_it_is_a_usage_error(tmp_path, _cache, flag):
    config = _config(tmp_path, {"main": _API}, [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]}])
    _usage_error(_invoke("run", "-C", config, flag, "", "--dry-run"), f"{flag} is empty, so it would change nothing")
    _usage_error(
        _invoke("echo", "run", "--runtime", "subprocess", "--tasks", "a", flag, " ", "--dry-run"), f"{flag} is empty"
    )


def test_backend_info_refuses_an_empty_plugin_too():
    _usage_error(_invoke("echo", "info", "--backend-plugin", ""), "--backend-plugin is empty")


@pytest.mark.parametrize("args", [["--model-url", "http://h/v1"], ["--model-id", "M"]])
def test_model_flags_without_any_workload_leave_it_to_the_normal_config_error(tmp_path, args):
    # No workload to name a service in the hint: not an IndexError, but "No workloads specified".
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"services": {"main": _API}}))
    result = _invoke("run", "-C", path, *args, "--dry-run")
    assert result.exit_code == ExitCode.ERROR and "No workloads specified" in result.output, result.output
    assert not isinstance(result.exception, IndexError)
    result = _invoke("run", *args, "--dry-run")  # and with no config at all: a config error, not a traceback
    assert result.exit_code == ExitCode.ERROR and isinstance(result.exception, SystemExit), repr(result.exception)


def test_an_override_that_cannot_apply_does_not_hide_a_later_service_replacement(tmp_path, _cache):
    # `workloads[0]` does not exist in a config with no workloads (the one-backend form adds it
    # later), but the `-O` after it replaces the vLLM `main` with an api one: the flags apply.
    served = {"engine": {"type": "vllm", "model": "/m"}, "runtime": {"kind": "subprocess"}}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"services": {"main": served}, "output_dir": str(tmp_path / "out")}))
    result = _invoke(
        "echo", "run", "--runtime", "subprocess", "-C", path, "--model-url", "http://h/v1",
        "-O", "workloads[0].tasks=[a]",
        "-O", "services.main={engine: {type: api, url: 'http://h/v1'}}", "--dry-run",
    )  # fmt: skip
    assert result.exit_code == 0, result.output


def test_model_flags_do_not_apply_to_a_launched_service(tmp_path):
    served = {"engine": {"type": "vllm", "model": "/m"}, "runtime": {"kind": "subprocess"}}
    config = _config(
        tmp_path, {"main": served}, [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]}]
    )
    result = _invoke("run", "-C", config, "--model-id", "M", "--dry-run")
    _usage_error(result, "describe an api service, but the config's services.main is a 'vllm' engine")


def test_model_flags_on_a_config_whose_workloads_use_main_are_fine(tmp_path, _cache):
    config = _config(tmp_path, {"main": _API}, [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]}])
    assert _invoke("run", "-C", config, "--model-id", "N", "--dry-run").exit_code == 0


def test_a_backend_plugin_this_command_does_not_run_is_a_usage_error(tmp_path):
    plugin = ("--backend-plugin", "test_backend_info:_Bare")
    run = _invoke("echo", "run", "--runtime", "subprocess", "--tasks", "a", *plugin, "-o", tmp_path / "o", "--dry-run")
    _usage_error(run, "--backend-plugin loads the backend 'bare', but this command runs echo")
    _usage_error(_invoke("echo", "info", *plugin), "--backend-plugin loads the backend 'bare'")
    config = _config(tmp_path, {}, [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]}])
    _usage_error(_invoke("run", "-C", config, *plugin, "--dry-run"), "but this command runs echo")


def test_envs_clean_refuses_a_name_that_matches_nothing(tmp_path, _cache):
    _usage_error(
        _invoke("envs", "clean", "lm-evall", "--force"), "no backend and no cached virtualenv named 'lm-evall'"
    )
    assert _invoke("envs", "clean", "lm-eval", "--force").exit_code == 0  # installed: "nothing to remove" is true


# ---- a workload that would run nothing -----------------------------------------------------


def test_a_workload_with_no_tasks_is_refused(tmp_path):
    result = _invoke("echo", "run", "--runtime", "subprocess", "-o", tmp_path / "o", "--dry-run")
    assert (
        result.exit_code == ExitCode.ERROR and "workload 'echo' has no tasks, so it would run nothing" in result.output
    )
    with pytest.raises(ConfigError, match="has no tasks"):
        Evaluator().plan(
            EvalRequest.for_backend(
                "lm-eval", [], service=ServiceConfig(engine=ApiEngine(url="http://h")), runtime=SubprocessRuntimeSpec()
            )
        )


def test_nemo_quick_mode_runs_its_bench_without_tasks(monkeypatch):
    monkeypatch.setattr(NemoBackend, "unsupported_hosts", {})  # the plan, as it is where nel runs
    request = EvalRequest.for_backend(
        "nemo",
        [],
        service=ServiceConfig(engine=ApiEngine(url="http://h/v1", id="M")),
        args={"bench": "gsm8k"},
        runtime=SubprocessRuntimeSpec(),
    )
    assert Evaluator().plan(request).workload("nemo").phases


# ---- a value that replaces one set earlier says so -----------------------------------------


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["-O", "output_dir={o}/a", "-O", "output_dir={o}/b"], "-O 'output_dir={o}/b' replaces -O 'output_dir={o}/a'"),
        (["-o", "{o}/a", "-O", "output_dir={o}/b"], "-O 'output_dir={o}/b' replaces --output-dir"),
        (
            ["--model-url", "http://h/v1", "-O", "services.main.engine.url=http://g/v1"],
            "-O 'services.main.engine.url=http://g/v1' replaces --model-url: both set services.main.engine.url",
        ),
    ],
    ids=["-O twice", "flag then -O", "model flag then -O"],
)
def test_a_command_line_value_replaced_by_a_later_one_is_a_warning(tmp_path, _cache, args, message):
    config = _config(tmp_path, {"main": _API}, [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]}])
    result = _invoke("run", "-C", config, "--dry-run", *(a.format(o=tmp_path) for a in args))
    assert result.exit_code == 0, result.output
    assert f"quark-eval: warning: {message.format(o=tmp_path)}" in result.output


def test_the_one_backend_forms_fields_are_claimed_too(tmp_path, _cache):
    result = _invoke(
        "echo",
        "run",
        "--runtime",
        "subprocess",
        "--tasks",
        "a,b",
        "-O",
        "workloads[id=echo].tasks=[c]",
        "-o",
        tmp_path / "o",
        "--dry-run",
    )
    assert "warning: -O 'workloads[id=echo].tasks=[c]' replaces --tasks: both set workloads[0].tasks" in result.output
    with pytest.warns(OverrideReplacedWarning, match=r"replaces for_backend\(tasks=...\)") as caught:
        request = EvalRequest.for_backend(
            "echo", ["a"], overrides={"workloads.0.tasks": ["c"]}, runtime=SubprocessRuntimeSpec()
        )
    assert request.workloads[0].tasks == ["c"]
    assert [str(w.message) for w in caught] == [str(w) for w in request.warnings]
    assert [type(w) for w in Evaluator().plan(request).warnings] == [OverrideReplacedWarning]


def test_replacing_the_selected_backend_is_reported_too(tmp_path, _cache):
    result = _invoke(
        "echo",
        "run",
        "--runtime",
        "subprocess",
        "--tasks",
        "a",
        "-O",
        "workloads.0.backend=lm-eval",
        "-o",
        tmp_path / "o",
        "--dry-run",
    )
    assert (
        "warning: -O 'workloads.0.backend=lm-eval' replaces 'quark-eval echo run': both set workloads[0].backend"
        in result.output
    )
    with pytest.warns(
        OverrideReplacedWarning, match=r"replaces for_backend\(backend=...\): both set workloads\[0\].backend"
    ):
        request = EvalRequest.for_backend(
            "echo", ["a"], overrides={"workloads.0.backend": "lm-eval"}, runtime=SubprocessRuntimeSpec()
        )
    assert request.workloads[0].backend == "lm-eval"


def test_refining_a_value_is_not_replacing_it():
    with warnings.catch_warnings():
        warnings.simplefilter("error", OverrideReplacedWarning)
        EvalRequest.for_backend(
            "echo", ["a"], runtime=SubprocessRuntimeSpec(env={"Y": "2"}), overrides={"workloads.0.runtime.env.X": "1"}
        )
        EvalRequest.for_backend(
            "lm-eval",
            ["a"],
            args={"limit": 1},
            overrides={"workloads.0.args.num_fewshot": 0},
            runtime=SubprocessRuntimeSpec(),
        )


def test_with_overrides_says_only_what_its_own_overrides_replace():
    request = EvalRequest.for_backend("echo", ["a"], runtime=SubprocessRuntimeSpec())
    with pytest.warns(OverrideReplacedWarning) as first:
        request = request.with_overrides({"output_dir": "a"}).with_overrides({"output_dir": "b"})
    assert len(first) == 1 and request.output_dir == "b" and len(request.warnings) == 1


# ---- what a replacement warning says --------------------------------------------------------


def _replacements(*texts):
    """The ``-O`` texts applied in order to a one-backend request; what its warnings say, and
    what the request keeps of them."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        request = EvalRequest.for_backend(
            "echo", ["a"], overrides=Overrides.parse(texts), runtime=SubprocessRuntimeSpec()
        )
    shown = [str(w.message) for w in caught if issubclass(w.category, OverrideReplacedWarning)]
    assert shown == [str(w) for w in request.warnings]
    return shown


def test_a_replaced_api_key_is_in_no_warning():
    key = "services.main.engine.api_key"
    base = "services.main.engine={type: api, url: 'http://h/v1'}"
    [warning] = _replacements(base, f"{key}=sk-first", f"{key}=sk-second")
    assert "sk-first" not in warning and "sk-second" not in warning
    assert (
        warning == f"-O '{key}=<not recorded>' replaces -O '{key}=<not recorded>': both set {key}; the later one wins."
    )


def test_a_secret_inside_a_mapping_an_override_sets_is_in_no_warning():
    first = "services.main.engine={type: api, url: 'http://h/v1', api_key: sk-first}"
    second = "services.main.engine={type: api, url: 'http://g/v1', api_key: sk-second}"
    [warning] = _replacements(first, second)  # both labels carry a key
    assert "sk-first" not in warning and "sk-second" not in warning
    assert warning.count("api_key: <not recorded>") == 2 and "http://g/v1" in warning
    [warning] = _replacements("services.main.engine.url='http://h/v1'", "services.main.engine.type=api", second)
    assert "sk-second" not in warning  # a key in the newer label only
    [warning] = _replacements("workloads.0.runtime.env={HF_TOKEN: hf-secret, A: b}", "workloads.0.runtime.env={A: c}")
    assert "hf-secret" not in warning and "HF_TOKEN: <not recorded>" in warning


def test_a_value_that_is_no_secret_is_shown_as_typed():
    [warning] = _replacements("output_dir=/a", "output_dir=/b")
    assert warning == "-O 'output_dir=/b' replaces -O 'output_dir=/a': both set output_dir; the later one wins."


def test_the_command_line_hides_a_replaced_api_key_too(tmp_path, _cache):
    config = _config(tmp_path, {"main": _API}, [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]}])
    key = "services.main.engine.api_key"
    result = _invoke("run", "-C", config, "--dry-run", "-O", f"{key}=sk-one", "-O", f"{key}=sk-two")
    assert result.exit_code == 0, result.output
    assert "sk-one" not in result.output and "sk-two" not in result.output
    assert f"replaces -O '{key}=<not recorded>': both set {key}" in result.output


# ---- a field refined after its parent was replaced is not replaced again --------------------


def test_refining_a_mapping_that_a_later_override_replaced_is_not_a_replacement():
    pairs = [("workloads.0.args.limit", 1), ("workloads.0.args", {}), ("workloads.0.args.limit", 2)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        request = EvalRequest.for_backend(
            "lm-eval", ["a"], service=ServiceConfig(engine=ApiEngine(url="http://h")), runtime=SubprocessRuntimeSpec()
        )
        request = request.with_overrides(pairs)
    replaced = [str(w.message) for w in caught if issubclass(w.category, OverrideReplacedWarning)]
    assert request.workloads[0].args == {"limit": 2}
    assert len(replaced) == 1
    assert replaced[0].startswith("override 'workloads.0.args' replaces override 'workloads.0.args.limit'")


def test_a_replacement_names_the_newest_claim_it_covers():
    pairs = [("workloads.0.args", {"limit": 1}), ("workloads.0.args.limit", 2), ("workloads.0.args", {})]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        EvalRequest.for_backend(
            "lm-eval",
            ["a"],
            service=ServiceConfig(engine=ApiEngine(url="http://h")),
            overrides=pairs,
            runtime=SubprocessRuntimeSpec(),
        )
    replaced = [str(w.message) for w in caught if issubclass(w.category, OverrideReplacedWarning)]
    assert len(replaced) == 1 and "replaces override 'workloads.0.args.limit'" in replaced[0]


# ---- envs clean measures the cache once ----------------------------------------------------


def test_envs_clean_lists_the_cache_once(tmp_path, _cache, monkeypatch):
    calls = []
    real = Evaluator.environments
    monkeypatch.setattr(Evaluator, "environments", lambda self: calls.append(1) or real(self))
    assert _invoke("envs", "clean", "--force").exit_code == 0
    assert _invoke("envs", "clean", "lm-eval", "--force").exit_code == 0
    assert len(calls) == 2  # one per command, whether or not names were given


def test_a_listing_the_caller_has_is_not_made_again(_cache, monkeypatch):
    ev = Evaluator()
    listing = ev.environments()
    monkeypatch.setattr(Evaluator, "environments", lambda self: pytest.fail("the cache was walked again"))
    assert ev.removable_environments(environments=listing) == [e for e in listing if e.status.removable]
