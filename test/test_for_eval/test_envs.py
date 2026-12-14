# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Per-backend venvs: where a backend's interpreter is, and how its venv gets built.

uv and its subprocesses are faked; nothing is installed.
"""

from __future__ import annotations

import ast
import fnmatch
import re
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from quark_eval import envs
from quark_eval.backend import BackendAdapter, EnvSpec
from quark_eval.command import Command
from quark_eval.errors import BackendInstallWarning, ReducedBuildWarning
from quark_eval.evaluator import Evaluator
from quark_eval.host import Host
from quark_eval.registry import BackendRegistry

# Every backend quark-eval ships or discovers, so a newly added one is checked without editing
# this file.
BACKENDS = BackendRegistry().available()


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    """The cache ``VenvCache.default()`` returns, in a temporary directory."""
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path))
    monkeypatch.delenv("QUARK_EVAL_DEMO_BE_PYTHON", raising=False)
    assert envs.VenvCache.default() == envs.VenvCache(tmp_path / "envs")
    return envs.VenvCache.default()


def _lock(tmp_path, pin="pkg==1"):
    lock = tmp_path / "lock" / pin
    lock.mkdir(parents=True)
    (lock / "pyproject.toml").write_text(f'[project]\nname = "x"\ndependencies = ["{pin}"]\n')
    (lock / "uv.lock").write_text(f"# {pin}\n")
    return lock


def test_resolves_to_a_cache_venv_keyed_by_the_lock_without_creating_it(cache, tmp_path):
    a = cache.interpreter("demo-be", _lock(tmp_path, "pkg==1"))
    b = cache.interpreter("demo-be", _lock(tmp_path, "pkg==2"))
    assert a.parent.parent.parent == cache.root
    assert a.parent.parent.name.startswith("demo-be-")
    assert a != b
    assert not cache.root.exists()


def test_override_wins(cache, monkeypatch, tmp_path):
    monkeypatch.setenv("QUARK_EVAL_DEMO_BE_PYTHON", str(tmp_path / "py"))
    assert cache.interpreter("demo-be", _lock(tmp_path)) == tmp_path / "py"


def test_a_pinned_interpreter_wins_over_the_override_until_the_block_ends(cache, monkeypatch, tmp_path):
    lock = _lock(tmp_path)
    venv_python = cache.interpreter("demo-be", lock)
    monkeypatch.setenv("QUARK_EVAL_DEMO_BE_PYTHON", str(tmp_path / "py"))
    with envs.pin_interpreters({"demo-be": venv_python}):
        assert cache.interpreter("demo-be", lock) == venv_python
        with envs.pin_interpreters({"demo-be": tmp_path / "other"}):  # the innermost pin
            assert cache.interpreter("demo-be", lock) == tmp_path / "other"
        assert cache.interpreter("demo-be", lock) == venv_python
    assert cache.interpreter("demo-be", lock) == tmp_path / "py"


def test_missing_override_interpreter_is_an_error(cache, tmp_path):
    with pytest.raises(RuntimeError, match="QUARK_EVAL_DEMO_BE_PYTHON=.* does not exist"):
        cache.ensure("demo-be", tmp_path / "nope" / "bin" / "python", None)


def test_existing_override_interpreter_is_used_as_is(cache):
    assert cache.ensure("demo-be", Path(sys.executable), None) == Path(sys.executable)


def test_an_override_that_is_not_an_executable_file_is_an_error(cache, tmp_path):
    with pytest.raises(RuntimeError, match=r"QUARK_EVAL_DEMO_BE_PYTHON=.* is not an executable file"):
        cache.ensure("demo-be", tmp_path, None)  # a directory
    plain = tmp_path / "python"
    plain.write_text("not a program")
    plain.chmod(0o644)
    with pytest.raises(RuntimeError, match="is not an executable file"):
        cache.ensure("demo-be", plain, None)


def test_an_override_that_is_not_a_working_python_is_an_error(cache, tmp_path, make_venv):
    fake = make_venv(tmp_path / "fake", startup="sys.stderr.write('not python\\n'); sys.stderr.flush(); os._exit(3)")
    with pytest.raises(RuntimeError, match=r"is not a working Python 3 interpreter: not python"):
        cache.ensure("demo-be", fake, None)
    quiet = make_venv(tmp_path / "quiet", startup="os._exit(0)")  # exits 0 but prints nothing, like /bin/true
    with pytest.raises(RuntimeError, match=r"is not a working Python 3 interpreter: it printed '' for its version"):
        cache.ensure("demo-be", quiet, None)


def test_an_override_without_the_evaluators_package_is_an_error(cache):
    python = Path(sys.executable)
    assert cache.ensure("demo-be", python, None, packages=("pytest",)) == python  # installed here
    with pytest.raises(RuntimeError, match=r"QUARK_EVAL_DEMO_BE_PYTHON=.* does not have no-such-dist installed"):
        cache.ensure("demo-be", python, None, packages=("no-such-dist",))


def test_an_override_must_have_every_evaluator_of_a_backend_that_runs_several(cache):
    # A backend that runs two tools from its venv (swe-bench: swebench and mini-swe-agent): an
    # override with the first and not the second would fail only when the second's phase starts.
    python = Path(sys.executable)
    assert cache.ensure("demo-be", python, None, packages=("pytest", "pydantic")) == python
    with pytest.raises(RuntimeError, match=r"does not have no-such-agent installed; install the backend's locked"):
        cache.ensure("demo-be", python, None, packages=("pytest", "no-such-agent"))
    with pytest.raises(RuntimeError, match=r"does not have no-such-dist and no-such-agent installed"):
        cache.ensure("demo-be", python, None, packages=("no-such-dist", "pytest", "no-such-agent"))


def test_an_override_in_a_python_2_virtualenv_is_an_error(cache, tmp_path, make_venv):
    python = make_venv(tmp_path / "py2", version="2.7.18")  # runs fine; only its pyvenv.cfg is wrong
    with pytest.raises(RuntimeError, match=r"is not a working Python 3 interpreter: its pyvenv.cfg says Python 2\.7"):
        cache.ensure("demo-be", python, None)


def test_the_checks_run_the_interpreter_in_the_workloads_environment(cache, tmp_path, monkeypatch):
    # Another Python's PYTHONHOME would break a good interpreter, and its PYTHONPATH lend a bad one
    # a package the workload, which runs without them (backend_environ), could not import.
    lent = tmp_path / "lent"
    (lent / "lent_dist-1.0.dist-info").mkdir(parents=True)
    (lent / "lent_dist-1.0.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: lent-dist\nVersion: 1.0\n")
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "no-such-home"))
    monkeypatch.setenv("PYTHONPATH", str(lent))
    python = Path(sys.executable)
    assert cache.ensure("demo-be", python, None) == python
    with pytest.raises(RuntimeError, match="does not have lent-dist installed"):
        cache.ensure("demo-be", python, None, packages=("lent-dist",))


def test_a_relative_override_is_taken_from_where_quark_eval_started(cache, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QUARK_EVAL_DEMO_BE_PYTHON", str(Path("v3") / "python"))
    assert cache.interpreter("demo-be", tmp_path / "lock") == tmp_path / "v3" / "python"


def test_the_static_checks_run_nothing(tmp_path, monkeypatch):
    def no_process(*args, **kwargs):
        raise AssertionError("check_static started a process")

    monkeypatch.setattr("subprocess.run", no_process)
    envs.InterpreterOverride("QUARK_EVAL_DEMO_BE_PYTHON", Path(sys.executable)).check_static()


def test_an_override_name_is_the_uppercased_backend_or_engine_name():
    assert envs.override_var("lm-eval") == "QUARK_EVAL_LM_EVAL_PYTHON"
    assert envs.override_var("onnxruntime-genai") == "QUARK_EVAL_ONNXRUNTIME_GENAI_PYTHON"
    assert envs.override_var("vllm") == "QUARK_EVAL_VLLM_PYTHON"


def _fake_uv(monkeypatch, *, fail=False):
    calls: list[tuple[list[str], str]] = []
    real_run = subprocess.run

    def run(argv, **kwargs):
        if argv[0] != "/usr/bin/uv":  # not a build: a check of an interpreter runs for real
            return real_run(argv, **kwargs)
        env_dir = Path(kwargs["env"]["UV_PROJECT_ENVIRONMENT"])
        calls.append((argv, str(env_dir)))
        assert envs.Venv(env_dir).is_being_built  # the build holds the venv's lock
        envs.Venv(env_dir).python.parent.mkdir(parents=True)
        envs.Venv(env_dir).python.touch()
        return subprocess.CompletedProcess(argv, 1 if fail else 0, "", "boom: no such package" if fail else "")

    monkeypatch.setattr(envs, "find_uv_bin", lambda: "/usr/bin/uv")
    monkeypatch.setattr(envs.subprocess, "run", run)
    return calls


def test_builds_the_venv_from_the_lock_once(cache, monkeypatch, tmp_path):
    calls = _fake_uv(monkeypatch)
    lock = _lock(tmp_path)
    py = cache.interpreter("demo-be", lock)
    with pytest.warns(BackendInstallWarning) as warned:
        assert cache.ensure("demo-be", py, lock) == py
    assert calls == [
        (
            ["/usr/bin/uv", "sync", "--frozen", "--quiet", "--system-certs", "--project", str(lock)],
            str(py.parent.parent),
        )
    ]
    # The install the user accepted says so, where, and only when it installs.
    assert [str(w.message) for w in warned] == [
        f"installing 'demo-be' and its dependencies, as its lock pins them (and the Python it needs, if this machine "
        f"has none), into {py.parent.parent}, as accepted. Later runs reuse it while its lock is unchanged; "
        f"`{Command.of('envs clean')}` removes what no run uses."
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", BackendInstallWarning)
        cache.ensure("demo-be", py, lock)
    assert len(calls) == 1
    assert not envs.Venv(py.parent.parent).is_being_built


def test_a_lock_that_installs_no_package_builds_without_a_warning(cache, monkeypatch, tmp_path):
    calls = _fake_uv(monkeypatch)
    lock = _lock(tmp_path)
    (lock / "pyproject.toml").write_text('[project]\nname = "x"\ndependencies = []\n')
    with warnings.catch_warnings():
        warnings.simplefilter("error", BackendInstallWarning)
        cache.ensure("demo-be", cache.interpreter("demo-be", lock), lock)
    assert len(calls) == 1


def test_every_backend_but_echo_installs_packages():
    # echo is quark-eval's own demo: its venv is Python alone, so building it is no install to opt in to.
    installs = {name: envs.Venv.installs_packages(BackendRegistry().resolve(name).lock) for name in BACKENDS}
    assert {name for name, does in installs.items() if not does} == {"echo"}


def test_the_lock_picks_the_python_not_the_callers_settings(cache, monkeypatch, tmp_path):
    seen: dict[str, str] = {}

    def run(argv, **kwargs):
        seen.update(kwargs["env"])
        return subprocess.CompletedProcess(argv, 1, "", "stop here")

    monkeypatch.setattr(envs, "find_uv_bin", lambda: "/usr/bin/uv")
    monkeypatch.setattr(envs.subprocess, "run", run)
    monkeypatch.setenv("UV_PYTHON", "/opt/python/bin/python")
    monkeypatch.setenv("PYTHONPATH", "/opt/python/lib/python3.14/site-packages")
    monkeypatch.setenv("UV_LINK_MODE", "copy")
    lock = _lock(tmp_path)
    with pytest.raises(RuntimeError):
        cache.ensure("demo-be", cache.interpreter("demo-be", lock), lock)
    assert "UV_PYTHON" not in seen and "PYTHONPATH" not in seen
    assert seen["UV_LINK_MODE"] == "copy"  # other uv settings still apply


def test_uv_builds_in_the_environment_the_host_asks_for(cache, monkeypatch, tmp_path):
    seen: dict[str, str] = {}

    def run(argv, **kwargs):
        seen.update(kwargs["env"])
        return subprocess.CompletedProcess(argv, 1, "", "stop here")

    monkeypatch.setattr(envs, "find_uv_bin", lambda: "/usr/bin/uv")
    monkeypatch.setattr(envs.subprocess, "run", run)
    monkeypatch.setattr(type(Host.current()), "build_environ", lambda self, environ: {**environ, "FROM_HOST": "1"})
    lock = _lock(tmp_path)
    with pytest.raises(RuntimeError):
        cache.ensure("demo-be", cache.interpreter("demo-be", lock), lock)
    assert seen["FROM_HOST"] == "1" and seen["UV_PROJECT_ENVIRONMENT"]


def test_a_failed_sync_is_reported_and_rebuilt_next_time(cache, monkeypatch, tmp_path):
    calls = _fake_uv(monkeypatch, fail=True)
    lock = _lock(tmp_path)
    py = cache.interpreter("demo-be", lock)
    with pytest.raises(RuntimeError, match="building the 'demo-be' venv failed(.|\n)*boom: no such package"):
        cache.ensure("demo-be", py, lock)
    with pytest.raises(RuntimeError):
        cache.ensure("demo-be", py, lock)
    assert len(calls) == 2
    assert not envs.Venv(py.parent.parent).is_being_built


def test_a_prepared_env_elsewhere_in_the_cache_is_used_as_is(cache, monkeypatch, tmp_path, make_venv):
    calls = _fake_uv(monkeypatch)
    py = make_venv(cache.root / "prepared-by-hand")  # a working interpreter
    assert cache.ensure("demo-be", py, _lock(tmp_path)) == py
    assert py.exists()
    assert calls == []


def test_a_ready_venv_whose_interpreter_is_gone_is_rebuilt(cache, monkeypatch, tmp_path):
    calls = _fake_uv(monkeypatch)
    lock = _lock(tmp_path)
    py = cache.interpreter("demo-be", lock)
    cache.ensure("demo-be", py, lock)
    py.unlink()
    assert cache.ensure("demo-be", py, lock) == py
    assert len(calls) == 2


def test_concurrent_runs_build_the_venv_once(cache, monkeypatch, tmp_path):
    calls = _fake_uv(monkeypatch)
    fake_run = envs.subprocess.run

    def slow_run(argv, **kwargs):
        time.sleep(0.2)  # long enough for the other thread to reach the lock
        return fake_run(argv, **kwargs)

    monkeypatch.setattr(envs.subprocess, "run", slow_run)
    lock = _lock(tmp_path)
    py = cache.interpreter("demo-be", lock)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: cache.ensure("demo-be", py, lock), range(2)))
    assert results == [py, py]
    assert len(calls) == 1


def test_quark_eval_ships_its_own_uv():
    assert Path(envs.find_uv_bin()).is_file()


def test_dist_version_asks_the_backend_interpreter(tmp_path):
    assert envs.dist_version(Path(sys.executable), "pytest") == pytest.__version__
    assert envs.dist_version(Path(sys.executable), "no-such-dist-xyz") == "?"
    assert envs.dist_version(tmp_path / "missing-python", "pytest") == "?"


class _Demo(BackendAdapter):
    layers = frozenset()

    def pins(self, request, wl):
        return {}

    name = "demo-be"

    def capabilities(self): ...

    def build_invocation(self, request, wl, workdir): ...

    def parse_output(self, request, wl, run_dir): ...


def test_backend_default_env_is_its_own_venv(cache, tmp_path):
    lock = _lock(tmp_path)
    demo = type("Locked", (_Demo,), {"lock": lock})()
    expected = EnvSpec(python=cache.interpreter("demo-be", lock), lock=lock, backend="demo-be", cache=cache)
    assert demo.native_env() == expected


def test_a_backend_without_a_lock_must_say_how_it_runs():
    with pytest.raises(NotImplementedError, match="set `lock`"):
        _Demo().native_env()


@pytest.mark.parametrize("name", BACKENDS)
def test_every_backend_ships_a_locked_environment(name):
    tomllib = pytest.importorskip("tomllib")
    backend = BackendRegistry().resolve(name)
    assert backend.lock is not None, f"backend '{name}' has no lock: give it a pyproject.toml + uv.lock"
    project = tomllib.loads((backend.lock / "pyproject.toml").read_text())
    locked = {p["name"]: p for p in tomllib.loads((backend.lock / "uv.lock").read_text())["package"]}
    assert project["tool"]["uv"]["package"] is False
    for requirement in project["project"]["dependencies"]:
        name = re.match(r"[A-Za-z0-9._-]+", requirement).group(0)
        assert name in locked, f"{name} is not in {backend.lock / 'uv.lock'}"
    if backend.accelerated:
        extras = [a.value for a in envs.Accelerator]
        assert set(project["project"]["optional-dependencies"]) >= set(extras)
        conflicts = project["tool"]["uv"]["conflicts"]
        assert conflicts[0] == [{"extra": a} for a in extras]
        # An optional extra adds to its accelerator's build, and to no other's.
        optional = envs.OptionalExtra.of(backend.lock)
        others = [[{"extra": a}, {"extra": o.name}] for o in optional for a in extras if a != o.accelerator]
        assert sorted(conflicts[1:], key=str) == sorted(others, key=str)


@pytest.mark.parametrize("name", BACKENDS)
def test_every_backend_defaults_to_its_managed_venv(name, cache, monkeypatch):
    # Never the caller's interpreter, PATH or any other user environment: the override is the
    # user's explicit, external choice, so with none set the pinned venv is the only answer.
    monkeypatch.delenv(envs.override_var(name), raising=False)
    env = BackendRegistry().resolve(name).native_env()
    assert env.managed, f"backend '{name}' defaults to {env.python}, not its managed venv"
    assert env.python.is_relative_to(cache.root)


def test_an_override_is_not_the_managed_venv(cache, monkeypatch):
    monkeypatch.setenv(envs.override_var("echo"), sys.executable)
    env = BackendRegistry().resolve("echo").native_env()
    assert env.python == Path(sys.executable)
    assert not env.managed


def test_accelerator_override_and_validation(monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    assert envs.Accelerator.detect() == "rocm"
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "tpu")
    with pytest.raises(ValueError, match="QUARK_EVAL_ACCELERATOR='tpu'; use one of cpu, cuda, cuda12, rocm"):
        envs.Accelerator.detect()


@pytest.mark.parametrize(("loaded", "expected"), [({"rocm", "cuda"}, "rocm"), ({"cuda"}, "cuda"), (set(), "cpu")])
def test_accelerator_detection(monkeypatch, tmp_path, loaded, expected):
    monkeypatch.delenv(envs.ACCELERATOR_VAR, raising=False)
    drivers = {name: tmp_path / name for name in ("rocm", "cuda")}
    for name in loaded:
        drivers[name].touch()
    monkeypatch.setattr(type(Host.current()), "drivers", drivers)
    assert envs.Accelerator.detect() == expected


def test_the_host_names_only_drivers_of_known_accelerators():
    assert set(Host.current().drivers) <= {a.value for a in envs.Accelerator}


def test_an_accelerated_backend_gets_one_venv_per_accelerator(monkeypatch, tmp_path):
    calls = _fake_uv(monkeypatch)
    lock = _lock(tmp_path)
    demo = type("Accelerated", (_Demo,), {"lock": lock, "accelerated": True})()
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    rocm = demo.native_env()
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    cpu = demo.native_env()
    assert rocm.python != cpu.python
    assert rocm.python.parent.parent.name.endswith("-rocm")
    rocm.ensure()
    assert calls[0][0][-2:] == ["--extra", "rocm"]


_INDEX = "https://index.example/simple/"


def _lock_with_an_optional_extra(tmp_path, name="extra"):
    """A lock whose extra ``name`` adds to rocm from ``_INDEX``, as lm-eval's hip-ep does."""
    lock = tmp_path / "lock" / "optional"
    lock.mkdir(parents=True)
    (lock / "pyproject.toml").write_text(
        '[project]\nname = "x"\ndependencies = ["pkg==1"]\n'
        f'[project.optional-dependencies]\nrocm = ["torch==2"]\n"{name}" = ["plugin==3"]\n'
        f'[[tool.uv.index]]\nname = "own"\nurl = "{_INDEX}"\nexplicit = true\n'
        f'[tool.quark-eval.optional-extras."{name}"]\naccelerator = "rocm"\nindex = "own"\nlabel = "the plugin"\n'
        'without = "the plugin cannot run"\n'
    )
    (lock / "uv.lock").write_text("# optional\n")
    return lock


def _accelerated(lock):
    return type("Accelerated", (_Demo,), {"lock": lock, "accelerated": True})()


def test_an_optional_extra_is_added_when_its_index_answers(monkeypatch, tmp_path):
    calls = _fake_uv(monkeypatch)
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    env = _accelerated(_lock_with_an_optional_extra(tmp_path)).native_env()
    assert env.extras == ("extra",) and env.left_out == ()
    assert env.python.parent.parent.name.endswith("-rocm+extra")
    env.ensure()
    assert calls[0][0][-4:] == ["--extra", "rocm", "--extra", "extra"]
    assert env.managed_venv is not None and env.managed_venv.extras == ("extra",)


def test_an_optional_extra_whose_index_does_not_answer_is_left_out_and_the_plan_says_why(monkeypatch, tmp_path):
    calls = _fake_uv(monkeypatch)
    monkeypatch.setattr(envs.OptionalExtra, "unreachable", lambda self: "[Errno -2] Name or service not known")
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    env = _accelerated(_lock_with_an_optional_extra(tmp_path)).native_env()
    assert env.extras == ()
    assert env.python.parent.parent.name.endswith("-rocm")  # the rocm build all the same
    [left_out] = env.left_out
    assert str(left_out.warning("demo-be")) == (
        f"backend 'demo-be': {_INDEX} does not answer from this machine ([Errno -2] Name or service not known), so "
        "its rocm venv is built without the 'extra' extra (the plugin): the plugin cannot run. Where that index "
        "answers, the venv is built with it."
    )
    env.ensure()
    assert calls[0][0][-2:] == ["--extra", "rocm"]


def test_a_venv_built_with_an_optional_extra_is_kept_without_asking_its_index(monkeypatch, tmp_path):
    _fake_uv(monkeypatch)
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    backend = _accelerated(_lock_with_an_optional_extra(tmp_path))
    backend.native_env().ensure()  # built on a machine that reached the index
    monkeypatch.setattr(envs.OptionalExtra, "unreachable", lambda self: pytest.fail("the index was asked"))
    assert backend.native_env().extras == ("extra",)  # offline now, the built venv is the one used


def test_an_optional_extra_is_only_for_its_own_accelerator_and_never_for_an_interpreter_of_the_users(
    monkeypatch, tmp_path
):
    backend = _accelerated(_lock_with_an_optional_extra(tmp_path))
    monkeypatch.setattr(envs.OptionalExtra, "unreachable", lambda self: pytest.fail("the index was asked"))
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    assert (backend.native_env().extras, backend.native_env().left_out) == ((), ())
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    monkeypatch.setenv(envs.override_var("demo-be"), sys.executable)
    assert (backend.native_env().extras, backend.native_env().left_out) == ((), ())


def test_a_pinned_venv_keeps_the_optional_extras_its_name_says_whatever_the_override_and_the_index_say_by_then(
    monkeypatch, tmp_path
):
    """A plan runs on the interpreter it recorded (``pin_interpreters``): an override set, or the index gone, between
    the plan and the run changes neither the venv's extras nor that it is quark-eval's own."""
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    backend = _accelerated(_lock_with_an_optional_extra(tmp_path))
    planned = backend.native_env()
    assert planned.extras == ("extra",)
    monkeypatch.setenv(envs.override_var("demo-be"), sys.executable)
    monkeypatch.setattr(envs.OptionalExtra, "unreachable", lambda self: pytest.fail("the index was asked"))
    with envs.pin_interpreters({"demo-be": planned.python}):
        live = backend.native_env()
    assert (live.python, live.extras, live.left_out) == (planned.python, ("extra",), ())
    assert live.managed_venv == planned.managed_venv is not None


def test_a_pinned_interpreter_that_is_no_venv_of_the_cache_gets_no_optional_extra(monkeypatch, tmp_path):
    """An image's ``python`` (a backend in a container of its own image) builds no venv: no extra, no index asked."""
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    monkeypatch.setattr(envs.OptionalExtra, "unreachable", lambda self: pytest.fail("the index was asked"))
    with envs.pin_interpreters({"demo-be": Path("python")}):
        env = _accelerated(_lock_with_an_optional_extra(tmp_path)).native_env()
    assert (env.python, env.extras, env.left_out, env.managed) == (Path("python"), (), (), False)


@pytest.mark.parametrize("name", ["hip_ep", "hip.ep", "-hip", "Hip-ep"])
def test_an_optional_extra_is_named_as_a_venvs_name_carries_it(tmp_path, name):
    lock = _lock_with_an_optional_extra(tmp_path, name)
    with pytest.raises(ValueError, match=re.escape(f"[tool.quark-eval.optional-extras.{name}]: an optional extra's")):
        envs.OptionalExtra.of(lock)


def test_envs_build_says_a_venv_is_built_without_an_optional_extra(monkeypatch, tmp_path):
    calls = _fake_uv(monkeypatch)
    monkeypatch.setattr(envs.OptionalExtra, "unreachable", lambda self: "[Errno -2] Name or service not known")
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    backend = _accelerated(_lock_with_an_optional_extra(tmp_path))
    evaluator = Evaluator(cache_dir=tmp_path / "cache")
    evaluator.registry._extra["demo-be"] = lambda: backend
    with pytest.warns(ReducedBuildWarning, match=r"^backend 'demo-be': .* built without the 'extra' extra"):
        [python] = evaluator.prepare(["demo-be"]).values()
    assert python.parent.parent.name.endswith("-rocm")
    assert calls[0][0][-2:] == ["--extra", "rocm"]


def test_a_venvs_name_says_its_accelerator_and_optional_extras(cache, tmp_path):
    venv = cache.venv("lm-eval", _lock(tmp_path), envs.Accelerator.ROCM, ("hip-ep",))
    assert venv.path.name.endswith("-rocm+hip-ep")
    assert (venv.backend, venv.accelerator, venv.extras) == ("lm-eval", envs.Accelerator.ROCM, ("hip-ep",))
    assert len(venv.lock_digest or "") == 12
    plain = cache.venv("lm-eval", _lock(tmp_path, "pkg==2"), envs.Accelerator.CPU)
    assert (plain.accelerator, plain.extras) == (envs.Accelerator.CPU, ())


def test_both_builds_of_an_accelerator_with_an_optional_extra_are_current(cache, tmp_path):
    lock = _lock_with_an_optional_extra(tmp_path)
    builds = cache.builds("demo-be", lock, list(envs.Accelerator))
    assert {(v.accelerator, v.extras) for v in builds} == {
        *((a, ()) for a in envs.Accelerator),
        (envs.Accelerator.ROCM, ("extra",)),
    }


@pytest.mark.parametrize(
    ("raised", "reason"),
    [
        (urllib.error.HTTPError(_INDEX, 404, "Not Found", None, None), None),  # it answered
        (urllib.error.HTTPError(_INDEX, 401, "Unauthorized", None, None), None),
        # The index, or a gateway in front of it, failing: nothing to install from.
        (urllib.error.HTTPError(_INDEX, 502, "Bad Gateway", None, None), "HTTP 502 Bad Gateway"),
        (urllib.error.HTTPError(_INDEX, 503, "Service Unavailable", None, None), "HTTP 503 Service Unavailable"),
        # A host there, with a certificate this Python does not trust: uv's build trusts it, or says why it does not.
        (urllib.error.URLError(ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED]")), None),
        (urllib.error.URLError(OSError(-2, "Name or service not known")), "[Errno -2] Name or service not known"),
        (TimeoutError("timed out"), "timed out"),
    ],
)
def test_an_index_answers_unless_it_fails_or_cannot_be_reached(monkeypatch, raised, reason):
    def urlopen(request, timeout):
        assert (request.full_url, request.get_method(), timeout) == (_INDEX, "HEAD", envs.OptionalExtra.TIMEOUT)
        raise raised

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    envs._unreachable.cache_clear()
    try:
        assert envs._unreachable(_INDEX) == reason
    finally:
        envs._unreachable.cache_clear()


def test_a_plain_backend_ignores_the_accelerator(monkeypatch, tmp_path):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    env = type("Plain", (_Demo,), {"lock": _lock(tmp_path)})().native_env()
    assert env.accelerator is None


def _quark_eval_names(paths) -> dict[str, list[str]]:
    """Every ``QUARK_EVAL_*`` variable name the code in ``paths`` spells, by where: a string that is
    exactly such a name, or an f-string that builds one (its interpolations as ``*``). Docstrings and
    messages (prose around a name) are not code that reads or sets a variable."""
    found: dict[str, list[str]] = {}
    for path in paths:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr):
                name = "".join(part.value if isinstance(part, ast.Constant) else "*" for part in node.values)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                name = node.value
            else:
                continue
            if re.fullmatch(r"QUARK_EVAL_[A-Z0-9_*]*[A-Z0-9]", name):
                found.setdefault(name, []).append(f"{Path(path).name}:{node.lineno}")
    return found


def _undeclared(found: dict[str, list[str]]) -> dict[str, list[str]]:
    declared = envs.QuarkEvalEnv.READ
    return {
        name: where
        for name, where in found.items()
        if name not in declared and not any(fnmatch.fnmatchcase(name, pattern) for pattern in declared)
    }


def test_every_quark_eval_variable_the_package_spells_is_declared():
    """``QuarkEvalEnv`` cannot go stale: a ``QUARK_EVAL_*`` name read or set anywhere in the package
    must be declared in ``READ`` (quark-eval reads it from this machine's environment, so a result
    records it)."""
    found = _quark_eval_names(sorted(Path(envs.__file__).parent.rglob("*.py")))
    assert {"QUARK_EVAL_ACCELERATOR", "QUARK_EVAL_CACHE", "QUARK_EVAL_*_PYTHON"} <= set(found)  # the scan sees them
    assert not _undeclared(found), (
        f"undeclared quark-eval variables: {_undeclared(found)}; add each to QuarkEvalEnv.READ"
    )


def test_the_declaration_check_finds_a_variable_nobody_declared(tmp_path):
    module = tmp_path / "new.py"
    module.write_text(
        '"""Reads QUARK_EVAL_NOT_A_VARIABLE in prose only."""\n'
        "import os\n"
        'NEW = os.environ.get("QUARK_EVAL_NEW_SETTING")\n'
        'OLD = os.environ.get("QUARK_EVAL_CACHE")\n'
        'BUILT = f"QUARK_EVAL_{NEW}_LEVEL"\n',
        encoding="utf-8",
    )
    assert _undeclared(_quark_eval_names([module])) == {
        "QUARK_EVAL_NEW_SETTING": ["new.py:3"],
        "QUARK_EVAL_*_LEVEL": ["new.py:5"],
    }


def test_quark_eval_reads_its_declared_variables_and_no_other_with_its_prefix():
    environ = {
        "QUARK_EVAL_ACCELERATOR": "cpu",
        "QUARK_EVAL_LM_EVAL_PYTHON": "/venv/bin/python",
        "QUARK_EVAL_E2E_RUN_ID": "ci-42",
        "HF_HOME": "/hf",
    }
    assert envs.QuarkEvalEnv.read(environ) == {
        "QUARK_EVAL_ACCELERATOR": "cpu",
        "QUARK_EVAL_LM_EVAL_PYTHON": "/venv/bin/python",
    }
