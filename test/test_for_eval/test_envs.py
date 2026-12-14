# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Per-backend venvs: where a backend's interpreter is, and how its venv gets built.

uv and its subprocesses are faked; nothing is installed.
"""

from __future__ import annotations

import ast
import fnmatch
import importlib.util
import re
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from quark_eval import envs
from quark_eval.backend import BackendAdapter, EnvSpec
from quark_eval.command import Command
from quark_eval.errors import BackendInstallWarning
from quark_eval.host import Host
from quark_eval.registry import BackendRegistry

# Every backend quark-eval ships or discovers, so a newly added one is checked without editing
# this file.
BACKENDS = BackendRegistry().available()

ROOT = Path(__file__).resolve().parent.parent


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
        assert project["tool"]["uv"]["conflicts"] == [[{"extra": a} for a in extras]]


@pytest.fixture
def check_pins(monkeypatch):
    """scripts/check_pins.py: the pin rule CI runs, and the requirements it leaves unpinned."""
    pytest.importorskip("tomllib")
    spec = importlib.util.spec_from_file_location("check_pins", ROOT / "scripts" / "check_pins.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_pins", module)  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


SHA = "d6de8164" * 5


@pytest.mark.parametrize(
    ("requirement", "pinned"),
    [
        ("evalscope==1.14.0", True),
        ("torch==2.15.0+cpu", True),
        (f"lm-eval[hf,api] @ git+https://github.com/org/repo.git@{SHA}", True),
        (f"lm-eval @ git+https://github.com/org/repo.git@{SHA.upper()}", True),
        (f"lm-eval @ git+https://github.com/org/repo.git@{SHA}#subdirectory=pkg", True),
        ("evalscope", False),
        ("evalscope>=1.14", False),
        ("evalscope==1.*", False),
        ("evalscope===1.14.0", False),
        ("evalscope>=1.14,==1.14.0", False),
        ("lm-eval @ git+https://github.com/org/repo.git@main", False),
        ("lm-eval @ git+https://github.com/org/repo.git@d6de816", False),
        (f"lm-eval @ https://example.com/lm_eval.tar.gz@{SHA}", False),
    ],
)
def test_what_counts_as_pinned(check_pins, requirement, pinned):
    assert check_pins.ProjectPins.is_pinned(requirement) is pinned


@pytest.mark.parametrize("name", BACKENDS)
def test_every_backend_pins_what_defines_its_results(check_pins, name):
    # uv.lock pins every package, but rebuilding it, `uv lock --upgrade` or another package's bump
    # can move a bare or ranged requirement: the exact pin makes changing an evaluator, or the
    # runtime it runs models with, a deliberate edit that fails loudly otherwise.
    pins = check_pins.ProjectPins(BackendRegistry().resolve(name).lock)
    assert not pins.stale(), f"UNPINNED lists {pins.stale()}, which backend '{name}' does not require"
    assert not pins.loose(), (
        f"backend '{name}' does not pin {pins.loose()}: use name==version, or a git URL at a full commit SHA"
    )


def test_every_engine_pins_what_defines_its_results(check_pins):
    # The model server defines the results as much as the evaluator does.
    engines = check_pins.ProjectPins.under(check_pins.ENGINES)
    assert engines, "no engine environment found"
    for pins in engines:
        assert not pins.stale(), f"UNPINNED lists {pins.stale()}, which engine '{pins.name}' does not require"
        assert not pins.loose(), (
            f"engine '{pins.name}' does not pin {pins.loose()}: use name==version, or a git URL at a full commit SHA"
        )


def _project(root, name, *requirements):
    (root / name).mkdir(parents=True)
    listed = ", ".join(f'"{r}"' for r in requirements)
    (root / name / "pyproject.toml").write_text(
        f"[project]\ndependencies = []\n[project.optional-dependencies]\nx = [{listed}]\n"
    )
    return root / name


def test_an_unpinned_entry_can_be_a_glob(check_pins, tmp_path, monkeypatch):
    # One entry for a family of packages that share a reason, such as a device package per GPU family.
    monkeypatch.setitem(check_pins.UNPINNED, ("globs", "amd-torch-device-*"), "one per GPU family")
    devices = ["amd-torch-device-gfx90a", "amd-torch-device-gfx942"]
    pins = check_pins.ProjectPins(_project(tmp_path, "globs", "vllm==0.33.0", *devices))
    assert pins.unpinned() == devices and not pins.loose() and not pins.stale()
    assert pins.why_unpinned("amd-torch-device-gfx942") == "one per GPU family"
    # The same glob is not listed for another project: its bare vllm is loose.
    other = check_pins.ProjectPins(_project(tmp_path, "other", "vllm"))
    assert other.loose() == ["vllm"] and not other.unpinned()


def test_a_glob_that_matches_nothing_is_stale(check_pins, tmp_path, monkeypatch):
    monkeypatch.setitem(check_pins.UNPINNED, ("globs", "nothing-*"), "matches no requirement")
    pins = check_pins.ProjectPins(_project(tmp_path, "globs", "vllm==0.33.0"))
    assert pins.stale() == ["nothing-*"]


def _backend(tmp_path, extra="", lock=""):
    """A backend folder pinning ``numpy`` exactly, with ``extra`` appended to its pyproject.toml
    and ``lock`` to its uv.lock."""
    folder = tmp_path / "demo"
    folder.mkdir()
    pyproject = '[project]\nname = "demo"\nversion = "0"\ndependencies = ["numpy==2.1.0"]\n'
    (folder / "pyproject.toml").write_text(pyproject + extra)
    numpy = '[[package]]\nname = "numpy"\nversion = "2.1.0"\nsource = { registry = "https://pypi.org/simple" }\n'
    project = '[[package]]\nname = "demo"\nversion = "0"\nsource = { virtual = "." }\n'
    (folder / "uv.lock").write_text(f"version = 1\n\n{project}\n{numpy}\n{lock}")
    return folder


@pytest.mark.parametrize(
    "extra",
    [
        '[project.optional-dependencies]\ncuda = ["torch>=2"]\n',
        '[dependency-groups]\ndev = ["pytest"]\n',
        '[tool.uv]\noverride-dependencies = ["urllib3>=2"]\n',
        '[tool.uv]\nconstraint-dependencies = ["urllib3<3"]\n',
    ],
)
def test_every_place_that_lists_requirements_is_checked(check_pins, tmp_path, extra):
    assert check_pins.ProjectPins(_backend(tmp_path, extra)).loose()


@pytest.mark.parametrize(
    "git",
    [
        f"https://x/y.git?rev={SHA}#{SHA}",
        f"https://x/y.git?subdirectory=python%2Fpkg&rev={SHA}#{SHA}",  # as uv locks a #subdirectory= pin
    ],
)
def test_a_backend_pinned_in_its_pyproject_and_lock_passes(check_pins, tmp_path, git):
    lock = f'[[package]]\nname = "y"\nversion = "1.0"\nsource = {{ git = "{git}" }}\n'
    pins = check_pins.ProjectPins(_backend(tmp_path, lock=lock))
    assert (pins.loose(), pins.unlocked()) == ([], [])


@pytest.mark.parametrize(
    "source",
    [
        f'git = "https://x/y.git?branch=main#{SHA}"',
        f'git = "https://x/y.git?tag=v1#{SHA}"',
        f'git = "https://x/y.git#{SHA}"',
        'git = "https://x/y.git?rev=abc1234#abc1234"',
        f'git = "https://x/y.git?subdirectory=pkg&branch=main#{SHA}"',
        f'git = "https://x/y.git?rev={SHA}#{"b" * 40}"',
        'url = "https://example.com/y-1.0.tar.gz"',
        'path = "../y"',
        'directory = "../y"',
        'editable = "../y"',
    ],
)
def test_a_lock_source_that_is_not_an_index_or_a_full_sha_fails(check_pins, tmp_path, source):
    lock = f'[[package]]\nname = "y"\nversion = "1.0"\nsource = {{ {source} }}\n'
    [problem] = check_pins.ProjectPins(_backend(tmp_path, lock=lock)).unlocked()
    assert problem.startswith("y ")


def test_a_lock_entry_from_an_index_without_a_version_fails(check_pins, tmp_path):
    lock = '[[package]]\nname = "y"\nsource = { registry = "https://pypi.org/simple" }\n'
    assert check_pins.ProjectPins(_backend(tmp_path, lock=lock)).unlocked() == ["y has no locked version"]


@pytest.mark.parametrize("name", BACKENDS)
def test_every_backend_lock_is_pinned(check_pins, name):
    assert check_pins.ProjectPins(BackendRegistry().resolve(name).lock).unlocked() == []


def test_every_engine_lock_is_pinned(check_pins):
    engines = check_pins.ProjectPins.under(check_pins.ENGINES)
    assert engines, "no engine environment found"
    for pins in engines:
        assert pins.unlocked() == [], pins.name


def test_ci_flags_every_requirement_left_unpinned(check_pins, tmp_path, monkeypatch, capsys):
    # Unpinned on purpose is allowed, never silent: a banner in the log, a warning annotation on
    # its pyproject.toml line and a row in the job summary, on every CI run.
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    report = check_pins.PinReport(check_pins.ProjectPins.all())
    assert report.run() == 0
    out = capsys.readouterr().out
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert f"{len(report.unpinned())} requirement(s) NOT pinned" in out
    # One glob entry can match several requirements, so there are at least as many as entries.
    assert len(report.unpinned()) >= len(check_pins.UNPINNED)
    for project, requirement, _ in report.unpinned():
        assert f"::warning {project.where(requirement)}," in out
        assert f"| {project.name} | `{Requirement(requirement).name}` |" in summary


def test_ci_fails_on_a_loose_requirement(check_pins, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    (tmp_path / "be").mkdir()
    (tmp_path / "be" / "pyproject.toml").write_text('[project]\ndependencies = ["evalscope>=1.14"]\n')
    assert check_pins.PinReport([*check_pins.ProjectPins.all(), check_pins.ProjectPins(tmp_path / "be")]).run() == 1
    assert "error: be: 'evalscope>=1.14' is not pinned" in capsys.readouterr().err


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
