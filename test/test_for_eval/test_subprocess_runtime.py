# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``runtime.kind: subprocess``: the vLLM server run from a virtualenv quark-eval builds (or the
user's own), on the base ``ServerRuntime`` (its port, readiness wait and teardown are tested with
the docker runtime). A stand-in ``vllm`` command (a stdlib HTTP server that also spawns a child, like
a TP worker) takes the place of the real one, so nothing here needs a GPU or builds a venv."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import signal
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest
import yaml

from quark_eval import envs, subprocess_runtime
from quark_eval.backend import BackendAdapter, Capabilities, EnvSpec, Invocation, Phase
from quark_eval.command import Command
from quark_eval.config import EvalRequest, ServiceConfig, SubprocessRuntimeSpec
from quark_eval.endpoint import ServedEndpoint
from quark_eval.engines.vllm import VllmServer
from quark_eval.envs import Accelerator, VenvCache
from quark_eval.errors import (
    EnvironmentBuildError,
    InstallNotAcceptedError,
    InterpreterChangedWarning,
    InterpreterOverrideError,
    ServerStartError,
    ServerWarning,
    UnmanagedInterpreterWarning,
)
from quark_eval.evaluator import Evaluator
from quark_eval.glibc_floor import GlibcFloor
from quark_eval.host import Host, HostSupport
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.process_owner import Process, ProcessOwner, ProcessState
from quark_eval.registry import BackendRegistry
from quark_eval.result import BackendRun
from quark_eval.runtime import ServiceRuntime
from quark_eval.server_monitor import ServerMonitor
from quark_eval.server_registry import ServerRecord, ServerRegistry
from quark_eval.servers import EngineServer, LaunchedServers, ServerRuntime
from quark_eval.subprocess_runtime import SubprocessRuntime

# The runtime is refused on Windows (tests/test_runtime.py checks that there); these need a POSIX stand-in.
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in vllm is a POSIX script")
VAR = envs.override_var("vllm")

# The stand-in ``vllm``: ``vllm serve <model> --host H --port P``. It answers /health, and spawns a
# child (a TP worker) whose pid it writes where $CHILD_PID_FILE says.
_FAKE_VLLM = """#!{python}
import http.server, json, os, subprocess, sys
args = sys.argv[1:]
host, port = args[args.index("--host") + 1], int(args[args.index("--port") + 1])
model = args[args.index("--served-model-name") + 1] if "--served-model-name" in args else args[1]
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
open(os.environ["CHILD_PID_FILE"], "w").write(str(child.pid))
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({{"data": [{{"id": model}}]}}).encode() if self.path == "/v1/models" else b""
        self.send_response(200 if self.path in ("/health", "/v1/models") else 404)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
http.server.HTTPServer((host, port), H).serve_forever()
"""


def _venv(root: Path, *, vllm: bool = True, script: str = _FAKE_VLLM) -> Path:
    """A venv's ``bin``: an interpreter (a link to this one) and, with ``vllm``, the stand-in command."""
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "python").symlink_to(sys.executable)
    if vllm:
        (bin_dir / "vllm").write_text(script.format(python=sys.executable))
        (bin_dir / "vllm").chmod(0o755)
    return bin_dir / "python"


def _site(
    root: Path,
    *,
    hip: str | None = "7.2",
    cuda: str | None = None,
    torch_error: str | None = None,
    vllm_error: str | None = None,
) -> str:
    """A ``PYTHONPATH`` holding a ``vllm`` and a ``torch`` (of the given build)."""
    (root / "vllm").mkdir(parents=True)
    (root / "vllm" / "__init__.py").write_text(f"raise OSError({vllm_error!r})\n" if vllm_error else "")
    (root / "torch").mkdir()
    body = (
        f"raise ImportError({torch_error!r})\n"
        if torch_error
        else f"class version:\n    hip = {hip!r}\n    cuda = {cuda!r}\n"
    )
    (root / "torch" / "__init__.py").write_text(body)
    return str(root)


def _service(runtime=None, engine=None) -> ServiceConfig:
    return ServiceConfig.model_validate(
        {
            "engine": {"type": "vllm", "model": "/models/m", "startup_timeout": 30, **(engine or {})},
            "runtime": {"kind": "subprocess", **(runtime or {})},
        }
    )


def _runtime(tmp_path, runtime=None, engine=None) -> SubprocessRuntime:
    found = ServiceRuntime.for_service("m", _service(runtime, engine), tmp_path / "logs")
    assert isinstance(found, SubprocessRuntime)
    return found


@pytest.fixture(autouse=True)
def _machine(monkeypatch, tmp_path):
    """A ROCm machine with an empty venv cache and no override, whatever runs the tests."""
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "cache"))
    monkeypatch.delenv(VAR, raising=False)
    monkeypatch.setattr(VllmServer, "poll_interval", 0.05)
    monkeypatch.setattr(envs, "_ROCM_LIBRARIES", {})
    monkeypatch.setattr(subprocess_runtime.platform, "libc_ver", lambda: ("glibc", "2.39"))


def _mine(monkeypatch, tmp_path, **site) -> Path:
    """The user's own venv, with the stand-in vllm, named by ``QUARK_EVAL_VLLM_PYTHON``; the
    stand-in's child pid goes to ``tmp_path/child.pid`` (see ``_start``)."""
    python = _venv(tmp_path / "mine")
    monkeypatch.setenv(VAR, str(python))
    monkeypatch.setenv("QE_TEST_SITE", _site(tmp_path / "site", **site))
    return python


def _start(tmp_path, monkeypatch, **runtime) -> SubprocessRuntime:
    """A runtime on the user's own stand-in venv, whose checks that need a real venv are skipped."""
    _mine(monkeypatch, tmp_path)
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: python)
    env = {
        "PYTHONPATH": os.environ["QE_TEST_SITE"],
        "CHILD_PID_FILE": str(tmp_path / "child.pid"),
        **runtime.pop("env", {}),
    }
    engine = runtime.pop("engine", None)
    return _runtime(tmp_path, {"env": env, **runtime}, engine)


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _stopped(pid: int, timeout: float = 10.0) -> bool:
    """Whether ``pid`` is stopped (state ``T`` in ``/proc``) within ``timeout``. ``kill`` only queues a
    signal: until the target runs, a SIGTERM sent after a SIGSTOP is delivered first (Linux takes the
    lower number first) and ends it, which a loaded machine makes likely."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] in ("T", "t"):
                return True
        except OSError:
            return False
        time.sleep(0.01)
    return False


def _gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


# ---- the runtime and its command --------------------------------------------------


def test_the_runtime_is_the_one_registered_for_the_spec(tmp_path):
    runtime = _runtime(tmp_path)
    assert type(runtime) is SubprocessRuntime and isinstance(runtime, ServerRuntime)
    assert ServiceRuntime.registered()[SubprocessRuntimeSpec] is SubprocessRuntime
    assert isinstance(runtime.server, VllmServer) and isinstance(EngineServer.for_type("vllm"), VllmServer)


def test_the_command_is_vllm_from_the_managed_venv_serving_on_the_executions_address(tmp_path):
    runtime = _runtime(tmp_path, {"port": 8123}, {"args": ["--tensor-parallel-size", "2"], "served_model_name": "M"})
    venv = VenvCache.default().venv("vllm", VllmServer.lock, Accelerator.ROCM)
    assert runtime.command(8123) == [
        str(venv.python.parent / "vllm"), "serve", "/models/m", "--host", "127.0.0.1", "--port", "8123",
        "--tensor-parallel-size", "2", "--served-model-name", "M",
    ]  # fmt: skip
    assert Path(runtime.command(1)[0]).parent == venv.python.parent  # the executable is the engine's, added here
    assert runtime.fixed_port == 8123 and _runtime(tmp_path).fixed_port is None  # port: the shared spec's


def test_a_machine_with_no_gpu_can_preview_the_command(monkeypatch, tmp_path):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    runtime = _runtime(tmp_path)
    assert runtime.interpreter is None and runtime.command(8000)[1] == "serve"
    assert runtime.describe() == {"python": "(none on this machine)"}


def test_the_engines_key_reaches_the_server_in_its_environment_not_its_command(tmp_path):
    runtime = _runtime(tmp_path, {"env": {"X": "1"}}, {"api_key": "sk-SECRET"})
    assert runtime.env["VLLM_API_KEY"] == "sk-SECRET" and runtime.env["X"] == "1"
    assert "sk-SECRET" not in " ".join(runtime.command(8000))


def test_the_engines_key_may_not_be_set_again_in_runtime_env(tmp_path):
    with pytest.raises(ValueError, match="runtime.env must not set VLLM_API_KEY: .*engine.api_key"):
        _runtime(tmp_path, {"env": {"VLLM_API_KEY": "other"}}, {"api_key": "sk-1"})


def test_runtime_env_may_set_the_key_variable_when_the_engine_sets_no_key(tmp_path):
    assert _runtime(tmp_path, {"env": {"VLLM_API_KEY": "mine"}}).env["VLLM_API_KEY"] == "mine"


def test_runtime_env_comes_after_what_the_runtime_provides(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", "/hf")
    assert _runtime(tmp_path).env["HF_HOME"] == "/hf"
    assert _runtime(tmp_path, {"env": {"HF_HOME": "/mine"}}).env["HF_HOME"] == "/mine"


def test_another_pythons_settings_do_not_reach_the_server_unless_runtime_env_sets_them(monkeypatch, tmp_path):
    for var in ("PYTHONPATH", "PYTHONHOME", "UV_PYTHON"):
        monkeypatch.setenv(var, "/broker")
    monkeypatch.setenv("HF_HOME", "/hf")
    env = _runtime(tmp_path).env
    assert not {"PYTHONPATH", "PYTHONHOME", "UV_PYTHON"} & set(env) and env["HF_HOME"] == "/hf"
    assert _runtime(tmp_path, {"env": {"PYTHONHOME": "/mine"}}).env["PYTHONHOME"] == "/mine"


def test_runtime_gpus_selects_the_servers_gpus_through_the_vendors_variables(monkeypatch, tmp_path):
    for name in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    runtime = _runtime(tmp_path, {"gpus": [0, 2]})
    both = {"HIP_VISIBLE_DEVICES": "0,2", "CUDA_VISIBLE_DEVICES": "0,2"}  # vLLM refuses the two differing
    assert {key: runtime.env[key] for key in both} == both and runtime.check_static() == []
    assert runtime.provenance()["gpus"] == [0, 2]
    assert runtime.provenance()["gpu_env"] == both
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cuda")
    assert _runtime(tmp_path, {"gpus": [1]}).env["CUDA_VISIBLE_DEVICES"] == "1"


def test_without_runtime_gpus_the_server_inherits_the_selection(monkeypatch, tmp_path):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "3")
    runtime = _runtime(tmp_path)
    assert runtime.env["HIP_VISIBLE_DEVICES"] == "3" and runtime.check_static() == []
    assert not {"gpus", "gpu_env"} & set(runtime.provenance())


def test_runtime_gpus_counts_among_the_gpus_the_process_inherits(monkeypatch, tmp_path):
    # As cuda:0 is GPU 4 with CUDA_VISIBLE_DEVICES=4,5: on a shared machine, never another user's GPU 0.
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4,5")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    runtime = _runtime(tmp_path, {"gpus": [1]})
    assert runtime.env["HIP_VISIBLE_DEVICES"] == runtime.env["CUDA_VISIBLE_DEVICES"] == "5"
    assert runtime.check_static() == []  # nothing replaced, nothing to warn about
    with pytest.raises(
        ValueError, match=r"runtime.gpus \[2\] asks for GPU 2, past the 2 GPU\(s\) HIP_VISIBLE_DEVICES=4,5"
    ):
        HostSupport.check_all([_runtime(tmp_path, {"gpus": [2]})])


@pytest.mark.parametrize("variable", ["HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"])
def test_runtime_gpus_and_a_selecting_variable_in_runtime_env_is_an_error(tmp_path, variable):
    with pytest.raises(ValueError, match=f"runtime.env must not set {variable} when runtime.gpus is set"):
        _runtime(tmp_path, {"gpus": [0], "env": {variable: "1"}})
    assert _runtime(tmp_path, {"env": {variable: "1"}}).env[variable] == "1"


def test_runtime_gpus_on_a_machine_with_no_gpu_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    runtime = _runtime(tmp_path, {"gpus": [0]})
    with pytest.raises(ValueError, match=r"runtime.gpus is \[0\], but this machine is detected as cpu"):
        HostSupport.check_all([runtime])
    # A host the runtime does not run on at all is the first thing said: removing gpus would not help.
    windows = type("PretendWindows", (type(Host.current()),), {"name": "Windows"})()
    with pytest.raises(ValueError, match="runtime 'subprocess' does not run on Windows"):
        HostSupport.check_all([runtime], windows)


def test_an_engine_with_no_lock_says_it_does_not_run_from_a_subprocess_and_is_refused_with_its_reason(tmp_path):
    class ImageOnly(VllmServer):  # as SGLang: no lock, so no venv to build; it says what to use instead
        engine_type = "vllm"
        lock = None
        unsupported_runtimes = {"subprocess": "it ships no lock; run it from an image with runtime.kind: docker"}

    with pytest.raises(
        NotImplementedError,
        match="server 'm': engine.type 'vllm' does not run on runtime.kind 'subprocess': it ships no lock; run it",
    ):
        SubprocessRuntime("m", _service(), tmp_path, server=ImageOnly())


def test_an_engine_with_no_lock_that_does_not_declare_it_is_rejected_when_the_class_is_defined():
    with pytest.raises(TypeError, match="Lockless ships no lock.*name 'subprocess' in unsupported_runtimes"):

        class Lockless(VllmServer):  # forgot unsupported_runtimes
            engine_type = "vllm"
            lock = None


# ---- the machine ------------------------------------------------------------------


def test_a_machine_with_no_gpu_is_a_warning_in_the_plan_and_an_error_in_a_run(monkeypatch, tmp_path):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    runtime = _runtime(tmp_path)
    assert "needs a GPU (cuda, rocm), but this machine is detected as cpu" in runtime.problem()
    (warning,) = runtime.check_static()
    assert isinstance(warning, ServerWarning) and "detected as cpu" in str(warning)
    with pytest.raises(RuntimeError, match="needs a GPU.*detected as cpu"):
        runtime.start()
    assert not runtime.log_path.exists()  # nothing was built or launched


def test_an_old_glibc_is_a_warning_in_the_plan_and_fails_before_the_venv_is_built(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess_runtime.platform, "libc_ver", lambda: ("glibc", "2.31"))
    runtime = _runtime(tmp_path)
    assert "glibc >= 2.35" in runtime.problem() and "has 2.31" in runtime.problem()  # the lock's ROCm floor
    (warning,) = runtime.check_static()
    assert isinstance(warning, ServerWarning)
    monkeypatch.setattr(VenvCache, "ensure", lambda *a, **kw: pytest.fail("built the venv"))
    with pytest.raises(RuntimeError, match="glibc >= 2.35"):
        runtime.start()
    monkeypatch.setattr(subprocess_runtime.platform, "libc_ver", lambda: ("glibc", "2.35"))
    assert runtime.problem() is None
    monkeypatch.setattr(subprocess_runtime.platform, "libc_ver", lambda: ("", ""))  # not glibc: not judged
    assert runtime.problem() is None
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cuda")  # the CUDA build has a lower floor
    monkeypatch.setattr(subprocess_runtime.platform, "libc_ver", lambda: ("glibc", "2.30"))
    assert "glibc >= 2.31" in _runtime(tmp_path).problem()


def _lock(tmp_path, *wheels_by_package):
    """A minimal uv.lock: a virtual project whose ``rocm`` extra needs the first package, which
    needs each following one; each given as ``(name, version, [wheel file names])``."""
    lines = [
        "version = 1", 'requires-python = "==3.12.*"', "",
        "[[package]]", 'name = "proj"', 'version = "0"', 'source = { virtual = "." }', "",
        "[package.optional-dependencies]", f'rocm = [{{ name = "{wheels_by_package[0][0]}" }}]', "",
    ]  # fmt: skip
    for i, (name, version, wheels) in enumerate(wheels_by_package):
        lines += ["[[package]]", f'name = "{name}"', f'version = "{version}"', 'source = { registry = "https://x" }']
        if i + 1 < len(wheels_by_package):
            nxt_name, nxt_version, _ = wheels_by_package[i + 1]
            lines.append(f'dependencies = [{{ name = "{nxt_name}", version = "{nxt_version}" }}]')
        lines.append("wheels = [" + ", ".join(f'{{ url = "https://x/{w}" }}' for w in wheels) + "]")
        lines.append("")
    (tmp_path / "uv.lock").write_text("\n".join(lines))
    return tmp_path


def test_the_glibc_floor_is_read_from_the_locks_wheels(tmp_path):
    lock = _lock(
        tmp_path,
        ("a", "1", ["a-1-cp312-cp312-manylinux_2_34_x86_64.whl"]),
        (
            "b",
            "1",
            [
                "b-1-cp312-cp312-manylinux_2_28_x86_64.whl",
                "b-1-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            ],
        ),
        ("c", "1", ["c-1-py3-none-any.whl"]),
        (
            "d",
            "1",
            [
                "d-1-cp38-abi3-manylinux_2_31_x86_64.whl",
                "d-1-cp38-abi3-manylinux_2_31_aarch64.whl",
                "d-1-cp311-cp311-manylinux_2_39_x86_64.whl",
            ],
        ),
    )
    # a needs 2.34; b installs with its lowest wheel (2.17); d is abi3 (2.31) and its cp311 / aarch64 wheels do not fit
    assert GlibcFloor(lock, "rocm").floor() == (2, 34)
    assert GlibcFloor(lock, "cuda").floor() is None  # the project's cuda extra does not exist here
    assert GlibcFloor(tmp_path / "missing", "rocm").floor() is None


def test_the_glibc_floor_follows_the_locks_python(tmp_path):
    wheels = [("a", "1", ["a-1-cp311-cp311-manylinux_2_28_x86_64.whl", "a-1-cp312-cp312-manylinux_2_34_x86_64.whl"])]
    lock = _lock(tmp_path, *wheels)
    assert GlibcFloor(lock, "rocm").floor() == (2, 34)
    text = (lock / "uv.lock").read_text().replace("==3.12.*", "==3.11.*")
    (lock / "uv.lock").write_text(text)
    assert GlibcFloor(lock, "rocm").floor() == (2, 28)
    (lock / "uv.lock").write_text(text.replace("==3.11.*", ">=3.11"))  # no single Python to read the wheels for
    assert GlibcFloor(lock, "rocm").floor() is None


def test_an_edge_of_the_other_extra_does_not_raise_the_floor(tmp_path):
    (tmp_path / "uv.lock").write_text(
        'version = 1\nrequires-python = "==3.12.*"\n'
        '[[package]]\nname = "proj"\nversion = "0"\nsource = { virtual = "." }\n'
        '[package.optional-dependencies]\ncuda = [{ name = "a" }]\n'
        '[[package]]\nname = "a"\nversion = "1"\nsource = { registry = "https://x" }\n'
        'dependencies = [{ name = "b", version = "1", marker = "extra == \'extra-1-proj-rocm\'" }]\n'
        'wheels = [{ url = "https://x/a-1-py3-none-manylinux_2_28_x86_64.whl" }]\n'
        '[[package]]\nname = "b"\nversion = "1"\nsource = { registry = "https://x" }\n'
        'wheels = [{ url = "https://x/b-1-cp312-cp312-manylinux_2_39_x86_64.whl" }]\n'
    )
    assert GlibcFloor(tmp_path, "cuda").floor() == (2, 28)


def test_the_vllm_locks_floors_are_what_its_wheels_need():
    """A bump of the lock that raises a floor shows here, and the check at start reads the same numbers."""
    assert GlibcFloor(VllmServer.lock, "cuda").floor() == (2, 31)
    assert GlibcFloor(VllmServer.lock, "rocm").floor() == (2, 35)


# ---- the interpreter override -----------------------------------------------------


def test_the_override_goes_through_the_shared_interpreter_path(monkeypatch, tmp_path):
    python = _mine(monkeypatch, tmp_path)
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")  # the override needs no accelerator
    runtime = _runtime(tmp_path)
    assert runtime.interpreter == runtime.unmanaged_interpreter == python
    assert python == VenvCache.default().interpreter("vllm", VllmServer.lock)
    assert runtime.problem() is None  # an override is checked by check_static, not by the machine's GPU
    assert runtime.command(1)[0] == str(python.parent / "vllm")


def test_an_override_is_checked_without_starting_a_process(monkeypatch, tmp_path):
    def no_process(*a, **kw):
        raise AssertionError("an override check started a process")

    monkeypatch.setattr(envs.subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    monkeypatch.setenv(VAR, str(tmp_path / "nope" / "python"))
    with pytest.raises(InterpreterOverrideError, match="does not exist"):
        _runtime(tmp_path).check_static()
    (tmp_path / "dir").mkdir()
    monkeypatch.setenv(VAR, str(tmp_path / "dir"))
    with pytest.raises(InterpreterOverrideError, match="is not an executable file"):
        _runtime(tmp_path).check_static()
    python = _venv(tmp_path / "venv", vllm=False)
    monkeypatch.setenv(VAR, str(python))
    with pytest.raises(InterpreterOverrideError, match=f"{VAR}=.* has no vllm command next to it"):
        _runtime(tmp_path).check_static()
    (python.parent / "vllm").touch()
    (warning,) = _runtime(tmp_path).check_static()
    assert isinstance(warning, UnmanagedInterpreterWarning)
    assert f"server 'm' (engine.type vllm) runs in {VAR}={python}, not its pinned quark-eval venv" in str(warning)


def test_the_overrides_python_version_is_not_judged(monkeypatch, tmp_path):
    python = _mine(monkeypatch, tmp_path)
    (python.parent.parent / "pyvenv.cfg").write_text("home = /usr/bin\nversion_info = 3.14.1.final.0\n")
    (warning,) = _runtime(tmp_path).check_static()  # the lock's Python is 3.12; only that it is Python 3 counts
    assert isinstance(warning, UnmanagedInterpreterWarning) and "3.1" not in str(warning)


def test_the_server_gives_the_core_what_it_runs_from(monkeypatch, tmp_path):
    """The core records it (``RanFrom``): the managed venv, or an interpreter of the user's own,
    with the engine as its package and ``runtime.env`` as what the user set on top."""
    managed = _runtime(tmp_path).ran_from()
    assert managed is not None and managed.venv is not None and managed.python == managed.venv.python
    assert managed.packages == ("vllm",)
    python = _mine(monkeypatch, tmp_path)
    mine = _runtime(tmp_path, {"env": {"HIP_VISIBLE_DEVICES": "0"}}).ran_from()
    assert mine is not None and mine.python == python and mine.venv is None
    assert mine.user_env == {"HIP_VISIBLE_DEVICES": "0"}


# ---- the pre-launch check ---------------------------------------------------------


def _checked(tmp_path, **site):
    """A runtime whose interpreter has the stand-in vllm, its torch as ``site`` says."""
    python = _venv(tmp_path / "venv")
    runtime = _runtime(tmp_path, {"env": {"PYTHONPATH": _site(tmp_path / "site", **site)}})
    return runtime, python


def test_the_pre_launch_check_rejects_a_cuda_torch_on_rocm(tmp_path):
    runtime, python = _checked(tmp_path / "ok")
    runtime._check_installed(python)
    runtime, python = _checked(tmp_path / "bad", hip=None, cuda="13.0")
    with pytest.raises(RuntimeError, match="not a rocm build.*quark-eval envs clean vllm.*QUARK_EVAL_VLLM_PYTHON"):
        runtime._check_installed(python)


def test_a_torch_that_cannot_be_imported_is_not_reported_as_the_wrong_build(tmp_path):
    """The failure of the red CI run: the lock's torch needs a system library the machine lacks.
    It says so, with the interpreter's own words, not 'not a rocm build'."""
    runtime, python = _checked(tmp_path, torch_error="libmpi_cxx.so.40: cannot open shared object file")
    with pytest.raises(
        RuntimeError, match=r"vllm and torch cannot be imported by .*ImportError: libmpi_cxx.so.40"
    ) as exc:
        runtime._check_installed(python)
    assert "not a rocm build" not in str(exc.value) and "quark-eval envs clean vllm" in str(exc.value)


def test_an_engine_that_fails_to_load_its_libraries_is_caught_before_the_launch(tmp_path):
    """The failure of the red ROCm CI run: vLLM loads torch's libraries itself before torch does,
    and the HIP runtime then fails to link. The check imports the engine as the server does, so
    the run fails before the launch, with the interpreter's own words."""
    runtime, python = _checked(tmp_path, vllm_error="libamdhip64.so.7: undefined symbol: hsa_amd_ais_file_read")
    with pytest.raises(RuntimeError, match=r"vllm and torch cannot be imported by .*undefined symbol: hsa_amd_ais"):
        runtime._check_installed(python)


def test_the_managed_venvs_rocm_runtime_comes_first_in_the_servers_library_path(monkeypatch, tmp_path):
    """So a system ROCm in the loader's path or cache cannot stand in for the venv's own, whose HIP
    needs its own HSA runtime. The venv's rocm_sdk says where they are (``ProcessEnvironment``); a
    venv with none (CUDA) adds nothing, an interpreter of the user's own gets nothing, and
    runtime.env still wins."""
    # Added to, not replaced: some Pythons (actions/setup-python's) need theirs to start the probe.
    inherited = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
    system = os.pathsep.join(["/opt/rocm/lib", *inherited])
    monkeypatch.setenv("LD_LIBRARY_PATH", system)
    runtime = _runtime(tmp_path)
    assert runtime.managed_venv is not None
    _venv(runtime.managed_venv.path)
    # The venv's interpreter is this one, whose site-packages may hold a rocm_sdk (ROCm torch
    # brings rocm-sdk-core): one that cannot be imported, first on the probe's path, is the CUDA venv's.
    cuda = tmp_path / "cuda"
    (cuda / "rocm_sdk").mkdir(parents=True)
    (cuda / "rocm_sdk" / "__init__.py").write_text("raise ModuleNotFoundError(\"No module named 'rocm_sdk'\")\n")
    monkeypatch.setattr(envs, "_ROCM_LIBRARIES", {})
    monkeypatch.setattr(envs.subprocess, "run", _with_site(subprocess.run, cuda))
    assert runtime.env["LD_LIBRARY_PATH"] == system  # no rocm_sdk: a CUDA venv
    sdk = tmp_path / "sdk"
    (sdk / "rocm_sdk").mkdir(parents=True)
    hip = str(sdk / "lib" / "libamdhip64.so.7")
    (sdk / "rocm_sdk" / "__init__.py").write_text(
        f"from pathlib import Path\ndef find_libraries(*names):\n    return [Path({hip!r})]\n"
    )
    (sdk / "lib").mkdir()
    monkeypatch.setattr(envs, "_ROCM_LIBRARIES", {})
    monkeypatch.setattr(envs.subprocess, "run", _with_site(subprocess.run, sdk))
    assert runtime.env["LD_LIBRARY_PATH"].split(os.pathsep) == [str(sdk / "lib"), "/opt/rocm/lib", *inherited]
    changes = envs.ProcessEnvironment(venv=runtime.managed_venv).changes(runtime.spec.env)
    assert changes["set"]["LD_LIBRARY_PATH"].startswith(str(sdk / "lib"))  # so the result records it
    runtime.spec.env["LD_LIBRARY_PATH"] = "/mine"
    assert runtime.env["LD_LIBRARY_PATH"] == "/mine"
    assert "LD_LIBRARY_PATH" not in envs.ProcessEnvironment(venv=runtime.managed_venv).changes(runtime.spec.env).get(
        "set", {}
    )
    _mine(monkeypatch, tmp_path)
    assert _runtime(tmp_path).env["LD_LIBRARY_PATH"] == system


def _with_site(run, root: Path):
    """``subprocess.run`` with ``root`` on the probe's path, as the venv's site-packages would be
    (``-I`` keeps ``PYTHONPATH`` out)."""

    def patched(argv, **kwargs):
        argv = [argv[0], "-c", f"import sys; sys.path.insert(0, {str(root)!r})\n" + argv[-1]]
        return run(argv, **kwargs)

    return patched


def test_the_hint_for_an_override_is_its_own_to_fix(monkeypatch, tmp_path):
    python = _mine(monkeypatch, tmp_path, torch_error="libmpi_cxx.so.40: cannot open")
    runtime = _runtime(tmp_path, {"env": {"PYTHONPATH": os.environ["QE_TEST_SITE"]}})
    with pytest.raises(
        RuntimeError, match="libmpi_cxx.so.40.*fix that environment, or unset QUARK_EVAL_VLLM_PYTHON"
    ) as exc:
        runtime._check_installed(python)
    assert "envs clean" not in str(exc.value)


def test_a_missing_vllm_is_reported_with_how_to_fix_it(tmp_path):
    python = _venv(tmp_path / "venv")
    with pytest.raises(RuntimeError, match=r"vllm is not importable.*quark-eval envs clean vllm.*run again") as exc:
        _runtime(tmp_path, {"env": {"PYTHONPATH": str(tmp_path)}})._check_installed(python)
    assert "QUARK_EVAL_VLLM_PYTHON at the python of a venv whose vllm does" in str(exc.value)
    assert "outside the pinned environment" in str(exc.value)  # a model the pin lacks


def test_the_fix_hint_names_the_command_the_host_set(tmp_path, monkeypatch):
    monkeypatch.setattr(Command, "name", "quark-cli eval")
    assert "run `quark-cli eval envs clean vllm --all`" in _runtime(tmp_path)._fix_hint()


def test_a_missing_command_is_reported(tmp_path):
    python = _venv(tmp_path / "venv", vllm=False)
    with pytest.raises(RuntimeError, match="there is no vllm command next to"):
        _runtime(tmp_path)._check_installed(python)


def test_a_check_that_hangs_is_an_error_not_a_wait(monkeypatch, tmp_path):
    def hang(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    python = _venv(tmp_path / "venv")
    monkeypatch.setattr(subprocess_runtime.subprocess, "run", hang)
    with pytest.raises(RuntimeError, match="did not answer a one-line check"):
        _runtime(tmp_path)._check_installed(python)


# ---- the venv ---------------------------------------------------------------------


class _Popen:
    """``subprocess.Popen`` of a uv that prints ``lines`` (stderr with stdout) and exits ``code``."""

    def __init__(self, calls, lines, code=0):
        self.calls, self.lines, self.returncode = calls, lines, code

    def __call__(self, argv, **kwargs):
        self.calls.append((argv, kwargs))
        venv = Path(kwargs["env"]["UV_PROJECT_ENVIRONMENT"])
        _venv(venv) if self.returncode == 0 and not (venv / "bin").exists() else None
        self.stdout = iter(self.lines)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_the_venv_is_built_from_the_pinned_lock_with_its_output_streamed_to_the_server_log(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(envs, "find_uv_bin", lambda: "uv")
    monkeypatch.setattr(envs.subprocess, "Popen", _Popen(calls, [b"resolved 42 packages\n", b"warning: slow mirror\n"]))
    monkeypatch.setattr(SubprocessRuntime, "_check_installed", lambda self, python: None)
    runtime = _runtime(tmp_path)
    runtime._prepare()
    ((argv, kwargs),) = calls
    assert argv[:3] == ["uv", "sync", "--frozen"] and "--quiet" not in argv  # progress is what the log is for
    assert argv[-4:] == ["--project", str(VllmServer.lock), "--extra", "rocm"]
    assert kwargs["stderr"] == subprocess.STDOUT
    log = runtime.log_path.read_text()
    assert "uv sync --frozen" in log and "resolved 42 packages" in log and "slow mirror" in log
    runtime._prepare()
    assert len(calls) == 1  # built once


def test_a_failed_build_says_what_uv_printed_last(monkeypatch, tmp_path):
    monkeypatch.setattr(envs, "find_uv_bin", lambda: "uv")
    monkeypatch.setattr(envs.subprocess, "Popen", _Popen([], [b"downloading\n", b"error: no matching wheel\n"], 1))
    runtime = _runtime(tmp_path)
    with pytest.raises(EnvironmentBuildError, match=r"(?s)building the 'vllm' venv failed.*\nerror: no matching wheel"):
        runtime._prepare()
    assert "error: no matching wheel" in runtime.log_path.read_text()


def test_cuda_gets_its_own_venv(monkeypatch, tmp_path):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cuda")
    assert _runtime(tmp_path).interpreter.parent.parent.name.endswith("-cuda")


# ---- lifecycle --------------------------------------------------------------------


def test_start_waits_for_ready_and_stop_takes_the_whole_group_down(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    endpoint = runtime.start()
    pid = runtime._proc.pid
    child = int((tmp_path / "child.pid").read_text())
    try:
        assert isinstance(endpoint, ServedEndpoint)
        assert endpoint.url.startswith("http://127.0.0.1:") and endpoint.url.endswith("/v1")
        assert endpoint.model == "/models/m" and _alive(pid) and _alive(child)
    finally:
        runtime.stop()
    assert _gone(pid) and _gone(child)  # the worker goes with the server
    runtime.stop()  # twice is fine


def test_lost_says_why_a_started_server_no_longer_serves(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    assert runtime.lost() == "it is not running (never started, or stopped)"
    with runtime:
        assert runtime.lost() is None
        with monkeypatch.context() as patch:
            patch.setattr(VllmServer, "is_ready", lambda self, base, engine, timeout=5.0: False)
            assert (runtime.lost() or "").endswith("/health did not answer within 10s")
        os.killpg(runtime._proc.pid, signal.SIGKILL)  # as the kernel's out-of-memory killer would
        runtime._proc.wait(timeout=5)
        assert runtime.lost() == "its process exited with code -9"
    assert runtime.lost() == "it is not running (never started, or stopped)"


def test_a_subprocess_server_is_watched_as_a_container_is(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch, engine={"monitor_interval": 0.05, "monitor_failures": 2})
    said: list[str] = []
    with runtime, ServerMonitor(runtime, on_lost=said.append) as monitor:
        time.sleep(0.3)  # several checks of a server that answers
        assert monitor.outages() == [] and said == []
        os.killpg(runtime._proc.pid, signal.SIGKILL)  # as the kernel's out-of-memory killer would
        deadline = time.monotonic() + 10
        while not said and time.monotonic() < deadline:
            time.sleep(0.01)
        assert said == ["its process exited with code -9"]  # lost at the first check that sees it
        [outage] = monitor.outages()
        assert outage["finished"] is None and outage["reason"] == "its process exited with code -9"


def test_the_server_is_launched_directly_and_its_output_is_in_the_log(monkeypatch, tmp_path):
    script = _FAKE_VLLM.replace(
        "import http.server", "print('quark-eval test: serving', flush=True)\nimport http.server", 1
    )
    python = _venv(tmp_path / "mine", script=script)
    monkeypatch.setenv(VAR, str(python))
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: python)
    site = _site(tmp_path / "site")
    runtime = _runtime(tmp_path, {"env": {"PYTHONPATH": site, "CHILD_PID_FILE": str(tmp_path / "child.pid")}})
    with runtime:
        assert runtime._proc.args[0] == str(python.parent / "vllm")  # no shell wrapper
        deadline = time.monotonic() + 5
        while "serving" not in runtime.log_path.read_text() and time.monotonic() < deadline:
            time.sleep(0.05)
    assert runtime.log_path.read_text().splitlines()[0] == "quark-eval test: serving"  # no pid line of ours


def test_the_pid_and_group_are_recorded_while_the_server_runs(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    with runtime:
        pid = runtime._proc.pid
        assert runtime.pid_path == runtime.log_path.with_suffix(".pid") and runtime.pid_path.name == "server-m.pid"
        assert runtime.pid_path.read_text() == f"pid={pid}\npgid={os.getpgid(pid)}\n"
        assert os.getpgid(pid) == pid  # its own group, led by the server
    assert not runtime.pid_path.exists()  # gone with the server: one left behind names an orphan


def test_a_pid_file_that_cannot_be_written_still_stops_the_server(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    runtime.pid_path.mkdir(parents=True)  # a directory where the file goes: writing it fails
    with pytest.raises(OSError):
        runtime.start()
    assert runtime._proc is None  # stopped, not orphaned
    child = tmp_path / "child.pid"
    if child.exists():
        assert _gone(int(child.read_text()))


def test_the_server_does_not_count_the_venv_build_against_its_startup_timeout(monkeypatch, tmp_path):
    runtime = _start(
        tmp_path,
        monkeypatch,
    )
    slept = []
    monkeypatch.setattr(
        VenvCache, "ensure", lambda self, backend, python, *a, **kw: slept.append(time.sleep(1.5)) or python
    )
    runtime.engine.startup_timeout = 1.0  # the build takes longer than this; the server's start does not
    with runtime:
        assert slept


# ---- planning and the run ---------------------------------------------------------


class _ServedBackend(BackendAdapter):
    """A backend that needs a served model and writes the URL it was given."""

    layers = frozenset()

    def pins(self, request, wl):
        return {}

    name = "served"

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self):
        return Capabilities(creates_containers=False, needs_url=True)

    def build_invocation(self, request, wl, workdir):
        endpoint = request.endpoint_for(wl)
        assert isinstance(endpoint, ServedEndpoint)
        snippet = (
            "import sys, urllib.request\n"
            "url, out = sys.argv[1], sys.argv[2]\n"
            "opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))\n"
            "opener.open(url.removesuffix('/v1') + '/health', timeout=5)\n"
            "open(out, 'w').write(url)\n"
        )
        return Invocation(
            phases=[Phase(argv=[sys.executable, "-c", snippet, endpoint.url, str(workdir / "reached")])], cwd=workdir
        )

    def parse_output(self, request, wl, run_dir):
        url = (run_dir / "reached").read_text()
        return BackendRun(backend={"name": self.name}, status="completed", provenance={"reached": url})


def _registry() -> BackendRegistry:
    reg = BackendRegistry()
    reg._extra["served"] = _ServedBackend
    return reg


def _request(tmp_path, env=None, **engine) -> EvalRequest:
    return EvalRequest.model_validate(
        {
            "services": {
                "m": {
                    "engine": {"type": "vllm", "model": "/models/m", "startup_timeout": 30, **engine},
                    "runtime": {"kind": "subprocess", "env": env or {}},
                }
            },
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "served", "service": "m", "tasks": ["t"]}],
            "output_dir": str(tmp_path / "out"),
        }
    )


pytestmark_unmanaged = pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_dry_run_rejects_a_bad_override_as_a_run_would(monkeypatch, tmp_path):
    monkeypatch.setenv(VAR, str(tmp_path / "nope" / "python"))
    with pytest.raises(InterpreterOverrideError, match=f"{VAR}=.* does not exist"):
        RunOrchestrator(_registry()).plan(_request(tmp_path))
    assert not (tmp_path / "out").exists()  # nothing ran


def test_a_dry_run_rejects_the_key_set_twice_as_a_run_would(tmp_path):
    with pytest.raises(ValueError, match="runtime.env must not set VLLM_API_KEY"):
        RunOrchestrator(_registry()).plan(_request(tmp_path, {"VLLM_API_KEY": "x"}, api_key="sk-1"))
    assert not (tmp_path / "out").exists()  # nothing ran


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_dry_run_on_a_machine_with_no_gpu_warns_and_still_plans(monkeypatch, tmp_path):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    with pytest.warns(ServerWarning, match="detected as cpu"):
        plan = RunOrchestrator(_registry()).plan(_request(tmp_path))
    assert any(isinstance(w, ServerWarning) for w in plan.warnings)
    assert "<engine venv>" in plan.servers.commands()  # the command it would run, with a placeholder


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_dry_run_shows_the_gpus_a_server_gets_and_the_variable_that_selects_them(monkeypatch, tmp_path):
    for name in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    request = _request(tmp_path)
    request.services["m"].runtime.gpus = [0, 2]
    out = RunOrchestrator(_registry()).plan(request).servers.commands()
    assert "  gpus: [0, 2] (HIP_VISIBLE_DEVICES=0,2 CUDA_VISIBLE_DEVICES=0,2)" in out
    assert "gpus:" not in RunOrchestrator(_registry()).plan(_request(tmp_path)).servers.commands()


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_run_launches_the_server_for_the_workloads_and_records_the_interpreter(monkeypatch, tmp_path):
    python = _mine(monkeypatch, tmp_path)
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: python)
    env = {"PYTHONPATH": os.environ["QE_TEST_SITE"], "CHILD_PID_FILE": str(tmp_path / "child.pid")}
    orchestrator = RunOrchestrator(_registry())
    plan = orchestrator.plan(_request(tmp_path, env))
    planned = plan.servers["m"]
    result = orchestrator.run(plan)
    assert plan.servers["m"] is planned  # the run changes nothing in the plan it was given
    [run] = result.runs
    assert run.status == "completed", run.error
    assert run.provenance["reached"].startswith("http://127.0.0.1:")
    server = run.provenance["server"]
    assert server["runtime"] == "subprocess" and server["environment"]["managed"] is False
    assert server["environment"]["python"] == str(python)
    assert server["service"] == "m" and Path(server["log"]).name == "server-m.log"
    assert _gone(int((tmp_path / "child.pid").read_text()))  # stopped with the run
    snapshot = yaml.safe_load((tmp_path / "out" / EvalRequest.SNAPSHOT).read_text())
    assert snapshot["_interpreters"]["vllm"] == str(python)  # so a re-run of it warns when it differs


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_plan_describes_a_subprocess_server_once_and_as_the_dry_run_prints_it(monkeypatch, tmp_path):
    python = _mine(monkeypatch, tmp_path)
    plan = RunOrchestrator(_registry()).plan(_request(tmp_path, {"HF_TOKEN": "hf-s3cret"}))
    server = plan.servers["m"]
    assert (server.name, server.engine_type, server.runtime_kind) == ("m", "vllm", "subprocess")
    assert server.runs_from == {"python": str(python), "interpreter": f"{VAR} (outside the pinned environment)"}
    assert server.argv[server.argv.index("serve") + 1] == "/models/m" and "<auto>" in server.argv
    assert server.probe == "GET http://127.0.0.1:<auto>/health" and server.timeout == 30.0
    assert server.models_check == "GET http://127.0.0.1:<auto>/v1/models must list '/models/m'"
    assert server.env == {"HF_TOKEN": "hf-s3cret"} and "HF_TOKEN=***" in str(plan)
    # Built once, when the plan was made: reading it later, from elsewhere, gives the same object.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    assert plan.servers["m"] is server and plan.servers.commands() in str(plan)


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_workload_on_an_auto_port_server_records_the_argv_hash_of_its_plan(monkeypatch, tmp_path):
    # The plan is built against the placeholder <auto>, the run against the port it picked; the
    # hash takes <server:m> in place of either, so the two agree.
    _mine(monkeypatch, tmp_path)
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: python)
    env = {"PYTHONPATH": os.environ["QE_TEST_SITE"], "CHILD_PID_FILE": str(tmp_path / "child.pid")}
    orchestrator = RunOrchestrator(_registry())
    plan = orchestrator.plan(_request(tmp_path, env))
    [run] = orchestrator.run(plan).runs
    assert run.status == "completed", run.error
    assert run.provenance["reached"] != "http://127.0.0.1:<auto>/v1"  # the run used a real port
    assert run.backend["argv_sha256"] == plan.workloads[0].argv_sha256


def test_the_override_is_warned_about_once_per_run_dry_runs_included(monkeypatch, tmp_path):
    python = _mine(monkeypatch, tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plan = RunOrchestrator(_registry()).plan(_request(tmp_path))
    # the stand-in backend runs in this interpreter, which is its own warning
    unmanaged = [
        w for w in caught if "server" in str(w.message) and issubclass(w.category, UnmanagedInterpreterWarning)
    ]
    assert len(unmanaged) == 1 and f"{VAR}={python}" in str(unmanaged[0].message)
    assert sum("server" in str(w) and isinstance(w, UnmanagedInterpreterWarning) for w in plan.warnings) == 1
    assert plan._launched.unmanaged_interpreters() == {"vllm": str(python)}


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_re_running_a_snapshot_warns_when_the_servers_interpreter_differs(monkeypatch, tmp_path):
    python = _mine(monkeypatch, tmp_path)
    request = _request(tmp_path)
    first = RunOrchestrator(_registry()).plan(request)
    snapshot = request.write_snapshot(tmp_path / "snap", first._launched.unmanaged_interpreters())
    again = EvalRequest.load(snapshot)
    monkeypatch.delenv(VAR)
    with pytest.warns(InterpreterChangedWarning, match=rf"ran server 'vllm' in {python}.*set {VAR}={python}"):
        RunOrchestrator(_registry()).plan(again)


# ---- `quark-eval envs` ------------------------------------------------------------


def _cached(root: Path, name: str) -> Path:
    path = root / "envs" / name
    _venv(path)
    (path / envs.Venv.READY).touch()
    return path


def test_the_vllm_venv_is_listed_and_cleaned_like_a_backends(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from quark_eval import cli as cli_module
    from quark_eval.cli import cli

    monkeypatch.setattr(cli_module, "_interactive", lambda: True)
    cache = VenvCache.default()
    current = [
        _cached(tmp_path / "cache", cache.venv("vllm", VllmServer.lock, a).path.name) for a in VllmServer.accelerators
    ]
    stale = _cached(tmp_path / "cache", "vllm-000000000000-rocm")  # built from an older lock
    lines = CliRunner().invoke(cli, ["envs", "list"]).output.splitlines()
    for path in current:
        assert any(line.startswith("current") and str(path) in line for line in lines)
    assert any(line.startswith("stale") and str(stale) in line for line in lines)
    # Named, it removes the stale one only; a venv that is current but broken needs --all.
    assert CliRunner().invoke(cli, ["envs", "clean", "vllm", "-f"]).exit_code == 0
    assert not stale.exists() and all(path.exists() for path in current)
    assert CliRunner().invoke(cli, ["envs", "clean", "vllm", "--all", "-f"]).exit_code == 0
    assert not any(path.exists() for path in current)


def test_envs_build_builds_the_vllm_venv_when_it_is_named_and_not_otherwise(tmp_path, monkeypatch):
    from quark_eval import Evaluator

    built = []
    monkeypatch.setattr(
        VenvCache, "ensure", lambda self, backend, python, lock, *a, **kw: built.append(backend) or python
    )
    assert Evaluator().prepare(["vllm"]) == {
        "vllm": VenvCache.default().interpreter("vllm", VllmServer.lock, Accelerator.ROCM)
    }
    assert built == ["vllm"]
    built.clear()
    Evaluator().prepare(["echo"])
    assert built == ["echo"]  # (the big venv is not part of `envs build` with no names; see below)
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    from quark_eval.errors import EnvironmentBuildError

    with pytest.raises(EnvironmentBuildError, match="engine 'vllm' has no build for cpu"):
        Evaluator().prepare(["vllm"])


def test_envs_build_without_names_builds_backends_only(monkeypatch):
    from quark_eval import Evaluator

    built = []
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: built.append(backend) or python)
    Evaluator().prepare()
    assert "vllm" not in built and built  # the 20 GB engine venv is built when asked for by name


# ---- servers a killed quark-eval left running ---------------------------------------------------
# The stand-in server of one run keeps running while its "quark-eval" is made to look dead (its record
# names an owner that is gone), which is what SIGKILL leaves; a second runtime then starts.


def _a_dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def _records() -> list[tuple[Path, ServerRecord | None]]:
    return list(ServerRegistry.default().entries())


def _as_left_by_a_dead_owner(path: Path, record: ServerRecord, **changes) -> Path:
    """Rewrite the record as a killed quark-eval leaves it: the same server, an owner that is gone."""
    owner = ProcessOwner(socket.gethostname(), _a_dead_pid(), "1")
    path.write_text(dataclasses.replace(record, owner=owner, **changes).to_json(), encoding="utf-8")
    return path


def _as_left_by_a_zombie_owner(path: Path, record: ServerRecord) -> subprocess.Popen:
    """As :func:`_as_left_by_a_dead_owner`, but the owner ended without its parent reaping it: a zombie,
    which still answers signal 0 and still has its start time. The caller reaps it (``wait``)."""
    owner = subprocess.Popen([sys.executable, "-c", "pass"])
    started = Process(owner.pid).start_time()
    deadline = time.monotonic() + 5
    while Process(owner.pid).is_running(started or "") and time.monotonic() < deadline:
        time.sleep(0.02)
    path.write_text(
        dataclasses.replace(record, owner=ProcessOwner(socket.gethostname(), owner.pid, started or "")).to_json(),
        encoding="utf-8",
    )
    return owner


def _second_runtime(tmp_path, **kwargs) -> SubprocessRuntime:
    """Another server on the same stand-in venv (``_start`` made it), in a log directory of its own."""
    env = {"PYTHONPATH": os.environ["QE_TEST_SITE"], "CHILD_PID_FILE": str(tmp_path / "b-child.pid")}
    found = ServiceRuntime.for_service("b", _service({"env": env}), tmp_path / "logs-b", **kwargs)
    assert isinstance(found, SubprocessRuntime)
    return found


def _launched_then_orphaned(tmp_path, monkeypatch, **changes):
    """A server run by a quark-eval that then died: returns its runtime, its leader's pid, its worker's
    pid and its record's file. The server and its worker keep running."""
    runtime = _start(tmp_path, monkeypatch, env={"CHILD_PID_FILE": str(tmp_path / "a-child.pid")})
    runtime.start()
    [(path, record)] = _records()
    assert record is not None
    _as_left_by_a_dead_owner(path, record, **changes)
    return runtime, runtime._proc.pid, int((tmp_path / "a-child.pid").read_text()), path


def _kill_group(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)


def test_a_launched_server_is_recorded_where_any_later_run_finds_it(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    with runtime:
        [(path, record)] = _records()
        assert path.parent == tmp_path / "cache" / "servers"  # next to the venvs, not in the output directory
        pid = runtime._proc.pid
        assert record == ServerRecord(
            owner=ProcessOwner.current(), pid=pid, pgid=pid, started=Process(pid).start_time() or "",
            command="vllm", service="m", log=str(runtime.log_path), launched=record.launched,
        )  # fmt: skip
        assert path.name == f"{socket.gethostname()}-{pid}.json"
    assert _records() == []  # a clean stop takes it away


def test_the_next_run_stops_a_server_a_killed_quark_eval_left_and_its_workers(monkeypatch, tmp_path):
    a, a_pid, a_child, path = _launched_then_orphaned(tmp_path, monkeypatch)
    b = _second_runtime(tmp_path)
    try:
        with pytest.warns(ServerWarning, match=r"stopped server 'm' \(pid \d+, process group \d+, log .*\).*is gone"):
            b.start()
        assert _gone(a_pid) and _gone(a_child)  # the server and the worker that held the GPU
        assert not path.exists() and [p.name for p, _ in _records()] == [f"{socket.gethostname()}-{b._proc.pid}.json"]
        assert _alive(b._proc.pid)  # the new server runs
    finally:
        b.stop()
        a.stop()
        _kill_group(a_pid)
    assert _records() == []


def test_a_server_that_does_not_stop_on_sigterm_is_killed(monkeypatch, tmp_path):
    a, a_pid, a_child, _ = _launched_then_orphaned(tmp_path, monkeypatch)
    b = _second_runtime(tmp_path, term_timeout=0.2, kill_timeout=5)
    try:
        os.kill(a_pid, signal.SIGSTOP)  # a stopped process cannot act on SIGTERM: only SIGKILL ends it
        assert _stopped(a_pid)  # stopped before the SIGTERM comes, so the SIGKILL is what ends it
        with pytest.warns(ServerWarning, match="stopped server 'm'"):
            b.start()
        assert _gone(a_pid) and _gone(a_child)
    finally:
        b.stop()
        a.stop()
        _kill_group(a_pid)


def test_a_server_of_an_owner_that_still_runs_is_left_alone(monkeypatch, tmp_path):
    a = _start(tmp_path, monkeypatch, env={"CHILD_PID_FILE": str(tmp_path / "a-child.pid")})
    a.start()  # its owner is this process, which runs
    a_pid = a._proc.pid
    b = _second_runtime(tmp_path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ServerWarning)
            b.start()  # another quark-eval run on the machine: nothing to say, nothing to stop
        assert _alive(a_pid) and len(_records()) == 2
    finally:
        b.stop()
        a.stop()
    assert _records() == []


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="a start time comes from /proc")
def test_a_reused_pid_stops_nothing_and_says_so(monkeypatch, tmp_path):
    a, a_pid, a_child, path = _launched_then_orphaned(tmp_path, monkeypatch, started="1")  # not that process
    b = _second_runtime(tmp_path)
    try:
        with pytest.warns(
            ServerWarning, match=rf"nothing was stopped, because pid {a_pid} now belongs to another.*record is removed"
        ):
            b.start()
        assert _alive(a_pid) and _alive(a_child)
        assert not path.exists()  # it cannot be verified later either: not warned about again
    finally:
        b.stop()
        a.stop()
        _kill_group(a_pid)


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="a command line comes from /proc")
def test_a_process_whose_command_line_does_not_name_the_server_is_not_stopped(monkeypatch, tmp_path):
    a, a_pid, a_child, path = _launched_then_orphaned(tmp_path, monkeypatch, command="sglang")
    b = _second_runtime(tmp_path)
    try:
        with pytest.warns(ServerWarning, match=r"does not name sglang.*kill -TERM -- -<pgid>.*record stays in"):
            b.start()
        assert _alive(a_pid) and _alive(a_child)
        assert path.exists()  # not certain it is not ours: kept, so that the next run says so again
    finally:
        b.stop()
        a.stop()
        _kill_group(a_pid)


def test_a_server_whose_leader_is_gone_but_whose_worker_runs_is_named_and_its_record_kept(monkeypatch, tmp_path):
    a, a_pid, a_child, path = _launched_then_orphaned(tmp_path, monkeypatch)
    os.kill(a_pid, signal.SIGKILL)  # the leader only: its worker is still there
    a._proc.wait()
    b = _second_runtime(tmp_path)
    try:
        with pytest.warns(
            ServerWarning, match=r"because its process has ended but its process group still has.*grep vllm"
        ):
            b.start()
        assert path.exists() and _alive(a_child)  # a worker that cannot be verified is the user's to stop
        _kill_group(a_pid)  # ... which they did
        assert _gone(a_child)
        b.stop()
        with pytest.warns(ServerWarning, match=r"its process has ended and no process of its group is left"):
            _second_runtime(tmp_path).recover_orphans()  # the next run finds nothing left: the record goes
        assert not path.exists()
    finally:
        b.stop()
        a.stop()
        _kill_group(a_child)
        _kill_group(a_pid)


def test_a_server_that_is_gone_with_its_workers_is_dropped(monkeypatch, tmp_path):
    a, a_pid, a_child, path = _launched_then_orphaned(tmp_path, monkeypatch)
    _kill_group(a_pid)
    a._proc.wait()
    assert _gone(a_child)
    b = _second_runtime(tmp_path)
    try:
        with pytest.warns(ServerWarning, match=r"no process of its group is left.*record is removed"):
            b.start()
        assert not path.exists()
    finally:
        b.stop()
        a.stop()


def test_a_record_that_cannot_be_checked_is_kept_so_a_later_run_finds_the_server(monkeypatch, tmp_path):
    a, a_pid, a_child, path = _launched_then_orphaned(tmp_path, monkeypatch)
    monkeypatch.setattr(Process, "command_line", lambda self: None)  # /proc hidden from this user (hidepid)
    b = _second_runtime(tmp_path)
    try:
        for _ in range(2):  # every run says so again
            with pytest.warns(
                ServerWarning,
                match=r"command line of process \d+ cannot be read.*hidepid.*/proc/\d+/cmdline.*record stays in",
            ):
                b.recover_orphans()
            assert path.exists() and _alive(a_pid) and _alive(a_child)
    finally:
        a.stop()
        _kill_group(a_pid)


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="a start time comes from /proc")
def test_an_owner_that_ended_but_was_not_reaped_is_gone_and_its_server_is_stopped(monkeypatch, tmp_path):
    a, a_pid, a_child, path = _launched_then_orphaned(tmp_path, monkeypatch)
    owner = _as_left_by_a_zombie_owner(path, ServerRegistry.default().entries().__next__()[1])
    b = _second_runtime(tmp_path)
    try:
        with pytest.warns(ServerWarning, match="stopped server 'm'"):
            b.start()
        assert _gone(a_pid) and _gone(a_child) and not path.exists()
    finally:
        owner.wait()
        b.stop()
        a.stop()
        _kill_group(a_pid)


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="a start time comes from /proc")
def test_no_signal_is_sent_once_the_pid_belongs_to_another_process(monkeypatch, tmp_path):
    a, a_pid, a_child, path = _launched_then_orphaned(tmp_path, monkeypatch)
    b = _second_runtime(tmp_path, term_timeout=0.2, kill_timeout=5)
    real, calls = Process.state, []

    def reused_after_the_check(self, started):
        calls.append(self.pid)
        return real(self, started) if len(calls) == 1 else ProcessState.REUSED  # the leader ended, its id was reused

    monkeypatch.setattr(Process, "state", reused_after_the_check)
    try:
        os.kill(a_pid, signal.SIGSTOP)  # SIGTERM cannot end it: only the SIGKILL that must not be sent would
        assert _stopped(a_pid)  # stopped before the SIGTERM comes, not merely asked to stop
        with pytest.warns(ServerWarning, match=r"now belongs to another process, so no further signal was sent"):
            b.recover_orphans()
        # The stopped leader is still there: only the SIGKILL that must not be sent would have ended it.
        # Not the worker, which took the SIGTERM sent before the pid was found to be reused, and may be gone.
        assert Path(f"/proc/{a_pid}/stat").exists() and _alive(a_pid)
        assert not path.exists()  # it names nothing of ours any more
    finally:
        os.kill(a_pid, signal.SIGCONT)
        a.stop()
        _kill_group(a_pid)
        _kill_group(a_child)


@pytest.mark.parametrize("outcome", ["stopped", "reused", "gone"])
def test_a_record_is_removed_before_its_warning_so_warnings_as_errors_cannot_strand_it(monkeypatch, tmp_path, outcome):
    changes = {"started": "1"} if outcome == "reused" else {}
    if outcome == "reused" and not os.path.exists("/proc/self/stat"):
        pytest.skip("a start time comes from /proc")
    a, a_pid, a_child, path = _launched_then_orphaned(tmp_path, monkeypatch, **changes)
    if outcome == "gone":
        _kill_group(a_pid)
        a._proc.wait()
        assert _gone(a_child)
    b = _second_runtime(tmp_path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ServerWarning)
            with pytest.raises(ServerWarning):
                b.start()  # -W error: the warning is raised ...
            assert not path.exists()  # ... after the record went
            b.start()  # so the next run is clean, instead of meeting the same record and failing again
    finally:
        b.stop()
        a.stop()
        _kill_group(a_pid)
        _kill_group(a_child)


def test_a_record_that_is_kept_fails_every_run_under_warnings_as_errors(monkeypatch, tmp_path):
    a, a_pid, a_child, path = _launched_then_orphaned(tmp_path, monkeypatch, command="sglang")
    b = _second_runtime(tmp_path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ServerWarning)
            for _ in range(2):
                with pytest.raises(ServerWarning, match="does not name sglang"):
                    b.recover_orphans()
                assert path.exists()  # still unresolved: it may hold GPUs
    finally:
        a.stop()
        _kill_group(a_pid)


def test_a_record_of_another_machine_is_ignored(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    foreign = ServerRecord(
        owner=ProcessOwner("some-other-host", _a_dead_pid(), "1"), pid=os.getpid(), pgid=os.getpid(),
        started="1", command="vllm", service="x", log="/x/log", launched=0.0,
    )  # fmt: skip
    path = ServerRegistry.default().add(foreign)  # a cache on a home directory several machines share
    with warnings.catch_warnings():
        warnings.simplefilter("error", ServerWarning)
        with runtime:
            pass
    assert path.exists()  # not ours to stop, not ours to drop


def test_a_record_of_a_quark_eval_in_another_pid_namespace_is_left_alone(monkeypatch, tmp_path):
    """A live run in another container on this node, with this node's host name: its pid is not in
    this namespace, which is not to say it is gone. Its record must stay, or it is lost if that run
    is killed later."""
    runtime = _start(tmp_path, monkeypatch)
    elsewhere = ProcessOwner(socket.gethostname(), _a_dead_pid(), "1", Host.current().pid_namespace() + "0")
    record = ServerRecord(
        owner=elsewhere, pid=os.getpid(), pgid=os.getpid(), started="1", command="vllm", service="x",
        log="/x/log", launched=0.0,
    )  # fmt: skip
    path = ServerRegistry.default().add(record)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ServerWarning)
        with runtime:
            pass
    assert path.exists()


@pytest.mark.parametrize("ids", [(-5, -5), (2**70, 2**70), (os.getpid(), 1)])
def test_a_record_with_a_pid_no_signal_may_go_to_is_reported_and_the_start_goes_on(monkeypatch, tmp_path, ids):
    runtime = _start(tmp_path, monkeypatch)
    junk = tmp_path / "cache" / "servers" / "bad.json"
    junk.parent.mkdir(parents=True)
    data = json.loads(
        ServerRecord(
            owner=ProcessOwner(socket.gethostname(), _a_dead_pid(), "1"), pid=ids[0], pgid=ids[1], started="1",
            command="vllm", service="x", log="/x/log", launched=0.0,
        ).to_json()
    )  # fmt: skip
    junk.write_text(json.dumps(data), encoding="utf-8")
    with pytest.warns(ServerWarning, match=r"bad.json is not a server record"), runtime:
        pass
    assert junk.exists()


def test_two_runs_that_recover_the_same_orphan_do_not_fail_each_other(monkeypatch, tmp_path):
    """Both read the record before either stops the server: the second finds it stopped and its
    record gone, and says so, rather than failing the start."""
    a, a_pid, a_child, path = _launched_then_orphaned(tmp_path, monkeypatch)
    b, c = _second_runtime(tmp_path), _second_runtime(tmp_path)
    try:
        seen_by_b, seen_by_c = list(b.orphans()), list(c.orphans())
        with pytest.warns(ServerWarning) as said:
            for orphans in (seen_by_b, seen_by_c):
                [orphan] = orphans
                assert orphan.abandoned()
                result = orphan.reclaim()
                if result.forget:
                    orphan.forget()
                warnings.warn(ServerWarning(result.message), stacklevel=1)
                a._proc.wait(timeout=10)  # the leader was this test's child: reaped, as init does for a real orphan
        assert _gone(a_pid) and _gone(a_child) and not path.exists()
        assert str(said[0].message).startswith("stopped server 'm'")
        assert "nothing was stopped, because its process has ended and no process of its group is left" in str(
            said[1].message
        )
    finally:
        a.stop()
        _kill_group(a_pid)


def test_a_file_that_is_not_a_record_is_reported_and_kept(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    junk = tmp_path / "cache" / "servers" / "junk.json"
    junk.parent.mkdir(parents=True)
    junk.write_text("{not json", encoding="utf-8")
    with pytest.warns(ServerWarning, match=r"junk.json is not a server record"), runtime:
        pass
    assert junk.exists()


def test_a_record_that_cannot_be_written_stops_the_server_and_says_where_to_look(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)

    def refuse(self, record):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(ServerRegistry, "add", refuse)
    with pytest.raises(RuntimeError, match=r"cannot record the server in .*servers.*set QUARK_EVAL_CACHE"):
        runtime.start()
    assert runtime._proc is None and not runtime.pid_path.exists()  # started, then stopped: nothing runs


# ---- the run's phases: backends, then servers' environments, then the servers --------------------
# ``prepare()`` does everything a server needs that can fail or take long (the venv build, the image
# pull), so the run can do it for every server before the first one loads weights.


def _two_services(tmp_path, workloads=("a", "b")) -> EvalRequest:
    """Services ``m`` and ``n`` (own stand-in vllm each), the workload ``a`` of backend ``served`` on
    ``m`` and ``b`` of backend ``broken`` on ``n``; ``workloads`` picks which of them run."""
    env = {"PYTHONPATH": os.environ["QE_TEST_SITE"], "CHILD_PID_FILE": str(tmp_path / "child.pid")}
    service = {"engine": {"type": "vllm", "model": "/models/m", "startup_timeout": 30}}
    service["runtime"] = {"kind": "subprocess", "env": env}
    wls = {
        "a": {"runtime": {"kind": "subprocess"}, "backend": "served", "service": "m", "tasks": ["t"]},
        "b": {"runtime": {"kind": "subprocess"}, "backend": "broken", "service": "n", "tasks": ["t"]},
    }
    return EvalRequest.model_validate(
        {
            "services": {"m": service, "n": service},
            "workloads": [wls[name] for name in workloads],
            "output_dir": str(tmp_path / "out"),
        }
    )


class _BrokenBackend(_ServedBackend):
    """``served``, whose venv cannot be built (see ``_the_broken_venv``)."""

    name = "broken"

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable), packages=("broken",))


def _two_backends() -> BackendRegistry:
    reg = _registry()
    reg._extra["broken"] = _BrokenBackend
    return reg


def _the_broken_venv(monkeypatch, calls: list[str] | None = None) -> None:
    """Make building the venv of backend ``broken`` fail, and of any other succeed; ``calls`` gets
    ``"ensure <packages>"`` for each."""

    def ensure(self):
        if calls is not None:
            calls.append("backend ensure " + ",".join(self.packages or ("served",)))
        if "broken" in self.packages:
            raise RuntimeError("cannot build the venv")
        return self.python

    monkeypatch.setattr(EnvSpec, "ensure", ensure)


def _records_calls(monkeypatch, calls: list[str]) -> None:
    """Record ``server prepare <name>`` when a server's pre-launch work runs (once, however many
    times ``prepare()`` is called) and ``server start <name>`` when it starts, doing what they do."""
    prepare, start = SubprocessRuntime._prepare, ServerRuntime.start

    def recording_prepare(self):
        calls.append(f"server prepare {self.name}")
        return prepare(self)

    def recording_start(self):
        calls.append(f"server start {self.name}")
        return start(self)

    monkeypatch.setattr(SubprocessRuntime, "_prepare", recording_prepare)
    monkeypatch.setattr(ServerRuntime, "start", recording_start)


def _no_server_may_launch(monkeypatch) -> list[str]:
    launched: list[str] = []
    monkeypatch.setattr(ServerRuntime, "_launch", lambda self, port: launched.append(self.name))
    return launched


def _servers(tmp_path, monkeypatch, *, workloads=("a", "b")):
    _mine(monkeypatch, tmp_path)
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: python)
    return LaunchedServers.for_request(_two_services(tmp_path, workloads), tmp_path / "out" / "logs")


def test_prepare_does_the_prelaunch_work_once_and_start_does_not_repeat_it(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    built = []
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: built.append(backend) or python)
    runtime.prepare()
    runtime.prepare()  # idempotent
    try:
        runtime.start()  # does not build again
    finally:
        runtime.stop()
    assert built == ["vllm"]


def test_a_failed_prepare_leaves_the_server_unprepared_and_start_tries_again(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    attempts = []

    def hook(self):
        attempts.append(self.name)
        if len(attempts) == 1:
            raise RuntimeError("cannot build")

    monkeypatch.setattr(SubprocessRuntime, "_prepare", hook)
    with pytest.raises(RuntimeError, match="cannot build"):
        runtime.prepare()
    try:
        runtime.start()  # tries it again, and now it works
    finally:
        runtime.stop()
    assert attempts == ["m", "m"]


def test_the_server_log_keeps_what_prepare_wrote_after_start(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)

    def build(self, backend, python, lock, accelerator, packages, output=None):
        output.write(b"building the venv\n")
        return python

    monkeypatch.setattr(VenvCache, "ensure", build)
    runtime.prepare()
    try:
        runtime.start()
    finally:
        runtime.stop()
    assert runtime.log_path.read_text().startswith("building the venv\n")  # start() appended, it did not empty it


def test_start_empties_the_log_of_an_earlier_run_when_it_prepares_itself(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    runtime.log_path.parent.mkdir(parents=True)
    runtime.log_path.write_text("left by an earlier run\n")
    try:
        runtime.start()
    finally:
        runtime.stop()
    assert "left by an earlier run" not in runtime.log_path.read_text()


def test_preparing_has_no_deadline_and_the_launch_sets_it(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    seen = []
    prepare = SubprocessRuntime._prepare

    def hook(self):
        seen.append((self._deadline, self.remaining()))
        prepare(self)

    monkeypatch.setattr(SubprocessRuntime, "_prepare", hook)
    runtime.prepare()
    assert seen == [(None, 30.0)]  # all of startup_timeout, whenever it is
    try:
        runtime.start()
        assert runtime._deadline is not None and runtime.remaining() <= 30.0
    finally:
        runtime.stop()


def test_only_keeps_the_servers_of_the_named_services_in_their_order(monkeypatch, tmp_path):
    servers = _servers(tmp_path, monkeypatch)
    assert list(servers.servers) == ["m", "n"]
    subset = servers.only({"n"})
    assert list(subset.servers) == ["n"] and subset.servers["n"] is servers.servers["n"]  # the same runtime
    assert list(servers.servers) == ["m", "n"]  # the original is not changed
    assert list(servers.only(["n", "m"]).servers) == ["m", "n"]  # in the order of first use, not of the names


def _n_depends_on_m(tmp_path, workloads=("a", "b")) -> EvalRequest:
    """``_two_services``, with ``n`` depending on ``m``."""
    request = _two_services(tmp_path, workloads).model_dump(mode="json")
    request["services"]["n"]["depends_on"] = ["m"]
    return EvalRequest.model_validate(request)


def test_only_keeps_the_servers_the_named_ones_depend_on(monkeypatch, tmp_path):
    _mine(monkeypatch, tmp_path)
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: python)
    servers = LaunchedServers.for_request(_n_depends_on_m(tmp_path, ("b",)), tmp_path / "out" / "logs")
    assert list(servers.servers) == ["m", "n"]  # "m": no workload uses it, "n" depends on it
    assert list(servers.only({"n"}).servers) == ["m", "n"]
    assert list(servers.only({"m"}).servers) == ["m"]  # a dependency does not bring its dependents
    assert not servers.only(())


def test_only_ignores_names_that_are_not_servers_and_none(monkeypatch, tmp_path):
    servers = _servers(tmp_path, monkeypatch)
    assert list(servers.only({"m", "nope", None}).servers) == ["m"]
    assert not servers.only({None, "nope"}) and not servers.only(())  # nothing left is falsy


def test_prepare_prepares_every_server_in_order_and_starts_none(monkeypatch, tmp_path):
    servers = _servers(tmp_path, monkeypatch)
    calls: list[str] = []
    _records_calls(monkeypatch, calls)
    launched = _no_server_may_launch(monkeypatch)
    servers.prepare()
    assert calls == ["server prepare m", "server prepare n"] and launched == []


def test_prepare_stops_at_the_first_server_it_cannot_prepare(monkeypatch, tmp_path):
    servers = _servers(tmp_path, monkeypatch)
    prepared: list[str] = []

    def hook(self):
        if self.name == "m":
            raise RuntimeError("cannot build the vllm venv")
        prepared.append(self.name)

    monkeypatch.setattr(SubprocessRuntime, "_prepare", hook)
    launched = _no_server_may_launch(monkeypatch)
    with pytest.raises(ServerStartError, match="cannot build the vllm venv") as caught:
        servers.prepare()
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert prepared == [] and launched == []  # the server after it was not prepared; none started
    assert not list((tmp_path / "out" / "logs").glob("server-*.log"))  # no process, no log


def test_a_server_dropped_by_only_is_not_prepared(monkeypatch, tmp_path):
    servers = _servers(tmp_path, monkeypatch)
    calls: list[str] = []
    _records_calls(monkeypatch, calls)
    servers.only({"n"}).prepare()
    assert calls == ["server prepare n"]


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_run_prepares_the_backends_then_the_servers_then_starts_them(monkeypatch, tmp_path, caplog):
    _mine(monkeypatch, tmp_path)
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: python)
    calls: list[str] = []
    _the_broken_venv(monkeypatch, calls)
    _records_calls(monkeypatch, calls)
    orchestrator = RunOrchestrator(_two_backends())
    plan = orchestrator.plan(_two_services(tmp_path, ("a",)))
    with caplog.at_level("INFO", logger="quark_eval"):
        result = orchestrator.run(plan)
    assert [run.status for run in result.runs] == ["completed"]
    assert calls == ["backend ensure served", "server prepare m", "server start m"]
    lines = [r.getMessage() for r in caplog.records]
    ready = lines.index("backend 'served': environment ready")
    checking = next(i for i, line in enumerate(lines) if line.startswith("preparing server 'm'"))
    starting = next(i for i, line in enumerate(lines) if line.startswith("starting server 'm'"))
    assert ready < checking < starting


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_failed_backend_fails_its_workload_alone_and_its_server_is_never_started(monkeypatch, tmp_path):
    _mine(monkeypatch, tmp_path)
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: python)
    calls: list[str] = []
    _the_broken_venv(monkeypatch, calls)
    _records_calls(monkeypatch, calls)
    orchestrator = RunOrchestrator(_two_backends())
    result = orchestrator.run(orchestrator.plan(_two_services(tmp_path)))
    a, b = result.runs
    assert a.status == "completed" and a.provenance["server"]["service"] == "m"
    assert b.status == "failed" and "cannot build the venv" in b.error and "server" not in b.provenance
    assert "server start n" not in calls and "server prepare n" not in calls
    assert not (tmp_path / "out" / "logs" / "server-n.log").exists()  # never started
    header = yaml.safe_load((tmp_path / "out" / "quark_eval_result.yaml").read_text())["model"]
    assert (
        header["url"].startswith("http://127.0.0.1:") and "<auto>" not in header["url"]
    )  # the first workload's server ran


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_run_prepares_and_starts_a_dependency_before_its_dependent(monkeypatch, tmp_path):
    _mine(monkeypatch, tmp_path)
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: python)
    calls: list[str] = []
    _records_calls(monkeypatch, calls)
    orchestrator = RunOrchestrator(_two_backends())
    request = _two_services(tmp_path, ("a",)).model_dump(mode="json")
    request["services"]["m"]["depends_on"] = ["n"]  # the workload is on "m"; nothing uses "n"
    result = orchestrator.run(orchestrator.plan(EvalRequest.model_validate(request)))
    assert [run.status for run in result.runs] == ["completed"]
    assert calls == ["server prepare n", "server prepare m", "server start n", "server start m"]


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_dependency_only_failed_workloads_need_is_never_prepared_or_started(monkeypatch, tmp_path):
    _mine(monkeypatch, tmp_path)
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: python)
    calls: list[str] = []
    _the_broken_venv(monkeypatch, calls)
    _records_calls(monkeypatch, calls)
    orchestrator = RunOrchestrator(_two_backends())
    plan = orchestrator.plan(_n_depends_on_m(tmp_path, ("b",)))  # "b" is on "n", which depends on "m"
    assert list(plan.servers) == ["m", "n"]
    [run] = orchestrator.run(plan).runs
    assert run.status == "failed" and "cannot build the venv" in run.error
    assert not [call for call in calls if call.startswith("server ")]


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_when_every_backend_fails_no_server_is_prepared_or_started_and_the_header_says_so(monkeypatch, tmp_path):
    _mine(monkeypatch, tmp_path)
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: python)
    _the_broken_venv(monkeypatch)
    calls: list[str] = []
    _records_calls(monkeypatch, calls)
    orchestrator = RunOrchestrator(_two_backends())
    result = orchestrator.run(orchestrator.plan(_two_services(tmp_path, ("b",))))
    [run] = result.runs
    assert run.status == "failed" and "cannot build the venv" in run.error and "server" not in run.provenance
    assert calls == []
    written = yaml.safe_load((tmp_path / "out" / "quark_eval_result.yaml").read_text())
    assert "url" not in written["model"] and "server" not in written["model"]  # no server ran
    assert all("server" not in r.get("provenance", {}) for r in written["runs"])
    snapshot = yaml.safe_load((tmp_path / "out" / "_eval_request.snapshot.yaml").read_text())
    assert "vllm" in snapshot["_interpreters"]  # the run's inputs: every planned server's, used or not


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_server_that_cannot_be_prepared_fails_its_workloads_and_is_not_started(monkeypatch, tmp_path):
    # QUARK-1735: the run goes on and writes its result; the server is never launched.
    _mine(monkeypatch, tmp_path)
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: python)

    def hook(self):
        if self.name == "n":
            raise RuntimeError("cannot build the vllm venv")

    monkeypatch.setattr(SubprocessRuntime, "_prepare", hook)
    launched = _no_server_may_launch(monkeypatch)
    orchestrator = RunOrchestrator(_registry())
    request = _two_services(tmp_path, workloads=("b",))
    request = request.model_copy(
        update={
            "workloads": [
                wl.model_copy(update={"runtime": SubprocessRuntimeSpec(), "backend": "served"})
                for wl in request.workloads
            ]
        }
    )
    result = orchestrator.run(orchestrator.plan(request))
    [run] = result.runs
    log_path = tmp_path / "out" / "logs" / "server-n.log"
    assert run.status == "failed"
    assert run.error == f"server 'n' did not start: server 'n': cannot build the vllm venv (log: {log_path})"
    assert run.provenance["server"]["start_error"] == "server 'n': cannot build the vllm venv"
    assert launched == []  # never started
    assert (tmp_path / "out" / "quark_eval_result.yaml").is_file()


# ---- review of 2b81874: orphans before preparing, a plan run twice, SIGTERM while preparing --------


def test_prepare_recovers_orphans_first_then_runs_the_hook_and_start_launches(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    calls: list[str] = []
    monkeypatch.setattr(ServerRuntime, "recover_orphans", lambda self: calls.append("recover"))
    monkeypatch.setattr(
        VenvCache, "ensure", lambda self, backend, python, *a, **kw: calls.append(f"venv {backend}") or python
    )
    launch = ServerRuntime._launch
    monkeypatch.setattr(ServerRuntime, "_launch", lambda self, port: calls.append("launch") or launch(self, port))
    try:
        runtime.start()  # a direct start prepares, so it recovers too
    finally:
        runtime.stop()
    assert calls == ["recover", "venv vllm", "launch"]  # the orphan is gone before the venv builds


def test_an_orphan_is_recovered_once_per_run_when_the_run_prepared_first(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    recovered: list[str] = []
    monkeypatch.setattr(ServerRuntime, "recover_orphans", lambda self: recovered.append(self.name))
    runtime.prepare()
    try:
        runtime.start()  # prepared already: neither the hook nor the recovery runs again
    finally:
        runtime.stop()
    assert recovered == ["m"]


def test_stop_unprepares_so_a_plan_run_again_prepares_and_empties_the_log_again(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    built: list[str] = []
    recovered: list[str] = []
    monkeypatch.setattr(ServerRuntime, "recover_orphans", lambda self: recovered.append(self.name))

    def build(self, backend, python, lock, accelerator, packages, output=None):
        built.append(backend)
        output.write(f"build {len(built)}\n".encode())
        return python

    monkeypatch.setattr(VenvCache, "ensure", build)
    for _ in range(2):  # what Evaluator.run() does with the same plan twice
        runtime.prepare()
        try:
            runtime.start()
        finally:
            runtime.stop()
    assert built == ["vllm", "vllm"] and recovered == ["m", "m"]
    log = runtime.log_path.read_text()
    assert log.startswith("build 2\n") and "build 1" not in log  # the second run's log, not appended to the first


def test_a_server_that_was_prepared_but_never_started_is_prepared_again_after_stop(monkeypatch, tmp_path):
    runtime = _start(tmp_path, monkeypatch)
    built: list[str] = []
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: built.append(backend) or python)
    runtime.prepare()
    runtime.stop()  # nothing to stop; the run that prepared it is over
    runtime.prepare()
    assert built == ["vllm", "vllm"]


def test_a_failed_server_prepare_names_the_server(monkeypatch, tmp_path):
    servers = _servers(tmp_path, monkeypatch)

    def hook(self):
        raise RuntimeError("building the 'vllm' venv failed: no space left")

    monkeypatch.setattr(SubprocessRuntime, "_prepare", hook)
    with pytest.raises(ServerStartError, match=r"^server 'm': building the 'vllm' venv failed"):
        servers.prepare()

    def named(self):
        raise RuntimeError(f"server '{self.name}': pulling x failed")

    monkeypatch.setattr(SubprocessRuntime, "_prepare", named)
    with pytest.raises(ServerStartError, match=r"^server 'm': pulling x failed$"):  # not named twice
        servers.prepare()


def _signal_in(seconds: float, signum: int) -> None:
    import threading

    threading.Timer(seconds, os.kill, (os.getpid(), signum)).start()


def _child(pid_file: Path) -> None:
    """Run a child that would outlive an unhandled SIGTERM, as a venv build or an image pull does."""
    subprocess.run(["sh", "-c", f'echo $$ > "{pid_file}"; exec sleep 30'], check=True)


@pytest.mark.parametrize("signum", Host.current().stop_signals, ids=lambda s: s.name)
@pytest.mark.parametrize("where", ["server prepare", "backend prepare"])
@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_stop_signal_while_preparing_unwinds_the_run_and_leaves_no_child(monkeypatch, tmp_path, where, signum):
    _mine(monkeypatch, tmp_path)
    monkeypatch.setattr(VenvCache, "ensure", lambda self, backend, python, *a, **kw: python)
    pid_file = tmp_path / "build.pid"
    if where == "server prepare":
        monkeypatch.setattr(SubprocessRuntime, "_prepare", lambda self: _child(pid_file))
    else:
        monkeypatch.setattr(EnvSpec, "ensure", lambda self: _child(pid_file) or self.python)
    launched = _no_server_may_launch(monkeypatch)
    before = signal.getsignal(signum)
    orchestrator = RunOrchestrator(_registry())
    plan = orchestrator.plan(_request(tmp_path))
    _signal_in(1.5, signum)
    with pytest.raises(SystemExit) as caught:
        orchestrator.run(plan)
    assert caught.value.code == 128 + signum  # 143 for SIGTERM, 129 for SIGHUP
    assert _gone(int(pid_file.read_text()))  # the build was stopped with the run
    assert launched == []
    assert signal.getsignal(signum) is before  # restored once the run unwound
    assert (tmp_path / "out" / EvalRequest.SNAPSHOT).is_file()  # written before anything ran


@pytest.mark.parametrize("signum", Host.current().stop_signals, ids=lambda s: s.name)
def test_the_stop_signal_guard_nests_and_the_outermost_restores_the_handler(signum):
    before = signal.getsignal(signum)
    with LaunchedServers._unwinding_on_stop_signals():
        ours = signal.getsignal(signum)
        assert ours is not before
        with LaunchedServers({}):  # the servers' own catch nests inside the run's
            assert signal.getsignal(signum) is ours
        assert signal.getsignal(signum) is ours  # the inner exit did not restore it
    assert signal.getsignal(signum) is before


@pytest.mark.parametrize("signum", Host.current().stop_signals, ids=lambda s: s.name)
def test_the_stop_signal_guard_leaves_an_ignored_signal_ignored(signum):
    # Under nohup SIGHUP is ignored: the run goes on when the terminal closes.
    previous = signal.signal(signum, signal.SIG_IGN)
    try:
        with LaunchedServers._unwinding_on_stop_signals():
            assert signal.getsignal(signum) is signal.SIG_IGN
        assert signal.getsignal(signum) is signal.SIG_IGN
    finally:
        signal.signal(signum, previous)


@pytest.mark.parametrize("signum", Host.current().stop_signals, ids=lambda s: s.name)
def test_a_run_that_launches_no_server_leaves_the_stop_signals_alone(monkeypatch, tmp_path, signum):
    seen = []
    plan_run = RunOrchestrator._run_in_phases
    monkeypatch.setattr(
        RunOrchestrator,
        "_run_in_phases",
        lambda self, plan, *rest: seen.append(signal.getsignal(signum)) or plan_run(self, plan, *rest),
    )
    before = signal.getsignal(signum)
    request = EvalRequest.model_validate(
        {
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["t"]}],
            "output_dir": str(tmp_path / "out"),
        }
    )
    orchestrator = RunOrchestrator(BackendRegistry())
    orchestrator.run(orchestrator.plan(request))
    assert seen == [before]


def _patched_and_stock(tmp_path) -> EvalRequest:
    """An A/B of vLLM: ``patched`` runs as a process here (from ``QUARK_EVAL_VLLM_PYTHON``), ``stock``
    from an image; a workload on each."""
    return EvalRequest.model_validate(
        {
            "services": {
                "patched": {"engine": {"type": "vllm", "model": "/models/m"}, "runtime": {"kind": "subprocess"}},
                "stock": {
                    "engine": {"type": "vllm", "model": "/models/m"},
                    "runtime": {"kind": "docker", "image": "example/engine:1.0"},
                },
            },
            "workloads": [
                {"runtime": {"kind": "subprocess"}, "backend": "echo", "service": name, "tasks": ["a"]}
                for name in ("patched", "stock")
            ],
            "output_dir": str(tmp_path / "out"),
        }
    )


def test_a_run_whose_subprocess_server_uses_the_engines_interpreter_warns_for_the_one_in_a_container(
    monkeypatch, tmp_path
):
    # The variable has an effect (the patched server runs from it), so the run is not refused; the
    # server in a container ignores it, and the plan says so rather than staying silent (QUARK-1948).
    _mine(monkeypatch, tmp_path)
    servers = LaunchedServers.for_request(_patched_and_stock(tmp_path), tmp_path / "logs")
    servers.check_interpreter_overrides()  # nothing refused
    said = [str(w) for w in servers.check_static() if isinstance(w, ServerWarning)]
    assert (
        "server 'stock': QUARK_EVAL_VLLM_PYTHON does not apply to it: the server runs from its image "
        "(example/engine:1.0), not from an interpreter of this machine. It applies to 'patched' "
        "(runtime.kind: subprocess), run as a process here."
    ) in said
    assert not any("server 'patched'" in w and "does not apply" in w for w in said)


def test_the_engines_interpreter_variable_with_every_server_in_a_container_exits_1_before_any_work(
    monkeypatch, tmp_path
):
    # The command line's side of the refusal: exit code 1 and the message, for a run and a dry run, and
    # nothing written (QUARK-1948).
    from click.testing import CliRunner

    from quark_eval.cli import ExitCode, cli

    config = tmp_path / "c.yaml"
    out = tmp_path / "out"
    config.write_text(
        yaml.safe_dump(
            {
                "services": {
                    "main": {
                        "engine": {"type": "vllm", "model": "/models/m"},
                        "runtime": {"kind": "docker", "image": "example/engine:1.0"},
                    }
                },
                "workloads": [
                    {"runtime": {"kind": "subprocess"}, "backend": "echo", "service": "main", "tasks": ["a"]}
                ],
                "output_dir": str(out),
            }
        )
    )
    monkeypatch.setenv(VAR, "/opt/my-vllm/bin/python")
    for dry_run in ((), ("--dry-run",)):
        result = CliRunner().invoke(cli, ["run", "-C", str(config), *dry_run])
        assert result.exit_code == ExitCode.ERROR == 1, result.output
        assert (
            "Error: server 'main': QUARK_EVAL_VLLM_PYTHON is set, but the server runs from its image "
            "(example/engine:1.0), not from an interpreter of this machine: QUARK_EVAL_VLLM_PYTHON applies to "
            "runtime.kind: subprocess only. Unset it."
        ) in " ".join(result.output.split())
    assert not out.exists()


def test_a_run_that_launches_vllm_from_its_venv_not_built_yet_installs_it(tmp_path):
    plan = RunOrchestrator(_registry()).plan(_request(tmp_path))
    assert plan.installs == ["vllm"]  # the served backend runs in this interpreter: nothing of its own
    with pytest.raises(InstallNotAcceptedError) as info:
        Evaluator(accept_backend_install=False).run(plan)
    assert info.value.names == ("vllm",)
    assert not (tmp_path / "out").exists()


def test_a_plan_checks_the_engine_venv_in_the_cache_it_was_made_with(tmp_path):
    # Planned under another cache (an Evaluator's cache_dir), asked after: that cache's venv is the one, not the
    # default cache's, whose vLLM venv is ready here.
    default = VenvCache.default().venv("vllm", VllmServer.lock, Accelerator.ROCM)
    default.python.parent.mkdir(parents=True)
    default.python.touch()
    (default.path / default.READY).touch()
    with VenvCache.under(tmp_path / "other").activate():
        plan = RunOrchestrator(_registry()).plan(_request(tmp_path))
    assert plan.installs == ["vllm"]
    assert RunOrchestrator(_registry()).plan(_request(tmp_path)).installs == []  # the default cache has it
