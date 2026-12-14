# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Shared fixtures. Ensures ``src/`` is importable when tests run from the repo root
without an editable install (CI installs the package, but local `pytest` should work too).

With ``QUARK_EVAL_TEST_PACKAGE=<package>`` (``quark.experimental.eval``) the suite runs against quark-eval as a host
project mounts it instead: see ``mounted_package.py``. Published in a host (``tree.py``), that is the default, and
the suite is skipped, with the reason at the end of pytest's report, when the host was installed without quark-eval
(``QuarkEvalTree.host_unavailable``); any other import error fails it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from .utils.mounted_package import VARIABLE, MountedPackage
from .utils.tree import TREE

_UNAVAILABLE: str | None = None
"""Why the suite does not run here: the host it is published in was installed without quark-eval."""
if TREE.host_package and not os.environ.get(VARIABLE):
    _UNAVAILABLE = TREE.host_unavailable()  # raises what is not a host without quark-eval
    if _UNAVAILABLE is None:
        os.environ[VARIABLE] = TREE.host_package  # its subprocesses run against the same package
if _UNAVAILABLE:
    collect_ignore_glob = ["*"]
elif os.environ.get(VARIABLE):
    MountedPackage.install(os.environ[VARIABLE])  # before anything below imports quark_eval; src/ stays off the path
elif str(TREE.root / "src") not in sys.path:
    sys.path.insert(0, str(TREE.root / "src"))


def pytest_configure(config) -> None:
    # Declared here too, not only in pyproject.toml: a host that publishes the suite runs it with its own pytest
    # configuration, which knows no e2e marker (and Quark's, like ours, refuses unknown markers).
    config.addinivalue_line("markers", "e2e: real end-to-end runs of every backend (e2e/; needs QUARK_EVAL_E2E_MODEL)")


def pytest_terminal_summary(terminalreporter) -> None:
    if _UNAVAILABLE:
        terminalreporter.write_line(f"{TREE.tests}: quark-eval's tests did not run: {_UNAVAILABLE}", yellow=True)


@pytest.fixture(autouse=True)
def _indexes_answer(monkeypatch):
    """Every package index answers, as it does on an AMD machine: a test of a machine where one does not
    (``envs.OptionalExtra``) says so, and no test asks the network."""
    from quark_eval import envs

    monkeypatch.setattr(envs.OptionalExtra, "unreachable", lambda self: None)


@pytest.fixture(autouse=True)
def _standalone_command_name(monkeypatch):
    """The tests read quark-eval's own wording, the same wherever the package is mounted. Mounted in Quark the default
    name is ``quark-cli eval`` (tests/test_for_ci/test_command.py proves that); a test of how a host names it sets
    the name."""
    from quark_eval.command import Command

    monkeypatch.setattr(Command, "name", "quark-eval")


# A stand-in for a model server: a stdlib HTTP server that answers every GET (so /health) and lists
# the model it was started for on /v1/models (argv[4] is the server's own command: the name after
# --served-model-name, else the one after --model-path (SGLang), else the one after ``serve``), and
# spawns a child, like a tensor-parallel worker.
_FAKE_SERVER = """
import http.server, json, os, subprocess, sys
host, port, child_pid_file = sys.argv[1], int(sys.argv[2]), sys.argv[3]
command = json.loads(sys.argv[4]) if len(sys.argv) > 4 else []
if "--served-model-name" in command:
    model = command[command.index("--served-model-name") + 1]
elif "--model-path" in command:
    model = command[command.index("--model-path") + 1]
else:
    model = command[command.index("serve") + 1] if "serve" in command else "m"
if "FAKE_SERVER_MODELS" in os.environ:  # a server that lists other names than it was started for
    models = [name for name in os.environ["FAKE_SERVER_MODELS"].split(",") if name]
else:
    models = [model]
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
open(child_pid_file, "w").write(str(child.pid))
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"data": [{"id": name} for name in models]}).encode() if self.path == "/v1/models" else b""
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a): pass
class S(http.server.HTTPServer):
    allow_reuse_port = False  # its port is its own, as a real server's is
S((host, port), H).serve_forever()
"""


# A stand-in for the docker CLI, with what quark-eval relies on: `run` stays in the foreground
# while the container (here the fake server) lives outside the CLI's process group, as the
# daemon runs it; the CLI forwards SIGTERM to it (--sig-proxy); `rm --force` kills it; `inspect`
# reports the image. Every call is logged to $FAKE_DOCKER_STATE/calls.
_FAKE_DOCKER = """\
import json, os, signal, subprocess, sys, time
from pathlib import Path
state = Path(os.environ["FAKE_DOCKER_STATE"])
with open(state / "calls", "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
command, args = sys.argv[1], sys.argv[2:]
if command == "run" and args[args.index("--entrypoint") + 1] == "stat":  # the device-group probe
    if os.environ.get("FAKE_DOCKER_STAT_FAILS"):
        sys.exit("stat: cannot stat '/dev/kfd': No such file or directory")
    print(os.environ.get("FAKE_DOCKER_STAT_GIDS", "2 1"))
    sys.exit(0)
if command == "run" and "--publish" not in args:  # a backend's container: its entrypoint runs here
    if os.environ.get("FAKE_DOCKER_RUN_EXIT"):
        sys.exit(int(os.environ["FAKE_DOCKER_RUN_EXIT"]))
    name = args[args.index("--name") + 1]
    entry = args.index("--entrypoint")
    program, rest = args[entry + 1], args[entry + 3 :]
    env = {}
    if "--env-file" in args:
        env = dict(line.split("=", 1) for line in Path(args[args.index("--env-file") + 1]).read_text().splitlines())
        (state / "container-env").write_text(json.dumps(env))
    cwd = args[args.index("--workdir") + 1] if "--workdir" in args else None
    # The image's own python (this one), PATH and what this python needs to load (CI's setup-python
    # links libpython through LD_LIBRARY_PATH); nothing else of the CLI's environment.
    own = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH") if k in os.environ}
    child = subprocess.Popen(
        [sys.executable if program == "python" else program, *rest],
        cwd=cwd, env={**own, **env}, start_new_session=True,
    )
    (state / name).write_text(str(child.pid))
    labels = dict(args[i + 1].split("=", 1) for i, a in enumerate(args) if a == "--label")
    (state / f"{name}.labels").write_text(json.dumps(labels))
    signal.signal(signal.SIGTERM, lambda *_: os.killpg(child.pid, signal.SIGTERM))
    code = child.wait()
    (state / name).unlink(missing_ok=True)  # --rm
    (state / f"{name}.labels").unlink(missing_ok=True)
    sys.exit(code)
if command == "run":
    failing = os.environ.get("FAKE_DOCKER_FAIL_SERVICE")
    if os.environ.get("FAKE_DOCKER_RUN_EXIT") or (failing and f"quark-eval.service={failing}" in args):
        sys.exit(int(os.environ.get("FAKE_DOCKER_RUN_EXIT", "125")))
    name = args[args.index("--name") + 1]
    host, port, _ = args[args.index("--publish") + 1].split(":")
    import socket  # the daemon publishes the port before it starts the container
    with socket.socket() as probe:
        try:
            probe.bind((host, int(port)))
        except OSError as exc:
            print(f"docker: Error response from daemon: Bind for {host}:{port} failed: {exc}", file=sys.stderr)
            sys.exit(125)
    env = {}
    if "--env-file" in args:  # KEY=VALUE lines, read by the CLI when it creates the container
        env = dict(line.split("=", 1) for line in Path(args[args.index("--env-file") + 1]).read_text().splitlines())
    (state / "container-env").write_text(json.dumps(env))
    (state / "cli-env").write_text(json.dumps({k: os.environ.get(k) for k in ("PATH", "DOCKER_HOST")}))
    server = subprocess.Popen(
        [sys.executable, "-c", SERVER, host, port, str(state / "child.pid"), json.dumps(args)], start_new_session=True
    )
    (state / name).write_text(str(server.pid))
    labels = dict(args[i + 1].split("=", 1) for i, a in enumerate(args) if a == "--label")
    (state / f"{name}.labels").write_text(json.dumps(labels))
    if os.environ.get("FAKE_DOCKER_IGNORE_TERM"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    else:
        signal.signal(signal.SIGTERM, lambda *_: os.killpg(server.pid, signal.SIGTERM))
    sys.exit(server.wait())
if command == "rm":
    if os.environ.get("FAKE_DOCKER_RM_FAILS") == "silent":  # a CLI that died, as by SIGKILL: no message
        sys.exit(1)
    if os.environ.get("FAKE_DOCKER_RM_FAILS"):
        sys.exit("Cannot connect to the Docker daemon")
    container = state / args[-1]
    if not container.exists():
        sys.exit(f"Error response from daemon: No such container: {args[-1]}")
    try:
        os.killpg(int(container.read_text()), signal.SIGKILL)
    except ProcessLookupError:
        pass
    container.unlink()
    (state / f"{args[-1]}.labels").unlink(missing_ok=True)
elif command == "ps":  # every container with the owner label: its name, a tab, the label
    for labels_file in sorted(state.glob("*.labels")):
        name = labels_file.name.removesuffix(".labels")
        owner = json.loads(labels_file.read_text()).get("quark-eval.owner")
        if owner is not None and (state / name).exists():
            print(f"{name}\t{owner}")
elif command == "container" and "{{.State.Running}}" in args:  # running while its server is
    answer = os.environ.get("FAKE_DOCKER_RUNNING")  # what the daemon does with the question, if not answer it
    if answer == "unreachable":
        sys.exit("Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?")
    if answer == "hangs":
        time.sleep(60)
    if answer == "false":  # a container that stopped and was not removed
        print("false")
        sys.exit(0)
    container = state / args[-1]
    try:
        os.kill(int(container.read_text()), 0)
    except (FileNotFoundError, ProcessLookupError):
        sys.exit(f"Error: No such container: {args[-1]}")
    print("true")
elif command == "container":
    if os.environ.get("FAKE_DOCKER_INSPECT_FAILS"):
        sys.exit("Error response from daemon: inspect failed")
    print("sha256:feed")
elif command == "image" and "{{.Id}}" in args:  # is the image here?
    if os.environ.get("FAKE_DOCKER_IMAGE_MISSING") and not (state / "pulled").exists():
        sys.exit(f"Error: No such image: {args[-1]}")
    print(os.environ.get("FAKE_DOCKER_IMAGE_ID", "sha256:feed"))  # the tag now; a container records sha256:feed
elif command == "pull":
    import time
    print(f"pulling {args[-1]}", flush=True)
    time.sleep(float(os.environ.get("FAKE_DOCKER_PULL_SECONDS", "0")))
    if os.environ.get("FAKE_DOCKER_PULL_FAILS"):
        sys.exit("Error response from daemon: manifest unknown")
    (state / "pulled").touch()
    print("pulled", flush=True)
elif command == "image":
    print(os.environ.get("FAKE_DOCKER_DIGESTS", "other/engine@sha256:0ther example/engine@sha256:beef"))
"""


class FakeDocker:
    """The stand-in docker CLI the ``docker`` fixture puts first on ``PATH``.

    Args:
        state: Its state directory: the call log, one file per running container (its pid),
            the environment a container got.
    """

    def __init__(self, state: Path) -> None:
        self.state = state

    def calls(self) -> list[list[str]]:
        """Every ``docker`` call so far, as its arguments."""
        log = self.state / "calls"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def runs(self) -> list[list[str]]:
        """The ``docker run`` calls that started a server (not the device-group probe)."""
        return [call for call in self.calls() if call[0] == "run" and "stat" not in call]

    def container_env(self) -> dict[str, str]:
        """The environment the last container got through ``--env-file``."""
        return dict(json.loads((self.state / "container-env").read_text()))

    def cli_env(self) -> dict[str, str | None]:
        """The ``PATH`` and ``DOCKER_HOST`` the docker CLI itself ran with, for the last container."""
        return dict(json.loads((self.state / "cli-env").read_text()))


@pytest.fixture
def docker(monkeypatch, tmp_path) -> FakeDocker:
    """The fake docker CLI, first on PATH."""
    state, bindir = tmp_path / "docker-state", tmp_path / "bin"
    state.mkdir()
    bindir.mkdir()
    cli = bindir / "docker"
    cli.write_text(f"#!{sys.executable}\nSERVER = {_FAKE_SERVER!r}\n{_FAKE_DOCKER}")
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_DOCKER_STATE", str(state))
    return FakeDocker(state)


MakeVenv = Callable[..., Path]


@pytest.fixture
def make_venv() -> MakeVenv:
    """Make a real virtualenv of this Python at ``root``, as uv makes a backend's, and return its
    interpreter: ``make_venv(root, startup=None, version=None)``.

    ``startup`` is Python that every start of the interpreter runs first (a ``.pth`` file in its
    site-packages), to make a real interpreter misbehave the same way on every OS: print to
    stderr and exit 3, or exit 0 printing nothing. ``version`` replaces the Python version its
    ``pyvenv.cfg`` records.
    """

    from uv import find_uv_bin

    from quark_eval.host import Host  # here, not at the top: quark_eval is importable only once the code above ran

    def make(root: Path, *, startup: str | None = None, version: str | None = None) -> Path:
        subprocess.run([find_uv_bin(), "venv", "--quiet", "--python", sys.executable, str(root)], check=True)
        python = root / Host.current().venv_python
        if startup is not None:
            ask = "import sysconfig; print(sysconfig.get_path('purelib'))"
            purelib = subprocess.run([str(python), "-c", ask], check=True, capture_output=True, text=True)
            Path(purelib.stdout.strip(), "_startup.pth").write_text(f"import os, sys; {startup}\n", encoding="utf-8")
        if version is not None:
            cfg = root / "pyvenv.cfg"
            lines = cfg.read_text(encoding="utf-8").splitlines()
            kept = [line for line in lines if line.partition("=")[0].strip() not in ("version", "version_info")]
            cfg.write_text("\n".join([*kept, f"version_info = {version}"]) + "\n", encoding="utf-8")
        return python

    return make
