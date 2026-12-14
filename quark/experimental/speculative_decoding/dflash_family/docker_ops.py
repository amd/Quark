#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Host-side Docker, port, GPU-load and disk guards for the DFlash-family runner.

Every guard fails closed and never touches a resource it did not create; external commands go through :class:`CommandRunner`."""

from __future__ import annotations

import contextlib
import getpass
import grp
import json
import os
import random
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from quark.experimental.speculative_decoding.utils.logging import get_logger

logger = get_logger(__name__)

LABEL_OWNER = "qsd.owner"
LABEL_RUN_ID = "qsd.run_id"
LABEL_METHOD = "qsd.method"
LABEL_ROLE = "qsd.role"

#: Ports handed to vLLM servers; anything outside this window is never allocated.
PORT_RANGE: tuple[int, int] = (18000, 18999)
#: Decimal gigabyte, the unit ``df``/the plan use for the disk gate.
GB = 1_000_000_000
#: ``available - predicted_peak`` must stay at or above this many bytes.
DISK_RESERVE_BYTES = 200 * GB
#: GPU utilisation (percent) above which an unoccupied GPU counts as externally loaded.
DEFAULT_UTIL_THRESHOLD = 10.0

KFD_ROOT = Path("/sys/class/kfd/kfd")
PROC_ROOT = Path("/proc")
DRM_ROOT = Path("/sys/class/drm")

IMAGE_STATE_DIR = "/opt/qsd"

# GPU selection inside our containers is CUDA_VISIBLE_DEVICES only. Setting one of
# these as well makes HIP/ROCr renumber devices underneath vLLM/Ray.
_FORBIDDEN_GPU_ENV = frozenset({"HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"})
_ROLE_RE = re.compile(r"^(gen\d+|train|base|spec|ctrl|tool)(-[a-z0-9]+)*$")
_METHOD_RE = re.compile(r"^[a-z0-9]+$")
_NAME_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")


# --------------------------------------------------------------------------- commands


@dataclass(frozen=True)
class CommandResult:
    """Outcome of one external command."""

    argv: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def check(self, what: str | None = None) -> CommandResult:
        """Raise :class:`CommandError` unless the command succeeded."""
        if not self.ok:
            raise CommandError(self, what)
        return self


class CommandError(RuntimeError):
    """An external command (docker, git, ss, ...) exited non-zero."""

    def __init__(self, result: CommandResult, what: str | None = None) -> None:
        self.result = result
        detail = (result.stderr or result.stdout).strip()
        if len(detail) > 2000:
            detail = "..." + detail[-2000:]
        label = what or " ".join(result.argv[:3])
        super().__init__(f"{label} failed (exit {result.returncode}): {detail or '<no output>'}")


class CommandRunner(Protocol):
    """Callable that runs ``argv`` and captures its output; injected for tests."""

    def __call__(self, argv: Sequence[str], *, timeout: float | None = None) -> CommandResult: ...


def run_command(argv: Sequence[str], *, timeout: float | None = None) -> CommandResult:
    """Default :class:`CommandRunner`: run without a shell and capture text output."""
    args = tuple(str(a) for a in argv)
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError as error:
        return CommandResult(args, 127, "", f"{args[0]}: command not found ({error})")
    except subprocess.TimeoutExpired as error:
        out = error.stdout if isinstance(error.stdout, str) else ""
        return CommandResult(args, 124, out, f"timed out after {timeout}s")
    return CommandResult(args, proc.returncode, proc.stdout, proc.stderr)


# --------------------------------------------------------------------------- identity


def sanitize_name_part(value: str) -> str:
    """Map ``value`` onto Docker's container-name alphabet (``[A-Za-z0-9_.-]``)."""
    cleaned = _UNSAFE_NAME_CHARS.sub("-", value.strip()).strip("-.")
    if not cleaned:
        raise ValueError(f"cannot derive a container-name component from {value!r}")
    return cleaned


def current_user() -> str:
    """Return the invoking user, sanitized for container names and labels."""
    return sanitize_name_part(os.environ.get("USER") or getpass.getuser())


def utc_timestamp(now: datetime | None = None) -> str:
    """``yyyymmddThhmmss`` in UTC, the timestamp format inside run ids."""
    moment = now or datetime.now(UTC)
    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%S")


def new_run_id(method: str, *, now: datetime | None = None, suffix: str | None = None) -> str:
    """Return ``{method}-{utc yyyymmddThhmmss}-{4 hex}``."""
    tail = suffix if suffix is not None else os.urandom(2).hex()
    if not re.fullmatch(r"[0-9a-f]{4}", tail):
        raise ValueError(f"run-id suffix must be 4 lowercase hex digits, got {tail!r}")
    return f"{sanitize_name_part(method)}-{utc_timestamp(now)}-{tail}"


def validate_role(role: str) -> str:
    """Accept ``gen{i}``/``train``/``base``/``spec``/``ctrl``/``tool`` (optionally ``-suffix``)."""
    if not _ROLE_RE.fullmatch(role):
        raise ValueError(
            f"unknown container role {role!r}; expected gen<i>, train, base, spec, ctrl or tool, "
            "optionally followed by -<lowercase suffix>"
        )
    return role


@dataclass(frozen=True)
class RunIdentity:
    """Who owns a run's containers: the label/name contract of DESIGN §3."""

    user: str
    method: str
    run_id: str

    def __post_init__(self) -> None:
        for name in ("user", "run_id"):
            value = getattr(self, name)
            if not _NAME_PART_RE.fullmatch(value):
                raise ValueError(f"RunIdentity.{name}={value!r} is not a valid container-name component")
        if not _METHOD_RE.fullmatch(self.method):
            raise ValueError(f"RunIdentity.method={self.method!r} must be lowercase alphanumeric")

    def container_name(self, role: str) -> str:
        return f"qsd-{self.user}-{self.method}-{validate_role(role)}-{self.run_id}"

    def served_name(self, role: str) -> str:
        """Run-unique vLLM ``--served-model-name`` for ``role``."""
        return f"qsd-{self.run_id}-{validate_role(role)}"

    def labels(self, role: str) -> dict[str, str]:
        return {
            LABEL_OWNER: self.user,
            LABEL_RUN_ID: self.run_id,
            LABEL_METHOD: self.method,
            LABEL_ROLE: validate_role(role),
        }

    def owns(self, labels: Mapping[str, str] | None) -> bool:
        """True only when both the owner and the run-id labels match this run."""
        if not labels:
            return False
        return labels.get(LABEL_OWNER) == self.user and labels.get(LABEL_RUN_ID) == self.run_id


# --------------------------------------------------------------------------- docker run argv


@dataclass(frozen=True)
class Mount:
    """One bind mount; read-only unless stated otherwise."""

    host: str
    container: str
    read_only: bool = True

    def arg(self) -> str:
        if ":" in self.host or ":" in self.container:
            raise ValueError(f"bind mount paths must not contain ':': {self.host!r} -> {self.container!r}")
        if not os.path.isabs(self.host) or not self.container.startswith("/"):
            raise ValueError(f"bind mounts need absolute paths: {self.host!r} -> {self.container!r}")
        return f"{self.host}:{self.container}" + (":ro" if self.read_only else "")


def gpu_device_args(render_gid: int) -> list[str]:
    """Flags every GPU container gets (DESIGN §3); the render group is numeric on purpose."""
    return [
        "--device=/dev/kfd",
        "--device=/dev/dri",
        "--group-add",
        "video",
        # The pinned image has no ``render`` group, so pass the host's numeric GID.
        "--group-add",
        str(int(render_gid)),
        "--ipc=host",
        "--network=host",
        "--shm-size",
        "64G",
        "--security-opt",
        "seccomp=unconfined",
        # A GPU memory fault dumps a huge core file into the run tree; never let one fill the disk.
        "--ulimit",
        "core=0",
    ]


def docker_run_argv(
    identity: RunIdentity,
    role: str,
    image: str,
    *,
    command: Sequence[str] = (),
    entrypoint: str | None = None,
    gpus: Sequence[int] | None = None,
    render_gid: int | None = None,
    mounts: Sequence[Mount] = (),
    env: Mapping[str, str] | None = None,
    network: str = "none",
    detach: bool = True,
    workdir: str | None = None,
    user: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build a labelled ``docker run`` command line; ``gpus`` adds the GPU device, group and IPC flags.

    HIP/ROCr visibility variables are rejected; select GPUs with ``CUDA_VISIBLE_DEVICES`` only."""
    environment = dict(env or {})
    forbidden = sorted(_FORBIDDEN_GPU_ENV.intersection(environment))
    if forbidden:
        raise ValueError(f"select GPUs with CUDA_VISIBLE_DEVICES only; remove {', '.join(forbidden)} from the env")
    if "CUDA_VISIBLE_DEVICES" in environment:
        raise ValueError("pass GPU indices through gpus=..., not a CUDA_VISIBLE_DEVICES env entry")

    argv = ["docker", "run"]
    if detach:
        argv.append("-d")
    argv += ["--name", identity.container_name(role)]
    for key, value in identity.labels(role).items():
        argv += ["--label", f"{key}={value}"]
    if gpus is not None:
        if not gpus:
            raise ValueError("gpus must name at least one GPU index (or be None for a CPU-only container)")
        if render_gid is None:
            raise ValueError("GPU containers need the host render GID (see host_render_gid())")
        if network != "host" and network != "none":
            raise ValueError(f"GPU containers always use --network=host, got network={network!r}")
        argv += gpu_device_args(render_gid)
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(int(g)) for g in gpus)
    else:
        if network not in ("none", "host", "bridge"):
            raise ValueError(f"unsupported docker network {network!r}; use none, host or bridge")
        argv.append(f"--network={network}")
    targets = [mount.container for mount in mounts]
    duplicates = sorted({target for target in targets if targets.count(target) > 1})
    if duplicates:
        raise ValueError(f"duplicate container mount points (docker refuses them): {', '.join(duplicates)}")
    for mount in mounts:
        argv += ["-v", mount.arg()]
    for key in sorted(environment):
        argv += ["-e", f"{key}={environment[key]}"]
    if workdir:
        argv += ["-w", workdir]
    if user:
        argv += ["--user", user]
    argv += list(extra_args)
    if entrypoint:
        argv += ["--entrypoint", entrypoint]
    argv.append(image)
    argv += list(command)
    return argv


def prepend_pythonpath(image_pythonpath: str | None, *paths: str) -> str:
    """Return ``PYTHONPATH`` with ``paths`` in front of the image's own value (it carries ``amd_smi``)."""
    parts = [p for p in paths if p]
    if image_pythonpath:
        parts.append(image_pythonpath)
    return ":".join(parts)


def image_env(image: str, *, runner: CommandRunner = run_command) -> dict[str, str]:
    """Return the ``ENV`` of a local image (e.g. to extend its ``PYTHONPATH``)."""
    result = runner(["docker", "image", "inspect", "--format", "{{json .Config.Env}}", image]).check(
        f"docker image inspect {image}"
    )
    values = json.loads(result.stdout or "[]") or []
    env: dict[str, str] = {}
    for item in values:
        key, _, value = str(item).partition("=")
        env[key] = value
    return env


# --------------------------------------------------------------------------- containers


class ForeignContainerError(RuntimeError):
    """A container we were about to touch does not carry this run's labels."""


@dataclass(frozen=True)
class ContainerState:
    """The parts of ``docker inspect`` the guards rely on."""

    id: str
    name: str
    labels: Mapping[str, str]
    running: bool
    status: str
    exit_code: int | None
    pid: int | None
    image: str = ""


def _parse_inspect(payload: Mapping[str, Any]) -> ContainerState:
    config = payload.get("Config") or {}
    state = payload.get("State") or {}
    labels = config.get("Labels") or {}
    pid = state.get("Pid")
    exit_code = state.get("ExitCode")
    return ContainerState(
        id=str(payload.get("Id", "")),
        name=str(payload.get("Name", "")).lstrip("/"),
        labels={str(k): str(v) for k, v in labels.items()},
        running=bool(state.get("Running", False)),
        status=str(state.get("Status", "")),
        exit_code=int(exit_code) if isinstance(exit_code, int) else None,
        pid=int(pid) if isinstance(pid, int) and pid > 0 else None,
        image=str(config.get("Image", "")),
    )


def inspect_container(ref: str, *, runner: CommandRunner = run_command) -> ContainerState | None:
    """Inspect a container by name or id; ``None`` when no such container exists."""
    result = runner(["docker", "inspect", "--type", "container", ref])
    if not result.ok:
        text = f"{result.stderr}\n{result.stdout}".lower()
        if "no such" in text or "not found" in text:
            return None
        result.check(f"docker inspect {ref}")
    payload = json.loads(result.stdout or "[]")
    if not payload:
        return None
    return _parse_inspect(payload[0])


def container_logs(ref: str, *, runner: CommandRunner = run_command, tail: int | None = None) -> str:
    """Return a container's combined stdout/stderr (vLLM logs to stderr)."""
    argv = ["docker", "logs"]
    if tail is not None:
        argv += ["--tail", str(int(tail))]
    result = runner([*argv, ref])
    return f"{result.stdout}{result.stderr}"


def remove_container(ref: str, identity: RunIdentity, *, runner: CommandRunner = run_command) -> bool:
    """``docker rm -f`` a container of this run by id; refuse anything with other labels.

    Returns ``False`` when no such container exists."""
    state = inspect_container(ref, runner=runner)
    if state is None:
        return False
    if not identity.owns(state.labels):
        raise ForeignContainerError(
            f"refusing to remove container {state.name or ref!r}: labels "
            f"{LABEL_OWNER}={state.labels.get(LABEL_OWNER)!r} {LABEL_RUN_ID}={state.labels.get(LABEL_RUN_ID)!r} "
            f"do not match this run ({identity.user!r}, {identity.run_id!r}). Remove it yourself if it is yours, "
            "or pick another run id."
        )
    runner(["docker", "rm", "-f", state.id]).check(f"docker rm -f {state.name}")
    logger.info("removed container %s (%s)", state.name, state.id[:12])
    return True


def ensure_name_available(name: str, identity: RunIdentity, *, runner: CommandRunner = run_command) -> None:
    """Clear a stale container of this run with ``name``; refuse a foreign one."""
    remove_container(name, identity, runner=runner)


def list_run_containers(identity: RunIdentity, *, runner: CommandRunner = run_command) -> list[ContainerState]:
    """All containers (running or not) whose owner and run-id labels match ``identity``."""
    result = runner(
        [
            "docker",
            "ps",
            "-a",
            "-q",
            "--no-trunc",
            "--filter",
            f"label={LABEL_OWNER}={identity.user}",
            "--filter",
            f"label={LABEL_RUN_ID}={identity.run_id}",
        ]
    ).check("docker ps")
    states = []
    for container_id in (line.strip() for line in result.stdout.splitlines()):
        if not container_id:
            continue
        state = inspect_container(container_id, runner=runner)
        # The ps filter is the first line of defence; re-check the labels we
        # actually got back before anyone acts on the list.
        if state is not None and identity.owns(state.labels):
            states.append(state)
    return states


def cleanup_run_containers(
    identity: RunIdentity,
    *,
    runner: CommandRunner = run_command,
    roles: Iterable[str] | None = None,
    keep: Callable[[ContainerState], bool] | None = None,
) -> list[str]:
    """Remove this run's containers (optionally only some roles); ``keep`` exempts matches."""
    wanted = set(roles) if roles is not None else None
    removed = []
    for state in list_run_containers(identity, runner=runner):
        if wanted is not None and state.labels.get(LABEL_ROLE) not in wanted:
            continue
        if keep is not None and keep(state):
            continue
        if remove_container(state.id, identity, runner=runner):
            removed.append(state.name)
    return removed


def wait_container(ref: str, *, runner: CommandRunner = run_command, timeout: float | None = None) -> int:
    """Block until a container exits and return its exit code (``docker wait``)."""
    result = runner(["docker", "wait", ref], timeout=timeout).check(f"docker wait {ref}")
    lines = [line for line in result.stdout.split() if line.strip()]
    if not lines:
        raise RuntimeError(f"docker wait {ref} returned no exit code")
    return int(lines[-1])


def container_pids(ref: str, *, runner: CommandRunner = run_command) -> set[int]:
    """Host PIDs of every process in a container (``docker top``); empty when not running."""
    result = runner(["docker", "top", ref, "-eo", "pid"])
    if not result.ok:
        return set()
    pids = set()
    for line in result.stdout.splitlines()[1:]:
        token = line.strip().split(" ")[0] if line.strip() else ""
        if token.isdigit():
            pids.add(int(token))
    return pids


def run_container_pids(identity: RunIdentity, *, runner: CommandRunner = run_command) -> set[int]:
    """Host PIDs of every process in this run's running, labelled containers."""
    pids: set[int] = set()
    for state in list_run_containers(identity, runner=runner):
        if state.running:
            pids |= container_pids(state.id, runner=runner)
    return pids


# --------------------------------------------------------------------------- ports


def parse_ss_listening(text: str) -> set[int]:
    """Ports from ``ss -Htln`` output (local address is the 4th column)."""
    ports: set[int] = set()
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 4:
            continue
        # Without -H the first line is a header; with it every line is a socket.
        local = fields[3] if fields[0].upper() in ("LISTEN", "UNCONN") else ""
        if not local:
            continue
        port = local.rsplit(":", 1)[-1]
        if port.isdigit():
            ports.add(int(port))
    return ports


def parse_proc_net_tcp(text: str) -> set[int]:
    """Listening ports from ``/proc/net/tcp`` or ``/proc/net/tcp6`` (state ``0A``)."""
    ports: set[int] = set()
    for line in text.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 4 or fields[3] != "0A":
            continue
        _, _, port_hex = fields[1].rpartition(":")
        try:
            ports.add(int(port_hex, 16))
        except ValueError:
            continue
    return ports


def listening_ports(
    *,
    runner: CommandRunner = run_command,
    proc_net: Sequence[Path] = (Path("/proc/net/tcp"), Path("/proc/net/tcp6")),
) -> set[int]:
    """Listening TCP ports in the host network namespace (``ss``, else ``/proc/net``)."""
    result = runner(["ss", "-Htln"])
    if result.ok:
        return parse_ss_listening(result.stdout)
    ports: set[int] = set()
    for path in proc_net:
        try:
            ports |= parse_proc_net_tcp(path.read_text(encoding="utf-8"))
        except OSError:
            continue
    return ports


def port_is_bindable(port: int, host: str = "0.0.0.0") -> bool:
    """True when ``host:port`` can be bound right now (no SO_REUSEADDR, so TIME_WAIT counts as busy)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def allocate_ports(
    count: int,
    *,
    exclude: Iterable[int] = (),
    listening: set[int] | None = None,
    runner: CommandRunner = run_command,
    bindable: Callable[[int], bool] = port_is_bindable,
    rng: random.Random | None = None,
    port_range: tuple[int, int] = PORT_RANGE,
) -> list[int]:
    """Pick ``count`` free ports in ``port_range``: not listening, not in ``exclude``, and bindable.

    A race with another run is caught by the readiness check."""
    low, high = port_range
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if not (1024 <= low <= high <= 65535):
        raise ValueError(f"invalid port range {port_range}")
    busy = set(listening if listening is not None else listening_ports(runner=runner)) | set(exclude)
    span = high - low + 1
    start = (rng or random.Random()).randrange(span)
    chosen: list[int] = []
    for step in range(span):
        port = low + (start + step) % span
        if port in busy:
            continue
        if not bindable(port):
            busy.add(port)
            continue
        chosen.append(port)
        busy.add(port)
        if len(chosen) == count:
            return chosen
    raise RuntimeError(
        f"only {len(chosen)} of {count} free ports available in {low}-{high}; stop idle servers of earlier runs "
        "(only ones labelled with your user) and retry"
    )


# --------------------------------------------------------------------------- readiness

HttpGet = Callable[[str, float], tuple[int, str]]


def http_get(url: str, timeout: float) -> tuple[int, str]:
    """GET ``url`` bypassing any HTTP proxy; returns ``(status, body)`` or raises :class:`OSError`."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            return int(response.status), response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace") if error.fp is not None else ""
        return int(error.code), body


class ServerStartupError(RuntimeError):
    """Our server exited, vanished, misreported its config, or never became ready."""


class ForeignServerError(RuntimeError):
    """Something other than this run's server answers on the port, or the labels are wrong."""


@dataclass(frozen=True)
class ReadinessCheck:
    """What a ready server of this run must look like."""

    identity: RunIdentity
    role: str
    container: str
    port: int
    served_name: str
    root: str
    host: str = "127.0.0.1"
    max_model_len: int | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


def _metrics_has_model(text: str, served_name: str) -> bool:
    return f'model_name="{served_name}"' in text


def probe_ready(
    check: ReadinessCheck,
    *,
    runner: CommandRunner = run_command,
    http: HttpGet = http_get,
    request_timeout: float = 5.0,
    logs_tail: int = 80,
) -> bool:
    """One readiness probe: ``True`` when ready, ``False`` while starting.

    Raises :class:`ForeignServerError` if the server is not ours, :class:`ServerStartupError` if it exited."""
    state = inspect_container(check.container, runner=runner)
    if state is None:
        raise ServerStartupError(f"container {check.container} disappeared while starting")
    if not check.identity.owns(state.labels) or state.labels.get(LABEL_ROLE) != check.role:
        raise ForeignServerError(
            f"container {check.container} carries labels {dict(state.labels)}, expected owner={check.identity.user} "
            f"run_id={check.identity.run_id} role={check.role}"
        )
    if not state.running:
        tail = container_logs(state.id, runner=runner, tail=logs_tail)
        raise ServerStartupError(
            f"container {check.container} exited (status={state.status}, exit={state.exit_code}) before becoming "
            f"ready; last log lines:\n{tail}"
        )
    try:
        status, body = http(f"{check.base_url}/v1/models", request_timeout)
    except (OSError, ValueError):
        return False
    if status != 200:
        return False
    try:
        models = json.loads(body).get("data") or []
    except (ValueError, AttributeError) as error:
        raise ForeignServerError(f"{check.base_url}/v1/models did not return vLLM JSON: {body[:200]!r}") from error
    served = {str(m.get("id")): m for m in models if isinstance(m, dict)}
    card = served.get(check.served_name)
    if card is None:
        raise ForeignServerError(
            f"{check.base_url} serves {sorted(served)} instead of {check.served_name!r}; another server owns this "
            "port. Nothing was measured; pick new ports and retry."
        )
    if str(card.get("root")) != check.root:
        raise ForeignServerError(
            f"{check.base_url} serves {check.served_name!r} from root {card.get('root')!r}, expected {check.root!r}"
        )
    if check.max_model_len is not None and card.get("max_model_len") not in (None, check.max_model_len):
        raise ServerStartupError(
            f"{check.served_name!r} reports max_model_len={card.get('max_model_len')}, expected {check.max_model_len}"
        )
    try:
        metrics_status, metrics = http(f"{check.base_url}/metrics", request_timeout)
    except (OSError, ValueError):
        return False
    if metrics_status != 200:
        return False
    if not _metrics_has_model(metrics, check.served_name):
        raise ForeignServerError(
            f"{check.base_url}/metrics has no model_name={check.served_name!r} label; refusing to measure a server "
            "whose counters may belong to someone else"
        )
    return True


def wait_ready(
    check: ReadinessCheck,
    *,
    runner: CommandRunner = run_command,
    http: HttpGet = http_get,
    timeout_s: float = 1800.0,
    poll_s: float = 5.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> float:
    """Poll :func:`probe_ready` until ready; returns seconds waited."""
    start = clock()
    while True:
        if probe_ready(check, runner=runner, http=http):
            waited = clock() - start
            logger.info("%s ready on port %d after %.0fs", check.served_name, check.port, waited)
            return waited
        if clock() - start >= timeout_s:
            tail = container_logs(check.container, runner=runner, tail=60)
            raise ServerStartupError(
                f"{check.container} was not ready on port {check.port} after {timeout_s:.0f}s; last log lines:\n{tail}"
            )
        sleep(poll_s)


# --------------------------------------------------------------------------- GPU load


@dataclass(frozen=True)
class GpuNode:
    """One GPU in KFD topology order (the order HIP/CUDA_VISIBLE_DEVICES indices use)."""

    index: int
    gpu_id: int
    node: int
    render_minor: int | None = None


@dataclass(frozen=True)
class KfdProcess:
    """A process holding ``/dev/kfd``; ``vram`` maps GPU index (``-1`` unknown) to bytes."""

    pid: int
    comm: str
    vram: Mapping[int, int] = field(default_factory=dict)
    vram_unknown: bool = False

    def vram_on(self, gpus: Iterable[int] | None) -> int:
        if gpus is None:
            return sum(self.vram.values())
        wanted = set(gpus)
        return sum(v for g, v in self.vram.items() if g in wanted or g < 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "comm": self.comm,
            "vram_bytes": {str(k): v for k, v in sorted(self.vram.items())},
            "vram_unknown": self.vram_unknown,
        }


def _read_properties(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.strip().partition(" ")
        if key:
            values[key] = value.strip()
    return values


def read_kfd_topology(kfd_root: Path = KFD_ROOT) -> list[GpuNode]:
    """GPU nodes in topology order; CPU nodes (``gpu_id`` 0) are skipped."""
    nodes_dir = kfd_root / "topology" / "nodes"
    entries = sorted((p for p in nodes_dir.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    gpus: list[GpuNode] = []
    for entry in entries:
        try:
            gpu_id = int((entry / "gpu_id").read_text(encoding="utf-8").strip() or 0)
        except (OSError, ValueError):
            continue
        if gpu_id == 0:
            continue
        minor: int | None = None
        try:
            props = _read_properties(entry / "properties")
            if "drm_render_minor" in props:
                minor = int(props["drm_render_minor"])
        except (OSError, ValueError):
            minor = None
        gpus.append(GpuNode(index=len(gpus), gpu_id=gpu_id, node=int(entry.name), render_minor=minor))
    return gpus


def read_kfd_processes(
    nodes: Sequence[GpuNode],
    *,
    kfd_root: Path = KFD_ROOT,
    proc_root: Path = PROC_ROOT,
) -> list[KfdProcess]:
    """Every process that has ``/dev/kfd`` open, with per-GPU VRAM."""
    index_of = {n.gpu_id: n.index for n in nodes}
    proc_dir = kfd_root / "proc"
    try:
        pid_dirs = sorted((p for p in proc_dir.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    except FileNotFoundError:
        return []
    processes = []
    for pid_dir in pid_dirs:
        pid = int(pid_dir.name)
        try:
            comm = (proc_root / str(pid) / "comm").read_text(encoding="utf-8").strip()
        except OSError:
            comm = "?"
        vram: dict[int, int] = {}
        unknown = False
        try:
            files = [p for p in pid_dir.iterdir() if p.name.startswith("vram_")]
        except FileNotFoundError:
            continue  # the process exited between listing and reading
        except OSError:
            files, unknown = [], True
        for vram_file in files:
            try:
                gpu_id = int(vram_file.name.split("_", 1)[1])
                used = int(vram_file.read_text(encoding="utf-8").strip() or 0)
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                unknown = True
                continue
            index = index_of.get(gpu_id, -1)
            vram[index] = vram.get(index, 0) + used
        processes.append(KfdProcess(pid=pid, comm=comm, vram=vram, vram_unknown=unknown))
    return processes


def read_gpu_busy(nodes: Sequence[GpuNode], *, drm_root: Path = DRM_ROOT) -> dict[int, float]:
    """``gpu_busy_percent`` per GPU index via each node's DRM render minor."""
    busy: dict[int, float] = {}
    for node in nodes:
        if node.render_minor is None:
            continue
        path = drm_root / f"renderD{node.render_minor}" / "device" / "gpu_busy_percent"
        try:
            busy[node.index] = float(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
    return busy


def parse_rocm_smi_use(text: str) -> dict[int, float]:
    """Parse ``rocm-smi --showuse --json`` (``{"card0": {"GPU use (%)": "3"}}``)."""
    try:
        payload = json.loads(text)
    except ValueError:
        return {}
    busy: dict[int, float] = {}
    if not isinstance(payload, dict):
        return busy
    for card, values in payload.items():
        match = re.fullmatch(r"card(\d+)", str(card))
        if not match or not isinstance(values, dict):
            continue
        for key, value in values.items():
            if "use" in str(key).lower():
                with contextlib.suppress(ValueError):
                    busy[int(match.group(1))] = float(str(value).strip().rstrip("%"))
                break
    return busy


@dataclass(frozen=True)
class GpuLoadReport:
    """Result of one external-GPU-load check."""

    checked_gpus: tuple[int, ...] | None
    ours: tuple[KfdProcess, ...]
    foreign: tuple[KfdProcess, ...]
    ignored: tuple[KfdProcess, ...]
    utilization: Mapping[int, float]
    busy_unattributed: tuple[int, ...]
    checked_at_utc: str = ""

    @property
    def ok(self) -> bool:
        return not self.foreign and not self.busy_unattributed

    def summary(self) -> str:
        if self.ok:
            return f"no external GPU load on {self._gpus_text()}"
        parts = [
            f"pid {p.pid} ({p.comm}) holds {p.vram_on(self.checked_gpus) / GB:.1f} GB"
            + (" (VRAM unreadable)" if p.vram_unknown else "")
            for p in self.foreign
        ]
        parts += [
            f"GPU {g} is {self.utilization.get(g, 0.0):.0f}% busy with none of our processes"
            for g in self.busy_unattributed
        ]
        return f"external GPU load on {self._gpus_text()}: " + "; ".join(parts)

    def _gpus_text(self) -> str:
        return "all GPUs" if self.checked_gpus is None else "GPUs " + ",".join(str(g) for g in self.checked_gpus)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked_at_utc": self.checked_at_utc,
            "checked_gpus": None if self.checked_gpus is None else list(self.checked_gpus),
            "ours": [p.to_dict() for p in self.ours],
            "foreign": [p.to_dict() for p in self.foreign],
            "ignored": [p.to_dict() for p in self.ignored],
            "utilization": {str(k): v for k, v in sorted(self.utilization.items())},
            "busy_unattributed": list(self.busy_unattributed),
            "summary": self.summary(),
        }


class ExternalGpuLoadError(RuntimeError):
    """Foreign processes (or unexplained utilisation) occupy GPUs this run needs."""

    def __init__(self, report: GpuLoadReport) -> None:
        self.report = report
        super().__init__(
            f"{report.summary()}. Not starting/measuring: wait for the GPUs to be free (nothing was killed)."
        )


def classify_gpu_load(
    processes: Sequence[KfdProcess],
    our_pids: set[int],
    utilization: Mapping[int, float],
    *,
    gpus: Sequence[int] | None = None,
    util_threshold: float = DEFAULT_UTIL_THRESHOLD,
    checked_at_utc: str = "",
) -> GpuLoadReport:
    """Split KFD processes into ours/foreign/ignored and flag unexplained busy GPUs.

    A foreign process holds VRAM (or unreadable VRAM) on a checked GPU; zero-VRAM ones are only recorded."""
    checked = None if gpus is None else tuple(sorted({int(g) for g in gpus}))
    ours, foreign, ignored = [], [], []
    for proc in processes:
        if proc.pid in our_pids:
            ours.append(proc)
        elif proc.vram_unknown or proc.vram_on(checked) > 0:
            foreign.append(proc)
        else:
            ignored.append(proc)
    our_gpus = {g for p in ours for g, v in p.vram.items() if v > 0}
    busy = tuple(
        sorted(
            g
            for g, pct in utilization.items()
            if pct > util_threshold and g not in our_gpus and (checked is None or g in checked)
        )
    )
    return GpuLoadReport(
        checked_gpus=checked,
        ours=tuple(ours),
        foreign=tuple(foreign),
        ignored=tuple(ignored),
        utilization=dict(utilization),
        busy_unattributed=busy,
        checked_at_utc=checked_at_utc,
    )


def check_external_gpu_load(
    identity: RunIdentity,
    *,
    gpus: Sequence[int] | None = None,
    runner: CommandRunner = run_command,
    kfd_root: Path = KFD_ROOT,
    proc_root: Path = PROC_ROOT,
    drm_root: Path = DRM_ROOT,
    util_threshold: float = DEFAULT_UTIL_THRESHOLD,
) -> GpuLoadReport:
    """Inspect KFD processes and GPU utilisation against this run's containers."""
    nodes = read_kfd_topology(kfd_root)
    processes = read_kfd_processes(nodes, kfd_root=kfd_root, proc_root=proc_root)
    utilization = read_gpu_busy(nodes, drm_root=drm_root)
    if len(utilization) < len(nodes):
        smi = runner(["rocm-smi", "--showuse", "--json"], timeout=60)
        if smi.ok:
            for index, pct in parse_rocm_smi_use(smi.stdout).items():
                utilization.setdefault(index, pct)
    our_pids = run_container_pids(identity, runner=runner)
    return classify_gpu_load(
        processes,
        our_pids,
        utilization,
        gpus=gpus,
        util_threshold=util_threshold,
        checked_at_utc=utc_timestamp(),
    )


def require_no_external_gpu_load(
    identity: RunIdentity,
    *,
    gpus: Sequence[int] | None = None,
    runner: CommandRunner = run_command,
    **kwargs: Any,
) -> GpuLoadReport:
    """:func:`check_external_gpu_load`, raising :class:`ExternalGpuLoadError` on foreign load."""
    report = check_external_gpu_load(identity, gpus=gpus, runner=runner, **kwargs)
    if not report.ok:
        raise ExternalGpuLoadError(report)
    return report


# --------------------------------------------------------------------------- disk gate


@dataclass(frozen=True)
class DiskGateResult:
    """``available - predicted_peak`` against the reserve, for one phase."""

    path: str
    phase: str
    available_bytes: int
    predicted_peak_bytes: int
    reserve_bytes: int = DISK_RESERVE_BYTES

    @property
    def margin_bytes(self) -> int:
        return self.available_bytes - self.predicted_peak_bytes

    @property
    def ok(self) -> bool:
        return self.margin_bytes >= self.reserve_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "path": self.path,
            "available_bytes": self.available_bytes,
            "predicted_peak_bytes": self.predicted_peak_bytes,
            "reserve_bytes": self.reserve_bytes,
            "margin_bytes": self.margin_bytes,
            "ok": self.ok,
        }


class DiskGateError(RuntimeError):
    """Not enough free space to run a phase and keep the 200 GB reserve."""

    def __init__(self, result: DiskGateResult) -> None:
        self.result = result
        super().__init__(
            f"disk gate failed before phase {result.phase!r} on {result.path}: {result.available_bytes / GB:.1f} GB "
            f"available - {result.predicted_peak_bytes / GB:.1f} GB predicted peak = {result.margin_bytes / GB:.1f} GB, "
            f"below the {result.reserve_bytes / GB:.0f} GB reserve. Free space (only your own, re-creatable run "
            "artifacts) or move training.output_dir to a filesystem with room; nothing was deleted automatically."
        )


def _existing_ancestor(path: Path) -> Path:
    candidate = path.expanduser().absolute()
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def disk_gate(
    path: str | os.PathLike[str],
    predicted_peak_bytes: int,
    *,
    phase: str = "",
    reserve_bytes: int = DISK_RESERVE_BYTES,
    usage: Callable[[str], Any] = shutil.disk_usage,
    report_path: str | os.PathLike[str] | None = None,
) -> DiskGateResult:
    """Fail closed when ``available - predicted_peak < reserve`` on ``path``'s filesystem.

    Writes the result to ``report_path`` as JSON when given."""
    if predicted_peak_bytes < 0:
        raise ValueError(f"predicted_peak_bytes must be >= 0, got {predicted_peak_bytes}")
    target = _existing_ancestor(Path(path))
    available = int(usage(str(target)).free)
    result = DiskGateResult(
        path=str(target),
        phase=phase,
        available_bytes=available,
        predicted_peak_bytes=int(predicted_peak_bytes),
        reserve_bytes=int(reserve_bytes),
    )
    if report_path is not None:
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    if not result.ok:
        raise DiskGateError(result)
    logger.info(
        "disk gate ok before %s: %.1f GB available, %.1f GB predicted peak, %.1f GB margin",
        phase or "phase",
        available / GB,
        predicted_peak_bytes / GB,
        result.margin_bytes / GB,
    )
    return result


# --------------------------------------------------------------------------- host facts


def host_render_gid(
    *,
    group_lookup: Callable[[str], Any] = grp.getgrnam,
    dri_root: Path = Path("/dev/dri"),
) -> int:
    """Numeric GID of the host ``render`` group (owner group of ``/dev/dri/renderD*``)."""
    try:
        return int(group_lookup("render").gr_gid)
    except KeyError:
        pass
    for node in sorted(dri_root.glob("renderD*")):
        try:
            return int(node.stat().st_gid)
        except OSError:
            continue
    raise RuntimeError(
        "cannot determine the host render GID: no 'render' group and no /dev/dri/renderD* nodes. "
        "Check the ROCm driver installation (amdgpu) on this host."
    )
