# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``runtime.kind: docker``: a model server in a container of an image the user names.

The image brings the engine and its accelerator stack; quark-eval builds no virtualenv for it.
quark-eval stays on the host and reaches the server on a port the container publishes on the
execution's address. See :py:class:`DockerRuntime` for the command it runs.
"""

from __future__ import annotations

import logging
import os
import re
import secrets
import shutil
import socket
import subprocess
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import DockerRuntimeSpec
from .envs import Accelerator, backend_environ
from .errors import ServerWarning
from .orphans import Orphan, Reclaim
from .pins import Pin
from .process_owner import ProcessOwner
from .runtime import ServiceRuntime
from .servers import ServerRuntime

if TYPE_CHECKING:
    from .config import ServiceConfig
    from .endpoint import ServedEndpoint

log = logging.getLogger("quark_eval")  # the logger the CLI console shows, whatever the package is mounted as

# The host settings a container gets: Hugging Face's (token, offline mode, endpoint, cache).
_HF_PREFIXES = ("HF_", "HUGGING_FACE_")


def daemon_is_local() -> bool:
    """False when ``DOCKER_HOST`` points the docker CLI at a daemon on another machine (``tcp://``
    or ``ssh://`` to a host that is not this one), whose containers do not run here. A daemon
    reached through a docker context rather than ``DOCKER_HOST`` is taken for local."""
    host = os.environ.get("DOCKER_HOST", "")
    if "://" not in host or host.startswith(("unix://", "npipe://", "fd://")):
        return True
    name = host.split("://", 1)[1].rpartition("@")[2].rsplit(":", 1)[0].strip("[]/")
    return name in ("localhost", "127.0.0.1", "::1", socket.gethostname())


OWNER_LABEL = "quark-eval.owner"
"""The label a container carries naming the quark-eval process that started it (``ProcessOwner``)."""


class _Container(Orphan):
    """A container that carries the label of the quark-eval process that started it."""

    def __init__(self, name: str, owner: ProcessOwner) -> None:
        super().__init__(owner)
        self.name = name

    def describe(self) -> str:
        return f"container {self.name}"

    def reclaim(self) -> Reclaim:
        error = DockerRuntime._remove_error(self.name)
        if error:
            return Reclaim(
                f"removing container {self.name} failed: {error}; remove it with `docker rm -f {self.name}`."
            )
        assert self.owner is not None
        return Reclaim(
            f"removed container {self.name}: quark-eval process {self.owner.pid}, which started it, is gone "
            "(killed or crashed before it could stop its server).",
            forget=True,
        )


@ServiceRuntime.register
class DockerRuntime(ServerRuntime):
    """A server run in a container of ``runtime.image``, with the image's own engine.

    The docker CLI runs in the foreground as the launched process, so its output is the server
    log and its exit is the server's. The command, for vLLM on a ROCm machine:

    .. code-block:: text

        docker run --rm --name quark-eval-<service>-<random> --label quark-eval.service=<service>
          --publish 127.0.0.1:<port>:<port> --ipc host
          --device /dev/kfd --device /dev/dri --group-add <gid>… --security-opt seccomp=unconfined
          --env-file /dev/stdin                            # HF_HOME, the engine's key, runtime.env
          --volume <HF_HOME>:<HF_HOME>:rw --volume <model>:<model>:ro
          <runtime.args…> --entrypoint vllm <runtime.image>
          serve <model> --host 0.0.0.0 --port <port> <engine.args…>

    - **Network**: the server listens on every interface of the container, and the container
      publishes its port on the execution's address (loopback), so nothing outside this machine
      reaches it. When a client of the server runs in a container of its own
      (``ClientNetwork``), the port is published on every interface (``0.0.0.0``) instead, which
      the server's warning says. The port is the same inside and out.
    - **GPUs**: every GPU of the machine (ROCm's device nodes, or ``--gpus all`` on NVIDIA); pin
      devices with ``runtime.env``. On ROCm the groups that own the device nodes are read inside
      the image first, since rootless Docker renumbers them.
    - **Environment**: the host's Hugging Face settings (``HF_*``), the engine's key and
      ``runtime.env``, written to the CLI's stdin as its ``--env-file``, so no value appears on
      the command line, in a log, in a dry run or in the run's snapshot. The daemon does keep the
      container's environment in its configuration while the container exists: ``docker
      inspect`` shows it to anyone who may use that daemon. The docker CLI itself runs in the host's
      environment: a ``PATH`` or ``DOCKER_HOST`` in ``runtime.env`` is the container's, not the
      CLI's.
    - **Files**: the Hugging Face cache (``HF_HOME`` and ``HF_HUB_CACHE`` as the container sees
      them, ``runtime.env`` included) and a local model directory are mounted at the same path,
      so every path in the config means the same thing inside.
    - **Teardown**: ``stop`` sends SIGTERM to the CLI, which forwards it to the server; then
      SIGKILL; then ``docker rm --force`` the container, which a killed CLI leaves running.
    - **Provenance**: :py:meth:`versions` names the image and the digest the container ran.
    """

    spec_type = DockerRuntimeSpec
    unsupported_hosts = {
        "Windows": "the docker runtime is POSIX-only for now: it mounts host paths into the container "
        "at the same path, which a Windows path is not inside a Linux container, finds the containers "
        "a killed quark-eval left by POSIX process ids, and is not tested with Docker Desktop."
    }
    spec: DockerRuntimeSpec
    container: str
    """The container's name: ``quark-eval-<service>-<random>``, unique per runtime."""
    image_digest: str | None
    """The image the container ran, pinned as ``repo@sha256:…`` by the repository it names;
    None until :py:meth:`start` returns, and for an image no registry has (built locally)."""
    image_id: str | None
    """The id (``sha256:…``) of the image the container ran, whatever its origin; None until
    :py:meth:`start` returns."""

    def __init__(self, name: str, svc: ServiceConfig, log_dir: Path, **kwargs: Any) -> None:
        super().__init__(name, svc, log_dir, **kwargs)
        assert isinstance(svc.runtime, DockerRuntimeSpec)  # ServiceRuntime checked spec_type
        self.spec = svc.runtime
        self.container = f"quark-eval-{re.sub(r'[^a-zA-Z0-9_.-]', '-', name)}-{secrets.token_hex(4)}"
        self.image_digest = None
        self.image_id = None
        self._device_groups: list[int] | None = None  # read by start(); a dry run shows the host's

    @property
    def container_env(self) -> dict[str, str]:
        """The container's environment: the host's Hugging Face settings, with ``HF_HOME`` at the
        cache it shares with the host, the engine's own (its key), then ``runtime.env``."""
        env = {key: value for key, value in os.environ.items() if key.startswith(_HF_PREFIXES)}
        if os.path.isdir(self.hf_home()):
            env["HF_HOME"] = str(self.hf_home())
        return self.layered_env(env)

    @property
    def env(self) -> dict[str, str]:
        """The docker CLI's environment: the host's. The container's values reach it on its
        stdin, so ``runtime.env`` cannot change where the CLI finds its daemon or its own
        executables."""
        return backend_environ()

    @staticmethod
    def hf_home() -> Path:
        """The host's Hugging Face home, as huggingface_hub resolves it."""
        home = os.environ.get("HF_HOME")
        if not home:
            home = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "huggingface")
        return Path(os.path.abspath(os.path.expanduser(home)))

    def volumes(self) -> list[str]:
        """``--volume`` specs, each at the same path inside the container, so every path in the
        config and the environment holds there too: the Hugging Face cache, shared so a model is
        downloaded once, and a local model directory, read-only. The caches are the ones the
        container uses (``HF_HOME`` and ``HF_HUB_CACHE`` in :py:attr:`container_env`, so as
        ``runtime.env`` sets them), when they are absolute paths to directories on this machine."""
        env = self.container_env
        mounted: list[tuple[Path, str]] = []
        for cache in (env.get("HF_HOME"), env.get("HF_HUB_CACHE")):
            path = Path(os.path.normpath(cache)) if cache and os.path.isabs(cache) else None
            # os.path.isdir: a path this user cannot read (an image's /root/...) is not one to mount.
            if path and os.path.isdir(path) and not any(path.is_relative_to(m) for m, _ in mounted):
                mounted.append((path, "rw"))
        model = Path(os.path.abspath(self.engine.model))
        if os.path.exists(model):
            mounted.append((model, "ro"))
        return [f"{path}:{path}:{mode}" for path, mode in mounted]

    def command(self, port: int | str) -> list[str]:
        argv = [
            "docker", "run", "--rm", "--name", self.container, "--label", f"quark-eval.service={self.name}",
            # Who started it, so a later run can tell a container this process left behind.
            "--label", f"{OWNER_LABEL}={ProcessOwner.current()}",
            # The server listens on every interface of the container, which only the
            # execution's address (loopback) publishes.
            "--publish", f"{self.address.bind_host}:{port}:{port}",
            "--ipc", "host",  # shared memory for tensor-parallel workers, as vLLM's docs run it
            *self._gpu_args(),
        ]  # fmt: skip
        if self.container_env:  # the values come on the CLI's stdin, never in argv
            argv += ["--env-file", "/dev/stdin"]
        for volume in self.volumes():
            argv += ["--volume", volume]
        if not os.path.isabs(self.engine.model) and os.path.exists(self.engine.model):
            argv += ["--workdir", os.getcwd()]  # a relative model path resolves as on the host
        return [
            *argv,
            *self.spec.args,
            "--entrypoint", self.server.command_name,
            self.spec.image,
            *self.server.server_args(self.engine, "0.0.0.0", port),
        ]  # fmt: skip

    def _gpu_args(self) -> list[str]:
        """Every GPU of the machine, the way its vendor's containers take them. Pin devices in
        ``runtime.env``, or on NVIDIA with ``--gpus`` in ``runtime.args``, which then replaces
        ``--gpus all`` (the docker CLI adds repeated ``--gpus`` up instead of replacing them)."""
        accelerator = Accelerator.detect()
        if accelerator.nvidia:  # cuda and cuda12
            # An option of its own: `--label --gpus` has --gpus as the label's value.
            return [] if "--gpus" in self.spec.options else ["--gpus", "all"]
        if accelerator is not Accelerator.ROCM:
            return []
        # ROCm's documented container setup: the compute (kfd) and render (dri) nodes, the
        # groups that own them (by id: an image need not have a group of that name), and no
        # seccomp profile.
        groups = self._device_groups if self._device_groups is not None else self._host_device_groups()
        return [
            "--device", "/dev/kfd", "--device", "/dev/dri",
            *(arg for gid in groups for arg in ("--group-add", str(gid))),
            "--security-opt", "seccomp=unconfined",
        ]  # fmt: skip

    @staticmethod
    def rocm_device_nodes() -> list[Path]:
        """The ROCm device nodes a process opens: the compute node and every render node."""
        return [node for node in (Path("/dev/kfd"), *sorted(Path("/dev/dri").glob("renderD*"))) if node.exists()]

    @classmethod
    def _host_device_groups(cls) -> list[int]:
        """The groups that own the ROCm device nodes, as this machine numbers them."""
        return sorted({node.stat().st_gid for node in cls.rocm_device_nodes()})

    def _container_device_groups(self) -> list[int]:
        """The groups that own the ROCm device nodes as a container of the image sees them, read
        with ``stat`` in a throwaway container. Rootless Docker maps the host's groups to other
        ids inside its user namespace (the host's ``video`` may be ``2`` there), so the host's ids
        would give the server no access; a rootful daemon shows the host's ids. Falls back to the
        host's ids, with a warning, when the image cannot say. It pulls a missing image, so the
        server's own start does not wait for the pull."""
        nodes = [str(node) for node in self.rocm_device_nodes()]
        if not nodes:
            return []
        # Named and labelled as the server's container is, so a probe a killed quark-eval left
        # (one pulling the image, say) is found and removed like one.
        argv = ["docker", "run", "--rm", "--name", f"{self.container}-probe"]
        argv += [
            "--label",
            f"quark-eval.service={self.name}",
            "--label",
            f"{OWNER_LABEL}={ProcessOwner.current()}",
        ]
        argv += [
            "--device",
            "/dev/kfd",
            "--device",
            "/dev/dri",
            "--entrypoint",
            "stat",
            self.spec.image,
            "-c",
            "%g",
            *nodes,
        ]
        try:  # bounded by startup_timeout (all of it: the launch's own budget starts after this)
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=max(self.remaining(), 1.0))
            groups = sorted({int(gid) for gid in proc.stdout.split()}) if proc.returncode == 0 else None
            error = proc.stderr.strip().splitlines()[-1:] if groups is None else []
        except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
            groups, error = None, [str(exc)]
        finally:
            # A probe that timed out or was interrupted after its container was created leaves
            # the container behind (killing the CLI does not stop it); gone already is fine.
            self._remove(f"{self.container}-probe")
        if groups is None:
            message = (
                f"server '{self.name}': could not read the GPU device groups in {self.spec.image} "
                f"({' '.join(error) or 'no output'}); using the host's, which rootless Docker may not map."
            )
            warnings.warn(ServerWarning(message), stacklevel=2)
            return self._host_device_groups()
        return groups

    def describe(self) -> dict[str, str]:
        described = {"image": self.spec.image, "container": self.container}
        if self.container_env:
            described["container env"] = f"{' '.join(self.container_env)} (on the CLI's stdin)"
        return described

    def _prepare(self) -> None:
        """The docker CLI must be on PATH; pull the image if it is missing; on ROCm, read the
        device groups the container sees. All before the launch, so none of it counts against
        ``startup_timeout``."""
        if shutil.which("docker") is None:
            raise RuntimeError(
                f"server '{self.name}': runtime.kind 'docker' needs the docker CLI on PATH; install Docker."
            )
        self._pull()
        if Accelerator.detect() is Accelerator.ROCM:
            self._device_groups = self._container_device_groups()

    def _pull(self) -> None:
        """Pull ``runtime.image`` if this daemon does not have it, its progress in the server log.
        No time limit: a large image on a slow link can take longer than any ``startup_timeout``,
        which is for loading the model; a Ctrl-C stops the pull like the rest of the start.

        Raises:
            RuntimeError: when the pull fails.
        """
        if self._docker("image", "inspect", "--format", "{{.Id}}", self.spec.image):
            return
        log.info("server '%s': pulling %s (progress in %s)", self.name, self.spec.image, self.log_path)
        with self._open_log() as out:
            proc = subprocess.run(["docker", "pull", self.spec.image], stdout=out, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"server '{self.name}': pulling {self.spec.image} failed; see {self.log_path}")

    def _stdin(self) -> bytes:
        """The container's environment, as the ``--env-file`` the CLI reads from its stdin.

        Raises:
            RuntimeError: when a value has a line break, which an env file cannot hold.
        """
        lines = []
        for key, value in self.container_env.items():
            if "\n" in value or "\r" in value:
                raise RuntimeError(f"server '{self.name}': {key} has a line break, which --env-file cannot pass.")
            lines.append(f"{key}={value}\n")
        return "".join(lines).encode()

    def start(self) -> ServedEndpoint:
        """``ServerRuntime.start``, then the digest of the image the container runs. A
        failure, or a Ctrl-C, while reading it stops the server too."""
        endpoint = super().start()
        try:
            self._resolve_image()
        except BaseException:
            self.stop()
            raise
        return endpoint

    def _serving(self) -> bool:
        """Also the container runs: the daemon starts it only once it has published the port, so
        a server that answered while it does not is another one, holding the port."""
        running = self._docker(
            "container", "inspect", "--format", "{{.State.Running}}", self.container, timeout=self._inspect_timeout()
        )
        return super()._serving() and running == ["true"]

    def versions(self) -> dict[str, str]:
        """The image the run named and, once the server started, the image it ran: its id, and
        its registry digest when it has one for the repository the run named."""
        versions = {"image": self.spec.image}
        if self.image_id:
            versions["image_id"] = self.image_id
        if self.image_digest:
            versions["image_digest"] = self.image_digest
        return versions

    def pin(self) -> Pin:
        """The image by its registry digest. Before the container started the digest is not known:
        the pin is declared without a value. An image with no digest for the repository the run
        named (a local build) is ``recorded``: its id pins it on this daemon only."""
        if self.image_digest:
            return Pin.digest(self.image_digest, image=self.spec.image)
        if self.image_id:
            return Pin.recorded(
                "the image has no registry digest for the repository it names; its id pins it on this daemon only",
                image=self.spec.image,
                image_id=self.image_id,
            )
        return Pin.digest()

    def provenance(self) -> dict[str, Any]:
        """Also the container's name, which its log and ``docker`` commands use."""
        return {**super().provenance(), "container": self.container}

    def _resolve_image(self) -> None:
        """Ask the daemon which image the container runs: its id, and its ``RepoDigests`` entry
        for the repository ``runtime.image`` names, compared in Docker's canonical form, so
        ``rocm/vllm``, ``docker.io/rocm/vllm`` and ``docker.io/library/python`` / ``python`` each
        match. An image only another repository has a digest for (a retag), or none at all (a
        local build), gets no digest: the id still pins it on this daemon."""
        timeout = self._inspect_timeout()
        ids = self._docker_strict("container", "inspect", "--format", "{{.Image}}", self.container, timeout=timeout)
        if len(ids) != 1:
            raise RuntimeError(f"`docker container inspect {self.container}` named no single image: {ids}")
        self.image_id = ids[0]
        digests = self._docker_strict(
            "image", "inspect", "--format", '{{join .RepoDigests " "}}', self.image_id, timeout=timeout
        )
        repository = self._canonical(self._repository(self.spec.image))
        self.image_digest = next((d for d in digests if self._canonical(d.split("@", 1)[0]) == repository), None)

    @staticmethod
    def _repository(image: str) -> str:
        """``image`` without its tag or digest, as ``RepoDigests`` names it."""
        name = image.split("@", 1)[0]
        head, slash, last = name.rpartition("/")
        return f"{head}{slash}{last.split(':', 1)[0]}"

    @staticmethod
    def _canonical(repository: str) -> str:
        """A repository in Docker's canonical form: with its registry (``docker.io`` when it names
        none), and Docker Hub's official images under ``library/``."""
        first, slash, rest = repository.partition("/")
        if not slash or not ("." in first or ":" in first or first == "localhost"):
            first, rest = "docker.io", repository
        if first in ("docker.io", "index.docker.io"):
            first = "docker.io"
            if "/" not in rest:
                rest = f"library/{rest}"
        return f"{first}/{rest}"

    def _inspect_timeout(self) -> float:
        """How long an inspection may take during a start: what is left of ``startup_timeout``,
        so a stalled daemon cannot stretch the start, and at least 5 seconds, so one made right at
        the end (the image's provenance, once the server is ready) is not refused out of hand."""
        return max(min(self.remaining(), 60.0), 5.0)

    @staticmethod
    def _docker(*args: str, timeout: float = 60.0) -> list[str]:
        """The words ``docker <args>`` prints, or none when it fails: for checks a failure only
        answers (is the image here, does the container run)."""
        try:
            proc = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
        except (subprocess.TimeoutExpired, OSError):
            return []
        return proc.stdout.split() if proc.returncode == 0 else []

    @staticmethod
    def _docker_strict(*args: str, timeout: float = 60.0) -> list[str]:
        """The words ``docker <args>`` prints, for what the run records (the image's provenance):
        a failure is an error, never taken for an empty answer.

        Raises:
            RuntimeError: when the command fails or does not answer in ``timeout`` seconds.
        """
        try:
            proc = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise RuntimeError(f"`docker {' '.join(args)}` failed: {exc}") from None
        if proc.returncode != 0:
            raise RuntimeError(f"`docker {' '.join(args)}` failed: {proc.stderr.strip() or proc.returncode}")
        return proc.stdout.split()

    def _cleanup(self) -> None:
        """Remove the container: a docker CLI killed by SIGKILL leaves it running, still holding
        the GPUs. Gone already (``--rm``) is fine."""
        self._remove(self.container)

    def orphans(self) -> Iterable[Orphan]:
        """The containers that carry an owner label (:py:data:`OWNER_LABEL`): a quark-eval killed by
        SIGKILL, or one that crashed, never ran its teardown, so its container still runs and still
        holds the GPUs a new server needs. Containers of a quark-eval still running, here or on
        another machine, are left alone (``Orphan.abandoned``). Nothing when Docker cannot list
        them (no CLI, no daemon): the preparation says so."""
        try:
            proc = subprocess.run(
                ["docker", "ps", "--all", "--filter", f"label={OWNER_LABEL}",
                 "--format", f'{{{{.Names}}}}\t{{{{.Label "{OWNER_LABEL}"}}}}'],
                capture_output=True, text=True, timeout=60,
            )  # fmt: skip
        except (subprocess.TimeoutExpired, OSError):
            return
        for line in proc.stdout.splitlines() if proc.returncode == 0 else []:
            name, _, label = line.partition("\t")
            owner = ProcessOwner.parse(label)
            if owner is not None:
                yield _Container(name, owner)

    @staticmethod
    def _remove_error(container: str) -> str:
        """``docker rm --force`` the container; gone already (``--rm``) is fine. The error, or ""
        when it is gone."""
        try:
            proc = subprocess.run(["docker", "rm", "--force", container], capture_output=True, text=True, timeout=60)
            gone = proc.returncode == 0 or any(s in proc.stderr for s in ("No such container", "already in progress"))
            # A CLI that died without a word (SIGKILL) leaves its exit code as the only diagnostic.
            return "" if gone else proc.stderr.strip() or f"docker rm exited with code {proc.returncode}"
        except (subprocess.TimeoutExpired, OSError) as exc:
            return str(exc)

    @classmethod
    def _remove(cls, container: str) -> bool:
        """Remove the container (:py:meth:`_remove_error`); warns, and returns False, when it could not
        be removed."""
        error = cls._remove_error(container)
        if error:
            message = f"removing container {container} failed: {error}; remove it with `docker rm -f {container}`."
            warnings.warn(ServerWarning(message), stacklevel=3)
        return not error
