# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``runtime.kind: docker``: a model server, or a workload's backend, in a container of an image the
user names.

The image brings the engine (or the evaluator) and its accelerator stack; quark-eval builds no
virtualenv for it. quark-eval stays on the host and reaches the server on a port the container
publishes on the execution's address. See :py:class:`DockerRuntime` for the command a server runs,
and :py:class:`DockerPhaseRunner` for a backend's phases (QUARK-1663).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import socket
import subprocess
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, ClassVar

from .backend import Phase
from .config import DockerRuntimeSpec, Mount
from .endpoint import DockerBridgeNetwork
from .envs import InstalledPackages, ProcessEnvironment, backend_environ, override_var
from .errors import OverrideReplacedWarning, QuarkEvalWarning, ServerWarning
from .host import Host, HostSupport
from .orphans import Orphan, Reclaim
from .phase_runner import HostPhaseRunner
from .pins import Pin
from .process_owner import ProcessOwner
from .runtime import ServiceRuntime
from .servers import ServerRuntime

if TYPE_CHECKING:
    from .config import ServiceConfig
    from .endpoint import ServedEndpoint
    from .gpus import GpuSupport

log = logging.getLogger("quark_eval")  # the logger the CLI console shows, whatever the package is mounted as


def daemon_is_local() -> bool:
    """False when the docker CLI talks to a daemon on another machine (``DockerCli.endpoint``:
    ``DOCKER_HOST``, else the selected docker context's), ``tcp://`` or ``ssh://`` to a host that is
    not this one, whose containers do not run here and cannot mount this machine's files."""
    host = DockerCli.endpoint()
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
        error = DockerCli.remove_error(self.name)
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


class DockerCli:
    """The docker command line, as quark-eval asks the daemon for every container it starts, a
    launched server's or a backend phase's: a question a failure only answers (:py:meth:`words`),
    one the run records (:py:meth:`strict`), removing a container, and finding the ones a
    quark-eval process started (:py:meth:`owned_containers`)."""

    @staticmethod
    def endpoint() -> str:
        """The daemon the CLI talks to: ``DOCKER_HOST``, else the endpoint of the context it selects
        (``DOCKER_CONTEXT``, else the ``currentContext`` ``docker context use`` writes to its
        ``config.json``), read from the CLI's own files, as it stores them (``contexts/meta/<sha256 of
        the name>/meta.json``), so planning starts no process. Empty for the ``default`` context or
        one the files do not describe, which :py:func:`daemon_is_local` takes for local."""
        if os.environ.get("DOCKER_HOST"):
            return os.environ["DOCKER_HOST"]
        config = Path(os.environ.get("DOCKER_CONFIG") or Path.home() / ".docker")
        name = os.environ.get("DOCKER_CONTEXT", "")
        try:
            if not name:
                name = str(json.loads((config / "config.json").read_text(encoding="utf-8")).get("currentContext", ""))
            if not name or name == "default":
                return ""
            meta = config / "contexts" / "meta" / hashlib.sha256(name.encode()).hexdigest() / "meta.json"
            return str(json.loads(meta.read_text(encoding="utf-8"))["Endpoints"]["docker"]["Host"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return ""

    @staticmethod
    def words(*args: str, timeout: float = 60.0) -> list[str]:
        """The words ``docker <args>`` prints, or none when it fails: for checks a failure only
        answers (is the image here, does the container run)."""
        try:
            proc = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
        except (subprocess.TimeoutExpired, OSError):
            return []
        return proc.stdout.split() if proc.returncode == 0 else []

    @staticmethod
    def strict(*args: str, timeout: float = 60.0) -> list[str]:
        """The words ``docker <args>`` prints, for what the run records (an image's provenance):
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

    @staticmethod
    def remove_error(container: str) -> str:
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
    def remove(cls, container: str) -> bool:
        """Remove the container (:py:meth:`remove_error`); warns, and returns False, when it could not
        be removed."""
        error = cls.remove_error(container)
        if error:
            message = f"removing container {container} failed: {error}; remove it with `docker rm -f {container}`."
            warnings.warn(ServerWarning(message), stacklevel=3)
        return not error

    @staticmethod
    def owned_containers() -> Iterable[Orphan]:
        """Every container that carries an owner label (:py:data:`OWNER_LABEL`), a server's or a
        backend's. Nothing when Docker cannot list them (no CLI, no daemon): the preparation says so."""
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


class DockerContainer:
    """One container quark-eval starts, a launched server's or a phase of a workload's backend: its
    name, its labels, its GPUs and its shared memory, built into ``docker run`` in one place, and
    its removal. What runs in it, the mounts and whether its environment comes on the CLI's stdin,
    each command says (:py:meth:`run_argv`).

    Args:
        name: The container's name.
        own_labels: quark-eval's own labels, which say what the container is for; the owner label
            (:py:data:`OWNER_LABEL`, who started it) comes after them.
        labels: The config's labels (``containers.labels``, then the component's ``runtime.labels``),
            after quark-eval's own, which the config cannot set.
        gpu_support: How this machine's GPUs reach a container (:py:class:`.GpuSupport`); None for
            a container that gets none.
        gpus: ``runtime.gpus``: the GPUs the container gets, or None for every one the process sees.
        shm_size: ``runtime.shm_size``: a ``/dev/shm`` of the container's own of that size.
        host_ipc: Whether a container with no ``shm_size`` shares the host's IPC namespace
            (``--ipc host``, a server's tensor-parallel workers); else it gets Docker's default.
    """

    def __init__(
        self,
        name: str,
        own_labels: Mapping[str, str],
        labels: Mapping[str, str] | None = None,
        *,
        gpu_support: GpuSupport | None = None,
        gpus: list[int] | None = None,
        shm_size: str | None = None,
        host_ipc: bool = False,
    ) -> None:
        self.name = name
        self.own_labels = dict(own_labels)
        self.labels = dict(labels or {})
        self.gpu_support = gpu_support
        self.gpus = gpus
        self.shm_size = shm_size
        self.host_ipc = host_ipc

    def label_args(self) -> list[str]:
        """``--label`` for each label: quark-eval's own, the owner label (so a later run can tell a
        container this process left behind), then the config's."""
        own = {**self.own_labels, OWNER_LABEL: str(ProcessOwner.current())}
        return [arg for key, value in {**own, **self.labels}.items() for arg in ("--label", f"{key}={value}")]

    def gpu_args(self, groups: list[int]) -> list[str]:
        """The ``docker run`` options that pass ``gpus`` in, the way the machine's vendor takes
        them (``GpuSupport.container_args``), with ``groups`` owning the device nodes as the
        container sees them; none for a container that gets no GPU."""
        if self.gpu_support is None:
            return []
        return self.gpu_support.container_args(self.gpus, groups, os.environ)

    def gpu_env(self, environ: Mapping[str, str]) -> dict[str, str]:
        """What the container's environment needs to see only ``gpus``
        (``GpuSupport.container_env``): the host's variables number the host's GPUs."""
        if self.gpu_support is None:
            return {}
        return self.gpu_support.container_env(self.gpus, environ)

    def device_groups(self, image: str, timeout: float, what: str) -> list[int]:
        """The groups that own the GPU device nodes (``GpuSupport.device_nodes``) as a container of
        ``image`` sees them, read with ``stat`` in a throwaway container (``<name>-probe``, labelled
        as this one). Rootless Docker maps the host's groups to other ids inside its user namespace
        (the host's ``video`` may be ``2`` there), so the host's ids would give no access; a rootful
        daemon shows the host's ids. Falls back to the host's ids, with a warning naming ``what``,
        when the image cannot say; none for a container that gets no device nodes. It pulls a
        missing image."""
        nodes = [str(node) for node in self.gpu_support.device_nodes()] if self.gpu_support is not None else []
        if not nodes:
            return []
        assert self.gpu_support is not None
        probe = f"{self.name}-probe"
        argv = ["docker", "run", "--rm", "--name", probe, *self.label_args()]
        argv += [*(arg for node in nodes for arg in ("--device", node)), "--entrypoint", "stat", image]
        argv += ["-c", "%g", *nodes]
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=max(timeout, 1.0))
            groups = sorted({int(gid) for gid in proc.stdout.split()}) if proc.returncode == 0 else None
            error = proc.stderr.strip().splitlines()[-1:] if groups is None else []
        except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
            groups, error = None, [str(exc)]
        finally:
            # A probe that timed out or was interrupted after its container was created leaves
            # the container behind (killing the CLI does not stop it); gone already is fine.
            DockerCli.remove(probe)
        if groups is None:
            message = (
                f"{what}: could not read the GPU device groups in {image} "
                f"({' '.join(error) or 'no output'}); using the host's, which rootless Docker may not map."
            )
            warnings.warn(ServerWarning(message), stacklevel=3)
            return self.gpu_support.device_groups()
        return groups

    def run_argv(
        self,
        image: str,
        entrypoint: str,
        args: Iterable[str] = (),
        *,
        mounts: Iterable[Mount] = (),
        groups: list[int] | None = None,
        env_file: bool = False,
        publish: str | None = None,
        add_hosts: Iterable[str] = (),
        workdir: str | None = None,
        extra: Iterable[str] = (),
    ) -> list[str]:
        """The ``docker run`` command: ``--rm``, the name and labels, then ``publish``, the shared
        memory, the GPUs (with ``groups``; the host's when None), ``add_hosts``, ``--env-file
        /dev/stdin`` when ``env_file`` (the values come on the CLI's stdin, never in argv), the
        ``mounts``, ``workdir``, ``extra`` options (a server's ``runtime.args``), and
        ``entrypoint`` and its ``args`` in ``image``."""
        argv = ["docker", "run", "--rm", "--name", self.name, *self.label_args()]
        if publish is not None:
            argv += ["--publish", publish]
        # Shared memory: a /dev/shm of shm_size (Docker ignores --shm-size in the host's IPC
        # namespace), or the host's, as vLLM's docs run a server.
        if self.shm_size:
            argv += ["--shm-size", self.shm_size]
        elif self.host_ipc:
            argv += ["--ipc", "host"]
        host_groups = self.gpu_support.device_groups() if self.gpu_support is not None and groups is None else []
        argv += self.gpu_args(host_groups if groups is None else groups)
        for host in add_hosts:
            argv += ["--add-host", host]
        if env_file:
            argv += ["--env-file", "/dev/stdin"]
        for mount in mounts:
            argv += ["--volume", mount.volume]
        if workdir is not None:
            argv += ["--workdir", workdir]
        return [*argv, *extra, "--entrypoint", entrypoint, image, *args]

    @staticmethod
    def env_file(env: Mapping[str, str], what: str) -> bytes:
        """``env`` as the ``--env-file`` the CLI reads from its stdin.

        Raises:
            RuntimeError: naming ``what`` when a value has a line break, which an env file cannot hold.
        """
        lines = []
        for key, value in env.items():
            if "\n" in value or "\r" in value:
                raise RuntimeError(f"{what}: {key} has a line break, which --env-file cannot pass.")
            lines.append(f"{key}={value}\n")
        return "".join(lines).encode()

    def remove(self) -> bool:
        """Remove the container (``DockerCli.remove``): a CLI killed by SIGKILL leaves it running."""
        return DockerCli.remove(self.name)


@ServiceRuntime.register
class DockerRuntime(ServerRuntime):
    """A server run in a container of ``runtime.image``, with the image's own engine.

    The docker CLI runs in the foreground as the launched process, so its output is the server
    log and its exit is the server's. The command, for vLLM on a ROCm machine:

    .. code-block:: text

        docker run --rm --name quark-eval-<service>-<random> --label quark-eval.service=<service>
          --label quark-eval.owner=<host>:<pid>:<start> --label <key>=<value>…  # containers.labels, runtime.labels
          --publish 127.0.0.1:<port>:<port> --ipc host     # or --shm-size <runtime.shm_size>
          --device /dev/kfd --device /dev/dri/card<n>… --device /dev/dri/renderD<n>…
          --group-add <gid>… --security-opt seccomp=unconfined
          --env-file /dev/stdin                            # the GPUs, the engine's key, runtime.env
          --volume <host>:<container>:<ro|rw>…             # runtime.volumes
          <runtime.args…> --entrypoint vllm <runtime.image>
          serve <model> --host 0.0.0.0 --port <port> <engine.args…>

    - **Network**: the server listens on every interface of the container, and the container
      publishes its port on the execution's address (loopback), so nothing outside this machine
      reaches it. When a client of the server runs in a container of its own
      (``ClientNetwork``), the port is published on every interface (``0.0.0.0``) instead, which
      the server's warning says. The port is the same inside and out.
    - **GPUs**: the ones ``runtime.gpus`` selects, or every GPU the quark-eval process sees,
      counted after the ``*_VISIBLE_DEVICES`` it inherits, the way the machine's vendor passes
      them (:py:class:`.GpuSupport`): on ROCm each device node the process can open, one by one,
      never ``/dev/dri`` whole, so a Slurm job's container gets the job's GPUs only, with the
      selection said again in the container's ``HIP_VISIBLE_DEVICES`` and ``CUDA_VISIBLE_DEVICES``
      as positions among those nodes; ``--gpus '"device=…"'`` on NVIDIA. On ROCm the groups that
      own the device nodes are read inside the image first, since rootless Docker renumbers them.
    - **Environment**: the variables that select the GPUs (``HIP_VISIBLE_DEVICES`` and
      ``CUDA_VISIBLE_DEVICES`` on ROCm), the engine's key and ``runtime.env``, and nothing else of
      the host's (a Hugging Face token or cache goes in ``runtime.env``, ``${VAR}`` taking this
      machine's value), written to the CLI's stdin as its ``--env-file``, so no value appears on
      the command line, in a log, in a dry run or in the run's snapshot. The daemon does keep the
      container's environment in its configuration while the container exists: ``docker
      inspect`` shows it to anyone who may use that daemon. The docker CLI itself runs in the host's
      environment: a ``PATH`` or ``DOCKER_HOST`` in ``runtime.env`` is the container's, not the
      CLI's. The host's ``*_VISIBLE_DEVICES`` are not forwarded as they are, since they number the
      host's GPUs (in a Slurm job ``ROCR_VISIBLE_DEVICES`` can name a GPU that does not exist in the
      container): what they select is passed as above.
    - **Files**: each ``runtime.volumes`` entry, where it says; quark-eval mounts nothing of its
      own. The Hugging Face cache the container's environment names (``HF_HOME`` and
      ``HF_HUB_CACHE``, a directory of this machine) and a local model directory must be among
      them at the same path, so every path in the config means the same thing inside; otherwise,
      or for a host path that does not exist, the plan fails naming the entry to add
      (:py:meth:`check_mounts`).
    - **Shared memory**: the host's (``--ipc host``), or with ``runtime.shm_size`` a ``/dev/shm``
      of the container's own of that size (``--shm-size``).
    - **Labels**: quark-eval's own (``quark-eval.service``, ``quark-eval.owner``), then the run's
      ``containers.labels`` and the service's ``runtime.labels``, which wins for a key both set
      (:py:meth:`check_static` warns). The probe container carries the same labels.
    - **Teardown**: ``stop`` sends SIGTERM to the CLI, which forwards it to the server; then
      SIGKILL; then ``docker rm --force`` the container, which a killed CLI leaves running.
    - **Provenance**: :py:meth:`versions` names the image and the digest the container ran.
    """

    spec_type = DockerRuntimeSpec
    creates_containers = True
    honors_container_labels = True
    _process_noun = "container"  # the CLI in the foreground exits with its container's code
    unsupported_hosts = {
        "Windows": "the docker runtime is POSIX-only for now: it mounts host paths into the container "
        "at the same path, which a Windows path is not inside a Linux container, finds the containers "
        "a killed quark-eval left by POSIX process ids, and is not tested with Docker Desktop."
    }
    spec: DockerRuntimeSpec
    container: str
    """The container's name: ``quark-eval-<service>-<random>``, unique per runtime."""
    image: DockerImage
    """``runtime.image``: pulled when missing, then the image the container ran."""

    def __init__(self, name: str, svc: ServiceConfig, log_dir: Path, **kwargs: Any) -> None:
        super().__init__(name, svc, log_dir, **kwargs)
        assert isinstance(svc.runtime, DockerRuntimeSpec)  # ServiceRuntime checked spec_type
        self.spec = svc.runtime
        self.container = f"quark-eval-{re.sub(r'[^a-zA-Z0-9_.-]', '-', name)}-{secrets.token_hex(4)}"
        self.image = DockerImage(self.spec.image)
        self._device_groups: list[int] | None = None  # read by start(); a dry run shows the host's
        self._mounted: list[Mount] = []  # the mounts of the last command(), for provenance()

    def check_host(self, host: Host | None = None) -> None:
        """Also the GPU support (AMD GPUs cannot be passed into a container on every host), the
        ``docker run`` options that pass the GPUs, which fail for a selection they cannot say, and
        the mounts (:py:meth:`check_mounts`)."""
        super().check_host(host)
        self.gpu_support.check_host(host)
        self._gpu_args()
        self.check_mounts()

    def ignored_override(self) -> tuple[str, str] | None:
        """The engine's ``QUARK_EVAL_<ENGINE>_PYTHON`` (``QUARK_EVAL_VLLM_PYTHON``) when it is set:
        it names an interpreter of this machine, which only the subprocess runtime runs a server
        from; in a container the server runs from the image. Empty counts as unset, as there."""
        var = override_var(self.engine.type)
        if not os.environ.get(var):
            return None
        return var, f"the server runs from its image ({self.spec.image}), not from an interpreter of this machine"

    @property
    def labels(self) -> dict[str, str]:
        """The labels the config gives this service's containers: the run's ``containers.labels``,
        then ``runtime.labels``, which wins for a key both set. quark-eval's own come on top
        (``_label_args``); the config cannot set those."""
        return {**self.containers.labels, **self.spec.labels}

    @property
    def replaced_labels(self) -> list[dict[str, str]]:
        """Each label ``runtime.labels`` takes over from ``containers.labels`` with another value:
        its ``key``, the run's value (``containers``) and the one the container got (``runtime``)."""
        run_wide = self.containers.labels
        return [
            {"key": key, "containers": run_wide[key], "runtime": value}
            for key, value in self.spec.labels.items()
            if key in run_wide and run_wide[key] != value
        ]

    @property
    def image_id(self) -> str | None:
        """The id (``sha256:…``) of the image the container ran, whatever its origin; None until
        :py:meth:`start` returns."""
        return self.image.id

    @image_id.setter
    def image_id(self, value: str | None) -> None:
        self.image.id = value

    @property
    def image_digest(self) -> str | None:
        """The image the container ran, pinned as ``repo@sha256:…`` by the repository it names;
        None until :py:meth:`start` returns, and for an image no registry has (built locally)."""
        return self.image.digest

    @image_digest.setter
    def image_digest(self, value: str | None) -> None:
        self.image.digest = value

    @property
    def docker_container(self) -> DockerContainer:
        """The server's container as ``docker run`` builds it (:py:class:`DockerContainer`): its
        labels, quark-eval's own (``quark-eval.service``) then :py:attr:`labels`, ``runtime.gpus``
        and ``runtime.shm_size``, else the host's IPC namespace for tensor-parallel workers."""
        return DockerContainer(
            self.container,
            {"quark-eval.service": self.name},
            self.labels,
            gpu_support=self.gpu_support,
            gpus=self.gpus,
            shm_size=self.spec.shm_size,
            host_ipc=True,
        )

    def _gpu_env(self, environ: Mapping[str, str]) -> dict[str, str]:
        """What the container's environment needs to see only ``runtime.gpus``
        (``DockerContainer.gpu_env``): the host's variables number the host's GPUs."""
        return self.docker_container.gpu_env(environ)

    @property
    def container_env(self) -> dict[str, str]:
        """The container's environment: the GPU selection, the engine's own (its key), then
        ``runtime.env``. Nothing of the host's: a Hugging Face token or cache the engine needs is
        set in ``runtime.env`` (``${VAR}`` takes a value from this machine), and a cache it names
        is mounted with ``runtime.volumes`` (:py:meth:`check_mounts`)."""
        return self.layered_env({})

    @property
    def env(self) -> dict[str, str]:
        """The docker CLI's environment: the host's. The container's values reach it on its
        stdin, so ``runtime.env`` cannot change where the CLI finds its daemon or its own
        executables."""
        return backend_environ()

    def user_mounts(self) -> list[Mount]:
        """The mounts ``runtime.volumes`` asks for."""
        return [Mount.parse(entry) for entry in self.spec.volumes]

    def mounts(self) -> list[Mount]:
        """Every mount of the container: ``runtime.volumes``'s. quark-eval mounts nothing of its own
        into a server's container."""
        return self.user_mounts()

    def volumes(self) -> list[str]:
        """:py:meth:`mounts`, as ``--volume`` takes them."""
        return [mount.volume for mount in self.mounts()]

    def check_mounts(self) -> None:
        """What the container would not see. The host paths of a daemon on another machine
        (``DOCKER_HOST``) are not checked; :py:meth:`check_static` warns instead.

        Raises:
            ValueError: when a ``runtime.volumes`` host path does not exist, which Docker would
                create as an empty directory and mount, or when a path of this machine the server
                reads is not mounted at the same path: the Hugging Face cache its environment names
                (``HF_HOME`` and ``HF_HUB_CACHE``, read-write) and a local ``engine.model``
                (read-only). The error names the ``runtime.volumes`` entry to add
                (``DockerRuntimeSpec.missing_volume``, the rule a backend's container follows too).
        """
        if not daemon_is_local():
            return
        for mount in self.user_mounts():
            if not os.path.exists(mount.host):
                raise ValueError(
                    f"server '{self.name}': runtime.volumes mounts {mount.host} ({mount.volume!r}), which does "
                    "not exist on this machine: Docker would create it as an empty directory and mount that."
                )
        wanted: dict[str, tuple[str, str]] = {}  # path -> (mode, what it is)
        env = self.container_env
        for name in ("HF_HOME", "HF_HUB_CACHE"):
            cache = env.get(name)
            # os.path.isdir: a path that is not on this machine is the image's own.
            if cache and os.path.isabs(cache) and os.path.isdir(cache):
                wanted.setdefault(cache, ("rw", f"the Hugging Face cache {name} names"))
        if os.path.exists(self.engine.model):
            wanted.setdefault(os.path.abspath(self.engine.model), ("ro", "its model, engine.model"))
        for path, (mode, what) in wanted.items():
            if entry := self.spec.missing_volume(path, mode):
                raise ValueError(
                    f"server '{self.name}': {what}, {path}, is not in its container; add {entry!r} to runtime.volumes."
                )

    def command(self, port: int | str) -> list[str]:
        self._mounted = self.mounts()  # for provenance()
        relative_model = not os.path.isabs(self.engine.model) and os.path.exists(self.engine.model)
        return self.docker_container.run_argv(
            self.spec.image,
            self.server.command_name,
            self.server.server_args(self.engine, "0.0.0.0", port),
            mounts=self._mounted,
            groups=self._device_groups,  # the image's once start() read them, the host's before
            env_file=bool(self.container_env),  # the values come on the CLI's stdin, never in argv
            # The server listens on every interface of the container, which only the
            # execution's address (loopback) publishes.
            publish=f"{self.address.bind_host}:{port}:{port}",
            workdir=os.getcwd() if relative_model else None,  # a relative model path resolves as on the host
            extra=self.spec.args,
        )

    def _gpu_args(self) -> list[str]:
        """The ``docker run`` options that pass ``runtime.gpus`` (every GPU the process sees when
        unset) into the container, the way the machine's vendor takes them, with the device
        groups the image sees once :py:meth:`start` read them, the host's before."""
        groups = self._device_groups if self._device_groups is not None else self.gpu_support.device_groups()
        return self.docker_container.gpu_args(groups)

    def _container_device_groups(self) -> list[int]:
        """The groups that own the GPU device nodes as a container of the image sees them
        (``DockerContainer.device_groups``), bounded by ``startup_timeout`` (all of it: the
        launch's own budget starts after this). It pulls a missing image, so the server's own
        start does not wait for the pull. The probe is named and labelled as the server's
        container is, so one a killed quark-eval left is found and removed like one."""
        return self.docker_container.device_groups(self.spec.image, self.remaining(), f"server '{self.name}'")

    def check_static(self) -> list[QuarkEvalWarning]:
        """A label ``runtime.labels`` takes over from ``containers.labels`` is a warning; so are
        ``runtime.volumes`` on another machine's daemon (``DOCKER_HOST``), whose host paths go unchecked."""
        found: list[QuarkEvalWarning] = [
            OverrideReplacedWarning(
                f"server '{self.name}': runtime.labels.{r['key']}={r['runtime']!r} replaces "
                f"containers.labels.{r['key']}={r['containers']!r} on its containers."
            )
            for r in self.replaced_labels
        ]
        if self.spec.volumes and not daemon_is_local():
            selected = "DOCKER_HOST" if os.environ.get("DOCKER_HOST") else "the selected docker context"
            found.append(
                ServerWarning(
                    f"server '{self.name}': the docker daemon runs on another machine ({selected}), so the host "
                    "paths of runtime.volumes are that machine's and were not checked."
                )
            )
        return found

    def describe(self) -> dict[str, str]:
        """Also every mount, by its container path, and the shared memory ``runtime.shm_size`` sets."""
        described = {"image": self.spec.image, "container": self.container}
        if self.container_env:
            described["container env"] = f"{' '.join(self.container_env)} (on the CLI's stdin)"
        for mount in self.mounts():
            described[f"mount {mount.container}"] = f"from {mount.host}, {mount.mode} ({mount.source})"
        if self.spec.shm_size:
            described["shm_size"] = f"{self.spec.shm_size} (its own /dev/shm, in place of --ipc host)"
        return described

    def local_image_id(self) -> str | None:
        """The id of the image ``runtime.image`` names on the daemon, which a start uses as it is
        (it pulls only an image that is missing); None when the daemon has none, or does not answer."""
        return self.image.local_id()

    def _prepare(self) -> None:
        """The docker CLI must be on PATH; pull the image if it is missing; read the groups that
        own the GPU device nodes as the container sees them, where there are nodes to pass (ROCm).
        All before the launch, so none of it counts against
        ``startup_timeout``."""
        if shutil.which("docker") is None:
            raise RuntimeError(
                f"server '{self.name}': runtime.kind 'docker' needs the docker CLI on PATH; install Docker."
            )
        self._pull()
        if self.gpu_support.device_nodes():
            self._device_groups = self._container_device_groups()

    def _pull(self) -> None:
        """Pull ``runtime.image`` if this daemon does not have it, its progress in the server log.
        No time limit: a large image on a slow link can take longer than any ``startup_timeout``,
        which is for loading the model; a Ctrl-C stops the pull like the rest of the start.

        Raises:
            RuntimeError: when the pull fails.
        """
        if self.image.local_id() is not None:
            return
        log.info("server '%s': pulling %s (progress in %s)", self.name, self.spec.image, self.log_path)
        with self._open_log() as out:
            try:
                self.image.pull(out)
            except RuntimeError:
                raise RuntimeError(
                    f"server '{self.name}': pulling {self.spec.image} failed; see {self.log_path}"
                ) from None

    def _stdin(self) -> bytes:
        """The container's environment, as the ``--env-file`` the CLI reads from its stdin.

        Raises:
            RuntimeError: when a value has a line break, which an env file cannot hold.
        """
        return DockerContainer.env_file(self.container_env, f"server '{self.name}'")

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
        running = DockerCli.words(
            "container", "inspect", "--format", "{{.State.Running}}", self.container, timeout=self._inspect_timeout()
        )
        return super()._serving() and running == ["true"]

    def _stopped(self) -> bool:
        """The daemon says the container does not run, or that there is none by its name: the CLI
        in the foreground can outlive it. An inspection that fails any other way, or does not
        answer within :py:attr:`lost_probe_timeout` seconds, says nothing about the container, so
        it does not count against a server that may be healthy."""
        inspect = ["docker", "container", "inspect", "--format", "{{.State.Running}}", self.container]
        try:
            proc = subprocess.run(inspect, capture_output=True, text=True, timeout=self.lost_probe_timeout)
        except (subprocess.TimeoutExpired, OSError):
            return False
        if proc.returncode == 0:
            return proc.stdout.split() == ["false"]
        return "no such container" in proc.stderr.lower()

    def versions(self) -> dict[str, str]:
        """The image the run named and, once the server started, the image it ran: its id, and
        its registry digest when it has one for the repository the run named."""
        return self.image.versions()

    def pin(self) -> Pin:
        """The image by its registry digest. Before the container started the digest is not known:
        the pin is declared without a value. An image with no digest for the repository the run
        named (a local build) is ``recorded``: its id pins it on this daemon only."""
        return self.image.pin() if self.image.id else Pin.digest()

    def provenance(self) -> dict[str, Any]:
        """Also the container's name, which its log and ``docker`` commands use, the labels the
        config gave it (:py:attr:`labels`), the ones ``runtime.labels`` took over from
        ``containers.labels`` (:py:attr:`replaced_labels`), every mount the container was started
        with (both paths, the mode, and who asked for it) and ``runtime.shm_size``."""
        found = {**super().provenance(), "container": self.container}
        if self.labels:
            found["labels"] = self.labels
        if self.replaced_labels:
            found["labels_replaced"] = self.replaced_labels
        if self._mounted:
            found["mounts"] = [mount.record() for mount in self._mounted]
        if self.spec.shm_size is not None:
            found["shm_size"] = self.spec.shm_size
        return found

    def _resolve_image(self) -> None:
        """Ask the daemon which image the container runs: its id, and its ``RepoDigests`` entry
        for the repository ``runtime.image`` names, compared in Docker's canonical form, so
        ``rocm/vllm``, ``docker.io/rocm/vllm`` and ``docker.io/library/python`` / ``python`` each
        match. An image only another repository has a digest for (a retag), or none at all (a
        local build), gets no digest: the id still pins it on this daemon."""
        timeout = self._inspect_timeout()
        ids = DockerCli.strict("container", "inspect", "--format", "{{.Image}}", self.container, timeout=timeout)
        if len(ids) != 1:
            raise RuntimeError(f"`docker container inspect {self.container}` named no single image: {ids}")
        self.image.resolve(ids[0], timeout=timeout)

    @staticmethod
    def _repository(image: str) -> str:
        """``image`` without its tag or digest (``DockerImage.repository``)."""
        return DockerImage.repository(image)

    def _inspect_timeout(self) -> float:
        """How long an inspection may take during a start: what is left of ``startup_timeout``,
        so a stalled daemon cannot stretch the start, and at least 5 seconds, so one made right at
        the end (the image's provenance, once the server is ready) is not refused out of hand."""
        return max(min(self.remaining(), 60.0), 5.0)

    def _cleanup(self) -> None:
        """Remove the container: a docker CLI killed by SIGKILL leaves it running, still holding
        the GPUs. Gone already (``--rm``) is fine."""
        self._remove(self.container)

    def orphans(self) -> Iterable[Orphan]:
        """The containers that carry an owner label (``DockerCli.owned_containers``): a quark-eval
        killed by SIGKILL, or one that crashed, never ran its teardown, so its container still runs
        and still holds the GPUs a new server needs. Containers of a quark-eval still running, here
        or on another machine, are left alone (``Orphan.abandoned``)."""
        return DockerCli.owned_containers()

    @staticmethod
    def _remove(container: str) -> bool:
        """Remove the container (``DockerCli.remove``); warns, and returns False, when it could not
        be removed."""
        return DockerCli.remove(container)


# What a backend's container is asked for its installed distributions: one ``name==version`` line each,
# as ``uv pip freeze`` lists a venv's, with the image's own interpreter (which may have no pip or uv).
_LIST_INSTALLED = (
    "import importlib.metadata as m\n"
    "names = {}\n"
    "for d in m.distributions():\n"
    "    name = d.metadata['Name']\n"
    "    if name: names[name.lower()] = f'{name}=={d.version}'\n"
    "print('\\n'.join(names[k] for k in sorted(names)))\n"
)


class DockerImage:
    """An image a container runs, a launched server's or a workload's backend's: pulled when this
    daemon lacks it, then the image it is here (its id) and its registry digest for the repository
    the config names; for a backend's image also what its ``python`` has installed.

    Args:
        image: The image as the config names it (``repo:tag`` or ``repo@sha256:...``).
        labels: The config's labels, which the throwaway container that lists what the image has
            installed carries, next to quark-eval's owner label.
    """

    def __init__(self, image: str, labels: Mapping[str, str] | None = None) -> None:
        self.image = image
        self.labels = dict(labels or {})
        self.id: str | None = None
        """The image's id (``sha256:...``) once :py:meth:`resolve` read it."""
        self.digest: str | None = None
        """``repo@sha256:...`` for the repository ``image`` names, once :py:meth:`resolve` read
        it; None for an image no registry has (built locally) or that only another repository has."""

    def local_id(self) -> str | None:
        """The id of the image ``image`` names on this daemon, which a container would run
        as it is (only a missing image is pulled); None when the daemon has none, or does not answer."""
        found = DockerCli.words("image", "inspect", "--format", "{{.Id}}", self.image)
        return found[0] if found else None

    def pull(self, out: IO[bytes] | None = None) -> None:
        """``docker pull`` the image, its progress into ``out`` (a server's log) or kept for the error.

        Raises:
            RuntimeError: when the docker CLI is missing or the pull fails, with docker's last lines
                when its output was kept.
        """
        if shutil.which("docker") is None:
            raise RuntimeError(f"image {self.image}: a docker runtime needs the docker CLI on PATH; install Docker.")
        if out is not None:
            code = subprocess.run(["docker", "pull", self.image], stdout=out, stderr=subprocess.STDOUT).returncode
            tail = ""
        else:
            kept = subprocess.run(["docker", "pull", self.image], capture_output=True, text=True)
            code, tail = kept.returncode, " | ".join((kept.stderr.strip() or kept.stdout.strip()).splitlines()[-3:])
        if code != 0:
            raise RuntimeError(f"pulling {self.image} failed: {tail or f'exit {code}'}")

    def ensure(self) -> None:
        """Pull the image if this daemon does not have it, then :py:meth:`resolve` it.

        Raises:
            RuntimeError: when the pull or the inspection fails.
        """
        if self.local_id() is None:
            log.info("pulling %s", self.image)
            self.pull()
        self.resolve()

    def resolve(self, image_id: str | None = None, timeout: float = 60.0) -> None:
        """Read the image's id, ``image_id`` when a container that runs it gave it, else the one this
        daemon names ``image`` by, and its ``RepoDigests`` entry for the repository
        ``image`` names, compared in Docker's canonical form, so ``rocm/vllm``,
        ``docker.io/rocm/vllm`` and ``docker.io/library/python`` / ``python`` each match. An image
        only another repository has a digest for (a retag), or none at all (a local build), gets no
        digest: the id still pins it on this daemon.

        Raises:
            RuntimeError: when an inspection fails or names no single image.
        """
        if image_id is None:
            ids = DockerCli.strict("image", "inspect", "--format", "{{.Id}}", self.image, timeout=timeout)
            if len(ids) != 1:
                raise RuntimeError(f"`docker image inspect {self.image}` named no single image: {ids}")
            image_id = ids[0]
        self.id = image_id
        digests = DockerCli.strict(
            "image", "inspect", "--format", '{{join .RepoDigests " "}}', image_id, timeout=timeout
        )
        repository = self.canonical(self.repository(self.image))
        self.digest = next((d for d in digests if self.canonical(d.split("@", 1)[0]) == repository), None)

    @staticmethod
    def repository(image: str) -> str:
        """``image`` without its tag or digest, as ``RepoDigests`` names it."""
        name = image.split("@", 1)[0]
        head, slash, last = name.rpartition("/")
        return f"{head}{slash}{last.split(':', 1)[0]}"

    @staticmethod
    def canonical(repository: str) -> str:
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

    def pin(self) -> Pin:
        """The image by its registry digest; ``recorded`` with its id for one with no digest for the
        repository it names (a local build: the id pins it on this daemon only); declared without a
        value before :py:meth:`resolve`."""
        if self.digest:
            return Pin.digest(self.digest, image=self.image)
        if self.id:
            return Pin.recorded(
                "the image has no registry digest for the repository it names; its id pins it on this daemon only",
                image=self.image,
                image_id=self.id,
            )
        return Pin.digest(image=self.image)

    def versions(self) -> dict[str, str]:
        """The image the run named and, once resolved, its id and digest."""
        found = {"image": self.image}
        if self.id:
            found["image_id"] = self.id
        if self.digest:
            found["image_digest"] = self.digest
        return found

    def installed(self, labels: Mapping[str, str] | None = None) -> InstalledPackages:
        """What the image's ``python`` has installed, read in a throwaway container of it, by its id
        once resolved: the image the phases ran, even if the tag moved meanwhile. The container
        carries ``labels`` (the workload's containers'), else ``labels``, and is removed
        whatever stops the listing (a Ctrl-C, a stop signal): stopping the CLI does not stop it.

        Raises:
            RuntimeError: when it cannot be read, with docker's reason.
        """
        chosen = self.labels if labels is None else labels
        container = DockerContainer(f"quark-eval-installed-{secrets.token_hex(4)}", {}, chosen)
        argv = container.run_argv(self.id or self.image, "python", ["-c", _LIST_INSTALLED])
        try:
            proc = subprocess.run(argv, capture_output=True, encoding="utf-8", errors="replace", timeout=300)
        except (OSError, subprocess.TimeoutExpired) as exc:
            container.remove()
            raise RuntimeError(f"listing what {self.image} has installed: {exc}") from exc
        except BaseException:
            container.remove()
            raise
        if proc.returncode != 0:
            tail = " | ".join(proc.stderr.strip().splitlines()[-3:]) or f"exit {proc.returncode}"
            raise RuntimeError(f"listing what {self.image} has installed: {tail}")
        return InstalledPackages(proc.stdout)


class DockerPhaseRunner(HostPhaseRunner, HostSupport):
    """Runs each phase of a workload in a container of its image (``workloads[].runtime: {kind:
    docker, environment: image}``), with the image's own ``python`` and packages: one ``docker run
    --rm`` per phase, while quark-eval stays on the host and parses the output there. For a phase
    whose command is ``python -m lm_eval ...``:

    .. code-block:: text

        docker run --rm --name quark-eval-<workload>-<random> --label quark-eval.workload=<id>
          --label quark-eval.owner=<this process> --label <key>=<value>…   # containers.labels
          --add-host host.docker.internal:host-gateway     # the host, for a server on it
          --env-file /dev/stdin                            # the phase's environment
          --volume <path>:<path>:<rw|ro>…  --workdir <cwd>
          --entrypoint python <image> -m lm_eval ...

    - **Environment**: what the backend and the workload set for the phase, the host's Hugging Face
      settings and quark-eval's UTF-8 settings (``ProcessEnvironment.SET``), on the CLI's stdin as its
      ``--env-file``: no value is on the command line, and secrets are not in a file. Not the host's
      own environment: the image's ``PATH`` and ``HOME`` stay the image's.
    - **Files**: ``mounts`` at the same path inside, so every path a backend builds holds there.
    - **GPUs**: the ones ``runtime.gpus`` selects, or every GPU the quark-eval process sees, passed
      as for a launched server (:py:class:`.GpuSupport`): a backend may compute on the GPU itself
      even when its model is served elsewhere.
    - **Teardown**: ``cancel()``, Ctrl-C or a signal stop the docker CLI's group, which forwards
      SIGTERM to the container, then remove the container (``docker rm --force``), which a killed
      CLI leaves running. The owner label lets a later run find one a killed quark-eval left.

    Args:
        workload: The workload's ``id``, which names the containers and labels them.
        image: The image the phases run in.
        mounts: Every mount of its containers (``Mount``): quark-eval's own, then ``runtime.volumes``.
        labels: The labels every container of a phase carries after quark-eval's own: the run's
            ``containers.labels``, then the workload's ``runtime.labels``, which wins for a key both set.
        replaced_labels: Each label ``runtime.labels`` took over from ``containers.labels``, recorded.
        gpu_support: How this machine's GPUs reach a container; None for no GPU.
        gpus: ``runtime.gpus``: the GPUs the containers get, or None for every one the process sees.
        shm_size: ``runtime.shm_size``: a ``/dev/shm`` of each container's own of that size.
        **kwargs: What :py:class:`HostPhaseRunner` takes. Its ``on_started`` gets the docker CLI's
            pid: the container's processes are the daemon's, not this machine's children.
    """

    name: ClassVar[str] = "docker"
    host_support_kind = "runtime"
    unsupported_hosts: ClassVar[dict[str, str]] = {
        "Windows": "not supported for a backend yet: its files are mounted at the same path inside the container, "
        "and a Windows path is not a path in a Linux container."
    }

    def __init__(
        self,
        workload: str,
        image: str,
        mounts: Iterable[Mount] = (),
        labels: Mapping[str, str] | None = None,
        *,
        replaced_labels: Iterable[Mapping[str, str]] = (),
        gpu_support: GpuSupport | None = None,
        gpus: list[int] | None = None,
        shm_size: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.workload = workload
        self.image = image
        self.mounts = list(mounts)
        self.labels = dict(labels or {})
        self.replaced_labels = [dict(r) for r in replaced_labels]
        self.gpu_support = gpu_support
        self.gpus = gpus
        self.shm_size = shm_size
        self._groups: list[int] | None = None  # the GPU device groups as the image sees them, read once
        self._containers: dict[int, DockerContainer] = {}  # by the docker CLI's pid: each phase's container
        self._env_files: dict[int, bytes] = {}  # by the docker CLI's pid: what _started writes to its stdin

    def container(self, name: str) -> DockerContainer:
        """A container of this workload's (``DockerContainer``): its labels, quark-eval's own
        (``quark-eval.workload``) then the config's, and ``runtime.gpus``."""
        return DockerContainer(
            name,
            {"quark-eval.workload": self.workload},
            self.labels,
            gpu_support=self.gpu_support,
            gpus=self.gpus,
            shm_size=self.shm_size,
        )

    def container_environment(self, extra: Mapping[str, str]) -> dict[str, str]:
        """The environment a backend's container gets: quark-eval's UTF-8 settings, the GPU
        selection, then ``extra`` (the backend's and the workload's ``runtime.env``), which wins.
        Nothing of the host's: a Hugging Face token or cache the backend needs is set in
        ``runtime.env`` (``${VAR}`` takes a value from this machine), and a cache it names is
        mounted with ``runtime.volumes``.

        Raises:
            ValueError: when ``runtime.gpus`` asks for a GPU the inherited selection does not leave.
        """
        gpu_env = self.container("").gpu_env(os.environ)
        return {**ProcessEnvironment.SET, **gpu_env, **extra}

    def record(self) -> dict[str, Any]:
        """What the run records of the containers beyond the image (``environment`` in its
        provenance), as a launched server's provenance does: ``runtime.gpus`` and the variables
        that select them inside (``gpu_env``), every mount (both paths, the mode, who asked for it),
        the labels the config gave them and the ones ``runtime.labels`` took over, and
        ``runtime.shm_size``."""
        found: dict[str, Any] = {}
        if self.gpus is not None:
            found["gpus"] = list(self.gpus)
        gpu_env = self.container("").gpu_env(os.environ)
        if gpu_env:
            found["gpu_env"] = gpu_env
        found["mounts"] = [mount.record() for mount in self.mounts]
        if self.labels:
            found["labels"] = dict(self.labels)
        if self.replaced_labels:
            found["labels_replaced"] = list(self.replaced_labels)
        if self.shm_size is not None:
            found["shm_size"] = self.shm_size
        return found

    def describe(self) -> dict[str, str]:
        """What its containers get, as a dry run shows it: every mount by its container path, the
        labels, the GPUs and the shared memory."""
        described = {f"mount {m.container}": f"from {m.host}, {m.mode} ({m.source})" for m in self.mounts}
        if self.labels:
            described["labels"] = " ".join(f"{key}={value}" for key, value in self.labels.items())
        described["gpus"] = "every GPU this process sees" if self.gpus is None else str(self.gpus)
        if self.shm_size:
            described["shm_size"] = f"{self.shm_size} (its own /dev/shm)"
        return described

    def command(self, phase: Phase, cwd: Path, container: DockerContainer) -> list[str]:
        """The ``docker run`` command that runs ``phase`` in ``container``. Docker takes only an
        absolute ``--workdir``; the mounts are absolute too, so it is inside them."""
        return container.run_argv(
            self.image,
            phase.argv[0],
            phase.argv[1:],
            mounts=self.mounts,
            groups=self._groups or [],
            env_file=True,
            # A server on this machine is reached at this name (DockerBridgeNetwork resolves its url).
            add_hosts=[DockerBridgeNetwork.HOSTS_ENTRY],
            workdir=str(Path(cwd).resolve()),
        )

    def _start(self, host: Host, phase: Phase, cwd: Path, env: dict[str, str]) -> subprocess.Popen[bytes]:
        """``docker run`` the phase; its environment goes to the CLI's stdin in :py:meth:`_started`.
        The CLI runs in the host's environment, so a ``PATH`` or ``DOCKER_HOST`` the phase sets is the
        container's.

        Raises:
            RuntimeError: when a value has a line break, which an ``--env-file`` cannot hold.
        """
        payload = DockerContainer.env_file(env, f"workload '{self.workload}'")
        container = self.container(
            f"quark-eval-{re.sub(r'[^a-zA-Z0-9_.-]', '-', self.workload)}-{secrets.token_hex(4)}"
        )
        if self._groups is None:  # once per runner: the probe pulls nothing (the image is here) and takes a second
            self._groups = container.device_groups(self.image, 300.0, f"workload '{self.workload}'")
        proc = host.popen_group(
            self.command(phase, cwd, container),
            cwd=cwd,
            env=backend_environ(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._containers[proc.pid] = container
        self._env_files[proc.pid] = payload
        return proc

    def _started(self, proc: subprocess.Popen[bytes]) -> None:
        """Write the phase's environment to the CLI's stdin, outside the runner's lock: a CLI slow to
        read it does not hold up a cancel, and an interruption here stops the phase and removes its
        container."""
        payload = self._env_files.pop(proc.pid, b"")
        assert proc.stdin is not None
        try:
            proc.stdin.write(payload)
            proc.stdin.close()
        except BrokenPipeError:  # it exited before reading: its exit code and stderr say why
            pass

    @classmethod
    def recover_orphans(cls) -> None:
        """Remove the containers a quark-eval process that is gone left running (a run killed by
        SIGKILL, or one that crashed, never ran its teardown), each said in a ``ServerWarning``:
        what a launched server's runtime does before it starts (``ServerRuntime.recover_orphans``),
        for a run whose workloads run in containers. Nothing when Docker cannot list them."""
        for message in Orphan.recover(DockerCli.owned_containers()):
            warnings.warn(ServerWarning(message), stacklevel=2)

    def _stop(self, proc: subprocess.Popen[bytes]) -> None:
        """Stop the docker CLI's group, then remove the container, which a killed CLI leaves running."""
        self._env_files.pop(proc.pid, None)
        try:
            super()._stop(proc)
        finally:
            container = self._containers.get(proc.pid)
            if container is not None:
                container.remove()
