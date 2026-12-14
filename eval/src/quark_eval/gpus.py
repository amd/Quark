# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How a server quark-eval launches gets its GPUs: one class per vendor.

A launched server takes the GPUs ``runtime.gpus`` selects, or every GPU the quark-eval process
sees when it is not set. How differs by vendor, for a container (the ``docker run`` options that
pass GPUs in) and for a process (the variables that select them); a :py:class:`GpuSupport` subclass
per vendor says it, registered for the accelerators it serves with ``@GpuSupport.register``, and
``GpuSupport.for_accelerator(Accelerator.detect())`` picks the one for this machine. The runtimes
ask it and never branch on the vendor themselves.

A ``runtime.gpus`` index counts among the GPUs the quark-eval process sees, the way a CUDA or HIP
program counts them: after the ``*_VISIBLE_DEVICES`` it inherits (with
``CUDA_VISIBLE_DEVICES=4,5``, ``[0]`` is GPU 4, as ``cuda:0`` is in PyTorch), and in a Slurm job
among the job's own GPUs. The same for the docker and the subprocess runtime; a selection the
inherited variables do not leave is an error, never a GPU quark-eval picks instead.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar, TypeAlias, TypeVar

from .env_compare import DeclaresResultEnv
from .envs import Accelerator
from .host import HostSupport

GpuSupportClass: TypeAlias = "type[GpuSupport]"
_T = TypeVar("_T")


class GpuSupport(HostSupport, DeclaresResultEnv, ABC):
    """How one vendor's GPUs reach a launched server: the ``docker run`` options that pass them
    into a container (:py:meth:`container_args`), the environment that selects some of them in the
    container (:py:meth:`container_env`) or in a process (:py:meth:`process_env`), and the device nodes
    a container needs (:py:meth:`device_nodes`, which the docker runtime reads the groups of).

    A subclass per vendor, registered with ``@GpuSupport.register`` for its :py:attr:`accelerators`.
    Building arguments and environments is pure, so it can be tested on any host; only
    :py:meth:`device_nodes` looks at the machine.
    """

    host_support_kind = "GPU support"
    accelerators: ClassVar[frozenset[Accelerator]]
    """The accelerators (``Accelerator.detect()``) this class serves."""
    selection_variables: ClassVar[tuple[str, ...]] = ()
    """The variables a process selects GPUs with, in the order the vendor's runtime reads them
    (``HIP_VISIBLE_DEVICES`` before ``CUDA_VISIBLE_DEVICES`` on ROCm); a selection sets all of
    them to the same value, and ``runtime.env`` may set none of them when ``runtime.gpus`` is set."""
    dev: ClassVar[Path] = Path("/dev")
    """Where the device nodes are; a test points it at a fake tree."""

    _registry: ClassVar[dict[Accelerator, GpuSupportClass]] = {}

    @staticmethod
    def register(support: GpuSupportClass) -> GpuSupportClass:
        """Class decorator: ``support`` passes the GPUs of each of its ``accelerators``.

        Raises:
            ValueError: when another class already serves one of them.
        """
        for accelerator in support.accelerators:
            registered = GpuSupport._registry.get(accelerator, support)
            if registered is not support:
                raise ValueError(f"{accelerator} GPUs are already passed by {registered.__name__}")
        for accelerator in support.accelerators:
            GpuSupport._registry[accelerator] = support
        return support

    @classmethod
    def registered(cls) -> dict[Accelerator, GpuSupportClass]:
        """Every vendor's class, by the accelerator it serves."""
        return dict(cls._registry)

    @classmethod
    def for_accelerator(cls, accelerator: Accelerator) -> GpuSupport:
        """The GPU support of ``accelerator``.

        Raises:
            NotImplementedError: when no class serves it.
        """
        if accelerator not in cls._registry:
            raise NotImplementedError(f"quark-eval cannot pass {accelerator} GPUs to a server yet.")
        return cls._registry[accelerator]()

    def check_selection(self, gpus: list[int] | None) -> None:
        """Reject a selection this machine cannot make. By default any selection is fine."""

    @abstractmethod
    def container_args(self, gpus: list[int] | None, groups: list[int], environ: Mapping[str, str]) -> list[str]:
        """The ``docker run`` options that pass the GPUs into a container: those of ``gpus``, or
        every one the process sees when None, with ``environ`` the process's environment.
        ``groups`` are the ids of the groups that own :py:meth:`.GpuSupport.device_nodes`, as the container
        sees them."""

    def container_env(self, gpus: list[int] | None, environ: Mapping[str, str]) -> dict[str, str]:
        """What the container's environment needs for ``gpus``; by default what a process needs."""
        return self.process_env(gpus, environ)

    def process_env(self, gpus: list[int] | None, environ: Mapping[str, str]) -> dict[str, str]:
        """What a process's environment needs to see only ``gpus``, given the one it inherits
        (``environ``): each of :py:attr:`selection_variables` set to the GPUs :py:meth:`selected`
        names. Nothing when ``gpus`` is None: the process sees what it inherits.

        Raises:
            ValueError: when ``gpus`` selects a GPU the inherited variables do not leave.
        """
        if gpus is None:
            return {}
        return dict.fromkeys(self.selection_variables, ",".join(self.selected(gpus, environ) or []))

    def inherited(self, environ: Mapping[str, str]) -> tuple[str, list[str]] | None:
        """The selection a process inherits: the first of :py:attr:`selection_variables` set in
        ``environ`` (an empty value is unset), with the GPUs it names (none for ``-1``)."""
        for name in self.selection_variables:
            value = environ.get(name, "").strip()
            if value:
                entries = [entry.strip() for entry in value.split(",") if entry.strip()]
                return name, [] if entries == ["-1"] else entries
        return None

    def selected(self, gpus: list[int] | None, environ: Mapping[str, str]) -> list[str] | None:
        """The GPUs ``gpus`` selects, named the way the process names them: through the inherited
        selection (``CUDA_VISIBLE_DEVICES=4,5`` and ``[1]`` give ``["5"]``), else as written. With
        ``gpus`` None, the inherited selection, or None for every GPU.

        Raises:
            ValueError: when an index is past the GPUs the inherited selection leaves.
        """
        inherited = self.inherited(environ)
        if gpus is None:
            return None if inherited is None else inherited[1]
        if inherited is None:
            return [str(index) for index in gpus]
        name, entries = inherited
        among = f"the {len(entries)} GPU(s) {name}={environ[name].strip()} leaves this process"
        return [self._pick(entries, index, f"runtime.gpus {gpus}", among) for index in gpus]

    @staticmethod
    def _pick(entries: Sequence[_T], index: int, chooser: str, among: str) -> _T:
        """``entries[index]``, or an error saying ``chooser`` asks for a GPU ``among`` does not have."""
        if index >= len(entries):
            raise ValueError(f"{chooser} asks for GPU {index}, past {among}; use an index below {len(entries)}.")
        return entries[index]

    @classmethod
    def device_nodes(cls) -> list[Path]:
        """The device nodes a container needs passed one by one, in order; none by default."""
        return []

    @classmethod
    def device_groups(cls) -> list[int]:
        """The groups that own :py:meth:`device_nodes`, as this machine numbers them."""
        return sorted({node.stat().st_gid for node in cls.device_nodes()})

    @classmethod
    def gpus_passed(cls) -> int | None:
        """How many GPUs a container gets when ``runtime.gpus`` is not set, when this class can
        tell from what it passes; None when it cannot (``--gpus all`` passes every GPU of the
        machine, whatever the process sees)."""
        return None


@GpuSupport.register
class NvidiaGpus(GpuSupport):
    """NVIDIA GPUs, through the NVIDIA Container Toolkit: ``--gpus all``, or ``--gpus
    '"device=4,5"'`` for the GPUs selected (the inner quotes keep Docker's parser from splitting
    the list at its comma), named as ``CUDA_VISIBLE_DEVICES`` names them (an index or a UUID),
    so a container gets the GPUs a process would. The container numbers the GPUs it gets from 0,
    so its environment selects nothing; a process gets ``CUDA_VISIBLE_DEVICES``."""

    accelerators = frozenset({Accelerator.CUDA, Accelerator.CUDA12})
    # The CUDA runtime's and driver's settings (CUDA_LAUNCH_BLOCKING, NVIDIA_TF32_OVERRIDE) and the GPUs a
    # process sees.
    result_env = ("CUDA_*", "NVIDIA_*", "*_VISIBLE_DEVICES")
    selection_variables = ("CUDA_VISIBLE_DEVICES",)

    def container_args(self, gpus: list[int] | None, groups: list[int], environ: Mapping[str, str]) -> list[str]:
        devices = self.selected(gpus, environ)
        if devices is None:
            return ["--gpus", "all"]
        return ["--gpus", f'"device={",".join(devices)}"'] if devices else []

    def container_env(self, gpus: list[int] | None, environ: Mapping[str, str]) -> dict[str, str]:
        return {}


@GpuSupport.register
class RocmGpus(GpuSupport):
    """AMD GPUs, the way ROCm's containers take them: ``/dev/kfd`` and each GPU node the
    quark-eval process sees under ``/dev/dri`` (``card*`` and ``renderD*``), passed one by one,
    never the directory; the groups that own them, by id (an image need not have a group of that
    name); and no seccomp profile. A selection sets ``HIP_VISIBLE_DEVICES`` and
    ``CUDA_VISIBLE_DEVICES`` to the same GPUs (HIP reads the first, and vLLM refuses the two when
    they differ), in a process and in the container alike.

    Passing the nodes one by one confines a container to the GPUs the process sees: on an ordinary
    machine every GPU, in a confined Slurm job its own. ``--device /dev/dri`` would pass every GPU of the
    node, since the Docker daemon runs outside the job's confinement."""

    accelerators = frozenset({Accelerator.ROCM})
    # The ROCm runtime's settings (HSA_OVERRIDE_GFX_VERSION picks the kernels, MIOPEN_FIND_MODE MIOpen's
    # tuning) and the GPUs a process sees.
    result_env = ("ROCM_*", "HIP_*", "ROCR_*", "HSA_*", "MIOPEN_*", "*_VISIBLE_DEVICES")
    selection_variables = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    filter_variable: ClassVar[str] = "ROCR_VISIBLE_DEVICES"
    """The ROCm runtime's own variable: it filters the GPUs before HIP's variables index them."""
    unsupported_hosts = {"Windows": "AMD GPUs cannot be passed into containers there"}

    def container_args(self, gpus: list[int] | None, groups: list[int], environ: Mapping[str, str]) -> list[str]:
        return [
            *(arg for node in self.device_nodes() for arg in ("--device", str(node))),
            *(arg for gid in groups for arg in ("--group-add", str(gid))),
            "--security-opt", "seccomp=unconfined",
        ]  # fmt: skip

    def container_env(self, gpus: list[int] | None, environ: Mapping[str, str]) -> dict[str, str]:
        """The container gets every GPU node the process can open (:py:meth:`device_nodes`), and
        none of the host's variables: they name the host's GPUs. So what the process would see,
        and ``gpus`` among it, is said again as positions among those nodes, in both selection
        variables; nothing when that is every node.

        Raises:
            ValueError: when the host's variables or ``gpus`` name GPUs that cannot be told
                apart among the nodes passed (a UUID, an id past them).
        """
        passed = self.gpus_passed()
        visible = list(range(passed))
        rocr = environ.get(self.filter_variable, "").strip()
        if rocr:
            entries = [entry.strip() for entry in rocr.split(",") if entry.strip()]
            if entries == ["-1"]:
                visible = []
            elif len(entries) != passed:  # as many as the nodes: a Slurm job, already confined to them
                source = f"{self.filter_variable}={rocr}"
                among = f"the {passed} GPU node(s) this process can open"
                visible = [self._pick(visible, self._index(entry, source), source, among) for entry in entries]
        inherited = self.inherited(environ)
        if inherited is not None:
            name, entries = inherited
            source = f"{name}={environ[name].strip()}"
            among = f"the {len(visible)} GPU(s) this process sees before it"
            visible = [self._pick(visible, self._index(entry, source), source, among) for entry in entries]
        if gpus is not None:
            among = f"the {len(visible)} GPU(s) this process sees"
            visible = [self._pick(visible, index, f"runtime.gpus {gpus}", among) for index in gpus]
        positions = [str(position) for position in visible]
        if positions == [str(position) for position in range(passed)]:
            return {}
        return dict.fromkeys(self.selection_variables, ",".join(positions) or "-1")

    @staticmethod
    def _index(entry: str, source: str) -> int:
        if not entry.isdigit():
            raise ValueError(
                f"{source} names a GPU by {entry!r}, which quark-eval cannot match to the GPU nodes it "
                "passes a container; name the GPUs by index, or select them with runtime.gpus."
            )
        return int(entry)

    @classmethod
    def device_nodes(cls) -> list[Path]:
        """``/dev/kfd`` (compute) and each ``card*`` and ``renderD*`` node in ``/dev/dri``, the
        ones that exist, each kind in natural order (``card2`` before ``card10``)."""
        dri = cls.dev / "dri"
        cards, renders = (sorted(dri.glob(pattern), key=cls._number) for pattern in ("card*", "renderD*"))
        return [node for node in (cls.dev / "kfd", *cards, *renders) if node.exists()]

    @classmethod
    def gpus_passed(cls) -> int:
        """One render node per GPU: how many GPUs the nodes passed give the container."""
        return sum(1 for node in cls.device_nodes() if node.name.startswith("renderD"))

    @staticmethod
    def _number(node: Path) -> tuple[int, str]:
        """Natural order: ``card2`` before ``card10``, as the machine numbers them."""
        number = re.search(r"\d+$", node.name)
        return (int(number.group()) if number else -1, node.name)


@GpuSupport.register
class NoGpus(GpuSupport):
    """A machine with no GPU: nothing to pass, and nothing to select."""

    accelerators = frozenset({Accelerator.CPU})
    result_env = ()  # no GPU: nothing selects or tunes one

    def check_selection(self, gpus: list[int] | None) -> None:
        """Any selection is an error: there is no GPU to select.

        Raises:
            ValueError: when ``gpus`` is set.
        """
        if gpus is not None:
            raise ValueError(
                f"runtime.gpus is {gpus}, but this machine is detected as cpu: it has no GPU to select; "
                "remove runtime.gpus (or set QUARK_EVAL_ACCELERATOR if the detection is wrong)."
            )

    def container_args(self, gpus: list[int] | None, groups: list[int], environ: Mapping[str, str]) -> list[str]:
        return []
