# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The machine a run ran on, recorded once per run in the result's ``provenance.machine``
(QUARK-1732).

Two runs of the same config, lock and environment can still differ because they ran on
different GPUs or drivers; the result says which. Each OS has its reader (``Host.machine``):

- the OS (name, version, kernel, glibc on Linux, architecture), the CPU model and its logical
  cores, and the memory;
- each AMD or NVIDIA GPU on the machine (vendor, model, memory, PCI address), whether or not the
  run's processes see it: which ones they see is in their ``environment.txt``
  (``HIP_VISIBLE_DEVICES``, ``CUDA_VISIBLE_DEVICES``);
- the kernel driver's version, and the ROCm or CUDA toolkit installed on the host, if any.

Files come first (sysfs and ``/proc`` on Linux); ``amd-smi`` and ``nvidia-smi`` only fill in what
the files do not say, when they are on ``PATH``. A piece that cannot be read is named in
``unread`` with the reason; reading never fails a run. The host name is not recorded (QUARK-1497
is the redaction design), nor any serial number.

A container a runtime starts on this machine's own Docker daemon shares the host's GPUs and
driver, so this record covers it too. ``logical_cores`` and ``memory_gib`` are the machine's totals,
not the limits of a cgroup, a CPU affinity or a scheduler's allocation.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import shutil
import subprocess
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

log = logging.getLogger("quark_eval")


@dataclass(frozen=True)
class Gpu:
    """One GPU, as the record lists it; what could not be read is None and left out."""

    vendor: str
    """``AMD``, ``NVIDIA``."""
    model: str | None = None
    memory_gib: float | None = None
    pci: str | None = None
    """The PCI address (``0000:05:00.0``), which tells the GPUs of one machine apart."""
    target: str | None = None
    """The AMD GPU architecture (``gfx942``), when known."""
    driver: str | None = None
    """The kernel driver bound to it (``amdgpu``, ``nvidia``); Linux."""
    driver_version: str | None = None
    """Its driver's version; Windows (on Linux, the module's version is in ``drivers``)."""

    def record(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass
class MachineRecord:
    """What a reader found, and what it could not read with why."""

    os: dict[str, Any] = field(default_factory=dict)
    cpu: dict[str, Any] = field(default_factory=dict)
    memory_gib: float | None = None
    gpus: list[Gpu] = field(default_factory=list)
    drivers: dict[str, str] = field(default_factory=dict)
    unread: dict[str, str] = field(default_factory=dict)

    def record(self) -> dict[str, Any]:
        found: dict[str, Any] = {"os": self.os, "cpu": self.cpu}
        if self.memory_gib is not None:
            found["memory_gib"] = self.memory_gib
        found["gpus"] = [gpu.record() for gpu in self.gpus]
        found["drivers"] = self.drivers
        if self.unread:
            found["unread"] = self.unread
        return found


class MachineReader(ABC):
    """Reads the machine for :py:class:`MachineRecord`; one subclass per OS, which ``Host`` names.

    Args:
        root: Where the OS's files are read from: ``/`` on the machine itself, a fake tree in tests.
    """

    VENDORS: ClassVar[dict[str, str]] = {"0x1002": "AMD", "0x10de": "NVIDIA"}
    """The GPU vendors recorded, by PCI vendor id."""
    TOOL_TIMEOUT: ClassVar[float] = 10.0

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or Path(os.sep)

    def read(self) -> dict[str, Any]:
        """The record; never raises."""
        found = MachineRecord()
        for name, part in (("os", self._os), ("cpu", self._cpu), ("gpus", self._gpus)):
            try:
                part(found)
            except Exception as exc:  # noqa: BLE001 - a part not read is said, never fails the run
                log.debug("could not read the machine's %s", name, exc_info=True)
                found.unread[name] = f"{type(exc).__name__}: {exc}"
        return found.record()

    @abstractmethod
    def _os(self, found: MachineRecord) -> None: ...

    @abstractmethod
    def _cpu(self, found: MachineRecord) -> None: ...

    @abstractmethod
    def _gpus(self, found: MachineRecord) -> None:
        """The GPUs and the drivers."""

    def _tool(self, *argv: str) -> str | None:
        """What the tool ``argv[0]`` prints, or None when it is not on ``PATH`` or fails."""
        path = self._executable(argv[0])
        if path is None:
            return None
        try:
            done = subprocess.run(
                [path, *argv[1:]],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.TOOL_TIMEOUT,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            log.debug("%s failed: %s", argv[0], exc)
            return None
        if done.returncode != 0:
            log.debug("%s exited with %d: %s", argv[0], done.returncode, done.stderr.strip()[-500:])
            return None
        return done.stdout

    def _executable(self, name: str) -> str | None:
        """Where the tool ``name`` is, or None when it is not on ``PATH``."""
        return shutil.which(name)

    def _text(self, *parts: str) -> str | None:
        """The stripped text of the file at ``root/parts``, or None when it cannot be read."""
        try:
            return self.root.joinpath(*parts).read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return None

    @staticmethod
    def _gib(size: float, unit: float) -> float:
        return round(size * unit / 2**30, 1)


class LinuxMachine(MachineReader):
    """Linux: sysfs and ``/proc``, then ``amd-smi`` or ``nvidia-smi`` for what they leave out."""

    GPU_CLASSES: ClassVar[tuple[str, ...]] = ("0x03", "0x12")
    """PCI classes a GPU is under: display controllers (Radeon, MI210, H100) and processing
    accelerators (MI300X)."""
    NVIDIA_VERSION: ClassVar[re.Pattern[str]] = re.compile(r"Kernel Module\b.*?\s(\d+\.\d+(?:\.\d+)*)\s")

    def _os(self, found: MachineRecord) -> None:
        release = dict(
            line.split("=", 1) for line in (self._text("etc", "os-release") or "").splitlines() if "=" in line
        )
        found.os["name"] = release.get("PRETTY_NAME", "").strip('"') or platform.system()
        found.os["kernel"] = self._text("proc", "sys", "kernel", "osrelease") or platform.release()
        found.os["arch"] = platform.machine()
        confstr = getattr(os, "confstr", None)
        libc = confstr("CS_GNU_LIBC_VERSION") if confstr else None
        if libc:
            found.os["libc"] = libc

    def _cpu(self, found: MachineRecord) -> None:
        cpuinfo = self._text("proc", "cpuinfo") or ""
        names = (line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if line.startswith("model name"))
        model = next(names, None)
        if model:
            found.cpu["model"] = model
        else:
            found.unread["cpu.model"] = "/proc/cpuinfo names no model"
        found.cpu["logical_cores"] = os.cpu_count()
        meminfo = self._text("proc", "meminfo") or ""
        total = re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo, re.MULTILINE)
        if total:
            found.memory_gib = self._gib(int(total.group(1)), 1024)

    def _gpus(self, found: MachineRecord) -> None:
        devices = self.root / "sys" / "bus" / "pci" / "devices"
        gpus: list[dict[str, Any]] = []
        for device in sorted(devices.iterdir()):  # raises when sysfs has no PCI bus: read() says so
            vendor = self.VENDORS.get(self._text("sys", "bus", "pci", "devices", device.name, "vendor") or "")
            pci_class = self._text("sys", "bus", "pci", "devices", device.name, "class") or ""
            if vendor is None or not pci_class.startswith(self.GPU_CLASSES):
                continue
            driver = device / "driver"
            gpus.append(
                {
                    "vendor": vendor,
                    "pci": device.name,
                    "device_id": self._text("sys", "bus", "pci", "devices", device.name, "device"),
                    "driver": Path(os.readlink(driver)).name if driver.is_symlink() else None,
                }
            )
        amd = [g for g in gpus if g["vendor"] == "AMD"]
        nvidia = [g for g in gpus if g["vendor"] == "NVIDIA"]
        if amd:
            self._amd(found, amd)
        if nvidia:
            self._nvidia(found, nvidia)
        found.gpus = [Gpu(**{k: v for k, v in g.items() if k != "device_id"}) for g in gpus]

    def _amd(self, found: MachineRecord, gpus: list[dict[str, Any]]) -> None:
        for gpu in gpus:
            sysfs = ("sys", "bus", "pci", "devices", gpu["pci"])
            gpu["model"] = self._text(*sysfs, "product_name") or None
            vram = self._text(*sysfs, "mem_info_vram_total")
            gpu["memory_gib"] = self._gib(int(vram), 1) if vram and vram.isdigit() else None
        targets = self._kfd_targets()
        for gpu in gpus:
            gpu["target"] = targets.get(gpu["pci"].lower())
        if any(gpu["model"] is None or gpu["target"] is None for gpu in gpus):
            listed = self._amd_smi()
            for gpu in gpus:
                model, target = listed.get(gpu["pci"].lower(), (None, None))
                gpu["model"] = gpu["model"] or model
                gpu["target"] = gpu["target"] or target
        for gpu in gpus:
            if gpu["model"] is None:
                gpu["model"] = f"PCI 1002:{(gpu['device_id'] or '?').removeprefix('0x')}"
                found.unread[f"gpus.{gpu['pci']}.model"] = "no product_name in sysfs, and amd-smi did not name it"
        if (self.root / "sys" / "module" / "amdgpu").is_dir():
            # The amdgpu-dkms module names its version; the kernel's own does not.
            found.drivers["amdgpu"] = self._text("sys", "module", "amdgpu", "version") or "in-tree"
        rocm = self._text("opt", "rocm", ".info", "version")
        if rocm:
            found.drivers["rocm"] = rocm

    def _kfd_targets(self) -> dict[str, str]:
        """PCI address -> gfx target, from the KFD topology (``gfx_target_version`` is
        ``major * 10000 + minor * 100 + stepping``: 90402 is ``gfx942``, 90010 ``gfx90a``);
        empty when the compute driver is not there. CPU nodes (version 0) are skipped."""
        nodes = ("sys", "class", "kfd", "kfd", "topology", "nodes")
        try:
            names = sorted(path.name for path in self.root.joinpath(*nodes).iterdir())
        except OSError:
            return {}
        targets = {}
        for name in names:
            properties = dict(
                line.split(None, 1)
                for line in (self._text(*nodes, name, "properties") or "").splitlines()
                if len(line.split(None, 1)) == 2
            )
            version, location = properties.get("gfx_target_version", ""), properties.get("location_id", "")
            domain = properties.get("domain", "0")
            if not (version.isdigit() and int(version) and location.isdigit() and domain.isdigit()):
                continue
            number, where = int(version), int(location)
            pci = f"{int(domain):04x}:{where >> 8:02x}:{(where >> 3) & 0x1F:02x}.{where & 7}"
            targets[pci] = f"gfx{number // 10000}{number // 100 % 100}{number % 100:x}"
        return targets

    def _amd_smi(self) -> dict[str, tuple[str | None, str | None]]:
        """PCI address -> (market name, gfx target), from ``amd-smi static --asic --bus --json``
        (a list of GPUs, or under ``gpu_data`` in newer releases); empty when it is not there."""
        out = self._tool("amd-smi", "static", "--asic", "--bus", "--json")
        try:
            data = json.loads(out) if out else []
        except json.JSONDecodeError:
            return {}
        entries = data.get("gpu_data", []) if isinstance(data, dict) else data
        listed = {}
        for entry in entries if isinstance(entries, list) else []:
            asic, bus = entry.get("asic") or {}, entry.get("bus") or {}
            if isinstance(asic, dict) and isinstance(bus, dict) and bus.get("bdf"):
                listed[str(bus["bdf"]).lower()] = (asic.get("market_name"), asic.get("target_graphics_version"))
        return listed

    def _nvidia(self, found: MachineRecord, gpus: list[dict[str, Any]]) -> None:
        for gpu in gpus:
            info = self._text("proc", "driver", "nvidia", "gpus", gpu["pci"], "information") or ""
            named = re.search(r"^Model:\s*(.+)$", info, re.MULTILINE)
            gpu["model"] = named.group(1).strip() if named else None
        listed = self._nvidia_smi()
        for gpu in gpus:
            model, memory = listed.get(gpu["pci"].lower(), (None, None))
            gpu["model"] = gpu["model"] or model
            gpu["memory_gib"] = memory
            if gpu["model"] is None:
                gpu["model"] = f"PCI 10de:{(gpu['device_id'] or '?').removeprefix('0x')}"
                found.unread[f"gpus.{gpu['pci']}.model"] = "the NVIDIA driver and nvidia-smi did not name it"
        version = self.NVIDIA_VERSION.search(self._text("proc", "driver", "nvidia", "version") or "")
        if version:
            found.drivers["nvidia"] = version.group(1)
        else:
            found.unread["drivers.nvidia"] = "/proc/driver/nvidia/version is missing or names no version"
        toolkit = self._text("usr", "local", "cuda", "version.json")
        try:
            cuda = json.loads(toolkit)["cuda"]["version"] if toolkit else None
        except (ValueError, KeyError, TypeError):
            cuda = None
        if cuda:
            found.drivers["cuda_toolkit"] = cuda

    def _nvidia_smi(self) -> dict[str, tuple[str | None, float | None]]:
        """PCI address -> (name, memory in GiB), from ``nvidia-smi``; empty when it is not there."""
        out = self._tool("nvidia-smi", "--query-gpu=pci.bus_id,name,memory.total", "--format=csv,noheader,nounits")
        listed = {}
        for line in (out or "").splitlines():
            fields = [part.strip() for part in line.split(",")]
            if len(fields) == 3:
                bus, name, mib = fields
                # nvidia-smi pads the PCI domain to 8 digits (00000000:18:00.0); sysfs uses 4.
                memory = self._gib(float(mib), 2**20) if mib.replace(".", "", 1).isdigit() else None
                listed[bus.lower()[-12:]] = (name or None, memory)
        return listed


class WindowsMachine(MachineReader):
    """Windows: the OS from Python, the CPU, memory and GPUs from WMI through PowerShell.

    Windows reports a GPU's memory in 32 bits (4 GiB at most), so it is not recorded. Each
    adapter's driver version is its own (``driver_version``): one machine can hold an AMD GPU's
    driver and the inbox driver of its CPU's graphics, so there is no per-vendor ``drivers``."""

    QUERY: ClassVar[str] = (
        "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false);"
        " @{cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 Name);"
        " logical_cores=(Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors;"
        " memory=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;"
        " gpus=@(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,PNPDeviceID)}"
        " | ConvertTo-Json -Depth 3 -Compress"
    )
    _VENDOR_ID: ClassVar[re.Pattern[str]] = re.compile(r"VEN_([0-9A-Fa-f]{4})")

    def __init__(self, root: Path | None = None) -> None:
        super().__init__(root)
        self._wmi: dict[str, Any] | Exception | None = None

    def _executable(self, name: str) -> str | None:
        """PowerShell by its fixed path: ``shutil.which`` looks in the current directory first on
        Windows, where a cloned repository's ``powershell.exe`` would run."""
        if name != "powershell":
            return super()._executable(name)
        system = os.environ.get("SYSTEMROOT") or r"C:\Windows"
        path = Path(system) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        return str(path) if path.is_file() else None

    def _query(self) -> dict[str, Any]:
        """The WMI answer, asked once: a failure is kept too, so the CPU and the GPUs do not each
        wait out a PowerShell that does not answer."""
        if self._wmi is None:
            try:
                out = self._tool("powershell", "-NoProfile", "-NonInteractive", "-Command", self.QUERY)
                if out is None:
                    raise RuntimeError("PowerShell's WMI query did not answer")
                self._wmi = json.loads(out.lstrip("\ufeff"))
            except Exception as exc:  # noqa: BLE001 - kept, and raised again for each part that asks
                self._wmi = exc
        if isinstance(self._wmi, Exception):
            raise self._wmi
        return self._wmi

    def _os(self, found: MachineRecord) -> None:
        release, version, _, _ = platform.win32_ver()
        found.os["name"] = f"Windows {release}".strip()
        found.os["version"] = version
        found.os["arch"] = platform.machine()

    def _cpu(self, found: MachineRecord) -> None:
        wmi = self._query()
        cpu = wmi.get("cpu") or {}
        if cpu.get("Name"):
            found.cpu["model"] = str(cpu["Name"]).strip()
        found.cpu["logical_cores"] = wmi.get("logical_cores") or os.cpu_count()
        if wmi.get("memory"):
            found.memory_gib = self._gib(float(wmi["memory"]), 1)

    def _gpus(self, found: MachineRecord) -> None:
        gpus = self._query().get("gpus") or []
        for gpu in [gpus] if isinstance(gpus, dict) else gpus:  # one GPU may come back as an object
            vendor_id = self._VENDOR_ID.search(str(gpu.get("PNPDeviceID") or ""))
            vendor = self.VENDORS.get(f"0x{vendor_id.group(1).lower()}") if vendor_id else None
            if vendor is None:
                continue  # the Microsoft Basic Display Adapter, a BMC's VGA, an Intel GPU
            version = str(gpu.get("DriverVersion") or "") or None
            model = str(gpu.get("Name") or "").strip() or None
            found.gpus.append(Gpu(vendor=vendor, model=model, driver_version=version))
