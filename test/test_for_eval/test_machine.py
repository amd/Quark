# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The machine a run ran on (QUARK-1732), read from fake sysfs and /proc trees and fake tool
output: AMD and NVIDIA GPUs, no GPU, a tool that is not there, and Windows."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from quark_eval.host import Host
from quark_eval.machine import LinuxMachine, MachineReader, WindowsMachine

MI300X = "0000:05:00.0"
H100 = "0000:18:00.0"

# The Linux reader's fake sysfs names folders by PCI address, which holds ':', a character Windows
# paths cannot; the reader runs on Linux only.
sysfs = pytest.mark.skipif(sys.platform == "win32", reason="a PCI address cannot name a folder on Windows")


def _file(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _pci(root: Path, address: str, vendor: str, device: str, pci_class: str, **files: str) -> Path:
    folder = root / "sys" / "bus" / "pci" / "devices" / address
    for name, text in {"vendor": vendor, "device": device, "class": pci_class, **files}.items():
        _file(folder, name, f"{text}\n")
    return folder


def _kfd(root: Path, node: int, **properties: int) -> None:
    text = "".join(f"{key} {value}\n" for key, value in properties.items())
    _file(root, f"sys/class/kfd/kfd/topology/nodes/{node}/properties", text)


def _empty_pci(root: Path) -> None:
    (root / "sys" / "bus" / "pci" / "devices").mkdir(parents=True, exist_ok=True)


def _no_tools(reader: MachineReader) -> MachineReader:
    def refuse(*argv: str) -> str | None:
        raise AssertionError(f"{argv[0]} was run though the files said everything")

    reader._tool = refuse  # type: ignore[method-assign]
    return reader


def _tools(reader: MachineReader, **outputs: str | None) -> MachineReader:
    reader._tool = lambda *argv: outputs.get(argv[0].replace("-", "_"))  # type: ignore[method-assign]
    return reader


def test_linux_reads_the_os_cpu_and_memory(tmp_path):
    _file(tmp_path, "etc/os-release", 'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.3 LTS"\n')
    _file(tmp_path, "proc/sys/kernel/osrelease", "6.8.0-79-generic\n")
    _file(tmp_path, "proc/cpuinfo", "processor\t: 0\nmodel name\t: AMD EPYC 9654 96-Core Processor\n")
    _file(tmp_path, "proc/meminfo", "MemTotal:       1584862244 kB\nMemFree: 1 kB\n")
    _empty_pci(tmp_path)
    record = _no_tools(LinuxMachine(tmp_path)).read()
    assert record["os"]["name"] == "Ubuntu 24.04.3 LTS" and record["os"]["kernel"] == "6.8.0-79-generic"
    assert record["os"]["arch"]
    assert record["cpu"] == {"model": "AMD EPYC 9654 96-Core Processor", "logical_cores": os.cpu_count()}
    assert record["memory_gib"] == 1511.4
    assert record["gpus"] == [] and record["drivers"] == {} and "unread" not in record


@sysfs
def test_an_amd_gpu_from_sysfs_alone(tmp_path):
    _pci(
        tmp_path,
        MI300X,
        "0x1002",
        "0x74a1",
        "0x120000",
        product_name="AMD Instinct MI300X OAM",
        mem_info_vram_total=str(192 * 2**30),
    )
    _file(tmp_path, "sys/module/amdgpu/version", "6.12.12\n")
    _file(tmp_path, "opt/rocm/.info/version", "7.0.2-56\n")
    _kfd(tmp_path, 0, gfx_target_version=0)  # the CPU's node
    _kfd(tmp_path, 1, gfx_target_version=90402, domain=0, location_id=0x0500)
    record = _no_tools(LinuxMachine(tmp_path)).read()
    assert record["gpus"] == [
        {"vendor": "AMD", "model": "AMD Instinct MI300X OAM", "memory_gib": 192.0, "pci": MI300X, "target": "gfx942"}
    ]
    assert record["drivers"] == {"amdgpu": "6.12.12", "rocm": "7.0.2-56"}


@sysfs
@pytest.mark.parametrize(
    ("version", "target"), [(90010, "gfx90a"), (90402, "gfx942"), (100300, "gfx1030"), (110501, "gfx1151")]
)
def test_the_gfx_target_is_the_kfd_version_written_as_gfx(tmp_path, version, target):
    _pci(tmp_path, MI300X, "0x1002", "0x74a1", "0x120000", product_name="MI")
    _kfd(tmp_path, 1, gfx_target_version=version, domain=0, location_id=0x0500)
    [gpu] = _no_tools(LinuxMachine(tmp_path)).read()["gpus"]
    assert gpu["target"] == target


@sysfs
def test_each_gpu_gets_its_own_kfd_target(tmp_path):
    second = "0001:85:00.0"
    for address in (MI300X, second):
        _pci(tmp_path, address, "0x1002", "0x74a1", "0x120000", product_name="MI")
    _kfd(tmp_path, 1, gfx_target_version=90402, domain=0, location_id=0x0500)
    _kfd(tmp_path, 2, gfx_target_version=90010, domain=1, location_id=0x8500)
    targets = {gpu["pci"]: gpu["target"] for gpu in _no_tools(LinuxMachine(tmp_path)).read()["gpus"]}
    assert targets == {MI300X: "gfx942", second: "gfx90a"}


@sysfs
def test_without_the_compute_driver_amd_smi_gives_the_target(tmp_path):
    _pci(tmp_path, MI300X, "0x1002", "0x74a1", "0x120000", product_name="AMD Instinct MI300X")
    smi = json.dumps([{"asic": {"target_graphics_version": "gfx942"}, "bus": {"bdf": MI300X}}])
    [gpu] = _tools(LinuxMachine(tmp_path), amd_smi=smi).read()["gpus"]
    assert gpu["model"] == "AMD Instinct MI300X" and gpu["target"] == "gfx942"


def test_no_pci_bus_is_unread_not_no_gpus(tmp_path):
    record = _no_tools(LinuxMachine(tmp_path)).read()  # no sys/bus/pci/devices at all
    assert record["gpus"] == [] and "gpus" in record["unread"]
    assert "devices" in record["unread"]["gpus"]


@sysfs
def test_the_driver_bound_to_a_gpu(tmp_path):
    device = _pci(tmp_path, MI300X, "0x1002", "0x74a1", "0x120000", product_name="MI300X")
    _kfd(tmp_path, 1, gfx_target_version=90402, domain=0, location_id=0x0500)
    (tmp_path / "sys/bus/pci/drivers/amdgpu").mkdir(parents=True)
    (device / "driver").symlink_to("../../../bus/pci/drivers/amdgpu")
    [gpu] = _no_tools(LinuxMachine(tmp_path)).read()["gpus"]
    assert gpu["driver"] == "amdgpu"


@sysfs
@pytest.mark.parametrize("wrapped", [False, True], ids=["list", "gpu_data"])
def test_amd_smi_names_a_gpu_sysfs_does_not(tmp_path, wrapped):
    _pci(tmp_path, MI300X, "0x1002", "0x74a1", "0x120000", product_name="")
    gpus = [
        {
            "gpu": 0,
            "asic": {
                "market_name": "AMD Instinct MI300X",
                "target_graphics_version": "gfx942",
                "asic_serial": "0xSECRET",
            },
            "bus": {"bdf": MI300X},
        }
    ]
    out = json.dumps({"gpu_data": gpus} if wrapped else gpus)
    _kfd(tmp_path, 1, gfx_target_version=0)
    _file(tmp_path, "sys/module/amdgpu/.keep", "")  # the kernel's own amdgpu, which names no version
    record = _tools(LinuxMachine(tmp_path), amd_smi=out).read()
    assert record["gpus"] == [{"vendor": "AMD", "model": "AMD Instinct MI300X", "pci": MI300X, "target": "gfx942"}]
    assert record["drivers"] == {"amdgpu": "in-tree"}
    assert "SECRET" not in json.dumps(record)  # no serial number


@sysfs
def test_a_gpu_no_file_or_tool_names_is_its_pci_id_and_said(tmp_path):
    _pci(tmp_path, MI300X, "0x1002", "0x74a1", "0x120000")
    record = _tools(LinuxMachine(tmp_path)).read()  # amd-smi is not there
    assert record["gpus"] == [{"vendor": "AMD", "model": "PCI 1002:74a1", "pci": MI300X}]
    assert "amd-smi" in record["unread"][f"gpus.{MI300X}.model"]


@sysfs
def test_an_nvidia_gpu(tmp_path):
    _pci(tmp_path, H100, "0x10de", "0x2330", "0x030200")
    _file(tmp_path, f"proc/driver/nvidia/gpus/{H100}/information", "Model: \t\t NVIDIA H100 80GB HBM3\nIRQ: 1\n")
    _file(
        tmp_path,
        "proc/driver/nvidia/version",
        "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.65.06  Release Build  (dvs@U16)\n",
    )
    _file(tmp_path, "usr/local/cuda/version.json", json.dumps({"cuda": {"name": "CUDA SDK", "version": "13.0.1"}}))
    smi = "00000000:18:00.0, NVIDIA H100 80GB HBM3, 81559\n"
    record = _tools(LinuxMachine(tmp_path), nvidia_smi=smi).read()
    assert record["gpus"] == [{"vendor": "NVIDIA", "model": "NVIDIA H100 80GB HBM3", "memory_gib": 79.6, "pci": H100}]
    assert record["drivers"] == {"nvidia": "580.65.06", "cuda_toolkit": "13.0.1"}


@sysfs
def test_an_older_nvidia_driver_line_and_no_nvidia_smi(tmp_path):
    _pci(tmp_path, H100, "0x10de", "0x20b0", "0x030200")
    _file(
        tmp_path,
        "proc/driver/nvidia/version",
        "NVRM version: NVIDIA UNIX x86_64 Kernel Module  535.104.05  Sat Aug 19 01:15:15 UTC 2023\n",
    )
    record = _tools(LinuxMachine(tmp_path)).read()
    assert record["gpus"] == [{"vendor": "NVIDIA", "model": "PCI 10de:20b0", "pci": H100}]
    assert record["drivers"] == {"nvidia": "535.104.05"}


@sysfs
def test_a_missing_nvidia_version_is_said(tmp_path):
    _pci(tmp_path, H100, "0x10de", "0x2330", "0x030200")
    record = _tools(LinuxMachine(tmp_path), nvidia_smi="00000000:18:00.0, NVIDIA H100, 81559\n").read()
    assert "drivers.nvidia" in record["unread"] and record["drivers"] == {}


@sysfs
def test_devices_that_are_not_amd_or_nvidia_gpus_are_left_out(tmp_path):
    _pci(tmp_path, "0000:02:00.0", "0x1a03", "0x2000", "0x030000")  # a BMC's VGA
    _pci(tmp_path, "0000:05:00.1", "0x1002", "0x1640", "0x040300")  # an AMD GPU's audio function
    _pci(tmp_path, "0000:00:00.0", "0x1022", "0x14a4", "0x060000")  # an AMD CPU's host bridge
    record = _no_tools(LinuxMachine(tmp_path)).read()
    assert record["gpus"] == [] and record["drivers"] == {}


def test_a_part_that_cannot_be_read_is_said_and_the_rest_recorded(tmp_path):
    _empty_pci(tmp_path)
    reader = _no_tools(LinuxMachine(tmp_path))

    def broken(found):
        raise PermissionError("/proc/cpuinfo")

    reader._cpu = broken  # type: ignore[method-assign]
    record = reader.read()
    assert record["unread"] == {"cpu": "PermissionError: /proc/cpuinfo"}
    assert record["os"]["arch"] and record["gpus"] == []


_WMI = {
    "cpu": {"Name": "AMD Ryzen 9 7950X 16-Core Processor  "},
    "logical_cores": 32,
    "memory": 68_719_476_736,
    "gpus": [
        {
            "Name": "AMD Radeon RX 7900 XTX",
            "DriverVersion": "32.0.21013.1000",
            "PNPDeviceID": r"PCI\VEN_1002&DEV_744C&SUBSYS_0E3B1002&REV_C8\6&1",
        },
        {
            "Name": "Microsoft Basic Display Adapter",
            "DriverVersion": "10.0.22621.1",
            "PNPDeviceID": r"ROOT\BASICDISPLAY\0000",
        },
    ],
}


def test_windows_reads_wmi_through_powershell(tmp_path):
    record = _tools(WindowsMachine(tmp_path), powershell=json.dumps(_WMI)).read()
    assert record["cpu"] == {"model": "AMD Ryzen 9 7950X 16-Core Processor", "logical_cores": 32}
    assert record["memory_gib"] == 64.0
    assert record["gpus"] == [{"vendor": "AMD", "model": "AMD Radeon RX 7900 XTX", "driver_version": "32.0.21013.1000"}]
    assert record["drivers"] == {}  # each adapter's version is its own, in its gpus entry
    assert record["os"]["name"].startswith("Windows") and "unread" not in record


def test_windows_one_gpu_may_come_back_as_an_object(tmp_path):
    wmi = {
        **_WMI,
        "gpus": {
            "Name": "NVIDIA GeForce RTX 4090",
            "DriverVersion": "32.0.15.6094",
            "PNPDeviceID": r"PCI\VEN_10DE&DEV_2684&SUBSYS_16F310DE&REV_A1\4&1",
        },
    }
    record = _tools(WindowsMachine(tmp_path), powershell=json.dumps(wmi)).read()
    assert [gpu["model"] for gpu in record["gpus"]] == ["NVIDIA GeForce RTX 4090"]
    assert record["drivers"] == {} and record["gpus"][0]["driver_version"] == "32.0.15.6094"


def test_windows_counts_the_logical_processors_of_every_socket(tmp_path):
    wmi = {**_WMI, "logical_cores": 128}  # Win32_ComputerSystem's count, which spans the sockets
    record = _tools(WindowsMachine(tmp_path), powershell=json.dumps(wmi)).read()
    assert record["cpu"]["logical_cores"] == 128


def test_windows_keeps_each_adapters_driver_version(tmp_path):
    wmi = {
        **_WMI,
        "gpus": [
            {
                "Name": "AMD Radeon AI PRO R9700",
                "DriverVersion": "32.0.31021.6002",
                "PNPDeviceID": r"PCI\VEN_1002&DEV_7551\1",
            },
            {
                "Name": "AMD Radeon(TM) Graphics",
                "DriverVersion": "10.0.26100.1",
                "PNPDeviceID": r"PCI\VEN_1002&DEV_164E\2",
            },
        ],
    }
    record = _tools(WindowsMachine(tmp_path), powershell=json.dumps(wmi)).read()
    assert [gpu["driver_version"] for gpu in record["gpus"]] == ["32.0.31021.6002", "10.0.26100.1"]
    assert record["drivers"] == {}


def test_windows_asks_powershell_once_even_when_it_fails(tmp_path):
    reader = WindowsMachine(tmp_path)
    asked = []
    reader._tool = lambda *argv: asked.append(argv[0])  # type: ignore[method-assign]
    record = reader.read()
    assert asked == ["powershell"] and set(record["unread"]) == {"cpu", "gpus"}


def test_windows_a_byte_order_mark_and_non_ascii_names_are_read(tmp_path):
    wmi = {**_WMI, "cpu": {"Name": "Prozessor Ünïcode"}}
    record = _tools(WindowsMachine(tmp_path), powershell="\ufeff" + json.dumps(wmi, ensure_ascii=False)).read()
    assert record["cpu"]["model"] == "Prozessor Ünïcode"


def test_windows_runs_powershell_from_system32_not_the_current_directory(tmp_path, monkeypatch):
    shell = tmp_path / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    shell.parent.mkdir(parents=True)
    shell.write_text("")
    monkeypatch.setenv("SYSTEMROOT", str(tmp_path))
    monkeypatch.setattr("shutil.which", lambda name: pytest.fail(f"{name} was looked up on PATH"))
    assert WindowsMachine()._executable("powershell") == str(shell)
    monkeypatch.setenv("SYSTEMROOT", str(tmp_path / "nowhere"))
    assert WindowsMachine()._executable("powershell") is None


def test_windows_without_an_answer_from_powershell(tmp_path):
    record = _tools(WindowsMachine(tmp_path)).read()
    assert set(record["unread"]) == {"cpu", "gpus"}
    assert "PowerShell" in record["unread"]["gpus"]
    assert record["os"]["name"].startswith("Windows") and record["gpus"] == []


def test_a_tool_that_prints_bytes_that_are_not_utf8_does_not_fail_the_read():
    reader = LinuxMachine()
    reader._executable = lambda name: sys.executable  # type: ignore[method-assign]
    out = reader._tool("tool", "-c", "import sys; sys.stdout.buffer.write(b'caf\\xe9 ok')")
    assert out is not None and out.endswith(" ok")


def test_a_tool_that_does_not_answer_in_time_is_none():
    reader = LinuxMachine()
    reader.TOOL_TIMEOUT = 0.2
    reader._executable = lambda name: sys.executable  # type: ignore[method-assign]
    assert reader._tool("tool", "-c", "import time; time.sleep(30)") is None


def test_each_host_names_its_reader():
    expected = WindowsMachine if sys.platform == "win32" else LinuxMachine
    assert Host.current().machine is expected
