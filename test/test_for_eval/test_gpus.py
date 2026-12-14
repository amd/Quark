# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How a launched server gets its GPUs, one class per vendor: the ``docker run`` options, the
environment that selects ``runtime.gpus``, and (ROCm) the device nodes, read from a fake ``/dev``
tree. Building options and environments is pure, so all of it runs on any host."""

from __future__ import annotations

from pathlib import Path

import pytest

from quark_eval.envs import Accelerator
from quark_eval.gpus import GpuSupport, NoGpus, NvidiaGpus, RocmGpus
from quark_eval.host import Host, HostSupport


class _Host:
    """A host by name, to check against from any machine."""

    def __init__(self, name: str) -> None:
        self.name = name


def _check_host(support: GpuSupport, name: str) -> None:
    support.check_host(_Host(name))  # type: ignore[arg-type]


@pytest.fixture
def dev(monkeypatch, tmp_path) -> Path:
    """An empty fake ``/dev`` the ROCm support reads its nodes from."""
    root = tmp_path / "dev"
    (root / "dri").mkdir(parents=True)
    monkeypatch.setattr(RocmGpus, "dev", root)
    return root


def _nodes(dev: Path, *names: str) -> list[Path]:
    for name in names:
        (dev / name).touch()
    return [dev / name for name in names]


# ---- every vendor ------------------------------------------------------------------


def test_every_accelerator_has_its_gpu_support():
    registered = GpuSupport.registered()
    assert set(registered) == set(Accelerator)
    assert registered[Accelerator.ROCM] is RocmGpus and registered[Accelerator.CPU] is NoGpus
    assert registered[Accelerator.CUDA] is registered[Accelerator.CUDA12] is NvidiaGpus
    for accelerator, support in registered.items():
        assert isinstance(GpuSupport.for_accelerator(accelerator), support)


@pytest.mark.parametrize("support", sorted(set(GpuSupport.registered().values()), key=lambda c: c.__name__))
def test_each_vendors_support_keeps_the_contract(support, dev):
    gpus = support()
    assert isinstance(gpus, HostSupport) and gpus.host_support_kind == "GPU support"
    assert gpus.process_env(None, {}) == {} and gpus.container_env(None, {}) == {}  # what is inherited
    assert isinstance(gpus.container_args(None, [], {}), list)
    if not support.selection_variables:
        return
    # A selection sets every selection variable to the same GPUs (vLLM refuses HIP and CUDA differing).
    assert gpus.process_env([1, 0], {}) == dict.fromkeys(support.selection_variables, "1,0")
    _nodes(dev, "dri/renderD128", "dri/renderD129")  # two GPUs a container can be given
    assert set(gpus.container_env([1, 0], {})) <= set(support.selection_variables)


@pytest.mark.parametrize(
    ("environ", "gpus", "selected"),
    [
        ({}, [1, 0], ["1", "0"]),  # nothing inherited: the indices as written
        ({"CUDA_VISIBLE_DEVICES": "4,5"}, [1], ["5"]),  # counted among what the process sees, as cuda:1 is
        ({"CUDA_VISIBLE_DEVICES": "GPU-aa,GPU-bb"}, [0], ["GPU-aa"]),  # named as the process names them
        ({"CUDA_VISIBLE_DEVICES": "4,5"}, None, ["4", "5"]),  # every GPU the process sees
        ({"CUDA_VISIBLE_DEVICES": "-1"}, None, []),  # none
        ({"CUDA_VISIBLE_DEVICES": ""}, [3], ["3"]),  # empty is unset
    ],
)
def test_an_index_counts_among_the_gpus_the_process_sees(environ, gpus, selected):
    assert NvidiaGpus().selected(gpus, environ) == selected


def test_an_index_past_the_inherited_selection_is_an_error_not_another_gpu():
    with pytest.raises(
        ValueError, match=r"runtime.gpus \[2\] asks for GPU 2, past the 2 GPU\(s\) CUDA_VISIBLE_DEVICES=4,5"
    ):
        NvidiaGpus().process_env([2], {"CUDA_VISIBLE_DEVICES": "4,5"})
    with pytest.raises(ValueError, match="past the 0 GPU"):
        NvidiaGpus().process_env([0], {"CUDA_VISIBLE_DEVICES": "-1"})


def test_a_second_class_for_an_accelerator_is_refused():
    class Other(NoGpus):
        accelerators = frozenset({Accelerator.CPU})

    with pytest.raises(ValueError, match="cpu GPUs are already passed by NoGpus"):
        GpuSupport.register(Other)
    assert GpuSupport.registered()[Accelerator.CPU] is NoGpus
    assert GpuSupport.register(NoGpus) is NoGpus  # registering a class again changes nothing


def test_an_accelerator_with_no_support_is_named(monkeypatch):
    monkeypatch.setattr(GpuSupport, "_registry", {})
    with pytest.raises(NotImplementedError, match="cannot pass rocm GPUs to a server yet"):
        GpuSupport.for_accelerator(Accelerator.ROCM)


# ---- NVIDIA ------------------------------------------------------------------------


class TestNvidiaGpus:
    def test_every_gpu_or_a_selection_goes_through_the_container_toolkit(self):
        gpus = NvidiaGpus()
        assert gpus.container_args(None, [], {}) == ["--gpus", "all"]
        # The inner quotes keep Docker from splitting the list at its comma.
        assert gpus.container_args([0, 2], [44], {}) == ["--gpus", '"device=0,2"']

    def test_a_container_gets_the_gpus_a_process_would(self):
        # The host's selection is not dropped: --gpus names the GPUs it leaves, as Docker numbers them.
        gpus = NvidiaGpus()
        assert gpus.container_args([0], [], {"CUDA_VISIBLE_DEVICES": "2,3"}) == ["--gpus", '"device=2"']
        assert gpus.container_args(None, [], {"CUDA_VISIBLE_DEVICES": "2,3"}) == ["--gpus", '"device=2,3"']
        assert gpus.container_args(None, [], {"CUDA_VISIBLE_DEVICES": "-1"}) == []  # no GPU

    def test_the_container_numbers_its_gpus_from_zero_and_a_process_selects_them(self):
        gpus = NvidiaGpus()
        assert gpus.container_env([0, 2], {}) == {}
        assert gpus.process_env([0, 2], {}) == {"CUDA_VISIBLE_DEVICES": "0,2"}
        assert gpus.process_env([1], {"CUDA_VISIBLE_DEVICES": "4,5"}) == {"CUDA_VISIBLE_DEVICES": "5"}

    def test_it_reads_no_device_nodes_and_runs_on_every_host(self):
        assert NvidiaGpus.device_nodes() == [] and NvidiaGpus.device_groups() == []
        assert NvidiaGpus.gpus_passed() is None  # --gpus all: every GPU of the machine
        for name in Host.names:
            _check_host(NvidiaGpus(), name)


# ---- ROCm --------------------------------------------------------------------------


class TestRocmGpus:
    def test_each_node_is_passed_on_its_own_never_the_directory(self, dev):
        nodes = _nodes(dev, "kfd", "dri/card8", "dri/card9", "dri/renderD136", "dri/renderD137")
        (dev / "dri" / "by-path").mkdir()  # not a GPU node
        (dev / "null").touch()
        args = RocmGpus().container_args(None, [44, 992], {})
        assert args == [
            "--device", str(nodes[0]), "--device", str(nodes[1]), "--device", str(nodes[2]),
            "--device", str(nodes[3]), "--device", str(nodes[4]),
            "--group-add", "44", "--group-add", "992",
            "--security-opt", "seccomp=unconfined",
        ]  # fmt: skip
        assert str(dev / "dri") not in args

    def test_only_the_nodes_that_exist_are_passed(self, dev):
        # In a confined Slurm job /dev/dri lists only the job's GPUs.
        assert RocmGpus.device_nodes() == []
        render = _nodes(dev, "dri/renderD129")
        assert RocmGpus.device_nodes() == render
        (dev / "kfd").touch()
        assert RocmGpus.device_nodes() == [dev / "kfd", dev / "dri" / "renderD129"]

    def test_the_nodes_are_in_natural_order(self, dev):
        # card10 after card2, as the machine numbers them (a 16-GPU node lists card0 to card15).
        _nodes(
            dev, "kfd", "dri/card10", "dri/card2", "dri/card1", "dri/renderD1000", "dri/renderD129", "dri/renderD128"
        )
        names = [node.name for node in RocmGpus.device_nodes()]
        assert names == ["kfd", "card1", "card2", "card10", "renderD128", "renderD129", "renderD1000"]

    def test_the_gpus_passed_are_the_render_nodes(self, dev):
        assert RocmGpus.gpus_passed() == 0
        _nodes(dev, "kfd", "dri/card8", "dri/renderD136")
        assert RocmGpus.gpus_passed() == 1
        _nodes(dev, "dri/card9", "dri/renderD137")
        assert RocmGpus.gpus_passed() == 2

    def test_the_groups_are_those_that_own_the_nodes(self, dev):
        nodes = _nodes(dev, "kfd", "dri/card1")
        assert RocmGpus.device_groups() == sorted({node.stat().st_gid for node in nodes})

    def test_a_selection_sets_hip_and_cuda_to_the_same_gpus(self, dev):
        # HIP reads HIP_VISIBLE_DEVICES first, and vLLM refuses the two when they differ.
        nodes = _nodes(dev, "kfd", "dri/card1", "dri/card2", "dri/renderD128", "dri/renderD129")
        gpus = RocmGpus()
        both = {"HIP_VISIBLE_DEVICES": "1", "CUDA_VISIBLE_DEVICES": "1"}
        assert gpus.container_env([1], {}) == gpus.process_env([1], {}) == both
        # A HIP index applies among every node passed, so a selection passes the same ones.
        assert gpus.container_args([1], [], {}) == gpus.container_args(None, [], {}) != []
        assert [a for a in gpus.container_args([1], [], {}) if a.startswith(str(dev))] == list(map(str, nodes))

    def test_a_process_counts_through_what_it_inherits(self):
        # ROCR_VISIBLE_DEVICES the process keeps inheriting; HIP (or else CUDA) narrows, gpus counts within.
        gpus = RocmGpus()
        environ = {"ROCR_VISIBLE_DEVICES": "2,3,4", "HIP_VISIBLE_DEVICES": "1,2", "CUDA_VISIBLE_DEVICES": "9"}
        assert gpus.process_env([1], environ) == {"HIP_VISIBLE_DEVICES": "2", "CUDA_VISIBLE_DEVICES": "2"}
        assert gpus.process_env([0], {"CUDA_VISIBLE_DEVICES": "3"}) == {
            "HIP_VISIBLE_DEVICES": "3",
            "CUDA_VISIBLE_DEVICES": "3",
        }

    @pytest.mark.parametrize(
        ("environ", "gpus", "env"),
        [
            ({}, None, {}),  # every node, nothing to select
            ({}, [2], {"HIP_VISIBLE_DEVICES": "2", "CUDA_VISIBLE_DEVICES": "2"}),
            ({"HIP_VISIBLE_DEVICES": "4,5"}, None, {"HIP_VISIBLE_DEVICES": "4,5", "CUDA_VISIBLE_DEVICES": "4,5"}),
            ({"HIP_VISIBLE_DEVICES": "4,5"}, [1], {"HIP_VISIBLE_DEVICES": "5", "CUDA_VISIBLE_DEVICES": "5"}),
            ({"ROCR_VISIBLE_DEVICES": "6,7"}, [0], {"HIP_VISIBLE_DEVICES": "6", "CUDA_VISIBLE_DEVICES": "6"}),
            (
                {"ROCR_VISIBLE_DEVICES": "2,6", "HIP_VISIBLE_DEVICES": "1"},
                None,
                {"HIP_VISIBLE_DEVICES": "6", "CUDA_VISIBLE_DEVICES": "6"},
            ),
            ({"HIP_VISIBLE_DEVICES": "-1"}, None, {"HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": "-1"}),
        ],
    )
    def test_a_container_is_told_the_same_gpus_as_positions_among_its_nodes(self, dev, environ, gpus, env):
        _nodes(dev, "kfd", *(f"dri/renderD{128 + i}" for i in range(8)))  # an ordinary 8-GPU machine
        assert RocmGpus().container_env(gpus, environ) == env

    def test_in_a_slurm_job_the_filter_is_the_nodes_themselves(self, dev):
        # /dev/dri holds the job's one GPU, and ROCR_VISIBLE_DEVICES its id on the machine: already applied.
        _nodes(dev, "kfd", "dri/card6", "dri/renderD134")
        assert RocmGpus().container_env(None, {"ROCR_VISIBLE_DEVICES": "6"}) == {}
        assert RocmGpus().container_env([0], {"ROCR_VISIBLE_DEVICES": "6"}) == {}
        with pytest.raises(ValueError, match=r"runtime.gpus \[1\] asks for GPU 1, past the 1 GPU"):
            RocmGpus().container_env([1], {"ROCR_VISIBLE_DEVICES": "6"})

    def test_a_host_selection_it_cannot_place_among_the_nodes_is_an_error(self, dev):
        _nodes(dev, "kfd", "dri/renderD128", "dri/renderD129")
        with pytest.raises(ValueError, match="names a GPU by 'GPU-aa'"):
            RocmGpus().container_env(None, {"HIP_VISIBLE_DEVICES": "GPU-aa"})
        with pytest.raises(ValueError, match="ROCR_VISIBLE_DEVICES=5 asks for GPU 5, past the 2 GPU node"):
            RocmGpus().container_env(None, {"ROCR_VISIBLE_DEVICES": "5"})

    def test_it_does_not_run_on_windows(self):
        with pytest.raises(ValueError, match="GPU support 'RocmGpus' does not run on Windows"):
            _check_host(RocmGpus(), "Windows")
        _check_host(RocmGpus(), "POSIX")


# ---- no GPU ------------------------------------------------------------------------


class TestNoGpus:
    def test_there_is_nothing_to_pass(self):
        assert NoGpus().container_args(None, [], {}) == [] and NoGpus().process_env(None, {}) == {}
        assert NoGpus.device_nodes() == []

    def test_a_selection_is_an_error(self):
        NoGpus().check_selection(None)
        with pytest.raises(ValueError, match=r"runtime.gpus is \[0\], but this machine is detected as cpu"):
            NoGpus().check_selection([0])

    def test_it_runs_on_every_host(self):
        for name in Host.names:
            _check_host(NoGpus(), name)
