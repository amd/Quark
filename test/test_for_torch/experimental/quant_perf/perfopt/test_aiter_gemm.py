#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from quark.experimental.torch.quant_perf.perfopt.aiter_gemm import (
    A4W4_LANE,
    AITER_GEMM_LANES,
    AITER_GEMM_TUNER_VERSION,
    BF16_LANE,
    collect_untuned_shapes,
    run_aiter_gemm_tuning,
    select_tuning_shapes,
)
from quark.experimental.torch.quant_perf.perfopt.service import OptimizationService
from quark.experimental.torch.quant_perf.perfopt.vendor_gemm import (
    VENDOR_TUNER_CAPABILITY_VERSION,
    vendor_result_needs_run,
)
from quark.experimental.torch.quant_perf.session.spec import Checkpoint, Spec

pytestmark = pytest.mark.usefixtures("isolated_gpu_visibility")

BF16_TUNED_HEADER = (
    "gfx,cu_num,M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle,libtype,solidx,splitK,us,kernelName,err_ratio,tflops,bw"
)
A4W4_TUNED_HEADER = "gfx,cu_num,M,N,K,kernelId,splitK,us,kernelName,tflops,bw,errRatio"
FP8_TUNED_HEADER = "gfx,cu_num,M,N,K,q_dtype_w,libtype,kernelId,splitK,us,kernelName,tflops,bw,errRatio"
FP8 = "torch.float8_e4m3fn"

SERVER_LOG = """\
[aiter] shape is M:1, N:896, K:7168 dtype='torch.bfloat16' otype='torch.bfloat16' bias=False, scaleAB=False, \
bpreshuffle=False, not found tuned config in /tmp/aiter_configs/bf16_tuned_gemm.csv, will use default config! \
using skinny solution:2
(EngineCore_DP0 pid=11) [aiter] shape is M:2, N:896, K:7168 dtype='torch.bfloat16' otype='torch.bfloat16' \
bias=False, scaleAB=False, bpreshuffle=False, not found tuned config in /tmp/aiter_configs/bf16_tuned_gemm.csv, \
will use default config! using skinny solution:2
[aiter] shape is M:1, N:896, K:7168 dtype='torch.bfloat16' otype='torch.bfloat16' bias=False, scaleAB=False, \
bpreshuffle=False, not found tuned config in /tmp/aiter_configs/bf16_tuned_gemm.csv, will use default config! \
using skinny solution:2
[aiter] shape is M:16, N:3584, K:7168, not found tuned config in /tmp/aiter_configs/a4w4_blockscale_tuned_gemm.csv, \
will use default config!
[aiter] shape is M:16, N:4096, K:4096, not found tuned config in /aiter/configs/a8w8_tuned_gemm.csv, will use \
default config!
[aiter] shape is M:16, N:2176, K:7168, q_dtype_w:torch.float8_e4m3fn, not found tuned config in \
/tmp/aiter_configs/a8w8_bpreshuffle_tuned_gemm.csv, will use default config!
[aiter] shape is M:32, N:2176, K:7168, q_dtype_w:torch.float8_e4m3fn, not found tuned config in \
/tmp/aiter_configs/a8w8_bpreshuffle_tuned_gemm.csv, will use default config!
[aiter] shape is M:64, N:2176, K:7168, q_dtype_w:torch.float8_e4m3fn, not found tuned config in \
/tmp/aiter_configs/a8w8_bpreshuffle_tuned_gemm.csv, will use default config!
"""

FAKE_FP8_TUNE_MODULE = """\
import json
import sys


class _Shapes:
    def to_dict(self, orient):
        return [{"M": 16, "N": 2176, "K": 7168, "q_dtype_w": "torch.float8_e4m3fn"}]


class _Args:
    warmup = 5


class GemmA8W8BpreShuffleTuner:
    def __init__(self, *args, **kwargs):
        self.untunedf = _Shapes()

    def parse_args(self):
        return _Args()

    def pre_process(self, args):
        pass

    def run_config(self, args):
        return [{"e2e_us": 12.0, "status": "ok"}]

    def run(self, args, fast_mode):
        self.write_tasks()

    def write_tasks(self):
        # Like aiter's tune-task builders, read the module-level args rather than a parameter.
        with open(sys.argv[sys.argv.index("-o") + 1], "w") as handle:
            json.dump({"num_warmup": args.warmup}, handle)
"""


@pytest.fixture(autouse=True)
def _clear_lane_config_env(monkeypatch):
    for lane in AITER_GEMM_LANES:
        monkeypatch.delenv(lane.config_env, raising=False)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _aiter_root(tmp_path: Path) -> Path:
    root = tmp_path / "aiter"
    configs = root / "aiter" / "configs"
    _write(configs / "bf16_untuned_gemm.csv", "M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle\n")
    _write(configs / "a4w4_blockscale_untuned_gemm.csv", "M,N,K\n")
    _write(
        configs / "bf16_tuned_gemm.csv",
        BF16_TUNED_HEADER + "\n"
        "gfx950,256,4096,4096,4096,False,torch.bfloat16,torch.bfloat16,False,False,asm,0,0,10.0,k,0.0,1,1\n",
    )
    _write(
        configs / "model_configs" / "kimik3_bf16_tuned_gemm.csv",
        BF16_TUNED_HEADER + "\n"
        "gfx950,256,2,896,7168,False,torch.bfloat16,torch.bfloat16,False,False,flydsl,1,8,6.9,old,0.0,1,1\n",
    )
    _write(configs / "model_configs" / "kimik3_bf16_untuned_gemm.csv", "M,N,K\n")
    _write(configs / "a4w4_blockscale_tuned_gemm.csv", A4W4_TUNED_HEADER + "\n")
    _write(configs / "a8w8_bpreshuffle_untuned_gemm.csv", "M,N,K,q_dtype_w\n")
    _write(
        configs / "a8w8_bpreshuffle_tuned_gemm.csv",
        FP8_TUNED_HEADER + f"\ngfx942,80,128,128,5120,{FP8},ck,3,0,7.3,k,1,1,0.0\n",
    )
    _write(
        configs / "model_configs" / "a8w8_bpreshuffle_tuned_gemm_kimik3.csv",
        FP8_TUNED_HEADER + f"\ngfx950,256,1,576,7168,{FP8},flydsl,617,0,11.4,old,0.7,363,0.0\n",
    )
    _write(configs / "model_configs" / "a8w8_bpreshuffle_untuned_gemm_kimik3.csv", "M,N,K,q_dtype_w\n")
    (root / "csrc" / "gemm_a16w16").mkdir(parents=True)
    (root / "csrc" / "ck_gemm_a4w4_blockscale").mkdir(parents=True)
    (root / "csrc" / "ck_gemm_a8w8_bpreshuffle").mkdir(parents=True)
    return root


def _spec(tmp_path: Path, aiter_root: Path, **overrides) -> Spec:
    values = {
        "model_dir": "/models/Kimi-K3",
        "base_model": "/models/Kimi-K3",
        "framework": "atom",
        "gpu_type": "mi355x",
        "gpu_arch": "MI355X",
        "isl": 1024,
        "osl": 128,
        "quant_strategy": None,
        "skip_quantization": True,
        "performance_mode": "optimize",
        "target_gain": 1.01,
        "server_extra_args": ["-tp 8"],
        "gpu_id": 0,
        "kernel_repo": str(aiter_root),
        "session_dir": str(tmp_path / "session"),
    }
    values.update(overrides)
    return Spec(**values)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


FP8_DEFAULT_TIMINGS = [
    {"M": "16", "N": "2176", "K": "7168", "q_dtype_w": FP8, "us": 12.0, "status": "ok"},
    {"M": "32", "N": "2176", "K": "7168", "q_dtype_w": FP8, "us": 12.2, "status": "ok"},
    {"M": "64", "N": "2176", "K": "7168", "q_dtype_w": FP8, "us": -1, "status": "error:no module"},
]


def _finished_process(returncode: int = 0) -> MagicMock:
    process = MagicMock(pid=4321)
    process.wait.return_value = returncode
    return process


def _fake_tuners(calls: list[dict], fp8_default_timings: list[dict] | None = FP8_DEFAULT_TIMINGS):
    def popen(command, **kwargs):
        calls.append({"command": list(command), **kwargs})
        tuned = Path(command[command.index("--tuned_file" if "--tuned_file" in command else "-o") + 1])
        if "--tuned_file" in command:
            tuned.write_text(
                BF16_TUNED_HEADER + "\n"
                "gfx950,256,1,896,7168,False,torch.bfloat16,torch.bfloat16,False,False,flydsl,4425,8,6.75,a,0.02,1.9,1904\n"
                "gfx950,256,2,896,7168,False,torch.bfloat16,torch.bfloat16,False,False,flydsl,4425,8,6.73,b,0.01,3.8,1911\n"
                "gfx950,256,2,896,7168,False,torch.bfloat16,torch.bfloat16,False,False,hipblaslt,7,0,-1,c,0.0,0,0\n"
            )
        elif command[1].endswith("tune_a8w8_bpreshuffle_flydsl.py"):
            if fp8_default_timings is not None:
                tuned.with_name("default_kernels.json").write_text(json.dumps(fp8_default_timings))
            # Only M=16 is at least 3% faster than a cleanly timed default kernel.
            tuned.write_text(
                FP8_TUNED_HEADER + "\n"
                f"gfx950,256,16,2176,7168,{FP8},flydsl,101,0,10.0,a,1,1,0.0\n"
                f"gfx950,256,32,2176,7168,{FP8},flydsl,102,0,12.0,b,1,1,0.0\n"
                f"gfx950,256,64,2176,7168,{FP8},flydsl,103,0,9.0,c,1,1,0.0\n"
            )
        else:
            tuned.write_text(
                A4W4_TUNED_HEADER + "\n"
                "gfx950,256,16,3584,7168,1,0,13.5,_ZN5aiter41f4gemm_bf16_per1x32Fp4_BpreShuffle_32x128E,30,955,0.0\n"
            )
        return _finished_process()

    return popen


def test_untuned_shapes_are_parsed_per_lane_and_deduplicated(tmp_path):
    log = _write(tmp_path / "server.log", SERVER_LOG)

    shapes = collect_untuned_shapes([log])

    assert shapes["bf16"] == [
        {
            "M": m,
            "N": "896",
            "K": "7168",
            "bias": "False",
            "dtype": "torch.bfloat16",
            "outdtype": "torch.bfloat16",
            "scaleAB": "False",
            "bpreshuffle": "False",
        }
        for m in ("1", "2")
    ]
    assert shapes["a4w4"] == [{"M": "16", "N": "3584", "K": "7168"}]
    assert shapes["a8w8_bpreshuffle"] == [
        {"M": m, "N": "2176", "K": "7168", "q_dtype_w": FP8} for m in ("16", "32", "64")
    ]


def test_tuning_shapes_cover_decode_sizes_and_the_prefill_chunk():
    bf16 = {
        "bias": "False",
        "dtype": "torch.bfloat16",
        "outdtype": "torch.bfloat16",
        "scaleAB": "False",
        "bpreshuffle": "False",
    }
    graph_sizes = [1, 2, 4, 8, 16, 32, 48, 64]
    rows = [{"M": str(m), "N": "20480", "K": "7168", **bf16} for m in range(1, 65)]
    rows += [{"M": str(m), "N": "896", "K": "7168", **bf16} for m in [*graph_sizes, 517, 3389, 16384]]

    selected = select_tuning_shapes(BF16_LANE, rows)

    assert [(row["N"], int(row["M"])) for row in selected] == [
        *(("896", m) for m in [*graph_sizes, 16384]),
        *(("20480", m) for m in graph_sizes),
    ]
    assert all(row["dtype"] == "torch.bfloat16" for row in selected)
    a4w4 = [{"M": str(m), "N": "7168", "K": "3584"} for m in (3, 600, 9000)]
    assert [row["M"] for row in select_tuning_shapes(A4W4_LANE, a4w4)] == ["3", "9000"]


def test_aiter_lane_tunes_logged_shapes_into_a_session_owned_config_chain(tmp_path, monkeypatch):
    aiter_root = _aiter_root(tmp_path).resolve()
    spec = _spec(tmp_path.resolve(), aiter_root)
    run_dir = Path(spec.session_dir) / "vendor_gemm" / "aiter"
    # A resumed session exports the chains it retained; they must not leak into the tuners.
    monkeypatch.setenv("AITER_CONFIG_GEMM_BF16", str(run_dir / "lanes" / "bf16" / "config_chain" / "00.csv"))
    monkeypatch.setenv(
        "AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE",
        str(run_dir / "lanes" / "a8w8_bpreshuffle" / "config_chain" / "00.csv"),
    )
    _write(Path(spec.session_dir) / "runtime" / "server_logs" / "atom-1-p8080.log", SERVER_LOG)
    calls: list[dict] = []

    with patch(
        "quark.experimental.torch.quant_perf.perfopt.aiter_gemm.subprocess.Popen",
        side_effect=_fake_tuners(calls),
    ):
        result = run_aiter_gemm_tuning(spec, run_dir)

    assert result["status"] == "candidate"
    gemm, fp8 = result["candidates"]
    assert (gemm["name"], fp8["name"]) == ("aiter_vendor_gemm:bf16+a4w4", "aiter_vendor_gemm:a8w8_bpreshuffle")
    assert gemm["phase"] == fp8["phase"] == "vendor_gemm"
    assert set(gemm["runtime_env"]) == {"AITER_CONFIG_GEMM_BF16", "AITER_CONFIG_GEMM_A4W4"}
    assert set(fp8["runtime_env"]) == {"AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE"}
    bf16_chain = gemm["runtime_env"]["AITER_CONFIG_GEMM_BF16"].split(os.pathsep)
    a4w4_chain = gemm["runtime_env"]["AITER_CONFIG_GEMM_A4W4"].split(os.pathsep)
    fp8_chain = fp8["runtime_env"]["AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE"].split(os.pathsep)
    assert [Path(path).name for path in bf16_chain] == [
        "00_bf16_tuned_gemm.csv",
        "01_kimik3_bf16_tuned_gemm.csv",
        "99_quark_session_bf16_tuned_gemm.csv",
    ]
    assert [Path(path).name for path in fp8_chain] == [
        "00_a8w8_bpreshuffle_tuned_gemm.csv",
        "01_a8w8_bpreshuffle_tuned_gemm_kimik3.csv",
        "99_quark_session_a8w8_bpreshuffle_tuned_gemm.csv",
    ]
    assert all(
        path.startswith(spec.session_dir) and Path(path).is_file() for path in [*bf16_chain, *a4w4_chain, *fp8_chain]
    )
    # M=2 already has a model_configs row and the -1us row is invalid; only M=1 is new.
    assert [row["M"] for row in _rows(Path(bf16_chain[-1]))] == ["1"]
    assert [row["M"] for row in _rows(Path(a4w4_chain[-1]))] == ["16"]
    assert [row["M"] for row in _rows(Path(fp8_chain[-1]))] == ["16"]
    bf16_lane = result["lanes"][0]
    assert bf16_lane["dropped_rows"] == 1
    assert "not_faster_than_default_rows" not in bf16_lane

    bf16_call, a4w4_call, fp8_call = calls
    assert bf16_call["cwd"] == aiter_root
    assert bf16_call["command"][1].endswith("csrc/gemm_a16w16/gemm_tuner.py")
    assert {"--with-hipblaslt", "--shape_grouped"} <= set(bf16_call["command"])
    assert bf16_call["command"][bf16_call["command"].index("--mp") + 1] == "2"
    assert a4w4_call["command"][1].endswith("tune_a4w4_asm_only.py")
    assert "-k" in a4w4_call["command"]
    assert "tune_mod.kernels_list = {}" in Path(a4w4_call["command"][1]).read_text()
    for call in calls:
        assert call["start_new_session"] is True
        assert call["env"]["ROCR_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
        assert "AITER_CONFIG_GEMM_BF16" not in call["env"]
        assert "AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE" not in call["env"]
        assert call["env"]["PYTHONPATH"].split(os.pathsep)[0] == str(aiter_root)
    assert str(aiter_root / "csrc" / "ck_gemm_a4w4_blockscale") in a4w4_call["env"]["PYTHONPATH"]
    assert str(aiter_root / "csrc" / "ck_gemm_a8w8_bpreshuffle") in fp8_call["env"]["PYTHONPATH"]


def test_lane_tables_pinned_by_the_user_are_not_replaced(tmp_path, monkeypatch):
    monkeypatch.setenv("AITER_CONFIG_GEMM_BF16", "/user/bf16_tuned.csv")
    aiter_root = _aiter_root(tmp_path).resolve()
    spec = _spec(tmp_path.resolve(), aiter_root)
    log = _write(tmp_path / "server.log", SERVER_LOG)
    calls: list[dict] = []

    with patch(
        "quark.experimental.torch.quant_perf.perfopt.aiter_gemm.subprocess.Popen",
        side_effect=_fake_tuners(calls),
    ):
        result = run_aiter_gemm_tuning(spec, tmp_path / "run", log_paths=[log])

    assert (result["lanes"][0]["status"], result["lanes"][0]["reason"]) == (
        "skipped",
        "explicit_env_conflict:AITER_CONFIG_GEMM_BF16",
    )
    assert [candidate["name"] for candidate in result["candidates"]] == [
        "aiter_vendor_gemm:a4w4",
        "aiter_vendor_gemm:a8w8_bpreshuffle",
    ]
    assert not any("AITER_CONFIG_GEMM_BF16" in candidate["runtime_env"] for candidate in result["candidates"])
    assert not any(call["command"][1].endswith("gemm_tuner.py") for call in calls)


def test_fp8_lane_tunes_flydsl_only_and_keeps_rows_that_beat_the_default_kernels(tmp_path):
    aiter_root = _aiter_root(tmp_path).resolve()
    spec = _spec(tmp_path.resolve(), aiter_root)
    log = _write(tmp_path / "server.log", "\n".join(SERVER_LOG.splitlines()[5:]) + "\n")
    calls: list[dict] = []

    with patch(
        "quark.experimental.torch.quant_perf.perfopt.aiter_gemm.subprocess.Popen",
        side_effect=_fake_tuners(calls),
    ):
        result = run_aiter_gemm_tuning(spec, tmp_path / "run", log_paths=[log])

    [candidate] = result["candidates"]
    assert candidate["name"] == "aiter_vendor_gemm:a8w8_bpreshuffle"
    fp8_lane = result["lanes"][2]
    assert (fp8_lane["status"], fp8_lane["tuned_count"], fp8_lane["not_faster_than_default_rows"]) == (
        "candidate",
        1,
        2,
    )
    [call] = calls
    command = call["command"]
    assert command[command.index("--libtype") + 1] == "flydsl"
    assert command[command.index("--mp") + 1] == "3"
    assert not {"--compare", "--run_config", "--update_improved", "--all"} & set(command)
    wrapper = Path(command[1]).read_text()
    assert "tuner.run_config(args)" in wrapper
    assert repr(str(tmp_path.resolve() / "run" / "lanes" / "a8w8_bpreshuffle" / "default_kernels.json")) in wrapper
    compile(wrapper, command[1], "exec")


def test_fp8_wrapper_exposes_its_args_to_the_aiter_tuner_module(tmp_path):
    aiter_root = _aiter_root(tmp_path).resolve()
    spec = _spec(tmp_path.resolve(), aiter_root)
    log = _write(tmp_path / "server.log", "\n".join(SERVER_LOG.splitlines()[5:]) + "\n")
    calls: list[dict] = []
    with patch(
        "quark.experimental.torch.quant_perf.perfopt.aiter_gemm.subprocess.Popen",
        side_effect=_fake_tuners(calls),
    ):
        run_aiter_gemm_tuning(spec, tmp_path / "run", log_paths=[log])
    [call] = calls
    fake_module = _write(tmp_path / "fake_aiter" / "gemm_a8w8_bpreshuffle_tune.py", FAKE_FP8_TUNE_MODULE)
    tasks = tmp_path / "tasks.json"

    subprocess.run(
        [sys.executable, call["command"][1], "-o", str(tasks)],
        env={**os.environ, "PYTHONPATH": str(fake_module.parent)},
        check=True,
        capture_output=True,
        timeout=60,
    )

    assert json.loads(tasks.read_text()) == {"num_warmup": 5}


def test_fp8_rows_are_not_kept_without_default_kernel_timings(tmp_path):
    aiter_root = _aiter_root(tmp_path)
    spec = _spec(tmp_path, aiter_root)
    log = _write(tmp_path / "server.log", "\n".join(SERVER_LOG.splitlines()[5:]) + "\n")

    with patch(
        "quark.experimental.torch.quant_perf.perfopt.aiter_gemm.subprocess.Popen",
        side_effect=_fake_tuners([], fp8_default_timings=None),
    ):
        result = run_aiter_gemm_tuning(spec, tmp_path / "run", log_paths=[log])

    assert result["status"] == "no_improvement"
    assert result["candidates"] == []
    assert result["lanes"][2]["not_faster_than_default_rows"] == 3


def test_int8_asm_lookups_are_not_tuned_as_fp8_bpreshuffle_shapes(tmp_path):
    log = _write(
        tmp_path / "server.log",
        "[aiter] shape is M:16, N:2176, K:7168, q_dtype_w:torch.int8, not found tuned config in "
        "/tmp/aiter_configs/a8w8_bpreshuffle_tuned_gemm.csv, will use default config!\n",
    )

    assert collect_untuned_shapes([log])["a8w8_bpreshuffle"] == []


def test_a4w4_lane_is_gfx950_only_and_missing_shapes_skip(tmp_path):
    aiter_root = _aiter_root(tmp_path)
    spec = _spec(tmp_path, aiter_root, gpu_type="mi300x", gpu_arch="MI300X")
    log = _write(tmp_path / "server.log", SERVER_LOG.splitlines()[3] + "\n")

    with patch("quark.experimental.torch.quant_perf.perfopt.aiter_gemm.subprocess.Popen") as popen:
        result = run_aiter_gemm_tuning(spec, tmp_path / "run", log_paths=[log])

    popen.assert_not_called()
    assert result["status"] == "skipped"
    assert [(row["lane"], row["reason"]) for row in result["lanes"]] == [
        ("aiter_bf16", "no_untuned_shapes"),
        ("aiter_a4w4", "unsupported_gpu_type"),
        ("aiter_a8w8_bpreshuffle", "no_untuned_shapes"),
    ]


def test_tuner_timeout_kills_the_tuner_process_group_and_is_retryable(tmp_path):
    aiter_root = _aiter_root(tmp_path)
    spec = _spec(tmp_path, aiter_root)
    log = _write(tmp_path / "server.log", SERVER_LOG.splitlines()[0] + "\n")
    process = _finished_process()
    process.wait.side_effect = [subprocess.TimeoutExpired(["tuner"], 1), -9]

    with (
        patch("quark.experimental.torch.quant_perf.perfopt.aiter_gemm.subprocess.Popen", return_value=process),
        patch("quark.experimental.torch.quant_perf.perfopt.aiter_gemm.os.killpg") as killpg,
    ):
        result = run_aiter_gemm_tuning(spec, tmp_path / "run", log_paths=[log])

    killpg.assert_called_once_with(4321, signal.SIGKILL)
    assert result["status"] == "failed"
    assert result["retryable"] is True
    assert result["candidates"] == []


def test_unreadable_tuned_table_fails_only_that_lane(tmp_path):
    aiter_root = _aiter_root(tmp_path)
    spec = _spec(tmp_path, aiter_root)
    log = _write(tmp_path / "server.log", SERVER_LOG.splitlines()[0] + "\n")

    def popen(command, **kwargs):
        Path(command[command.index("--tuned_file") + 1]).write_bytes(b"\xff\xfe\x00")
        return _finished_process()

    with patch("quark.experimental.torch.quant_perf.perfopt.aiter_gemm.subprocess.Popen", side_effect=popen):
        result = run_aiter_gemm_tuning(spec, tmp_path / "run", log_paths=[log])

    assert result["status"] == "failed"
    assert result["lanes"][0]["reason"].startswith("unreadable tuned table")
    assert result["lanes"][0]["retryable"] is False


def test_shapes_over_the_lane_limit_are_counted_in_numeric_order(tmp_path):
    aiter_root = _aiter_root(tmp_path)
    spec = _spec(tmp_path, aiter_root)
    line = (
        "[aiter] shape is M:1, N:{n}, K:7168 dtype='torch.bfloat16' otype='torch.bfloat16' bias=False, "
        "scaleAB=False, bpreshuffle=False, not found tuned config in /tmp/bf16_tuned_gemm.csv, will use default config!\n"
    )
    log = _write(tmp_path / "server.log", "".join(line.format(n=128 * index) for index in range(1, 101)))

    with patch(
        "quark.experimental.torch.quant_perf.perfopt.aiter_gemm.subprocess.Popen",
        return_value=_finished_process(),
    ):
        result = run_aiter_gemm_tuning(spec, tmp_path / "run", log_paths=[log])

    bf16_lane = result["lanes"][0]
    assert bf16_lane["observed_count"] == 100
    assert bf16_lane["shape_count"] == 96
    assert bf16_lane["truncated_count"] == 4
    assert [row["N"] for row in bf16_lane["shapes"]] == [str(128 * index) for index in range(1, 97)]


def test_aiter_result_is_rerun_after_a_tuner_upgrade():
    current = {
        "status": "candidate",
        "backend": "aiter+forge",
        "capability_version": VENDOR_TUNER_CAPABILITY_VERSION,
        "tuner_version": AITER_GEMM_TUNER_VERSION,
    }

    assert not vendor_result_needs_run(current)
    assert vendor_result_needs_run({**current, "tuner_version": AITER_GEMM_TUNER_VERSION - 1})


def test_vendor_tuning_runs_without_trace_selected_vendor_gemms(tmp_path):
    spec = _spec(tmp_path, tmp_path)
    Path(spec.session_dir).mkdir(parents=True)
    ckpt = Checkpoint.fresh(spec)
    cached = {"name": "forge_vendor_gemm", "runtime_env": {"AITER_CONFIG_GEMM_A4W4": "/tmp/cached.csv"}}
    ckpt.state["vendor_gemm_tuning"] = {"status": "candidate", "candidates": [cached], "capability_version": 4}
    fresh = {"name": "aiter_vendor_gemm:bf16", "runtime_env": {"AITER_CONFIG_GEMM_BF16": "/tmp/fresh.csv"}}

    with patch(
        "quark.experimental.torch.quant_perf.perfopt.vendor_gemm.run_vendor_gemm_tuning",
        return_value={"status": "candidate", "backend": "aiter+forge", "candidates": [fresh]},
    ) as run:
        candidates = OptimizationService._tune_vendor_gemm_candidates([], spec, ckpt)

    assert run.call_args.args[0] == []
    assert candidates == [fresh]
    assert ckpt.state["vendor_gemm_tuning"]["attempts"][-1]["status"] == "candidate"
