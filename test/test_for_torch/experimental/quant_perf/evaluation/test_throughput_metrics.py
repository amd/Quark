#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for the pure throughput-metric helpers in eval_utils
(num_prompts_for, throughput_gain). These carry the benchmark-methodology
contract and must stay correct independent of any GPU."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest

from quark.experimental.torch.quant_perf.evaluation.throughput import (
    measure_atom_throughput,
    num_prompts_for,
    throughput_gain,
)
from quark.experimental.torch.quant_perf.runtime.inference import get_backend
from quark.experimental.torch.quant_perf.session.spec import Spec

pytestmark = pytest.mark.usefixtures("isolated_gpu_visibility")


def _atom_spec() -> Spec:
    return Spec(
        model_dir="/models/Kimi-K3",
        base_model="/models/Kimi-K3",
        framework="atom",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=1024,
        osl=128,
        quant_strategy=None,
        skip_quantization=True,
        performance_mode="optimize",
        target_gain=1.01,
        server_extra_args=["-tp 8", "--gpu-memory-utilization 0.93"],
        bench_concurrency=4,
    )


def _benchmark_output(tps: float) -> str:
    return f"Successful requests: 4\nOutput token throughput (tok/s): {tps}\n"


def test_num_prompts_factor_schedule_by_seq_cost():
    # seq_cost <= 1024 -> factor 10
    assert num_prompts_for(64, 512, 512) == 640
    # <= 4096 -> factor 5  (1024+1024=2048)
    assert num_prompts_for(64, 1024, 1024) == 320
    # <= 16384 -> factor 3 (8192+1024=9216, a long prefill scenario)
    assert num_prompts_for(64, 8192, 1024) == 192
    # else -> factor 2 (very long, e.g. 16384+8192)
    assert num_prompts_for(64, 16384, 8192) == 128


def test_num_prompts_never_below_concurrency():
    # boundary exactly 1024 uses factor 10, but the floor still holds generally
    assert num_prompts_for(100, 8192, 1024) >= 100
    assert num_prompts_for(1, 32768, 8192) >= 1


def test_throughput_gain_basic_ratio():
    assert throughput_gain(1159.8, 1059.5) == 1159.8 / 1059.5


def test_throughput_gain_guards_invalid_inputs():
    # a failed/zero measurement must read as "no gain" (0.0), never as success
    assert throughput_gain(0.0, 1000.0) == 0.0
    assert throughput_gain(1000.0, 0.0) == 0.0
    assert throughput_gain(-5.0, 1000.0) == 0.0
    assert throughput_gain(1000.0, -1.0) == 0.0


def test_throughput_gain_below_and_above_one():
    assert throughput_gain(900.0, 1000.0) < 1.0  # regression
    assert throughput_gain(1500.0, 1000.0) == 1.5  # +50%


def test_atom_perfopt_only_throughput_uses_deployed_server():
    spec = _atom_spec()
    handle = MagicMock()
    outputs = [_benchmark_output(100.0), _benchmark_output(102.0)]

    with (
        patch(
            "quark.experimental.torch.quant_perf.landing.atom_adapter.serve",
            return_value=handle,
        ) as serve,
        patch(
            "quark.experimental.torch.quant_perf.evaluation.throughput.subprocess.run",
            side_effect=[subprocess.CompletedProcess(["bench"], 0, stdout, "") for stdout in outputs],
        ) as run,
    ):
        measurement = get_backend("atom").measure(
            spec,
            spec.model_dir,
            num_prompts=4,
            timed_samples=2,
            max_timed_samples=2,
        )

    assert measurement.median_tps == 101.0
    assert run.call_count == 2
    first_command = run.call_args_list[0].args[0]
    assert first_command[first_command.index("--num-warmups") + 1] == "4"
    second_command = run.call_args_list[1].args[0]
    assert second_command[second_command.index("--num-warmups") + 1] == "0"
    server_args = serve.call_args.args[1].expanded_server_args
    assert server_args[server_args.index("--gpu-memory-utilization") + 1] == "0.93"
    handle.stop.assert_called_once()


def test_atom_throughput_discards_cold_samples_until_tail_is_consecutive():
    handle = MagicMock()
    values = [351.55, 705.53, 601.61, 1031.85, 1028.08, 1034.04]
    with (
        patch(
            "quark.experimental.torch.quant_perf.landing.atom_adapter.serve",
            return_value=handle,
        ),
        patch(
            "quark.experimental.torch.quant_perf.evaluation.throughput.subprocess.run",
            side_effect=[subprocess.CompletedProcess(["bench"], 0, _benchmark_output(value), "") for value in values],
        ) as run,
    ):
        measurement = measure_atom_throughput(
            "/models/Kimi-K3",
            _atom_spec(),
            num_prompts=4,
            timed_samples=3,
            max_timed_samples=8,
        )

    assert measurement.stable is True
    assert measurement.samples_tps == (1031.85, 1028.08, 1034.04)
    assert measurement.discarded_samples_tps == (351.55, 705.53, 601.61)
    assert measurement.median_tps == 1031.85
    assert run.call_count == 6
    handle.stop.assert_called_once()


def test_atom_throughput_rejects_low_mad_window_with_one_large_outlier():
    handle = MagicMock()
    values = [433.0, 1031.0, 1034.0]
    with (
        patch(
            "quark.experimental.torch.quant_perf.landing.atom_adapter.serve",
            return_value=handle,
        ),
        patch(
            "quark.experimental.torch.quant_perf.evaluation.throughput.subprocess.run",
            side_effect=[subprocess.CompletedProcess(["bench"], 0, _benchmark_output(value), "") for value in values],
        ),
    ):
        measurement = measure_atom_throughput(
            "/models/Kimi-K3",
            _atom_spec(),
            num_prompts=4,
            timed_samples=3,
            max_timed_samples=3,
        )

    assert measurement.relative_mad < 0.015
    assert measurement.stable is False
    assert measurement.samples_tps == tuple(values)


def test_atom_throughput_defaults_follow_the_performance_policy():
    handle = MagicMock()
    spec = _atom_spec()
    num_prompts = num_prompts_for(spec.bench_concurrency, spec.isl, spec.osl)
    output = f"Successful requests: {num_prompts}\nOutput token throughput (tok/s): {{}}\n"
    with (
        patch(
            "quark.experimental.torch.quant_perf.landing.atom_adapter.serve",
            return_value=handle,
        ),
        patch(
            "quark.experimental.torch.quant_perf.evaluation.throughput.subprocess.run",
            side_effect=[
                subprocess.CompletedProcess(["bench"], 0, output.format(tps), "") for tps in (100.0, 101.0, 100.5)
            ],
        ) as run,
    ):
        measurement = measure_atom_throughput(spec.model_dir, spec)

    assert measurement.stable is True
    assert run.call_count == 3
    first_command = run.call_args_list[0].args[0]
    assert first_command[first_command.index("--num-prompts") + 1] == str(num_prompts)
    assert first_command[first_command.index("--num-warmups") + 1] == str(spec.bench_concurrency)
