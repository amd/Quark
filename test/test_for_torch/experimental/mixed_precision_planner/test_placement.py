#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import argparse

import pytest

from quark.experimental.torch.mixed_precision_planner.placement import add_multi_gpu_argument, resolve_multi_gpu


@pytest.mark.parametrize("multi_gpu", ["auto", "balanced"])
@pytest.mark.parametrize("device", ["cuda", "cuda:0", "cuda:1"])
def test_resolve_multi_gpu_shards_on_a_gpu_device(multi_gpu: str, device: str) -> None:
    assert resolve_multi_gpu(multi_gpu, device) == multi_gpu


@pytest.mark.parametrize("multi_gpu", ["auto", "balanced"])
def test_resolve_multi_gpu_keeps_cpu_loading_on_the_cpu(multi_gpu: str) -> None:
    assert resolve_multi_gpu(multi_gpu, "cpu") is None


@pytest.mark.parametrize(
    ("argv", "default", "expected"),
    [
        ([], "auto", "auto"),
        ([], None, None),
        (["--multi-gpu", "balanced"], "auto", "balanced"),
    ],
)
def test_add_multi_gpu_argument(argv: list[str], default: str | None, expected: str | None) -> None:
    parser = argparse.ArgumentParser()
    add_multi_gpu_argument(parser, default=default)
    assert parser.parse_args(argv).multi_gpu == expected


def test_add_multi_gpu_argument_rejects_unknown_choice() -> None:
    parser = argparse.ArgumentParser()
    add_multi_gpu_argument(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--multi-gpu", "off"])
