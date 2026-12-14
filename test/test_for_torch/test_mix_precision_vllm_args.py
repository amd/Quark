# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Native profiler parsing must preserve explicit fields across worker boundaries."""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from types import ModuleType

import pytest

from quark.experimental.torch.mix_precision import vllm_args


def test_compilation_override_replaces_dotted_arguments_and_defaults():
    request = vllm_args.VllmArgs(
        ["--dtype", "bfloat16", "--compilation_config.mode=3"],
        defaults={"compilation_config": {"obsolete": True}, "seed": 1},
        overrides={"compilation_config": {"mode": 0}},
    )
    assert request.to_cli() == ["--seed", "1", "--dtype", "bfloat16", "--compilation-config", '{"mode": 0}']


@pytest.mark.parametrize(
    "requested,returns_dict",
    [
        ({"max_iterations": 4}, False),
        ({"max_iterations": 0, "torch_profiler_with_stack": True}, False),
        ({"max_iterations": 0, "torch_profiler_with_stack": False}, True),
    ],
)
def test_native_profiler_config_excludes_injected_defaults(monkeypatch, requested, returns_dict):
    @dataclass
    class ProfilerConfig:
        max_iterations: int = 0
        torch_profiler_with_stack: bool = True
        torch_profiler_dump_cuda_time_total: bool = True

    def parse_profiler(value):
        config = ProfilerConfig(**json.loads(value))
        return asdict(config) if returns_dict else config

    class EngineArgs:
        @staticmethod
        def add_cli_args(parser):
            parser.add_argument("--profiler-config", type=parse_profiler)
            return parser

    engine = ModuleType("vllm")
    engine.EngineArgs = EngineArgs
    parser_module = ModuleType("vllm.utils.argparse_utils")
    parser_module.FlexibleArgumentParser = argparse.ArgumentParser
    monkeypatch.setitem(sys.modules, "vllm", engine)
    monkeypatch.setitem(sys.modules, "vllm.utils.argparse_utils", parser_module)
    vllm_args.clear_vllm_args_cache()
    try:
        actual = vllm_args.parse_vllm_args(["--profiler-config", json.dumps(requested)])
        assert actual == {"profiler_config": requested}
        with pytest.raises(ValueError, match="Invalid vLLM engine arguments"):
            vllm_args.parse_vllm_args(["--profiler-config", '{"unknown_option":true}'])
    finally:
        vllm_args.clear_vllm_args_cache()
