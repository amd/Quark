#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Shared helpers for Quant-Perf unit tests."""

from __future__ import annotations

import json
import subprocess
from argparse import Namespace
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import Mock

import pytest


def make_spec(tmp_path: Path, **overrides):
    from quark.experimental.torch.quant_perf.session.spec import Spec

    values = dict(
        model_dir="original",
        base_model="original",
        framework="vllm",
        gpu_type="mi350x",
        gpu_arch="MI350X",
        isl=128,
        osl=128,
        quant_strategy=None,
        session_dir=str(tmp_path),
    )
    return Spec(**{**values, **overrides})


def roofline_search_state(method="profile_roofline", gain=2.0):
    """A faster rejected candidate followed by the accuracy-accepted candidate."""
    metric = "predicted_speedup" if method == "profile_roofline" else "theoretical_speedup"
    result = {
        "roofline_context": dict(gpu_type="mi355x", num_gpus=1, score_batch=64, isl=1024, osl=1024, method=method),
        "all_results": [
            {"config": {"self_attn_mode": "mxfp4"}, "roofline": {"source": method, metric: 4.0}},
            {"config": {"self_attn_mode": "fp8"}, "roofline": {"source": method, metric: gain}},
        ],
    }
    return {"best_candidate": {"self_attn_mode": "fp8"}, "mix_precision_search": {"result": result}}


@pytest.fixture(name="mock_vllm_parser")
def mock_vllm_parser(monkeypatch):
    """Declare exact native-parser inputs/results while exercising Quark's callers."""
    from quark.experimental.torch.mix_precision import vllm_args

    results = {}

    def parse_args(args):
        key = tuple(args)
        assert key in results, f"Undeclared vLLM arguments: {args!r}"
        result = results[key]
        if isinstance(result, Exception):
            raise result
        return Namespace(**result)

    parser = Mock(spec=["parse_args"], parse_args=Mock(side_effect=parse_args))
    monkeypatch.setattr(vllm_args, "_load_vllm_engine_cli_parser", Mock(return_value=parser))
    monkeypatch.setattr(
        vllm_args, "_parse_selected", Mock(side_effect=lambda python, env, args: json.dumps(vars(parse_args(args))))
    )

    def configure(*cases):
        results.update((tuple(args), result) for args, result in cases)
        return parser

    return configure


def run_git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def init_git_repo(
    repo: Path,
    files: Mapping[str, str],
    *,
    message: str = "base",
) -> Path:
    repo.mkdir(parents=True)
    run_git(repo, "init", "-b", "main")
    run_git(repo, "config", "user.email", "test@example.com")
    run_git(repo, "config", "user.name", "Test User")
    for relative_path, content in files.items():
        path = repo / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    run_git(repo, "add", ".")
    run_git(repo, "commit", "-m", message)
    return repo
