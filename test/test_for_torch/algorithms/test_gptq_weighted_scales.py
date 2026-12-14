#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""GPTQ with `importance_weighting=True`: the static group scales chosen by the importance-weighted search."""

import dataclasses
import json
from collections.abc import Iterator

import pytest
import torch
import torch.nn as nn

from quark.common.utils.testing_utils import torch_device
from quark.torch.algorithm.gptq import gptq as gptq_module
from quark.torch.algorithm.gptq.gptq import GPTQ
from quark.torch.quantization import QConfig, QLayerConfig
from quark.torch.quantization.config.config import GPTQConfig, Int3PerGroupSpec, Uint4PerChannelSpec, Uint4PerGroupSpec
from quark.torch.quantization.config.type import ZeroPointType
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase

IN_FEATURES = 512
OUT_FEATURES = 64
GROUP_SIZE = 128


@pytest.fixture(autouse=True)
def _restore_the_random_state() -> Iterator[None]:
    with torch.random.fork_rng():
        yield


def _uint4_spec() -> object:
    return Uint4PerGroupSpec(symmetric=False, ch_axis=1, is_dynamic=False, group_size=GROUP_SIZE).to_quantization_spec()


def _linear(spec: object | None = None) -> nn.Linear:
    torch.manual_seed(0)
    layer = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False)
    layer._weight_quantizer = FakeQuantizeBase.get_fake_quantize(spec or _uint4_spec())
    layer._weight_quantizer.disable_fake_quant()
    return layer.to(torch_device)


def _inputs(n: int = 4096) -> torch.Tensor:
    """Correlated inputs whose channels differ in scale by two orders of magnitude, as LLM activations do."""
    torch.manual_seed(1)
    mix = torch.eye(IN_FEATURES) + 0.2 * torch.randn(IN_FEATURES, IN_FEATURES)
    return ((torch.randn(n, IN_FEATURES) @ mix) * torch.logspace(-1, 1, IN_FEATURES)).to(torch_device)


def _gptq(X: torch.Tensor, spec: object | None, importance_weighting: bool | None) -> tuple[torch.Tensor, torch.Tensor]:
    """GPTQ on a linear quantized with `spec`: the layer-output error and the group scales it used."""
    layer = _linear(spec)
    W = layer.weight.data.clone()
    gptq = GPTQ(layer, "layer")
    gptq.add_batch_quantized(X, X, "layer")
    gptq.quantize(
        blocksize=128,
        percdamp=0.01,
        group_size=layer._weight_quantizer.group_size,
        actorder=False,
        static_groups=True,
        use_cuda_graphs=False,
        graphs={},
        importance_weighting=importance_weighting,
    )
    return (X @ (W - layer.weight.data).T).pow(2).mean(), layer._weight_quantizer.scale


def test_weighted_scales_lower_the_output_error_and_are_off_by_default() -> None:
    """Compares the scales, not the outputs, of separate runs: GPTQ's compensation is not bit-reproducible on a shared
    GPU."""
    assert GPTQConfig().importance_weighting is None
    X = _inputs()
    (default_error, default_scale), (_, off_scale), (on_error, on_scale) = (
        _gptq(X, None, w) for w in (None, False, True)
    )
    assert torch.equal(default_scale, off_scale) and not torch.equal(default_scale, on_scale)
    assert on_error < default_error


def test_a_float_zero_point_spec_is_searched_at_integer_zero_points() -> None:
    """GPTQ stores an integer zero point whatever the spec's `zero_point_type`, so the search ranks its candidates at
    one: a float one would be truncated and could end worse than min/max."""
    spec = dataclasses.replace(_uint4_spec(), zero_point_type=ZeroPointType.float32)
    X = _inputs()
    assert _gptq(X, spec, True)[0] < _gptq(X, spec, None)[0]


def test_skip_reasons() -> None:
    gptq = GPTQ(_linear(), "layer")
    assert gptq.weighted_scales_skip_reason(GROUP_SIZE) is None
    assert "not quantized per group" in gptq.weighted_scales_skip_reason(None)
    assert "not a multiple of the group size" in gptq.weighted_scales_skip_reason(96)
    int3 = _linear(Int3PerGroupSpec(ch_axis=1, group_size=GROUP_SIZE).to_quantization_spec())
    assert "the weight is int3" in GPTQ(int3, "layer").weighted_scales_skip_reason(GROUP_SIZE)
    experts = _linear()
    experts.weight = nn.Parameter(experts.weight.data.repeat(2, 1, 1))
    assert "fused into one weight" in GPTQ(experts, "layer").weighted_scales_skip_reason(GROUP_SIZE)


def test_a_layer_that_keeps_min_max_scales_is_reported_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-channel weights have no group scales to choose: GPTQ quantizes them as usual and says why, once."""
    warnings: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(gptq_module.logger, "warning", lambda message, *_, **kwargs: warnings.append((message, kwargs)))
    _gptq(_inputs(), Uint4PerChannelSpec(ch_axis=0, is_dynamic=False).to_quantization_spec(), True)
    assert [warning for warning in warnings if "importance_weighting" in warning[0]] == [
        (
            "`importance_weighting=True` keeps min/max group scales where the weight is not quantized per group.",
            {"allow_duplicate": False},
        )
    ]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"importance_weighting": "false"}, "must be None, True or False"),
        ({"importance_weighting": True, "static_groups": False}, "static_groups=True"),
    ],
)
def test_invalid_configurations_are_rejected(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        GPTQConfig(**kwargs)


@pytest.mark.parametrize("importance_weighting", [None, True, False])
def test_the_setting_survives_a_json_round_trip(importance_weighting: bool | None) -> None:
    """Unset, it is not written, so that Quark versions without the field still load the configuration."""
    gptq_config = GPTQConfig(importance_weighting=importance_weighting)
    assert ("importance_weighting" in gptq_config.to_dict()) == (importance_weighting is not None)
    config = QConfig(global_quant_config=QLayerConfig(weight=_uint4_spec()), algo_config=[gptq_config])
    loaded = QConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    assert loaded.algo_config[0].importance_weighting is importance_weighting
