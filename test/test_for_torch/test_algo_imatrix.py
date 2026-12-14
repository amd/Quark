#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for `imatrix` (collection) and `imatrix_apply`, mostly through `ModelQuantizer` on a tiny decoder stack."""

from __future__ import annotations

import functools
import json
import os
import struct
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from quark.common.algorithm import EveryArchitecture
from quark.torch import LLMTemplate, ModelQuantizer
from quark.torch.algorithm.imatrix import ImatrixApplyConfig, ImatrixConfig
from quark.torch.algorithm.imatrix.apply import ImatrixApplyProcessor, _weighted_observers, enable_weighted_observers
from quark.torch.algorithm.imatrix.collector import ImatrixCollector, ImatrixProcessor
from quark.torch.algorithm.imatrix.io import (
    FORMAT_METADATA_KEY,
    export_llamacpp_imatrix,
    llamacpp_entry,
    load_imatrix,
    load_module_imatrix,
    save_imatrix,
)
from quark.torch.kernel.hw_emulation.gguf_formats import get_gguf_format
from quark.torch.quantization import QConfig, QLayerConfig
from quark.torch.quantization.api import _rank_imatrix_scales_at_deployed_global_scales
from quark.torch.quantization.config.config import (
    AmdFP4Spec,
    FP4PerGroupSpec,
    FP8E4M3PerTensorSpec,
    FP8E5M2PerTensorSpec,
    GgufSpec,
    Int4PerGroupSpec,
    OCP_MXFP4Spec,
    ProgressiveSpec,
    QTensorConfig,
    ScaleQuantSpec,
    Uint4PerGroupSpec,
    _load_quant_algo_config_from_dict,
)
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.inverse_quantizer import InverseWeightQuantizer
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.observer import (
    GgufObserver,
    PerBlockMXWeightedObserver,
    PerGroupMinMaxObserver,
    PerGroupWeightedObserver,
)
from quark.torch.quantization.post_calibration import realign_first_stage_block_scales_after_calibration

pytest.importorskip("safetensors")

from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

HIDDEN, INTERMEDIATE, LAYERS = 64, 128, 2
LINEARS = [f"model.layers.{i}.{proj}" for i in range(LAYERS) for proj in ("gate_proj", "up_proj", "down_proj")]


@pytest.fixture(autouse=True)
def _restore_the_global_rng() -> Iterator[None]:
    """Seed what a test builds without leaving the global RNG seeded for the next one.

    Every model here seeds in its ``__init__``, as do `_batches` and `_imatrix_file`, so a test that
    fails part way through would otherwise hand the rest of the session its seed; `test/conftest.py`
    only empties the GPU cache. `torch.manual_seed` seeds the accelerator's generators too, so they
    are forked as well -- `devices=[]` would restore the CPU one alone.
    """
    devices = range(torch.cuda.device_count()) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        yield


class Layer(nn.Module):
    """`gate_proj` and `up_proj` share their input; `down_proj`, like a routed MoE expert, sees half of the tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.up_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE, HIDDEN, bias=False)

    def forward(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        h = (nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)).reshape(-1, INTERMEDIATE)
        routed = self.down_proj(h[: h.shape[0] // 2])
        return x + torch.cat([routed, routed.new_zeros(h.shape[0] - routed.shape[0], HIDDEN)]).reshape(x.shape)


class Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(Layer() for _ in range(LAYERS))

    @property
    def device(self) -> torch.device:
        # `nn.Module` has no `.device`; `get_device_map` reads it.
        return next(self.parameters()).device

    def forward(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        for layer in self.model.layers:
            x = layer(x)
        return x


def _batches() -> list[torch.Tensor]:
    """Layer batches of 8 and 24 tokens: with `min_rows=16` the first is dropped whole, and `down_proj` keeps the
    12 rows it gets of the second."""
    torch.manual_seed(7)
    return [torch.randn(1, 8, HIDDEN), torch.randn(2, 12, HIDDEN)]


def _uint4(ch_axis: int = -1) -> QTensorConfig:
    return Uint4PerGroupSpec(ch_axis=ch_axis, group_size=32, symmetric=False, is_dynamic=False).to_quantization_spec()


def _fp8_to_int4() -> list[QTensorConfig]:
    return ProgressiveSpec(
        first_stage=FP8E4M3PerTensorSpec(observer_method="min_max", is_dynamic=False),
        second_stage=Int4PerGroupSpec(ch_axis=-1, group_size=32, is_dynamic=False),
    ).to_quantization_spec()


def _mxfp4(is_dynamic: bool = False) -> QTensorConfig:
    return OCP_MXFP4Spec(ch_axis=-1, is_dynamic=is_dynamic).to_quantization_spec()


def _nvfp4(second_stage: Any = FP8E4M3PerTensorSpec, scale_format: str = "float32") -> list[QTensorConfig]:
    return ScaleQuantSpec(
        first_stage=FP4PerGroupSpec(
            ch_axis=-1, group_size=16, is_dynamic=False, scale_type="float32", scale_format=scale_format
        ),
        second_stage=second_stage(observer_method="min_max", is_dynamic=False, scale_type="float32"),
    ).to_quantization_spec()


def _quantize(algos: list[Any], weight: Any = None) -> nn.Module:
    config = QConfig(global_quant_config=QLayerConfig(weight=weight or _uint4()), algo_config=algos)
    return ModelQuantizer(config).quantize_model(Tiny().eval(), DataLoader(_batches(), batch_size=None))


def _scales(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: model.get_submodule(name)._weight_quantizer.scale for name in LINEARS}


def _imatrix_file(tmp_path: Path, drop: str | None = None) -> str:
    """A synthetic imatrix with per-channel structure worth weighting, for every linear but `drop`."""
    torch.manual_seed(11)
    path = str(tmp_path / "imatrix.safetensors")
    widths = {name: INTERMEDIATE if name.endswith("down_proj") else HIDDEN for name in LINEARS if name != drop}
    save_imatrix(path, {name: torch.exp(torch.randn(width) * 1.5) for name, width in widths.items()})
    return path


def test_collector_statistic_and_min_rows() -> None:
    """``E[x^2]`` per input channel over all rows; `min_rows` applies to the decoder layer's batch, so a routed
    expert's few rows count whenever its layer's batch does."""
    collector = ImatrixCollector(min_rows=16)
    a, b = torch.randn(2, 8, 4), torch.randn(4, 4)
    collector.accumulate("m", a, batch_rows=16)
    collector.accumulate("m", b, batch_rows=16)
    collector.accumulate("m", torch.randn(20, 4), batch_rows=8)
    collector.accumulate("unrouted", torch.empty(0, 4), batch_rows=16)

    assert collector.counts == {"m": 20}
    assert collector.skipped_rows == 20
    torch.testing.assert_close(collector.mean_square()["m"], torch.cat([a.reshape(-1, 4), b]).pow(2).mean(0))


@pytest.mark.parametrize(
    "make_spec",
    [_uint4, functools.partial(_uint4, ch_axis=0), _fp8_to_int4, _nvfp4],
    ids=["uint4", "uint4-ch_axis-0", "fp8-to-int4", "nvfp4"],
)
def test_collect_and_apply(tmp_path: Path, make_spec: Callable[[], Any]) -> None:
    """`[imatrix, imatrix_apply]` writes the layer-batch ``E[x^2]`` of each quantized linear and weights its
    (int4 or fp4 stage's) observer with its own entry; `[imatrix]` alone quantizes bit-identically to no algorithm.
    nvfp4 is the regression case of its post-calibration realignment discarding the searched scale."""
    path = str(tmp_path / "imatrix.safetensors")
    collector = ImatrixConfig(model_decoder_layers="model.layers", output_path=path)
    plain = _quantize([], make_spec()).state_dict()
    collected = _quantize([collector], make_spec()).state_dict()
    model = _quantize([collector, ImatrixApplyConfig(imatrix_path=path, require_all=True)], make_spec())

    seen = {}
    reference = Tiny()
    for name in LINEARS:
        reference.get_submodule(name).register_forward_hook(
            lambda _m, args, _out, name=name: seen.update({name: args[0].reshape(-1, args[0].shape[-1])})
        )
    with torch.no_grad():
        reference(_batches()[1])
    written = load_imatrix(path)
    with safe_open(path, framework="pt") as f:  # type: ignore[no-untyped-call]
        meta = f.metadata()
    assert meta[FORMAT_METADATA_KEY] == "1"
    assert json.loads(meta["quark_imatrix_counts"]) == {n: 12 if n.endswith("down_proj") else 24 for n in LINEARS}
    assert set(written) == set(LINEARS)
    for name in LINEARS:
        torch.testing.assert_close(written[name], seen[name].pow(2).mean(0))
        [observer] = _weighted_observers(model.get_submodule(name))
        assert torch.equal(observer.importance, written[name])

    assert all(torch.equal(plain[key], collected[key]) for key in plain)
    weighted = model.state_dict()
    changed = {key.split("._weight_quantizer")[0] for key in plain if not torch.equal(plain[key], weighted[key])}
    assert changed == set(LINEARS)


_QUANT_LINEAR_INIT = QuantLinear.__init__


class _Third(InverseWeightQuantizer):
    """A pre-quantized source storing 3x the weight: the fp4 search cannot tell a power of two apart."""

    def dequantize(self, quantized_weight: torch.Tensor) -> torch.Tensor:
        return quantized_weight / 3


def _prequantized_init(self: QuantLinear, *args: Any, **kwargs: Any) -> None:
    _QUANT_LINEAR_INIT(self, *args, **kwargs)
    self._weight_quantizer_inv = _Third()


@pytest.mark.parametrize(
    ("shared_scale_groups", "source"),
    [(None, "float32"), ([], "float32"), (None, "prequantized"), (None, "bfloat16")],
    ids=["shared", "unshared", "shared-prequantized", "shared-bf16-scale-stage"],
)
def test_nvfp4_template_is_never_worse_than_the_rule(tmp_path: Path, shared_scale_groups: Any, source: str) -> None:
    """The nvfp4 template shares the global scale of gate/up, and a bf16 scale stage rounds it: the block scales are
    searched at the deployed global scale, not at the layer's own, so no block's weighted error exceeds the rule's.
    A pre-quantized source is searched on the dequantized weight its observer saw."""
    path = _imatrix_file(tmp_path)
    importance = load_imatrix(path)
    errors = []
    for algos in ([], [ImatrixApplyConfig(imatrix_path=path, require_all=True)]):
        config = LLMTemplate.get("llama").get_config(scheme="nvfp4", shared_scale_groups=shared_scale_groups)
        config.algo_config = algos
        dtype = torch.bfloat16 if source == "bfloat16" else torch.float32
        codes = 3 if source == "prequantized" else 1
        if source == "bfloat16":
            config.global_quant_config.weight[1].scale_type = None  # the model's dtype
        model = Tiny().to(dtype).eval()
        with torch.no_grad():
            for linear in model.modules():
                if isinstance(linear, nn.Linear):
                    linear.weight.mul_(codes)
        with patch.object(QuantLinear, "__init__", _prequantized_init if codes == 3 else _QUANT_LINEAR_INIT):
            batches = [batch.to(dtype) for batch in _batches()]
            model = ModelQuantizer(config).quantize_model(model, DataLoader(batches, batch_size=None))
        with torch.no_grad():
            modules = {name: model.get_submodule(name) for name in LINEARS}
            # The weight is fake-quantized in float32: bf16 would round the dequantized weight, which fp4 kernels do not.
            residuals = {
                name: m._weight_quantizer(m.weight.float() / codes) - m.weight.float() / codes
                for name, m in modules.items()
            }
        errors.append({n: (r * r * importance[n]).reshape(r.shape[0], -1, 16).sum(-1) for n, r in residuals.items()})
        gate_up = [modules[f"model.layers.0.{proj}"]._weight_quantizer[1].scale for proj in ("gate_proj", "up_proj")]
        assert torch.equal(*gate_up) is (shared_scale_groups is None)
    plain, weighted = errors
    assert all((weighted[name] <= plain[name] * (1 + 1e-6)).all() for name in LINEARS)
    assert all(not torch.equal(weighted[name], plain[name]) for name in LINEARS)


@pytest.mark.parametrize(
    "make_spec",
    [_nvfp4, _mxfp4, lambda: AmdFP4Spec(ch_axis=-1, group_size=16, is_dynamic=False).to_quantization_spec()],
    ids=["nvfp4", "mxfp4", "amdfp4"],
)
def test_fp4_observer_keeps_amax_and_a_bf16_ratio(tmp_path: Path, make_spec: Callable[[], Any]) -> None:
    """After calibration a weighted fp4 observer keeps per block only `amax` and the bf16 ratio its scale is rebuilt
    from, and its quantizer the rule's scale and zero point dtypes (bf16 for amdfp4 on a bf16 model)."""
    path = _imatrix_file(tmp_path)
    models = []
    for algos in ([], [ImatrixApplyConfig(imatrix_path=path, require_all=True)]):
        config = QConfig(global_quant_config=QLayerConfig(weight=make_spec()), algo_config=[*algos])
        models.append(ModelQuantizer(config).quantize_model(Tiny().to(torch.bfloat16).eval()))
    plain, weighted = models
    for name in LINEARS:
        [observer] = _weighted_observers(weighted.get_submodule(name))
        per_block = {k: v.dtype for k, v in vars(observer).items() if getattr(v, "shape", None) == observer.amax.shape}
        assert per_block == {"amax": torch.bfloat16, "searched_ratio": torch.bfloat16}
        stock, searched = ({k: v.dtype for k, v in m.get_submodule(name).named_buffers()} for m in (plain, weighted))
        assert searched == stock


def test_offloaded_weight_is_reranked_from_its_hook(tmp_path: Path) -> None:
    """The nvfp4 template shares gate/up's global scale, so their block scales are re-ranked at it after calibration.
    An accelerate-offloaded weight is on meta and is read from its hook, as calibration reads it: its scales are those
    of the weight in memory, not the rule's."""
    hooks = pytest.importorskip("accelerate.hooks")
    config = LLMTemplate.get("llama").get_config(scheme="nvfp4")
    config.algo_config = [ImatrixApplyConfig(imatrix_path=_imatrix_file(tmp_path), require_all=True)]
    model = ModelQuantizer(config).quantize_model(Tiny().eval(), DataLoader(_batches(), batch_size=None))
    modules = {name: model.get_submodule(name) for name in LINEARS}
    in_memory = {name: m._weight_quantizer[0].scale.clone() for name, m in modules.items()}
    for m in modules.values():  # back to the search at the layer's own global scale, then offload the weight
        _weighted_observers(m)[0](m.weight)
        hooks.add_hook_to_module(m, hooks.AlignDevicesHook(execution_device=torch.device("cpu"), offload=True))
    stale = [n for n, m in modules.items() if not _weighted_observers(m)[0].is_ranked_at(m._weight_quantizer[1].scale)]
    _rank_imatrix_scales_at_deployed_global_scales(model, None)
    realign_first_stage_block_scales_after_calibration(model)
    assert stale and all(m.weight.is_meta for m in modules.values())
    assert all(torch.equal(m._weight_quantizer[0].scale, in_memory[name]) for name, m in modules.items())


def test_collect_and_apply_to_gguf(tmp_path: Path) -> None:
    """A GGUF weight needs no observer swap: `imatrix_apply` sets the imatrix entry on its `GgufObserver`, and the
    block search of the kernel is weighted by it."""
    path = str(tmp_path / "imatrix.safetensors")
    spec = GgufSpec(dtype=Dtype.gguf_iq4_nl).to_quantization_spec()
    collector = ImatrixConfig(model_decoder_layers="model.layers", output_path=path)
    model = _quantize([collector, ImatrixApplyConfig(imatrix_path=path, require_all=True)], spec)

    written = load_imatrix(path)
    fmt = get_gguf_format("iq4_nl")
    for name in LINEARS:
        module = model.get_submodule(name)
        [observer] = _weighted_observers(module)
        assert isinstance(observer, GgufObserver)
        assert torch.equal(observer.importance, written[name])
        weight = module.weight.data
        expected = fmt.dequantize(fmt.quantize(weight, written[name])).reshape(weight.shape)
        assert torch.equal(module._weight_quantizer(weight), expected)
        assert not torch.equal(expected, fmt.dequantize(fmt.quantize(weight)).reshape(weight.shape))


def test_module_missing_from_the_file(tmp_path: Path) -> None:
    """With `require_all` a module the imatrix misses is an error; without, only that module stays unweighted."""
    dropped = LINEARS[-1]
    path = _imatrix_file(tmp_path, drop=dropped)
    with pytest.raises(RuntimeError, match="covers 5 of 6"):
        _quantize([ImatrixApplyConfig(imatrix_path=path, require_all=True)])

    weighted, plain = _scales(_quantize([ImatrixApplyConfig(imatrix_path=path)])), _scales(_quantize([]))
    assert {name for name in LINEARS if not torch.equal(weighted[name], plain[name])} == set(LINEARS) - {dropped}


@pytest.mark.parametrize(
    ("case", "error", "match"),
    [
        ("future_format", ValueError, "format version '2'"),
        ("wrong_width", ValueError, r"has shape \(3,\), but the module has 64 input channels"),
        ("other_names", RuntimeError, "weighted modules has an entry"),
    ],
)
def test_unusable_file_is_refused(tmp_path: Path, case: str, error: type[Exception], match: str) -> None:
    path = _imatrix_file(tmp_path)
    entries = load_imatrix(path)
    if case == "future_format":  # a different statistic must not be read as this one
        save_file(entries, path, metadata={FORMAT_METADATA_KEY: "2"})
    elif case == "wrong_width":  # collected on a different model
        save_imatrix(path, {**entries, LINEARS[0]: torch.ones(3)})
    else:  # collected on another wrapper of the model, or not an imatrix: nothing would be weighted
        save_imatrix(path, {f"language_model.{name}": value for name, value in entries.items()})
    with pytest.raises(error, match=match):
        _quantize([ImatrixApplyConfig(imatrix_path=path)])


@pytest.mark.parametrize(
    ("names", "spec", "expected"),
    [
        (["imatrix", "gptq"], _uint4(), PerGroupMinMaxObserver),
        (["imatrix_apply"], _uint4(), PerGroupWeightedObserver),
        (["imatrix_apply"], _mxfp4(), PerBlockMXWeightedObserver),
        # Names match case-insensitively, as the algorithm registry does.
        (["IMATRIX", "Imatrix_Apply"], _uint4(), PerGroupWeightedObserver),
        (["imatrix_apply", "imatrix_apply"], _uint4(), "configured 2 times"),
        (["awq", "imatrix_apply"], _uint4(), "cannot be combined with `awq`"),
        (["imatrix", "imatrix_apply", "gptq"], _uint4(), "cannot be combined with `gptq`"),
        (["Imatrix_Apply", "IMATRIX"], _uint4(), "before the `imatrix` collector"),
        (["awq", "Imatrix"], _uint4(), "collector comes after `awq`"),
        (["imatrix_apply"], FP8E4M3PerTensorSpec(is_dynamic=False).to_quantization_spec(), "no weight config supports"),
        (["imatrix_apply"], _mxfp4(is_dynamic=True), "no weight config supports"),
        # A float32 block scale is searched on e4m3's grid: only as nvfp4's first stage is it realigned to e4m3.
        (["imatrix_apply"], _nvfp4()[0], "no weight config supports"),
        (["imatrix_apply"], _nvfp4(FP8E5M2PerTensorSpec), "no weight config supports"),
        # An e5m3 or e4m3 block scale before an e4m3 scale stage: the search and the realignment use different grids.
        (["imatrix_apply"], _nvfp4(scale_format="e5m3"), "no weight config supports"),
        (["imatrix_apply"], _nvfp4(scale_format="e4m3"), "no weight config supports"),
        # A single-stage e4m3 block scale would be searched off its grid.
        (
            ["imatrix_apply"],
            FP4PerGroupSpec(ch_axis=-1, group_size=16, scale_format="e4m3", is_dynamic=False).to_quantization_spec(),
            "no weight config supports",
        ),
        # GGUF quantizers always create a `GgufObserver`: the spec is accepted and left as is.
        (["imatrix_apply"], GgufSpec(dtype=Dtype.gguf_iq2_s).to_quantization_spec(), None),
    ],
)
def test_enable_weighted_observers(names: list[str], spec: QTensorConfig, expected: type | str | None) -> None:
    """`imatrix_apply` runs once, alone or after the collectors; a collector runs before any other algorithm;
    only a supported stock min/max spec is swapped."""
    config = QConfig(
        global_quant_config=QLayerConfig(weight=spec), algo_config=[SimpleNamespace(name=n) for n in names]
    )
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            enable_weighted_observers(config)
    else:
        enable_weighted_observers(config)
        assert spec.observer_cls is expected


class _ParameterLinear(nn.Module):
    """A linear whose weight is a bare parameter, as an MoE's experts: functional quantization targets it."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(32, 32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(x, self.weight)


@pytest.mark.parametrize("algo", [ImatrixConfig, ImatrixApplyConfig])
@pytest.mark.parametrize("functional", [True, False])
def test_functional_parameter_targets_are_refused(
    monkeypatch: pytest.MonkeyPatch, algo: type, functional: bool
) -> None:
    """With QUARK_ENABLE_FUNCTIONAL_QUANTIZATION=1 a functional parameter target is not a module with a `.weight`:
    refused before any algorithm runs, not left out. A model of modules has none and is unaffected."""
    # Modules import the flag by value: set every copy, as the environment variable does.
    for name, module in list(sys.modules.items()):
        if name.startswith("quark.") and getattr(module, "QUARK_ENABLE_FUNCTIONAL_QUANTIZATION", None) is False:
            monkeypatch.setattr(module, "QUARK_ENABLE_FUNCTIONAL_QUANTIZATION", True)
    quantizer = ModelQuantizer(QConfig(global_quant_config=QLayerConfig(weight=_uint4()), algo_config=[algo()]))

    def reached_algorithms(*args: Any) -> None:
        raise RuntimeError("reached the algorithms")

    monkeypatch.setattr(quantizer, "_apply_advanced_quant_algo", reached_algorithms)
    model = _ParameterLinear() if functional else nn.Sequential(nn.Linear(32, 32))
    error, match = (NotImplementedError, "functional parameter") if functional else (RuntimeError, "reached")
    with pytest.raises(error, match=match):
        quantizer.quantize_model(model.eval())


class _Nested(nn.Module):
    """`Tiny`'s decoder stack at `transformer.h`: a run that works read the path off the model."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.transformer = nn.Module()
        self.transformer.h = nn.ModuleList(Layer() for _ in range(LAYERS))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        for layer in self.transformer.h:
            x = layer(x)
        return x


class _Flat(nn.Module):
    """A model with no `nn.ModuleList`, so there is no decoder stack to find."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        return self.proj(x)


@pytest.mark.parametrize(
    ("processor", "config"), [(ImatrixProcessor, ImatrixConfig), (ImatrixApplyProcessor, ImatrixApplyConfig)]
)
def test_the_preset_answers_for_every_architecture(processor: Any, config: type) -> None:
    """One configuration serves every architecture, built fresh per lookup, so there are no keys to enumerate."""
    presets = processor.presets
    assert isinstance(presets, EveryArchitecture)
    assert type(presets["an architecture no template defines"]) is config
    assert presets["llama"] is not presets["llama"]
    # Empty to `len`, but `QuarkAlgorithm.validate` reads it as a truth value to reject ONNX presets.
    assert list(presets) == [] and len(presets) == 0 and bool(presets)


@pytest.mark.parametrize("model_type", ["llama", "qwen2"])
def test_imatrix_needs_no_configuration_of_its_own(model_type: str) -> None:
    """Both algorithms have a preset for every architecture, so a template gives them without `algo_configs`."""
    config = LLMTemplate.get(model_type).get_config(scheme="uint4_wo_128", algorithm=["imatrix", "imatrix_apply"])
    assert [type(algo) for algo in config.algo_config] == [ImatrixConfig, ImatrixApplyConfig]


def test_collector_infers_the_decoder_layers(tmp_path: Path) -> None:
    """With `model_decoder_layers` unset the collector finds the stack, wherever it is."""
    path = str(tmp_path / "imatrix.safetensors")
    config = QConfig(global_quant_config=QLayerConfig(weight=_uint4()), algo_config=[ImatrixConfig(output_path=path)])
    ModelQuantizer(config).quantize_model(_Nested().eval(), DataLoader(_batches(), batch_size=None))
    with safe_open(path, framework="pt") as f:
        assert sorted(f.keys()) == sorted(name.replace("model.layers", "transformer.h") for name in LINEARS)
        assert f.metadata()["model_decoder_layers"] == "transformer.h"


def test_a_run_does_not_write_to_the_preset_the_next_one_gets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A template resolves its preset once and hands every run that same object, so inferring must not write to it."""
    monkeypatch.chdir(tmp_path)
    first = LLMTemplate.get("llama").get_config(scheme="uint4_wo_32", algorithm=["imatrix"])
    ModelQuantizer(first).quantize_model(_Nested().eval(), DataLoader(_batches(), batch_size=None))
    assert first.algo_config[0].model_decoder_layers == ""

    # The next run gets that same object and must still infer, rather than inherit `transformer.h`.
    second = LLMTemplate.get("llama").get_config(scheme="uint4_wo_32", algorithm=["imatrix"])
    assert second.algo_config[0] is first.algo_config[0]
    ModelQuantizer(second).quantize_model(Tiny().eval(), DataLoader(_batches(), batch_size=None))
    with safe_open("imatrix.safetensors", framework="pt") as f:
        assert f.metadata()["model_decoder_layers"] == "model.layers"


@pytest.mark.parametrize("algorithm", ["awq", "gptq", "rotation"])
def test_a_template_built_directly_still_refuses_a_default_written_for_a_layout(algorithm: str) -> None:
    """Only a default that names no module of the model is taken on a template built directly: llama's AWQ, GPTQ
    or rotation default names llama's modules, which a template built directly for `llama` may not have."""
    template = LLMTemplate(model_type="llama", exclude_layers_name=["lm_head"])
    with pytest.raises(NotImplementedError, match=f"No built-in {algorithm} configuration"):
        template.get_config(scheme="uint4_wo_128", algorithm=[algorithm])


def test_a_template_built_directly_gets_the_presets_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """`LLMTemplate.__init__` seeds every algorithm name with `None`; that must still reach the preset."""
    monkeypatch.setattr(LLMTemplate, "_templates", dict(LLMTemplate._templates))
    LLMTemplate.register_template(
        LLMTemplate(model_type="an_architecture_quark_has_no_template_for", exclude_layers_name=["lm_head"])
    )
    config = LLMTemplate.get("an_architecture_quark_has_no_template_for").get_config(
        scheme="uint4_wo_128", algorithm=["imatrix", "imatrix_apply"]
    )
    assert [type(algo) for algo in config.algo_config] == [ImatrixConfig, ImatrixApplyConfig]


class _Multimodal(nn.Module):
    """A vision tower beside the decoder stack, as `qwen3_vl_moe` has: the language stack is the one to collect."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.model = nn.Module()
        self.model.visual = nn.Module()
        self.model.visual.blocks = nn.ModuleList(Layer() for _ in range(LAYERS))
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(Layer() for _ in range(LAYERS))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        for layer in self.model.language_model.layers:
            x = layer(x)
        return x


def test_collector_prefers_the_language_decoder_over_a_vision_tower(tmp_path: Path) -> None:
    """The shallowest `nn.ModuleList` is the vision tower here, and collecting it would hit no QuantLinear."""
    path = str(tmp_path / "imatrix.safetensors")
    config = QConfig(global_quant_config=QLayerConfig(weight=_uint4()), algo_config=[ImatrixConfig(output_path=path)])
    ModelQuantizer(config).quantize_model(_Multimodal().eval(), DataLoader(_batches(), batch_size=None))
    with safe_open(path, framework="pt") as f:
        names, metadata = sorted(f.keys()), f.metadata()
    assert metadata["model_decoder_layers"] == "model.language_model.layers"
    assert all(name.startswith("model.language_model.layers.") for name in names)


def test_collector_says_so_when_there_is_no_decoder_stack() -> None:
    """A model with no `nn.ModuleList` cannot be inferred from, and the error says what to set."""
    config = QConfig(global_quant_config=QLayerConfig(weight=_uint4()), algo_config=[ImatrixConfig()])
    with pytest.raises(ValueError, match="no `torch.nn.ModuleList`"):
        ModelQuantizer(config).quantize_model(_Flat().eval(), DataLoader(_batches(), batch_size=None))


def test_imatrix_apply_config_keeps_its_positional_arguments() -> None:
    """`model_decoder_layers` comes after `require_all`, so positional calls keep their meaning."""
    config = ImatrixApplyConfig("imatrix_apply", "imatrix.safetensors", True)
    assert config.require_all is True and config.model_decoder_layers == "model.layers"


def test_invalid_order_is_refused_before_anything_runs(tmp_path: Path) -> None:
    """Configs loaded by any spelling of their name are validated before any observer is swapped or file written."""
    path = str(tmp_path / "imatrix.safetensors")
    algos = [
        _load_quant_algo_config_from_dict({"name": "Imatrix_Apply", "imatrix_path": path}),
        _load_quant_algo_config_from_dict(
            {"name": "IMATRIX", "model_decoder_layers": "model.layers", "output_path": path}
        ),
    ]
    spec = _uint4()
    with pytest.raises(ValueError, match="before the `imatrix` collector"):
        _quantize(algos, spec)
    assert spec.observer_cls is PerGroupMinMaxObserver
    assert not os.path.exists(path)


def test_kv_cache_config_is_weighted_after_a_json_round_trip() -> None:
    """K/V projections are quantized with their `kv_cache_quant_config` entry; after a JSON round-trip it no longer
    shares its weight spec with `layer_quant_config`, so it must be swapped itself."""
    config = LLMTemplate.get("llama").get_config(scheme="uint4_wo_32", kv_cache_scheme="fp8")
    config.algo_config = [ImatrixApplyConfig()]
    config = QConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    enable_weighted_observers(config)
    assert set(config.kv_cache_quant_config) == {"*k_proj", "*v_proj"}
    assert all(c.weight.observer_cls is PerGroupWeightedObserver for c in config.kv_cache_quant_config.values())


@pytest.mark.parametrize(
    "algo",
    [ImatrixConfig(model_decoder_layers="model.layers"), ImatrixApplyConfig(name="Imatrix_Apply")],
    ids=["imatrix", "imatrix_apply"],
)
def test_direct_quantize_checkpoint_refuses_imatrix(tmp_path: Path, algo: Any) -> None:
    """The file-to-file flow does not run the imatrix algorithms, so it refuses them instead of ignoring them."""
    config = QConfig(global_quant_config=QLayerConfig(weight=_uint4()), algo_config=[algo])
    with pytest.raises(NotImplementedError, match="not supported by `direct_quantize_checkpoint"):
        ModelQuantizer(config).direct_quantize_checkpoint(str(tmp_path / "model"), str(tmp_path / "out"))


def _write_gguf(path: str, tensors: dict[str, torch.Tensor]) -> None:
    gguf = pytest.importorskip("gguf")

    writer = gguf.GGUFWriter(path, "llama")
    for name, tensor in tensors.items():
        writer.add_tensor(name, tensor.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _write_dat(path: str, entries: dict[str, tuple[int, torch.Tensor]]) -> None:
    """llama.cpp's legacy layout: the entry count, per entry the name, ``ncall`` and values, then a trailer."""
    data = struct.pack("<i", len(entries))
    for name, (ncall, values) in entries.items():
        data += struct.pack("<i", len(name)) + name.encode() + struct.pack("<ii", ncall, values.numel())
        data += values.numpy().tobytes()
    with open(path, "wb") as f:
        f.write(data + struct.pack("<ii", 10, 8) + b"data.txt")  # chunk count and dataset name


def _quantize_llama(algos: list[Any]) -> dict[str, torch.Tensor]:
    transformers = pytest.importorskip("transformers")

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        config = transformers.LlamaConfig(
            vocab_size=128,
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            num_hidden_layers=LAYERS,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        quantizer = ModelQuantizer(QConfig(global_quant_config=QLayerConfig(weight=_uint4()), algo_config=algos))
        model = quantizer.quantize_model(
            transformers.LlamaForCausalLM(config).eval(), DataLoader([torch.randint(0, 128, (2, 16))], batch_size=None)
        )
        return {k: v for k, v in model.state_dict().items() if "_weight_quantizer" in k}


@pytest.mark.parametrize("kind", ["gguf", "dat"])
def test_llamacpp_file_gives_the_quark_file_result(tmp_path: Path, kind: str) -> None:
    """A llama.cpp file quantizes a Llama model bit-identically to the equivalent Quark file: `blk.N.*` maps onto
    decoder layer N, and k_proj and up_proj take their own entry or, without one, that of q_proj and gate_proj."""
    modules = {f"attn_{p}": f"self_attn.{p}_proj" for p in "qkv"} | {"attn_output": "self_attn.o_proj"}
    modules |= {f"ffn_{p}": f"mlp.{p}_proj" for p in ("gate", "up", "down")}
    llamacpp, quark = {}, {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        for i in range(LAYERS):
            for tensor, module in modules.items():
                if i == 0 and tensor in ("attn_k", "ffn_up"):
                    continue
                value = torch.exp(torch.randn(INTERMEDIATE if tensor == "ffn_down" else HIDDEN))
                llamacpp[f"blk.{i}.{tensor}.weight"] = value
                quark[f"model.layers.{i}.{module}"] = value
    quark["model.layers.0.self_attn.k_proj"] = quark["model.layers.0.self_attn.q_proj"].clone()
    quark["model.layers.0.mlp.up_proj"] = quark["model.layers.0.mlp.gate_proj"].clone()
    quark_path, path = str(tmp_path / "imatrix.safetensors"), str(tmp_path / f"imatrix.{kind}")
    save_imatrix(quark_path, quark)
    if kind == "gguf":  # sums and counts as llama.cpp writes them; a power-of-two count keeps the division exact
        count = torch.tensor([[128.0]])
        _write_gguf(
            path,
            {
                **{f"{k}.in_sum2": v[None] * 128 for k, v in llamacpp.items()},
                **{f"{k}.counts": count for k in llamacpp},
            },
        )
    else:  # `ncall * E[x^2]`
        _write_dat(path, {key: (2, value * 2) for key, value in llamacpp.items()})

    from_llamacpp = _quantize_llama([ImatrixApplyConfig(imatrix_path=path)])
    from_quark = _quantize_llama([ImatrixApplyConfig(imatrix_path=quark_path)])
    plain = _quantize_llama([])
    assert all(torch.equal(from_llamacpp[k], from_quark[k]) for k in plain)
    assert {k.split("._weight_quantizer")[0] for k in plain if not torch.equal(plain[k], from_quark[k])} == set(quark)


@pytest.mark.parametrize("kind", ["gguf", "dat"])
def test_llamacpp_fused_experts(tmp_path: Path, kind: str) -> None:
    """A fused `ffn_gate_exps` entry gives gate_proj and up_proj of each expert its own row, by its (two-digit) expert
    number; an expert no token reached (count 0 in GGUF, 1.0 in a `.dat`) gets importance 1, as in llama.cpp."""
    rows = torch.arange(2.0, 14.0)[:, None].expand(12, 4)
    counts = torch.full((12, 1), 8.0)
    counts[1] = 0
    path = str(tmp_path / f"imatrix.{kind}")
    if kind == "gguf":  # (n_expert, width) with a count per expert, as llama.cpp writes it
        _write_gguf(
            path, {"blk.0.ffn_gate_exps.weight.in_sum2": rows * counts, "blk.0.ffn_gate_exps.weight.counts": counts}
        )
    else:  # flat, expert-major
        _write_dat(path, {"blk.0.ffn_gate_exps.weight": (2, torch.where(counts > 0, rows, 1.0).flatten() * 2)})

    imatrix = load_imatrix(path)
    for i in range(12):
        for proj in ("gate_proj", "up_proj"):
            name = f"model.language_model.layers.0.mlp.experts.{i}.{proj}"
            entry = llamacpp_entry(imatrix, name, 4, "model.language_model.layers")
            assert torch.equal(entry, torch.ones(4) if i == 1 else rows[i])
    assert llamacpp_entry(imatrix, "model.layers.0.mlp.experts.12.up_proj", 4, "model.layers") is None  # past the last


def test_corrupt_dat_file_is_refused(tmp_path: Path) -> None:
    """A file that is neither GGUF nor safetensors is read as a legacy `.dat`; an entry with no values is refused."""
    path = str(tmp_path / "imatrix.dat")
    _write_dat(path, {"blk.0.attn_q.weight": (2, torch.ones(0))})
    with pytest.raises(ValueError, match="neither a Quark nor a llama.cpp imatrix"):
        load_imatrix(path)


def test_llamacpp_arithmetic(tmp_path: Path) -> None:
    """llama-quantize's reading: GGUF counts rounded half away from zero, importance 1 where a count is not positive,
    and a `.dat` divided by `ncall` only if it is positive. `prior_count` (Unsloth's) needs GGUF counts."""
    gguf_path, dat_path = str(tmp_path / "imatrix.gguf"), str(tmp_path / "imatrix.dat")
    counts = torch.tensor([[2.5], [3.4], [0.0], [-1.0]])
    _write_gguf(
        gguf_path,
        {"blk.0.ffn_up_exps.weight.in_sum2": torch.full((4, 2), 12.0), "blk.0.ffn_up_exps.weight.counts": counts},
    )
    assert load_imatrix(gguf_path)["blk.0.ffn_up_exps.weight"][:, 0].tolist() == [4, 4, 1, 1]
    assert load_imatrix(gguf_path, prior_count=1)["blk.0.ffn_up_exps.weight"][:3, 0].tolist() == [3.25, 3.25, 13]
    _write_dat(dat_path, {"blk.0.attn_q.weight": (0, torch.full((2,), 5.0))})
    assert load_imatrix(dat_path)["blk.0.attn_q.weight"].tolist() == [5, 5]
    with pytest.raises(ValueError, match="prior_count"):
        load_imatrix(dat_path, prior_count=1)


def test_export_llamacpp_imatrix(tmp_path: Path) -> None:
    """A Quark imatrix exported as llama-imatrix writes it reads back identically by module name, from either file;
    experts are stacked, one no token reached gets count 0 (importance 1), modules with no llama.cpp tensor are
    skipped."""
    gguf = pytest.importorskip("gguf")

    layers = "model.language_model.layers"
    unseen, unseen_last = f"{layers}.0.mlp.experts.1.up_proj", f"{layers}.1.mlp.experts.2.up_proj"
    names = [f"{layers}.0.self_attn.k_proj", f"{layers}.1.mlp.down_proj", f"{layers}.1.mlp.experts.0.up_proj"]
    names += [f"{layers}.0.mlp.experts.{i}.up_proj" for i in (0, 2)] + [f"{layers}.0.linear_attn.out_proj", "lm_head"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        data = {name: torch.rand(8) + 0.5 for name in names}
    quark_path, path = str(tmp_path / "imatrix.safetensors"), str(tmp_path / "imatrix.gguf")
    # A power-of-two count keeps `E[x^2] * count / count` exact in float32.
    save_imatrix(quark_path, data, dict.fromkeys(names, 64), {"model_decoder_layers": layers, "num_batches": "4"})

    assert set(export_llamacpp_imatrix(quark_path, path)) == set(names[-2:])
    reader = gguf.GGUFReader(path)
    assert [k for k in reader.fields if not k.startswith("GGUF.")] == [
        "general.type",
        "imatrix.datasets",
        "imatrix.chunk_count",
        "imatrix.chunk_size",
    ]
    assert reader.fields["imatrix.chunk_size"].contents() == 16
    assert [(t.name, t.data.shape) for t in reader.tensors] == [
        ("blk.0.attn_k.weight.in_sum2", (8,)),
        ("blk.0.attn_k.weight.counts", (1,)),
        ("blk.0.ffn_up_exps.weight.in_sum2", (3, 8)),
        ("blk.0.ffn_up_exps.weight.counts", (3, 1)),
        ("blk.1.ffn_down.weight.in_sum2", (8,)),
        ("blk.1.ffn_down.weight.counts", (1,)),
        ("blk.1.ffn_up_exps.weight.in_sum2", (3, 8)),
        ("blk.1.ffn_up_exps.weight.counts", (3, 1)),
    ]
    widths = dict.fromkeys([*names, unseen, unseen_last], 8)
    expected = {name: data[name] for name in names[:5]} | dict.fromkeys([unseen, unseen_last], torch.ones(8))
    for read, want in (
        (load_module_imatrix(path, widths, layers), expected),
        (load_module_imatrix(quark_path, widths), data),
    ):
        assert read.keys() == want.keys() and all(torch.equal(read[name], want[name]) for name in want)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_export_llamacpp_imatrix_ignores_the_default_dtype(tmp_path: Path, dtype: torch.dtype) -> None:
    """The export writes float32 sums and counts whatever the default dtype: float16 would overflow the sums, float64
    would write F64 tensors."""
    gguf = pytest.importorskip("gguf")
    name, value = "model.layers.0.mlp.down_proj", torch.full((8,), 300.0)
    quark_path, path = str(tmp_path / "imatrix.safetensors"), str(tmp_path / "imatrix.gguf")
    save_imatrix(quark_path, {name: value}, {name: 4096}, {"model_decoder_layers": "model.layers"})
    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        export_llamacpp_imatrix(quark_path, path)
    finally:
        torch.set_default_dtype(default)
    assert {t.tensor_type for t in gguf.GGUFReader(path).tensors} == {gguf.GGMLQuantizationType.F32}
    assert torch.equal(load_imatrix(path)["blk.0.ffn_down.weight"], value)


@pytest.mark.parametrize(
    ("module", "tensor"),
    [
        ("self_attn.qkv_proj", "attn_qkv"),  # Phi-3
        ("mlp.gate_up_proj", "ffn_up"),
        ("self_attn.dense", "attn_output"),  # Phi-2
        ("mlp.fc1", "ffn_up"),
        ("mlp.fc2", "ffn_down"),
        ("mlp.shared_experts.gate_proj", "ffn_gate_shexp"),  # DeepSeek-V3
        ("mlp.shared_experts.up_proj", "ffn_up_shexp"),
        ("mlp.shared_experts.down_proj", "ffn_down_shexp"),
        ("mlp.router", "ffn_gate_inp"),  # GPT-OSS
    ],
)
def test_llamacpp_module_mapping(tmp_path: Path, module: str, tensor: str) -> None:
    """Phi-3, Phi-2, DeepSeek-V3 and GPT-OSS modules map to the tensors llama.cpp's converter writes for them: read
    and exported."""
    pytest.importorskip("gguf")
    name, value = f"model.layers.0.{module}", torch.arange(1.0, 5.0)
    assert torch.equal(llamacpp_entry({f"blk.0.{tensor}.weight": value}, name, 4, "model.layers"), value)
    quark_path, path = str(tmp_path / "imatrix.safetensors"), str(tmp_path / "imatrix.gguf")
    save_imatrix(quark_path, {name: value}, {name: 64}, {"model_decoder_layers": "model.layers"})
    assert export_llamacpp_imatrix(quark_path, path) == []
    assert torch.equal(load_imatrix(path)[f"blk.0.{tensor}.weight"], value)


def test_llamacpp_gpt_oss_expert_gate_up(tmp_path: Path) -> None:
    """GPT-OSS's fused expert `gate_up_proj` is split by llama.cpp into `ffn_gate_exps` and `ffn_up_exps`: it reads
    either and is exported as both."""
    pytest.importorskip("gguf")
    names = [f"model.layers.0.mlp.experts.{i}.gate_up_proj" for i in range(2)]
    values = {name: torch.arange(1.0, 5.0) * (i + 1) for i, name in enumerate(names)}
    rows = torch.stack(list(values.values()))
    for tensor in ("ffn_gate_exps", "ffn_up_exps"):
        assert torch.equal(llamacpp_entry({f"blk.0.{tensor}.weight": rows}, names[1], 4, "model.layers"), rows[1])
    quark_path, path = str(tmp_path / "imatrix.safetensors"), str(tmp_path / "imatrix.gguf")
    save_imatrix(quark_path, values, dict.fromkeys(names, 64), {"model_decoder_layers": "model.layers"})
    assert export_llamacpp_imatrix(quark_path, path) == []
    read = load_imatrix(path)
    assert torch.equal(read["blk.0.ffn_gate_exps.weight"], rows) and torch.equal(read["blk.0.ffn_up_exps.weight"], rows)


def test_export_llamacpp_imatrix_ignores_the_default_device(tmp_path: Path) -> None:
    """The export builds its buffers on the CPU whatever the default device (CUDA, or meta without a GPU)."""
    pytest.importorskip("gguf")
    name, value = "model.layers.0.mlp.down_proj", torch.arange(1.0, 5.0)
    quark_path, path = str(tmp_path / "imatrix.safetensors"), str(tmp_path / "imatrix.gguf")
    save_imatrix(quark_path, {name: value}, {name: 64}, {"model_decoder_layers": "model.layers"})
    with torch.device("cuda" if torch.cuda.is_available() else "meta"):  # restores the default on exit
        export_llamacpp_imatrix(quark_path, path)
    assert torch.equal(load_imatrix(path)["blk.0.ffn_down.weight"], value)


@pytest.mark.parametrize("module", ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"])
def test_llamacpp_gated_deltanet(module: str) -> None:
    """Qwen3.5's linear attention projections take their own entry; out_proj takes none, as llama.cpp's converter
    reorders its input channels."""
    tensors = {"in_proj_qkv": "attn_qkv", "in_proj_z": "attn_gate", "in_proj_a": "ssm_alpha", "in_proj_b": "ssm_beta"}
    imatrix = {f"blk.0.{t}.weight": torch.full((4,), float(i)) for i, t in enumerate([*tensors.values(), "ssm_out"])}
    entry = llamacpp_entry(imatrix, f"model.layers.0.linear_attn.{module}", 4, "model.layers")
    assert entry is None if module == "out_proj" else torch.equal(entry, imatrix[f"blk.0.{tensors[module]}.weight"])
