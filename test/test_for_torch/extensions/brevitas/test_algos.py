#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import builtins
import importlib
import inspect
from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import quark.torch.extensions.brevitas.algos as brevitas_algos
import quark.torch.extensions.brevitas.api as brevitas_api
import quark.torch.extensions.brevitas.config as brevitas_config
from quark.common.utils.log import ScreenLogger


def create_dataloader():
    class SimpleDataset(Dataset):
        def __init__(self):
            return

        def __len__(self):
            return 10

        def __getitem__(self, _):
            return torch.randn(1), torch.randn(1)

    return DataLoader(SimpleDataset())


def create_simple_model():
    class SimpleNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.seq = nn.Sequential(nn.Linear(1, 10), nn.ReLU(), nn.Linear(10, 1))

        def forward(self, x):
            return self.seq(x)

    return SimpleNetwork().to("cpu")


def create_quantized_model(calib_loader=None, input_quant=True):
    input_spec = brevitas_config.QTensorConfig() if input_quant else None
    weight_spec = brevitas_config.QTensorConfig()
    global_config = brevitas_config.QLayerConfig(weight=weight_spec, input_tensors=input_spec)
    config = brevitas_config.Config(global_quant_config=global_config, pre_quant_opt_config=[])

    quantizer = brevitas_api.ModelQuantizer(config)
    return quantizer.quantize_model(create_simple_model(), calib_loader)


def test_pre_quant_default_apply():
    pre_quant_opt_config = brevitas_algos.PreQuantOptConfig()
    with pytest.raises(NotImplementedError):
        pre_quant_opt_config.apply(nn.Linear(20, 30), None)


def test_algo_config_default_apply():
    algo_config = brevitas_algos.AlgoConfig()
    with pytest.raises(NotImplementedError):
        algo_config.apply(nn.Linear(20, 30), None)


algos_requiring_calib = [
    brevitas_algos.ActivationEqualization(),
    brevitas_algos.GPFQ(),
    brevitas_algos.GPFA2Q(),
    brevitas_algos.GPTQ(),
    brevitas_algos.CalibrateBatchNorm(),
    brevitas_algos.BiasCorrection(),
]


@pytest.mark.parametrize("algo", algos_requiring_calib)
def test_algo_require_calib(algo):
    with pytest.raises(ValueError):
        algo.apply(nn.Linear(20, 30), None)


# add more algorithms here as more are exposed
algos = [
    brevitas_algos.GPFQ(),
    brevitas_algos.GPFA2Q(),
    brevitas_algos.GPTQ(),
    brevitas_algos.CalibrateBatchNorm(),
    brevitas_algos.BiasCorrection(),
]


@pytest.mark.parametrize("algo", algos)
def test_algos_no_exception(algo):
    quant_model = create_quantized_model()
    algo.apply(quant_model, create_dataloader())


pre_quant = [brevitas_algos.Preprocess(), brevitas_algos.ActivationEqualization()]


@pytest.mark.parametrize("pre_quant", pre_quant)
def test_pre_quant_no_exception(pre_quant):
    quant_model = create_simple_model()
    pre_quant.apply(quant_model, create_dataloader())


def test_calibrate():
    quant_model = create_quantized_model(None, False)
    assert brevitas_algos._calibrate(create_dataloader(), quant_model) is not None


def test_quantize_model_calibrates_when_loader_is_provided(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, torch.nn.Module]] = []
    real_calibrate = brevitas_algos._calibrate

    def _spy(calib_loader: Any, model: torch.nn.Module) -> torch.nn.Module:
        calls.append((calib_loader, model))
        return real_calibrate(calib_loader, model)

    monkeypatch.setattr(brevitas_algos, "_calibrate", _spy)
    loader = create_dataloader()
    quant_model = create_quantized_model(loader, input_quant=False)
    assert len(calls) == 1
    assert calls[0][0] is loader
    assert calls[0][1] is quant_model


class _OldGpfqContext:
    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.num_layers = 0

    def update(self) -> None:
        return

    def __enter__(self) -> "_OldGpfqContext":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


def _apply_with_legacy_gpfq_signature(
    monkeypatch: pytest.MonkeyPatch, algo: brevitas_algos.AlgoConfig, expect_gpfa2q: bool
) -> None:
    """Force the brevitas < 0.12 gpfq_mode branch without calling that removed API."""
    real_signature = inspect.signature

    def _signature(obj: Callable[..., Any]) -> inspect.Signature:
        # apply() inspects the patched callable, whose name is `_gpfq_mode`.
        # The real class ends in **kwargs, so a fake signature is easier than inserting `p`.
        if "gpfq_mode" in getattr(obj, "__name__", ""):
            return inspect.Signature(
                [
                    inspect.Parameter("model", inspect.Parameter.POSITIONAL_OR_KEYWORD),
                    inspect.Parameter("p", inspect.Parameter.KEYWORD_ONLY),
                ]
            )
        return real_signature(obj)

    def _gpfq_mode(model: torch.nn.Module, **kwargs: Any) -> _OldGpfqContext:
        assert kwargs["use_gpfa2q"] is expect_gpfa2q
        assert "p" in kwargs
        return _OldGpfqContext(model)

    monkeypatch.setattr(inspect, "signature", _signature)
    monkeypatch.setattr(brevitas_algos.brevitas.graph.gpfq, "gpfq_mode", _gpfq_mode)
    assert algo.apply(create_quantized_model(None, False), create_dataloader()) is not None


def test_gpfq_legacy_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    _apply_with_legacy_gpfq_signature(monkeypatch, brevitas_algos.GPFQ(), expect_gpfa2q=False)


def test_gpfa2q_legacy_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    _apply_with_legacy_gpfq_signature(monkeypatch, brevitas_algos.GPFA2Q(), expect_gpfa2q=True)


def test_algos_report_missing_brevitas(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__
    warnings: list[str] = []

    def _missing_brevitas(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "brevitas" or name.startswith("brevitas."):
            raise ModuleNotFoundError(name)
        return real_import(name, *args, **kwargs)

    def _record_warning(self: ScreenLogger, msg: str, *args: Any, **kwargs: Any) -> None:
        warnings.append(msg % args if args else msg)

    # reload() builds a new ScreenLogger, so patch the class, not the current instance.
    # Keep the original module dict: reload() replaces class objects, and other tests
    # already hold instances created at collection time.
    snapshot = dict(brevitas_algos.__dict__)
    monkeypatch.setattr(builtins, "__import__", _missing_brevitas)
    monkeypatch.setattr(ScreenLogger, "warning", _record_warning)
    try:
        importlib.reload(brevitas_algos)
        assert "Brevitas is not installed." in warnings
    finally:
        monkeypatch.undo()
        brevitas_algos.__dict__.clear()
        brevitas_algos.__dict__.update(snapshot)
