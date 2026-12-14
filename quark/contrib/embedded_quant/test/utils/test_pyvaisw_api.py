# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the pyvaisw API wrapper (quark.contrib.embedded_quant.utils.pyvaisw_api).

A stub stands in for ``pyvaisw.embedded_quant`` so that every reported API version can be
tested, and so that these tests also run where pyvaisw is not installed.
"""

import inspect
import sys
import types
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import pytest
from packaging.version import Version

from quark.contrib.embedded_quant._pyvaisw import PYVAISW_MISSING_MESSAGE
from quark.contrib.embedded_quant.utils import pyvaisw_api
from quark.contrib.embedded_quant.utils.pyvaisw_api import TargetPyVaiswApiVersion

_MISSING = object()

# Every argument of the 1.0 API, each set to a non-default value.
_BASE_ARGS: dict[str, Any] = {
    "nb_images": 7,
    "data_splitting_ratio": 0.5,
    "training_batch_size": 2,
    "validation_batch_size": 3,
    "nb_epochs": 4,
    "learning_rate": 1e-3,
    "learning_rate_decay": 2.0,
    "quantizer_learning_rate": 1e-4,
    "time_limit": 1.5,
    "early_stopping_patience": 9,
    "early_stopping_min_learning_rate": 1e-9,
    "layer_loss_factor": 0.3,
    "injection_proba": 0.1,
    "injection_factor": 0.2,
    "leaves_mode_float": True,
    "loss_factor_1": 0.4,
    "loss_factor_2": 0.5,
    "loss_factor_3": 0.6,
}

# The arguments added by the 1.1 API, each set to a non-default value.
_LOSS_ARGS: dict[str, Any] = {
    "loss_target_op_types": "conv;linear",
    "loss_scope_pattern": r"^backbone/.*",
    "param_scope_pattern": r"^head/.*",
    "loss_inner_type": "cosine",
    "loss_leaf_type": "relative_l2",
}


@pytest.fixture
def logger(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the module logger (a ScreenLogger does not propagate to caplog)."""
    mock_logger = MagicMock()
    monkeypatch.setattr(pyvaisw_api, "logger", mock_logger)
    return mock_logger


@pytest.fixture
def fake_pyvaisw(monkeypatch: pytest.MonkeyPatch) -> Callable[[Any], types.ModuleType]:
    """Return a function that installs a stub pyvaisw reporting the given API version.

    The cached target version is cleared, and everything is restored after the test.
    """
    monkeypatch.setattr(TargetPyVaiswApiVersion, "_version", None)

    def install(version: Any = _MISSING) -> types.ModuleType:
        package = types.ModuleType("pyvaisw")
        embedded_quant = types.ModuleType("pyvaisw.embedded_quant")
        if version is not _MISSING:
            embedded_quant.__version__ = version  # type: ignore[attr-defined]
        for name in (
            "build_deep_quantization_cfg",
            "run_deep_quantization",
            "parse_input_infos",
            "onnx_to_iriz",
            "iriz_to_onnx",
            "run_iriz_graph",
            "onnx_iriz_equivalence",
            "set_verbose",
        ):
            setattr(embedded_quant, name, MagicMock(name=name))
        package.embedded_quant = embedded_quant  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "pyvaisw", package)
        monkeypatch.setitem(sys.modules, "pyvaisw.embedded_quant", embedded_quant)
        return embedded_quant

    return install


# ─────────────────────────────────────────────────────────────────────────────
# TargetPyVaiswApiVersion
# ─────────────────────────────────────────────────────────────────────────────


class TestGetTargetPyVaiswApiVersion:
    def test_missing_version_means_1_0(self, fake_pyvaisw: Callable[..., Any], logger: MagicMock) -> None:
        fake_pyvaisw()
        assert TargetPyVaiswApiVersion.get_target_pyvaisw_api_version() == Version("1.0")
        logger.warning.assert_called_once()

    def test_same_version_is_used(self, fake_pyvaisw: Callable[..., Any], logger: MagicMock) -> None:
        fake_pyvaisw("1.1")
        assert TargetPyVaiswApiVersion.get_target_pyvaisw_api_version() == Version("1.1")
        logger.info.assert_called_once()
        logger.warning.assert_not_called()

    def test_older_minor_version_lists_missing_features(
        self, fake_pyvaisw: Callable[..., Any], logger: MagicMock
    ) -> None:
        fake_pyvaisw("1.0")
        assert TargetPyVaiswApiVersion.get_target_pyvaisw_api_version() == Version("1.0")
        message = logger.warning.call_args.args[0]
        assert "missing features" in message
        assert "version 1.1" in message
        assert TargetPyVaiswApiVersion._api_tiny_changelog["1.1"] in message

    def test_only_newer_features_are_listed_as_missing(
        self, fake_pyvaisw: Callable[..., Any], logger: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(TargetPyVaiswApiVersion, "_max_pyvaisw_api_version", Version("1.2"))
        monkeypatch.setattr(TargetPyVaiswApiVersion, "_api_tiny_changelog", {"1.1": "feature A", "1.2": "feature B"})
        fake_pyvaisw("1.1")
        assert TargetPyVaiswApiVersion.get_target_pyvaisw_api_version() == Version("1.1")
        message = logger.warning.call_args.args[0]
        assert "feature B" in message
        assert "feature A" not in message

    def test_newer_minor_version_is_capped(self, fake_pyvaisw: Callable[..., Any], logger: MagicMock) -> None:
        fake_pyvaisw("1.2")
        assert TargetPyVaiswApiVersion.get_target_pyvaisw_api_version() == Version("1.1")
        message = logger.warning.call_args.args[0]
        assert "Vaisw API is 1.2" in message

    @pytest.mark.parametrize("version", ["0.9", "2.0"])
    def test_other_major_version_is_rejected(self, fake_pyvaisw: Callable[..., Any], version: str) -> None:
        fake_pyvaisw(version)
        with pytest.raises(AssertionError, match="different major version"):
            TargetPyVaiswApiVersion.get_target_pyvaisw_api_version()


class TestVersionCache:
    def test_version_is_computed_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(TargetPyVaiswApiVersion, "_version", None)
        compute = MagicMock(return_value=Version("1.1"))
        monkeypatch.setattr(TargetPyVaiswApiVersion, "get_target_pyvaisw_api_version", compute)

        assert TargetPyVaiswApiVersion.version() == Version("1.1")
        assert TargetPyVaiswApiVersion.version() == Version("1.1")
        compute.assert_called_once()


# ─────────────────────────────────────────────────────────────────────────────
# build_deep_quantization_cfg
# ─────────────────────────────────────────────────────────────────────────────


class TestBuildDeepQuantizationCfg:
    @pytest.mark.usefixtures("logger")
    def test_api_1_0_passes_the_1_0_arguments(self, fake_pyvaisw: Callable[..., Any]) -> None:
        embedded_quant = fake_pyvaisw("1.0")
        cfg = pyvaisw_api.build_deep_quantization_cfg(**_BASE_ARGS)
        embedded_quant.build_deep_quantization_cfg.assert_called_once_with(**_BASE_ARGS)
        assert cfg is embedded_quant.build_deep_quantization_cfg.return_value

    @pytest.mark.usefixtures("logger")
    def test_api_1_1_also_passes_the_loss_options(self, fake_pyvaisw: Callable[..., Any]) -> None:
        embedded_quant = fake_pyvaisw("1.1")
        cfg = pyvaisw_api.build_deep_quantization_cfg(**_BASE_ARGS, **_LOSS_ARGS)
        embedded_quant.build_deep_quantization_cfg.assert_called_once_with(**_BASE_ARGS, **_LOSS_ARGS)
        assert cfg is embedded_quant.build_deep_quantization_cfg.return_value

    def test_unhandled_version_is_rejected(
        self, fake_pyvaisw: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        embedded_quant = fake_pyvaisw()
        monkeypatch.setattr(TargetPyVaiswApiVersion, "_version", Version("1.5"))
        with pytest.raises(AssertionError, match="not handled"):
            pyvaisw_api.build_deep_quantization_cfg()
        embedded_quant.build_deep_quantization_cfg.assert_not_called()

    @pytest.mark.usefixtures("logger")
    @pytest.mark.parametrize("version", ["1.0", "1.1"])
    def test_arguments_exist_in_installed_pyvaisw(self, fake_pyvaisw: Callable[..., Any], version: str) -> None:
        # The stub accepts anything, so check the forwarded names against the real builder.
        real = pytest.importorskip("pyvaisw.embedded_quant", reason=PYVAISW_MISSING_MESSAGE)
        accepted = inspect.signature(real.build_deep_quantization_cfg).parameters
        if version == "1.1" and "loss_target_op_types" not in accepted:
            pytest.skip("the installed pyvaisw only provides the 1.0 API")

        embedded_quant = fake_pyvaisw(version)
        pyvaisw_api.build_deep_quantization_cfg()
        forwarded = embedded_quant.build_deep_quantization_cfg.call_args.kwargs
        assert set(forwarded) <= set(accepted)


# ─────────────────────────────────────────────────────────────────────────────
# Thin wrappers: run_deep_quantization, parse_input_infos, onnx_to_iriz, iriz_to_onnx,
# run_iriz_graph, onnx_iriz_equivalence, set_verbose
# ─────────────────────────────────────────────────────────────────────────────

_GRAPH = object()
_GRAPH_2 = object()
_CFG = object()
_ITERATOR = iter(())
_MODEL = object()
_INPUT = {"input": object()}
_COMPARISON_FNC = object()

# (wrapper name, call arguments, arguments expected by pyvaisw)
_FORWARDING_CASES = [
    (
        "run_deep_quantization",
        ((_GRAPH, _CFG, _ITERATOR), {"base_working_dir": "/work", "clean_workspace": True}),
        (_GRAPH, _CFG, _ITERATOR, "/work", True),
    ),
    ("run_deep_quantization", ((_GRAPH, _CFG, None), {}), (_GRAPH, _CFG, None, None, False)),
    ("parse_input_infos", ((_MODEL,), {}), (_MODEL,)),
    ("onnx_to_iriz", ((_MODEL,), {}), (_MODEL,)),
    (
        "iriz_to_onnx",
        ((_GRAPH, _INPUT), {"output_path": "/out.onnx", "export_opset": 18, "warn_name_change": False}),
        (_GRAPH, _INPUT, "/out.onnx", 18, False),
    ),
    ("iriz_to_onnx", ((_GRAPH, None), {}), (_GRAPH, None, None, 17, True)),
    ("run_iriz_graph", ((_GRAPH, _INPUT), {}), (_GRAPH, _INPUT)),
    (
        "onnx_iriz_equivalence",
        ((_GRAPH, _GRAPH_2, _INPUT), {"comparison_fnc": _COMPARISON_FNC, "strict": True}),
        (_GRAPH, _GRAPH_2, _INPUT, _COMPARISON_FNC, True),
    ),
    ("onnx_iriz_equivalence", ((_GRAPH, _GRAPH_2, None), {}), (_GRAPH, _GRAPH_2, None, None, False)),
    ("set_verbose", ((False,), {}), (False,)),
    ("set_verbose", ((), {}), (True,)),
]


class TestThinWrappers:
    @pytest.mark.usefixtures("logger")
    @pytest.mark.parametrize("version", ["1.0", "1.1"])
    @pytest.mark.parametrize("name, call, expected", _FORWARDING_CASES)
    def test_forwards_arguments_and_result(
        self,
        fake_pyvaisw: Callable[..., Any],
        version: str,
        name: str,
        call: tuple[tuple[Any, ...], dict[str, Any]],
        expected: tuple[Any, ...],
    ) -> None:
        embedded_quant = fake_pyvaisw(version)
        args, kwargs = call
        result = getattr(pyvaisw_api, name)(*args, **kwargs)
        target = getattr(embedded_quant, name)
        target.assert_called_once_with(*expected)
        if name != "set_verbose":
            assert result is target.return_value

    @pytest.mark.parametrize("version", ["0.9", "1.5"])
    @pytest.mark.parametrize(
        "name, args",
        [
            ("run_deep_quantization", (_GRAPH, _CFG, None)),
            ("parse_input_infos", (_MODEL,)),
            ("onnx_to_iriz", (_MODEL,)),
            ("iriz_to_onnx", (_GRAPH, None)),
            ("run_iriz_graph", (_GRAPH, _INPUT)),
            ("onnx_iriz_equivalence", (_GRAPH, _GRAPH_2, None)),
            ("set_verbose", ()),
        ],
    )
    def test_unhandled_version_is_rejected(
        self,
        fake_pyvaisw: Callable[..., Any],
        monkeypatch: pytest.MonkeyPatch,
        version: str,
        name: str,
        args: tuple[Any, ...],
    ) -> None:
        embedded_quant = fake_pyvaisw()
        monkeypatch.setattr(TargetPyVaiswApiVersion, "_version", Version(version))
        with pytest.raises(AssertionError, match="not handled"):
            getattr(pyvaisw_api, name)(*args)
        getattr(embedded_quant, name).assert_not_called()
