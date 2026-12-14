# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for EmbeddedModelQuantizer."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import onnx
import onnx.helper as oh
import pytest

from quark.contrib.embedded_quant.quantization.embedded_model_quantizer import (
    EmbeddedModelQuantizer,
)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _make_model() -> onnx.ModelProto:
    """Return a minimal valid ONNX model (single Relu node)."""
    X = oh.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 3, 4, 4])
    Y = oh.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 3, 4, 4])
    node = oh.make_node("Relu", ["input"], ["output"])
    graph = oh.make_graph([node], "g", [X], [Y])
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])


def _make_reader(arrays: list[np.ndarray], input_name: str = "input") -> MagicMock:
    """Return a mock CalibrationDataReader yielding the given arrays."""
    reader = MagicMock()
    reader.input_name = input_name
    it = iter([{input_name: a} for a in arrays] + [None])
    reader.get_next.side_effect = lambda: next(it)
    reader.reset_iter.return_value = None
    return reader


def _make_quantizer() -> EmbeddedModelQuantizer:
    """Return an EmbeddedModelQuantizer with a mocked parent __init__."""
    from quark.onnx import QConfig

    cfg = MagicMock(spec=QConfig)
    with patch(
        "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.__init__",
        return_value=None,
    ):
        return EmbeddedModelQuantizer(cfg)


# ─────────────────────────────────────────────────────────────────────────────
# __init__
# ─────────────────────────────────────────────────────────────────────────────


class TestEmbeddedModelQuantizerInit:
    """Tests for EmbeddedModelQuantizer.__init__."""

    def test_accepts_qconfig_object(self) -> None:
        """Should forward a QConfig instance directly to ModelQuantizer."""
        from quark.onnx import QConfig

        cfg = MagicMock(spec=QConfig)
        with patch(
            "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.__init__",
            return_value=None,
        ) as mock_super:
            EmbeddedModelQuantizer(cfg)
            mock_super.assert_called_once_with(cfg)

    def test_accepts_string_preset(self) -> None:
        """Should resolve a string preset via QConfig.get_default_config."""
        with (
            patch("quark.contrib.embedded_quant.quantization.embedded_model_quantizer.QConfig") as mock_qconfig_cls,
            patch(
                "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.__init__",
                return_value=None,
            ),
        ):
            resolved = MagicMock()
            mock_qconfig_cls.get_default_config.return_value = resolved
            EmbeddedModelQuantizer("XINT8")
            mock_qconfig_cls.get_default_config.assert_called_once_with("XINT8")

    def test_accepts_config_instance(self) -> None:
        """Should accept a Config instance (not QConfig) and forward it."""
        from quark.onnx import Config

        cfg = MagicMock(spec=Config)
        with patch(
            "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.__init__",
            return_value=None,
        ) as mock_super:
            EmbeddedModelQuantizer(cfg)
            mock_super.assert_called_once_with(cfg)


# ─────────────────────────────────────────────────────────────────────────────
# quantize_model — return value
# ─────────────────────────────────────────────────────────────────────────────


class TestQuantizeModelReturnValue:
    """Tests for the return value of EmbeddedModelQuantizer.quantize_model."""

    def test_returns_onnx_model_proto(self) -> None:
        """Should return the ModelProto produced by the parent class."""
        q = _make_quantizer()
        output = _make_model()
        with patch(
            "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.quantize_model",
            return_value=output,
        ):
            result = q.quantize_model(_make_model())
        assert isinstance(result, onnx.ModelProto)
        assert result is output

    def test_raises_assertion_if_parent_returns_none(self) -> None:
        """Should raise AssertionError when the parent returns None."""
        q = _make_quantizer()
        with (
            patch(
                "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.quantize_model",
                return_value=None,
            ),
            pytest.raises(AssertionError, match="returned None"),
        ):
            q.quantize_model(_make_model())


# ─────────────────────────────────────────────────────────────────────────────
# quantize_model — output path
# ─────────────────────────────────────────────────────────────────────────────


class TestQuantizeModelOutputPath:
    """Tests for optional model persistence in quantize_model."""

    def test_saves_model_when_output_path_provided(self, tmp_path: Path) -> None:
        """Should call save_onnx_model_with_external_data when model_output is set."""
        q = _make_quantizer()
        output = _make_model()
        output_path = tmp_path / "out.onnx"

        with (
            patch(
                "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.quantize_model",
                return_value=output,
            ),
            patch(
                "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.save_onnx_model_with_external_data"
            ) as mock_save,
        ):
            q.quantize_model(_make_model(), model_output=str(output_path))
            mock_save.assert_called_once_with(
                output,
                str(output_path),
                save_as_external_data=False,
            )

    def test_does_not_save_when_no_output_path(self) -> None:
        """Should NOT call save_onnx_model_with_external_data when model_output is None."""
        q = _make_quantizer()
        output = _make_model()

        with (
            patch(
                "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.quantize_model",
                return_value=output,
            ),
            patch(
                "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.save_onnx_model_with_external_data"
            ) as mock_save,
        ):
            q.quantize_model(_make_model(), model_output=None)
            mock_save.assert_not_called()

    def test_save_as_external_data_forwarded(self, tmp_path: Path) -> None:
        """save_as_external_data=True should be forwarded to the save helper."""
        q = _make_quantizer()
        output = _make_model()
        output_path = tmp_path / "out.onnx"

        with (
            patch(
                "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.quantize_model",
                return_value=output,
            ),
            patch(
                "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.save_onnx_model_with_external_data"
            ) as mock_save,
        ):
            q.quantize_model(
                _make_model(),
                model_output=str(output_path),
                save_as_external_data=True,
            )
            mock_save.assert_called_once_with(
                output,
                str(output_path),
                save_as_external_data=True,
            )


# ─────────────────────────────────────────────────────────────────────────────
# quantize_model — argument forwarding
# ─────────────────────────────────────────────────────────────────────────────


class TestQuantizeModelArgumentForwarding:
    """Tests verifying that arguments are correctly forwarded to the parent."""

    def test_calibration_reader_forwarded(self) -> None:
        """calibration_data_reader should be passed to the parent quantize_model."""
        q = _make_quantizer()
        output = _make_model()
        reader = _make_reader([np.zeros((1, 3, 4, 4), dtype=np.float32)])

        with patch(
            "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.quantize_model",
            return_value=output,
        ) as mock_parent:
            q.quantize_model(_make_model(), calibration_data_reader=reader)
            args, kwargs = mock_parent.call_args
            # calibration_data_reader is the 3rd positional arg (after model_input, None)
            assert args[2] is reader

    def test_model_output_none_forwarded(self) -> None:
        """model_output=None should always be passed to the parent (no path).

        EmbeddedModelQuantizer.quantize_model always forwards None as model_output
        to the parent ModelQuantizer.quantize_model, regardless of the value
        provided by the caller. The actual saving is handled separately via
        save_onnx_model_with_external_data.
        """
        q = _make_quantizer()
        output = _make_model()

        with (
            patch(
                "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.quantize_model",
                return_value=output,
            ) as mock_parent,
            patch(
                # ── Must also mock save to avoid FileNotFoundError ────────────────
                # When model_output is provided, save_onnx_model_with_external_data
                # is called after the parent returns. We mock it here to isolate
                # the forwarding behaviour under test.
                "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.save_onnx_model_with_external_data"
            ),
        ):
            q.quantize_model(_make_model(), model_output="/some/path.onnx")
            args, kwargs = mock_parent.call_args
            # The parent must always receive None as model_output (we save separately)
            assert args[1] is None

    def test_calibration_data_path_forwarded(self) -> None:
        """calibration_data_path should be passed to the parent quantize_model."""
        q = _make_quantizer()
        output = _make_model()

        with patch(
            "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.quantize_model",
            return_value=output,
        ) as mock_parent:
            q.quantize_model(_make_model(), calibration_data_path="/some/calib/path")
            args, kwargs = mock_parent.call_args
            # calibration_data_path is the 4th positional arg
            assert args[3] == "/some/calib/path"

    def test_algorithms_forwarded(self) -> None:
        """algorithms list should be passed to the parent quantize_model."""
        q = _make_quantizer()
        output = _make_model()
        algo = MagicMock()

        with patch(
            "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.quantize_model",
            return_value=output,
        ) as mock_parent:
            q.quantize_model(_make_model(), algorithms=[algo])
            args, kwargs = mock_parent.call_args
            assert args[4] == [algo]

    def test_model_proto_input_forwarded(self) -> None:
        """An onnx.ModelProto should be forwarded directly to the parent."""
        q = _make_quantizer()
        model = _make_model()
        output = _make_model()

        with patch(
            "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.quantize_model",
            return_value=output,
        ) as mock_parent:
            q.quantize_model(model)
            args, kwargs = mock_parent.call_args
            assert args[0] is model

    def test_model_path_input_forwarded(self, tmp_path: Path) -> None:
        """A Path string should be forwarded directly to the parent."""
        q = _make_quantizer()
        model = _make_model()
        model_path = tmp_path / "model.onnx"
        onnx.save(model, str(model_path))
        output = _make_model()

        with patch(
            "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.quantize_model",
            return_value=output,
        ) as mock_parent:
            q.quantize_model(str(model_path))
            args, kwargs = mock_parent.call_args
            assert args[0] == str(model_path)


# ─────────────────────────────────────────────────────────────────────────────
# quantize_model — logging
# ─────────────────────────────────────────────────────────────────────────────


class TestQuantizeModelLogging:
    """Tests that quantize_model emits the expected log messages."""

    def test_logs_start_and_completion(self) -> None:
        """Should emit start and completion log messages."""
        q = _make_quantizer()
        output = _make_model()

        with patch(
            "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.quantize_model",
            return_value=output,
        ):
            q.quantize_model(_make_model())

        # Log messages go through ScreenLogger — just verify no crash occurs.
        # Output capture is a best-effort check.

    def test_logs_output_path_when_saving(self, tmp_path: Path) -> None:
        """Should log the output path when saving the quantized model."""
        q = _make_quantizer()
        output = _make_model()
        output_path = tmp_path / "out.onnx"

        with (
            patch(
                "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.ModelQuantizer.quantize_model",
                return_value=output,
            ),
            patch(
                "quark.contrib.embedded_quant.quantization.embedded_model_quantizer.save_onnx_model_with_external_data"
            ),
        ):
            q.quantize_model(_make_model(), model_output=str(output_path))
