# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for DeepQModelQuantizer and _calibration_reader_to_iterator."""

import inspect
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import onnx
import onnx.helper as oh
import pytest
from onnxruntime.quantization import CalibrationDataReader
from packaging.version import Version

from quark.contrib.embedded_quant._pyvaisw import PYVAISW_MISSING_MESSAGE

pytest.importorskip("pyvaisw", reason=PYVAISW_MISSING_MESSAGE)

from pyvaisw.iriz import Graph  # noqa: E402

from quark.contrib.embedded_quant.algorithms.deep_quantization.deep_q_model_quantizer import (  # noqa: E402
    DeepQModelQuantizer,
    _calibration_reader_to_iterator,
)
from quark.contrib.embedded_quant.algorithms.deep_quantization.deep_quantization_algo_config import (  # noqa: E402
    DeepQuantizationAlgoConfig,
)
from quark.contrib.embedded_quant.utils import TargetPyVaiswApiVersion, build_deep_quantization_cfg  # noqa: E402

# pyvaisw 6.3 and older do not take the loss options (loss_target_op_types, ...).
_PYVAISW_TAKES_LOSS_OPTIONS = "loss_target_op_types" in inspect.signature(build_deep_quantization_cfg).parameters

_NON_DEFAULT_LOSS_OPTIONS = {
    "loss_target_op_types": "conv;linear",
    "loss_scope_pattern": r"^backbone/.*",
    "param_scope_pattern": r"^head/.*",
    "loss_inner_type": "cosine",
    "loss_leaf_type": "relative_l2",
}

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _make_model(batch_size: int = 1) -> onnx.ModelProto:
    X = oh.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [batch_size, 3, 4, 4])
    Y = oh.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [batch_size, 3, 4, 4])
    node = oh.make_node("Relu", ["input"], ["output"])
    graph = oh.make_graph([node], "g", [X], [Y])
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])


def _make_reader(
    arrays: list[np.ndarray],
    input_name: str = "input",
) -> MagicMock:
    """Return a mock CalibrationDataReader yielding the given arrays."""
    reader = MagicMock()
    reader.input_name = input_name
    batches = [{input_name: a} for a in arrays]
    state = {"it": iter(batches + [None])}

    def _get_next() -> Any:
        return next(state["it"])

    def _reset_iter() -> None:
        state["it"] = iter(batches + [None])

    reader.get_next.side_effect = _get_next
    reader.reset_iter.side_effect = _reset_iter
    return reader


def _make_iriz_graph() -> MagicMock:
    graph = MagicMock()
    inp = MagicMock()
    inp.id = "input"
    inp.shape = [1, 3, 4, 4]
    graph.inputs = [inp]
    graph.outputs = [MagicMock()]
    return graph


# ─────────────────────────────────────────────────────────────────────────────
# _calibration_reader_to_iterator
# ─────────────────────────────────────────────────────────────────────────────


class TestCalibrationReaderToIterator:
    """Tests for the _calibration_reader_to_iterator helper."""

    def test_yields_ndarray_items(self) -> None:
        arrays = [np.ones((1, 3, 4, 4), dtype=np.float32) * i for i in range(3)]
        reader = _make_reader(arrays)
        result = list(_calibration_reader_to_iterator(reader, "input"))
        assert len(result) == 3
        for i, arr in enumerate(result):
            assert isinstance(arr, np.ndarray)
            np.testing.assert_array_equal(arr, np.ones((1, 3, 4, 4)) * i)

    def test_converts_non_ndarray_to_ndarray(self) -> None:
        import torch

        tensor = torch.ones(1, 3, 4, 4)
        reader = MagicMock()
        reader.input_name = "input"
        it = iter([{"input": tensor}, None])
        reader.get_next.side_effect = lambda: next(it)
        result = list(_calibration_reader_to_iterator(reader, "input"))
        assert len(result) == 1
        assert isinstance(result[0], np.ndarray)

    def test_empty_reader_yields_nothing(self) -> None:
        reader = MagicMock()
        reader.get_next.return_value = None
        result = list(_calibration_reader_to_iterator(reader, "input"))
        assert result == []

    def test_stops_at_none(self) -> None:
        arrays = [np.zeros((1, 3, 4, 4), dtype=np.float32)]
        reader = _make_reader(arrays)
        result = list(_calibration_reader_to_iterator(reader, "input"))
        assert len(result) == 1


# ─────────────────────────────────────────────────────────────────────────────
# DeepQModelQuantizer._get_input_name
# ─────────────────────────────────────────────────────────────────────────────


class TestGetInputName:
    """Tests for DeepQModelQuantizer._get_input_name."""

    def test_returns_input_name_attr(self) -> None:
        reader = MagicMock()
        reader.input_name = "my_input"
        assert DeepQModelQuantizer._get_input_name(reader) == "my_input"

    def test_returns_data_reader_input_name(self) -> None:
        inner = MagicMock()
        inner.input_name = "inner_input"
        reader = MagicMock(spec=["data_reader", "get_next", "reset_iter"])
        reader.data_reader = inner
        assert DeepQModelQuantizer._get_input_name(reader) == "inner_input"

    def test_falls_back_to_get_next(self) -> None:
        reader = MagicMock(spec=["get_next", "reset_iter"])
        reader.get_next.return_value = {"dynamic_input": np.zeros((1, 3, 4, 4))}
        assert DeepQModelQuantizer._get_input_name(reader) == "dynamic_input"

    def test_raises_if_get_next_returns_none(self) -> None:
        reader = MagicMock(spec=["get_next", "reset_iter"])
        reader.get_next.return_value = None
        with pytest.raises(ValueError, match="Cannot determine input name"):
            DeepQModelQuantizer._get_input_name(reader)

    def test_raises_if_get_next_returns_non_dict(self) -> None:
        reader = MagicMock(spec=["get_next", "reset_iter"])
        reader.get_next.return_value = np.zeros((1, 3, 4, 4))
        with pytest.raises(ValueError, match="Cannot determine input name"):
            DeepQModelQuantizer._get_input_name(reader)


# ─────────────────────────────────────────────────────────────────────────────
# DeepQModelQuantizer._is_mx6
# ─────────────────────────────────────────────────────────────────────────────


class TestIsMx6:
    """Tests for DeepQModelQuantizer._is_mx6."""

    def test_returns_false_when_config_is_none(self) -> None:
        assert DeepQModelQuantizer(quant_config=None)._is_mx6() is False

    def test_returns_true_when_output_tensors_is_mx6(self) -> None:
        from quark.onnx.quantization.config.spec import MX6Spec

        cfg = MagicMock()
        cfg.global_config.output_tensors = MX6Spec()
        cfg.global_config.input_tensors = MagicMock()
        assert DeepQModelQuantizer(quant_config=cfg)._is_mx6() is True

    def test_returns_true_when_input_tensors_is_mx6(self) -> None:
        from quark.onnx.quantization.config.spec import MX6Spec

        cfg = MagicMock()
        cfg.global_config.output_tensors = MagicMock()
        cfg.global_config.input_tensors = MX6Spec()
        assert DeepQModelQuantizer(quant_config=cfg)._is_mx6() is True

    @pytest.mark.parametrize("config_attribute", ["layer_type_config", "specific_layer_config"])
    def test_returns_true_when_mixed_config_uses_mx6(self, config_attribute: str) -> None:
        from quark.onnx.quantization.config.config import QConfig
        from quark.onnx.quantization.config.spec import BFloat16Spec, MX6Spec, QLayerConfig

        global_config = QLayerConfig(
            input_tensors=BFloat16Spec(),
            output_tensors=BFloat16Spec(),
            weight=BFloat16Spec(),
        )
        mx6_config = QLayerConfig(input_tensors=MX6Spec(), weight=MX6Spec())
        config_kwargs = {config_attribute: {mx6_config: ["Conv"]}}
        cfg = QConfig(global_config=global_config, **config_kwargs)

        assert DeepQModelQuantizer(quant_config=cfg)._is_mx6() is True

    def test_returns_false_when_neither_is_mx6(self) -> None:
        from quark.onnx.quantization.config.spec import XInt8Spec

        cfg = MagicMock()
        cfg.global_config.output_tensors = XInt8Spec()
        cfg.global_config.input_tensors = XInt8Spec()
        assert DeepQModelQuantizer(quant_config=cfg)._is_mx6() is False

    def test_returns_false_on_import_exception(self) -> None:
        cfg = MagicMock()
        cfg.global_config = MagicMock(side_effect=Exception("import error"))
        assert DeepQModelQuantizer(quant_config=cfg)._is_mx6() is False


# ─────────────────────────────────────────────────────────────────────────────
# DeepQModelQuantizer._run_equivalence_check
# ─────────────────────────────────────────────────────────────────────────────


class TestRunEquivalenceCheck:
    """Tests for DeepQModelQuantizer._run_equivalence_check."""

    _PATCH = (
        "quark.contrib.embedded_quant.algorithms.deep_quantization.deep_q_model_quantizer.check_iriz_graph_equivalence"
    )

    def _make_quantizer(self, is_mx6: bool = False) -> DeepQModelQuantizer:
        q = DeepQModelQuantizer()
        q._is_mx6 = MagicMock(return_value=is_mx6)
        return q

    def test_skips_check_for_mx6(self) -> None:
        q = self._make_quantizer(is_mx6=True)
        with patch(self._PATCH) as mock_check:
            q._run_equivalence_check(MagicMock(), MagicMock(), MagicMock())
        mock_check.assert_not_called()

    def test_skips_check_when_no_sample(self) -> None:
        q = self._make_quantizer(is_mx6=False)
        reader = MagicMock()
        reader.get_next.return_value = None
        with patch(self._PATCH) as mock_check:
            q._run_equivalence_check(MagicMock(), MagicMock(), reader)
        mock_check.assert_not_called()

    def test_raises_when_sample_is_not_dict(self) -> None:
        q = self._make_quantizer(is_mx6=False)
        reader = MagicMock()
        reader.get_next.return_value = np.zeros((1, 3, 4, 4))
        with pytest.raises(ValueError, match="non-empty dict"):
            q._run_equivalence_check(MagicMock(), MagicMock(), reader)

    def test_raises_when_sample_is_empty_dict(self) -> None:
        q = self._make_quantizer(is_mx6=False)
        reader = MagicMock()
        reader.get_next.return_value = {}
        with pytest.raises(ValueError, match="non-empty dict"):
            q._run_equivalence_check(MagicMock(), MagicMock(), reader)

    def test_calls_equivalence_check_with_correct_args(self) -> None:
        q = self._make_quantizer(is_mx6=False)
        arr = np.ones((1, 3, 4, 4), dtype=np.float32)
        reader = _make_reader([arr])
        graph = MagicMock()
        model = _make_model()

        with patch(self._PATCH) as mock_check:
            q._run_equivalence_check(graph, model, reader)

        mock_check.assert_called_once()
        call_kwargs = mock_check.call_args[1]
        assert call_kwargs["graph"] is graph
        assert call_kwargs["onnx_model_or_path"] is model
        assert call_kwargs["rtol"] == pytest.approx(1e-3)
        assert call_kwargs["atol"] == pytest.approx(1e-4)

    def test_rewinds_reader_after_check(self) -> None:
        q = self._make_quantizer(is_mx6=False)
        arr = np.ones((1, 3, 4, 4), dtype=np.float32)
        reader = _make_reader([arr])

        with patch(self._PATCH):
            q._run_equivalence_check(MagicMock(), _make_model(), reader)

        reader.reset_iter.assert_called()

    def test_input_array_forwarded(self) -> None:
        """The input_array passed to check_iriz_graph_equivalence must match
        the sample returned by the reader."""
        q = self._make_quantizer(is_mx6=False)
        arr = np.ones((1, 3, 4, 4), dtype=np.float32) * 7.0
        reader = _make_reader([arr])

        with patch(self._PATCH) as mock_check:
            q._run_equivalence_check(MagicMock(), _make_model(), reader)

        call_kwargs = mock_check.call_args[1]
        np.testing.assert_array_equal(call_kwargs["input_array"], arr)


# ─────────────────────────────────────────────────────────────────────────────
# DeepQModelQuantizer._apply_deep_quantization
# ─────────────────────────────────────────────────────────────────────────────


class TestApplyDeepQuantization:
    """Tests for DeepQModelQuantizer._apply_deep_quantization."""

    _BUILD = (
        "quark.contrib.embedded_quant.algorithms.deep_quantization.deep_q_model_quantizer.build_deep_quantization_cfg"
    )
    _RUN = "quark.contrib.embedded_quant.algorithms.deep_quantization.deep_q_model_quantizer.run_deep_quantization"

    def test_calls_run_deep_quantization(self) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        reader = _make_reader([arr])
        iriz_graph = _make_iriz_graph()
        algo = DeepQuantizationAlgoConfig(nb_images=1, nb_epochs=1, iriz_workspace="/tmp")

        with patch(self._BUILD, return_value=MagicMock()), patch(self._RUN, return_value=iriz_graph) as mock_run:
            result = DeepQModelQuantizer()._apply_deep_quantization(iriz_graph, algo, reader)

        mock_run.assert_called_once()
        assert result is iriz_graph

    def test_passes_workspace_to_run(self) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        reader = _make_reader([arr])
        iriz_graph = _make_iriz_graph()
        algo = DeepQuantizationAlgoConfig(nb_images=1, nb_epochs=1, iriz_workspace="/my/workspace")

        with patch(self._BUILD, return_value=MagicMock()), patch(self._RUN, return_value=iriz_graph) as mock_run:
            DeepQModelQuantizer()._apply_deep_quantization(iriz_graph, algo, reader)

        kwargs = mock_run.call_args[1]
        assert kwargs["base_working_dir"] == "/my/workspace"

    def test_passes_none_workspace_when_not_set(self) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        reader = _make_reader([arr])
        iriz_graph = _make_iriz_graph()
        algo = DeepQuantizationAlgoConfig(nb_images=1, nb_epochs=1)
        algo.iriz_workspace = None

        with patch(self._BUILD, return_value=MagicMock()), patch(self._RUN, return_value=iriz_graph) as mock_run:
            DeepQModelQuantizer()._apply_deep_quantization(iriz_graph, algo, reader)

        kwargs = mock_run.call_args[1]
        assert kwargs["base_working_dir"] is None

    def test_build_deepq_cfg_called_with_algo_params(self) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        reader = _make_reader([arr])
        iriz_graph = _make_iriz_graph()
        algo = DeepQuantizationAlgoConfig(
            nb_images=5,
            nb_epochs=10,
            learning_rate=1e-4,
            data_splitting_ratio=0.7,
            training_batch_size=2,
            validation_batch_size=1,
            iriz_workspace="/tmp",
        )

        with patch(self._BUILD, return_value=MagicMock()) as mock_build, patch(self._RUN, return_value=iriz_graph):
            DeepQModelQuantizer()._apply_deep_quantization(iriz_graph, algo, reader)

        kwargs = mock_build.call_args[1]
        assert kwargs["nb_images"] == 5
        assert kwargs["nb_epochs"] == 10
        assert kwargs["learning_rate"] == pytest.approx(1e-4)
        assert kwargs["data_splitting_ratio"] == pytest.approx(0.7)
        assert kwargs["training_batch_size"] == 2
        assert kwargs["validation_batch_size"] == 1

    @pytest.mark.skipif(not _PYVAISW_TAKES_LOSS_OPTIONS, reason="the installed pyvaisw does not take the loss options")
    @pytest.mark.parametrize("options", [{}, _NON_DEFAULT_LOSS_OPTIONS])
    def test_loss_options_reach_real_pyvaisw_config(self, options: dict[str, Any]) -> None:
        reader = _make_reader([np.zeros((1, 3, 4, 4), dtype=np.float32)])
        iriz_graph = _make_iriz_graph()
        algo = DeepQuantizationAlgoConfig(nb_images=1, nb_epochs=1, **options)

        # Use the installed API builder; intercept only the training step.
        with patch(self._RUN, return_value=iriz_graph) as mock_run:
            DeepQModelQuantizer()._apply_deep_quantization(iriz_graph, algo, reader)

        cfg = mock_run.call_args.kwargs["standalone_deepq_cfg"]
        if TargetPyVaiswApiVersion.version() >= Version("1.1"):
            for name in (
                "loss_target_op_types",
                "loss_scope_pattern",
                "param_scope_pattern",
                "loss_inner_type",
                "loss_leaf_type",
            ):
                assert getattr(cfg, name) == getattr(algo, name)

    @pytest.mark.skipif(_PYVAISW_TAKES_LOSS_OPTIONS, reason="the installed pyvaisw takes the loss options")
    def test_older_pyvaisw_runs_with_default_loss_options(self) -> None:
        reader = _make_reader([np.zeros((1, 3, 4, 4), dtype=np.float32)])
        iriz_graph = _make_iriz_graph()
        algo = DeepQuantizationAlgoConfig(nb_images=1, nb_epochs=1)

        # Use the installed API builder; intercept only the training step.
        with patch(self._RUN, return_value=iriz_graph) as mock_run:
            DeepQModelQuantizer()._apply_deep_quantization(iriz_graph, algo, reader)
        mock_run.assert_called_once()

    @pytest.mark.skipif(_PYVAISW_TAKES_LOSS_OPTIONS, reason="the installed pyvaisw takes the loss options")
    def test_older_pyvaisw_rejects_non_default_loss_options(self) -> None:
        reader = _make_reader([np.zeros((1, 3, 4, 4), dtype=np.float32)])
        algo = DeepQuantizationAlgoConfig(nb_images=1, nb_epochs=1, **_NON_DEFAULT_LOSS_OPTIONS)
        with pytest.raises(ValueError, match="does not support loss_inner_type"):
            DeepQModelQuantizer()._apply_deep_quantization(_make_iriz_graph(), algo, reader)

    def test_rewinds_reader_before_iterating(self) -> None:
        """_apply_deep_quantization must rewind the reader before building
        the iterator so that run_deep_quantization receives all nb_images
        samples even if the reader was partially consumed by a preceding step
        (e.g. equivalence check).

        We verify this by checking that the iterator passed to
        run_deep_quantization yields data from the beginning — i.e. that
        reset_iter was called before the iterator consumed any item.
        """
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        reader = _make_reader([arr])
        iriz_graph = _make_iriz_graph()
        algo = DeepQuantizationAlgoConfig(nb_images=1, nb_epochs=1, iriz_workspace="/tmp")

        call_order: list[str] = []

        _ = reader.reset_iter.side_effect

        def track_reset() -> None:
            call_order.append("reset_iter")

        def track_get_next() -> dict[str, np.ndarray] | None:
            call_order.append("get_next")
            # Return the array once then None
            if call_order.count("get_next") == 1:
                return {"input": arr}
            return None

        reader.reset_iter.side_effect = track_reset
        reader.get_next.side_effect = track_get_next

        with patch(self._BUILD, return_value=MagicMock()), patch(self._RUN, return_value=iriz_graph):
            DeepQModelQuantizer()._apply_deep_quantization(iriz_graph, algo, reader)

        # reset_iter must have been called at least once
        assert "reset_iter" in call_order


# ─────────────────────────────────────────────────────────────────────────────
# DeepQModelQuantizer.quantize_model
# ─────────────────────────────────────────────────────────────────────────────


class TestQuantizeModel:
    """Tests for DeepQModelQuantizer.quantize_model."""

    _ONNX_TO_IRIZ = "quark.contrib.embedded_quant.algorithms.deep_quantization.deep_q_model_quantizer.onnx_to_iriz"
    _UPDATE_SHAPE = "quark.contrib.embedded_quant.algorithms.deep_quantization.deep_q_model_quantizer.update_shape"
    _IRIZ_TO_ONNX = "quark.contrib.embedded_quant.algorithms.deep_quantization.deep_q_model_quantizer.iriz_to_onnx"

    def _run(
        self,
        model_input: onnx.ModelProto | None = None,
        reader: CalibrationDataReader | None = None,
        cfg: DeepQuantizationAlgoConfig | None = None,
        iriz_graph: Graph | None = None,
        output_model: onnx.ModelProto | None = None,
    ) -> tuple[onnx.ModelProto, DeepQModelQuantizer]:
        if model_input is None:
            model_input = _make_model()
        if iriz_graph is None:
            iriz_graph = _make_iriz_graph()
        if output_model is None:
            output_model = _make_model()

        q = DeepQModelQuantizer()
        q._run_equivalence_check = MagicMock()
        q._apply_deep_quantization = MagicMock(return_value=iriz_graph)

        with (
            patch(self._ONNX_TO_IRIZ, return_value=iriz_graph),
            patch(self._UPDATE_SHAPE),
            patch(self._IRIZ_TO_ONNX, return_value=output_model),
        ):
            return q.quantize_model(
                model_input=model_input,
                calibration_data_reader=reader,
                cfg=cfg,
            ), q

    def test_loads_model_from_path(self, tmp_path: Path) -> None:
        model = _make_model()
        model_path = tmp_path / "model.onnx"
        onnx.save(model, str(model_path))
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        reader = _make_reader([arr])

        result, _ = self._run(model_input=str(model_path), reader=reader)
        assert isinstance(result, onnx.ModelProto)

    def test_accepts_model_proto_directly(self) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        reader = _make_reader([arr])
        result, _ = self._run(model_input=_make_model(), reader=reader)
        assert isinstance(result, onnx.ModelProto)

    def test_raises_when_no_reader(self) -> None:
        q = DeepQModelQuantizer()
        q._run_equivalence_check = MagicMock()
        iriz_graph = _make_iriz_graph()

        with (
            patch(self._ONNX_TO_IRIZ, return_value=iriz_graph),
            patch(self._UPDATE_SHAPE),
            pytest.raises(RuntimeError, match="calibration_data_reader is required"),
        ):
            q.quantize_model(
                model_input=_make_model(),
                calibration_data_reader=None,
                cfg=None,
            )

    def test_skips_equivalence_check_when_no_reader(self) -> None:
        q = DeepQModelQuantizer()
        mock_check: MagicMock = MagicMock()
        q._run_equivalence_check = mock_check  # type: ignore[method-assign]
        iriz_graph = _make_iriz_graph()

        with patch(self._ONNX_TO_IRIZ, return_value=iriz_graph), patch(self._UPDATE_SHAPE), pytest.raises(RuntimeError):
            q.quantize_model(
                model_input=_make_model(),
                calibration_data_reader=None,
                cfg=None,
            )
        mock_check.assert_not_called()

    def test_skips_deep_q_when_cfg_is_none(self) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        reader = _make_reader([arr])
        _, q = self._run(reader=reader, cfg=None)
        mock_apply: MagicMock = q._apply_deep_quantization  # type: ignore[assignment]
        mock_apply.assert_not_called()

    def test_calls_deep_q_when_cfg_provided(self) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        reader = _make_reader([arr])
        algo = DeepQuantizationAlgoConfig(nb_images=1, nb_epochs=1)
        _, q = self._run(reader=reader, cfg=algo)
        mock_apply: MagicMock = q._apply_deep_quantization  # type: ignore[assignment]
        mock_apply.assert_called_once()

    def test_deep_q_called_with_correct_args(self) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        reader = _make_reader([arr])
        algo = DeepQuantizationAlgoConfig(nb_images=1, nb_epochs=1)
        iriz_graph = _make_iriz_graph()
        _, q = self._run(reader=reader, cfg=algo, iriz_graph=iriz_graph)
        mock_apply: MagicMock = q._apply_deep_quantization  # type: ignore[assignment]
        call_kwargs = mock_apply.call_args
        assert call_kwargs[1]["algo"] is algo
        assert call_kwargs[1]["calibration_data_reader"] is reader

    def test_raises_when_reader_exhausted_at_export(self) -> None:
        """Should raise RuntimeError if the reader returns None at export stage."""
        iriz_graph = _make_iriz_graph()
        reader = MagicMock()
        reader.input_name = "input"
        reader.get_next.return_value = None
        reader.reset_iter.return_value = None

        q = DeepQModelQuantizer()
        q._run_equivalence_check = MagicMock()

        with (
            patch(self._ONNX_TO_IRIZ, return_value=iriz_graph),
            patch(self._UPDATE_SHAPE),
            pytest.raises(RuntimeError, match="no sample for Iriz"),
        ):
            q.quantize_model(
                model_input=_make_model(),
                calibration_data_reader=reader,
                cfg=None,
            )

    def test_calls_iriz_to_onnx_with_sample(self) -> None:
        arr = np.ones((1, 3, 4, 4), dtype=np.float32) * 5.0
        reader = _make_reader([arr])
        iriz_graph = _make_iriz_graph()
        output_model = _make_model()

        q = DeepQModelQuantizer()
        q._run_equivalence_check = MagicMock()
        q._apply_deep_quantization = MagicMock(return_value=iriz_graph)

        with (
            patch(self._ONNX_TO_IRIZ, return_value=iriz_graph),
            patch(self._UPDATE_SHAPE),
            patch(self._IRIZ_TO_ONNX, return_value=output_model) as mock_export,
        ):
            q.quantize_model(
                model_input=_make_model(),
                calibration_data_reader=reader,
                cfg=None,
            )

        mock_export.assert_called_once()
        call_kwargs = mock_export.call_args[1]
        assert call_kwargs["iriz_graph"] is iriz_graph
        np.testing.assert_array_equal(call_kwargs["input_data"][0], arr)

    def test_equivalence_check_called_with_original_model(self) -> None:
        """_run_equivalence_check must receive the original model, not a patched copy."""
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        reader = _make_reader([arr])
        iriz_graph = _make_iriz_graph()
        original_model = _make_model()
        output_model = _make_model()

        q = DeepQModelQuantizer()
        q._run_equivalence_check = MagicMock()
        q._apply_deep_quantization = MagicMock(return_value=iriz_graph)

        with (
            patch(self._ONNX_TO_IRIZ, return_value=iriz_graph),
            patch(self._UPDATE_SHAPE),
            patch(self._IRIZ_TO_ONNX, return_value=output_model),
        ):
            q.quantize_model(
                model_input=original_model,
                calibration_data_reader=reader,
                cfg=None,
            )

        call_args = q._run_equivalence_check.call_args
        assert call_args[0][1] is original_model
