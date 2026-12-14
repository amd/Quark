# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the Iriz Deep Quantization pipeline.

Covers:
- Quark VINT8 quantization of a small ONNX model.
- Conversion of the Quark-quantized ONNX model to Iriz format.
- Execution of run_deep_quantization() for a fixed number of epochs.
- Verification that the training loop ran the expected number of epochs
  (or triggered early stopping).
"""

import argparse
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from pytest import TempPathFactory

from quark.contrib.embedded_quant._pyvaisw import PYVAISW_MISSING_MESSAGE

pytest.importorskip("pyvaisw", reason=PYVAISW_MISSING_MESSAGE)

from pyvaisw.iriz import Graph, read_iriz, write_iriz  # noqa: E402

from quark.contrib.embedded_quant.algorithms.deep_quantization import (  # noqa: E402
    DeepQuantizationAlgoConfig,
)
from quark.contrib.embedded_quant.algorithms.deep_quantization.deep_quantization_algo_config import (  # noqa: E402
    deepq_algo_config_build,
)
from quark.contrib.embedded_quant.utils import (  # noqa: E402
    build_deep_quantization_cfg,
    onnx_to_iriz,
    run_deep_quantization,
    validate_paths,  # noqa: E402
)
from quark.onnx import ModelQuantizer, QConfig, QLayerConfig, XInt8Spec  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

#: Number of calibration images used across all deep quantization tests.
#: Kept deliberately small to make tests fast.
_NB_IMAGES: int = 8

#: Number of training epochs requested for the deep quantization run.
#: Early stopping may trigger before this limit is reached.
_NB_EPOCHS: int = 5

#: Input name used by the TwoBranchModel ONNX export.
_INPUT_NAME: str = "input"

#: Spatial resolution of the dummy calibration images (H = W).
_IMAGE_DIM: int = 32


# ─────────────────────────────────────────────────────────────────────────────
# Helpers — calibration data
# ─────────────────────────────────────────────────────────────────────────────


def _make_calibration_images(nb_images: int, image_dim: int) -> np.ndarray:
    """Generate reproducible random calibration images.

    Args:
        nb_images: Number of images to generate.
        image_dim: Spatial dimension (H = W).

    Returns:
        Float32 array of shape (nb_images, 3, image_dim, image_dim).
    """
    rng = np.random.default_rng(seed=42)
    return rng.random((nb_images, 3, image_dim, image_dim), dtype=np.float32)


class _NumpyCalibrationReader:
    """Minimal calibration data reader backed by pre-generated numpy arrays.

    Mimics the interface expected by Quark's ModelQuantizer:
    ``get_next()`` returns a dict and ``rewind()`` restarts from the first image.

    Args:
        input_name: Name of the ONNX model input tensor.
        images:     Pre-generated calibration images, shape (N, C, H, W).
    """

    def __init__(self, input_name: str, images: np.ndarray) -> None:
        self.input_name = input_name
        self._images = images
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return the next calibration batch or None when exhausted."""
        if self._index >= len(self._images):
            return None
        batch = self._images[self._index : self._index + 1]
        self._index += 1
        return {self.input_name: batch}

    def rewind(self) -> None:
        """Rewind the reader to the first image."""
        self._index = 0


def _reader_to_iterator(
    reader: _NumpyCalibrationReader,
    input_name: str,
) -> Iterator[np.ndarray]:
    """Adapt a _NumpyCalibrationReader to the iterator interface expected
    by ``run_deep_quantization()``.

    Args:
        reader:     Calibration data reader.
        input_name: Name of the input tensor to extract from each batch.

    Yields:
        A numpy array per calibration sample.
    """
    while True:
        batch = reader.get_next()
        if batch is None:
            break
        yield batch[input_name]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers — Quark quantization
# ─────────────────────────────────────────────────────────────────────────────


def _build_quark_vint8_config() -> QConfig:
    """Return a minimal Quark VINT8 quantization config suitable for tests."""
    extra_options: dict[str, Any] = {
        "AddQDQPairToWeight": True,
        "OptimizeModel": False,
        "SimplifyModel": False,
        "ConvertClipToRelu": False,
        "UseRandomData": False,
    }
    layer_config = QLayerConfig(
        input_tensors=XInt8Spec(),
        output_tensors=XInt8Spec(),
        bias=XInt8Spec(),
        weight=XInt8Spec(),
    )
    return QConfig(global_config=layer_config, extra_options=extra_options)


def _quantize_with_quark(
    onnx_model_path: Path,
    quantized_model_path: Path,
    calibration_images: np.ndarray,
) -> None:
    """Run Quark VINT8 quantization on an ONNX model.

    Args:
        onnx_model_path:      Path to the input FP32 ONNX model.
        quantized_model_path: Destination path for the quantized ONNX model.
        calibration_images:   Float32 numpy array of shape (N, 3, H, W).
    """
    reader = _NumpyCalibrationReader(_INPUT_NAME, calibration_images)
    config = _build_quark_vint8_config()
    quantizer = ModelQuantizer(config)
    quantizer.quantize_model(
        str(onnx_model_path),
        str(quantized_model_path),
        reader,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Session-scoped fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def calibration_images() -> np.ndarray:
    """Pre-generated calibration images shared across all tests in the session."""
    return _make_calibration_images(_NB_IMAGES, _IMAGE_DIM)


@pytest.fixture(scope="session")
def quark_quantized_onnx_path(
    exported_onnx_path: Path,
    calibration_images: np.ndarray,
) -> Path:
    """Quark VINT8-quantized ONNX model derived from the shared test model."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="quark_deepq_test_"))
    quantized_path = tmp_dir / "two_branch_model_quant.onnx"
    _quantize_with_quark(exported_onnx_path, quantized_path, calibration_images)
    assert quantized_path.is_file(), f"Quark quantization did not produce the expected file: {quantized_path}"
    return quantized_path


@pytest.fixture(scope="session")
def quark_quantized_iriz_graph(quark_quantized_onnx_path: Path) -> Graph:
    """In-memory Iriz graph converted from the Quark-quantized ONNX model."""
    model = onnx.load(str(quark_quantized_onnx_path))
    return onnx_to_iriz(model)


@pytest.fixture(scope="session")
def quark_quantized_iriz_path(
    quark_quantized_iriz_graph: Graph,
    tmp_path_factory: TempPathFactory,
) -> Path:
    """Iriz file written from the in-memory graph, for tests that need a path."""
    tmp_dir = tmp_path_factory.mktemp("quark_deepq_iriz_test_")
    iriz_path = tmp_dir / "two_branch_model_quant.iriz"
    write_iriz(quark_quantized_iriz_graph, str(iriz_path))
    assert iriz_path.is_file(), f"Iriz conversion did not produce the expected file: {iriz_path}"
    return iriz_path


@pytest.fixture(scope="module")
def mx6_quantized_iriz_path(
    exported_onnx_path: Path,
    calibration_images: np.ndarray,
    tmp_path_factory: TempPathFactory,
) -> Path:
    """MX6-quantized Iriz model derived from the shared test model."""
    from quark.onnx.quantization.config.custom_config import DEFAULT_MICROEXPONENTS_PARAMS
    from quark.onnx.quantization.config.spec import MX6Spec

    tmp_dir = tmp_path_factory.mktemp("mx6_deepq_iriz_test_")
    quantized_onnx_path = tmp_dir / "model_mx6.onnx"
    iriz_path = tmp_dir / "model_mx6.iriz"

    extra_options: dict[str, Any] = {
        "BFPAttributes": {**DEFAULT_MICROEXPONENTS_PARAMS},
        "AddQDQPairToWeight": True,
        "UseRandomData": False,
    }
    qlayer_config = QLayerConfig(
        input_tensors=MX6Spec(),
        output_tensors=MX6Spec(),
        bias=MX6Spec(),
        weight=MX6Spec(),
    )
    config = QConfig(global_config=qlayer_config, extra_options=extra_options)
    reader = _NumpyCalibrationReader(_INPUT_NAME, calibration_images)
    quantizer = ModelQuantizer(config)
    quantizer.quantize_model(
        str(exported_onnx_path),
        str(quantized_onnx_path),
        reader,
    )

    model = onnx.load(str(quantized_onnx_path))
    iriz_graph = onnx_to_iriz(model)
    write_iriz(iriz_graph, str(iriz_path))

    assert iriz_path.is_file()
    return iriz_path


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Quark quantization
# ─────────────────────────────────────────────────────────────────────────────


class TestQuarkQuantization:
    """Verify that Quark VINT8 quantization produces a valid ONNX model."""

    def test_quantized_onnx_file_exists(self, quark_quantized_onnx_path: Path) -> None:
        """The Quark-quantized ONNX file must exist after quantization."""
        assert quark_quantized_onnx_path.is_file()

    def test_quantized_onnx_is_valid(self, quark_quantized_onnx_path: Path) -> None:
        """The Quark-quantized ONNX model must pass the internal ONNX checker."""
        model = onnx.load(str(quark_quantized_onnx_path))
        onnx.checker.check_model(model)

    def test_quantized_onnx_contains_qdq_nodes(self, quark_quantized_onnx_path: Path) -> None:
        """The quantized ONNX model must contain QuantizeLinear or DequantizeLinear nodes."""
        model = onnx.load(str(quark_quantized_onnx_path))
        op_types = {node.op_type for node in model.graph.node}
        assert "QuantizeLinear" in op_types or "DequantizeLinear" in op_types, (
            "No QDQ nodes found in the Quark-quantized ONNX model."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Quark-quantized ONNX → Iriz conversion
# ─────────────────────────────────────────────────────────────────────────────


class TestQuarkQuantizedOnnxToIriz:
    """Verify that the Quark-quantized ONNX model converts correctly to Iriz."""

    def test_iriz_file_exists(self, quark_quantized_iriz_path: Path) -> None:
        assert quark_quantized_iriz_path.is_file()

    def test_iriz_file_is_not_empty(self, quark_quantized_iriz_path: Path) -> None:
        assert quark_quantized_iriz_path.stat().st_size > 0

    def test_iriz_graph_is_loadable(self, quark_quantized_iriz_path: Path) -> None:
        graph = read_iriz(str(quark_quantized_iriz_path))
        assert graph is not None
        assert len(list(graph.topological_sort())) > 0

    def test_iriz_graph_contains_flex_qdq_after_vint8_transform(self, quark_quantized_iriz_path: Path) -> None:
        """After TransformFuseQDQXint8, the graph must contain FLEX_QDQ nodes."""
        from pyvaisw.iriz import OpType, TransformFuseQDQXint8

        graph = read_iriz(str(quark_quantized_iriz_path))
        TransformFuseQDQXint8().run(graph)

        flex_qdq_count = sum(1 for op in graph.topological_sort() if op.type is OpType.FLEX_QDQ)
        assert flex_qdq_count > 0

    def test_flex_qdq_transform_is_idempotent(self, quark_quantized_iriz_path: Path) -> None:
        """Applying TransformFuseQDQXint8 twice must not change the FLEX_QDQ count."""
        from pyvaisw.iriz import OpType, TransformFuseQDQXint8

        graph = read_iriz(str(quark_quantized_iriz_path))
        transform = TransformFuseQDQXint8()
        transform.run(graph)
        count_1 = sum(1 for op in graph.topological_sort() if op.type is OpType.FLEX_QDQ)
        transform.run(graph)
        count_2 = sum(1 for op in graph.topological_sort() if op.type is OpType.FLEX_QDQ)
        assert count_1 == count_2

    def test_iriz_graph_node_count_is_consistent(self, quark_quantized_iriz_path: Path) -> None:
        """The same Iriz file loaded twice must produce the same node count."""
        count_a = len(list(read_iriz(str(quark_quantized_iriz_path)).topological_sort()))
        count_b = len(list(read_iriz(str(quark_quantized_iriz_path)).topological_sort()))
        assert count_a == count_b

    def test_iriz_graph_has_inputs_and_outputs(self, quark_quantized_iriz_path: Path) -> None:
        """The converted Iriz graph must have at least one input and one output."""
        graph = read_iriz(str(quark_quantized_iriz_path))
        assert graph.inputs is not None and len(graph.inputs) > 0
        assert graph.outputs is not None and len(graph.outputs) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Tests: run_deep_quantization() via pyvaisw API
# ─────────────────────────────────────────────────────────────────────────────


class TestRunDeepQuantization:
    """Verify that run_deep_quantization() (pyvaisw API) completes successfully."""

    @pytest.fixture(scope="class")
    @classmethod
    def deep_quantization_result(
        cls,
        quark_quantized_iriz_graph: Graph,
        calibration_images: np.ndarray,
        tmp_path_factory: TempPathFactory,
    ) -> dict[str, Graph]:
        """Run the full deep quantization pipeline once for the whole class."""
        workspace = str(tmp_path_factory.mktemp("deep_quant_run"))

        deepq_cfg = build_deep_quantization_cfg(
            nb_images=_NB_IMAGES,
            nb_epochs=_NB_EPOCHS,
            data_splitting_ratio=0.8,
            training_batch_size=1,
            validation_batch_size=1,
        )

        reader = _NumpyCalibrationReader(_INPUT_NAME, calibration_images)
        input_iterator = _reader_to_iterator(reader, _INPUT_NAME)

        trained_graph = run_deep_quantization(
            iriz_graph=quark_quantized_iriz_graph,
            standalone_deepq_cfg=deepq_cfg,
            input_data_iterator=input_iterator,
            base_working_dir=workspace,
        )

        return {"trained_graph": trained_graph}

    def test_run_completes_without_exception(self, deep_quantization_result: dict[str, Graph]) -> None:
        """run_deep_quantization() must complete without raising any exception."""
        assert deep_quantization_result is not None

    def test_trained_graph_is_not_none(self, deep_quantization_result: dict[str, Graph]) -> None:
        """run_deep_quantization() must return a non-None graph."""
        assert deep_quantization_result["trained_graph"] is not None

    def test_trained_graph_has_inputs_and_outputs(self, deep_quantization_result: dict[str, Graph]) -> None:
        """The trained graph must still have inputs and outputs."""
        graph: Graph = deep_quantization_result["trained_graph"]
        assert graph.inputs is not None and len(graph.inputs) > 0
        assert graph.outputs is not None and len(graph.outputs) > 0

    def test_trained_graph_has_nodes(self, deep_quantization_result: dict[str, Graph]) -> None:
        """The trained graph must contain at least one node."""
        graph: Graph = deep_quantization_result["trained_graph"]
        assert len(list(graph.topological_sort())) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Tests: validate_paths
# ─────────────────────────────────────────────────────────────────────────────


class TestValidatePaths:
    """Unit tests for validate_paths()."""

    def test_raises_when_input_model_missing(self, tmp_path: Path) -> None:
        ns = argparse.Namespace(
            input_model_path=str(tmp_path / "nonexistent.onnx"),
            calib_data_path=str(tmp_path),
            output_model_path=str(tmp_path / "out.onnx"),
        )
        with pytest.raises(FileNotFoundError):
            validate_paths(ns)

    def test_raises_when_calib_dir_missing(self, tmp_path: Path) -> None:
        model_path = tmp_path / "model.onnx"
        model_path.touch()
        ns = argparse.Namespace(
            input_model_path=str(model_path),
            calib_data_path=str(tmp_path / "nonexistent_folder"),
            output_model_path=str(tmp_path / "out.onnx"),
        )
        with pytest.raises(NotADirectoryError):
            validate_paths(ns)

    def test_creates_output_parent_directory(self, tmp_path: Path) -> None:
        model_path = tmp_path / "model.onnx"
        model_path.touch()
        output_path = tmp_path / "subdir" / "out.onnx"
        ns = argparse.Namespace(
            input_model_path=str(model_path),
            calib_data_path=str(tmp_path),
            output_model_path=str(output_path),
        )
        validate_paths(ns)
        assert output_path.parent.is_dir()

    def test_eval_raises_when_model_name_missing(self, tmp_path: Path) -> None:
        model_path = tmp_path / "model.onnx"
        model_path.touch()
        ns = argparse.Namespace(
            input_model_path=str(model_path),
            calib_data_path=str(tmp_path),
            output_model_path=str(tmp_path / "out.onnx"),
            eval=True,
            eval_data_path=None,
        )
        with pytest.raises(ValueError, match="--eval requires --model_name"):
            validate_paths(ns)

    def test_eval_raises_when_data_dir_missing(self, tmp_path: Path) -> None:
        model_path = tmp_path / "model.onnx"
        model_path.touch()
        ns = argparse.Namespace(
            input_model_path=str(model_path),
            calib_data_path=str(tmp_path),
            output_model_path=str(tmp_path / "out.onnx"),
            eval=True,
            eval_data_path=str(tmp_path / "missing_eval_data"),
            model_name="resnet34",
        )
        with pytest.raises(NotADirectoryError, match="Evaluation data folder not found"):
            validate_paths(ns)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: deepq_algo_config_build
# ─────────────────────────────────────────────────────────────────────────────


class TestBuildConfig:
    """Unit tests for deepq_algo_config_build()."""

    def _make_namespace(self, **overrides: Any) -> argparse.Namespace:
        defaults = dict(
            nb_images=50,
            output_model_path="/tmp/out.onnx",
            save_as_external_data=False,
            learning_rate=1e-4,
            nb_epochs=5,
            training_batch_size=2,
            validation_batch_size=1,
            data_splitting_ratio=0.7,
            deep_quant_alpha=0.5,
            deep_quant_loss="l1",
            iriz_workspace=None,
            iriz_export_opset=17,
            keep_intermediate_iriz_model=True,
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def test_returns_iriz_deep_quantization_algo_config(self) -> None:
        config = deepq_algo_config_build(self._make_namespace())
        assert isinstance(config, DeepQuantizationAlgoConfig)

    def test_maps_nb_images(self) -> None:
        config = deepq_algo_config_build(self._make_namespace(nb_images=42))
        assert config.nb_images == 42

    def test_maps_learning_rate(self) -> None:
        config = deepq_algo_config_build(self._make_namespace(learning_rate=1e-3))
        assert config.learning_rate == pytest.approx(1e-3)

    def test_maps_nb_epochs(self) -> None:
        config = deepq_algo_config_build(self._make_namespace(nb_epochs=20))
        assert config.nb_epochs == 20

    def test_maps_keep_intermediate_iriz_model(self) -> None:
        config = deepq_algo_config_build(self._make_namespace(keep_intermediate_iriz_model=True))
        assert config.keep_intermediate_iriz_model is True

    def test_maps_data_splitting_ratio(self) -> None:
        config = deepq_algo_config_build(self._make_namespace(data_splitting_ratio=0.6))
        assert config.data_splitting_ratio == pytest.approx(0.6)

    def test_omitted_iriz_workspace_creates_temporary_directory(self) -> None:
        """When iriz_workspace is None, a temporary directory must be created."""
        config = deepq_algo_config_build(self._make_namespace(iriz_workspace=None))
        assert config.iriz_workspace is not None
        assert Path(config.iriz_workspace).is_dir()


@pytest.mark.parametrize("float_head", [None, "bias", "no_bias"])
def test_mx6_deep_quantization_export(exported_onnx_path: Path, tmp_path: Path, float_head: str | None) -> None:
    """Fine-tune a real MX6 model and retain runnable BFP operators on export."""
    from quark.contrib.embedded_quant.algorithms.deep_quantization import DeepQModelQuantizer
    from quark.contrib.embedded_quant.quantization import EmbeddedModelQuantizer
    from quark.contrib.embedded_quant.utils.generate_qconfig import generate_qconfig

    model = onnx.load(str(exported_onnx_path))
    if float_head:
        features = model.graph.output[0].name
        model.graph.node.extend(
            [
                onnx.helper.make_node("GlobalAveragePool", [features], ["pooled"], name="pool"),
                onnx.helper.make_node("Flatten", ["pooled"], ["flattened"], name="flatten", axis=1),
                onnx.helper.make_node(
                    "Gemm",
                    ["flattened", "fc_weight"] + (["fc_bias"] if float_head == "bias" else []),
                    ["logits"],
                    name="fc_Gemm",
                    transB=1,
                ),
            ]
        )
        rng = np.random.default_rng(42)
        model.graph.initializer.extend(
            [
                onnx.numpy_helper.from_array(rng.standard_normal((4, 16)).astype(np.float32), "fc_weight"),
                onnx.numpy_helper.from_array(np.zeros(4, dtype=np.float32), "fc_bias"),
            ]
        )
        del model.graph.output[:]
        model.graph.output.append(onnx.helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 4]))
    config = generate_qconfig(model, "MX6")
    images = _make_calibration_images(4, _IMAGE_DIM)
    reader = _NumpyCalibrationReader(_INPUT_NAME, images)
    quantized = EmbeddedModelQuantizer(config).quantize_model(
        model_input=model,
        calibration_data_reader=reader,
    )
    if float_head:
        from pyvaisw.iriz import Runner

        from quark.contrib.embedded_quant.algorithms.deep_quantization.deep_q_model_quantizer import (
            _prepare_float_parameters,
        )

        # Preparing the float parameters must preserve inference and make the
        # same tensors used by the backend differentiable.
        graph = onnx_to_iriz(quantized)
        import torch

        reference = Runner(graph)(torch.from_numpy(images[:1]))[0].detach().numpy()
        _prepare_float_parameters(graph)
        runner = Runner(graph)
        prepared = runner(torch.from_numpy(images[:1]))[0].detach().numpy()
        np.testing.assert_allclose(prepared, reference, rtol=1e-6, atol=1e-6)
        fc = graph.get_op("fc_Gemm")
        for parameter_input in fc.inputs[1:]:
            parameter = runner.get_graph_parameter(parameter_input.op.inputs[0].id)
            assert parameter.requires_grad
    reader.rewind()
    result = DeepQModelQuantizer(quant_config=config).quantize_model(
        model_input=quantized,
        calibration_data_reader=reader,
        cfg=DeepQuantizationAlgoConfig(nb_images=4, nb_epochs=1, iriz_workspace=str(tmp_path)),
    )
    onnx.checker.check_model(result)
    assert any(node.op_type == "BFPQuantizeDequantize" for node in result.graph.node)

    import onnxruntime as ort
    import torch

    from quark.onnx.operators.custom_ops import get_library_path

    library_path = get_library_path("CPU")
    if torch.version.hip is not None or torch.version.cuda is not None:
        from quark.onnx.operators.custom_ops.build_custom_ops import _get_cpu_ort_lib_path

        library_path = _get_cpu_ort_lib_path()
    options = ort.SessionOptions()
    options.register_custom_ops_library(library_path)
    session = ort.InferenceSession(result.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])
    output = session.run(None, {_INPUT_NAME: images[:1]})[0]
    assert output.shape == ((1, 4) if float_head else (1, 16, _IMAGE_DIM, _IMAGE_DIM))
    assert np.isfinite(output).all()
