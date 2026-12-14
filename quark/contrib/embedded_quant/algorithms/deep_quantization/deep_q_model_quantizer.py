# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Deep Quantization entry point for the embedded quantization contrib.

This module provides :class:`DeepQModelQuantizer`, which takes a
Quark-quantized ONNX model as input and applies the Iriz Deep Quantization
fine-tuning loop.

Typical usage::

    from quark.contrib.embedded_quant.algorithms.deep_quantization import (
        DeepQModelQuantizer,
        DeepQuantizationAlgoConfig,
    )

    algo = DeepQuantizationAlgoConfig(nb_images=200, nb_epochs=10)
    deep_q = DeepQModelQuantizer()
    output_model = deep_q.quantize_model(
        model_input=quark_quantized_model,
        calibration_data_reader=reader,
        algorithms=[algo],
    )

Architecture
------------
1. **ONNX → Iriz conversion** — the Quark-quantized ONNX model is converted
   to an in-memory Iriz graph via ``pyvaisw.embedded_quant.onnx_to_iriz``.
2. **Equivalence check** — numerical equivalence between the ONNX and Iriz
   representations is verified (skipped for MX6).
3. **Deep Quantization** — the Iriz training loop is executed via
   ``pyvaisw.embedded_quant.run_deep_quantization``.
4. **Iriz → ONNX export** — the fine-tuned graph is re-exported to ONNX via
   ``pyvaisw.embedded_quant.iriz_to_onnx``.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader

from quark.contrib.embedded_quant._pyvaisw import raise_pyvaisw_import_error

try:
    import pyvaisw  # noqa: F401
except ModuleNotFoundError as error:
    raise_pyvaisw_import_error(error)

from pyvaisw.iriz import Graph, OpInput, OpType, create_flex_qdq, make_constant_node, make_node, update_shape
from pyvaisw.quantizationv2 import PyVaiswQuantizationFloat32
from pyvaisw.utils import LayerMode

from quark.common.utils.log import ScreenLogger
from quark.contrib.embedded_quant.utils import (
    build_deep_quantization_cfg,
    iriz_to_onnx,
    onnx_to_iriz,
    run_deep_quantization,
    set_verbose,
)
from quark.contrib.embedded_quant.utils.equivalence import check_iriz_graph_equivalence
from quark.onnx.quantization.config.config import QConfig
from quark.onnx.quantization.config.spec import QLayerConfig

from .deep_quantization_algo_config import DeepQuantizationAlgoConfig

logger = ScreenLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Module-level helper
# ─────────────────────────────────────────────────────────────────────────────


def _prepare_float_parameters(iriz_graph: Graph) -> None:
    """Expose inline Conv/Linear parameters to the Iriz training backend.

    pyvaisw's Iriz backend reads inline weights/biases from numpy graph
    attributes rather than the runner's torch parameters. Explicit constant
    inputs through identity FLEX_QDQ operations make them trainable and allow
    the backend to save updates, while retaining float precision.
    """
    names = set(iriz_graph.get_node_names()) | set(iriz_graph.get_op_names())
    for op in iriz_graph.topological_sort():
        if op.type not in (OpType.CONV, OpType.CONV3D, OpType.LINEAR):
            continue
        params = op.attributes.layer.params
        for index, name in ((1, "weight"), (2, "bias")):
            if len(op.inputs) > index:
                continue
            value = getattr(params, name)
            if value is None:
                if name == "weight":
                    continue
                # The backend otherwise fabricates a numpy bias with no grad.
                value = np.zeros(op.outputs[0].shape[1], dtype=np.float32)
            if len(op.inputs) != index:
                continue
            base = f"{op.id}_deepq_float_{name}"
            while base in names or f"{base}_identity" in names or f"{base}_identity:0" in names:
                base += "_"
            constant = make_constant_node(np.asarray(value), node_id=base)
            identity = make_node(
                constant,
                attr=create_flex_qdq(PyVaiswQuantizationFloat32(), sim_mode=LayerMode.FQ),
                op_id=f"{base}_identity",
            )
            op.inputs.append(identity)
            identity.add_user(OpInput(op, index))
            iriz_graph.nodes.update((constant, identity))
            iriz_graph.ops.add(identity.op)
            names.update((constant.id, identity.id, identity.op.id))
            setattr(params, name, None)
        if op.type is OpType.LINEAR and len(op.inputs) >= 2:
            # Inline LINEAR weights already use PyTorch's [out, in] layout.
            if params.trans_b is None:
                params.trans_b = True
    update_shape(iriz_graph)


def _calibration_reader_to_iterator(
    calibration_data_reader: CalibrationDataReader,
    input_name: str,
) -> Iterator[np.ndarray[Any, Any]]:
    """Adapt a Quark CalibrationDataReader to a plain numpy iterator.

    ``run_deep_quantization`` expects an ``Iterator[ndarray | Tensor | list]``
    rather than a ``CalibrationDataReader``. This generator bridges the two
    interfaces by yielding the array associated with *input_name* from each
    batch returned by ``get_next()``.

    Args:
        calibration_data_reader: Quark calibration data source.
        input_name:              Name of the input tensor to extract.

    Yields:
        A numpy array per calibration sample.
    """
    while True:
        batch = calibration_data_reader.get_next()
        if batch is None:
            break
        array = batch[input_name]
        yield array if isinstance(array, np.ndarray) else np.asarray(array)


# ─────────────────────────────────────────────────────────────────────────────
# DeepQModelQuantizer
# ─────────────────────────────────────────────────────────────────────────────


class DeepQModelQuantizer:
    """Apply Iriz Deep Quantization to a Quark-quantized ONNX model.

    This class does **not** inherit from :class:`~quark.onnx.ModelQuantizer`
    because it does not perform any Quark quantization itself. Its input is
    expected to be an already Quark-quantized ONNX model (VINT8 or MX6).

    The pipeline executed by :meth:`quantize_model` is:

    1. ONNX → Iriz conversion.
    2. Optional ONNX ↔ Iriz equivalence check (skipped for MX6).
    3. Iriz Deep Quantization training loop.
    4. Iriz → ONNX re-export.

    Args:
        quant_config: Optional Quark config used **only** to determine whether
            the input model uses MX6 (to skip the equivalence check). Pass
            ``None`` if the quantization mode is unknown or irrelevant.
    """

    def __init__(self, quant_config: QConfig | None = None) -> None:
        """Initialize the DeepQModelQuantizer.

        Args:
            quant_config: Optional Quark quantization configuration object.
                Used exclusively to determine whether the input model uses
                MX6 quantization (via :meth:`_is_mx6`), which skips the
                ONNX ↔ Iriz equivalence check. Pass ``None`` if the
                quantization mode is unknown or irrelevant.
        """
        self._quant_config = quant_config

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_input_name(calibration_data_reader: CalibrationDataReader) -> str:
        """Return the first input name from the calibration data reader."""
        if hasattr(calibration_data_reader, "input_name"):
            return calibration_data_reader.input_name
        if hasattr(calibration_data_reader, "data_reader"):
            return calibration_data_reader.data_reader.input_name
        calibration_data_reader.reset_iter()
        sample = calibration_data_reader.get_next()
        calibration_data_reader.reset_iter()
        if sample is None or not isinstance(sample, dict):
            raise ValueError(
                "Cannot determine input name from calibration_data_reader. "
                "Ensure it exposes an 'input_name' attribute or returns a non-empty dict."
            )
        return next(iter(sample.keys()))

    def _is_mx6(self) -> bool:
        """Return True if any layer in the quantization config uses MX6."""
        if self._quant_config is None:
            return False
        try:
            from quark.onnx.quantization.config.spec import MX6Spec

            layer_configs: list[QLayerConfig] = [self._quant_config.global_config]
            layer_configs.extend(
                config for config in (self._quant_config.layer_type_config or {}) if isinstance(config, QLayerConfig)
            )
            layer_configs.extend(
                config
                for config in (self._quant_config.specific_layer_config or {})
                if isinstance(config, QLayerConfig)
            )
            return any(
                isinstance(spec, MX6Spec)
                for layer_config in layer_configs
                if layer_config is not None
                for spec in (
                    layer_config.input_tensors,
                    layer_config.activation,
                    layer_config.weight,
                    layer_config.bias,
                    layer_config.output_tensors,
                )
            )
        except Exception:
            return False

    def _run_equivalence_check(
        self,
        iriz_graph: Graph,
        model: onnx.ModelProto,
        calibration_data_reader: CalibrationDataReader,
    ) -> None:
        """Run the ONNX ↔ Iriz numerical equivalence check if applicable."""
        if self._is_mx6():
            logger.warning("MX6 quantization detected; skipping ONNX/Iriz equivalence check (not supported for MX6).")
            return

        sample = calibration_data_reader.get_next()
        if sample is None:
            logger.warning("CalibrationDataReader returned no sample; skipping ONNX/Iriz equivalence check.")
            return

        if not isinstance(sample, dict) or not sample:
            raise ValueError(
                "CalibrationDataReader.get_next() must return a non-empty "
                "dict[str, np.ndarray] for equivalence checking."
            )

        input_array = next(iter(sample.values()))

        check_iriz_graph_equivalence(
            graph=iriz_graph,
            onnx_model_or_path=model,
            input_array=input_array,
            rtol=1e-3,
            atol=1e-4,
        )
        logger.info("Equivalence check passed between ONNX and Iriz.")
        calibration_data_reader.reset_iter()

    def _apply_deep_quantization(
        self,
        iriz_graph: Graph,
        algo: DeepQuantizationAlgoConfig,
        calibration_data_reader: CalibrationDataReader,
    ) -> Graph:
        """
        Run the Iriz Deep Quantization training loop.
        Deep quantization algorithm is a distillation fine tuning with quantized
        iriz graph as student and de-quantized iriz graph as teacher.

        Args:
            iriz_graph:               In-memory Iriz graph to fine-tune.
            algo:                     Deep Quantization configuration.
            calibration_data_reader:  Calibration data source.

        Returns:
            The fine-tuned Iriz graph.
        """
        logger.info(f"[DEEP-Q] Number of images:     {algo.nb_images}")
        logger.info(f"[DEEP-Q] Number of epochs:     {algo.nb_epochs}")
        logger.info(f"[DEEP-Q] Learning rate:        {algo.learning_rate}")
        logger.info(f"[DEEP-Q] Data splitting ratio: {algo.data_splitting_ratio}")

        deepq_cfg = build_deep_quantization_cfg(
            nb_images=algo.nb_images,
            data_splitting_ratio=algo.data_splitting_ratio,
            training_batch_size=algo.training_batch_size,
            validation_batch_size=algo.validation_batch_size,
            nb_epochs=algo.nb_epochs,
            learning_rate=algo.learning_rate,
            learning_rate_decay=algo.learning_rate_decay,
            quantizer_learning_rate=algo.quantizer_learning_rate,
            time_limit=algo.time_limit,
            early_stopping_patience=algo.early_stopping.patience,
            early_stopping_min_learning_rate=algo.early_stopping.min_learning_rate,
            layer_loss_factor=algo.layer_loss_factor,
            injection_proba=algo.injection_proba,
            injection_factor=algo.injection_factor,
            leaves_mode_float=algo.leaves_mode_float,
            loss_factor_1=algo.loss_factor_1,
            loss_factor_2=algo.loss_factor_2,
            loss_factor_3=algo.loss_factor_3,
            **algo.loss_options_for(build_deep_quantization_cfg),
        )

        input_name = self._get_input_name(calibration_data_reader)

        # ── Rewind before iterating ───────────────────────────────────────────────
        # The reader may have been partially consumed by a preceding step
        # (e.g. equivalence check). reset_iter() guarantees that
        # run_deep_quantization receives the full nb_images samples.
        calibration_data_reader.reset_iter()

        input_iterator = _calibration_reader_to_iterator(calibration_data_reader, input_name)
        workspace = str(algo.iriz_workspace) if algo.iriz_workspace is not None else None

        if self._is_mx6():
            _prepare_float_parameters(iriz_graph)

        return run_deep_quantization(
            iriz_graph=iriz_graph,
            standalone_deepq_cfg=deepq_cfg,
            input_data_iterator=input_iterator,
            base_working_dir=workspace,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def quantize_model(
        self,
        model_input: str | Path | onnx.ModelProto,
        calibration_data_reader: CalibrationDataReader | None = None,
        cfg: DeepQuantizationAlgoConfig | None = None,
    ) -> onnx.ModelProto:
        """Apply Iriz Deep Quantization to a Quark-quantized ONNX model.

        :param str | Path | onnx.ModelProto model_input: Quark-quantized ONNX model.
        :param CalibrationDataReader | None calibration_data_reader: Calibration data source.
        :param DeepQuantizationAlgoConfig | None cfg: Configuration of Deep Quantization

        :return: The Deep-Quantized :class:`onnx.ModelProto`.
        :rtype: onnx.ModelProto
        """
        # ── Load input model ───────────────────────────────────────────────────
        if isinstance(model_input, onnx.ModelProto):
            model = model_input
        else:
            model = onnx.load(str(model_input))

        # Reduce API logs
        set_verbose(False)

        # ── Stage 1: ONNX → Iriz ──────────────────────────────────────────────
        iriz_graph = onnx_to_iriz(model)
        update_shape(iriz_graph)
        logger.info("[DEEP-Q] Converted ONNX model to Iriz graph.")

        # ── Stage 2: Equivalence check ─────────────────────────────────────────
        if calibration_data_reader is None:
            logger.warning("No calibration_data_reader provided; skipping ONNX/Iriz equivalence check.")
        else:
            self._run_equivalence_check(iriz_graph, model, calibration_data_reader)

        # ── Stage 3: Deep Quantization pass ───────────────────────────────────
        if not cfg:
            logger.warning("No DeepQuantizationAlgoConfig found in algorithms; skipping Deep Quantization pass.")
        else:
            iriz_graph = self._apply_deep_quantization(
                iriz_graph=iriz_graph,
                algo=cfg,
                calibration_data_reader=calibration_data_reader,
            )

        # ── Stage 4: Iriz → ONNX export ────────────────────────────────────────
        if calibration_data_reader is None:
            raise RuntimeError("calibration_data_reader is required for Iriz → ONNX export.")

        input_name = self._get_input_name(calibration_data_reader)
        calibration_data_reader.reset_iter()
        sample = calibration_data_reader.get_next()

        if sample is None:
            raise RuntimeError("CalibrationDataReader returned no sample for Iriz → ONNX export.")

        res_model = iriz_to_onnx(
            iriz_graph=iriz_graph,
            input_data=[sample[input_name]],
        )
        assert res_model is not None
        logger.info("[DEEP-Q] Re-exported Iriz graph to ONNX.")

        return res_model
