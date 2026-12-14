#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
from pathlib import Path
from typing import Any

import onnx
from onnxruntime.quantization.onnx_model import ONNXModel

from quark.common.utils.log import ScreenLogger
from quark.onnx.quantization.quant_utils import (
    get_pre_defined_preprocess_config,
    model_size_exceeds,
)
from quark.onnx.utils.model_utils import save_onnx_model_with_external_data

logger = ScreenLogger(__name__)


def load_shapeshifter_pass_groups(spec: str) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    """Resolve a ``ShapeShifterYaml`` spec into its pass groups and preprocessed-model path.

    ``spec`` may be a path to a ``.yaml`` file using the two-group schema
    (``preprocess_passes:`` / ``postprocess_passes:``) or the name of a pre-defined
    template (e.g. ``"xint8"``). For backward compatibility with the legacy
    ``PreprocessYAML`` schema (and the pre-defined templates), a flat ``passes:``
    mapping is treated as the preprocessing group.

    Returns a ``(preprocess_passes, postprocess_passes, preprocessed_model_path)``
    tuple, where ``preprocessed_model_path`` is the optional ``preprocessed_model_path``
    field from the YAML (``None`` when not specified).
    """
    from quark.shapeshifter import LoadConfigFromFileOrDict

    if spec.endswith(".yaml"):
        config = LoadConfigFromFileOrDict(spec).data
    else:
        config = get_pre_defined_preprocess_config(spec)

    pre_passes = config.get("preprocess_passes")
    post_passes = config.get("postprocess_passes")
    if pre_passes is None and post_passes is None and "passes" in config:
        # Legacy flat schema / pre-defined template: everything is preprocessing.
        pre_passes = config["passes"]

    return pre_passes or {}, post_passes or {}, config.get("preprocessed_model_path")


def run_shapeshifter_stage(model: onnx.ModelProto, passes: dict[str, Any]) -> onnx.ModelProto:
    """Run a group of Shapeshifter passes on an in-memory ONNX model and return it.

    When ``passes`` is empty the model is returned unchanged. Passes are handed to
    the Shapeshifter ``Engine`` as a flat ``passes`` config; the model type is
    detected from the pass inheritance since the model is provided in-memory. The
    result is topologically sorted, since some passes (e.g. ``onnx_align_scale``)
    reconnect nodes and may leave the graph out of topological order.
    """
    if not passes:
        return model

    from quark.shapeshifter import Engine

    engine = Engine(config={"passes": passes})
    engine.initialize()
    model = engine.run(float_model=model)  # type: ignore
    onnx_model = ONNXModel(model)
    onnx_model.topological_sort()
    return onnx_model.model


def resolve_shapeshifter_spec(extra_options: dict[str, Any]) -> str | None:
    """Return the ShapeShifter spec ``extra_options`` asks for, or ``None``.

    Reads ``ShapeShifterYaml``, falling back to the deprecated ``PreprocessYAML``, with a warning
    for the deprecated key and another when both are given.

    :param extra_options: ``quantize_static`` extra_options dict; read-only here.
    """
    shapeshifter_yaml_spec: str | None = extra_options.get("ShapeShifterYaml")
    pre_process_yaml_path = extra_options.get("PreprocessYAML")
    if pre_process_yaml_path is not None:
        logger.warning(
            "The 'PreprocessYAML' option is deprecated and will be removed in a future "
            "release; use 'ShapeShifterYaml' instead, which also supports postprocessing "
            "passes via a 'postprocess_passes' group."
        )
        if shapeshifter_yaml_spec is not None:
            logger.warning(
                "Both 'ShapeShifterYaml' and 'PreprocessYAML' were provided; "
                "'ShapeShifterYaml' takes precedence and 'PreprocessYAML' is ignored."
            )
        else:
            shapeshifter_yaml_spec = pre_process_yaml_path
    return shapeshifter_yaml_spec


def default_preprocessed_model_path(model_input: str | Path | onnx.ModelProto) -> str:
    """Where the ShapeShifter-preprocessed float model is saved when the spec names no path.

    ``<input_model_name>_preprocessed.onnx`` in the same directory as the input model, or
    ``model_preprocessed.onnx`` in the working directory for an in-memory input.
    """
    if isinstance(model_input, str | Path):
        input_dir = os.path.dirname(str(model_input))
        input_stem = os.path.splitext(os.path.basename(str(model_input)))[0]
    else:
        input_dir = ""
        input_stem = "model"
    return os.path.join(input_dir, f"{input_stem}_preprocessed.onnx")


def save_shapeshifter_preprocessed_model(model: onnx.ModelProto, path: str, use_external_data_format: bool) -> None:
    """Persist the float model after the ShapeShifter preprocess passes."""
    save_onnx_model_with_external_data(
        model, path, save_as_external_data=use_external_data_format or model_size_exceeds(model)
    )
    logger.info(f"Saved the preprocessed float model to '{path}'.")
