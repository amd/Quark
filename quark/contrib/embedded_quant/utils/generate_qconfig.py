# Copyright(C) 2023-2026 Advanced Micro Devices Inc. All Rights Reserved.

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import onnx
import onnx_ir as ir

from quark.contrib.embedded_quant.utils.last_conv_selection import walk_last_convs
from quark.contrib.embedded_quant.utils.preprocess import EXCLUDED_PREPROCESSING_OPTIONS
from quark.contrib.embedded_quant.utils.specs import detect_mx6_pattern, is_depthwise_conv
from quark.onnx import QConfig, QLayerConfig
from quark.onnx.quantization.config.custom_config import DEFAULT_MICROEXPONENTS_PARAMS, VINT8_CONFIG
from quark.onnx.quantization.config.maps import _check_q_config
from quark.onnx.quantization.config.spec import BFloat16Spec, MX6Spec, XInt8Spec

logger = logging.getLogger(__name__)


# ── utility functions ─────────────────────────────────────────────────────────


def is_mx6_mandatory(node: ir.Node) -> bool:
    """Return True for a node always quantized with MX6: a Conv that is not depthwise."""
    return node.op_type == "Conv" and not is_depthwise_conv(node)


def get_mx6_aggregation_types() -> list[str]:
    """Return Op types quantized in MX6 with multi input propagation."""
    return ["Concat"]


def get_bfp_attributes() -> dict[str, Any]:
    """Return BFPAttributes dict, overriding axis if configured."""
    attrs = dict(DEFAULT_MICROEXPONENTS_PARAMS)
    attrs["axis"] = 1
    return attrs


def get_common_extra_options() -> dict[str, Any]:
    """Return the extra options for the quantization step.

    These are only the options that the quantizer and post-quantizer read.
    Preprocessing options (``SimplifyModel``, ``FoldBatchNorm``, ``ConvertSplitToSlice``, ...)
    are handled by ``preprocess_model`` and listed in ``preprocess.py``.
    The generated QConfig sets ``SkipPreprocess=True``, so Quark never reads the
    preprocessing options.
    """
    return {
        # ── Calibration ──
        "UseRandomData": False,  # always given a DataLoader
        "TmpDir": "/scratch",
        # ── Quantizer behavior ──
        "QuantizeAllOpTypes": True,
        # Two Q/DQ pairs at each tensor boundary (one closing the producer, one
        # opening the consumer) so that each op owns its own quantization parameters.
        "EnableDualQuantNodePairs": True,
        # One shared Q/DQ node when a tensor feeds multiple consumers. MX6_BF16
        # overrides it to True.
        "DedicatedQDQPair": False,
        # Weights get their own Q/DQ pair so calibration sets per-weight scales.
        "AddQDQPairToWeight": True,
        "Int32Bias": False,
        "BFPAttributes": get_bfp_attributes(),
        "BF16QDQToCast": True,
        # ── Post-quantization graph rewrites ──
        "ConvertSigmoidToHardSigmoid": False,
        # True introduces a Mul after an int8 AvgPool or ReduceMean to compensate the
        # division quantization error.
        "ConvertAvgPoolToDPUVersion": False,
        "ConvertReduceMeanToDPUVersion": False,
        # True breaks many things: a Quark bug (IndexError in quant_utils.py,
        # _get_from_attribute), and in a mixed precision a Clip in front of BF16 or MX6
        # should not become a Relu, which is hard to detect at the moment.
        "ConvertClipToRelu": False,
        "ReplaceClip6Relu": True,
        "RemoveQDQConvClip": False,
        "RemoveQDQConvPRelu": False,
        "RemoveQDQConvRelu": False,
        "RemoveQDQConvLeakyRelu": False,
    }


def detect_mx6_nodes(model: onnx.ModelProto, threshold: float = 0.5) -> list[Any]:
    """Return list of nodes that should be MX6-quantized via threshold-based predecessor propagation.

    Mandatory nodes (``is_mx6_mandatory``) are always included but returned separately
    so callers can route them to layer_type_config instead of specific_layer_config.
    Pattern-matched nodes are seeded before propagation so they act as MX6 predecessors;
    a match on a depthwise Conv is dropped, so the activation after it is not seeded.
    Aggregation nodes (op_type in mx6_aggregation_op_type) are added when the fraction of their
    activation predecessors already in the MX6 set meets the threshold.
    """
    graph = model.graph
    mx6_aggregation_op_type = get_mx6_aggregation_types()

    producer = {}
    for node in graph.node:
        for out in node.output:
            if out:
                producer[out] = node

    mx6_aggregation_set = set(mx6_aggregation_op_type)

    model_ir = ir.serde.deserialize_model(model)
    # The ir graph keeps the node order of the proto graph.
    mx6_nodes = [node for node, ir_node in zip(graph.node, model_ir.graph, strict=False) if is_mx6_mandatory(ir_node)]
    mx6_ids = {id(n) for n in mx6_nodes}

    pattern_matched_names = detect_mx6_pattern(model_ir)

    if pattern_matched_names:
        for node in graph.node:
            if node.name in pattern_matched_names and id(node) not in mx6_ids:
                mx6_nodes.append(node)
                mx6_ids.add(id(node))

    changed = True
    while changed:
        changed = False
        for node in graph.node:
            if id(node) in mx6_ids or node.op_type not in mx6_aggregation_set:
                continue
            act_preds = [producer[inp] for inp in node.input if inp and inp in producer]
            if not act_preds:
                continue
            mx6_ratio = sum(1 for p in act_preds if id(p) in mx6_ids) / len(act_preds)
            if mx6_ratio >= threshold:
                mx6_nodes.append(node)
                mx6_ids.add(id(node))
                changed = True

    return mx6_nodes


def get_excluded_nodes(model: onnx.ModelProto) -> list[str | list[tuple[list[str]]]]:
    """Return the names of the nodes that ``detect_mx6_nodes`` does not put in MX6, depthwise Convs included."""
    spec_names = {n.name for n in detect_mx6_nodes(model)}
    return [node.name for node in model.graph.node if node.name not in spec_names]


# The VAIML int8 SiLU kernel on aie2ps (mllib silu_impl.h) converts the int8
# input to bf16, computes x/2 + (x/2) * tanh(x/2) with the hardware tanh, and
# rounds once to int8 at the output; there is no int8 rounding between the
# Sigmoid and the Mul. Removing the Q/DQ node removes that rounding from the
# ONNX graph too. The bf16 rounding of tanh(x/2) is not modeled.
_VINT8_REMOVE_QDQ_CONV_SILU: dict[str, bool] = {"RemoveQDQConvSilu": True}

# ── Single-type builders ──────────────────────────────────────────────────────


def _build_mx6_config(model: onnx.ModelProto) -> QConfig:
    global_config = QLayerConfig(input_tensors=MX6Spec(), output_tensors=MX6Spec(), weight=MX6Spec())
    extra_options = get_common_extra_options()
    extra_options["RefineBF16RoundingMode"] = True
    # A SiLU is detected as Mul(x, Sigmoid(x)) only when no node sits between
    # the Sigmoid and the Mul.
    extra_options["RemoveQDQConvSilu"] = True
    quant_config = QConfig(global_config=global_config, extra_options=extra_options)
    quant_config.exclude = get_excluded_nodes(model)
    return quant_config


def _build_vint8_config(model: onnx.ModelProto) -> QConfig:
    qlayer_config = QLayerConfig(
        input_tensors=XInt8Spec(),
        output_tensors=XInt8Spec(),
        bias=XInt8Spec(),
        weight=XInt8Spec(),
    )

    extra_options = get_common_extra_options()
    extra_options.update(_VINT8_REMOVE_QDQ_CONV_SILU)
    return QConfig(global_config=qlayer_config, extra_options=extra_options)


def _build_bf16_config(model: onnx.ModelProto) -> QConfig:
    global_config = QLayerConfig(
        input_tensors=BFloat16Spec(),
        output_tensors=BFloat16Spec(),
        bias=BFloat16Spec(),
        weight=BFloat16Spec(),
    )

    extra_options = get_common_extra_options()
    return QConfig(global_config=global_config, extra_options=extra_options)


# ── Combined-precision builders ───────────────────────────────────────────────


def _build_mx6_bf16_config(model: onnx.ModelProto) -> QConfig:
    quantize_bias = True
    mx6_op_type = get_mx6_aggregation_types()
    global_config = QLayerConfig(
        input_tensors=BFloat16Spec(),
        output_tensors=BFloat16Spec(),
        bias=BFloat16Spec(),
        weight=BFloat16Spec(),
    )

    mx6_nodes = detect_mx6_nodes(model)
    spec_node_names = [n.name for n in mx6_nodes if n.op_type not in set(mx6_op_type) and n.name]

    mx6_layer_config = QLayerConfig(
        input_tensors=MX6Spec(),
        output_tensors=None,
        weight=MX6Spec(),
        bias=MX6Spec() if quantize_bias else None,
    )
    layer_type_config = {mx6_layer_config: mx6_op_type}
    specific_layer_config = {mx6_layer_config: spec_node_names} if spec_node_names else None

    extra_options = get_common_extra_options()
    # On the device, a Conv reads MX6 inputs but its output is bf16 (the
    # accumulator is fp32, rounded to bf16). A fused activation like SiLU
    # runs on that bf16 value and produces bf16. The result is then
    # converted to MX6 only when the next op is a Conv:
    #
    #   Conv (MX6 in, bf16 out) -> SiLU (bf16) -> mx6 -> Conv   (next is Conv)
    #   Conv (MX6 in, bf16 out) -> SiLU (bf16) ----------> Add   (next is not Conv)
    #
    # Without RefineBF16RoundingMode, every activation tensor gets MX6:
    #
    #   Conv -> [mx6] -> SiLU -> [mx6] -> Add    (wrong: Add gets MX6 data, SiLU as well)
    #
    # With it, each tensor's conversion depends on who consumes it:
    #
    #   Conv -> [bf16] -> SiLU -> [bf16] -> Add          (no Conv after: bf16)
    #   Conv -> [bf16] -> SiLU -> [bf16] -> [mx6] -> Conv (Conv after: mx6)

    #
    extra_options["RefineBF16RoundingMode"] = True
    # DedicatedQDQPair gives each consumer its own quantization node, so that a
    # tensor read by a Conv and by a non-Conv op is converted to MX6 for the Conv
    # only; with one shared node the non-Conv op would read MX6 too:
    #
    #   SiLU -> [bf16] -> [mx6] -> Conv
    #        -> [bf16] ----------> MaxPool
    #
    # The Conv output inside a SiLU then gets two identical nodes, one for the
    # Sigmoid and one for the Mul.
    extra_options["DedicatedQDQPair"] = True
    #
    # RemoveQDQConvSilu stays off. VAIML accepts both graphs (with or without
    # the node between Sigmoid and Mul; it drops it in either case), so True
    # would compile. The device rounds the Sigmoid output to bf16 inside the
    # fused kernel (mllib conv2d_mx6.h, to_v32bfloat16); with the option off,
    # the BFP node between Sigmoid and Mul reproduces that rounding point.
    # The device also replaces the Sigmoid with a piecewise quadratic
    # (sigmoid_aie_degree2: 0.5 + 0.25c - c|c|/32, c = x clamped to [-4, 4],
    # up to 0.023 off the exact Sigmoid with the bf16 rounding), which the ONNX
    # graph does not model.
    #
    #   off (default): Conv -> [bf16] -> Sigmoid -> [bf16] -> Mul  (bf16 rounding as device)
    #   on:            Conv -> [bf16] -> Sigmoid -> (fp32) -> Mul  (skips that rounding)
    #
    return QConfig(
        global_config=global_config,
        layer_type_config=layer_type_config,
        specific_layer_config=specific_layer_config,
        extra_options=extra_options,
    )


def _build_mx6_vint8_config(model: onnx.ModelProto) -> QConfig:
    """Build a QConfig mirroring mx6_xint8_config.

    Global config is XInt8 (all non-MX6 ops stay int8).
    Propagation-detected spec nodes get MX6 via specific_layer_config.
    """
    mx6_op_type = get_mx6_aggregation_types()
    global_config = QLayerConfig(
        input_tensors=XInt8Spec(),
        output_tensors=XInt8Spec(),
        bias=XInt8Spec(),
        weight=XInt8Spec(),
    )

    mx6_layer_cfg = QLayerConfig(
        input_tensors=MX6Spec(),
        output_tensors=None,
        weight=MX6Spec(),
        bias=MX6Spec(),
    )
    layer_type_config = {mx6_layer_cfg: list(mx6_op_type)}

    # Keep only the quantization-step options from VINT8_CONFIG; preprocessing options
    # are handled by preprocess_model and must not appear in the QConfig.
    extra_options = {
        option: value
        for option, value in VINT8_CONFIG.extra_options.items()
        if option not in EXCLUDED_PREPROCESSING_OPTIONS
    }
    extra_options.update(
        {
            "BFPAttributes": DEFAULT_MICROEXPONENTS_PARAMS,
            "EnableDualQuantNodePairs": True,
            "DedicatedQDQPair": False,
            "ConvertClipToRelu": False,
            **_VINT8_REMOVE_QDQ_CONV_SILU,
        }
    )

    mx6_nodes = detect_mx6_nodes(model)
    spec_node_names = [n.name for n in mx6_nodes if n.op_type not in set(mx6_op_type) and n.name]
    mx6_spec_cfg = QLayerConfig(
        input_tensors=MX6Spec(),
        output_tensors=None,
        weight=MX6Spec(),
        bias=MX6Spec(),
    )
    specific_layer_config = {mx6_spec_cfg: spec_node_names} if spec_node_names else None

    return QConfig(
        global_config=global_config,
        layer_type_config=layer_type_config,
        specific_layer_config=specific_layer_config,
        extra_options=extra_options,
    )


# ── Dispatch table ────────────────────────────────────────────────────────────

_MAIN_TYPE_BUILDERS: dict[str, Callable[[onnx.ModelProto], QConfig]] = {
    "VINT8": _build_vint8_config,
    "MX6": _build_mx6_config,
    "MX6_BF16": _build_mx6_bf16_config,
    "BF16": _build_bf16_config,
    "MX6_VINT8": _build_mx6_vint8_config,
}

# The changed precision of the selected nodes. NONE means no selection.
MIXED_QUANTIZATION_TYPES = ("NONE", "FP32", "BF16")

# How we select the nodes. NONE means no selection.
MIXED_SELECTIONS = ("BEFORE_LAST_CONV", "AFTER_LAST_CONV", "NONE")

# Main quantization type to (Conv precision, depthwise Conv precision). A depthwise Conv is
# never MX6: it takes the other precision of the main type, FP32 (excluded) under MX6.
_MAIN_TYPE_CONV_PRECISIONS = {
    "VINT8": ("VINT8", "VINT8"),
    "MX6": ("MX6", "FP32"),
    "MX6_BF16": ("MX6", "BF16"),
    "BF16": ("BF16", "BF16"),
    "MX6_VINT8": ("MX6", "VINT8"),
}


# ── Mixed selection on the main config ────────────────────────────────────────


def _resolve_layer_configs_to_node_names(
    config: QConfig, model: onnx.ModelProto
) -> tuple[dict[QLayerConfig, list[str]], list[str]]:
    """Express the per-op-type and per-node rules of *config* as node names.

    The mixed selection removes nodes by name, so an op-type rule such as ``["Concat"]`` is
    replaced by the names of the ``Concat`` nodes of *model*.

    Example with MX6_BF16 on a model (conv1, bn, relu1, cat_in [Concat], conv2, split_node, add):

    - ``layer_type_config = {MX6_layer: ["Concat"]}``
    - ``specific_layer_config = {MX6_layer: ["conv1", "conv2"]}``
    - result: ``({MX6_layer: ["cat_in", "conv1", "conv2"]}, [])``

    The mixed selection with ``BEFORE_LAST_CONV`` then strips ``{conv2, split_node, add}`` from
    the result, keeping ``{MX6_layer: ["cat_in", "conv1"]}`` in MX6.

    :return: the node names of each ``QLayerConfig``, and the names of the nodes excluded by
        op type.
    :raises ValueError: when a node matched by an op-type rule has no name.
    """
    layer_configs: dict[QLayerConfig, list[str]] = {}
    excluded: list[str] = []
    for layer_config, op_types in (config.layer_type_config or {}).items():
        names = []
        for node in model.graph.node:
            if node.op_type in op_types:
                if not node.name:
                    raise ValueError(f"A {node.op_type} node has no name; name every node before a mixed selection.")
                names.append(node.name)
        if layer_config is None:
            excluded += names
        else:
            layer_configs.setdefault(layer_config, []).extend(names)
    for layer_config, names in (config.specific_layer_config or {}).items():
        layer_configs.setdefault(layer_config, []).extend(names)  # type: ignore[arg-type]
    return layer_configs, excluded


def _bf16_layer_configs(selected: list[ir.Node]) -> dict[QLayerConfig, list[str]]:
    """Return the BF16 layer configs of the selected nodes.

    ``output_tensors=None``: a tensor between a main-precision producer and a BF16 consumer
    keeps the producer's quantization and is cast to BF16. A graph output has no consumer
    to set its precision, so the nodes producing one carry an explicit BF16 output spec.
    """
    output_producers = [node.name for node in selected if any(out.is_graph_output() for out in node.outputs)]
    inner = [node.name for node in selected if node.name not in set(output_producers)]
    layer_configs: dict[QLayerConfig, list[str]] = {}
    if inner:
        layer_configs[
            QLayerConfig(input_tensors=BFloat16Spec(), output_tensors=None, bias=BFloat16Spec(), weight=BFloat16Spec())
        ] = inner
    if output_producers:
        # With a uniform global_config, graph outputs get the same precision as everything else.
        # Here only a subset is BF16, so graph outputs have no BF16 consumer to set their
        # precision; we force it with output_tensors=BFloat16Spec.
        layer_configs[
            QLayerConfig(
                input_tensors=BFloat16Spec(), output_tensors=BFloat16Spec(), bias=BFloat16Spec(), weight=BFloat16Spec()
            )
        ] = output_producers
    return layer_configs


def _apply_mixed_selection(
    config: QConfig, model: onnx.ModelProto, main_type: str, mixed_quantization_type: str, mixed_selection: str
) -> QConfig:
    """Return a new QConfig built from the main *config*, with the last-Conv selection in the mixed precision.

    The selected nodes are taken out of the main config, then set to BF16 or excluded (FP32).
    *main_type*, the main quantization type of *config*, sets the precision of its Convs and
    depthwise Convs, and so which activations are fused into them.
    """
    walk = walk_last_convs(model, *_MAIN_TYPE_CONV_PRECISIONS[main_type])
    if mixed_selection == "BEFORE_LAST_CONV":
        # The last Convs and everything after them, so the activation is selected, fused or not.
        selected = walk.tail + walk.last_conv_with_fused_act
    else:
        # AFTER_LAST_CONV: only what comes after the last Convs. This is where fusion matters: a fused
        # activation is part of its Conv and not in the tail; an unfused activation is in the tail.
        selected = walk.tail
    selected_names = {node.name for node in selected}

    layer_configs, excluded_by_op_type = _resolve_layer_configs_to_node_names(config, model)
    specific_layer_config = {
        layer_config: kept
        for layer_config, names in layer_configs.items()
        if (kept := [name for name in names if name not in selected_names])
    }
    exclude = [
        entry
        for entry in [*config.exclude, *excluded_by_op_type]
        if not (isinstance(entry, str) and entry in selected_names)
    ]
    if mixed_quantization_type == "BF16":
        specific_layer_config.update(_bf16_layer_configs(selected))
    elif mixed_quantization_type == "FP32":
        # FP32: Quark has no FP32Spec, so we exclude the nodes to keep them unquantized.
        exclude += [node.name for node in selected]
    else:
        raise ValueError(f"Unsupported mixed_quantization_type: {mixed_quantization_type!r}. Supported: FP32, BF16.")
    if not selected:
        logger.info(f"{mixed_selection}: no node selected, the main config is returned.")

    _check_q_config(config)
    return QConfig(
        global_config=config.global_config,
        specific_layer_config=specific_layer_config,  # type: ignore[arg-type]
        exclude=exclude,
        extra_options=config.extra_options,
    )


# ── Public API ────────────────────────────────────────────────────────────────


def _resolve_choice(parameter: str, value: str, accepted: tuple[str, ...]) -> str:
    key = value.upper()
    if key not in accepted:
        raise ValueError(f"Unsupported {parameter}: {value!r}. Supported: {list(accepted)}")
    return key


def generate_qconfig(
    model: onnx.ModelProto | str | Path,
    main_quantization_type: str = "VINT8",
    mixed_quantization_type: str = "NONE",
    mixed_selection: str = "BEFORE_LAST_CONV",
) -> QConfig:
    """Return a QConfig for *model*: a main quantization type, optionally mixed after the last Convs.

    The QConfig names the nodes of *model* and skips Quark's graph preprocessing
    (``SkipPreprocess=True``), which would rename them: give it the model returned by
    ``preprocess_model``, and quantize that model.

    :param model: the model to quantize, or its path.
    :param str main_quantization_type: "VINT8" (default), "MX6", "MX6_BF16", "BF16" or
        "MX6_VINT8". In "MX6_BF16" and "MX6_VINT8" the global precision is BF16 and VINT8,
        with MX6 on the Convs and the nodes detected around them. A depthwise Conv is never
        MX6: it takes the global precision, and is excluded (FP32) under "MX6". In "MX6_BF16"
        the output of an MX6 Conv and of its fused activation stays in bf16, and is converted
        to MX6 only for a consumer that is a Conv, as the device does.
    :param str mixed_quantization_type: "NONE" (default), "FP32" or "BF16": the precision of
        the selected nodes.
    :param str mixed_selection: "BEFORE_LAST_CONV" (default) selects the last Convs and the
        nodes after them; "AFTER_LAST_CONV" selects the nodes after the last Convs; "NONE"
        selects no node, and the main config is returned whatever *mixed_quantization_type*.
    :return: the quantization config.
    :raises ValueError: on a value outside the accepted ones (case-insensitive).
    """
    main_key = _resolve_choice("main_quantization_type", main_quantization_type, tuple(_MAIN_TYPE_BUILDERS))
    mixed_key = _resolve_choice("mixed_quantization_type", mixed_quantization_type, MIXED_QUANTIZATION_TYPES)
    selection_key = _resolve_choice("mixed_selection", mixed_selection, MIXED_SELECTIONS)
    if not isinstance(model, onnx.ModelProto):
        model = onnx.load(str(model))
    config = _MAIN_TYPE_BUILDERS[main_key](model)
    # The config names the nodes of model; Quark's preprocessing would rename some of them.
    config.extra_options.setdefault("extra_options", {})["SkipPreprocess"] = True
    if mixed_key == "NONE" or selection_key == "NONE":
        return config
    return _apply_mixed_selection(config, model, main_key, mixed_key, selection_key)
