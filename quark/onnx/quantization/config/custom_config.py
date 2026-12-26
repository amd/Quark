#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import copy
from typing import Any

from onnxruntime.quantization.calibrate import CalibrationMethod
from onnxruntime.quantization.quant_utils import QuantFormat, QuantType

from quark.onnx.calibration.methods import PowerOfTwoMethod
from quark.onnx.quantization.quant_utils import ExtendedQuantFormat, ExtendedQuantType

from .algorithm import AdaQuantConfig, AdaRoundConfig
from .config import QConfig
from .legacy import QuantizationConfig
from .spec import (
    BFloat16Spec,
    BFP16Spec,
    FP8E4M3FNSpec,
    Int8Spec,
    Int16Spec,
    MXInt8Spec,
    QLayerConfig,
    QuantGranularity,
    XInt8Spec,
)

DEFAULT_ADAROUND_PARAMS = {
    "DataSize": 1000,
    "FixedSeed": 1705472343,
    "BatchSize": 2,
    "NumIterations": 1000,
    "LearningRate": 0.1,
    "OptimAlgorithm": "adaround",
    "OptimDevice": "cpu",
    "InferDevice": "cpu",
    "EarlyStop": True,
}

DEFAULT_ADAQUANT_PARAMS = {
    "DataSize": 1000,
    "FixedSeed": 1705472343,
    "BatchSize": 2,
    "NumIterations": 1000,
    "LearningRate": 0.00001,
    "OptimAlgorithm": "adaquant",
    "OptimDevice": "cpu",
    "InferDevice": "cpu",
    "EarlyStop": True,
}

DEFAULT_BFP_PARAMS = {
    "bfp_method": "to_bfp",
    "axis": 1,
    "bit_width": 16,
    "block_size": 8,
    "rounding_mode": 2,
}

DEFAULT_MICROEXPONENTS_PARAMS = {
    "bfp_method": "to_bfp_prime",
    "axis": 1,
    "bit_width": 13,
    "block_size": 16,
    "sub_block_size": 2,
    "sub_block_shift_bits": 1,
    "rounding_mode": 2,
}

DEFAULT_MICROSCALING_PARAMS = {
    "element_dtype": "int8",
    "axis": 1,
    "block_size": 32,
    "rounding_mode": 2,
}

# configs for new api
adaround_algo = AdaRoundConfig(
    learning_rate=0.1,
    num_iterations=1000,
)

adaquant_algo = AdaQuantConfig(
    learning_rate=0.00001,
    num_iterations=3000,
)

XINT8_QCONFIG = QConfig(
    global_config=QLayerConfig(input_tensors=XInt8Spec(), weight=XInt8Spec()),
    extra_options={"ForceQuantizeNoInputCheck": True},
)

XINT8_ADAROUND_QCONFIG = QConfig(
    global_config=QLayerConfig(input_tensors=XInt8Spec(), weight=XInt8Spec()),
    algo_config=[adaround_algo],
    extra_options={"ForceQuantizeNoInputCheck": True},
)

XINT8_ADAQUANT_QCONFIG = QConfig(
    global_config=QLayerConfig(input_tensors=XInt8Spec(), weight=XInt8Spec()),
    algo_config=[adaquant_algo],
    extra_options={"ForceQuantizeNoInputCheck": True},
)

# VINT8 mirrors the legacy VINT8_CONFIG (see below) in the new QConfig API. It uses int8
# symmetric power-of-2 (MinMSE) quantization for both input_tensors and weights, but unlike
# XINT8 it targets VAIML: NPU CNN is disabled and model optimization is turned off, with a
# set of graph conversions tailored for that deployment path. Scalar Div folding into
# MatMul/Gemm is on so attention scaling does not stay as a separate Div node.
VINT8_QCONFIG = QConfig(
    global_config=QLayerConfig(input_tensors=XInt8Spec(), weight=XInt8Spec()),
    extra_options={
        "OptimizeModel": False,
        "EnableNPUCnn": False,
        "UseRandomData": True,
        "FoldDivIntoMatMul": True,
        "ConvertBNToConv": True,
        "ConvertSigmoidToHardSigmoid": False,
        "ConvertClipToRelu": True,
        "ConvertSplitToSlice": True,
        "SplitLargeKernelPool": False,
        "ReplaceClip6Relu": True,
        "ConvertReduceMeanToGlobalAvgPool": False,
        "RemoveQDQConvClip": False,
        "RemoveQDQConvPRelu": False,
        "RemoveQDQConvRelu": False,
        "RemoveQDQConvLeakyRelu": False,
        "Int32Bias": False,
        "DedicatedQDQPair": True,
        "QuantizeAllOpTypes": True,
    },
)

A8W8_QCONFIG = QConfig(
    global_config=QLayerConfig(input_tensors=Int8Spec(), weight=Int8Spec()),
    extra_options={"ForceQuantizeNoInputCheck": True, "AlignSlice": False, "FoldRelu": True, "AlignConcat": True},
)

A8W8_ADAROUND_QCONFIG = QConfig(
    global_config=QLayerConfig(input_tensors=Int8Spec(), weight=Int8Spec()),
    algo_config=[adaround_algo],
    extra_options={"ForceQuantizeNoInputCheck": True, "AlignSlice": False, "FoldRelu": True, "AlignConcat": True},
)

A8W8_ADAQUANT_QCONFIG = QConfig(
    global_config=QLayerConfig(input_tensors=Int8Spec(), weight=Int8Spec()),
    algo_config=[adaquant_algo],
    extra_options={"ForceQuantizeNoInputCheck": True, "AlignSlice": False, "FoldRelu": True, "AlignConcat": True},
)

A16W8_QCONFIG = QConfig(
    QLayerConfig(input_tensors=Int16Spec(), weight=Int8Spec()),
    extra_options={
        "ForceQuantizeNoInputCheck": True,
        "AlignSlice": False,
        "FoldRelu": True,
        "AlignConcat": True,
        "AlignEltwiseQuantType": True,
    },
)

A16W8_ADAROUND_QCONFIG = QConfig(
    QLayerConfig(input_tensors=Int16Spec(), weight=Int8Spec()),
    algo_config=[adaround_algo],
    extra_options={
        "ForceQuantizeNoInputCheck": True,
        "AlignSlice": False,
        "FoldRelu": True,
        "AlignConcat": True,
        "AlignEltwiseQuantType": True,
    },
)

A16W8_ADAQUANT_QCONFIG = QConfig(
    QLayerConfig(input_tensors=Int16Spec(), weight=Int8Spec()),
    algo_config=[adaquant_algo],
    extra_options={
        "ForceQuantizeNoInputCheck": True,
        "AlignSlice": False,
        "FoldRelu": True,
        "AlignConcat": True,
        "AlignEltwiseQuantType": True,
    },
)

BF16_QCONFIG = QConfig(
    QLayerConfig(input_tensors=BFloat16Spec(), weight=BFloat16Spec()), extra_options={"ForceQuantizeNoInputCheck": True}
)

BFP16_QCONFIG = QConfig(QLayerConfig(input_tensors=BFP16Spec(), weight=BFP16Spec()))

# The QConfig form of FP8_CONFIG (see the long comment beside that definition for what the
# recipe does and the two side effects of the 'fp8' Shapeshifter template). Settings the
# legacy config spells out in extra_options are derived from the specs here: MinMax calibration
# and symmetric activations come from the input spec, and per_channel comes from the weight
# spec's Channel granularity.
FP8_QCONFIG = QConfig(
    global_config=QLayerConfig(
        input_tensors=FP8E4M3FNSpec(),
        weight=FP8E4M3FNSpec(quant_granularity=QuantGranularity.Channel),
    ),
    OpTypesToQuantize=["Conv", "ConvTranspose", "Gemm", "MatMul", "Relu", "LeakyRelu", "Clip"],
    ShapeShifterYaml="fp8",
    QuantizeFP16=True,
    UseFP32Scale=False,
    ForceQuantizeNoInputCheck=True,
    QuantizeBias=False,
)


# configs for pro
UINT8_DYNAMIC_QUANT_CONFIG = QuantizationConfig(weight_type=QuantType.QUInt8, use_dynamic_quant=True)

XINT8_CONFIG = QuantizationConfig(
    calibrate_method=PowerOfTwoMethod.MinMSE,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    enable_npu_cnn=True,
    extra_options={"ActivationSymmetric": True, "ForceQuantizeNoInputCheck": True},
)

XINT8_WEIGHTSONLY_ADAROUND_CONFIG = QuantizationConfig(
    calibrate_method=PowerOfTwoMethod.MinMSE,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    enable_npu_cnn=True,
    include_fast_ft=True,
    extra_options={"ActivationSymmetric": True, "WeightsOnly": True, "FastFinetune": DEFAULT_ADAROUND_PARAMS},
)

XINT8_ADAROUND_CONFIG = QuantizationConfig(
    calibrate_method=PowerOfTwoMethod.MinMSE,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    enable_npu_cnn=True,
    include_fast_ft=True,
    extra_options={
        "ActivationSymmetric": True,
        "ForceQuantizeNoInputCheck": True,
        "FastFinetune": DEFAULT_ADAROUND_PARAMS,
    },
)

XINT8_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=PowerOfTwoMethod.MinMSE,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    enable_npu_cnn=True,
    include_fast_ft=True,
    extra_options={
        "ActivationSymmetric": True,
        "ForceQuantizeNoInputCheck": True,
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

VINT8_CONFIG = QuantizationConfig(
    calibrate_method=PowerOfTwoMethod.MinMSE,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
    optimize_model=False,
    extra_options={
        "ActivationSymmetric": True,
        "UseRandomData": True,
        "FoldDivIntoMatMul": True,
        "ConvertBNToConv": True,
        "ConvertSigmoidToHardSigmoid": False,
        "ConvertClipToRelu": True,
        "ConvertSplitToSlice": True,
        "SplitLargeKernelPool": False,
        "ReplaceClip6Relu": True,
        "ConvertReduceMeanToGlobalAvgPool": False,
        "RemoveQDQConvClip": False,
        "RemoveQDQConvPRelu": False,
        "RemoveQDQConvRelu": False,
        "RemoveQDQConvLeakyRelu": False,
        "Int32Bias": False,
        "DedicatedQDQPair": True,
        "QuantizeAllOpTypes": True,
    },
)

S8S8_AAWS_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
    extra_options={"Percentile": 99.9999, "ForceQuantizeNoInputCheck": True},
)

S8S8_AAWS_ADAROUND_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
    include_fast_ft=True,
    extra_options={"Percentile": 99.9999, "ForceQuantizeNoInputCheck": True, "FastFinetune": DEFAULT_ADAROUND_PARAMS},
)

S8S8_AAWS_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
    include_fast_ft=True,
    extra_options={"Percentile": 99.9999, "ForceQuantizeNoInputCheck": True, "FastFinetune": DEFAULT_ADAQUANT_PARAMS},
)

U8S8_AAWS_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    extra_options={"ForceQuantizeNoInputCheck": True},
)

U8S8_AAWS_ADAROUND_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    include_fast_ft=True,
    extra_options={"ForceQuantizeNoInputCheck": True, "FastFinetune": DEFAULT_ADAROUND_PARAMS},
)

U8S8_AAWS_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    include_fast_ft=True,
    extra_options={"ForceQuantizeNoInputCheck": True, "FastFinetune": DEFAULT_ADAQUANT_PARAMS},
)

U8U8_AAWA_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QUInt8,
    extra_options={"ActivationSymmetric": False, "ForceQuantizeNoInputCheck": True, "WeightSymmetric": False},
)

S16S8_ASWS_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QInt16,
    weight_type=QuantType.QInt8,
    extra_options={"ActivationSymmetric": True, "ForceQuantizeNoInputCheck": True},
)

S16S8_ASWS_ADAROUND_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QInt16,
    weight_type=QuantType.QInt8,
    include_fast_ft=True,
    extra_options={
        "ActivationSymmetric": True,
        "ForceQuantizeNoInputCheck": True,
        "FastFinetune": DEFAULT_ADAROUND_PARAMS,
    },
)

S16S8_ASWS_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QInt16,
    weight_type=QuantType.QInt8,
    include_fast_ft=True,
    extra_options={
        "ActivationSymmetric": True,
        "ForceQuantizeNoInputCheck": True,
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

A8W8_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
    extra_options={
        "ActivationSymmetric": True,
        "ForceQuantizeNoInputCheck": True,
        "AlignSlice": False,
        "FoldRelu": True,
        "AlignConcat": True,
    },
)

A8W8_ADAROUND_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
    include_fast_ft=True,
    extra_options={
        "ActivationSymmetric": True,
        "ForceQuantizeNoInputCheck": True,
        "AlignSlice": False,
        "FoldRelu": True,
        "AlignConcat": True,
        "FastFinetune": DEFAULT_ADAROUND_PARAMS,
    },
)

A8W8_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
    include_fast_ft=True,
    extra_options={
        "ActivationSymmetric": True,
        "ForceQuantizeNoInputCheck": True,
        "AlignSlice": False,
        "FoldRelu": True,
        "AlignConcat": True,
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

A16W8_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QInt16,
    weight_type=QuantType.QInt8,
    extra_options={
        "ActivationSymmetric": True,
        "ForceQuantizeNoInputCheck": True,
        "AlignSlice": False,
        "FoldRelu": True,
        "AlignConcat": True,
        "AlignEltwiseQuantType": True,
    },
)

A16W8_ADAROUND_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QInt16,
    weight_type=QuantType.QInt8,
    include_fast_ft=True,
    extra_options={
        "ActivationSymmetric": True,
        "ForceQuantizeNoInputCheck": True,
        "AlignSlice": False,
        "FoldRelu": True,
        "AlignConcat": True,
        "AlignEltwiseQuantType": True,
        "FastFinetune": DEFAULT_ADAROUND_PARAMS,
    },
)

A16W8_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QInt16,
    weight_type=QuantType.QInt8,
    include_fast_ft=True,
    extra_options={
        "ActivationSymmetric": True,
        "ForceQuantizeNoInputCheck": True,
        "AlignSlice": False,
        "FoldRelu": True,
        "AlignConcat": True,
        "AlignEltwiseQuantType": True,
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

U16S8_AAWS_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QUInt16,
    weight_type=QuantType.QInt8,
    extra_options={"ForceQuantizeNoInputCheck": True},
)

U16S8_AAWS_ADAROUND_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QUInt16,
    weight_type=QuantType.QInt8,
    include_fast_ft=True,
    extra_options={"ForceQuantizeNoInputCheck": True, "FastFinetune": DEFAULT_ADAROUND_PARAMS},
)

U16S8_AAWS_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QUInt16,
    weight_type=QuantType.QInt8,
    include_fast_ft=True,
    extra_options={"ForceQuantizeNoInputCheck": True, "FastFinetune": DEFAULT_ADAQUANT_PARAMS},
)

FP16_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QFloat16,
    weight_type=ExtendedQuantType.QFloat16,
    extra_options={"ForceQuantizeNoInputCheck": True},
)

FP16_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QFloat16,
    weight_type=ExtendedQuantType.QFloat16,
    include_fast_ft=True,
    extra_options={"ForceQuantizeNoInputCheck": True, "FastFinetune": DEFAULT_ADAQUANT_PARAMS},
)

BF16_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFloat16,
    weight_type=ExtendedQuantType.QBFloat16,
    extra_options={"QuantizeAllOpTypes": True, "ForceQuantizeNoInputCheck": True},
)

BF16_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFloat16,
    weight_type=ExtendedQuantType.QBFloat16,
    include_fast_ft=True,
    extra_options={
        "QuantizeAllOpTypes": True,
        "ForceQuantizeNoInputCheck": True,
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

BFP16_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFP,
    weight_type=ExtendedQuantType.QBFP,
    extra_options={
        "BFPAttributes": {**DEFAULT_BFP_PARAMS},
    },
)

BFP16_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFP,
    weight_type=ExtendedQuantType.QBFP,
    include_fast_ft=True,
    extra_options={
        "BFPAttributes": {**DEFAULT_BFP_PARAMS},
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

MX4_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFP,
    weight_type=ExtendedQuantType.QBFP,
    extra_options={
        "BFPAttributes": {**DEFAULT_MICROEXPONENTS_PARAMS, "bit_width": 11},
    },
)

MX4_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFP,
    weight_type=ExtendedQuantType.QBFP,
    include_fast_ft=True,
    extra_options={
        "BFPAttributes": {**DEFAULT_MICROEXPONENTS_PARAMS, "bit_width": 11},
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

MX6_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFP,
    weight_type=ExtendedQuantType.QBFP,
    extra_options={
        "BFPAttributes": {**DEFAULT_MICROEXPONENTS_PARAMS, "bit_width": 13},
    },
)

MX6_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFP,
    weight_type=ExtendedQuantType.QBFP,
    include_fast_ft=True,
    extra_options={
        "BFPAttributes": {**DEFAULT_MICROEXPONENTS_PARAMS, "bit_width": 13},
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

MX9_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFP,
    weight_type=ExtendedQuantType.QBFP,
    extra_options={
        "BFPAttributes": {**DEFAULT_MICROEXPONENTS_PARAMS, "bit_width": 16},
    },
)

MX9_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFP,
    weight_type=ExtendedQuantType.QBFP,
    include_fast_ft=True,
    extra_options={
        "BFPAttributes": {**DEFAULT_MICROEXPONENTS_PARAMS, "bit_width": 16},
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

MXFP8E5M2_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QMX,
    weight_type=ExtendedQuantType.QMX,
    extra_options={
        "MXAttributes": {**DEFAULT_MICROSCALING_PARAMS, "element_dtype": "fp8_e5m2"},
    },
)

MXFP8E5M2_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QMX,
    weight_type=ExtendedQuantType.QMX,
    include_fast_ft=True,
    extra_options={
        "MXAttributes": {**DEFAULT_MICROSCALING_PARAMS, "element_dtype": "fp8_e5m2"},
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

MXFP8E4M3_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QMX,
    weight_type=ExtendedQuantType.QMX,
    extra_options={
        "MXAttributes": {**DEFAULT_MICROSCALING_PARAMS, "element_dtype": "fp8_e4m3"},
    },
)

MXFP8E4M3_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QMX,
    weight_type=ExtendedQuantType.QMX,
    include_fast_ft=True,
    extra_options={
        "MXAttributes": {**DEFAULT_MICROSCALING_PARAMS, "element_dtype": "fp8_e4m3"},
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

MXFP6E3M2_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QMX,
    weight_type=ExtendedQuantType.QMX,
    extra_options={
        "MXAttributes": {**DEFAULT_MICROSCALING_PARAMS, "element_dtype": "fp6_e3m2"},
    },
)

MXFP6E3M2_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QMX,
    weight_type=ExtendedQuantType.QMX,
    include_fast_ft=True,
    extra_options={
        "MXAttributes": {**DEFAULT_MICROSCALING_PARAMS, "element_dtype": "fp6_e3m2"},
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

MXFP6E2M3_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QMX,
    weight_type=ExtendedQuantType.QMX,
    extra_options={
        "MXAttributes": {**DEFAULT_MICROSCALING_PARAMS, "element_dtype": "fp6_e2m3"},
    },
)

MXFP6E2M3_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QMX,
    weight_type=ExtendedQuantType.QMX,
    include_fast_ft=True,
    extra_options={
        "MXAttributes": {**DEFAULT_MICROSCALING_PARAMS, "element_dtype": "fp6_e2m3"},
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

MXFP4E2M1_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QMX,
    weight_type=ExtendedQuantType.QMX,
    extra_options={
        "MXAttributes": {**DEFAULT_MICROSCALING_PARAMS, "element_dtype": "fp4_e2m1"},
    },
)

MXFP4E2M1_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QMX,
    weight_type=ExtendedQuantType.QMX,
    include_fast_ft=True,
    extra_options={
        "MXAttributes": {**DEFAULT_MICROSCALING_PARAMS, "element_dtype": "fp4_e2m1"},
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

MXINT8_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QMX,
    weight_type=ExtendedQuantType.QMX,
    extra_options={
        "MXAttributes": {**DEFAULT_MICROSCALING_PARAMS, "element_dtype": "int8"},
    },
)

MXINT8_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QMX,
    weight_type=ExtendedQuantType.QMX,
    include_fast_ft=True,
    extra_options={
        "MXAttributes": {**DEFAULT_MICROSCALING_PARAMS, "element_dtype": "int8"},
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

S16S16_MIXED_S8S8_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QInt16,
    weight_type=ExtendedQuantType.QInt16,
    include_auto_mp=True,
    extra_options={
        "Percentile": 99.9999,
        "Int32Bias": False,
        "Int16Bias": False,
        "WeightSymmetric": True,
        "ActivationSymmetric": False,
        "ForceQuantizeNoInputCheck": True,
        "AutoMixprecision": {
            "TargetLayerConfig": QLayerConfig(input_tensors=Int8Spec(), weight=Int8Spec(), bias=Int8Spec()),
        },
    },
)

BF16_MIXED_BFP16_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFloat16,
    weight_type=ExtendedQuantType.QBFloat16,
    include_auto_mp=True,
    extra_options={
        "ActivationSymmetric": True,
        "QuantizeBias": False,
        "DedicateDQNode": True,
        "CalibDataSize": 1,
        "AutoMixprecision": {
            "TargetLayerConfig": QLayerConfig(input_tensors=BFP16Spec(), weight=BFP16Spec(), bias=BFP16Spec()),
            "DualQuantNodes": True,
        },
    },
)

BF16_MIXED_BFP16_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFloat16,
    weight_type=ExtendedQuantType.QBFloat16,
    include_auto_mp=True,
    include_fast_ft=True,
    extra_options={
        "ActivationSymmetric": True,
        "QuantizeBias": False,
        "DedicateDQNode": True,
        "CalibDataSize": 1,
        "AutoMixprecision": {
            "TargetLayerConfig": QLayerConfig(input_tensors=BFP16Spec(), weight=BFP16Spec(), bias=BFP16Spec()),
            "DualQuantNodes": True,
        },
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

BF16_MIXED_MXINT8_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFloat16,
    weight_type=ExtendedQuantType.QBFloat16,
    include_auto_mp=True,
    extra_options={
        "ActivationSymmetric": True,
        "QuantizeBias": False,
        "DedicateDQNode": True,
        "CalibDataSize": 1,
        "AutoMixprecision": {
            "TargetLayerConfig": QLayerConfig(input_tensors=MXInt8Spec(), weight=MXInt8Spec(), bias=MXInt8Spec()),
            "DualQuantNodes": True,
        },
    },
)

BF16_MIXED_MXINT8_ADAQUANT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFloat16,
    weight_type=ExtendedQuantType.QBFloat16,
    include_auto_mp=True,
    include_fast_ft=True,
    extra_options={
        "ActivationSymmetric": True,
        "QuantizeBias": False,
        "DedicateDQNode": True,
        "CalibDataSize": 1,
        "AutoMixprecision": {
            "TargetLayerConfig": QLayerConfig(input_tensors=MXInt8Spec(), weight=MXInt8Spec(), bias=MXInt8Spec()),
            "DualQuantNodes": True,
        },
        "FastFinetune": DEFAULT_ADAQUANT_PARAMS,
    },
)

BF16_BFP16_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFloat16,
    weight_type=ExtendedQuantType.QBFP,
    extra_options={
        "BFPAttributes": {**DEFAULT_BFP_PARAMS},
    },
)

BF16_MXINT8_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFloat16,
    weight_type=ExtendedQuantType.QMX,
    extra_options={
        "MXAttributes": {**DEFAULT_MICROSCALING_PARAMS},
    },
)

MX9_INT8_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QBFP,
    weight_type=QuantType.QInt8,
    extra_options={
        "BFPAttributes": {**DEFAULT_MICROEXPONENTS_PARAMS, "bit_width": 16},
    },
)

# FP8 E4M3FN on the GEMM-core operators, FP16 everywhere else, with no FP32 tensor left in the
# output graph. The 'fp8' Shapeshifter template does the preparation the recipe needs -- raise
# the opset to the FP8 floor, fold BatchNorm while the graph is still FP32, then convert the whole
# graph to FP16 -- so this config accepts an ordinary FP32 model. See
# tutorials/onnx/ryzen_ai/fp8_quantization/onnx_ryzen_ai_fp8_fp16_mixed_precision_tutorial.ipynb
# for the same pipeline built step by step.
#
# Two consequences of declaring a Shapeshifter template are worth knowing: it sets SkipPreprocess
# (the template is the single source of truth for preprocessing), and it writes the preprocessed
# float model to '<input_model_name>_preprocessed.onnx' beside the input model.
#
# quant_format is ONNX Runtime's QuantFormat.QDQ rather than ExtendedQuantFormat.QDQ: the two are
# different enum classes, and the latter additionally turns on ConvertBNToConv, ConvertSplitToSlice,
# ConvertReduceMeanToGlobalAvgPool and SplitLargeKernelPool, which this recipe does not want.
FP8_CONFIG = QuantizationConfig(
    # Distribution aborts on an FP16 graph ("Too many bins for data range") and Quark retries with
    # MinMax anyway; asking for it up front skips a wasted calibration pass.
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QFLOAT8E4M3FN,
    weight_type=QuantType.QFLOAT8E4M3FN,
    # Depthwise Conv needs no entry of its own: it is a Conv with group > 1. Relu/LeakyRelu/Clip
    # are activation-only -- they carry no weight and are quantized through their output tensor.
    op_types_to_quantize=["Conv", "ConvTranspose", "Gemm", "MatMul", "Relu", "LeakyRelu", "Clip"],
    per_channel=True,
    include_cle=False,  # cross-layer equalization divides in FP16 and overflows on an FP16 graph
    extra_options={
        "ShapeShifterYaml": "fp8",
        "ActivationSymmetric": True,
        # Set by Quark's FP16 auto-detection too, since the template has already converted the
        # graph; stated explicitly because UseFP32Scale is only honoured when it is on.
        "QuantizeFP16": True,
        "UseFP32Scale": False,  # keeps every DequantizeLinear output FP16 rather than FP32
        # Required for the activation-only targets: ONNX Runtime's pass-through quantizer only
        # acts when the operator's input is already quantized.
        "ForceQuantizeNoInputCheck": True,
        "QuantizeBias": False,  # bias stays FP16; quantizing it would force an FP32 round trip
    },
)

# configs for amateurs
INT8_CNN_DEFAULT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    extra_options={"ForceQuantizeNoInputCheck": True},
)

INT16_CNN_DEFAULT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QUInt16,
    weight_type=ExtendedQuantType.QInt16,
    extra_options={"ForceQuantizeNoInputCheck": True},
)

INT8_TRANSFORMER_DEFAULT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    enable_npu_transformer=True,
    extra_options={"CalibMovingAverage": True},
)

INT16_TRANSFORMER_DEFAULT_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.MinMax,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QUInt16,
    weight_type=ExtendedQuantType.QInt16,
    enable_npu_transformer=True,
    extra_options={"CalibMovingAverage": True},
)

INT8_CNN_ACCURATE_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    include_fast_ft=True,
    extra_options={"Percentile": 99.9999, "ForceQuantizeNoInputCheck": True, "FastFinetune": DEFAULT_ADAROUND_PARAMS},
)

INT16_CNN_ACCURATE_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QUInt16,
    weight_type=ExtendedQuantType.QInt16,
    include_fast_ft=True,
    extra_options={"Percentile": 99.9999, "ForceQuantizeNoInputCheck": True, "FastFinetune": DEFAULT_ADAROUND_PARAMS},
)

INT8_TRANSFORMER_ACCURATE_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    enable_npu_transformer=True,
    include_fast_ft=True,
    extra_options={"Percentile": 99.9999, "FastFinetune": DEFAULT_ADAROUND_PARAMS},
)

INT16_TRANSFORMER_ACCURATE_CONFIG = QuantizationConfig(
    calibrate_method=CalibrationMethod.Percentile,
    quant_format=ExtendedQuantFormat.QDQ,
    activation_type=ExtendedQuantType.QUInt16,
    weight_type=ExtendedQuantType.QInt16,
    enable_npu_transformer=True,
    include_fast_ft=True,
    extra_options={"Percentile": 99.9999, "FastFinetune": DEFAULT_ADAROUND_PARAMS},
)

MATMUL_NBITS_CONFIG = QuantizationConfig(
    extra_options={
        "UseMatMulNBits": True,
        "MatMulNBitsParams": {"GroupSize": 128, "Symmetric": True, "Bits": 4, "AccuracyLevel": 1},
    }
)

DefaultConfigMapping = {
    # configs for pro
    "UINT8_DYNAMIC_QUANT": UINT8_DYNAMIC_QUANT_CONFIG,
    "XINT8": XINT8_CONFIG,
    "XINT8_ADAROUND": XINT8_ADAROUND_CONFIG,
    "XINT8_ADAQUANT": XINT8_ADAQUANT_CONFIG,
    "VINT8": VINT8_CONFIG,
    "S8S8_AAWS": S8S8_AAWS_CONFIG,
    "S8S8_AAWS_ADAROUND": S8S8_AAWS_ADAROUND_CONFIG,
    "S8S8_AAWS_ADAQUANT": S8S8_AAWS_ADAQUANT_CONFIG,
    "U8S8_AAWS": U8S8_AAWS_CONFIG,
    "U8S8_AAWS_ADAROUND": U8S8_AAWS_ADAROUND_CONFIG,
    "U8S8_AAWS_ADAQUANT": U8S8_AAWS_ADAQUANT_CONFIG,
    "U8U8_AAWA": U8U8_AAWA_CONFIG,
    "S16S8_ASWS": S16S8_ASWS_CONFIG,
    "S16S8_ASWS_ADAROUND": S16S8_ASWS_ADAROUND_CONFIG,
    "S16S8_ASWS_ADAQUANT": S16S8_ASWS_ADAQUANT_CONFIG,
    "A8W8": A8W8_CONFIG,
    "A8W8_ADAROUND": A8W8_ADAROUND_CONFIG,
    "A8W8_ADAQUANT": A8W8_ADAQUANT_CONFIG,
    "A16W8": A16W8_CONFIG,
    "A16W8_ADAROUND": A16W8_ADAROUND_CONFIG,
    "A16W8_ADAQUANT": A16W8_ADAQUANT_CONFIG,
    "U16S8_AAWS": U16S8_AAWS_CONFIG,
    "U16S8_AAWS_ADAROUND": U16S8_AAWS_ADAROUND_CONFIG,
    "U16S8_AAWS_ADAQUANT": U16S8_AAWS_ADAQUANT_CONFIG,
    "FP16": FP16_CONFIG,
    "FP16_ADAQUANT": FP16_ADAQUANT_CONFIG,
    "BF16": BF16_CONFIG,
    "BF16_ADAQUANT": BF16_ADAQUANT_CONFIG,
    "BFP16": BFP16_CONFIG,
    "BFP16_ADAQUANT": BFP16_ADAQUANT_CONFIG,
    "MX4": MX4_CONFIG,
    "MX4_ADAQUANT": MX4_ADAQUANT_CONFIG,
    "MX6": MX6_CONFIG,
    "MX6_ADAQUANT": MX6_ADAQUANT_CONFIG,
    "MX9": MX9_CONFIG,
    "MX9_ADAQUANT": MX9_ADAQUANT_CONFIG,
    "MXFP8E5M2": MXFP8E5M2_CONFIG,
    "MXFP8E5M2_ADAQUANT": MXFP8E5M2_ADAQUANT_CONFIG,
    "MXFP8E4M3": MXFP8E4M3_CONFIG,
    "MXFP8E4M3_ADAQUANT": MXFP8E4M3_ADAQUANT_CONFIG,
    "MXFP6E3M2": MXFP6E3M2_CONFIG,
    "MXFP6E3M2_ADAQUANT": MXFP6E3M2_ADAQUANT_CONFIG,
    "MXFP6E2M3": MXFP6E2M3_CONFIG,
    "MXFP6E2M3_ADAQUANT": MXFP6E2M3_ADAQUANT_CONFIG,
    "MXFP4E2M1": MXFP4E2M1_CONFIG,
    "MXFP4E2M1_ADAQUANT": MXFP4E2M1_ADAQUANT_CONFIG,
    "MXINT8": MXINT8_CONFIG,
    "MXINT8_ADAQUANT": MXINT8_ADAQUANT_CONFIG,
    "S16S16_MIXED_S8S8": S16S16_MIXED_S8S8_CONFIG,
    "BF16_MIXED_BFP16": BF16_MIXED_BFP16_CONFIG,
    "BF16_MIXED_BFP16_ADAQUANT": BF16_MIXED_BFP16_ADAQUANT_CONFIG,
    "BF16_MIXED_MXINT8": BF16_MIXED_MXINT8_CONFIG,
    "BF16_MIXED_MXINT8_ADAQUANT": BF16_MIXED_MXINT8_ADAQUANT_CONFIG,
    "BF16_BFP16": BF16_BFP16_CONFIG,
    "BF16_MXINT8": BF16_MXINT8_CONFIG,
    "MX9_INT8": MX9_INT8_CONFIG,
    "FP8": FP8_CONFIG,
    # configs for amateur
    "INT8_CNN_DEFAULT": INT8_CNN_DEFAULT_CONFIG,
    "INT16_CNN_DEFAULT": INT16_CNN_DEFAULT_CONFIG,
    "INT8_TRANSFORMER_DEFAULT": INT8_TRANSFORMER_DEFAULT_CONFIG,
    "INT16_TRANSFORMER_DEFAULT": INT16_TRANSFORMER_DEFAULT_CONFIG,
    "INT8_CNN_ACCURATE": INT8_CNN_ACCURATE_CONFIG,
    "INT16_CNN_ACCURATE": INT16_CNN_ACCURATE_CONFIG,
    "INT8_TRANSFORMER_ACCURATE": INT8_TRANSFORMER_ACCURATE_CONFIG,
    "INT16_TRANSFORMER_ACCURATE": INT16_TRANSFORMER_ACCURATE_CONFIG,
    "MATMUL_NBITS": MATMUL_NBITS_CONFIG,
}


def get_default_config_mapping() -> dict[str, QuantizationConfig]:
    return DefaultConfigMapping


def get_default_config(config_name: str) -> Any:
    if config_name not in DefaultConfigMapping:
        raise ValueError(f"Unexpected config name: {config_name}")

    return copy.deepcopy(DefaultConfigMapping[config_name])
