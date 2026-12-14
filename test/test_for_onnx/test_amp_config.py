#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import pytest

from quark.onnx.algorithm.mprecision.mprecision_config import AutoMixprecisionConfig
from quark.onnx.quantization.config.legacy_arguments import convert_legacy_arguments
from quark.onnx.quantization.config.spec import Int8Spec, QLayerConfig


def _make_config(**kwargs) -> AutoMixprecisionConfig:
    return AutoMixprecisionConfig(
        target_layer_config=QLayerConfig(activation=Int8Spec(), weight=Int8Spec()),
        **kwargs,
    )


def test_default_target_op_types():
    cfg = _make_config()
    assert "Conv" in cfg.target_op_type
    assert "MatMul" in cfg.target_op_type


def test_get_options_contains_the_legacy_keys():
    # get_options() is deprecated; it returns the extra_options the config replaces.
    cfg = _make_config(metric_threshold=0.3, data_size=10)
    amp = cfg.get_options()["AutoMixprecision"]
    assert amp["MetricThreshold"] == 0.3
    assert amp["DataSize"] == 10


def test_metric_threshold_none_stored():
    cfg = _make_config(metric_threshold=None)
    assert cfg.metric_threshold is None
    assert cfg.get_options()["AutoMixprecision"]["MetricThreshold"] is None


def test_legacy_keys_override_the_config_they_used_to_configure():
    # A legacy key in extra_options wins over the field of the config, as it always did --
    # on the copy the run uses, never on the caller's config.
    cfg = _make_config(data_size=10)
    extra = {"AutoMixprecision": {"DataSize": 999}}
    (converted,) = convert_legacy_arguments({}, extra, [cfg])
    assert converted.data_size == 999
    assert cfg.data_size == 10
    assert extra == {"AutoMixprecision": {"DataSize": 999}}


def test_target_layer_config_none_is_stored():
    # AutoMixprecisionConfig does not validate target_layer_config at
    # construction; None is stored and serialized as-is.
    cfg = AutoMixprecisionConfig(target_layer_config=None)
    assert cfg.target_layer_config is None
    assert cfg.get_options()["AutoMixprecision"]["TargetLayerConfig"] is None


def test_target_layer_config_accepts_the_dict_form():
    target = QLayerConfig(activation=Int8Spec(), weight=Int8Spec())
    cfg = AutoMixprecisionConfig(target_layer_config=target.to_dict())
    assert isinstance(cfg.target_layer_config, QLayerConfig)


def test_name_attribute():
    cfg = _make_config()
    assert cfg.name == "auto_mixprecision"


def test_worker_num_default_is_one():
    cfg = _make_config()
    assert cfg.worker_num == 1


def test_worker_num_custom():
    cfg = _make_config(worker_num=4)
    assert cfg.worker_num == 4
    assert cfg.get_options()["AutoMixprecision"]["WorkerNum"] == 4


def test_metric_optimize_object_invalid_raises():
    with pytest.raises(ValueError, match="metric_optimize_object"):
        _make_config(metric_optimize_object="invalid")


def test_metric_optimize_object_valid_values():
    for direction in ("speed", "quality"):
        cfg = _make_config(metric_optimize_object=direction)
        assert cfg.metric_optimize_object == direction


def test_shared_param_mode_invalid_raises():
    with pytest.raises(ValueError, match="shared_param_mode"):
        _make_config(shared_param_mode="invalid")


def test_shared_param_mode_valid_values():
    for mode in ("propagate", "unshare"):
        cfg = _make_config(shared_param_mode=mode)
        assert cfg.shared_param_mode == mode


def test_include_auto_mp_without_a_target_layer_config_converts_to_a_config_with_none():
    # The legacy flag with no TargetLayerConfig still converts; the algorithm warns and
    # returns the quantized model unchanged when it runs (see the test below).
    (cfg,) = convert_legacy_arguments({"include_auto_mp": True}, {"AutoMixprecision": {}}, [])
    assert isinstance(cfg, AutoMixprecisionConfig)
    assert cfg.target_layer_config is None


def test_auto_mixprecision_returns_quant_model_when_no_data_reader():
    """auto_mixprecision warns and returns the quantized model unchanged when
    data_reader is None."""
    import unittest

    import onnx

    from quark.onnx.algorithm.mprecision.auto_mixprecision import auto_mixprecision

    quant_proto = onnx.ModelProto()
    with unittest.TestCase().assertLogs(
        "quark.onnx.algorithm.mprecision.auto_mixprecision_screen", level="WARNING"
    ) as cm:
        result = auto_mixprecision(
            float_model=onnx.ModelProto(),
            quant_model=quant_proto,
            use_external_data_format=False,
            data_reader=None,
            tensors_range=None,
            config=_make_config(),
        )
    assert result is quant_proto
    assert any("No data reader" in m for m in cm.output)


def test_auto_mixprecision_returns_quant_model_when_no_target_layer_config():
    """auto_mixprecision warns and returns the quantized model unchanged when
    the config has no target_layer_config."""
    import unittest

    import onnx

    from quark.onnx.algorithm.mprecision.auto_mixprecision import auto_mixprecision

    quant_proto = onnx.ModelProto()
    with unittest.TestCase().assertLogs(
        "quark.onnx.algorithm.mprecision.auto_mixprecision_screen", level="WARNING"
    ) as cm:
        result = auto_mixprecision(
            float_model=onnx.ModelProto(),
            quant_model=quant_proto,
            use_external_data_format=False,
            data_reader=object(),  # non-None, passes the data_reader check
            tensors_range=None,
            config=AutoMixprecisionConfig(target_layer_config=None),
        )
    assert result is quant_proto
    assert any("No target_layer_config" in m for m in cm.output)
