#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import os
import tempfile

import pytest

from quark.torch.quantization.config.config import (
    RotationConfig,
    _load_pre_optimization_config_from_dict,
    _load_quant_algo_config_from_dict,
    load_pre_optimization_config_from_file,
    load_quant_algo_config_from_file,
)


def create_temp_file(content: str):
    with tempfile.NamedTemporaryFile(delete=False, mode="w", suffix=".json") as temp_file:
        temp_file.write(content)
    return temp_file.name


def test_load_pre_optimization_config_from_file():
    file_path = create_temp_file(
        '{"name":"smooth", "scaling_layers":[{"prev_op": "self_attn_layer_norm"}], "model_decoder_layers": "model.decoder.layers"}'
    )
    try:
        loaded_config = load_pre_optimization_config_from_file(file_path)
        assert loaded_config.model_decoder_layers == "model.decoder.layers"
    finally:
        os.unlink(file_path)


def test_load_quant_algo_config_from_file():
    file_path = create_temp_file(
        '{"name":"awq", "scaling_layers":[{"prev_op": "self_attn_layer_norm"}], "model_decoder_layers": "model.decoder.layers"}'
    )
    try:
        loaded_config = load_quant_algo_config_from_file(file_path)
        assert loaded_config.model_decoder_layers == "model.decoder.layers"
    finally:
        os.unlink(file_path)


def test_load_pre_optimization_config_from_dict():
    config_dict = {
        "name": "smooth",
        "scaling_layers": [{"prev_op": "self_attn_layer_norm"}],
        "model_decoder_layers": "model.decoder.layers",
    }
    loaded_config = _load_pre_optimization_config_from_dict(config_dict)
    assert loaded_config.model_decoder_layers == "model.decoder.layers"


def test_load_quant_algo_config_from_dict():
    config_dict = {
        "name": "awq",
        "scaling_layers": [{"prev_op": "self_attn_layer_norm"}],
        "model_decoder_layers": "model.decoder.layers",
    }
    loaded_config = _load_quant_algo_config_from_dict(config_dict)
    assert loaded_config.model_decoder_layers == "model.decoder.layers"


def test_load_rotation_config_from_dict():
    config_dict = {
        "name": "rotation",
        "scaling_layers": [{"prev_op": "self_attn_layer_norm"}],
        "model_decoder_layers": "model.decoder.layers",
    }
    loaded_config = _load_quant_algo_config_from_dict(config_dict)
    assert isinstance(loaded_config, RotationConfig)
    assert loaded_config.model_decoder_layers == "model.decoder.layers"


@pytest.mark.parametrize("load", [_load_quant_algo_config_from_dict, _load_pre_optimization_config_from_dict])
def test_the_removed_quarot_name_is_rejected(load):
    """``quarot`` was an alias that rewrote the config to ``rotation`` with r1-r4 all enabled.

    It has been removed, so both loaders now reject it outright rather than migrating it. Users
    replace it with ``"rotation"`` and the rotations they actually want.
    """
    config_dict = {
        "name": "quarot",
        "scaling_layers": [{"prev_op": "self_attn_layer_norm"}],
        "model_decoder_layers": "model.decoder.layers",
    }
    with pytest.raises(ValueError, match="Unknown algorithm name quarot"):
        load(config_dict)


def test_the_removed_random_field_is_rejected():
    """``random`` was auto-converted to ``random_r1``/``random_r2`` with a warning. That shim has
    been removed, so a config still using it fails rather than being silently migrated."""
    config_dict = {
        "name": "rotation",
        "random": True,
        "scaling_layers": [],
        "model_decoder_layers": "model.layers",
    }
    with pytest.raises(TypeError, match="random"):
        _load_quant_algo_config_from_dict(config_dict)


def test_random_r1_and_random_r2_are_set_directly():
    """The replacement spelling, which is all that is accepted now."""
    config_dict = {
        "name": "rotation",
        "random_r1": False,
        "random_r2": True,
        "scaling_layers": [],
        "model_decoder_layers": "model.layers",
    }
    loaded_config = _load_quant_algo_config_from_dict(config_dict)
    assert loaded_config.random_r1 is False
    assert loaded_config.random_r2 is True


def test_load_smoothquant_config_from_dict():
    config_dict = {
        "name": "smooth",
        "scaling_layers": [{"prev_op": "self_attn_layer_norm"}],
        "model_decoder_layers": "model.decoder.layers",
    }
    loaded_config = _load_quant_algo_config_from_dict(config_dict)
    assert loaded_config.model_decoder_layers == "model.decoder.layers"
