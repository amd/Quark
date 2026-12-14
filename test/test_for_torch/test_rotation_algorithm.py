#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for ``rotation`` as a registered ``QuarkAlgorithm``.

Complements ``test_algo_registry.py``, which tests the registry machinery against test doubles.
This file tests the first real algorithm in it, and in particular the core sites the registration
replaced --- a ``PROCESSOR_MAP`` key, an ``ALGORITHM_CONFIG_MAPS`` entry, and the
``name == "rotation"`` branch of both config loaders. Each of those used to be a line in a file
owned by the core team, so each needs a test saying it is gone *and* that the behaviour it
provided survives.

The deprecated ``quarot`` spelling used to be covered here too. It is gone: a config naming it now
fails with the registry's unsupported-algorithm error rather than being silently rewritten.

Rotation's remaining backward-compatibility rewrites live in ``RotationConfig.from_dict`` rather
than in the processor, so they are tested through that method as well as through a loader.

No model, no accelerator: everything here is lookups and deserialization.
"""

from typing import Any

import pytest

from quark.common.algorithm import Backend
from quark.torch.algorithm.api import PROCESSOR_MAP, get_processor
from quark.torch.algorithm.registry import ALGORITHM_REGISTRY
from quark.torch.algorithm.rotation.rotation import RotationProcessor
from quark.torch.quantization.config.algo_configs import (
    ALGORITHM_CONFIG_MAPS,
    ROTATION_MAP,
    get_algo_config,
    get_supported_algorithm_types,
)
from quark.torch.quantization.config.config import (
    OnlineRotationConfig,
    RotationConfig,
    _load_pre_optimization_config_from_dict,
    _load_quant_algo_config_from_dict,
)

BOTH_LOADERS = [_load_quant_algo_config_from_dict, _load_pre_optimization_config_from_dict]


# ------------------------------------------------------------------ the registry entry


def test_rotation_is_registered() -> None:
    """``registry.py`` registers the processor in its own module body, so this holds for any
    caller that can reach ``ALGORITHM_REGISTRY`` at all --- there is no separate import that has
    to have happened first, and so nothing here depends on what this module imported above."""
    assert ALGORITHM_REGISTRY.get(Backend.TORCH, "rotation") is RotationProcessor


def test_rotation_satisfies_the_quark_algorithm_contract() -> None:
    assert RotationProcessor.name == "rotation"
    assert RotationProcessor.config_class is RotationConfig
    assert RotationProcessor.backend is Backend.TORCH
    assert RotationProcessor.presets is ROTATION_MAP


def test_quarot_is_no_longer_registered() -> None:
    """The deprecated spelling was removed. A config still naming it gets the registry's
    unsupported-algorithm error, not a silent rewrite to ``rotation``."""
    assert not ALGORITHM_REGISTRY.resolve(Backend.TORCH, "quarot")

    with pytest.raises(ValueError, match="Unsupported algorithm type: quarot"):
        get_algo_config("quarot", "llama")


# ------------------------------------------------------------------ the core sites it replaced


def test_processor_map_no_longer_carries_rotation_or_quarot() -> None:
    assert "rotation" not in PROCESSOR_MAP
    assert "quarot" not in PROCESSOR_MAP


@pytest.mark.parametrize("name", ["rotation", "Rotation", "  ROTATION  "])
def test_the_name_dispatches_to_the_rotation_processor(name: str) -> None:
    assert get_processor(name) is RotationProcessor


def test_algorithm_config_maps_no_longer_carries_rotation() -> None:
    assert "rotation" not in ALGORITHM_CONFIG_MAPS
    assert get_algo_config("rotation", "llama") is ROTATION_MAP["llama"]
    assert get_algo_config("rotation", "not-a-model-type") is None


def test_rotation_is_still_listed_as_supported() -> None:
    """``LLMTemplate`` validates against this list, so dropping out of it would reject every
    rotation config as not supported in Quark."""
    assert "rotation" in get_supported_algorithm_types()


def test_the_per_model_defaults_are_independent_objects() -> None:
    """The contributing guide's checklist: a shared instance would let one model's run mutate
    another model's defaults."""
    configs = list(ROTATION_MAP.values())
    assert len({id(config) for config in configs}) == len(configs)


@pytest.mark.parametrize("load", BOTH_LOADERS)
def test_both_config_loaders_still_build_a_rotation_config(load: Any) -> None:
    """Rotation is a ``PreQuantOptConfig`` as well as an ``AlgoConfig``, so it is reachable from
    both loaders. Both consult the registry, so the one entry serves both."""
    config = load({"name": "rotation", "scaling_layers": [], "r2": True})

    assert isinstance(config, RotationConfig)
    assert config.r2 is True


def test_the_config_class_builds_the_config() -> None:
    config = RotationProcessor.config_class.from_dict({"name": "rotation", "scaling_layers": [], "r4": True})

    assert isinstance(config, RotationConfig)
    assert config.r4 is True


# ------------------------------------------------------------------ deserialization


def test_the_removed_random_field_is_rejected() -> None:
    """``random`` used to be auto-converted to ``random_r1``/``random_r2`` with a warning. That
    shim is gone, so a config still using it now fails rather than being silently migrated."""
    with pytest.raises(TypeError, match="random"):
        RotationConfig.from_dict({"name": "rotation", "scaling_layers": [], "random": True})


def test_from_dict_drops_the_removed_shared_input_rotation_flag() -> None:
    """Kept for *checkpoint* compatibility, not config compatibility: Quark wrote this flag into
    the exported ``config.json`` of every online-rotation model while it existed, and
    ``OnlineRotationConfig(**...)`` rejects the unknown key. See
    ``test_shared_rotation_import.py::test_removed_shared_input_rotation_flag_still_loads``, which
    pins the end-to-end version of this."""
    config = RotationConfig.from_dict(
        {
            "name": "rotation",
            "scaling_layers": None,
            "online_r1_rotation": True,
            "online_config": {"shared_parallel": False, "shared_input_rotation": True},
        }
    )

    assert isinstance(config.online_config, OnlineRotationConfig)


def test_from_dict_does_not_mutate_the_callers_dict() -> None:
    """The dict belongs to the caller, and ``from_dict`` is not its only reader. An earlier version
    rewrote both the outer dict and the nested ``online_config`` in place."""
    config_dict: dict[str, Any] = {
        "name": "rotation",
        "scaling_layers": None,
        "online_r1_rotation": True,
        "online_config": {"shared_parallel": False, "shared_input_rotation": True},
    }
    before = {"name": "rotation", "scaling_layers": None, "online_r1_rotation": True}

    RotationConfig.from_dict(config_dict)

    assert {key: value for key, value in config_dict.items() if key != "online_config"} == before
    # The nested dict is copied too, not just the outer one.
    assert config_dict["online_config"] == {"shared_parallel": False, "shared_input_rotation": True}


def test_an_unknown_rotation_field_is_rejected() -> None:
    """``shared_input_rotation`` is the only key dropped. Anything else still fails, rather than
    being silently swallowed along with it."""
    with pytest.raises(TypeError):
        RotationConfig.from_dict({"name": "rotation", "scaling_layers": [], "not_a_field": 1})
