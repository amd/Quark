#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for the ONNX half of the algorithm registry.

No model downloads and no accelerator: registration, deserialization and stage dispatch, over graphs
built in-process. Quark registers no ONNX algorithms of its own, so every test that needs one
installs a test double through the :py:func:`register` fixture.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
from onnx import TensorProto, helper
from onnxruntime.quantization import CalibrationDataReader
from onnxruntime.quantization.calibrate import CalibrationMethod, TensorsData

from quark.common.algorithm import (
    ALGORITHM_REGISTRY,
    AlgorithmStage,
    Backend,
    EveryArchitecture,
    QuarkAlgorithm,
    UnknownAlgorithmError,
)
from quark.common.algorithm import registry as registry_module
from quark.common.config import BaseAlgoConfig
from quark.onnx import ModelQuantizer, QConfig, QLayerConfig, XInt8Spec
from quark.onnx.algorithm import (
    apply_algorithms,
    check_config_class,
    checked_model,
    copy_options,
    legacy_adapters,
    merge_legacy_options,
)
from quark.onnx.algorithm.legacy_adapters import LEGACY_ALGORITHM_FLAGS, LegacyAlgorithmConfig, legacy_algorithm_configs
from quark.onnx.quantization import api
from quark.onnx.quantization.config.algorithm import (
    ALGO_NAME_TO_CLASS,
    AdaQuantConfig,
    AdaRoundConfig,
    CLEConfig,
    from_dict,
)
from quark.onnx.quantization.input_check import check_crypto_mode_arguments
from quark.onnx.quantization.pipeline_model import OnnxPipelineModel, PipelineFieldNotSetError
from quark.onnx.quantization.quantize import quantize_static
from quark.torch.algorithm.api import PROCESSOR_MAP, get_processor
from quark.torch.quantization.config.algo_configs import get_algo_config, get_supported_algorithm_types
from quark.torch.quantization.config.config import _build_config_from_registered_algorithm

# ------------------------------------------------------------------ test doubles


@dataclass
class DummyAlgoConfig(BaseAlgoConfig):
    """A registered algorithm's config: a ``BaseAlgoConfig`` on either backend, and the source of
    truth for every setting the algorithm reads."""

    name: str = "dummyonnx"
    alpha: float = 0.5


@dataclass
class OtherAlgoConfig(BaseAlgoConfig):
    """The right *kind* of config and the wrong *class* for the name it carries: what a name-only
    lookup cannot tell apart from the real thing."""

    name: str = "dummyonnx"
    beta: int = 1


@dataclass
class NamelessConfig(BaseAlgoConfig):
    """A config that never declared a name. ``BaseConfigImpl`` leaves it ``""`` rather than absent,
    so nothing about the object itself says it is unusable."""


class DummyProcessor(QuarkAlgorithm):
    """Records what it was handed and returns a recognisably different model.

    Inherits ``QuarkAlgorithm.__init__``, which keeps ``(model, config, dataloader)`` as attributes
    --- the same constructor the torch backend calls.
    """

    name = "dummyonnx"
    config_class = DummyAlgoConfig
    backend = Backend.ONNX
    stage = AlgorithmStage.PRE_QUANT

    last_model: Any = None
    last_config: Any = None
    last_dataloader: Any = None

    def apply(self) -> onnx.ModelProto:
        DummyProcessor.last_model = self.model
        DummyProcessor.last_config = self.config
        DummyProcessor.last_dataloader = self.dataloader
        return make_model("transformed")


class TorchProcessor(QuarkAlgorithm):
    """A torch entry in the shared registry: another backend, and no stage."""

    name = "torchy"
    config_class = DummyAlgoConfig
    backend = Backend.TORCH

    def apply(self) -> None:
        return None


def named_config(name: str, alpha: float = 0.5) -> DummyAlgoConfig:
    return DummyAlgoConfig(name=name, alpha=alpha)


def make_model(name: str = "original") -> onnx.ModelProto:
    node = helper.make_node("Identity", ["x"], ["y"], name=name)
    graph = helper.make_graph(
        [node],
        name,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    return helper.make_model(graph)


def make_algo(
    name: str = "dummyonnx",
    stage: AlgorithmStage | None = AlgorithmStage.PRE_QUANT,
    base: type[QuarkAlgorithm] = DummyProcessor,
    **attrs: Any,
) -> type[QuarkAlgorithm]:
    """Build a *fresh* ONNX algorithm class per call, so two with the same name are genuinely
    different classes --- which is what the duplicate-name test needs in order to mean anything."""
    return type(f"Dummy_{name.strip()}", (base,), {"name": name, "stage": stage, **attrs})


def make_torch_algo(name: str = "torchy") -> type[QuarkAlgorithm]:
    return type(f"Torch_{name}", (TorchProcessor,), {"name": name})


Register = Callable[..., None]


@pytest.fixture
def register(monkeypatch: pytest.MonkeyPatch) -> Register:
    """Install algorithms into the registry for one test, patching its private dict so the real
    registry is left alone. Keys are built the way ``register`` builds them."""

    def _register(*algos: type[QuarkAlgorithm]) -> None:
        monkeypatch.setattr(
            ALGORITHM_REGISTRY,
            "_algorithms",
            {(algo.backend, algo.name.strip().lower()): algo for algo in algos},
        )

    return _register


@pytest.fixture(autouse=True)
def _clear_recorded() -> None:
    DummyProcessor.last_model = None
    DummyProcessor.last_config = None
    DummyProcessor.last_dataloader = None


# ------------------------------------------------------------------ QuarkAlgorithm validation


def test_a_base_algo_config_is_accepted() -> None:
    algo = make_algo()
    algo.validate()
    assert algo.config_class is DummyAlgoConfig


def test_algo_rejects_a_config_that_is_not_a_base_algo_config() -> None:
    with pytest.raises(TypeError, match="config_class"):
        make_algo(config_class=CLEConfig).validate()


def test_algo_rejects_a_stage_that_is_not_one() -> None:
    with pytest.raises(TypeError, match="stage"):
        make_algo(stage="pre_quant").validate()  # type: ignore[arg-type]


def test_an_onnx_algo_requires_a_stage() -> None:
    """The silent-skip case. Each pass dispatches only the algorithms carrying its own stage, so a
    stageless ONNX algorithm registers cleanly, is skipped by both, and quantization reports success
    having never run the algorithm the user asked for. Registration is the last place that can be
    blamed on the algorithm rather than on a no-op nobody sees."""
    with pytest.raises(ValueError, match="stage is required for the onnx backend"):
        make_algo(stage=None).validate()


def test_registering_an_onnx_algo_without_a_stage_raises(register: Register) -> None:
    register()

    with pytest.raises(ValueError, match="stage is required for the onnx backend"):
        ALGORITHM_REGISTRY.register(make_algo(stage=None))


def test_stage_stays_optional_for_torch() -> None:
    """Torch has no stage-keyed dispatch to be dropped by, so the requirement above keys off
    ``backend``, not off whether a stage happens to be set."""
    algo = make_torch_algo()
    algo.validate()
    assert algo.stage is None


def test_an_onnx_algo_rejects_presets() -> None:
    """Presets are read only by torch's ``get_algo_config``. Nothing on ONNX looks them up, so an
    ONNX algorithm that sets them is rejected rather than having them silently ignored."""
    with pytest.raises(NotImplementedError, match="presets is not supported on the onnx backend"):
        make_algo(presets={"llama": DummyAlgoConfig()}).validate()


def test_an_onnx_algo_rejects_presets_that_serve_every_architecture() -> None:
    """``EveryArchitecture`` answers for any key and so has none to list, which makes it empty to
    ``len``. It is presets all the same, and is rejected like any other."""
    presets = EveryArchitecture(DummyAlgoConfig)
    assert len(presets) == 0 and list(presets) == []
    with pytest.raises(NotImplementedError, match="presets is not supported on the onnx backend"):
        make_algo(presets=presets).validate()


def test_registering_an_onnx_algo_with_presets_raises(register: Register) -> None:
    register()

    with pytest.raises(NotImplementedError, match="presets is not supported on the onnx backend"):
        ALGORITHM_REGISTRY.register(make_algo(presets={"llama": DummyAlgoConfig()}))


def test_algo_requires_a_backend() -> None:
    class NoBackend(QuarkAlgorithm):
        name = "x"
        config_class = DummyAlgoConfig

        def apply(self) -> None:
            return None

    with pytest.raises(TypeError, match="backend"):
        NoBackend.validate()


def test_algo_rejects_a_backend_that_is_not_one() -> None:
    with pytest.raises(TypeError, match="backend"):
        make_algo(backend="onnx").validate()


def test_algo_rejects_a_config_whose_name_is_not_a_field() -> None:
    """A class-attribute ``name`` dispatches, but ``asdict`` drops it, so a saved config cannot load."""

    @dataclass
    class ClassAttrNameConfig(BaseAlgoConfig):
        alpha: float = 0.5

    ClassAttrNameConfig.name = "dummyonnx"

    with pytest.raises(TypeError, match="must be a dataclass field"):
        make_algo(config_class=ClassAttrNameConfig).validate()


# ------------------------------------------------------------------ the processor contract


def test_a_processor_is_built_the_same_way_on_both_backends() -> None:
    """``(model, config, dataloader)``, exactly as the torch backend constructs one."""
    model, config, dataloader = make_model(), named_config("dummyonnx"), object()

    for algo in (make_algo(), make_torch_algo()):
        processor = algo(model, config, dataloader)

        assert processor.model is model
        assert processor.config is config
        assert processor.dataloader is dataloader


# ------------------------------------------------------------------ registry lookup


def test_get_returns_the_registered_algorithm(register: Register) -> None:
    algo = make_algo()
    register(algo)
    assert ALGORITHM_REGISTRY.get(Backend.ONNX, "dummyonnx") is algo


def test_get_matches_the_name_case_insensitively(register: Register) -> None:
    algo = make_algo()
    register(algo)
    assert ALGORITHM_REGISTRY.get(Backend.ONNX, "  DummyOnnx ") is algo


def test_get_raises_on_an_unregistered_name(register: Register) -> None:
    """The lookup answers or fails; it never hands back a ``None`` for the caller to unwrap."""
    register(make_algo())

    with pytest.raises(UnknownAlgorithmError, match="Unknown algorithm 'nobody' for the onnx backend"):
        ALGORITHM_REGISTRY.get(Backend.ONNX, "nobody")


def test_the_unknown_algorithm_error_is_a_value_error() -> None:
    """Its own type for core's fallback sites, a ``ValueError`` for everyone else."""
    assert issubclass(UnknownAlgorithmError, ValueError)


def test_resolve_says_whether_an_algorithm_is_registered(register: Register) -> None:
    register(make_algo())

    assert ALGORITHM_REGISTRY.resolve(Backend.ONNX, "DummyOnnx")
    assert not ALGORITHM_REGISTRY.resolve(Backend.ONNX, "nobody")


def test_resolve_declines_an_algorithm_registered_for_the_other_backend(register: Register) -> None:
    register(make_torch_algo())

    assert ALGORITHM_REGISTRY.resolve(Backend.TORCH, "torchy")
    assert not ALGORITHM_REGISTRY.resolve(Backend.ONNX, "torchy")


def test_check_config_class_rejects_a_config_that_is_not_the_algorithms_own() -> None:
    """The half a name cannot answer. Any ``BaseAlgoConfig`` can carry any name, so without this the
    processor is handed an object whose fields it has no reason to understand."""
    with pytest.raises(TypeError, match="must be a DummyAlgoConfig, got a OtherAlgoConfig"):
        check_config_class(make_algo(), OtherAlgoConfig())


def test_check_config_class_accepts_a_subclass_of_the_algorithms_config() -> None:
    """``isinstance``, not an exact type: a config the algorithm declared is still one when the user
    subclasses it to add their own defaults."""

    @dataclass
    class Subclassed(DummyAlgoConfig):
        extra: int = 3

    check_config_class(make_algo(), Subclassed())


def test_a_config_that_names_nothing_is_unknown(register: Register) -> None:
    """``""`` is never registered --- ``validate`` rejects an empty name --- so a nameless config
    misses like any other unknown name."""
    register(make_algo())

    with pytest.raises(UnknownAlgorithmError, match="Unknown algorithm ''"):
        ALGORITHM_REGISTRY.get(Backend.ONNX, NamelessConfig().name)


# ------------------------------------------------------------------ registering
#
# The `register` fixture installs algorithms by patching the registry's private dict -- the right
# shape for the dispatch tests, but it never exercises `register` itself. These go through the
# public API an ONNX contributor actually calls.


def test_register_makes_an_algorithm_findable(register: Register) -> None:
    register()
    algo = make_algo()

    ALGORITHM_REGISTRY.register(algo)

    assert ALGORITHM_REGISTRY.get(Backend.ONNX, "dummyonnx") is algo
    assert ALGORITHM_REGISTRY.get_algorithms_for_stage(Backend.ONNX, AlgorithmStage.PRE_QUANT) == (algo,)


def test_registering_the_same_algorithm_twice_is_a_noop(register: Register) -> None:
    """A module that registers at import time must survive being imported twice."""
    register()
    algo = make_algo()

    ALGORITHM_REGISTRY.register(algo)
    ALGORITHM_REGISTRY.register(algo)

    assert ALGORITHM_REGISTRY.get_names(Backend.ONNX) == ("dummyonnx",)


def test_registering_a_different_algorithm_under_a_taken_name_raises(register: Register) -> None:
    """Silently replacing one would change every lookup at once, and which of the two won would
    depend on import order. Both algorithms here are ONNX, so they collide."""
    register()
    ALGORITHM_REGISTRY.register(make_algo())

    with pytest.raises(ValueError, match="already registered for the onnx backend"):
        ALGORITHM_REGISTRY.register(make_algo(stage=AlgorithmStage.POST_QUANT))


def test_one_name_holds_an_entry_on_each_backend(register: Register) -> None:
    """Why the key is ``(backend, name)``: ``gptq`` and ``quarot`` are a different config class and
    a different processor on each backend, and both have to be registrable at once.

    Pinned in both suites rather than one — ``quark/common`` is measured by both legs' coverage
    gates, and neither leg's tests count for the other.
    """
    register()
    onnx_algo = make_algo(name="gptq", stage=AlgorithmStage.POST_QUANT)
    torch_algo = make_torch_algo(name="gptq")

    ALGORITHM_REGISTRY.register(onnx_algo)
    ALGORITHM_REGISTRY.register(torch_algo)

    assert ALGORITHM_REGISTRY.get(Backend.ONNX, "gptq") is onnx_algo
    assert ALGORITHM_REGISTRY.get(Backend.TORCH, "gptq") is torch_algo


def test_a_name_taken_on_the_other_backend_only_is_still_a_miss(register: Register) -> None:
    """The algorithm exists, just not for the backend asking. Same exception as a wholly unknown
    name, so core's fallback sites need no new branch; only the message differs."""
    register(make_torch_algo(name="torchy"))

    with pytest.raises(UnknownAlgorithmError, match="registered for the torch backend, not onnx"):
        ALGORITHM_REGISTRY.get(Backend.ONNX, "torchy")


def test_register_rejects_something_that_is_not_an_algorithm(register: Register) -> None:
    register()

    with pytest.raises(TypeError, match="QuarkAlgorithm"):
        ALGORITHM_REGISTRY.register(named_config("dummyonnx"))  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="QuarkAlgorithm"):
        ALGORITHM_REGISTRY.register(dict)  # type: ignore[arg-type]


# ------------------------------------------------------------------ listing algorithms by stage


def test_get_algorithms_for_stage_filters_by_stage(register: Register) -> None:
    register(
        make_algo(name="pre_one", stage=AlgorithmStage.PRE_QUANT),
        make_algo(name="post_one", stage=AlgorithmStage.POST_QUANT),
    )

    pre = ALGORITHM_REGISTRY.get_algorithms_for_stage(Backend.ONNX, AlgorithmStage.PRE_QUANT)
    post = ALGORITHM_REGISTRY.get_algorithms_for_stage(Backend.ONNX, AlgorithmStage.POST_QUANT)
    assert [a.name for a in pre] == ["pre_one"]
    assert [a.name for a in post] == ["post_one"]


def test_get_algorithms_for_stage_filters_by_backend(register: Register) -> None:
    """A torch algorithm that happens to carry a stage is still not an ONNX one: ``backend`` says
    which engine runs it, never ``stage``."""
    torch_with_stage = type("TorchWithStage", (TorchProcessor,), {"stage": AlgorithmStage.PRE_QUANT})
    register(make_algo(name="onnx_one"), torch_with_stage)

    onnx_pre = ALGORITHM_REGISTRY.get_algorithms_for_stage(Backend.ONNX, AlgorithmStage.PRE_QUANT)
    assert [a.name for a in onnx_pre] == ["onnx_one"]
    assert ALGORITHM_REGISTRY.get_algorithms_for_stage(Backend.TORCH, AlgorithmStage.PRE_QUANT) == (torch_with_stage,)


def test_get_algorithms_for_stage_keeps_registration_order(register: Register) -> None:
    register(make_algo(name="second"), make_algo(name="first"))

    pre = ALGORITHM_REGISTRY.get_algorithms_for_stage(Backend.ONNX, AlgorithmStage.PRE_QUANT)
    assert [a.name for a in pre] == ["second", "first"]


def test_the_built_ins_keep_the_order_the_hard_coded_ifs_ran_in(register: Register) -> None:
    """The built-ins run in the old ``if`` order however the configs were listed; an algorithm that depends on
    none of them stays where it was listed."""
    late = make_algo(name="after_gptq", stage=AlgorithmStage.POST_QUANT, dependencies=("legacy_gptq",))
    user = [make_algo(name="user_pre"), make_algo(name="user_post", stage=AlgorithmStage.POST_QUANT)]
    register(*legacy_adapters.LEGACY_ALGORITHMS, late, *user)
    builtins = [LegacyAlgorithmConfig(name=name) for name in reversed(LEGACY_ALGORITHM_FLAGS.values())]
    listed = [named_config("after_gptq"), named_config("user_pre"), named_config("user_post"), *builtins]

    pre = ALGORITHM_REGISTRY.in_dependency_order(Backend.ONNX, listed, AlgorithmStage.PRE_QUANT)
    post = ALGORITHM_REGISTRY.in_dependency_order(Backend.ONNX, listed, AlgorithmStage.POST_QUANT)

    assert [c.name for c in pre] == ["user_pre", "legacy_cle", "legacy_smooth_quant", "legacy_quarot"]
    assert [c.name for c in post] == [
        "user_post",
        "legacy_gptq",
        "after_gptq",
        "legacy_bias_correction",
        "legacy_auto_mixprecision",
        "legacy_fast_finetune",
    ]


def test_a_dependency_the_config_does_not_request_is_skipped(register: Register) -> None:
    register(
        make_algo(name="first"),
        make_algo(name="second", dependencies=("first", "never_registered")),
    )

    ordered = ALGORITHM_REGISTRY.in_dependency_order(Backend.ONNX, [named_config("second")])

    assert [c.name for c in ordered] == ["second"]


def test_a_dependency_is_matched_case_insensitively(register: Register) -> None:
    register(make_algo(name="first"), make_algo(name="second", dependencies=("FIRST",)))

    ordered = ALGORITHM_REGISTRY.in_dependency_order(Backend.ONNX, [named_config("second"), named_config("first")])

    assert [c.name for c in ordered] == ["first", "second"]


def test_a_stage_filters_the_order_without_changing_it(register: Register) -> None:
    """All the configs are ordered before the pass is picked out, so a post-quant algorithm that waits for a
    pre-quant one listed later runs where it would in the whole order."""
    post_quant = AlgorithmStage.POST_QUANT
    register(
        make_algo(name="pre"),
        make_algo(name="waits", stage=post_quant, dependencies=("pre",)),
        make_algo(name="post", stage=post_quant),
    )
    listed = [named_config("waits"), named_config("post"), named_config("pre")]

    assert [c.name for c in ALGORITHM_REGISTRY.in_dependency_order(Backend.ONNX, listed)] == ["post", "pre", "waits"]
    assert [c.name for c in ALGORITHM_REGISTRY.in_dependency_order(Backend.ONNX, listed, post_quant)] == [
        "post",
        "waits",
    ]


def test_dependencies_must_be_a_tuple_of_names() -> None:
    with pytest.raises(TypeError, match="dependencies must be a tuple"):
        make_algo(dependencies=["first"]).validate()
    with pytest.raises(TypeError, match="dependencies must be a tuple"):
        make_algo(dependencies=("",)).validate()


def test_a_torch_algo_rejects_dependencies() -> None:
    algo = type("TorchWithDependencies", (TorchProcessor,), {"dependencies": ("rotation",)})
    with pytest.raises(NotImplementedError, match="dependencies is not supported on the torch backend"):
        algo.validate()


def test_registering_a_dependency_cycle_raises(register: Register) -> None:
    """The cycle is caught by whichever registration closes it, so the module making it fails to import."""
    register()
    ALGORITHM_REGISTRY.register(make_algo(name="a", dependencies=("c",)))
    ALGORITHM_REGISTRY.register(make_algo(name="b", dependencies=("a",)))
    closing = make_algo(name="c", dependencies=("b",))

    with pytest.raises(ValueError, match=r"cycle \(a -> c -> b -> a\)"):
        ALGORITHM_REGISTRY.register(closing)
    assert not ALGORITHM_REGISTRY.resolve(Backend.ONNX, "c")


def test_registering_an_algorithm_that_depends_on_itself_raises(register: Register) -> None:
    register()
    with pytest.raises(ValueError, match=r"cycle \(a -> a\)"):
        ALGORITHM_REGISTRY.register(make_algo(name="a", dependencies=("a",)))


def test_a_pre_quant_algorithm_cannot_depend_on_a_post_quant_one(register: Register) -> None:
    register()
    ALGORITHM_REGISTRY.register(make_algo(name="post", stage=AlgorithmStage.POST_QUANT))

    with pytest.raises(ValueError, match="later post_quant pass"):
        ALGORITHM_REGISTRY.register(make_algo(name="pre", dependencies=("post",)))


def test_a_post_quant_algorithm_may_depend_on_a_pre_quant_one(register: Register) -> None:
    register()
    ALGORITHM_REGISTRY.register(make_algo(name="pre"))
    ALGORITHM_REGISTRY.register(make_algo(name="post", stage=AlgorithmStage.POST_QUANT, dependencies=("pre",)))

    assert ALGORITHM_REGISTRY.resolve(Backend.ONNX, "post")


def test_the_built_ins_register_without_a_cycle(register: Register) -> None:
    register()
    for algorithm in legacy_adapters.LEGACY_ALGORITHMS:
        ALGORITHM_REGISTRY.register(algorithm)


# ------------------------------------------------------------------ dispatch from the two passes


class StubDataReader:
    """``quantize_static`` resets the reader after every step; nothing reads it."""

    def __init__(self) -> None:
        self.resets = 0

    def reset_iter(self) -> None:
        self.resets += 1


def run_stage(
    configs: list[BaseAlgoConfig],
    pipeline_model: OnnxPipelineModel | None = None,
    reader: StubDataReader | None = None,
    tensors_range: Any = None,
) -> OnnxPipelineModel:
    """Check and order ``configs`` the way ``quantize_static`` does, and run both passes either side of a stub
    quantizer that records the float snapshot and ranges, and swaps in a quantized model."""
    pipeline_model = pipeline_model if pipeline_model is not None else OnnxPipelineModel(make_model())
    reader = reader if reader is not None else StubDataReader()
    for config in configs:
        check_config_class(ALGORITHM_REGISTRY.get(Backend.ONNX, config.name), config)
    pre_quant = ALGORITHM_REGISTRY.in_dependency_order(Backend.ONNX, configs, AlgorithmStage.PRE_QUANT)
    post_quant = ALGORITHM_REGISTRY.in_dependency_order(Backend.ONNX, configs, AlgorithmStage.POST_QUANT)
    apply_algorithms(pipeline_model, pre_quant, reader)  # type: ignore[arg-type]
    pipeline_model.float_model = pipeline_model.model
    pipeline_model.tensors_range = tensors_range
    pipeline_model.model = make_model("quantized")
    reader.reset_iter()
    apply_algorithms(pipeline_model, post_quant, reader)  # type: ignore[arg-type]
    return pipeline_model


def test_a_pre_quant_algorithm_runs_on_the_float_model(register: Register) -> None:
    register(make_algo(stage=AlgorithmStage.PRE_QUANT))
    config, pipeline_model, reader = named_config("dummyonnx"), OnnxPipelineModel(make_model()), StubDataReader()

    run_stage([config], pipeline_model, reader)

    assert DummyProcessor.last_model is pipeline_model
    assert DummyProcessor.last_config is config
    assert DummyProcessor.last_dataloader is reader
    # Its output is what the quantizer snapshotted as the float model.
    assert pipeline_model.float_model.graph.name == "transformed"
    # Reset after the algorithm, and again after the quantizer.
    assert reader.resets == 2


def test_a_post_quant_algorithm_gets_the_quantized_model(register: Register) -> None:
    register(make_algo(stage=AlgorithmStage.POST_QUANT))
    config = named_config("dummyonnx")

    result = run_stage([config])

    assert result.model.graph.name == "transformed"
    assert DummyProcessor.last_model is result
    assert DummyProcessor.last_config is config


def test_a_post_quant_algorithm_gets_the_float_model_and_calibration_ranges(register: Register) -> None:
    """The two things a post-quant algorithm cannot get anywhere else. ONNX quantizes the weights
    themselves, so the float values are rounded away and the ranges the quantizer used are not in
    the graph — every built-in post-quant algorithm takes the float model, and AutoMixprecision
    takes the ranges as well."""
    register(make_algo(stage=AlgorithmStage.POST_QUANT))
    float_model = make_model("float")
    tensors_range = TensorsData(CalibrationMethod.MinMax, {})

    run_stage([named_config("dummyonnx")], OnnxPipelineModel(float_model), tensors_range=tensors_range)

    assert DummyProcessor.last_model.float_model is float_model
    assert DummyProcessor.last_model.tensors_range is tensors_range


def test_the_calibration_ranges_are_none_when_the_run_had_none(register: Register) -> None:
    """A weight-only run calibrates nothing; the pipeline records ``None``, which is not "unset"."""
    register(make_algo(stage=AlgorithmStage.POST_QUANT))

    run_stage([named_config("dummyonnx")], tensors_range=None)

    assert DummyProcessor.last_model.tensors_range is None


@pytest.mark.parametrize("artifact", ["float_model", "tensors_range", "applied", "node_selection"])
def test_reading_an_artifact_before_its_stage_raises(artifact: str) -> None:
    """A pre-quant algorithm asking for the calibration ranges gets an error naming the stage that
    records them, not a ``None`` to trip over later."""
    with pytest.raises(PipelineFieldNotSetError, match=f"OnnxPipelineModel.{artifact} is not set yet"):
        getattr(OnnxPipelineModel(make_model()), artifact)


def test_reading_an_artifact_before_its_stage_raises_from_inside_an_algorithm(register: Register) -> None:
    class TooEarly(DummyProcessor):
        def apply(self) -> onnx.ModelProto:
            _ = self.model.tensors_range
            return self.model.model

    register(make_algo(stage=AlgorithmStage.PRE_QUANT, base=TooEarly))

    with pytest.raises(PipelineFieldNotSetError, match="recorded after calibration"):
        run_stage([named_config("dummyonnx")])


def test_the_pipeline_model_only_holds_a_model() -> None:
    with pytest.raises(TypeError, match="must be an onnx.ModelProto, got NoneType"):
        OnnxPipelineModel(make_model()).model = None  # type: ignore[assignment]


class OrderingProcessor(QuarkAlgorithm):
    config_class = DummyAlgoConfig
    backend = Backend.ONNX
    stage = AlgorithmStage.PRE_QUANT

    order: list[str] = []

    def apply(self) -> onnx.ModelProto:
        OrderingProcessor.order.append(self.config.name)
        return self.model.model


def test_a_pass_runs_its_algorithms_in_the_order_given(register: Register) -> None:
    OrderingProcessor.order = []
    register(
        make_algo(name="first", base=OrderingProcessor),
        make_algo(name="second", base=OrderingProcessor),
    )

    run_stage([named_config("second"), named_config("first")])

    assert OrderingProcessor.order == ["second", "first"]


def test_the_stage_orders_the_passes_however_the_configs_were_listed(register: Register) -> None:
    """A post-quant algorithm listed first still runs after the quantizer: its stage decides, not the list."""
    OrderingProcessor.order = []
    register(
        make_algo(name="post", base=OrderingProcessor, stage=AlgorithmStage.POST_QUANT),
        make_algo(name="pre", base=OrderingProcessor),
    )

    run_stage([named_config("post"), named_config("pre")])

    assert OrderingProcessor.order == ["pre", "post"]


def test_the_passes_do_nothing_without_configs(register: Register) -> None:
    register(make_algo())
    pipeline_model = OnnxPipelineModel(make_model())
    float_model = pipeline_model.model

    run_stage([], pipeline_model)

    assert pipeline_model.float_model is float_model
    assert DummyProcessor.last_config is None


def test_a_torch_algorithm_in_an_onnx_config_is_rejected(register: Register) -> None:
    """The reverse of the crash Zhao found, and it used to be the quieter failure: a torch algorithm
    named here matched neither pass, so the run finished successfully having not run it."""
    register(make_torch_algo())

    with pytest.raises(UnknownAlgorithmError, match="registered for the torch backend, not onnx"):
        run_stage([named_config("torchy")])


def test_a_config_nothing_claims_is_rejected(register: Register) -> None:
    """A name no algorithm claims fails the build. The alternative — skipping it — means the user's
    algorithm silently never runs, which is the worse of the two failures."""
    register(make_algo())

    with pytest.raises(UnknownAlgorithmError, match="Unknown algorithm 'nobody_claims_this'"):
        run_stage([named_config("nobody_claims_this")])


@pytest.mark.parametrize("stage", [AlgorithmStage.PRE_QUANT, AlgorithmStage.POST_QUANT])
def test_a_config_that_is_not_the_algorithms_own_is_rejected(register: Register, stage: AlgorithmStage) -> None:
    """``ModelQuantizer`` catches this before the model is read, but ``quantize_static`` takes the
    algorithm configs directly, so it checks them too."""
    register(make_algo(stage=stage))

    with pytest.raises(TypeError, match="must be a DummyAlgoConfig, got a OtherAlgoConfig"):
        run_stage([OtherAlgoConfig()])


# ------------------------------------------------------------------ what a processor hands back


class InPlaceProcessor(DummyProcessor):
    """The torch habit on the ONNX side: edit the model in place, return nothing."""

    def apply(self) -> None:
        self.model.model.graph.name = "edited in place"
        return None


def in_place_algo(stage: AlgorithmStage) -> type[QuarkAlgorithm]:
    return make_algo(stage=stage, base=InPlaceProcessor)


@pytest.mark.parametrize("stage", [AlgorithmStage.PRE_QUANT, AlgorithmStage.POST_QUANT])
def test_a_processor_that_returns_nothing_is_rejected(register: Register, stage: AlgorithmStage) -> None:
    """Each pass rebinds its model to what ``apply`` returned, so returning ``None`` used to put
    ``None`` in the pipeline model and take the run down in a later pass — naming that pass, not the algorithm
    that emptied it. Checked at the call site instead, so the failure names the algorithm."""
    register(in_place_algo(stage))

    with pytest.raises(TypeError, match=r"The dummyonnx algorithm's apply\(\) returned NoneType"):
        run_stage([named_config("dummyonnx")])


def test_the_rejection_names_the_algorithm_the_config_asked_for(register: Register) -> None:
    """One config in a list of several: the error has to say which one, or the user is left grepping
    their own algorithm list."""
    register(make_algo(name="good", stage=AlgorithmStage.PRE_QUANT), in_place_algo(AlgorithmStage.PRE_QUANT))

    with pytest.raises(TypeError, match="The dummyonnx algorithm"):
        run_stage([named_config("good"), named_config("dummyonnx")])


# ------------------------------------------------------------------ legacy requests become configs


@pytest.fixture
def warnings_logged(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    logged: list[str] = []
    monkeypatch.setattr(legacy_adapters.logger, "warning", logged.append)
    return logged


def test_every_legacy_flag_becomes_an_adapter_config_silently(warnings_logged: list[str]) -> None:
    """``include_cle`` defaults to on, so a warning here would greet every default run."""
    extra_options = {"UseGPTQ": True, "BiasCorrection": True, "SomeKey": 1}
    flags = {"include_cle": True, "include_sq": True, "include_rotation": True}
    flags |= {"include_auto_mp": True, "include_fast_ft": True}

    configs = legacy_algorithm_configs(flags, extra_options, [])

    assert [c.name for c in configs] == list(LEGACY_ALGORITHM_FLAGS.values())
    assert warnings_logged == []
    for config in configs:
        assert isinstance(config, LegacyAlgorithmConfig)
        # The built-ins read the run's options; a converted flag carries none of its own.
        assert config.legacy_options == {}


def test_the_built_ins_are_listed_in_the_order_of_the_old_ifs() -> None:
    assert list(LEGACY_ALGORITHM_FLAGS) == [
        "include_cle",
        "include_sq",
        "include_rotation",
        "UseGPTQ",
        "BiasCorrection",
        "include_auto_mp",
        "include_fast_ft",
    ]


def test_an_unset_flag_converts_to_nothing(warnings_logged: list[str]) -> None:
    flags = {"include_cle": False, "include_sq": False}

    assert legacy_algorithm_configs(flags, {"UseGPTQ": False}, []) == []
    assert warnings_logged == []


def test_an_algorithm_already_requested_is_not_converted_again() -> None:
    """``ModelQuantizer`` converts a ``CLEConfig`` itself, and the legacy ``Config`` path also sets
    ``include_cle`` for it; CLE must still run once."""
    dummy = DummyAlgoConfig()
    already = [LegacyAlgorithmConfig(name="legacy_cle"), dummy]

    configs = legacy_algorithm_configs({"include_cle": True}, {"UseGPTQ": True}, already)

    assert [c.name for c in configs] == ["legacy_gptq", "legacy_cle", "dummyonnx"]
    assert configs[1] is already[0]


def test_an_algorithm_already_requested_is_matched_the_way_the_registry_matches_it() -> None:
    already: list[BaseAlgoConfig] = [LegacyAlgorithmConfig(name=" Legacy_CLE ")]

    assert legacy_algorithm_configs({"include_cle": True}, {}, already) == already


def test_requesting_gptq_by_config_tells_the_quantizer() -> None:
    """The quantizer leaves the activations in float for GPTQ only on ``UseGPTQ``, which a
    ``legacy_gptq`` config handed over directly never set."""
    extra_options: dict[str, Any] = {}

    merge_legacy_options([LegacyAlgorithmConfig(name=" Legacy_GPTQ ")], extra_options)

    assert extra_options == {"UseGPTQ": True}


def test_options_are_left_alone_by_configs_without_options() -> None:
    extra_options: dict[str, Any] = {"FastFinetune": {"NumIterations": 3}}

    merge_legacy_options(
        [
            LegacyAlgorithmConfig(name="legacy_cle"),
            LegacyAlgorithmConfig(name="legacy_fast_finetune"),
            DummyAlgoConfig(),
        ],
        extra_options,
    )

    assert extra_options == {"FastFinetune": {"NumIterations": 3}}


def test_a_configs_options_join_the_runs_options_section_by_section() -> None:
    run_section = {"NumIterations": 3, "LearningRate": 0.1}
    extra_options: dict[str, Any] = {"FastFinetune": run_section, "CLESteps": 1}
    config = LegacyAlgorithmConfig(
        name="legacy_fast_finetune", legacy_options={"FastFinetune": {"LearningRate": 0.2}, "CLESteps": 2}
    )

    merge_legacy_options([config], extra_options)

    assert extra_options == {"FastFinetune": {"NumIterations": 3, "LearningRate": 0.2}, "CLESteps": 2}
    # Copied on the way: normalizing the run's options must change neither the config nor the user's section.
    extra_options["FastFinetune"]["MemOptLevel"] = 1
    assert config.legacy_options == {"FastFinetune": {"LearningRate": 0.2}, "CLESteps": 2}
    assert run_section == {"NumIterations": 3, "LearningRate": 0.1}


def test_the_crypto_check_reaches_a_fast_finetune_config_with_options_of_its_own() -> None:
    """Merged before the checks run, the options fast finetuning reads are the checked ones."""
    config = LegacyAlgorithmConfig(name="legacy_fast_finetune", legacy_options={"FastFinetune": {"MemOptLevel": 2}})
    extra_options: dict[str, Any] = {}

    merge_legacy_options([config], extra_options)
    check_crypto_mode_arguments(make_model(), False, extra_options)

    assert extra_options["FastFinetune"]["MemOptLevel"] == 1


def test_copy_options_copies_containers_and_shares_everything_else() -> None:
    reader = object()
    options = {"FastFinetune": {"Layers": ["a"]}, "Overrides": [{"x": 1}], "Reader": reader}

    copied = copy_options(options)

    assert copied == options
    assert copied["FastFinetune"] is not options["FastFinetune"]
    assert copied["FastFinetune"]["Layers"] is not options["FastFinetune"]["Layers"]
    assert copied["Overrides"][0] is not options["Overrides"][0]
    assert copied["Reader"] is reader


def _tiny_conv_model(tmp_path: Any) -> tuple[str, CalibrationDataReader]:
    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x)

    class Reader(CalibrationDataReader):  # type: ignore[misc]
        def __init__(self) -> None:
            self.batches = [{"input": np.random.rand(1, 3, 4, 4).astype(np.float32)}]

        def get_next(self) -> Any:
            return self.batches.pop() if self.batches else None

    torch.manual_seed(0)
    float_path = str(tmp_path / "model.onnx")
    torch.onnx.export(
        TinyModel(), torch.randn(1, 3, 4, 4), float_path, input_names=["input"], opset_version=17, dynamo=False
    )
    return float_path, Reader()


@pytest.mark.parametrize(
    ("request_by", "expected"),
    [
        ("include_fast_ft", {"UpdateBias": True, "OutputQDQ": True}),
        ("algo_config", {"UpdateBias": True, "OutputQDQ": True}),
        ("algo_config_with_options", {"NumIterations": 7, "UpdateBias": True, "OutputQDQ": True}),
    ],
)
def test_fast_finetune_runs_with_the_options_quantize_static_normalized(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, request_by: str, expected: dict[str, Any]
) -> None:
    """Through a real run, requested each way --- by config under a name only the registry's
    matching recognizes --- and with the caller's options left as they were."""
    seen: dict[str, Any] = {}

    def record(float_model: Any, quant_model: Any, external_data: bool, reader: Any, options: dict[str, Any]) -> Any:
        seen.update(options)
        return quant_model

    monkeypatch.setattr(legacy_adapters, "fast_finetune", record)
    float_path, reader = _tiny_conv_model(tmp_path)
    legacy_options = {"FastFinetune": {"NumIterations": 7}} if request_by == "algo_config_with_options" else {}
    configs = [LegacyAlgorithmConfig(name="Legacy_Fast_Finetune", legacy_options=legacy_options)]
    extra_options: dict[str, Any] = {"QuantizationPreference": "accuracy", "FastFinetune": {}}

    quantize_static(
        float_path,
        str(tmp_path / "model_quantized.onnx"),
        reader,
        include_cle=False,
        include_fast_ft=request_by == "include_fast_ft",
        _registered_algo_config=None if request_by == "include_fast_ft" else configs,
        extra_options=extra_options,
    )

    assert seen["FastFinetune"] == expected
    assert extra_options == {"QuantizationPreference": "accuracy", "FastFinetune": {}}
    assert configs[0].legacy_options == legacy_options


def test_the_built_ins_give_the_same_model_requested_by_flag_or_by_config_in_any_order(tmp_path: Any) -> None:
    """The dependencies, not the order a request lists the built-ins in, decide the order they run in."""

    class TwoConvs(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv0 = nn.Conv2d(3, 4, kernel_size=3, padding=1)
            self.conv1 = nn.Conv2d(4, 4, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv1(torch.relu(self.conv0(x)))

    class Reader(CalibrationDataReader):  # type: ignore[misc]
        def __init__(self) -> None:
            rng = np.random.default_rng(0)
            self.batches = [{"input": rng.random((1, 3, 8, 8), dtype=np.float32)} for _ in range(2)]

        def get_next(self) -> Any:
            return self.batches.pop() if self.batches else None

    torch.manual_seed(0)
    float_path = str(tmp_path / "model.onnx")
    torch.onnx.export(
        TwoConvs(), torch.randn(1, 3, 8, 8), float_path, input_names=["input"], opset_version=17, dynamo=False
    )
    fast_finetune_options = {"NumIterations": 2, "OptimAlgorithm": "adaround", "OptimDevice": "cpu"}

    def run(name: str, **kwargs: Any) -> bytes:
        kwargs = copy.deepcopy(kwargs)
        torch.manual_seed(0)
        output = tmp_path / f"{name}.onnx"
        quantize_static(float_path, str(output), Reader(), **kwargs)
        return onnx.load(str(output)).SerializeToString(deterministic=True)

    flag_request: dict[str, Any] = {
        "include_cle": True,
        "include_fast_ft": True,
        "extra_options": {"BiasCorrection": True, "FastFinetune": dict(fast_finetune_options)},
    }
    # The first fast finetuning of a process differs from every later one, on main as well, so it
    # is run once before the runs compared.
    run("warm_up", **flag_request)
    by_flag = run("by_flag", **flag_request)
    by_config_reversed = run(
        "by_config",
        include_cle=False,
        _registered_algo_config=[
            LegacyAlgorithmConfig(name="legacy_fast_finetune", legacy_options={"FastFinetune": fast_finetune_options}),
            LegacyAlgorithmConfig(name="legacy_bias_correction"),
            LegacyAlgorithmConfig(name="legacy_cle"),
        ],
        extra_options={"BiasCorrection": True},
    )

    assert by_flag == by_config_reversed


def test_the_built_in_configs_become_adapter_configs_without_options() -> None:
    """``_get_config`` has already merged each built-in config's settings into the run's options.
    AdaRound and AdaQuant both run through the one fast-finetune adapter."""
    dummy = DummyAlgoConfig()

    configs = api._as_algorithm_configs([AdaRoundConfig(), CLEConfig(), AdaQuantConfig()], [dummy])

    assert [c.name for c in configs] == ["legacy_fast_finetune", "legacy_cle", "dummyonnx"]
    assert configs[0].legacy_options == {}
    assert configs[-1] is dummy


def _stem_model() -> onnx.ModelProto:
    """A stem Conv feeding two Conv branches, the pattern stem equalization rewrites."""
    rng = np.random.default_rng(0)

    def init(name: str, *shape: int) -> onnx.TensorProto:
        return onnx.numpy_helper.from_array(rng.standard_normal(shape).astype(np.float32), name)

    nodes = [
        helper.make_node("Conv", ["x", "w0", "b0"], ["s"], name="stem"),
        helper.make_node("Relu", ["s"], ["r"], name="relu"),
        helper.make_node("Conv", ["r", "w1", "b1"], ["y1"], name="branch1"),
        helper.make_node("Conv", ["r", "w2", "b2"], ["y2"], name="branch2"),
    ]
    graph = helper.make_graph(
        nodes,
        "stem",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        [
            helper.make_tensor_value_info("y1", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("y2", TensorProto.FLOAT, None),
        ],
        [
            init("w0", 4, 3, 1, 1),
            init("b0", 4),
            init("w1", 4, 4, 1, 1),
            init("b1", 4),
            init("w2", 4, 4, 1, 1),
            init("b2", 4),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_the_shapeshifter_cle_pass_runs_cle_without_stem_equalization(monkeypatch: pytest.MonkeyPatch) -> None:
    """``include_cle`` adds stem equalization; the ShapeShifter pass never did, and must not start to."""
    from quark.onnx.algorithm.legacy_adapters import LegacyCLE
    from quark.onnx.quantization.pipeline_model import NodeSelection
    from quark.shapeshifter.passes.onnx_cross_layer_equalization import ONNXCrossLayerEqualizationPass

    stem_calls: list[str] = []
    real_stem = legacy_adapters.stem_equalize_transforms

    def stem(*args: Any) -> Any:
        stem_calls.append("stem")
        return real_stem(*args)

    monkeypatch.setattr(legacy_adapters, "stem_equalize_transforms", stem)

    ONNXCrossLayerEqualizationPass({})._run_for_config(_stem_model(), {})
    assert stem_calls == []

    pipeline_model = OnnxPipelineModel(_stem_model())
    pipeline_model.node_selection = NodeSelection([], [], ["Conv"])
    LegacyCLE(pipeline_model, LegacyAlgorithmConfig(name="legacy_cle"), None).apply()
    assert stem_calls == ["stem"]


def test_a_dependency_nothing_registers_is_reported(register: Register, monkeypatch: pytest.MonkeyPatch) -> None:
    """A misspelled dependency would otherwise order nothing, silently."""
    logged: list[str] = []
    monkeypatch.setattr(registry_module.logger, "warning", logged.append)
    register(make_algo("first"), make_algo("second", dependencies=("frist", "first")))

    ALGORITHM_REGISTRY.in_dependency_order(Backend.ONNX, [named_config("second"), named_config("first")])

    assert len(logged) == 1
    assert "'frist'" in logged[0]


def test_a_dependency_is_reported_once_per_run(register: Register, monkeypatch: pytest.MonkeyPatch) -> None:
    """``quantize_static`` orders each pass separately: only the pass an algorithm runs in reports it."""
    logged: list[str] = []
    monkeypatch.setattr(registry_module.logger, "warning", logged.append)
    register(make_algo("pre", dependencies=("missing",)))
    configs = [named_config("pre")]

    for stage in AlgorithmStage:
        ALGORITHM_REGISTRY.in_dependency_order(Backend.ONNX, configs, stage)

    assert len(logged) == 1


@pytest.mark.parametrize("returned", [None, "a model, honest", 42])
def test_anything_that_is_not_a_model_is_rejected(returned: Any) -> None:
    """``apply`` is typed ``Any`` on the shared base — torch returns ``None`` — so nothing upstream
    of the pass narrows this."""
    with pytest.raises(TypeError, match="not an onnx.ModelProto"):
        checked_model(returned, "myalgo")


def test_a_model_passes_through_unchanged() -> None:
    model = make_model()

    assert checked_model(model, "myalgo") is model


# ------------------------------------------------------------------ QConfig carries the configs


def qconfig_dict(algos: list[dict[str, Any]]) -> dict[str, Any]:
    d = QConfig(global_config=QLayerConfig(input_tensors=XInt8Spec(), weight=XInt8Spec())).to_dict()
    d["algo_config"] = algos
    return d


def test_qconfig_defaults_algo_config_to_empty() -> None:
    config = QConfig(global_config=QLayerConfig(input_tensors=XInt8Spec(), weight=XInt8Spec()))

    assert config.algo_config == []


def test_qconfig_from_dict_builds_registered_configs(register: Register) -> None:
    register(make_algo())

    config = QConfig.from_dict(qconfig_dict([{"name": "dummyonnx", "alpha": 0.25}]))

    assert len(config.algo_config) == 1
    assert isinstance(config.algo_config[0], DummyAlgoConfig)
    assert config.algo_config[0].alpha == 0.25


def test_qconfig_from_dict_builds_built_ins_from_the_same_list(register: Register) -> None:
    """One public field: a built-in name still deserializes through core's own table."""
    register(make_algo())

    config = QConfig.from_dict(qconfig_dict([{"name": "cle", "cle_steps": 2}]))

    assert len(config.algo_config) == 1
    assert isinstance(config.algo_config[0], CLEConfig)


def test_qconfig_from_dict_mixes_both_kinds_in_one_list(register: Register) -> None:
    """The point of the unified field — the user writes one list and never picks an internal API."""
    register(make_algo())

    config = QConfig.from_dict(qconfig_dict([{"name": "cle"}, {"name": "dummyonnx", "alpha": 0.25}]))

    assert [type(c) for c in config.algo_config] == [CLEConfig, DummyAlgoConfig]


def test_qconfig_from_dict_rejects_a_name_neither_side_claims(register: Register) -> None:
    register(make_algo())

    with pytest.raises(ValueError, match="Unknown algo name"):
        QConfig.from_dict(qconfig_dict([{"name": "nobody"}]))


def test_the_rejection_names_the_algorithm_the_backend_and_the_missing_import(register: Register) -> None:
    """The last message a user sees when both lookups miss, so it carries everything needed to act:
    which name, which backend was asked, and the cause that looks like a bug but is not."""
    register(make_algo())

    with pytest.raises(ValueError) as excinfo:
        QConfig.from_dict(qconfig_dict([{"name": "nobody"}]))

    message = str(excinfo.value)
    assert "nobody" in message
    assert Backend.ONNX.value in message
    assert "import the module that registers it" in message


def test_the_rejection_says_when_the_name_belongs_to_the_other_backend(register: Register) -> None:
    """A torch entry is not an ONNX algorithm, so the lookup still misses — but "you registered this
    for torch" is the useful thing to read, and it has to survive the fallback to core's table."""
    register(make_torch_algo(name="nobody"))

    with pytest.raises(ValueError, match=f"registered for the {Backend.TORCH.value} backend"):
        QConfig.from_dict(qconfig_dict([{"name": "nobody"}]))


def test_a_missing_name_is_reported_as_a_missing_name(register: Register) -> None:
    """Nothing was looked up, so core's own message stands: dressing it up as an unknown algorithm
    would bury the one line that identifies the mistake."""
    register(make_algo())

    with pytest.raises(ValueError, match="must contain field 'name'"):
        QConfig.from_dict(qconfig_dict([{"alpha": 0.25}]))


def test_a_registered_name_wins_over_cores_table(register: Register) -> None:
    """Registry-first, the same precedence the torch backend uses."""
    register(make_algo(name="cle"))

    config = QConfig.from_dict(qconfig_dict([{"name": "cle", "alpha": 0.75}]))

    assert isinstance(config.algo_config[0], DummyAlgoConfig)
    assert config.algo_config[0].alpha == 0.75


def test_algo_config_from_dict_still_builds_the_built_ins(register: Register) -> None:
    register(make_algo())

    assert isinstance(from_dict({"name": "cle", "cle_steps": 2}), ALGO_NAME_TO_CLASS["cle"])


def test_algo_config_from_dict_does_not_consult_the_registry(register: Register) -> None:
    """Core's own table stays core's own. The registry-first dispatch lives one level up, in
    ``QConfig.from_dict``, so this function keeps a single job."""
    register(make_algo(name="dummyonnx"))

    with pytest.raises(ValueError, match="Unknown algo name"):
        from_dict({"name": "dummyonnx"})


# ------------------------------------------------------------------ and carries them back out


@dataclass
class NullableConfig(BaseAlgoConfig):
    """``group_size`` defaults to something other than ``None``, so an explicit ``None`` is a
    setting the dump has to carry rather than an absence it can imply. Deliberately has **no**
    ``data_type`` field, which would divert it to a different branch of the serializer."""

    name: str = "nullable"
    group_size: int | None = 128
    alpha: float = 0.5


@dataclass
class DataTypeConfig(BaseAlgoConfig):
    """``data_type`` is a name the ONNX tensor spec also uses, on a config that is not one."""

    name: str = "dtypealgo"
    data_type: int = 4


def qconfig_holding(*algos: BaseAlgoConfig) -> Any:
    return QConfig(global_config=QLayerConfig(input_tensors=XInt8Spec(), weight=XInt8Spec()), algo_config=list(algos))


def register_both(register: Register) -> None:
    register(
        make_algo(name="nullable", config_class=NullableConfig),
        make_algo(name="dtypealgo", config_class=DataTypeConfig),
    )


def test_qconfig_to_dict_writes_a_registered_config_by_its_own_to_dict(register: Register) -> None:
    register_both(register)
    algo = NullableConfig(group_size=None)

    assert qconfig_holding(algo).to_dict()["algo_config"] == [algo.to_dict()]


def test_qconfig_to_dict_keeps_an_explicitly_none_field(register: Register) -> None:
    """Dropped, the key re-reads as the dataclass default and the setting has silently changed."""
    register_both(register)

    d = qconfig_holding(NullableConfig(group_size=None)).to_dict()

    assert "group_size" in d["algo_config"][0]
    assert d["algo_config"][0]["group_size"] is None


def test_qconfig_to_dict_does_not_read_data_type_as_a_tensor_spec(register: Register) -> None:
    """The field shares a name with the ONNX tensor spec's, nothing more — rewriting it through
    ``dt_name_map`` turns a value the config understands into one it does not."""
    register_both(register)

    d = qconfig_holding(DataTypeConfig()).to_dict()

    assert d["algo_config"][0]["data_type"] == 4


@pytest.mark.parametrize(
    "algo", [NullableConfig(group_size=None), NullableConfig(group_size=32), DataTypeConfig(data_type=8)]
)
def test_a_registered_config_survives_a_qconfig_round_trip(register: Register, algo: BaseAlgoConfig) -> None:
    register_both(register)

    assert QConfig.from_dict(qconfig_holding(algo).to_dict()).algo_config == [algo]


# ------------------------------------------------------------------ end to end, through the API


class RecordingProcessor(QuarkAlgorithm):
    """Returns its input untouched, so a real quantization run still produces a usable model."""

    name = "recorder"
    config_class = DummyAlgoConfig
    backend = Backend.ONNX

    seen: list[Any] = []

    def apply(self) -> onnx.ModelProto:
        RecordingProcessor.seen.append((self.model, self.config, self.dataloader))
        return self.model.model


@pytest.mark.parametrize("stage", [AlgorithmStage.PRE_QUANT, AlgorithmStage.POST_QUANT])
def test_a_registered_algorithm_runs_during_a_real_quantization(
    register: Register, tmp_path: Any, stage: AlgorithmStage
) -> None:
    """QConfig.algo_config -> the static pipeline -> the matching pass -> the processor."""
    RecordingProcessor.seen = []
    register(make_algo(name="recorder", stage=stage, base=RecordingProcessor))

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x)

    torch.manual_seed(0)
    float_path = str(tmp_path / "model.onnx")
    quant_path = str(tmp_path / "model_quantized.onnx")
    torch.onnx.export(
        TinyModel(), torch.randn(1, 3, 4, 4), float_path, input_names=["input"], opset_version=17, dynamo=False
    )

    class Reader(CalibrationDataReader):  # type: ignore[misc]
        def __init__(self) -> None:
            self.batches = [{"input": np.random.rand(1, 3, 4, 4).astype(np.float32)}]

        def get_next(self) -> Any:
            return self.batches.pop() if self.batches else None

    config = QConfig(
        global_config=QLayerConfig(input_tensors=XInt8Spec(), weight=XInt8Spec()),
        algo_config=[named_config("recorder", alpha=0.25)],
        extra_options={"SimplifyModel": False},
    )
    ModelQuantizer(config).quantize_model(float_path, quant_path, Reader())

    assert len(RecordingProcessor.seen) == 1, "the registered algorithm did not run"
    seen_model, seen_config, seen_dataloader = RecordingProcessor.seen[0]

    # The config is the source of truth: it arrived as the user's own object, and the processor got
    # a model and a dataloader beside it — no context object, no extra_options.
    assert isinstance(seen_config, DummyAlgoConfig)
    assert seen_config.alpha == 0.25
    assert seen_dataloader is not None
    assert not hasattr(RecordingProcessor, "context")

    # The model argument, through a real run: the pipeline model on both passes. On the post-quant one it
    # also carries a float snapshot distinct from the quantized model, and the calibration ranges.
    assert isinstance(seen_model, OnnxPipelineModel)
    assert isinstance(seen_model.model, onnx.ModelProto)
    if stage is AlgorithmStage.POST_QUANT:
        assert isinstance(seen_model.float_model, onnx.ModelProto)
        assert seen_model.float_model is not seen_model.model
        assert seen_model.tensors_range is not None
        assert seen_model.applied.quant_format is not None


def _quantizer_for(tmp_path: Any, algo_config: list[Any]) -> tuple[Any, str, str]:
    """A quantizer over a throwaway model, holding ``algo_config`` verbatim."""
    float_path, quant_path = str(tmp_path / "model.onnx"), str(tmp_path / "quantized.onnx")
    onnx.save(make_model(), float_path)

    config = QConfig(global_config=QLayerConfig(input_tensors=XInt8Spec(), weight=XInt8Spec()))
    config.algo_config = algo_config
    return ModelQuantizer(config), float_path, quant_path


def test_an_algo_config_that_is_neither_kind_is_rejected(tmp_path: Any) -> None:
    """The split is by what an entry *is*. Something that is neither a built-in nor a registered
    config is a user error, and it has to be named here — forwarded as a registered config it would
    surface much later, as a stage failing to find an algorithm for a config it was handed."""
    quantizer, float_path, quant_path = _quantizer_for(tmp_path, [{"name": "dummyonnx", "alpha": 0.25}])

    with pytest.raises(ValueError, match="neither a built-in LegacyAlgoConfig nor a BaseAlgoConfig"):
        quantizer.quantize_model(float_path, quant_path)


def test_one_list_of_both_kinds_splits_by_what_each_entry_is(
    register: Register, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """The check rejects only the third case: one list holding one of each still reaches
    ``quantize_static`` as one ``_registered_algo_config`` list --- the built-in converted to its adapter's
    config, ahead of the registered one."""
    register(make_algo())
    dummy = DummyAlgoConfig(alpha=0.25)
    quantizer, float_path, quant_path = _quantizer_for(tmp_path, [CLEConfig(), dummy])

    captured: dict[str, Any] = {}
    monkeypatch.setattr(api, "quantize_static", lambda **kwargs: captured.update(kwargs))
    quantizer.quantize_model(float_path, quant_path)

    algo_config = captured["_registered_algo_config"]
    assert [c.name for c in algo_config] == ["legacy_cle", "dummyonnx"]
    assert isinstance(algo_config[0], LegacyAlgorithmConfig)
    assert algo_config[1] is dummy
    assert captured["include_cle"] is False


def test_a_registered_name_wins_over_a_built_in_config_passed_directly(
    register: Register, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Same precedence as ``from_dict``, so a config runs the same algorithm before and after a save/load."""
    register(make_algo(name="cle"))
    quantizer, float_path, quant_path = _quantizer_for(tmp_path, [CLEConfig()])

    captured: dict[str, Any] = {}
    monkeypatch.setattr(api, "quantize_static", lambda **kwargs: captured.update(kwargs))
    quantizer.quantize_model(float_path, quant_path)

    assert captured["_registered_algo_config"] == [DummyAlgoConfig(name="cle")]
    assert not captured.get("include_cle")


def test_a_registered_config_naming_nothing_is_rejected_before_the_model_is_read(
    register: Register, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Being a ``BaseAlgoConfig`` says the entry is the registered kind, not that any algorithm
    claims it. Left to the stages, the name is only looked up once preprocessing has rewritten the
    graph -- and for a post-quant algorithm, only after the whole quantization."""
    register(make_algo())
    quantizer, float_path, quant_path = _quantizer_for(tmp_path, [named_config("nobody_claims_this")])

    monkeypatch.setattr(api, "quantize_static", lambda **kwargs: pytest.fail("quantization should not have started"))

    with pytest.raises(UnknownAlgorithmError, match="Unknown algorithm 'nobody_claims_this'"):
        quantizer.quantize_model(float_path, quant_path)


def test_a_registered_config_of_the_wrong_class_is_rejected_before_the_model_is_read(
    register: Register, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """A name that resolves is not enough: the algorithm is dispatched by name but run against the
    config's fields, so the entry must also *be* the config class it declared."""
    register(make_algo())
    quantizer, float_path, quant_path = _quantizer_for(tmp_path, [OtherAlgoConfig()])

    monkeypatch.setattr(api, "quantize_static", lambda **kwargs: pytest.fail("quantization should not have started"))

    with pytest.raises(TypeError, match="must be a DummyAlgoConfig, got a OtherAlgoConfig"):
        quantizer.quantize_model(float_path, quant_path)


# ------------------------------------------------------------------ the shared registry


def test_the_torch_listing_skips_onnx_algorithms(register: Register) -> None:
    """One registry serves both backends, so a torch user's error message must not name ONNX ones."""
    register(make_algo(name="onnx_only", stage=AlgorithmStage.PRE_QUANT), make_torch_algo(name="torch_only"))

    listed = get_supported_algorithm_types()

    assert "torch_only" in listed
    assert "onnx_only" not in listed


def test_no_torch_lookup_dispatches_an_onnx_algorithm(register: Register) -> None:
    """Every torch entry point, not just the listing.

    The listing filter alone left three lookups reaching the registry by name only, so an ONNX
    algorithm named in a torch config deserialized and dispatched, then failed inside the ONNX
    processor once it was handed an ``nn.Module``. Each of these must decline the name and leave
    core's own table to answer.
    """
    register(make_algo(name="onnx_only", stage=AlgorithmStage.PRE_QUANT))

    with pytest.raises(KeyError):
        get_processor("onnx_only")

    assert _build_config_from_registered_algorithm({"name": "onnx_only"}) is None

    with pytest.raises(ValueError, match="Unsupported algorithm type: onnx_only"):
        get_algo_config("onnx_only", "llama")


def test_a_torch_lookup_still_finds_a_torch_algorithm(register: Register) -> None:
    """The guard declines the other backend, not the registry itself."""
    torch_algo = make_torch_algo(name="torch_only")
    register(torch_algo)

    assert get_processor("torch_only") is torch_algo


def test_a_backend_mismatch_falls_back_rather_than_erroring(register: Register) -> None:
    """Both backends ship a ``gptq``, so a name registered for the other one must not shadow core's.

    This is why a mismatch raises ``UnknownAlgorithmError`` rather than a distinct exception: every
    fallback site already handles it, and falling back is the correct answer.
    """
    register(make_algo(name="gptq", stage=AlgorithmStage.POST_QUANT))

    assert get_processor("gptq") is PROCESSOR_MAP["gptq"]
