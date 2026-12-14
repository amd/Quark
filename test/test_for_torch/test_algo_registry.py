#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for the algorithm registry.

No model downloads and no GPU: everything here is ``QuarkAlgorithm``, registry and
dispatch behaviour.

Every test that needs an algorithm installs a test double through :py:func:`register` rather than
relying on what the registry happens to hold. The ``register`` fixture replaces the registry's
contents outright, so Quark's own registered algorithm -- ``rotation`` -- is absent inside such a
test. It is covered by ``test_rotation_algorithm.py``; this file is about the machinery.

Core algorithms named here are ones still dispatched by core's own tables (``awq``, ``gptq``,
``smooth``). ``rotation`` is deliberately not used as a stand-in for "a name core knows", because
it is no longer one.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

from quark.common.algorithm import AlgorithmStage, UnknownAlgorithmError
from quark.torch.algorithm import ALGORITHM_REGISTRY, Backend, QuarkAlgorithm
from quark.torch.algorithm.api import PROCESSOR_MAP, get_processor
from quark.torch.quantization.config.algo_configs import (
    ALGORITHM_CONFIG_MAPS,
    get_algo_config,
    get_supported_algorithm_types,
)
from quark.torch.quantization.config.config import (
    AlgoConfig,
    AWQConfig,
    PreQuantOptConfig,
    _load_pre_optimization_config_from_dict,
    _load_quant_algo_config_from_dict,
)
from quark.torch.quantization.config.template import LLMTemplate

# ------------------------------------------------------------------ test doubles


@dataclass
class DummyAlgoConfig(AlgoConfig):
    """The config class of a fictional quantization algorithm."""

    name: str = "dummyalgo"
    magic: int = 7


@dataclass
class DummyPreOptConfig(PreQuantOptConfig):
    """The config class of a fictional pre-quantization optimization."""

    name: str = "dummypreopt"
    magic: int = 7


class DummyProcessor(QuarkAlgorithm):
    """A fictional algorithm, satisfying the contract the registry enforces.

    Inherits ``QuarkAlgorithm.__init__``, which keeps ``(model, config, dataloader)`` as attributes.
    """

    name = "dummyalgo"
    config_class = DummyAlgoConfig
    backend = Backend.TORCH

    def apply(self) -> None:
        self.applied = True


def make_algo(name: str = "dummyalgo", **kwargs: Any) -> type[QuarkAlgorithm]:
    """Build a *fresh* processor class per call.

    A new class each time, so that two doubles with the same name are genuinely different objects
    — which is what the duplicate-name test needs in order to mean anything.
    """
    attrs: dict[str, Any] = {"name": name, **kwargs}
    return type("Dummy" + name.strip().title().replace(" ", ""), (DummyProcessor,), attrs)


Register = Callable[..., None]


@pytest.fixture
def register(monkeypatch: pytest.MonkeyPatch) -> Register:
    """Install algorithms into the registry for the duration of one test.

    The registry holds its algorithms privately, so the fixture reaches in and patches them to a
    *copy*: a test which calls ``register`` then mutates the copy and leaves the real registry
    alone. Keys are built here the way ``register`` builds them: ``(backend, normalized name)``.
    """

    def _register(*processors: type[QuarkAlgorithm]) -> None:
        monkeypatch.setattr(
            ALGORITHM_REGISTRY,
            "_algorithms",
            {(processor.backend, processor.name.strip().lower()): processor for processor in processors},
        )

    return _register


# ------------------------------------------------------------------ the contract


def test_init_keeps_its_three_arguments() -> None:
    """The one constructor both backends call: ``(model, config, dataloader)``, positionally."""
    model, config, dataloader = object(), DummyAlgoConfig(), object()
    processor = make_algo()(model, config, dataloader)
    assert processor.model is model
    assert processor.config is config
    assert processor.dataloader is dataloader


def test_presets_default_to_empty() -> None:
    assert make_algo().presets == {}


def test_stage_is_optional_for_torch() -> None:
    """Torch does not dispatch on ``stage``; ``backend`` is what says which engine runs it."""
    algo = make_algo()
    assert algo.stage is None
    algo.validate()


def test_a_processor_that_skips_apply_cannot_be_instantiated() -> None:
    """``apply`` is abstract, so omitting it is caught by Python itself."""

    class Incomplete(QuarkAlgorithm):
        name = "incomplete"
        config_class = DummyAlgoConfig
        backend = Backend.TORCH

    with pytest.raises(TypeError, match="abstract"):
        Incomplete(None, None, None)  # type: ignore[abstract]


# ------------------------------------------------------------------ the registry


def test_the_registry_exposes_only_register_and_its_accessors() -> None:
    """The point of the singleton: one way in, five ways out, and no way to remove an entry."""
    assert {name for name in vars(type(ALGORITHM_REGISTRY)) if not name.startswith("_")} == {
        "register",
        "get",
        "resolve",
        "get_names",
        "get_algorithms_for_stage",
        "in_dependency_order",
    }


def test_rotation_is_registered_for_torch() -> None:
    assert ALGORITHM_REGISTRY.resolve(Backend.TORCH, "rotation")
    assert not ALGORITHM_REGISTRY.resolve(Backend.ONNX, "rotation")


def test_lookup_is_case_insensitive(register: Register) -> None:
    algo = make_algo()
    register(algo)
    assert ALGORITHM_REGISTRY.get(Backend.TORCH, "dummyalgo") is algo
    assert ALGORITHM_REGISTRY.get(Backend.TORCH, "DUMMYALGO") is algo
    assert ALGORITHM_REGISTRY.get(Backend.TORCH, "  DummyAlgo  ") is algo


def test_lookup_of_an_unregistered_name_raises() -> None:
    with pytest.raises(UnknownAlgorithmError, match="import the module that registers it"):
        ALGORITHM_REGISTRY.get(Backend.TORCH, "nosuchalgo")


def test_resolve_says_whether_get_would_answer(register: Register) -> None:
    register(make_algo())
    assert ALGORITHM_REGISTRY.resolve(Backend.TORCH, " DummyAlgo ")
    assert not ALGORITHM_REGISTRY.resolve(Backend.TORCH, "nosuchalgo")


def test_a_lookup_does_not_cross_backends(register: Register) -> None:
    """Keyed by ``(backend, name)``: an ONNX algorithm is not a torch one, whatever it is called."""
    register(make_algo(backend=Backend.ONNX, stage=AlgorithmStage.PRE_QUANT))
    assert not ALGORITHM_REGISTRY.resolve(Backend.TORCH, "dummyalgo")
    with pytest.raises(UnknownAlgorithmError, match="registered for the onnx backend, not torch"):
        ALGORITHM_REGISTRY.get(Backend.TORCH, "dummyalgo")


def test_get_algorithms_for_stage_filters_by_backend_and_stage(register: Register) -> None:
    torch_pre = make_algo(name="torch_pre", stage=AlgorithmStage.PRE_QUANT)
    onnx_pre = make_algo(name="onnx_pre", backend=Backend.ONNX, stage=AlgorithmStage.PRE_QUANT)
    register(torch_pre, onnx_pre, make_algo(name="stageless"))
    assert ALGORITHM_REGISTRY.get_algorithms_for_stage(Backend.TORCH, AlgorithmStage.PRE_QUANT) == (torch_pre,)
    assert ALGORITHM_REGISTRY.get_algorithms_for_stage(Backend.ONNX, AlgorithmStage.PRE_QUANT) == (onnx_pre,)
    assert ALGORITHM_REGISTRY.get_algorithms_for_stage(Backend.TORCH, AlgorithmStage.POST_QUANT) == ()


def test_get_names_returns_the_normalized_names_in_registration_order(register: Register) -> None:
    """The names ``get`` matches, not the spellings the classes were written with."""
    register(make_algo(name="  First  "), make_algo(name="SECOND"))
    assert ALGORITHM_REGISTRY.get_names(Backend.TORCH) == ("first", "second")


def test_get_names_lists_one_backend_only(register: Register) -> None:
    register(make_algo(name="torchy"), make_algo(name="onnxy", backend=Backend.ONNX, stage=AlgorithmStage.PRE_QUANT))
    assert ALGORITHM_REGISTRY.get_names(Backend.TORCH) == ("torchy",)
    assert ALGORITHM_REGISTRY.get_names(Backend.ONNX) == ("onnxy",)


# ------------------------------------------------------------------ register


def test_register_makes_an_algo_findable(register: Register) -> None:
    register()
    algo = make_algo()
    ALGORITHM_REGISTRY.register(algo)
    assert ALGORITHM_REGISTRY.get(Backend.TORCH, "dummyalgo") is algo
    assert ALGORITHM_REGISTRY.get_names(Backend.TORCH) == ("dummyalgo",)


def test_register_normalizes_the_name(register: Register) -> None:
    """Normalization moved to ``register`` when the algorithm became a plain class."""
    register()
    ALGORITHM_REGISTRY.register(make_algo(name="  DummyAlgo  "))
    assert ALGORITHM_REGISTRY.resolve(Backend.TORCH, "dummyalgo")


def test_registering_the_same_algo_twice_is_a_noop(register: Register) -> None:
    """A module that registers at import time must survive being imported twice."""
    register()
    algo = make_algo()
    ALGORITHM_REGISTRY.register(algo)
    ALGORITHM_REGISTRY.register(algo)
    assert ALGORITHM_REGISTRY.get(Backend.TORCH, "dummyalgo") is algo
    assert ALGORITHM_REGISTRY.get_names(Backend.TORCH) == ("dummyalgo",)


def test_registering_a_different_algo_under_a_taken_name_raises(register: Register) -> None:
    register()
    ALGORITHM_REGISTRY.register(make_algo())
    with pytest.raises(ValueError, match="already registered for the torch backend"):
        ALGORITHM_REGISTRY.register(make_algo(presets={"llama": DummyAlgoConfig()}))


def test_one_name_holds_an_entry_on_each_backend(register: Register) -> None:
    """Why the key is ``(backend, name)``: both backends ship a ``gptq``, each with its own config
    class and processor, and both have to be registrable at once.

    Pinned in both suites rather than one --- ``quark/common`` is measured by both legs' coverage
    gates, and neither leg's tests count for the other.
    """
    register()
    torch_algo = make_algo(name="gptq")
    onnx_algo = make_algo(name="gptq", backend=Backend.ONNX, stage=AlgorithmStage.POST_QUANT)
    ALGORITHM_REGISTRY.register(torch_algo)
    ALGORITHM_REGISTRY.register(onnx_algo)
    assert ALGORITHM_REGISTRY.get(Backend.TORCH, "gptq") is torch_algo
    assert ALGORITHM_REGISTRY.get(Backend.ONNX, "gptq") is onnx_algo


def test_register_rejects_an_onnx_algorithm_without_a_stage(register: Register) -> None:
    """Each ONNX pass dispatches only its own stage, so a stageless ONNX algorithm would never run.
    The check lives on the shared ``QuarkAlgorithm``, and keys off ``backend``, not off ``stage``."""
    register()
    with pytest.raises(ValueError, match="stage is required for the onnx backend"):
        ALGORITHM_REGISTRY.register(make_algo(backend=Backend.ONNX))


def test_register_rejects_a_backend_that_is_not_one(register: Register) -> None:
    register()
    with pytest.raises(TypeError, match="backend"):
        ALGORITHM_REGISTRY.register(make_algo(backend="torch"))


def test_register_rejects_a_stage_that_is_not_one(register: Register) -> None:
    register()
    with pytest.raises(TypeError, match="stage"):
        ALGORITHM_REGISTRY.register(make_algo(stage="pre_quant"))


def test_register_rejects_something_that_is_not_a_processor(register: Register) -> None:
    register()
    with pytest.raises(TypeError, match="QuarkAlgorithm"):
        ALGORITHM_REGISTRY.register(DummyAlgoConfig())  # type: ignore[arg-type]


def test_register_rejects_an_empty_name(register: Register) -> None:
    register()
    with pytest.raises(TypeError, match="non-empty"):
        ALGORITHM_REGISTRY.register(make_algo(name="   "))


def test_register_rejects_a_missing_config_class(register: Register) -> None:
    """The contract the base class states but Python does not enforce.

    A class-level annotation with no value is invisible at runtime, so a processor that never set
    ``config_class`` is a perfectly valid class. Catching it here is the whole reason ``register``
    does more than a dict assignment.
    """
    register()

    class NoConfig(DummyProcessor):
        name = "noconfig"
        config_class = None  # type: ignore[assignment]

    with pytest.raises(TypeError, match="config_class"):
        ALGORITHM_REGISTRY.register(NoConfig)


def test_a_registered_algo_reaches_every_seam(register: Register) -> None:
    """The end-to-end point of the registry: one call, and all four lookups see it."""
    register()
    default = DummyAlgoConfig(magic=9)
    algo = make_algo(presets={"llama": default})
    ALGORITHM_REGISTRY.register(algo)

    assert "dummyalgo" in get_supported_algorithm_types()
    assert get_algo_config("dummyalgo", "llama") is default
    assert get_processor("dummyalgo") is algo
    assert isinstance(_load_quant_algo_config_from_dict({"name": "dummyalgo"}), DummyAlgoConfig)


# ------------------------------------------------------------------ the seam into core


def test_an_algo_is_listed_among_the_supported_algorithm_types(register: Register) -> None:
    register(make_algo())
    supported = get_supported_algorithm_types()
    assert "dummyalgo" in supported
    # Core's own algorithms are still listed, and still first.
    assert supported[: len(ALGORITHM_CONFIG_MAPS)] == list(ALGORITHM_CONFIG_MAPS)


def test_an_algo_claiming_a_core_name_is_listed_once(register: Register) -> None:
    register(make_algo(name="awq"))
    assert get_supported_algorithm_types().count("awq") == 1


def test_a_mixed_case_algo_is_listed_under_its_normalized_name(register: Register) -> None:
    """The list is what callers match a lower-cased name against, so it has to hold that name.

    Listing the as-written ``"ReviewAlgo"`` made the algorithm unreachable: ``register`` normalizes,
    so every lookup matches ``"reviewalgo"``, and ``LLMTemplate`` rejects what it cannot find in
    this list.
    """
    register(make_algo(name="ReviewAlgo"))
    supported = get_supported_algorithm_types()
    assert "reviewalgo" in supported
    assert "ReviewAlgo" not in supported


def test_a_mixed_case_algo_claiming_a_core_name_is_still_listed_once(register: Register) -> None:
    """Deduplication against core's names is by normalized name, so case cannot smuggle a second."""
    register(make_algo(name="AWQ"))
    supported = get_supported_algorithm_types()
    assert supported.count("awq") == 1
    assert "AWQ" not in supported


def test_get_algo_config_returns_the_algos_per_model_default(register: Register) -> None:
    default = DummyAlgoConfig(magic=1)
    register(make_algo(presets={"llama": default}))
    assert get_algo_config("dummyalgo", "llama") is default
    assert get_algo_config("DummyAlgo", "llama") is default
    # A model the algorithm ships no default for is a miss, not an error — as for core algorithms.
    assert get_algo_config("dummyalgo", "some_unknown_arch") is None


def test_get_algo_config_prefers_the_registry_over_cores_own_map(register: Register) -> None:
    default = DummyAlgoConfig(magic=2)
    register(make_algo(name="awq", presets={"llama": default}))
    assert get_algo_config("awq", "llama") is default


def test_get_algo_config_still_serves_core_algorithms(register: Register) -> None:
    register(make_algo())
    assert get_algo_config("awq", "llama") is ALGORITHM_CONFIG_MAPS["awq"]["llama"]


def test_get_algo_config_still_rejects_an_unknown_algorithm(register: Register) -> None:
    register(make_algo())
    with pytest.raises(ValueError, match="Unsupported algorithm type"):
        get_algo_config("nosuchalgo", "llama")


def test_an_algos_processor_is_dispatched(register: Register) -> None:
    algo = make_algo()
    register(algo)
    assert get_processor("dummyalgo") is algo


def test_a_registered_processor_wins_over_the_processor_map(register: Register) -> None:
    algo = make_algo(name="awq")
    register(algo)
    assert get_processor("awq") is algo


def test_core_processors_are_still_dispatched(register: Register) -> None:
    register(make_algo())
    assert get_processor("gptq") is PROCESSOR_MAP["gptq"]


def test_dispatching_an_unknown_algorithm_raises() -> None:
    with pytest.raises(KeyError):
        get_processor("nosuchalgo")


def test_an_algo_claims_its_name_in_the_quant_algo_loader(register: Register) -> None:
    register(make_algo())
    config = _load_quant_algo_config_from_dict({"name": "dummyalgo", "magic": 5})
    assert isinstance(config, DummyAlgoConfig)
    assert config.magic == 5


def test_an_algo_claims_its_name_in_the_pre_optimization_loader(register: Register) -> None:
    register(make_algo(name="dummypreopt", config_class=DummyPreOptConfig))
    config = _load_pre_optimization_config_from_dict({"name": "dummypreopt", "magic": 5})
    assert isinstance(config, DummyPreOptConfig)


def test_core_algorithms_still_load_when_nothing_claims_the_name(register: Register) -> None:
    register(make_algo())
    config = _load_quant_algo_config_from_dict({"name": "awq", "scaling_layers": []})
    assert isinstance(config, AWQConfig)


def test_the_registry_is_consulted_before_cores_own_branches(register: Register) -> None:
    """A registered processor claiming a core name wins, and owns deserialization for it.

    This is the ordering that lets a registered algorithm take over a name core already has a
    branch for. ``awq`` stands in, since ``rotation`` no longer has a core branch to win against.
    """
    register(make_algo(name="awq"))
    config = _load_quant_algo_config_from_dict({"name": "awq", "magic": 2})
    assert isinstance(config, DummyAlgoConfig)
    assert config.magic == 2


# ------------------------------------------------------------------ LLMTemplate


def test_llm_template_selects_an_algo_registered_after_import(register: Register) -> None:
    """``LLMTemplate`` must not cache the supported-algorithm list or the per-model defaults.

    A snapshot taken when ``template`` is imported cannot contain an out-of-tree algorithm, which
    is what made ``--quant_algo <name>`` unreachable for one. Both lookups have to happen at the
    point of use.
    """
    default = DummyAlgoConfig(magic=3)
    register(make_algo(presets={"llama": default}))

    template = LLMTemplate.get("llama")
    config = template.get_config(scheme="int4_wo_128", algorithm=["dummyalgo"])

    assert config.algo_config == [default]
    # Core's own algorithms are untouched by the lookup change.
    assert template.get_config(scheme="int4_wo_128", algorithm=["awq"]).algo_config == [
        ALGORITHM_CONFIG_MAPS["awq"]["llama"]
    ]


def test_llm_template_requires_a_config_for_an_algo_with_no_default(register: Register) -> None:
    """A missing per-model default is still the caller's problem, not a silent fallback."""
    register(make_algo())
    template = LLMTemplate.get("llama")

    with pytest.raises(NotImplementedError, match="No built-in dummyalgo configuration"):
        template.get_config(scheme="int4_wo_128", algorithm=["dummyalgo"])

    supplied = DummyAlgoConfig(magic=9)
    config = template.get_config(scheme="int4_wo_128", algorithm=["dummyalgo"], algo_configs={"dummyalgo": supplied})
    assert config.algo_config == [supplied]


def test_llm_template_selects_a_mixed_case_algo_by_its_normalized_name(register: Register) -> None:
    """The reviewer's case: registered as ``ReviewAlgo``, selected as ``reviewalgo``.

    ``get_config`` lower-cases the requested name and looks it up in
    ``get_supported_algorithm_types()``, so the as-written spelling in that list turned a correctly
    registered algorithm into "Unsupported algorithm".
    """
    default = DummyAlgoConfig(magic=4)
    register(make_algo(name="ReviewAlgo", presets={"llama": default}))

    template = LLMTemplate.get("llama")
    assert template.get_config(scheme="int4_wo_128", algorithm=["reviewalgo"]).algo_config == [default]
    assert template.get_config(scheme="int4_wo_128", algorithm=["ReviewAlgo"]).algo_config == [default]


def test_llm_template_still_rejects_an_unknown_algorithm(register: Register) -> None:
    register(make_algo())
    with pytest.raises(ValueError, match="Unsupported algorithm: nosuchalgo"):
        LLMTemplate.get("llama").get_config(scheme="int4_wo_128", algorithm=["nosuchalgo"])
