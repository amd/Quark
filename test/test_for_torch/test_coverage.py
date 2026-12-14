#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for the algorithm module-selection coverage report (``quark.torch.algorithm.utils.coverage``).

Regression origin: every ``qwen4_exp`` GPTQ/GPTAQ/QRONOS ``inside_layer_modules`` entry and every
AWQ/AutoSmoothQuant ``scaling_layers`` entry matched zero modules, because unindexed names such as
``mlp.experts.down_proj`` do not match ``mlp.experts.17.down_proj`` under ``fnmatch``. Nothing
warned, so the exported checkpoint matched plain RTN while carrying the algorithm's name. These
tests pin that a pattern matching nothing is reported by name.

The file has four parts: ``SelectionPlan`` on its own, the shipped configs checked against the
module names they declare, the plans the processors build, and a run on a tiny HF model. A
model supplies the real module names, so the catalogue checks cannot show that a config fits an
architecture (the ``qwen4_exp`` patterns matched themselves and nothing in the model). They catch
what no model could satisfy: a scaling group that ``get_layers_for_scaling`` drops although the
layer has every module the group names, and malformed ``inside_layer_modules``.
"""

import contextlib
import copy
import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from quark.common.config import BaseAlgoConfig
from quark.torch import ModelQuantizer
from quark.torch.algorithm import api as algo_api
from quark.torch.algorithm import common as common_module
from quark.torch.algorithm.awq import auto_smooth as auto_smooth_module
from quark.torch.algorithm.awq import awq as awq_module
from quark.torch.algorithm.awq.auto_smooth import AutoSmoothQuantProcessor
from quark.torch.algorithm.awq.awq import AwqProcessor
from quark.torch.algorithm.common import BaseHessianProcessor
from quark.torch.algorithm.utils import coverage
from quark.torch.algorithm.utils import prepare as prepare_module
from quark.torch.algorithm.utils.coverage import SelectionPlan
from quark.torch.algorithm.utils.prepare import build_scaling_selection_plan
from quark.torch.quantization import Int8PerTensorSpec, QConfig, QLayerConfig
from quark.torch.quantization.config.algo_configs import ALGORITHM_CONFIG_MAPS, get_algo_config

# The patterns as they were shipped (dead) and as they are now (live).
BROKEN_PATTERNS = ["mlp.experts.gate_proj", "mlp.experts.up_proj", "mlp.experts.down_proj"]
FIXED_PATTERNS = ["mlp.experts.*.gate_proj", "mlp.experts.*.up_proj", "mlp.experts.*.down_proj"]

NUM_EXPERTS = 8


@contextlib.contextmanager
def captured_logs(screen_logger):
    """Capture what a Quark ScreenLogger emits.

    pytest's ``caplog`` cannot see these records: ScreenLogger sets ``propagate = False`` on its
    underlying logger, so nothing reaches the root logger that caplog attaches to. Attach to the
    logger itself instead.
    """
    emitted: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            emitted.append(record.getMessage())

    handler = _Collect()
    logger = screen_logger.logger
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield emitted
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


def moe_layer_names(num_experts: int = NUM_EXPERTS) -> list[str]:
    return [f"mlp.experts.{i}.{proj}" for i in range(num_experts) for proj in ("gate_proj", "up_proj", "down_proj")]


def dense_layer_names() -> list[str]:
    return [f"mlp.{proj}" for proj in ("gate_proj", "up_proj", "down_proj")]


def repeat(names: list[str], count: int) -> dict[str, list[str]]:
    """``count`` groups that each offer the same module names."""
    return {f"layer.{i}": names for i in range(count)}


def make_plan(patterns, module_names, kind="inside_layer_modules", algorithm="TestProcessor") -> SelectionPlan:
    """Build a plan through ``SelectionPlan.resolve()`` with the same patterns for every group."""
    return SelectionPlan.resolve(
        algorithm=algorithm,
        kind=kind,
        patterns=dict.fromkeys(module_names, patterns),
        module_names=module_names,
    )


@pytest.mark.parametrize(
    ("patterns", "expected_per_pattern"),
    [
        pytest.param(BROKEN_PATTERNS, 0, id="unindexed-never-matches-indexed-names"),
        pytest.param(FIXED_PATTERNS, NUM_EXPERTS, id="indexed-glob-matches-every-expert"),
    ],
)
def test_expert_pattern_regression(patterns, expected_per_pattern):
    plan = make_plan(patterns, {"layer.0": moe_layer_names()})
    assert all(len(names) == expected_per_pattern for names in plan.groups["layer.0"].values())


def test_patterns_can_differ_per_group():
    plan = SelectionPlan.resolve(
        algorithm="TestProcessor",
        kind="inside_layer_modules",
        patterns={"attn": ["self_attn.q_proj"], "mlp": ["mlp.gate_proj", "mlp.down_proj"]},
        module_names={"attn": ["self_attn.q_proj", "self_attn.k_proj"], "mlp": dense_layer_names()},
    )
    assert plan.groups == {
        "attn": {"self_attn.q_proj": ("self_attn.q_proj",)},
        "mlp": {"mlp.gate_proj": ("mlp.gate_proj",), "mlp.down_proj": ("mlp.down_proj",)},
    }


def test_resolve_rejects_patterns_and_module_names_for_different_groups():
    with pytest.raises(ValueError, match="same groups"):
        SelectionPlan.resolve(
            algorithm="TestProcessor",
            kind="inside_layer_modules",
            patterns={"layer.0": ["mlp.gate_proj"]},
            module_names={"layer.1": ["mlp.gate_proj"]},
        )


def test_selection_plan_usage_mirrors_apply():
    """How apply() consumes a SelectionPlan: read the stored matches per group and pattern -- the
    exact module names that were reported on, never re-resolved or re-matched at execution time.
    """
    patterns = ("mlp.gate_proj", "mlp.down_proj")
    module_names = {
        "layer.0": ["mlp.gate_proj", "mlp.down_proj"],  # both present
        "layer.1": ["mlp.gate_proj"],  # down_proj missing in this group
    }
    plan = make_plan(patterns, module_names, algorithm="GptqProcessor")
    plan.validate()

    dispatched = []
    for group in module_names:
        for matched_names in plan.groups[group].values():
            dispatched.extend(matched_names)

    assert dispatched == ["mlp.gate_proj", "mlp.down_proj", "mlp.gate_proj"]


def test_stored_selection_is_read_only():
    plan = make_plan(FIXED_PATTERNS, {"layer.0": moe_layer_names()})
    with pytest.raises(TypeError):
        plan.groups["layer.0"]["mlp.experts.*.down_proj"] = ()


def test_matching_patterns_do_not_warn():
    with captured_logs(coverage.logger) as logs:
        make_plan(FIXED_PATTERNS, repeat(moe_layer_names(), 4)).validate()
    assert logs == []


@pytest.mark.parametrize(
    ("patterns", "names", "expected_unmatched"),
    [
        pytest.param(
            ["mlp.gate_proj", "mlp.experts.*.down_proj"],
            dense_layer_names(),
            ["mlp.experts.*.down_proj"],
            id="partial-match",
        ),
        pytest.param(BROKEN_PATTERNS, moe_layer_names(), BROKEN_PATTERNS, id="no-match"),
    ],
)
def test_unmatched_patterns_are_named_in_a_warning_and_do_not_raise(patterns, names, expected_unmatched):
    plan = make_plan(patterns, repeat(names, 4), algorithm="GptqProcessor")
    with captured_logs(coverage.logger) as logs:
        plan.validate()
    text = "\n".join(logs)
    assert all(repr(p) in text for p in expected_unmatched)
    assert not any(repr(p) in text for p in set(patterns) - set(expected_unmatched))


def test_a_layer_that_has_none_of_a_block_is_not_reported():
    # layer.0 is dense, layer.1 is MoE: the experts block is absent from layer.0, not misspelled in it.
    plan = make_plan(FIXED_PATTERNS, {"layer.0": dense_layer_names(), "layer.1": moe_layer_names()})
    with captured_logs(coverage.logger) as logs:
        plan.validate()
    assert logs == []


def test_a_missing_member_of_a_block_the_layer_has_is_reported_with_that_layer():
    # layer.1 has experts but no down_proj: its block is present, so the unmatched pattern is an error there.
    without_down_proj = [name for name in moe_layer_names() if not name.endswith("down_proj")]
    plan = make_plan(FIXED_PATTERNS, {"layer.0": moe_layer_names(), "layer.1": without_down_proj})
    with captured_logs(coverage.logger) as logs:
        plan.validate()
    text = "\n".join(logs)
    assert "'mlp.experts.*.down_proj': no match in 1 of 2 groups" in text
    assert "layer.1" in text
    assert "layer.0" not in text
    assert "gate_proj" not in text


def test_blocks_can_be_named_when_the_pattern_has_no_dotted_prefix():
    groups = {"g0": {"first (a.b)": ("m",), "second (a.b)": ()}, "g1": {"first (a.b)": ("m",), "second (a.b)": ("m",)}}
    with captured_logs(coverage.logger) as without_blocks:
        SelectionPlan("T", "kind", groups).validate()
    with captured_logs(coverage.logger) as with_blocks:
        SelectionPlan("T", "kind", groups, blocks={"first (a.b)": "attn", "second (a.b)": "attn"}).validate()
    assert without_blocks == []
    assert "'second (a.b)': no match in 1 of 2 groups" in "\n".join(with_blocks)


# --- Shipped configs, checked against the module names they declare ---


CONFIGS_WITH_INSIDE_LAYER_MODULES = [
    pytest.param(config, id=f"{algorithm}/{model_type}")
    for algorithm, configs in sorted(ALGORITHM_CONFIG_MAPS.items())
    for model_type, config in sorted(configs.items())
    if getattr(config, "inside_layer_modules", None) is not None
]
SCALING_GROUPS = [
    pytest.param(group, id=f"{algorithm}/{model_type}/group{index}")
    for algorithm, configs in sorted(ALGORITHM_CONFIG_MAPS.items())
    for model_type, config in sorted(configs.items())
    for index, group in enumerate(getattr(config, "scaling_layers", None) or [])
]
# TwoBitScalarConfig selects with include_layers / exclude_layers globs, so it has no scaling_layers or inside_layer_modules.
CONFIGS_WITHOUT_SELECTION_PATTERNS = {
    f"twobitscalar/{model_type}" for model_type in ALGORITHM_CONFIG_MAPS["twobitscalar"]
}


def _layer_with(paths: list[str]) -> nn.Module:
    layer = nn.Module()
    for path in paths:
        *parents, leaf = path.split(".")
        module = layer
        for name in parents:
            if not hasattr(module, name):
                setattr(module, name, nn.Module())
            module = getattr(module, name)
        if not hasattr(module, leaf):
            setattr(module, leaf, nn.Linear(2, 2))
    return layer


def _paths_a_group_needs(group: dict) -> list[str]:
    """Every module a group names. A ``*`` becomes expert 0 and 1; MoE ``prev_op`` and ``inp`` sit under each expert."""
    paths = []
    for target in group["layers"]:
        if "*" not in target:
            paths += [target, group["prev_op"], group["inp"]]
            paths += [group["module2inspect"]] if group.get("module2inspect") else []
            continue
        for expert in ("0", "1"):
            concrete = target.replace("*", expert)
            prefix = concrete.rpartition(".")[0]
            paths += [concrete, f"{prefix}.{group['prev_op']}", f"{prefix}.{group['inp']}"]
    return paths


@pytest.mark.parametrize("group", SCALING_GROUPS)
def test_a_shipped_scaling_group_is_applied_to_a_layer_that_has_every_module_it_names(group):
    model = nn.Module()
    model.layers = nn.ModuleList([_layer_with(_paths_a_group_needs(group))])
    hook_every_module = lambda layer: [name for name, _ in layer.named_modules() if name]  # noqa: E731

    plan = build_scaling_selection_plan("Catalogue", model, "layers", [copy.deepcopy(group)], hook_every_module)

    assert any(plan.groups["layers.0"].values()), f"get_layers_for_scaling drops this group: {group}"


@pytest.mark.parametrize("config", CONFIGS_WITH_INSIDE_LAYER_MODULES)
def test_shipped_inside_layer_modules_are_distinct_plain_patterns(config):
    patterns = config.inside_layer_modules
    assert patterns, "an empty list selects nothing"
    assert all(isinstance(pattern, str) and pattern for pattern in patterns)
    assert len(set(patterns)) == len(patterns), "a repeated pattern selects the same modules twice"
    assert not any(set("[]?") & set(pattern) for pattern in patterns), "fnmatch treats these as wildcards"


def test_every_shipped_config_has_selection_patterns_or_is_listed_as_not_having_them():
    without = {
        f"{algorithm}/{model_type}"
        for algorithm, configs in ALGORITHM_CONFIG_MAPS.items()
        for model_type, config in configs.items()
        if not getattr(config, "scaling_layers", None) and not getattr(config, "inside_layer_modules", None)
    }
    assert without == CONFIGS_WITHOUT_SELECTION_PATTERNS


# --- Hessian family: GPTQ, GPTAQ, Qronos ---


def test_hessian_plan_matches_each_layers_quantizable_linears(monkeypatch):
    quantized, unquantized = SimpleNamespace(_weight_quantizer=object()), SimpleNamespace(_weight_quantizer=None)
    linears = [
        {"self_attn.q_proj": quantized, "mlp.down_proj": unquantized},
        {"self_attn.q_proj": quantized, "mlp.down_proj": quantized},
    ]
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module(), nn.Module()])
    monkeypatch.setattr(
        common_module, "get_named_quant_linears", lambda layer: linears[list(model.layers).index(layer)]
    )

    processor = object.__new__(BaseHessianProcessor)
    processor.model = model
    processor.model_decoder_layers = "layers"
    processor.inside_layer_modules = ["self_attn.q_proj", "mlp.down_proj"]

    # Groups are keyed ``<model_decoder_layers>.<i>``, which is how apply() looks them up.
    assert processor._build_selection_plan().groups == {
        "layers.0": {"self_attn.q_proj": ("self_attn.q_proj",), "mlp.down_proj": ()},
        "layers.1": {"self_attn.q_proj": ("self_attn.q_proj",), "mlp.down_proj": ("mlp.down_proj",)},
    }


def test_hessian_apply_dispatches_exactly_the_planned_modules(monkeypatch):
    class Layer(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index = index

    def quantizable(*names):
        return {name: SimpleNamespace(_weight_quantizer=SimpleNamespace(group_size=64)) for name in names}

    per_layer = {0: quantizable("self_attn.q_proj", "mlp.down_proj"), 1: quantizable("mlp.down_proj")}
    collected: list[tuple[int, list[str]]] = []

    class Stub(BaseHessianProcessor):
        def __init__(self):
            pass

        def _get_algorithm_instance(self, layer):
            return SimpleNamespace(nsamples=1, free=lambda: None)

        def _quantize_layer(self, *args, **kwargs):
            pass

        def _collect_statistics(self, layer, grouped_inner_layers, *args, **kwargs):
            collected.append((layer.index, list(grouped_inner_layers)))

    monkeypatch.setattr(common_module, "get_named_quant_linears", lambda layer: per_layer[layer.index])
    monkeypatch.setattr(common_module, "get_device", lambda obj: torch.device("cuda:0"))
    monkeypatch.setattr(common_module, "move_to_device", lambda obj, device: obj)
    monkeypatch.setattr(common_module, "reset_model_kv_cache", lambda model, use_cache=False: False)
    monkeypatch.setattr(common_module, "clear_memory", lambda: None)
    monkeypatch.setattr(common_module, "block_forward", lambda *args, **kwargs: [torch.zeros(1)])

    processor = Stub()
    processor.model = SimpleNamespace(layers=nn.ModuleList([Layer(0), Layer(1)]))
    processor.model_decoder_layers = "layers"
    processor.inside_layer_modules = ["self_attn.q_proj", "mlp.down_proj", "mlp.experts.gate_up_proj"]
    processor.selection_plan = processor._build_selection_plan()
    processor.modules = list(processor.model.layers)
    processor.module_kwargs = {}
    processor.inps = [torch.zeros(1)]
    processor.device_map = {}
    processor._use_original_weight = False

    processor.apply()

    # Patterns run in the order given; one with no match in a layer gets an empty group, as before the plan.
    assert collected == [
        (0, ["self_attn.q_proj"]),
        (0, ["mlp.down_proj"]),
        (0, []),
        (1, []),
        (1, ["mlp.down_proj"]),
        (1, []),
    ]


def test_hessian_processor_resolves_its_plan_before_it_caches_calibration_inputs(monkeypatch):
    def init_blockwise_algo(model, model_decoder_layers, data_loader):
        assert any("inside_layer_modules" in message for message in logs)
        return [], {}, []

    monkeypatch.setattr(common_module, "init_blockwise_algo", init_blockwise_algo)
    monkeypatch.setattr(common_module, "init_device_map", lambda model: {})
    monkeypatch.setattr(common_module, "get_named_quant_linears", lambda layer: {})
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module()])
    model.weight = nn.Parameter(torch.zeros(1))
    config = SimpleNamespace(
        block_size=128,
        desc_act=False,
        static_groups=False,
        inside_layer_modules=["mlp.down_proj"],
        model_decoder_layers="layers",
    )

    with captured_logs(coverage.logger) as logs:
        processor = BaseHessianProcessor(model, config, data_loader=None)

    assert processor.selection_plan.groups == {"layers.0": {"mlp.down_proj": ()}}


# --- AWQ family: AWQ, AutoSmoothQuant, SmoothQuant ---


def test_awq_and_auto_smoothquant_hook_the_modules_get_layers_for_scaling_reads_inputs_from(monkeypatch):
    layer = _layer_with(["self_attn.q_proj", "self_attn.k_proj", "mlp.experts.0.down_proj"])
    quantized = {name: layer.get_submodule(name) for name in ("self_attn.q_proj", "mlp.experts.0.down_proj")}
    monkeypatch.setattr(awq_module, "get_named_quant_linears", lambda _: quantized)
    monkeypatch.setattr(auto_smooth_module, "get_named_quant_linears", lambda _: quantized)
    auto_smooth = object.__new__(AutoSmoothQuantProcessor)
    auto_smooth.scaling_layers = [{"prev_op": "up_proj", "layers": ["down_proj"], "inp": "down_proj"}]

    # AWQ: quantized linears plus MoE containers. AutoSmoothQuant: that set cut down to the modules some
    # group names as ``inp``. (SmoothQuant hooks every ``nn.Linear``; the end-to-end test covers it.)
    assert set(AwqProcessor._hooked_modules(layer)) == {"self_attn.q_proj", "mlp.experts.0.down_proj", "mlp"}
    assert set(auto_smooth._hooked_modules(layer)) == {"mlp.experts.0.down_proj"}


DENSE = {"prev_op": "input_layernorm", "layers": ["self_attn.k_proj"], "inp": "self_attn.q_proj"}
MOE = {"prev_op": "up_proj", "layers": ["mlp.experts.*.down_proj"], "inp": "down_proj"}
MOE_PATHS = ["mlp.experts.0.up_proj", "mlp.experts.0.down_proj"]


def _decoder_layer(*extra_paths: str) -> nn.Module:
    """Attention linears and an input norm, plus any ``extra_paths`` (for example ``MOE_PATHS``)."""
    layer = _layer_with(["self_attn.q_proj", "self_attn.k_proj", *extra_paths])
    layer.input_layernorm = nn.LayerNorm(2)
    return layer


def _plan(layers, scaling_layers, hooked):
    model = nn.Module()
    model.layers = nn.ModuleList(layers)
    return build_scaling_selection_plan("AwqProcessor", model, "layers", scaling_layers, lambda _: hooked)


def _warnings_for(layers, scaling_layers):
    with captured_logs(coverage.logger) as logs:
        _plan(layers, scaling_layers, hooked=["self_attn.q_proj", *MOE_PATHS]).validate()
    return logs


@pytest.mark.parametrize(
    ("group", "hooked", "scaled"),
    [
        pytest.param(DENSE, ["self_attn.q_proj"], True, id="only-inp-hooked-target-may-be-unquantized"),
        pytest.param({**DENSE, "prev_op": "missing_norm"}, ["self_attn.q_proj"], False, id="bad-prev_op"),
        pytest.param({**DENSE, "layers": ["self_attn.missing"]}, ["self_attn.q_proj"], False, id="bad-layers"),
        pytest.param({**DENSE, "inp": "self_attn.missing"}, ["self_attn.q_proj"], False, id="bad-inp"),
        pytest.param(DENSE, [], False, id="inp-not-hooked"),
        pytest.param({**DENSE, "module2inspect": "missing"}, ["self_attn.q_proj"], False, id="bad-module2inspect"),
        pytest.param({**DENSE, "module2inspect": ""}, ["self_attn.q_proj"], True, id="module2inspect-is-layer"),
    ],
)
def test_scaling_plan_reports_a_group_exactly_when_get_layers_for_scaling_drops_it(group, hooked, scaled):
    plan = _plan([_decoder_layer()], [group], hooked)

    assert bool(plan.groups["layers.0"][str(group)]) is scaled


def test_scaling_plan_finds_a_target_reachable_only_through_a_property():
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self._proj = nn.Linear(2, 2)

        @property
        def aliased_proj(self):
            return self._proj

    group = {"prev_op": "_proj", "layers": ["aliased_proj"], "inp": "aliased_proj"}

    assert _plan([Layer()], [group], ["aliased_proj"]).groups["layers.0"][str(group)] == ("aliased_proj",)


@pytest.mark.parametrize(
    ("expert_pattern", "scaled"),
    [
        pytest.param("mlp.experts.down_proj", False, id="unindexed-matches-nothing"),
        pytest.param("mlp.experts.*.down_proj", True, id="indexed-glob-matches"),
    ],
)
def test_scaling_plan_moe_group_needs_a_pattern_that_matches_the_indexed_names(expert_pattern, scaled):
    group = {**MOE, "layers": [expert_pattern]}

    plan = _plan([_layer_with(MOE_PATHS)], [group], hooked=MOE_PATHS)

    assert bool(plan.groups["layers.0"][str(group)]) is scaled


def test_scaling_plan_keeps_every_layer_and_group_apart():
    good = {"prev_op": "input_layernorm", "layers": ["self_attn.k_proj", "self_attn.q_proj"], "inp": "self_attn.q_proj"}
    bad = {"prev_op": "post_attention_layernorm", "layers": ["self_attn.k_proj"], "inp": "self_attn.q_proj"}
    layer_0, layer_1 = _decoder_layer(), _decoder_layer()
    layer_0.post_attention_layernorm = nn.LayerNorm(2)
    del layer_1.input_layernorm

    plan = _plan([layer_0, layer_1], [good, bad], hooked=["self_attn.q_proj"])

    assert plan.groups == {
        "layers.0": {str(good): ("self_attn.k_proj", "self_attn.q_proj"), str(bad): ("self_attn.k_proj",)},
        "layers.1": {str(good): (), str(bad): ()},
    }


def test_scaling_plan_without_scaling_groups_has_nothing_to_report():
    plan = _plan([_decoder_layer()], [], hooked=[])

    with captured_logs(coverage.logger) as logs:
        plan.validate()
    assert plan.groups == {"layers.0": {}}
    assert logs == []


def test_scaling_plan_does_not_repeat_the_runtime_skip_warning_and_restores_the_logger():
    with captured_logs(prepare_module.logger) as logs:
        # Both linears hooked: get_layers_for_scaling falls back to its MoE branch and logs "Skip smoothing".
        _plan([_decoder_layer()], [{**DENSE, "prev_op": "missing_norm"}], ["self_attn.q_proj", "self_attn.k_proj"])

    assert logs == []
    assert prepare_module.logger.logger.disabled is False


def test_scaling_groups_of_a_block_the_layer_lacks_are_not_reported():
    # layer 0 is dense, layer 1 is MoE: the experts group applies to layer 1 only.
    assert _warnings_for([_decoder_layer(), _decoder_layer(*MOE_PATHS)], [DENSE, MOE]) == []


def test_scaling_group_dropped_next_to_a_working_group_of_its_block_is_reported():
    # Both attention groups work in layer 0; in layer 1 only the one that does not need post_attention_layernorm does.
    layer_0, layer_1 = _decoder_layer(), _decoder_layer()
    layer_0.post_attention_layernorm = nn.LayerNorm(2)
    second = {"prev_op": "post_attention_layernorm", "layers": ["self_attn.q_proj"], "inp": "self_attn.q_proj"}

    warnings = _warnings_for([layer_0, layer_1], [DENSE, second])

    assert len(warnings) == 1
    assert "no match in 1 of 2 groups, e.g. ['layers.1']" in warnings[0]
    assert str(second) in warnings[0]
    assert str(DENSE) not in warnings[0]


# --- End to end on a tiny HF model ---


MODEL_ID = "trl-internal-testing/tiny-random-LlamaForCausalLM"


def _model_and_loader():
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(MODEL_ID))
    tokenized = AutoTokenizer.from_pretrained(MODEL_ID)("Hello, how are you?", return_tensors="pt")
    return model, DataLoader(tokenized["input_ids"])


def _quant_config(algo_config, exclude=()):
    layer_config = QLayerConfig(
        input_tensors=Int8PerTensorSpec(is_dynamic=True).to_quantization_spec(),
        weight=Int8PerTensorSpec(is_dynamic=False).to_quantization_spec(),
    )
    return QConfig(global_quant_config=layer_config, exclude=list(exclude), algo_config=[algo_config])


@pytest.mark.parametrize("algorithm", ["awq", "autosmoothquant", "smoothquant"])
@pytest.mark.parametrize(
    ("broken_field", "broken_value"),
    [(None, None), ("layers", ["nonexistent_proj"]), ("prev_op", "nonexistent_norm"), ("inp", "nonexistent_proj")],
    ids=["shipped-config", "layers-match-nothing", "prev_op-missing", "inp-missing"],
)
def test_scaling_algorithms_warn_only_when_a_scaling_group_is_dropped(
    algorithm: str, broken_field: str | None, broken_value: object
):
    algo_config = copy.deepcopy(get_algo_config(algorithm, "llama"))
    if broken_field is not None:
        for group in algo_config.scaling_layers:
            group[broken_field] = broken_value
    model, loader = _model_and_loader()

    with captured_logs(coverage.logger) as logs:
        quant_model = ModelQuantizer(_quant_config(algo_config)).quantize_model(model, loader)

    assert hasattr(quant_model.model.layers[0].self_attn.q_proj, "_weight_quantizer")
    assert any("scaling_layers pattern(s) matched no modules" in message for message in logs) is (
        broken_field is not None
    )


def test_smoothquant_does_not_warn_about_a_scaled_layer_that_is_excluded_from_quantization():
    """SmoothQuant scales every linear its groups name, so an excluded ``down_proj`` is not "unmatched"."""
    model, loader = _model_and_loader()
    down_proj_before = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    quant_config = _quant_config(get_algo_config("smoothquant", "llama"), exclude=["*mlp.down_proj"])

    with captured_logs(coverage.logger) as logs:
        quant_model = ModelQuantizer(quant_config).quantize_model(model, loader)

    down_proj = quant_model.model.layers[0].mlp.down_proj
    assert type(down_proj) is torch.nn.Linear  # excluded: not wrapped by a quantizer
    assert not torch.equal(down_proj.weight, down_proj_before)  # yet SmoothQuant scaled it
    assert not any("scaling_layers" in message for message in logs)


SELECTION_CHECK_ALGORITHMS = ["autosmoothquant", "awq", "gptaq", "gptq", "local_hessian", "qronos", "smooth"]


def test_selection_check_flag_is_set_on_exactly_the_algorithms_that_build_a_plan():
    assert algo_api._selection_check_algorithms() == SELECTION_CHECK_ALGORITHMS
    for name in SELECTION_CHECK_ALGORITHMS:
        assert algo_api.get_processor(name).supports_selection_check is True
    assert algo_api.get_processor("osscar").supports_selection_check is False


def test_algorithm_without_a_selection_check_warns_that_nothing_is_checked(monkeypatch):
    class UncheckedProcessor:
        def __init__(self, model, algo_config, dataloader):
            pass

        def apply(self):
            pass

    monkeypatch.setattr(algo_api, "get_device_map", lambda model, is_accelerate: {})
    monkeypatch.setattr(algo_api, "set_device_map", lambda model, device_map: model)
    monkeypatch.setitem(algo_api.PROCESSOR_MAP, "unchecked", UncheckedProcessor)
    unchecked = BaseAlgoConfig()
    unchecked.name = "unchecked"
    config = SimpleNamespace(algo_config=[unchecked])

    with captured_logs(algo_api.logger) as logs:
        algo_api.apply_advanced_quant_algo(nn.Linear(2, 2), config, is_accelerate=False)

    warnings = [message for message in logs if "no check is done" in message]
    assert len(warnings) == 1
    assert warnings[0].startswith("unchecked:")
    assert "gptq" in warnings[0]


def test_algorithm_with_a_selection_check_does_not_warn_that_nothing_is_checked(monkeypatch):
    class CheckedProcessor:
        supports_selection_check = True

        def __init__(self, model, algo_config, dataloader):
            pass

        def apply(self):
            pass

    monkeypatch.setattr(algo_api, "get_device_map", lambda model, is_accelerate: {})
    monkeypatch.setattr(algo_api, "set_device_map", lambda model, device_map: model)
    monkeypatch.setitem(algo_api.PROCESSOR_MAP, "checked", CheckedProcessor)
    checked = BaseAlgoConfig()
    checked.name = "checked"
    config = SimpleNamespace(algo_config=[checked])

    with captured_logs(algo_api.logger) as logs:
        algo_api.apply_advanced_quant_algo(nn.Linear(2, 2), config, is_accelerate=False)

    assert not any("no check is done" in message for message in logs)
