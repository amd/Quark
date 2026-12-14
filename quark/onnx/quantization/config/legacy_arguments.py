#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The legacy arguments of the built-in ONNX algorithms, and their conversion to algorithm configs.

A built-in algorithm used to be requested with an ``include_*`` argument or an ``extra_options``
flag, and configured with ``extra_options`` keys. Both still work, but no algorithm reads them:
:py:func:`convert_legacy_arguments` turns them into the algorithm's config before any algorithm
runs, and the config is all the algorithm is handed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields
from typing import Any

from quark.common.config import BaseAlgoConfig
from quark.common.utils.log import ScreenLogger

from .algorithm import (
    AdaQuantConfig,
    AdaRoundConfig,
    AutoMixprecisionConfig,
    BiasCorrectionConfig,
    BuiltinAlgoConfig,
    CLEConfig,
    FastFinetuneConfig,
    GPTQConfig,
    QuarotConfig,
    SmoothQuantConfig,
    _resolove_algo_conflict,
)

__all__ = ["LEGACY_ARGUMENTS", "LegacyArguments", "config_from_legacy_options", "convert_legacy_arguments"]

logger = ScreenLogger(__name__)

#: Where the configs that replace the legacy arguments are documented.
API_REFERENCE = "https://quark.docs.amd.com/latest/autoapi/quark/onnx/quantization/config/algorithm/index.html"


@dataclass(frozen=True)
class LegacyArguments:
    """How one built-in algorithm used to be requested and configured.

    :param str flag: The ``include_*`` argument, or the ``extra_options`` key, that requested it.
    :param tuple config_classes: The config the request converts to. Where there are several,
        ``selector`` picks one and the first is the default.
    :param str | None section: The ``extra_options`` sub-dict that held the algorithm's keys;
        ``None`` if they sat at the top level.
    :param dict[str, str] keys: Each config field and the legacy key that set it.
    :param dict[str, Any] flag_defaults: The fields whose default was different when the algorithm
        was requested with ``flag``. A config has to keep its own documented defaults, so the
        conversion sets these explicitly.
    :param dict converters: The fields whose legacy value is not what the config holds, and how to
        turn one into the other.
    :param str | None selector: The legacy key, inside ``section``, that names which of
        ``config_classes`` is meant.
    """

    flag: str
    config_classes: tuple[type[BuiltinAlgoConfig], ...]
    section: str | None = None
    keys: dict[str, str] = field(default_factory=dict)
    flag_defaults: dict[str, Any] = field(default_factory=dict)
    converters: dict[str, Callable[[Any], Any]] = field(default_factory=dict)
    selector: str | None = None

    @property
    def names(self) -> set[str]:
        """The registered names of the algorithms the request can turn into."""
        return {config_class.name for config_class in self.config_classes}

    def options(self, extra_options: dict[str, Any]) -> dict[str, Any]:
        """The dict the algorithm's legacy keys are looked up in."""
        if self.section is None:
            return extra_options
        options = extra_options.get(self.section, {})
        if not isinstance(options, dict):
            raise ValueError(f"The extra option {self.section!r} must be a dict, got {options!r}.")
        return options

    def given(self, extra_options: dict[str, Any]) -> dict[str, Any]:
        """The config fields ``extra_options`` sets through a legacy key, converted to what the config holds."""
        options = self.options(extra_options)
        return {
            name: self.converters[name](options[key]) if name in self.converters else options[key]
            for name, key in self.keys.items()
            if key in options
        }

    def qualified(self, key: str) -> str:
        """A legacy key as a message should name it, e.g. ``'FastFinetune.NumIterations'``."""
        return key if self.section is None else f"{self.section}.{key}"


_FAST_FINETUNE_KEYS = {
    "optim_device": "OptimDevice",
    "infer_device": "InferDevice",
    "fixed_seed": "FixedSeed",
    "data_size": "DataSize",
    "batch_size": "BatchSize",
    "num_batches": "NumBatches",
    "num_iterations": "NumIterations",
    "learning_rate": "LearningRate",
    "early_stop": "EarlyStop",
    "output_index": "OutputIndex",
    "lr_adjust": "LRAdjust",
    "target_op_type": "TargetOpType",
    "selective_update": "SelectiveUpdate",
    "update_bias": "UpdateBias",
    "output_qdq": "OutputQDQ",
    "drop_ratio": "DropRatio",
    "mem_opt_level": "MemOptLevel",
    "cache_dir": "CacheDir",
    "log_period": "LogPeriod",
    "ref_model_path": "RefModelPath",
    "dynamic_batch": "DynamicBatch",
    "parallel": "Parallel",
    "reg_param": "RegParam",
    "beta_range": "BetaRange",
    "warm_start": "WarmStart",
    "select_max_mem_layer": "SelectMaxMemLayer",
    "num_workers": "NumWorkers",
    "pin_memory": "PinMemory",
    "use_gds": "UseGDS",
}

#: The built-ins, in the order their legacy flags are converted in, which is the order they used to run in.
LEGACY_ARGUMENTS: tuple[LegacyArguments, ...] = (
    LegacyArguments(
        flag="include_cle",
        config_classes=(CLEConfig,),
        keys={
            "cle_balance_method": "CLEBalanceMethod",
            "cle_steps": "CLESteps",
            "cle_weight_threshold": "CLEWeightThreshold",
            "cle_scale_append_bias": "CLEScaleAppendBias",
            "cle_scale_use_threshold": "CLEScaleUseThreshold",
            "cle_total_layer_diff_threshold": "CLETotalLayerDiffThreshold",
            "replace_clip6_relu": "ReplaceClip6Relu",
        },
        flag_defaults={"cle_total_layer_diff_threshold": 2e-7},
    ),
    LegacyArguments(flag="include_sq", config_classes=(SmoothQuantConfig,), keys={"alpha": "SmoothAlpha"}),
    LegacyArguments(
        flag="include_rotation",
        config_classes=(QuarotConfig,),
        keys={"r_matrix_dim": "RMatrixDim", "use_random_had": "UseRandomHad", "r_config_path": "RConfigPath"},
    ),
    LegacyArguments(
        flag="UseGPTQ",
        config_classes=(GPTQConfig,),
        section="GPTQParams",
        keys={
            "bits": "Bits",
            "block_size": "BlockSize",
            "group_size": "GroupSize",
            "perc_damp": "PercDamp",
            "act_order": "ActOrder",
            "per_channel": "PerChannel",
            "mse": "MSE",
            "weight_symmetric": "WeightSymmetric",
        },
    ),
    LegacyArguments(flag="BiasCorrection", config_classes=(BiasCorrectionConfig,)),
    LegacyArguments(
        flag="include_auto_mp",
        config_classes=(AutoMixprecisionConfig,),
        section="AutoMixprecision",
        keys={
            "target_layer_config": "TargetLayerConfig",
            "target_op_type": "TargetOpType",
            "subgraph_json": "SubgraphJson",
            "include_layers": "IncludeLayers",
            "exclude_layers": "ExcludeLayers",
            "data_size": "DataSize",
            "metric_output_index": "MetricOutputIndex",
            "metric_distance_fn": "MetricDistanceFn",
            "metric_evaluate_fn": "MetricEvaluateFn",
            "metric_default": "MetricDefault",
            "metric_threshold": "MetricThreshold",
            "metric_optimize_object": "MetricOptimizeObject",
            "sensitivity_cache_file": "SensitivityCacheFile",
            "worker_num": "WorkerNum",
            "dual_quant_nodes": "DualQuantNodes",
            "no_input_qdq_shared": "NoInputQDQShared",
            "shared_param_mode": "SharedParamMode",
        },
        # Without a TargetLayerConfig the algorithm has nothing to mix in, and says so when it runs.
        flag_defaults={"target_layer_config": None, "data_size": 1000},
        converters={"metric_threshold": lambda value: None if value is None else float(value)},
    ),
    LegacyArguments(
        flag="include_fast_ft",
        config_classes=(AdaRoundConfig, AdaQuantConfig),
        section="FastFinetune",
        keys=_FAST_FINETUNE_KEYS,
        flag_defaults={"num_iterations": 1000, "update_bias": True},
        selector="OptimAlgorithm",
    ),
)


def _legacy_arguments(config_class: type[BaseAlgoConfig]) -> LegacyArguments | None:
    """The legacy arguments of a built-in's config class, or ``None`` for any other algorithm's."""
    for arguments in LEGACY_ARGUMENTS:
        if issubclass(config_class, arguments.config_classes):
            return arguments
    return None


def _init_values(config: BaseAlgoConfig) -> dict[str, Any]:
    return {f.name: getattr(config, f.name) for f in fields(config) if f.init}


def _describe(config: BuiltinAlgoConfig) -> str:
    """The constructor call that builds ``config``, with only the arguments that differ from their defaults."""
    arguments = ", ".join(f"{name}={value!r}" for name, value in config.to_dict().items() if name != "name")
    return f"{type(config).__name__}({arguments})"


def _selected_class(
    arguments: LegacyArguments, extra_options: dict[str, Any], base: BuiltinAlgoConfig | None
) -> type[BuiltinAlgoConfig]:
    """Which of ``arguments.config_classes`` the legacy options ask for."""
    default = arguments.config_classes[0] if base is None else type(base)
    if arguments.selector is None or arguments.selector not in arguments.options(extra_options):
        return default
    name = str(arguments.options(extra_options)[arguments.selector]).strip().lower()
    if name == default.name:
        return default
    for config_class in arguments.config_classes:
        if name == config_class.name:
            return config_class
    raise ValueError(
        f"The extra option {arguments.qualified(arguments.selector)!r} must be one of "
        f"{sorted(arguments.names)}, got {name!r}."
    )


def config_from_legacy_options(
    arguments: LegacyArguments | type[BuiltinAlgoConfig],
    extra_options: dict[str, Any],
    base: BuiltinAlgoConfig | None = None,
) -> BuiltinAlgoConfig:
    """Build one built-in's config from its legacy ``extra_options`` keys.

    :param arguments: The algorithm's legacy arguments, or its config class.
    :param dict extra_options: The legacy options. Only the algorithm's own keys are read.
    :param base: The config the algorithm was requested with, if it was requested with one. The
        result is a copy of it with every field a legacy key sets overridden. Without it, the
        result is what the algorithm's legacy flag used to run with.
    :return: A new config; neither ``base`` nor ``extra_options`` is modified.
    """
    if not isinstance(arguments, LegacyArguments):
        found = _legacy_arguments(arguments)
        assert found is not None, f"{arguments.__name__} is not the config of a built-in algorithm."
        arguments = found

    given = arguments.given(extra_options)
    config_class = _selected_class(arguments, extra_options, base)
    if base is not None:
        return config_class(**{**_init_values(base), **given})

    values = {**arguments.flag_defaults, **given}
    if issubclass(config_class, FastFinetuneConfig) and "log_period" not in given:
        # Requested with the flag, fast finetuning logged ten times over the run, however long it was.
        values["log_period"] = values["num_iterations"] / 10
    return config_class(**values)


def legacy_options(config: BuiltinAlgoConfig) -> dict[str, Any]:
    """The ``extra_options`` that used to request and configure the algorithm ``config`` does.

    The inverse of :py:func:`config_from_legacy_options`, for ``config.get_options()``.
    """
    arguments = _legacy_arguments(type(config))
    assert arguments is not None, f"{type(config).__name__} is not the config of a built-in algorithm."

    options = {key: getattr(config, name) for name, key in arguments.keys.items()}
    if arguments.selector is not None:
        options = {arguments.selector: config.name, **options}
    if arguments.section is not None:
        options = {arguments.section: options}
    if not arguments.flag.startswith("include_"):
        # The flag is itself an extra option.
        options = {arguments.flag: True, **options}
    return options


def _given_keys(arguments: LegacyArguments, extra_options: dict[str, Any]) -> list[str]:
    """The legacy keys of ``arguments`` that ``extra_options`` sets, as a message names them."""
    options = arguments.options(extra_options)
    keys = [*([arguments.selector] if arguments.selector else []), *arguments.keys.values()]
    return [arguments.qualified(key) for key in keys if key in options]


def _deprecation(legacy: list[str], config: BuiltinAlgoConfig, overrode: BuiltinAlgoConfig | None = None) -> str:
    """The warning for a run that used the ``legacy`` extra_options keys: what they did, and what to write instead."""
    keys = ", ".join(repr(key) for key in legacy)
    if overrode is None:
        happened = f"{keys} in extra_options {'was' if len(legacy) == 1 else 'were'} converted to {_describe(config)}"
    else:
        happened = f"{keys} in extra_options overrode {_describe(overrode)}, so the run used {_describe(config)}"
    return (
        f"Configuring a built-in algorithm with extra_options is deprecated and will be removed in AMD Quark "
        f"0.15: {happened}. Pass the config instead, for example QConfig(..., algo_config=[{_describe(config)}]) "
        f"or quantize_static(..., algo_config=[{_describe(config)}]). See {API_REFERENCE}"
    )


def _first_of_each_built_in(algo_config: list[BaseAlgoConfig]) -> list[BaseAlgoConfig]:
    """Drop every config of a built-in after its first: a built-in runs once, as it did when it was a flag."""
    kept: list[BaseAlgoConfig] = []
    seen: set[str] = set()
    for config in algo_config:
        if isinstance(config, BuiltinAlgoConfig):
            # Key on the registered name, not the type: a subclass of a built-in config runs that built-in too.
            name = config.name.strip().lower()
            if name in seen:
                logger.warning(f"More than one {type(config).__name__} was given. Only the first is used.")
                continue
            seen.add(name)
        kept.append(config)
    return kept


def convert_legacy_arguments(
    flags: dict[str, bool],
    extra_options: dict[str, Any],
    algo_config: Sequence[BaseAlgoConfig],
) -> list[BaseAlgoConfig]:
    """Turn every legacy request and legacy option of a built-in algorithm into that algorithm's config.

    Runs once, before any algorithm does. From here on an algorithm is configured by its config and
    by nothing else.

    :param dict[str, bool] flags: The ``include_*`` arguments, keyed by name.
    :param dict extra_options: The user's ``extra_options``, for the ``UseGPTQ`` and
        ``BiasCorrection`` flags and for the keys that used to configure the built-ins. Not modified.
    :param algo_config: The algorithm configs already requested. An algorithm already among them is
        not added twice.
    :return: One config per newly converted flag, then ``algo_config``: where the dependencies
        leave the order open, the flags run first, as they did before. Every built-in's config in
        the result is a copy, so the pipeline can adjust it without touching the caller's; a legacy
        key overrides the field it used to set, as it always did. The config of any other
        algorithm is passed through as it is.
    """
    algo_config = _first_of_each_built_in(_resolove_algo_conflict(list(algo_config)))
    requested = {**flags, "UseGPTQ": extra_options.get("UseGPTQ", False)}
    requested["BiasCorrection"] = extra_options.get("BiasCorrection", False)

    # Names as the registry looks them up, so ' CLE ' counts as the algorithm it will run as.
    present = {config.name.strip().lower() for config in algo_config}

    converted: list[BaseAlgoConfig] = []
    for arguments in LEGACY_ARGUMENTS:
        if not requested.get(arguments.flag) or present & arguments.names:
            continue
        config = config_from_legacy_options(arguments, extra_options)
        # An include_* flag alone is not warned about: include_cle defaults to on, so the warning
        # would greet every default run. A flag or key that lives in extra_options is.
        legacy = [] if arguments.flag.startswith("include_") else [arguments.flag]
        legacy += _given_keys(arguments, extra_options)
        if legacy:
            logger.warning(_deprecation(legacy, config))
        converted.append(config)

    configs: list[BaseAlgoConfig] = []
    for given in algo_config:
        own = _legacy_arguments(type(given)) if isinstance(given, BuiltinAlgoConfig) else None
        if own is None or not isinstance(given, BuiltinAlgoConfig):
            configs.append(given)
            continue

        copy = config_from_legacy_options(own, extra_options, base=given)
        if copy != given:
            logger.warning(_deprecation(_given_keys(own, extra_options), copy, overrode=given))
        configs.append(copy)

    return [*converted, *configs]
