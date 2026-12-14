#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Render the fully explicit TorchSpec training YAML of one lineage stage (DSpark or DFlash2).
:func:`render` fills the template's ``"<<qsd:NAME>>"`` placeholders and refuses configs that break the plan invariants.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import yaml

from quark.experimental.speculative_decoding.config import (
    DFlash2Settings,
    DFlashTrainingSettings,
    DSparkSettings,
    StageBudget,
)
from quark.experimental.speculative_decoding.dflash_family import find_assets
from quark.experimental.speculative_decoding.dflash_family.geometry import (
    check_draft_config,
    contains_key,
    draft_block_size,
    draft_target_layer_ids,
    weight_key_errors,
)
from quark.experimental.speculative_decoding.dflash_family.settings import ResolvedRun, canonical_json

# vLLM hidden-state extractor arguments every target gets; a target adds its own
# (``TargetSpec.extractor_extra_args``).
EXTRACTOR_EXTRA_ARGS: dict[str, Any] = {"max_num_batched_tokens": 8192}

TEMPLATES: dict[str, Path] = {
    "dspark": Path("dspark") / "qwen3_4b_quick_start" / "configs" / "dspark_qwen3_4b_torchspec.yaml",
    "dflash2": Path("dflash2") / "qwen3_4b_quick_start" / "configs" / "dflash2_qwen3_4b_torchspec.yaml",
}

# TorchSpec 076a738 schema for every section the rendered YAML covers; excludes `decode`
# (only for train_with_decode) and the engine sections vLLM extraction never reads.
TORCHSPEC_SCHEMA: dict[str, frozenset[str]] = {
    "": frozenset(
        {
            "model",
            "dataset",
            "training",
            "inference",
            "mooncake",
            "logging",
            "debug",
            "output_dir",
            "cache_dir",
            "cache_key",
            "model_download_dir",
        }
    ),
    "model": frozenset(
        {
            "draft_model_config",
            "initial_draft_model_path",
            "keep_initial_vocab_mapping",
            "embedding_key",
            "freeze_lm_head",
            "lm_head_key",
            "norm_key",
            "target_model_backend",
            "target_model_path",
            "trust_remote_code",
        }
    ),
    "dataset": frozenset(
        {
            "chat_template",
            "defer_tokenization",
            "eval_data_path",
            "eval_interval",
            "eval_micro_batch_size",
            "eval_prompt_key",
            "last_turn_loss_only",
            "length_group_size",
            "min_loss_tokens",
            "prompt_key",
            "renderer",
            "shuffle_dataset",
            "train_data_path",
        }
    ),
    "training": frozenset(
        {
            "attention_backend",
            "colocate",
            "continual_training",
            "distributed_backend",
            "distributed_timeout_minutes",
            "draft_accumulation_steps",
            "eagle3_num_anchors",
            "eagle3_anchor_max_gap",
            "fsdp_reduce_dtype",
            "fsdp_strategy",
            "placement_strategy",
            "training_node_ips",
            "training_node_selectors",
            "compile_model",
            "sp_ring_size",
            "sp_ulysses_size",
            "gradient_checkpointing",
            "learning_rate",
            "lk_eta",
            "load_path",
            "loss_type",
            "lr_decay_style",
            "lr_wsd_decay_ratio",
            "lr_wsd_decay_style",
            "lr_total_steps",
            "max_concurrent_batches",
            "max_grad_norm",
            "max_seq_length",
            "min_lr",
            "weight_decay",
            "num_epochs",
            "num_train_steps",
            "micro_batch_size",
            "prefetch_depth",
            "save_interval",
            "save_per_epoch",
            "max_checkpoints",
            "seed",
            "train_backend",
            "train_env_vars",
            "train_with_decode",
            "training_num_gpus_per_node",
            "training_num_nodes",
            "ttt_length",
            "ploss_weights",
            "warmup_ratio",
            "wsd_decay_ratio",
            "wsd_decay_style",
            "dflash_block_size",
            "dflash_dpace_alpha",
            "dflash_loss_decay_gamma",
            "dflash_loss_objective",
            "dflash_ce_loss_alpha",
            "dflash_l1_loss_alpha",
            "dflash_num_anchors",
            "dflash_num_target_layers",
            # TorchSpec defines these keys for every method; the DFlash2 template sets them unused.
            "dflash2_selector_loss_alpha",
            "dspark_num_anchors",
            "dspark_num_target_layers",
            "dspark_loss_decay_gamma",
            "dspark_ce_loss_alpha",
            "dspark_l1_loss_alpha",
            "dspark_confidence_head_alpha",
        }
    ),
    "inference": frozenset(
        {
            "aux_hidden_states_layers",
            "inference_batch_size",
            "inference_buffer_threshold",
            "inference_engine_type",
            "inference_fetch_batch",
            "inference_num_gpus",
            "inference_num_gpus_per_engine",
            "inference_num_gpus_per_node",
            "inference_node_ips",
            "inference_node_selectors",
            "last_hidden_states_prenorm",
            "max_sample_pool_size",
            "store_last_hidden_states",
            "vllm",
        }
    ),
    "inference.vllm": frozenset(
        {
            "tp_size",
            "pp_size",
            "nnodes",
            "mem_fraction_static",
            "enable_metrics",
            "enable_multimodal",
            "dist_init_addr",
            "dist_timeout",
            "init_timeout",
            "extra_args",
        }
    ),
    "logging": frozenset(
        {
            "report_to",
            "use_tensorboard",
            "use_wandb",
            "wandb_dir",
            "wandb_group",
            "wandb_host",
            "wandb_key",
            "wandb_mode",
            "wandb_project",
            "wandb_random_suffix",
            "wandb_run_id",
            "wandb_team",
        }
    ),
    "debug": frozenset(
        {
            "enable_perf_metrics",
            "max_dump_steps",
            "memory_recorder",
            "memory_snapshot_dir",
            "memory_snapshot_num_steps",
            "memory_snapshot_path",
            "profile_dir_name",
            "profile_step_end",
            "profile_step_start",
            "profile_target",
            "record_memory_history",
            "save_debug_train_data",
            "use_pytorch_profiler",
        }
    ),
    # A free-form dict in TorchSpec's schema: these are the keys its Mooncake
    # setup reads (MooncakeConfig.from_flat_args, launch_mooncake_master).
    "mooncake": frozenset(
        {
            "protocol",
            "master_server_address",
            "metadata_server",
            "metadata_port",
            "http_host",
            "local_hostname",
            "device_name",
            "global_segment_size",
            "local_buffer_size",
            "host_buffer_size",
            "gpu_buffer_size",
            "enable_gpu_direct",
            "enable_hard_pin",
            "async_put_pool_size",
            "get_batch_size",
            "kv_lease_ttl_s",
            "max_seq_len",
            "hidden_dim",
        }
    ),
}
TORCHSPEC_UNCOVERED: dict[str, frozenset[str]] = {
    "": frozenset({"decode"}),
    "inference": frozenset({"offline", "sglang", "trtllm", "tokenspeed"}),
}

# Keys that legitimately differ between the first launch of a stage and its
# crash resumes; every other byte of the config must stay identical.
LAUNCH_MODE_KEYS: tuple[tuple[str, str], ...] = (("training", "load_path"),)

_PLACEHOLDER = re.compile(r"^<<qsd:([a-z0-9_]+)>>$")
_PLACEHOLDER_ANYWHERE = re.compile(r"<<qsd:")


@dataclasses.dataclass(frozen=True)
class LaunchPaths:
    """Paths written into the TorchSpec YAML, as the training container sees them.
    The run root is mounted at its host path; only the target model differs (:meth:`same_as_host`).
    """

    target_model_path: str
    draft_model_config: str
    train_data_path: str
    eval_data_path: str
    output_dir: str
    wandb_dir: str
    cache_dir: str
    # None for a fresh start; the stage's own checkpoints root when resuming.
    load_path: str | None

    @classmethod
    def same_as_host(
        cls,
        resolved: ResolvedRun,
        *,
        stage_dir: Path,
        train_data_path: Path,
        eval_data_path: Path,
        load_path: Path | None,
    ) -> LaunchPaths:
        return cls(
            target_model_path=target_model_mount(resolved),
            draft_model_config=str(stage_dir / "draft_config.json"),
            train_data_path=str(train_data_path),
            eval_data_path=str(eval_data_path),
            output_dir=str(stage_dir / "train"),
            wandb_dir=str(stage_dir / "wandb"),
            cache_dir=str(torchspec_cache_dir(resolved)),
            load_path=None if load_path is None else str(load_path),
        )


def target_model_mount(resolved: ResolvedRun) -> str:
    """Container path of the target snapshot: it is mounted at its own (resolved) host path."""
    return str(resolved.paths.base_model_dir.resolve())


def torchspec_cache_dir(resolved: ResolvedRun) -> Path:
    """TorchSpec ``cache_dir`` per trainer count (eval-cache shards are keyed without the rank count).
    Sharing one across counts would duplicate or drop dev rows and mismatch collectives.
    """
    return resolved.paths.method_root / "torchspec_cache" / f"trainers{resolved.topology.trainers}"


def eval_cache_key(eval_data_path: str, target_model_path: str, max_seq_length: int, aux_layers: Any) -> str:
    """TorchSpec 076a738's eval-cache key (``controller/eval.py``), reproduced exactly."""
    layers = json.dumps([int(layer) for layer in aux_layers] if aux_layers is not None else None, separators=(",", ":"))
    text = f"{eval_data_path}|{target_model_path}|{max_seq_length}|{layers}"
    return hashlib.md5(text.encode(), usedforsecurity=False).hexdigest()[:12]


def eval_cache_dir(resolved: ResolvedRun, eval_data_path: Path) -> Path:
    """``<cache_dir>/eval_cache/<key>`` a stage of ``resolved`` reads and writes (host path)."""
    key = eval_cache_key(
        str(eval_data_path),
        target_model_mount(resolved),
        resolved.data.max_seq_length,
        resolved.algorithm.target_layer_ids,
    )
    return torchspec_cache_dir(resolved) / "eval_cache" / key


def rendered_eval_cache_dir(rendered: Mapping[str, Any]) -> Path:
    key = eval_cache_key(
        str(rendered["dataset"]["eval_data_path"]),
        str(rendered["model"]["target_model_path"]),
        int(rendered["training"]["max_seq_length"]),
        rendered["inference"]["aux_hidden_states_layers"],
    )
    return Path(str(rendered["cache_dir"])) / "eval_cache" / key


def eval_cache_ranks(path: Path) -> set[int]:
    ranks: set[int] = set()
    if not Path(path).is_dir():
        return ranks
    for item in Path(path).glob("eval_rank_*.pt"):
        suffix = item.name[len("eval_rank_") : -len(".pt")]
        if suffix.isdigit():
            ranks.add(int(suffix))
    return ranks


def eval_cache_complete(path: Path, trainers: int) -> bool:
    return eval_cache_ranks(path) == set(range(trainers))


def eval_cache_partial(path: Path, trainers: int) -> bool:
    """Shards but not exactly one per rank: TorchSpec would mix them with a regeneration."""
    ranks = eval_cache_ranks(path)
    return bool(ranks) and ranks != set(range(trainers))


def template_path(method: str, asset_root: Path | None = None) -> Path:
    try:
        relative = TEMPLATES[method]
    except KeyError as error:
        raise ValueError(f"no TorchSpec template for method {method!r}; expected one of {sorted(TEMPLATES)}") from error
    return (asset_root or find_assets()) / relative


def compute_save_interval(
    stage: StageBudget, training: DFlashTrainingSettings, samples_per_second: float | None = None
) -> int:
    """Optimizer steps between checkpoints: at least ``min_saves_per_stage`` saves,
    and with a measured rate at most ``save_interval_minutes`` apart.
    """
    interval = max(1, stage.num_train_steps // training.min_saves_per_stage)
    if samples_per_second is not None:
        if not math.isfinite(samples_per_second) or samples_per_second <= 0:
            raise ValueError(f"samples_per_second must be a positive number, got {samples_per_second!r}")
        window = training.save_interval_minutes * 60.0 * samples_per_second / stage.global_batch_size
        interval = min(interval, max(1, int(window)))
    return interval


def render(
    resolved: ResolvedRun,
    *,
    paths: LaunchPaths,
    seed: int,
    draft_config: Mapping[str, Any],
    weight_map: Collection[str],
    save_interval: int | None = None,
    samples_per_second: float | None = None,
    train_env_vars: Mapping[str, str] | None = None,
    wandb_group: str | None = None,
    template: Path | None = None,
) -> dict[str, Any]:
    """Render and check the TorchSpec config of one stage launch.

    :param resolved: The resolved recipe (its ``training.n_epoch`` and pinned rows set the stage budget).
    :param paths: Container-side paths (see :class:`LaunchPaths`).
    :param seed: The stage seed recorded in ``stage.json``.
    :param draft_config: The draft JSON written to ``paths.draft_model_config``.
    :param weight_map: Tensor names of the target's safetensors index.
    :param save_interval: Steps between checkpoints (default: :func:`compute_save_interval`).
    :param samples_per_second: Measured rate used by the default save interval.
    :param train_env_vars: Extra environment for TorchSpec's training actors.
    :param wandb_group: W&B group name (default ``qsd-<method>``).
    :param template: Override the packaged template (tests).
    :return: The config as a plain dict, ready for :func:`write_yaml`.
    :raises ValueError: If the template and values disagree or a pre-launch assertion fails.
    """
    stage = resolved.stage
    if save_interval is None:
        save_interval = compute_save_interval(stage, resolved.training, samples_per_second)
    values = stage_values(
        resolved,
        paths=paths,
        seed=seed,
        save_interval=save_interval,
        hidden_dim=int(draft_config.get("target_hidden_size", 0)),
        train_env_vars=train_env_vars or {},
        wandb_group=wandb_group or f"qsd-{resolved.method}",
    )
    source = template or template_path(resolved.method)
    raw = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"TorchSpec template {source} must hold a YAML mapping")
    used: set[str] = set()
    rendered = _fill(raw, values, used, "")
    unused = sorted(set(values) - used)
    if unused:
        raise ValueError(f"template {source} has no placeholder for stage values: {', '.join(unused)}")
    prelaunch_checks(rendered, resolved, draft_config=draft_config, weight_map=weight_map)
    return rendered


def stage_values(
    resolved: ResolvedRun,
    *,
    paths: LaunchPaths,
    seed: int,
    save_interval: int,
    hidden_dim: int,
    train_env_vars: Mapping[str, str],
    wandb_group: str,
) -> dict[str, Any]:
    algorithm = resolved.algorithm
    training = resolved.training
    stage = resolved.stage
    per_step = training.micro_batch_size * resolved.topology.trainers
    if stage.global_batch_size % per_step:
        raise ValueError(f"global batch {stage.global_batch_size} is not divisible by micro x trainers = {per_step}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be an integer >= 0, got {seed!r}")
    if isinstance(save_interval, bool) or not isinstance(save_interval, int) or save_interval < 1:
        raise ValueError(f"save_interval must be an integer >= 1, got {save_interval!r}")
    values: dict[str, Any] = {
        "target_model_path": paths.target_model_path,
        "trust_remote_code": resolved.model.trust_remote_code,
        "draft_model_config": paths.draft_model_config,
        "embedding_key": resolved.model.embedding_key,
        "lm_head_key": resolved.model.lm_head_key,
        "norm_key": resolved.model.norm_key,
        "train_data_path": paths.train_data_path,
        "eval_data_path": paths.eval_data_path,
        "min_loss_tokens": resolved.data.min_loss_tokens,
        "eval_interval": save_interval,
        "block_size": algorithm.block_size,
        "num_anchors": algorithm.num_anchors,
        "num_target_layers": len(algorithm.target_layer_ids),
        "loss_decay_gamma": algorithm.loss_decay_gamma,
        "ce_loss_alpha": algorithm.ce_loss_alpha,
        "l1_loss_alpha": algorithm.l1_loss_alpha,
        "learning_rate": training.learning_rate,
        "min_lr": training.min_lr,
        "weight_decay": training.weight_decay,
        "lr_decay_style": training.lr_decay_style,
        "warmup_ratio": stage.warmup_ratio,
        "max_grad_norm": training.max_grad_norm,
        "num_train_steps": stage.num_train_steps,
        "lr_total_steps": stage.num_train_steps,
        "num_epochs": stage.n_epoch,
        "micro_batch_size": training.micro_batch_size,
        "draft_accumulation_steps": stage.global_batch_size // per_step,
        "max_seq_length": resolved.data.max_seq_length,
        "seed": seed,
        "save_interval": save_interval,
        "load_path": paths.load_path,
        "trainers": resolved.topology.trainers,
        "extractors": resolved.topology.extractors,
        "train_env_vars": json.dumps(dict(train_env_vars), sort_keys=True),
        "attention_backend": training.attention_backend,
        "aux_hidden_states_layers": list(algorithm.target_layer_ids),
        "vllm_extra_args": {**EXTRACTOR_EXTRA_ARGS, **resolved.target.extractor_extra_args},
        "shuffle_dataset": training.shuffle_dataset,
        "hidden_dim": hidden_dim,
        "wandb_dir": paths.wandb_dir,
        "wandb_group": wandb_group,
        "output_dir": paths.output_dir,
        "cache_dir": paths.cache_dir,
    }
    if isinstance(algorithm, DSparkSettings):
        values["confidence_head_alpha"] = algorithm.confidence_head_alpha
    elif isinstance(algorithm, DFlash2Settings):
        values["loss_objective"] = algorithm.loss_objective
        values["selector_loss_alpha"] = algorithm.selector_loss_alpha
        values["store_last_hidden_states"] = algorithm.store_last_hidden_states
    return values


def prelaunch_checks(
    rendered: Mapping[str, Any],
    resolved: ResolvedRun,
    *,
    draft_config: Mapping[str, Any],
    weight_map: Collection[str],
) -> None:
    """Raise listing every violated launch invariant."""
    errors: list[str] = []
    errors += coverage_errors(rendered)
    if errors:
        raise ValueError("rendered TorchSpec config is incomplete: " + "; ".join(errors))
    model, dataset, training = rendered["model"], rendered["dataset"], rendered["training"]
    inference, mooncake, logging = rendered["inference"], rendered["mooncake"], rendered["logging"]
    algorithm = resolved.algorithm
    stage = resolved.stage
    prefix = "dspark" if isinstance(algorithm, DSparkSettings) else "dflash"

    if _PLACEHOLDER_ANYWHERE.search(canonical_json(rendered)):
        errors.append("unfilled <<qsd:...>> placeholder left in the config")
    if contains_key(rendered, "sample_from_anchor"):
        errors.append("sample_from_anchor must never appear in the TorchSpec config (serving-only field)")
    if model["initial_draft_model_path"] is not None:
        errors.append("model.initial_draft_model_path must be null: DSpark and DFlash2 are cold start only")
    if model["target_model_backend"] != "vllm" or inference["inference_engine_type"] != "vllm":
        errors.append("extraction must use the vLLM engine (model.target_model_backend / inference_engine_type)")

    # Block semantics: training block == draft JSON block == what serving K implies.
    json_block = draft_block_size(draft_config)
    if not training["dflash_block_size"] == algorithm.block_size == json_block:
        errors.append(
            f"block size mismatch: training {training['dflash_block_size']}, draft JSON {json_block}, "
            f"recipe {algorithm.block_size}"
        )
    if not algorithm.proposals_per_block == algorithm.num_speculative_tokens == resolved.num_speculative_tokens:
        errors.append(
            f"serving K={resolved.num_speculative_tokens} does not match the {algorithm.proposals_per_block} "
            f"proposals of a {algorithm.method} block of {algorithm.block_size}"
        )
    if dataset["min_loss_tokens"] < 2 * algorithm.block_size:
        errors.append(f"dataset.min_loss_tokens must be >= 2 x block_size = {2 * algorithm.block_size}")

    # Taps: the extractor captures exactly the layers the draft consumes.
    taps = list(algorithm.target_layer_ids)
    if inference["aux_hidden_states_layers"] != taps or draft_target_layer_ids(draft_config) != taps:
        errors.append(
            f"aux_hidden_states_layers {inference['aux_hidden_states_layers']} must equal the draft's "
            f"target_layer_ids {draft_target_layer_ids(draft_config)} and the recipe taps {taps}"
        )
    if not training[f"{prefix}_num_target_layers"] == len(taps) == draft_config.get("num_target_layers"):
        errors.append(f"training.{prefix}_num_target_layers must equal the {len(taps)} taps of the draft JSON")
    if not inference["store_last_hidden_states"] or inference["last_hidden_states_prenorm"] is not True:
        errors.append("the vLLM extractor must ship the pre-norm last hidden state (L1/confidence targets)")

    errors += weight_key_errors(
        weight_map,
        embedding_key=model["embedding_key"],
        lm_head_key=model["lm_head_key"],
        norm_key=model["norm_key"],
        tie_word_embeddings=resolved.target.geometry.tie_word_embeddings,
    )
    try:
        check_draft_config(
            draft_config, algorithm, resolved.target.geometry, resolved.target.draft_shapes.get(resolved.method)
        )
    except ValueError as error:
        errors.append(str(error))
    if int(draft_config.get("max_position_embeddings", 0)) < resolved.serving.max_model_len:
        errors.append("draft max_position_embeddings must be >= the serving max_model_len")

    gbs = training["micro_batch_size"] * training["draft_accumulation_steps"] * training["training_num_gpus_per_node"]
    if gbs != stage.global_batch_size:
        errors.append(
            f"micro x accumulation x trainers = {gbs}, but the stage global batch is {stage.global_batch_size}"
        )
    if training["num_train_steps"] * stage.global_batch_size < stage.cumulative_sample_passes:
        errors.append("num_train_steps x global batch does not cover the stage's sample-passes")
    if training["lr_total_steps"] != training["num_train_steps"] or training["warmup_ratio"] != stage.warmup_ratio:
        errors.append("lr_total_steps/warmup_ratio must follow the stage budget")
    if (
        training["max_seq_length"] != resolved.data.max_seq_length
        or mooncake["max_seq_len"] < training["max_seq_length"]
    ):
        errors.append("max_seq_length must be the recipe's and mooncake.max_seq_len must be at least that")
    if "max_model_len" in (inference["vllm"]["extra_args"] or {}):
        errors.append("inference.vllm.extra_args must not set max_model_len (TorchSpec forces max_seq_length)")
    if training["training_num_gpus_per_node"] + inference["inference_num_gpus"] != resolved.topology.world_size:
        errors.append("trainers + extractors must use the whole planned node")

    if training["max_checkpoints"] != 0 or training["save_per_epoch"] is not False:
        errors.append("TorchSpec checkpoint rotation must stay off (max_checkpoints 0, save_per_epoch false)")
    if training["continual_training"]:
        errors.append(
            "continual_training must stay off: a run trains from scratch and only resumes its own checkpoints"
        )
    if training["attention_backend"] != "flex_attention":
        errors.append("training.attention_backend must be flex_attention (no SDPA on this path)")

    if logging["report_to"] != "wandb" or logging["wandb_mode"] != "offline" or logging["wandb_key"] is not None:
        errors.append("logging must be offline W&B without credentials")
    if mooncake["protocol"] != "tcp" or mooncake["hidden_dim"] != draft_config.get("target_hidden_size"):
        errors.append("mooncake must use tcp with hidden_dim equal to the target hidden size")
    if mooncake["async_put_pool_size"] != inference["inference_batch_size"]:
        errors.append("mooncake.async_put_pool_size must equal inference.inference_batch_size")
    if errors:
        raise ValueError(f"{resolved.method} pre-launch check failed: " + "; ".join(errors))


def coverage_errors(rendered: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    for section, expected in TORCHSPEC_SCHEMA.items():
        block: Any = rendered
        for part in section.split(".") if section else ():
            block = block.get(part) if isinstance(block, Mapping) else None
        if not isinstance(block, Mapping):
            errors.append(f"section {section or '<top>'} is missing")
            continue
        label = section or "<top>"
        missing = sorted(expected - set(block))
        unknown = sorted(set(block) - expected)
        if missing:
            errors.append(f"{label} leaves {', '.join(missing)} to TorchSpec defaults")
        if unknown:
            errors.append(f"{label} has keys TorchSpec 076a738 does not define: {', '.join(unknown)}")
    return errors


def to_yaml(rendered: Mapping[str, Any]) -> str:
    """Template order kept, deterministic."""
    header = "# Rendered by quark.experimental.speculative_decoding.dflash_family.train_config; do not edit.\n"
    return header + yaml.safe_dump(dict(rendered), sort_keys=False, default_flow_style=False, allow_unicode=True)


def write_yaml(rendered: Mapping[str, Any], path: Path) -> str:
    """Write the config atomically and return the sha256 of the written bytes."""
    data = to_yaml(rendered).encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def identity_sha256(rendered: Mapping[str, Any]) -> str:
    """sha256 of the config without its launch-mode keys (resume identity)."""
    view = json.loads(canonical_json(rendered))
    for section, key in LAUNCH_MODE_KEYS:
        view[section].pop(key, None)
    return hashlib.sha256(canonical_json(view).encode("utf-8")).hexdigest()


def _fill(node: Any, values: Mapping[str, Any], used: set[str], label: str) -> Any:
    if isinstance(node, dict):
        return {key: _fill(item, values, used, f"{label}.{key}" if label else str(key)) for key, item in node.items()}
    if isinstance(node, list):
        return [_fill(item, values, used, f"{label}[{index}]") for index, item in enumerate(node)]
    if isinstance(node, str):
        match = _PLACEHOLDER.match(node)
        if match:
            name = match.group(1)
            if name not in values:
                raise ValueError(f"template placeholder {node} at {label} has no stage value")
            used.add(name)
            return values[name]
        if _PLACEHOLDER_ANYWHERE.search(node):
            raise ValueError(f"malformed placeholder at {label}: {node!r}")
    return node
