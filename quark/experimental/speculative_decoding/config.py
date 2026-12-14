#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Typed configuration objects for the speculative-decoding pipeline.
YAML recipes (``recipes/``) load into these same dataclasses via ``run``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

from quark.experimental.speculative_decoding.dflash_family.pins import (
    QWEN3_4B_HF_ID,
    QWEN3_4B_REVISION,
    QWEN3_8_27B_HF_ID,
    QWEN3_8_27B_REVISION,
)


def _target_rope_theta(target_cfg: Any) -> float:
    """RoPE base of a target config: ``rope_theta`` (transformers < 5) or ``rope_parameters`` (>= 5)."""
    theta = getattr(target_cfg, "rope_theta", None)
    if theta is None:
        params = getattr(target_cfg, "rope_parameters", None) or {}
        theta = params.get("rope_theta")
    return float(theta) if theta is not None else 10000.0


@dataclass
class EagleArchitectureConfig:
    """EAGLE-3 draft head: a small transformer over target hidden states plus token embeddings."""

    num_hidden_layers: int = 1
    hidden_size: int | None = None  # defaults to the target hidden size
    intermediate_size: int | None = None  # defaults to the target intermediate size
    num_attention_heads: int | None = None  # defaults to the target
    num_key_value_heads: int | None = None  # defaults to the target
    # EAGLE-3 concatenates ``len(aux_hidden_layers)`` target hidden states and
    # reduces them with an ``fc`` layer; ``fc_norm``/``norm_output`` add RMSNorms
    # that materially stabilize cold-start training (EAGLE-3.1 behavior).
    fc_norm: bool = True
    norm_output: bool = True
    # Draft vocabulary. When smaller than the target vocab, a ``d2t``/``t2d``
    # mapping (see ``data/vocab.py``) compresses the lm_head for speed.
    draft_vocab_size: int | None = None  # None -> share the full target vocab
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int | None = None
    # Attention geometry. ``None`` inherits the target's value; set them when the draft
    # is shaped differently (e.g. a 128-dim-head draft for a 256-dim-head target).
    head_dim: int | None = None
    rope_theta: float | None = None
    # EAGLE-4 style sliding-window attention: a query sees at most this many keys
    # ending at itself. ``None`` keeps full causal attention.
    sliding_window: int | None = None

    def merged_with_target(self, target_cfg: Any) -> EagleArchitectureConfig:
        """Fill unset fields from the target model's HF config."""
        out = EagleArchitectureConfig(**self.__dict__)
        out.hidden_size = self.hidden_size or getattr(target_cfg, "hidden_size", None)
        out.intermediate_size = self.intermediate_size or getattr(target_cfg, "intermediate_size", None)
        out.num_attention_heads = self.num_attention_heads or getattr(target_cfg, "num_attention_heads", None)
        out.num_key_value_heads = (
            self.num_key_value_heads or getattr(target_cfg, "num_key_value_heads", None) or out.num_attention_heads
        )
        out.max_position_embeddings = self.max_position_embeddings or getattr(
            target_cfg, "max_position_embeddings", 4096
        )
        out.head_dim = self.head_dim or getattr(target_cfg, "head_dim", None)
        if out.head_dim is None and out.hidden_size and out.num_attention_heads:
            out.head_dim = out.hidden_size // out.num_attention_heads
        out.rope_theta = self.rope_theta or _target_rope_theta(target_cfg)
        return out


@dataclass
class SpecConfig:
    """Top-level speculative-decoding recipe passed to :func:`convert`."""

    method: str = "eagle3"
    eagle_architecture_config: dict[str, Any] = field(default_factory=dict)
    # Target layer indices whose hidden states feed the draft. EAGLE-3 typically
    # uses a low/mid/high triple, e.g. [2, mid, last-2].
    aux_hidden_layers: list[int] = field(default_factory=lambda: [2, -3, -1])
    # Test-time-training unroll depth (how many future tokens the draft is
    # trained to roll out autoregressively during training).
    ttt_length: int = 7
    # Official EAGLE-3/4 TTT attention: depth-k queries attend to the step-0 (target
    # feature) keys plus their own earlier-depth keys at the same position. ``False``
    # (the default) keeps an independent causal attention per depth.
    ttt_kv_cache: bool = False
    # Token alignment as in serving and TorchSpec: the draft reads ``x[j+1+k]`` and predicts ``x[j+2+k]`` at
    # depth ``k``, with the loss mask shifted per depth. ``False`` (the default) keeps the original pairing
    # (``x[j+k]`` -> ``x[j+k+1]``). ``loss_type: forward_kl`` needs it.
    ttt_serving_alignment: bool = False

    def eagle_config(self) -> EagleArchitectureConfig:
        return EagleArchitectureConfig(**self.eagle_architecture_config)


@dataclass
class DataConfig:
    """Where the training/eval data live and how sequences are shaped."""

    train: str = ""
    eval: str = ""
    draft_vocab_cache: str | None = None  # path to d2t.pt from calibrate_draft_vocab
    max_seq_length: int = 4096
    chat_template: str | None = None  # MUST equal the serving template
    num_workers: int = 4


@dataclass
class TrainConfig:
    """Cold-start training hyper-parameters and orchestration knobs."""

    # Hidden-state extraction regime: "online" (co-located target), "offline"
    # (dump to disk first) or "streaming" (live vLLM serve). Same training semantics.
    extraction: str = "online"

    cold_start: bool = True  # no warm-start from an existing draft
    learning_rate: float = 1e-4
    lr_schedule: str = "cosine"  # "cosine" | "constant" | "linear"
    warmup_ratio: float = 0.02
    num_epochs: int = 1
    max_steps: int | None = None  # overrides epoch-derived horizon
    micro_batch_size: int = 1
    grad_accum: int = 8
    # Run topology. The bundled trainer is single-GPU and rejects num_gpus > 1;
    # these fields record the reference topology for the TorchSpec trainer.
    num_gpus: int = 1
    backend: str = "fsdp2"  # "fsdp2" | "ddp" | "single"

    output_dir: str = "ckpts/eagle3"
    save_interval: int = 1000
    serve_eval_interval: int = 0  # 0 disables in-loop serve-eval
    select_best_by: str = "serve_al"  # "serve_al" | "eval_loss"
    watchdog: bool = True  # auto-resume on a dead extraction engine

    # Loss shaping
    position_decay: float = 0.9  # per-depth loss weight decay across the TTT unroll (TorchSpec uses 0.8)
    # "cross_entropy": hard labels = the next tokens of the training text.
    # "forward_kl":    EAGLE-4 / TorchSpec objective, scored against the target's full next-token
    #                  distribution (needs ``extraction="online"``: the target's logits).
    loss_type: str = "cross_entropy"
    seed: int = 0
    bf16: bool = True
    log_interval: int = 10

    # Extraction/serving engine settings (used by streaming/offline + serve-eval).
    engine: str = "vllm"
    tp_size: int = 1
    target_endpoint: str | None = None  # for streaming / serve-eval
    served_model_name: str = "target"


def default_cache_dir(family: str) -> str:
    """The per-user cache directory of a runner family (``eagle3`` or ``eagle4``), under the home directory."""
    return str(Path.home() / ".cache" / "amd-quark" / family)


@dataclass
class TorchSpecRunConfig:
    """Orchestration settings for the multi-GPU TorchSpec backend (CLI end-to-end path)."""

    profile: str = "full"
    cache_dir: str = field(default_factory=lambda: default_cache_dir("eagle3"))
    image: str = "quark-specdec-rocm:latest"
    prompt_dataset: str = "allenai/tulu-3-sft-mixture"
    num_prompts: int = 150_000
    eval_size: int = 256
    generation_max_tokens: int = 4096
    benchmark_prompts: int = 40
    benchmark_rounds: int = 3
    min_speedup: float = 1.25
    min_served_al: float = 2.35


@dataclass
class InferenceConfig:
    """ROCm/vLLM serving knobs (deployment + serve-eval)."""

    engine: str = "vllm"
    tp_size: int = 1
    moe_backend: str | None = None  # e.g. "aiter" for MXFP4 MoE
    attention_backend: str | None = None  # e.g. "TRITON_ATTN"
    block_size: int = 16
    gpu_memory_utilization: float = 0.9
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class QuantConfig:
    """Quark quantization hooks for target (verifier) and optional draft quant."""

    target: str | None = None  # e.g. "mxfp4" | "fp8" (already-quantized verifier)
    draft: str | None = None  # None | "fp8" | "mxfp4" (PTQ/QAT via quark.torch)


# DFlash family: DSpark and DFlash2 on the TorchSpec backend (cold-start recipes, BF16 Qwen3-4B and Qwen3.8-27B).
# No field defaults: ``settings.resolve`` fails on any missing key. The ``*_PLAN``
# instances fix plan values; recipes contradicting an invariant are refused.

DFLASH_FAMILY_METHODS: tuple[str, ...] = ("dspark", "dflash2")
# Named, pinned evaluation suites (``gate.suite``); their sources live in dflash_family/common/scripts/gate_suite.py.
# Training data is decontaminated against all of them, so any suite can evaluate any run.
DFLASH_EVAL_SUITES: tuple[str, ...] = ("spec-bench", "deepspec")
DFLASH_DEFAULT_EVAL_SUITE = "spec-bench"
# ``controls`` (public positive controls, untrained-export probes and the runtime
# backend calibration) needs the frozen dev set of ``data`` and must pass before
# the Gate Spec is frozen, so it sits between the two.
DFLASH_FAMILY_PHASES: tuple[str, ...] = ("data", "controls", "gate", "train", "export", "eval", "report")
# A lineage is one training run of ``training.n_epoch`` epochs over the whole data pool; its
# one stage lives in ``lineages/<id>/stages/<DFLASH_STAGE_NAME>/``.
DFLASH_STAGE_NAME = "main"
# Global batch bounds and the step floor they must keep.
DFLASH_GBS_RANGE: tuple[int, int] = (64, 128)
DFLASH_MIN_STEPS = 100
# ``global_batch_size: auto``, keyed by trainer count: the largest value in range
# that the trainers divide (120 serves both 5 and 6).
DFLASH_AUTO_GBS: dict[int, int] = {2: 128, 4: 128, 5: 120, 6: 120}
# (extractors, trainers) on one 8-GPU node. 4+4 measures capacity first; 3+5 and
# 2+6 are the plan's candidates when extraction outpaces training; 2+2 runs on
# half a node (``QSD_NODE_GPUS``) at the 4+4 global batch, about half the speed.
DFLASH_TOPOLOGY_CANDIDATES: tuple[tuple[int, int], ...] = ((4, 4), (3, 5), (2, 6), (2, 2))


@dataclass(frozen=True)
class DSparkSettings:
    """DSpark draft and loss settings (TorchSpec ``dspark_*`` keys + draft JSON).
    A block is ``[anchor, MASK x (B-1)]``, all supervised: ``num_speculative_tokens == block_size``.
    """

    block_size: int
    num_speculative_tokens: int
    num_draft_layers: int
    target_layer_ids: tuple[int, ...]
    mask_token_id: int
    markov_rank: int
    markov_head_type: str
    enable_confidence_head: bool
    confidence_head_with_markov: bool
    num_anchors: int
    loss_decay_gamma: float
    ce_loss_alpha: float
    l1_loss_alpha: float
    confidence_head_alpha: float

    method: ClassVar[str] = "dspark"
    vllm_method: ClassVar[str] = "dspark"
    # Fields a recipe may not change: they define the training/serving contract.
    INVARIANTS: ClassVar[tuple[str, ...]] = (
        "block_size",
        "num_speculative_tokens",
        "num_draft_layers",
        "target_layer_ids",
        "mask_token_id",
        "markov_head_type",
    )

    @property
    def proposals_per_block(self) -> int:
        """Draft tokens one block proposes when served."""
        return self.block_size


@dataclass(frozen=True)
class DFlash2Settings:
    """DFlash2 draft and loss settings; a block of ``B`` positions trains ``B-1`` masked slots, so K = ``block_size -
    1`` (7)."""

    block_size: int
    num_speculative_tokens: int
    num_draft_layers: int
    target_layer_ids: tuple[int, ...]
    mask_token_id: int
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    num_anchors: int
    loss_decay_gamma: float
    loss_objective: str
    ce_loss_alpha: float
    l1_loss_alpha: float
    selector_loss_alpha: float
    # The L1 term needs the target distribution, hence the normed last state.
    store_last_hidden_states: bool

    method: ClassVar[str] = "dflash2"
    vllm_method: ClassVar[str] = "dflash"
    INVARIANTS: ClassVar[tuple[str, ...]] = (
        "block_size",
        "num_speculative_tokens",
        "num_draft_layers",
        "target_layer_ids",
        "mask_token_id",
        "loss_objective",
        "store_last_hidden_states",
    )

    @property
    def proposals_per_block(self) -> int:
        """Draft tokens one block proposes when served (the anchor is not one)."""
        return self.block_size - 1


@dataclass(frozen=True)
class DFlashTargetModelSettings:
    """The verifier: a local BF16 snapshot (Qwen3-4B or Qwen3.8-27B); the path is given only at run time."""

    target_model_path: str
    revision: str
    trust_remote_code: bool
    embedding_key: str
    lm_head_key: str
    norm_key: str
    # Cold start only: any value would be a warm start (TorchSpec #197).
    initial_draft_model_path: str | None

    INVARIANTS: ClassVar[tuple[str, ...]] = (
        "revision",
        "trust_remote_code",
        "embedding_key",
        "lm_head_key",
        "norm_key",
        "initial_draft_model_path",
    )


@dataclass(frozen=True)
class DFlashGenerationSettings:
    """On-policy regeneration: the versioned non-thinking, no-system token contract."""

    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    frequency_penalty: float
    repetition_penalty: float
    enable_thinking: bool
    # Generation server context, independent of the training length.
    max_model_len: int
    seed_base: int
    concurrency: int

    INVARIANTS: ClassVar[tuple[str, ...]] = (
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "enable_thinking",
        "max_model_len",
    )


@dataclass(frozen=True)
class DFlashDataSettings:
    """Algorithm-private data: one frozen ranked pool (an epoch is one pass over it), a fixed dev set."""

    # Name of a packaged data-source manifest (dflash_family/common/scripts/data_sources/).
    source_manifest: str
    pool_size: int
    dev_size: int
    pool_seed: int
    max_seq_length: int
    min_loss_tokens: int
    # "record": gate-suite overlap is only logged (kept in the pool, as in the official DSpark recipe);
    # "remove": drop exact/near dups (DFlash2).
    gate_suite_decontamination: str
    pilot_size: int | None
    generation: DFlashGenerationSettings

    INVARIANTS: ClassVar[tuple[str, ...]] = (
        "dev_size",
        "max_seq_length",
        "min_loss_tokens",
        "gate_suite_decontamination",
    )


@dataclass(frozen=True)
class DFlashTrainingSettings:
    """Length, optimizer and checkpoint policy of one training run."""

    # GPU training always uses FlexAttention with a block mask; SDPA is only an
    # unmasked CPU fallback that leaks across blocks.
    attention_backend: str
    learning_rate: float
    min_lr: float
    weight_decay: float
    lr_decay_style: str
    max_grad_norm: float
    micro_batch_size: int
    seed: int
    save_interval_minutes: float
    min_saves_per_stage: int
    # Epochs over the whole finalized data pool; any integer >= 1.
    n_epoch: int
    # ``auto`` picks the largest in-range batch the trainers divide (``DFLASH_AUTO_GBS``).
    global_batch_size: int | str
    warmup_ratio: float
    # TorchSpec reshuffles the training rows every epoch (seed + epoch) before length grouping.
    shuffle_dataset: bool = True

    INVARIANTS: ClassVar[tuple[str, ...]] = ("attention_backend", "lr_decay_style")


@dataclass(frozen=True)
class DFlashServingSettings:
    """vLLM speculative serving of the exported draft (fixed K, no prefix caching)."""

    vllm_method: str
    max_model_len: int
    draft_attention_backend: str
    enable_prefix_caching: bool

    INVARIANTS: ClassVar[tuple[str, ...]] = (
        "vllm_method",
        "max_model_len",
        "draft_attention_backend",
        "enable_prefix_caching",
    )


@dataclass(frozen=True)
class TrainingTopology:
    """GPU split on one 8-GPU node: vLLM hidden-state extractors + FSDP trainers."""

    extractors: int
    trainers: int

    @property
    def world_size(self) -> int:
        return self.extractors + self.trainers


@dataclass(frozen=True)
class StageBudget:
    """Training length of one run: ``n_epoch`` epochs over ``train_rows`` rows.

    ``train_rows`` is bounded by ``data.pool_size`` until the data phase pins the rows the finalized pool keeps.
    """

    n_epoch: int
    train_rows: int
    global_batch_size: int
    warmup_ratio: float

    @property
    def steps_per_epoch(self) -> int:
        # TorchSpec floors dataset_size / global_batch_size and clamps it to 1.
        return max(1, self.train_rows // self.global_batch_size)

    @property
    def num_train_steps(self) -> int:
        return self.n_epoch * self.steps_per_epoch

    @property
    def cumulative_sample_passes(self) -> int:
        return self.num_train_steps * self.global_batch_size


@dataclass(frozen=True)
class QualityGate:
    """Q: T=0 greedy, task-macro of pooled acceptance length (AL), reported only (no pass/fail)."""

    temperature: float


@dataclass(frozen=True)
class ControlRemeasure:
    """Per-session positive-control re-measure (DSpark's official draft)."""

    rows: int
    # Relative AL deviation beyond which the evaluation session is invalid.
    tolerance: float


@dataclass(frozen=True)
class SpeedGate:
    """S gates: paired speedup of each algorithm over its own best AR baseline."""

    concurrency: tuple[int, ...]
    c1_min_speedup: float
    c8_min_speedup: float
    c32_min_speedup: float
    c1_target_speedup: float
    # C32 may become report-only only after runtime calibration and user approval.
    c32_report_only: bool
    c32_report_only_approval: str | None
    prompts: int
    max_tokens: int
    c1_rounds: int
    c8_c32_rounds: int
    # Warmup requests per measured concurrency level: at least this x C.
    warmup_requests_per_concurrency: int
    temperature: float

    def min_speedup(self, concurrency: int) -> float | None:
        """The hard floor at ``concurrency`` (``None`` for an approved report-only C32)."""
        if concurrency == 32 and self.c32_report_only:
            return None
        floors = {1: self.c1_min_speedup, 8: self.c8_min_speedup, 32: self.c32_min_speedup}
        if concurrency not in floors:
            raise ValueError(f"no speed gate at concurrency {concurrency}; gated levels: {sorted(floors)}")
        return floors[concurrency]


@dataclass(frozen=True)
class CorrectnessGate:
    """C gates, separate from Q/S: a failure stops the run for diagnosis."""

    temperature: float
    top_logprobs: int
    # A first divergence whose baseline margin exceeds this, or a spec token
    # outside the baseline top-k, is a hard failure.
    max_divergence_margin_nats: float
    margin_warn_p95_nats: float
    margin_warn_p95_ratio: float
    gsm8k_rows: int
    # Paired exact McNemar on GSM8K, one-sided.
    mcnemar_fail_p: float
    mcnemar_fail_drop_pp: float
    mcnemar_warn_p: float
    mcnemar_warn_drop_pp: float

    def mcnemar_verdict(self, p_one_sided: float, drop_pp: float) -> str:
        """``fail`` needs both significance and a real drop; either alone warns."""
        if p_one_sided < self.mcnemar_fail_p and drop_pp > self.mcnemar_fail_drop_pp:
            return "fail"
        if drop_pp > self.mcnemar_warn_drop_pp or p_one_sided < self.mcnemar_warn_p:
            return "warn"
        return "pass"


@dataclass(frozen=True)
class GateSpec:
    """Evaluation protocol of one algorithm: the suite AL (Q, reported), and the S and C gates."""

    # A named, pinned evaluation suite (``DFLASH_EVAL_SUITES``); the run and its checkpoint are not bound to it.
    suite: str
    system_prompt: bool
    enable_thinking: bool
    max_tokens: int
    prefix_caching: bool
    quality: QualityGate
    speed: SpeedGate
    correctness: CorrectnessGate
    control_remeasure: ControlRemeasure | None


@dataclass(frozen=True)
class DFlashRunPaths:
    """Resolved directories of one run; every output is private to its method."""

    run_root: Path
    method_root: Path
    cache_dir: Path
    models_dir: Path | None
    base_model_dir: Path
    # ``gate.suite``: the frozen evaluation files of each suite live in their own directory.
    eval_suite: str = DFLASH_DEFAULT_EVAL_SUITE

    @property
    def data_dir(self) -> Path:
        return self.method_root / "data"

    @property
    def lineages_dir(self) -> Path:
        return self.method_root / "lineages"

    @property
    def controls_dir(self) -> Path:
        """Public drafts and round-trips; never a training input."""
        return self.method_root / "controls"

    @property
    def gate_root(self) -> Path:
        """Evaluation files of every suite, plus the suite-independent GSM8K check and suite sources."""
        return self.method_root / "gate"

    @property
    def gate_dir(self) -> Path:
        """The frozen Gate Spec and prompt files of ``eval_suite``."""
        return self.gate_root / self.eval_suite

    def suite_sources_dir(self, suite: str) -> Path:
        """Fetched, pinned source files of ``suite`` (decontamination index and suite build input)."""
        return self.gate_root / "sources" / suite

    @property
    def gsm8k_dir(self) -> Path:
        return self.gate_root / "gsm8k"

    @property
    def alert_path(self) -> Path:
        return self.method_root / "ALERT.json"

    def lineage_root(self, lineage_id: str) -> Path:
        return self.lineages_dir / lineage_id


@dataclass(frozen=True)
class LineageRequest:
    """Which lineage a run belongs to; ``None`` starts a new lineage (a new training run)."""

    lineage_id: str | None


QWEN3_4B_TARGET_LAYER_IDS: tuple[int, ...] = (1, 9, 17, 25, 33)
QWEN3_4B_MASK_TOKEN_ID = 151669
# Five spread full-attention layers (3 mod 4) of the 64-layer hybrid target, as
# TorchSpec's Qwen3.8-27B DSpark reference; the mask is the first padded
# embedding row after the last tokenizer id (248076), as 151669 is for Qwen3-4B.
DSPARK_QWEN3_8_27B_TARGET_LAYER_IDS: tuple[int, ...] = (3, 15, 31, 47, 59)
# DFlash2 taps (depth - 3 for the last tap, as for Qwen3-4B); </think> is 248069.
DFLASH2_QWEN3_8_27B_TARGET_LAYER_IDS: tuple[int, ...] = (1, 16, 31, 46, 61)
QWEN3_8_27B_MASK_TOKEN_ID = 248077

DSPARK_QWEN3_4B_PLAN = DSparkSettings(
    block_size=7,
    num_speculative_tokens=7,
    num_draft_layers=5,
    target_layer_ids=QWEN3_4B_TARGET_LAYER_IDS,
    mask_token_id=QWEN3_4B_MASK_TOKEN_ID,
    markov_rank=256,
    markov_head_type="vanilla",
    enable_confidence_head=True,
    confidence_head_with_markov=True,
    num_anchors=512,
    loss_decay_gamma=4.0,
    ce_loss_alpha=0.1,
    l1_loss_alpha=0.9,
    confidence_head_alpha=1.0,
)

DSPARK_QWEN3_8_27B_PLAN = replace(
    DSPARK_QWEN3_4B_PLAN,
    target_layer_ids=DSPARK_QWEN3_8_27B_TARGET_LAYER_IDS,
    mask_token_id=QWEN3_8_27B_MASK_TOKEN_ID,
)

DFLASH2_QWEN3_4B_PLAN = DFlash2Settings(
    block_size=8,
    num_speculative_tokens=7,
    num_draft_layers=5,
    target_layer_ids=QWEN3_4B_TARGET_LAYER_IDS,
    mask_token_id=QWEN3_4B_MASK_TOKEN_ID,
    conv_kernel_size=2,
    conv_group_size=16,
    selector_rank=256,
    selector_top_k=16,
    num_anchors=512,
    loss_decay_gamma=4.0,
    loss_objective="decay",
    # CE 0.1 + L1 0.45 is the TV-0.9 objective expressed in L1 terms.
    ce_loss_alpha=0.1,
    l1_loss_alpha=0.45,
    selector_loss_alpha=1.0,
    store_last_hidden_states=True,
)

DFLASH2_QWEN3_8_27B_PLAN = replace(
    DFLASH2_QWEN3_4B_PLAN,
    target_layer_ids=DFLASH2_QWEN3_8_27B_TARGET_LAYER_IDS,
    mask_token_id=QWEN3_8_27B_MASK_TOKEN_ID,
)

DFLASH_TARGET_MODEL_PLAN = DFlashTargetModelSettings(
    target_model_path=QWEN3_4B_HF_ID,
    revision=QWEN3_4B_REVISION,
    trust_remote_code=False,
    embedding_key="model.embed_tokens.weight",
    lm_head_key="model.embed_tokens.weight",
    norm_key="model.norm.weight",
    initial_draft_model_path=None,
)

# Untied LM head; the text model sits under ``model.language_model`` (multimodal checkpoint layout).
QWEN3_8_27B_TARGET_MODEL_PLAN = DFlashTargetModelSettings(
    target_model_path=QWEN3_8_27B_HF_ID,
    revision=QWEN3_8_27B_REVISION,
    trust_remote_code=False,
    embedding_key="model.language_model.embed_tokens.weight",
    lm_head_key="lm_head.weight",
    norm_key="model.language_model.norm.weight",
    initial_draft_model_path=None,
)

_DFLASH_GENERATION_PLAN = DFlashGenerationSettings(
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    min_p=0.0,
    presence_penalty=0.0,
    frequency_penalty=0.0,
    repetition_penalty=1.0,
    enable_thinking=False,
    max_model_len=16384,
    seed_base=0,
    concurrency=64,
)

# Qwen3.8's model-card non-thinking sampling: Qwen3's plus presence_penalty 1.5.
# DSpark on Qwen3.8-27B uses it; DFlash2 keeps ``_DFLASH_GENERATION_PLAN``.
_QWEN3_8_GENERATION_PLAN = DFlashGenerationSettings(
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    min_p=0.0,
    presence_penalty=1.5,
    frequency_penalty=0.0,
    repetition_penalty=1.0,
    enable_thinking=False,
    max_model_len=16384,
    seed_base=0,
    concurrency=64,
)

DSPARK_DATA_PLAN = DFlashDataSettings(
    source_manifest="dspark_open_perfectblend.yaml",
    pool_size=618_000,
    dev_size=512,
    pool_seed=0,
    max_seq_length=4096,
    min_loss_tokens=32,
    gate_suite_decontamination="record",
    pilot_size=None,
    generation=_DFLASH_GENERATION_PLAN,
)

# Tulu 3 SFT mixture without No Robots, deduplicated by the first user turn:
# 852,910 conversations = 512 dev + 852,398 pool, all of which an epoch trains on.
QWEN3_8_27B_TULU3_DATA_PLAN = DFlashDataSettings(
    source_manifest="dspark_tulu3_sft_mixture.yaml",
    pool_size=852_398,
    dev_size=512,
    pool_seed=0,
    max_seq_length=4096,
    min_loss_tokens=32,
    gate_suite_decontamination="record",
    pilot_size=None,
    generation=_QWEN3_8_GENERATION_PLAN,
)

DFLASH2_DATA_PLAN = DFlashDataSettings(
    source_manifest="dflash2_mixture_v1.yaml",
    pool_size=618_000,
    dev_size=512,
    pool_seed=0,
    max_seq_length=8192,
    min_loss_tokens=32,
    gate_suite_decontamination="remove",
    pilot_size=20_000,
    generation=_DFLASH_GENERATION_PLAN,
)

DFLASH_TRAINING_PLAN = DFlashTrainingSettings(
    attention_backend="flex_attention",
    learning_rate=6e-4,
    min_lr=0.0,
    weight_decay=0.0,
    lr_decay_style="cosine",
    max_grad_norm=1.0,
    micro_batch_size=1,
    seed=0,
    save_interval_minutes=45.0,
    min_saves_per_stage=8,
    # ``n_epoch`` has no planned value: it is the run's length, chosen per run.
    n_epoch=1,
    global_batch_size="auto",
    warmup_ratio=0.04,
    shuffle_dataset=True,
)

# Qwen3.8-27B DSpark: one AdamW step at 6e-4 from random init triples the 1.2B-parameter
# draft's loss and the single-GPU gate's fixed batch does not recover in 8 steps
# (1e-4 does); TorchSpec's Qwen3.8-27B DSpark reference trains at 1e-4 as well.
QWEN3_8_27B_TRAINING_PLAN = replace(DFLASH_TRAINING_PLAN, learning_rate=1e-4)

DSPARK_SERVING_PLAN = DFlashServingSettings(
    vllm_method="dspark",
    max_model_len=16384,
    draft_attention_backend="TRITON_ATTN",
    enable_prefix_caching=False,
)

DFLASH2_SERVING_PLAN = DFlashServingSettings(
    vllm_method="dflash",
    max_model_len=16384,
    draft_attention_backend="TRITON_ATTN",
    enable_prefix_caching=False,
)

_DFLASH_SPEED_GATE = SpeedGate(
    concurrency=(1, 8, 32),
    c1_min_speedup=1.30,
    c8_min_speedup=1.10,
    c32_min_speedup=1.00,
    c1_target_speedup=1.35,
    c32_report_only=False,
    c32_report_only_approval=None,
    prompts=320,
    max_tokens=1024,
    c1_rounds=3,
    c8_c32_rounds=5,
    warmup_requests_per_concurrency=2,
    temperature=0.0,
)

_DFLASH_CORRECTNESS_GATE = CorrectnessGate(
    temperature=0.0,
    top_logprobs=5,
    max_divergence_margin_nats=1.0,
    margin_warn_p95_nats=0.25,
    margin_warn_p95_ratio=2.0,
    gsm8k_rows=1319,
    mcnemar_fail_p=0.01,
    mcnemar_fail_drop_pp=1.0,
    mcnemar_warn_p=0.05,
    mcnemar_warn_drop_pp=0.5,
)

DSPARK_GATE_SPEC = GateSpec(
    suite=DFLASH_DEFAULT_EVAL_SUITE,
    system_prompt=False,
    enable_thinking=False,
    max_tokens=2048,
    prefix_caching=False,
    quality=QualityGate(temperature=0.0),
    speed=_DFLASH_SPEED_GATE,
    correctness=_DFLASH_CORRECTNESS_GATE,
    control_remeasure=ControlRemeasure(rows=300, tolerance=0.03),
)

# DSpark on a target without a public DSpark draft (Qwen3.8-27B): no official control to re-measure.
DSPARK_FIXED_GATE_SPEC = GateSpec(
    suite=DFLASH_DEFAULT_EVAL_SUITE,
    system_prompt=False,
    enable_thinking=False,
    max_tokens=2048,
    prefix_caching=False,
    quality=QualityGate(temperature=0.0),
    speed=_DFLASH_SPEED_GATE,
    correctness=_DFLASH_CORRECTNESS_GATE,
    control_remeasure=None,
)

# DFlash2 has no comparable public K=7 control to re-measure.
DFLASH2_GATE_SPEC = GateSpec(
    suite=DFLASH_DEFAULT_EVAL_SUITE,
    system_prompt=False,
    enable_thinking=False,
    max_tokens=2048,
    prefix_caching=False,
    quality=QualityGate(temperature=0.0),
    speed=_DFLASH_SPEED_GATE,
    correctness=_DFLASH_CORRECTNESS_GATE,
    control_remeasure=None,
)
