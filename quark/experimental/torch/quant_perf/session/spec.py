#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark Quant-Perf data contracts: Spec, Checkpoint, and the simple result types.

Design ref: IMPL_SPEC §5.1 / §5.1.1 / §4.1 (state.json schema + reliability trio).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import signal
import sys
import uuid
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from subprocess import Popen
from typing import Any, Literal, TextIO, cast

from quark.experimental.torch.mix_precision.vllm_args import parse_vllm_args, split_vllm_config_args
from quark.experimental.torch.quant_perf.session.persistence import write_json_atomic
from quark.experimental.torch.quant_perf.session.state import SessionState

SCHEMA_VERSION = 12
DEFAULT_SERVER_HOST = "127.0.0.1"
PerformanceMode = Literal["off", "measure", "optimize"]

_RUNTIME_FIELD_NAMES = {
    "framework_source_kind",
    "kernel_source_kind",
    "framework_source_origin",
    "kernel_source_origin",
    "runtime_python",
    "runtime_env",
    "runtime_origins",
    "framework_branch",
    "framework_version",
    "kernel_branch",
    "kernel_version",
    "framework_worktree",
    "kernel_worktree",
}


@dataclass(frozen=True)
class EvalProfile:
    """Frozen settings shared by every real GSM8K measurement in a session."""

    profile_id: str
    profile_hash: str
    model_mode: str
    apply_chat_template: bool
    enable_thinking: bool | None
    detection_reason: str
    policy_version: str = "quark-quant-perf-gsm8k-profile-v1"
    task: str = "gsm8k_cot_zeroshot"
    metric: str = "exact_match,flexible-extract"
    max_model_len: int = 8192
    max_gen_toks: int = 1024
    batch_size: str = "auto"
    schema_version: int = 1
    benchmark: str = "gsm8k"
    request_type: str = "generate_until"
    num_fewshot: int = 0
    prompting_strategy: str = "cot"
    thinking_control: str = ""
    think_end_token: str | None = None
    chat_template_kwargs: dict[str, bool] = field(default_factory=dict)
    system_instruction: str = ""
    gen_kwargs: dict[str, object] = field(default_factory=lambda: {"temperature": 0, "top_p": 1})
    evaluation_purpose: str = "quality_gate"
    settings_source: str = "quant_perf_profile"
    source_reference: str = ""
    reference_score: float | None = None
    reference_setting: str = ""
    evidence_hash: str = ""
    length_sources: dict[str, str] = field(default_factory=dict)
    requested_max_gen_toks: int | None = None
    requests_hash: str = ""
    tokenizer: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalProfile:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def with_computed_hash(self) -> EvalProfile:
        payload = self.to_dict()
        payload.pop("profile_hash", None)
        payload.pop("evidence_hash", None)
        payload.pop("detection_reason", None)
        payload.pop("settings_source", None)
        payload.pop("source_reference", None)
        payload.pop("reference_score", None)
        payload.pop("reference_setting", None)
        payload.pop("length_sources", None)
        payload.pop("requested_max_gen_toks", None)
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return replace(self, profile_hash=digest)


@dataclass
class RuntimeContext:
    """Mutable execution details discovered after a run specification is fixed."""

    vllm_options: dict[str, Any] | None = None
    inference_engines: dict[str, str] = field(default_factory=dict)
    resolved_framework_repo: str = ""
    resolved_kernel_repo: str = ""
    framework_source_kind: str = ""
    kernel_source_kind: str = ""
    framework_source_origin: str = ""
    kernel_source_origin: str = ""
    runtime_python: str = ""
    runtime_env: dict[str, str] = field(default_factory=dict)
    runtime_origins: dict[str, str] = field(default_factory=dict)
    framework_branch: str = ""
    framework_version: str = ""
    kernel_branch: str = ""
    kernel_version: str = ""
    framework_worktree: str = ""
    kernel_worktree: str = ""
    package_worktrees: dict[str, str] = field(default_factory=dict)
    checkpoint_adapter_path: str = ""
    checkpoint_adapter_hash: str = ""
    performance_target: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value not in ("", None, {}, [])}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> RuntimeContext:
        values = dict(data or {})
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in known})


def option_value(tokens: list[str], *flags: str) -> str | None:
    """Return the last value of any of ``flags`` (``--flag value`` or ``--flag=value``, ``_`` or ``-``) in ``tokens``."""
    value: str | None = None
    for index, token in enumerate(tokens):
        name, separator, attached = token.partition("=")
        if name.replace("_", "-") not in flags:
            continue
        if separator:
            value = attached
        else:
            value = tokens[index + 1] if index + 1 < len(tokens) else ""
    return value


@dataclass(frozen=True)
class Spec:
    """The complete run specification. Produced by intake.py (CLI parsing +
    arch fingerprinting), consumed by Orchestrator.run().
    """

    # -- Required ---------------------------------------------------------
    model_dir: str  # path to the model to quantize
    base_model: str  # baseline (original, unquantized) for accuracy/perf comparison
    framework: str  # "vllm" | "atom" (experimental)
    gpu_type: str  # "mi300x" | "mi325x" | "mi350x" | "mi355x"
    gpu_arch: str  # TraceLens arch name ("MI300X" etc.), corresponds to gpu_type
    isl: int  # input sequence length (affects roofline estimation and profiling)
    osl: int  # output sequence length
    quant_strategy: str | None  # None -> mix_precision_search; "fp8"/"mxfp4"/etc. -> direct_ptq
    skip_quantization: bool = False  # use --model directly and run PerfOpt only
    quantize_only: bool = False  # fixed PTQ and artifact validation, without inference

    # -- Quantization control ----------------------------------------------
    accuracy_gap: float = 0.02  # max allowed accuracy drop (relative to source)
    performance_mode: PerformanceMode | None = None
    # Compatibility inference for persisted and programmatic specs: a supplied
    # target means optimize, while no target means performance was not requested.
    target_gain: float | None = None  # desired throughput multiplier (relative to base_model)
    kv_cache_scheme: str | None = None  # None or "fp8" (Atom's flag only accepts bf16/fp8)
    exclude_layers: list[str] | None = None
    file2file_export: bool = False  # export mixed-precision candidates through the shard-wise public API
    day0_support: bool = False  # permit bounded discovery for unsupported new models
    roofline_method: str | None = None
    layer_precision_candidates: list[str] | None = None  # None = shared hardware defaults:
    # MI300/MI325 -> native/fp8/ptpc_fp8; MI350/MI355 -> native/ptpc_fp8/mxfp4.
    # Explicit CLI candidates can select other supported modes, including
    # mxfp6_e2m3; native is always retained as the mixed-precision fallback.
    kv_cache_precision_candidates: list[str] = field(default_factory=lambda: ["native", "fp8"])
    max_search_candidates: int = 20  # mix_precision_search candidate limit; 0 exhausts
    # the generated search space and disables search-decision early stopping.
    initial_search_config: dict[str, str] | None = field(default=None, kw_only=True)
    search_timeout_s: float = 43200.0  # total isolated mixed-precision search/export wall-clock budget
    search_gpu_memory_utilization: float | None = None  # override shared vLLM memory for search only

    # -- Baseline health gate ----------------------------------------------
    baseline_floor: float = 0.03  # minimum meaningful comparison score; 0 disables.
    # Below-floor scores block comparison but do not prove a runtime bug.
    fix_base_framework: bool = False  # opt-in baseline repair outside Day 0 support
    recheck_baseline: bool = False  # ignore an exact cached baseline failure
    # and run the real health gate again. Enabling baseline repair implies this.
    retry_accuracy_gate: bool = False  # explicitly reopen a terminal failed
    # session at the quantized accuracy gate. If its saved quant checkpoint was
    # deleted, the persisted exhaustive-search winner is re-exported first.
    retry_compatibility: bool = False  # retry the original request after runtime support changes
    retry_perfopt: bool = False  # explicitly reopen a terminal perf_failed
    # session at bottleneck discovery using validated upstream artifacts.

    # -- Accuracy evaluation ------------------------------------------------
    gsm8k_num_samples: int = 1319  # authoritative baseline and exported-checkpoint gate
    search_gsm8k_num_samples: int | None = None  # per-candidate search budget;
    # None preserves the historical behavior by using gsm8k_num_samples.
    vllm_extra_args: list[str] = field(default_factory=list)
    hf_trust_remote_code: bool = True
    server_extra_args: list[str] = field(default_factory=list)  # native Atom server options
    # None preserves a legacy --moe-backend passthrough override. Otherwise
    # search delegates to mix_precision and inference keeps model-aware auto.
    search_moe_backend: str | None = None
    inference_moe_backend: str | None = None
    # MXFP4 MoE kernel backend: AITER/CK, AITER Triton, or AITER FlyDSL.
    mxfp4_moe_backend: str = "aiter"
    # Dense dynamic MXFP4 x MXFP4 GEMM backend.
    mxfp4_gemm_backend: str = "triton"
    # Dense static FP8-per-tensor x MXFP4 GEMM backend.
    w4a8_gemm_backend: str = "triton"
    aiter_config_fmoe: str = ""
    eval_profile: EvalProfile | None = None
    eval_discovery: str = "local"
    eval_allow_llm: bool = True
    eval_task: str | None = None
    eval_num_fewshot: int | None = None
    eval_prompting_strategy: str | None = None
    eval_thinking_mode: str = "auto"
    eval_max_gen_toks: int | None = None
    eval_runtime_drift: list[str] = field(default_factory=list)

    # -- Calibration parameters (decided by Quark's intake, no hard-coded defaults) --
    calib_dataset: str = "pileval"
    num_calib_data: int = 512
    calib_seqlen: int = 512

    # -- Performance optimization control -----------------------------------
    top_kernels: int = 5  # the number of top-N bottleneck kernels TraceLens takes
    bottleneck_mode: str = "differential"
    tracelens_gpu_arch_json: str = ""  # optional explicit TraceLens roofline architecture JSON
    keep_floor: float = 0.01  # the KEEP/REVERT stability floor (1%)
    kernel_fusion: bool = False
    fusion_skill_dir: str = ""
    fusion_context_dir: str = ""
    fusion_max_repair_rounds: int = 5
    fusion_max_turns: int = 32  # 0 removes the agent turn limit
    fusion_max_delivery_retries: int = 2  # resume interrupted SDK deliveries before spending a repair
    fusion_max_candidates: int = 3  # distinct fusion mechanisms; preparation attempts are counted separately
    fusion_aa_max_absolute_difference: float = 0.01
    fusion_max_absolute_accuracy_drop: float = 0.005
    framework_repo: str = ""  # the framework's source directory (kernel->source mapping)
    kernel_repo: str = ""  # optional dependency/kernel source repo
    workspace_source: str = "auto"
    bench_concurrency: int = 64  # concurrent sequences for the ORCHESTRATOR's
    # throughput benchmark (the final quant/gain number). 64 matches Hyperloom's
    # default CONC and is the realistic production operating point.

    # -- GEAK control ---------------------------------------------------------
    geak_model: str = "claude-opus-5-5"
    geak_direction_budget: int = 3  # kernel_workflow optimization-direction budget.
    geak_timeout_s: float = 5400.0  # per-kernel wall-clock budget: run
    # kernel_workflow to completion within this, else salvage the best result so
    # far (complete-or-salvage, not early-emit). Also bounds each Claude Code session.
    # "kernel" optimizes the selected bottleneck kernels one at a time with
    # kernel_optimizer; "e2e" hands the whole serving stack to GEAK's e2e_workflow,
    # whose deliverable is validated as a runtime candidate.
    geak_mode: str = "kernel"
    geak_e2e_timeout_s: float = 43200.0  # wall-clock budget of one e2e_workflow run.
    # geak: kernel_workflow; claude: one Claude Code session per kernel. The CLI defaults to
    # claude in kernel mode; this stays geak so specs saved before the option existed resume as they ran.
    kernel_optimizer: str = "geak"
    kernel_optimizer_model: str = "claude-opus-5-5"  # Claude model for kernel_optimizer="claude"
    # Also used by Landing (atom_adapter/vllm_adapter) as the starting physical
    # GPU index for ROCR_VISIBLE_DEVICES -- a real E2E run on a shared 8-GPU
    # host where GPU0-3 were busy showed a hardcoded range(tp) starting at 0
    # can't target a free non-zero-indexed GPU.
    gpu_id: int = 0
    # LLM models are selected uniformly by config.decision_model() and
    # config.codegen_model(); Spec intentionally has no second model selector.

    # -- Generated at runtime (filled in by Intake/Landing, not user input) ----
    model_arch: str = ""  # architecture family from config.json model_type
    arch_fingerprint: str = ""  # result of compute_arch_fingerprint(config.json)
    session_dir: str = ""  # this run's working directory
    invocation_argv: list[str] = field(default_factory=list)
    server_host: str = DEFAULT_SERVER_HOST
    server_port: int = 8080  # written with the real port when Landing starts
    # the profiling server for PerfOpt.
    runtime: RuntimeContext = field(default_factory=RuntimeContext, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.roofline_method is None:
            default_method = "profile_roofline" if self.framework == "vllm" else "op_roofline"
            object.__setattr__(self, "roofline_method", default_method)
        if self.fusion_max_turns < 0:
            raise ValueError("fusion_max_turns must be nonnegative")
        if self.fusion_max_delivery_retries < 0:
            raise ValueError("fusion_max_delivery_retries must be nonnegative")
        if self.fusion_max_candidates < 0:
            raise ValueError("fusion_max_candidates must be nonnegative")
        if self.fusion_max_repair_rounds < 0:
            raise ValueError("fusion_max_repair_rounds must be nonnegative")
        if not 0 <= self.fusion_aa_max_absolute_difference <= 1:
            raise ValueError("fusion A/A accuracy tolerance must be in [0, 1]")
        if not 0 <= self.fusion_max_absolute_accuracy_drop <= 1:
            raise ValueError("fusion accuracy drop tolerance must be in [0, 1]")
        if self.quantize_only and (
            not self.quant_strategy
            or self.skip_quantization
            or self.effective_performance_mode != "off"
            or self.target_gain is not None
            or self.retry_accuracy_gate
            or self.retry_perfopt
            or self.layer_precision_candidates is not None
            or self.initial_search_config is not None
            or self.search_gsm8k_num_samples is not None
        ):
            raise ValueError(
                "quantize_only requires a fixed strategy without search, accuracy retry, or performance work"
            )
        if self.search_gpu_memory_utilization is not None and not 0 < self.search_gpu_memory_utilization <= 1:
            raise ValueError("search_gpu_memory_utilization must be finite and in (0, 1]")
        if self.initial_search_config is not None:
            from quark.experimental.torch.mix_precision.config import normalize_initial_config

            if self.quant_strategy or self.skip_quantization:
                raise ValueError("initial_search_config requires mixed-precision search")
            try:
                initial = normalize_initial_config(self.initial_search_config)
            except ValueError as error:
                raise ValueError(f"initial_search_config: {error}") from error
            object.__setattr__(self, "initial_search_config", initial)
        if self.roofline_method not in ("op_roofline", "profile_roofline"):
            raise ValueError("roofline_method must be op_roofline or profile_roofline")
        if self.roofline_method == "profile_roofline" and not (self.quant_strategy or self.skip_quantization):
            if self.framework != "vllm":
                raise ValueError("profile_roofline currently requires the vllm inference framework")
            if set(self.kv_cache_precision_candidates) not in ({"native"}, {"native", "fp8"}):
                raise ValueError("profile_roofline KV search supports native or native+fp8")
        if self.skip_quantization and self.quant_strategy:
            raise ValueError("skip_quantization cannot be combined with quant_strategy")
        if self.skip_quantization and self.framework not in {"atom", "vllm"}:
            raise ValueError("skip_quantization requires an Atom or vLLM inference backend")
        if self.performance_mode not in {None, "off", "measure", "optimize"}:
            raise ValueError(f"unsupported performance mode: {self.performance_mode}")
        if self.skip_quantization and self.effective_performance_mode != "optimize":
            raise ValueError("skip_quantization requires performance_mode='optimize'")
        if self.skip_quantization and (self.target_gain is None or self.target_gain <= 1.0):
            raise ValueError("skip_quantization requires target_gain > 1.0; the input checkpoint is the 1.0x baseline")
        if self.skip_quantization and self.baseline_repair_enabled:
            raise ValueError(
                "fix_base_framework is not supported with skip_quantization yet (including Day 0 repair): "
                "repairs are verified with vLLM rather than on the Atom server"
            )
        if self.target_gain is not None and self.target_gain <= 0:
            raise ValueError("target_gain must be greater than zero")
        if self.geak_mode not in {"kernel", "e2e"}:
            raise ValueError(f"unsupported geak_mode: {self.geak_mode}")
        if self.geak_mode == "e2e" and self.framework != "vllm":
            raise ValueError("geak_mode='e2e' requires framework='vllm'; GEAK's e2e_workflow serves vllm or sglang")
        if not self.geak_e2e_timeout_s > 0:
            raise ValueError("geak_e2e_timeout_s must be positive")
        if self.kernel_optimizer not in {"geak", "claude"}:
            raise ValueError(f"unsupported kernel_optimizer: {self.kernel_optimizer}")
        if self.kernel_optimizer == "claude" and self.geak_mode != "kernel":
            raise ValueError(
                "kernel_optimizer='claude' optimizes kernels one at a time and requires geak_mode='kernel'"
            )
        if self.framework != "atom" and self.server_extra_args:
            raise ValueError("server_extra_args are supported only with framework='atom'")
        if self.server_extra_args:
            from quark.experimental.torch.quant_perf.landing.atom_adapter import server_launch_limits

            server_launch_limits(self)
        if self.performance_mode in {"off", "measure"} and self.target_gain is not None:
            raise ValueError("target_gain requires performance_mode='optimize'")
        for phase in ("search", "inference"):
            self._resolve_moe_backend(phase)

    @property
    def effective_performance_mode(self) -> PerformanceMode:
        if self.performance_mode is not None:
            return self.performance_mode
        return "optimize" if self.target_gain is not None else "off"

    @property
    def effective_target_gain(self) -> float | None:
        """The execution target; automatic resolution leaves the original request intact."""
        if self.effective_performance_mode != "optimize":
            return None
        if self.target_gain is not None:
            return self.target_gain
        return (self.runtime.performance_target or {}).get("gain")

    @property
    def baseline_repair_enabled(self) -> bool:
        """Day 0 includes baseline repair; ordinary runs opt in separately."""
        return self.day0_support or self.fix_base_framework

    @property
    def quant_ckpt_dir(self) -> str:
        """Canonical path for the quantized model checkpoint within this session."""
        return f"{self.session_dir}/quant_ckpt"

    @property
    def framework_source_repo(self) -> str:
        return self.runtime.resolved_framework_repo or self.framework_repo

    @property
    def kernel_source_repo(self) -> str:
        return self.runtime.resolved_kernel_repo or self.kernel_repo

    @property
    def active_framework_repo(self) -> str:
        return self.runtime.framework_worktree or self.framework_source_repo

    @property
    def active_kernel_repo(self) -> str:
        return self.runtime.kernel_worktree or self.kernel_source_repo

    @property
    def can_modify_framework(self) -> bool:
        return self.workspace_source != "readonly" and bool(self.active_framework_repo)

    @property
    def can_modify_kernel(self) -> bool:
        return self.workspace_source != "readonly" and bool(self.active_kernel_repo)

    @property
    def framework_source_kind(self) -> str:
        return self.runtime.framework_source_kind

    @property
    def kernel_source_kind(self) -> str:
        return self.runtime.kernel_source_kind

    @property
    def framework_source_origin(self) -> str:
        return self.runtime.framework_source_origin

    @property
    def kernel_source_origin(self) -> str:
        return self.runtime.kernel_source_origin

    @property
    def runtime_python(self) -> str:
        return self.runtime.runtime_python

    @property
    def runtime_env(self) -> dict[str, str]:
        return self.runtime.runtime_env

    @property
    def runtime_origins(self) -> dict[str, str]:
        return self.runtime.runtime_origins

    @property
    def framework_branch(self) -> str:
        return self.runtime.framework_branch

    @property
    def framework_version(self) -> str:
        return self.runtime.framework_version

    @property
    def kernel_branch(self) -> str:
        return self.runtime.kernel_branch

    @property
    def kernel_version(self) -> str:
        return self.runtime.kernel_version

    @property
    def framework_worktree(self) -> str:
        return self.runtime.framework_worktree

    @property
    def kernel_worktree(self) -> str:
        return self.runtime.kernel_worktree

    @property
    def vllm_engine_options(self) -> dict[str, Any]:
        """Native values; saved snapshots keep status/reporting free of vLLM imports."""
        tokens, _ = self._moe_backend_args()
        snapshot = self.runtime.vllm_options
        if snapshot is not None and snapshot["args"] == tokens:
            return snapshot["values"]
        return parse_vllm_args(tokens)

    def resolve_vllm_options(self) -> None:
        """Capture native parsing evidence after the selected runtime is active.

        This snapshot is for metadata only. Engines reparse the original tokens,
        since serialized native config objects are not constructor arguments.
        """
        tokens, _ = self._moe_backend_args()
        values = parse_vllm_args(tokens, python_exe=self.runtime_python, env=self.runtime_env)
        self.runtime.vllm_options = {"args": tokens, "values": json.loads(json.dumps(values, default=str))}
        _ = self.vllm_kv_cache_dtype  # Validate the recipe against native CLI input.

    @property
    def tp(self) -> int:
        from quark.experimental.torch.quant_perf.runtime.inference import get_backend

        return int(get_backend(self.framework).resources(self)["tensor_parallel_size"])

    @property
    def inference_gpu_memory_utilization(self) -> float:
        from quark.experimental.torch.quant_perf.runtime.inference import get_backend

        return float(get_backend(self.framework).resources(self)["gpu_memory_utilization"])

    @property
    def vllm_gpu_memory_utilization(self) -> float:
        return float(self.vllm_engine_options.get("gpu_memory_utilization", 0.85))

    @property
    def vllm_max_num_seqs(self) -> int | None:
        value = self.vllm_engine_options.get("max_num_seqs")
        if value is not None and value <= 0:
            raise ValueError("--max-num-seqs must be a positive integer")
        return value

    @property
    def vllm_max_model_len(self) -> int | None:
        """Return an explicit context ceiling; native auto/-1 requests have none."""
        value = self.vllm_engine_options.get("max_model_len")
        if value is None or value == -1:
            return None
        if value <= 0:
            raise ValueError("--max-model-len must be positive or auto/-1")
        return value

    @property
    def vllm_trust_remote_code(self) -> bool:
        return bool(self.vllm_engine_options.get("trust_remote_code", False))

    @property
    def effective_search_gsm8k_num_samples(self) -> int:
        """Return the mixed-precision candidate evaluation sample count."""
        if self.search_gsm8k_num_samples is not None:
            return self.search_gsm8k_num_samples
        return self.gsm8k_num_samples

    @property
    def vllm_moe_backend(self) -> str:
        """Return the inference override; an empty value keeps model-aware auto."""
        backend = self.effective_inference_moe_backend
        return "" if backend == "auto" else backend

    @property
    def requested_vllm_kv_cache_dtype(self) -> str | None:
        """The user's KV-cache dtype, or None when unspecified (the runtime then follows the checkpoint)."""
        requested = self.vllm_engine_options.get("kv_cache_dtype")
        if requested is not None and self.kv_cache_scheme is not None and requested != self.kv_cache_scheme:
            raise ValueError("conflicting --kv-cache-scheme/--kv-cache-dtype settings")
        return requested or self.kv_cache_scheme

    @property
    def vllm_kv_cache_dtype(self) -> str:
        """Effective storage dtype, independent of the native/FP8 search candidates."""
        from quark.experimental.torch.quant_perf.runtime.backends import resolve_kv_cache_dtype

        return resolve_kv_cache_dtype(self.base_model, self.requested_vllm_kv_cache_dtype)

    def _with_kv_cache_dtype(self, args: list[str]) -> list[str]:
        dtype = self.vllm_kv_cache_dtype
        return [*args, f"--kv-cache-dtype={dtype}"] if dtype != "auto" else args

    def _moe_backend_args(self) -> tuple[list[str], str]:
        """Separate the legacy global MoE option from shared vLLM arguments."""
        tokens, _ = split_vllm_config_args(self.expanded_vllm_args, {"profiler_config"})
        remaining: list[str] = []
        backend = ""
        index = 0
        while index < len(tokens):
            token = tokens[index]
            flag, separator, value = token.partition("=")
            if flag not in {"--moe-backend", "--moe_backend"}:
                remaining.append(token)
                index += 1
                continue
            if not separator:
                index += 1
                value = tokens[index] if index < len(tokens) else ""
            if not value or value.startswith("-"):
                raise ValueError(f"{flag} requires a backend value")
            value = value.lower().replace("-", "_")
            if backend and backend != value:
                raise ValueError("conflicting --moe-backend values in --vllm-extra-arg")
            backend = value
            index += 1
        return remaining, backend

    @property
    def profiling_vllm_args(self) -> list[str]:
        """Add native profiler options only to profiling worker requests."""
        _, tokens = split_vllm_config_args(self.expanded_vllm_args, {"profiler_config"})
        return [*self.inference_vllm_args, *tokens]

    def _resolve_moe_backend(self, phase: str) -> str:
        _, legacy = self._moe_backend_args()
        requested = self.search_moe_backend if phase == "search" else self.inference_moe_backend
        if requested is not None and legacy and requested != legacy:
            raise ValueError(f"--{phase}-moe-backend conflicts with --moe-backend in --vllm-extra-arg")
        return requested or legacy or "auto"

    @property
    def effective_search_moe_backend(self) -> str:
        return self._resolve_moe_backend("search")

    @property
    def effective_inference_moe_backend(self) -> str:
        return self._resolve_moe_backend("inference")

    @property
    def search_vllm_args(self) -> list[str]:
        tokens, _ = self._moe_backend_args()
        backend = self.effective_search_moe_backend
        if backend != "auto":
            tokens.append(f"--moe-backend={backend}")
        return self._with_kv_cache_dtype(tokens)

    @property
    def inference_vllm_args(self) -> list[str]:
        tokens, _ = self._moe_backend_args()
        if self.vllm_moe_backend:
            tokens.append(f"--moe-backend={self.vllm_moe_backend}")
        return self._with_kv_cache_dtype(tokens)

    @property
    def expanded_vllm_args(self) -> list[str]:
        """Shell-expand repeated --vllm-extra-arg values once."""
        import re
        import shlex

        tokens: list[str] = []
        for arg in self.vllm_extra_args or []:
            # JSON is already shell-unquoted in argv; splitting it again corrupts
            # quoted keys and string values. Preserve standalone/attached JSON.
            json_option = re.fullmatch(r"(-+[^\s=]+)(?:=|\s+)([\[{].*)", arg.strip(), re.DOTALL)
            if json_option:
                tokens.extend(json_option.groups())
            elif arg.lstrip().startswith(("{", "[")):
                tokens.append(arg)
            else:
                tokens.extend(shlex.split(arg))
        return tokens

    @property
    def expanded_server_args(self) -> list[str]:
        """Shell-expand repeated framework server arguments once."""
        import shlex

        tokens: list[str] = []
        for arg in self.server_extra_args or []:
            tokens.extend(shlex.split(arg))
        return tokens

    def server_option(self, *flags: str) -> str | None:
        """Return the last value of a server option, accepting ``_`` in its name."""
        return option_value(self.expanded_server_args, *flags)

    @property
    def served_model_name(self) -> str:
        """Return the last explicit OpenAI API model alias, if supplied."""
        return self.server_option("--served-model-name") or ""

    @property
    def online_quant_config(self) -> dict[str, Any]:
        """Return Atom's JSON online-quant configuration, when supplied."""
        value = self.server_option("--online-quant-config")
        if not value:
            return {}
        try:
            parsed = json.loads(value)
        except ValueError:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}

    @property
    def quantization_intent(self) -> str:
        """Describe PTQ or Atom online quantization for PerfOpt prompts."""
        if self.quant_strategy:
            return self.quant_strategy
        online = self.online_quant_config
        scheme = online.get("global_quant_config")
        if scheme:
            return f"online_{scheme}"
        return "online_quant" if online else "native"

    @property
    def vllm_passthrough_args(self) -> list[str]:
        """Engine arguments are shared with serving without stripping options."""
        return self.inference_vllm_args

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("runtime", None)
        return payload

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        runtime_context: dict[str, Any] | None = None,
    ) -> Spec:
        known = {item.name for item in fields(cls)} - {"runtime"}
        restored = {k: v for k, v in data.items() if k in known}
        if isinstance(restored.get("eval_profile"), dict):
            restored["eval_profile"] = EvalProfile.from_dict(restored["eval_profile"])
        if "performance_mode" not in restored:
            restored["performance_mode"] = "optimize" if restored.get("target_gain") is not None else "off"
        restored.setdefault("roofline_method", "op_roofline")
        return cls(
            **restored,
            runtime=RuntimeContext.from_dict(runtime_context or data),
        )


class StageError(Exception):
    """Raised by a pipeline stage (quantize/land/throughput/perfopt). The Orchestrator
    converts this into a terminal result so cleanup and FINAL reporting run."""

    def __init__(
        self,
        stage: str,
        message: str,
        *,
        code: str = "",
        diagnostic: str = "",
    ):
        super().__init__(f"[{stage}] {message}")
        self.stage = stage
        self.message = message
        self.code = code
        self.diagnostic = diagnostic or message


@dataclass
class ServerHandle:
    """Handle for a server process started with ``start_new_session=True``."""

    port: int
    proc: Popen[Any]
    process_group_id: int  # Equals proc.pid for a new session leader.
    log_path: str = ""
    log_thread: Any = field(default=None, repr=False, compare=False)

    def stop(self) -> None:
        # The group ID is captured when the process is spawned. Looking it up
        # here fails when the group leader has exited while workers remain.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.process_group_id, signal.SIGTERM)
        # Reap the group leader if needed before a caller starts another server
        # on the same port.
        with contextlib.suppress(Exception):
            self.proc.wait(timeout=30)
        if self.log_thread is not None:
            with contextlib.suppress(Exception):
                self.log_thread.join(timeout=10)


@dataclass
class AccuracyResult:
    gap: float  # (source - quantized) / source, smaller is better
    source_gsm8k: float
    quantized_gsm8k: float
    passed: bool  # gap <= spec.accuracy_gap
    artifacts: dict[str, str] = field(default_factory=dict)


@dataclass
class PerfResult:
    patches: list[str]  # file paths of KEPT kernel_workflow patches (current_best.diff)
    gain: float  # result of aggregate_gain()
    dominant_bound: str = ""  # most frequent bound type across TraceLens results:
    # COMPUTE_BOUND / MEMORY_BOUND
    patch_srcs: list[str] = field(default_factory=list)
    patch_repos: list[str] = field(default_factory=list)
    runtime_candidates: list[dict[str, Any]] = field(default_factory=list)
    runtime_env: dict[str, str] = field(default_factory=dict)
    runtime_artifacts: dict[str, str] = field(default_factory=dict)


@dataclass
class DeployPackage:
    status: str  # success / accuracy_failed / performance_failed / perf_below_target / base_unhealthy
    quant_ckpt_dir: str = ""
    perf: PerfResult | None = None
    message: str = ""
    applied_patches: list[str] = field(default_factory=list)
    framework_branch: str = ""  # branch in framework_repo containing all changes
    original_branch: str = ""  # original branch before Quark Quant-Perf modified anything
    revert_command: str = ""  # command to undo all framework changes
    kernel_branch: str = ""
    kernel_original_branch: str = ""
    kernel_revert_command: str = ""
    report_status: str = ""
    report_paths: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeployPackage:
        restored = dict(data)
        perf = restored.get("perf")
        if isinstance(perf, dict):
            restored["perf"] = PerfResult(**perf)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in restored.items() if k in known})


def performance_validation_policy(spec: Spec) -> dict[str, Any]:
    """Describe the stability rules applied to the run's throughput samples."""
    policy: dict[str, Any] = {
        "policy_version": 1,
        "timed_samples": 3,
        "max_timed_samples": 4,
        "stability_relative_mad": 0.015,
        "strong_gain_floor": 0.05,
    }
    if spec.skip_quantization:
        # Atom server rounds also bound each sample's deviation from the median.
        policy.update(policy_version=2, max_timed_samples=8, stability_max_relative_deviation=0.015)
    return policy


def _fresh_state(spec: Spec) -> SessionState:
    """The initial state.json content for a new run (IMPL_SPEC §4.1)."""
    eval_profile_resolver_version = None
    eval_profile_input_hash = None
    if spec.eval_profile is not None:
        from quark.experimental.torch.quant_perf.evaluation.profile import EVAL_PROFILE_RESOLVER_VERSION
        from quark.experimental.torch.quant_perf.evaluation.profile import (
            eval_profile_input_hash as build_eval_profile_input_hash,
        )

        thinking = {
            "enabled": True,
            "disabled": False,
        }.get(spec.eval_thinking_mode)
        eval_profile_resolver_version = EVAL_PROFILE_RESOLVER_VERSION
        eval_profile_input_hash = build_eval_profile_input_hash(
            spec.base_model,
            discovery=spec.eval_discovery,
            allow_llm=spec.eval_allow_llm,
            overrides={
                "task": spec.eval_task,
                "num_fewshot": spec.eval_num_fewshot,
                "prompting_strategy": spec.eval_prompting_strategy,
                "enable_thinking": thinking,
                "max_gen_toks": spec.eval_max_gen_toks,
                "max_model_len": spec.vllm_max_model_len,
            },
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "day0": {"support": {}, "attempts": [], "history": []},
        "quantization_artifacts": [],
        "session_id": str(uuid.uuid4()),
        "stage": "quantize",
        "path": (
            "input_checkpoint"
            if spec.skip_quantization
            else "direct_ptq"
            if spec.quant_strategy
            else "mix_precision_search"
        ),
        # -- fact fields (must be preserved across resume) --
        "quant_ckpt_dir": None,
        "best_candidate": None,
        "best_accuracy_gap": None,
        "mix_precision_search": {
            "schema_version": 1,
            "status": "pending",
            "api": "quark.experimental.torch.mix_precision",
            "config": {},
            "result": {},
            "candidate_queue": [],
            "candidate_cursor": 0,
            "candidate_order_source": ("quark_reverse_evaluation_order"),
        },
        "baseline_reference": None,
        "baseline_runtime_health": None,
        "accuracy_validation": None,
        "post_repair_rechecked_configs": [],
        "geak_patches": [],
        "vendor_gemm_tuning": {},
        "vendor_shape_evidence": {},
        "perfopt_history": [],
        "retained_runtime_env": {},
        "runtime_inventory": {},
        "retention_stack": [],
        "retention_base": {},
        "final_retention": {},
        "performance_runtime": None,
        "performance_status": ("not_requested" if spec.effective_performance_mode == "off" else "pending"),
        "performance_validation": performance_validation_policy(spec),
        "recovery_attempts": [],
        "eval_profile": (spec.eval_profile.to_dict() if spec.eval_profile is not None else None),
        "eval_profile_hash": (spec.eval_profile.profile_hash if spec.eval_profile is not None else None),
        "eval_profile_resolver_version": eval_profile_resolver_version,
        "eval_profile_input_hash": eval_profile_input_hash,
        "eval_profile_history": [],
        "accuracy_attempts": [],
        "performance_measurements": [],
        "phase_timeline": [],
        "bottleneck_analysis": {
            "policy_version": 1,
            "requested_mode": spec.bottleneck_mode,
            "effective_mode": "",
            "status": "pending",
            "reason": "",
            "candidates": [],
            "quantized_trace": "",
            "baseline_trace": "",
            "trace_kind": "",
        },
        "kernel_journey": [],
        "kernel_provenance_artifact": None,
        "kernel_source_resolution_artifact": None,
        "retain_trials": [],
        "repair_journey": [],
        "change_ledger": [],
        "terminal_stage": None,
        "terminal_result": None,
        "reporting": {
            "status": "pending",
            "paths": {},
            "error": "",
        },
        "run_spec": spec.to_dict(),
        "runtime_context": spec.runtime.to_dict(),
        "invocation": {
            "argv": list(spec.invocation_argv),
            "spec": spec.to_dict(),
            "env": {
                key: os.environ[key]
                for key in (
                    "QUARK_QUANT_PERF_MXFP4_MOE_BACKEND",
                    "QUARK_QUANT_PERF_MXFP4_GEMM_BACKEND",
                    "QUARK_QUANT_PERF_W4A8_GEMM_BACKEND",
                    "AITER_CONFIG_FMOE",
                    "AITER_FLYDSL_FORCE",
                    "VLLM_ROCM_USE_AITER",
                    "VLLM_ROCM_USE_AITER_MOE",
                    "VLLM_ROCM_USE_AITER_FLYDSL_MOE",
                    "VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE",
                    "VLLM_ROCM_MXFP4_GEMM_BACKEND",
                    "VLLM_ROCM_W4A8_GEMM_BACKEND",
                )
                if key in os.environ
            },
        },
        "kernel_repo": None,
        "kernel_branch": None,
        "kernel_original_branch": None,
        "repo_workspaces": {},
        "transient_resources": [],
        "cleanup": {
            "status": "pending",
            "removed": [],
            "errors": [],
        },
    }


def _migrate_v8_state(state: SessionState) -> SessionState:
    run_spec = dict(state.get("run_spec") or {})
    invocation_spec = dict((state.get("invocation") or {}).get("spec") or {})
    runtime = RuntimeContext.from_dict(run_spec)
    runtime.resolved_framework_repo = str(run_spec.get("framework_repo") or "")
    runtime.resolved_kernel_repo = str(run_spec.get("kernel_repo") or "")

    migrated_spec = {key: value for key, value in run_spec.items() if key not in _RUNTIME_FIELD_NAMES}
    for repo_field in ("framework_repo", "kernel_repo"):
        if repo_field in invocation_spec:
            migrated_spec[repo_field] = invocation_spec[repo_field]

    state["schema_version"] = 9
    state["run_spec"] = migrated_spec
    state["runtime_context"] = runtime.to_dict()
    return state


class Checkpoint:
    """The run's persistent state, backed by session_dir/state.json.

    Reliability trio (IMPL_SPEC §4.1):
    - atomic write: tmp file + os.replace, never a partially-written file.
    - schema_version + a migration hook for future field changes.
    - a fact/cache field split -- callers should treat cache fields as
      recomputable and never rely on them surviving a resume.
    """

    def __init__(self, session_dir: Path, state: SessionState):
        self.session_dir = session_dir
        self.state = state

    @classmethod
    def fresh(cls, spec: Spec) -> Checkpoint:
        session_dir = Path(spec.session_dir)
        session_dir.mkdir(parents=True, exist_ok=True)
        return cls(session_dir, _fresh_state(spec))

    @classmethod
    def load(cls, session_dir: Path) -> Checkpoint | None:
        path = session_dir / "state.json"
        if not path.exists():
            return None
        state = cast(SessionState, json.loads(path.read_text()))
        version = state.get("schema_version")
        if version == 8:
            state = _migrate_v8_state(state)
            version = state.get("schema_version")
        if version == 9:
            state.setdefault("day0", {"support": {}, "attempts": [], "artifacts": [], "history": []})
            state["schema_version"] = 10
            version = 10
        if version == 10:
            day0 = state.setdefault("day0", {})
            original = day0.pop("request", None)
            if original:
                state.setdefault("invocation", {}).setdefault("spec", original)
            preparation = day0.pop("preparation", None)
            if preparation:
                state.setdefault("mix_precision_search", {}).setdefault("preparation", preparation)
            state.setdefault("quantization_artifacts", []).extend(day0.pop("artifacts", []))
            for saved in (state.get("run_spec"), (state.get("invocation") or {}).get("spec")):
                if isinstance(saved, dict):
                    saved.setdefault("day0_support", False)
            day0.setdefault("policy_origin", "legacy_unspecified")
            state["schema_version"] = 11
            version = 11
        if version == 11:
            for saved in (state.get("run_spec"), (state.get("invocation") or {}).get("spec")):
                if isinstance(saved, dict):
                    saved.setdefault("quantize_only", False)
            state["schema_version"] = SCHEMA_VERSION
            version = SCHEMA_VERSION
        if version != SCHEMA_VERSION:
            raise StageError(
                "checkpoint",
                f"state.json schema_version={version} is unsupported; current schema is {SCHEMA_VERSION}",
                code="unsupported_checkpoint_schema",
            )
        return cls(session_dir, state)

    def save(self) -> None:
        path = self.session_dir / "state.json"
        write_json_atomic(path, self.state)

    def save_runtime(self, spec: Spec) -> None:
        """Persist the effective execution context without replacing the original request."""
        self.state.update({"run_spec": spec.to_dict(), "runtime_context": spec.runtime.to_dict()})
        if spec.eval_profile is not None:
            self.state.update(
                {"eval_profile": spec.eval_profile.to_dict(), "eval_profile_hash": spec.eval_profile.profile_hash}
            )
        self.save()

    def invalidate_evidence(self, reason: str, *, search: bool = False, inference: bool = True) -> None:
        """Archive affected evidence and reopen the original request at its first invalid stage."""
        day0 = self.state.setdefault("day0", {})
        keys: tuple[str, ...] = (
            "performance_runtime",
            "performance_measurements",
            "baseline_tps",
            "quant_tps",
            "quant_ckpt_dir",
        )
        if search or inference:
            keys += (
                "baseline_gsm8k",
                "baseline_reference",
                "baseline_runtime_health",
                "baseline_runtime_fingerprint",
                "accuracy_validation",
                "accuracy_attempts",
                "best_accuracy_gap",
            )
        state = cast(dict[str, Any], self.state)
        prior = {key: state.get(key) for key in keys}
        prior["resolution"] = day0.pop("resolution", None)
        prior["independent_export_attempted"] = day0.pop("independent_export_attempted", None)
        day0.pop("independent_export_error", None)
        prior.update(reason=reason, runtime_context=dict(self.state.get("runtime_context") or {}))
        self.state.get("runtime_context", {}).pop("performance_target", None)
        if search:
            prior["mix_precision_search"] = self.state.get("mix_precision_search")
            artifact = str(self.state.get("quant_ckpt_dir") or "")
            if (
                artifact
                and Path(artifact).is_dir()
                and self.state.get("path") != "input_checkpoint"
                and Path(artifact).resolve().is_relative_to(self.session_dir.resolve())
            ):
                archive = self.session_dir / "artifacts" / "history" / str(len(day0.get("history") or []))
                archive.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(artifact, archive)
                prior["quant_ckpt_dir"] = str(archive)
            self.state["quant_ckpt_dir"] = None
            self.state["best_candidate"] = None
            self.state["mix_precision_search"] = {}
        day0.setdefault("history", []).append(prior)
        for key in keys:
            if key != "quant_ckpt_dir":
                state[key] = [] if key.endswith("attempts") or key == "performance_measurements" else None
        self.state["baseline_tps"] = self.state["quant_tps"] = 0.0
        self.state["stage"] = "land" if self.state.get("quant_ckpt_dir") else "quantize"
        self.state["terminal_stage"] = self.state["terminal_result"] = None
        self.state["reporting"] = {"status": "pending", "paths": {}, "error": ""}
        self.save()

    def record_phase_event(
        self,
        action: str,
        status: str,
        **details: Any,
    ) -> None:
        event = {
            "ts": datetime.now(UTC).isoformat(),
            "action": action,
            "status": status,
        }
        event.update(key_value for key_value in details.items() if key_value[1] is not None)
        self.state.setdefault("phase_timeline", []).append(event)


class SessionLock:
    """A single-orchestrator flock lock (IMPL_SPEC §4.1): acquired at
    startup, held for the entire run, released by the kernel on crash.
    """

    def __init__(self, session_dir: Path):
        self._path = session_dir / "orchestrator.lock"
        self._fh: TextIO | None = None

    def acquire(self) -> None:
        # fcntl is POSIX-only. Importing it here instead of at module level keeps
        # the package (and `quark-quant-perf --help`) importable on Windows, where
        # Quant-Perf sessions are not supported.
        if sys.platform == "win32":
            raise StageError("orchestrator", "Quark Quant-Perf sessions are not supported on Windows")
        import fcntl

        self._fh = open(self._path, "w")  # noqa: SIM115 - held for the lock lifetime
        try:
            fcntl.flock(self._fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            self._fh.close()
            self._fh = None
            raise StageError(
                "orchestrator",
                f"another Quark Quant-Perf orchestrator already holds the lock at {self._path}",
            ) from e
        self._fh.write(f"pid={os.getpid()} host={os.uname().nodename}\n")
        self._fh.flush()

    def release(self) -> None:
        if self._fh is not None:
            import fcntl

            fcntl.flock(self._fh, fcntl.LOCK_UN)
            self._fh.close()
            self._fh = None

    def __enter__(self) -> SessionLock:
        self.acquire()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()
