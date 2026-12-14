#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import gc
import importlib
import importlib.metadata
import json
import math
import os
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig

from .._serialization import sha256_json
from ..candidates import Candidate
from ..data import TokenDataset
from ..decision_space import DecisionSpace
from ..errors import (
    CandidateEvaluationError,
    CandidateQuantizationError,
    EvaluatorStateError,
    EvaluatorUnavailableError,
    PlanSelectionError,
    SchemaValidationError,
)
from ..hardware_capability import get_scheme_config
from ..qconfig_builder import qconfig_semantic_hash
from ..quality_metrics.base import MetricResult
from ..quality_metrics.ppl import ppl_from_logprobs
from ..quantizable_modules import ModuleStatus
from .base import (
    EVALUATOR_CAPABILITIES,
    EVALUATOR_PROTOCOL,
    AppliedCandidate,
    EvaluatorCapability,
    EvaluatorDescriptor,
    MetricRuntime,
    RuntimeQConfigAudit,
)

_WORKER_CLASS = "quark.experimental.torch.plugin.fakequant_worker.QuarkFakeQuantWorker"


@dataclass(frozen=True, slots=True)
class VllmRuntimeConfig:
    model: str
    expected_model_state_fingerprint: str
    expected_model_behavior_fingerprint: str
    model_revision: str | None = None
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.8
    max_model_len: int = 4096
    trust_remote_code: bool = False

    def __post_init__(self) -> None:
        if not self.model:
            raise SchemaValidationError("vLLM model source must not be empty.")
        if not self.expected_model_state_fingerprint.startswith("sha256:"):
            raise SchemaValidationError("vLLM expected model fingerprint must be a SHA-256 value.")
        if not self.expected_model_behavior_fingerprint.startswith("sha256:"):
            raise SchemaValidationError("vLLM expected model behavior fingerprint must be a SHA-256 value.")
        if self.model_revision == "":
            raise SchemaValidationError("vLLM model revision must not be empty.")
        if isinstance(self.tensor_parallel_size, bool) or self.tensor_parallel_size < 1:
            raise SchemaValidationError("vLLM tensor_parallel_size must be a positive integer.")
        if not 0.0 < self.gpu_memory_utilization <= 1.0:
            raise SchemaValidationError("vLLM gpu_memory_utilization must be in (0, 1].")
        if self.max_model_len <= 1:
            raise SchemaValidationError("vLLM max_model_len must be greater than one.")


# HF -> vLLM suffix renames per model type, applied to a Decision Unit's ``layers.``-relative name when it
# has no exact runtime match. MiniMax-M3's vLLM model keeps the checkpoint's ``block_sparse_moe`` container,
# while Transformers names it ``mlp``.
_RUNTIME_SUFFIX_ALIASES: dict[str, tuple[tuple[str, str], ...]] = {
    "minimax_m3_vl": ((".mlp.experts", ".block_sparse_moe.experts"),),
}


def _target_tail(name: str) -> str:
    marker = "layers."
    index = name.find(marker)
    return name[index:] if index >= 0 else name


def _runtime_tail(unit_id: str, model_type: str) -> str:
    tail = _target_tail(unit_id)
    for hf_suffix, runtime_suffix in _RUNTIME_SUFFIX_ALIASES.get(model_type, ()):
        if tail.endswith(hf_suffix):
            return tail[: -len(hf_suffix)] + runtime_suffix
    return tail


def _is_tensor_parallel_invariant(layer_config: QLayerConfig) -> bool:
    """Whether every quantizer of ``layer_config`` keeps its scales when vLLM shards the weight.

    MX formats keep one E8M0 scale per block of the reduction dimension, so column- and row-parallel shards
    whose input size is a multiple of the block reproduce the unsharded scales. Per-tensor and per-channel
    scales would be computed per shard instead.
    """
    for spec in (layer_config.weight, layer_config.input_tensors, layer_config.output_tensors):
        for tensor_config in spec if isinstance(spec, list) else (spec,):
            if tensor_config is not None and tensor_config.scale_format != "e8m0":
                return False
    return True


def validate_vllm_tensor_parallel(
    decision_space: DecisionSpace,
    tensor_parallel_size: int,
    candidates: Iterable[Candidate] | None = None,
) -> None:
    """Reject a tensor-parallel evaluation whose fake-quantized scales would differ from the exported ones.

    With ``candidates``, only the schemes they assign are checked, so a Decision Space that merely allows a
    per-tensor scheme can still be evaluated with TP when no candidate picks it. Without, every allowed scheme is.
    """
    if tensor_parallel_size == 1:
        return
    model_type = decision_space.payload.model_type
    modules = {module.name: module for module in decision_space.payload.modules}
    used: dict[str, set[str]] | None = None
    if candidates is not None:
        used = {}
        for candidate in candidates:
            for entry in candidate.assignment:
                used.setdefault(entry.module_name, set()).add(entry.scheme)
    for unit in decision_space.payload.decision_units:
        schemes = (
            unit.allowed_schemes
            if used is None
            else sorted({scheme for member in unit.members for scheme in used.get(member, ())})
        )
        for scheme in schemes:
            if scheme == "native":
                continue
            layer_config = get_scheme_config(model_type, scheme)
            if not _is_tensor_parallel_invariant(layer_config):
                raise SchemaValidationError(
                    f"vLLM tensor_parallel_size={tensor_parallel_size} requires TP-invariant schemes; "
                    f"{scheme!r} of {unit.unit_id!r} uses per-tensor or per-channel scales."
                )
            weight = layer_config.weight
            group_size = weight.group_size if isinstance(weight, QTensorConfig) and weight.group_size else 1
            for member in unit.members:
                in_features = modules[member].weight_shape[1]
                if in_features % (group_size * tensor_parallel_size):
                    raise SchemaValidationError(
                        f"vLLM tensor_parallel_size={tensor_parallel_size} would split {member!r} "
                        f"(in_features={in_features}) across {scheme!r} blocks of {group_size}."
                    )


def _resolve_runtime_targets(
    decision_space: DecisionSpace,
    runtime_module_names: tuple[str, ...],
) -> dict[str, str]:
    model_type = decision_space.payload.model_type
    resolved: dict[str, str] = {}
    for unit in decision_space.payload.decision_units:
        exact = [name for name in runtime_module_names if name == unit.unit_id]
        runtime_tail = _runtime_tail(unit.unit_id, model_type)
        candidates = exact or [name for name in runtime_module_names if _target_tail(name) == runtime_tail]
        if len(candidates) != 1:
            raise CandidateQuantizationError(
                f"Decision unit {unit.unit_id!r} resolved to runtime targets {sorted(candidates)}."
            )
        resolved[unit.unit_id] = candidates[0]
    if len(set(resolved.values())) != len(resolved):
        raise CandidateQuantizationError("Multiple Decision Units resolve to one vLLM runtime target.")
    return resolved


def _build_runtime_qconfig(
    decision_space: DecisionSpace,
    candidate: Candidate,
    runtime_targets: dict[str, str],
    runtime_module_names: tuple[str, ...],
) -> tuple[QConfig, tuple[str, ...], tuple[str, ...]]:
    """Build the worker QConfig: quantize the selected targets and exclude every other runtime module.

    Excluding every non-target module explicitly keeps fixed-native and pre-quantized modules untouched; the
    worker otherwise widens routed-expert rules to its ``*experts*`` alias, which also matches shared experts.
    """
    assignment = {entry.module_name: entry.scheme for entry in candidate.assignment}
    layer_quant_config: dict[str, QLayerConfig] = {}
    native_targets: list[str] = []
    quantized_targets: list[str] = []
    for unit in decision_space.payload.decision_units:
        schemes = {assignment[member] for member in unit.members}
        if len(schemes) != 1:
            raise CandidateQuantizationError(
                f"Decision unit {unit.unit_id!r} has incompatible member schemes {sorted(schemes)}."
            )
        scheme = next(iter(schemes))
        runtime_target = runtime_targets[unit.unit_id]
        if scheme == "native":
            native_targets.append(runtime_target)
        else:
            layer_quant_config[runtime_target] = get_scheme_config(decision_space.payload.model_type, scheme)
            quantized_targets.append(runtime_target)
    return (
        QConfig(
            global_quant_config=QLayerConfig(),
            layer_quant_config=layer_quant_config,
            layer_type_quant_config={},
            exclude=sorted(set(runtime_module_names) - set(quantized_targets)),
            kv_cache_quant_config={},
            kv_cache_group=[],
            shared_scale_groups=[],
        ),
        tuple(sorted(quantized_targets)),
        tuple(sorted(native_targets)),
    )


def _logprob_value(entry: Any) -> float:
    value = getattr(entry, "logprob", entry)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CandidateEvaluationError("vLLM returned a non-numeric prompt logprob.")
    result = float(value)
    if not math.isfinite(result):
        raise CandidateEvaluationError("vLLM returned a non-finite prompt logprob.")
    return result


def manifest_prompt_logprobs(
    llm: Any, sequences: tuple[tuple[int, ...], ...], sampling_params_cls: type[Any]
) -> list[list[float]]:
    """Per sequence, the prompt logprob of every token after the first, from exact token-id prompts."""
    sampling_params = sampling_params_cls(
        temperature=0.0,
        max_tokens=1,
        prompt_logprobs=1,
        detokenize=False,
    )
    prompts = [{"prompt_token_ids": list(sequence)} for sequence in sequences]
    outputs = llm.generate(prompts, sampling_params=sampling_params, use_tqdm=False)
    if len(outputs) != len(prompts):
        raise CandidateEvaluationError(f"vLLM returned {len(outputs)} outputs for {len(prompts)} token sequences.")

    result: list[list[float]] = []
    for sequence, output in zip(sequences, outputs, strict=True):
        prompt_logprobs = getattr(output, "prompt_logprobs", None)
        if not isinstance(prompt_logprobs, list) or len(prompt_logprobs) < len(sequence):
            raise CandidateEvaluationError("vLLM returned incomplete prompt logprobs.")
        values: list[float] = []
        for position, token_id in enumerate(sequence[1:], start=1):
            entries = prompt_logprobs[position]
            if entries is None or token_id not in entries:
                raise CandidateEvaluationError(
                    f"vLLM prompt logprobs omit target token {token_id} at position {position}."
                )
            values.append(_logprob_value(entries[token_id]))
        result.append(values)
    return result


def evaluate_manifest_ppl(llm: Any, token_dataset: TokenDataset, sampling_params_cls: type[Any]) -> MetricResult:
    """Compute token PPL of a manifest from exact token-id prompts."""
    return ppl_from_logprobs(
        token_dataset.sequences, manifest_prompt_logprobs(llm, token_dataset.sequences, sampling_params_cls)
    )


def _shutdown_engine(llm: Any) -> None:
    """Shut down the engine core (and its TP workers) explicitly instead of waiting for GC to collect the LLM."""
    engine_core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
    shutdown = getattr(engine_core, "shutdown", None)
    if callable(shutdown):
        shutdown()


class VllmMetricRuntime:
    """Metric primitives on the shared vLLM engine, with the baseline or one candidate applied."""

    def __init__(
        self, llm: Any, sampling_params_cls: type[Any], reset_caches: Callable[[], None], max_model_len: int
    ) -> None:
        self._llm: Any = llm
        self._sampling_params_cls = sampling_params_cls
        self._reset_caches = reset_caches
        self._max_model_len = max_model_len
        self._released = False

    def release(self) -> None:
        """Mark the runtime stale and drop its engine reference, so the evaluator can free the engine.

        The caller may still hold the runtime after its baseline or candidate is released.
        """
        self._released = True
        self._llm = None

    def _check_live(self) -> None:
        if self._released:
            raise EvaluatorStateError("The vLLM metric runtime was used after its baseline or candidate was released.")

    def prompt_logprobs(self, sequences: tuple[tuple[int, ...], ...]) -> list[list[float]]:
        self._check_live()
        self._reset_caches()
        try:
            return manifest_prompt_logprobs(self._llm, sequences, self._sampling_params_cls)
        except CandidateEvaluationError:
            raise
        except Exception as exc:
            raise CandidateEvaluationError(str(exc)) from exc

    def full_vocab_logits(self, sequence: tuple[int, ...]) -> torch.Tensor:
        raise EvaluatorUnavailableError(
            "The vLLM evaluator cannot return full-vocabulary logits; use the HF evaluator for KL."
        )

    def generate(
        self, prompts: tuple[tuple[int, ...], ...], *, max_new_tokens: int, stop: tuple[str, ...]
    ) -> list[str]:
        self._check_live()
        longest = max(len(prompt) for prompt in prompts)
        if longest + max_new_tokens > self._max_model_len:
            # vLLM would reject the prompt or cut generation short at the context limit.
            raise PlanSelectionError(
                f"A {longest}-token prompt plus max_new_tokens={max_new_tokens} exceeds vLLM "
                f"max_model_len={self._max_model_len}; raise --max-model-len or shorten the prompts."
            )
        self._reset_caches()
        sampling_params = self._sampling_params_cls(temperature=0.0, max_tokens=max_new_tokens, stop=list(stop))
        try:
            outputs = self._llm.generate(
                [{"prompt_token_ids": list(prompt)} for prompt in prompts],
                sampling_params=sampling_params,
                use_tqdm=False,
            )
            texts = [output.outputs[0].text for output in outputs]
        except Exception as exc:
            raise CandidateEvaluationError(str(exc)) from exc
        if len(texts) != len(prompts) or any(not isinstance(text, str) for text in texts):
            raise CandidateEvaluationError(f"vLLM returned {len(texts)} completions for {len(prompts)} prompts.")
        return texts


def validate_vllm_decision_space(decision_space: DecisionSpace) -> None:
    """Reject deployment assignments that the fused vLLM evaluator cannot preserve."""
    if decision_space.payload.deployment_backend != "vllm":
        raise EvaluatorUnavailableError(
            "The vLLM evaluator cannot faithfully bind a no_fusion Decision Space: vLLM uses one "
            "quantizer and scale domain for each fused QKV or gate/up module. Use the HF evaluator "
            "or build the Decision Space for the vLLM deployment backend."
        )
    # The fake-quant worker turns any excluded shared-expert module into a global ``*shared_expert*`` exclude, so
    # a candidate that keeps one shared expert native would silently un-quantize every other one.
    searchable_shared = sorted(
        module.name
        for module in decision_space.payload.modules
        if module.status is ModuleStatus.SEARCHABLE and "shared_expert" in module.name
    )
    if searchable_shared:
        raise EvaluatorUnavailableError(
            "The vLLM evaluator cannot search shared experts per module: the fake-quant worker excludes all "
            f"shared experts once any is native. Exclude them (for example '*.shared_experts.*'); searchable: "
            f"{searchable_shared[:3]}."
        )


class VllmEvaluator:
    """Single-engine vLLM evaluator for all candidates in one selection run."""

    def __init__(
        self,
        runtime: VllmRuntimeConfig,
        decision_space: DecisionSpace,
        *,
        llm_factory: Callable[..., Any] | None = None,
        sampling_params_cls: type[Any] | None = None,
        runtime_version: str | None = None,
    ) -> None:
        self._runtime = runtime
        self._decision_space = decision_space
        validate_vllm_decision_space(decision_space)
        if llm_factory is None or sampling_params_cls is None:
            try:
                vllm = importlib.import_module("vllm")
            except ImportError as exc:
                raise EvaluatorUnavailableError(
                    "vLLM evaluator was selected, but vLLM is not installed. "
                    "Install a compatible vLLM build or explicitly select the HF evaluator."
                ) from exc
            llm_factory = llm_factory or vllm.LLM
            sampling_params_cls = sampling_params_cls or vllm.SamplingParams
            runtime_version = runtime_version or importlib.metadata.version("vllm")
        self._sampling_params_cls = sampling_params_cls
        self._descriptor = EvaluatorDescriptor(
            backend="vllm",
            protocol=EVALUATOR_PROTOCOL,
            # 2: tensor parallelism, HF -> vLLM suffix aliases, and explicit excludes of non-target modules.
            # 3: metric runtime primitives (prompt logprobs, generation).
            implementation_version=3,
            runtime_version=runtime_version or "test-double",
            options={
                "model": runtime.model,
                "model_revision": runtime.model_revision,
                "expected_model_state_fingerprint": runtime.expected_model_state_fingerprint,
                "expected_model_behavior_fingerprint": runtime.expected_model_behavior_fingerprint,
                "tensor_parallel_size": runtime.tensor_parallel_size,
                "gpu_memory_utilization": runtime.gpu_memory_utilization,
                "max_model_len": runtime.max_model_len,
                "trust_remote_code": runtime.trust_remote_code,
                "enforce_eager": True,
                "enable_prefix_caching": False,
            },
        )
        self._closed = False
        previous_quant_cfg = os.environ.pop("QUANT_CFG", None)
        try:
            try:
                self._llm = llm_factory(
                    model=runtime.model,
                    tensor_parallel_size=runtime.tensor_parallel_size,
                    gpu_memory_utilization=runtime.gpu_memory_utilization,
                    max_model_len=runtime.max_model_len,
                    trust_remote_code=runtime.trust_remote_code,
                    enforce_eager=True,
                    enable_prefix_caching=False,
                    worker_cls=_WORKER_CLASS,
                )
            finally:
                if previous_quant_cfg is not None:
                    os.environ["QUANT_CFG"] = previous_quant_cfg
            worker_names = self._llm.collective_rpc("quark_quantizable_module_names")
            if not worker_names or any(tuple(names) != tuple(worker_names[0]) for names in worker_names):
                raise EvaluatorUnavailableError("vLLM workers reported inconsistent quantizable module inventories.")
            self._runtime_module_names = tuple(worker_names[0])
            self._runtime_targets = _resolve_runtime_targets(decision_space, self._runtime_module_names)
        except Exception:
            self.close()
            raise

    @property
    def descriptor(self) -> EvaluatorDescriptor:
        return self._descriptor

    def _reset_caches(self) -> None:
        try:
            reset_prefix = getattr(self._llm, "reset_prefix_cache", None)
            if callable(reset_prefix):
                reset_prefix()
            reset_mm = getattr(self._llm, "reset_mm_cache", None)
            if callable(reset_mm):
                reset_mm()
        except Exception as exc:
            raise EvaluatorStateError(f"vLLM cache reset failed: {exc}") from exc

    def _reset_model(self) -> None:
        try:
            results = self._llm.collective_rpc("reset_to_original")
        except Exception as exc:
            raise EvaluatorStateError(f"vLLM model reset failed: {exc}") from exc
        if not results or not all(results):
            raise EvaluatorStateError(f"vLLM model reset failed: {results}.")

    @property
    def capabilities(self) -> frozenset[EvaluatorCapability]:
        return EVALUATOR_CAPABILITIES["vllm"]

    def _metric_runtime(self) -> VllmMetricRuntime:
        return VllmMetricRuntime(self._llm, self._sampling_params_cls, self._reset_caches, self._runtime.max_model_len)

    @contextmanager
    def baseline(self) -> Iterator[MetricRuntime]:
        try:
            self._reset_caches()
            self._reset_model()
        except EvaluatorStateError:
            self.close()
            raise
        runtime = self._metric_runtime()
        try:
            yield runtime
        finally:
            runtime.release()
            try:
                self._reset_caches()
            except EvaluatorStateError:
                self.close()
                raise

    @contextmanager
    def candidate(
        self,
        decision_space: DecisionSpace,
        candidate: Candidate,
        qconfig: QConfig,
        calibration_tokens: TokenDataset,
    ) -> Iterator[AppliedCandidate]:
        try:
            validate_vllm_tensor_parallel(decision_space, self._runtime.tensor_parallel_size, (candidate,))
        except SchemaValidationError as exc:
            raise CandidateQuantizationError(str(exc)) from exc
        runtime_qconfig, expected_quantized, expected_native = _build_runtime_qconfig(
            decision_space,
            candidate,
            self._runtime_targets,
            self._runtime_module_names,
        )
        runtime_qconfig_hash = sha256_json(runtime_qconfig.to_dict())
        runtime: VllmMetricRuntime | None = None
        try:
            self._reset_caches()
            self._reset_model()
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    prefix="quark_mixed_precision_",
                    suffix=".json",
                ) as config_file:
                    json.dump(runtime_qconfig.to_dict(), config_file)
                    config_file.flush()
                    worker_results = self._llm.collective_rpc(
                        "requantize_with_config",
                        args=(
                            config_file.name,
                            None,
                            len(calibration_tokens.sequences),
                            len(calibration_tokens.sequences[0]),
                            calibration_tokens.sequences,
                            calibration_tokens.token_hash,
                            runtime_qconfig_hash,
                        ),
                    )
                if not worker_results or any(result != worker_results[0] for result in worker_results):
                    raise CandidateQuantizationError("vLLM workers returned inconsistent quantization audits.")
                worker_audit = worker_results[0]
                if (
                    worker_audit.get("calibration_token_hash") != calibration_tokens.token_hash
                    or worker_audit.get("runtime_qconfig_hash") != runtime_qconfig_hash
                ):
                    raise CandidateQuantizationError("vLLM worker audit hashes do not match candidate inputs.")
                actual_quantized = tuple(sorted(worker_audit.get("quantized_modules", ())))
                if actual_quantized != expected_quantized:
                    raise CandidateQuantizationError(
                        f"vLLM quantized targets differ; expected={expected_quantized}, actual={actual_quantized}."
                    )
                runtime_audit = RuntimeQConfigAudit(
                    backend="vllm",
                    assignment_hash=candidate.candidate_id,
                    runtime_qconfig_hash=runtime_qconfig_hash,
                    resolved_quantized=expected_quantized,
                    resolved_native=expected_native,
                    calibration_token_hash=calibration_tokens.token_hash,
                    calibrated_sequences=int(worker_audit["calibrated_sequences"]),
                    calibrated_tokens=int(worker_audit["calibrated_tokens"]),
                )
            except CandidateQuantizationError:
                raise
            except Exception as exc:
                # A malformed worker audit is a per-candidate quantization failure, like any other audit mismatch.
                raise CandidateQuantizationError(str(exc)) from exc

            runtime = self._metric_runtime()
            yield AppliedCandidate(
                runtime=runtime, qconfig_hash=qconfig_semantic_hash(qconfig), runtime_audit=runtime_audit
            )
        finally:
            if runtime is not None:
                runtime.release()
            try:
                self._reset_model()
                self._reset_caches()
            except EvaluatorStateError:
                self.close()
                raise

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        llm = getattr(self, "_llm", None)
        if hasattr(self, "_llm"):
            del self._llm
        if llm is not None:
            _shutdown_engine(llm)
            del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = [
    "VllmEvaluator",
    "VllmMetricRuntime",
    "VllmRuntimeConfig",
    "evaluate_manifest_ppl",
    "manifest_prompt_logprobs",
    "validate_vllm_decision_space",
]
