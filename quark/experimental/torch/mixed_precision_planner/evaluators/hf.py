#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import gc
import inspect
import weakref
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import QConfig

from ..candidates import Candidate
from ..data import TokenDataset
from ..decision_space import DecisionSpace
from ..errors import (
    CandidateEvaluationError,
    CandidateQuantizationError,
    EvaluatorStateError,
    EvaluatorUnavailableError,
    PlanSelectionError,
)
from ..fingerprints import model_behavior_fingerprint, model_state_fingerprint
from ..qconfig_builder import _validate_model_binding, audit_qconfig
from .base import (
    EVALUATOR_CAPABILITIES,
    EVALUATOR_PROTOCOL,
    AppliedCandidate,
    EvaluatorCapability,
    EvaluatorDescriptor,
    MetricRuntime,
    ModelFactory,
    RuntimeQConfigAudit,
)


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, Mapping):
        logits = output.get("logits")
    else:
        logits = getattr(output, "logits", None)
    if not isinstance(logits, torch.Tensor):
        raise PlanSelectionError("Model output does not contain a logits tensor.")
    return logits


def _forward_logits(model: nn.Module, sequence: tuple[int, ...], device: torch.device) -> torch.Tensor:
    input_ids = torch.tensor(sequence, dtype=torch.long, device=device).unsqueeze(0)
    model_kwargs: dict[str, Any] = {"input_ids": input_ids}
    forward_parameters = inspect.signature(model.forward).parameters.values()
    if any(
        parameter.name == "use_cache" or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in forward_parameters
    ):
        model_kwargs["use_cache"] = False
    logits = _extract_logits(model(**model_kwargs))
    if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] < input_ids.shape[1]:
        raise PlanSelectionError(
            f"Unexpected logits shape {tuple(logits.shape)} for input shape {tuple(input_ids.shape)}."
        )
    return logits[0, : input_ids.shape[1]]


@torch.inference_mode()
def sequence_logits(model: nn.Module, sequence: tuple[int, ...], device: str | torch.device) -> torch.Tensor:
    """Logits ``[len(sequence), vocab_size]`` of one sequence."""
    model.eval()
    return _forward_logits(model, sequence, torch.device(device))


@torch.inference_mode()
def token_logprobs(
    model: nn.Module,
    sequences: tuple[tuple[int, ...], ...],
    device: str | torch.device,
) -> list[list[float]]:
    """Per sequence, ``log p(token[i] | token[:i])`` for ``i = 1 .. len - 1``."""
    model.eval()
    target_device = torch.device(device)
    result: list[list[float]] = []
    for sequence in sequences:
        logits = _forward_logits(model, sequence, target_device)
        labels = torch.tensor(sequence[1:], dtype=torch.long, device=logits.device)
        values: list[float] = []
        for start in range(0, labels.shape[0], 256):
            end = min(start + 256, labels.shape[0])
            log_probs = F.log_softmax(logits[start:end].float(), dim=-1)
            values.extend(log_probs.gather(1, labels[start:end, None])[:, 0].double().cpu().tolist())
        result.append(values)
        del logits
    return result


def _clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def prepend_model(model: nn.Module, model_factory: ModelFactory) -> ModelFactory:
    """Return a factory that yields ``model`` once, then delegates to ``model_factory``.

    This lets an integrated workflow transfer its profiling model to baseline
    evaluation without keeping a second reference alive while candidates are
    evaluated.
    """
    preloaded_model: nn.Module | None = model

    def factory() -> nn.Module:
        nonlocal preloaded_model
        if preloaded_model is None:
            return model_factory()
        result = preloaded_model
        preloaded_model = None
        return result

    return factory


class HfMetricRuntime:
    """Metric primitives on one in-memory HF model."""

    def __init__(self, model: nn.Module, device: str | torch.device) -> None:
        self._model: nn.Module | None = model
        self._device = device

    def release(self) -> None:
        """Drop the model reference so the evaluator can free it; later calls raise."""
        self._model = None

    def _live_model(self) -> nn.Module:
        if self._model is None:
            raise EvaluatorStateError("The HF metric runtime was used after its baseline or candidate was released.")
        return self._model

    def prompt_logprobs(self, sequences: tuple[tuple[int, ...], ...]) -> list[list[float]]:
        model = self._live_model()
        try:
            return token_logprobs(model, sequences, self._device)
        except Exception as exc:
            raise CandidateEvaluationError(str(exc)) from exc

    def full_vocab_logits(self, sequence: tuple[int, ...]) -> torch.Tensor:
        model = self._live_model()
        try:
            return sequence_logits(model, sequence, self._device)
        except Exception as exc:
            raise CandidateEvaluationError(str(exc)) from exc

    def generate(
        self, prompts: tuple[tuple[int, ...], ...], *, max_new_tokens: int, stop: tuple[str, ...]
    ) -> list[str]:
        raise EvaluatorUnavailableError("The HF evaluator does not support generation; use the vLLM evaluator.")


class FreshModelEvaluator:
    """Reference evaluator that isolates every measurement in a fresh HF model."""

    def __init__(
        self,
        model_factory: ModelFactory,
        decision_space: DecisionSpace,
        expected_model_state_fingerprint: str,
        expected_model_behavior_fingerprint: str,
        *,
        device: str | torch.device,
    ) -> None:
        self._model_factory = model_factory
        self._decision_space = decision_space
        self._expected_model_state_fingerprint = expected_model_state_fingerprint
        self._expected_model_behavior_fingerprint = expected_model_behavior_fingerprint
        self._device = device
        self._model_refs: list[weakref.ReferenceType[nn.Module]] = []
        self._descriptor = EvaluatorDescriptor(
            backend="hf",
            protocol=EVALUATOR_PROTOCOL,
            implementation_version=2,
            runtime_version=torch.__version__,
            options={"device": str(device), "model_isolation": "fresh"},
        )

    @property
    def descriptor(self) -> EvaluatorDescriptor:
        return self._descriptor

    def _fresh_model(self) -> nn.Module:
        model = self._model_factory()
        if not isinstance(model, nn.Module):
            raise PlanSelectionError("model_factory must return torch.nn.Module.")
        if any(reference() is model for reference in self._model_refs):
            raise PlanSelectionError("model_factory reused a model instance.")
        if model_state_fingerprint(model) != self._expected_model_state_fingerprint:
            raise PlanSelectionError("model_factory returned weights that differ from the profiled checkpoint.")
        if model_behavior_fingerprint(model) != self._expected_model_behavior_fingerprint:
            raise PlanSelectionError("model_factory returned behavior that differs from the profiled checkpoint.")
        model.eval()
        self._model_refs.append(weakref.ref(model))
        return model

    @property
    def capabilities(self) -> frozenset[EvaluatorCapability]:
        return EVALUATOR_CAPABILITIES["hf"]

    @contextmanager
    def baseline(self) -> Iterator[MetricRuntime]:
        model: nn.Module | None = None
        runtime: HfMetricRuntime | None = None
        try:
            model = self._fresh_model()
            _validate_model_binding(model, self._decision_space)
            runtime = HfMetricRuntime(model, self._device)
            yield runtime
        finally:
            # The caller may still hold the runtime; drop its model reference so the model is actually freed.
            if runtime is not None:
                runtime.release()
            if model is not None:
                del model
            _clear_memory()

    @contextmanager
    def candidate(
        self,
        decision_space: DecisionSpace,
        candidate: Candidate,
        qconfig: QConfig,
        calibration_tokens: TokenDataset,
    ) -> Iterator[AppliedCandidate]:
        model: nn.Module | None = None
        runtime: HfMetricRuntime | None = None
        try:
            model = self._fresh_model()
            audit = audit_qconfig(model, decision_space, candidate, qconfig)
            if audit.resolved_quantized:
                try:
                    model = ModelQuantizer(qconfig).quantize_model(
                        model,
                        calibration_tokens.to_dataloader(self._device),
                    )
                except Exception as exc:
                    raise CandidateQuantizationError(str(exc)) from exc
            runtime_audit = RuntimeQConfigAudit(
                backend="hf",
                assignment_hash=audit.assignment_hash,
                runtime_qconfig_hash=audit.qconfig_hash,
                resolved_quantized=audit.resolved_quantized,
                resolved_native=audit.resolved_native,
                calibration_token_hash=calibration_tokens.token_hash,
                calibrated_sequences=len(calibration_tokens.sequences),
                calibrated_tokens=sum(len(sequence) for sequence in calibration_tokens.sequences),
            )
            runtime = HfMetricRuntime(model, self._device)
            yield AppliedCandidate(runtime=runtime, qconfig_hash=audit.qconfig_hash, runtime_audit=runtime_audit)
        finally:
            if runtime is not None:
                runtime.release()
            if model is not None:
                del model
            _clear_memory()

    def close(self) -> None:
        _clear_memory()


__all__ = ["FreshModelEvaluator", "HfMetricRuntime", "prepend_model", "sequence_logits", "token_logprobs"]
