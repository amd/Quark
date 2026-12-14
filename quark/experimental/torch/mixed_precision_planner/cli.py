#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any

import torch
from torch import nn

from quark.experimental.cli.base_cli import BaseQuarkCLICommand
from quark.torch.utils.llm.model_preparation import get_model, get_tokenizer

from ._serialization import atomic_write_json
from .api import MixedPrecisionPlanner
from .candidates import Candidates
from .data import (
    PromptDataset,
    TokenDataset,
    fingerprint_tokenizer,
    materialize_calibration_tokens,
    materialize_eval_tokens,
    validate_calibration_tokens,
    validate_token_datasets,
)
from .decision_space import DecisionSpace
from .evaluators.factory import EvaluationRuntimeContext
from .evaluators.hf import prepend_model
from .mixed_precision_plan import MixedPrecisionPlan
from .mixed_precision_strategy import EvaluatorBackend, MixedPrecisionStrategy
from .model_source import ResolvedModelSource, resolve_model_source, validate_writable_paths
from .placement import add_multi_gpu_argument, resolve_multi_gpu
from .plan_selection import materialize_prompt_datasets, validate_prompt_datasets
from .qconfig_builder import qconfig_to_dict
from .sensitivity_methods import SENSITIVITY_METHODS
from .sensitivity_profile import SensitivityProfile

_STAGES = (
    "decision-space",
    "sensitivity-profile",
    "search",
    "select-best-plan",
    "build-qconfig",
    "run",
)


def _plan_prompts(
    strategy: MixedPrecisionStrategy,
    tokenizer: Any,
    tokenizer_id: str,
    output_dir: Path,
) -> dict[str, PromptDataset]:
    """Reuse ``<metric>_prompts.json`` when present and write the missing ones; validated with the plan inputs."""
    cached = {
        path.name.removesuffix("_prompts.json"): PromptDataset.load(path)
        for path in sorted(output_dir.glob("*_prompts.json"))
    }
    prompts = materialize_prompt_datasets(strategy, tokenizer, tokenizer_id, cached)
    for name, dataset in prompts.items():
        if name not in cached:
            dataset.save(output_dir / f"{name}_prompts.json")
    validate_prompt_datasets(strategy, prompts, fingerprint_tokenizer(tokenizer))
    return prompts


class MixedPrecisionPlannerCLI(BaseQuarkCLICommand):
    """Quark CLI adapter for the experimental mixed-precision planner."""

    @staticmethod
    def register_subcommand(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("stage", choices=_STAGES)
        parser.add_argument("--strategy", type=Path, required=True)
        parser.add_argument("--model-dir")
        parser.add_argument("--model-revision")
        parser.add_argument("--device", default="cuda")
        add_multi_gpu_argument(parser)
        parser.add_argument("--trust-remote-code", action="store_true")
        parser.add_argument("--output-dir", type=Path)
        parser.add_argument("--decision-space", type=Path)
        parser.add_argument("--sensitivity-profile", type=Path)
        parser.add_argument("--candidates", type=Path)
        parser.add_argument("--calibration-tokens", type=Path)
        parser.add_argument("--eval-tokens", type=Path)
        parser.add_argument("--plan", type=Path)
        parser.add_argument("--qconfig", type=Path)
        parser.add_argument("--tensor-parallel-size", type=int, default=1)
        parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
        parser.add_argument("--max-model-len", type=int, default=4096)

    def _require_model_dir(self) -> str:
        model_dir = self.args.model_dir
        if not isinstance(model_dir, str) or not model_dir:
            raise ValueError(f"--model-dir is required for stage {self.args.stage!r}.")
        return model_dir

    def _multi_gpu(self) -> str | None:
        return resolve_multi_gpu(self.args.multi_gpu, self.args.device)

    def _load_model(self) -> nn.Module:
        model, _ = get_model(
            ckpt_path=self._resolve_model_source().resolved_path,
            data_type="auto",
            device=self.args.device,
            multi_gpu=self._multi_gpu(),
            multi_device=False,
            attn_implementation="eager",
            trust_remote_code=self.args.trust_remote_code,
        )
        return model

    def _resolve_model_source(self) -> ResolvedModelSource:
        resolved = getattr(self, "_resolved_source", None)
        if resolved is None:
            resolved = resolve_model_source(self._require_model_dir(), self.args.model_revision)
            self._resolved_source = resolved
        return resolved

    def _profile_calibration_tokens(
        self,
        strategy: MixedPrecisionStrategy,
        model_type: str,
        path: Path,
    ) -> TokenDataset | None:
        """Load or materialize calibration tokens, only when the sensitivity method needs them."""
        if not SENSITIVITY_METHODS[strategy.sensitivity_profile.method].requires_calibration:
            return None
        model_source = self._resolve_model_source()
        tokenizer = get_tokenizer(
            model_source.resolved_path,
            model_type=model_type,
            trust_remote_code=self.args.trust_remote_code,
        )
        if path.exists():
            calibration_tokens = TokenDataset.load(path)
        else:
            calibration_tokens = materialize_calibration_tokens(tokenizer, model_source.requested, strategy)
            calibration_tokens.save(path)
        validate_calibration_tokens(
            calibration_tokens, strategy, tokenizer_fingerprint=fingerprint_tokenizer(tokenizer)
        )
        return calibration_tokens

    def run(self) -> None:
        strategy = MixedPrecisionStrategy.load(self.args.strategy)
        planner = MixedPrecisionPlanner(strategy)
        model_source = self._resolve_model_source() if self.args.stage != "search" else None
        output_dir = self.args.output_dir or Path(strategy.output.dir)
        paths = {
            "decision_space": self.args.decision_space or output_dir / "decision_space.json",
            "sensitivity_profile": self.args.sensitivity_profile or output_dir / "sensitivity_profile.json",
            "candidates": self.args.candidates or output_dir / "candidates.json",
            "calibration_tokens": self.args.calibration_tokens or output_dir / "calibration_tokens.json",
            "eval_tokens": self.args.eval_tokens or output_dir / "eval_tokens.json",
            "plan": self.args.plan or output_dir / "mixed_precision_plan.json",
            "qconfig": self.args.qconfig or output_dir / "qconfig.json",
        }
        writable_keys = {
            "decision-space": ("decision_space",),
            "sensitivity-profile": ("sensitivity_profile", "calibration_tokens"),
            "search": ("candidates",),
            "select-best-plan": ("calibration_tokens", "eval_tokens", "plan"),
            "build-qconfig": ("qconfig",),
            "run": tuple(paths),
        }
        if model_source is not None:
            writable_paths = [output_dir, *(paths[key] for key in writable_keys[self.args.stage])]
            validate_writable_paths(model_source, writable_paths)
        output_dir.mkdir(parents=True, exist_ok=True)

        if self.args.stage == "decision-space":
            planner.decision_space(self._load_model()).save(paths["decision_space"])
            return
        if self.args.stage == "sensitivity-profile":
            space = DecisionSpace.load(paths["decision_space"])
            calibration_tokens = self._profile_calibration_tokens(
                strategy, space.payload.model_type, paths["calibration_tokens"]
            )
            planner.sensitivity_profile(self._load_model(), space, calibration_tokens).save(
                paths["sensitivity_profile"]
            )
            return
        if self.args.stage == "search":
            space = DecisionSpace.load(paths["decision_space"])
            profile = SensitivityProfile.load(paths["sensitivity_profile"])
            planner.search(space, profile).save(paths["candidates"])
            return

        assert model_source is not None
        model_dir = model_source.resolved_path
        run_model = None
        if self.args.stage == "run":
            run_model = self._load_model()
            space = planner.decision_space(run_model)
            space.save(paths["decision_space"])
        else:
            space = DecisionSpace.load(paths["decision_space"])
        if self.args.stage == "build-qconfig":
            plan = MixedPrecisionPlan.load(paths["plan"])
            qconfig = planner.build_qconfig(self._load_model(), space, plan)
            atomic_write_json(paths["qconfig"], qconfig_to_dict(qconfig))
            return
        tokenizer = get_tokenizer(
            model_dir,
            model_type=space.payload.model_type,
            trust_remote_code=self.args.trust_remote_code,
        )

        if paths["calibration_tokens"].exists():
            calibration_tokens = TokenDataset.load(paths["calibration_tokens"])
        else:
            calibration_tokens = materialize_calibration_tokens(tokenizer, model_source.requested, strategy)
            calibration_tokens.save(paths["calibration_tokens"])
        if paths["eval_tokens"].exists():
            eval_tokens = TokenDataset.load(paths["eval_tokens"])
        else:
            eval_tokens = materialize_eval_tokens(tokenizer, model_source.requested, strategy)
            eval_tokens.save(paths["eval_tokens"])
        current_tokenizer_fingerprint = fingerprint_tokenizer(tokenizer)
        validate_token_datasets(
            calibration_tokens,
            eval_tokens,
            strategy,
            tokenizer_fingerprint=current_tokenizer_fingerprint,
        )
        prompts = _plan_prompts(strategy, tokenizer, model_source.requested, output_dir)

        model_factory = self._load_model
        if self.args.stage == "select-best-plan":
            candidates = Candidates.load(paths["candidates"])
            runtime = EvaluationRuntimeContext(
                model_source=model_dir,
                device=self.args.device,
                model_revision=model_source.commit_hash,
                trust_remote_code=self.args.trust_remote_code,
                multi_gpu=self._multi_gpu(),
                tensor_parallel_size=self.args.tensor_parallel_size,
                gpu_memory_utilization=self.args.gpu_memory_utilization,
                max_model_len=self.args.max_model_len,
                model_factory=(
                    model_factory if strategy.plan_selection.evaluator.backend is EvaluatorBackend.HF else None
                ),
            )
            planner.select_best_plan_with_runtime(
                runtime,
                space,
                candidates,
                calibration_tokens,
                eval_tokens,
                prompts,
            ).save(paths["plan"])
            return
        assert run_model is not None
        profile = planner.sensitivity_profile(run_model, space, calibration_tokens)
        profile.save(paths["sensitivity_profile"])
        candidates = planner.search(space, profile)
        candidates.save(paths["candidates"])
        selection_model_factory = (
            prepend_model(run_model, model_factory)
            if strategy.plan_selection.evaluator.backend is EvaluatorBackend.HF
            else None
        )
        run_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        runtime = EvaluationRuntimeContext(
            model_source=model_dir,
            device=self.args.device,
            model_revision=model_source.commit_hash,
            trust_remote_code=self.args.trust_remote_code,
            multi_gpu=self._multi_gpu(),
            tensor_parallel_size=self.args.tensor_parallel_size,
            gpu_memory_utilization=self.args.gpu_memory_utilization,
            max_model_len=self.args.max_model_len,
            model_factory=selection_model_factory,
        )
        plan = planner.select_best_plan_with_runtime(
            runtime,
            space,
            candidates,
            calibration_tokens,
            eval_tokens,
            prompts,
        )
        plan.save(paths["plan"])
        qconfig = planner.build_qconfig_from_plan(space, plan)
        atomic_write_json(paths["qconfig"], qconfig_to_dict(qconfig))


__all__ = ["MixedPrecisionPlannerCLI"]
