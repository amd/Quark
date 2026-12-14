#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Run the mixed precision planner on MiniMax-M3 in one process and write a vLLM-loadable checkpoint.

A MiniMax-M3-specific variant of ``../run_planner.py`` for quick, reproducible support:

1. Freeze the calibration and eval tokens (the ``output_fisher`` sensitivity method profiles on the calibration ones).
2. Load the HF model once: Decision Space, Sensitivity Profile and Search.
3. Free it and select the Plan with the vLLM evaluator (fake-quantized, tensor parallel).
4. Write the selected assignment as a vLLM-loadable checkpoint (``write_minimax_m3_vllm_checkpoint``).

``../run_planner.py`` loads the HF model a second time before plan selection, to fingerprint the checkpoint that vLLM
will read. For MiniMax-M3 (~200 GiB per GPU over 4 GPUs) that second in-process load is not robust. Here the model
was loaded from the same resolved checkpoint directory earlier in this process, so the fingerprints recorded in
the profile already identify it, and the vLLM evaluator is built from them directly.

Every artifact, the eval tokens, and ``run_info.json`` (versions, arguments, stage timings) go to ``--output-dir``.
Score the checkpoint afterwards, in its own process, with ``score_vllm_checkpoint.py``.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from write_minimax_m3_vllm_checkpoint import MODEL_TYPE, write_minimax_m3_vllm_checkpoint

from quark.experimental.torch.mixed_precision_planner import (
    MixedPrecisionPlanner,
    MixedPrecisionStrategy,
    materialize_calibration_tokens,
    materialize_eval_tokens,
    materialize_prompt_datasets,
    resolve_model_source,
    validate_writable_paths,
)
from quark.experimental.torch.mixed_precision_planner._serialization import atomic_write_json
from quark.experimental.torch.mixed_precision_planner.evaluators.vllm import (
    VllmEvaluator,
    VllmRuntimeConfig,
    validate_vllm_decision_space,
    validate_vllm_tensor_parallel,
)
from quark.experimental.torch.mixed_precision_planner.mixed_precision_strategy import EvaluatorBackend
from quark.experimental.torch.mixed_precision_planner.placement import add_multi_gpu_argument, resolve_multi_gpu
from quark.experimental.torch.mixed_precision_planner.qconfig_builder import qconfig_to_dict
from quark.torch.utils.llm.model_preparation import get_model, get_tokenizer

DEFAULT_STRATEGY = Path(__file__).with_name("strategy.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-dir", required=True, help="MiniMax-M3 checkpoint directory or Hub id.")
    parser.add_argument("--model-revision")
    parser.add_argument("--strategy", type=Path, default=DEFAULT_STRATEGY)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    add_multi_gpu_argument(parser)
    parser.add_argument("--tensor-parallel-size", type=int, default=4)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--skip-checkpoint", action="store_true", help="Stop after the Plan and qconfig.json.")
    return parser.parse_args()


class Stages:
    """Print and record stage timings."""

    def __init__(self) -> None:
        self.timings: dict[str, float] = {}
        self._name: str | None = None
        self._start = 0.0

    def start(self, name: str) -> None:
        self._name, self._start = name, time.time()
        print(f"[{time.strftime('%H:%M:%S')}] STAGE {name} start", flush=True)

    def end(self, detail: str = "") -> None:
        assert self._name is not None
        elapsed = time.time() - self._start
        self.timings[self._name] = round(elapsed, 1)
        print(f"[{time.strftime('%H:%M:%S')}] STAGE {self._name} done in {elapsed / 60:.1f} min {detail}", flush=True)


def _clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _versions() -> dict[str, Any]:
    import quark

    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "quark": quark.__version__,
        "quark_path": str(Path(quark.__file__).parent),
    }
    for package in ("torch", "transformers", "vllm"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    repo = Path(__file__).resolve().parents[5]
    try:
        versions["quark_git_commit"] = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        versions["quark_git_dirty"] = bool(
            subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        versions["quark_git_commit"] = None
    if torch.cuda.is_available():
        versions["gpus"] = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    return versions


def main() -> None:
    args = parse_args()
    strategy = MixedPrecisionStrategy.load(args.strategy)
    if strategy.plan_selection.evaluator.backend is not EvaluatorBackend.VLLM:
        raise SystemExit("This script selects the Plan with the vLLM evaluator; set plan_selection.evaluator to vllm.")
    model_source = resolve_model_source(args.model_dir, args.model_revision)
    output_dir: Path = args.output_dir
    validate_writable_paths(model_source, [output_dir])
    output_dir.mkdir(parents=True, exist_ok=True)
    required_length = max(strategy.calibration.max_length, strategy.plan_selection.eval_tokens.max_length)
    if args.max_model_len <= required_length:
        raise SystemExit(f"--max-model-len must exceed {required_length}, the longest token sequence.")
    planner = MixedPrecisionPlanner(strategy)
    stages = Stages()
    run_info: dict[str, Any] = {
        "arguments": {key: str(value) for key, value in vars(args).items()},
        "model_source": model_source.to_dict(),
        "versions": _versions(),
    }

    # 1. Freeze the inputs first: data-driven sensitivity methods (output_fisher) profile on the calibration tokens.
    stages.start("eval_inputs")
    tokenizer = get_tokenizer(model_source.resolved_path, model_type=MODEL_TYPE, trust_remote_code=False)
    calibration_tokens = materialize_calibration_tokens(tokenizer, model_source.requested, strategy)
    eval_tokens = materialize_eval_tokens(tokenizer, model_source.requested, strategy)
    prompts = materialize_prompt_datasets(strategy, tokenizer, model_source.requested)
    calibration_tokens.save(output_dir / "calibration_tokens.json")
    eval_tokens.save(output_dir / "eval_tokens.json")
    for name, dataset in prompts.items():
        dataset.save(output_dir / f"{name}_prompts.json")
    stages.end()

    # 2. One HF load: Decision Space, Sensitivity Profile and Search.
    stages.start("load_hf_model")
    model, _ = get_model(
        ckpt_path=model_source.resolved_path,
        data_type="auto",
        device=args.device,
        multi_gpu=resolve_multi_gpu(args.multi_gpu, args.device),
        multi_device=False,
        attn_implementation="eager",
        trust_remote_code=False,
    )
    stages.end()
    try:
        stages.start("decision_space")
        decision_space = planner.decision_space(model)
        if decision_space.payload.model_type != MODEL_TYPE:
            raise SystemExit(f"Expected a {MODEL_TYPE} checkpoint, got {decision_space.payload.model_type}.")
        decision_space.save(output_dir / "decision_space.json")
        stages.end(f"({len(decision_space.payload.decision_units)} Decision Units)")

        stages.start("sensitivity_profile")
        # Methods that need no data ignore the tokens.
        profile = planner.sensitivity_profile(model, decision_space, calibration_tokens)
        profile.save(output_dir / "sensitivity_profile.json")
        stages.end()
    finally:
        del model
        _clear_memory()

    stages.start("search")
    candidates = planner.search(decision_space, profile)
    candidates.save(output_dir / "candidates.json")
    stages.end(f"({len(candidates.payload.candidates)} candidates)")

    # 3. Plan selection in vLLM. The profile's fingerprints come from the model loaded above from the same resolved
    # checkpoint directory, so the evaluator is built from them without loading the HF model again.
    stages.start("select_best_plan")
    validate_vllm_decision_space(decision_space)
    validate_vllm_tensor_parallel(decision_space, args.tensor_parallel_size, candidates.payload.candidates)
    evaluator = VllmEvaluator(
        VllmRuntimeConfig(
            model=model_source.resolved_path,
            expected_model_state_fingerprint=candidates.payload.model_state_fingerprint,
            expected_model_behavior_fingerprint=candidates.payload.model_behavior_fingerprint,
            model_revision=model_source.commit_hash,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
        ),
        decision_space,
    )
    plan = planner.select_best_plan_with_evaluator(
        evaluator, decision_space, candidates, calibration_tokens, eval_tokens, prompts
    )
    plan.save(output_dir / "mixed_precision_plan.json")
    qconfig = planner.build_qconfig_from_plan(decision_space, plan)
    atomic_write_json(output_dir / "qconfig.json", qconfig_to_dict(qconfig))
    selected = next(
        evaluation
        for evaluation in plan.payload.evaluations
        if evaluation.candidate_id == plan.payload.selected_candidate.candidate_id
    )
    run_info["plan"] = {
        "baseline": [result.to_dict() for result in plan.payload.baseline],
        "selected_metrics": [result.to_dict() for result in selected.metrics or ()],
        "selected_degradations": selected.degradations,
        "selected_effective_bits": plan.payload.selected_candidate.total_bits / candidates.payload.budget_param_count,
    }
    stages.end(f"(degradations {selected.degradations})")

    # 4. vLLM-loadable checkpoint of the selected assignment.
    if not args.skip_checkpoint:
        stages.start("write_vllm_checkpoint")
        checkpoint = write_minimax_m3_vllm_checkpoint(
            Path(model_source.resolved_path), plan, output_dir / "vllm_checkpoint", device=args.device
        )
        run_info["vllm_checkpoint"] = str(checkpoint)
        stages.end()

    run_info["stage_seconds"] = stages.timings
    atomic_write_json(output_dir / "run_info.json", run_info)
    print(f"Done. Artifacts and run_info.json in {output_dir}.", flush=True)


if __name__ == "__main__":
    main()
