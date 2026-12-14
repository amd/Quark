#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import argparse
import copy
import gc
from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn

from quark.experimental.torch.mixed_precision_planner import (
    DecisionSpace,
    EvaluationRuntimeContext,
    MetricResult,
    MixedPrecisionPlan,
    MixedPrecisionPlanner,
    MixedPrecisionStrategy,
    TokenDataset,
    materialize_calibration_tokens,
    materialize_eval_tokens,
    materialize_prompt_datasets,
    resolve_model_source,
    validate_writable_paths,
)
from quark.experimental.torch.mixed_precision_planner._serialization import atomic_write_json
from quark.experimental.torch.mixed_precision_planner.evaluators.hf import HfMetricRuntime, prepend_model
from quark.experimental.torch.mixed_precision_planner.mixed_precision_strategy import (
    EvaluatorBackend,
    QualityMetricName,
)
from quark.experimental.torch.mixed_precision_planner.placement import add_multi_gpu_argument, resolve_multi_gpu
from quark.experimental.torch.mixed_precision_planner.qconfig_builder import qconfig_semantic_hash, qconfig_to_dict
from quark.experimental.torch.mixed_precision_planner.quality_metrics import PplMetric, measure_ppl
from quark.experimental.torch.mixed_precision_planner.sensitivity_methods import SENSITIVITY_METHODS
from quark.torch import ModelQuantizer, export_safetensors, import_model_from_safetensors
from quark.torch.quantization.config.config import QConfig
from quark.torch.utils.llm.model_preparation import get_model, get_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Quark Torch mixed-precision planner with Qwen3.")
    parser.add_argument("--model-dir", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--model-revision")
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    add_multi_gpu_argument(parser)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--export", action="store_true", help="Quantize and export the selected Plan for deployment.")
    parser.add_argument(
        "--verify-reload",
        action="store_true",
        help="With --export, reload the export and compare its HF PPL with the source model.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--max-model-len", type=int, default=4096)
    args = parser.parse_args()
    if args.verify_reload and not args.export:
        parser.error("--verify-reload requires --export.")
    return args


def _clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    strategy = MixedPrecisionStrategy.load(args.strategy)
    model_source = resolve_model_source(args.model_dir, args.model_revision)
    output_dir = args.output_dir or Path(strategy.output.dir)
    validate_writable_paths(model_source, (output_dir,))
    output_dir.mkdir(parents=True, exist_ok=True)
    planner = MixedPrecisionPlanner(strategy)
    multi_gpu = resolve_multi_gpu(args.multi_gpu, args.device)

    def model_factory() -> nn.Module:
        model, _ = get_model(
            ckpt_path=model_source.resolved_path,
            data_type="auto",
            device=args.device,
            multi_gpu=multi_gpu,
            multi_device=False,
            attn_implementation="eager",
            trust_remote_code=args.trust_remote_code,
        )
        return model

    # Profiling and search: build the Decision Space, score sensitivity, and generate Top-K candidates.
    profile_model = model_factory()
    try:
        decision_space = planner.decision_space(profile_model)
        if args.export and decision_space.payload.model_type == "minimax_m3_vl":
            raise SystemExit(
                "Quark's safetensors export does not produce a vLLM-loadable MiniMax-M3 yet; "
                "use minimax_m3/run_minimax_m3_planner.py, which also writes the vLLM checkpoint."
            )

        # Freeze calibration and evaluation inputs; data-driven sensitivity methods profile on the same tokens.
        tokenizer = get_tokenizer(
            model_source.resolved_path,
            model_type=decision_space.payload.model_type,
            trust_remote_code=args.trust_remote_code,
        )
        calibration_tokens = materialize_calibration_tokens(tokenizer, model_source.requested, strategy)
        eval_tokens = materialize_eval_tokens(tokenizer, model_source.requested, strategy)
        profile_tokens = (
            calibration_tokens
            if SENSITIVITY_METHODS[strategy.sensitivity_profile.method].requires_calibration
            else None
        )
        sensitivity_profile = planner.sensitivity_profile(profile_model, decision_space, profile_tokens)
        candidates = planner.search(decision_space, sensitivity_profile)
        prompts = materialize_prompt_datasets(strategy, tokenizer, model_source.requested)
        selection_model_factory = (
            prepend_model(profile_model, model_factory)
            if strategy.plan_selection.evaluator.backend is EvaluatorBackend.HF
            else None
        )
    finally:
        del profile_model
        _clear_memory()

    # Plan selection: evaluate the baseline and candidates, then choose the best valid assignment.
    runtime = EvaluationRuntimeContext(
        model_source=model_source.resolved_path,
        device=args.device,
        model_revision=model_source.commit_hash,
        trust_remote_code=args.trust_remote_code,
        multi_gpu=multi_gpu,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        model_factory=selection_model_factory,
    )
    plan = planner.select_best_plan_with_runtime(
        runtime,
        decision_space,
        candidates,
        calibration_tokens,
        eval_tokens,
        prompts,
    )

    # Rebuild the already-audited selected assignment without loading another model.
    qconfig = planner.build_qconfig_from_plan(decision_space, plan)

    # Persist outputs in workflow order.
    decision_space.save(output_dir / "decision_space.json")
    sensitivity_profile.save(output_dir / "sensitivity_profile.json")
    candidates.save(output_dir / "candidates.json")
    calibration_tokens.save(output_dir / "calibration_tokens.json")
    eval_tokens.save(output_dir / "eval_tokens.json")
    for name, prompt_dataset in prompts.items():
        prompt_dataset.save(output_dir / f"{name}_prompts.json")
    plan.save(output_dir / "mixed_precision_plan.json")
    atomic_write_json(output_dir / "qconfig.json", qconfig_to_dict(qconfig))

    # The planner ends at qconfig.json; quantize and export the selected assignment for deployment.
    if args.export:
        quantize_and_export(
            model_factory,
            planner,
            decision_space,
            plan,
            calibration_tokens,
            eval_tokens,
            output_dir / "exported_model",
            args,
        )


def quantize_and_export(
    model_factory: Callable[[], nn.Module],
    planner: MixedPrecisionPlanner,
    decision_space: DecisionSpace,
    plan: MixedPrecisionPlan,
    calibration_tokens: TokenDataset,
    eval_tokens: TokenDataset,
    export_dir: Path,
    args: argparse.Namespace,
) -> None:
    """Quantize the selected assignment with Quark, export it, and optionally verify a reload."""
    model = model_factory()
    try:
        # Audit the QConfig against the model that is quantized: same weights and config as profiled, same recipe
        # as evaluated.
        qconfig = planner.build_qconfig(model, decision_space, plan)
        source_ppl = measure_ppl(HfMetricRuntime(model, args.device), eval_tokens) if args.verify_reload else None
        quantizer = ModelQuantizer(qconfig)
        model = quantizer.quantize_model(model, calibration_tokens.to_dataloader(args.device))
        model = quantizer.freeze(model)
        export_safetensors(
            model=model,
            output_dir=export_dir,
            custom_mode="quark",
            weight_format="real_quantized",
            pack_method="reorder",
        )
    finally:
        del model
        _clear_memory()
    if source_ppl is not None:
        verify_reload(export_dir, qconfig, plan, eval_tokens, source_ppl, args)


def verify_reload(
    export_dir: Path,
    qconfig: QConfig,
    plan: MixedPrecisionPlan,
    eval_tokens: TokenDataset,
    source_ppl: MetricResult,
    args: argparse.Namespace,
) -> None:
    """Reload the export from disk and compare its HF PPL with the source model's.

    The reloaded model is rebuilt from the safetensors alone (``model=None``), so a serialization problem shows
    up as a QConfig mismatch, unresolved ``meta`` tensors, or a PPL beyond the Plan's ``ppl`` gate.
    """
    model = import_model_from_safetensors(
        model=None,
        model_dir=str(export_dir),
        multi_device=False,
        trust_remote_code=args.trust_remote_code,
        attn_implementation="eager",
        device=args.device,
        multi_gpu=resolve_multi_gpu(args.multi_gpu, args.device) is not None,
    )
    try:
        # The export's config.json is Quark's own QConfig.to_dict, which does not carry sync_moe_expert_input_amax: a
        # calibration setting whose synced scales are already in the exported weights. Compare without it.
        expected = copy.copy(qconfig)
        expected.sync_moe_expert_input_amax = False
        if qconfig_semantic_hash(model.quant_config) != qconfig_semantic_hash(expected):
            raise SystemExit("The reloaded export has a different QConfig than the selected Plan.")
        meta = [name for name, tensor in (*model.named_parameters(), *model.named_buffers()) if tensor.is_meta]
        if meta:
            raise SystemExit(f"The reloaded export has unresolved meta tensors: {meta[:5]}.")
        reloaded_ppl = measure_ppl(HfMetricRuntime(model, args.device), eval_tokens)
    finally:
        del model
        _clear_memory()
    degradation = PplMetric.degradation(source_ppl, reloaded_ppl)
    print(f"Source PPL {source_ppl.value:.4f}, reloaded export PPL {reloaded_ppl.value:.4f} ({degradation:+.4%}).")
    gate = plan.payload.gate(QualityMetricName.PPL)
    if gate is not None and degradation > gate.max_degradation:
        raise SystemExit(f"Reloaded export PPL degradation {degradation:.4%} exceeds the Plan's ppl gate.")


if __name__ == "__main__":
    main()
