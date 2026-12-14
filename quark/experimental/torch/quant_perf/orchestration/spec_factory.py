#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Construct the immutable run specification from parsed CLI arguments."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from quark.experimental.torch.mix_precision import get_hardware_info
from quark.experimental.torch.quant_perf import config
from quark.experimental.torch.quant_perf.session.spec import Checkpoint, Spec


def _resolve_performance_options(args: argparse.Namespace, saved: dict[str, Any]) -> tuple[str, float | None]:
    mode = args.performance_mode
    target_gain = args.target_gain

    if mode is None and target_gain is None and not args.retry_perfopt and not args.skip_quantization:
        mode = saved.get("performance_mode")
    if target_gain is None and mode not in {"off", "measure"}:
        target_gain = saved.get("target_gain")

    if args.skip_quantization:
        # The input checkpoint is the 1.0x baseline; Spec rejects other modes.
        mode = mode or "optimize"
        if mode == "optimize" and target_gain is None:
            target_gain = 1.01
    if target_gain is not None and mode not in {None, "optimize"}:
        raise ValueError("--target-gain requires --performance-mode optimize")
    if args.retry_perfopt and mode in {"off", "measure"}:
        raise ValueError("--retry-perfopt requires --performance-mode optimize")
    if mode is None:
        mode = "optimize" if target_gain is not None or args.retry_perfopt else "off"
    return mode, target_gain


def build_spec_from_args(args: argparse.Namespace) -> Spec:
    gpu_arch = get_hardware_info(args.gpu_type).roofline_gpu_type.upper()
    session_dir = str(Path(args.session_dir or Path("runs") / time.strftime("%Y%m%d-%H%M%S")).resolve())
    # Restore omitted route and policy before Spec validation: older Atom searches used
    # op_roofline, and persisted numeric targets must not become automatic.
    checkpoint = Checkpoint.load(Path(session_dir)) if args.session_dir else None
    saved = (checkpoint.state.get("run_spec") or {}) if checkpoint else {}
    performance_mode, target_gain = _resolve_performance_options(args, saved)
    roofline_method = getattr(args, "roofline_method", None)
    if roofline_method is None and saved:
        roofline_method = saved.get("roofline_method", "op_roofline")
    return Spec(
        model_dir=args.model_dir,
        base_model=args.base_model or args.model_dir,
        framework=args.framework,
        gpu_type=args.gpu_type,
        gpu_arch=gpu_arch,
        isl=args.isl,
        osl=args.osl,
        quant_strategy=args.quant_strategy or saved.get("quant_strategy"),
        skip_quantization=args.skip_quantization or saved.get("skip_quantization", False),
        kernel_fusion=getattr(args, "kernel_fusion", False),
        fusion_skill_dir=getattr(args, "fusion_skill_dir", ""),
        fusion_context_dir=getattr(args, "fusion_context_dir", ""),
        fusion_max_repair_rounds=getattr(args, "fusion_max_repair_rounds", 5),
        fusion_max_turns=getattr(args, "fusion_max_turns", 32),
        fusion_max_delivery_retries=getattr(args, "fusion_max_delivery_retries", 2),
        fusion_max_candidates=getattr(args, "fusion_max_candidates", 3),
        fusion_aa_max_absolute_difference=getattr(args, "fusion_aa_max_absolute_difference", 0.01),
        fusion_max_absolute_accuracy_drop=getattr(args, "fusion_max_absolute_accuracy_drop", 0.005),
        quantize_only=args.quantize_only,
        accuracy_gap=args.accuracy_gap,
        performance_mode=performance_mode,
        target_gain=target_gain,
        kv_cache_scheme=args.kv_cache_scheme,
        exclude_layers=args.exclude_layers,
        file2file_export=getattr(args, "file2file_export", False),
        day0_support=bool(getattr(args, "day0_support", False)),
        roofline_method=roofline_method,
        max_search_candidates=args.max_search_candidates,
        initial_search_config=getattr(args, "initial_search_config", None),
        search_timeout_s=args.search_timeout,
        search_gpu_memory_utilization=getattr(args, "search_gpu_memory_utilization", None),
        baseline_floor=args.baseline_floor,
        fix_base_framework=args.fix_base_framework,
        recheck_baseline=args.recheck_baseline,
        retry_accuracy_gate=args.retry_accuracy_gate,
        retry_perfopt=args.retry_perfopt,
        retry_compatibility=getattr(args, "retry_compatibility", False),
        **({"layer_precision_candidates": args.layer_precision_candidates} if args.layer_precision_candidates else {}),
        **(
            {"kv_cache_precision_candidates": args.kv_cache_precision_candidates}
            if args.kv_cache_precision_candidates
            else {}
        ),
        search_gsm8k_num_samples=getattr(args, "search_gsm8k_num_samples", None),
        gsm8k_num_samples=args.gsm8k_num_samples,
        vllm_extra_args=args.vllm_extra_args,
        hf_trust_remote_code=getattr(args, "hf_trust_remote_code", True),
        server_extra_args=args.server_extra_args,
        search_moe_backend=args.search_moe_backend,
        inference_moe_backend=args.inference_moe_backend,
        mxfp4_moe_backend=args.mxfp4_moe_backend,
        mxfp4_gemm_backend=args.mxfp4_gemm_backend,
        w4a8_gemm_backend=args.w4a8_gemm_backend,
        aiter_config_fmoe=args.aiter_config_fmoe,
        eval_discovery=args.eval_discovery,
        eval_allow_llm=not args.eval_no_llm,
        eval_task=args.eval_task,
        eval_num_fewshot=args.eval_num_fewshot,
        eval_prompting_strategy=args.eval_prompting_strategy,
        eval_thinking_mode=args.eval_thinking_mode,
        eval_max_gen_toks=args.eval_max_gen_toks,
        calib_dataset=args.calib_dataset,
        num_calib_data=args.num_calib_data,
        calib_seqlen=args.calib_seqlen,
        top_kernels=args.top_kernels,
        bottleneck_mode=args.bottleneck_mode,
        tracelens_gpu_arch_json=(
            str(Path(args.tracelens_gpu_arch_json).resolve()) if args.tracelens_gpu_arch_json else ""
        ),
        keep_floor=args.keep_floor,
        framework_repo=args.framework_repo,
        kernel_repo=args.kernel_repo,
        workspace_source=args.workspace_source,
        bench_concurrency=args.bench_concurrency,
        geak_direction_budget=args.geak_direction_budget,
        geak_timeout_s=args.geak_timeout,
        geak_mode=args.geak_mode,
        geak_e2e_timeout_s=args.geak_e2e_timeout,
        geak_model=args.geak_model or config.geak_model(),
        kernel_optimizer=args.kernel_optimizer or ("claude" if args.geak_mode == "kernel" else "geak"),
        kernel_optimizer_model=args.kernel_optimizer_model or config.kernel_optimizer_model(),
        gpu_id=args.gpu_id,
        server_port=args.server_port,
        arch_fingerprint="",
        session_dir=session_dir,
    )


def resolved_config_summary(spec: Spec) -> dict[str, object]:
    """Return the user-facing choices that materially affect a run."""
    from quark.experimental.torch.quant_perf.runtime.inference import get_backend

    return {
        "model": spec.model_dir,
        "base_model": spec.base_model,
        "framework": spec.framework,
        "gpu": {
            "type": spec.gpu_type,
            "first_device": spec.gpu_id,
            "tensor_parallel_size": spec.tp,
        },
        "workload": {
            "input_tokens": spec.isl,
            "output_tokens": spec.osl,
            "benchmark_concurrency": spec.bench_concurrency,
        },
        "quantization": {
            "exclude_layers": spec.exclude_layers,
            "roofline_method": spec.roofline_method,
            "path": (
                "input_checkpoint"
                if spec.skip_quantization
                else "direct_ptq"
                if spec.quant_strategy
                else "mixed_precision_search"
            ),
            "skipped": spec.skip_quantization,
            "strategy": spec.quant_strategy,
            "layer_precision_candidates": spec.layer_precision_candidates or "auto",
            "kv_cache_precision_candidates": spec.kv_cache_precision_candidates,
            "max_search_candidates": spec.max_search_candidates,
            "initial_search_config": spec.initial_search_config,
            "search_timeout_s": spec.search_timeout_s,
            "search_gpu_memory_utilization_override": spec.search_gpu_memory_utilization,
            "search_moe_backend": spec.effective_search_moe_backend,
            "hf_trust_remote_code": spec.hf_trust_remote_code,
        },
        "evaluation": {
            "search_gsm8k_num_samples": spec.effective_search_gsm8k_num_samples,
            "accuracy_gsm8k_num_samples": spec.gsm8k_num_samples,
            "accuracy_gap": spec.accuracy_gap,
            **get_backend(spec.framework).describe(spec),
        },
        "optimization": {
            "performance_mode": spec.effective_performance_mode,
            "target_gain": spec.target_gain,
            "geak_mode": spec.geak_mode,
            "kernel_optimizer": spec.kernel_optimizer,
            "kernel_optimizer_model": (
                spec.kernel_optimizer_model if spec.kernel_optimizer == "claude" else spec.geak_model
            ),
            "geak_direction_budget": spec.geak_direction_budget,
            "workspace_source": spec.workspace_source,
            "tracelens_gpu_arch_json": spec.tracelens_gpu_arch_json or None,
        },
        "session_dir": spec.session_dir,
    }


def print_resolved_config(spec: Spec) -> None:
    print("[Quark Quant-Perf] Resolved configuration:", file=sys.stderr)
    print(json.dumps(resolved_config_summary(spec), indent=2), file=sys.stderr)
