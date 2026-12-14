#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Small, version-controlled operator-to-source rules for stable call seams."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SourceRule:
    kernel_pattern: str
    relative_source: str
    source_symbol: str
    repo_role: str = ""
    builder_symbol: str = ""
    build_module: str = ""
    relative_launcher: str = ""
    # Tracked sources holding the kernel body when ``relative_source`` only wraps them; a
    # patch that edits one of them modifies the kernel.
    relative_companions: tuple[str, ...] = ()
    live_call_seam: str = ""
    compiler: str = ""
    parent_op_pattern: str = ""
    context_pattern: str = ""
    label: str = ""

    def matches(
        self,
        kernel_names: list[str],
        parent_ops: list[str],
        context_tags: tuple[str, ...] = (),
    ) -> bool:
        if not any(re.search(self.kernel_pattern, name) for name in kernel_names):
            return False
        if not self.parent_op_pattern and not self.context_pattern:
            return True
        parent_match = bool(self.parent_op_pattern) and any(
            re.search(self.parent_op_pattern, parent) for parent in parent_ops
        )
        context_match = bool(self.context_pattern) and any(re.search(self.context_pattern, tag) for tag in context_tags)
        return parent_match or context_match


SOURCE_RULES: tuple[SourceRule, ...] = (
    SourceRule(
        kernel_pattern=r"dynamic_per_group_scaled_quant_kernel",
        relative_source="csrc/kernels/quant_kernels.cu",
        source_symbol="dynamic_per_group_scaled_quant_kernel",
        repo_role="kernel",
        builder_symbol="dynamic_per_group_scaled_quant",
        build_module="module_quant",
        relative_launcher="aiter/ops/quant.py",
        live_call_seam=("aiter::dynamic_per_group_scaled_quant via module_quant"),
        compiler="hip_cpp",
        label="AITER dynamic per-group scaled quant",
    ),
    # Precedes the MXFP4 rule, whose context tag also covers kernel_gemm_N
    # launched by aiter's FP8 GEMM in the same model.
    SourceRule(
        parent_op_pattern=r"^aiter::gemm_a8w8_bpreshuffle",
        kernel_pattern=r"^kernel_gemm_\d+(?:\.kd)?$",
        relative_source="aiter/ops/flydsl/kernels/preshuffle_gemm.py",
        source_symbol="kernel_gemm",
        repo_role="kernel",
        builder_symbol="compile_preshuffle_gemm",
        relative_launcher="aiter/ops/gemm_op_a8w8.py",
        live_call_seam="aiter::gemm_a8w8_bpreshuffle -> FlyDSL preshuffle GEMM",
        compiler="flydsl",
        label="FlyDSL FP8 preshuffle GEMM",
    ),
    SourceRule(
        parent_op_pattern=(
            r"^vllm::rocm_aiter_flydsl_gemm_"
            r"a(?:4w4_dynamic|8w4_per_tensor)$"
        ),
        context_pattern=r"^flydsl_dense_mxfp4$",
        kernel_pattern=r"^kernel_gemm_\d+(?:\.kd)?$",
        relative_source=("aiter/ops/flydsl/kernels/mxfp4_preshuffle.py"),
        source_symbol="kernel_gemm",
        repo_role="kernel",
        builder_symbol="launch_gemm",
        relative_launcher="aiter/ops/flydsl/batched_gemm_mxfp4.py",
        live_call_seam="vLLM dense MXFP4 FlyDSL custom ops",
        compiler="flydsl",
        label="FlyDSL dense MXFP4 preshuffle GEMM",
    ),
    SourceRule(
        parent_op_pattern=r"^aiter::fused_moe_$",
        kernel_pattern=r"^moe_reduction_kernel_(?:plain|masked)_",
        relative_source=("aiter/ops/flydsl/kernels/moe_gemm_2stage.py"),
        source_symbol="moe_reduction_kernel",
        repo_role="kernel",
        builder_symbol="compile_moe_reduction",
        relative_launcher="aiter/ops/flydsl/moe_kernels.py",
        live_call_seam="aiter::fused_moe_",
        compiler="flydsl",
        label="FlyDSL MoE reduction",
    ),
    SourceRule(
        kernel_pattern=r"gemm2_a16w4(?:_(?:int4|bf16))?_port_",
        relative_source=("aiter/ops/flydsl/kernels/moe_2stage_a16wmix/gemm2.py"),
        source_symbol="gemm2_kernel",
        repo_role="kernel",
        builder_symbol="compile_gemm2_a16w4_port",
        relative_launcher="aiter/ops/flydsl/moe_kernels.py",
        live_call_seam="aiter::fused_moe_ -> compile_flydsl_moe_stage2",
        compiler="flydsl",
        label="FlyDSL A16W4 MoE stage-2 GEMM",
    ),
    SourceRule(
        kernel_pattern=r"gemm1_a16w4_port",
        relative_source=("aiter/ops/flydsl/kernels/moe_2stage_a16wmix/gemm1.py"),
        source_symbol="gemm1_kernel",
        repo_role="kernel",
        builder_symbol="compile_gemm1_a16w4_port",
        relative_launcher="aiter/ops/flydsl/moe_kernels.py",
        live_call_seam="aiter::fused_moe_ -> compile_flydsl_moe_stage1",
        compiler="flydsl",
        label="FlyDSL A16W4 MoE stage-1 GEMM",
    ),
    SourceRule(
        kernel_pattern=r"^hgemm_(?:bf16|fp16)(?:_fp32)?_t\d+x\d+x\d+x\d+_.*_pft(?:_\d+)?(?:\.kd)?$",
        relative_source="aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py",
        source_symbol="gemm_a16w16_gfx950_kernel",
        repo_role="kernel",
        builder_symbol="gemm_a16w16_gfx950",
        relative_launcher="aiter/ops/flydsl/gemm_kernels.py",
        live_call_seam="gemm_a16w16_gfx950 renames its kernel to make_gemm_a16w16_gfx950_kernel_name(param)",
        compiler="flydsl",
        label="FlyDSL gfx950 BF16 GEMM",
    ),
    SourceRule(
        kernel_pattern=r"^hgemm_(?:bf16|fp16)(?:_fp32)?_t\d+x\d+x\d+x\d+_.*_phti(?:_\d+)?(?:\.kd)?$",
        relative_source="aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py",
        source_symbol="gemm_a16w16_hti_gfx950_kernel",
        repo_role="kernel",
        builder_symbol="gemm_a16w16_gfx950",
        relative_launcher="aiter/ops/flydsl/gemm_kernels.py",
        live_call_seam="gemm_a16w16_gfx950 renames its kernel to make_gemm_a16w16_gfx950_kernel_name(param)",
        compiler="flydsl",
        label="FlyDSL gfx950 BF16 GEMM, half-tile interleaved",
    ),
    SourceRule(
        kernel_pattern=r"^hgemm_bf16_",
        relative_source="aiter/ops/flydsl/kernels/splitk_hgemm.py",
        source_symbol="hgemm_kernel",
        repo_role="kernel",
        builder_symbol="launch_hgemm_kernel",
        compiler="flydsl",
        label="FlyDSL split-K BF16 GEMM",
    ),
    SourceRule(
        kernel_pattern=r"_gemm_a16_w16_kernel",
        relative_source=("aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w16.py"),
        source_symbol="_gemm_a16_w16_kernel",
        repo_role="kernel",
        builder_symbol="_get_config",
        relative_launcher="aiter/ops/triton/gemm/basic/gemm_a16w16.py",
        live_call_seam="AITER Triton BF16 GEMM",
        compiler="triton",
        label="Triton BF16 GEMM",
    ),
    SourceRule(
        kernel_pattern=r"^_gemm_afp4wfp4_kernel(?:_BLOCK_SIZE_|$)",
        relative_source=("aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp4wfp4.py"),
        source_symbol="_gemm_afp4wfp4_kernel",
        repo_role="kernel",
        builder_symbol="_get_config",
        relative_launcher="aiter/ops/triton/gemm/basic/gemm_afp4wfp4.py",
        live_call_seam="AITER gemm_afp4wfp4 default Triton backend (Gluon only on explicit backend='gluon')",
        compiler="triton",
        label="Triton MXFP4 GEMM",
    ),
    SourceRule(
        kernel_pattern=r"^fused_sigmoid_gating_delta_rule_update_kernel$",
        relative_source="atom/model_ops/fla_ops/fused_sigmoid_gating.py",
        source_symbol="fused_sigmoid_gating_delta_rule_update_kernel",
        repo_role="framework",
        builder_symbol="fused_sigmoid_gating_delta_rule_update",
        relative_launcher="atom/model_ops/fla_ops/fused_sigmoid_gating.py",
        live_call_seam="ATOM GDN decode imports atom.model_ops.fla_ops.fused_sigmoid_gating, not the AITER copy",
        compiler="triton",
        label="ATOM fused sigmoid-gating delta-rule update",
    ),
    SourceRule(
        kernel_pattern=r"^_causal_conv1d_update_kernel$",
        relative_source="atom/model_ops/mamba_ops/causal_conv1d.py",
        source_symbol="_causal_conv1d_update_kernel",
        repo_role="framework",
        builder_symbol="causal_conv1d_update",
        relative_launcher="atom/model_ops/mamba_ops/causal_conv1d.py",
        live_call_seam="ATOM GDN decode imports atom.model_ops.mamba_ops.causal_conv1d, not the AITER copy",
        compiler="triton",
        label="ATOM causal conv1d update",
    ),
    SourceRule(
        kernel_pattern=r"^kernel_unified_attention(?:\.kd)?$",
        relative_source="vllm/v1/attention/ops/triton_unified_attention.py",
        source_symbol="kernel_unified_attention",
        repo_role="framework",
        builder_symbol="unified_attention",
        relative_launcher="vllm/v1/attention/backends/triton_attn.py",
        live_call_seam=(
            "TritonAttentionImpl.forward -> unified_attention; the metadata builder picks the 2D or "
            "split-KV (3D) launch and sizes its segment buffers per KV-cache group"
        ),
        compiler="triton",
        label="vLLM Triton unified attention",
    ),
    SourceRule(
        kernel_pattern=r"^reduce_segments(?:\.kd)?$",
        relative_source="vllm/v1/attention/ops/triton_unified_attention.py",
        source_symbol="reduce_segments",
        repo_role="framework",
        builder_symbol="unified_attention",
        relative_launcher="vllm/v1/attention/backends/triton_attn.py",
        live_call_seam="unified_attention reduces split-KV (3D) segments for decode batches under the 3D threshold",
        compiler="triton",
        label="vLLM Triton unified attention segment reduction",
    ),
    SourceRule(
        kernel_pattern=(r"(?:flydsl_moe[12]_|moe_flydsl_|mfma_moe[12]_)"),
        relative_source=("aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage.py"),
        source_symbol="",
        repo_role="kernel",
        builder_symbol="compile_mixed_moe_gemm",
        relative_launcher="aiter/ops/flydsl/moe_kernels.py",
        relative_companions=("aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py",),
        live_call_seam="aiter::fused_moe_",
        compiler="flydsl",
        label="FlyDSL mixed MoE GEMM",
    ),
)
