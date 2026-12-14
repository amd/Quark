#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import json
import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from quark.experimental.torch.quant_perf.session.spec import Spec


ASM_ENV = "VLLM_ROCM_USE_AITER_FP4_ASM_GEMM"
# Runtime candidates cannot set PYTHONPATH themselves: the session's PYTHONPATH
# (managed worktrees) replaces it in every child environment. A candidate that
# ships an import overlay names it here and it is prepended at launch.
OVERLAY_PYTHONPATH_ENV = "QUARK_QUANT_PERF_OVERLAY_PYTHONPATH"
# Both spellings name the tanh-approximated GELU (Gemma's experts); AITER's fused MoE implements neither.
_AITER_MOE_UNSUPPORTED_ACTIVATIONS = frozenset({"gelu_pytorch_tanh", "gelu_tanh"})
ROOFLINE_NATIVE_ENV = "QUARK_ROOFLINE_NATIVE_BACKEND_ENV"
SEARCH_BACKEND_ENV_KEYS = (
    "VLLM_ROCM_USE_AITER",
    "VLLM_ROCM_USE_AITER_MOE",
    "VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE",
    "VLLM_ROCM_USE_AITER_FLYDSL_MOE",
    "AITER_FLYDSL_FORCE",
)


def _checkpoint_declares_fp8_kv_cache(config: dict[str, object]) -> bool:
    """Whether the checkpoint's own quantization_config stores every KV-cache output as FP8 E4M3."""
    candidates = [config.get("quantization_config")]
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        candidates.append(text_config.get("quantization_config"))
    for quant_config in candidates:
        if not isinstance(quant_config, dict):
            continue
        kv_config = quant_config.get("kv_cache_quant_config")
        if not isinstance(kv_config, dict):
            continue
        entries = [entry for entry in kv_config.values() if isinstance(entry, dict)]
        if entries and all(
            str((entry.get("output_tensors") or {}).get("dtype", "")).lower() == "fp8_e4m3" for entry in entries
        ):
            return True
    return False


def resolve_kv_cache_dtype(model_dir: str, requested: str | None = None) -> str:
    """Resolve native runtime storage without changing the KV quantization recipe.

    An unspecified ``requested`` follows the checkpoint's own FP8 KV-cache recipe; an explicit
    value, including ``auto``, keeps native vLLM semantics.
    """
    dtype = requested or "auto"
    config_path = Path(model_dir) / "config.json"
    if not config_path.is_file() and not Path(model_dir).is_absolute():
        from huggingface_hub import try_to_load_from_cache

        # Intake has already fetched Hub metadata; resolution must not use the network.
        cached = try_to_load_from_cache(model_dir, "config.json")
        if not isinstance(cached, str):
            return dtype
        config_path = Path(cached)
    try:
        config = json.loads(config_path.read_text())
    except (OSError, json.JSONDecodeError):
        return dtype
    if not isinstance(config, dict):
        return dtype
    text_config = config.get("text_config")
    if config.get("model_type") != "deepseek_v4" and not (
        isinstance(text_config, dict) and text_config.get("model_type") == "deepseek_v4"
    ):
        if requested is None and _checkpoint_declares_fp8_kv_cache(config):
            # The exported checkpoint carries an FP8 KV-cache recipe; vLLM only
            # stores the cache in FP8 (and applies the exported scales) when asked.
            return "fp8"
        return dtype
    import torch

    if not torch.version.hip:
        return dtype
    if dtype not in {"auto", "fp8", "fp8_e4m3", "fp8_e5m2", "fp8_ds_mla"}:
        raise ValueError(f"DeepSeek V4 on ROCm requires native fp8_ds_mla KV cache; got {dtype!r}")
    # V4's QAT uses FP8 non-RoPE dimensions and BF16 RoPE dimensions.
    return "fp8_ds_mla"


def is_mxfp4_model(model_dir: str) -> bool:
    """Return whether any checkpoint weight config uses MXFP4."""
    config_path = Path(model_dir) / "config.json"
    if not config_path.exists():
        return False
    try:
        config = json.loads(config_path.read_text())
        quant_config = config.get("quantization_config") or {}

        def has_fp4(entry: object) -> bool:
            if not isinstance(entry, dict):
                return False
            return "fp4" in str((entry.get("weight") or {}).get("dtype", "")).lower()

        if has_fp4(quant_config.get("global_quant_config")):
            return True
        return any(has_fp4(layer_config) for layer_config in (quant_config.get("layer_quant_config") or {}).values())
    except Exception:
        return False


def is_w4a8_mxfp4_model(model_dir: str) -> bool:
    """Return whether MXFP4 weights use static per-tensor FP8 inputs."""
    try:
        config = json.loads((Path(model_dir) / "config.json").read_text())
        quant_config = config.get("quantization_config") or {}
        entries = [quant_config.get("global_quant_config")]
        entries.extend((quant_config.get("layer_quant_config") or {}).values())
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            weight = entry.get("weight") or {}
            activation = entry.get("input_tensors") or {}
            if (
                "fp4" in str(weight.get("dtype", "")).lower()
                and str(activation.get("dtype", "")).lower() == "fp8_e4m3"
                and activation.get("qscheme") == "per_tensor"
                and not activation.get("is_dynamic")
            ):
                return True
    except Exception:
        return False
    return False


def is_moe_model(model_dir: str) -> bool:
    """Return whether the checkpoint has expert layers, whatever their precision."""
    try:
        config = json.loads((Path(model_dir) / "config.json").read_text())
        text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
        model_markers = " ".join(
            str(value)
            for value in (
                text_config.get("model_type"),
                config.get("model_type"),
                *(config.get("architectures") or []),
            )
            if value
        ).lower()
        return bool(
            text_config.get("num_experts")
            or text_config.get("num_local_experts")
            or text_config.get("n_routed_experts")
            or config.get("num_experts")
            or config.get("num_local_experts")
            or config.get("n_routed_experts")
            or "moe" in model_markers
        )
    except Exception:
        return False


def hidden_activation(model_dir: str) -> str:
    """Return the checkpoint's MLP activation (``hidden_activation`` or ``hidden_act``), or "" if unnamed."""
    try:
        config = json.loads((Path(model_dir) / "config.json").read_text())
    except (OSError, ValueError):
        return ""
    if not isinstance(config, dict):
        return ""
    nested_text_config = config.get("text_config")
    text_config = nested_text_config if isinstance(nested_text_config, dict) else config
    for source in (text_config, config):
        for key in ("hidden_activation", "hidden_act"):
            value = source.get(key)
            if isinstance(value, str) and value:
                return value.lower()
    return ""


def is_mxfp4_moe_model(model_dir: str) -> bool:
    """Return whether an MoE checkpoint quantizes expert weights to FP4."""
    if not is_moe_model(model_dir):
        return False
    try:
        config = json.loads((Path(model_dir) / "config.json").read_text())
        quant_config = config.get("quantization_config") or {}

        def has_fp4(entry: object) -> bool:
            if not isinstance(entry, dict):
                return False
            return "fp4" in str((entry.get("weight") or {}).get("dtype", "")).lower()

        if has_fp4(quant_config.get("global_quant_config")):
            return True
        return any(
            has_fp4(entry)
            for pattern, entry in (quant_config.get("layer_quant_config") or {}).items()
            if any(marker in str(pattern).lower() for marker in ("expert", "moe", "mlp"))
        )
    except Exception:
        return False


def configure_aiter_mxfp4_moe_ksplit(
    env: MutableMapping[str, str],
    model_dir: str,
    backend: str,
) -> None:
    """Keep AITER W4A4 MoE on its numerically safe non-split-K path.

    AITER's untuned CK-Tile W4A4 heuristic can select split-K for low-token
    shapes, where the kernel produces incorrect output.  ``AITER_KSPLIT=1``
    selects the same CK backend without split-K and keeps CUDA graphs enabled.
    """
    if backend != "aiter" or not is_mxfp4_moe_model(model_dir):
        return
    try:
        config = json.loads((Path(model_dir) / "config.json").read_text())
        quant_config = config.get("quantization_config") or {}
        entries = [quant_config.get("global_quant_config")]
        entries.extend(
            entry
            for pattern, entry in (quant_config.get("layer_quant_config") or {}).items()
            if any(marker in str(pattern).lower() for marker in ("expert", "moe", "mlp"))
        )
        uses_w4a4 = any(
            isinstance(entry, dict)
            and "fp4" in str((entry.get("weight") or {}).get("dtype", "")).lower()
            and "fp4" in str((entry.get("input_tensors") or {}).get("dtype", "")).lower()
            for entry in entries
        )
        if uses_w4a4:
            env["AITER_KSPLIT"] = "1"
    except Exception:
        return


def model_requires_aiter_runtime(model_dir: str) -> bool:
    """Return whether the model architecture requires AITER on ROCm."""
    try:
        config = json.loads((Path(model_dir) / "config.json").read_text())
        text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
        return bool(text_config.get("indexer_types")) or text_config.get("model_type") in {"glm_moe_dsa", "deepseek_v4"}
    except Exception:
        return False


def mxfp4_moe_backend() -> str:
    return (
        os.environ.get(
            "QUARK_QUANT_PERF_MXFP4_MOE_BACKEND",
            "aiter",
        )
        .strip()
        .lower()
    )


def effective_moe_backend(requested: str, vllm_options: Mapping[str, Any]) -> str:
    """Return the MoE backend vLLM will use: the explicit request, else ``--moe-backend`` in its args."""
    return requested or str(vllm_options.get("moe_backend") or "")


def configure_mxfp4_runtime_env(
    env: MutableMapping[str, str],
    *,
    enable_aiter_moe: bool,
    select_mxfp4_moe_backend: bool,
    moe_backend: str = "",
    has_experts: bool = False,
    expert_activation: str = "",
) -> str:
    """Enable AITER MoE independently from selecting an MXFP4 backend.

    With the ``auto`` MoE backend, the AITER runtime is enabled for every MoE model, quantized or
    not, so the original and the exported model of a session run with the same kernels. Experts
    whose ``expert_activation`` AITER's MoE kernels do not implement stay off AITER MoE unless the
    checkpoint requires it (``enable_aiter_moe``), and the switch is written explicitly: vLLM
    defaults ``VLLM_ROCM_USE_AITER_MOE`` on, so once ``VLLM_ROCM_USE_AITER`` is set (a dense FlyDSL
    or ASM backend sets it too), it would select AITER for the MoE layers and fail to start. An
    explicit ``moe_backend`` keeps the previous policy and its existing AITER dependencies.
    """
    explicit_backend = moe_backend not in {"", "auto"}
    aiter_runs_experts = has_experts and expert_activation not in _AITER_MOE_UNSUPPORTED_ACTIVATIONS
    enable_aiter_runtime = enable_aiter_moe or (aiter_runs_experts and not explicit_backend)
    disable_aiter_moe = env.get("VLLM_ROCM_USE_AITER_MOE") == "0"
    if explicit_backend:
        enable_aiter_moe = moe_backend.startswith("aiter")
    elif disable_aiter_moe:
        # Attention/indexing may require AITER even when its MoE path cannot
        # handle this checkpoint. Preserve the user's independent MoE opt-out.
        enable_aiter_moe = False
    dense_aiter = (
        env.get("QUARK_QUANT_PERF_MXFP4_GEMM_BACKEND") in {"flydsl", "asm"}
        or env.get("QUARK_QUANT_PERF_W4A8_GEMM_BACKEND") == "flydsl"
    )
    for key in (
        "VLLM_ROCM_USE_AITER_MOE",
        "VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE",
        "VLLM_ROCM_USE_AITER_FLYDSL_MOE",
        "AITER_FLYDSL_FORCE",
    ):
        env.pop(key, None)
    if enable_aiter_runtime or enable_aiter_moe or dense_aiter:
        env["VLLM_ROCM_USE_AITER"] = "1"
    else:
        env.pop("VLLM_ROCM_USE_AITER", None)
    if not enable_aiter_moe:
        if explicit_backend or disable_aiter_moe or (has_experts and not aiter_runs_experts):
            env["VLLM_ROCM_USE_AITER_MOE"] = "0"
        return ""

    env["VLLM_ROCM_USE_AITER_MOE"] = "1"
    if not select_mxfp4_moe_backend:
        return ""

    backend = mxfp4_moe_backend()
    if backend == "triton":
        env["VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE"] = "1"
        env["AITER_FLYDSL_FORCE"] = "0"
    elif backend == "flydsl":
        env["VLLM_ROCM_USE_AITER_FLYDSL_MOE"] = "1"
        env["AITER_FLYDSL_FORCE"] = "1"
    else:
        env["AITER_FLYDSL_FORCE"] = "0"
    return backend


def configure_dense_mxfp4_backend(
    backend: str,
    env: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    target = os.environ if env is None else env
    if backend not in {"triton", "flydsl", "asm"}:
        raise ValueError(f"unsupported dense MXFP4 backend: {backend}")
    vllm_backend = "triton" if backend == "asm" else backend
    values = {
        "QUARK_QUANT_PERF_MXFP4_GEMM_BACKEND": backend,
        "VLLM_ROCM_MXFP4_GEMM_BACKEND": vllm_backend,
        ASM_ENV: "1" if backend == "asm" else "0",
    }
    target.update(values)
    return values


def configure_search_runtime_env(env: MutableMapping[str, str], moe_backend: str) -> None:
    """Isolate search from inference's AITER MoE settings without choosing a backend."""
    for key in ("VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE", "VLLM_ROCM_USE_AITER_FLYDSL_MOE", "AITER_FLYDSL_FORCE"):
        env.pop(key, None)
    use_aiter = moe_backend.startswith("aiter")
    env["VLLM_ROCM_USE_AITER_MOE"] = "1" if use_aiter else "0"
    if use_aiter:
        env["VLLM_ROCM_USE_AITER"] = "1"


def configure_runtime_env(
    spec: Spec,
    env: MutableMapping[str, str] | None = None,
) -> None:
    target = os.environ if env is None else env
    disable_aiter_moe = target.get("VLLM_ROCM_USE_AITER_MOE") == "0"
    target["QUARK_QUANT_PERF_MXFP4_MOE_BACKEND"] = spec.mxfp4_moe_backend
    for key in (
        "VLLM_ROCM_USE_AITER",
        "VLLM_ROCM_USE_AITER_MOE",
        "VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE",
        "VLLM_ROCM_USE_AITER_FLYDSL_MOE",
        "AITER_FLYDSL_FORCE",
    ):
        target.pop(key, None)
    # Inference preference; the isolated search worker has its own MoE settings.
    target["VLLM_ROCM_USE_AITER"] = "1"
    target["VLLM_ROCM_USE_AITER_MOE"] = "0" if disable_aiter_moe else "1"
    if not disable_aiter_moe and spec.mxfp4_moe_backend == "triton":
        target["VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE"] = "1"
        target["AITER_FLYDSL_FORCE"] = "0"
    elif not disable_aiter_moe and spec.mxfp4_moe_backend == "flydsl":
        target["VLLM_ROCM_USE_AITER_FLYDSL_MOE"] = "1"
        target["AITER_FLYDSL_FORCE"] = "1"
    else:
        target["AITER_FLYDSL_FORCE"] = "0"
    configure_dense_mxfp4_backend(spec.mxfp4_gemm_backend, target)
    target["QUARK_QUANT_PERF_W4A8_GEMM_BACKEND"] = spec.w4a8_gemm_backend
    target["VLLM_ROCM_W4A8_GEMM_BACKEND"] = spec.w4a8_gemm_backend
    if spec.aiter_config_fmoe:
        target["AITER_CONFIG_FMOE"] = spec.aiter_config_fmoe
    else:
        target.pop("AITER_CONFIG_FMOE", None)


def validation_runtime_env_for_spec(
    spec: Spec,
    overrides: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Merge candidate overrides; perfopt-only runs also bypass stale FlyDSL binaries.

    A retained import overlay (``OVERLAY_PYTHONPATH_ENV``, applied to the process
    environment during retention) is prepended to the session's PYTHONPATH.
    """
    env = dict(spec.runtime_env)
    if overrides:
        env.update({str(key): str(value) for key, value in overrides.items()})
    overlay = env.get(OVERLAY_PYTHONPATH_ENV) or os.environ.get(OVERLAY_PYTHONPATH_ENV, "")
    if overlay:
        overlay_entries = [entry for entry in overlay.split(os.pathsep) if entry]
        base = env.get("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
        rest = [entry for entry in base.split(os.pathsep) if entry and entry not in overlay_entries]
        env["PYTHONPATH"] = os.pathsep.join([*overlay_entries, *rest])
    if spec.skip_quantization:
        # Builder-only FlyDSL source edits are not guaranteed to alter the
        # runtime cache key, and Atom may select FlyDSL kernels without any
        # backend flag, so every perfopt-only validation compiles the applied
        # source instead of reusing an earlier binary.
        env["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
    return env
