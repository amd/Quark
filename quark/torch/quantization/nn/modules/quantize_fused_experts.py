#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import copy
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from quark.common.utils.import_utils import is_accelerate_available, is_transformers_available
from quark.torch.quantization import QLayerConfig
from quark.torch.quantization.config.config import QTensorConfig
from quark.torch.quantization.config.type import QSchemeType
from quark.torch.quantization.observer.observer import PerChannelMinMaxObserver, PerTensorMinMaxObserver
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase
from quark.torch.utils.accelerate_helper import clone_align_devices_hook, offload_to_weights_map

from .mixin import QuantMixin

if TYPE_CHECKING:
    from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear

if is_accelerate_available():
    from accelerate.hooks import add_hook_to_module
    from accelerate.utils import PrefixedDataset

_hf_default_apply_gate: Callable[..., torch.Tensor] | None = None
if is_transformers_available():
    try:
        from transformers.integrations.moe import (  # type: ignore[assignment,attr-defined,no-redef]
            _default_apply_gate as _hf_default_apply_gate,
        )
    except ImportError:  # pragma: no cover
        # Private Transformers helper; without it every `_apply_gate` is treated as custom,
        # which is still numerically correct.
        _hf_default_apply_gate = None


_FUSED_EXPERT_ATTRS = ("gate_up_proj", "down_proj", "gate_up_proj_bias", "down_proj_bias")


def _custom_apply_gate_from_module(module: nn.Module) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Return a model-defined ``_apply_gate``, ignoring the Transformers decorator default.

    ``@use_experts_implementation`` assigns ``transformers.integrations.moe._default_apply_gate``
    when a class does not override it. That function is ``act_fn(gate) * up`` and is not a custom gate.
    """
    apply_gate = getattr(module, "_apply_gate", None)
    if apply_gate is None:
        return None
    func = getattr(apply_gate, "__func__", apply_gate)
    if _hf_default_apply_gate is not None and func is _hf_default_apply_gate:
        return None
    return apply_gate


class QuantBatchedExpertLinear(QuantMixin):
    """One projection of a fused MoE experts module.

    Holds the full fused weight ``[num_experts, out_features, in_features]`` as a single
    parameter, but exposes a real ``nn.Module`` boundary per expert call. Because it is a
    ``QuantMixin`` with a ``.weight`` and a ``_weight_quantizer``, the GPTQ/qronos apply loop
    treats it exactly like a ``QuantLinear`` — and a standard forward hook fires once per
    expert with ``input = (x, expert_idx)``, which is what lets per-expert Hessians be captured
    without any statistics logic living inside ``forward``.
    """

    def __init__(
        self,
        num_experts: int,
        out_features: int,
        in_features: int,
        device: torch.device,
        quant_config: QLayerConfig,
        dtype: torch.dtype = None,
        num_sub_projections: int = 1,
        bias: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.num_sub_projections = num_sub_projections
        self.num_experts = num_experts
        self.out_features = out_features
        self.in_features = in_features
        self.weight = nn.Parameter(torch.empty(num_experts, out_features, in_features, device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty(num_experts, out_features, device=device, dtype=dtype))
        else:
            self.bias = None
        self.init_quantizer(quant_config, device, **kwargs)

        self._input_quantizers = (
            nn.ModuleList(
                [FakeQuantizeBase.get_fake_quantize(self._input_qspec, device, **kwargs) for _ in range(num_experts)]
            )
            if self._input_qspec is not None
            else None
        )
        self._output_quantizers = (
            nn.ModuleList(
                [
                    FakeQuantizeBase.get_fake_quantize(self._output_qspec, device, **kwargs)
                    for _ in range(num_experts * num_sub_projections)
                ]
            )
            if self._output_qspec is not None
            else None
        )
        self._input_quantizer = None
        self._output_quantizer = None

        # per-tensor weight quantization needs to give us a scalar per-expert so we cannot use Quark's actual per-tensor machinery
        # as that would give one scale shared across all experts
        weight_qspec = self._weight_qspec
        assert isinstance(weight_qspec, QTensorConfig)
        if weight_qspec.qscheme == QSchemeType.per_tensor:
            self._weight_qspec = QTensorConfig(
                dtype=weight_qspec.dtype,
                qscheme=QSchemeType.per_channel,
                observer_cls=PerChannelMinMaxObserver,
                symmetric=weight_qspec.symmetric,
                scale_type=weight_qspec.scale_type,
                round_method=weight_qspec.round_method,
                ch_axis=0,
                is_dynamic=weight_qspec.is_dynamic,
                mx_element_dtype=weight_qspec.mx_element_dtype,
                scale_format=weight_qspec.scale_format,
                scale_calculation_mode=weight_qspec.scale_calculation_mode,
            )
            weight_quantizer = FakeQuantizeBase.get_fake_quantize(self._weight_qspec, device)
            weight_quantizer._per_expert_tensor = True
            weight_quantizer._num_sub_projections = num_sub_projections
            self._weight_quantizer = weight_quantizer

    def _apply_input_quantizers(self, x: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        if self._input_quantizers is None:
            return x
        out = x.clone()
        for e in torch.unique(expert_ids, sorted=True):
            mask = expert_ids == e
            out[mask] = self._input_quantizers[int(e)](x[mask])
        return out

    def _apply_output_quantizers(self, out: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        if self._output_quantizers is None:
            return out
        n_sub = self.num_sub_projections
        result = out.clone()
        for e in torch.unique(expert_ids, sorted=True):
            mask = expert_ids == e
            idx = int(e)
            chunk = out[mask]
            if n_sub == 1:
                result[mask] = self._output_quantizers[idx](chunk)
            else:
                sub_chunks = chunk.chunk(n_sub, dim=-1)
                result[mask] = torch.cat(
                    [self._output_quantizers[idx * n_sub + s](sub_chunks[s]) for s in range(n_sub)], dim=-1
                )
        return result

    def _slice_qparams_for_experts(
        self, q: FakeQuantizeBase, unique: torch.Tensor, out: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Slice stored scale/zero-point rows for ``unique`` experts.

        Returns None when the buffer layout is not ``[E * out, ...]`` or ``[E, ...]``,
        so callers can fall back to full-tensor ``get_quant_weight``.
        """
        scale = getattr(q, "scale", None)
        zp = getattr(q, "zero_point", None)
        if scale is None:
            return None
        e_out = self.num_experts * out
        unique = unique.long()
        if scale.ndim == 0 or scale.numel() <= 1:
            return scale, zp
        if scale.shape[0] == e_out:
            rows = (unique.unsqueeze(1) * out + torch.arange(out, device=unique.device, dtype=unique.dtype)).reshape(-1)
            scale = scale[rows]
            if zp is not None and zp.ndim > 0 and zp.numel() > 1 and zp.shape[0] == e_out:
                zp = zp[rows]
            return scale, zp
        if scale.shape[0] == self.num_experts:
            scale = scale[unique]
            if zp is not None and zp.ndim > 0 and zp.numel() > 1 and zp.shape[0] == self.num_experts:
                zp = zp[unique]
            return scale, zp
        return None

    def _get_quant_weight_unique_experts(self, unique: torch.Tensor) -> torch.Tensor:
        """Fake-quantize only ``weight[unique]``, shape ``[U, out, in_features]``.

        Hessian / MoE forwards typically hit top-k experts. Quantizing all ``E`` experts
        on every call (then indexing) dominated E2E GPTQ wall time in #6214.
        """
        x = self.weight
        _, out, in_features = x.shape
        q = self._weight_quantizer
        unique = unique.long()
        all_experts = unique.numel() == self.num_experts and torch.equal(
            unique, torch.arange(self.num_experts, device=unique.device, dtype=unique.dtype)
        )
        unique_w = x if all_experts else x[unique]
        u = unique_w.shape[0]
        if q is None or getattr(q, "frozen_params", False):
            return unique_w
        fake_on = getattr(q, "is_fake_quant_enabled", True)
        observer_on = getattr(q, "is_observer_enabled", False)
        if observer_on:
            # Observing a subset would resize per-expert scale buffers. Fake quant
            # off still has to observe; get_quant_weight returns the original weight.
            return self.get_quant_weight(x)[unique]
        if not fake_on:
            return unique_w

        if getattr(q, "_per_expert_tensor", False):
            sliced = self._slice_qparams_for_experts(q, unique, out)
            if sliced is None:
                return self.get_quant_weight(x)[unique]
            scale, zp = sliced
            flat = unique_w.reshape(u * out, in_features)
            qflat = q.fake_quantize_with_qparams(flat, scale=scale.to(flat.device), zero_point=zp.to(flat.device))
            return qflat.reshape(u, out, in_features)

        sliced = self._slice_qparams_for_experts(q, unique, out)
        if sliced is not None:
            scale, zp = sliced
            flat = unique_w.reshape(u * out, in_features)
            qflat = q.fake_quantize_with_qparams(flat, scale=scale.to(flat.device), zero_point=zp.to(flat.device))
            return qflat.reshape(u, out, in_features)

        # MX / non-scaled (and other specs whose qparams are computed from X): subset is exact.
        qflat = super().get_quant_weight(unique_w.reshape(u * out, in_features))
        return qflat.reshape(u, out, in_features)

    def _batched_linear(self, x: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        unique, inverse, counts = torch.unique(expert_ids, sorted=True, return_inverse=True, return_counts=True)
        w = self._get_quant_weight_unique_experts(unique)
        if w.dtype != x.dtype:
            w = w.to(x.dtype)

        # Group routed tokens by expert, then run one GEMM batch with each expert
        # weight appearing exactly once.  The previous per-token bmm materialized
        # weight[expert_ids], repeating a large expert matrix for every routed token.
        num_active = unique.numel()
        max_tokens = int(counts.max())
        order = torch.argsort(inverse, stable=True)
        starts = torch.cumsum(counts, dim=0) - counts
        positions_sorted = torch.arange(x.shape[0], device=x.device) - torch.repeat_interleave(starts, counts)
        positions = torch.empty_like(positions_sorted)
        positions[order] = positions_sorted

        padded_x = x.new_zeros((num_active, max_tokens, x.shape[-1]))
        padded_x[inverse, positions] = x
        padded_out = torch.bmm(padded_x, w.transpose(-1, -2))
        if self.bias is not None:
            padded_out = padded_out + self.bias[unique].unsqueeze(1)
        return padded_out[inverse, positions]

    def forward(self, x: torch.Tensor, expert_idx: torch.Tensor) -> torch.Tensor:
        # For every layer:
        # 1) In GPTAQ, this forward is called by "_collect_statistics" and in this phase, get_quant_weight is a no-op. We don't actually quantize the weight when we call it
        # 2) Then GPTAQ, quantizes via `self._quantize_layer()`
        # 3) Then GPTAQ, runs this forward via "block_forward"
        # 4) Then GPTAQ adds the original weights back and runs this forward via "block_forward"
        idx = int(expert_idx)
        if self._input_quantizers is not None:
            x = self._input_quantizers[idx](x)
        bias = self.bias[expert_idx] if self.bias is not None else None
        expert_ids = torch.as_tensor(idx, device=x.device, dtype=torch.long).view(1)
        w = self._get_quant_weight_unique_experts(expert_ids)[0]
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        out = nn.functional.linear(x, w, bias)
        if self._output_quantizers is not None:
            n_sub = self.num_sub_projections
            if n_sub == 1:
                out = self._output_quantizers[idx](out)
            else:
                chunks = out.chunk(n_sub, dim=-1)
                out = torch.cat([self._output_quantizers[idx * n_sub + s](chunks[s]) for s in range(n_sub)], dim=-1)
        return out

    def forward_batched(self, x: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        """Batched GEMM: row ``i`` uses ``weight[expert_ids[i]]``.

        Keeps ``forward(x, expert_idx)`` unchanged for the per-expert GPTQ hook
        contract; ``QuantFusedExperts`` uses this path to avoid one kernel launch
        per expert during Hessian accumulation.
        """
        if x.ndim != 2:
            raise ValueError(f"forward_batched expects x [N, in_features], got shape {tuple(x.shape)}")
        if expert_ids.ndim != 1 or expert_ids.shape[0] != x.shape[0]:
            raise ValueError(
                f"forward_batched expects expert_ids [N] matching x rows, got {tuple(expert_ids.shape)} for x {tuple(x.shape)}"
            )
        # accelerate's AlignDevicesHook rewrites ``forward``, not this method. Offloaded
        # weights stay on meta unless we run the same pre/post pair around the GEMM.
        hook = getattr(self, "_hf_hook", None)
        if hook is not None:
            (x, expert_ids), _ = hook.pre_forward(self, x, expert_ids)
        try:
            expert_ids = expert_ids.to(device=x.device, dtype=torch.long)
            raw_x = x
            x = self._apply_input_quantizers(x, expert_ids)
            out = self._batched_linear(x, expert_ids)
            out = self._apply_output_quantizers(out, expert_ids)
            out = self._notify_forward_hooks(raw_x, expert_ids, out)
        except Exception:
            if hook is not None:
                hook.post_forward(self, None)
            raise
        if hook is not None:
            out = hook.post_forward(self, out)
        return out

    def _invoke_forward_hook(
        self,
        hook_id: int,
        hook: Callable[..., Any],
        args: tuple[torch.Tensor, torch.Tensor],
        kwargs: dict[str, Any],
        output: torch.Tensor | None,
    ) -> Any:
        if hook_id in self._forward_hooks_with_kwargs:
            return hook(self, args, kwargs, output)
        return hook(self, args, output)

    def _notify_forward_hooks(self, x: torch.Tensor, expert_ids: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """Fire forward hooks once with ``(x [N, K], expert_ids [N])``.

        GPTQ accumulates per-expert Hessians from that pair in one ``bmm``.
        A Python loop over ``unique(expert_ids)`` was one host-device sync per
        expert (~128× per token-batch) and dominated Gemma4 fused GPTQ Hessian time.

        ``forward_batched`` is not ``forward``, so hooks are dispatched here.
        ``with_kwargs=True`` hooks get ``(module, args, kwargs, output)``, and a
        returned tensor replaces the output.
        """
        if not self._forward_hooks:
            return output
        args = (x, expert_ids)
        kwargs: dict[str, Any] = {}
        for hook_id, hook in self._forward_hooks.items():
            hook_result = self._invoke_forward_hook(hook_id, hook, args, kwargs, output)
            if hook_result is not None:
                output = hook_result
        return output

    # TODO (jonahbernard): this is a bit hacky for per-tensor to work. Figure out less hacky way eventually.
    def get_quant_weight(self, x: torch.Tensor) -> torch.Tensor:
        E, out, in_features = x.shape
        q = self._weight_quantizer
        if q is None or not getattr(q, "_per_expert_tensor", False):
            qflat = super().get_quant_weight(x.reshape(E * out, in_features))
            return qflat.reshape(E, out, in_features)
        if q.frozen_params:
            return x
        flat = x.reshape(E * out, in_features)
        if q.is_observer_enabled:
            n_sub = getattr(q, "_num_sub_projections", 1)
            sub_out = out // n_sub
            q.observe(x.reshape(E * n_sub, -1))
            q.scale = q.scale.repeat_interleave(sub_out)
            q.zero_point = q.zero_point.repeat_interleave(sub_out)
        if not q.is_fake_quant_enabled:
            return x
        qflat = q.fake_quantize_with_qparams(
            flat, scale=q.scale.to(flat.device), zero_point=q.zero_point.to(flat.device)
        )
        return qflat.reshape(E, out, in_features)

    def to_quant_linears(
        self, split_subprojections: bool = False, child_names: list[str] | None = None
    ) -> list[QuantLinear]:
        from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear

        E, out, in_features = self.weight.shape
        q = self._weight_quantizer
        assert q is not None

        base = self._weight_qspec
        assert isinstance(base, QTensorConfig)

        per_expert_tensor = getattr(q, "_per_expert_tensor", False)
        is_dynamic_weight = getattr(q, "is_dynamic", False) and not per_expert_tensor
        # A non-scaled quantizer (GGUF block formats, MX, ...) has no scale or zero point to slice: its encoder derives
        # them from each block of the weight, so every expert's quantizer computes its own, like for a dynamic one.
        has_qparams = not is_dynamic_weight and hasattr(q, "scale")
        scale = q.scale if has_qparams else None
        zero_point = getattr(q, "zero_point", None) if has_qparams else None
        n_sub = self.num_sub_projections
        sub_out = out // n_sub

        offloaded = self.weight.device.type == "meta"
        if offloaded:
            hook = self._hf_hook
            place_device = hook.execution_device
            dataset = hook.weights_map.dataset
            if getattr(dataset, "index", None):
                raise NotImplementedError(
                    "Splitting fused MoE experts is not supported for disk-offloaded models; accelerate "
                    "cannot write per-expert weight slices back to disk. Reload the model with CPU (RAM) "
                    "offload instead."
                )
            if child_names is None:
                raise ValueError("child_names is required to split offloaded fused experts.")
            block_prefix = hook.weights_map.prefix.rsplit(".", 2)[0] + "."
            source_weight = hook.weights_map["weight"]
            source_bias = hook.weights_map["bias"] if self.bias is not None else None
        else:
            place_device = self.weight.device
            source_weight = self.weight
            source_bias = self.bias
        device = place_device

        linears: list[QuantLinear] = []
        for e in range(E):
            if per_expert_tensor or split_subprojections:
                n_children = n_sub
                child_out = sub_out
            else:
                n_children = 1
                child_out = out
            for s in range(n_children):
                if per_expert_tensor:
                    child_qspec = QTensorConfig(
                        dtype=base.dtype,
                        qscheme=QSchemeType.per_tensor,
                        observer_cls=PerTensorMinMaxObserver,
                        symmetric=base.symmetric,
                        scale_type=base.scale_type,
                        round_method=base.round_method,
                        ch_axis=None,
                        group_size=base.group_size,
                        is_dynamic=False,
                        mx_element_dtype=base.mx_element_dtype,
                        scale_format=base.scale_format,
                        scale_calculation_mode=base.scale_calculation_mode,
                        zero_point_type=base.zero_point_type,
                    )
                    scale_slice = scale[e * out + s * sub_out]
                    zp_slice = zero_point[e * out + s * sub_out] if zero_point is not None else None
                else:
                    child_qspec = base
                    if not has_qparams:
                        scale_slice = None
                        zp_slice = None
                    else:
                        scale_slice = scale[e * out + s * child_out : e * out + (s + 1) * child_out]
                        zp_slice = (
                            zero_point[e * out + s * child_out : e * out + (s + 1) * child_out]
                            if zero_point is not None
                            else None
                        )

                weight_slice = source_weight[e][s * child_out : (s + 1) * child_out]
                bias_slice = source_bias[e][s * child_out : (s + 1) * child_out] if source_bias is not None else None

                child = QuantLinear(
                    in_features, child_out, device, self.bias is not None, QLayerConfig(weight=child_qspec)
                )
                if offloaded:
                    child_prefix = f"{block_prefix}{e}.{child_names[s]}."
                    offload_to_weights_map(dataset, f"{child_prefix}weight", weight_slice.detach().contiguous())
                    if bias_slice is not None:
                        offload_to_weights_map(dataset, f"{child_prefix}bias", bias_slice.detach().contiguous())
                    add_hook_to_module(
                        child, clone_align_devices_hook(hook, weights_map=PrefixedDataset(dataset, child_prefix))
                    )
                else:
                    child.weight = nn.Parameter(weight_slice.detach().clone(), requires_grad=False)
                    if bias_slice is not None:
                        child.bias = nn.Parameter(bias_slice.detach().clone(), requires_grad=False)

                cq = child._weight_quantizer
                assert cq is not None
                if scale_slice is not None:
                    cq.scale = scale_slice.detach().to(place_device).contiguous()
                if zp_slice is not None and getattr(cq, "zero_point", None) is not None:
                    cq.zero_point = zp_slice.detach().to(place_device).contiguous()
                # The GGUF encoder weights its search by the importance of each input channel (the imatrix), which a
                # new quantizer does not inherit with the scale: without it IQ2_XXS / IQ2_XS cannot encode, and the
                # other formats would silently quantize unweighted. A fused expert block holds either one vector
                # shared by every expert, `(in_features,)`, or one per expert, `(num_experts, in_features)`. It
                # indexes input channels, so gate and up (the halves of the output rows) take the same columns.
                importance = getattr(q.observer, "importance", None)
                if importance is not None and hasattr(cq.observer, "importance"):
                    cq.observer.importance = (importance[e] if importance.ndim == 2 else importance).detach().clone()
                cq.frozen_params = False
                cq.enable_observer(q.observer_enabled)
                cq.enable_fake_quant(q.fake_quant_enabled)

                if self._input_quantizers is not None:
                    child._input_quantizer = copy.deepcopy(self._input_quantizers[e]).to(place_device)
                if self._output_quantizers is not None:
                    child._output_quantizer = copy.deepcopy(self._output_quantizers[e * n_sub + s]).to(place_device)

                linears.append(child)

        if offloaded:
            own_prefix = self._hf_hook.weights_map.prefix
            del dataset.state_dict[f"{own_prefix}weight"]
            dataset.all_keys.remove(f"{own_prefix}weight")
            if self.bias is not None:
                del dataset.state_dict[f"{own_prefix}bias"]
                dataset.all_keys.remove(f"{own_prefix}bias")

        return linears


class QuantFusedExperts(QuantMixin):
    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        device: torch.device,
        quant_config: QLayerConfig,
        dtype: torch.dtype = None,
        act_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        bias: bool = False,
        *,
        custom_apply_gate: Callable[[torch.Tensor], torch.Tensor] | None = None,
        post_expert_norm: nn.Module | None = None,
        down_proj_quant_config: QLayerConfig | None = None,
        **kwargs: Any,
    ) -> None:
        """
        :param QLayerConfig quant_config: Quantization config of ``gate_up_proj``, and of ``down_proj`` unless
            ``down_proj_quant_config`` is given.
        :param QLayerConfig | None down_proj_quant_config: Separate config of ``down_proj``. llama.cpp needs it because
            the two projections have different input widths (``hidden_dim`` and ``intermediate_dim``), so a block
            format may apply to one but not to the other.
        """
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self._skip_compute = False
        self._custom_apply_gate = custom_apply_gate
        self.post_expert_norm = post_expert_norm
        self.init_quantizer(QLayerConfig(), device)
        self.gate_up_proj = QuantBatchedExpertLinear(
            num_experts,
            2 * intermediate_dim,
            hidden_dim,
            device,
            quant_config,
            dtype=dtype,
            num_sub_projections=2,
            bias=bias,
            **kwargs,
        )
        self.down_proj = QuantBatchedExpertLinear(
            num_experts,
            hidden_dim,
            intermediate_dim,
            device,
            quant_config if down_proj_quant_config is None else down_proj_quant_config,
            dtype=dtype,
            num_sub_projections=1,
            bias=bias,
            **kwargs,
        )

    @classmethod
    @torch.no_grad()
    def from_float(
        cls, module: nn.Module, config: QLayerConfig, down_proj_config: QLayerConfig | None = None
    ) -> QuantFusedExperts:
        if type(module).__name__ == "GptOssExperts":
            raise NotImplementedError(
                "gpt_oss experts are not supported by the fused quantization path "
                "(interleaved gate/up split and custom clamp/sigmoid gate are unimplemented). "
                "Use the unfused expert path (preprocess_for_quantization / QuarkGptOssExperts) instead."
            )
        if not hasattr(module, "gate_up_proj"):
            raise NotImplementedError(
                f"{type(module).__name__} experts are not supported by the fused quantization path "
                "because they do not have a gate_up_proj. Use the unfused expert path instead."
            )
        if getattr(module, "is_transposed", False):
            raise NotImplementedError(
                f"{type(module).__name__} experts are not supported by the fused quantization path "
                "because their weights are transposed. The fused path slices gate and up from "
                "[num_experts, 2 * intermediate, hidden]. Use the unfused expert path instead."
            )
        gate_up = module.gate_up_proj
        down = module.down_proj
        num_experts = gate_up.shape[0]
        intermediate_dim = gate_up.shape[1] // 2
        hidden_dim = gate_up.shape[2]
        device = gate_up.device
        is_meta = device.type == "meta"

        has_bias = getattr(module, "gate_up_proj_bias", None) is not None
        custom_apply_gate = _custom_apply_gate_from_module(module)
        act_fn = getattr(module, "act_fn", None)
        if custom_apply_gate is None and act_fn is None:
            raise RuntimeError(
                f"{type(module).__name__} experts need either a custom `_apply_gate` or an `act_fn` "
                "for the fused quantization path."
            )
        fused_experts = cls(
            num_experts,
            hidden_dim,
            intermediate_dim,
            device,
            config,
            dtype=gate_up.dtype,
            act_fn=act_fn,
            custom_apply_gate=custom_apply_gate,
            post_expert_norm=getattr(module, "post_expert_norm", None),
            down_proj_quant_config=down_proj_config,
            bias=has_bias,
        )

        if is_meta:
            fused_experts._attach_offload_hooks(module)
        else:
            fused_experts.gate_up_proj.weight.data.copy_(gate_up)
            fused_experts.down_proj.weight.data.copy_(down)
            if has_bias:
                fused_experts.gate_up_proj.bias.data.copy_(module.gate_up_proj_bias)
                fused_experts.down_proj.bias.data.copy_(module.down_proj_bias)

        for name in _FUSED_EXPERT_ATTRS:
            if hasattr(module, name):
                delattr(module, name)
        if hasattr(module, "_hf_hook"):
            delattr(module, "_hf_hook")

        return fused_experts

    @torch.no_grad()
    def _attach_offload_hooks(self, module: nn.Module) -> None:
        hook = module._hf_hook
        dataset = hook.weights_map.dataset
        parent_prefix = hook.weights_map.prefix
        for proj_module, proj_name in ((self.gate_up_proj, "gate_up_proj"), (self.down_proj, "down_proj")):
            fused = hook.weights_map[proj_name]
            prefix = f"{parent_prefix}{proj_name}."
            offload_to_weights_map(dataset, f"{prefix}weight", fused)
            if proj_module.bias is not None:
                offload_to_weights_map(dataset, f"{prefix}bias", hook.weights_map[f"{proj_name}_bias"])
            add_hook_to_module(
                proj_module, clone_align_devices_hook(hook, weights_map=PrefixedDataset(dataset, prefix))
            )
            del dataset.state_dict[f"{parent_prefix}{proj_name}"]
            dataset.all_keys.remove(f"{parent_prefix}{proj_name}")
            if proj_module.bias is not None:
                del dataset.state_dict[f"{parent_prefix}{proj_name}_bias"]
                dataset.all_keys.remove(f"{parent_prefix}{proj_name}_bias")

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self._skip_compute:
            # GPTQ Hessian collects for attn/MLP still run the full decoder layer, but
            # those modules read activations before this residual-parallel MoE branch.
            return torch.zeros_like(hidden_states)
        num_tokens = hidden_states.shape[0]
        num_top_k = top_k_index.shape[-1]
        hidden_dim = hidden_states.shape[-1]

        final_hidden_states = torch.zeros(
            num_tokens, num_top_k, hidden_dim, dtype=torch.float32, device=hidden_states.device
        )

        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask[..., : self.num_experts]
            expert_mask = expert_mask.permute(2, 1, 0)

        active = expert_mask.nonzero(as_tuple=False)
        if active.numel() == 0:
            return final_hidden_states.sum(dim=1).to(hidden_states.dtype)

        expert_ids = active[:, 0]
        top_k_pos = active[:, 1]
        token_idx = active[:, 2]
        current_state = hidden_states[token_idx]

        gate_up_out = self.gate_up_proj.forward_batched(current_state, expert_ids)
        if self._custom_apply_gate is None:
            gate, up = gate_up_out.chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
        else:
            current_hidden_states = self._custom_apply_gate(gate_up_out)
        current_hidden_states = self.down_proj.forward_batched(current_hidden_states, expert_ids)
        if self.post_expert_norm is not None:
            current_hidden_states = self.post_expert_norm(current_hidden_states)
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states[token_idx, top_k_pos] = current_hidden_states.float()

        return final_hidden_states.sum(dim=1).to(hidden_states.dtype)

    def to_quark_experts(self) -> nn.Module:
        from quark.torch.utils.llm.module_replacement.quark_experts import QuarkExperts

        gate_ups = self.gate_up_proj.to_quant_linears(split_subprojections=True, child_names=["gate_proj", "up_proj"])
        downs = self.down_proj.to_quant_linears(child_names=["down_proj"])

        expert_modules = []
        for expert_idx in range(self.num_experts):
            expert_module = nn.Module()
            expert_module.gate_proj = gate_ups[2 * expert_idx]
            expert_module.up_proj = gate_ups[2 * expert_idx + 1]
            expert_module.down_proj = downs[expert_idx]
            expert_modules.append(expert_module)

        experts = QuarkExperts(self, expert_modules)
        experts.has_bias = self.gate_up_proj.bias is not None
        return experts


@contextmanager
def skip_fused_experts_compute(root: nn.Module) -> Generator[None, None, None]:
    """Skip fused-expert GEMMs inside ``root`` (return zeros).

    GPTQ-family Hessian collection runs the whole decoder layer for every
    ``inside_layer_modules`` entry. Attention and dense-MLP modules only need
    activations computed before the residual-parallel MoE branch (Gemma4:
    experts read the post-attn residual, not MLP output). Collects for
    ``experts.*`` must not use this.
    """
    modules = [m for m in root.modules() if isinstance(m, QuantFusedExperts)]
    for module in modules:
        module._skip_compute = True
    try:
        yield
    finally:
        for module in modules:
            module._skip_compute = False
