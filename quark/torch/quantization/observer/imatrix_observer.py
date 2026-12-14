#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023-2026 The ggml authors
# SPDX-License-Identifier: MIT
#
"""Importance-weighted observers: llama.cpp's imatrix scale search for uniform integer grids, and a block-scale
search for fp4 (E2M1) MX/nvfp4 weights.

The integer search ports ``make_qx_quants`` (symmetric) and ``make_qkx3_quants`` (asymmetric) from
``ggml/src/ggml-quants.c`` at ``749f688fc``, with the imatrix ``E[a^2]`` as the weight and without
llama.cpp's extra ``sqrt(sigma2 + x^2)`` factor. Without an imatrix it is :class:`PerGroupMinMaxObserver`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import quark.torch.kernel
from quark.common.utils.log import ScreenLogger
from quark.torch.quantization.config.type import Dtype, QSchemeType, ZeroPointType
from quark.torch.quantization.observer.observer import PerBlockMXObserver, PerGroupMinMaxObserver
from quark.torch.quantization.utils import reshape_to_blocks

if TYPE_CHECKING:
    from quark.torch.quantization.config.config import QTensorConfig

__all__ = ["PerBlockMXWeightedObserver", "PerGroupWeightedObserver", "mx_search_supports", "weighted_search_supports"]

logger = ScreenLogger(__name__)

# llama.cpp's search grids, `ggml-quants.c`: `make_qx_quants` sweeps `is` over [-9, 9]
# skipping 0, `make_qkx3_quants` sweeps [0, nstep] with these rmin/rdelta.
_SYMMETRIC_GRID = [is_ for is_ in range(-9, 10) if is_ != 0]
_ASYMMETRIC_RMIN = -0.9
_ASYMMETRIC_RDELTA = 0.05
_ASYMMETRIC_NSTEP = 36

_SUPPORTED_DTYPES = {Dtype.int2, Dtype.uint2, Dtype.int4, Dtype.uint4, Dtype.int8, Dtype.uint8}


def weighted_search_supports(dtype: Dtype, group_size: int) -> bool:
    """Whether the weighted search covers ``(dtype, group_size)``; shared by the observer swap and the observer."""
    return dtype in _SUPPORTED_DTYPES and group_size > 0


class PerGroupWeightedObserver(PerGroupMinMaxObserver):
    """Per-group observer minimizing ``sum_j w_j * (x_j - dequant(quant(x_j)))^2`` with ``w`` the imatrix
    entry of ``x_j``'s input channel, attached by ``imatrix_apply``."""

    def __init__(
        self, qspec: QTensorConfig, device: torch.device | None = None, eps: float = torch.finfo(torch.float32).eps
    ) -> None:
        super().__init__(qspec, device, eps)
        # `(in_features,)`; not a buffer, it is not part of the quantized model.
        self.importance: torch.Tensor | None = None
        # Held from `forward` to `calculate_qparams` only, as in `PerChannelPowOf2MinMSEObserver`.
        self.original_tensor: torch.Tensor | None = None

    def group_view(self, x: torch.Tensor) -> torch.Tensor:
        """``(n_groups, group_size)``, the layout `PerGroupMinMaxObserver._forward` computes scales over."""
        return x.transpose(self.ch_axis, -1).reshape(-1, self.group_size)

    def forward(self, x_orig: torch.Tensor) -> torch.Tensor:
        if x_orig.numel() == 0:
            return x_orig
        _ = super().forward(x_orig)  # initializes min_val/max_val and group_count
        if self.importance is not None:
            self.original_tensor = x_orig.detach()
        return x_orig

    def calculate_qparams(self, min_val: torch.Tensor, max_val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tensor, importance = self.original_tensor, self.importance
        self.original_tensor = None  # to save memory

        if importance is None or tensor is None or not weighted_search_supports(self.dtype, self.group_size):
            return super().calculate_qparams(min_val, max_val)

        x, w = self._grouped_weights(tensor, importance)
        scale, zero_point = self._weighted_qparams(x, w)
        searched = (scale.reshape(-1, self.group_count), zero_point.reshape(-1, self.group_count))
        return self._keep_better(tensor, w, searched, super().calculate_qparams(min_val, max_val))

    def _keep_better(
        self,
        tensor: torch.Tensor,
        w: torch.Tensor,
        searched: tuple[torch.Tensor, torch.Tensor],
        baseline: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per group, keep the qparams with the lower *deployed* error.

        The search scores a continuous ``(scale, offset)``; the kernel deploys it through its own
        rounding (and a rounded integer zero point), and can end up worse than min/max, so min/max is
        replaced only where the search is not worse. llama.cpp has no counterpart to compare against:
        ``make_qkx3_quants`` ranks trials against a min/max incumbent *inside* its search, which
        ``_search_asymmetric`` already does, and it has no notion of a deployed error.
        """
        # `<=`: a tie keeps the search result. `PerBlockMXWeightedObserver._search` takes the opposite
        # default; flipping this one would also move the symmetric path's zero-importance groups off
        # their searched seed, which is not what QUARK-2095 is about.
        better = (self._deployed_error(tensor, w, searched) <= self._deployed_error(tensor, w, baseline)).reshape(
            -1, self.group_count
        )
        return (
            torch.where(better, searched[0], baseline[0].to(searched[0].dtype)),
            torch.where(better, searched[1], baseline[1].to(searched[1].dtype)),
        )

    def _deployed_error(
        self, tensor: torch.Tensor, w: torch.Tensor, qparams: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """Per-group weighted squared error of ``tensor`` through the kernel `ScaledFakeQuantize` runs,
        so that ties round exactly as deployed."""
        scale, zero_point = qparams
        zero_point_dtype = torch.float32 if self.zero_point_type == ZeroPointType.float32 else torch.int32
        dequantized = quark.torch.kernel.scaled_fake_quantize(  # type: ignore[attr-defined]
            self.dtype.value,
            tensor,
            scale,
            zero_point.to(zero_point_dtype),
            self.ch_axis,
            self.group_size,
            self.quant_min,
            self.quant_max,
            getattr(self.qspec.round_method, "value", None),
            QSchemeType.per_group.value,
            None,
        )
        residual = self.group_view(dequantized.float()) - self.group_view(tensor.float())
        return (w * residual * residual).sum(dim=1)

    def _grouped_weights(self, tensor: torch.Tensor, importance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(x, w)``, both ``(n_groups, group_size)``: ``w = E[a^2]`` is the diagonal Hessian of the layer.
        ``importance`` has one entry per input channel, the weight's last dimension, whatever ``ch_axis`` is."""
        x = self.group_view(tensor.float())
        return x, self.group_view(importance.to(tensor.device, torch.float32).expand(tensor.shape))

    def _weighted_qparams(self, x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        eps = self.eps.to(x.device, torch.float32)
        if self.symmetric:
            scale = self._search_symmetric(x, w, eps)
            zero_point = torch.zeros(scale.shape, dtype=torch.int32, device=scale.device)
        else:
            scale, offset, assignment = self._search_asymmetric(x, w, eps)
            # The search's codes are in [0, nmax], the kernel's in [quant_min, quant_max], as in
            # `calculate_int_quant_params`.
            if self.zero_point_type == ZeroPointType.float32:
                zero_point = self.quant_min - offset / scale
            else:
                # Round the zero point, then refit the scale to it.
                zero_point = torch.clamp(self.quant_min - torch.round(offset / scale), self.quant_min, self.quant_max)
                scale = self._refit_scale(x, w, assignment, zero_point, scale, eps)
                zero_point = zero_point.to(torch.int32)
        return scale.to(self.scale_torch_dtype), zero_point

    def _search_symmetric(self, x: torch.Tensor, w: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """``make_qx_quants``: per trial rounding ``l``, the best scale is ``sum(w*x*l)/sum(w*l*l)`` and the
        error is minimal where ``sumlx^2/suml2`` is maximal."""
        nmax = float(max(abs(self.quant_min), self.quant_max))
        amax = x.abs().amax(dim=1, keepdim=True).clamp(min=eps)

        best_scale = amax / nmax
        # No incumbent: the first valid candidate displaces the min/max seed; `_keep_better` compares.
        best_score = torch.full((x.shape[0], 1), -1.0, device=x.device, dtype=torch.float32)
        for is_ in [0, *_SYMMETRIC_GRID]:
            iscale = (nmax + 0.1 * is_) / amax
            quantized = torch.clamp(torch.round(x * iscale), self.quant_min, self.quant_max)
            sumlx = (w * x * quantized).sum(dim=1, keepdim=True)
            suml2 = (w * quantized * quantized).sum(dim=1, keepdim=True)
            candidate_scale = sumlx / suml2.clamp(min=eps)
            # `sumlx > 0` rejects a non-positive scale, which Quark cannot store. `iscale` is always
            # positive here (`nmax >= 2` exceeds the widest grid offset, 0.9), so it only triggers when every
            # non-zero code has zero importance; llama.cpp checks `suml2 > 0` only.
            valid = (suml2 > 0) & (sumlx > 0)
            score = torch.where(suml2 > 0, sumlx * sumlx / suml2.clamp(min=eps), torch.zeros_like(suml2))
            better = valid & (score > best_score)
            best_score = torch.where(better, score, best_score)
            best_scale = torch.where(better, candidate_scale, best_scale)
        return best_scale.squeeze(1).clamp(min=eps)

    def _search_asymmetric(
        self, x: torch.Tensor, w: torch.Tensor, eps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``make_qkx3_quants``: 2x2 weighted least squares for (scale, offset) per trial rounding.
        Also returns the winning rounding, to refit the scale to an integer zero point."""
        nmax = float(self.quant_max - self.quant_min)
        # `min` is pinned to <= 0 so that zero stays representable, as in the C.
        group_min = x.amin(dim=1, keepdim=True).clamp(max=0.0)
        group_max = x.amax(dim=1, keepdim=True)
        span = (group_max - group_min).clamp(min=eps)

        best_scale = span / nmax
        # Each trial starts from the last winner's offset, as `ggml-quants.c:1068` does.
        best_offset = group_min.clone()
        best_assignment = torch.clamp(torch.round((x - group_min) * nmax / span), 0.0, nmax)
        residual = best_scale * best_assignment + best_offset - x
        best_error = (w * residual * residual).sum(dim=1, keepdim=True)
        sum_w = w.sum(dim=1, keepdim=True)
        sum_x = (w * x).sum(dim=1, keepdim=True)

        for step in range(_ASYMMETRIC_NSTEP + 1):
            span = (group_max - best_offset).clamp(min=eps)
            iscale = (_ASYMMETRIC_RMIN + _ASYMMETRIC_RDELTA * step + nmax) / span
            quantized = torch.clamp(torch.round(iscale * (x - best_offset)), 0.0, nmax)
            sum_l = (w * quantized).sum(dim=1, keepdim=True)
            sum_l2 = (w * quantized * quantized).sum(dim=1, keepdim=True)
            sum_xl = (w * x * quantized).sum(dim=1, keepdim=True)

            determinant = sum_w * sum_l2 - sum_l * sum_l
            safe_determinant = torch.where(determinant > 0, determinant, torch.ones_like(determinant))
            trial_scale = (sum_w * sum_xl - sum_x * sum_l) / safe_determinant
            trial_offset = (sum_l2 * sum_x - sum_l * sum_xl) / safe_determinant
            # A positive offset would clip the group away from zero: pin it and re-solve the scale.
            positive = trial_offset > 0
            trial_offset = torch.where(positive, torch.zeros_like(trial_offset), trial_offset)
            trial_scale = torch.where(positive, sum_xl / sum_l2.clamp(min=eps), trial_scale)

            residual = trial_scale * quantized + trial_offset - x
            error = (w * residual * residual).sum(dim=1, keepdim=True)
            # `trial_scale > 0` is not in llama.cpp: Quark's scale must be positive.
            better = (error < best_error) & (determinant > 0) & (trial_scale > 0)
            best_scale = torch.where(better, trial_scale, best_scale)
            best_offset = torch.where(better, trial_offset, best_offset)
            best_assignment = torch.where(better, quantized, best_assignment)
            best_error = torch.where(better, error, best_error)

        return best_scale.squeeze(1).clamp(min=eps), best_offset.squeeze(1), best_assignment

    def _refit_scale(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        assignment: torch.Tensor,
        zero_point: torch.Tensor,
        scale: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        """Least-squares scale for an integer zero point; code = ``assignment + quant_min``.

        Falls back to the search's ``scale`` where the fit is unusable: a non-positive denominator, meaning
        every channel carrying importance has landed on the zero point, or a non-positive numerator, which
        fits a negative scale that Quark cannot store -- the rejection ``_search_symmetric``'s ``sumlx > 0``
        and ``_search_asymmetric``'s ``trial_scale > 0`` already make.
        """
        centered = assignment + self.quant_min - zero_point.reshape(-1, 1)
        numerator = (w * x * centered).sum(dim=1, keepdim=True)
        denominator = (w * centered * centered).sum(dim=1, keepdim=True)
        solvable = (denominator > 0) & (numerator > 0)
        # Not `clamp(min=eps)`: an imatrix is not normalized, so a positive denominator can be below `eps`,
        # and clamping would replace the fit rather than guard the division.
        fitted = numerator / torch.where(solvable, denominator, 1.0)
        return torch.where(solvable, fitted, scale.reshape(-1, 1)).squeeze(1).clamp(min=eps)


# E2M1 magnitudes, the midpoints between them and where an exact midpoint rounds (half to even).
_FP4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_FP4_MIDPOINT_TIES = (0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0)

# Block-scale candidates as multiples of the rule's scale, over [1/8, 2] at the stored format's resolution:
# powers of two for e8m0 (MXFP4), eight steps per binade for a scale with a mantissa (nvfp4, amdfp4).
_E8M0_SCALE_RATIOS = (0.125, 0.25, 0.5, 1.0, 2.0)
_E4M3_SCALE_RATIOS = tuple(2.0**k * (1.0 + j / 8.0) for k in (-3, -2, -1, 0) for j in range(8)) + (2.0,)
_MANTISSA_SCALE_FORMATS = ("float32", "e4m3", "e5m3")


def mx_search_supports(qspec: QTensorConfig) -> bool:
    """Static fp4 weights only: a dynamic scale is recomputed by the shipped rule at run time."""
    return qspec.dtype == Dtype.fp4 and not qspec.is_dynamic


def _quantize_fp4_e2m1(values: torch.Tensor) -> torch.Tensor:
    """Round to the nearest E2M1 value, ties to even; pure torch, as the `_C.so` kernels may be CPU-only."""
    magnitude = values.abs()
    midpoints, ties, codebook = (
        torch.tensor(table, device=values.device, dtype=torch.float32)
        for table in (_FP4_MIDPOINTS, _FP4_MIDPOINT_TIES, _FP4_MAGNITUDES)
    )
    index = torch.bucketize(magnitude, midpoints, right=True)
    lower = (index - 1).clamp(min=0)
    on_midpoint = (index > 0) & (midpoints[lower] == magnitude)
    quantized = torch.where(on_midpoint, ties[lower], codebook[index])
    return torch.copysign(quantized, values)


class PerBlockMXWeightedObserver(PerBlockMXObserver):
    """fp4 block observer that picks, per block, the candidate scale with the lowest
    ``sum_j w_j * (x_j - dequant(quant(x_j)))^2``; without an imatrix it is :class:`PerBlockMXObserver`."""

    def __init__(
        self, qspec: QTensorConfig, device: torch.device | None = None, eps: float = torch.finfo(torch.float32).eps
    ) -> None:
        super().__init__(qspec, device, eps)
        self.importance: torch.Tensor | None = None
        # Per block, the searched scale over the rule's, in bf16, which holds every candidate ratio exactly; -1 where no
        # candidate's error is finite (e.g. an all-zero tensor) and the rule is kept. The scale is rebuilt from it.
        self.searched_ratio: torch.Tensor | None = None
        self.search_global_scale: torch.Tensor | None = None

    def is_ranked_at(self, global_scale: torch.Tensor) -> bool:
        """Whether no nvfp4 search needs re-ranking at ``global_scale``, whose dtype realignment computes in."""
        if self.searched_ratio is None or self.scale_format != "float32":
            return True
        assert self.search_global_scale is not None
        ranked = self.search_global_scale.dtype == global_scale.dtype
        return ranked and torch.equal(global_scale.to(self.amax.device).reshape(()), self.search_global_scale)

    def rank_at(self, global_scale: torch.Tensor, weight: torch.Tensor | None = None, name: str = "a layer") -> None:
        """Re-rank nvfp4's candidates at the deployed ``global_scale``: `shared_scale_groups` takes it over sibling layers,
        a non-float32 scale stage rounds it. ``weight`` must be the tensor this observer saw; without it, the rule is
        kept."""
        if self.is_ranked_at(global_scale):
            return
        weight = None if weight is None or weight.is_meta else weight.detach().to(self.amax.device)
        block_amax = None if weight is None else reshape_to_blocks(weight, self.block_size, self.axis).abs().amax(-1)
        if block_amax is None or not torch.equal(block_amax.float(), self.amax.float()):
            logger.warning(f"imatrix: {name} keeps the rule's fp4 scale: its observed weight is not available.")
            self.searched_ratio = None
        else:
            assert weight is not None and self.importance is not None
            global_scale = global_scale.to(self.amax.device).reshape(())
            self.searched_ratio = self._search(weight, self.importance, global_scale)

    def searched_amax(self, global_scale: torch.Tensor) -> torch.Tensor:
        """The block amax of the searched scale: two-stage realignment rebuilds the scale from it at the deployed
        ``global_scale``, which `rank_at` must have ranked it at."""
        self.rank_at(global_scale)
        return self.amax if self.searched_ratio is None else self.amax * self.searched_ratio.float().abs()

    def forward(self, x_orig: torch.Tensor) -> torch.Tensor:
        out = super().forward(x_orig)
        if self.importance is not None and mx_search_supports(self.qspec):
            self.searched_ratio = self._search(x_orig.detach(), self.importance)
        return out

    def calculate_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        # The rule's dtypes and zero point; the searched scale rebuilt from the block amax, as `_search` computed it.
        scale, zero_point = super().calculate_qparams()
        if self.searched_ratio is None:
            return scale, zero_point
        assert self.search_global_scale is not None
        amax, ratio = self.amax.float(), self.searched_ratio.float()
        base = self.get_scale(amax=amax, eps=self.eps, scale_format=self.scale_format).float()
        searched = self._candidate(amax, base, ratio.abs(), self.search_global_scale)
        return torch.where(ratio > 0, searched, base).to(scale.dtype), zero_point

    def _candidate(
        self, amax: torch.Tensor, base: torch.Tensor, ratio: float | torch.Tensor, global_scale: torch.Tensor
    ) -> torch.Tensor:
        """``ratio`` times the rule's block scale ``base``, at the value that is deployed: amdfp4's single-stage scale
        is stored as e5m3, nvfp4's float32 first stage is realigned to e4m3 at ``global_scale``."""
        if self.scale_format == "e5m3":
            return self.get_scale(amax=amax * ratio, eps=self.eps, scale_format="e5m3").float()
        if self.scale_format == "float32":
            return (amax * ratio / (global_scale * 6)).to(torch.float8_e4m3fn).float() * global_scale
        return base * ratio

    def _search(
        self, x: torch.Tensor, importance: torch.Tensor, global_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        blocks = reshape_to_blocks(x.float(), self.block_size, self.axis)
        # `importance` has one entry per input channel, the weight's last dimension, whatever the block axis is.
        w = reshape_to_blocks(importance.to(x.device, torch.float32).expand(x.shape), self.block_size, self.axis)
        amax = blocks.abs().amax(dim=-1)
        base = self.get_scale(amax=amax, eps=self.eps, scale_format=self.scale_format).float()
        # nvfp4's global scale, as its second stage observes it: from the unsearched amax, E2M1 max 6 x e4m3 max 448.
        # `rank_at` passes the deployed one, which may be a sibling's.
        if global_scale is None:
            global_scale, limit = amax.max() / (6 * 448), amax.max()
        else:
            global_scale = global_scale.to(x.device)
            limit = global_scale * 6 * 448
        self.search_global_scale = global_scale.to(self.amax.device)

        mantissa = self.scale_format in _MANTISSA_SCALE_FORMATS
        best_ratio = torch.full_like(base, -1.0)
        best_error = torch.full_like(base, float("inf"))
        # The rule comes first, so that a tie (e.g. a block whose importance is all zero) keeps it.
        for ratio in (1.0, *(_E4M3_SCALE_RATIOS if mantissa else _E8M0_SCALE_RATIOS)):
            candidate = self._candidate(amax, base, ratio, global_scale)
            residual = _quantize_fp4_e2m1(blocks / candidate.unsqueeze(-1)) * candidate.unsqueeze(-1) - blocks
            error = (w * residual * residual).sum(dim=-1)
            better = error < best_error
            if self.scale_format in ("float32", "e4m3") and ratio > 1.0:
                # The global scale is pinned to the (shared) tensor amax: a block scale above it overflows e4m3 to NaN.
                better &= amax * ratio <= limit
            best_ratio = torch.where(better, ratio, best_ratio)
            best_error = torch.where(better, error, best_error)
        return best_ratio.to(torch.bfloat16)
