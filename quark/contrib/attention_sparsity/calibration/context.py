#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""F.softmax monkeypatch used to observe skip-softmax sparsity during a real forward pass.

Temporarily wraps the ``forward`` method of every attention module (matched by name, like
``quark.torch.quantization.model_transformation.prepare_for_attention_quant`` does for
softmax quantization) so that, only for the duration of that module's own forward call,
``torch.nn.functional.softmax`` is replaced with a wrapper that inspects the pre-softmax
score tensor passed in, then forwards to the original ``softmax`` unchanged. No Q/K/V is
captured; the model's real output is untouched, only observed. Patching by module name
(rather than patching `F.softmax` globally for an entire forward pass and filtering
intercepted tensors by shape) avoids misattributing an unrelated 4D tensor passed to
`F.softmax` elsewhere in the model (e.g. an MoE router's own gating softmax) to attention.

This requires the model to run with ``attn_implementation="eager"``: fused
backends (SDPA, FlashAttention) never call ``F.softmax`` as a distinct step,
so there is nothing for this monkeypatch to intercept.
"""

from __future__ import annotations

import contextlib
import functools
import sys
from collections.abc import Callable, Iterator

import torch
import torch.nn.functional as F

from quark.contrib.attention_sparsity.calibration.calibrator import DynamicThresholdCalibrator
from quark.contrib.attention_sparsity.methods.flash_skip_softmax import FlashSkipSoftmax as FlashSkipSoftmax


def _is_attention_module_name(name: str) -> bool:
    return name.endswith("attn") or name.endswith("attention")


@contextlib.contextmanager
def record_softmax_sparsity(
    model: torch.nn.Module,
    calibrator: DynamicThresholdCalibrator,
    threshold_trials: list[float],
    block_size: int = 64,
    query_block_size: int = 1,
) -> Iterator[None]:
    """
    Temporarily wrap every attention module's ``forward`` (matched by name ending in ``attn``
    or ``attention``) so that, only during that module's own call, ``torch.nn.functional.
    softmax`` is replaced to observe skip-softmax sparsity for every 4D score tensor it is
    called with, while leaving the wrapped code's real output unchanged.

    Averages sparsity across every call intercepted within this context (one per attention
    module invocation, all sharing the same key/value length) and, when the context exits,
    records a single ``(threshold, seq_len, sparsity)`` observation per threshold into
    ``calibrator`` -- matching NVIDIA Model Optimizer's own per-forward-pass (not per-layer)
    aggregation (``DynamicThresholdCalibrator.calibrate``'s ``_extract_calibration_stats``).
    Per-layer sparsity is known to vary substantially layer-to-layer; treating each layer as
    an independent calibration point would pollute the fit with that layer-identity variance
    instead of the threshold/context-length relationship calibration is meant to capture.

    Open one ``with record_softmax_sparsity(...)`` block per forward pass at a single key/value
    length (one prefill chunk, or one decode step) -- never around multiple forward passes at
    different lengths. This is enforced: if the intercepted calls within one context do not all
    share the same key/value length (e.g. a model mixing full-attention and sliding-window
    layers, where different layers see different context lengths in the same forward pass),
    this raises rather than silently averaging across them, since doing so would make the
    recorded scale_factor depend on which layer happened to run first.

    That quantization path installs its own, permanent ``F.softmax``-patching wrapper around
    every attention module's ``forward``
    (:func:`quark.torch.quantization.model_transformation.prepare_for_attention_quant`), which
    silently corrupts either side's observations if calibration runs on top of it (our hook
    stops seeing real scores for quantized layers, or our restore clobbers the quantizer's
    active patch mid-forward): composing the two safely is not yet supported, hence the
    upfront check below.

    :param torch.nn.Module model: The model being calibrated; only its attention modules
        (matched by name) are patched.
    :param DynamicThresholdCalibrator calibrator: Accumulator the averaged observation(s) are
        recorded into when this context exits.
    :param list[float] threshold_trials: Thresholds swept against every observed score tensor.
    :param int block_size: Key-dimension block size used for the skip-decision granularity.
    :param int query_block_size: Query-dimension tile size; a key block is only skippable for a
        tile if every row within it agrees. See :class:`FlashSkipSoftmax` for details.
    :raises RuntimeError: If the model is already quantized with ``softmax_quant_spec``
        (``model.quant_config.softmax_quant_spec is not None``), or if the intercepted calls
        within this context do not all share one key/value length.
    """
    quant_config = getattr(model, "quant_config", None)
    if getattr(quant_config, "softmax_quant_spec", None) is not None:
        raise RuntimeError(
            "This model has softmax_quant_spec quantization applied (model.quant_config."
            "softmax_quant_spec is not None). Running attention-sparsity calibration on top of "
            "that is not supported yet: both patch torch.nn.functional.softmax around each "
            "attention module's forward, and the two patches silently corrupt each other's "
            "observations/output instead of raising. Calibrate on an unquantized model."
        )

    method = FlashSkipSoftmax(block_size=block_size, query_block_size=query_block_size)
    accumulated: list[list[float]] = [[] for _ in threshold_trials]
    seq_lens_seen: list[int] = []

    def sparse_softmax(input: torch.Tensor, dim: int | None = None, *args: object, **kwargs: object) -> torch.Tensor:
        if input.ndim == 4:
            seq_lens_seen.append(input.shape[-1])
            sparsities = method.calculate_sparsities(input, threshold_trials)
            for values, sparsity in zip(accumulated, sparsities, strict=True):
                values.append(sparsity)
        return original_softmax(input, dim, *args, **kwargs)

    original_softmax = F.softmax

    def make_wrapped_forward(original_forward: Callable[..., object]) -> Callable[..., object]:
        @functools.wraps(original_forward)
        def wrapped_forward(*args: object, **kwargs: object) -> object:
            F.softmax = sparse_softmax
            try:
                return original_forward(*args, **kwargs)
            finally:
                F.softmax = original_softmax

        return wrapped_forward

    patched = [(module, module.forward) for name, module in model.named_modules() if _is_attention_module_name(name)]
    for module, original_forward in patched:
        module.forward = make_wrapped_forward(original_forward)

    try:
        yield
    finally:
        for module, original_forward in patched:
            module.forward = original_forward
        if seq_lens_seen:
            distinct_seq_lens = sorted(set(seq_lens_seen))
            if len(distinct_seq_lens) > 1:
                # Don't raise over a real exception already propagating from the with-block
                # body (e.g. a CUDA OOM partway through the forward pass): that would replace
                # it with this unrelated RuntimeError, hiding the actual bug.
                if sys.exc_info()[0] is None:
                    raise RuntimeError(
                        f"Observed {len(distinct_seq_lens)} different key/value lengths within "
                        f"a single forward pass ({distinct_seq_lens}), e.g. from a model mixing "
                        "full-attention and sliding-window layers. Calibrating models with "
                        "mixed key/value lengths is not supported yet."
                    )
            else:
                seq_len = seq_lens_seen[0]
                averaged = [sum(values) / len(values) for values in accumulated]
                calibrator.add_observations(thresholds=threshold_trials, seq_len=seq_len, sparsities=averaged)
