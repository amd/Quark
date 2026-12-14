#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Activation-absmax capture for MiniMax-H3, injected into the diffusion worker.

vLLM-Omni runs the transformer in a ``multiproc_executor`` subprocess, so hooks
registered from the driver process never see it.  Python imports
``sitecustomize`` in *every* interpreter it starts, which makes this the one
injection point that works regardless of process topology.  Activate it by
putting this directory on ``PYTHONPATH`` and setting ``H3_CALIB_OUT``::

    PYTHONPATH=calib_hook H3_CALIB_OUT=calib/absmax python calibrate.py ...

With ``use_gptq=False`` and ``search_alpha=False``, ``SVDQuantProcessor``
consumes exactly one calibration statistic: ``ActivationSmoother.activation_max``,
the per-input-channel absmax of each linear's input, max-reduced over all
calibration batches.  So that is all this captures -- one K-vector per layer, a
few MB in total, instead of the gigabytes of cached activations an ``alpha``
search would need.

Each process writes ``<H3_CALIB_OUT>.rank<N>.pt``;
``export_minimax_h3_svdquant.py`` max-reduces across whatever shards it finds.
"""

from __future__ import annotations

import atexit
import importlib.abc
import importlib.util
import os
import sys
import threading

_OUT = os.environ.get("H3_CALIB_OUT")
_DUMP_EVERY = int(os.environ.get("H3_CALIB_DUMP_EVERY", "7"))
_TARGET = "vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer"

if _OUT:
    _state: dict = {"absmax": {}, "forwards": 0}
    _lock = threading.Lock()

    def _install(model) -> None:
        import torch
        from vllm.model_executor.layers.linear import LinearBase

        absmax = _state["absmax"]

        def make_hook(name: str):
            def hook(module, args, kwargs):
                # `or` on a tensor would raise, so pick the first present key
                # rather than chaining truthiness.
                inp = args[0] if args else None
                if inp is None:
                    for key in ("x", "input_", "input"):
                        if key in kwargs:
                            inp = kwargs[key]
                            break
                if not isinstance(inp, torch.Tensor):
                    return
                cur = inp.detach().reshape(-1, inp.shape[-1]).abs().amax(dim=0).float()
                with _lock:
                    prev = absmax.get(name)
                    absmax[name] = cur if prev is None else torch.maximum(prev, cur)

            return hook

        n = 0
        for name, module in model.named_modules():
            if isinstance(module, LinearBase):
                module.register_forward_pre_hook(make_hook(name), with_kwargs=True)
                n += 1
        print(f"[h3-calib] hooked {n} linear layers", file=sys.stderr, flush=True)

    def _dump() -> None:
        import torch

        with _lock:
            if not _state["absmax"]:
                return
            payload = {
                "absmax": {k: v.cpu() for k, v in _state["absmax"].items()},
                "forwards": _state["forwards"],
            }
        rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or "0"
        path = f"{_OUT}.rank{rank}.pt"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(payload, path)
        print(
            f"[h3-calib] wrote {len(payload['absmax'])} layers ({payload['forwards']} forwards) -> {path}",
            file=sys.stderr,
            flush=True,
        )

    def _patch(module) -> None:
        cls = module.MiniMaxH3DiTModel
        if getattr(cls, "_h3_calib_patched", False):
            return
        original = cls.forward

        def forward(self, *args, **kwargs):
            if not getattr(self, "_h3_calib_hooked", False):
                self._h3_calib_hooked = True
                _install(self)
                atexit.register(_dump)
            with _lock:
                _state["forwards"] += 1
                due = _state["forwards"] % _DUMP_EVERY == 0
            out = original(self, *args, **kwargs)
            # The engine tears the worker down with a signal, so atexit is not
            # guaranteed to fire -- checkpoint as we go.  The payload is only a
            # few MB (one K-vector per layer).
            if due:
                _dump()
            return out

        cls.forward = forward
        cls._h3_calib_patched = True
        print("[h3-calib] patched MiniMaxH3DiTModel.forward", file=sys.stderr, flush=True)

    class _Loader(importlib.abc.Loader):
        """Delegate to the real loader, then patch -- no ordering guesswork."""

        def __init__(self, inner):
            self._inner = inner

        def create_module(self, spec):
            return self._inner.create_module(spec)

        def exec_module(self, module):
            self._inner.exec_module(module)
            _patch(module)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != _TARGET:
                return None
            # Re-enter find_spec with ourselves removed so the normal finders
            # resolve the real module, then wrap the loader they hand back.
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(fullname)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return None
            spec.loader = _Loader(spec.loader)
            return spec

    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
        sys.meta_path.insert(0, _Finder())
