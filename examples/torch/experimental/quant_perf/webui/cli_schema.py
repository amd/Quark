#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Bindings to the Quark Quant-Perf definitions the UI reuses.

The form is generated from ``quark-quant-perf``'s own parser
(``quark.experimental.torch.quant_perf.cli.build_parser``) and the precision modes come from its
search tables. Both import in about 0.1 s without torch, vLLM or AITER; nothing here touches a GPU.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

WEBUI_DIR = Path(__file__).resolve().parent
EXAMPLE_DIR = WEBUI_DIR.parent
REPO_DIR = EXAMPLE_DIR.parents[3]
QP_COMMAND = "quark-quant-perf"
QP_MODULE = "quark.experimental.torch.quant_perf.cli"
MOCK_DIR = WEBUI_DIR / "mock_quant_perf"
MOCK_BIN = MOCK_DIR / "bin"
KV_CACHE_MODES = ["native", "fp8"]


@dataclass
class QuarkBindings:
    parser: argparse.ArgumentParser
    gpu_types: list[str]
    layer_modes: dict[str, list[str]]  # gpu type -> selectable quantized layer modes (native is implied)
    default_layer_modes: dict[str, list[str]]  # gpu type -> modes searched when none are named
    mock: bool
    scenarios: dict[str, str] = field(default_factory=dict)  # mock scenario name -> description
    load_seconds: float = 0.0
    # quark-quant-perf's Namespace -> Spec conversion; raises ValueError for configurations the CLI rejects.
    build_spec: Callable[[argparse.Namespace], Any] | None = None


def mock_scenarios() -> dict[str, str]:
    scenarios = {}
    for path in sorted((MOCK_DIR / "scenarios").glob("*.json")):
        scenarios[path.stem] = str(json.loads(path.read_text(encoding="utf-8")).get("description", ""))
    return scenarios


def load_bindings(*, mock: bool) -> QuarkBindings:
    start = time.monotonic()
    from quark.experimental.torch.quant_perf.cli import build_parser
    from quark.experimental.torch.quant_perf.orchestration.spec_factory import build_spec_from_args
    from quark.experimental.torch.quant_perf.quantize.search import _DEFAULT_LAYER_MODES, _GPU_TYPE_TO_QUARK_HARDWARE

    parser = build_parser()
    parser.prog = QP_COMMAND
    gpu_types = next(list(a.choices) for a in parser._actions if a.dest == "gpu_type" and a.choices)
    defaults, selectable = {}, {}
    for gpu_type in gpu_types:
        hardware = _GPU_TYPE_TO_QUARK_HARDWARE[gpu_type]
        defaults[gpu_type] = list(_DEFAULT_LAYER_MODES[hardware])
        # Explicit candidates may re-add mxfp6_e2m3 on gfx950 (quant_perf session/spec.py); native is implied.
        selectable[gpu_type] = [m for m in defaults[gpu_type] if m != "native"] + (
            ["mxfp6_e2m3"] if hardware == "mi355" else []
        )
    return QuarkBindings(
        parser=parser,
        gpu_types=gpu_types,
        layer_modes=selectable,
        default_layer_modes=defaults,
        mock=mock,
        scenarios=mock_scenarios() if mock else {},
        load_seconds=time.monotonic() - start,
        build_spec=build_spec_from_args,
    )


class BindingsLoader:
    """Loads bindings once in a background thread so the server can start serving immediately."""

    def __init__(self, *, mock: bool) -> None:
        self.mock = mock
        self._event = threading.Event()
        self._bindings: QuarkBindings | None = None
        self.error: str | None = None
        self._thread = threading.Thread(target=self._load, name="quark-bindings", daemon=True)

    def start(self) -> BindingsLoader:
        if not self._thread.is_alive() and not self._event.is_set():
            with contextlib.suppress(RuntimeError):  # already started
                self._thread.start()
        return self

    def _load(self) -> None:
        try:
            self._bindings = load_bindings(mock=self.mock)
        except BaseException as exc:  # surfaced to the UI instead of killing the server
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self._event.set()

    @property
    def ready(self) -> bool:
        return self._bindings is not None

    def get(self, timeout: float | None = None) -> QuarkBindings | None:
        self._event.wait(timeout)
        return self._bindings
