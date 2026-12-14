# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Ask the library which execution provider an ONNX export runs on.

The e2e suite runs this file as a script with lm-eval's interpreter and environment (that venv
has lm-eval and ONNX Runtime, not quark-eval):
``python onnx_proof.py <engine> <export> <provider> <proof.json>``. It loads the export with
lm-eval's own model, as the run does, and writes what the library says to ``proof.json``:
onnxruntime's session lists the providers it is on, onnxruntime-genai's model its device type.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger("onnx_proof")


def _onnxruntime(export: str, provider: str) -> dict[str, Any]:
    # torch first, then preload_dlls(), as scripts/onnx_launch.py does for the run: ONNX Runtime's
    # CUDA 12 build links the CUDA runtime at import, which torch loads into the process.
    with contextlib.suppress(ImportError):
        importlib.import_module("torch")
    import onnxruntime as ort
    from lm_eval.models.onnxruntime_ort import _EP_ALIASES, ONNXRuntimeLM

    ort.preload_dlls()

    requested = _EP_ALIASES.get(provider.lower(), provider)  # a full name stays as written, as in lm-eval
    session = ONNXRuntimeLM(pretrained=export, execution_provider=provider).session
    return {
        "engine": "onnxruntime",
        "onnxruntime": ort.__version__,
        "requested": requested,
        "available": ort.get_available_providers(),
        "in_use": session.get_providers(),
        "provider_options": session.get_provider_options(),
    }


def _onnxruntime_genai(export: str, provider: str) -> dict[str, Any]:
    import importlib.util

    import onnxruntime
    import onnxruntime_genai as og
    from lm_eval.models.onnxruntime_genai import ONNXRuntimeGenAILM

    # As scripts/onnx_launch.py does for the run: hip-ep on ROCm, the CUDA libraries otherwise.
    ep_path = None
    if importlib.util.find_spec("quark_hip_ep") is not None:
        import quark_hip_ep
        import quark_hip_ep.lm_eval_plugin  # noqa: F401

        ep_path = os.environ["AMDGPU_EP_PATH"]
        wheel_ep = str(quark_hip_ep.EP_PATH)
    else:
        onnxruntime.preload_dlls()

    model = ONNXRuntimeGenAILM(pretrained=export, execution_provider=provider).model
    # CPU is always there; the others report themselves, except amdgpu: hip-ep, a plugin library
    # the ROCm build installs (quark-hip-ep), which onnxruntime-genai has no flag for. It is there
    # when the wheel's EP is the file onnxruntime-genai was pointed at.
    flags = {n[3:-10]: getattr(og, n)() for n in dir(og) if n.startswith("is_") and n.endswith("_available")}
    flags["amdgpu"] = ep_path is not None and Path(ep_path).samefile(wheel_ep)
    proof: dict[str, Any] = {
        "engine": "onnxruntime-genai",
        "onnxruntime_genai": og.__version__,
        "requested": provider,
        "available": ["cpu", *sorted(n for n, ok in flags.items() if ok)],
        "device_type": str(model.device_type),
    }
    if ep_path is not None:
        proof["amdgpu_ep_path"] = ep_path
    return proof


_ENGINES = {"onnxruntime": _onnxruntime, "onnxruntime-genai": _onnxruntime_genai}


def main(engine: str, export: str, provider: str, out: Path) -> None:
    proof = _ENGINES[engine](export, provider)
    out.write_text(json.dumps(proof, indent=2) + "\n")
    log.info("provider proof: %s", json.dumps(proof))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main(sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]))
