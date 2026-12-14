# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Start lm-eval where ONNX Runtime can use its GPU provider, and stop if it still cannot.

quark-eval runs this file with lm-eval's interpreter in place of ``python -m lm_eval``:
``python onnx_launch.py <cuda|cuda12|rocm> <ExecutionProviderName or ""> <lm_eval arguments...>``. In this
process, before lm-eval starts:

1. On CUDA, ``onnxruntime.preload_dlls()`` loads the CUDA and cuDNN libraries the venv's
   ``nvidia-*`` wheels carry (ONNX Runtime knows their layout for its CUDA version). torch loads
   them itself, but ONNX Runtime and ONNX Runtime GenAI look only on the library path, so without
   this they cannot initialize the CUDA provider.
   TODO(EleutherAI/lm-evaluation-harness#4486): drop this once lm-eval preloads them itself.
   On ROCm, importing ``quark_hip_ep.lm_eval_plugin`` (the quark-hip-ep wheel) points ONNX Runtime
   GenAI's amdgpu provider at hip-ep, and has the model freed at exit before ONNX Runtime GenAI
   unloads hip-ep, which would otherwise crash the process after the results are written.
2. With a provider name, a session on a tiny model must be on that provider. ONNX Runtime falls
   back to its CPU provider, with only a log line, when the requested one cannot initialize, and
   lm-eval's ``--model onnxruntime`` keeps CPU as a fallback; a different provider gives different
   numbers, so the run stops instead. The name is empty for a model that raises by itself
   (``onnxruntime-genai``).
"""

from __future__ import annotations

import base64
import contextlib
import importlib
import logging
import os
import runpy
import sys
import traceback
from typing import NoReturn

log = logging.getLogger("onnx_launch")

# A 65-byte ONNX model, base64: one Identity node on a float vector.
_MODEL = "CAg6NwoQCgF4EgF5IghJZGVudGl0eRIBZ1oPCgF4EgoKCAgBEgQKAggBYg8KAXkSCgoICAESBAoCCAFCBAoAEA0="


def verify(provider: str) -> bool:
    import onnxruntime as ort

    used = ort.InferenceSession(base64.b64decode(_MODEL), providers=[provider, "CPUExecutionProvider"]).get_providers()
    if used[0] != provider:
        log.error(
            "ONNX Runtime did not initialize %s and fell back to %s; results from another execution provider "
            "are not comparable, so the run stops. Its libraries may be missing.",
            provider,
            used,
        )
        return False
    log.info("execution provider in use: %s", used[0])
    return True


def _exit_without_teardown(code: int) -> NoReturn:
    """End the process now, with ``code``, without Python's interpreter teardown.

    lm-eval has written its results by the time it returns. What follows crashes on a ROCm GPU (a
    segmentation fault or abort on Linux, an access violation on Windows) when torch's HIP runtime is
    initialized, as lm-eval's is, and an onnxruntime-genai Generator or model is still alive when the
    interpreter tears down (reproduced on an MI300X: with both, every run crashed; with either
    missing, none did). lm-eval's are: a traceback transformers keeps holds the frames that made
    them. Neither collecting garbage at exit nor keeping the EP library loaded changes it. Nothing is
    left to flush but the logging handlers and the standard streams.
    """
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def main(accelerator: str, provider: str, lm_eval_args: list[str]) -> int:
    if accelerator == "rocm":
        import quark_hip_ep.lm_eval_plugin  # noqa: F401  (sets AMDGPU_EP_PATH)

        log.info("set up hip-ep for ONNX Runtime GenAI's amdgpu provider: %s", os.environ["AMDGPU_EP_PATH"])
    else:
        # torch first (lm-eval imports it too, moments later): it loads the venv's CUDA runtime into
        # this process, which ONNX Runtime's CUDA 12 build (cuda12) links at import and looks for only
        # on the library path (libcudart.so.12).
        with contextlib.suppress(ImportError):
            importlib.import_module("torch")
        import onnxruntime as ort

        ort.preload_dlls()
        log.info("preloaded the CUDA and cuDNN libraries from the venv")
    if provider and not verify(provider):
        return 1
    sys.argv = ["lm_eval", *lm_eval_args]
    code = 0
    try:
        runpy.run_module("lm_eval", run_name="__main__", alter_sys=True)
    except SystemExit as stop:
        code = stop.code if isinstance(stop.code, int) else int(stop.code is not None)
        if isinstance(stop.code, str):
            print(stop.code, file=sys.stderr)
    except BaseException as error:
        if accelerator != "rocm":
            raise
        # A failed or interrupted run still has live GPU objects: report it as Python would, then
        # leave without the teardown that would crash on top of the real error.
        traceback.print_exc()
        code = 130 if isinstance(error, KeyboardInterrupt) else 1
    if accelerator == "rocm":
        _exit_without_teardown(code)
    return code


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
