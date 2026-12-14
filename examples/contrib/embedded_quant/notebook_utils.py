# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Select a working ONNX Runtime backend for the embedded quant tutorials."""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def select_notebook_provider(device: str = "auto") -> str:
    """Probe GPU initialization and execution before selecting its provider.

    Explicit GPU requests fail if unavailable; automatic selection reports
    failures and tries the next backend. CPU node placement remains allowed.
    """
    choices = {
        "auto": ["ROCMExecutionProvider", "CUDAExecutionProvider"],
        "rocm": ["ROCMExecutionProvider"],
        "cuda": ["CUDAExecutionProvider"],
        "cpu": [],
    }
    if device not in choices:
        raise ValueError("ORT_DEVICE must be 'auto', 'rocm', 'cuda', or 'cpu'.")
    available = ort.get_available_providers()
    print(f"Available ONNX Runtime providers: {available}")
    for provider in choices[device]:
        if provider not in available:
            if device != "auto":
                raise RuntimeError(f"{provider} is unavailable in this Jupyter kernel.")
            continue
        probe = onnx.helper.make_model(
            onnx.helper.make_graph(
                [onnx.helper.make_node("MatMul", ["x", "x"], ["y"])],
                "provider_probe",
                [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [2, 2])],
                [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 2])],
            ),
            opset_imports=[onnx.helper.make_opsetid("", 17)],
            ir_version=9,
        )
        try:
            session = ort.InferenceSession(probe.SerializeToString(), providers=[provider, "CPUExecutionProvider"])
            session.disable_fallback()
            if provider not in session.get_providers():
                raise RuntimeError(f"ONNX Runtime fell back to {session.get_providers()}")
            session.run(None, {"x": np.ones((2, 2), dtype=np.float32)})
        except Exception as exc:
            if device != "auto":
                raise RuntimeError(f"{provider} cannot initialize or execute: {exc}") from exc
            print(f"{provider} failed its execution probe: {exc}")
            continue
        print(f"Selected ONNX Runtime provider: {provider}")
        return provider
    if "CPUExecutionProvider" not in available:
        raise RuntimeError("No usable ONNX Runtime execution provider was found.")
    print("Selected ONNX Runtime provider: CPUExecutionProvider")
    return "CPUExecutionProvider"


def _cpu_custom_ops_library() -> str:
    """Preserve CPU support with older GPU Quark installations."""
    import torch

    import quark.onnx.operators.custom_ops as custom_ops
    from quark.onnx.operators.custom_ops import build_custom_ops, get_library_path

    custom_ops_dir = Path(custom_ops.__file__).resolve().parent
    libraries = list(custom_ops_dir.glob("_C_cpu*.so")) + list(custom_ops_dir.glob("_C_cpu*.pyd"))
    if len(libraries) > 1:
        raise RuntimeError(f"Multiple CPU custom-op libraries found: {libraries}")
    if libraries:
        return str(libraries[0])
    library = get_library_path("CPU")
    if Path(library).name.startswith("_C.") and (torch.version.hip is not None or torch.version.cuda is not None):
        resolver = getattr(build_custom_ops, "_get_cpu_ort_lib_path", None)
        if resolver is None:
            raise RuntimeError("This Quark installation does not provide a CPU custom-op resolver.")
        print("Resolving CPU custom operators; a C++ build may be required...")
        library = resolver()
    return library


def make_notebook_session(model_path: str, provider: str) -> ort.InferenceSession:
    """Register matching custom ops and reject silent GPU provider fallback."""
    model = onnx.load(model_path, load_external_data=False)
    options = ort.SessionOptions()
    if any(node.domain == "com.amd.quark" for node in model.graph.node):
        from quark.onnx.operators.custom_ops import get_library_path

        library = _cpu_custom_ops_library() if provider == "CPUExecutionProvider" else get_library_path("GPU")
        print(f"Quark custom-op library: {library}")
        options.register_custom_ops_library(library)
    providers = [provider]
    if provider != "CPUExecutionProvider":
        providers.append("CPUExecutionProvider")
    session = ort.InferenceSession(model_path, sess_options=options, providers=providers)
    session.disable_fallback()
    if provider not in session.get_providers():
        raise RuntimeError(f"{provider} did not initialize: {session.get_providers()}")
    return session
