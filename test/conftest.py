#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import functools
import os

import pytest

# torch / quark are imported lazily so test collection works in stripped envs
# that don't pre-install them (e.g. tests that provision their own venvs).
# Import-time configuration that truly needs torch lives under the gate below.
try:
    import torch
    from packaging import version

    _HAS_TORCH = True
except ModuleNotFoundError:
    _HAS_TORCH = False


def pytest_addoption(parser):
    #  --limit option to limit the number of tests run, which is useful for debugging CI infra on a small subset of tests.
    parser.addoption("--limit", action="store", default=-1, type=int, help="tests limit")


def pytest_collection_modifyitems(session, config, items):
    limit = config.getoption("--limit")
    if limit >= 0:
        items[:] = items[:limit]


@pytest.fixture(autouse=True)
def _release_gpu_cache():
    yield
    # Loading several models across the suite leaves enough cached blocks behind to OOM a
    # single-GPU runner on a later from_pretrained. Gate on ``is_initialized()`` rather than
    # ``is_available()``, which would trigger hsa_init even for CPU-only tests.
    if _HAS_TORCH and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


@pytest.fixture
def env_vars():
    """
    Pytest fixture for managing environment variables with automatic cleanup.

    Usage:
        def test_example(env_vars):
            with env_vars(MY_VAR="value", OTHER_VAR="123"):
                # Environment variables are set
                assert os.getenv("MY_VAR") == "value"
            # Automatically restored after test
    """
    # NOTE: lazy import to avoid `torch.cuda.is_available()` call in `quark.common.utils.testing_utils`, that triggers `hsa_init`.
    try:
        from quark.common.utils.testing_utils import set_environment_variables
    except ModuleNotFoundError:
        set_environment_variables = None  # type: ignore[assignment]

    if set_environment_variables is None:
        pytest.skip("quark.common.utils.testing_utils not importable in this env")
    return set_environment_variables


class OnnxTarget:
    """Where a test runs Quark's ONNX custom-op kernels: the custom-op library build (``library_device``,
    as for ``get_library_path``) and the ONNX Runtime provider. Returned by the ``onnx_cpu`` and
    ``onnx_target`` fixtures."""

    def __init__(self, library_device: str, provider: str) -> None:
        self.library_device = library_device
        self.provider = provider

    def __repr__(self) -> str:
        return f"OnnxTarget({self.library_device!r}, {self.provider!r})"

    def session(self, model):  # type: ignore[no-untyped-def]
        """An ``InferenceSession`` of the ``onnx.ModelProto`` with Quark's custom ops, on this provider only."""
        import onnxruntime

        from quark.onnx.operators.custom_ops import get_library_path

        options = onnxruntime.SessionOptions()
        options.register_custom_ops_library(get_library_path(self.library_device))
        if self.provider != "CPUExecutionProvider":
            # ONNX Runtime would otherwise run a node the GPU provider does not take on the CPU,
            # and a GPU case would silently test the CPU kernel.
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        return onnxruntime.InferenceSession(model.SerializeToString(), options, providers=[self.provider])


def _onnx_gpu_target() -> OnnxTarget | None:
    import onnxruntime

    available = onnxruntime.get_available_providers()
    for device, provider in (("ROCM", "ROCMExecutionProvider"), ("CUDA", "CUDAExecutionProvider")):
        if provider in available:
            return OnnxTarget(device, provider)
    return None


@functools.cache
def _onnx_provider_problem(provider: str) -> str | None:
    """Why ``provider`` cannot run a one-node model, or ``None`` if it can. A provider ONNX Runtime lists
    may still take no node, e.g. onnxruntime-gpu 1.28's CUDA provider on a V100."""
    import onnxruntime
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "probe",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10)
    options = onnxruntime.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    try:
        onnxruntime.InferenceSession(model.SerializeToString(), options, providers=[provider])
    except Exception as error:  # noqa: BLE001 - any failure means the provider can't be tested here
        return str(error)
    return None


@pytest.fixture
def onnx_cpu() -> OnnxTarget:
    """Run Quark's ONNX custom ops on the CPU."""
    return OnnxTarget("CPU", "CPUExecutionProvider")


@pytest.fixture(params=["CPU", "GPU"])
def onnx_target(request: pytest.FixtureRequest, onnx_cpu: OnnxTarget) -> OnnxTarget:
    """Run the test twice: on the CPU, then on the GPU if ONNX Runtime has a ROCm or CUDA provider that runs.

    Otherwise the GPU case skips with the reason, unless the job requires the provider with
    ``QUARK_TEST_ONNX_GPU_EP`` (e.g. ``CUDAExecutionProvider``): then it fails, so a job that should test
    the GPU cannot pass without doing so.
    """
    if request.param == "CPU":
        return onnx_cpu
    gpu, required = _onnx_gpu_target(), os.environ.get("QUARK_TEST_ONNX_GPU_EP") or None
    if required is not None and (gpu is None or gpu.provider != required):
        import onnxruntime

        pytest.fail(
            f"QUARK_TEST_ONNX_GPU_EP={required}, but ONNX Runtime provides {onnxruntime.get_available_providers()}"
        )
    if gpu is None:
        pytest.skip("no ROCm or CUDA execution provider")
    problem = _onnx_provider_problem(gpu.provider)
    if problem is not None:
        message = f"ONNX Runtime lists {gpu.provider} but cannot run a model on it: {problem}"
        if required is not None:
            pytest.fail(message)
        pytest.skip(message)
    return gpu


_DYNAMO_RECOMPILE_LIMIT = 1000

if _HAS_TORCH:
    torch._dynamo.config.accumulated_cache_size_limit = _DYNAMO_RECOMPILE_LIMIT
    if version.parse(torch.__version__) >= version.parse("2.7"):
        torch._dynamo.config.recompile_limit = _DYNAMO_RECOMPILE_LIMIT
    else:
        torch._dynamo.config.cache_size_limit = _DYNAMO_RECOMPILE_LIMIT
