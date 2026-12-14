#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The fused GPU encoders of ``csrc/gguf/gguf_encode.cu`` must produce the bytes of the PyTorch reference encoders."""

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from quark.common.utils.testing_utils import torch_device
from quark.torch.kernel.hw_emulation.gguf_formats import get_gguf_format, gpu_encoders
from quark.torch.kernel.hw_emulation.gguf_formats.kquant import Q4_K_PARAMS, Q5_K_PARAMS

# (format, in_features): Q5_1 uses a number of columns that is not a multiple of 256 to cover the row-wide sigma2 of its
# importance path.
FORMATS = [("q4_k", 2560), ("q5_k", 2560), ("q5_1", 640), ("iq4_nl", 2560), ("q8_0", 2560)]

requires_rocm_gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip is not None),
    reason="the fused GGUF encoders are enabled on ROCm GPUs only",
)


@pytest.fixture
def fresh_operations_cache() -> Iterator[None]:
    """Clear the cache of ``load_fused_operations`` before and after the test, so that patches do not leak."""
    gpu_encoders.load_fused_operations.cache_clear()
    yield
    gpu_encoders.load_fused_operations.cache_clear()


def _edge_rows(columns: int, generator: torch.Generator) -> torch.Tensor:
    """Build 16 rows with zeros, ties, signed zeros, tiny and huge values, which are the edge cases of the encoders."""
    weight = torch.randn(16, columns, device=torch_device, generator=generator) * 0.02
    weight[0] = 0
    weight[1] = 0.5
    weight[2] = -0.5
    weight[3, 0::2] = -0.0
    weight[3, 1::2] = 0.0
    weight[4] = 1e-30
    weight[5] = torch.linspace(-1, 1, columns, device=torch_device)
    weight[6, :] = 0
    weight[6, 0] = 1e10
    weight[7, 0::2] = 0.5  # opposite-sign tie for the largest magnitude
    weight[7, 1::2] = -0.5
    weight[8] = torch.round(torch.randn(columns, device=torch_device, generator=generator) * 4) / 4  # repeated values
    weight[9] = 3.0
    return weight


def _encode_with_both_paths(
    block_format: Any, weight: torch.Tensor, importance: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode ``weight`` with the reference encoder and with the fused kernel, and return both byte tensors."""
    fused = block_format.quantize(weight, importance)
    with gpu_encoders.disabled():
        reference = block_format.quantize(weight, importance)
    return reference, fused


@requires_rocm_gpu
class TestFusedMatchesReference:
    """
    Compare the fused kernels with the PyTorch reference encoders on a ROCm GPU.

    Verifies that every encoded byte is identical, with and without importance, for random and edge-case weights.
    """

    @pytest.fixture(autouse=True)
    def require_fused_operations(self) -> None:
        """Skip the test if the ``hw_emulation`` extension was built without the fused GGUF encoders."""
        if gpu_encoders.load_fused_operations() is None:
            pytest.skip("the hw_emulation extension was built without the fused GGUF encoders")

    @pytest.mark.parametrize("format_name,columns", FORMATS)
    @pytest.mark.parametrize("use_importance", [False, True], ids=["reference", "importance"])
    @pytest.mark.parametrize("scale", [1e-4, 0.02, 1.0])
    def test_fused_matches_reference_random(
        self, format_name: str, columns: int, use_importance: bool, scale: float
    ) -> None:
        """
        Verify that the fused encoder gives the same bytes as the reference for random normal weights.

        :param str format_name: The GGUF format name.
        :param int columns: The number of input features of the weight.
        :param bool use_importance: Whether an importance vector is given.
        :param float scale: The standard deviation of the weights.
        """
        generator = torch.Generator(device=torch_device).manual_seed(0)
        block_format = get_gguf_format(format_name)
        weight = torch.randn(4, 64, columns, device=torch_device, generator=generator) * scale
        importance = None
        if use_importance:
            importance = torch.rand(4, columns, device=torch_device, generator=generator) * 3 + 0.01
        reference, fused = _encode_with_both_paths(block_format, weight, importance)
        assert torch.equal(reference, fused)

    @pytest.mark.parametrize("format_name,columns", FORMATS)
    @pytest.mark.parametrize("use_importance", [False, True], ids=["reference", "importance"])
    def test_fused_matches_reference_edge_cases(self, format_name: str, columns: int, use_importance: bool) -> None:
        """
        Verify that the fused encoder gives the same bytes as the reference for edge-case rows.

        :param str format_name: The GGUF format name.
        :param int columns: The number of input features of the weight.
        :param bool use_importance: Whether an importance vector with zeros is given.
        """
        generator = torch.Generator(device=torch_device).manual_seed(1)
        block_format = get_gguf_format(format_name)
        weight = _edge_rows(columns, generator)
        importance = None
        if use_importance:
            importance = torch.rand(columns, device=torch_device, generator=generator) * 3 + 0.01
            importance[::5] = 0
        reference, fused = _encode_with_both_paths(block_format, weight, importance)
        assert torch.equal(reference, fused)


def test_compact_importance_without_importance() -> None:
    """Verify that a missing importance gives an empty tensor and one row per matrix."""
    weight = torch.randn(4, 8, 256, device=torch_device)
    compact = gpu_encoders._compact_importance(weight, None)
    assert compact is not None
    compact_importance, rows_per_matrix = compact
    assert compact_importance.numel() == 0
    assert compact_importance.dtype == torch.float32
    assert rows_per_matrix == 1


def test_compact_importance_of_one_dimensional_weight() -> None:
    """Verify that the importance of a 1-D weight is passed through with one row per matrix."""
    weight = torch.randn(256, device=torch_device)
    importance = torch.rand(256, device=torch_device)
    compact = gpu_encoders._compact_importance(weight, importance)
    assert compact is not None
    assert torch.equal(compact[0], importance)
    assert compact[1] == 1


def test_compact_importance_of_broadcast_vector() -> None:
    """Verify that an importance vector broadcast over the rows of each matrix is compacted to one row."""
    weight = torch.randn(4, 8, 256, device=torch_device)
    vectors = torch.rand(4, 256, device=torch_device)
    importance = vectors.unsqueeze(1).expand(4, 8, 256)
    compact = gpu_encoders._compact_importance(weight, importance)
    assert compact is not None
    compact_importance, rows_per_matrix = compact
    assert compact_importance.shape == (4, 1, 256)
    assert torch.equal(compact_importance[:, 0], vectors)
    assert rows_per_matrix == 8


def test_compact_importance_of_single_row_matrices() -> None:
    """Verify that a non-broadcast importance is accepted when every matrix has a single row."""
    weight = torch.randn(4, 1, 256, device=torch_device)
    importance = torch.rand(4, 1, 256, device=torch_device)
    compact = gpu_encoders._compact_importance(weight, importance)
    assert compact is not None
    assert torch.equal(compact[0], importance)
    assert compact[1] == 1


def test_compact_importance_rejects_unsupported_importance() -> None:
    """Verify that a mismatched shape or dtype, or an importance that varies along the rows, is rejected."""
    weight = torch.randn(4, 8, 256, device=torch_device)
    assert gpu_encoders._compact_importance(weight, torch.rand(4, 8, 128, device=torch_device)) is None
    assert gpu_encoders._compact_importance(weight, torch.rand(4, 8, 256, device=torch_device).half()) is None
    assert gpu_encoders._compact_importance(weight, torch.rand(4, 8, 256, device=torch_device)) is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_try_functions_return_none_for_non_float32_weight(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    """
    Verify that no ``try_*`` function uses the fused kernels for a weight that is not float32.

    :param torch.dtype dtype: The dtype of the weight.
    """
    monkeypatch.setattr(torch.version, "hip", "7.0")
    weight = torch.randn(4, 256, device=torch_device, dtype=dtype)
    assert gpu_encoders.try_kquant(weight, None, Q4_K_PARAMS, is_q5=False) is None
    assert gpu_encoders.try_q5_1(weight, None) is None
    assert gpu_encoders.try_iq4_nl(weight, None) is None
    assert gpu_encoders.try_q8_0(weight) is None


def test_try_functions_return_none_for_empty_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that no ``try_*`` function uses the fused kernels for an empty weight."""
    monkeypatch.setattr(torch.version, "hip", "7.0")
    weight = torch.empty(0, 256, device=torch_device)
    assert gpu_encoders.try_kquant(weight, None, Q4_K_PARAMS, is_q5=False) is None
    assert gpu_encoders.try_q8_0(weight) is None


def test_try_functions_return_none_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that CUDA tensors keep the PyTorch reference, as the kernels are bit-exact on ROCm only."""
    monkeypatch.setattr(torch.version, "hip", None)
    weight = torch.randn(4, 256, device=torch_device)
    assert gpu_encoders.try_kquant(weight, None, Q4_K_PARAMS, is_q5=False) is None
    assert gpu_encoders.try_q5_1(weight, None) is None
    assert gpu_encoders.try_iq4_nl(weight, None) is None
    assert gpu_encoders.try_q8_0(weight) is None


def test_try_functions_return_none_for_unsupported_importance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that the fused kernels are not used for an importance that is not a broadcast vector."""
    monkeypatch.setattr(gpu_encoders, "_fused_operations_for", lambda weight: MagicMock())
    weight = torch.randn(4, 8, 256, device=torch_device)
    importance = torch.rand(4, 8, 256, device=torch_device)
    assert gpu_encoders.try_kquant(weight, importance, Q4_K_PARAMS, is_q5=False) is None
    assert gpu_encoders.try_q5_1(weight, importance) is None
    assert gpu_encoders.try_iq4_nl(weight, importance) is None


def test_try_functions_call_the_fused_operations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that the ``try_*`` functions pass the compacted inputs and the format constants to the fused ops."""
    columns = 256

    def fake_operation(weight: torch.Tensor, *arguments: Any) -> torch.Tensor:
        return torch.zeros(weight.numel() // 8, dtype=torch.uint8, device=weight.device)

    operations = SimpleNamespace(
        gguf_encode_kquant=MagicMock(side_effect=fake_operation),
        gguf_encode_q5_1=MagicMock(side_effect=fake_operation),
        gguf_encode_iq4_nl=MagicMock(side_effect=fake_operation),
        gguf_encode_q8_0=MagicMock(side_effect=fake_operation),
    )
    monkeypatch.setattr(gpu_encoders, "_fused_operations_for", lambda weight: operations)

    weight = torch.randn(4, 8, columns, device=torch_device)
    vectors = torch.rand(4, columns, device=torch_device)
    importance = vectors.unsqueeze(1).expand(4, 8, columns)
    expected_shape = (4, 8, columns // 8)

    encoded = gpu_encoders.try_kquant(weight, importance, Q5_K_PARAMS, is_q5=True)
    assert encoded is not None
    assert encoded.shape == expected_shape
    arguments = operations.gguf_encode_kquant.call_args.args
    assert torch.equal(arguments[1][:, 0], vectors)
    assert arguments[2:] == (
        8,
        Q5_K_PARAMS.level_max,
        Q5_K_PARAMS.ref_rmin,
        Q5_K_PARAMS.ref_nstep,
        int(Q5_K_PARAMS.clamp_impl_scales),
        1,
    )

    encoded = gpu_encoders.try_q5_1(weight, None)
    assert encoded is not None
    assert encoded.shape == expected_shape
    assert operations.gguf_encode_q5_1.call_args.args[1].numel() == 0
    assert operations.gguf_encode_q5_1.call_args.args[2] == 1

    encoded = gpu_encoders.try_iq4_nl(weight, importance)
    assert encoded is not None
    assert encoded.shape == expected_shape
    assert operations.gguf_encode_iq4_nl.call_args.args[2] == 8

    encoded = gpu_encoders.try_q8_0(weight)
    assert encoded is not None
    assert encoded.shape == expected_shape
    operations.gguf_encode_q8_0.assert_called_once()


def test_disabled_restores_state_after_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that ``disabled`` turns the fused kernels off inside the block and restores the state on exit."""
    sentinel = object()
    monkeypatch.setattr(gpu_encoders, "load_fused_operations", lambda: sentinel)
    monkeypatch.setattr(torch.version, "hip", "7.0")
    weight = torch.randn(4, 256, device=torch_device)

    with pytest.raises(RuntimeError, match="boom"), gpu_encoders.disabled():
        assert gpu_encoders._fused_operations_for(weight) is None
        raise RuntimeError("boom")

    assert gpu_encoders._fused_encoders_disabled is False
    if weight.is_cuda:
        assert gpu_encoders._fused_operations_for(weight) is sentinel


def test_load_fused_operations_returns_the_extension(
    monkeypatch: pytest.MonkeyPatch, fresh_operations_cache: None
) -> None:
    """Verify that the op namespace of the extension is returned when it provides all fused encoders."""
    operations = SimpleNamespace(
        gguf_encode_kquant=None, gguf_encode_q5_1=None, gguf_encode_iq4_nl=None, gguf_encode_q8_0=None
    )
    monkeypatch.delenv("QUARK_GGUF_DISABLE_FUSED_ENCODERS", raising=False)
    monkeypatch.setattr(gpu_encoders, "kernel_ext", operations)
    assert gpu_encoders.load_fused_operations() is operations


def test_load_fused_operations_returns_none_without_the_ops(
    monkeypatch: pytest.MonkeyPatch, fresh_operations_cache: None
) -> None:
    """Verify that no op namespace is returned when the extension was built without the fused encoders."""
    monkeypatch.delenv("QUARK_GGUF_DISABLE_FUSED_ENCODERS", raising=False)
    monkeypatch.setattr(gpu_encoders, "kernel_ext", SimpleNamespace(gguf_encode_kquant=None))
    assert gpu_encoders.load_fused_operations() is None


def test_cpu_only_extension_on_a_rocm_machine_falls_back_to_the_reference(
    monkeypatch: pytest.MonkeyPatch, fresh_operations_cache: None
) -> None:
    """
    Verify that a ROCm float32 weight is encoded by the PyTorch reference when the loaded extension is a CPU-only build.

    A CPU-only build of the ``hw_emulation`` extension does not register the fused ops (it must not advertise ops whose
    body can only throw), and the loader can pick such a build up on a ROCm machine. The weight below looks like a ROCm
    GPU tensor to the dispatch, so the fused path would be taken if the ops were found.
    """
    monkeypatch.delenv("QUARK_GGUF_DISABLE_FUSED_ENCODERS", raising=False)
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(gpu_encoders, "kernel_ext", SimpleNamespace(fake_quantize_per_tensor_affine=None))
    rocm_weight = SimpleNamespace(is_cuda=True, dtype=torch.float32, numel=lambda: 4 * 2560)

    assert gpu_encoders._fused_operations_for(rocm_weight) is None  # type: ignore[arg-type]
    assert gpu_encoders.try_q8_0(rocm_weight) is None  # type: ignore[arg-type]

    weight = torch.randn(4, 2560, device=torch_device)
    assert gpu_encoders.try_q8_0(weight) is None
    for format_name, _ in FORMATS:
        block_format = get_gguf_format(format_name)
        with gpu_encoders.disabled():
            expected = block_format.quantize(weight, None)
        assert torch.equal(block_format.quantize(weight, None), expected)


def test_load_fused_operations_honors_disable_variable(
    monkeypatch: pytest.MonkeyPatch, fresh_operations_cache: None
) -> None:
    """Verify that ``QUARK_GGUF_DISABLE_FUSED_ENCODERS=1`` disables the fused encoders."""
    operations = SimpleNamespace(
        gguf_encode_kquant=None, gguf_encode_q5_1=None, gguf_encode_iq4_nl=None, gguf_encode_q8_0=None
    )
    monkeypatch.setattr(gpu_encoders, "kernel_ext", operations)
    monkeypatch.setenv("QUARK_GGUF_DISABLE_FUSED_ENCODERS", "1")
    assert gpu_encoders.load_fused_operations() is None
