#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests of the llama.cpp / GGML block formats: encoders, data types and the non-scaled quantization ops."""

import hashlib
from types import ModuleType

import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType
from gguf.quants import dequantize as gguf_py_dequantize

from quark.common.utils.testing_utils import torch_device
from quark.torch.kernel import dequantize, non_scaled_fake_quantize, non_scaled_real_quantize
from quark.torch.kernel.hw_emulation.gguf_formats import codebook, get_gguf_format, list_gguf_formats, q4_0, q5_0, q6_k
from quark.torch.quantization.config.type import MX6, Dtype, QSchemeType
from quark.torch.quantization.constants import GGUF_DTYPES, MODEL_LEVEL_GGUF_DTYPES, USING_NON_SCALED_QUANT

# SHA-256 of the blocks written by llama.cpp's `ggml_quantize_chunk` (libggml-base, commit
# 7170cad4d02f7907517613931840cbb2367399a3) for the weight of `_golden_inputs`, without ("reference") and with
# ("importance") its importance vector. The blocks are the raw bytes of the `(rows, row_bytes)` output, as written in a
# GGUF file. To regenerate them, call `ggml_quantize_chunk(type, weight, output, 0, 16, 1024, importance or NULL)` of a
# llama.cpp build on the same inputs and hash `output`.
LLAMA_CPP_BLOCKS_SHA256 = {
    # `Q2_0` is newer than that commit: its blocks come from `ggml_quantize_chunk` of llama.cpp a946eb541a6d. The
    # imatrix is ignored for this type, so both hashes are equal.
    ("q2_0", "reference"): "995709c6181de87af70343f255ae442d9999dc927a309431921c693117247f63",
    ("q2_0", "importance"): "995709c6181de87af70343f255ae442d9999dc927a309431921c693117247f63",
    # `q2_0_imatrix` is not a llama.cpp encoder: its blocks come from `quantize_q2_0` of llama.cpp a946eb541a6d with the
    # patch "ggml: fit Q2_0 block scales to the weights and the importance matrix" of NVIDIA/NeMo-Speech.cpp
    # (`make_qx_quants` with levels -2..1, weighted by importance times sqrt(sigma2 + x^2)), built on the CPU.
    ("q2_0_imatrix", "reference"): "02e8ee57e6bfff2433de2179261f381389034b6a92c9111d1f1462ce9e081bd6",
    ("q2_0_imatrix", "importance"): "caabe98b4fc99170179a14db4817137812f22a56c03de6a655d584a8d377b2a0",
    ("iq4_nl", "reference"): "133bb819186149b7d20059c38eadce176a69f4d2c9839b0830a1a42eca009809",
    ("iq4_nl", "importance"): "ed0c10fc56548265366d47bf2047321478edcecd214e8c2602e4c98a75db891a",
    ("iq4_xs", "reference"): "b8a2aa9641d85ed985dcf48071cb5cfeda7cf3453922643e7ba2ed7ed1c15901",
    ("iq4_xs", "importance"): "2286f1c8271ddf84279c7acfee216a279bd05b129cc1a13f590e38c735eadd8b",
    ("q4_0", "reference"): "9cc4202cc6b2a1cd55ea640179e606165bf5bc331ddde98b59fbfe392d6b1565",
    ("q4_0", "importance"): "41809366ef5a51ba55a0e6eb4838056f7486bf1f25710d704fa5cb0ce67f0a7a",
    ("q4_1", "reference"): "36a1347b995b6605af024c8e515e77064fa6e9fdbf1b8b296b2a2db51be4c5af",
    ("q4_1", "importance"): "f4967325be4849b02fe270c0b1d4f4c32bab10e35f60b486d077f35d048b621c",
    ("q4_k", "reference"): "5a43f77de8be5edf1bfebb803bffc37e951efd4ff82502079aa258449cc9493b",
    ("q4_k", "importance"): "66db5e4a93fb6e440561e719c08680ed4318ce96659bfcb8cc33313ad230f137",
    ("q5_0", "reference"): "a7e2330798402bdfc0a8036f4aae5b97abe5f68f613dcc1b582bb0dd5878bd84",
    ("q5_0", "importance"): "276efaf1c140179bed227c120ccf56a615552f06bd0e275e3964359aa3706bb7",
    ("q5_1", "reference"): "e33e6923cd1000c6d9785dff260d6383107c8c536e482728c306cb1d12f90cfc",
    ("q5_1", "importance"): "27b5e40c9eee12d6a61e83b8cc5380d168060f67ea85c40c67b3b01e996baaf9",
    ("q5_k", "reference"): "1c1467b6b397a05edeaf2c5d72b5f21e812c5243563c3320eb70fecb877eedb0",
    ("q5_k", "importance"): "bcb93cb20f673f51d67e13793f3529ef4355bc6a61115e9aa5d4d6cab396257a",
    ("q6_k", "reference"): "426db1b69a9cfa6ae58c161a112d8f43a76e8dca9aefd52805c123ad63f6fefe",
    ("q6_k", "importance"): "870500a9e9999add6bcd8d45136e2a810abfe4fabecb623b7374619802b29b60",
    ("q8_0", "reference"): "91f2f7383530492cd584116e5e7bd4ee8ab442b16520a2be0a6b61a2db1cabe5",
    ("q8_0", "importance"): "91f2f7383530492cd584116e5e7bd4ee8ab442b16520a2be0a6b61a2db1cabe5",
    # llama.cpp refuses to quantize IQ2_XXS and IQ2_XS without an importance vector, so they have no reference blocks.
    ("iq2_xxs", "importance"): "2296fb7b141cb50ba930339e6a9899142f38210f63141c32ae5c830f6280083d",
    ("iq2_xs", "importance"): "5f1a38a2eddbb0b475924af646750432a32df0b4d888b4ad5cff894e19b81c5e",
    ("iq2_s", "reference"): "166da8046f22a1bf760379161d98789ebb3d5f08f9e5b654f7364b8aa7a64537",
    ("iq2_s", "importance"): "068d254fa9e3a30367e315a945069b0199030d705b2ed657c95da5d6242af616",
}

GGML_TYPES = {
    "q4_0": GGMLQuantizationType.Q4_0,
    "q4_1": GGMLQuantizationType.Q4_1,
    "q5_0": GGMLQuantizationType.Q5_0,
    "q5_1": GGMLQuantizationType.Q5_1,
    "q8_0": GGMLQuantizationType.Q8_0,
    "q4_k": GGMLQuantizationType.Q4_K,
    "q5_k": GGMLQuantizationType.Q5_K,
    "q6_k": GGMLQuantizationType.Q6_K,
    "iq4_nl": GGMLQuantizationType.IQ4_NL,
    "iq4_xs": GGMLQuantizationType.IQ4_XS,
    "iq2_xxs": GGMLQuantizationType.IQ2_XXS,
    "iq2_xs": GGMLQuantizationType.IQ2_XS,
    "iq2_s": GGMLQuantizationType.IQ2_S,
}
# The releases of the `gguf` package up to 0.19.0 have no `Q2_0`: without it, this format is not decoded by `gguf`.
if hasattr(GGMLQuantizationType, "Q2_0"):
    GGML_TYPES["q2_0"] = GGMLQuantizationType.Q2_0
    # The importance-weighted Q2_0 encoder writes plain Q2_0 blocks.
    GGML_TYPES["q2_0_imatrix"] = GGMLQuantizationType.Q2_0

# The formats llama.cpp only quantizes with an importance vector (`ggml_quantize_requires_imatrix`).
FORMATS_REQUIRING_IMPORTANCE = ["iq2_xxs", "iq2_xs"]


# Bits of one stored element code of each format (the per-block scales are not counted).
ELEMENT_BITS = {
    "q2_0": 2,
    "q2_0_imatrix": 2,
    "q4_0": 4,
    "q4_1": 4,
    "q5_0": 5,
    "q5_1": 5,
    "q8_0": 8,
    "q4_k": 4,
    "q5_k": 5,
    "q6_k": 6,
    "iq4_nl": 4,
    "iq4_xs": 4,
    "iq2_xxs": 2,
    "iq2_xs": 2,
    "iq2_s": 2,
}


# The comparisons with llama.cpp and the `gguf` package run on the CPU, whatever `torch_device` is: float32 arithmetic
# gives the same bits on every CPU, while the bit-exactness of GPU math is a property of each GPU backend. Whether a GPU
# encodes like the CPU is checked separately, by `test_gpu_encoding_matches_cpu`.
REFERENCE_DEVICE = torch.device("cpu")

# GPU backends on which the encoders were verified to write the same bytes as on the CPU. On other backends,
# `test_gpu_encoding_matches_cpu` still runs and reports a difference, but as an expected failure.
GPU_BACKENDS_VERIFIED_BYTE_EXACT = ["cuda"]


def _format_name(dtype: Dtype) -> str:
    return dtype.value.removeprefix("gguf_")


def _golden_inputs(device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build the inputs of ``LLAMA_CPP_BLOCKS_SHA256``: a ``16 x 1024`` float32 weight whose magnitudes span ten binades
    and a positive importance vector spanning sixteen. Every value is an integer times a power of two, drawn with
    ``np.random.RandomState`` (whose integer stream is fixed across numpy versions), so the inputs are exact and do not
    depend on the math library or the SIMD extensions of the machine. Row 0 puts ``127`` and half-integers in every
    block, so that the rounding of exact ties is checked, and row 1 starts with all-zero blocks.

    :param device: Device of the returned tensors.
    :return: The weight and the importance.
    """
    random_state = np.random.RandomState(1439)
    mantissa = random_state.randint(-1024, 1024, size=(16, 1024))
    exponent = random_state.randint(-20, -10, size=(16, 1024))
    weight = np.ldexp(mantissa, exponent).astype(np.float32)
    importance_mantissa = random_state.randint(1, 64, size=1024)
    importance_exponent = random_state.randint(-10, 1, size=1024)
    importance = np.ldexp(importance_mantissa, importance_exponent).astype(np.float32)
    weight[0] = (np.arange(1024) % 64 - 31.5).astype(np.float32)
    weight[0, ::32] = 127.0
    weight[1, :256] = 0.0
    return torch.from_numpy(weight).to(device), torch.from_numpy(importance).to(device)


def _sha256(blocks: torch.Tensor) -> str:
    return hashlib.sha256(blocks.cpu().numpy().tobytes()).hexdigest()


def _gpu_backend() -> str | None:
    """
    :return: ``None`` when the tests run on the CPU, else ``"rocm"``, ``"cuda"`` or the torch device type.
    """
    device_type = torch.device(torch_device).type
    if device_type == "cpu":
        return None
    if device_type == "cuda" and torch.version.hip is not None:
        return "rocm"
    return device_type


def test_gguf_dtypes_match_block_formats() -> None:
    """
    Verify that the GGUF dtypes enabled for model-level quantization route to the non-scaled ops and that the block
    geometry of every GGUF dtype matches its encoder.
    """
    assert sorted(_format_name(dtype) for dtype in GGUF_DTYPES) == list_gguf_formats() == sorted(ELEMENT_BITS)
    for dtype in GGUF_DTYPES:
        gguf_format = get_gguf_format(_format_name(dtype))
        assert (dtype in USING_NON_SCALED_QUANT) == (dtype in MODEL_LEVEL_GGUF_DTYPES)
        assert dtype.to_block_size() == gguf_format.block_size
        assert dtype.to_type_size() == gguf_format.type_size
        assert dtype.to_bitwidth() == ELEMENT_BITS[_format_name(dtype)]
        assert dtype.to_torch_packed_dtype() == torch.uint8


def test_block_geometry_of_non_gguf_dtype_raises() -> None:
    with pytest.raises(ValueError, match="not a GGUF block dtype"):
        Dtype.int4.to_block_size()
    with pytest.raises(ValueError, match="not a GGUF block dtype"):
        Dtype.mx6.to_type_size()


def test_unknown_format_name_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported GGUF block format"):
        get_gguf_format("q2_k")


@pytest.mark.parametrize(
    "format_name, use_importance",
    [
        pytest.param(format_name, mode == "importance", id=f"{format_name}-{mode}")
        for format_name, mode in sorted(LLAMA_CPP_BLOCKS_SHA256)
    ],
)
def test_encoders_are_byte_identical_to_llama_cpp(format_name: str, use_importance: bool) -> None:
    """
    Verify that the GGUF block encoders write the same bytes as llama.cpp's ``quantize_<type>``, with and without an
    importance vector, so that exported files match ``llama-quantize``. Runs on the CPU (see ``REFERENCE_DEVICE``).

    :param str format_name: GGUF block format under test.
    :param bool use_importance: Whether the importance (imatrix) path is exercised.
    """
    weight, importance = _golden_inputs(REFERENCE_DEVICE)

    encoded = get_gguf_format(format_name).quantize(weight, importance if use_importance else None)

    assert encoded.dtype == torch.uint8
    assert encoded.device == weight.device
    assert _sha256(encoded) == LLAMA_CPP_BLOCKS_SHA256[(format_name, "importance" if use_importance else "reference")]


@pytest.mark.skipif(_gpu_backend() is None, reason="Compares a GPU with the CPU; the tests run on the CPU.")
@pytest.mark.parametrize(
    "format_name, use_importance",
    [
        pytest.param(format_name, mode == "importance", id=f"{format_name}-{mode}")
        for format_name, mode in sorted(LLAMA_CPP_BLOCKS_SHA256)
    ],
)
def test_gpu_encoding_matches_cpu(request: pytest.FixtureRequest, format_name: str, use_importance: bool) -> None:
    """
    Verify that encoding and decoding on the GPU give the same bytes and floats as on the CPU, i.e. that a GGUF file
    encoded on this GPU still matches ``llama-quantize``. On a GPU backend not listed in
    ``GPU_BACKENDS_VERIFIED_BYTE_EXACT``, a difference is reported as an expected failure instead of failing the run.

    :param pytest.FixtureRequest request: Fixture used to mark unverified GPU backends as expected failures.
    :param str format_name: GGUF block format under test.
    :param bool use_importance: Whether the importance (imatrix) path is exercised.
    """
    gpu_backend = _gpu_backend()
    if gpu_backend not in GPU_BACKENDS_VERIFIED_BYTE_EXACT:
        reason = f"GGUF encoding not verified byte-exact on the {gpu_backend} backend yet."
        request.applymarker(pytest.mark.xfail(reason=reason, strict=False))
    gguf_format = get_gguf_format(format_name)
    cpu_weight, cpu_importance = _golden_inputs(REFERENCE_DEVICE)
    gpu_weight, gpu_importance = _golden_inputs(torch_device)

    cpu_blocks = gguf_format.quantize(cpu_weight, cpu_importance if use_importance else None)
    gpu_blocks = gguf_format.quantize(gpu_weight, gpu_importance if use_importance else None)

    assert torch.equal(gpu_blocks.cpu(), cpu_blocks)
    assert torch.equal(gguf_format.dequantize(gpu_blocks).cpu(), gguf_format.dequantize(cpu_blocks))


@pytest.mark.parametrize("format_name", sorted(ELEMENT_BITS))
def test_importance_flags_match_llama_cpp(format_name: str) -> None:
    """
    Verify ``supports_importance`` / ``ignores_importance`` against llama.cpp: an importance vector changes the blocks
    of a format that supports it, and leaves those of a format that ignores it untouched.

    :param str format_name: GGUF block format under test.
    """
    gguf_format = get_gguf_format(format_name)
    assert gguf_format.supports_importance != gguf_format.ignores_importance
    assert gguf_format.requires_importance == (format_name in FORMATS_REQUIRING_IMPORTANCE)
    if gguf_format.requires_importance:
        assert (format_name, "reference") not in LLAMA_CPP_BLOCKS_SHA256
        return
    blocks_are_equal = (
        LLAMA_CPP_BLOCKS_SHA256[(format_name, "reference")] == LLAMA_CPP_BLOCKS_SHA256[(format_name, "importance")]
    )
    assert blocks_are_equal == gguf_format.ignores_importance


@pytest.mark.parametrize("format_name", FORMATS_REQUIRING_IMPORTANCE)
def test_format_requiring_importance_rejects_missing_importance(format_name: str) -> None:
    """
    Verify that a format llama.cpp only quantizes with an importance vector refuses to quantize without one, through
    the encoder and through the non-scaled op, instead of writing blocks llama.cpp would never produce.

    :param str format_name: GGUF block format under test.
    """
    weight, _ = _golden_inputs(torch_device)
    gguf_format = get_gguf_format(format_name)
    with pytest.raises(ValueError, match="requires an importance vector"):
        gguf_format.quantize(weight)
    with pytest.raises(ValueError, match="requires an importance vector"):
        non_scaled_real_quantize(weight, f"gguf_{format_name}", "", -1, gguf_format.block_size)


@pytest.mark.parametrize("format_name", sorted(GGML_TYPES))
def test_dequantize_matches_gguf_py(format_name: str) -> None:
    """
    Verify that decoding llama.cpp's blocks gives the same floats as the ``gguf`` Python package. Runs on the CPU
    (see ``REFERENCE_DEVICE``).

    :param str format_name: GGUF block format under test.
    """
    weight, importance = _golden_inputs(REFERENCE_DEVICE)
    gguf_format = get_gguf_format(format_name)
    blocks = gguf_format.quantize(weight, importance)
    assert _sha256(blocks) == LLAMA_CPP_BLOCKS_SHA256[(format_name, "importance")]

    decoded = gguf_format.dequantize(blocks)

    expected = gguf_py_dequantize(blocks.cpu().numpy(), GGML_TYPES[format_name])
    assert np.array_equal(decoded.cpu().numpy(), expected)


@pytest.mark.parametrize("dtype", GGUF_DTYPES, ids=[dtype.value for dtype in GGUF_DTYPES])
def test_non_scaled_ops_dispatch_to_gguf_encoders(dtype: Dtype) -> None:
    """
    Verify that the ``non_scaled_real_quantize``, ``non_scaled_fake_quantize`` and ``dequantize`` ops route the GGUF
    dtypes to their encoders, with and without importance, and that fake quantization keeps the input dtype.

    :param Dtype dtype: GGUF dtype under test.
    """
    weight, importance = _golden_inputs(torch_device)
    gguf_format = get_gguf_format(_format_name(dtype))
    block_size = dtype.to_block_size()

    importance_cases = [importance] if gguf_format.requires_importance else [None, importance]
    for kind_importance in importance_cases:
        packed = non_scaled_real_quantize(weight, dtype.value, "", -1, block_size, kind_importance)
        assert torch.equal(packed, gguf_format.quantize(weight, kind_importance))

        decoded = dequantize(dtype.value, packed, None, None, -1, block_size, QSchemeType.per_group.value)
        assert torch.equal(decoded, gguf_format.dequantize(packed))

        fake_quantized = non_scaled_fake_quantize(weight, dtype.value, "", -1, block_size, "even", kind_importance)
        assert torch.equal(fake_quantized, decoded)

    bfloat16_output = non_scaled_fake_quantize(
        weight.to(torch.bfloat16), dtype.value, "", -1, block_size, "even", importance_cases[-1]
    )
    assert bfloat16_output.dtype == torch.bfloat16


@pytest.mark.parametrize(
    "quant_dtype, block_size, use_importance",
    [
        (Dtype.gguf_q4_k.value, Dtype.gguf_q4_k.to_block_size(), False),
        (Dtype.gguf_q4_k.value, Dtype.gguf_q4_k.to_block_size(), True),
        (Dtype.mx6.value, MX6.k1, False),
    ],
)
def test_non_scaled_fake_quantize_passes_gradient_straight_through(
    quant_dtype: str, block_size: int, use_importance: bool
) -> None:
    """
    Verify that ``non_scaled_fake_quantize`` keeps its straight-through gradient with and without the trailing
    ``importance`` argument, for a GGUF dtype and for an MX dtype sharing the same op.

    :param str quant_dtype: Non-scaled dtype under test.
    :param int block_size: Block size of ``quant_dtype``.
    :param bool use_importance: Whether ``importance`` is passed.
    """
    weight, importance = _golden_inputs(torch_device)
    weight = weight.requires_grad_(True)
    arguments = [weight, quant_dtype, "", -1, block_size, "even"]
    if use_importance:
        arguments.append(importance)

    non_scaled_fake_quantize(*arguments).sum().backward()

    assert torch.equal(weight.grad, torch.ones_like(weight))


@pytest.mark.parametrize("quant_dtype, block_size", [(Dtype.mx6.value, MX6.k1), (Dtype.bfp16.value, 8)])
def test_importance_for_non_gguf_dtype_raises(quant_dtype: str, block_size: int) -> None:
    """
    Verify that the shared non-scaled ops reject an ``importance`` vector for a dtype that cannot use it, instead of
    silently dropping it.

    :param str quant_dtype: Non-GGUF non-scaled dtype under test.
    :param int block_size: Block size of ``quant_dtype``.
    """
    weight, importance = _golden_inputs(torch_device)
    with pytest.raises(ValueError, match="only supported by the GGUF dtypes"):
        non_scaled_fake_quantize(weight, quant_dtype, "", -1, block_size, "even", importance)
    with pytest.raises(ValueError, match="only supported by the GGUF dtypes"):
        non_scaled_real_quantize(weight, Dtype.mx6.value, "", -1, MX6.k1, importance)


@pytest.mark.parametrize("format_name", ["q4_k", "iq4_nl", "iq2_xxs", "iq2_xs", "iq2_s"])
def test_per_expert_importance_is_applied_per_matrix(format_name: str) -> None:
    """
    Verify that a ``(num_experts, K)`` importance applies row ``e`` to expert ``e`` of a ``(num_experts, N, K)`` weight.

    :param str format_name: GGUF block format under test.
    """
    weight, importance = _golden_inputs(torch_device)
    gguf_format = get_gguf_format(format_name)
    experts = torch.stack([weight, weight.flip(0)])
    expert_importance = torch.stack([importance, importance.flip(0)])

    encoded = gguf_format.quantize(experts, expert_importance)

    for expert_index in range(2):
        expected = gguf_format.quantize(experts[expert_index], expert_importance[expert_index])
        assert torch.equal(encoded[expert_index], expected)


@pytest.mark.parametrize(
    "chunked_module, format_name",
    [(codebook, "iq4_nl"), (codebook, "iq4_xs"), (q4_0, "q4_0"), (q5_0, "q5_0"), (q6_k, "q6_k")],
)
def test_chunked_encoding_is_byte_identical(
    monkeypatch: pytest.MonkeyPatch, chunked_module: ModuleType, format_name: str
) -> None:
    """
    Verify that splitting a large tensor into chunks of blocks, which bounds the memory of the search, does not change
    the encoded bytes.

    :param pytest.MonkeyPatch monkeypatch: Fixture that restores the chunk size after the test.
    :param ModuleType chunked_module: Module whose ``_CHUNK_BLOCKS`` is reduced to force several chunks.
    :param str format_name: GGUF block format under test.
    """
    weight, importance = _golden_inputs(torch_device)
    gguf_format = get_gguf_format(format_name)
    unchunked = [gguf_format.quantize(weight, None), gguf_format.quantize(weight, importance)]

    monkeypatch.setattr(chunked_module, "_CHUNK_BLOCKS", 3)

    assert torch.equal(gguf_format.quantize(weight, None), unchunked[0])
    assert torch.equal(gguf_format.quantize(weight, importance), unchunked[1])


def test_invalid_inputs_raise() -> None:
    """
    Verify that inputs the GGUF encoders cannot represent fail loudly instead of producing wrong blocks.
    """
    weight, importance = _golden_inputs(torch_device)
    gguf_format = get_gguf_format("q4_k")
    block_size = gguf_format.block_size

    with pytest.raises(NotImplementedError, match="ch_axis=-1 only"):
        non_scaled_real_quantize(weight, Dtype.gguf_q4_k.value, "", 0, block_size)
    with pytest.raises(NotImplementedError, match="ch_axis=-1 only"):
        non_scaled_fake_quantize(weight, Dtype.gguf_q4_k.value, "", 0, block_size, "even")
    with pytest.raises(ValueError, match="uses blocks of 256 weights"):
        non_scaled_real_quantize(weight, Dtype.gguf_q4_k.value, "", -1, 32)
    with pytest.raises(ValueError, match="uses blocks of 256 weights"):
        non_scaled_fake_quantize(weight, Dtype.gguf_q4_k.value, "", -1, 32, "even")
    with pytest.raises(ValueError, match="not a multiple of the block size"):
        gguf_format.quantize(weight[:, :128])
    with pytest.raises(ValueError, match="NaN or infinity"):
        gguf_format.quantize(torch.full_like(weight, float("nan")))
    with pytest.raises(ValueError, match="importance contains NaN or infinity"):
        gguf_format.quantize(weight, torch.full_like(importance, float("inf")))
    with pytest.raises(ValueError, match="does not fit a tensor of shape"):
        gguf_format.quantize(weight, importance[:128])
    with pytest.raises(ValueError, match="expected a uint8 tensor"):
        gguf_format.dequantize(weight)
    with pytest.raises(ValueError, match="not a multiple of the type size"):
        gguf_format.dequantize(torch.zeros(4, 100, dtype=torch.uint8, device=torch_device))
