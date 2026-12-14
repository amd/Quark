#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
Edge-case tests of the ``IQ2_XXS``, ``IQ2_XS`` and ``IQ2_S`` encoders of llama.cpp.

The comparison with llama.cpp's blocks of the golden inputs, the decoding by the ``gguf`` package, the per-expert
importance and the missing-importance error of these formats are tested for all GGUF formats by
``test_gguf_block_formats.py``. This file covers what is specific to the IQ2 formats: all-zero blocks, groups that are
already grid points, the parity of the stored signs, the negative-scale branch of ``IQ2_XS``, the chunking of the
encoders, the input checks of ``IQ2_S`` and the device of the codebook tables.
"""

import hashlib
from types import ModuleType

import numpy as np
import pytest
import torch
from test_for_torch.test_gguf_block_formats import REFERENCE_DEVICE, _golden_inputs

from quark.common.utils.testing_utils import skip_if_no_gpu, torch_device
from quark.torch.kernel.hw_emulation.gguf_formats import get_gguf_format, iq2_s, iq2_xs, iq2_xxs
from quark.torch.kernel.hw_emulation.gguf_formats.iq2_grid import get_iq2_decoded_points, get_iq2_grid

# SHA-256 of the blocks written by llama.cpp's `ggml_quantize_chunk` (libggml-base, commit
# 7170cad4d02f7907517613931840cbb2367399a3) for the inputs built by `_on_grid_inputs` and `_odd_negatives_inputs` (of
# IQ2_XXS) and by `test_iq2_xs_negative_scale_complements_stored_signs` (of IQ2_XS), each with its importance vector.
LLAMA_CPP_IQ2_XXS_ON_GRID_SHA256 = "4f611d46486ed54e4e8469da0a19f768e1d50d949aaa0b76d87d985ad9a4afe0"
LLAMA_CPP_IQ2_XXS_ODD_NEGATIVES_SHA256 = "04cd919a54cf502efcb41f41e58d05012bc9cb9c65b8fbb09e12bfce5345cf3b"
LLAMA_CPP_IQ2_XS_NEGATIVE_SCALE_SHA256 = "624c75e15ebcdebec1b22caa019b71bdfa554b1bc6b732eee57de24053ecaca9"

GROUP_SIZE = 8
BLOCK_SIZE = 256

# Byte ranges of `block_iq2_xs`: fp16 d, 32 16-bit codes (9-bit grid index, 7 sign bits), 8 scale bytes.
IQ2_XS_CODES_BYTES = slice(2, 66)
# Byte ranges of `block_iq2_s`: fp16 d, 32 low index bytes, 32 sign bytes, 8 bytes of index high bits, 8 scale bytes.
IQ2_S_INDEX_BYTES = slice(2, 34)
IQ2_S_SIGN_BYTES = slice(34, 66)
IQ2_S_HIGH_BITS_BYTES = slice(66, 74)


def _sha256(blocks: torch.Tensor) -> str:
    """
    :param torch.Tensor blocks: Encoded blocks.
    :return: The SHA-256 of the raw bytes of ``blocks``.
    :rtype: str
    """
    return hashlib.sha256(blocks.cpu().numpy().tobytes()).hexdigest()


def _iq2_xxs_on_grid_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build two ``IQ2_XXS`` super-blocks whose 64 groups of 8 are points of the grid times ``1/64``, each with an even
    number of negative values, and a uniform importance.

    :return: The weight ``(1, 512)``, the importance ``(512,)``, the point index ``(64,)`` and the negative-value mask
        ``(64, 8)`` of every group.
    """
    random_state = np.random.RandomState(7)
    grid = get_iq2_grid(256)
    point_index = torch.from_numpy(random_state.choice(256, size=64, replace=False))
    negative = torch.from_numpy(random_state.rand(64, GROUP_SIZE) < 0.5)
    # Make the number of negative values of every group even by toggling the last sign when needed.
    odd = negative.sum(-1) % 2 == 1
    negative[:, -1] ^= odd
    values = grid.points[point_index].to(torch.float32) / 64
    weight = torch.where(negative, -values, values).reshape(1, -1)
    return weight, torch.ones(512), point_index, negative


def _iq2_xxs_odd_negatives_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build two ``IQ2_XXS`` super-blocks where every group of 8 has an odd number of negative values (1, 3, 5 or 7), with
    distinct magnitudes, and a positive importance that is not uniform.

    :return: The weight ``(2, 256)`` and the importance ``(256,)``.
    """
    random_state = np.random.RandomState(11)
    magnitude = random_state.permutation(512).reshape(2, 256).astype(np.float32) / 256 + 0.25
    negative = np.zeros((2, 32, GROUP_SIZE), dtype=bool)
    for row in range(2):
        for group in range(32):
            count = 2 * (group % 4) + 1
            negative[row, group, random_state.choice(GROUP_SIZE, size=count, replace=False)] = True
    weight = np.where(negative.reshape(2, 256), -magnitude, magnitude)
    importance = random_state.randint(1, 16, size=256).astype(np.float32)
    return torch.from_numpy(weight), torch.from_numpy(importance)


def _decoded_negative_mask(format_name: str, blocks: torch.Tensor) -> torch.Tensor:
    """
    :param str format_name: IQ2 format of ``blocks``.
    :param torch.Tensor blocks: Encoded blocks.
    :return: The negative-value mask ``(..., groups, 8)`` that the decoder applies, read back from the decoded values.
    :rtype: torch.Tensor
    """
    decoded = get_gguf_format(format_name).dequantize(blocks)
    return decoded.reshape(*blocks.shape[:-1], -1, GROUP_SIZE) < 0


def _iq2_xxs_grid_indices(blocks: torch.Tensor) -> torch.Tensor:
    """
    :param torch.Tensor blocks: ``IQ2_XXS`` blocks.
    :return: The grid point index of every group: the first 4 bytes of each 8-byte record of a sub-block.
    :rtype: torch.Tensor
    """
    type_size = get_gguf_format("iq2_xxs").type_size
    records = blocks.reshape(-1, type_size)[:, 2:].reshape(-1, 8, 8)
    return records[..., :4].reshape(-1).to(torch.int64)


def _iq2_xs_grid_indices_and_signs(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    :param torch.Tensor blocks: ``(N, 74)`` ``IQ2_XS`` blocks.
    :return: The 9-bit grid index and the 7 stored sign bits of each of the 32 groups, both ``(N, 32)``.
    :rtype: tuple[torch.Tensor, torch.Tensor]
    """
    code_bytes = blocks[:, IQ2_XS_CODES_BYTES].to(torch.int64)
    codes = code_bytes[:, 0::2] | (code_bytes[:, 1::2] << 8)
    return codes & 511, codes >> 9


def _iq2_s_grid_indices(block: torch.Tensor) -> torch.Tensor:
    """
    :param torch.Tensor block: One encoded ``block_iq2_s``.
    :return: The 32 10-bit grid indices of the block.
    :rtype: torch.Tensor
    """
    low_bytes = block[IQ2_S_INDEX_BYTES].to(torch.int64)
    high_bits_bytes = block[IQ2_S_HIGH_BITS_BYTES].to(torch.int64)
    position = torch.arange(32, device=block.device)
    return low_bytes | (((high_bits_bytes[position // 4] >> (2 * (position % 4))) & 0x3) << 8)


@pytest.mark.parametrize("format_name", ["iq2_xxs", "iq2_xs", "iq2_s"])
def test_all_zero_blocks_encode_to_zero_bytes(format_name: str) -> None:
    """
    Verify that an all-zero super-block is written as all-zero bytes (scale 0, no grid index, no sign, like llama.cpp
    which skips it), next to a non-zero super-block that is not, and that it decodes to zeros.

    :param str format_name: IQ2 format under test.
    """
    gguf_format = get_gguf_format(format_name)
    weight = torch.zeros(3, 2 * BLOCK_SIZE, device=torch_device)
    weight[1, BLOCK_SIZE:] = torch.linspace(-1, 1, BLOCK_SIZE, device=torch_device)
    importance = torch.ones(2 * BLOCK_SIZE, device=torch_device)

    encoded = gguf_format.quantize(weight, importance)

    blocks = encoded.reshape(3, 2, gguf_format.type_size)
    assert not bool(blocks[0].any()) and not bool(blocks[2].any()) and not bool(blocks[1, 0].any())
    assert bool(blocks[1, 1].any())
    decoded = gguf_format.dequantize(encoded)
    assert not bool(decoded[0].any()) and not bool(decoded[2].any()) and not bool(decoded[1, :BLOCK_SIZE].any())


def test_iq2_xxs_groups_on_the_grid_keep_their_point_and_signs() -> None:
    """
    Verify that ``IQ2_XXS`` groups that are already grid points (times a common scale) keep their point and their
    signs, and that the bytes equal llama.cpp's. Runs on the CPU, where the llama.cpp hashes were verified.
    """
    weight, importance, point_index, negative = _iq2_xxs_on_grid_inputs()

    encoded = get_gguf_format("iq2_xxs").quantize(weight, importance)

    assert _sha256(encoded) == LLAMA_CPP_IQ2_XXS_ON_GRID_SHA256
    assert torch.equal(_iq2_xxs_grid_indices(encoded), point_index)
    assert torch.equal(_decoded_negative_mask("iq2_xxs", encoded).reshape(-1, GROUP_SIZE), negative)


def test_iq2_xs_groups_on_the_grid_keep_their_points_and_signs() -> None:
    """
    Verify that ``IQ2_XS`` groups which are scaled grid points with an even number of negative signs are encoded as
    exactly those points and signs. Every point has a value 5, so that the first candidate scale ``max / 5`` of every
    sub-block is exact. (When a sub-block holds no 5, llama.cpp's search can settle on other points, which the bytes of
    the golden test of ``test_gguf_block_formats.py`` cover.)
    """
    grid = get_iq2_grid(512)
    generator = torch.Generator().manual_seed(0)
    points_with_five = torch.nonzero((grid.points == 5).any(dim=-1)).squeeze(-1)
    point_indices = points_with_five[torch.randint(0, points_with_five.numel(), (2, 32), generator=generator)]
    stored_signs = torch.randint(0, 128, (2, 32), generator=generator)
    bit = torch.arange(GROUP_SIZE)
    sign_bits = (stored_signs.unsqueeze(-1) >> bit) & 1
    # The 8th sign is the parity of the 7 stored ones, so every group has an even number of negative values.
    sign_bits[..., 7] = sign_bits[..., :7].sum(dim=-1) % 2
    signs = 1.0 - 2.0 * sign_bits.to(torch.float32)
    weight = (2.0**-6 * grid.points[point_indices].to(torch.float32) * signs).reshape(2, BLOCK_SIZE)

    encoded = get_gguf_format("iq2_xs").quantize(weight.to(torch_device), torch.ones(BLOCK_SIZE, device=torch_device))

    grid_indices, decoded_signs = _iq2_xs_grid_indices_and_signs(encoded)
    assert torch.equal(grid_indices.cpu(), point_indices)
    assert torch.equal(decoded_signs.cpu(), stored_signs)


def test_iq2_s_block_on_the_grid_is_encoded_exactly() -> None:
    """
    Verify that an ``IQ2_S`` block whose groups of 8 are all grid points (times one scale, with random signs) is
    encoded with exactly those points and signs, and decodes to a multiple of the input.
    """
    grid = get_iq2_grid(1024)
    generator = torch.Generator().manual_seed(0)
    # Points holding the largest value 5, so that each group's maximum fixes the scale of the exact fit.
    candidates = torch.nonzero((grid.points == 5).any(dim=-1)).squeeze(-1)
    chosen = candidates[torch.randint(candidates.numel(), (32,), generator=generator)]
    negative = torch.rand(32, GROUP_SIZE, generator=generator) < 0.5
    values = grid.points[chosen].to(torch.float32) * 0.01
    weight = torch.where(negative, -values, values).reshape(1, BLOCK_SIZE)
    gguf_format = get_gguf_format("iq2_s")

    encoded = gguf_format.quantize(weight.to(torch_device))[0]

    assert torch.equal(_iq2_s_grid_indices(encoded).cpu(), chosen)
    bit_values = 2 ** torch.arange(GROUP_SIZE)
    expected_sign_bytes = (negative.to(torch.int64) * bit_values).sum(dim=-1)
    assert torch.equal(encoded[IQ2_S_SIGN_BYTES].cpu().to(torch.int64), expected_sign_bytes)
    decoded = gguf_format.dequantize(encoded.unsqueeze(0))[0].cpu()
    # The decoded grid stores the values 1, 3, 5 as 8, 25, 43 with a common scale.
    expected_points = grid.decoded_points[chosen]
    ratio = decoded.reshape(32, GROUP_SIZE) / torch.where(negative, -expected_points, expected_points)
    assert torch.equal(ratio, ratio[0, 0].expand_as(ratio))


def test_iq2_xxs_odd_number_of_negatives_flips_the_least_important_sign() -> None:
    """
    Verify that, as only 7 sign bits are stored per ``IQ2_XXS`` group, a group with an odd number of negative values
    gets the sign of its value of smallest ``weight * x * x`` flipped (ggml's sign-parity fix), and that the bytes equal
    llama.cpp's. Runs on the CPU, where the llama.cpp hashes were verified.
    """
    weight, importance = _iq2_xxs_odd_negatives_inputs()

    encoded = get_gguf_format("iq2_xxs").quantize(weight, importance)

    assert _sha256(encoded) == LLAMA_CPP_IQ2_XXS_ODD_NEGATIVES_SHA256
    groups = weight.reshape(-1, GROUP_SIZE)
    decoded_negative = _decoded_negative_mask("iq2_xxs", encoded).reshape(-1, GROUP_SIZE)
    changed = decoded_negative != (groups < 0)
    assert torch.equal(changed.sum(-1), torch.ones(groups.shape[0], dtype=torch.int64))

    # The search weight is importance * sqrt(sigma2 + x^2) with sigma2 the mean square of the super-block.
    sigma2 = (weight * weight).mean(-1, keepdim=True)
    search_weight = (importance * torch.sqrt(sigma2 + weight * weight)).reshape(-1, GROUP_SIZE)
    expected_flip = (search_weight * groups * groups).argmin(-1)
    assert torch.equal(changed.int().argmax(-1), expected_flip)


def test_iq2_xs_odd_number_of_negatives_flips_the_least_important_sign() -> None:
    """
    Verify the ``IQ2_XS`` sign-parity fix: a group with one negative value cannot be stored (the 8th sign is the parity
    of the others), so the sign of its element with the smallest ``weight * x * x`` is flipped instead.
    """
    gguf_format = get_gguf_format("iq2_xs")
    group = torch.tensor([0.5, 0.4, -0.3, 0.6, 0.2, 0.7, 0.8, 0.9], device=torch_device)
    weight = group.repeat(32).reshape(1, BLOCK_SIZE)

    decoded = gguf_format.dequantize(gguf_format.quantize(weight, torch.ones(BLOCK_SIZE, device=torch_device)))

    expected_signs = torch.tensor([1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0], device=torch_device).repeat(32)
    assert torch.equal(torch.sign(decoded[0]), expected_signs)


def test_iq2_s_keeps_an_odd_number_of_negative_values() -> None:
    """
    Verify that, unlike ``IQ2_XXS`` and ``IQ2_XS``, ``IQ2_S`` stores the 8 sign bits of a group as they are: a group
    with a single negative value keeps exactly that sign bit and decodes with the same signs as the input.
    """
    gguf_format = get_gguf_format("iq2_s")
    generator = torch.Generator().manual_seed(1)
    weight = torch.rand(1, BLOCK_SIZE, generator=generator) + 0.5
    weight[0, 3] = -weight[0, 3]
    weight = weight.to(torch_device)

    encoded = gguf_format.quantize(weight)[0]

    expected_sign_bytes = torch.zeros(32, dtype=torch.uint8, device=torch_device)
    expected_sign_bytes[0] = 1 << 3
    assert torch.equal(encoded[IQ2_S_SIGN_BYTES], expected_sign_bytes)
    decoded = gguf_format.dequantize(encoded.unsqueeze(0))[0]
    assert torch.equal(torch.signbit(decoded), torch.signbit(weight[0]))


def test_iq2_xs_negative_scale_complements_stored_signs() -> None:
    """
    Verify the branch of llama.cpp where the fitted scale of a sub-block of ``IQ2_XS`` is negative and its stored signs
    are complemented. In every group, ``-100`` makes the number of negative values odd, so the sign of the element with
    the smallest ``weight * x * x`` is flipped: ``0.01``, whose large importance then dominates ``sumqx``. The bytes
    equal llama.cpp's. Runs on the CPU, where the llama.cpp hashes were verified.
    """
    weight = torch.full((1, BLOCK_SIZE), 100.0, device=REFERENCE_DEVICE)
    weight[:, 0::8] = -100.0
    weight[:, 1::8] = 0.01
    importance = torch.full((BLOCK_SIZE,), 1e-7, device=REFERENCE_DEVICE)
    importance[1::8] = 1.0

    encoded = get_gguf_format("iq2_xs").quantize(weight, importance)

    assert _sha256(encoded) == LLAMA_CPP_IQ2_XS_NEGATIVE_SCALE_SHA256


@pytest.mark.parametrize(
    "chunked_module, format_name",
    [(iq2_xxs, "iq2_xxs"), (iq2_xs, "iq2_xs"), (iq2_s, "iq2_s")],
)
def test_chunked_encoding_is_byte_identical(
    monkeypatch: pytest.MonkeyPatch, chunked_module: ModuleType, format_name: str
) -> None:
    """
    Verify that splitting the super-blocks into chunks, which bounds the memory of the search, does not change the
    encoded bytes, with and without an importance vector (where the format accepts none).

    :param pytest.MonkeyPatch monkeypatch: Fixture that restores the chunk size after the test.
    :param ModuleType chunked_module: Module whose ``_CHUNK_BLOCKS`` is reduced to force several chunks.
    :param str format_name: IQ2 format under test.
    """
    weight, importance = _golden_inputs(torch_device)
    gguf_format = get_gguf_format(format_name)
    importance_cases = [importance] if gguf_format.requires_importance else [None, importance]
    unchunked = [gguf_format.quantize(weight, case_importance) for case_importance in importance_cases]

    monkeypatch.setattr(chunked_module, "_CHUNK_BLOCKS", 3)

    for case_importance, expected in zip(importance_cases, unchunked, strict=True):
        assert torch.equal(gguf_format.quantize(weight, case_importance), expected)


@pytest.mark.parametrize("format_name", ["iq2_xxs", "iq2_xs", "iq2_s"])
def test_shared_importance_of_a_batched_weight_matches_per_matrix_encoding(format_name: str) -> None:
    """
    Verify that an importance of shape ``(K,)`` is shared by all the matrices of a ``(num_experts, rows, K)`` weight,
    i.e. that it encodes like each ``(rows, K)`` matrix with that importance.

    :param str format_name: IQ2 format under test.
    """
    weight, importance = _golden_inputs(torch_device)
    gguf_format = get_gguf_format(format_name)
    experts = weight.reshape(2, 8, 1024)

    encoded = gguf_format.quantize(experts, importance)

    assert encoded.shape == (2, 8, 1024 // BLOCK_SIZE * gguf_format.type_size)
    for expert_index in range(2):
        assert torch.equal(encoded[expert_index], gguf_format.quantize(experts[expert_index], importance))
    assert gguf_format.dequantize(encoded).shape == experts.shape


def test_iq2_s_negative_importance_raises() -> None:
    """Verify that a negative importance, on which llama.cpp aborts in ``iq2_find_best_neighbour``, raises."""
    generator = torch.Generator().manual_seed(3)
    weight = torch.randn(2, BLOCK_SIZE, generator=generator).to(torch_device)

    with pytest.raises(ValueError, match="negative importance"):
        get_gguf_format("iq2_s").quantize(weight, -torch.ones(BLOCK_SIZE, device=torch_device))


def test_codebook_tables_are_built_on_the_cpu_under_another_default_device() -> None:
    """
    Verify that the codebook tables are built on the CPU even when the first call happens under another default device
    (``meta`` here, ``cuda`` in practice): they are cached for the whole process, and the encoders move them to the
    device of their input.
    """
    get_iq2_grid.cache_clear()
    try:
        with torch.device("meta"):
            grid = get_iq2_grid(256)
        assert grid.neighbours.device.type == "cpu"
        assert grid.points.device.type == "cpu"
    finally:
        get_iq2_grid.cache_clear()


@skip_if_no_gpu
@pytest.mark.parametrize("format_name", ["iq2_xxs", "iq2_xs", "iq2_s"])
def test_encoding_under_a_gpu_default_device_is_unchanged(format_name: str) -> None:
    """
    Verify that encoding a CPU tensor inside a ``with torch.device(<gpu>)`` block, with the codebook tables built
    there too, gives the same blocks as under the CPU default device: no table or constant follows the default device.

    :param str format_name: IQ2 format under test.
    """
    gguf_format = get_gguf_format(format_name)
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(4, 512, generator=generator)
    importance = torch.rand(512, generator=generator) + 0.1
    expected = gguf_format.quantize(weight, importance)

    get_iq2_grid.cache_clear()
    try:
        with torch.device(torch_device):
            actual = gguf_format.quantize(weight, importance)
    finally:
        get_iq2_grid.cache_clear()
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("default_dtype", [torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("format_name", ["iq2_xxs", "iq2_xs", "iq2_s"])
def test_default_dtype_does_not_change_encoding_or_decoding(format_name: str, default_dtype: torch.dtype) -> None:
    """
    Verify that a non-float32 default dtype changes neither the blocks of a float32 input nor the float32 decoded
    values: no buffer of the encoders or decoders follows the default dtype.

    :param str format_name: IQ2 format under test.
    :param torch.dtype default_dtype: Default dtype set while encoding and decoding.
    """
    gguf_format = get_gguf_format(format_name)
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(4, 512, generator=generator).to(torch_device)
    importance = (torch.rand(512, generator=generator) + 0.1).to(torch_device)
    expected_blocks = gguf_format.quantize(weight, importance)
    expected_values = gguf_format.dequantize(expected_blocks)

    original_default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default_dtype)
        blocks = gguf_format.quantize(weight, importance)
        values = gguf_format.dequantize(expected_blocks)
    finally:
        torch.set_default_dtype(original_default_dtype)
    assert torch.equal(blocks, expected_blocks)
    assert values.dtype == torch.float32
    assert torch.equal(values, expected_values)


@pytest.mark.parametrize(("format_name", "grid_size"), [("iq2_xxs", 256), ("iq2_xs", 512), ("iq2_s", 1024)])
def test_decoding_does_not_build_the_encoder_tables(format_name: str, grid_size: int) -> None:
    """
    Verify that decoding only builds the decoded values of the codebook, not the neighbour lists of the encoder, which
    take several GiB while they are computed, and that those values are the ones of the full codebook.

    :param str format_name: IQ2 format under test.
    :param int grid_size: Number of points of its codebook.
    """
    gguf_format = get_gguf_format(format_name)
    get_iq2_grid.cache_clear()
    get_iq2_decoded_points.cache_clear()
    try:
        gguf_format.dequantize(torch.zeros(1, gguf_format.type_size, dtype=torch.uint8))
        assert get_iq2_grid.cache_info().currsize == 0
        assert get_iq2_decoded_points.cache_info().currsize == 1
        assert torch.equal(get_iq2_decoded_points(grid_size), get_iq2_grid(grid_size).decoded_points)
    finally:
        get_iq2_grid.cache_clear()
        get_iq2_decoded_points.cache_clear()
