#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from functools import reduce
from typing import TYPE_CHECKING, TypeVar

import torch
from torch import Tensor

from quark.torch.quantization.config.type import MX6, MX9, Dtype, QSchemeType, ZeroPointType
from quark.torch.quantization.constants import PER_GROUP_INT_TRANSPOSE_DTYPES
from quark.torch.quantization.utils import get_dtype_params
from quark.torch.utils.numerics import safe_log2

if TYPE_CHECKING:
    from quark.torch.quantization.config.config import QTensorConfig

T = TypeVar("T", bound="PackMethod")


def _pack(x: Tensor, n_bits: int) -> Tensor:
    return reduce(
        torch.bitwise_or,
        [x[..., i :: (8 // n_bits)] << (8 - (i + 1) * n_bits) for i in range(8 // n_bits)],
    )


def _unpack(x: Tensor, n_bits: int) -> Tensor:
    return torch.stack(
        [(x >> (8 - (i + 1) * n_bits)) & ((1 << n_bits) - 1) for i in range(8 // n_bits)],
        dim=-1,
    ).flatten(-2)


class PackMethod:
    def __init__(self, qscheme: str | None, dtype: str) -> None:
        self.qscheme = qscheme
        self.dtype = dtype
        self.qparams_per_item = 1

    def pack(self, to_pack: torch.Tensor, reorder: bool) -> torch.Tensor:
        return to_pack

    def unpack(
        self, to_unpack: torch.Tensor, reorder: bool, origin_packed_axis_size: int | None = None
    ) -> torch.Tensor:
        return to_unpack

    def transpose(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    def _infer_scale_zero_point_shape(
        self,
        unpacked_shape: tuple[int, ...],
        quantization_spec: "QTensorConfig",
        legacy: bool = False,
        custom_mode: str = "quark",
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        shape_list = list(unpacked_shape)
        if quantization_spec.qscheme == QSchemeType.per_tensor:
            zero_point_shape: tuple[int, ...] = ()
            # TODO: del here safely
            # For per-tensor integer models, there used to be a bug in the export in quark<1.0 where serialized scale for per-tensor quantization would be of shape `torch.Size([1])` instead of the expected `torch.Size([])`.
            # if legacy and quantization_spec.dtype in INT_QUANT_DTYPES:
            #     scale_shape: Tuple[int, ...] = (1, )
            # else:
            #     scale_shape = ()
            scale_shape: tuple[int, ...] = ()
        elif quantization_spec.qscheme == QSchemeType.per_channel:
            axis = quantization_spec.ch_axis
            assert axis is not None, "ch_axis should be specified for per_channel quantization"
            scale_shape = (shape_list[axis],)
            if shape_list[axis] % self.qparams_per_item != 0:
                raise ValueError(
                    f"shape_list[axis]={shape_list[axis]} is not divisible by the packing size qparams_per_item={self.qparams_per_item}. Please open an issue."
                )
            zero_point_shape = (shape_list[axis] // self.qparams_per_item,)
        elif quantization_spec.qscheme == QSchemeType.per_group:
            if quantization_spec.group_size is None:
                raise ValueError(
                    "The group_size should be specified in the quantization config when using qscheme=QSchemeType.per_group. Got group_size=None."
                )
            if len(shape_list) != 2:
                raise ValueError(
                    "Per-group quantization is only supported for 2D tensors. Got a tensor with shape {shape_list}."
                )
            group_size = quantization_spec.group_size
            if quantization_spec.ch_axis in [1, -1]:
                if (
                    not legacy
                    and quantization_spec.dtype in PER_GROUP_INT_TRANSPOSE_DTYPES
                    or legacy
                    and custom_mode == "awq"
                ):
                    scale_shape = (shape_list[-1] // group_size, shape_list[0])
                else:  # pragma: no cover
                    # PR #1070 added a transpose for the scale for uint4/int4 data types, whenever using per-group quantization.
                    # Before quark==1.0, only custom AWQ models used to transpose the scale.
                    scale_shape = (shape_list[0], shape_list[-1] // group_size)
                # Float zero-point is stored unpacked (same shape as scale); integer
                # zero-point is packed qparams_per_item along the output dimension.
                if getattr(quantization_spec, "zero_point_type", None) == ZeroPointType.float32:
                    zero_point_shape = scale_shape
                else:
                    zero_point_shape = (shape_list[-1] // group_size, shape_list[0] // self.qparams_per_item)
            else:
                raise NotImplementedError(
                    f"Packed shape inference for per group quantization with `ch_axis={quantization_spec.ch_axis}` is not implemented in Quark. Please open an issue."
                )
        elif quantization_spec.qscheme == QSchemeType.per_block:
            block_size = quantization_spec.block_size
            if block_size is None or len(block_size) != len(shape_list):
                raise ValueError(
                    f"per_block quantization requires block_size with one entry per tensor dim; got block_size={block_size} for shape {shape_list}."
                )
            if any(dim % blk != 0 for dim, blk in zip(shape_list, block_size, strict=False)):
                raise ValueError(
                    f"per_block tensor dims {shape_list} must each be divisible by block_size {block_size}."
                )
            scale_shape = tuple(dim // blk for dim, blk in zip(shape_list, block_size, strict=False))
            zero_point_shape = () if quantization_spec.symmetric else scale_shape

        return scale_shape, zero_point_shape

    def _infer_tensor_shape(self, unpacked_shape: tuple[int, ...]) -> tuple[int, ...]:
        return unpacked_shape

    def infer_packed_shape(
        self,
        unpacked_shape: tuple[int, ...],
        quantization_spec: "QTensorConfig",
        legacy: bool = False,
        custom_mode: str = "quark",
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        packed_tensor_shape = self._infer_tensor_shape(unpacked_shape=unpacked_shape)

        scale_shape, zero_point_shape = self._infer_scale_zero_point_shape(
            unpacked_shape=unpacked_shape, quantization_spec=quantization_spec, legacy=legacy, custom_mode=custom_mode
        )

        return packed_tensor_shape, scale_shape, zero_point_shape


# TODO：Implement the pack func @hongwei
class Pack_2_bits(PackMethod):
    def __init__(self, qscheme: str | None, dtype: str) -> None:
        super().__init__(qscheme, dtype)

    def pack(self, to_pack: torch.Tensor, reorder: bool) -> torch.Tensor:
        to_pack = self.transpose(to_pack)  # per_group quantization transposes the weight.
        return to_pack

    def unpack(
        self, to_unpack: torch.Tensor, reorder: bool, origin_packed_axis_size: int | None = None
    ) -> torch.Tensor:
        to_unpack = self.transpose(to_unpack)
        return to_unpack

    def transpose(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim > 2:
            raise ValueError("Only supports tensors with dimensions not greater than 2.")
        if self.qscheme == "per_group":  # pragma: no cover
            tensor = tensor.t().contiguous()
        return tensor

    def _infer_tensor_shape(self, unpacked_shape: tuple[int, ...]) -> tuple[int, ...]:
        out_features, in_features = unpacked_shape

        if self.qscheme == "per_group":
            shape = (in_features, out_features)
        else:
            shape = (out_features, in_features)

        return shape


class Pack_uint2(PackMethod):
    """Packs 4 UINT2 values (range 0..3) into one uint8 byte (4 x 2-bit, MSB-first).

    Uses the shared ``_pack``/``_unpack`` helpers, same byte layout as the other
    sub-byte packers: a contiguous group ``[v0,v1,v2,v3]`` -> ``v0<<6|v1<<4|v2<<2|v3``.
    Unsigned, so no sign-extension on unpack. Per-group quantization transposes the
    weight first (like the int4 packer).
    """

    def __init__(self, qscheme: str | None, dtype: str) -> None:
        super().__init__(qscheme, dtype)
        self.qparams_per_item = 4

    def pack(self, to_pack: torch.Tensor, reorder: bool = True) -> torch.Tensor:
        if to_pack.ndim > 2:
            raise ValueError("Pack: Only supports tensors with dimensions not greater than 2.")
        to_pack = self.transpose(to_pack)
        if to_pack.shape[-1] % 4 != 0:
            raise NotImplementedError(
                f"UINT2 packing requires the packed axis to be a multiple of 4. Got {to_pack.shape[-1]}."
            )
        if to_pack.numel() > 0 and (int(to_pack.min()) < 0 or int(to_pack.max()) > 3):
            raise ValueError(
                f"UINT2 packing expects values in [0, 3]; got range "
                f"[{int(to_pack.min())}, {int(to_pack.max())}]. Signed/out-of-range input would be "
                "silently wrapped by the 0x03 mask, producing incorrect packed data."
            )
        masked = (to_pack.to(torch.int32) & 0x03).to(torch.uint8)
        return _pack(masked, 2).contiguous()

    def unpack(
        self, to_unpack: torch.Tensor, reorder: bool = True, origin_packed_axis_size: int | None = None
    ) -> torch.Tensor:
        if to_unpack.ndim > 2:
            raise ValueError("Unpack: Only supports tensors with dimensions not greater than 2.")
        unpacked = _unpack(to_unpack, 2).to(torch.int32)  # values 0..3, unsigned
        unpacked = self.transpose(unpacked)
        if origin_packed_axis_size is not None and origin_packed_axis_size != unpacked.shape[0]:
            if unpacked.dim() == 2:
                unpacked = unpacked[:origin_packed_axis_size, :]
            elif unpacked.dim() == 1:
                unpacked = unpacked[:origin_packed_axis_size]
        return unpacked

    def transpose(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim > 2:
            raise ValueError("Only supports tensors with dimensions not greater than 2.")
        if self.qscheme == "per_group":
            tensor = tensor.t().contiguous()
        return tensor

    def _infer_tensor_shape(self, unpacked_shape: tuple[int, ...]) -> tuple[int, ...]:
        shape_list = list(unpacked_shape)
        if self.qscheme == "per_group":
            shape_list[0], shape_list[-1] = shape_list[-1], shape_list[0]
        shape_list[-1] = shape_list[-1] // self.qparams_per_item
        return tuple(shape_list)


class Pack_3_bits(PackMethod):
    """
    Packs 8 INT3 values (3 bits each) into 3 bytes (24 bits):

    - Byte 0: bits[7:0] = [v2[1:0], v1, v0]
    - Byte 1: bits[15:8] = [v5[0], v4, v3, v2[2]]
    - Byte 2: bits[23:16] = [v7, v6, v5[2:1]],

    where vi_[j:k] represents bits j through k of value i.
    """

    def __init__(self, qscheme: str | None, dtype: str) -> None:
        super().__init__(qscheme, dtype)
        self.qparams_per_item = 8

    def pack(self, tensor: torch.Tensor, reorder: bool = True) -> torch.Tensor:
        if tensor.numel() % 8 != 0:
            raise NotImplementedError(
                f"Currently the INT3 packing logic only supports input sizes that are multiples of 8. Got {tensor.numel()}"
            )

        input_shape = list(tensor.shape)
        tensor = tensor.reshape(-1, 8)

        # Mask to 3 bits for int3
        if self.dtype == "int3":
            tensor = tensor & 0b00000111

        # convert for left shift operations
        tensor = tensor.to(torch.uint32)
        tensor = tensor.view(torch.int32)

        # pack 8 values into 24 bits -> [v7, ..., v0]
        packed_24bit = (
            (tensor[..., 0] << 0)
            | (tensor[..., 1] << 3)
            | (tensor[..., 2] << 6)
            | (tensor[..., 3] << 9)
            | (tensor[..., 4] << 12)
            | (tensor[..., 5] << 15)
            | (tensor[..., 6] << 18)
            | (tensor[..., 7] << 21)
        )

        byte0 = packed_24bit & 0b11111111  # byte0 = [v2[1:0], v1, v0]
        byte1 = (packed_24bit >> 8) & 0b11111111  # byte1 = [v5[0], v4, v3, v2[2]]
        byte2 = (packed_24bit >> 16) & 0b11111111  # byte2 = [v7, v6, v5[2:1]]

        # stack bytes and convert to uint8
        tensor = torch.stack([byte0, byte1, byte2], dim=-1).to(torch.uint8)

        # calculate output shape: 8 values -> 3 bytes
        input_shape[-1] = input_shape[-1] // 8 * 3
        return tensor.reshape(input_shape)

    def unpack(
        self, tensor: torch.Tensor, reorder: bool = True, origin_packed_axis_size: int | None = None
    ) -> torch.Tensor:
        input_shape = list(tensor.shape)

        # reshape to groups of 3 bytes
        tensor = tensor.reshape(-1, 3)

        # reconstruct packed 24 bit tensor
        byte0 = tensor[..., 0].to(torch.int32)
        byte1 = tensor[..., 1].to(torch.int32)
        byte2 = tensor[..., 2].to(torch.int32)
        packed_24bit = byte0 | (byte1 << 8) | (byte2 << 16)

        # extract the 8 values using bit shifts
        unpacked = torch.stack([(packed_24bit >> (i * 3)) & 0b00000111 for i in range(8)], dim=-1).to(torch.int8)

        if self.dtype == "int3":
            mask = (unpacked & 0b00000100).bool()
            unpacked = torch.where(mask, unpacked | 0b11111000, unpacked)

        # output shape: 3 bytes -> 8 values
        input_shape[-1] = input_shape[-1] * 8 // 3

        return unpacked.reshape(input_shape)

    def _infer_tensor_shape(self, unpacked_shape: tuple[int, ...]) -> tuple[int, ...]:
        shape_list = list(unpacked_shape)
        # 8 values -> 3 bytes
        shape_list[-1] = shape_list[-1] // 8 * 3
        return tuple(shape_list)


class Pack_4_bits(PackMethod):
    def __init__(self, qscheme: str | None, dtype: str) -> None:
        super().__init__(qscheme, dtype)
        self.qparams_per_item = 8

    def pack(self, to_pack: torch.Tensor, reorder: bool = True) -> torch.Tensor:
        if to_pack.ndim > 2:
            raise ValueError("Pack: Only supports tensors with dimensions not greater than 2.")

        to_pack = self.transpose(to_pack)

        org_ndim = to_pack.ndim
        if org_ndim == 1:
            to_pack = to_pack.unsqueeze(0)
        if reorder:
            order_map = [0, 2, 4, 6, 1, 3, 5, 7]
        else:
            order_map = [0, 1, 2, 3, 4, 5, 6, 7]
        pack_num = 8
        if to_pack.ndim == 2:
            new_channel_num = (to_pack.shape[1] + pack_num - 1) // pack_num
            packed = torch.zeros(to_pack.shape[0], new_channel_num, dtype=torch.int32, device=to_pack.device)
            for c in range(new_channel_num):
                for i in range(pack_num):
                    # Use -3 as an example, high_position is 11111111,cause bit_or generate errors, so we can't use int4 directly                    idx = c * pack_num + order_map[i]
                    idx = c * pack_num + order_map[i]
                    # skip padding data
                    if idx >= to_pack.shape[1]:
                        continue
                    packed_col = to_pack[:, idx]
                    if self.dtype == "int4":
                        packed_col = packed_col & 0x0F
                    packed[:, c] = torch.bitwise_or(packed[:, c], torch.bitwise_left_shift(packed_col, i * 4))
        elif to_pack.ndim == 0:
            packed = to_pack.to(torch.int32)
        if org_ndim == 1:
            packed = packed.squeeze(0)

        return packed

    def unpack(
        self, to_unpack: torch.Tensor, reorder: bool = True, origin_packed_axis_size: int | None = None
    ) -> torch.Tensor:
        if to_unpack.ndim > 2:
            raise ValueError("Unpack: Only supports tensors with dimensions not greater than 2.")

        shifts = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], device=to_unpack.device)
        ORDER = [0, 4, 1, 5, 2, 6, 3, 7]
        org_ndim = to_unpack.ndim
        if org_ndim == 1:
            to_unpack = to_unpack.unsqueeze(0)
        if to_unpack.ndim == 2:
            unpacked = (to_unpack.unsqueeze(-1) >> shifts.view(1, 1, -1)).view(to_unpack.shape[0], -1).to(torch.int8)
            if reorder:
                order_tensor = torch.arange(
                    unpacked.shape[-1],
                    dtype=torch.int32,
                    device=unpacked.device,
                )
                order_tensor = order_tensor.view(-1, 8)
                order_tensor = order_tensor[:, ORDER].view(-1)
                unpacked = unpacked[:, order_tensor]

        elif to_unpack.ndim == 0:
            unpacked = to_unpack

        unpacked &= 0b1111
        # Use -3 as an example, we have to restore 00001101 to 11111101, so we can check the fourth digit of the unzipped number,
        # and if the fourth digit == 1 it proves that the number is negative
        if self.dtype == "int4":
            mask = (unpacked & 0x08).bool()
            unpacked[mask] = unpacked[mask] | 0xF0

        if org_ndim == 1:
            unpacked = unpacked.squeeze(0)
        unpacked = self.transpose(unpacked)
        if origin_packed_axis_size is not None and origin_packed_axis_size != unpacked.shape[0]:
            if unpacked.dim() == 2:
                unpacked = unpacked[:origin_packed_axis_size, :]
            if unpacked.dim() == 1:
                unpacked = unpacked[:origin_packed_axis_size]

        return unpacked

    def transpose(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim > 2:
            raise ValueError("Only supports tensors with dimensions not greater than 2.")
        if self.qscheme == "per_group":
            tensor = tensor.t().contiguous()
        return tensor

    def _infer_tensor_shape(self, unpacked_shape: tuple[int, ...]) -> tuple[int, ...]:
        shape_list = list(unpacked_shape)
        if self.qscheme == "per_group":
            # reverse the first dimennsion number to the last dimension number
            shape_list[0], shape_list[-1] = shape_list[-1], shape_list[0]
        shape_list[-1] = shape_list[-1] // self.qparams_per_item
        return tuple(shape_list)


class Pack_8_bits(PackMethod):
    def __init__(self, qscheme: str | None, dtype: str) -> None:
        super().__init__(qscheme, dtype)

    def pack(self, to_pack: torch.Tensor, reorder: bool) -> torch.Tensor:
        to_pack = self.transpose(to_pack)  # per_group quantization transposes the weight.

        if self.dtype == "uint8":
            return to_pack.to(torch.uint8).contiguous()
        else:
            return to_pack.to(torch.int8).contiguous()

    def unpack(
        self, to_unpack: torch.Tensor, reorder: bool, origin_packed_axis_size: int | None = None
    ) -> torch.Tensor:
        to_unpack = self.transpose(to_unpack)
        return to_unpack.to(torch.int32).contiguous()

    def transpose(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim > 2:
            raise ValueError("Only supports tensors with dimensions not greater than 2.")
        if self.qscheme == "per_group":  # pragma: no cover
            tensor = tensor.t().contiguous()
        return tensor

    def _infer_tensor_shape(self, unpacked_shape: tuple[int, ...]) -> tuple[int, ...]:
        out_features, in_features = unpacked_shape

        if self.qscheme == "per_group":
            shape = (in_features, out_features)
        else:
            shape = (out_features, in_features)

        return shape


class Pack_mxfp4(PackMethod):
    def __init__(self, qscheme: str | None, dtype: str) -> None:
        super().__init__(qscheme, dtype)

    def pack(self, tensor: torch.Tensor, reorder: bool, axis: int = -1) -> torch.Tensor:
        input_shape = list(tensor.shape)
        input_shape[axis], input_shape[-1] = input_shape[-1], input_shape[axis]
        tensor = tensor.transpose(axis, -1)

        tensor = tensor.reshape(-1, 33)
        # Degenerate (all-zero) blocks have a zero scale; safe_log2 keeps the
        # int8 cast finite instead of producing -inf bits.
        scale_part = safe_log2(tensor[:, :1]).to(torch.int8).view(torch.uint8)
        element_part = (tensor[:, 1:] / (2.0 ** (127 - 1))).view(torch.int32)
        element_part = ((element_part >> 22) & 0x07) + ((element_part >> 28) & 0x08)
        element_part = element_part.to(torch.uint8)

        element_part = element_part.reshape(-1, 16, 2)
        # using little endian to pack the element_part,
        # for example, there is a torch.tensor([0x1, 0x2, 0x3, 0x4])
        # the packed tensor result should be torch.tensor([0x21, 0x43])
        element_part = (element_part[:, :, 1] << 4) + element_part[:, :, 0]
        ret = torch.cat([scale_part, element_part], dim=-1)

        input_shape[-1] = input_shape[-1] // 33 * 17
        return ret.reshape(input_shape).transpose(axis, -1)

    def unpack(
        self, tensor: torch.Tensor, reorder: bool, origin_packed_axis_size: int | None = None, axis: int = -1
    ) -> torch.Tensor:
        input_shape = list(tensor.shape)
        input_shape[axis], input_shape[-1] = input_shape[-1], input_shape[axis]
        tensor = tensor.transpose(axis, -1)
        tensor = tensor.reshape(-1, 17)
        scale_part = tensor[:, :1].view(torch.int8).to(torch.float32)
        element_part = tensor[:, 1:]

        # Unpack the 4-bit values from each byte
        unpacked = torch.zeros(
            element_part.shape[0], element_part.shape[1] * 2, dtype=torch.uint8, device=tensor.device
        )
        # using little endian to unpack the element_part,
        # for example, there is a torch.tensor([0x21, 0x43])
        # the unpacked tensor result should be torch.tensor([0x1, 0x2, 0x3, 0x4])
        unpacked[:, 1::2] = (element_part >> 4) & 0x0F  # Extract high 4 bits
        unpacked[:, ::2] = element_part & 0x0F  # Extract low 4 bits

        # Convert back to int32 and restore the original scaling
        unpacked = unpacked.to(torch.int32)
        unpacked = ((unpacked & 0x07) << 22) | ((unpacked & 0x08) << 28)
        unpacked = unpacked.view(torch.float32) * (2.0 ** (127 - 1))

        # Concatenate scale and element parts
        ret = torch.cat([2**scale_part, unpacked.reshape(scale_part.shape[0], -1)], dim=-1)

        # Reshape back to original shape
        input_shape[-1] = input_shape[-1] * 33 // 17
        return ret.reshape(input_shape).transpose(axis, -1)

    def transpose(self, tensor: torch.Tensor) -> torch.Tensor:  # to del
        if tensor.ndim > 2:
            raise ValueError("Only supports tensors with dimensions not greater than 2.")
        if self.qscheme == "per_group":  # pragma: no cover
            tensor = tensor.t().contiguous()
        return tensor


class Pack_mxfp6(PackMethod):
    def __init__(self, qscheme: str | None, dtype: str, e_bits: int, m_bits: int) -> None:
        super().__init__(qscheme, dtype)
        self.e_bits = e_bits
        self.m_bits = m_bits

    def pack(self, tensor: torch.Tensor, reorder: bool, axis: int = -1) -> torch.Tensor:
        input_shape = list(tensor.shape)
        input_shape[axis], input_shape[-1] = input_shape[-1], input_shape[axis]
        tensor = tensor.transpose(axis, -1)

        tensor = tensor.reshape(-1, 33)
        scale_part = safe_log2(tensor[:, :1]).to(torch.int8).view(torch.uint8)
        fp6_ebias = (1 << (self.e_bits - 1)) - 1
        element_part = (tensor[:, 1:] / (2.0 ** (127 - fp6_ebias))).view(torch.int32)
        fp6_mbias = 23 - self.m_bits
        element_part = ((element_part >> fp6_mbias) & 0x1F) + ((element_part >> 26) & 0x20)
        element_part = element_part.to(torch.uint8)

        element_part = element_part.reshape(-1, 8, 4)

        tensor_2bit = (element_part >> 4) & 0b11
        tensor_2bit = _pack(tensor_2bit, 2)

        tensor_4bit = element_part & 0b1111
        tensor_4bit = _pack(tensor_4bit, 4)
        element_part = torch.cat([tensor_2bit, tensor_4bit], dim=-1).reshape(-1, 24)
        ret = torch.cat([scale_part, element_part], dim=-1)
        input_shape[-1] = input_shape[-1] // 33 * 25
        return ret.reshape(input_shape).transpose(axis, -1)

    def unpack(
        self,
        tensor: torch.Tensor,
        reorder: bool,
        origin_packed_axis_size: int | None = None,
        axis: int = -1,
    ) -> torch.Tensor:
        input_shape = list(tensor.shape)
        input_shape[axis], input_shape[-1] = input_shape[-1], input_shape[axis]
        tensor = tensor.transpose(axis, -1)
        tensor = tensor.reshape(-1, 25)
        scale_part = tensor[:, :1].view(torch.int8).to(torch.float32)
        element_part = tensor[:, 1:].reshape(-1, 8, 3)

        # Unpack 2-bit and 4-bit portions
        tensor_2bit = element_part[:, :, :1].reshape(-1, 8)
        tensor_4bit = element_part[:, :, 1:].reshape(-1, 16)

        tensor_2bit = _unpack(tensor_2bit, 2)
        tensor_4bit = _unpack(tensor_4bit, 4)

        # Combine unpacked values
        element_part = torch.zeros(tensor_2bit.shape[0], 32, dtype=torch.uint8, device=tensor.device)
        element_part = ((tensor_2bit << 4) & 0x30) | (tensor_4bit & 0x0F)

        # Convert back to float32 with proper scaling
        fp6_ebias = (1 << (self.e_bits - 1)) - 1
        fp6_mbias = 23 - self.m_bits
        element_part = element_part.to(torch.int32)
        element_part = ((element_part & 0x1F) << fp6_mbias) | ((element_part & 0x20) << 26)
        element_part = element_part.view(torch.float32) * (2.0 ** (127 - fp6_ebias))

        # Apply scale and reshape
        ret = torch.cat([2**scale_part, element_part.reshape(scale_part.shape[0], -1)], dim=-1)
        input_shape[-1] = input_shape[-1] * 33 // 25
        return ret.reshape(input_shape).transpose(axis, -1)


class Pack_fp4(PackMethod):
    def __init__(self, qscheme: str | None, dtype: str) -> None:
        super().__init__(qscheme, dtype)
        self.qparams_per_item = 2

    def pack(self, tensor: torch.Tensor, reorder: bool) -> torch.Tensor:
        input_shape = list(tensor.shape)
        tensor = (tensor / (2.0 ** (127 - 1))).view(torch.int32)
        tensor = ((tensor >> 22) & 0x07) + ((tensor >> 28) & 0x08)
        tensor = tensor.to(torch.uint8)

        tensor = tensor.reshape(*input_shape[:-1], input_shape[-1] // 2, 2)
        # using little endian to pack the element_part,
        # for example, there is a torch.tensor([0x1, 0x2])
        # the packed tensor result should be torch.tensor([0x21])
        tensor = (tensor[..., 1] << 4) + tensor[..., 0]
        return tensor

    def unpack(self, tensor: torch.Tensor, reorder: bool, origin_packed_axis_size: int | None = None) -> torch.Tensor:
        # Unpack the 4-bit values from each byte
        original_shape = tensor.shape[:-1]

        tensor = tensor.reshape(-1, tensor.shape[-1])
        unpacked = torch.zeros(tensor.shape[0], tensor.shape[1] * 2, dtype=torch.uint8, device=tensor.device)
        # using little endian to unpack the element_part,
        # for example, there is a torch.tensor([0x21])
        # the unpacked tensor result should be torch.tensor([0x1, 0x2])
        unpacked[:, 1::2] = (tensor >> 4) & 0x0F  # Extract high 4 bits
        unpacked[:, ::2] = tensor & 0x0F  # Extract low 4 bits

        # Convert back to int32 and restore the original scaling
        unpacked = unpacked.to(torch.int32)
        unpacked = ((unpacked & 0x07) << 22) | ((unpacked & 0x08) << 28)
        unpacked = unpacked.view(torch.float32) * (2.0 ** (127 - 1))

        # Restore the original (-2, -3, ...) dimensions (if any)
        unpacked = unpacked.reshape(*original_shape, unpacked.shape[-1])

        return unpacked

    def _infer_tensor_shape(self, unpacked_shape: tuple[int, ...]) -> tuple[int, ...]:
        shape_list = list(unpacked_shape)
        shape_list[-1] = shape_list[-1] // self.qparams_per_item
        return tuple(shape_list)


class Pack_fp6(PackMethod):
    def __init__(self, qscheme: str | None, dtype: str, e_bits: int, m_bits: int) -> None:
        super().__init__(qscheme, dtype)
        self.e_bits = e_bits
        self.m_bits = m_bits

    def pack(self, tensor: torch.Tensor, reorder: bool) -> torch.Tensor:
        input_shape = list(tensor.shape)
        fp6_ebias = (1 << (self.e_bits - 1)) - 1
        tensor = (tensor / (2.0 ** (127 - fp6_ebias))).view(torch.int32)
        fp6_mbias = 23 - self.m_bits
        tensor = ((tensor >> fp6_mbias) & 0x1F) + ((tensor >> 26) & 0x20)
        tensor = tensor.to(torch.uint8)

        tensor = tensor.reshape(-1, 8, 4)

        tensor = tensor.to(torch.uint32)
        tensor = tensor.view(torch.int32)

        combined = (tensor[..., 3] << 18) | (tensor[..., 2] << 12) | (tensor[..., 1] << 6) | tensor[..., 0]
        combined = combined.unsqueeze(-1)

        byte0 = (combined >> 16) & 0xFF
        byte1 = (combined >> 8) & 0xFF
        byte2 = combined & 0xFF

        # From the original fp6 values [v0, v1, v2, v3], we get:
        # byte0:
        # |____________'____|
        #     v3         v2
        #     6b         2b
        #
        # byte1:
        # |________'________|
        #    v2       v1
        #    4b       4b
        #
        # byte2:
        # |_____'___________|
        #    v1       v0
        #    2b       6b

        tensor = torch.cat([byte2, byte1, byte0], dim=-1).to(torch.uint8)

        # And eventually get the packed `tensor` on 3 bytes:
        #
        # |_____'____________|_________'_________||___________'____|
        #   v1      v0           v2        v1         v3        v2
        #   2b      6b           4b        4b         6b        2b
        #
        # This layout is expected by the mfma_scale_f32_16x16x128_f8f6f4 instruction.

        input_shape[-1] = input_shape[-1] // 4 * 3
        return tensor.reshape(input_shape)

    def unpack(
        self,
        tensor: torch.Tensor,
        reorder: bool,
        origin_packed_axis_size: int | None = None,
    ) -> torch.Tensor:
        input_shape = list(tensor.shape)
        tensor = tensor.reshape(*tensor.shape[:-1], -1, 3)

        # The packed `tensor` on 3 bytes (byte2, byte1, byte0):
        #
        # |_____'____________|_________'_________||___________'____|
        #   v1      v0           v2        v1         v3        v2
        #   2b      6b           4b        4b         6b        2b

        byte2 = tensor[..., 0]
        byte1 = tensor[..., 1]
        byte0 = tensor[..., 2]

        val0 = byte2 & 0b00111111

        val1_2b_low = byte2 >> 6
        val1_4b_high = byte1 & 0b00001111

        val2_4b_low = byte1 >> 4
        val2_2b_high = byte0 & 0b00000011

        val3 = byte0 >> 2

        val1 = (val1_4b_high << 2) + val1_2b_low
        val2 = (val2_2b_high << 4) + val2_4b_low

        unpacked = torch.stack((val0, val1, val2, val3), dim=-1)

        fp6_ebias = (1 << (self.e_bits - 1)) - 1
        fp6_mbias = 23 - self.m_bits
        unpacked = unpacked.to(torch.int32)
        unpacked = ((unpacked & 0x1F) << fp6_mbias) | ((unpacked & 0x20) << 26)
        unpacked = unpacked.view(torch.float32) * (2.0 ** (127 - fp6_ebias))

        # Apply scale and reshape
        input_shape[-1] = input_shape[-1] * 4 // 3
        return unpacked.reshape(input_shape)

    def _infer_tensor_shape(self, unpacked_shape: tuple[int, ...]) -> tuple[int, ...]:
        shape_list = list(unpacked_shape)
        shape_list[-1] = shape_list[-1] // 4 * 3
        return tuple(shape_list)


class Pack_mx6_mx9(PackMethod):
    """Packs MicroeXponent real-quantized blocks into Quark torch export bytes."""

    def __init__(
        self, qscheme: str | None, dtype: str, block_size: int, element_bits: int, packed_bytes_per_block: int
    ) -> None:
        super().__init__(qscheme, dtype)
        self.block_size = block_size
        self.element_bits = element_bits
        self.intermediate_values_per_block = block_size + 2
        self.packed_bytes_per_block = packed_bytes_per_block

    def pack(self, to_pack: torch.Tensor, reorder: bool) -> torch.Tensor:
        input_shape = list(to_pack.shape)
        if input_shape[-1] % self.intermediate_values_per_block != 0:
            raise ValueError(
                f"{self.dtype} packing expects the last dimension to be a multiple of "
                f"{self.intermediate_values_per_block}; got shape {tuple(input_shape)}."
            )

        blocks = to_pack.reshape(-1, self.intermediate_values_per_block)
        block_exp = blocks[:, :1].to(torch.int8).contiguous().view(torch.uint8)
        sub_block_bits = blocks[:, 1:2].to(torch.uint8)
        codes = blocks[:, 2:].to(torch.int32)
        self._check_code_range(codes)

        packed_codes = self._pack_codes(codes)
        packed = torch.cat([block_exp, sub_block_bits, packed_codes], dim=-1)

        input_shape[-1] = input_shape[-1] // self.intermediate_values_per_block * self.packed_bytes_per_block
        return packed.reshape(input_shape).contiguous()

    def unpack(
        self, to_unpack: torch.Tensor, reorder: bool, origin_packed_axis_size: int | None = None
    ) -> torch.Tensor:
        input_shape = list(to_unpack.shape)
        if input_shape[-1] % self.packed_bytes_per_block != 0:
            raise ValueError(
                f"{self.dtype} unpacking expects the last dimension to be a multiple of "
                f"{self.packed_bytes_per_block}; got shape {tuple(input_shape)}."
            )

        blocks = to_unpack.reshape(-1, self.packed_bytes_per_block)
        block_exp = blocks[:, :1].contiguous().view(torch.int8).to(torch.float32)
        sub_block_bits = blocks[:, 1:2].to(torch.float32)
        codes = self._unpack_codes(blocks[:, 2:]).to(torch.float32)

        unpacked = torch.cat([block_exp, sub_block_bits, codes], dim=-1)
        input_shape[-1] = input_shape[-1] // self.packed_bytes_per_block * self.intermediate_values_per_block
        return unpacked.reshape(input_shape).contiguous()

    def infer_packed_shape(
        self,
        unpacked_shape: tuple[int, ...],
        quantization_spec: "QTensorConfig",
        legacy: bool = False,
        custom_mode: str = "quark",
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return self._infer_tensor_shape(unpacked_shape), (), ()

    def _infer_tensor_shape(self, unpacked_shape: tuple[int, ...]) -> tuple[int, ...]:
        shape_list = list(unpacked_shape)
        if shape_list[-1] % self.block_size != 0:
            raise ValueError(
                f"{self.dtype} packing expects the last dimension to be divisible by "
                f"{self.block_size}; got shape {unpacked_shape}."
            )
        shape_list[-1] = shape_list[-1] // self.block_size * self.packed_bytes_per_block
        return tuple(shape_list)

    def _check_code_range(self, codes: torch.Tensor) -> None:
        if codes.numel() == 0:
            return
        code_max = (1 << (self.element_bits - 1)) - 1
        code_min = -code_max
        if int(codes.min()) < code_min or int(codes.max()) > code_max:
            raise ValueError(
                f"{self.dtype} packing expects codes in [{code_min}, {code_max}]; got range "
                f"[{int(codes.min())}, {int(codes.max())}]."
            )

    def _pack_codes(self, codes: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _unpack_codes(self, code_bytes: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class Pack_mx6(Pack_mx6_mx9):
    """Pack 16 signed 5-bit MX6 codes into a 10-byte little-endian bitstream."""

    code_bytes_per_block = 10

    def __init__(self, qscheme: str | None, dtype: str) -> None:
        super().__init__(
            qscheme=qscheme,
            dtype=dtype,
            block_size=MX6.k1,
            element_bits=MX6.element_bits,
            packed_bytes_per_block=2 + self.code_bytes_per_block,
        )

    def _pack_codes(self, codes: torch.Tensor) -> torch.Tensor:
        encoded = (codes & ((1 << self.element_bits) - 1)).to(torch.int64)
        packed = torch.zeros(encoded.shape[0], self.code_bytes_per_block, dtype=torch.int64, device=codes.device)

        for code_index in range(self.block_size):
            bit_offset = code_index * self.element_bits
            byte_index = bit_offset // 8
            bit_index = bit_offset % 8
            value = encoded[:, code_index]
            packed[:, byte_index] |= (value << bit_index) & 0xFF
            if bit_index + self.element_bits > 8:
                packed[:, byte_index + 1] |= (value >> (8 - bit_index)) & 0xFF

        return packed.to(torch.uint8)

    def _unpack_codes(self, code_bytes: torch.Tensor) -> torch.Tensor:
        code_bytes_i64 = code_bytes.to(torch.int64)
        codes = []

        for code_index in range(self.block_size):
            bit_offset = code_index * self.element_bits
            byte_index = bit_offset // 8
            bit_index = bit_offset % 8
            raw = (code_bytes_i64[:, byte_index] >> bit_index) & 0x1F
            if bit_index + self.element_bits > 8:
                raw |= (code_bytes_i64[:, byte_index + 1] << (8 - bit_index)) & 0x1F
            sign_bit = 1 << (self.element_bits - 1)
            codes.append(torch.where((raw & sign_bit) != 0, raw - (1 << self.element_bits), raw))

        return torch.stack(codes, dim=-1).to(torch.int32)


class Pack_mx9(Pack_mx6_mx9):
    """Pack 16 signed 8-bit MX9 codes into 16 bytes in element order."""

    def __init__(self, qscheme: str | None, dtype: str) -> None:
        super().__init__(
            qscheme=qscheme,
            dtype=dtype,
            block_size=MX9.k1,
            element_bits=MX9.element_bits,
            packed_bytes_per_block=2 + MX9.k1,
        )

    def _pack_codes(self, codes: torch.Tensor) -> torch.Tensor:
        return codes.to(torch.int8).contiguous().view(torch.uint8)

    def _unpack_codes(self, code_bytes: torch.Tensor) -> torch.Tensor:
        return code_bytes.contiguous().view(torch.int8).to(torch.int32)


def create_pack_method(qscheme: str | None, dtype: str, mx_element_dtype: str | None = None) -> PackMethod:
    if dtype == "mx":
        if mx_element_dtype == "fp4":
            return Pack_mxfp4(qscheme, dtype)
        elif mx_element_dtype in ["fp6_e2m3", "fp6_e3m2"]:
            element_dtype = Dtype.from_str(mx_element_dtype)
            e_bits, m_bits, _ = get_dtype_params(element_dtype)
            return Pack_mxfp6(qscheme, dtype, e_bits, m_bits)
        else:
            raise ValueError(f"Unsupported MX element dtype: {mx_element_dtype}")

    if dtype == "mx6":
        return Pack_mx6(qscheme, dtype)
    if dtype == "mx9":
        return Pack_mx9(qscheme, dtype)

    if dtype in ["fp6_e2m3", "fp6_e3m2"]:
        e_bits, m_bits, _ = get_dtype_params(dtype)
        return Pack_fp6(qscheme, dtype, e_bits, m_bits)

    pack_methods = {
        "int2": Pack_2_bits,
        "uint2": Pack_uint2,
        "int3": Pack_3_bits,
        "int4": Pack_4_bits,
        "uint4": Pack_4_bits,
        "int8": Pack_8_bits,
        "uint8": Pack_8_bits,
        "fp4": Pack_fp4,
    }

    pack_class = pack_methods.get(dtype, PackMethod)
    return pack_class(qscheme, dtype)
