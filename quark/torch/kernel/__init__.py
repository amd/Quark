#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from typing import Any

import torch
import torch._C._onnx as _C_onnx
from packaging import version
from torch import ops  # type: ignore[attr-defined]
from torch._inductor import config as inductor_config
from torch._inductor import list_mode_options
from torch.autograd import Function
from torch.onnx import errors, symbolic_helper

from quark.common.utils.log import ScreenLogger
from quark.torch.kernel import mx
from quark.torch.kernel.hw_emulation import hw_emulation_interface  # registers torch.ops.quark ops
from quark.torch.kernel.hw_emulation.extensions import kernel_ext
from quark.torch.quantization.config.type import QSchemeType
from quark.torch.utils import QUARK_TORCH_COMPILE_MODE

logger = ScreenLogger(__name__)

try:
    from torch.distributed._tensor import Replicate, Shard
    from torch.distributed._tensor.experimental import register_sharding
    from torch.distributed._tensor.placement_types import DTensorSpec

    register_sharding_exist = True
except ImportError:
    register_sharding_exist = False
    logger.warning(
        "Quark tensor parallelism is unavailable because the required PyTorch DTensor APIs could not be "
        "imported. Tensor parallelism requires PyTorch >= 2.5 (which introduced `register_sharding`) built "
        "with distributed support. Please upgrade PyTorch or install a build with distributed support to "
        "enable tensor parallelism."
    )


# PyTorch 2.9 made some TorchScript APIs private
if version.parse(torch.__version__) >= version.parse("2.9"):
    from torch.onnx._internal.torchscript_exporter import jit_utils
else:
    from torch.onnx._internal import jit_utils


class QuantE4M3Function(Function):
    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, scale: float | None = None) -> Any:  # type: ignore
        if scale is None:
            return ops.quark.quant_fp8_e4m3(inputs)
        else:
            return ops.quark.quant_fp8_e4m3_with_scale(inputs, scale)

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:  # type: ignore # pragma: no cover
        return grad_outputs, None


class DequantE4M3Function(Function):
    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, scale: float | None = None) -> Any:  # type: ignore
        if scale is None:
            return ops.quark.dequant_fp8_e4m3(inputs)
        else:
            return ops.quark.dequant_fp8_e4m3_with_scale(inputs, scale)

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:  # type: ignore # pragma: no cover
        return grad_outputs, None


quant_fp8_e4m3 = QuantE4M3Function.apply
dequant_fp8_e4m3 = DequantE4M3Function.apply


class QuantE5M2Function(Function):
    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, scale: float | None = None) -> Any:  # type: ignore
        if scale is None:
            return ops.quark.quant_fp8_e5m2(inputs)
        else:
            return ops.quark.quant_fp8_e5m2_with_scale(inputs, scale)

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:  # type: ignore # pragma: no cover
        return grad_outputs, None


class DequantE5M2Function(Function):
    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, scale: float | None = None) -> Any:  # type: ignore
        if scale is None:
            return ops.quark.dequant_fp8_e5m2(inputs)
        else:
            return ops.quark.dequant_fp8_e5m2_with_scale(inputs, scale)

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:  # type: ignore # pragma: no cover
        return grad_outputs, None


quant_fp8_e5m2 = QuantE5M2Function.apply
dequant_fp8_e5m2 = DequantE5M2Function.apply


class MXFP4DynamicFakeQuantizeFunction(Function):
    def forward(ctx: Any, x: torch.Tensor, fake_quantizer: Any, scale_calculation_mode: str) -> torch.Tensor:
        if x.dtype == torch.float16 or x.dtype == torch.bfloat16:
            return mx.qdq_mxfp4(x, scale_calculation_mode=scale_calculation_mode)
        else:
            return fake_quantizer.fake_quantize(x)  # type: ignore

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:
        return grad_outputs, None, None


def mxfp4_dynamic_fake_quantize(x: torch.Tensor, fake_quantizer: Any, scale_calculation_mode: str) -> torch.Tensor:
    return MXFP4DynamicFakeQuantizeFunction.apply(x, fake_quantizer, scale_calculation_mode)


class ScaledFakeQuantizeFunction(Function):
    if register_sharding_exist:

        @register_sharding(ops.quark.scaled_fake_quantize.default)
        def custom_scale_fake_quantize_sharding(
            ctx: Any,
            quant_dtype: str,
            inputs: torch.Tensor,
            scale: torch.Tensor,
            zero_point: torch.Tensor | None,
            axis: int | None,
            group_size: int | None,
            quant_min: int | float,
            quant_max: int | float,
            round_mode: int | None,
            qscheme: str | None,
        ) -> list[Any]:
            dim = 1

            acceptable_shardings = []

            acceptable_shardings.append(
                (
                    [Shard(dim)],
                    [Shard(dim), Replicate(), Replicate()],
                )
            )

            for sharding_dim in range(inputs.ndim):
                if sharding_dim != dim:
                    all_sharded = (
                        [Shard(sharding_dim)],
                        [Shard(sharding_dim), Replicate(), Replicate()],
                    )
                    acceptable_shardings.append(all_sharded)

            return acceptable_shardings

    @staticmethod
    def forward(
        ctx: Any,
        quant_dtype: str,
        inputs: torch.Tensor,
        scale: torch.Tensor,
        zero_point: torch.Tensor | None,
        axis: int | None,
        group_size: int | None,
        quant_min: int | float,
        quant_max: int | float,
        round_mode: int | None,
        qscheme: str | None,
        mx_element_dtype: str | None,
        clipped_ste: bool = False,
    ) -> torch.Tensor:
        # Default value setting
        zero_point = zero_point if zero_point is not None else torch.Tensor([])  # Set illegal value for zero_point
        axis = axis if axis is not None else 1  # Set same default value as ONNX QuantLinear
        group_size = group_size if group_size is not None else 1  # Set same default value as ONNX QuantLinear
        round_mode = round_mode if round_mode is not None else -1  # Set illegal value for round_mode
        qscheme = qscheme if qscheme is not None else "None"
        mx_element_dtype = "None" if mx_element_dtype is None else mx_element_dtype

        # The clipping term of the straight-through estimator is only defined for the integer
        # schemes whose representable range is the plain `[quant_min, quant_max]` grid. Other
        # dtypes (MX, FP8) and the grouped scheme keep the pass-through gradient.
        ctx.clipped_ste = (
            clipped_ste
            and quant_dtype.startswith(("int", "uint"))
            and qscheme in ("per_tensor", "per_channel")
            and group_size <= 1
        )
        if ctx.clipped_ste:
            # Only references are stored here, the mask itself is built in the backward pass so
            # that no extra memory is held for tensors that never need a gradient.
            ctx.save_for_backward(inputs, scale, zero_point)
            ctx.quant_min = quant_min
            ctx.quant_max = quant_max
            ctx.axis = axis
            ctx.per_channel = qscheme == "per_channel"

        return ops.quark.scaled_fake_quantize(
            quant_dtype,
            inputs,
            scale,
            zero_point,
            axis,
            group_size,
            quant_min,
            quant_max,
            round_mode,
            qscheme,
            mx_element_dtype,
        )

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:  # pragma: no cover
        if not ctx.clipped_ste:
            return None, grad_outputs, None, None, None, None, None, None, None, None, None, None

        inputs, scale, zero_point = ctx.saved_tensors

        # The forward pass computes the quantized value in float32 (see
        # `fake_quantize_int_per_channel_affine`), so the mask has to be built in float32 as well
        # to agree with it on values sitting right at the boundary.
        inputs = inputs.to(torch.float32)
        scale = scale.to(torch.float32)
        if ctx.per_channel:
            unsqueeze_slice = (None,) * ctx.axis + (...,) + (None,) * (inputs.ndim - ctx.axis - 1)
            scale = scale[unsqueeze_slice]
            if zero_point.numel() > 0:
                zero_point = zero_point[unsqueeze_slice]

        # Mirror the forward pass exactly: guard `scale` against denormals, divide through the
        # reciprocal, and add `zero_point` after rounding. The per-channel forward adds a floating
        # `zero_point` before rounding instead (see `fake_quantize_per_channel_affine`); the per-tensor
        # forward is `torch.fake_quantize_per_tensor_affine` or the compiled kernel, which keep rounding first.
        # Reference: `_fake_quant_per_channel_cachemask_cpu_helper` in https://github.com/pytorch/pytorch/blob/v2.5.1/aten/src/ATen/native/quantized/cpu/kernels/QuantizedOpKernels.cpp.
        #
        # `torch.round` is ties-to-even, matching `RoundType.half_even` which every built-in
        # config uses. Under `RoundType.round` or `floor` an element whose scaled value lands
        # exactly on a tie *and* exactly on the grid boundary may be masked differently than the
        # forward pass rounded it. Getting this exact would require the mask to come out of the
        # forward kernel itself, which is tracked as a follow-up.
        inv_scale = 1.0 / torch.clamp(scale, min=torch.finfo(torch.float32).tiny)
        if ctx.per_channel and zero_point.numel() > 0 and zero_point.dtype.is_floating_point:
            quantized = torch.round(inputs * inv_scale + zero_point.to(torch.float32))
        else:
            quantized = torch.round(inputs * inv_scale)
            if zero_point.numel() > 0:
                quantized = quantized + zero_point.to(torch.float32)

        # `quantized` is deliberately not clamped: an element is outside the grid precisely when
        # the value the forward pass would have clamped falls beyond `[quant_min, quant_max]`.
        # There the forward output is constant, so the true gradient is zero and passing it
        # through would let the element drift further with no restoring signal. This matches
        # `TQTQuantize`, `torch.fake_quantize_*` and NVIDIA ModelOpt.
        mask = (quantized >= ctx.quant_min) & (quantized <= ctx.quant_max)

        return None, grad_outputs * mask, None, None, None, None, None, None, None, None, None, None

    @staticmethod
    @symbolic_helper.parse_args("s", "v", "v", "v", "i", "i", "i", "i", "i", "s", "s", "b")
    def symbolic(
        g: jit_utils.GraphContext,
        quant_dtype: str,
        inputs: torch.Tensor,
        scale: torch.Tensor,
        zero_point: torch.Tensor,
        axis: int,
        group_size: int,
        quant_min: int,
        quant_max: int,
        round_mode: int | None = None,
        qscheme: str | None = None,
        mx_element_dtype: str | None = None,
        # Training-only, has no bearing on the exported graph.
        clipped_ste: bool = False,
    ) -> torch.Value:
        if quant_dtype == "mx":
            raise NotImplementedError("Exporting MX datatypes to ONNX is not supported yet.")  # pragma: no cover
        if quant_dtype in ["mx6", "mx9"]:
            raise NotImplementedError(
                "Exporting MX6 or MX9 datatypes to ONNX is not supported yet."
            )  # pragma: no cover

        if quant_dtype == "fp8_e4m3":
            zero_point = torch.tensor(0, dtype=torch.float8_e4m3fn)
            quantized = g.op("QuantizeLinear", inputs, scale, zero_point, axis_i=axis)
            return g.op("DequantizeLinear", quantized, scale, zero_point, axis_i=axis)
        elif quant_dtype == "fp8_e5m2":
            zero_point = torch.tensor(0, dtype=torch.float8_e5m2)
            quantized = g.op("QuantizeLinear", inputs, scale, zero_point, axis_i=axis)
            return g.op("DequantizeLinear", quantized, scale, zero_point, axis_i=axis)
        elif quant_dtype in ["int4", "uint4", "int8", "uint8", "int16", "uint16", "int32"]:
            if (quant_min, quant_max) not in [
                (0, 255),
                (-128, 127),
                (-8, 7),
                (0, 15),
                (-32768, 32767),
                (-2147483648, 2147483647),
                (0, 65535),
            ]:
                raise errors.SymbolicValueError(
                    "For (quant_min, quant_max), ONNX allows only (0, 255), (-128, 127), (-8, 7) and (0, 15). "
                    f"Got ({quant_min}, {quant_max})",
                )
            """
            As quark torch export to: QuantizeLinear -> DequantizeLinear  format
                QuantizeLinear has less range quant range compare with DequantizeLinear
                    op_set 19: only support: int8, uint8, float8e5m2 etc.
                    op_set 21: support: int16, uint16 int8, uint8, float8e5m2 etc.

            NOTE: quark/torch/quantization/utils.py calculate_qmin_qmax()
            NOTE: QuantizeLinear's y_zero_point determines the quantization type.
                int8: -128, 127
                uint8: 0, 255
                int4: -8, 7
                uint4: 0, 15
                int16: -32768, 32767    (-2**15, 2**15 - 1)
                uint16: 0, 65535    (0, 2**16 - 1) TODO
                int32: -2**31, 2**31 - 1
            As a result:
                quant_min == 0

            """
            # NOTE torch export default op_set 19, need further change to 21>= so that can onnxruntime if int16/uint16
            if quant_min == -32768 and quant_max == 32767:  # int16
                zero_point = g.op("Cast", zero_point, to_i=_C_onnx.TensorProtoDataType.INT16)
            # TODO further support uint16
            # elif quant_min == 0 and quant_max == 65535:  # uint16
            #     zero_point = g.op("Cast", zero_point, to_i=_C_onnx.TensorProtoDataType.UINT16)
            elif quant_min == -2147483648 and quant_max == 2147483647:  # int32
                zero_point = g.op("Cast", zero_point, to_i=_C_onnx.TensorProtoDataType.INT32)
            elif quant_min == 0:  #  uint4, uint8
                zero_point = g.op("Cast", zero_point, to_i=_C_onnx.TensorProtoDataType.UINT8)
            else:  # int8, int4
                zero_point = g.op("Cast", zero_point, to_i=_C_onnx.TensorProtoDataType.INT8)
            quantized = g.op("QuantizeLinear", inputs, scale, zero_point, axis_i=axis)
            return g.op("DequantizeLinear", quantized, scale, zero_point, axis_i=axis)
        elif quant_dtype in ["bfloat16", "float16"]:
            dequant_torch_dtype = {
                torch.float32: _C_onnx.TensorProtoDataType.FLOAT,
                torch.float16: _C_onnx.TensorProtoDataType.FLOAT16,
                torch.bfloat16: _C_onnx.TensorProtoDataType.BFLOAT16,
            }.get(inputs.type().dtype())
            quant_torch_dtype = {
                "bfloat16": _C_onnx.TensorProtoDataType.BFLOAT16,
                "float16": _C_onnx.TensorProtoDataType.FLOAT16,
                "float32": _C_onnx.TensorProtoDataType.FLOAT,
            }.get(quant_dtype)
            quantized = g.op("Cast", inputs, to_i=quant_torch_dtype)
            return g.op("Cast", quantized, to_i=dequant_torch_dtype)
        else:
            raise ValueError(f"Unsupported mode: {quant_dtype}")


scaled_fake_quantize = ScaledFakeQuantizeFunction.apply

# The AOTAutograd cache keys a graph on its Dynamo graph, where `quark::scaled_fake_quantize` is opaque: its
# decomposition is not part of the key. Its version is therefore added to the Inductor config of this compile, which
# both caches hash, as an `unsafe_marked_cacheable_functions` entry (PyTorch >= 2.8; custom ops are cacheable already,
# only the value matters), so that the graphs cached by an older Quark are not served after the results change.
_compile_options = list_mode_options(QUARK_TORCH_COMPILE_MODE or "default")
if hasattr(inductor_config, "unsafe_marked_cacheable_functions"):
    _compile_options = {
        **_compile_options,
        "unsafe_marked_cacheable_functions": {
            "quark::scaled_fake_quantize": hw_emulation_interface.SCALED_FAKE_QUANTIZE_VERSION
        },
    }
scaled_fake_quantize_compiled = torch.compile(scaled_fake_quantize, fullgraph=True, options=_compile_options)


class NonScaledFakeQuantizeFunction(Function):
    @staticmethod
    def forward(
        ctx: Any,
        input_tensor: torch.Tensor,
        quant_dtype: str,
        mx_element_dtype: str,
        axis: int,
        block_size: int,
        scale_calculation_mode: str = "even",
        importance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return ops.quark.non_scaled_fake_quantize(
            input_tensor=input_tensor,
            quant_dtype=quant_dtype,
            mx_element_dtype=mx_element_dtype,
            axis=axis,
            block_size=block_size,
            scale_calculation_mode=scale_calculation_mode,
            importance=importance,
        )

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:
        return grad_outputs, None, None, None, None, None, None

    @staticmethod
    @symbolic_helper.parse_args("s", "v")
    def symbolic(g: jit_utils.GraphContext, quant_dtype: str, inputs: torch.Tensor) -> torch.Value:
        return None


non_scaled_fake_quantize = NonScaledFakeQuantizeFunction.apply


class ScaledRealQuantizeFunction(Function):
    if register_sharding_exist:

        @register_sharding(ops.quark.scaled_real_quantize.default)
        def custom_scale_real_quantize_sharding(
            ctx: Any,
            quant_dtype: str,
            inputs: torch.Tensor,
            scale: torch.Tensor,
            zero_point: torch.Tensor | None,
            axis: int | None,
            group_size: int | None,
            quant_min: int | float,
            quant_max: int | float,
            round_mode: int | None,
            qscheme: str | None,
        ) -> list[Any]:
            dim = 1

            acceptable_shardings = []

            acceptable_shardings.append(
                (
                    [Shard(dim)],
                    [Shard(dim), Replicate(), Replicate()],
                )
            )

            for sharding_dim in range(inputs.ndim):
                if sharding_dim != dim:
                    all_sharded = (
                        [Shard(sharding_dim)],
                        [Shard(sharding_dim), Replicate(), Replicate()],
                    )
                    acceptable_shardings.append(all_sharded)

            return acceptable_shardings

    @staticmethod
    def forward(
        ctx: Any,
        quant_dtype: str,
        inputs: torch.Tensor,
        scale: torch.Tensor,
        zero_point: torch.Tensor | None,
        axis: int | None,
        group_size: int | None,
        quant_min: int | float,
        quant_max: int | float,
        round_mode: int | None,
        qscheme: str | None,
    ) -> torch.Tensor:
        # Default value setting
        zero_point = zero_point if zero_point is not None else torch.Tensor([])  # Set illegal value for zero_point
        axis = axis if axis is not None else 1  # Set same default value as ONNX QuantLinear
        group_size = group_size if group_size is not None else 1  # Set same default value as ONNX QuantLinear
        round_mode = round_mode if round_mode is not None else -1  # Set illegal value for round_mode
        qscheme = qscheme if qscheme is not None else "None"

        return ops.quark.scaled_real_quantize(
            quant_dtype, inputs, scale, zero_point, axis, group_size, quant_min, quant_max, round_mode, qscheme
        )

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:
        return None, grad_outputs, None, None, None, None, None, None, None, None


scaled_real_quantize = ScaledRealQuantizeFunction.apply


class NonScaledRealQuantizeFunction(Function):
    @staticmethod
    def forward(
        ctx: Any,
        input_tensor: torch.Tensor,
        quant_dtype: str,
        mx_element_dtype: str,
        axis: int,
        block_size: int,
        importance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return ops.quark.non_scaled_real_quantize(
            input_tensor, quant_dtype, mx_element_dtype, axis, block_size, importance
        )

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:
        return None, grad_outputs


non_scaled_real_quantize = NonScaledRealQuantizeFunction.apply


class DeQuantizeFunction(Function):
    if register_sharding_exist:

        @register_sharding(ops.quark.dequantize.default)
        def custom_dequantize_sharding(
            quant_dtype: str,
            inputs: DTensorSpec,
            scale: DTensorSpec,
            zero_point: DTensorSpec,
            axis: int,
            group_size: int,
            qscheme: str,
        ) -> list[Any]:
            dim = 0

            acceptable_shardings = []
            acceptable_shardings.append(
                (
                    [Shard(dim)],
                    [Shard(dim), Replicate(), Replicate()],
                )
            )

            for sharding_dim in range(inputs.ndim):
                if sharding_dim != dim:
                    all_sharded = (
                        [Shard(sharding_dim)],
                        [Shard(sharding_dim), Replicate(), Replicate()],
                    )
                    acceptable_shardings.append(all_sharded)

            return acceptable_shardings

    @staticmethod
    def forward(
        ctx: Any,
        quant_dtype: str,
        inputs: torch.Tensor,
        scale: torch.Tensor,
        zero_point: torch.Tensor | None,
        axis: int | None,
        group_size: int | None,
        qscheme: str | None,
        block_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        # Default value setting
        zero_point = zero_point if zero_point is not None else torch.Tensor([])  # Set illegal value for zero_point
        axis = axis if axis is not None else 1  # Set same default value as ONNX QuantLinear
        group_size = group_size if group_size is not None else 1  # Set same default value as ONNX QuantLinear
        qscheme = qscheme if qscheme is not None else "None"

        # For per_block quantization, use dedicated dequantize_fp8_per_block op
        if qscheme == "per_block" and quant_dtype == "fp8_e4m3" and block_size is not None:
            return ops.quark.dequantize_fp8_per_block(inputs, scale, block_size)

        return ops.quark.dequantize(quant_dtype, inputs, scale, zero_point, axis, group_size, qscheme)

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:
        return None, grad_outputs, None, None, None, None, None, None


dequantize = DeQuantizeFunction.apply


class TQTQuantize(Function):
    @staticmethod
    def forward(  # type: ignore
        ctx: Any,
        inputs: torch.Tensor,
        log_threshold: torch.Tensor,
        zero_point: torch.Tensor,
        domain: torch.Tensor,
        round_mode: int,
    ) -> Any:
        # The threshold and the domain may have been cast (e.g. `model.to(torch.bfloat16)`): the kernels read the scale
        # as float32 as well.
        ctx.log_threshold_dtype = log_threshold.dtype
        log_threshold = log_threshold.float()
        domain = domain.float()
        scale = 2 ** (torch.ceil(log_threshold)) / domain
        quant_max = domain - 1
        quant_min = -domain
        ctx.save_for_backward(inputs, scale, quant_max, quant_min, log_threshold)
        # The GPU kernels take float32 buffers only: they reject bfloat16 and misread float16.
        x = inputs.float()
        if kernel_ext is not None and inputs.device != torch.device("cpu"):
            outputs = kernel_ext.fake_quantize_per_tensor_affine(x, scale, zero_point, quant_min, quant_max, round_mode)
        else:
            outputs = torch.fake_quantize_per_tensor_affine(
                x, scale, zero_point, int(quant_min.item()), int(quant_max.item())
            )
        return outputs.to(inputs.dtype)

    @staticmethod
    def backward(ctx: Any, grad_outputs: torch.Tensor) -> Any:  # type: ignore # pragma: no cover
        inputs, scale, quant_max, quant_min, log_threshold = ctx.saved_tensors
        grad_inputs, grad_log_threshold = kernel_ext.tqt_backward(
            inputs.float(), scale, quant_max, quant_min, log_threshold, grad_outputs.float()
        )
        return grad_inputs.to(inputs.dtype), grad_log_threshold.to(ctx.log_threshold_dtype), None, None, None


tqt_quantize = TQTQuantize.apply


class LSQQuantize(Function):
    """Fake quantization with the LSQ gradients of the scale (https://arxiv.org/abs/1902.08153) and of the zero point.

    ``group_size`` selects per-group quantization along ``ch_axis``, in the layout of
    ``fake_quantize_int_per_group_affine`` (``scale`` / ``zero_point`` hold one value per group).
    ``integer_zero_point`` marks a floating ``zero_point`` that holds an integer (a learned one, STE-rounded), so it
    is rounded as an int32 zero point is; otherwise a floating zero point is added before rounding.
    """

    @staticmethod
    def forward(
        ctx: Any,  # type: ignore
        x: torch.tensor,
        scale: torch.tensor,
        zero_point: torch.tensor,
        grad_factor: float,
        quant_min: int,
        quant_max: int,
        quant_dtype: str,
        ch_axis: int | None = None,
        rounding_key: int | None = 8,
        group_size: int | None = None,
        integer_zero_point: bool = False,
    ) -> Any:
        ctx.others = quant_min, quant_max, ch_axis, grad_factor, group_size
        if group_size is not None:
            qscheme = QSchemeType.per_group
        elif ch_axis is not None:
            qscheme = QSchemeType.per_channel
        else:
            qscheme = QSchemeType.per_tensor
        # The kernels add a float zero point before rounding and an integer one after. A learned zero point is an
        # integer stored as float (rounded with a STE): `integer_zero_point` passes it as int32, as once frozen. The
        # per-tensor kernel truncates a float zero point.
        if zero_point.is_floating_point() and (integer_zero_point or qscheme == QSchemeType.per_tensor):
            zero_point = zero_point.round().to(torch.int32)
        # The backward uses the zero point of the forward kernel.
        ctx.save_for_backward(x, scale, zero_point)
        return ops.quark.scaled_fake_quantize(
            quant_dtype,
            x,
            scale,
            zero_point,
            ch_axis if ch_axis is not None else 1,
            group_size if group_size is not None else 1,
            quant_min,
            quant_max,
            rounding_key if rounding_key is not None else -1,
            qscheme.value,
            "None",
        )

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Any:  # type: ignore # pragma: no cover
        x, scale, zero_point = ctx.saved_tensors
        quant_min, quant_max, ch_axis, grad_factor, group_size = ctx.others

        if group_size is not None:
            # Per group: same `[n_groups, group_size]` layout as `fake_quantize_int_per_group_affine`.
            perm = list(range(x.dim()))
            perm[ch_axis], perm[-1] = perm[-1], perm[ch_axis]
            permuted_shape = x.permute(perm).shape
            x = x.permute(perm).reshape(-1, group_size)
            grad_output = grad_output.permute(perm).reshape(-1, group_size)
            s, zp = scale.reshape(-1, 1), zero_point.reshape(-1, 1)
            dims = [1]
        elif ch_axis is not None:
            dims = [i for i in range(x.dim()) if i != ch_axis]
            channel_shape = [-1 if i == ch_axis else 1 for i in range(x.dim())]
            s, zp = scale.reshape(channel_shape), zero_point.reshape(channel_shape)
        else:
            dims = list(range(x.dim()))
            s, zp = scale, zero_point

        # As the forward kernels, the code is `round(x / s + zp)` for a float zero point and `round(x / s) + zp` for an
        # integer one: they differ for a fractional zero point and at the half-even ties with an odd zero point.
        scaled_x = x / s
        if zp.is_floating_point():
            code = torch.round(scaled_x + zp)
            rounded_scaled_x = code - zp
        else:
            rounded_scaled_x = torch.round(scaled_x)
            code = rounded_scaled_x + zp
        is_lt_min = (code < quant_min).float()
        is_gt_max = (code > quant_max).float()
        is_ge_min_and_le_max = torch.ones(is_lt_min.shape, device=is_lt_min.device) - is_lt_min - is_gt_max

        grad_x = is_ge_min_and_le_max * grad_output
        grad_scale = (
            (
                is_lt_min * (quant_min - zp)
                + is_gt_max * (quant_max - zp)
                + is_ge_min_and_le_max * (rounded_scaled_x - scaled_x)
            )
            * grad_output
            * grad_factor
        )
        grad_zero_point = None
        if ctx.needs_input_grad[2]:
            grad_zero_point = -(is_lt_min + is_gt_max) * s * grad_output
        # For channel-only tensor like conv2d's bias we don't do sum computation.
        if dims:
            grad_scale = grad_scale.sum(dims)
            if grad_zero_point is not None:
                grad_zero_point = grad_zero_point.sum(dims)
        grad_scale = grad_scale.reshape(scale.shape)
        if grad_zero_point is not None:
            grad_zero_point = grad_zero_point.reshape(zero_point.shape)
        if group_size is not None:
            grad_x = grad_x.reshape(permuted_shape).permute(perm)
        return grad_x, grad_scale, grad_zero_point, None, None, None, None, None, None, None, None


lsq_quantize = LSQQuantize.apply
