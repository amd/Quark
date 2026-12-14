#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from quark.common.utils.import_utils import export_for_training, is_compressed_tensors_available
from quark.common.utils.testing_utils import torch_device
from quark.torch import ModelQuantizer
from quark.torch.quantization import AutoSmoothQuantConfig, Int8PerTensorSpec, QConfig, QLayerConfig
from quark.torch.quantization.config.config import QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, QuantizationMode, RoundType, ScaleType
from quark.torch.quantization.nn.modules.quantize_linear import QLoRaQuantLinear, QuantLinear
from quark.torch.quantization.observer.observer import PerTensorPowOf2MinMaxObserver
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase

if is_compressed_tensors_available():
    from compressed_tensors.offload import OffloadCache, offload_module

INT8_PER_TENSOR_SPEC = Int8PerTensorSpec(is_dynamic=False).to_quantization_spec()

DEFAULT_W_INT8_A_INT8_PER_TENSOR_CONFIG = QLayerConfig(
    input_tensors=INT8_PER_TENSOR_SPEC,
    weight=INT8_PER_TENSOR_SPEC,
    bias=INT8_PER_TENSOR_SPEC,
    output_tensors=INT8_PER_TENSOR_SPEC,
)


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=1, out_channels=2, kernel_size=3, stride=1, padding=1)
        self.fc = nn.Linear(in_features=64, out_features=num_classes)

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


input_tensor = torch.randn(1, 64, 64)


def test_net():
    class MyDataset(Dataset):
        def __init__(self):
            return

        def __len__(self):
            return 2

        def __getitem__(self, index):
            return input_tensor

    model = SimpleCNN(num_classes=10)
    dataset = MyDataset()
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    quant_config = QConfig(global_quant_config=DEFAULT_W_INT8_A_INT8_PER_TENSOR_CONFIG)
    quantizer = ModelQuantizer(quant_config)
    quant_model = quantizer.quantize_model(model, dataloader)

    assert (
        hasattr(quant_model.fc, "_input_quantizer")
        and hasattr(quant_model.fc, "_weight_quantizer")
        and hasattr(quant_model.fc, "_bias_quantizer")
        and hasattr(quant_model.fc, "_output_quantizer")
    )


def test_quantlinear_eq_qloraquantlinear():
    empty_quant_config = QLayerConfig()
    in_feature = 128
    out_feature = 256
    qlinear = (
        QuantLinear(
            in_feature,
            out_feature,
            device=torch_device,
            bias=True,
            quant_config=empty_quant_config,
        )
        .to(torch_device)
        .to(torch.bfloat16)
    )
    qlinear.weight.data = torch.ones_like(qlinear.weight.data)

    qloralinear = (
        QLoRaQuantLinear(
            in_feature,
            out_feature,
            device=torch_device,
            bias=True,
            quant_config=empty_quant_config,
        )
        .to(torch_device)
        .to(torch.bfloat16)
    )

    qloralinear.weight.data = qlinear.weight.data
    qloralinear.bias.data = qlinear.bias.data

    example_inputs = torch.ones(1, 128).to(torch_device).to(torch.bfloat16)

    qlinear(example_inputs)
    qloralinear(example_inputs)
    qloralinear.active_adapters = True
    qloralinear(example_inputs)


@pytest.mark.parametrize("algo", [pytest.param(val, id=f"algo:{val}") for val in ["autosmoothquant", None]])
def test_quantizer_enabled_disabled(monkeypatch, algo: None | str):
    config = AutoConfig.from_pretrained("trl-internal-testing/tiny-random-LlamaForCausalLM")
    model = AutoModelForCausalLM.from_config(config)

    int8_act_spec = Int8PerTensorSpec(is_dynamic=True).to_quantization_spec()
    int8_weight_spec = Int8PerTensorSpec(is_dynamic=False).to_quantization_spec()

    layer_config = QLayerConfig(
        input_tensors=int8_act_spec,
        weight=int8_weight_spec,
    )

    if algo == "autosmoothquant":
        algo_config = [AutoSmoothQuantConfig(model_decoder_layers="model.layers", scaling_layers=[])]
    else:
        algo_config = []

    text = "Hello, how are you?"
    tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-random-LlamaForCausalLM")
    tokenized_outputs = tokenizer(text, return_tensors="pt")
    calib_dataloader = DataLoader(tokenized_outputs["input_ids"])

    original_method = ModelQuantizer._do_calibration

    def patched_method(self, model, dataloader):
        model = original_method(self, model, dataloader)
        for name, module in model.named_modules():
            if isinstance(module, FakeQuantizeBase):
                assert module.is_fake_quant_enabled

                if "_weight_quantizer" not in name:
                    assert module.is_dynamic
                    assert module.observer_enabled

        return model

    monkeypatch.setattr(ModelQuantizer, "_do_calibration", patched_method)

    quant_config = QConfig(global_quant_config=layer_config, algo_config=algo_config)
    quantizer = ModelQuantizer(quant_config)
    _ = quantizer.quantize_model(model, calib_dataloader)


# =============================================================================
# Tests for QuantLinear pre-quantized model support
# =============================================================================


class _FakeQuantizationStatus:
    """Mimics compressed_tensors QuantizationStatus enum for testing."""

    value = "compressed"


class FakeCompressedLinear(nn.Linear):
    """Minimal fake compressed-tensors module for unit-testing QuantLinear.from_prequantized.

    Mimics the >=0.19 compressed-tensors API where compressed modules are plain
    ``nn.Linear`` with ``quantization_status == COMPRESSED``.
    """

    def __init__(self, in_features: int = 64, out_features: int = 32, bias: bool = False) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.weight = nn.Parameter(torch.randn(out_features, in_features).to(torch.float8_e4m3fn))
        self.weight_scale = torch.ones(out_features, 1)
        self.weight_zero_point = None
        self.weight_shape = None
        self.weight_g_idx = None
        self.quantization_status = _FakeQuantizationStatus()
        self.quantization_scheme = None


class TestQuantLinearPrequantized:
    """Tests for QuantLinear extensions supporting pre-quantized models."""

    def test_from_prequantized(self) -> None:
        """from_prequantized creates QuantLinear with correct attributes and bias handling."""
        from unittest.mock import patch

        from quark.torch.quantization.inverse_quantizer import CompressedLinearInverseQuantizer

        for has_bias in (False, True):
            fake = FakeCompressedLinear(64, 32, bias=has_bias)
            with patch(
                "quark.torch.quantization.inverse_quantizer.create_inverse_quantizer",
                return_value=CompressedLinearInverseQuantizer(fake),
            ):
                ql = QuantLinear.from_prequantized(fake, QLayerConfig())

            assert isinstance(ql, QuantLinear)
            assert ql.is_prequantized is True
            assert ql.in_features == 64 and ql.out_features == 32
            assert (ql.bias is not None) == has_bias

    @pytest.mark.skipif(not is_compressed_tensors_available(), reason="requires compressed-tensors")
    def test_from_prequantized_on_compressed_tensors_offloaded_module(self) -> None:
        """
        from_prequantized must clear the original tensors of a module already converted to
        compressed-tensors offloading, whose parameter cache rejects ``None`` assignments.
        """
        from unittest.mock import patch

        from quark.torch.quantization.inverse_quantizer import CompressedLinearInverseQuantizer

        fake = FakeCompressedLinear(64, 32)
        expected_weight = fake.weight.detach().clone()
        offload_module(fake, torch.device("cpu"), torch.device("cpu"))

        with patch(
            "quark.torch.quantization.inverse_quantizer.create_inverse_quantizer",
            return_value=CompressedLinearInverseQuantizer(fake),
        ):
            quant_linear = QuantLinear.from_prequantized(fake, QLayerConfig())

        assert torch.equal(quant_linear.weight.to(torch.float32), expected_weight.to(torch.float32))
        assert not hasattr(fake, "weight_scale")

    @pytest.mark.skipif(not is_compressed_tensors_available(), reason="requires compressed-tensors")
    def test_from_prequantized_preserves_compressed_tensors_offload(self) -> None:
        """
        from_prequantized must keep a compressed-tensors offloaded module offloaded: the new
        QuantLinear must still be wrapped in an OffloadCache on the same (onload, offload)
        devices, not have its weight permanently materialized on the onload (execution)
        device with offloading silently dropped.
        """
        from unittest.mock import patch

        from quark.torch.quantization.inverse_quantizer import CompressedLinearInverseQuantizer

        onload_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        offload_device = torch.device("cpu")

        fake = FakeCompressedLinear(64, 32)
        offload_module(fake, onload_device, offload_device)

        with patch(
            "quark.torch.quantization.inverse_quantizer.create_inverse_quantizer",
            return_value=CompressedLinearInverseQuantizer(fake),
        ):
            quant_linear = QuantLinear.from_prequantized(fake, QLayerConfig())

        assert isinstance(quant_linear._parameters, OffloadCache)
        assert isinstance(quant_linear._buffers, OffloadCache)
        assert quant_linear._parameters.onload_device == onload_device
        assert torch.device(quant_linear._parameters.offload_device) == offload_device
        assert quant_linear._parameters.offloaded_values["weight"].device == offload_device

    @pytest.mark.skipif(not is_compressed_tensors_available(), reason="requires compressed-tensors")
    def test_from_float_preserves_compressed_tensors_offload(self) -> None:
        """
        from_float must keep a compressed-tensors offloaded float module offloaded: an
        ignored/non-quantized Linear in a CT-offloaded model must not get pinned on the
        onload (execution) device just because QuantLinear.from_float only knew how to
        preserve accelerate hooks, not compressed-tensors offload caches.
        """
        onload_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        offload_device = torch.device("cpu")

        float_linear = nn.Linear(64, 32)
        offload_module(float_linear, onload_device, offload_device)

        quant_linear = QuantLinear.from_float(float_linear, QLayerConfig())

        assert isinstance(quant_linear._parameters, OffloadCache)
        assert quant_linear._parameters.onload_device == onload_device
        assert torch.device(quant_linear._parameters.offload_device) == offload_device
        assert quant_linear._parameters.offloaded_values["weight"].device == offload_device

    @pytest.mark.skipif(not is_compressed_tensors_available(), reason="requires compressed-tensors")
    def test_from_prequantized_offloaded_module_forward(self) -> None:
        """
        A QuantLinear built from a CPU-offloaded compressed-tensors module must run forward
        without a device mismatch: the inverse quantizer's scale is a separate submodule and
        must be onloaded together with the weight, not left behind on the offload device.
        """
        from compressed_tensors.quantization import (
            QuantizationArgs,
            QuantizationScheme,
            QuantizationStrategy,
            QuantizationType,
        )

        onload_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        offload_device = torch.device("cpu")

        fake = FakeCompressedLinear(64, 32)
        fake.quantization_scheme = QuantizationScheme(
            targets=["Linear"],
            weights=QuantizationArgs(
                num_bits=8, type=QuantizationType.FLOAT, strategy=QuantizationStrategy.CHANNEL, symmetric=True
            ),
            format="float-quantized",
        )
        offload_module(fake, onload_device, offload_device)

        quant_linear = QuantLinear.from_prequantized(fake, QLayerConfig())

        assert isinstance(quant_linear._weight_quantizer_inv._buffers, OffloadCache)  # type: ignore[union-attr]
        assert (
            quant_linear._weight_quantizer_inv._buffers.offloaded_values["scale"].device  # type: ignore[union-attr]
            == offload_device
        )

        output = quant_linear(torch.randn(2, 64, device=onload_device))
        assert output.device.type == onload_device.type
        assert output.shape == (2, 32)

    def test_get_compressed_tensors_offload_cache_without_compressed_tensors(self, monkeypatch) -> None:
        """_get_compressed_tensors_offload_cache returns None when compressed-tensors offloading isn't available,
        even for a module whose _parameters would otherwise look like an offload cache."""
        monkeypatch.setattr(
            "quark.torch.quantization.nn.modules.quantize_linear._compressed_tensors_offload_available",
            False,
        )

        fake = FakeCompressedLinear(64, 32)
        assert QuantLinear._get_compressed_tensors_offload_cache(fake) is None

    def test_get_quant_weight_and_dequantized_weight(self) -> None:
        """get_quant_weight and get_dequantized_weight use inverse quantizer for pre-quantized;
        get_dequantized_weight returns self.weight for normal QuantLinear."""
        from unittest.mock import MagicMock, patch

        fake = FakeCompressedLinear(64, 32)
        mock_inv = MagicMock()
        mock_inv.dequantize.return_value = torch.randn(32, 64, dtype=torch.float32)

        with patch(
            "quark.torch.quantization.inverse_quantizer.create_inverse_quantizer",
            return_value=mock_inv,
        ):
            ql = QuantLinear.from_prequantized(fake, QLayerConfig())

        # Pre-quantized path
        result = ql.get_quant_weight(ql.weight)
        assert result.dtype in (torch.float16, torch.bfloat16, torch.float32)
        dequant = ql.get_dequantized_weight()
        assert dequant.shape == (32, 64)
        assert mock_inv.dequantize.call_count == 2

        # Normal QuantLinear path: get_dequantized_weight returns self.weight directly
        normal = QuantLinear(64, 32, device=torch.device("cpu"), bias=True, quant_config=QLayerConfig())
        assert normal.is_prequantized is False
        assert normal.get_dequantized_weight().data_ptr() == normal.weight.data_ptr()

    @pytest.mark.parametrize("storage_dtype", [torch.int32, torch.int8, torch.bfloat16])
    def test_awq_dequantizes_prequantized_quantlinear_weight(self, storage_dtype: torch.dtype) -> None:
        """AWQ normalizes integer and floating pre-quantized weights before scale search."""
        from quark.torch.algorithm.awq.awq import AwqProcessor

        quant_linear = QuantLinear.__new__(QuantLinear)
        nn.Module.__init__(quant_linear)
        quant_linear.weight = nn.Parameter(torch.ones(2, 2, dtype=storage_dtype), requires_grad=False)
        original_weight = quant_linear.weight
        inverse_quantizer = Mock()
        inverse_quantizer.dequantize.return_value = torch.full((2, 2), 3.0, dtype=torch.float32)
        quant_linear._weight_quantizer_inv = inverse_quantizer

        module = nn.Module()
        module.quant_linear = quant_linear

        AwqProcessor._dequantize_prequantized_weights_for_awq(module)

        assert module.quant_linear.weight.dtype == torch.float32
        assert torch.equal(module.quant_linear.weight, torch.full((2, 2), 3.0))
        assert module.quant_linear._weight_quantizer_inv is None
        inverse_quantizer.dequantize.assert_called_once()
        assert inverse_quantizer.dequantize.call_args.args[0] is original_weight

        AwqProcessor._dequantize_prequantized_weights_for_awq(module)
        inverse_quantizer.dequantize.assert_called_once()
        assert module.quant_linear._awq_dequantized_from_prequantized is True

    @pytest.mark.parametrize("processor", ["awq", "gptq"])
    @pytest.mark.parametrize("prefix_depth", [0, 1, 2])
    @pytest.mark.parametrize("materialized", [False, True])
    def test_prequantized_quantlinear_rejects_disk_offload(
        self, tmp_path: Path, processor: str, prefix_depth: int, materialized: bool
    ) -> None:
        """Reject disk offload before changing weights or inverse quantization state."""
        pytest.importorskip("accelerate")
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module
        from accelerate.utils import OffloadedWeightsLoader, PrefixedDataset, offload_state_dict

        from quark.torch.algorithm.awq.awq import AwqProcessor
        from quark.torch.algorithm.gptq.gptq import GptqProcessor

        quant_linear = QuantLinear.__new__(QuantLinear)
        nn.Module.__init__(quant_linear)
        stored_weight = torch.ones(2, 2)
        quant_linear.weight = nn.Parameter(stored_weight.clone(), requires_grad=False)
        inverse_quantizer = Mock()
        inverse_quantizer.dequantize.return_value = torch.full((2, 2), 3.0)
        quant_linear._weight_quantizer_inv = inverse_quantizer

        key = "block." * prefix_depth + "weight"
        offload_state_dict(tmp_path, {key: stored_weight})
        weights_map = OffloadedWeightsLoader(save_folder=tmp_path)
        for _ in range(prefix_depth):
            weights_map = PrefixedDataset(weights_map, "block.")
        hook = AlignDevicesHook(execution_device="cpu", offload=True, weights_map=weights_map)
        add_hook_to_module(quant_linear, hook)
        if materialized:
            hook.pre_forward(quant_linear)
        original_weight = quant_linear.weight
        original_files = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

        with pytest.raises(NotImplementedError, match="AWQ/GPTQ.*disk offload"):
            if processor == "awq":
                AwqProcessor._dequantize_prequantized_weights_for_awq(quant_linear)
            else:
                GptqProcessor._dequantize_prequantized_weight_for_gptq(quant_linear)

        assert quant_linear.weight is original_weight
        assert quant_linear._weight_quantizer_inv is inverse_quantizer
        assert not hasattr(quant_linear, "_gptq_dequantized_from_prequantized")
        inverse_quantizer.dequantize.assert_not_called()
        assert torch.equal(weights_map["weight"], stored_weight)
        assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original_files
        # The hook can still load the original weight after the rejected operation.
        hook.pre_forward(quant_linear)
        assert torch.equal(quant_linear.weight, stored_weight)

    @pytest.mark.parametrize("processor", ["awq", "gptq"])
    @pytest.mark.parametrize("map_kind", ["dict", "cpu_loader", "prefixed"])
    @pytest.mark.parametrize("storage_dtype", [torch.int32, torch.int8, torch.float8_e4m3fn])
    @pytest.mark.parametrize("offload_buffers", [False, True])
    def test_prequantized_quantlinear_dequantizes_cpu_offload(
        self, processor: str, map_kind: str, storage_dtype: torch.dtype, offload_buffers: bool
    ) -> None:
        """Load real offloaded values and preserve dequantized weights across forwards."""
        pytest.importorskip("accelerate")
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module
        from accelerate.utils import OffloadedWeightsLoader, PrefixedDataset

        from quark.torch.algorithm.awq.awq import AwqProcessor
        from quark.torch.algorithm.gptq.gptq import GPTQ, GptqProcessor
        from quark.torch.quantization.inverse_quantizer import InverseWeightQuantizer

        class TestInverseQuantizer(InverseWeightQuantizer):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("scale", torch.tensor(0.25))

            def dequantize(self, quantized_weight: torch.Tensor) -> torch.Tensor:
                weight = quantized_weight.float()
                if quantized_weight.dtype == torch.int32:
                    # Simulate unpacking: the dequantized shape differs from storage.
                    weight = weight.repeat_interleave(2, dim=-1)
                return weight * self.scale

        quant_linear = QuantLinear(4, 2, device=torch.device("cpu"), bias=False, quant_config=QLayerConfig())
        stored_shape = (2, 2) if storage_dtype == torch.int32 else (2, 4)
        stored_weight = torch.arange(1, 1 + 2 * stored_shape[1]).reshape(stored_shape).to(storage_dtype)
        quant_linear.weight = nn.Parameter(stored_weight, requires_grad=False)
        quant_linear._weight_quantizer_inv = TestInverseQuantizer()
        expected_weight = quant_linear.get_dequantized_weight().clone()
        weights_map = {name: tensor.clone() for name, tensor in quant_linear.state_dict().items()}
        if map_kind == "cpu_loader":
            weights_map = OffloadedWeightsLoader(state_dict=weights_map)
        elif map_kind == "prefixed":
            weights_map = PrefixedDataset(
                OffloadedWeightsLoader(state_dict={"block." + name: tensor for name, tensor in weights_map.items()}),
                "block.",
            )
        hook = AlignDevicesHook(
            execution_device="cpu",
            offload=True,
            weights_map=weights_map,
            offload_buffers=offload_buffers,
            place_submodules=True,
        )
        add_hook_to_module(quant_linear, hook)
        assert quant_linear.weight.device.type == "meta"

        if processor == "awq":
            AwqProcessor._dequantize_prequantized_weights_for_awq(quant_linear)
        else:
            GptqProcessor._dequantize_prequantized_weight_for_gptq(quant_linear)
            assert quant_linear._gptq_dequantized_from_prequantized is True

        assert quant_linear._weight_quantizer_inv is None
        assert quant_linear.weight.device.type == "cpu"
        assert quant_linear.weight.dtype == torch.float32
        torch.testing.assert_close(quant_linear.weight, expected_weight)
        assert weights_map["weight"].dtype == torch.float32
        torch.testing.assert_close(weights_map["weight"], expected_weight)
        inputs = torch.tensor([[1.0, -1.0, 2.0, -2.0]])
        expected_output = torch.nn.functional.linear(inputs, expected_weight)
        for _ in range(2):
            torch.testing.assert_close(quant_linear(inputs), expected_output)
            assert quant_linear.weight.device.type == "meta"
            assert quant_linear.weight.dtype == torch.float32
            assert quant_linear.weight.shape == expected_weight.shape

        if processor == "awq":
            # AWQ also releases a weight that has returned to meta after a forward.
            AwqProcessor._release_dequantized_prequantized_weights_for_awq(
                quant_linear, {"": torch.float16}, torch.bfloat16
            )
            expected_released = expected_weight.to(torch.float16)
            assert quant_linear.weight.device.type == "meta"
            assert quant_linear.weight.dtype == torch.float16
            assert quant_linear._awq_dequantized_from_prequantized is False
            torch.testing.assert_close(weights_map["weight"], expected_released)
            for _ in range(2):
                torch.testing.assert_close(
                    quant_linear(inputs), torch.nn.functional.linear(inputs, expected_released.float())
                )
                assert quant_linear.weight.device.type == "meta"
                assert quant_linear.weight.dtype == torch.float16

        if processor == "gptq":
            # Exercise GPTQ's real writeback path with a result distinct from the input.
            algorithm = GPTQ.__new__(GPTQ)
            algorithm.layer = quant_linear
            quantized_weight = expected_weight + 10.123
            algorithm._set_weight(quantized_weight, torch.float32)
            torch.testing.assert_close(weights_map["weight"], quantized_weight)

            GptqProcessor._release_dequantized_prequantized_weight_for_gptq(quant_linear)

            expected_released = quantized_weight.to(torch.bfloat16)
            assert quant_linear.weight.device.type == "meta"
            assert quant_linear.weight.dtype == torch.bfloat16
            assert quant_linear.weight.shape == expected_released.shape
            assert weights_map["weight"].device.type == "cpu"
            torch.testing.assert_close(weights_map["weight"], expected_released)
            assert quant_linear._gptq_dequantized_from_prequantized is False
            for _ in range(2):
                torch.testing.assert_close(
                    quant_linear(inputs), torch.nn.functional.linear(inputs, expected_released.float())
                )
                assert quant_linear.weight.device.type == "meta"
                assert quant_linear.weight.dtype == torch.bfloat16
            # A repeated release must not touch the result or allocate a real parameter.
            released_placeholder = quant_linear.weight
            GptqProcessor._release_dequantized_prequantized_weight_for_gptq(quant_linear)
            assert quant_linear.weight is released_placeholder

    def test_gptq_release_rejects_prequantized_meta_without_offload_data(self) -> None:
        """Keep the release marker when a meta parameter has no backing weight data."""
        from quark.torch.algorithm.gptq.gptq import GptqProcessor

        quant_linear = QuantLinear.__new__(QuantLinear)
        nn.Module.__init__(quant_linear)
        quant_linear.weight = nn.Parameter(torch.empty(2, 2, device="meta"), requires_grad=False)
        quant_linear._gptq_dequantized_from_prequantized = True
        original_weight = quant_linear.weight

        with pytest.raises(ValueError, match="meta weight without an offload map"):
            GptqProcessor._release_dequantized_prequantized_weight_for_gptq(quant_linear)
        assert quant_linear.weight is original_weight
        assert quant_linear._gptq_dequantized_from_prequantized is True

    def test_prequantized_quantlinear_rejects_meta_without_offload_data(self) -> None:
        """Reject a data-less meta parameter without discarding inverse quantization state."""
        from quark.torch.algorithm.gptq.gptq import GptqProcessor

        quant_linear = QuantLinear.__new__(QuantLinear)
        nn.Module.__init__(quant_linear)
        quant_linear.weight = nn.Parameter(torch.empty(2, 2, device="meta"), requires_grad=False)
        original_weight = quant_linear.weight
        inverse_quantizer = Mock()
        quant_linear._weight_quantizer_inv = inverse_quantizer

        with pytest.raises(ValueError, match="meta weight without an offload hook"):
            GptqProcessor._dequantize_prequantized_weight_for_gptq(quant_linear)
        assert quant_linear.weight is original_weight
        assert quant_linear._weight_quantizer_inv is inverse_quantizer
        inverse_quantizer.dequantize.assert_not_called()

    @pytest.mark.parametrize("storage_dtype", [torch.int32, torch.int8, torch.bfloat16])
    def test_gptq_dequantizes_and_releases_prequantized_quantlinear_weight(self, storage_dtype: torch.dtype) -> None:
        """GPTQ temporarily dequantizes integer and floating weights before releasing fp32 storage."""
        from quark.torch.algorithm.gptq.gptq import GptqProcessor

        quant_linear = QuantLinear.__new__(QuantLinear)
        nn.Module.__init__(quant_linear)
        quant_linear.weight = nn.Parameter(torch.ones(2, 2, dtype=storage_dtype), requires_grad=False)
        original_weight = quant_linear.weight
        inverse_quantizer = Mock()
        inverse_quantizer.dequantize.return_value = torch.full((2, 2), 5.0, dtype=torch.float32)
        quant_linear._weight_quantizer_inv = inverse_quantizer

        GptqProcessor._dequantize_prequantized_weight_for_gptq(quant_linear)

        assert quant_linear.weight.dtype == torch.float32
        assert torch.equal(quant_linear.weight, torch.full((2, 2), 5.0))
        assert quant_linear._weight_quantizer_inv is None
        assert quant_linear._gptq_dequantized_from_prequantized is True
        inverse_quantizer.dequantize.assert_called_once()
        assert inverse_quantizer.dequantize.call_args.args[0] is original_weight

        GptqProcessor._release_dequantized_prequantized_weight_for_gptq(quant_linear)

        assert quant_linear.weight.dtype == torch.bfloat16
        assert torch.equal(quant_linear.weight, torch.full((2, 2), 5.0, dtype=torch.bfloat16))
        assert quant_linear._gptq_dequantized_from_prequantized is False

    def test_awq_skips_prequantized_quantlinear_without_weight(self) -> None:
        """AWQ leaves a pre-quantized layer unchanged when its weight is missing."""
        from quark.torch.algorithm.awq.awq import AwqProcessor

        quant_linear = QuantLinear.__new__(QuantLinear)
        nn.Module.__init__(quant_linear)
        quant_linear.weight = None
        inverse_quantizer = Mock()
        quant_linear._weight_quantizer_inv = inverse_quantizer

        module = nn.Module()
        module.quant_linear = quant_linear

        AwqProcessor._dequantize_prequantized_weights_for_awq(module)

        assert quant_linear.weight is None
        assert quant_linear._weight_quantizer_inv is inverse_quantizer
        inverse_quantizer.dequantize.assert_not_called()

    def test_gptq_release_clears_marker_for_non_fp32_prequantized_quantlinear_weight(self) -> None:
        """GPTQ clears the release marker without replacing a non-fp32 weight."""
        from quark.torch.algorithm.gptq.gptq import GptqProcessor

        quant_linear = QuantLinear.__new__(QuantLinear)
        nn.Module.__init__(quant_linear)
        quant_linear.weight = nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16), requires_grad=False)
        original_weight = quant_linear.weight
        quant_linear._gptq_dequantized_from_prequantized = True

        GptqProcessor._release_dequantized_prequantized_weight_for_gptq(quant_linear)

        assert quant_linear.weight is original_weight
        assert quant_linear._gptq_dequantized_from_prequantized is False


# =============================================================================
# Tests for QuantLinear gradient flow (PTQ then backward / optimizer step)
# =============================================================================
# Same quant spec as test_fx_quant_align_hw_pow_of_2.py L67-82, using distinct names to avoid conflict with INT8_PER_TENSOR_SPEC above.
INT8_PER_TENSOR_POW2_SPEC = QTensorConfig(
    dtype=Dtype.int8,
    qscheme=QSchemeType.per_tensor,
    observer_cls=PerTensorPowOf2MinMaxObserver,
    symmetric=True,
    scale_type=ScaleType.float,
    round_method=RoundType.half_even,
    is_dynamic=False,
)
_global_quant_config = QLayerConfig(
    input_tensors=INT8_PER_TENSOR_POW2_SPEC,
    output_tensors=INT8_PER_TENSOR_POW2_SPEC,
    weight=INT8_PER_TENSOR_POW2_SPEC,
    bias=INT8_PER_TENSOR_POW2_SPEC,
)
_fx_mode_quant_config = QConfig(
    global_quant_config=_global_quant_config,
    quant_mode=QuantizationMode.fx_graph_mode,
)
_eager_mode_quant_config = QConfig(
    global_quant_config=_global_quant_config,
    quant_mode=QuantizationMode.eager_mode,
)


class TinyLinearModel(nn.Module):
    """Single Linear layer for PTQ + gradient flow tests."""

    def __init__(self, in_features: int = 4, out_features: int = 8):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def _get_quant_linear_after_ptq_fx(device: torch.device, in_features: int = 4, out_features: int = 8):
    """Build tiny model -> export to FX GraphModule -> PTQ (fx_graph_mode) -> return (model, QuantLinear)."""
    float_model = TinyLinearModel(in_features=in_features, out_features=out_features).to(device).eval()
    example_inputs = (torch.randn(4, in_features, device=device),)
    graph_model = export_for_training(float_model, example_inputs).module()
    graph_model = torch.fx.GraphModule(graph_model, graph_model.graph)

    quantizer = ModelQuantizer(_fx_mode_quant_config)
    calib_data = [torch.randn(4, in_features, device=device) for _ in range(6)]
    quantized_model = quantizer.quantize_model(graph_model, calib_data)

    quant_linear = None
    for _, module in quantized_model.named_modules():
        if isinstance(module, QuantLinear):
            quant_linear = module
            break
    assert quant_linear is not None, "PTQ model (fx_graph_mode) should contain at least one QuantLinear"
    return quantized_model, quant_linear


def _get_quant_linear_after_ptq_eager(device: torch.device, in_features: int = 4, out_features: int = 8):
    """Build tiny model -> PTQ (eager_mode) -> return (model, QuantLinear)."""
    float_model = TinyLinearModel(in_features=in_features, out_features=out_features).to(device).eval()

    quantizer = ModelQuantizer(_eager_mode_quant_config)
    calib_data = [torch.randn(4, in_features, device=device) for _ in range(6)]
    quantized_model = quantizer.quantize_model(float_model, calib_data)

    quant_linear = None
    for _, module in quantized_model.named_modules():
        if isinstance(module, QuantLinear):
            quant_linear = module
            break
    assert quant_linear is not None, "PTQ model (eager_mode) should contain at least one QuantLinear"
    return quantized_model, quant_linear


def test_quant_linear_weight_receives_gradient_after_ptq_fx():
    """fx_graph_mode PTQ: QuantLinear with requires_grad=True must receive non-zero weight.grad."""
    device = torch_device
    quantized_model, quant_linear = _get_quant_linear_after_ptq_fx(device)
    in_features = 4

    quant_linear.weight.requires_grad = True
    if quant_linear.bias is not None:
        quant_linear.bias.requires_grad = True

    quantized_model.train()
    x = torch.randn(2, in_features, device=device)
    out = quantized_model(x)
    loss = out.sum()
    loss.backward()

    assert quant_linear.weight.grad is not None, (
        "QuantLinear.weight must receive gradient after backward (PTQ-calibrated model)"
    )
    assert quant_linear.weight.grad.abs().sum().item() > 0, (
        "QuantLinear.weight.grad must be non-zero (gradient flow was broken, e.g. by weight.data)"
    )
    if quant_linear.bias is not None:
        assert quant_linear.bias.grad is not None, "QuantLinear.bias must receive gradient after backward"
        assert quant_linear.bias.grad.abs().sum().item() > 0, "QuantLinear.bias.grad must be non-zero"


def test_quant_linear_weight_updates_with_optimizer_after_ptq_fx():
    """fx_graph_mode PTQ: optimizer.step() must update QuantLinear weight."""
    device = torch_device
    quantized_model, quant_linear = _get_quant_linear_after_ptq_fx(device)
    in_features = 4

    quant_linear.weight.requires_grad = True
    if quant_linear.bias is not None:
        quant_linear.bias.requires_grad = True

    optimizer = torch.optim.SGD(quant_linear.parameters(), lr=0.1)
    weight_before = quant_linear.weight.data.clone()

    quantized_model.train()
    x = torch.randn(2, in_features, device=device)
    out = quantized_model(x)
    loss = out.sum()
    loss.backward()
    optimizer.step()

    assert quant_linear.weight.grad is not None and quant_linear.weight.grad.abs().sum().item() > 0, (
        "Weight gradient must be non-zero for this test to be meaningful"
    )
    weight_after = quant_linear.weight.data
    assert not torch.equal(weight_before, weight_after), (
        "QuantLinear.weight must change after optimizer.step() (training is effective)"
    )


def test_quant_linear_weight_receives_gradient_after_ptq_eager():
    """Eager_mode PTQ: QuantLinear with requires_grad=True must receive non-zero weight.grad."""
    device = torch_device
    quantized_model, quant_linear = _get_quant_linear_after_ptq_eager(device)
    in_features = 4

    quant_linear.weight.requires_grad = True
    if quant_linear.bias is not None:
        quant_linear.bias.requires_grad = True

    quantized_model.train()
    x = torch.randn(2, in_features, device=device)
    out = quantized_model(x)
    loss = out.sum()
    loss.backward()

    assert quant_linear.weight.grad is not None, (
        "QuantLinear.weight must receive gradient after backward (eager_mode PTQ)"
    )
    assert quant_linear.weight.grad.abs().sum().item() > 0, "QuantLinear.weight.grad must be non-zero (eager_mode)"
    if quant_linear.bias is not None:
        assert quant_linear.bias.grad is not None, "QuantLinear.bias must receive gradient after backward"
        assert quant_linear.bias.grad.abs().sum().item() > 0, "QuantLinear.bias.grad must be non-zero"


def test_quant_linear_weight_updates_with_optimizer_after_ptq_eager():
    """Eager_mode PTQ: optimizer.step() must update QuantLinear weight."""
    device = torch_device
    quantized_model, quant_linear = _get_quant_linear_after_ptq_eager(device)
    in_features = 4

    quant_linear.weight.requires_grad = True
    if quant_linear.bias is not None:
        quant_linear.bias.requires_grad = True

    optimizer = torch.optim.SGD(quant_linear.parameters(), lr=0.1)
    weight_before = quant_linear.weight.data.clone()

    quantized_model.train()
    x = torch.randn(2, in_features, device=device)
    out = quantized_model(x)
    loss = out.sum()
    loss.backward()
    optimizer.step()

    assert quant_linear.weight.grad is not None and quant_linear.weight.grad.abs().sum().item() > 0, (
        "Weight gradient must be non-zero for this test to be meaningful (eager_mode)"
    )
    weight_after = quant_linear.weight.data
    assert not torch.equal(weight_before, weight_after), (
        "QuantLinear.weight must change after optimizer.step() (eager_mode)"
    )


_IMPORT_WITH_OLD_COMPRESSED_TENSORS = """
import importlib.metadata

_version = importlib.metadata.version
importlib.metadata.version = lambda name: "0.13.0" if name == "compressed_tensors" else _version(name)

from quark.torch.kernel import mx
from quark.torch.integrations.compressed_tensors import loading
from quark.torch.quantization.nn.modules import quantize_linear
from quark.torch.utils.llm import model_preparation

assert not quantize_linear._compressed_tensors_offload_available
assert not hasattr(quantize_linear, "_OffloadCache")
assert not hasattr(loading, "from_accelerate")
"""


@pytest.mark.skipif(not is_compressed_tensors_available(), reason="requires compressed-tensors")
def test_quark_imports_with_compressed_tensors_older_than_0_19() -> None:
    """vLLM images pin compressed-tensors < 0.19, which has no compressed_tensors.offload. vLLM imports
    `quark.torch.kernel.mx` for MXFP4 models, so that import must keep working with offloading disabled."""
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_WITH_OLD_COMPRESSED_TENSORS], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr[-3000:]
