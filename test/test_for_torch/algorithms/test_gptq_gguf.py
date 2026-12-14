#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""GPTQ on the GGUF block formats: one GGUF block of input channels at a time, the encoder weighted by diag(H)."""

from collections.abc import Iterator
from typing import Any

import pytest
import torch
import torch.nn as nn
from testing_algorithms_utils import LLAMA_LINEARS, tiny_llama
from transformers import MixtralConfig, MixtralForCausalLM

from quark.common.utils.testing_utils import skip_if_no_gpu, torch_device
from quark.torch import ModelQuantizer
from quark.torch.algorithm.blockwise_tuning.blockwise_utils import block_forward
from quark.torch.algorithm.gptq.gptq import GPTQ, GptqProcessor
from quark.torch.algorithm.utils.module import DEQUANTIZED_WEIGHT_RELEASE_DTYPE
from quark.torch.export.config.config import JsonExporterConfig
from quark.torch.export.json_export.builder.native_model_info_builder import NativeModelInfoBuilder
from quark.torch.kernel.hw_emulation.gguf_formats import get_gguf_format
from quark.torch.quantization import GgufSpec, QConfig, QLayerConfig
from quark.torch.quantization.config.config import GPTAQConfig, GPTQConfig, QronosConfig, Uint4PerGroupSpec
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.constants import MODEL_LEVEL_GGUF_DTYPES
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase, gguf_weight_quantizer
from quark.torch.utils.llm import preprocess_for_quantization

IN_FEATURES = 512
OUT_FEATURES = 32
# The formats whose weighted path uses statistics of the whole row: GPTQ encodes them unweighted by default.
ROW_STATISTICS = [
    d for d in MODEL_LEVEL_GGUF_DTYPES if get_gguf_format(d.value.removeprefix("gguf_")).importance_uses_row_statistics
]


@pytest.fixture(autouse=True)
def _restore_the_random_state() -> Iterator[None]:
    with torch.random.fork_rng():
        yield


def _gguf_linear(dtype: Dtype) -> nn.Linear:
    torch.manual_seed(0)
    layer = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False)
    layer._weight_quantizer = FakeQuantizeBase.get_fake_quantize(GgufSpec(dtype=dtype).to_quantization_spec())
    layer._weight_quantizer.disable_fake_quant()
    return layer.to(torch_device)


def _run_gptq(
    layer: nn.Linear, X: torch.Tensor, actorder: bool = False, importance_weighting: bool | None = None
) -> torch.Tensor:
    """GPTQ on one GGUF linear; returns its Hessian."""
    gptq = GPTQ(layer, "layer")
    gptq.add_batch_quantized(X, X, "layer")
    H = gptq.H.clone()
    gptq.quantize(
        blocksize=128,
        percdamp=0.01,
        group_size=layer._weight_quantizer.group_size,
        actorder=actorder,
        static_groups=False,
        use_cuda_graphs=False,
        graphs={},
        importance_weighting=importance_weighting,
    )
    return H


def _correlated_inputs(n: int = 2048) -> torch.Tensor:
    torch.manual_seed(1)
    X = torch.randn(n, IN_FEATURES) @ (torch.eye(IN_FEATURES) + 0.3 * torch.randn(IN_FEATURES, IN_FEATURES))
    return X.to(torch_device)


def _encoded_kept_weight(layer: nn.Linear) -> torch.Tensor:
    """The float weight GPTQ kept for the layer, encoded by its quantizer as at each use once GPTQ is done."""
    layer._weight_quantizer.enable_fake_quant()
    return layer._weight_quantizer(layer._gptq_gguf_weight.to(layer.weight.device))


@pytest.mark.parametrize(
    ("dtype", "importance_weighting"),
    [(d, None) for d in MODEL_LEVEL_GGUF_DTYPES if d != Dtype.gguf_q2_0_imatrix] + [(Dtype.gguf_iq2_s, False)],
    ids=lambda value: getattr(value, "value", str(value)),
)
def test_kept_float_weight_reencodes_to_the_gptq_blocks(dtype: Dtype, importance_weighting: bool | None) -> None:
    """GGUF encodings are not idempotent: the layer keeps the float weight that encodes, with the importance GPTQ set,
    into exactly the blocks GPTQ computed with. The formats with whole-row statistics, like `False`, are unweighted."""
    layer = _gguf_linear(dtype)
    _run_gptq(layer, _correlated_inputs(), importance_weighting=importance_weighting)
    decoded = layer.weight.data.clone()
    kept = layer._gptq_gguf_weight
    # Held on the CPU until the decoder layer is done, so that the layer's weights are not on the device twice.
    assert kept.device.type == "cpu" and kept.dtype == layer.weight.dtype
    assert not torch.equal(kept.to(decoded.device), decoded)
    unweighted = importance_weighting is False or dtype in ROW_STATISTICS
    assert (layer._weight_quantizer.observer.importance is None) == unweighted
    assert torch.equal(_encoded_kept_weight(layer), decoded)


def test_gptq_lowers_the_output_error_of_the_weighted_encode() -> None:
    """With correlated inputs, propagating each block's error lowers the layer-output error below encoding every block
    from the original weights with the same importance."""
    layer = _gguf_linear(Dtype.gguf_iq2_xxs)
    W = layer.weight.data.clone()
    X = _correlated_inputs()
    H = _run_gptq(layer, X)
    baseline = layer._weight_quantizer.fake_quantize(W, torch.diagonal(H).clone())
    gptq_error = (X @ (W - layer.weight.data).T).pow(2).mean()
    baseline_error = (X @ (W - baseline).T).pow(2).mean()
    assert gptq_error < 0.9 * baseline_error


def test_diagonal_hessian_gives_the_weighted_encode() -> None:
    """Without correlation between input channels there is nothing to propagate: GPTQ returns the encode of the weight
    weighted by diag(H), bit for bit."""
    layer = _gguf_linear(Dtype.gguf_iq2_xs)
    W = layer.weight.data.clone()
    X = torch.diag(torch.linspace(0.1, 3, IN_FEATURES)).repeat(4, 1).to(torch_device)  # X^T X is diagonal
    H = _run_gptq(layer, X)
    assert torch.count_nonzero(H - torch.diag(torch.diagonal(H))) == 0
    assert torch.equal(layer.weight.data, layer._weight_quantizer.fake_quantize(W, torch.diagonal(H).clone()))


def test_a_dead_input_channel_has_no_importance() -> None:
    """A channel that never sees an input gets importance 0, as in llama.cpp: GPTQ sets its Hessian diagonal to 1 to
    invert H, which must not reach the encoder's weights."""
    layer = _gguf_linear(Dtype.gguf_iq2_s)
    X = _correlated_inputs()
    X[:, :3] = 0
    _run_gptq(layer, X)
    importance = layer._weight_quantizer.observer.importance
    assert torch.equal(importance[:3], torch.zeros(3, device=importance.device))
    assert torch.count_nonzero(importance[3:]) == IN_FEATURES - 3


def test_activation_order_is_not_applied_to_the_gguf_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A GGUF block covers consecutive input channels, so the columns are taken in order whatever `desc_act` says."""
    monkeypatch.setattr(GPTQ, "_apply_activation_order", lambda *args: pytest.fail("activation order applied"))
    _run_gptq(_gguf_linear(Dtype.gguf_iq2_s), _correlated_inputs(), actorder=True)


def test_a_prequantized_source_is_kept_in_its_released_dtype() -> None:
    """A weight dequantized to fp32 from a pre-quantized source is released to a smaller dtype right after GPTQ, so it
    is kept, and encoded, in that dtype."""
    layer = _gguf_linear(Dtype.gguf_iq4_xs)
    layer._gptq_dequantized_from_prequantized = True
    _run_gptq(layer, _correlated_inputs())
    assert layer.weight.dtype == torch.float32 and layer._gptq_gguf_weight.dtype == DEQUANTIZED_WEIGHT_RELEASE_DTYPE
    assert torch.equal(_encoded_kept_weight(layer).float(), layer.weight.data)


def _calibration() -> list[torch.Tensor]:
    torch.manual_seed(2)
    return [torch.randint(0, 128, (2, 32)).to(torch_device) for _ in range(4)]


def _quantize(
    model: nn.Module,
    dtype: Dtype,
    multi_device: bool = False,
    exclude: tuple[str, ...] = ("lm_head",),
    layer_quant_config: dict[str, QLayerConfig] | None = None,
    **gptq_config: Any,
) -> nn.Module:
    gptq_config = {"inside_layer_modules": LLAMA_LINEARS, "model_decoder_layers": "model.layers"} | gptq_config
    config = QConfig(
        global_quant_config=QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec()),
        layer_quant_config=layer_quant_config or {},
        exclude=list(exclude),
        algo_config=[GPTQConfig(**gptq_config)],
    )
    return ModelQuantizer(config, multi_device=multi_device).quantize_model(model, _calibration())


def test_gptq_quantizes_a_model_to_iq2_xxs_without_an_imatrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """IQ2_XXS needs an importance matrix; GPTQ gives it diag(H). The next layer's inputs are computed with the blocks
    GPTQ computed with; then each linear gets back the float weight its quantizer encodes into those blocks, and only
    one decoder layer's kept weights are held at a time."""
    computed: dict[int, torch.Tensor] = {}
    held: list[int] = []
    original = GPTQ._quantize_gguf

    def record(self: GPTQ, *args: Any) -> None:
        held.append(sum(hasattr(m, "_gptq_gguf_weight") for m in model.modules()))
        original(self, *args)
        computed[id(self.layer)] = self.layer.weight.data.clone()

    def forward_with_the_decoded_blocks(layer: nn.Module, *args: Any, **kwargs: Any) -> Any:
        linears = [m for m in layer.modules() if id(m) in computed]
        assert len(linears) == len(LLAMA_LINEARS) and all(torch.equal(m.weight, computed[id(m)]) for m in linears)
        return block_forward(layer, *args, **kwargs)

    monkeypatch.setattr(GPTQ, "_quantize_gguf", record)
    monkeypatch.setattr("quark.torch.algorithm.common.block_forward", forward_with_the_decoded_blocks)
    model = tiny_llama()
    model = _quantize(model, Dtype.gguf_iq2_xxs)
    linears = [m for m in model.modules() if gguf_weight_quantizer(m) is not None]
    assert len(linears) == 2 * len(LLAMA_LINEARS) == len(computed)
    assert max(held) < len(LLAMA_LINEARS)
    for module in linears:
        assert not hasattr(module, "_gptq_gguf_weight")
        assert torch.equal(module._weight_quantizer(module.weight), computed[id(module)])


def test_dynamic_groups_turn_off_only_the_integer_quantizers() -> None:
    """`static_groups=False` turns the integer weight quantizers off after GPTQ; a GGUF layer holds the float weight its
    quantizer encodes, so that quantizer stays on."""
    uint4 = Uint4PerGroupSpec(symmetric=False, ch_axis=1, is_dynamic=False, group_size=128).to_quantization_spec()
    model = _quantize(
        tiny_llama(),
        Dtype.gguf_q4_k,
        layer_quant_config={"*down_proj": QLayerConfig(weight=uint4)},
        static_groups=False,
        desc_act=False,
    )
    quantizers = {n: getattr(m, "_weight_quantizer", None) for n, m in model.named_modules()}
    enabled = {n: q.is_fake_quant_enabled for n, q in quantizers.items() if q is not None}
    assert len(enabled) == 2 * len(LLAMA_LINEARS) and all(on != n.endswith("down_proj") for n, on in enabled.items())


@pytest.mark.parametrize(
    ("dtype", "intermediate_size", "kwargs", "message"),
    [
        (Dtype.gguf_iq2_xxs, 512, {"inside_layer_modules": LLAMA_LINEARS[:4]}, "'model.layers.0.mlp.gate_proj' uses"),
        (Dtype.gguf_iq2_xxs, 512, {"exclude": ()}, "'lm_head' uses gguf_iq2_xxs, which needs an importance matrix"),
        # 400 is not a multiple of 32, so no llama.cpp fallback format fits it either (384 would now fall back to Q5_0,
        # as llama-quantize does, instead of failing).
        (Dtype.gguf_q4_k, 400, {}, "not a multiple of the gguf_q4_k block size"),
        (Dtype.gguf_iq2_xxs, 512, {"importance_weighting": False}, "needs an importance matrix"),
        (Dtype.gguf_q4_0, 512, {"importance_weighting": True}, "whole row"),
    ],
    ids=["mlp-not-selected", "lm_head", "block-size", "unweighted-iq2_xxs", "weighted-q4_0"],
)
def test_unsupported_configurations_fail_before_the_calibration_inputs_are_cached(
    monkeypatch: pytest.MonkeyPatch, dtype: Dtype, intermediate_size: int, kwargs: dict[str, Any], message: str
) -> None:
    monkeypatch.setattr(
        "quark.torch.algorithm.common.init_blockwise_algo", lambda *args: pytest.fail("calibration inputs cached")
    )
    with pytest.raises(ValueError, match=message):
        _quantize(tiny_llama(intermediate_size), dtype, **kwargs)


@pytest.mark.parametrize("importance_weighting", [None, False, True])
def test_gptq_rejects_q2_0_imatrix_before_calibration_is_cached(
    monkeypatch: pytest.MonkeyPatch, importance_weighting: bool | None
) -> None:
    monkeypatch.setattr(
        "quark.torch.algorithm.common.init_blockwise_algo", lambda *args: pytest.fail("calibration inputs cached")
    )
    with pytest.raises(ValueError, match=r"GPTQ does not support gguf_q2_0_imatrix.*whole-row statistics"):
        _quantize(tiny_llama(), Dtype.gguf_q2_0_imatrix, importance_weighting=importance_weighting)


@pytest.mark.parametrize("algo_config", [GPTAQConfig, QronosConfig], ids=["gptaq", "qronos"])
def test_the_other_hessian_algorithms_reject_the_gguf_formats_early(
    monkeypatch: pytest.MonkeyPatch, algo_config: type[GPTAQConfig] | type[QronosConfig]
) -> None:
    """GPTAQ and Qronos share GPTQ's processor but not its GGUF encoding: a GGUF layer they select is rejected before
    the calibration inputs are cached, instead of failing in the observer of the first layer."""
    monkeypatch.setattr(
        "quark.torch.algorithm.common.init_blockwise_algo", lambda *args: pytest.fail("calibration inputs cached")
    )
    config = QConfig(
        global_quant_config=QLayerConfig(weight=GgufSpec(dtype=Dtype.gguf_q4_k).to_quantization_spec()),
        exclude=["lm_head"],
        algo_config=[algo_config(inside_layer_modules=LLAMA_LINEARS, model_decoder_layers="model.layers")],
    )
    with pytest.raises(ValueError, match="does not support the GGUF formats, but layer 'model.layers.0"):
        ModelQuantizer(config).quantize_model(tiny_llama(), _calibration())


def test_fused_moe_experts_are_rejected_before_the_calibration_inputs_are_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The experts of a MoE layer that the GPTQ family keeps packed hold one 3-D weight, which the GGUF formats do not
    encode: rejected before any algorithm runs."""
    monkeypatch.setattr(
        "quark.torch.algorithm.common.init_blockwise_algo", lambda *args: pytest.fail("calibration inputs cached")
    )
    torch.manual_seed(0)
    config = MixtralConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
    )
    model = MixtralForCausalLM(config).eval().to(torch_device)
    experts = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    gptq_config = GPTQConfig(inside_layer_modules=LLAMA_LINEARS[:4] + experts, model_decoder_layers="model.layers")
    preprocess_for_quantization(
        model, quant_config=QConfig(global_quant_config=QLayerConfig(), algo_config=[gptq_config])
    )
    with pytest.raises(ValueError, match="'model.layers.0.mlp.experts.gate_up_proj' holds MoE experts fused"):
        _quantize(model, Dtype.gguf_q4_k, inside_layer_modules=LLAMA_LINEARS[:4] + experts)


class _Doubled:
    """The inverse quantizer of a stand-in pre-quantized layer, whose float weight is twice the stored one."""

    def dequantize(self, quantized_weight: torch.Tensor) -> torch.Tensor:
        return quantized_weight * 2


@pytest.mark.parametrize("source", ["bf16", "prequantized"])
def test_the_exported_gguf_blocks_are_the_blocks_gptq_computed_with(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """The GGUF export, which encodes the weights of the same shape together, each with its own importance
    (`NativeModelInfoBuilder._encode_gguf_weights`), turns each restored float weight into exactly the blocks GPTQ
    calibrated the next layer with, for a bf16 model and for pre-quantized layers (dequantized to fp32 for GPTQ, then
    released to bf16). Compared in the dtype the layer keeps, bf16 in both cases, which is the precision GPTQ's decoded
    blocks have."""
    computed: dict[str, torch.Tensor] = {}
    quantize_gguf = GPTQ._quantize_gguf

    def record(self: GPTQ, *args: Any) -> None:
        quantize_gguf(self, *args)
        computed[self.layer_name] = self.layer.weight.data.clone()

    monkeypatch.setattr(GPTQ, "_quantize_gguf", record)
    model = tiny_llama()
    if source == "bf16":
        model = model.to(torch.bfloat16)
    else:
        quant_linear_init = QuantLinear.__init__

        def prequantized_init(self: QuantLinear, *args: Any, **kwargs: Any) -> None:
            quant_linear_init(self, *args, **kwargs)
            self._weight_quantizer_inv = _Doubled()

        monkeypatch.setattr(QuantLinear, "__init__", prequantized_init)
    model = _quantize(model, Dtype.gguf_iq4_xs)
    blocks = NativeModelInfoBuilder(model, JsonExporterConfig())._encode_gguf_weights()
    gguf_format = get_gguf_format("iq4_xs")
    assert len(computed) == 2 * len(LLAMA_LINEARS)
    for name, decoded in computed.items():
        module = model.get_submodule(name)
        exported = gguf_format.dequantize(blocks[module]).reshape(decoded.shape)
        assert module.weight.dtype == torch.bfloat16
        assert torch.equal(exported.to(torch.bfloat16), decoded.to(exported.device, torch.bfloat16))


@pytest.mark.parametrize("importance_weighting", [None, False])
def test_gptq_weights_the_layers_it_quantizes_unless_told_not_to(importance_weighting: bool | None) -> None:
    """GPTQ gives diag(H) to the encoders of the layers it quantizes, unless `importance_weighting=False`. A format that
    needs no importance matrix is left to the layer's quantizer outside `inside_layer_modules`, unweighted."""
    model = _quantize(
        tiny_llama(), Dtype.gguf_q4_k, inside_layer_modules=LLAMA_LINEARS[:4], importance_weighting=importance_weighting
    )
    for i in range(2):
        for name in LLAMA_LINEARS:
            importance = model.get_submodule(f"model.layers.{i}.{name}")._weight_quantizer.observer.importance
            assert (importance is not None) == (importance_weighting is None and name in LLAMA_LINEARS[:4])


@skip_if_no_gpu
def test_an_offloaded_model_gets_its_kept_weights_back_in_the_offloaded_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offloaded decoder layers hold their weights on the meta device: the kept float weights are staged on the CPU and
    go back to the offloaded copy, where they encode into the blocks GPTQ computed with."""
    accelerate = pytest.importorskip("accelerate")
    blocks: dict[str, torch.Tensor] = {}
    staged: list[str] = []
    quantize_gguf, finish_layer = GPTQ._quantize_gguf, GptqProcessor._finish_layer

    def record_blocks(self: GPTQ, *args: Any) -> None:
        quantize_gguf(self, *args)
        blocks[self.layer_name] = self.layer._hf_hook.weights_map["weight"].clone()

    def record_staging(self: GptqProcessor, layer: nn.Module) -> None:
        staged.extend(m._gptq_gguf_weight.device.type for m in layer.modules() if hasattr(m, "_gptq_gguf_weight"))
        finish_layer(self, layer)

    monkeypatch.setattr(GPTQ, "_quantize_gguf", record_blocks)
    monkeypatch.setattr(GptqProcessor, "_finish_layer", record_staging)
    device_map = {"model.layers.0": "cpu", "model.layers.1": "cpu"} | dict.fromkeys(
        ["model.embed_tokens", "model.norm", "model.rotary_emb", "lm_head"], 0
    )
    # IQ4_XS: weighted and encoded by the PyTorch kernels, which are deterministic on a GPU shared with other jobs.
    model = _quantize(accelerate.dispatch_model(tiny_llama().cpu(), device_map), Dtype.gguf_iq4_xs, multi_device=True)
    assert len(blocks) == 2 * len(LLAMA_LINEARS) and staged == ["cpu"] * len(blocks)
    for name, decoded in blocks.items():
        module = model.get_submodule(name)
        assert module.weight.is_meta and not hasattr(module, "_gptq_gguf_weight")
        kept = module._hf_hook.weights_map["weight"].to(torch_device)
        assert torch.equal(module._weight_quantizer(kept), decoded.to(torch_device))
