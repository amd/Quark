#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Cross-flow equivalence for `QConfig.quant_flow`.

`quant_flow` controls where weights live between calibration operations. Given the
same config and calibration data, the flows must produce the same quantizer state
and outputs.

Loaded on the same device, `standard` and `per_block` agree bit for bit: streaming blocks
through CPU RAM and back is a pure copy, so it perturbs nothing.

For a CPU-loaded `per_block` model, weight and bias quantizers are calibrated one at a
time on the calibration accelerator. Their state is returned to CPU before the block
loader is installed. This must also agree with a GPU-loaded `standard` model, allowing
only the small floating-point differences between the two paths.

`file2file` is a separate entry point (`direct_quantize_checkpoint`) that never builds the
model, so it cannot be driven through `quantize_model` alongside the other two.
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from quark.common.utils.testing_utils import skip_if_no_gpu
from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import (
    FP4PerGroupSpec,
    OCP_MXFP4DiffsSpec,
    QConfig,
    QLayerConfig,
    QTensorConfig,
)
from quark.torch.quantization.config.type import Dtype, QSchemeType, QuantFlow, RoundType, ScaleType
from quark.torch.quantization.nn.modules.quantize_fused_experts import QuantBatchedExpertLinear
from quark.torch.quantization.observer.observer import (
    PerBlockMXDiffsObserver,
    PerBlockMXObserver,
    PerTensorMinMaxObserver,
)

pytest.importorskip("transformers")

VOCAB_SIZE = 64
SEQ_LEN = 8


def _tiny_causal_lm_checkpoint(tmp_path) -> str:
    """Save a small randomly initialised Llama checkpoint and return its directory.

    `per_block` reads the checkpoint directory off `model.config._name_or_path`, so the
    model has to come from `from_pretrained`.
    """
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=SEQ_LEN,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config)
    save_dir = str(tmp_path / "tiny-llama")
    model.save_pretrained(save_dir)
    return save_dir


def _load(model_dir: str, device: torch.device) -> nn.Module:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    return model.to(device).eval()


def _calib_dataloader(device: torch.device) -> DataLoader:
    torch.manual_seed(1234)
    samples = [torch.randint(0, VOCAB_SIZE, (1, SEQ_LEN), device=device) for _ in range(4)]
    return DataLoader(samples, batch_size=None)


def _static_act_config(weight_spec: QTensorConfig | None = None) -> QConfig:
    spec = QTensorConfig(
        dtype=Dtype.int8,
        observer_cls=PerTensorMinMaxObserver,
        is_dynamic=False,
        qscheme=QSchemeType.per_tensor,
        symmetric=True,
        round_method=RoundType.half_even,
        scale_type=ScaleType.float,
    )
    return QConfig(
        global_quant_config=QLayerConfig(weight=weight_spec if weight_spec is not None else spec, input_tensors=spec),
        exclude=["lm_head"],
    )


def _quantizer_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Every quantizer scale / zero_point in the model, keyed by module path."""
    state = {}
    for name, module in model.named_modules():
        for attr in ("scale", "zero_point"):
            value = getattr(module, attr, None)
            if isinstance(value, torch.Tensor) and not value.is_meta:
                state[f"{name}.{attr}"] = value.detach().float().cpu()
    return state


def _assert_same_quantizer_state(reference: dict[str, torch.Tensor], other: dict[str, torch.Tensor]) -> None:
    assert reference, "no quantizer state was collected; the comparison would be vacuous"
    assert sorted(reference) == sorted(other)
    mismatched = [key for key in reference if not torch.equal(reference[key], other[key])]
    assert not mismatched, f"quantizer state differs between flows for {mismatched[:8]}"


def _assert_close_quantizer_state(reference: dict[str, torch.Tensor], other: dict[str, torch.Tensor]) -> None:
    assert reference, "no quantizer state was collected; the comparison would be vacuous"
    assert sorted(reference) == sorted(other)
    for key, expected in reference.items():
        actual = other[key]
        if key.endswith(".zero_point"):
            assert torch.equal(actual, expected), f"zero point differs between flows for {key}"
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8, msg=f"scale differs for {key}")


def _quantize(
    model_dir: str,
    load_device: torch.device,
    flow: QuantFlow,
    gpu_resident_blocks: int = 0,
    *,
    calibration_device: torch.device | None = None,
) -> nn.Module:
    config = _static_act_config()
    config.quant_flow = flow
    config.gpu_resident_blocks = gpu_resident_blocks
    calibration_device = load_device if calibration_device is None else calibration_device
    model = ModelQuantizer(config).quantize_model(_load(model_dir, load_device), _calib_dataloader(calibration_device))
    return model.to("cpu")


@skip_if_no_gpu
def test_per_block_matches_standard_flow(tmp_path):
    """Same device, same config: `per_block` must be indistinguishable from `standard`."""
    model_dir = _tiny_causal_lm_checkpoint(tmp_path)
    device = torch.device("cuda")
    input_ids = torch.randint(0, VOCAB_SIZE, (1, SEQ_LEN))

    standard_model = _quantize(model_dir, device, QuantFlow.standard)
    per_block_model = _quantize(model_dir, device, QuantFlow.per_block)

    _assert_same_quantizer_state(_quantizer_state(standard_model), _quantizer_state(per_block_model))

    with torch.no_grad():
        assert torch.equal(standard_model(input_ids).logits, per_block_model(input_ids).logits)


@skip_if_no_gpu
def test_cpu_loaded_per_block_calibrates_weights_on_gpu_and_matches_standard(tmp_path, monkeypatch):
    """A CPU load must use the calibration GPU for weights without changing qparams or logits."""
    model_dir = _tiny_causal_lm_checkpoint(tmp_path)
    device = torch.device("cuda:0")
    input_ids = torch.randint(0, VOCAB_SIZE, (1, SEQ_LEN))

    standard_model = _quantize(model_dir, device, QuantFlow.standard)

    observed_weight_devices: list[torch.device] = []
    original_prepare_model = ModelQuantizer._prepare_model

    def prepare_with_weight_spy(quantizer, model):
        prepared = original_prepare_model(quantizer, model)
        weight_quantizer = prepared.model.layers[0].self_attn.q_proj._weight_quantizer
        assert weight_quantizer is not None

        def record_weight_input(module, inputs):
            if module.is_observer_enabled:
                observed_weight_devices.append(inputs[0].device)

        weight_quantizer.register_forward_pre_hook(record_weight_input)
        return prepared

    monkeypatch.setattr(ModelQuantizer, "_prepare_model", prepare_with_weight_spy)
    per_block_model = _quantize(model_dir, torch.device("cpu"), QuantFlow.per_block, calibration_device=device)

    assert observed_weight_devices, "the q_proj weight quantizer never received a calibration tensor"
    assert all(observed == device for observed in observed_weight_devices), observed_weight_devices
    _assert_close_quantizer_state(_quantizer_state(standard_model), _quantizer_state(per_block_model))

    with torch.no_grad():
        torch.testing.assert_close(
            standard_model(input_ids).logits,
            per_block_model(input_ids).logits,
            rtol=1e-5,
            atol=1e-6,
        )


@skip_if_no_gpu
def test_cpu_loaded_per_block_offloads_static_mx_amax_before_loader(tmp_path, monkeypatch):
    """An unregistered per-group weight amax must leave GPU before block streaming starts."""
    from quark.torch.utils.per_block_runner.lazy_loader import PerBlockLazyLoader

    model_dir = _tiny_causal_lm_checkpoint(tmp_path)
    amax_at_loader: list[tuple[str, int, torch.device]] = []
    original_loader_init = PerBlockLazyLoader.__init__

    def inspect_observers_before_loader(loader, model, *args, **kwargs):
        for name, observer in model.named_modules():
            if (
                name.startswith("model.layers.")
                and isinstance(observer, PerBlockMXObserver)
                and not observer.is_dynamic
                and observer.amax.numel() > 1
            ):
                assert "amax" not in observer._buffers, "the test must exercise plain tensor observer state"
                amax_at_loader.append((name, observer.amax.numel(), observer.amax.device))
        original_loader_init(loader, model, *args, **kwargs)

    monkeypatch.setattr(PerBlockLazyLoader, "__init__", inspect_observers_before_loader)

    weight_spec = FP4PerGroupSpec(ch_axis=-1, group_size=16, is_dynamic=False).to_quantization_spec()
    config = _static_act_config(weight_spec)
    config.quant_flow = QuantFlow.per_block
    model = _load(model_dir, torch.device("cpu"))
    ModelQuantizer(config).quantize_model(model, _calib_dataloader(torch.device("cuda:0")))

    # Each group contributes an amax value; this small fixture exercises the same
    # unregistered tensor path that occupies substantial GPU memory in large models.
    assert amax_at_loader, "no calibrated decoder-block MX observer was inspected"
    assert max(numel for _, numel, _ in amax_at_loader) >= 64
    assert all(device.type == "cpu" for _, _, device in amax_at_loader), amax_at_loader


@skip_if_no_gpu
def test_cpu_loaded_per_block_reuses_fused_moe_weight_storage_for_mx_diffs():
    """A 2D MX diffs observer view of a 3D fused weight must reuse the CPU parameter."""
    weight_spec = OCP_MXFP4DiffsSpec(ch_axis=-1).to_quantization_spec()
    config = _static_act_config(weight_spec)
    config.quant_flow = QuantFlow.per_block
    layer_config = config.global_quant_config
    assert isinstance(layer_config, QLayerConfig)

    num_experts, out_features, in_features = 2, 4, 32
    layer = QuantBatchedExpertLinear(
        num_experts,
        out_features,
        in_features,
        device=torch.device("cpu"),
        quant_config=layer_config,
        dtype=torch.float32,
    )
    with torch.no_grad():
        layer.weight.copy_(torch.linspace(-2.0, 2.0, layer.weight.numel()).reshape_as(layer.weight))

    weight_quantizer = layer._weight_quantizer
    assert weight_quantizer is not None
    weight_quantizer.enable_observer()
    weight_quantizer.disable_fake_quant()
    observed_inputs: list[tuple[torch.device, tuple[int, ...]]] = []

    def record_weight_input(_module, inputs):
        observed_inputs.append((inputs[0].device, tuple(inputs[0].shape)))

    weight_quantizer.register_forward_pre_hook(record_weight_input)

    device = torch.device("cuda:0")
    with torch.no_grad():
        ModelQuantizer(config)._calibrate_all_params(layer, target_device=device)

    assert observed_inputs == [(device, (num_experts * out_features, in_features))]
    assert layer.weight.device.type == "cpu"
    observer = weight_quantizer.observer
    assert isinstance(observer, PerBlockMXDiffsObserver)
    assert observer.last_x.device.type == "cpu"
    assert observer.last_x.shape == (num_experts * out_features, in_features)
    assert observer.last_x.untyped_storage().data_ptr() == layer.weight.untyped_storage().data_ptr()
    torch.testing.assert_close(observer.last_x, layer.weight.detach().reshape_as(observer.last_x), rtol=0, atol=0)


@skip_if_no_gpu
def test_per_block_gpu_resident_blocks_does_not_change_result(tmp_path):
    """`gpu_resident_blocks` is a memory knob; it must not move a single qparam."""
    model_dir = _tiny_causal_lm_checkpoint(tmp_path)
    device = torch.device("cuda")

    states = [
        _quantizer_state(_quantize(model_dir, device, QuantFlow.per_block, gpu_resident_blocks=n)) for n in (0, 2)
    ]
    _assert_same_quantizer_state(states[0], states[1])


@pytest.mark.parametrize(("scheme", "per_block_supported"), [("nvfp4", True), ("mxfp4", False)])
def test_per_block_supports_dynamic_activations_with_a_per_tensor_scale(scheme, per_block_supported):
    """Both schemes quantize activations dynamically; only the one with a per-tensor scale
    to calibrate runs a forward pass, and only that one per_block can drive. Pins the rule
    against being re-tightened to "static activations only", which would lock out nvfp4."""
    from quark.torch import LLMTemplate

    verifier = ModelQuantizer(LLMTemplate.get("llama").get_config(scheme)).config_verifier
    assert verifier.is_act_dynamic

    # Mirrors the guard in `ModelQuantizer.quantize_model`.
    rejected = (
        verifier.is_all_dynamic
        or verifier.is_weight_only
        or (verifier.is_act_dynamic and not verifier.is_act_contain_scale_per_tensor)
    )
    assert rejected is not per_block_supported


@skip_if_no_gpu
def test_per_block_streams_blocks_onto_the_calibration_device(tmp_path):
    """Blocks must land on the device the calibration data is on, not a hardcoded `cuda`."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs a second GPU to tell a device choice apart from the default")

    from quark.torch.quantization.api import _infer_calibration_device

    device = torch.device("cuda:1")
    assert _infer_calibration_device(_calib_dataloader(device)) == device

    # And end to end: a block streamed onto the wrong device would fail the forward.
    config = _static_act_config()
    config.quant_flow = QuantFlow.per_block
    model = _load(_tiny_causal_lm_checkpoint(tmp_path), torch.device("cpu"))
    ModelQuantizer(config).quantize_model(model, _calib_dataloader(device))


def test_per_block_rejects_cpu_calibration_data(tmp_path):
    """CPU is the offload target, so streaming blocks onto it is meaningless; say so."""
    model_dir = _tiny_causal_lm_checkpoint(tmp_path)
    cpu = torch.device("cpu")

    config = _static_act_config()
    config.quant_flow = QuantFlow.per_block
    with pytest.raises(ValueError, match="calibration data is on CPU"):
        ModelQuantizer(config).quantize_model(_load(model_dir, cpu), _calib_dataloader(cpu))


@skip_if_no_gpu
def test_per_block_supports_multi_device_placement(tmp_path):
    """Complete per-block calibration while preserving whole-block HF placement."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs a second GPU to build a multi-device placement")

    from transformers import AutoModelForCausalLM

    model_dir = _tiny_causal_lm_checkpoint(tmp_path)
    device_map = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.layers.0": 0,
        "model.layers.1": 0,
        "model.layers.2": 1,
        "model.layers.3": 1,
        "model.norm": 1,
        "lm_head": 1,
    }
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, device_map=device_map).eval()

    config = _static_act_config()
    config.quant_flow = QuantFlow.per_block
    model = ModelQuantizer(config).quantize_model(model, _calib_dataloader(torch.device("cuda:0")))
    assert model.hf_device_map == device_map
    for index, block in enumerate(model.model.layers):
        expected_device = torch.device("cuda:0" if index < 2 else "cuda:1")
        assert {parameter.device for parameter in block.parameters()} == {expected_device}
    batch = next(iter(_calib_dataloader(torch.device("cuda:0"))))
    with torch.no_grad():
        output = model(batch)
    assert torch.isfinite(output.logits).all()


def _post_rope_kv_cache_config() -> QConfig:
    spec = _static_act_config().global_quant_config.input_tensors
    kv_config = QLayerConfig(weight=spec, input_tensors=spec, output_tensors=spec)
    config = QConfig(
        global_quant_config=QLayerConfig(weight=spec, input_tensors=spec),
        layer_quant_config={"*k_proj": kv_config, "*v_proj": kv_config},
        kv_cache_quant_config={"*k_proj": kv_config, "*v_proj": kv_config},
        kv_cache_group=["*k_proj", "*v_proj"],
        exclude=["lm_head"],
    )
    config.kv_cache_post_rope = True
    return config


def _load_dispatched(model_dir: str, device_map: dict[str, int | str]) -> nn.Module:
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, device_map=device_map).eval()


@skip_if_no_gpu
def test_hf_dispatched_per_block_matches_standard_post_rope_kv_cache(tmp_path):
    """HF block views lack `generate`; the original model must still quantize K after RoPE."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs a second GPU to build a multi-device placement")
    model_dir = _tiny_causal_lm_checkpoint(tmp_path)
    device = torch.device("cuda:0")
    input_ids = torch.randint(0, VOCAB_SIZE, (1, SEQ_LEN))
    device_map = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.layers.0": 0,
        "model.layers.1": 1,
        "model.layers.2": "cpu",
        "model.layers.3": "cpu",
        "model.norm": 1,
        "lm_head": 1,
    }

    standard_model = ModelQuantizer(_post_rope_kv_cache_config()).quantize_model(
        _load(model_dir, device), _calib_dataloader(device)
    )
    config = _post_rope_kv_cache_config()
    config.quant_flow = QuantFlow.per_block
    dispatched = ModelQuantizer(config, multi_device=True).quantize_model(
        _load_dispatched(model_dir, device_map), _calib_dataloader(device)
    )

    assert hasattr(dispatched, "_quark_hf_per_block")
    assert dispatched._quark_cache.quantized_layers == standard_model._quark_cache.quantized_layers == {0, 1, 2, 3}
    _assert_close_quantizer_state(_quantizer_state(standard_model), _quantizer_state(dispatched))
    with torch.no_grad():
        torch.testing.assert_close(
            standard_model(input_ids.to(device)).logits.cpu(),
            dispatched(input_ids.to(device)).logits.cpu(),
            rtol=1e-5,
            atol=1e-6,
        )


@skip_if_no_gpu
@pytest.mark.parametrize("load_device", ["cpu", "cuda:0"])
def test_single_device_hf_map_keeps_existing_per_block_path(tmp_path, load_device):
    """A one-device `device_map` without offload hooks keeps the lazy-loader path and its algorithms."""
    from quark.torch.quantization.config.config import SmoothQuantConfig

    model_dir = _tiny_causal_lm_checkpoint(tmp_path)
    device = torch.device("cuda:0")
    config = _static_act_config()
    config.quant_flow = QuantFlow.per_block
    if load_device != "cpu":
        scaling_layers = [
            {
                "prev_op": "input_layernorm",
                "layers": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                "inp": "self_attn.q_proj",
                "module2inspect": "self_attn",
            }
        ]
        config.algo_config = [SmoothQuantConfig(scaling_layers=scaling_layers, model_decoder_layers="model.layers")]
    # Transformers 4.x dispatches even one-device maps; recent versions skip that
    # dispatch, so call Accelerate directly to obtain the same map without hooks.
    from accelerate import dispatch_model

    model = dispatch_model(_load(model_dir, torch.device("cpu")), device_map={"": load_device})
    assert model.hf_device_map == {"": load_device}
    model = ModelQuantizer(config, multi_device=True).quantize_model(model, _calib_dataloader(device))

    assert not hasattr(model, "_quark_hf_per_block")
    if load_device == "cpu":
        _assert_close_quantizer_state(
            _quantizer_state(_quantize(model_dir, device, QuantFlow.standard)), _quantizer_state(model)
        )
    with torch.no_grad():
        logits = model(torch.randint(0, VOCAB_SIZE, (1, SEQ_LEN), device=next(model.parameters()).device)).logits
    assert torch.isfinite(logits).all()


@skip_if_no_gpu
def test_hf_offloaded_mx_diffs_observations_reuse_cpu_weights(tmp_path):
    """`last_x` must not keep every offloaded block's full weights on GPU."""
    model_dir = _tiny_causal_lm_checkpoint(tmp_path)
    device = torch.device("cuda:0")
    weight_spec = OCP_MXFP4DiffsSpec(ch_axis=-1).to_quantization_spec()
    device_map = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.layers.0": 0,
        "model.layers.1": "cpu",
        "model.layers.2": "cpu",
        "model.layers.3": "cpu",
        "model.norm": 0,
        "lm_head": 0,
    }

    standard_config = _static_act_config(weight_spec)
    standard_model = ModelQuantizer(standard_config).quantize_model(_load(model_dir, device), _calib_dataloader(device))
    config = _static_act_config(weight_spec)
    config.quant_flow = QuantFlow.per_block
    dispatched = ModelQuantizer(config, multi_device=True).quantize_model(
        _load_dispatched(model_dir, device_map), _calib_dataloader(device)
    )

    adapter = dispatched._quark_hf_per_block
    checked = 0
    for path in adapter.paths[1:]:
        block = dispatched.get_submodule(path)
        assert block._hf_hook.offload
        backing = {tensor.data_ptr() for tensor in block._hf_hook.weights_map.values()}
        assert all(parameter.is_meta for parameter in block.parameters())
        for name, observer in block.named_modules():
            if isinstance(observer, PerBlockMXDiffsObserver) and name.endswith("_weight_quantizer.observer"):
                assert observer.last_x.device.type == "cpu", f"{path}.{name}"
                assert observer.last_x.data_ptr() in backing, f"{path}.{name}"
                checked += 1
    assert checked == 3 * 7
    _assert_close_quantizer_state(_quantizer_state(standard_model.to("cpu")), _quantizer_state(dispatched))


@skip_if_no_gpu
def test_calibration_device_is_found_in_a_batchfeature():
    """`BatchFeature` is a `UserDict`, not a `dict`; a dict-only check misses every VLM batch."""
    from transformers.feature_extraction_utils import BatchFeature

    from quark.torch.quantization.api import _infer_calibration_device

    device = torch.device("cuda:0")
    batch = BatchFeature({"input_ids": torch.zeros(1, SEQ_LEN, dtype=torch.long, device=device)})
    for dataloader in (
        DataLoader([batch], batch_size=None, collate_fn=lambda x: x),
        DataLoader([[batch]], batch_size=None, collate_fn=lambda x: x),
    ):
        assert _infer_calibration_device(dataloader) == device
