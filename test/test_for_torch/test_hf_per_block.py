#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""HF-dispatched native M3 calibration and packed export acceptance checks."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file, save_file

from quark.common.utils.testing_utils import require_torch_cuda, torch_device
from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import Int8PerTensorSpec, QConfig, QLayerConfig
from quark.torch.quantization.config.type import QuantFlow
from quark.torch.quantization.nn.modules import QuantLinear
from quark.torch.quantization.tensor_quantize import ScaledFakeQuantize
from quark.torch.utils.llm import preprocess_for_quantization

pytest.importorskip("accelerate")

from accelerate import cpu_offload, dispatch_model  # noqa: E402
from accelerate.utils import send_to_device  # noqa: E402

from quark.torch.utils.hf_per_block import _prepare_hf_per_block  # noqa: E402


def native_m3_config():
    """Return a native five-layer dense/MoE VLM configuration for text inputs."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "MiniMaxM3VLConfig"):
        pytest.skip("Installed Transformers does not include native MiniMax M3")
    from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import (
        MiniMaxM3VLTextConfig,
        MiniMaxM3VLVisionConfig,
    )

    text = MiniMaxM3VLTextConfig(
        hidden_size=64,
        intermediate_size=128,
        dense_intermediate_size=128,
        shared_intermediate_size=64,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        max_position_embeddings=64,
        vocab_size=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        num_local_experts=4,
        num_experts_per_tok=2,
        mlp_layer_types=["dense", "sparse", "sparse", "sparse", "sparse"],
        layer_types=["full_attention"] + ["minimax_m3_sparse"] * 4,
        index_n_heads=2,
        index_head_dim=16,
        index_block_size=8,
        index_topk_blocks=2,
        index_local_blocks=1,
        use_cache=False,
    )
    vision = MiniMaxM3VLVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        image_size=28,
    )
    config = transformers.MiniMaxM3VLConfig(
        text_config=text,
        vision_config=vision,
        projector_hidden_size=64,
        image_token_index=126,
        video_token_index=127,
    )
    config._attn_implementation = text._attn_implementation = "eager"
    return config


def native_m3_model(config):
    """Construct the seeded native model without fetching checkpoint resources."""
    import transformers

    config = copy.deepcopy(config)
    config.dtype = config.text_config.dtype = torch.float32
    torch.manual_seed(43)
    model = transformers.AutoModelForImageTextToText.from_config(config, attn_implementation="eager")
    return model.float().eval()


def native_m3_quant_config(model):
    """Enable native NVFP4 shared scales and post-calibration MoE amax sync."""
    from quark.torch.quantization.config.template import LLMTemplate

    config = LLMTemplate.get(model.config.model_type).get_config(
        scheme="nvfp4",
        exclude_layers=[
            "*lm_head",
            "*vision_tower*",
            "*multi_modal_projector*",
            "*patch_merge_mlp*",
            "*gate",
            "*self_attn*",
        ],
    )
    config.quant_flow = QuantFlow.standard
    assert config.shared_scale_groups
    assert config.sync_moe_expert_input_amax
    return config


def text_batches():
    """Return identical uneven text batches and held-out input for all layouts."""
    generator = torch.Generator().manual_seed(47)
    batches = [
        {
            "input_ids": torch.randint(3, 125, (rows, 16), generator=generator),
            "attention_mask": torch.ones((rows, 16), dtype=torch.long),
            "use_cache": False,
        }
        for rows in (2, 2, 1)
    ]
    inference = {
        "input_ids": torch.tensor([[3, 5, 7, 9, 11, 13, 15, 17]], dtype=torch.long),
        "attention_mask": torch.ones((1, 8), dtype=torch.long),
        "use_cache": False,
    }
    return batches, inference


def snapshot(model):
    result = {}
    adapter = getattr(model, "_quark_hf_per_block", None)
    groups = (
        [("", nullcontext(model))] if adapter is None else [(path, adapter.materialize(path)) for path in adapter.paths]
    )
    for prefix, context in groups:
        with context as block:
            for name, owner in block.named_modules():
                if isinstance(owner, ScaledFakeQuantize):
                    path = f"{prefix}.{name}" if prefix else name
                    result[path] = {key: tensor.detach().cpu().clone() for key, tensor in owner.state_dict().items()}
                    if hasattr(owner.observer, "amax") and not owner.observer.is_dynamic:
                        result[path]["observer.amax"] = owner.observer.amax.detach().cpu().clone()
    return result


@pytest.mark.parametrize("placement", ["cpu_offload", "two_gpu"])
@pytest.mark.parametrize("native_defaults", [False, True])
def test_native_m3_complete_lifecycle(tmp_path, placement, native_defaults):
    from quark.torch.export.api import export_safetensors, import_model_from_safetensors

    if placement == "two_gpu" and torch.cuda.device_count() < 2:
        pytest.skip("Two GPUs required")
    source_config = native_m3_config()
    source_config.text_config.use_cache = native_defaults
    reference = native_m3_model(source_config)
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    reference.config.save_pretrained(source_dir)
    # Preserve native fused keys: M3 save_pretrained maps back to vendor names
    # and splits the fused experts.
    save_file(
        {name: tensor.detach().contiguous() for name, tensor in reference.state_dict().items()},
        source_dir / "model.safetensors",
    )
    if placement == "cpu_offload":
        dispatched = native_m3_model(source_config)
        cpu_offload(dispatched, execution_device=torch.device("cpu"))
        dispatched.hf_device_map = {"": "cpu"}
    else:
        import transformers

        device_map = {"": 0}
        device_map.update(
            {
                f"model.language_model.layers.{index}": 0 if index == 0 else 1 if index == 1 else "cpu"
                for index in range(5)
            }
        )
        dispatched = transformers.AutoModelForImageTextToText.from_pretrained(
            tmp_path / "source", device_map=device_map, dtype=torch.float32, attn_implementation="eager"
        ).eval()
        reference.to("cuda:0")
    preprocess_for_quantization(reference)
    assert not hasattr(dispatched, "_quark_hf_per_block")
    batches, inference = text_batches()
    if native_defaults:
        batches = [{"input_ids": batch["input_ids"]} for batch in batches]
        inference = {"input_ids": inference["input_ids"]}
    if placement == "two_gpu":
        batches = send_to_device(batches, "cuda:0")
        inference = send_to_device(inference, "cuda:0")
    config = native_m3_quant_config(reference)
    config.quant_flow = QuantFlow.per_block
    reference_config = copy.deepcopy(config)
    reference_config.quant_flow = QuantFlow.standard
    reference = ModelQuantizer(reference_config).quantize_model(reference, batches)
    dispatched = ModelQuantizer(config, multi_device=True).quantize_model(dispatched, batches)
    adapter = dispatched._quark_hf_per_block
    # Every original row, including the uneven final batch, participates in one
    # complete native forward. Device hooks never split or rewrite its inputs.
    torch.testing.assert_close(snapshot(dispatched), snapshot(reference), rtol=0, atol=0)
    with torch.no_grad():
        expected_logits = reference(**inference).logits.cpu()
        actual_logits = dispatched(**inference).logits.cpu()
    torch.testing.assert_close(actual_logits, expected_logits, rtol=1e-5, atol=1e-5)
    for path in adapter.paths:
        block = dispatched.get_submodule(path)
        if block._hf_hook.offload:
            assert all(parameter.is_meta for parameter in block.parameters())
            assert all(buffer.device.type == "cpu" for buffer in block.buffers())
    reference = ModelQuantizer.freeze(reference)
    dispatched = ModelQuantizer.freeze(dispatched)
    with torch.no_grad():
        frozen_logits = reference(**inference).logits.cpu()
        torch.testing.assert_close(dispatched(**inference).logits.cpu(), frozen_logits, rtol=1e-5, atol=1e-5)
    for name, model in [("reference", reference), ("dispatched", dispatched)]:
        export_safetensors(model, tmp_path / name, pack_method="order")
    assert json.loads((tmp_path / "dispatched" / "config.json").read_text()) == json.loads(
        (tmp_path / "reference" / "config.json").read_text()
    )
    expected_weights = load_file(tmp_path / "reference" / "model.safetensors")
    actual_weights = load_file(tmp_path / "dispatched" / "model.safetensors")
    torch.testing.assert_close(actual_weights, expected_weights, rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(dispatched(**inference).logits.cpu(), frozen_logits, rtol=1e-5, atol=1e-5)
    reloaded = import_model_from_safetensors(None, str(tmp_path / "dispatched"), device="cpu")
    cpu_input = send_to_device(inference, "cpu")
    with torch.no_grad():
        torch.testing.assert_close(reloaded(**cpu_input).logits, frozen_logits, rtol=1e-5, atol=1e-5)


@pytest.fixture
def tiny_model():
    model = torch.nn.Module()
    model.config = {}
    model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    model.layers[0].register_buffer("running_scale", torch.ones(2))
    model.hf_device_map = {"": "cpu"}
    return model


@pytest.fixture
def offloaded_block(tiny_model):
    cpu_offload(tiny_model, execution_device=torch.device("cpu"), offload_buffers=True)
    adapter = _prepare_hf_per_block(tiny_model)
    adapter.apply(lambda view: None)
    block = tiny_model.layers[0]
    yield adapter, block
    assert block._hf_hook.depth == block._hf_hook.state_depth == 0
    assert all(parameter.is_meta for parameter in block.parameters())
    assert all(buffer.device.type == "cpu" for buffer in block.buffers())


def test_forward_exception_releases_block(offloaded_block, monkeypatch):
    _, block = offloaded_block
    monkeypatch.setattr(block, "_old_forward", Mock(side_effect=RuntimeError("injected native failure")))
    with pytest.raises(RuntimeError, match="injected native failure"):
        block(torch.randn(1, 4))


def test_first_state_transfer_failure_preserves_exception_and_releases_block(tiny_model, monkeypatch):
    from quark.torch.utils import hf_per_block

    block = tiny_model.layers[0]
    inputs = torch.ones(1, 4)
    expected = block(inputs)
    cpu_offload(tiny_model, execution_device=torch.device("cpu"), offload_buffers=True)
    adapter = _prepare_hf_per_block(tiny_model)
    path = adapter.paths[0]
    adapter._install(path)  # Install without warming up pre_forward/materialize.
    hook = block._hf_hook
    backing = hook.weights_map
    original_move = hf_per_block._move_quantization_state
    failure = RuntimeError("injected first state transfer failure")

    def fail_once(module, device):
        monkeypatch.setattr(hf_per_block, "_move_quantization_state", original_move)
        raise failure

    monkeypatch.setattr(hf_per_block, "_move_quantization_state", fail_once)
    with pytest.raises(RuntimeError, match="first state transfer failure") as caught, adapter.materialize(path):
        pytest.fail("Materialization should fail before entering its body")
    assert caught.value is failure
    assert hook.depth == hook.state_depth == 0
    assert hook.weights_map is backing
    assert all(parameter.is_meta for parameter in block.parameters())
    assert all(tensor.device.type == "cpu" for tensor in backing.values())
    assert all(buffer.device.type == "cpu" for buffer in block.buffers())
    torch.testing.assert_close(block(inputs), expected)
    assert hook.depth == hook.state_depth == 0
    assert all(parameter.is_meta for parameter in block.parameters())


def test_rejects_split_or_disk_before_modifying_hooks(tiny_model):
    block = tiny_model.layers[0]
    block.child = torch.nn.Linear(4, 4)
    dispatch_model(tiny_model, device_map={"": "cpu"}, force_hooks=True)
    hook = block._hf_hook
    tiny_model.hf_device_map["layers.0.child"] = "cuda:1"
    with pytest.raises(ValueError, match="unsplit decoder"):
        _prepare_hf_per_block(tiny_model)
    assert block._hf_hook is hook
    tiny_model.hf_device_map = {"": "disk"}
    with pytest.raises(ValueError, match="disk offload"):
        _prepare_hf_per_block(tiny_model)


def test_materialization_commits_weight_replacement_and_cleans_up_on_error(offloaded_block):
    adapter, block = offloaded_block
    path = adapter.paths[0]
    with adapter.materialize(path):
        torch.testing.assert_close(block.running_scale, torch.ones(2))
        original = block.weight.detach().clone()
        block.weight.data = original + 1
    with adapter.materialize(path):
        torch.testing.assert_close(block.weight, original + 1)
    with pytest.raises(RuntimeError, match="operation failure"), adapter.materialize(path):
        raise RuntimeError("operation failure")


@require_torch_cuda
@pytest.mark.parametrize("operation", ["no_grad_mul", "data_assignment"])
def test_gpu_materialization_retains_tracked_weight_edits(tiny_model, operation):
    block = tiny_model.layers[0]
    with torch.no_grad():
        block.weight.fill_(2)
    cpu_offload(tiny_model, execution_device=torch_device)
    adapter = _prepare_hf_per_block(tiny_model)
    adapter.apply(lambda view: None)
    path = adapter.paths[0]
    with adapter.materialize(path):
        assert block.weight.device.type == "cuda"
        if operation == "no_grad_mul":
            with torch.no_grad():
                block.weight.mul_(0)
        else:
            block.weight.data = torch.full_like(block.weight, 9)
        expected = block.weight.detach().cpu().clone()
    assert block.weight.is_meta
    torch.testing.assert_close(block._hf_hook.weights_map["weight"], expected)
    with adapter.materialize(path):
        torch.testing.assert_close(block.weight.cpu(), expected)
    assert block.weight.is_meta


def test_resident_model_without_initial_hooks_and_idempotent_setup(tiny_model):
    block = tiny_model.layers[0]
    inputs = torch.ones(1, 4)
    expected = block(inputs)
    adapter = _prepare_hf_per_block(tiny_model)
    assert _prepare_hf_per_block(tiny_model) is adapter
    adapter.apply(lambda view: None)
    # A single-device from_pretrained model has a device map without dispatch
    # hooks. Installing the adapter still preserves the native forward.
    torch.testing.assert_close(block(inputs), expected)
    assert block._hf_hook.depth == 0


@pytest.fixture
def state_only_test_model(offloaded_block):
    """Build shared dynamic state and verify each test releases its scratch."""
    from quark.torch.quantization.config.config import OCP_MXFP4Spec
    from quark.torch.quantization.tensor_quantize import StaticScaledFakeQuantize

    adapter, block = offloaded_block
    spec = OCP_MXFP4Spec(ch_axis=-1, is_dynamic=True).to_quantization_spec()
    block.quantizer = StaticScaledFakeQuantize(spec, device=torch.device("cpu"), sequential=True)
    block.shared_quantizer = StaticScaledFakeQuantize(spec, device=torch.device("cpu"), sequential=True)
    block.shared_quantizer.observer = block.quantizer.observer
    block._quantized_block_scale = torch.ones(2)
    yield adapter, block
    quantizer = block.quantizer
    for tensor, value in ((quantizer.observer.amax, 0), (quantizer.scale, 1), (quantizer.zero_point, 0)):
        torch.testing.assert_close(tensor, torch.tensor(value, dtype=tensor.dtype), rtol=0, atol=0)


@pytest.mark.parametrize("fail", [False, True])
def test_state_only_keeps_weights_meta_and_preserves_backing(state_only_test_model, monkeypatch, fail):
    adapter, block = state_only_test_model
    hook = block._hf_hook
    backing = hook.weights_map
    original_backing = {name: (id(tensor), tensor.data_ptr()) for name, tensor in backing.items()}
    original_parameters = dict(block.named_parameters())
    observer = block.quantizer.observer
    for method in ("pre_forward", "post_forward", "refresh"):
        monkeypatch.setattr(hook, method, Mock(side_effect=AssertionError(f"Unexpected weight operation: {method}")))

    def update_state(view):
        if not hasattr(view, "layers"):
            return
        assert view.get_submodule("layers.0") is block
        assert block.quantizer.observer is block.shared_quantizer.observer is observer
        assert hook.depth == 0
        assert all(parameter.is_meta for parameter in block.parameters())
        block.running_scale.mul_(3)
        block._quantized_block_scale = torch.full((2,), 4.0)
        observer.amax = torch.full((4,), 6.0)
        block.quantizer.scale = torch.full((4,), 2.0)
        block.quantizer.zero_point = torch.full((4,), 5)
        if fail:
            raise RuntimeError("state operation failure")

    context = pytest.raises(RuntimeError, match="state operation failure") if fail else nullcontext()
    with context:
        adapter.apply(update_state, state_only=True)

    assert hook.weights_map is backing
    assert {name: (id(tensor), tensor.data_ptr()) for name, tensor in backing.items()} == original_backing
    assert all(parameter is original_parameters[name] for name, parameter in block.named_parameters())
    assert block.quantizer.observer is block.shared_quantizer.observer is observer
    torch.testing.assert_close(block.running_scale, torch.full((2,), 3.0))
    torch.testing.assert_close(block._quantized_block_scale, torch.full((2,), 4.0))


@pytest.mark.parametrize("outer_state_only", [False, True])
def test_state_only_nesting_preserves_weight_and_state_lifetimes(state_only_test_model, outer_state_only):
    adapter, block = state_only_test_model
    path = adapter.paths[0]
    hook = block._hf_hook
    outer = adapter._quantization_state(path) if outer_state_only else adapter.materialize(path)
    with outer, torch.no_grad():
        block.quantizer.observer.amax = torch.ones(4)
        with adapter._quantization_state(path):
            assert hook.depth == (0 if outer_state_only else 1)
            assert all(parameter.is_meta == outer_state_only for parameter in block.parameters())
            # A forward still loads its own weights when the outer context owns
            # only state. It must not release that context's live statistics.
            block(torch.ones(1, 4))
        assert hook.depth == (0 if outer_state_only else 1)
        assert all(parameter.is_meta == outer_state_only for parameter in block.parameters())
        assert block.quantizer.observer.amax.numel() == 4


def test_hf_exclusions_match_standard_original_module_and_parameter_order(monkeypatch):
    # Raw parameters belong to custom modules; native torch.nn parameters are skipped.
    class CustomModule(torch.nn.Module):
        pass

    monkeypatch.setattr("quark.torch.quantization.api.QUARK_ENABLE_FUNCTIONAL_QUANTIZATION", False)
    reference = CustomModule()
    reference.raw = torch.nn.Parameter(torch.ones(2))
    reference.embedding = torch.nn.Embedding(4, 2)
    reference.layers = torch.nn.ModuleList([CustomModule(), CustomModule()])
    for block in reference.layers:
        block.raw = torch.nn.Parameter(torch.ones(2))
        block.raw_alias = block.raw
        # Registration order intentionally differs from alphabetical order.
        block.z_proj = torch.nn.Linear(2, 2)
        block.a_proj = torch.nn.Linear(2, 2)
        block.proj_alias = block.z_proj
    reference.lm_head = torch.nn.Linear(2, 4)
    reference.config = SimpleNamespace(model_type="exclude_order")
    reference.hf_device_map = {"": "cpu"}
    dispatched = copy.deepcopy(reference)
    _prepare_hf_per_block(dispatched)
    config = QConfig(
        global_quant_config=QLayerConfig(weight=Int8PerTensorSpec().to_quantization_spec()),
        exclude=[
            "lm_head",
            "*z_proj",
            "*proj_alias",
            "*raw*",
            "embedding",
            "*.weight",
            "*z_proj",
            "missing",
        ],
    )
    standard_quantizer = ModelQuantizer(copy.deepcopy(config))
    hf_quantizer = ModelQuantizer(copy.deepcopy(config))
    standard_quantizer._prepare_model(reference)
    hf_quantizer._prepare_model(dispatched)
    expected = [
        "embedding",
        "layers.0.z_proj",
        "layers.0.proj_alias",
        "layers.1.z_proj",
        "layers.1.proj_alias",
        "lm_head",
        "raw",
        "layers.0.raw",
        "layers.1.raw",
    ]
    # Module aliases are separate paths, while named_parameters(recurse=False)
    # deduplicates each owner's parameter aliases. Native weights remain absent
    # even after their modules become non-native QuantLinear instances.
    assert standard_quantizer.config.exclude == expected
    assert hf_quantizer.config.exclude == expected
    for model in (reference, dispatched):
        for block in model.layers:
            assert isinstance(block.a_proj, QuantLinear)
            assert type(block.z_proj) is torch.nn.Linear
            assert block.proj_alias is block.z_proj


def test_model_quantizer_import_without_accelerate():
    # A fresh interpreter avoids imports and dependency probes cached by other tests.
    script = textwrap.dedent(
        """
        import sys

        sys.modules["accelerate"] = None
        from quark.torch import ModelQuantizer

        assert callable(ModelQuantizer)
        assert "quark.torch.utils.hf_per_block" not in sys.modules
        try:
            from quark.torch.utils.hf_per_block import _prepare_hf_per_block
        except ImportError as error:
            assert "HF per-block quantization requires Accelerate" in str(error), str(error)
            assert "pip install accelerate" in str(error), str(error)
        else:
            raise AssertionError("HF per-block import must explain the missing dependency")
        assert sys.modules["accelerate"] is None
        assert not any(name.startswith("accelerate.") for name in sys.modules)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_nested_operations_keep_names_and_replace_nondecoder_modules():
    model = torch.nn.Module()
    model.config = {}
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList(
        [torch.nn.Sequential(torch.nn.Linear(4, 4)), torch.nn.Sequential(torch.nn.Linear(4, 4))]
    )
    model.model.embed_tokens = torch.nn.Linear(4, 4)
    model.lm_head = torch.nn.Linear(4, 4)
    model.hf_device_map = {"": "cpu"}
    cpu_offload(model, execution_device=torch.device("cpu"))
    adapter = _prepare_hf_per_block(model)
    visited = []
    replacements = {}

    def replace(view):
        for name, module in list(view.named_modules()):
            if not isinstance(module, torch.nn.Linear):
                continue
            visited.append(name)
            replacement = torch.nn.Linear(4, 4, bias=False)
            replacement.weight = torch.nn.Parameter(torch.eye(4))
            parent, _, leaf = name.rpartition(".")
            view.get_submodule(parent).add_module(leaf, replacement)
            replacements[name] = replacement

    adapter.apply(replace)
    assert visited == ["model.layers.0.0", "model.layers.1.0", "model.embed_tokens", "lm_head"]
    for name, replacement in replacements.items():
        assert model.get_submodule(name) is replacement
    for block in model.model.layers:
        torch.testing.assert_close(block(torch.ones(1, 4)), torch.ones(1, 4))
        assert block[0].weight.is_meta
    torch.testing.assert_close(model.model.embed_tokens(torch.ones(1, 4)), torch.ones(1, 4))
    torch.testing.assert_close(model.lm_head(torch.ones(1, 4)), torch.ones(1, 4))


def test_hf_loader_backing_is_released_after_hook_replacement(tiny_model):
    from accelerate.hooks import SequentialHook
    from accelerate.utils import OffloadedWeightsLoader

    block = tiny_model.layers[0]
    inputs = torch.ones(1, 4)
    expected = block(inputs)
    cpu_offload(tiny_model, execution_device=torch.device("cpu"), offload_buffers=True)
    hook = block._hf_hook
    loader = OffloadedWeightsLoader(state_dict={name: hook.weights_map[name] for name in block.state_dict()})
    hook.weights_map = loader
    block._hf_hook = SequentialHook(hook)
    adapter = _prepare_hf_per_block(tiny_model)
    adapter.apply(lambda view: None)
    assert not loader.state_dict
    assert not loader.all_keys
    torch.testing.assert_close(block(inputs), expected)
    assert block.weight.is_meta


@pytest.mark.parametrize("replace_with_none", [False, True])
def test_nondecoder_module_removal_reaches_original_model(replace_with_none):
    model = torch.nn.Module()
    model.config = {}
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    model.model.embed_tokens = torch.nn.Linear(4, 4)
    model.lm_head = torch.nn.Linear(4, 4)
    model.hf_device_map = {"": "cpu"}
    decoder = model.model.layers
    adapter = _prepare_hf_per_block(model)
    removed = []

    def remove(view):
        for path in ("model.embed_tokens", "lm_head"):
            parent, _, name = path.rpartition(".")
            owner = view.get_submodule(parent)
            if hasattr(owner, name):
                if replace_with_none:
                    owner.add_module(name, None)
                else:
                    delattr(owner, name)
                removed.append(path)

    adapter.apply(remove)
    assert removed == ["model.embed_tokens", "lm_head"]
    assert model.model.layers is decoder
    for owner, name in ((model.model, "embed_tokens"), (model, "lm_head")):
        if replace_with_none:
            assert getattr(owner, name) is None
        else:
            assert not hasattr(owner, name)


@pytest.mark.parametrize("exclude_lm_head", [False, True])
def test_offloaded_nondecoder_module_is_rejected_before_any_block_is_loaded(monkeypatch, exclude_lm_head):
    from torch.utils.data import DataLoader

    model = torch.nn.Module()
    model.config = {}
    model.layers = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(4, 4))])
    model.lm_head = torch.nn.Linear(4, 4)
    model.hf_device_map = {"": "cpu"}
    cpu_offload(model, execution_device=torch.device("cpu"))
    spec = Int8PerTensorSpec().to_quantization_spec()
    config = QConfig(
        global_quant_config=QLayerConfig(input_tensors=spec, weight=spec),
        exclude=["lm_head"] if exclude_lm_head else [],
    )
    config.quant_flow = QuantFlow.per_block

    def preprocessing(model):
        raise RuntimeError("preprocessing reached")

    monkeypatch.setattr("quark.torch.utils.llm.preprocess_for_quantization", preprocessing)
    # Preprocessing loads every offloaded block, so the check must precede it.
    expected = "preprocessing reached" if exclude_lm_head else "outside the decoder to be resident: lm_head"
    with pytest.raises((RuntimeError, ValueError), match=expected):
        ModelQuantizer(config, multi_device=True).quantize_model(model, DataLoader(torch.ones(2, 4), batch_size=2))


def test_state_dict_recovers_offloaded_nondecoder_weights():
    model = torch.nn.Module()
    model.config = {}
    model.embed = torch.nn.Embedding(4, 4)
    model.layers = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(4, 4))])
    model.norm = torch.nn.LayerNorm(4)
    model.lm_head = torch.nn.Linear(4, 4)
    # A single-value device map is not covered by the multi-device export fallback.
    model.hf_device_map = {"": "cpu"}
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    cpu_offload(model, execution_device=torch.device("cpu"))
    adapter = _prepare_hf_per_block(model)
    adapter.apply(lambda view: None)
    assert model.lm_head.weight.is_meta
    state_dict = adapter.state_dict()
    assert state_dict.keys() == expected.keys()
    for name, tensor in state_dict.items():
        assert not tensor.is_meta, name
        torch.testing.assert_close(tensor, expected[name])
    # Recovery only reads the CPU backing: the modules stay offloaded.
    assert model.lm_head.weight.is_meta
    assert model.layers[0][0].weight.is_meta


def test_offloaded_block_without_cpu_backing_reports_early_preprocessing(tiny_model):
    cpu_offload(tiny_model, execution_device=torch.device("cpu"))
    # Preprocessing outside quantize_model adds modules that Accelerate cannot back.
    tiny_model.layers[0].add_module("expert", torch.nn.Linear(4, 4, device="meta"))
    adapter = _prepare_hf_per_block(tiny_model)
    with pytest.raises(ValueError, match="do not call preprocess_for_quantization before quantize_model"):
        adapter.apply(lambda view: None)


class _StreamingRows(torch.utils.data.IterableDataset):
    def __iter__(self):
        return iter(torch.ones(3, 4))


@pytest.mark.parametrize(
    ("batch_size", "rows", "warn"),
    [(1, 3, True), (2, 3, False), (1, 1, False), (1, None, True)],
)
def test_quantize_model_prepares_hf_state_before_preprocessing(tiny_model, monkeypatch, batch_size, rows, warn):
    from torch.utils.data import DataLoader

    from quark.torch.quantization import api

    cpu_offload(tiny_model, execution_device=torch.device("cpu"))
    spec = Int8PerTensorSpec().to_quantization_spec()
    config = QConfig(global_quant_config=QLayerConfig(input_tensors=spec, weight=spec))
    config.quant_flow = QuantFlow.per_block
    # A streaming dataset has no length; the warning must not prevent calibration.
    dataset = _StreamingRows() if rows is None else torch.ones(rows, 4)
    dataloader = DataLoader(dataset, batch_size=batch_size)
    warning = Mock()
    monkeypatch.setattr(api.logger, "warning", warning)

    def preprocessing(model):
        assert model is tiny_model
        assert hasattr(model, "_quark_hf_per_block")
        raise RuntimeError("preprocessing reached after internal preparation")

    monkeypatch.setattr("quark.torch.utils.llm.preprocess_for_quantization", preprocessing)
    with pytest.raises(RuntimeError, match="preprocessing reached after internal preparation"):
        ModelQuantizer(config, multi_device=True).quantize_model(tiny_model, dataloader)
    assert warning.call_count == int(warn)
    if warn:
        expected = "one full model forward per batch" if rows is None else f"{len(dataloader)} full model forwards"
        assert warning.call_args.args[1] == expected


def _per_block_config():
    spec = Int8PerTensorSpec().to_quantization_spec()
    config = QConfig(global_quant_config=QLayerConfig(input_tensors=spec, weight=spec))
    config.quant_flow = QuantFlow.per_block
    return config


@pytest.mark.parametrize("requires", [True, False])
def test_quantize_model_follows_requires_hf_per_block(tiny_model, monkeypatch, requires):
    from torch.utils.data import DataLoader

    from quark.torch.quantization import api

    # The one predicate decides whether HF block state is prepared; nothing else inspects the model.
    monkeypatch.setattr("quark.torch.utils.llm.model_preparation.requires_hf_per_block", lambda model: requires)
    monkeypatch.setattr(api, "_prepare_hf_per_block", Mock(side_effect=RuntimeError("HF state prepared")))
    monkeypatch.setattr("quark.torch.utils.llm.preprocess_for_quantization", Mock())
    monkeypatch.setattr(ModelQuantizer, "_prepare_model", Mock(side_effect=RuntimeError("model preparation reached")))
    expected = "HF state prepared" if requires else "model preparation reached"
    with pytest.raises(RuntimeError, match=expected):
        ModelQuantizer(_per_block_config(), multi_device=True).quantize_model(
            tiny_model, DataLoader(torch.ones(2, 4), batch_size=2)
        )


@pytest.mark.parametrize("already_preprocessed", [False, True])
def test_quantize_model_preprocesses_a_single_device_per_block_model_once(
    tiny_model, monkeypatch, already_preprocessed
):
    from torch.utils.data import DataLoader

    preprocessing = Mock()
    monkeypatch.setattr("quark.torch.utils.llm.model_preparation.requires_hf_per_block", lambda model: False)
    monkeypatch.setattr("quark.torch.utils.llm.preprocess_for_quantization", preprocessing)
    monkeypatch.setattr(ModelQuantizer, "_prepare_model", Mock(side_effect=RuntimeError("model preparation reached")))
    if already_preprocessed:
        preprocess_for_quantization(tiny_model)
    with pytest.raises(RuntimeError, match="model preparation reached"):
        ModelQuantizer(_per_block_config(), multi_device=True).quantize_model(
            tiny_model, DataLoader(torch.ones(2, 4), batch_size=2)
        )
    # The CLI leaves per_block preprocessing to quantize_model; callers that already ran it are not repeated.
    assert preprocessing.call_count == int(not already_preprocessed)


def test_quantize_model_splits_the_fused_experts_of_a_single_device_per_block_model(monkeypatch):
    from torch.utils.data import DataLoader

    # A real MoE model: its fused experts only become per-expert nn.Linear through preprocessing.
    model = native_m3_model(native_m3_config())
    assert not any("experts.0.gate_proj" in name for name, _ in model.named_parameters())
    monkeypatch.setattr("quark.torch.utils.llm.model_preparation.requires_hf_per_block", lambda model: False)
    monkeypatch.setattr(ModelQuantizer, "_prepare_model", Mock(side_effect=RuntimeError("model preparation reached")))
    with pytest.raises(RuntimeError, match="model preparation reached"):
        ModelQuantizer(_per_block_config(), multi_device=True).quantize_model(
            model, DataLoader(torch.ones(2, 4), batch_size=2)
        )
    assert any("experts.0.gate_proj" in name for name, _ in model.named_parameters())


@pytest.mark.parametrize("offload", [False, True], ids=["single-device", "cpu-offload"])
def test_prequantized_routing_runs_after_per_block_preprocessing(monkeypatch, offload):
    from torch.utils.data import DataLoader

    from quark.torch.quantization import api

    model = native_m3_model(native_m3_config())
    if offload:
        cpu_offload(model, execution_device=torch.device("cpu"))
        model.hf_device_map = {"": "cpu"}
    config = native_m3_quant_config(model)
    config.quant_flow = QuantFlow.per_block
    seen = []

    def routing(config, model):
        # Routing matches layers by ``nn.Linear`` name, so the fused experts have to be split by now.
        seen.append(any("experts.0.gate_proj" in name for name, _ in model.named_parameters()))

    monkeypatch.setattr(api, "apply_prequantized_routing", routing)
    monkeypatch.setattr(ModelQuantizer, "_prepare_model", Mock(side_effect=RuntimeError("model preparation reached")))
    with pytest.raises(RuntimeError, match="model preparation reached"):
        ModelQuantizer(config, multi_device=True).quantize_model(model, DataLoader(torch.ones(2, 4), batch_size=2))
    assert seen == [True]


def test_quantize_model_does_not_preprocess_the_other_flows(tiny_model, monkeypatch):
    from torch.utils.data import DataLoader

    preprocessing = Mock()
    monkeypatch.setattr("quark.torch.utils.llm.preprocess_for_quantization", preprocessing)
    monkeypatch.setattr(ModelQuantizer, "_prepare_model", Mock(side_effect=RuntimeError("model preparation reached")))
    config = _per_block_config()
    config.quant_flow = QuantFlow.standard
    with pytest.raises(RuntimeError, match="model preparation reached"):
        ModelQuantizer(config, multi_device=True).quantize_model(tiny_model, DataLoader(torch.ones(2, 4), batch_size=2))
    preprocessing.assert_not_called()


def test_only_multi_device_or_offloaded_models_require_hf_state(tiny_model):
    from quark.torch.utils.hf_per_block import _requires_hf_per_block

    # Single-device maps keep the lazy-loader path, including CPU maps calibrated on GPU.
    assert not _requires_hf_per_block(torch.nn.Linear(4, 4))
    assert not _requires_hf_per_block(tiny_model)
    tiny_model.hf_device_map = {"": 0}
    assert not _requires_hf_per_block(tiny_model)
    tiny_model.hf_device_map = {"layers.0": 0, "": "cpu"}
    assert _requires_hf_per_block(tiny_model)
    tiny_model.hf_device_map = {"": "cpu"}
    cpu_offload(tiny_model, execution_device=torch.device("cpu"))
    assert _requires_hf_per_block(tiny_model)


@require_torch_cuda
def test_offloaded_observer_inputs_reuse_cpu_backing(tiny_model):
    # MX diffs observers retain their input as ``last_x``. A weight observation
    # must not keep the materialized GPU weight alive after the block unloads.
    block = tiny_model.layers[0]
    probe = torch.nn.Module()
    block.add_module("probe", probe)
    cpu_offload(tiny_model, execution_device=torch.device(torch_device))
    adapter = _prepare_hf_per_block(tiny_model)
    adapter.apply(lambda view: None)
    hook = block._hf_hook
    with adapter.materialize("layers.0"):
        probe.last_x = block.weight.detach().reshape(-1)
    assert probe.last_x.device.type == "cpu"
    assert probe.last_x.data_ptr() == hook.weights_map["weight"].data_ptr()
    assert probe.last_x.shape == (16,)
    # State-only operations stage the observation and restore the CPU original.
    with adapter._quantization_state("layers.0"):
        assert probe.last_x.device.type == "cuda"
        torch.testing.assert_close(probe.last_x.cpu(), hook.weights_map["weight"].reshape(-1))
    assert probe.last_x.data_ptr() == hook.weights_map["weight"].data_ptr()
    # A forward stages the observation as a view of the materialized weight.
    with adapter.materialize("layers.0"):
        assert probe.last_x.data_ptr() == block.weight.data_ptr()
    block(torch.ones(1, 4))
    assert probe.last_x.data_ptr() == hook.weights_map["weight"].data_ptr()
    # Activation observations have no backing weight and are copied to CPU.
    with adapter._quantization_state("layers.0"):
        probe.last_x = torch.ones(3, device=torch_device)
    assert probe.last_x.device.type == "cpu"
    assert not hook.staged_inputs
