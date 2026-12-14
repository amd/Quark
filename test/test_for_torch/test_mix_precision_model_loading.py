#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Model-loading compatibility is local to mixed precision."""

from contextlib import nullcontext

import pytest

from quark.experimental.torch.mix_precision import model_loading


@pytest.mark.parametrize("load_fails", [False, True])
def test_moved_output_recorder_is_scoped_to_loading(monkeypatch, load_fails):
    import sys
    from types import ModuleType

    from transformers.utils import generic

    recorder = object()
    moved = ModuleType("transformers.utils.output_capturing")
    moved.OutputRecorder = recorder
    monkeypatch.setitem(sys.modules, moved.__name__, moved)
    monkeypatch.delattr(generic, "OutputRecorder", raising=False)

    expectation = pytest.raises(RuntimeError, match="remote model import failed") if load_fails else nullcontext()
    with expectation, model_loading._transformers_output_recorder_compatibility():
        assert generic.OutputRecorder is recorder
        if load_fails:
            raise RuntimeError("remote model import failed")
    assert not hasattr(generic, "OutputRecorder")


def test_existing_output_recorder_is_preserved(monkeypatch):
    from transformers.utils import generic

    recorder = object()
    monkeypatch.setattr(generic, "OutputRecorder", recorder, raising=False)
    with model_loading._transformers_output_recorder_compatibility():
        assert generic.OutputRecorder is recorder
    assert generic.OutputRecorder is recorder


@pytest.mark.parametrize("trust", [False, True])
@pytest.mark.parametrize("device", ["meta", "cpu"])
@pytest.mark.parametrize("load_fails", [False, True])
def test_hf_loading_preserves_trust_and_recorder_compatibility(monkeypatch, trust, device, load_fails):
    import sys
    from types import ModuleType

    from transformers.utils import generic

    from quark.experimental.torch.mix_precision.run_helpers import load_transformers_model
    from quark.experimental.torch.roofline import model as roofline_model
    from quark.torch.utils import llm

    recorder, expected_model = object(), object()
    moved = ModuleType("transformers.utils.output_capturing")
    moved.OutputRecorder = recorder

    def loader(*args, **kwargs):
        from transformers.utils.generic import OutputRecorder

        assert OutputRecorder is recorder and kwargs["trust_remote_code"] is trust
        if load_fails:
            raise RuntimeError("legacy checkpoint loading failed")
        return expected_model if device == "meta" else (expected_model, None)

    if device == "meta":
        monkeypatch.setattr(roofline_model, "load_model_skeleton", loader)
    else:
        monkeypatch.setattr(llm, "get_model", loader)
    monkeypatch.setitem(sys.modules, moved.__name__, moved)
    monkeypatch.delattr(generic, "OutputRecorder", raising=False)
    expectation = pytest.raises(RuntimeError, match="legacy checkpoint loading failed") if load_fails else nullcontext()
    with expectation:
        assert load_transformers_model("model", device_map=device, trust_remote_code=trust) is expected_model
    assert not hasattr(generic, "OutputRecorder")


@pytest.mark.parametrize(
    "error",
    [
        None,
        ImportError("custom import"),
        RuntimeError("allocation failed"),
        FileNotFoundError("missing config"),
    ],
)
@pytest.mark.parametrize("trust", [False, True])
def test_search_model_preserves_loader_failure_and_trust(monkeypatch, trust, error):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from quark.experimental.torch.mix_precision import quantizer as implementation

    model = SimpleNamespace()
    loader = MagicMock(side_effect=error, return_value=model)
    monkeypatch.setattr(implementation, "load_transformers_model", loader)
    quantizer = implementation.MixPrecisionQuantizer(implementation.MixPrecisionConfig(hf_trust_remote_code=trust))
    with pytest.raises(type(error)) if error else nullcontext() as caught:
        assert quantizer._load_search_model("model") is model
    loader.assert_called_once_with("model", device_map="meta", trust_remote_code=trust)
    assert quantizer.config.hf_trust_remote_code is trust
    assert quantizer.resolved_hf_trust_remote_code is trust
    if error:
        assert caught.value is error


@pytest.mark.parametrize("device", ["meta", "cpu"])
@pytest.mark.parametrize("remote", [False, True])
def test_hf_loading_uses_physical_config_and_restores_vllm_registration(monkeypatch, tmp_path, device, remote):
    import json

    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from quark.experimental.torch.mix_precision.run_helpers import load_transformers_model

    config = LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    source = LlamaForCausalLM(config).eval()
    source.save_pretrained(tmp_path)
    model_type = "physical_decoder" if remote else "llama"
    if remote:
        (tmp_path / "configuration_physical.py").write_text(
            "from transformers import LlamaConfig\n"
            "class PhysicalConfig(LlamaConfig):\n"
            "    model_type = 'physical_decoder'\n"
        )
        (tmp_path / "modeling_physical.py").write_text(
            "from transformers import LlamaForCausalLM\n"
            "from .configuration_physical import PhysicalConfig\n"
            "class PhysicalModel(LlamaForCausalLM):\n"
            "    config_class = PhysicalConfig\n"
        )
        raw = json.loads((tmp_path / "config.json").read_text())
        raw.update(
            model_type=model_type,
            auto_map={
                "AutoConfig": "configuration_physical.PhysicalConfig",
                "AutoModelForCausalLM": "modeling_physical.PhysicalModel",
            },
        )
        (tmp_path / "config.json").write_text(json.dumps(raw))

    class RuntimeConfig(LlamaConfig):
        __module__ = "vllm.transformers_utils.configs.execution_plan"

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.num_hidden_layers += 1  # A runtime visit is not a new physical layer.

    monkeypatch.setitem(CONFIG_MAPPING._extra_content, model_type, RuntimeConfig)
    loaded = load_transformers_model(str(tmp_path), device_map=device)
    assert len(loaded.model.layers) == config.num_hidden_layers
    assert not isinstance(loaded.config, RuntimeConfig)
    assert CONFIG_MAPPING[model_type] is RuntimeConfig
    if device == "cpu":
        inputs = torch.tensor([[1, 2, 3]])
        with torch.no_grad():
            torch.testing.assert_close(loaded(inputs).logits, source(inputs).logits)


def test_failed_hf_loading_restores_vllm_registration(monkeypatch, tmp_path):
    from transformers import LlamaConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from quark.experimental.torch.mix_precision.run_helpers import load_transformers_model

    class RuntimeConfig(LlamaConfig):
        __module__ = "vllm.transformers_utils.configs.execution_plan"

    monkeypatch.setitem(CONFIG_MAPPING._extra_content, "unavailable_decoder", RuntimeConfig)
    (tmp_path / "config.json").write_text('{"model_type": "unavailable_decoder"}')
    with pytest.raises(ValueError, match="does not recognize this architecture"):
        load_transformers_model(str(tmp_path), device_map="meta", trust_remote_code=False)
    assert CONFIG_MAPPING["unavailable_decoder"] is RuntimeConfig
