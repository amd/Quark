#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
The multi-token prediction (MTP) layer in a GGUF export: for a GGUF configuration, ``quantize_model`` adds the
``mtp.*`` tensors that ``transformers`` does not load to the model, which is then quantized and written with the extra
block ``blk.<num_hidden_layers>`` like llama.cpp.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from quark.common.utils.import_utils import is_gguf_available_and_minimum_version
from quark.common.utils.testing_utils import torch_device
from quark.torch import LLMTemplate, ModelQuantizer, export_gguf
from quark.torch.kernel.hw_emulation.gguf_formats import get_gguf_format
from quark.torch.utils.llm import preprocess_for_quantization

# The GGUF writers need `gguf` when their classes are defined, so without it the module is skipped before importing them.
if not is_gguf_available_and_minimum_version():
    pytest.skip("gguf is not installed", allow_module_level=True)

import gguf  # noqa: E402

from quark.torch.export.gguf_export import mtp  # noqa: E402
from quark.torch.export.gguf_export.config_driven_model_writer import ConfigDrivenModelWriter  # noqa: E402

transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

TEST_DIRECTORY = Path(__file__).resolve().parent
ARCHITECTURES_DIRECTORY = TEST_DIRECTORY.parents[1] / "examples/torch/language_modeling/llm_ptq/gguf/architectures"
VOCAB_SIZE = 64
HIDDEN_SIZE = 256  # a multiple of 256, the block size of Q4_K
NUM_LAYERS = 2
MTP_BLOCK = f"blk.{NUM_LAYERS}"
ATTENTION = "mtp.layers.0.self_attn"
MLP = "mtp.layers.0.mlp"


def _require_qwen35() -> None:
    if not hasattr(transformers, "Qwen3_5MoeForCausalLM"):
        pytest.skip("the installed transformers has no Qwen3.5")


def _require_qwen35_gguf() -> None:
    """Called right before a GGUF export, so the loading above it is tested with any ``gguf`` package."""
    if not hasattr(gguf.MODEL_TENSOR, "SSM_BETA_ALPHA_CAT"):
        pytest.skip("the installed gguf has no SSM_BETA_ALPHA_CAT, the merged tensor of Qwen3.5")


def _qwen35_model(moe: bool = False) -> torch.nn.Module:
    """A random Qwen3.5 (MoE: four experts) with a linear and a full attention layer."""
    # Seeded without changing the random state of the tests that run after this one.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        options = {
            "vocab_size": VOCAB_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "num_hidden_layers": NUM_LAYERS,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "tie_word_embeddings": False,
            "mtp_num_hidden_layers": 1,
        }
        if moe:
            sizes = {"moe_intermediate_size": HIDDEN_SIZE, "shared_expert_intermediate_size": HIDDEN_SIZE}
            config = transformers.Qwen3_5MoeTextConfig(**options, **sizes, num_experts=4, num_experts_per_tok=2)
            return transformers.Qwen3_5MoeForCausalLM(config).eval()
        return transformers.Qwen3_5ForCausalLM(
            transformers.Qwen3_5TextConfig(**options, intermediate_size=HIDDEN_SIZE)
        ).eval()


def _mtp_tensors(model: torch.nn.Module, seed: int = 1) -> dict[str, torch.Tensor]:
    """Random ``mtp.*`` tensors of a checkpoint of ``model``: its full-attention layer, ``fc`` and the norms."""
    generator = torch.Generator().manual_seed(seed)
    layer = model.model.layers[NUM_LAYERS - 1].state_dict()
    tensors = {
        f"mtp.layers.0.{name}": torch.randn(tensor.shape, generator=generator).to(torch.bfloat16)
        for name, tensor in layer.items()
    }
    hidden = HIDDEN_SIZE
    tensors["mtp.fc.weight"] = torch.randn(hidden, 2 * hidden, generator=generator).to(torch.bfloat16)
    for name in ("norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"):
        tensors[f"mtp.{name}.weight"] = torch.randn(hidden, generator=generator).to(torch.bfloat16)
    return tensors


def _save_checkpoint(directory: Path, tensors: dict[str, torch.Tensor]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    safetensors_torch.save_file(
        {name: tensor.contiguous() for name, tensor in tensors.items()}, str(directory / "model.safetensors")
    )
    return directory


def _quantize(model: torch.nn.Module, scheme: str, exclude: list[str]) -> torch.nn.Module:
    template = LLMTemplate.get("qwen3_5_moe" if hasattr(model.config, "num_experts") else "qwen3_5")
    return ModelQuantizer(template.get_config(scheme=scheme, exclude_layers=exclude)).quantize_model(model)


def _export(model: torch.nn.Module, output: Path, architecture: str = "qwen35") -> dict[str, Any]:
    """Export to GGUF without a vocabulary and read the tensors back by name."""
    with patch.object(ConfigDrivenModelWriter, "set_vocab", lambda self: None):
        export_gguf(
            model,
            output_dir=output,
            model_type=architecture,
            tokenizer_path=output,
            architecture_config=ARCHITECTURES_DIRECTORY / f"{architecture}.json",
        )
    return {tensor.name: tensor for tensor in gguf.GGUFReader(str(output / f"{architecture}.gguf")).tensors}


def _encoded(format_name: str, weight: torch.Tensor) -> np.ndarray:
    return get_gguf_format(format_name).quantize(weight.to(torch.float32).to(torch_device), None).cpu().numpy()


def test_the_checkpoint_reading(tmp_path: Path) -> None:
    """Verify which ``mtp.*`` tensors and shards are read, and the errors of a checkpoint or model it cannot load."""
    single = _save_checkpoint(tmp_path / "single", {"mtp.a": torch.ones(2), "model.b": torch.zeros(2)})
    assert set(mtp._read_tensors(single, "mtp.", None, torch.device("cpu"))) == {"mtp.a"}
    # Only the shards that the index lists for the tensors are read: the other one need not exist.
    sharded = _save_checkpoint(tmp_path / "sharded", {"mtp.a": torch.ones(2)})
    (sharded / "model.safetensors").rename(sharded / "model-2.safetensors")
    weight_map = {"model.b": "model-1.safetensors", "mtp.a": "model-2.safetensors"}
    (sharded / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    assert set(mtp._read_tensors(sharded, "mtp.", None, torch.device("cpu"))) == {"mtp.a"}
    (sharded / "model-2.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="model-2.safetensors"):
        mtp._read_tensors(sharded, "mtp.", None, torch.device("cpu"))

    _require_qwen35()
    model = _qwen35_model()
    model.config._name_or_path = str(tmp_path)  # no `mtp.*` tensors, e.g. saved after transformers dropped them
    assert mtp._load_mtp_layer(model) is False
    model.config._name_or_path, model.hf_quantizer = str(single), SimpleNamespace()
    with pytest.raises(NotImplementedError, match="SimpleNamespace"):
        mtp._load_mtp_layer(model)


def test_the_mtp_layer_is_loaded_only_for_a_gguf_configuration_that_keeps_it(tmp_path: Path) -> None:
    """Verify that the MTP layer is not loaded for a non-GGUF configuration, an excluded ``mtp.*`` or twice."""
    _require_qwen35()
    model = _qwen35_model()
    model.config._name_or_path = str(_save_checkpoint(tmp_path / "checkpoint", _mtp_tensors(model)))
    template = LLMTemplate.get("qwen3_5")
    mtp.load_dropped_mtp_layer(model, template.get_config(scheme="int4_wo_128", exclude_layers=["lm_head"]))
    mtp.load_dropped_mtp_layer(model, template.get_config(scheme="gguf_q4_k"))  # the template excludes `mtp.*`
    mtp.load_dropped_mtp_layer(torch.nn.Linear(2, 2), template.get_config(scheme="gguf_q4_k"))
    model.config.mtp_num_hidden_layers = 0  # configured without the layer, although the checkpoint has it
    mtp.load_dropped_mtp_layer(model, template.get_config(scheme="gguf_q4_k", exclude_layers=["lm_head"]))
    model.config.mtp_num_hidden_layers = 1
    assert not hasattr(model, "mtp")
    configuration = template.get_config(scheme="gguf_q4_k", exclude_layers=["lm_head"])
    mtp.load_dropped_mtp_layer(model, configuration)
    layer = model.mtp
    mtp.load_dropped_mtp_layer(model, configuration)
    assert model.mtp is layer


@pytest.mark.parametrize("change", ["reuse", "assign", "append"])
def test_a_reused_configuration_keeps_or_takes_the_mtp_exclusion(tmp_path: Path, change: str) -> None:
    """Verify that a reused config keeps an excluded ``mtp.*`` that preparing dropped, and takes a newly set ``exclude``."""
    _require_qwen35()
    checkpoint = str(_save_checkpoint(tmp_path / "checkpoint", _mtp_tensors(_qwen35_model())))
    first, second = (["lm_head"], ["lm_head", "mtp.*"]) if change == "append" else (["lm_head", "mtp.*"], ["lm_head"])
    configuration = LLMTemplate.get("qwen3_5").get_config(scheme="gguf_q4_0", exclude_layers=first)
    for run in range(2):
        if run == 1 and change == "assign":
            configuration.exclude = list(second)
        if run == 1 and change == "append":
            configuration.exclude.append("mtp.*")
        model = _qwen35_model()
        model.config._name_or_path = checkpoint
        model = ModelQuantizer(configuration).quantize_model(model.to(torch_device))
        excluded = first if run == 0 or change == "reuse" else second
        assert hasattr(model, "mtp") == ("mtp.*" not in excluded)


def test_an_excluded_projection_leaves_the_rest_of_the_mtp_layer_quantized(tmp_path: Path) -> None:
    """Verify that excluding one MTP projection (or a pattern matching one) keeps the layer and only that projection float."""
    _require_qwen35()
    checkpoint = str(_save_checkpoint(tmp_path / "checkpoint", _mtp_tensors(_qwen35_model())))
    for exclude in (["lm_head", "mtp.fc"], ["lm_head", "*fc"]):
        model = _qwen35_model()
        model.config._name_or_path = checkpoint
        model = _quantize(model.to(torch_device), "gguf_q4_0", exclude)
        assert type(model.mtp.fc) is torch.nn.Linear
        assert type(model.mtp.layers[0].self_attn.q_proj).__name__ == "QuantLinear"


def test_the_mtp_layer_is_quantized_and_written_like_the_decoder_layers(tmp_path: Path) -> None:
    """Verify the extra block of a Q4_K export, an excluded MTP layer, and the commit a Hugging Face model is read at."""
    _require_qwen35()
    model = _qwen35_model()
    tensors = _mtp_tensors(model)
    model.config._name_or_path = str(_save_checkpoint(tmp_path / "checkpoint", tensors))

    quantized = _quantize(model.to(torch_device), "gguf_q4_k", ["lm_head"])
    assert type(quantized.mtp.layers[0].self_attn.q_proj).__name__ == "QuantLinear"

    # A Hugging Face model is read at the commit it was loaded from.
    revisions = []

    def cached_file(path: str, file_name: str, revision: str | None = None, **options: Any) -> str | None:
        revisions.append(revision)
        local_file = tmp_path / "checkpoint" / file_name
        return str(local_file) if local_file.is_file() else None

    model = _qwen35_model()
    model.config._name_or_path, model.config._commit_hash = "org/model", "0123abcd"
    with patch.object(mtp, "cached_file", cached_file):
        mtp._load_mtp_layer(model)
    assert revisions and set(revisions) == {"0123abcd"}

    # Excluded: not loaded, so the file has no MTP block and does not announce one (checked below).
    excluded = _quantize(_qwen35_model().to(torch_device), "gguf_q4_0", ["lm_head", "mtp.*"])
    assert not hasattr(excluded, "mtp")

    _require_qwen35_gguf()
    written = _export(quantized, tmp_path / "q4_k")

    weights = {"nextn.eh_proj": "mtp.fc", "attn_q": f"{ATTENTION}.q_proj", "attn_k": f"{ATTENTION}.k_proj"}
    weights |= {"attn_v": f"{ATTENTION}.v_proj", "attn_output": f"{ATTENTION}.o_proj"}
    weights |= {"ffn_gate": f"{MLP}.gate_proj", "ffn_up": f"{MLP}.up_proj", "ffn_down": f"{MLP}.down_proj"}
    norms = {"nextn.enorm": "mtp.pre_fc_norm_embedding", "nextn.hnorm": "mtp.pre_fc_norm_hidden"}
    norms |= {"nextn.shared_head_norm": "mtp.norm", "attn_norm": "mtp.layers.0.input_layernorm"}
    norms |= {"post_attention_norm": "mtp.layers.0.post_attention_layernorm"}
    norms |= {"attn_q_norm": f"{ATTENTION}.q_norm", "attn_k_norm": f"{ATTENTION}.k_norm"}
    assert {name for name in written if name.startswith(MTP_BLOCK)} == {
        f"{MTP_BLOCK}.{name}.weight" for name in {*weights, *norms}
    }
    for gguf_name, name in weights.items():
        assert np.array_equal(
            written[f"{MTP_BLOCK}.{gguf_name}.weight"].data, _encoded("q4_k", tensors[f"{name}.weight"])
        )
    for gguf_name, name in norms.items():  # zero-centred: llama.cpp adds 1
        expected = (tensors[f"{name}.weight"].float() + 1).numpy()
        assert np.array_equal(written[f"{MTP_BLOCK}.{gguf_name}.weight"].data, expected), gguf_name
    fields = {
        key: field.contents() for key, field in gguf.GGUFReader(str(tmp_path / "q4_k/qwen35.gguf")).fields.items()
    }
    assert fields["qwen35.block_count"] == NUM_LAYERS + 1 and fields["qwen35.nextn_predict_layers"] == 1

    written = _export(excluded, tmp_path / "excluded")
    assert not any(name.startswith(MTP_BLOCK) for name in written)
    fields = gguf.GGUFReader(str(tmp_path / "excluded/qwen35.gguf")).fields
    assert fields["qwen35.block_count"].contents() == NUM_LAYERS and "qwen35.nextn_predict_layers" not in fields


def test_the_experts_stored_one_by_one_are_fused_and_quantized_like_the_decoder_ones(tmp_path: Path) -> None:
    """Verify an MoE MTP layer from per-expert tensors: fused like ``transformers`` does, each expert encoded."""
    _require_qwen35()
    model = _qwen35_model(moe=True)
    tensors = _mtp_tensors(model)
    gate_up, down = tensors.pop(f"{MLP}.experts.gate_up_proj"), tensors.pop(f"{MLP}.experts.down_proj")
    for expert in range(gate_up.shape[0]):
        gate, up = gate_up[expert].chunk(2)
        tensors |= {f"{MLP}.experts.{expert}.gate_proj.weight": gate, f"{MLP}.experts.{expert}.up_proj.weight": up}
        tensors[f"{MLP}.experts.{expert}.down_proj.weight"] = down[expert]
    model.config._name_or_path = str(_save_checkpoint(tmp_path / "checkpoint", tensors))

    quantized = _quantize(model.to(torch_device), "gguf_q4_0", ["lm_head"])
    assert type(quantized.mtp.layers[0].mlp.experts) is type(quantized.model.layers[1].mlp.experts)

    _require_qwen35_gguf()
    written = _export(quantized, tmp_path / "out", "qwen35moe")

    for name, experts in (("ffn_gate_exps", gate_up[:, :HIDDEN_SIZE]), ("ffn_up_exps", gate_up[:, HIDDEN_SIZE:])):
        expected = np.stack([_encoded("q4_0", expert) for expert in experts.unbind(0)])
        assert np.array_equal(written[f"{MTP_BLOCK}.{name}.weight"].data, expected), name
    assert written[f"{MTP_BLOCK}.ffn_down_exps.weight"].tensor_type == gguf.GGMLQuantizationType.Q4_0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 checkpoints are loaded on an accelerator")
@pytest.mark.parametrize(
    "moe, keep_prequantized_layers, preprocess",
    [(True, True, True), (True, False, True), (True, True, False), (False, False, False)],
)
def test_the_mtp_layer_of_an_fp8_model_gets_the_modules_of_the_decoder_layers(
    tmp_path: Path, moe: bool, keep_prequantized_layers: bool, preprocess: bool
) -> None:
    """
    Verify that the MTP layer of an FP8 model gets, per role, the module class, weight dtype and qspec of the decoder,
    also when the user preprocessed the model (experts split) before ``quantize_model``.
    """
    _require_qwen35()
    _qwen35_model(moe).to(torch.bfloat16).save_pretrained(tmp_path / "bf16")

    def load() -> torch.nn.Module:
        # Like the real checkpoints, the MTP projection stays in bfloat16.
        config = transformers.FineGrainedFP8Config(
            weight_block_size=(128, 128), modules_to_not_convert=["lm_head", "mtp.fc"]
        )
        return transformers.AutoModelForCausalLM.from_pretrained(
            tmp_path / "bf16", quantization_config=config, device_map=torch_device
        )

    # The MTP tensors of an FP8 checkpoint: the FP8 layer, with the experts stored one by one with their scales.
    model = load()
    tensors = {f"mtp.layers.0.{name}": tensor.cpu() for name, tensor in model.model.layers[1].state_dict().items()}
    for suffix in ("_scale_inv", "") if moe else ():
        gate_up = tensors.pop(f"{MLP}.experts.gate_up_proj{suffix}")
        down = tensors.pop(f"{MLP}.experts.down_proj{suffix}")
        for expert in range(gate_up.shape[0]):
            gate, up = gate_up[expert].chunk(2)
            tensors[f"{MLP}.experts.{expert}.gate_proj.weight{suffix}"] = gate
            tensors[f"{MLP}.experts.{expert}.up_proj.weight{suffix}"] = up
            tensors[f"{MLP}.experts.{expert}.down_proj.weight{suffix}"] = down[expert]
    tensors |= {name: tensor for name, tensor in _mtp_tensors(model).items() if not name.startswith("mtp.layers.")}
    checkpoint = _save_checkpoint(tmp_path / "checkpoint", tensors)

    model = load()
    model.config._name_or_path = str(checkpoint)
    if preprocess:
        preprocess_for_quantization(model)
    template = LLMTemplate.get("qwen3_5_moe" if moe else "qwen3_5")
    configuration = template.get_config(scheme="gguf_q4_k", exclude_layers=["lm_head"])
    configuration.keep_prequantized_layers = keep_prequantized_layers
    model = ModelQuantizer(configuration).quantize_model(model)

    def describe(module: torch.nn.Module) -> tuple[Any, ...]:
        weight, qspec = getattr(module, "weight", None), getattr(module, "weight_qspec", None)
        return type(module), getattr(weight, "dtype", None), getattr(module, "is_prequantized", None), str(qspec)

    decoder_modules = dict(model.model.layers[1].named_modules())
    mtp_modules = dict(model.mtp.layers[0].named_modules())
    assert decoder_modules.keys() == mtp_modules.keys()
    for role, module in decoder_modules.items():
        assert describe(mtp_modules[role]) == describe(module), role
    assert any(type(module).__name__ == "QuantLinear" for module in mtp_modules.values())

    if not moe:  # the FP8 experts, kept as they are, cannot be exported to GGUF
        _require_qwen35_gguf()
        written = _export(model, tmp_path / "out")
        assert written[f"{MTP_BLOCK}.attn_q.weight"].tensor_type == gguf.GGMLQuantizationType.Q4_K


def test_the_projections_of_qwen4exp_are_joined_and_the_hyper_connection_mixer_is_built(tmp_path: Path) -> None:
    """Verify the MTP layer of Qwen3.8-Flash-Next: ``fc_embedding`` and ``fc_hidden`` joined into ``fc``, the mixer."""
    if not hasattr(transformers, "Qwen4ExpForCausalLM"):
        pytest.skip("the installed transformers has no Qwen4Exp")
    config = json.loads((TEST_DIRECTORY / "configs/moe_model/qwen4_exp/config.json").read_text())
    model = transformers.Qwen4ExpForCausalLM(transformers.Qwen4ExpTextConfig(**config))
    hidden = config["hidden_size"]
    tensors = {f"mtp.layers.0.{name}": tensor for name, tensor in model.model.layers[1].state_dict().items()}
    tensors |= {
        f"mtp.hyper_connection_mixer.{name}": tensor
        for name, tensor in model.model.hyper_connection_mixer.state_dict().items()
    }
    tensors |= {
        "mtp.fc_embedding.weight": torch.randn(hidden, hidden),
        "mtp.fc_hidden.weight": torch.randn(hidden, hidden),
    }
    tensors |= {
        "mtp.pre_fc_norm_embedding.weight": torch.ones(hidden),
        "mtp.pre_fc_norm_hidden.weight": torch.ones(config["hc_count"] * hidden),
    }

    model.config._name_or_path = str(_save_checkpoint(tmp_path / "checkpoint", tensors))
    mtp._load_mtp_layer(model)

    joined = torch.cat([tensors["mtp.fc_embedding.weight"], tensors["mtp.fc_hidden.weight"]], dim=1)
    assert torch.equal(model.mtp.fc.weight, joined)
    assert not hasattr(model.mtp, "fc_embedding") and not hasattr(model.mtp, "fc_hidden")
    assert model.mtp.hyper_connection_mixer.block_inject_weight is None
