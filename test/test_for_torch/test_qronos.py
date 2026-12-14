import pytest
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from quark.common.utils.log import ScreenLogger
from quark.common.utils.testing_utils import require_torch_higher_or_equal, skip_if_no_gpu, slow_test, torch_device
from quark.torch import ModelQuantizer
from quark.torch.algorithm.qronos.qronos import Qronos
from quark.torch.quantization import Uint4PerChannelSpec
from quark.torch.quantization.config.config import (
    OCP_MXFP4Spec,
    QConfig,
    QLayerConfig,
    QronosConfig,
    Uint4PerGroupSpec,
)
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.utils import getattr_recursive, setattr_recursive

logger = ScreenLogger(__name__)


def get_dataloader(device=torch_device):
    seq_length = 4
    tokenized_outputs = {}
    torch.manual_seed(42)
    tokenized_outputs["input_ids"] = torch.randint(10, (1, seq_length), device=device)
    tokenized_outputs["attention_mask"] = torch.ones((1, seq_length), dtype=torch.int64, device=device)
    calib_dataloader = DataLoader(tokenized_outputs["input_ids"].to(device))
    return calib_dataloader


@require_torch_higher_or_equal("2.6")
@skip_if_no_gpu
@pytest.mark.parametrize("dtype", ["uint4", "mxfp4"])
@pytest.mark.parametrize("qscheme", ["per_group", "per_channel"])
@pytest.mark.parametrize("model_id", ["facebook/opt-125m", "HuggingFaceTB/SmolLM-135M"])
def test_qronos_basic_correctness(dtype: str, qscheme: str, model_id: str):
    n_layers = 2

    if "llama" in model_id or "SmolLM" in model_id:
        model_decoder_layers = "model.layers"
        inside_layer_modules = [
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.q_proj",
            "self_attn.o_proj",
            "mlp.up_proj",
            "mlp.gate_proj",
            "mlp.down_proj",
        ]
    else:
        model_decoder_layers = "model.decoder.layers"
        inside_layer_modules = [
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.q_proj",
            "self_attn.out_proj",
            "fc1",
            "fc2",
        ]

    if dtype == "uint4":
        if qscheme == "per_group":
            qspec = Uint4PerGroupSpec(
                scale_type="float", ch_axis=1, is_dynamic=False, group_size=32
            ).to_quantization_spec()
        elif qscheme == "per_channel":
            qspec = Uint4PerChannelSpec(
                symmetric=False, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
            ).to_quantization_spec()
    else:
        if qscheme == "per_group":
            qspec = OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec()
        else:
            pytest.skip("ocp mxfp4 not compatible with per_channel, per_tensor")

    global_quant_config = QLayerConfig(weight=qspec)

    qronos_config = QronosConfig(
        model_decoder_layers=model_decoder_layers, inside_layer_modules=inside_layer_modules, block_size=32
    )

    config = QConfig(global_quant_config=global_quant_config, algo_config=[qronos_config])
    calib_dataloader = get_dataloader(torch_device)

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto").to(torch_device)
    model = model.eval()

    # make the model smaller (2 layers instead of 16) just to speed up test.
    decoder_layers = getattr_recursive(model, model_decoder_layers)
    setattr_recursive(model, model_decoder_layers, decoder_layers[:n_layers])
    model.config.num_hidden_layers = n_layers

    logits_original = model(calib_dataloader.dataset).logits

    with torch.no_grad():
        # apply rtn
        quantizer = ModelQuantizer(config)
        model = quantizer._prepare_model(model)
        logits_rtn = model(calib_dataloader.dataset).logits

        # apply qronos
        model = quantizer._apply_advanced_quant_algo(model, calib_dataloader)
        logits_qronos = model(calib_dataloader.dataset).logits

        # ensure qronos is closer to original than RTN
        assert (logits_original - logits_rtn).abs().max().item() > (logits_original - logits_qronos).abs().max().item()


@slow_test
@require_torch_higher_or_equal("2.6")
@skip_if_no_gpu
@pytest.mark.parametrize("dtype", ["uint4", "mxfp4"])
@pytest.mark.parametrize("qscheme", ["per_group", "per_channel"])
def test_qronos_correctness(dtype: str, qscheme: str):
    model_id = "meta-llama/Llama-3.2-3B"

    if dtype == "uint4":
        if qscheme == "per_group":
            qspec = Uint4PerGroupSpec(
                scale_type="float", ch_axis=1, is_dynamic=False, group_size=128
            ).to_quantization_spec()
        elif qscheme == "per_channel":
            qspec = Uint4PerChannelSpec(
                symmetric=False, scale_type="float", round_method="half_even", ch_axis=0, is_dynamic=False
            ).to_quantization_spec()
    else:
        if qscheme == "per_group":
            qspec = OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec()
        else:
            pytest.skip("ocp mxfp4 not compatible with per_channel, per_tensor")

    global_quant_config = QLayerConfig(weight=qspec)

    qronos_config = QronosConfig(
        model_decoder_layers="model.layers",
        inside_layer_modules=[
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.q_proj",
            "self_attn.o_proj",
            "mlp.up_proj",
            "mlp.gate_proj",
            "mlp.down_proj",
        ],
    )

    config = QConfig(global_quant_config=global_quant_config, algo_config=[qronos_config])
    calib_dataloader = get_dataloader(torch_device)

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto").to(torch_device)
    model = model.eval()
    logits_original = model(calib_dataloader.dataset).logits

    with torch.no_grad():
        # apply rtn
        quantizer = ModelQuantizer(config)
        model = quantizer._prepare_model(model)
        logits_rtn = model(calib_dataloader.dataset).logits

        # apply qronos
        model = quantizer._apply_advanced_quant_algo(model, calib_dataloader)
        logits_qronos = model(calib_dataloader.dataset).logits

        # ensure qronos is closer to original than RTN
        assert (logits_original - logits_rtn).abs().max().item() > (logits_original - logits_qronos).abs().max().item()


@pytest.mark.parametrize(
    ("stage", "error_type"),
    [
        ("cholesky", torch.linalg.LinAlgError),
        ("inverse", RuntimeError),
        ("updated_cholesky", torch.linalg.LinAlgError),
        ("updated_cholesky", torch.cuda.OutOfMemoryError),
    ],
)
def test_qronos_factorization_errors_propagate(
    monkeypatch: pytest.MonkeyPatch, stage: str, error_type: type[RuntimeError]
) -> None:
    qspec = Uint4PerChannelSpec(ch_axis=0, is_dynamic=False).to_quantization_spec()
    layer = QuantLinear(4, 2, torch.device("cpu"), False, QLayerConfig(weight=qspec))
    layer.weight.data.copy_(torch.arange(8, dtype=torch.float32).reshape(2, 4) / 10)
    original_weight = layer.weight.detach().clone()
    algo = Qronos(layer)
    algo.H = 2 * torch.eye(4)
    algo.G = 3 * torch.eye(4)
    error = error_type("injected factorization failure")
    operation = "cholesky_inverse" if stage == "inverse" else "cholesky"
    target = torch if stage == "inverse" else torch.linalg
    original = getattr(target, operation)

    def fail_factorization(H, *args, **kwargs):
        if stage != "updated_cholesky" or kwargs.get("upper", False):
            raise error
        return original(H, *args, **kwargs)

    monkeypatch.setattr(target, operation, fail_factorization)
    with pytest.raises(error_type, match="injected factorization failure") as raised:
        algo.quantize(blocksize=2, alpha=0.01, beta=1e4, group_size=None, actorder=False, static_groups=True)

    assert raised.value is error
    torch.testing.assert_close(layer.weight, original_weight, rtol=0, atol=0)
