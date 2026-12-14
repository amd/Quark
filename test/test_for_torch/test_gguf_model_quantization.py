#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Model-level quantization with the llama.cpp GGUF block formats: spec, observer, calibration and freeze."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from quark.torch import ModelQuantizer, export_safetensors
from quark.torch.algorithm.imatrix import ImatrixApplyConfig
from quark.torch.algorithm.imatrix.io import save_imatrix
from quark.torch.kernel.hw_emulation.gguf_formats import get_gguf_format, list_gguf_formats
from quark.torch.quantization import GgufSpec, Int8PerTensorSpec, QConfig, QLayerConfig
from quark.torch.quantization.config.template import LLMTemplate
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.constants import GGUF_DTYPES, MODEL_LEVEL_GGUF_DTYPES, USING_NON_SCALED_QUANT
from quark.torch.quantization.inverse_quantizer import InverseWeightQuantizer
from quark.torch.quantization.nn.functional.linear import FunctionalParameterTarget
from quark.torch.quantization.nn.modules.quantize_embed import QuantEmbedding
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.observer import GgufObserver, PlaceholderObserver
from quark.torch.quantization.tensor_quantize import NonScaledFakeQuantize

IN_FEATURES = 256
OUT_FEATURES = 16


@pytest.fixture(autouse=True)
def _restore_the_random_state() -> Iterator[None]:
    """The tests seed and draw from the global random generators: restore them so that later tests are unaffected."""
    with torch.random.fork_rng():
        yield


def _calib_data() -> list[torch.Tensor]:
    return [torch.randn(8, IN_FEATURES) * torch.linspace(0.1, 3, IN_FEATURES) for _ in range(4)]


class _Linear(nn.Sequential):
    """One linear, named ``0``, with the ``device`` attribute the quantization algorithms read."""

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


def _quantize_linear(dtype: Dtype, imatrix_path: Path | None = None) -> nn.Sequential:
    """Quantize one linear to ``dtype``; with ``imatrix_path``, through ``imatrix_apply``."""
    torch.manual_seed(0)
    model = _Linear(nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False))
    config = QConfig(global_quant_config=QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec()))
    if imatrix_path is not None:
        config.algo_config = [ImatrixApplyConfig(imatrix_path=str(imatrix_path), require_all=True)]
    return ModelQuantizer(config).quantize_model(model, _calib_data())


def _imatrix_of_the_linear(tmp_path: Path, module_name: str = "0") -> tuple[Path, torch.Tensor]:
    """An imatrix file for the linear ``module_name`` (``0`` in :func:`_quantize_linear`), and its importance vector."""
    importance = torch.linspace(0.1, 3, IN_FEATURES)
    path = tmp_path / "imatrix.safetensors"
    save_imatrix(str(path), {module_name: importance})
    return path, importance


def test_gguf_dtypes_are_registered() -> None:
    assert len(GGUF_DTYPES) == len(list_gguf_formats())
    assert MODEL_LEVEL_GGUF_DTYPES == GGUF_DTYPES
    for dtype in GGUF_DTYPES:
        assert dtype in USING_NON_SCALED_QUANT
        assert dtype.to_block_size() == get_gguf_format(dtype.value.removeprefix("gguf_")).block_size
        assert dtype.to_type_size() == get_gguf_format(dtype.value.removeprefix("gguf_")).type_size


def test_gguf_spec_rejects_non_gguf_dtype() -> None:
    with pytest.raises(ValueError):
        GgufSpec(dtype=Dtype.int4)


def test_gguf_spec_to_quantization_spec() -> None:
    qspec = GgufSpec(dtype=Dtype.gguf_iq2_s).to_quantization_spec()
    assert qspec.dtype == Dtype.gguf_iq2_s
    assert qspec.group_size == 256
    assert qspec.ch_axis == -1


def test_gguf_template_schemes() -> None:
    schemes = LLMTemplate.get_supported_schemes()
    for dtype in MODEL_LEVEL_GGUF_DTYPES:
        assert dtype.value in schemes


def test_gguf_observer_is_a_placeholder_observer_without_importance() -> None:
    """
    Verify that GGUF weights get a ``GgufObserver``: like the other non-scaled formats it computes no quantization
    parameters, and calibration alone does not give it an importance vector, only ``imatrix_apply`` does.
    """
    observer = _quantize_linear(Dtype.gguf_iq2_s)[0]._weight_quantizer.observer
    assert isinstance(observer, GgufObserver)
    assert isinstance(observer, PlaceholderObserver)
    assert observer.importance is None
    assert "has_importance=False" in repr(observer)


@pytest.mark.parametrize("dtype", MODEL_LEVEL_GGUF_DTYPES)
def test_fake_quantize_matches_reference_kernel(dtype: Dtype, tmp_path: Path) -> None:
    """
    Verify that the GGUF weight quantizer equals one encode/decode round trip of the reference kernel: unweighted
    without an imatrix (for the formats that accept none), and weighted by the imatrix ``imatrix_apply`` attaches.

    :param Dtype dtype: GGUF format under test.
    """
    fmt = get_gguf_format(dtype.value.removeprefix("gguf_"))
    if not fmt.requires_importance:
        model = _quantize_linear(dtype)
        weight = model[0].weight.data
        expected = fmt.dequantize(fmt.quantize(weight)).reshape(weight.shape)
        torch.testing.assert_close(model[0]._weight_quantizer(weight), expected, rtol=0, atol=0)

    imatrix_path, importance = _imatrix_of_the_linear(tmp_path)
    model = _quantize_linear(dtype, imatrix_path)
    weight_quantizer = model[0]._weight_quantizer
    assert isinstance(weight_quantizer, NonScaledFakeQuantize)
    assert torch.equal(weight_quantizer.observer.importance, importance)
    weight = model[0].weight.data
    expected = fmt.dequantize(fmt.quantize(weight, importance)).reshape(weight.shape)
    torch.testing.assert_close(weight_quantizer(weight), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [Dtype.gguf_iq2_xxs, Dtype.gguf_iq2_xs])
def test_format_requiring_an_imatrix_is_rejected_without_one(dtype: Dtype) -> None:
    """
    Verify that ``quantize_model`` rejects a layer of IQ2_XXS / IQ2_XS without an importance matrix and names it,
    instead of failing later in the kernel. ``llama-quantize`` refuses these formats without one as well.

    :param Dtype dtype: GGUF format that requires an importance matrix.
    """
    with pytest.raises(ValueError, match="Layer '0' uses .*needs an importance matrix"):
        _quantize_linear(dtype)


@pytest.mark.parametrize("dtype", MODEL_LEVEL_GGUF_DTYPES)
def test_gguf_template_scheme_builds_the_weight_only_spec(dtype: Dtype) -> None:
    """
    Verify that ``LLMTemplate.get_config`` with a GGUF scheme gives a weight-only configuration of that format.

    :param Dtype dtype: GGUF format under test.
    """
    config = LLMTemplate.get("llama").get_config(scheme=dtype.value)
    assert config.global_quant_config.weight == GgufSpec(dtype=dtype).to_quantization_spec()
    assert config.global_quant_config.input_tensors is None
    assert config.global_quant_config.output_tensors is None


def test_in_features_not_multiple_of_block_size_is_rejected() -> None:
    config = QConfig(global_quant_config=QLayerConfig(weight=GgufSpec(dtype=Dtype.gguf_iq2_s).to_quantization_spec()))
    with pytest.raises(ValueError, match="not a multiple"):
        ModelQuantizer(config).quantize_model(nn.Sequential(nn.Linear(300, 8, bias=False)), [torch.randn(4, 300)])


def _embedding_and_linear() -> nn.Sequential:
    return nn.Sequential(nn.Embedding(8, IN_FEATURES), nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False))


class _EmbeddingAndLinear(_Linear):
    """An embedding (``0``) followed by a linear (``1``), with the ``device`` attribute the algorithms read."""

    def __init__(self) -> None:
        super().__init__(nn.Embedding(8, IN_FEATURES), nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False))


def _token_data() -> list[torch.Tensor]:
    return [torch.randint(0, 8, (4,)) for _ in range(2)]


@pytest.mark.parametrize("dtype", [Dtype.gguf_iq2_xxs, Dtype.gguf_iq2_xs])
@pytest.mark.parametrize("route", ["layer_type_quant_config", "layer_quant_config"])
def test_gguf_embedding_requiring_an_imatrix_is_rejected_before_the_transformation(dtype: Dtype, route: str) -> None:
    """
    Verify that ``quantize_model`` rejects, before any layer is replaced, a GGUF format that needs an importance matrix
    configured for an ``nn.Embedding``: like llama.cpp, Quark uses no importance matrix for embeddings.

    :param Dtype dtype: GGUF format assigned to the embedding.
    :param str route: Config field that selects the embedding, by layer type or by layer name.
    """
    embedding_config = QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec())
    if route == "layer_type_quant_config":
        config = QConfig(global_quant_config=QLayerConfig(), layer_type_quant_config={nn.Embedding: embedding_config})
    else:
        config = QConfig(global_quant_config=QLayerConfig(), layer_quant_config={"0": embedding_config})
    model = _embedding_and_linear()
    with pytest.raises(NotImplementedError, match=f"Layer '0' is an Embedding and is configured with {dtype.value}"):
        ModelQuantizer(config).quantize_model(model, _token_data())
    assert type(model[0]) is nn.Embedding


# IQ2_S, Q5_K and IQ4_XS are not idempotent, so that decoding an already quantized weight would show.
@pytest.mark.parametrize("dtype", [Dtype.gguf_iq2_s, Dtype.gguf_q5_k, Dtype.gguf_iq4_xs])
def test_gguf_embedding_is_encoded_once_and_unweighted(dtype: Dtype, tmp_path: Path) -> None:
    """
    Verify that an embedding takes a GGUF format that needs no importance matrix, like llama.cpp's ``token_embd``: with
    ``imatrix_apply`` it stays unweighted while the linear is weighted, and its lookup decodes one encode of its float
    weight, which ``freeze`` keeps.

    :param Dtype dtype: GGUF format assigned to the embedding.
    """
    imatrix_path, importance = _imatrix_of_the_linear(tmp_path, module_name="1")
    gguf_spec = QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec())
    config = QConfig(
        global_quant_config=QLayerConfig(weight=GgufSpec(dtype=Dtype.gguf_iq2_s).to_quantization_spec()),
        layer_type_quant_config={nn.Embedding: gguf_spec},
        algo_config=[ImatrixApplyConfig(imatrix_path=str(imatrix_path), require_all=True)],
    )
    model = ModelQuantizer(config).quantize_model(_EmbeddingAndLinear(), _token_data())
    assert isinstance(model[0], QuantEmbedding)
    assert model[0]._weight_quantizer.observer.importance is None
    assert torch.equal(model[1]._weight_quantizer.observer.importance, importance)

    gguf_format = get_gguf_format(dtype.value.removeprefix("gguf_"))
    float_weight = model[0].weight.detach().clone()
    expected_table = gguf_format.dequantize(gguf_format.quantize(float_weight)).reshape(float_weight.shape)
    tokens = torch.tensor([0, 3, 5])
    with torch.no_grad():
        torch.testing.assert_close(model[0](tokens), expected_table[tokens], rtol=0, atol=0)
        frozen = ModelQuantizer.freeze(model)
        torch.testing.assert_close(frozen[0](tokens), expected_table[tokens], rtol=0, atol=0)


class _TiedEmbeddingModel(_Linear):
    """An embedding (``0``), a linear (``1``) and an output projection (``2``) tied to the embedding, with the
    ``device`` attribute the algorithms read."""

    def __init__(self) -> None:
        super().__init__(
            nn.Embedding(OUT_FEATURES, IN_FEATURES),
            nn.Linear(IN_FEATURES, IN_FEATURES, bias=False),
            nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False),
        )
        self[2].weight = self[0].weight


# IQ2_S, Q5_K and IQ4_XS are not idempotent, so that decoding an already quantized weight would show.
@pytest.mark.parametrize("dtype", [Dtype.gguf_iq2_s, Dtype.gguf_q5_k, Dtype.gguf_iq4_xs])
def test_gguf_output_projection_tied_to_the_embedding_is_unweighted(dtype: Dtype, tmp_path: Path) -> None:
    """
    Verify that ``imatrix_apply`` leaves a GGUF output projection tied to an embedding unweighted, even when the imatrix
    has an entry for it. The GGUF file stores the shared weight once, as ``token_embd``, encoded without an imatrix like
    llama.cpp's, so the projection must compute with that encoding: the one the embedding looks up.

    :param Dtype dtype: GGUF format of the embedding and of the tied output projection.
    """
    torch.manual_seed(0)
    importance = torch.linspace(0.1, 3, IN_FEATURES)
    imatrix_path = tmp_path / "imatrix.safetensors"
    save_imatrix(str(imatrix_path), {"1": importance, "2": importance.flip(0)})
    gguf_spec = QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec())
    config = QConfig(
        global_quant_config=gguf_spec,
        layer_type_quant_config={nn.Embedding: gguf_spec},
        algo_config=[ImatrixApplyConfig(imatrix_path=str(imatrix_path), require_all=True)],
    )
    model = ModelQuantizer(config).quantize_model(_TiedEmbeddingModel(), _token_data())
    assert model[2].weight is model[0].weight
    assert torch.equal(model[1]._weight_quantizer.observer.importance, importance)
    assert model[2]._weight_quantizer.observer.importance is None

    gguf_format = get_gguf_format(dtype.value.removeprefix("gguf_"))
    float_weight = model[0].weight.detach().clone()
    token_embedding = gguf_format.dequantize(gguf_format.quantize(float_weight)).reshape(float_weight.shape)
    hidden_states = torch.randn(4, IN_FEATURES)
    with torch.no_grad():
        torch.testing.assert_close(model[0](torch.arange(OUT_FEATURES)), token_embedding, rtol=0, atol=0)
        torch.testing.assert_close(model[2](hidden_states), hidden_states @ token_embedding.T, rtol=0, atol=0)


# IQ2_XS needs an importance matrix (it fails without one), Q5_K would silently run unweighted.
@pytest.mark.parametrize("dtype", [Dtype.gguf_iq2_xs, Dtype.gguf_q5_k])
def test_gguf_output_projection_tied_to_a_float_embedding_keeps_its_imatrix(dtype: Dtype, tmp_path: Path) -> None:
    """
    Verify that ``imatrix_apply`` still weights a GGUF output projection whose weight is shared with an embedding that
    is not quantized: only a GGUF embedding is encoded without an imatrix, so the projection, which computes with its own
    encode, keeps the entry of the imatrix.

    :param Dtype dtype: GGUF format of the output projection.
    """
    torch.manual_seed(0)
    importance = torch.linspace(0.1, 3, IN_FEATURES)
    imatrix_path = tmp_path / "imatrix.safetensors"
    save_imatrix(str(imatrix_path), {"1": importance, "2": importance.flip(0)})
    config = QConfig(
        global_quant_config=QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec()),
        algo_config=[ImatrixApplyConfig(imatrix_path=str(imatrix_path), require_all=True)],
    )
    model = ModelQuantizer(config).quantize_model(_TiedEmbeddingModel(), _token_data())
    assert type(model[0]) is nn.Embedding
    assert model[2].weight is model[0].weight
    assert torch.equal(model[2]._weight_quantizer.observer.importance, importance.flip(0))


@pytest.mark.parametrize(
    ("head_dtype", "embedding_dtype"),
    [(Dtype.gguf_iq2_xs, Dtype.gguf_q5_k), (Dtype.gguf_q5_k, Dtype.gguf_iq4_xs), (Dtype.gguf_iq2_s, Dtype.gguf_q6_k)],
)
def test_gguf_output_projection_tied_to_an_embedding_of_another_format_is_rejected(
    head_dtype: Dtype, embedding_dtype: Dtype, tmp_path: Path
) -> None:
    """
    Verify that ``quantize_model`` rejects a GGUF output projection tied to a GGUF embedding of another format: the GGUF
    file stores the shared weight once, as ``token_embd`` in the embedding's format, so the projection would compute in
    PyTorch with an encode that the exported model does not have.

    :param Dtype head_dtype: GGUF format of the output projection.
    :param Dtype embedding_dtype: GGUF format of the embedding.
    """
    # Every linear has an imatrix entry, so that a format that needs one is not what fails.
    imatrix_path = tmp_path / "imatrix.safetensors"
    save_imatrix(str(imatrix_path), {"1": torch.ones(IN_FEATURES), "2": torch.ones(IN_FEATURES)})
    config = QConfig(
        global_quant_config=QLayerConfig(weight=GgufSpec(dtype=head_dtype).to_quantization_spec()),
        layer_type_quant_config={
            nn.Embedding: QLayerConfig(weight=GgufSpec(dtype=embedding_dtype).to_quantization_spec())
        },
        algo_config=[ImatrixApplyConfig(imatrix_path=str(imatrix_path), require_all=True)],
    )
    with pytest.raises(ValueError, match=f"tied to an embedding quantized to {embedding_dtype.value}"):
        ModelQuantizer(config).quantize_model(_TiedEmbeddingModel(), _token_data())


def test_gguf_output_projection_untied_by_rotation_can_take_another_format() -> None:
    """
    Verify that the tie is checked once the algorithms ran: ``rotation`` unties the embedding and the output projection,
    which can then have different GGUF formats.
    """
    transformers = pytest.importorskip("transformers")
    model_config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    model = transformers.LlamaForCausalLM(model_config).eval()
    config = LLMTemplate.get("llama").get_config(scheme="gguf_q4_k", algorithm="rotation")
    config.exclude = []
    config.layer_quant_config["lm_head"] = QLayerConfig(weight=GgufSpec(dtype=Dtype.gguf_q8_0).to_quantization_spec())
    config.layer_type_quant_config[nn.Embedding] = QLayerConfig(
        weight=GgufSpec(dtype=Dtype.gguf_q6_k).to_quantization_spec()
    )
    model = ModelQuantizer(config).quantize_model(model, [torch.randint(0, 64, (1, 8))])
    assert model.lm_head.weight is not model.model.embed_tokens.weight


def test_gguf_global_config_leaves_the_embedding_untouched() -> None:
    """
    Verify that a GGUF format in ``global_quant_config`` still quantizes the linear layers of a model with an
    embedding: embeddings only take a format that is configured for them explicitly.
    """
    config = QConfig(global_quant_config=QLayerConfig(weight=GgufSpec(dtype=Dtype.gguf_iq2_s).to_quantization_spec()))
    model = ModelQuantizer(config).quantize_model(_embedding_and_linear(), _token_data())
    assert type(model[0]) is nn.Embedding
    assert isinstance(model[1], QuantLinear)


def test_non_gguf_embedding_config_is_still_accepted() -> None:
    """Verify that the check is specific to GGUF formats: an INT8 embedding is quantized as before."""
    embedding_config = QLayerConfig(
        weight=Int8PerTensorSpec(observer_method="min_max", symmetric=True, is_dynamic=False).to_quantization_spec()
    )
    config = QConfig(global_quant_config=QLayerConfig(), layer_type_quant_config={nn.Embedding: embedding_config})
    model = ModelQuantizer(config).quantize_model(_embedding_and_linear(), _token_data())
    assert isinstance(model[0], QuantEmbedding)


class _SharedWeightLinears(nn.Module):
    """Two ``Linear`` modules holding the same weight ``Parameter``, like tied embeddings."""

    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(IN_FEATURES, IN_FEATURES, bias=False)
        self.second = nn.Linear(IN_FEATURES, IN_FEATURES, bias=False)
        self.second.weight = self.first.weight

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.second(self.first(input_tensor))


def test_freeze_keeps_outputs_of_a_shared_gguf_weight() -> None:
    """
    Verify that ``freeze`` keeps the outputs of two modules sharing one GGUF-quantized weight. Each module quantizes
    it with its own importance (as set by ``imatrix_apply``) and ``IQ2_S`` is not idempotent, so writing a quantized
    weight into the shared ``Parameter`` would change the other module.
    """
    torch.manual_seed(0)
    config = QConfig(global_quant_config=QLayerConfig(weight=GgufSpec(dtype=Dtype.gguf_iq2_s).to_quantization_spec()))
    model = ModelQuantizer(config).quantize_model(_SharedWeightLinears(), _calib_data())
    model.first._weight_quantizer.observer.importance = torch.linspace(0.1, 3, IN_FEATURES)
    model.second._weight_quantizer.observer.importance = torch.linspace(3, 0.1, IN_FEATURES)
    input_tensor = torch.randn(4, IN_FEATURES)
    with torch.no_grad():
        expected = model(input_tensor)

        frozen = ModelQuantizer.freeze(model)

        assert torch.equal(frozen(input_tensor), expected)


def test_freeze_keeps_outputs_of_a_weight_shared_with_a_non_gguf_layer() -> None:
    """
    Verify that ``freeze`` keeps the outputs of a GGUF layer whose weight ``Parameter`` is shared with an INT8 layer:
    the INT8 layer stores its quantized weight, which must not replace the original weight the GGUF layer encodes.
    """
    torch.manual_seed(0)
    config = QConfig(
        global_quant_config=QLayerConfig(weight=GgufSpec(dtype=Dtype.gguf_iq2_s).to_quantization_spec()),
        layer_quant_config={
            "second": QLayerConfig(
                weight=Int8PerTensorSpec(
                    observer_method="min_max", symmetric=True, is_dynamic=False
                ).to_quantization_spec()
            )
        },
    )
    model = ModelQuantizer(config).quantize_model(_SharedWeightLinears(), _calib_data())
    original_weight = model.first.weight.detach().clone()
    input_tensor = torch.randn(4, IN_FEATURES)
    with torch.no_grad():
        expected = model(input_tensor)

        frozen = ModelQuantizer.freeze(model)

        assert torch.equal(frozen.first.weight.detach(), original_weight)
        assert torch.equal(frozen(input_tensor), expected)


@pytest.mark.parametrize("quantize", [True, False])
@pytest.mark.parametrize("dtype", MODEL_LEVEL_GGUF_DTYPES)
def test_freeze_keeps_the_float_weight_and_the_outputs(dtype: Dtype, quantize: bool, tmp_path: Path) -> None:
    """
    Verify that ``freeze`` keeps the original float weight of a GGUF layer and its quantized outputs, with either
    ``quantize`` value. The weight is quantized by the frozen quantizer at each use instead of being replaced by its
    quantized value: the IQ2 formats are not idempotent, so a stored quantized weight would be quantized a second time.

    :param Dtype dtype: GGUF format under test.
    :param bool quantize: The ``quantize`` argument of ``freeze``.
    """
    imatrix_path, _ = _imatrix_of_the_linear(tmp_path)
    model = _quantize_linear(dtype, imatrix_path)
    original_weight = model[0].weight.detach().clone()
    input_tensor = torch.randn(4, IN_FEATURES)
    with torch.no_grad():
        expected = model(input_tensor)

        frozen = ModelQuantizer.freeze(model, quantize=quantize)

        assert torch.equal(frozen[0].weight.detach(), original_weight)
        assert torch.equal(frozen(input_tensor), expected)


def test_gguf_weight_with_static_activation_quantization() -> None:
    """
    Verify that a GGUF weight can be combined with a statically calibrated activation quantizer: after calibration,
    the observers of the weight quantizers are disabled, which must handle a single non-scaled quantizer.
    """
    config = QConfig(
        global_quant_config=QLayerConfig(
            weight=GgufSpec(dtype=Dtype.gguf_iq2_s).to_quantization_spec(),
            input_tensors=Int8PerTensorSpec(
                observer_method="min_max", symmetric=True, is_dynamic=False
            ).to_quantization_spec(),
        )
    )
    model = ModelQuantizer(config).quantize_model(
        _Linear(nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False)), _calib_data()
    )
    assert isinstance(model[0]._weight_quantizer.observer, GgufObserver)
    assert model[0]._input_quantizer.scale.item() > 0
    with torch.no_grad():
        assert torch.isfinite(model(torch.randn(4, IN_FEATURES))).all()


def test_functional_parameter_target_is_rejected() -> None:
    """
    Verify that a GGUF format on an experimental functional parameter target is rejected with a clear error instead of
    an ``AttributeError``: such a target holds no ``weight``, which the imatrix algorithms and the GGUF export need.
    """
    config = QLayerConfig(weight=GgufSpec(dtype=Dtype.gguf_iq2_s).to_quantization_spec())
    model = nn.Module()
    model.target = FunctionalParameterTarget(config, nn.Parameter(torch.randn(OUT_FEATURES, IN_FEATURES)), "w")
    with pytest.raises(NotImplementedError, match="functional parameter quantization"):
        ModelQuantizer(QConfig(global_quant_config=config))._validate_gguf_modules(model)


@pytest.mark.parametrize("weight_format", ["real_quantized", "fake_quantized"])
def test_safetensors_export_is_refused(weight_format: str, tmp_path: Path) -> None:
    """
    Verify that a GGUF-quantized model is not exported to safetensors: the checkpoint would lose the importance
    matrix, and its non-idempotent weights would be quantized a second time when it is reloaded.

    :param str weight_format: Requested safetensors weight format.
    """
    transformers = pytest.importorskip("transformers")
    model_config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = transformers.LlamaForCausalLM(model_config).eval()
    config = LLMTemplate.get("llama").get_config(scheme="gguf_iq2_s")
    model = ModelQuantizer(config).quantize_model(model, [torch.randint(0, 64, (1, 8))])
    with pytest.raises(NotImplementedError, match="Use export_gguf"):
        export_safetensors(model, output_dir=tmp_path, weight_format=weight_format)


class _Halves(InverseWeightQuantizer):
    """A pre-quantized source storing one column per two input channels, like packed INT4: the stored weight is half
    as wide as ``in_features``."""

    def dequantize(self, quantized_weight: torch.Tensor) -> torch.Tensor:
        return quantized_weight.repeat_interleave(2, dim=-1)


def test_imatrix_of_a_packed_pre_quantized_layer(tmp_path: Path) -> None:
    """
    Verify that ``imatrix_apply`` matches the imatrix of a pre-quantized layer whose stored weight is packed (half as
    wide as its input) against its logical ``in_features``, and that the layer encodes its dequantized weight weighted
    by it.
    """
    imatrix_path, importance = _imatrix_of_the_linear(tmp_path)
    model = _Linear(nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False))
    model[0].weight = nn.Parameter(torch.randn(OUT_FEATURES, IN_FEATURES // 2))
    config = QConfig(
        global_quant_config=QLayerConfig(weight=GgufSpec(dtype=Dtype.gguf_iq2_xs).to_quantization_spec()),
        algo_config=[ImatrixApplyConfig(imatrix_path=str(imatrix_path), require_all=True)],
    )
    quant_linear_init = QuantLinear.__init__

    def prequantized_init(self: QuantLinear, *args: object, **kwargs: object) -> None:
        quant_linear_init(self, *args, **kwargs)
        self._weight_quantizer_inv = _Halves()

    with patch.object(QuantLinear, "__init__", prequantized_init):
        model = ModelQuantizer(config).quantize_model(model, _calib_data())

    weight_quantizer = model[0]._weight_quantizer
    assert torch.equal(weight_quantizer.observer.importance, importance)
    gguf_format = get_gguf_format("iq2_xs")
    dequantized_weight = model[0]._weight_quantizer_inv.dequantize(model[0].weight.detach())
    expected = gguf_format.dequantize(gguf_format.quantize(dequantized_weight, importance)).reshape(
        dequantized_weight.shape
    )
    with torch.no_grad():
        torch.testing.assert_close(model[0].get_quant_weight(model[0].weight), expected, rtol=0, atol=0)
