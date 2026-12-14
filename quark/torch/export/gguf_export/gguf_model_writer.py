#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023-2024 The ggml authors
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from enum import IntEnum
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
import torch

from quark.common.utils.import_utils import (
    is_gguf_available_and_minimum_version,
    is_safetensors_available,
    is_transformers_available,
)
from quark.common.utils.log import ScreenLogger, log_errors
from quark.torch.export.gguf_export.tensor_convert import convert_to_gguf
from quark.torch.export.gguf_export.utils import permute
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.constants import GGUF_DTYPES

if is_transformers_available():
    from transformers import AutoTokenizer  # type: ignore[attr-defined]

if is_safetensors_available():
    from safetensors import safe_open


if is_gguf_available_and_minimum_version():
    import gguf  # type: ignore

    # The GGML type that a weight in each Quark GGUF block format is written as.
    GGUF_DTYPE_TO_GGML_TYPE = {
        Dtype.gguf_q4_0: gguf.GGMLQuantizationType.Q4_0,
        Dtype.gguf_q4_1: gguf.GGMLQuantizationType.Q4_1,
        Dtype.gguf_q5_0: gguf.GGMLQuantizationType.Q5_0,
        Dtype.gguf_q5_1: gguf.GGMLQuantizationType.Q5_1,
        Dtype.gguf_q8_0: gguf.GGMLQuantizationType.Q8_0,
        Dtype.gguf_q4_k: gguf.GGMLQuantizationType.Q4_K,
        Dtype.gguf_q5_k: gguf.GGMLQuantizationType.Q5_K,
        Dtype.gguf_q6_k: gguf.GGMLQuantizationType.Q6_K,
        Dtype.gguf_iq4_nl: gguf.GGMLQuantizationType.IQ4_NL,
        Dtype.gguf_iq4_xs: gguf.GGMLQuantizationType.IQ4_XS,
        Dtype.gguf_iq2_xxs: gguf.GGMLQuantizationType.IQ2_XXS,
        Dtype.gguf_iq2_xs: gguf.GGMLQuantizationType.IQ2_XS,
        Dtype.gguf_iq2_s: gguf.GGMLQuantizationType.IQ2_S,
    }
    # `Q2_0` is not in the released `gguf` package (0.19.0) yet.
    if hasattr(gguf.GGMLQuantizationType, "Q2_0"):
        GGUF_DTYPE_TO_GGML_TYPE[Dtype.gguf_q2_0] = gguf.GGMLQuantizationType.Q2_0
        GGUF_DTYPE_TO_GGML_TYPE[Dtype.gguf_q2_0_imatrix] = gguf.GGMLQuantizationType.Q2_0

logger = ScreenLogger(__name__)


class QuantSpec:
    def __init__(
        self,
        tensor_name: str,
        tensor: torch.Tensor,
        scales: torch.Tensor | None = None,
        zero_points: torch.Tensor | None = None,
        quant_type: gguf.GGMLQuantizationType | None = None,
    ) -> None:
        self.tensor_name = tensor_name
        self.tensor = tensor
        self.scales = scales
        self.zero_points = zero_points
        self.quant_type = quant_type


class SentencePieceTokenTypes(IntEnum):
    NORMAL = 1
    UNKNOWN = 2
    CONTROL = 3
    USER_DEFINED = 4
    UNUSED = 5
    BYTE = 6


AnyModel = TypeVar("AnyModel", bound="type[ModelWriter]")


class ModelWriter(ABC):
    _model_classes: dict[str, type[ModelWriter]] = {}

    def __init__(
        self,
        model_name: str,
        json_path: Path,
        safetensor_path: Path,
        tokenizer_dir: Path,
        fname_out: Path,
        is_big_endian: bool = False,
        use_temp_file: bool = False,
    ):
        if not is_safetensors_available():
            raise ImportError(
                "The class `ModelWriter` requires the package `safetensors` to be installed, but it was not found. Please install `safetensors`."
            )

        self.model_name = model_name
        with open(json_path) as f:
            self._model_json: dict[str, int | str | Any] = json.load(f)
        self.safetensor_path = safetensor_path
        self.tokenizer_dir = tokenizer_dir
        self.fname_out = fname_out
        self.is_big_endian = is_big_endian
        self.endianess = gguf.GGUFEndian.BIG if is_big_endian else gguf.GGUFEndian.LITTLE
        self.use_temp_file = use_temp_file
        self.hparams = self.load_hparams()
        self.gguf_writer = gguf.GGUFWriter(
            fname_out,
            gguf.MODEL_ARCH_NAMES[self.model_arch],
            endianess=self.endianess,
            use_temp_file=self.use_temp_file,
        )
        self.block_count = self.find_hparam(["n_layers", "num_hidden_layers", "n_layer"])

    def parse_quant_info(self) -> dict[str, dict[str, str | int]]:
        quant_info = {}

        def traverse_model_json(model_json: dict[str, Any]) -> None:
            for k, v in model_json.items():
                if not isinstance(v, dict):
                    continue
                if "weight_quant" in v:
                    quant_info[v["weight"]] = v["weight_quant"]
                else:
                    traverse_model_json(v)

        traverse_model_json(self._model_json)
        return quant_info

    @staticmethod
    def is_gguf_block_quant(weight_quant: dict[str, str | int]) -> bool:
        return Dtype(weight_quant["dtype"]) in GGUF_DTYPES

    def get_quant_type_from_weight_quant(self, weight_quant: dict[str, str | int]) -> gguf.GGMLQuantizationType:
        if self.is_gguf_block_quant(weight_quant):
            return GGUF_DTYPE_TO_GGML_TYPE[Dtype(weight_quant["dtype"])]
        if (
            weight_quant["dtype"] == "uint4"
            and weight_quant["qscheme"] == "per_group"
            and weight_quant["group_size"] == 32
        ):
            return gguf.GGMLQuantizationType.Q4_1
        else:
            raise ValueError("Unsupported quant spec")

    def is_quant_spec_complete(self, quant_spec: QuantSpec) -> bool:
        return quant_spec.tensor is not None and quant_spec.scales is not None and quant_spec.zero_points is not None

    @property
    @abstractmethod
    def model_arch(self) -> gguf.MODEL_ARCH:
        pass

    def find_hparam(self, keys: Sequence[str], optional: bool = False) -> Any:
        key = next((k for k in keys if k in self.hparams), None)
        if key is not None:
            return self.hparams[key]
        if optional:
            return None
        raise KeyError(f"could not find any of: {keys}")

    @abstractmethod
    def set_vocab(self) -> None:
        pass

    def get_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        ctx: AbstractContextManager[Any]  # pragma: no cover
        ctx = cast(AbstractContextManager[Any], safe_open(self.safetensor_path, framework="pt", device="cpu"))  # type: ignore  # pragma: no cover

        with ctx as model_part:
            for name in model_part.keys():  # noqa
                data = model_part.get_tensor(name)
                yield name, data

    def set_gguf_parameters(self) -> None:
        self.gguf_writer.add_name(self.model_name)
        self.gguf_writer.add_block_count(self.block_count)

        if (n_ctx := self.find_hparam(["max_position_embeddings", "n_ctx"], optional=True)) is not None:
            self.gguf_writer.add_context_length(n_ctx)
            logger.info(f"gguf: context length = {n_ctx}")

        n_embd = self.find_hparam(["hidden_size", "n_embd"])
        self.gguf_writer.add_embedding_length(n_embd)
        logger.info(f"gguf: embedding length = {n_embd}")

        if (n_ff := self.find_hparam(["intermediate_size", "n_inner"], optional=True)) is not None:
            self.gguf_writer.add_feed_forward_length(n_ff)
            logger.info(f"gguf: feed forward length = {n_ff}")

        n_head = self.find_hparam(["num_attention_heads", "n_head"])
        self.gguf_writer.add_head_count(n_head)
        logger.info(f"gguf: head count = {n_head}")

        if (n_head_kv := self.hparams.get("num_key_value_heads")) is not None:
            self.gguf_writer.add_head_count_kv(n_head_kv)  # type: ignore[arg-type]
            logger.info(f"gguf: key-value head count = {n_head_kv}")

        if (rope_theta := self.hparams.get("rope_theta")) is not None:
            self.gguf_writer.add_rope_freq_base(rope_theta)  # type: ignore[arg-type]
            logger.info(f"gguf: rope theta = {rope_theta}")
        if (f_rms_eps := self.hparams.get("rms_norm_eps")) is not None:
            self.gguf_writer.add_layer_norm_rms_eps(f_rms_eps)  # type: ignore[arg-type]
            logger.info(f"gguf: rms norm epsilon = {f_rms_eps}")
        if (
            f_norm_eps := self.find_hparam(["layer_norm_eps", "layer_norm_epsilon", "norm_epsilon"], optional=True)
        ) is not None:
            self.gguf_writer.add_layer_norm_eps(f_norm_eps)
            logger.info(f"gguf: layer norm epsilon = {f_norm_eps}")
        if (n_experts := self.hparams.get("num_local_experts")) is not None:
            self.gguf_writer.add_expert_count(n_experts)  # type: ignore
            logger.info(f"gguf: expert count = {n_experts}")
        if (n_experts_used := self.hparams.get("num_experts_per_tok")) is not None:
            self.gguf_writer.add_expert_used_count(n_experts_used)  # type: ignore
            logger.info(f"gguf: experts used count = {n_experts_used}")

        self.gguf_writer.add_file_type(gguf.GGMLQuantizationType.F32)

    @abstractmethod
    def write_tensors(self) -> None:
        pass

    def write(self) -> None:
        self.write_tensors()
        self.gguf_writer.write_header_to_file()
        self.gguf_writer.write_kv_data_to_file()
        self.gguf_writer.write_tensors_to_file()
        self.gguf_writer.close()

    def write_vocab(self) -> None:
        self.gguf_writer.write_header_to_file()
        self.gguf_writer.write_kv_data_to_file()
        self.gguf_writer.close()

    @staticmethod
    def count_model_parts(dir_model: Path, prefix: str) -> int:
        num_parts = 0
        for filename in os.listdir(dir_model):
            if filename.endswith(prefix):
                num_parts += 1

        return num_parts

    def load_hparams(self) -> dict[str, int | str | Any]:
        return self._model_json["config"]  # type: ignore[return-value]

    @classmethod
    def register(cls, *names: str) -> Callable[[type[ModelWriter]], type[ModelWriter]]:
        assert names

        def func(modelcls: type[ModelWriter]) -> type[ModelWriter]:
            for name in names:
                cls._model_classes[name] = modelcls
            return modelcls

        return func

    @classmethod
    @log_errors
    def from_model_architecture(cls: type[ModelWriter], arch: str) -> type[ModelWriter]:
        try:
            return cls._model_classes[arch]
        except KeyError as e:  # pragma: no cover
            raise NotImplementedError(f"Architecture {arch!r} not supported!") from e

    @staticmethod
    def does_token_look_special(token: str) -> bool:
        """Whether an added token that its tokenizer does not mark as special ought to be a control token."""
        # Some models mark added tokens which ought to be control tokens as not special (command-r, deepseek-coder, gemma).
        seems_special = token in ("<pad>", "<mask>", "<2mass>", "[@BOS@]")
        seems_special = seems_special or (token.startswith("<|") and token.endswith("|>"))
        seems_special = seems_special or (token.startswith("<\uff5c") and token.endswith("\uff5c>"))
        return seems_special or (token.startswith("<unused") and token.endswith(">"))

    # used for GPT-2 BPE and WordPiece vocabs
    def get_vocab_base(self, pre_tokenizer: str | None = None) -> tuple[list[str], list[int], str]:
        tokens: list[str] = []
        toktypes: list[int] = []

        if not is_transformers_available():  # pragma: no cover
            raise ImportError(
                "The `transformers` library is required to run `ModelWriter.get_vocab_base`, but the library was not found in the current environment. Please install Transformers library (`pip install transformers`)."
            )
        tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_dir)  # type: ignore
        vocab_size = int(self.hparams.get("vocab_size", len(tokenizer.vocab)))
        assert max(tokenizer.vocab.values()) < vocab_size

        if pre_tokenizer is None:
            # convert_hf_to_gguf.py recognizes the pre-tokenizer by the hash of the encoding of a check text, with a table
            # of hundreds of models; the architecture config names it instead (the only models of a config are known).
            raise ValueError(
                "The name of the BPE pre-tokenizer (`tokenizer.ggml.pre`) is not known: set `vocabulary.pre_tokenizer` "
                "in the architecture config to the pre-tokenizer of llama.cpp that the tokenizer matches."
            )
        tokpre = pre_tokenizer

        reverse_vocab = {id_: encoded_tok for encoded_tok, id_ in tokenizer.vocab.items()}
        added_vocab = tokenizer.get_added_vocab()
        added_tokens_decoder = tokenizer.added_tokens_decoder

        for i in range(vocab_size):
            if i not in reverse_vocab:
                tokens.append(f"[PAD{i}]")
                toktypes.append(gguf.TokenType.UNUSED)
                continue
            token = reverse_vocab[i]
            if token not in added_vocab:
                tokens.append(token)
                toktypes.append(gguf.TokenType.NORMAL)
                continue
            # The tokenizer of llama.cpp assumes that CONTROL and USER_DEFINED tokens are pre-normalized.
            if not added_tokens_decoder[i].normalized:
                token = tokenizer.decode(tokenizer.encode(token, add_special_tokens=False))
            if added_tokens_decoder[i].special or self.does_token_look_special(token):
                toktypes.append(gguf.TokenType.CONTROL)
            else:
                # Pre-normalize user-defined spaces (added for Gemma).
                token = token.replace(b"\xe2\x96\x81".decode("utf-8"), " ")
                toktypes.append(gguf.TokenType.USER_DEFINED)
            tokens.append(token)

        return tokens, toktypes, tokpre

    def _set_vocab_sentencepiece(self) -> None:
        from sentencepiece import SentencePieceProcessor  # type: ignore

        tokenizer_path = self.tokenizer_dir / "tokenizer.model"

        tokens: list[bytes] = []
        scores: list[float] = []
        toktypes: list[int] = []

        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"File not found: {tokenizer_path}")

        tokenizer = SentencePieceProcessor(str(tokenizer_path))
        vocab_size = int(self.hparams.get("vocab_size", tokenizer.vocab_size()))

        for token_id in range(tokenizer.vocab_size()):
            piece = tokenizer.id_to_piece(token_id)
            text = piece.encode("utf-8")
            score = tokenizer.get_score(token_id)

            toktype = SentencePieceTokenTypes.NORMAL
            if tokenizer.is_unknown(token_id):
                toktype = SentencePieceTokenTypes.UNKNOWN
            elif tokenizer.is_control(token_id):
                toktype = SentencePieceTokenTypes.CONTROL
            elif tokenizer.is_unused(token_id):
                toktype = SentencePieceTokenTypes.UNUSED
            elif tokenizer.is_byte(token_id):
                toktype = SentencePieceTokenTypes.BYTE

            tokens.append(text)
            scores.append(score)
            toktypes.append(toktype)

        added_tokens_file = self.tokenizer_dir / "added_tokens.json"
        if added_tokens_file.is_file():
            with open(added_tokens_file, encoding="utf-8") as f:
                added_tokens_json = json.load(f)

                for key in added_tokens_json:
                    key = key.encode("utf-8")
                    if key not in tokens:
                        tokens.append(key)
                        scores.append(-1000.0)
                        toktypes.append(SentencePieceTokenTypes.USER_DEFINED)

        if vocab_size > len(tokens):
            pad_count = vocab_size - len(tokens)
            for i in range(1, pad_count + 1):
                pad_token = f"[PAD{i}]".encode()  # 🔄 转为 bytes
                tokens.append(pad_token)
                scores.append(-1000.0)
                toktypes.append(SentencePieceTokenTypes.UNUSED)

        assert len(tokens) == vocab_size

        self.gguf_writer.add_tokenizer_model("llama")
        self.gguf_writer.add_string("tokenizer.ggml.pre", "default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(self.tokenizer_dir, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)


class QuantizedTensorModelWriter(ModelWriter):
    """
    A writer for the architectures whose tensors are written one by one under the names of ``gguf.TensorNameMap``:
    the weights quantized to a GGUF block format as they are, the others as float, the Q4_1 weights from their scale and
    zero point. An architecture adapts it with :py:meth:`skip_tensor` and :py:meth:`transform_tensor`.
    """

    def tied_output_is_written_as_embedding(self, quant_info: dict[str, dict[str, str | int]]) -> bool:
        """
        Whether the output projection tied to the embedding is exported exactly like the embedding: both are not
        quantized, or both are quantized to the same GGUF block format (they quantize one weight, without an importance
        matrix). Then ``token_embd.weight`` serves as the output as well. Otherwise the output projection computes with
        something else (for example only it is quantized), so it keeps its own ``output.weight``: llama.cpp then
        treats the model as untied and the exported model computes what the quantized model does.

        :param dict quant_info: The weight quantization of every quantized weight, by weight name.
        :return: Whether ``lm_head`` is skipped.
        :rtype: bool
        """
        # A multimodal checkpoint nests the language model (`model.language_model.embed_tokens`), which the writer
        # unnests like convert_hf_to_gguf.py: look the weights up under the unnested names, or a quantized nested
        # embedding would be missed and the float `lm_head` skipped in favour of the quantized table.
        unnested_quant_info = {name.replace("language_model.", ""): quant for name, quant in quant_info.items()}
        embedding_quant = unnested_quant_info.get("model.embed_tokens.weight")
        output_quant = unnested_quant_info.get("lm_head.weight")
        if embedding_quant is None and output_quant is None:
            return True
        if embedding_quant is None or output_quant is None:
            return False
        return (
            self.is_gguf_block_quant(embedding_quant)
            and self.is_gguf_block_quant(output_quant)
            and Dtype(embedding_quant["dtype"]) == Dtype(output_quant["dtype"])
        )

    @property
    def tie_word_embeddings(self) -> bool:
        """
        Whether the output layer shares the embedding. The entry of the model counts, not the one of a nested language
        model configuration, which has its own default (true in recent transformers) whatever the model does.
        """
        top_level = getattr(self, "_model_json", {}).get("config", {}).get("tie_word_embeddings")
        return bool(self.hparams.get("tie_word_embeddings", False) if top_level is None else top_level)

    def skip_tensor(self, name: str, quant_info: dict[str, dict[str, str | int]]) -> bool:
        """
        Whether a tensor of the exported model is left out of the GGUF file. llama.cpp writes only ``token_embd.weight``
        for tied embeddings and uses it as the output; writing ``output.weight`` as well would make llama.cpp treat the
        model as untied. So the whole output layer is skipped when it is exported exactly like the embedding, including
        the scale and zero point of a quantized ``lm_head``, which have no weight to complete.

        :param str name: The name of the tensor in the exported model.
        :param dict quant_info: The weight quantization of every quantized weight, by weight name.
        :return: Whether the tensor is skipped.
        :rtype: bool
        """
        return (
            name.startswith("lm_head.")
            and self.tie_word_embeddings
            and self.tied_output_is_written_as_embedding(quant_info)
        )

    def transform_tensor(self, name: str, data_torch: torch.Tensor) -> Iterator[tuple[str, torch.Tensor]]:
        """
        Rearrange a tensor to the layout that llama.cpp expects, before its name is mapped. The tensor is either a
        float weight or GGUF blocks, which are rows that encode one row of the weight each, so rows can be rearranged
        and tensors can be stacked. A tensor can be held back, to be written with others, and several can come out.

        :param str name: The name of the tensor in the exported model.
        :param torch.Tensor data_torch: The tensor to write.
        :return: The ``(name, tensor)`` pairs to write now, by default the tensor itself.
        :rtype: Iterator[tuple[str, torch.Tensor]]
        """
        yield name, data_torch

    def tensor_array(self, data_torch: torch.Tensor) -> np.ndarray:
        """The array of a tensor to write, without its dimensions of size one by default."""
        return data_torch.numpy().squeeze()

    def finish_tensors(self) -> None:
        """Called after the last tensor: check that no tensor was held back by :py:meth:`transform_tensor`."""

    def _gguf_tensor_names(self) -> set[str]:
        """
        The GGUF names of the tensors of the architecture (``blk.0.attn_qkv_gate``, ``output_norm``, ...), without the
        ``.weight`` / ``.bias`` suffix. Some tensors that convert_hf_to_gguf.py writes have no Hugging Face name: it
        builds them by concatenating several checkpoint tensors and names them directly with ``format_tensor_name``,
        e.g. ``[attn_qkv | attn_gate]`` as ``blk.N.attn_qkv_gate`` and ``[ssm_beta | ssm_alpha]`` as
        ``blk.N.ssm_beta_alpha`` of Qwen3.5 / Qwen3.8 (``_SHARED_INPUT_MERGES`` of conversion/qwen.py).
        ``gguf.TensorNameMap`` only maps Hugging Face names, so a transform that produces such a tensor names it with
        its GGUF name, and :py:meth:`write_tensors` writes that name as it is.
        """
        names: set[str] = set()
        for tensor in gguf.MODEL_TENSORS.get(self.model_arch, ()):
            template = gguf.TENSOR_NAMES[tensor]
            if "{bid}" in template:  # a per-block tensor, e.g. "blk.{bid}.attn_qkv_gate"
                names.update(template.format(bid=bid) for bid in range(self.block_count))
            else:  # a tensor outside the blocks, e.g. "output_norm"
                names.add(template)
        return names

    def write_tensors(self) -> None:
        tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)
        gguf_tensor_names = self._gguf_tensor_names()

        quant_info = self.parse_quant_info()
        # Known before the first tensor, because a tensor rule such as `force_float16` depends on whether any weight is
        # quantized while the tensor may come before every quantized weight.
        self._quantized_export = bool(quant_info)
        quant_spec_map: dict[str, QuantSpec] = {}
        for name, data_torch in self.get_tensors():
            if self.skip_tensor(name, quant_info):
                continue
            # A weight in a GGUF block format is already stored as its GGUF blocks (uint8), written as is.
            raw_dtype = None
            if name in quant_info and self.is_gguf_block_quant(quant_info[name]):
                raw_dtype = self.get_quant_type_from_weight_quant(quant_info[name])

            # convert any unsupported data types to float32
            if raw_dtype is None and data_torch.dtype not in (torch.float16, torch.float32):
                data_torch = data_torch.to(torch.float32)

            n_dims = len(data_torch.shape)
            if n_dims == 1:
                data_torch = data_torch.to(torch.float32)

            if name in quant_info and raw_dtype is None:
                quant_spec_map[name] = QuantSpec(
                    tensor_name=name,
                    tensor=data_torch,
                    scales=None,
                    zero_points=None,
                    quant_type=self.get_quant_type_from_weight_quant(quant_info[name]),
                )
                continue
            # `<weight>_scale` and `<weight>_zero_point` belong to a Q4_1 weight; another tensor that happens to be named
            # like that (`per_dim_scale`, ...) is an ordinary tensor.
            if name.endswith("_scale") and name[: -len("_scale")] in quant_spec_map:
                tensor_name = name[: -len("_scale")]
                quant_spec = quant_spec_map[tensor_name]
                quant_spec.scales = data_torch
                if self.is_quant_spec_complete(quant_spec):
                    assert quant_spec.quant_type is not None, f"quant_spec.quant_type is None for {tensor_name}"
                    data_torch = convert_to_gguf(
                        inpt=quant_spec.tensor,
                        scale=quant_spec.scales,
                        zero_point=quant_spec.zero_points,  # type: ignore
                        gguf_type=quant_spec.quant_type,
                    )
                    raw_dtype = quant_spec.quant_type
                    name = quant_spec.tensor_name
                else:
                    continue
            if name.endswith("_zero_point") and name[: -len("_zero_point")] in quant_spec_map:
                tensor_name = name[: -len("_zero_point")]
                quant_spec = quant_spec_map[tensor_name]
                quant_spec.zero_points = data_torch
                if self.is_quant_spec_complete(quant_spec):
                    assert quant_spec.quant_type is not None, "quant_spec.quant_type must not be None"
                    data_torch = convert_to_gguf(
                        inpt=quant_spec.tensor,
                        scale=quant_spec.scales,  # type: ignore
                        zero_point=quant_spec.zero_points,  # type: ignore
                        gguf_type=quant_spec.quant_type,
                    )
                    raw_dtype = quant_spec.quant_type
                    name = quant_spec.tensor_name
                else:
                    continue

            # The GGUF block format of the tensor, if it is stored as blocks: a transform that rearranges it has to
            # move whole blocks (see ConfigDrivenModelWriter._rearrange_blocks).
            self._current_raw_dtype = raw_dtype
            for output_name, output_tensor in self.transform_tensor(name, data_torch):
                data = self.tensor_array(output_tensor)

                # map tensor names; a name that is already a GGUF name of the architecture is kept (see
                # _gguf_tensor_names), which never applies to a Hugging Face name since those contain "layers.", "model.", ...
                new_name = tensor_map.get_name(output_name, try_suffixes=(".weight", ".bias"))
                stem, dot, suffix = output_name.rpartition(".")
                if new_name is None and dot and suffix in ("weight", "bias") and stem in gguf_tensor_names:
                    new_name = output_name
                if new_name is None:
                    raise ValueError(f"Can not map tensor {output_name!r}")

                # `transform_tensor` may have turned blocks into floats (a join of quantized and float parts).
                self.gguf_writer.add_tensor(new_name, data, raw_dtype=self._current_raw_dtype)
        self.finish_tensors()


@ModelWriter.register("LlamaForCausalLM", "MistralForCausalLM", "MixtralForCausalLM")
class LlamaModelWriter(QuantizedTensorModelWriter):
    model_arch = gguf.MODEL_ARCH.LLAMA

    def set_vocab(self) -> None:
        self._set_vocab_sentencepiece()

        # Apply to CodeLlama only (and ignore for Llama 3 with a vocab size of 128256)
        if self.hparams.get("vocab_size", 32000) == 32016:
            special_vocab = gguf.SpecialVocab(
                self.tokenizer_dir, load_merges=False, special_token_types=("prefix", "suffix", "middle", "eot")
            )
            special_vocab._set_special_token("prefix", 32007)
            special_vocab._set_special_token("suffix", 32008)
            special_vocab._set_special_token("middle", 32009)
            special_vocab._set_special_token("eot", 32010)
            special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self) -> None:
        super().set_gguf_parameters()
        hparams = self.hparams
        self.gguf_writer.add_uint32(f"{self.gguf_writer.arch}.vocab_size", hparams["vocab_size"])  # type: ignore[arg-type]
        self.gguf_writer.add_rope_dimension_count(
            hparams["hidden_size"]  # type: ignore
            // hparams["num_attention_heads"]
        )

        if self.hparams.get("rope_scaling") is not None and "factor" in self.hparams["rope_scaling"]:  # type: ignore
            if self.hparams["rope_scaling"].get("type") == "linear":  # type: ignore
                self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
                self.gguf_writer.add_rope_scaling_factor(self.hparams["rope_scaling"]["factor"])  # type: ignore

    def skip_tensor(self, name: str, quant_info: dict[str, dict[str, str | int]]) -> bool:
        # we don't need these
        if name.endswith((".attention.masked_bias", ".attention.bias", ".rotary_emb.inv_freq")):
            return True
        return super().skip_tensor(name, quant_info)

    def transform_tensor(self, name: str, data_torch: torch.Tensor) -> Iterator[tuple[str, torch.Tensor]]:
        n_head = int(self.hparams.get("num_attention_heads"))  # type: ignore
        n_kv_head = int(self.hparams.get("num_key_value_heads"))  # type: ignore
        # Each row of GGUF blocks encodes one row of the weight on its own, so the rows are permuted the same way.
        if name.endswith("q_proj.weight"):
            data_torch = permute(data_torch, n_head, n_head)
        if name.endswith("k_proj.weight"):
            data_torch = permute(data_torch, n_head, n_kv_head)
        yield name, data_torch
