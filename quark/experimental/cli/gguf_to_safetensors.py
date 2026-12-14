#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Convert a Hugging Face GGUF checkpoint to BF16 (or higher-precision) Safetensors."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from quark.common.utils.log import ScreenLogger
from quark.experimental.cli import base_cli

logger = ScreenLogger(__name__)


class GgufToSafetensors_CLI(base_cli.BaseQuarkCLICommand):
    """The quark-cli gguf-to-safetensors subcommand."""

    @staticmethod
    def _enable_gguf_dequant_fallbacks() -> list[str]:
        """Let Transformers reuse gguf's dequantizers for tensor types it lacks."""
        try:
            from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
            from gguf.quants import dequantize as gguf_dequantize
            from transformers.integrations.gguf import dequant as transformers_dequant
        except ImportError as error:
            raise ImportError("GGUF loading requires transformers>=5.17 and gguf>=0.10.") from error

        added: list[str] = []
        value_types = {
            int(GGMLQuantizationType.F32),
            int(GGMLQuantizationType.F16),
            int(GGMLQuantizationType.BF16),
        }
        for quant_type, (block_elements, block_bytes) in GGML_QUANT_SIZES.items():
            type_id = int(quant_type)
            if type_id in value_types or type_id in transformers_dequant.GGML_BLOCK:
                continue

            def dequantize(blocks: torch.Tensor, dtype: torch.dtype, qtype: Any = quant_type) -> torch.Tensor:
                values = gguf_dequantize(blocks.detach().cpu().numpy(), qtype)
                return torch.from_numpy(values).to(device=blocks.device, dtype=dtype)

            transformers_dequant.GGML_BLOCK[type_id] = (block_elements, block_bytes)
            transformers_dequant.GGML_NAME[type_id] = quant_type.name
            transformers_dequant._DEQUANT[type_id] = dequantize
            added.append(quant_type.name)
        return added

    @staticmethod
    def _transformers_gguf_classes() -> tuple[Any, Any, Any]:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, GgufConfig
        except ImportError as error:
            raise ImportError("GGUF loading requires transformers>=5.17 and gguf>=0.10.") from error
        return AutoModelForCausalLM, AutoTokenizer, GgufConfig

    @classmethod
    def _load_gguf_model(
        cls,
        model_id: str,
        gguf_file: str,
        dequant_device: str,
        tokenizer_id: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[Any, Any]:
        AutoModelForCausalLM, AutoTokenizer, GgufConfig = cls._transformers_gguf_classes()
        fallback_types = cls._enable_gguf_dequant_fallbacks()
        if fallback_types:
            logger.info(
                "Registered gguf's CPU dequantizers for tensor types not native to Transformers: %s",
                ", ".join(fallback_types),
            )
        tokenizer_source = tokenizer_id or model_id
        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        except (OSError, ValueError) as error:
            raise ValueError(
                f"Could not load canonical tokenizer files from {tokenizer_source!r}. "
                "Pass --tokenizer with the base Hugging Face model repository or a local tokenizer directory. "
                "Quark deliberately does not reconstruct the tokenizer from GGUF metadata because that can change "
                "added/control-token semantics."
            ) from error
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            gguf_file=gguf_file,
            quantization_config=GgufConfig(dequantize=True),
            dtype=dtype,
            device_map=dequant_device,
        )
        model.eval()
        return model, tokenizer

    def _convert(self) -> Path:
        args = self.args
        if args.dequant_device != "auto":
            try:
                torch.device(args.dequant_device)
            except (RuntimeError, ValueError) as error:
                raise ValueError(f"Invalid --dequant-device: {args.dequant_device}") from error

        dtype = getattr(torch, args.dtype)

        output_dir = args.output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        if any(output_dir.iterdir()):
            raise ValueError(f"--output-dir must be empty: {output_dir}")

        logger.info("Loading and converting the GGUF checkpoint to %s on %s ...", args.dtype, args.dequant_device)
        model, tokenizer = self._load_gguf_model(
            args.model, args.gguf_file, args.dequant_device, args.tokenizer, dtype=dtype
        )
        model.save_pretrained(output_dir, safe_serialization=True)
        tokenizer.save_pretrained(output_dir)

        logger.info("%s Safetensors checkpoint: %s", args.dtype, output_dir)
        return output_dir

    @staticmethod
    def register_subcommand(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--model", required=True, help="Hugging Face model repository or local directory.")
        parser.add_argument("--gguf-file", required=True, help="GGUF filename in --model, or a local GGUF path.")
        parser.add_argument(
            "--tokenizer",
            help=(
                "Base Hugging Face model repository or local directory containing canonical tokenizer files. "
                "Defaults to --model."
            ),
        )
        parser.add_argument(
            "--dequant-device",
            default="cuda",
            help=(
                "Device map used for GGUF dequantization (default: cuda; ROCm also uses the cuda device name). "
                "Use auto to distribute a model across the visible devices."
            ),
        )
        parser.add_argument(
            "--dtype",
            default="bfloat16",
            choices=("bfloat16", "float16", "float32"),
            # float32 matches llama.cpp's internal compute precision; roughly doubles checkpoint/load memory.
            help="Storage/compute dtype for the exported checkpoint (default: bfloat16).",
        )
        parser.add_argument(
            "--output-dir", required=True, type=Path, help="Empty directory for the exported checkpoint."
        )

    def run(self) -> None:
        self._convert()
