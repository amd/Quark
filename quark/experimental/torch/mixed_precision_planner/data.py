#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from ._serialization import StrictSchema, atomic_write_json, load_json_object, sha256_json
from .errors import PlanSelectionError, SchemaValidationError
from .mixed_precision_strategy import MixedPrecisionStrategy


class TokenPurpose(StrEnum):
    CALIBRATION = "calibration"
    EVAL = "eval"


@dataclass(frozen=True, slots=True)
class TokenDataset(StrictSchema):
    purpose: TokenPurpose
    dataset: str
    split: str
    revision: str | None
    tokenizer_id: str
    tokenizer_fingerprint: str
    sampling_seed: int | None
    # Token placed at the start of every sequence (the tokenizer's BOS for eval manifests), or None.
    prepended_token_id: int | None
    sequences: tuple[tuple[int, ...], ...]
    token_hash: str

    def __post_init__(self) -> None:
        if not self.dataset or not self.split or not self.tokenizer_id or not self.sequences:
            raise SchemaValidationError("Token dataset metadata and sequences must not be empty.")
        if self.revision == "":
            raise SchemaValidationError("Token dataset revision must not be empty.")
        if not self.tokenizer_fingerprint.startswith("sha256:"):
            raise SchemaValidationError("tokenizer_fingerprint must be a SHA-256 value.")
        lengths = {len(sequence) for sequence in self.sequences}
        if len(lengths) != 1 or next(iter(lengths)) <= 1:
            raise SchemaValidationError("Token sequences must have one common length greater than one.")
        if any(type(token) is not int or token < 0 for sequence in self.sequences for token in sequence):
            raise SchemaValidationError("Token ids must be non-negative integers.")
        if self.sampling_seed is not None and (type(self.sampling_seed) is not int or self.sampling_seed < 0):
            raise SchemaValidationError("Token sampling seed must be non-negative.")
        if self.purpose is TokenPurpose.CALIBRATION and self.sampling_seed is None:
            raise SchemaValidationError("Calibration token manifests must record their sampling seed.")
        if self.purpose is TokenPurpose.EVAL and self.sampling_seed is not None:
            raise SchemaValidationError("Eval token manifests must not record an unused sampling seed.")
        if self.prepended_token_id is not None and any(
            sequence[0] != self.prepended_token_id for sequence in self.sequences
        ):
            raise SchemaValidationError("Every token sequence must start with its recorded prepended token.")
        if self.token_hash != sha256_json(self.semantic_dict()):
            raise SchemaValidationError("Token dataset hash does not match its content.")

    def semantic_dict(self) -> dict[str, object]:
        return {
            "purpose": self.purpose,
            "dataset": self.dataset,
            "split": self.split,
            "revision": self.revision,
            "tokenizer_id": self.tokenizer_id,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "sampling_seed": self.sampling_seed,
            "prepended_token_id": self.prepended_token_id,
            "sequences": self.sequences,
        }

    @classmethod
    def create(
        cls,
        *,
        purpose: TokenPurpose,
        dataset: str,
        split: str,
        revision: str | None,
        tokenizer_id: str,
        sequences: tuple[tuple[int, ...], ...],
        tokenizer_fingerprint: str,
        sampling_seed: int | None = None,
        prepended_token_id: int | None = None,
    ) -> TokenDataset:
        semantic = {
            "purpose": purpose,
            "dataset": dataset,
            "split": split,
            "revision": revision,
            "tokenizer_id": tokenizer_id,
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "sampling_seed": sampling_seed,
            "prepended_token_id": prepended_token_id,
            "sequences": sequences,
        }
        return cls(token_hash=sha256_json(semantic), **semantic)

    @classmethod
    def load(cls, path: str | Path) -> TokenDataset:
        data = load_json_object(path)
        if "prepended_token_id" not in data:
            raise SchemaValidationError(
                f"Token manifest {path} was written before token manifests recorded prepended_token_id (it is part "
                "of token_hash); delete it so it is regenerated."
            )
        return cls.from_dict(data)

    def save(self, path: str | Path) -> None:
        atomic_write_json(path, self.to_dict())

    def to_dataloader(self, device: str | torch.device) -> DataLoader[dict[str, torch.Tensor]]:
        samples = [
            {"input_ids": torch.tensor(sequence, dtype=torch.long, device=device)} for sequence in self.sequences
        ]
        return DataLoader(samples, batch_size=1, shuffle=False)


@dataclass(frozen=True, slots=True)
class PromptDataset(StrictSchema):
    """Exact token-id prompts and reference answers of a generation metric (for example ``gsm8k``)."""

    metric: str
    dataset: str
    split: str
    revision: str | None
    tokenizer_id: str
    tokenizer_fingerprint: str
    # Metric options that shaped the prompts (for example the number of few-shot examples).
    options: dict[str, Any]
    prompts: tuple[tuple[int, ...], ...]
    references: tuple[str, ...]
    prompt_hash: str

    def __post_init__(self) -> None:
        if not self.metric or not self.dataset or not self.split or not self.tokenizer_id or not self.prompts:
            raise SchemaValidationError("Prompt dataset metadata and prompts must not be empty.")
        if self.revision == "":
            raise SchemaValidationError("Prompt dataset revision must not be empty.")
        if not self.tokenizer_fingerprint.startswith("sha256:"):
            raise SchemaValidationError("tokenizer_fingerprint must be a SHA-256 value.")
        if len(self.references) != len(self.prompts):
            raise SchemaValidationError("Prompt dataset needs exactly one reference per prompt.")
        if any(not prompt for prompt in self.prompts):
            raise SchemaValidationError("Prompts must not be empty.")
        if any(type(token) is not int or token < 0 for prompt in self.prompts for token in prompt):
            raise SchemaValidationError("Token ids must be non-negative integers.")
        if self.prompt_hash != sha256_json(self.semantic_dict()):
            raise SchemaValidationError("Prompt dataset hash does not match its content.")

    def semantic_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "dataset": self.dataset,
            "split": self.split,
            "revision": self.revision,
            "tokenizer_id": self.tokenizer_id,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "options": self.options,
            "prompts": self.prompts,
            "references": self.references,
        }

    @classmethod
    def create(
        cls,
        *,
        metric: str,
        dataset: str,
        split: str,
        revision: str | None,
        tokenizer_id: str,
        tokenizer_fingerprint: str,
        options: dict[str, Any],
        prompts: tuple[tuple[int, ...], ...],
        references: tuple[str, ...],
    ) -> PromptDataset:
        semantic: dict[str, Any] = {
            "metric": metric,
            "dataset": dataset,
            "split": split,
            "revision": revision,
            "tokenizer_id": tokenizer_id,
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "options": options,
            "prompts": prompts,
            "references": references,
        }
        return cls(prompt_hash=sha256_json(semantic), **semantic)

    @classmethod
    def load(cls, path: str | Path) -> PromptDataset:
        return cls.from_dict(load_json_object(path))

    def save(self, path: str | Path) -> None:
        atomic_write_json(path, self.to_dict())


def load_hf_dataset(path: str, name: str | None, split: str, revision: str | None) -> Any:
    """Stream one split of a Hugging Face dataset, pinned to ``revision`` when given."""
    return _load_hf_dataset(path, name, split, revision)


def _load_hf_dataset(path: str, name: str | None, split: str, revision: str | None) -> Any:
    try:
        load_dataset = importlib.import_module("datasets").load_dataset
    except (ImportError, AttributeError) as exc:
        raise PlanSelectionError(
            "The datasets package is required to materialize calibration and eval tokens."
        ) from exc
    kwargs: dict[str, object] = {"split": split, "streaming": True}
    if revision is not None:
        kwargs["revision"] = revision
    return load_dataset(path, name, **kwargs) if name is not None else load_dataset(path, **kwargs)


def fingerprint_tokenizer(tokenizer: Any) -> str:
    get_vocab = getattr(tokenizer, "get_vocab", None)
    vocab = get_vocab() if callable(get_vocab) else {}
    if not isinstance(vocab, Mapping):
        raise PlanSelectionError("tokenizer.get_vocab() must return a mapping.")
    return sha256_json(
        {
            "vocab": dict(sorted((str(token), int(index)) for token, index in vocab.items())),
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "pad_token_id": getattr(tokenizer, "pad_token_id", None),
            "unk_token_id": getattr(tokenizer, "unk_token_id", None),
        }
    )


def validate_calibration_tokens(
    calibration_tokens: TokenDataset,
    strategy: MixedPrecisionStrategy,
    *,
    tokenizer_fingerprint: str | None = None,
) -> None:
    """Validate a calibration token manifest against the Strategy calibration inputs."""
    calibration = strategy.calibration
    if (
        calibration_tokens.purpose is not TokenPurpose.CALIBRATION
        or calibration_tokens.dataset != "mit-han-lab/pile-val-backup"
        or calibration_tokens.split != "validation"
        or calibration_tokens.revision != calibration.revision
        or calibration_tokens.sampling_seed != strategy.seed
        or len(calibration_tokens.sequences) != calibration.num_samples
        or len(calibration_tokens.sequences[0]) != calibration.max_length
    ):
        raise PlanSelectionError(
            "Calibration token manifest does not match Strategy sampling inputs; regenerate the manifest."
        )
    if tokenizer_fingerprint is not None and calibration_tokens.tokenizer_fingerprint != tokenizer_fingerprint:
        raise PlanSelectionError("Cached token manifests do not match the current tokenizer.")


def validate_token_datasets(
    calibration_tokens: TokenDataset,
    eval_tokens: TokenDataset,
    strategy: MixedPrecisionStrategy,
    *,
    tokenizer_fingerprint: str | None = None,
) -> None:
    """Validate materialized token manifests against every Strategy sampling input."""
    validate_calibration_tokens(calibration_tokens, strategy, tokenizer_fingerprint=tokenizer_fingerprint)
    eval_config = strategy.plan_selection.eval_tokens
    if (
        eval_tokens.purpose is not TokenPurpose.EVAL
        or eval_tokens.dataset != "Salesforce/wikitext/wikitext-2-raw-v1"
        or eval_tokens.split != "test"
        or eval_tokens.revision != eval_config.revision
        or eval_tokens.sampling_seed is not None
        or len(eval_tokens.sequences) != eval_config.num_chunks
        or len(eval_tokens.sequences[0]) != eval_config.max_length
    ):
        raise PlanSelectionError(
            "Eval token manifest does not match Strategy sampling inputs; regenerate the manifest."
        )
    if (
        calibration_tokens.tokenizer_id != eval_tokens.tokenizer_id
        or calibration_tokens.tokenizer_fingerprint != eval_tokens.tokenizer_fingerprint
    ):
        raise PlanSelectionError("Calibration and eval tokens must use the same tokenizer.")


def _materialize_sequences(
    rows: Any,
    tokenizer: Any,
    *,
    count: int,
    length: int,
    prefix_token_id: int | None = None,
) -> tuple[tuple[int, ...], ...]:
    prefix = () if prefix_token_id is None else (prefix_token_id,)
    body_length = length - len(prefix)
    required = count * body_length
    tokens: list[int] = []
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    for row in rows:
        text = str(row["text"]).strip()
        if not text:
            continue
        encoded = tokenizer.encode(text, add_special_tokens=False)
        tokens.extend(int(token) for token in encoded)
        if isinstance(eos_token_id, int):
            tokens.append(eos_token_id)
        if len(tokens) >= required:
            break
    if len(tokens) < required:
        raise PlanSelectionError(f"Dataset produced {len(tokens)} tokens, but {required} are required.")
    return tuple(prefix + tuple(tokens[index * body_length : (index + 1) * body_length]) for index in range(count))


def bos_token_id(tokenizer: Any) -> int | None:
    """The tokenizer's BOS id, or None when it defines none (for example Qwen3)."""
    value = getattr(tokenizer, "bos_token_id", None)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PlanSelectionError(f"tokenizer.bos_token_id must be a non-negative integer, got {value!r}.")
    return value


def materialize_calibration_tokens(
    tokenizer: Any,
    tokenizer_id: str,
    strategy: MixedPrecisionStrategy,
) -> TokenDataset:
    calibration = strategy.calibration
    dataset = _load_hf_dataset(
        "mit-han-lab/pile-val-backup",
        None,
        "validation",
        calibration.revision,
    )
    dataset = dataset.shuffle(seed=strategy.seed)
    sequences = _materialize_sequences(
        dataset,
        tokenizer,
        count=calibration.num_samples,
        length=calibration.max_length,
    )
    return TokenDataset.create(
        purpose=TokenPurpose.CALIBRATION,
        dataset="mit-han-lab/pile-val-backup",
        split="validation",
        revision=calibration.revision,
        tokenizer_id=tokenizer_id,
        tokenizer_fingerprint=fingerprint_tokenizer(tokenizer),
        sampling_seed=strategy.seed,
        sequences=sequences,
    )


def materialize_eval_tokens(
    tokenizer: Any,
    tokenizer_id: str,
    strategy: MixedPrecisionStrategy,
) -> TokenDataset:
    """Materialize the Wikitext-2 next-token manifest of ``ppl`` and ``kl``.

    Every chunk starts with the tokenizer's BOS when it has one: models trained with BOS (Llama, MiniMax-M3)
    score raw text without it far worse, and that inflates small backend differences.
    """
    eval_config = strategy.plan_selection.eval_tokens
    dataset = _load_hf_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        "test",
        eval_config.revision,
    )
    prepended_token_id = bos_token_id(tokenizer)
    sequences = _materialize_sequences(
        dataset,
        tokenizer,
        count=eval_config.num_chunks,
        length=eval_config.max_length,
        prefix_token_id=prepended_token_id,
    )
    return TokenDataset.create(
        purpose=TokenPurpose.EVAL,
        dataset="Salesforce/wikitext/wikitext-2-raw-v1",
        split="test",
        revision=eval_config.revision,
        tokenizer_id=tokenizer_id,
        tokenizer_fingerprint=fingerprint_tokenizer(tokenizer),
        sampling_seed=None,
        prepended_token_id=prepended_token_id,
        sequences=sequences,
    )


__all__ = [
    "PromptDataset",
    "TokenDataset",
    "bos_token_id",
    "load_hf_dataset",
    "TokenPurpose",
    "fingerprint_tokenizer",
    "materialize_calibration_tokens",
    "materialize_eval_tokens",
    "validate_calibration_tokens",
    "validate_token_datasets",
]
