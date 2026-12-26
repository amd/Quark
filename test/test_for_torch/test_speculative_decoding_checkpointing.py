#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""CPU round trips and restricted loading for native EAGLE-3 checkpoints and caches."""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from quark.experimental.speculative_decoding.config import DataConfig, TrainConfig
from quark.experimental.speculative_decoding.data.vocab import calibrate_draft_vocab
from quark.experimental.speculative_decoding.eagle.config import Eagle3Config
from quark.experimental.speculative_decoding.eagle.modeling_eagle3 import Eagle3DraftModel
from quark.experimental.speculative_decoding.export.export_hf import export_hf
from quark.experimental.speculative_decoding.extraction.offline import OfflineExtractor
from quark.experimental.speculative_decoding.training.trainer import train


@pytest.fixture
def load_spy(monkeypatch: pytest.MonkeyPatch) -> Mock:
    # PyTorch 2.6+ rejects unsupported globals by default, masking a missing weights_only argument.
    spy = Mock(wraps=torch.load)
    monkeypatch.setattr(torch, "load", spy)
    return spy


class _Tokenizer:
    pad_token_id = 0

    def __len__(self) -> int:
        return 8

    def __call__(self, text: str, *, add_special_tokens: bool) -> dict[str, list[int]]:
        return {"input_ids": [int(token) for token in text.split()]}


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DataConfig:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    corpus = tmp_path / "train.jsonl"
    corpus.write_text('{"conversations": [{"role": "assistant", "content": "1 3 5 7 1"}]}\n', encoding="utf-8")
    return DataConfig(train=str(corpus), num_workers=0)


def _spec_model(draft_vocab_size: int = 8) -> SimpleNamespace:
    cfg = Eagle3Config(
        vocab_size=8,
        draft_vocab_size=draft_vocab_size,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        aux_hidden_state_layer_ids=[0],
    )
    target = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size).requires_grad_(False)
    return SimpleNamespace(
        draft=Eagle3DraftModel(cfg),
        eagle_config=cfg,
        target=target,
        target_hidden_states=lambda ids, mask: (target(ids), None),
        ttt_length=1,
        ttt_kv_cache=False,
        ttt_serving_alignment=False,
    )


def test_training_loads_calibrated_vocab(tmp_path: Path, data: DataConfig, load_spy: Mock) -> None:
    spec = _spec_model(draft_vocab_size=4)
    tokenizer = _Tokenizer()
    mapping = calibrate_draft_vocab(tokenizer, data.train, draft_vocab_size=4, save_dir=str(tmp_path))
    data.draft_vocab_cache = str(tmp_path / "d2t.pt")
    train(spec, data, TrainConfig(output_dir=str(tmp_path), max_steps=1, grad_accum=1), tokenizer=tokenizer)

    load_spy.assert_called_once_with(data.draft_vocab_cache, map_location="cpu", weights_only=True)
    torch.testing.assert_close(spec.draft.d2t, mapping["d2t"])
    torch.testing.assert_close(spec.draft.t2d, mapping["t2d"])


@pytest.mark.parametrize("schedule", ["cosine", "linear", "constant"])
def test_resume_matches_uninterrupted_training(tmp_path: Path, data: DataConfig, load_spy: Mock, schedule: str) -> None:
    spec = _spec_model()
    cfg = TrainConfig(output_dir=str(tmp_path), max_steps=3, grad_accum=1, save_interval=2, lr_schedule=schedule)
    result = train(spec, data, cfg, tokenizer=_Tokenizer())

    # Keep the same scheduler horizon, but make step 2 the latest checkpoint for auto-resume.
    final = Path(result["best_ckpt"]) / "trainer_state.pt"
    reference = final.rename(tmp_path / "uninterrupted.pt")
    train(spec, data, cfg, tokenizer=_Tokenizer())

    checkpoint = tmp_path / "iter_00000002" / "trainer_state.pt"
    load_spy.assert_called_once_with(str(checkpoint), map_location="cpu", weights_only=True)
    expected = torch.load(reference, map_location="cpu", weights_only=True)
    resumed = torch.load(final, map_location="cpu", weights_only=True)
    assert resumed["step"] == resumed["scheduler"]["last_epoch"] == 3
    assert resumed["optim"]["state"]
    torch.testing.assert_close(resumed, expected, rtol=0, atol=0)


def test_offline_shard_round_trip(tmp_path: Path, load_spy: Mock) -> None:
    spec = _spec_model()
    extractor = OfflineExtractor(spec, TrainConfig(output_dir=str(tmp_path)))
    batch = {
        "input_ids": torch.tensor([[1, 3, 5]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
        "loss_mask": torch.tensor([[0, 1, 1]]),
    }
    extractor.dump([batch])
    shard = extractor.load_shard(0)

    load_spy.assert_called_once_with(extractor._shard_path(0), map_location="cpu", weights_only=True)
    torch.testing.assert_close(shard, {**batch, "aux_hidden": spec.target(batch["input_ids"]).half()})


def test_export_restores_draft_from_trainer_checkpoint(tmp_path: Path, data: DataConfig, load_spy: Mock) -> None:
    trained = _spec_model()
    cfg = TrainConfig(output_dir=str(tmp_path), max_steps=1, grad_accum=1)
    checkpoint = train(trained, data, cfg, tokenizer=_Tokenizer())["best_ckpt"]
    restored = _spec_model()
    export_hf(restored, str(tmp_path / "export"), best_ckpt=checkpoint)

    load_spy.assert_called_once_with(str(Path(checkpoint) / "trainer_state.pt"), map_location="cpu", weights_only=True)
    torch.testing.assert_close(restored.draft.state_dict(), trained.draft.state_dict(), rtol=0, atol=0)


def test_export_rejects_pickled_callable(tmp_path: Path, load_spy: Mock) -> None:
    spec = _spec_model()
    checkpoint = tmp_path / "trainer_state.pt"
    # A harmless function reference in an unused field must still prevent loading the checkpoint.
    torch.save({"draft": spec.draft.state_dict(), "extra": math.sqrt}, checkpoint)
    with pytest.raises(pickle.UnpicklingError):
        export_hf(spec, str(tmp_path / "export"), best_ckpt=str(tmp_path))

    load_spy.assert_called_once_with(str(checkpoint), map_location="cpu", weights_only=True)
