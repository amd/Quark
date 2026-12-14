#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import pytest
from testing_algorithms_utils import HAS_TRAIN_SAMPLING_STRATEGY
from torch.utils.data import Dataset, Sampler, SequentialSampler
from transformers import Trainer


@pytest.fixture
def sequential_train_sampler(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    transformers < 5.0 has no `train_sampling_strategy="sequential"` and always draws training samples in random order.
    Patch the HF `Trainer` so that the order is the same as on transformers >= 5.0 with `get_sgd_training_args`.
    """
    if HAS_TRAIN_SAMPLING_STRATEGY:
        return

    def _get_train_sampler(self: Trainer, train_dataset: Dataset | None = None) -> Sampler:
        return SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)

    monkeypatch.setattr(Trainer, "_get_train_sampler", _get_train_sampler)
