#
# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import pytest
import torch
from torch import nn

from quark.torch.algorithm.awq.utils import align_attention_mask_with_input


class DummyModel(nn.Module):
    """A dummy model to simulate forward signature."""

    def forward(self, x, attention_mask=None, unused_arg=None):
        return x


@pytest.fixture
def model():
    return DummyModel()


def test_filtering_logic(model):
    """Test if the function correctly filters out kwargs not in forward signature."""
    kwargs = {"attention_mask": torch.ones(1, 5), "invalid_arg": 100}
    filtered = align_attention_mask_with_input(model, kwargs)

    assert "attention_mask" in filtered
    assert "invalid_arg" not in filtered


def test_perfect_multiple_repeat(model):
    """Test Case: input_batch (4) is a perfect multiple of mask_batch (2)."""
    inp = torch.randn(4, 10)
    # Mask batch size is 2
    mask = torch.tensor([[1, 1], [0, 0]])
    kwargs = {"attention_mask": mask}

    result = align_attention_mask_with_input(model, kwargs, inp)
    updated_mask = result["attention_mask"]

    assert updated_mask.shape[0] == 4
    # Check if it's repeated: [1,1, 0,0, 1,1, 0,0]
    expected = torch.tensor([[1, 1], [0, 0], [1, 1], [0, 0]])
    assert torch.equal(updated_mask, expected)


def test_remainder_patching(model):
    """Test Case: input_batch (5) needs repeat (2*2) + patching (1)."""
    inp = torch.randn(5, 10)
    # Mask batch size is 2: [M0, M1]
    mask = torch.tensor([[1, 0], [0, 1]])
    kwargs = {"attention_mask": mask}

    result = align_attention_mask_with_input(model, kwargs, inp)
    updated_mask = result["attention_mask"]

    assert updated_mask.shape[0] == 5
    # Expected: [M0, M1] (repeat) + [M0, M1] (repeat) + [M0] (patch from index 0)
    expected = torch.tensor(
        [
            [1, 0],
            [0, 1],  # First repeat
            [1, 0],
            [0, 1],  # Second repeat
            [1, 0],  # Patch using mask[0]
        ]
    )
    assert torch.equal(updated_mask, expected)


def test_high_dimension_mask(model):
    """Test if it works with 4D attention masks (e.g., [batch, heads, seq, seq])."""
    inp = torch.randn(3, 10)
    # Mask: [2, 1, 4, 4]
    mask = torch.ones(2, 1, 4, 4)
    mask[0] = mask[0] * 0  # Make first sample distinct
    kwargs = {"attention_mask": mask}

    result = align_attention_mask_with_input(model, kwargs, inp)
    updated_mask = result["attention_mask"]

    assert updated_mask.shape == (3, 1, 4, 4)
    # The 3rd sample should be a copy of mask[0]
    assert torch.equal(updated_mask[2], mask[0])


def test_value_error_on_smaller_input(model):
    """Test if it raises ValueError when input batch < mask batch."""
    inp = torch.randn(2, 10)
    mask = torch.ones(4, 10)
    kwargs = {"attention_mask": mask}

    with pytest.raises(ValueError, match="indicates an abnormal shape mismatch"):
        align_attention_mask_with_input(model, kwargs, inp)


def test_no_input_provided(model):
    """Test if it returns filtered kwargs unchanged when inp is None."""
    mask = torch.ones(2, 10)
    kwargs = {"attention_mask": mask}
    result = align_attention_mask_with_input(model, kwargs, inp=None)

    assert torch.equal(result["attention_mask"], mask)


# --- split rotary tables (pre-transformers-5 Gemma3) ------------------------------------------------
#
# There the decoder layer gets both tables and selects one by `self_attn.is_sliding`, while
# `Gemma3Attention.forward` takes a single *required* `position_embeddings`. These stand in for that
# shape so the regression is covered on any installed transformers.

_GLOBAL_ROPE = (torch.zeros(1, 4, 8), torch.zeros(1, 4, 8))
_LOCAL_ROPE = (torch.ones(1, 4, 8), torch.ones(1, 4, 8))
_SPLIT_KWARGS = {
    "position_embeddings_global": _GLOBAL_ROPE,
    "position_embeddings_local": _LOCAL_ROPE,
    "attention_mask": torch.ones(1, 1, 4, 4),
}


class SplitRopeAttention(nn.Module):
    """Stands in for a pre-transformers-5 ``Gemma3Attention``: one required ``position_embeddings``."""

    def __init__(self, is_sliding):
        super().__init__()
        self.is_sliding = is_sliding

    def forward(self, hidden_states, position_embeddings, attention_mask=None):
        return hidden_states


@pytest.mark.parametrize("is_sliding,expected", [(True, _LOCAL_ROPE), (False, _GLOBAL_ROPE)], ids=["sliding", "full"])
def test_split_rope_selects_table_by_is_sliding(is_sliding, expected):
    """A sliding layer must get the local table, a full-attention one the global table."""
    filtered = align_attention_mask_with_input(SplitRopeAttention(is_sliding), _SPLIT_KWARGS)

    assert filtered["position_embeddings"] is expected
    # The split names are not parameters of the attention forward and must not leak through.
    assert "position_embeddings_global" not in filtered
    assert "position_embeddings_local" not in filtered
    SplitRopeAttention(is_sliding)(torch.randn(1, 4, 8), **filtered)  # the call that used to raise


def test_split_rope_left_missing_when_module_cannot_say_which():
    """Without ``is_sliding`` there is no way to choose; leave it missing rather than guess wrong."""

    class NoIsSliding(SplitRopeAttention):
        def __init__(self):
            super().__init__(is_sliding=None)
            del self.is_sliding

    assert "position_embeddings" not in align_attention_mask_with_input(NoIsSliding(), _SPLIT_KWARGS)


@pytest.mark.parametrize(
    "present",
    [(), ("position_embeddings_global",), ("position_embeddings_local",)],
    ids=["neither", "global-only", "local-only"],
)
def test_split_rope_skipped_without_both_tables(present):
    """Only a complete split pair is the Gemma3 shape; anything else is left to the caller."""
    kwargs = {"attention_mask": torch.ones(1, 1, 4, 4), **{k: _SPLIT_KWARGS[k] for k in present}}

    filtered = align_attention_mask_with_input(SplitRopeAttention(is_sliding=True), kwargs)

    assert "position_embeddings" not in filtered


def test_split_rope_does_not_override_existing_position_embeddings():
    """transformers 5 supplies ``position_embeddings`` directly; filtering already handles it."""
    direct = (torch.full((1, 4, 8), 2.0), torch.full((1, 4, 8), 2.0))
    kwargs = {**_SPLIT_KWARGS, "position_embeddings": direct}

    filtered = align_attention_mask_with_input(SplitRopeAttention(is_sliding=True), kwargs)

    assert filtered["position_embeddings"] is direct


def test_split_rope_untouched_for_modules_not_taking_position_embeddings(model):
    """A decoder layer accepting the split names itself must keep them and gain nothing."""

    class SplitRopeDecoderLayer(nn.Module):
        def forward(self, hidden_states, position_embeddings_global, position_embeddings_local, attention_mask=None):
            return hidden_states

    filtered = align_attention_mask_with_input(SplitRopeDecoderLayer(), _SPLIT_KWARGS)
    assert filtered["position_embeddings_local"] is _LOCAL_ROPE
    assert "position_embeddings" not in filtered

    # And a module with neither (the DummyModel above) is unaffected.
    assert "position_embeddings" not in align_attention_mask_with_input(model, _SPLIT_KWARGS)
