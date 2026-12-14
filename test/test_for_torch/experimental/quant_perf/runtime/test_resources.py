#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Physical device selection without initializing an accelerator."""

import pytest

from quark.experimental.torch.quant_perf.runtime.resources import configure_gpu_visibility


@pytest.mark.parametrize("mask", ["1,2,4,6", "6,4,2,1"])
def test_noncontiguous_allocation_preserves_physical_order(mask):
    env = {"ROCR_VISIBLE_DEVICES": mask}
    configure_gpu_visibility(env, gpu_id=int(mask.split(",")[0]), gpu_count=4)
    assert env["ROCR_VISIBLE_DEVICES"] == mask


def test_noncontiguous_allocation_can_start_at_a_later_physical_gpu():
    env = {"ROCR_VISIBLE_DEVICES": "1,2,4,6,7"}
    configure_gpu_visibility(env, gpu_id=2, gpu_count=3)
    assert env["ROCR_VISIBLE_DEVICES"] == "2,4,6"


def test_noncontiguous_allocation_folds_hip_indices_once():
    env = {"ROCR_VISIBLE_DEVICES": "1,2,4,6", "HIP_VISIBLE_DEVICES": "1,2,3"}
    configure_gpu_visibility(env, gpu_id=2, gpu_count=3)
    assert env == {"ROCR_VISIBLE_DEVICES": "2,4,6"}


@pytest.mark.parametrize("gpu_id,count", [(0, 1), (1, 5), (6, 2)])
def test_noncontiguous_allocation_rejects_unavailable_devices(gpu_id, count):
    env = {"ROCR_VISIBLE_DEVICES": "1,2,4,6"}
    with pytest.raises(ValueError, match="outside the visible device allocation"):
        configure_gpu_visibility(env, gpu_id=gpu_id, gpu_count=count)
    assert env == {"ROCR_VISIBLE_DEVICES": "1,2,4,6"}


def test_noncontiguous_allocation_cannot_escape_hip_mask():
    env = {"ROCR_VISIBLE_DEVICES": "1,2,4,6", "HIP_VISIBLE_DEVICES": "0,1"}
    with pytest.raises(ValueError, match="outside the visible device allocation"):
        configure_gpu_visibility(env, gpu_id=1, gpu_count=4)


@pytest.mark.parametrize("mask", ["1,1,4,6", "GPU-uuid,2,4,6"])
def test_allocation_rejects_duplicate_or_nonphysical_ids(mask):
    with pytest.raises(ValueError, match="ROCR_VISIBLE_DEVICES"):
        configure_gpu_visibility({"ROCR_VISIBLE_DEVICES": mask}, gpu_id=1, gpu_count=1)
