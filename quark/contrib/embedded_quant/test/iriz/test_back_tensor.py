# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
import torch

from quark.contrib.embedded_quant._pyvaisw import PYVAISW_MISSING_MESSAGE

pytest.importorskip("pyvaisw", reason=PYVAISW_MISSING_MESSAGE)

from pyvaisw.utils import BTensor  # noqa: E402


class TestBTensorConversions:
    """Additional coverage for BTensor conversion paths."""

    def test_from_numpy_1d_get_numpy(self) -> None:
        """BTensor created from 1D numpy array must round-trip correctly."""
        arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        bt = BTensor(arr)
        result = bt.get_numpy()
        np.testing.assert_array_equal(result, arr)

    def test_from_numpy_2d_get_torch(self) -> None:
        """BTensor created from 2D numpy array must convert to torch correctly."""
        arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        bt = BTensor(arr)
        result = bt.get_torch(torch.device("cpu"))
        expected = torch.from_numpy(arr)
        assert torch.allclose(result, expected)

    def test_from_torch_get_numpy(self) -> None:
        """BTensor created from torch tensor must convert to numpy correctly."""
        t = torch.tensor([5.0, 6.0, 7.0], dtype=torch.float32)
        bt = BTensor(t)
        result = bt.get_numpy()
        np.testing.assert_array_almost_equal(result, t.numpy())

    def test_from_torch_get_torch_same_device(self) -> None:
        """BTensor.get_torch() must return the original tensor on the same device."""
        t = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
        bt = BTensor(t)
        result = bt.get_torch(torch.device("cpu"))
        assert torch.allclose(result, t)

    def test_ndim_from_numpy(self) -> None:
        """BTensor.ndim must reflect the number of dimensions of the source array."""
        arr = np.zeros((2, 3, 4), dtype=np.float32)
        bt = BTensor(arr)
        assert bt.ndim == 3

    def test_ndim_from_torch(self) -> None:
        """BTensor.ndim must reflect the number of dimensions of the source tensor."""
        t = torch.zeros(5, 6)
        bt = BTensor(t)
        assert bt.ndim == 2

    def test_shape_from_numpy(self) -> None:
        """BTensor.shape must match the source numpy array shape."""
        arr = np.zeros((4, 8), dtype=np.float32)
        bt = BTensor(arr)
        assert bt.shape == [4, 8]

    def test_shape_from_torch(self) -> None:
        """BTensor.shape must match the source torch tensor shape."""
        t = torch.zeros(3, 7)
        bt = BTensor(t)
        assert bt.shape == [3, 7]
