# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared fixtures for all embedded_quant tests."""

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
from onnxruntime.quantization.calibrate import CalibrationDataReader

from quark.contrib.embedded_quant.utils.generate_qconfig import generate_qconfig
from quark.onnx import ModelQuantizer

# Do not skip from here, e.g. with pytest.importorskip("pyvaisw"): when this folder is given
# on the pytest command line, pytest aborts the whole session if this conftest raises Skipped.
# The test modules that need pyvaisw skip themselves instead. Do not install packages from
# here either: contrib__embedded_quant__unittest.yml installs pyvaisw before running pytest.

_INPUT_NAME = "input"


class TwoBranchModel(nn.Module):
    """Small two-branch model with Conv + ReLU + Concat.

    Architecture:
        input (1, 3, 32, 32)
            │
            ├──→ Conv(3→8, 3x3, pad=1) → ReLU → branch_a (1, 8, 32, 32)
            │
            └──→ Conv(3→8, 3x3, pad=1) → ReLU → branch_b (1, 8, 32, 32)
                                                      │
                                              Concat(dim=1)
                                                      │
                                             output (1, 16, 32, 32)
    """

    def __init__(self) -> None:
        super().__init__()
        self.branch_a = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1, bias=True),
            nn.ReLU(),
        )
        self.branch_b = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1, bias=True),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.branch_a(x)
        b = self.branch_b(x)
        return torch.cat([a, b], dim=1)


class NumpyCalibrationDataReader(CalibrationDataReader):
    """Minimal calibration data reader backed by a single numpy input batch."""

    def __init__(self, input_name: str, input_array: np.ndarray[Any, Any]) -> None:
        self._input_name = input_name
        self._input_array = input_array.astype(np.float32)
        self._consumed = False

    def get_next(self) -> dict[str, np.ndarray[Any, Any]] | None:
        if self._consumed:
            return None
        self._consumed = True
        return {self._input_name: self._input_array}

    def rewind(self) -> None:
        self._consumed = False


def import_onnx_to_iriz(onnx_model_path: Path, iriz_model_path: Path) -> Path:
    """Convert an ONNX model file to Iriz format and write it to disk.

    Args:
        onnx_model_path: Path to the source ONNX model file.
        iriz_model_path: Destination path for the output Iriz file.

    Returns:
        The resolved absolute path to the written Iriz file.
    """
    from pyvaisw.iriz import write_iriz

    from quark.contrib.embedded_quant.utils import onnx_to_iriz

    onnx_model = onnx.load(str(onnx_model_path))
    iriz_model = onnx_to_iriz(onnx_model)
    iriz_path = os.path.abspath(iriz_model_path)
    write_iriz(iriz_model, iriz_path)
    return Path(iriz_path)


@pytest.fixture(scope="session")
def two_branch_model() -> TwoBranchModel:
    """Two-branch model instance in evaluation mode."""
    torch.manual_seed(42)
    model = TwoBranchModel()
    model.eval()
    return model


@pytest.fixture(scope="session")
def dummy_input() -> torch.Tensor:
    """Dummy input tensor (batch=1, C=3, H=32, W=32)."""
    torch.manual_seed(0)
    return torch.randn(1, 3, 32, 32)


@pytest.fixture(scope="session")
def calibration_data_reader(dummy_input: torch.Tensor) -> NumpyCalibrationDataReader:
    """Calibration data reader for Quark quantization."""
    input_array = dummy_input.detach().cpu().numpy()
    return NumpyCalibrationDataReader(_INPUT_NAME, input_array)


@pytest.fixture(scope="session")
def exported_onnx_path(two_branch_model: TwoBranchModel, dummy_input: torch.Tensor) -> Path:
    """Export the PyTorch model to ONNX in a session-scoped temporary directory.

    opset_version is set to 18 because PyTorch 2.9+ defaults to opset 18
    internally and would silently upgrade a requested opset 17, emitting a
    warning. Using 18 explicitly keeps the export warning-free while
    remaining fully supported by the Iriz ONNX parser.
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="quark_iriz_test_"))
    onnx_path = tmp_dir / "two_branch_model.onnx"

    torch.onnx.export(
        two_branch_model,
        dummy_input,
        str(onnx_path),
        opset_version=18,
        input_names=[_INPUT_NAME],
        output_names=["output"],
        dynamo=True,
    )

    assert onnx_path.is_file(), f"ONNX export failed: {onnx_path} not found."
    return onnx_path


@pytest.fixture(scope="session")
def quark_vint8_quantized_onnx_path(
    exported_onnx_path: Path,
    calibration_data_reader: NumpyCalibrationDataReader,
) -> Path:
    """Quantize the exported ONNX model with Quark VINT8."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="quark_vint8_test_"))
    quantized_path = tmp_dir / "two_branch_model_vint8.onnx"

    quantizer = ModelQuantizer(generate_qconfig(exported_onnx_path, "VINT8"))
    calibration_data_reader.rewind()
    quantizer.quantize_model(
        model_input=exported_onnx_path,
        model_output=quantized_path,
        calibration_data_reader=calibration_data_reader,
    )

    assert quantized_path.is_file(), f"VINT8 quantized ONNX file not found: {quantized_path}"
    return quantized_path


@pytest.fixture(scope="session")
def quark_vint8_quantized_iriz_path(quark_vint8_quantized_onnx_path: Path) -> Path:
    """Convert the Quark VINT8-quantized ONNX model to Iriz format."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="quark_vint8_iriz_test_"))
    iriz_path = tmp_dir / "two_branch_model_vint8.iriz"

    import_onnx_to_iriz(quark_vint8_quantized_onnx_path, iriz_path)

    assert iriz_path.is_file(), f"VINT8 quantized Iriz file not found: {iriz_path}"
    return iriz_path


@pytest.fixture(scope="session")
def quark_mx6_quantized_onnx_path(
    exported_onnx_path: Path,
    calibration_data_reader: NumpyCalibrationDataReader,
) -> Path:
    """Quantize the exported ONNX model with Quark MX6."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="quark_mx6_test_"))
    quantized_path = tmp_dir / "two_branch_model_mx6.onnx"

    quantizer = ModelQuantizer(generate_qconfig(onnx.load(str(exported_onnx_path)), "MX6"))
    calibration_data_reader.rewind()
    quantizer.quantize_model(
        model_input=exported_onnx_path,
        model_output=quantized_path,
        calibration_data_reader=calibration_data_reader,
    )

    assert quantized_path.is_file(), f"MX6 quantized ONNX file not found: {quantized_path}"
    return quantized_path


@pytest.fixture(scope="session")
def quark_mx6_quantized_iriz_path(quark_mx6_quantized_onnx_path: Path) -> Path:
    """Convert the Quark MX6-quantized ONNX model to Iriz format."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="quark_mx6_iriz_test_"))
    iriz_path = tmp_dir / "two_branch_model_mx6.iriz"

    import_onnx_to_iriz(quark_mx6_quantized_onnx_path, iriz_path)

    assert iriz_path.is_file(), f"MX6 quantized Iriz file not found: {iriz_path}"
    return iriz_path


@pytest.fixture(scope="function")
def tmp_workspace(tmp_path: Path) -> Path:
    """Isolated temporary directory per test (provided by pytest)."""
    workspace = tmp_path / "iriz_workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace
