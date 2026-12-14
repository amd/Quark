# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Numerical equivalence helpers between ONNX and Iriz models.

This module is a thin wrapper around ``pyvaisw.embedded_quant.onnx_iriz_equivalence``.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch

from quark.contrib.embedded_quant._pyvaisw import raise_pyvaisw_import_error

try:
    import pyvaisw  # noqa: F401
except ModuleNotFoundError as error:
    raise_pyvaisw_import_error(error)

from pyvaisw.iriz import Graph, read_iriz

from quark.contrib.embedded_quant.utils import onnx_iriz_equivalence, parse_input_infos, run_iriz_graph


def run_iriz_path_inference(iriz_path: str | Path, input_array: np.ndarray | torch.Tensor) -> list[np.ndarray]:
    """
    Run iriz Graph stored in iriz_path
    Delegates to ``pyvaisw.embedded_quant.run_iriz_graph``

    Args:
            iriz_path: path to iriz graph
            onnx_model_or_path: ONNX model to compare against. Accepted as a
            input_array: Input data for inference. Accepted as a numpy array or
                torch tensor.
    """
    iriz_path_str = str(iriz_path)
    iriz_graph: Graph = read_iriz(iriz_path_str)
    if isinstance(input_array, np.ndarray):
        input_tensor = torch.from_numpy(input_array.copy()).float()
    else:
        input_tensor = input_array.float()
    onnx_infos = parse_input_infos(iriz_graph)
    input_data = dict.fromkeys(onnx_infos, input_tensor)
    out = run_iriz_graph(iriz_graph, input_data)
    return list(out.values())


def check_iriz_graph_equivalence(
    graph: Graph,
    onnx_model_or_path: Path | str | onnx.ModelProto,
    input_array: np.ndarray | torch.Tensor,
    *,
    rtol: float = 1e-3,
    atol: float = 1e-4,
) -> None:
    """Check that an in-memory Iriz graph is numerically equivalent to an ONNX model.

    Delegates to ``pyvaisw.embedded_quant.onnx_iriz_equivalence`` with a
    ``torch.allclose``-based comparison using the provided tolerances.

    Args:
        graph: In-memory Iriz graph to evaluate.
        onnx_model_or_path: ONNX model to compare against. Accepted as a
            file path (:class:`str` / :class:`~pathlib.Path`) or an
            in-memory :class:`onnx.ModelProto`.
        input_array: Input data for inference. Accepted as a numpy array or
            torch tensor.
        rtol: Relative tolerance forwarded to :func:`torch.allclose`.
        atol: Absolute tolerance forwarded to :func:`torch.allclose`.

    Raises:
        AssertionError: If the outputs of the two models differ beyond the
            specified tolerances, or if their shapes / dtypes do not match.
    """
    if isinstance(onnx_model_or_path, (str, Path)):  # noqa: UP038
        onnx_model = onnx.load(str(onnx_model_or_path))
    else:
        onnx_model = onnx_model_or_path

    if isinstance(input_array, np.ndarray):
        input_tensor = torch.from_numpy(input_array.copy()).float()
    else:
        input_tensor = input_array.float()

    onnx_infos = parse_input_infos(onnx_model)
    input_data = dict.fromkeys(onnx_infos, input_tensor)

    def _allclose(t1: torch.Tensor, t2: torch.Tensor) -> bool:
        return torch.allclose(t1.float(), t2.float(), rtol=rtol, atol=atol)

    equivalent = onnx_iriz_equivalence(
        graph1=onnx_model,
        graph2=graph,
        input_data=input_data,
        comparison_fnc=_allclose,
    )

    if not equivalent:
        raise AssertionError(
            f"Numerical divergence between Iriz graph and ONNX Runtime outputs (rtol={rtol}, atol={atol})."
        )


def check_iriz_equivalence(
    iriz_path: Path,
    onnx_path: Path,
    input_array: np.ndarray | torch.Tensor,
    *,
    rtol: float = 1e-3,
    atol: float = 1e-4,
) -> None:
    """Check that an Iriz model file is numerically equivalent to an ONNX model file.

    Convenience wrapper around :func:`check_iriz_graph_equivalence` that loads
    the Iriz model from disk before comparison.

    Args:
        iriz_path: Path to the Iriz model file.
        onnx_path: Path to the ONNX model file.
        input_array: Input data for inference.
        rtol: Relative tolerance.
        atol: Absolute tolerance.
    """
    graph = read_iriz(str(iriz_path))
    check_iriz_graph_equivalence(
        graph,
        onnx_path,
        input_array,
        rtol=rtol,
        atol=atol,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Path validation
# ─────────────────────────────────────────────────────────────────────────────


# Path validation
# ─────────────────────────────────────────────────────────────────────────────


def validate_paths(args: argparse.Namespace) -> None:
    """Validate that input paths exist and create the output directory.

    Args:
        args: Parsed CLI arguments.

    Raises:
        FileNotFoundError:   If the input ONNX model file does not exist.
        NotADirectoryError:  If the calibration data folder does not exist.
        ValueError:          If ``--eval`` is set but required arguments are missing.
    """
    input_model_path = Path(args.input_model_path) if args.input_model_path else None

    if input_model_path is not None and not input_model_path.is_file():
        raise FileNotFoundError(f"Input ONNX model not found: {input_model_path}")

    if args.calib_data_path is not None:
        calib_data_path = Path(args.calib_data_path)
        if not calib_data_path.is_dir():
            raise NotADirectoryError(f"Calibration image folder not found: {calib_data_path}")

    if getattr(args, "eval", False):
        eval_data_path = getattr(args, "eval_data_path", None)
        if eval_data_path is not None and not Path(eval_data_path).is_dir():
            raise NotADirectoryError(f"Evaluation data folder not found: {eval_data_path}")
        if getattr(args, "model_name", None) is None:
            raise ValueError("--eval requires --model_name to resolve the timm preprocessing pipeline.")

    Path(args.output_model_path).parent.mkdir(parents=True, exist_ok=True)
