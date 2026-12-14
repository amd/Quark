# Copyright(C) 2023-2026 Advanced Micro Devices Inc. All Rights Reserved.
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import torch
from numpy import ndarray
from onnx import ModelProto
from packaging.version import Version
from torch import Tensor

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


class TargetPyVaiswApiVersion:
    _api_tiny_changelog = {"1.1": "DeepQuantization - learning scopes & tweaks"}
    _max_pyvaisw_api_version = Version("1.1")
    _version: Version | None = None

    @classmethod
    def get_target_pyvaisw_api_version(cls) -> Version:
        import pyvaisw.embedded_quant as embedded_quant

        if hasattr(embedded_quant, "__version__"):
            _current_pyvaisw_api_version = Version(embedded_quant.__version__)
        else:
            _current_pyvaisw_api_version = Version("1.0")

        if _current_pyvaisw_api_version == cls._max_pyvaisw_api_version:
            _version = _current_pyvaisw_api_version
            logger.info(f"Quark will use PyVaisw API version = {_version}.")
        elif _current_pyvaisw_api_version.major != cls._max_pyvaisw_api_version.major:
            raise AssertionError(
                f"PyVaisw API version {_current_pyvaisw_api_version} "
                f"and Quark supported version {cls._max_pyvaisw_api_version} "
                f"have different major version and are not compatible."
            )
        elif _current_pyvaisw_api_version <= cls._max_pyvaisw_api_version:
            _version = _current_pyvaisw_api_version
            lost_features = []
            for v in sorted(cls._api_tiny_changelog):
                if _version < Version(v):
                    lost_features.append(f"version {v}\n{cls._api_tiny_changelog[v]}")
            lost_features_str = "\n".join(lost_features)
            logger.warning(
                f"Quark will use PyVaisw API version = {_version} "
                f"(Quark support up to {cls._max_pyvaisw_api_version})."
                f"\nmissing features:"
                f"\n{lost_features_str}"
            )
        else:
            _version = cls._max_pyvaisw_api_version
            logger.warning(
                f"Quark will use PyVaisw API version = {_version} (Vaisw API is {_current_pyvaisw_api_version})."
            )
        return _version

    @classmethod
    def version(cls) -> Version:
        if cls._version is None:
            cls._version = cls.get_target_pyvaisw_api_version()
        return cls._version


def build_deep_quantization_cfg(
    # Data
    nb_images: int = 100,
    data_splitting_ratio: float = 0.8,
    training_batch_size: int = 1,
    validation_batch_size: int = 1,
    # Training
    nb_epochs: int = 100,
    learning_rate: float = 1e-5,
    learning_rate_decay: float = 5.0,
    quantizer_learning_rate: float = 1e-5,
    time_limit: float = 0.0,
    early_stopping_patience: int = 5,
    early_stopping_min_learning_rate: float = 1e-8,
    # Loss & tweaks
    layer_loss_factor: float = 0.7,
    injection_proba: float = 0.0,
    injection_factor: float = 0.0,
    leaves_mode_float: bool = False,
    loss_factor_1: float = 0.0,
    loss_factor_2: float = 0.0,
    loss_factor_3: float = 0.0,
    loss_target_op_types: str = "all",
    loss_scope_pattern: str = "",
    param_scope_pattern: str = "",
    loss_inner_type: str = "l2",
    loss_leaf_type: str = "l2",
) -> Any:
    """
    Return a Deep quantization configuration.

    Args:
        nb_images (int): Nb images for training and validation.
        data_splitting_ratio (float): Data splitting ratio for training/validation.
        training_batch_size (int): Training batch size.
        validation_batch_size (int): Validation batch size.
        nb_epochs (int): Number of epochs.
        learning_rate (float): Learning rate.
        learning_rate_decay (float): Decay factor for the learning rate after a stall.
        quantizer_learning_rate (float): Learning rate for quantizer training.
        time_limit (float): Stop training once limit passed.
            Value 0 means no limit. Time unit is minute.
        early_stopping_patience (int): Number of checks with no improvement
            after which training will be stopped. -1 is infinite patience.
        early_stopping_min_learning_rate (float): Stop training when the learning rate drops
            below this threshold. Value None means no limit.
        layer_loss_factor (float): Proportion of the loss allocated to intermediate layers.
        injection_proba (float): Probability that the reference is injected in the trained graph.
        injection_factor (float): Proportion of the reference
            that is always injected in the trained graph.
        leaves_mode_float (bool): If true we remove op and act quantizers
            from leaves during training.
        loss_factor_1 (float): Loss factor for weight/bias differences.
        loss_factor_2 (float): Loss factor for quantized weight/bias differences.
        loss_factor_3 (float): Loss factor for weight/bias gradient.
        loss_target_op_types (str): Operators included in the loss: "all", "auto", or
            a semicolon-separated list of IRIZ OpType names, e.g. "conv;linear".
        loss_scope_pattern (str): Regex selecting operator ids contributing to the loss
            and gradient flow. Empty means all operators.
        param_scope_pattern (str): Regex selecting operator ids whose parameters are
            trained, independently of the loss scope. Empty means all operators.
        loss_inner_type (str): Reconstruction loss for intermediate operators.
            Defaults to "l2"; accepts the DeepQ loss registry's supported types.
        loss_leaf_type (str): Reconstruction loss for graph outputs.
            Defaults to "l2"; accepts the DeepQ loss registry's supported types.

    Notes:
        uses pyvaisw pkg API
    """
    _version = TargetPyVaiswApiVersion.version()
    from pyvaisw.embedded_quant import build_deep_quantization_cfg

    if _version == Version("1.0"):
        cfg = build_deep_quantization_cfg(
            # Data
            nb_images=nb_images,
            data_splitting_ratio=data_splitting_ratio,
            training_batch_size=training_batch_size,
            validation_batch_size=validation_batch_size,
            # Training
            nb_epochs=nb_epochs,
            learning_rate=learning_rate,
            learning_rate_decay=learning_rate_decay,
            quantizer_learning_rate=quantizer_learning_rate,
            time_limit=time_limit,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_learning_rate=early_stopping_min_learning_rate,
            # Loss & tweaks
            layer_loss_factor=layer_loss_factor,
            injection_proba=injection_proba,
            injection_factor=injection_factor,
            leaves_mode_float=leaves_mode_float,
            loss_factor_1=loss_factor_1,
            loss_factor_2=loss_factor_2,
            loss_factor_3=loss_factor_3,
        )
        return cfg
    elif _version == Version("1.1"):
        cfg = build_deep_quantization_cfg(
            # Data
            nb_images=nb_images,
            data_splitting_ratio=data_splitting_ratio,
            training_batch_size=training_batch_size,
            validation_batch_size=validation_batch_size,
            # Training
            nb_epochs=nb_epochs,
            learning_rate=learning_rate,
            learning_rate_decay=learning_rate_decay,
            quantizer_learning_rate=quantizer_learning_rate,
            time_limit=time_limit,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_learning_rate=early_stopping_min_learning_rate,
            # Loss & tweaks
            layer_loss_factor=layer_loss_factor,
            injection_proba=injection_proba,
            injection_factor=injection_factor,
            leaves_mode_float=leaves_mode_float,
            loss_factor_1=loss_factor_1,
            loss_factor_2=loss_factor_2,
            loss_factor_3=loss_factor_3,
            # scopes & tweaks
            loss_target_op_types=loss_target_op_types,
            loss_scope_pattern=loss_scope_pattern,
            param_scope_pattern=param_scope_pattern,
            loss_inner_type=loss_inner_type,
            loss_leaf_type=loss_leaf_type,
        )
        return cfg
    else:
        raise AssertionError(f"PyVaisw API version {_version} not handled")


def run_deep_quantization(
    iriz_graph: Any,
    standalone_deepq_cfg: Any,
    input_data_iterator: Iterator[Tensor | ndarray | list[Tensor | ndarray]] | None,
    base_working_dir: str | None = None,
    clean_workspace: bool = False,
) -> Any:
    """
    Run VAISW deep quantization (distillation finetuning on whole graph).

    Args:
        iriz_graph (Graph): given IRIZ graph to finetune.
        standalone_deepq_cfg: deep quantization configuration, see ``build_deep_quantization_cfg``.
        input_data_iterator: iterator of input data for finetuning
            (each iteration return a batch-1 input).
            Usage of real data is strongly recommended.
            If None, use generated random data.
        base_working_dir (str | None): optional path for writing files (IRIZ graphs, plots, etc.)
        clean_workspace (bool): if True, clean working directory after operations.

    Returns:
        Graph: A finetuned IRIZ graph.

    Notes:
        uses pyvaisw pkg API
    """
    _version = TargetPyVaiswApiVersion.version()
    if not Version("1.0") <= _version <= Version("1.1"):
        raise AssertionError(f"PyVaisw API version {_version} not handled")
    from pyvaisw.embedded_quant import run_deep_quantization

    return run_deep_quantization(
        iriz_graph,
        standalone_deepq_cfg,
        input_data_iterator,
        base_working_dir,
        clean_workspace,
    )


def parse_input_infos(
    onnx_model_or_iriz_graph: ModelProto | Any,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """
    Parse input information on an ONNX model / IRIZ graph inputs.

    Args:
        onnx_model_or_iriz_graph (ModelProto | Graph): a given ONNX model / IRIZ graph.

    Returns:
        A dictionary with shape and data type for each input.
    """
    _version = TargetPyVaiswApiVersion.version()
    if not Version("1.0") <= _version <= Version("1.1"):
        raise AssertionError(f"PyVaisw API version {_version} not handled")
    from pyvaisw.embedded_quant import parse_input_infos

    return parse_input_infos(
        onnx_model_or_iriz_graph,
    )


def onnx_to_iriz(onnx_model: ModelProto) -> Any:
    """
    Convert an ONNX model into an IRIZ graph (VAISW internal representation for models).
    Returned graph is an equivalent to the ONNX model
    and can be run with pytorch via a dedicated functions.

    Args:
        onnx_model (ModelProto): given ONNX model to convert.

    Returns:
        Graph: An IRIZ graph.

    Notes:
        uses pyvaisw pkg API
    """
    _version = TargetPyVaiswApiVersion.version()
    if not Version("1.0") <= _version <= Version("1.1"):
        raise AssertionError(f"PyVaisw API version {_version} not handled")
    from pyvaisw.embedded_quant import onnx_to_iriz

    return onnx_to_iriz(onnx_model)


def iriz_to_onnx(
    iriz_graph: Any,
    input_data: dict[str, Tensor | ndarray] | list[Tensor | ndarray] | None,
    output_path: str | Path | None = None,
    export_opset: int = 17,
    warn_name_change: bool = True,
) -> ModelProto | None:
    """
    Convert an IRIZ graph to an ONNX model.
    Returns detected custom quantization ops from ONNX (e.g. QuantizeLinear)
    and from Quark (e.g. BFPQuantizeDequantize).
    Uses pytorch.onnx export functions with special onnxscript translations.

    Args:
        iriz_graph (Graph): given IRIZ graph to convert.
        input_data: data for pytorch.onnx export.
            Better use real data. If None, use generated random data.
        output_path (str | Path): the ONNX model will be written on the given path if given.
            If path is None, the function will return the model instead.
        export_opset (int): target ONNX opset.
        warn_name_change (bool): if True, warn if the output ONNX model
            have different input / output names.

    Returns:
        ModelProto | None: the converted ONNX ModelProto if no output_path is given.

    Notes:
        export_opset is locked to 17 in this version.
        uses pyvaisw pkg API
    """
    _version = TargetPyVaiswApiVersion.version()
    if not Version("1.0") <= _version <= Version("1.1"):
        raise AssertionError(f"PyVaisw API version {_version} not handled")
    from pyvaisw.embedded_quant import iriz_to_onnx

    return iriz_to_onnx(
        iriz_graph,
        input_data,
        output_path,
        export_opset,
        warn_name_change,
    )


def run_iriz_graph(
    iriz_graph: Any,
    input_data: dict[str, Tensor],
) -> dict[str, Tensor]:
    """
    Run an IRIZ graph with given inputs.

    Args:
        iriz_graph (Graph): a given IRIZ graph to run.
        input_data (dict[str, Tensor]): torch input data associated with all input names.

    Returns:
        dict[str, Tensor]: execution output.
    """
    _version = TargetPyVaiswApiVersion.version()
    if not Version("1.0") <= _version <= Version("1.1"):
        raise AssertionError(f"PyVaisw API version {_version} not handled")
    from pyvaisw.embedded_quant import run_iriz_graph

    return run_iriz_graph(
        iriz_graph,
        input_data,
    )


def onnx_iriz_equivalence(
    graph1: ModelProto | Any,
    graph2: ModelProto | Any,
    input_data: dict[str, Tensor | ndarray] | list[Tensor | ndarray] | None,
    comparison_fnc: Callable[[Tensor, Tensor], bool] | None = None,
    strict: bool = False,
) -> bool:
    """
    Test equivalence between two graph (ONNX model or IRIZ graph).
    Equivalence is met if all outputs are equivalent
    (torch.allclose by default, can be overridden).

    Args:
        graph1 (ModelProto | Graph): first model to test.
        graph2 (ModelProto | Graph): second model to test.
        input_data: input data for both model runs.
            Usage of real data is strongly recommended.
            If None, use generated random data.
        comparison_fnc (Callable | None): optional custom function to compare outputs.
            Function signature: equivalence(torch_tensor1, torch_tensor2) -> bool.
        strict (bool): if True, ensure that both graph have the same input / output names.

    Returns:
        bool: True if equivalence is checked, False otherwise.
    """
    _version = TargetPyVaiswApiVersion.version()
    if not Version("1.0") <= _version <= Version("1.1"):
        raise AssertionError(f"PyVaisw API version {_version} not handled")
    from pyvaisw.embedded_quant import onnx_iriz_equivalence

    return onnx_iriz_equivalence(
        graph1,
        graph2,
        input_data,
        comparison_fnc,
        strict,
    )


def set_verbose(info: bool = True) -> None:
    """
    Sets embedded quant functions verbose level.

    Args:
        info (bool): True to enable info logging

    Notes:
        uses pyvaisw pkg API
    """
    _version = TargetPyVaiswApiVersion.version()
    if not Version("1.0") <= _version <= Version("1.1"):
        raise AssertionError(f"PyVaisw API version {_version} not handled")
    from pyvaisw.embedded_quant import set_verbose

    set_verbose(info)
