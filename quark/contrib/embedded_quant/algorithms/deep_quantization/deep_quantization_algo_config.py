# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT


import argparse
import inspect
import tempfile
from collections.abc import Callable
from typing import Any

from quark.onnx import AlgoConfig
from quark.onnx.utils.system_utils import create_tmp_dir

# Loss options that pyvaisw 6.3 and older do not take (see DeepQuantizationAlgoConfig.loss_options_for).
_LOSS_OPTIONS = (
    "loss_target_op_types",
    "loss_scope_pattern",
    "param_scope_pattern",
    "loss_inner_type",
    "loss_leaf_type",
)


class EarlyStoppingConfig:
    """Configuration for the early stopping callback in Deep Quantization.

    Early stopping monitors the validation loss during the Deep
    Quantization training loop and halts training when no improvement
    is observed for a given number of consecutive checks, or when the
    learning rate drops below a minimum threshold.

    Attributes:
        patience: Number of consecutive validation checks with no
            improvement after which training is stopped. Pass ``-1``
            to disable early stopping entirely. Defaults to ``-1``.
        min_learning_rate: Training is halted when the learning rate
            decays below this value. Defaults to ``1e-8``.
    """

    def __init__(self, patience: int = -1, min_learning_rate: float = 1e-8) -> None:
        """Initialize EarlyStoppingConfig.

        Args:
            patience: Number of consecutive validation checks with no
                improvement after which training is stopped early.
                Pass ``-1`` to disable early stopping. Defaults to ``-1``.
            min_learning_rate: Training is stopped when the learning rate
                drops below this threshold. Must be strictly greater than
                ``0``. Defaults to ``1e-8``.
        """
        self.patience = patience
        self.min_learning_rate = min_learning_rate


class DeepQuantizationAlgoConfig(AlgoConfig):
    """Configuration for the Iriz-based deep quantization."""

    def __init__(
        self,
        # ── Topology ─────────────────────────────────────────────────────
        train_params: bool = True,
        train_quantizer: bool = False,
        # ── Data ─────────────────────────────────────────────────────────
        nb_images: int = 100,
        data_splitting_ratio: float = 0.8,
        training_batch_size: int = 1,
        validation_batch_size: int = 1,
        # ── Training ─────────────────────────────────────────────────────
        nb_epochs: int = 100,
        learning_rate: float = 1e-5,
        learning_rate_decay: float = 5.0,
        quantizer_learning_rate: float = 1e-5,
        time_limit: float = 0.0,
        # ── Loss ─────────────────────────────────────────────────────────
        layer_loss_factor: float = 0.7,
        loss_factor_1: float = 0.0,
        loss_factor_2: float = 0.0,
        loss_factor_3: float = 0.0,
        # Legacy/user-facing knobs
        deep_quant_alpha: float = 1.0,
        deep_quant_loss: str = "mse",
        # ── Injection ────────────────────────────────────────────────────
        injection_proba: float = 0.0,
        injection_factor: float = 0.0,
        # ── Misc ─────────────────────────────────────────────────────────
        leaves_mode_float: bool = False,
        # ── Early stopping ───────────────────────────────────────────────
        early_stopping_patience: int = 5,
        early_stopping_min_learning_rate: float = 1e-8,
        # ── Iriz-specific options ────────────────────────────────────────
        iriz_workspace: str | None = None,
        iriz_export_opset: int = 17,
        keep_intermediate_iriz_model: bool = False,
        *,
        loss_target_op_types: str = "all",
        loss_scope_pattern: str = "",
        param_scope_pattern: str = "",
        loss_inner_type: str = "l2",
        loss_leaf_type: str = "l2",
    ) -> None:
        """Initialize the Deep Quantization algorithm configuration.

        :param bool train_params: Whether to train the model parameters (weights
            and biases) during the deep quantization loop. Defaults to ``True``.
        :param bool train_quantizer: Whether to train the quantizer parameters
            during the deep quantization loop. Defaults to ``False``.
        :param int nb_images: Total number of calibration images used for
            training and validation combined. Defaults to ``100``.
        :param float data_splitting_ratio: Fraction of images allocated to the
            training set. The remainder is used for validation.
            Must be in ``(0.0, 1.0)``. Defaults to ``0.8``.
        :param int training_batch_size: Batch size used during the training
            phase of the deep quantization loop. Defaults to ``1``.
        :param int validation_batch_size: Batch size used during the validation
            phase of the deep quantization loop. Defaults to ``1``.
        :param int nb_epochs: Maximum number of training epochs. Early stopping
            may terminate the loop before this limit is reached.
            Defaults to ``100``.
        :param float learning_rate: Initial learning rate for model parameter
            updates. Defaults to ``1e-5``.
        :param float learning_rate_decay: Multiplicative decay factor applied to
            the learning rate after a stall in validation loss.
            Defaults to ``5.0``.
        :param float quantizer_learning_rate: Learning rate used specifically
            for quantizer parameter updates when ``train_quantizer`` is
            ``True``. Defaults to ``1e-5``.
        :param float time_limit: Maximum wall-clock time allowed for training,
            in minutes. A value of ``0.0`` disables the time limit.
            Defaults to ``0.0``.
        :param float layer_loss_factor: Weight allocated to intermediate-layer
            losses relative to the final output loss. A value of ``0.0`` uses
            only the output loss; ``1.0`` uses only intermediate-layer losses.
            Defaults to ``0.7``.
        :param float loss_factor_1: Additional loss factor weighting the
            difference between floating-point and quantized weights/biases.
            Defaults to ``0.0``.
        :param float loss_factor_2: Additional loss factor weighting the
            difference between quantized weights/biases across training steps.
            Defaults to ``0.0``.
        :param float loss_factor_3: Additional loss factor weighting the
            gradient of weights/biases. Defaults to ``0.0``.
        :param float deep_quant_alpha: Global scaling factor applied to the
            deep quantization loss. Defaults to ``1.0``.
        :param str deep_quant_loss: Loss function used during the deep
            quantization training loop. Supported values: ``"mse"``, ``"l1"``.
            Defaults to ``"mse"``.
        :param float injection_proba: Probability that the floating-point
            reference activations are injected into the quantized graph at
            each training step. Must be in ``[0.0, 1.0]``.
            Defaults to ``0.0``.
        :param float injection_factor: Fixed proportion of the floating-point
            reference activations always injected into the quantized graph,
            independently of ``injection_proba``. Must be in ``[0.0, 1.0]``.
            Defaults to ``0.0``.
        :param bool leaves_mode_float: When ``True``, the quantizers attached
            to leaf operators are removed during training so that only
            intermediate activations are quantized. Defaults to ``False``.
        :param int early_stopping_patience: Number of consecutive validation
            checks with no improvement after which training is stopped early.
            Pass ``-1`` to disable early stopping. Defaults to ``5``.
        :param float early_stopping_min_learning_rate: Training is stopped when
            the learning rate drops below this threshold.
            Defaults to ``1e-8``.
        :param str | None iriz_workspace: Path to the directory used to store
            temporary Iriz artifacts (intermediate models, plots, checkpoints).
            When ``None``, a temporary directory is created automatically.
            Defaults to ``None``.
        :param int iriz_export_opset: ONNX opset version used when re-exporting
            the fine-tuned Iriz graph to ONNX. Defaults to ``17``.
        :param bool keep_intermediate_iriz_model: When ``True``, intermediate
            Iriz model files written during the deep quantization loop are
            preserved on disk for debugging purposes. Defaults to ``False``.
        :param str loss_target_op_types: Operators included in the loss: ``"all"``,
            ``"auto"``, or a semicolon-separated list of IRIZ OpType names,
            such as ``"conv;linear"``. Defaults to ``"all"``.
        :param str loss_scope_pattern: Regex selecting operator ids contributing
            to the loss and gradient flow. Empty means all operators.
        :param str param_scope_pattern: Regex selecting operator ids whose
            parameters are trained, independently of the loss scope.
            Empty means all operators.
        :param str loss_inner_type: Reconstruction loss for intermediate
            operators, using a pyvaisw DeepQ loss type. Defaults to ``"l2"``.
        :param str loss_leaf_type: Reconstruction loss for graph outputs,
            using a pyvaisw DeepQ loss type. Defaults to ``"l2"``.
        """
        # Topology
        self.train_params = train_params
        self.train_quantizer = train_quantizer

        # Data
        self.nb_images = nb_images
        self.data_splitting_ratio = data_splitting_ratio
        self.training_batch_size = training_batch_size
        self.validation_batch_size = validation_batch_size

        # Training
        self.nb_epochs = nb_epochs
        self.learning_rate = learning_rate
        self.learning_rate_decay = learning_rate_decay
        self.quantizer_learning_rate = quantizer_learning_rate
        self.time_limit = time_limit

        # Loss
        self.layer_loss_factor = layer_loss_factor
        self.loss_factor_1 = loss_factor_1
        self.loss_factor_2 = loss_factor_2
        self.loss_factor_3 = loss_factor_3
        self.loss_target_op_types = loss_target_op_types
        self.loss_scope_pattern = loss_scope_pattern
        self.param_scope_pattern = param_scope_pattern
        self.loss_inner_type = loss_inner_type
        self.loss_leaf_type = loss_leaf_type

        # Optional user-facing aliases / knobs kept for compatibility
        self.deep_quant_alpha = deep_quant_alpha
        self.deep_quant_loss = deep_quant_loss

        # Injection
        self.injection_proba = injection_proba
        self.injection_factor = injection_factor

        # Misc
        self.leaves_mode_float = leaves_mode_float

        # Early stopping object expected by DeepQuantizer
        self.early_stopping = EarlyStoppingConfig(
            patience=early_stopping_patience,
            min_learning_rate=early_stopping_min_learning_rate,
        )

        # Iriz-specific options
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.iriz_workspace: str | None = None
        if iriz_workspace is None:
            self._tmp_dir = create_tmp_dir(prefix="iriz_deep_quant_")
            self.iriz_workspace = self._tmp_dir.name
        else:
            self.iriz_workspace = iriz_workspace

        self.iriz_export_opset = iriz_export_opset
        self.keep_intermediate_iriz_model = keep_intermediate_iriz_model

    def validate(self) -> None:
        """Validate the configuration parameters.

        Checks that all numeric fields are within their valid ranges and
        raises :class:`ValueError` with a descriptive message for the first
        invalid field encountered.

        Raises:
            ValueError: If any of the following conditions are met:

                * ``nb_images <= 0``
                * ``training_batch_size <= 0``
                * ``validation_batch_size <= 0``
                * ``nb_epochs <= 0``
                * ``learning_rate <= 0``
                * ``quantizer_learning_rate <= 0``
                * ``data_splitting_ratio`` is not in ``(0.0, 1.0]``
                * ``learning_rate_decay < 0``
                * ``time_limit < 0``
                * ``early_stopping.patience < -1``
                * ``early_stopping.min_learning_rate <= 0``
        """
        if self.nb_images <= 0:
            raise ValueError("nb_images must be greater than 0")
        if self.training_batch_size <= 0:
            raise ValueError("training_batch_size must be greater than 0")
        if self.validation_batch_size <= 0:
            raise ValueError("validation_batch_size must be greater than 0")
        if self.nb_epochs <= 0:
            raise ValueError("nb_epochs must be greater than 0")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be greater than 0")
        if self.quantizer_learning_rate <= 0:
            raise ValueError("quantizer_learning_rate must be greater than 0")
        if not (0.0 < self.data_splitting_ratio <= 1.0):
            raise ValueError("data_splitting_ratio must be in (0, 1]")
        if self.learning_rate_decay < 0:
            raise ValueError("learning_rate_decay must be >= 0")
        if self.time_limit < 0:
            raise ValueError("time_limit must be >= 0")
        if self.early_stopping.patience < -1:
            raise ValueError("early_stopping.patience must be >= -1")
        if self.early_stopping.min_learning_rate <= 0:
            raise ValueError("early_stopping.min_learning_rate must be > 0")

    def loss_options_for(self, build_deep_quantization_cfg: Callable[..., Any]) -> dict[str, str]:
        """Return the loss options to pass to pyvaisw's ``build_deep_quantization_cfg``.

        pyvaisw 6.3 and older do not take these options. Only the ones set to a non-default
        value are returned, so the defaults work with every pyvaisw release.

        :param build_deep_quantization_cfg: The installed pyvaisw's config builder.
        :raises ValueError: If a non-default option is not supported by the installed pyvaisw.
        """
        parameters = inspect.signature(type(self).__init__).parameters
        options = {
            name: getattr(self, name) for name in _LOSS_OPTIONS if getattr(self, name) != parameters[name].default
        }
        accepted = inspect.signature(build_deep_quantization_cfg).parameters
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values()):
            return options
        if unsupported := sorted(set(options) - set(accepted)):
            raise ValueError(
                f"The installed pyvaisw does not support {', '.join(unsupported)}: "
                "leave them at their defaults or install a newer pyvaisw."
            )
        return options

    def _get_config(self, extra_options: dict[str, Any]) -> dict[str, Any]:
        """Build a configuration dictionary for the Deep Quantization loop.

        Calls :meth:`validate` before building the dictionary, so any
        invalid field raises :class:`ValueError` immediately.

        Keys already present in *extra_options* are **not** overwritten,
        which allows callers to override individual parameters without
        subclassing.

        Args:
            extra_options: Mapping of configuration keys that have already
                been set by the caller. Keys present here are excluded from
                the returned dictionary to avoid duplication.

        Returns:
            A :class:`dict` mapping configuration key names (e.g.
            ``"NbImages"``, ``"LearningRate"``) to their resolved values.
            The dictionary is suitable for direct consumption by the Quark
            algorithm infrastructure.

        Raises:
            ValueError: If :meth:`validate` detects an invalid field value.
        """
        self.validate()
        deep_quant_config: dict[str, Any] = {}

        if "NbImages" not in extra_options:
            deep_quant_config["NbImages"] = self.nb_images
        if "DataSplittingRatio" not in extra_options:
            deep_quant_config["DataSplittingRatio"] = self.data_splitting_ratio
        if "LearningRate" not in extra_options:
            deep_quant_config["LearningRate"] = self.learning_rate
        if "NbEpochs" not in extra_options:
            deep_quant_config["NbEpochs"] = self.nb_epochs
        if "TrainingBatchSize" not in extra_options:
            deep_quant_config["TrainingBatchSize"] = self.training_batch_size
        if "ValidationBatchSize" not in extra_options:
            deep_quant_config["ValidationBatchSize"] = self.validation_batch_size
        if "DeepQuantAlpha" not in extra_options:
            deep_quant_config["DeepQuantAlpha"] = self.deep_quant_alpha
        if "DeepQuantLoss" not in extra_options:
            deep_quant_config["DeepQuantLoss"] = self.deep_quant_loss
        for key, value in (
            ("LossTargetOpTypes", self.loss_target_op_types),
            ("LossScopePattern", self.loss_scope_pattern),
            ("ParamScopePattern", self.param_scope_pattern),
            ("LossInnerType", self.loss_inner_type),
            ("LossLeafType", self.loss_leaf_type),
        ):
            if key not in extra_options:
                deep_quant_config[key] = value
        if "IrizWorkspace" not in extra_options:
            deep_quant_config["IrizWorkspace"] = self.iriz_workspace
        if "IrizExportOpset" not in extra_options:
            deep_quant_config["IrizExportOpset"] = self.iriz_export_opset
        if "KeepIntermediateIrizModel" not in extra_options:
            deep_quant_config["KeepIntermediateIrizModel"] = self.keep_intermediate_iriz_model

        return deep_quant_config


def deepq_algo_config_build(args: argparse.Namespace) -> DeepQuantizationAlgoConfig:
    """Build a :class:`DeepQuantizationAlgoConfig` from parsed CLI arguments."""
    return DeepQuantizationAlgoConfig(
        nb_images=args.nb_images,
        learning_rate=args.learning_rate,
        nb_epochs=args.nb_epochs,
        training_batch_size=args.training_batch_size,
        validation_batch_size=args.validation_batch_size,
        data_splitting_ratio=args.data_splitting_ratio,
        deep_quant_alpha=args.deep_quant_alpha,
        deep_quant_loss=args.deep_quant_loss,
        loss_target_op_types=getattr(args, "loss_target_op_types", "all"),
        loss_scope_pattern=getattr(args, "loss_scope_pattern", ""),
        param_scope_pattern=getattr(args, "param_scope_pattern", ""),
        loss_inner_type=getattr(args, "loss_inner_type", "l2"),
        loss_leaf_type=getattr(args, "loss_leaf_type", "l2"),
        iriz_workspace=args.iriz_workspace,
        iriz_export_opset=args.iriz_export_opset,
        keep_intermediate_iriz_model=args.keep_intermediate_iriz_model,
    )
