# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for DeepQuantizationAlgoConfig — full coverage."""

from pathlib import Path
from typing import Any

import pytest

from quark.contrib.embedded_quant.algorithms.deep_quantization import (
    DeepQuantizationAlgoConfig,
)
from quark.contrib.embedded_quant.algorithms.deep_quantization.deep_quantization_algo_config import (
    EarlyStoppingConfig,
)

# ─────────────────────────────────────────────────────────────────────────────
# EarlyStoppingConfig
# ─────────────────────────────────────────────────────────────────────────────


class TestEarlyStoppingConfig:
    """Tests for EarlyStoppingConfig dataclass."""

    def test_defaults(self) -> None:
        cfg = EarlyStoppingConfig()
        assert cfg.patience == -1
        assert cfg.min_learning_rate == pytest.approx(1e-8)

    def test_custom_patience(self) -> None:
        cfg = EarlyStoppingConfig(patience=10)
        assert cfg.patience == 10

    def test_custom_min_learning_rate(self) -> None:
        cfg = EarlyStoppingConfig(min_learning_rate=1e-6)
        assert cfg.min_learning_rate == pytest.approx(1e-6)

    def test_custom_both(self) -> None:
        cfg = EarlyStoppingConfig(patience=3, min_learning_rate=1e-7)
        assert cfg.patience == 3
        assert cfg.min_learning_rate == pytest.approx(1e-7)


# ─────────────────────────────────────────────────────────────────────────────
# DeepQuantizationAlgoConfig — construction
# ─────────────────────────────────────────────────────────────────────────────


class TestDeepQuantizationAlgoConfigConstruction:
    """Tests for DeepQuantizationAlgoConfig.__init__."""

    def test_all_defaults(self) -> None:
        cfg = DeepQuantizationAlgoConfig()
        assert cfg.nb_images == 100
        assert cfg.nb_epochs == 100
        assert cfg.learning_rate == pytest.approx(1e-5)
        assert cfg.training_batch_size == 1
        assert cfg.validation_batch_size == 1
        assert cfg.data_splitting_ratio == pytest.approx(0.8)
        assert cfg.train_params is True
        assert cfg.train_quantizer is False
        assert cfg.layer_loss_factor == pytest.approx(0.7)
        assert cfg.loss_factor_1 == pytest.approx(0.0)
        assert cfg.loss_factor_2 == pytest.approx(0.0)
        assert cfg.loss_factor_3 == pytest.approx(0.0)
        assert cfg.injection_proba == pytest.approx(0.0)
        assert cfg.injection_factor == pytest.approx(0.0)
        assert cfg.leaves_mode_float is False
        assert cfg.iriz_export_opset == 17
        assert cfg.keep_intermediate_iriz_model is False
        assert cfg.deep_quant_alpha == pytest.approx(1.0)
        assert cfg.deep_quant_loss == "mse"
        assert cfg.learning_rate_decay == pytest.approx(5.0)
        assert cfg.quantizer_learning_rate == pytest.approx(1e-5)
        assert cfg.time_limit == pytest.approx(0.0)

    def test_auto_workspace_created(self) -> None:
        """When iriz_workspace is None, a temp dir must be created."""
        cfg = DeepQuantizationAlgoConfig()
        assert cfg._tmp_dir is not None
        assert Path(cfg.iriz_workspace).is_dir()
        assert cfg.iriz_workspace == cfg._tmp_dir.name

    def test_custom_workspace(self, tmp_path: Path) -> None:
        """When iriz_workspace is provided, no temp dir is created."""
        cfg = DeepQuantizationAlgoConfig(iriz_workspace=str(tmp_path))
        assert cfg.iriz_workspace == str(tmp_path)
        assert cfg._tmp_dir is None

    def test_early_stopping_defaults(self) -> None:
        cfg = DeepQuantizationAlgoConfig()
        assert cfg.early_stopping.patience == 5
        assert cfg.early_stopping.min_learning_rate == pytest.approx(1e-8)

    def test_early_stopping_custom(self) -> None:
        cfg = DeepQuantizationAlgoConfig(
            early_stopping_patience=10,
            early_stopping_min_learning_rate=1e-6,
        )
        assert cfg.early_stopping.patience == 10
        assert cfg.early_stopping.min_learning_rate == pytest.approx(1e-6)

    def test_custom_training_params(self) -> None:
        cfg = DeepQuantizationAlgoConfig(
            train_params=False,
            train_quantizer=True,
            nb_images=50,
            nb_epochs=20,
            learning_rate=1e-3,
            training_batch_size=4,
            validation_batch_size=2,
            data_splitting_ratio=0.6,
        )
        assert cfg.train_params is False
        assert cfg.train_quantizer is True
        assert cfg.nb_images == 50
        assert cfg.nb_epochs == 20
        assert cfg.learning_rate == pytest.approx(1e-3)
        assert cfg.training_batch_size == 4
        assert cfg.validation_batch_size == 2
        assert cfg.data_splitting_ratio == pytest.approx(0.6)

    def test_custom_loss_factors(self) -> None:
        cfg = DeepQuantizationAlgoConfig(
            layer_loss_factor=0.5,
            loss_factor_1=0.1,
            loss_factor_2=0.2,
            loss_factor_3=0.3,
        )
        assert cfg.layer_loss_factor == pytest.approx(0.5)
        assert cfg.loss_factor_1 == pytest.approx(0.1)
        assert cfg.loss_factor_2 == pytest.approx(0.2)
        assert cfg.loss_factor_3 == pytest.approx(0.3)

    def test_custom_injection(self) -> None:
        cfg = DeepQuantizationAlgoConfig(
            injection_proba=0.3,
            injection_factor=0.1,
        )
        assert cfg.injection_proba == pytest.approx(0.3)
        assert cfg.injection_factor == pytest.approx(0.1)

    def test_custom_deep_quant_knobs(self) -> None:
        cfg = DeepQuantizationAlgoConfig(
            deep_quant_alpha=0.5,
            deep_quant_loss="l1",
        )
        assert cfg.deep_quant_alpha == pytest.approx(0.5)
        assert cfg.deep_quant_loss == "l1"

    def test_keep_intermediate_iriz_model(self) -> None:
        cfg = DeepQuantizationAlgoConfig(keep_intermediate_iriz_model=True)
        assert cfg.keep_intermediate_iriz_model is True

    def test_leaves_mode_float(self) -> None:
        cfg = DeepQuantizationAlgoConfig(leaves_mode_float=True)
        assert cfg.leaves_mode_float is True

    def test_iriz_export_opset(self) -> None:
        cfg = DeepQuantizationAlgoConfig(iriz_export_opset=11)
        assert cfg.iriz_export_opset == 11


# ─────────────────────────────────────────────────────────────────────────────
# DeepQuantizationAlgoConfig.validate
# ─────────────────────────────────────────────────────────────────────────────


class TestDeepQuantizationAlgoConfigValidate:
    """Tests for DeepQuantizationAlgoConfig.validate()."""

    def test_valid_defaults_pass(self) -> None:
        """Default configuration must pass validation."""
        DeepQuantizationAlgoConfig().validate()

    def test_valid_boundary_values_pass(self) -> None:
        """Boundary values that are still valid must pass."""
        cfg = DeepQuantizationAlgoConfig(
            nb_images=1,
            nb_epochs=1,
            learning_rate=1e-10,
            training_batch_size=1,
            validation_batch_size=1,
            data_splitting_ratio=1.0,
            learning_rate_decay=0.0,
            time_limit=0.0,
            early_stopping_patience=-1,
            early_stopping_min_learning_rate=1e-10,
        )
        cfg.validate()

    # ── nb_images ─────────────────────────────────────────────────────────────

    @pytest.mark.parametrize("value", [0, -1, -100])
    def test_raises_for_invalid_nb_images(self, value: int) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.nb_images = value
        with pytest.raises(ValueError, match="nb_images must be greater than 0"):
            cfg.validate()

    # ── training_batch_size ───────────────────────────────────────────────────

    @pytest.mark.parametrize("value", [0, -1])
    def test_raises_for_invalid_training_batch_size(self, value: int) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.training_batch_size = value
        with pytest.raises(ValueError, match="training_batch_size must be greater than 0"):
            cfg.validate()

    # ── validation_batch_size ─────────────────────────────────────────────────

    @pytest.mark.parametrize("value", [0, -1])
    def test_raises_for_invalid_validation_batch_size(self, value: int) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.validation_batch_size = value
        with pytest.raises(ValueError, match="validation_batch_size must be greater than 0"):
            cfg.validate()

    # ── nb_epochs ─────────────────────────────────────────────────────────────

    @pytest.mark.parametrize("value", [0, -1])
    def test_raises_for_invalid_nb_epochs(self, value: int) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.nb_epochs = value
        with pytest.raises(ValueError, match="nb_epochs must be greater than 0"):
            cfg.validate()

    # ── learning_rate ─────────────────────────────────────────────────────────

    @pytest.mark.parametrize("value", [0.0, -1e-5])
    def test_raises_for_invalid_learning_rate(self, value: float) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.learning_rate = value
        with pytest.raises(ValueError, match="learning_rate must be greater than 0"):
            cfg.validate()

    # ── quantizer_learning_rate ───────────────────────────────────────────────

    @pytest.mark.parametrize("value", [0.0, -1e-5])
    def test_raises_for_invalid_quantizer_learning_rate(self, value: float) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.quantizer_learning_rate = value
        with pytest.raises(ValueError, match="quantizer_learning_rate must be greater than 0"):
            cfg.validate()

    # ── data_splitting_ratio ──────────────────────────────────────────────────

    @pytest.mark.parametrize("value", [0.0, -0.1, 1.5, 2.0])
    def test_raises_for_invalid_data_splitting_ratio(self, value: float) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.data_splitting_ratio = value
        with pytest.raises(ValueError, match="data_splitting_ratio"):
            cfg.validate()

    # ── learning_rate_decay ───────────────────────────────────────────────────

    def test_raises_for_negative_learning_rate_decay(self) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.learning_rate_decay = -1.0
        with pytest.raises(ValueError, match="learning_rate_decay must be >= 0"):
            cfg.validate()

    def test_zero_learning_rate_decay_passes(self) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.learning_rate_decay = 0.0
        cfg.validate()

    # ── time_limit ────────────────────────────────────────────────────────────

    def test_raises_for_negative_time_limit(self) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.time_limit = -1.0
        with pytest.raises(ValueError, match="time_limit must be >= 0"):
            cfg.validate()

    def test_zero_time_limit_passes(self) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.time_limit = 0.0
        cfg.validate()

    # ── early_stopping.patience ───────────────────────────────────────────────

    def test_raises_for_patience_below_minus_one(self) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.early_stopping.patience = -2
        with pytest.raises(ValueError, match="early_stopping.patience must be >= -1"):
            cfg.validate()

    @pytest.mark.parametrize("value", [-1, 0, 5, 100])
    def test_valid_patience_values(self, value: int) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.early_stopping.patience = value
        cfg.validate()

    # ── early_stopping.min_learning_rate ─────────────────────────────────────

    @pytest.mark.parametrize("value", [0.0, -1e-10])
    def test_raises_for_invalid_min_learning_rate(self, value: float) -> None:
        cfg = DeepQuantizationAlgoConfig()
        cfg.early_stopping.min_learning_rate = value
        with pytest.raises(ValueError, match="early_stopping.min_learning_rate must be > 0"):
            cfg.validate()


# ─────────────────────────────────────────────────────────────────────────────
# DeepQuantizationAlgoConfig._get_config
# ─────────────────────────────────────────────────────────────────────────────


class TestDeepQuantizationAlgoConfigGetConfig:
    """Tests for DeepQuantizationAlgoConfig._get_config()."""

    def test_returns_dict(self) -> None:
        cfg = DeepQuantizationAlgoConfig()
        result = cfg._get_config({})
        assert isinstance(result, dict)

    def test_contains_all_expected_keys(self) -> None:
        cfg = DeepQuantizationAlgoConfig()
        result = cfg._get_config({})
        expected_keys = {
            "NbImages",
            "DataSplittingRatio",
            "LearningRate",
            "NbEpochs",
            "TrainingBatchSize",
            "ValidationBatchSize",
            "DeepQuantAlpha",
            "DeepQuantLoss",
            "IrizWorkspace",
            "IrizExportOpset",
            "KeepIntermediateIrizModel",
        }
        assert expected_keys.issubset(result.keys())

    def test_maps_nb_images(self) -> None:
        cfg = DeepQuantizationAlgoConfig(nb_images=42)
        result = cfg._get_config({})
        assert result["NbImages"] == 42

    def test_maps_nb_epochs(self) -> None:
        cfg = DeepQuantizationAlgoConfig(nb_epochs=7)
        result = cfg._get_config({})
        assert result["NbEpochs"] == 7

    def test_maps_learning_rate(self) -> None:
        cfg = DeepQuantizationAlgoConfig(learning_rate=1e-3)
        result = cfg._get_config({})
        assert result["LearningRate"] == pytest.approx(1e-3)

    def test_maps_data_splitting_ratio(self) -> None:
        cfg = DeepQuantizationAlgoConfig(data_splitting_ratio=0.6)
        result = cfg._get_config({})
        assert result["DataSplittingRatio"] == pytest.approx(0.6)

    def test_maps_training_batch_size(self) -> None:
        cfg = DeepQuantizationAlgoConfig(training_batch_size=4)
        result = cfg._get_config({})
        assert result["TrainingBatchSize"] == 4

    def test_maps_validation_batch_size(self) -> None:
        cfg = DeepQuantizationAlgoConfig(validation_batch_size=2)
        result = cfg._get_config({})
        assert result["ValidationBatchSize"] == 2

    def test_maps_deep_quant_alpha(self) -> None:
        cfg = DeepQuantizationAlgoConfig(deep_quant_alpha=0.5)
        result = cfg._get_config({})
        assert result["DeepQuantAlpha"] == pytest.approx(0.5)

    def test_maps_deep_quant_loss(self) -> None:
        cfg = DeepQuantizationAlgoConfig(deep_quant_loss="l1")
        result = cfg._get_config({})
        assert result["DeepQuantLoss"] == "l1"

    def test_maps_iriz_export_opset(self) -> None:
        cfg = DeepQuantizationAlgoConfig(iriz_export_opset=11)
        result = cfg._get_config({})
        assert result["IrizExportOpset"] == 11

    def test_maps_keep_intermediate_iriz_model(self) -> None:
        cfg = DeepQuantizationAlgoConfig(keep_intermediate_iriz_model=True)
        result = cfg._get_config({})
        assert result["KeepIntermediateIrizModel"] is True

    def test_maps_iriz_workspace(self, tmp_path: Path) -> None:
        cfg = DeepQuantizationAlgoConfig(iriz_workspace=str(tmp_path))
        result = cfg._get_config({})
        assert result["IrizWorkspace"] == str(tmp_path)

    def test_respects_extra_options_nb_images(self) -> None:
        """Keys already in extra_options must not be overwritten."""
        cfg = DeepQuantizationAlgoConfig(nb_images=10)
        result = cfg._get_config({"NbImages": 999})
        assert "NbImages" not in result

    def test_respects_extra_options_nb_epochs(self) -> None:
        cfg = DeepQuantizationAlgoConfig(nb_epochs=10)
        result = cfg._get_config({"NbEpochs": 999})
        assert "NbEpochs" not in result

    def test_respects_extra_options_learning_rate(self) -> None:
        cfg = DeepQuantizationAlgoConfig(learning_rate=1e-4)
        result = cfg._get_config({"LearningRate": 999.0})
        assert "LearningRate" not in result

    def test_respects_extra_options_training_batch_size(self) -> None:
        cfg = DeepQuantizationAlgoConfig(training_batch_size=4)
        result = cfg._get_config({"TrainingBatchSize": 999})
        assert "TrainingBatchSize" not in result

    def test_respects_extra_options_validation_batch_size(self) -> None:
        cfg = DeepQuantizationAlgoConfig(validation_batch_size=2)
        result = cfg._get_config({"ValidationBatchSize": 999})
        assert "ValidationBatchSize" not in result

    def test_respects_extra_options_deep_quant_alpha(self) -> None:
        cfg = DeepQuantizationAlgoConfig(deep_quant_alpha=0.5)
        result = cfg._get_config({"DeepQuantAlpha": 999.0})
        assert "DeepQuantAlpha" not in result

    def test_respects_extra_options_deep_quant_loss(self) -> None:
        cfg = DeepQuantizationAlgoConfig(deep_quant_loss="l1")
        result = cfg._get_config({"DeepQuantLoss": "other"})
        assert "DeepQuantLoss" not in result

    def test_respects_extra_options_iriz_workspace(self, tmp_path: Path) -> None:
        cfg = DeepQuantizationAlgoConfig(iriz_workspace=str(tmp_path))
        result = cfg._get_config({"IrizWorkspace": "/other/path"})
        assert "IrizWorkspace" not in result

    def test_respects_extra_options_iriz_export_opset(self) -> None:
        cfg = DeepQuantizationAlgoConfig(iriz_export_opset=17)
        result = cfg._get_config({"IrizExportOpset": 99})
        assert "IrizExportOpset" not in result

    def test_respects_extra_options_keep_intermediate(self) -> None:
        cfg = DeepQuantizationAlgoConfig(keep_intermediate_iriz_model=True)
        result = cfg._get_config({"KeepIntermediateIrizModel": False})
        assert "KeepIntermediateIrizModel" not in result

    def test_multiple_extra_options_respected(self) -> None:
        """Multiple keys in extra_options must all be excluded from result."""
        cfg = DeepQuantizationAlgoConfig(nb_images=10, nb_epochs=5)
        result = cfg._get_config({"NbImages": 999, "NbEpochs": 888})
        assert "NbImages" not in result
        assert "NbEpochs" not in result

    def test_validate_called_implicitly(self) -> None:
        """_get_config calls validate() — invalid config must raise."""
        cfg = DeepQuantizationAlgoConfig()
        cfg.nb_images = -1
        with pytest.raises(ValueError, match="nb_images"):
            cfg._get_config({})

    def test_empty_extra_options_returns_full_config(self) -> None:
        """With no extra_options, all keys must appear in the result."""
        cfg = DeepQuantizationAlgoConfig()
        result = cfg._get_config({})
        assert len(result) >= 11


class TestDeepQuantizationLossOptions:
    def test_defaults_match_pyvaisw(self) -> None:
        cfg = DeepQuantizationAlgoConfig()
        assert cfg.loss_target_op_types == "all"
        assert cfg.loss_scope_pattern == ""
        assert cfg.param_scope_pattern == ""
        assert cfg.loss_inner_type == "l2"
        assert cfg.loss_leaf_type == "l2"

    @pytest.mark.parametrize(
        "name, key, value",
        [
            ("loss_target_op_types", "LossTargetOpTypes", "conv;linear"),
            ("loss_scope_pattern", "LossScopePattern", r"^backbone/.*"),
            ("param_scope_pattern", "ParamScopePattern", r"^head/.*"),
            ("loss_inner_type", "LossInnerType", "cosine"),
            ("loss_leaf_type", "LossLeafType", "relative_l2"),
        ],
    )
    def test_serialization_and_extra_options(self, name: str, key: str, value: str) -> None:
        options: dict[str, Any] = {name: value}
        cfg = DeepQuantizationAlgoConfig(**options)
        assert cfg._get_config({})[key] == value
        assert key not in cfg._get_config({key: "override"})


def _build_with_loss_options(
    *,
    loss_target_op_types: str = "all",
    loss_scope_pattern: str = "",
    param_scope_pattern: str = "",
    loss_inner_type: str = "l2",
    loss_leaf_type: str = "l2",
) -> None:
    """Stands in for a pyvaisw builder that takes the loss options (pyvaisw newer than 6.3)."""


def _build_without_loss_options(*, nb_images: int = 100) -> None:
    """Stands in for a pyvaisw builder that does not take the loss options (pyvaisw 6.3 and older)."""


def _build_with_kwargs(**kwargs: Any) -> None:
    """Stands in for a pyvaisw builder that takes any keyword argument."""


class TestLossOptionsFor:
    def test_defaults_are_not_passed(self) -> None:
        cfg = DeepQuantizationAlgoConfig()
        assert cfg.loss_options_for(_build_with_loss_options) == {}
        assert cfg.loss_options_for(_build_without_loss_options) == {}

    def test_only_non_default_options_are_passed(self) -> None:
        cfg = DeepQuantizationAlgoConfig(loss_inner_type="cosine", loss_scope_pattern=r"^backbone/.*")
        expected = {"loss_inner_type": "cosine", "loss_scope_pattern": r"^backbone/.*"}
        assert cfg.loss_options_for(_build_with_loss_options) == expected
        assert cfg.loss_options_for(_build_with_kwargs) == expected

    def test_older_pyvaisw_rejects_non_default_options(self) -> None:
        cfg = DeepQuantizationAlgoConfig(loss_leaf_type="relative_l2", param_scope_pattern=r"^head/.*")
        with pytest.raises(ValueError, match="does not support loss_leaf_type, param_scope_pattern"):
            cfg.loss_options_for(_build_without_loss_options)
