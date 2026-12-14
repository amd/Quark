#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#


from onnx import ModelProto, version_converter

from quark.common.utils.log import ScreenLogger
from quark.shapeshifter.pass_base import ONNXPass, register_pass
from quark.shapeshifter.pass_config import PassConfigParam

logger = ScreenLogger(__name__)


@register_pass
class ONNXConvertOpsetVersionPass(ONNXPass):
    """Convert an ONNX model's opset version to a target version.

    By default ``target_opset_version`` is an exact pin and the model is converted to it whether
    that raises or lowers its opset. Set ``upgrade_only`` to treat the target as a floor instead,
    so a model already at or above it is returned untouched. Prefer ``upgrade_only`` when the
    target expresses a minimum requirement of a downstream runtime, because lowering an opset
    discards the semantics of any newer operator the model uses and ``onnx.version_converter``
    raises outright when it cannot represent one at the older version.
    """

    def _default_config(self) -> dict[str, PassConfigParam]:
        config = {
            "target_opset_version": PassConfigParam(
                type_=int,
                default_value=None,
                required=True,
                description="Convert opset version of the input model to the target like 21.",
            ),
            "upgrade_only": PassConfigParam(
                type_=bool,
                default_value=False,
                required=False,
                description=(
                    "Whether to treat the target as a minimum rather than an exact version. When "
                    "True a model whose opset is already at or above the target is left unchanged "
                    "and the opset is never lowered. Default False."
                ),
            ),
        }
        config.update(self.config)
        return config

    @staticmethod
    def _ai_onnx_opset(model: ModelProto) -> int | None:
        """The model's ``ai.onnx`` opset, or ``None`` when it cannot be determined unambiguously.

        ``opset_import`` is an unordered list that may carry several domains, so index 0 is not
        reliably the default domain. Returning ``None`` for a model with zero or several ai.onnx
        entries lets the caller fall through to the converter rather than skip on a wrong number.
        """
        versions = [opset.version for opset in model.opset_import if not opset.domain or opset.domain == "ai.onnx"]
        return versions[0] if len(versions) == 1 else None

    def onnx_convert_opset_version(
        self, model: ModelProto, target_opset_version: int, upgrade_only: bool = False
    ) -> ModelProto:
        current_opset_version = self._ai_onnx_opset(model)
        logger.info(f"The current opset version of model is {current_opset_version}.")
        if upgrade_only and current_opset_version is not None and current_opset_version >= target_opset_version:
            logger.info(
                f"The model is already at opset {current_opset_version} >= {target_opset_version}; "
                "skipping the conversion."
            )
            return model
        converted_model = version_converter.convert_version(model, target_opset_version)
        opset_version = self._ai_onnx_opset(converted_model)
        if opset_version == target_opset_version:
            logger.info(f"Convert opset version of the model to {target_opset_version} successfully.")
        else:
            logger.warning(f"Failed to convert opset version of the model to {target_opset_version}.")
        return converted_model

    def _run_for_config(self, model: ModelProto, config: dict[str, PassConfigParam]) -> ModelProto:
        if "target_opset_version" in config:
            converted_model = self.onnx_convert_opset_version(
                model,
                config["target_opset_version"],
                upgrade_only=config.get("upgrade_only", False),
            )
        else:
            logger.warning(
                "Please ensure that the onnx_convert_opset_version pass contains the target_opset_version parameter."
            )
            converted_model = model

        return converted_model
