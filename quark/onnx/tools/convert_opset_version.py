#
# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
Convert the opset version of input model to a target version.

By default ``target_opset`` is an exact pin: the model is converted to it whether that raises
or lowers its ``ai.onnx`` opset. Pass ``upgrade_only`` to treat the target as a floor instead,
so a model already at or above it is returned unchanged. Prefer ``upgrade_only`` when the target
expresses a minimum requirement of a downstream runtime (for example opset 21 for float8 QDQ or
int16 bias), because lowering an opset discards the semantics of any newer operator the model
uses and ``onnx.version_converter`` raises outright when it cannot represent one.

:param input: the path of input model
:param target_opset: the target opset version for the model
:param output: the path of output model
:param upgrade_only: never lower the opset; skip the conversion when the model already meets
    the target. Default False.

Use the convert_opset_version to convert a model's opset version:

```
python convert_opset_version.py --input $INPUT_ONNX_MODEL_PATH --target_opset &TARGET_OPSET_VERSION --output $OUTPUT_ONNX_MODEL_PATH
```

"""

from argparse import ArgumentParser, Namespace

import onnx
from onnx import version_converter

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


def parse_args() -> Namespace:
    parser = ArgumentParser("ConvertOpsetVersion")
    parser.add_argument("input", type=str)
    parser.add_argument("target_opset", type=int, default=20)
    parser.add_argument("output", type=str)
    parser.add_argument("--upgrade_only", action="store_true")
    args, _ = parser.parse_known_args()
    return args


def _ai_onnx_opset(model: onnx.ModelProto) -> int | None:
    """The model's ``ai.onnx`` opset, or ``None`` when it cannot be determined unambiguously.

    ``opset_import`` is an unordered list that may carry several domains, so index 0 is not
    reliably the default domain. Returning ``None`` for a model with zero or several ai.onnx
    entries lets the caller fall through to the converter rather than skip on a wrong number.
    """
    versions = [opset.version for opset in model.opset_import if not opset.domain or opset.domain == "ai.onnx"]
    return versions[0] if len(versions) == 1 else None


def convert_opset_version(model: onnx.ModelProto, target_opset: int, upgrade_only: bool = False) -> onnx.ModelProto:
    """Convert the model's ai.onnx opset to ``target_opset``.

    With ``upgrade_only`` the target is a floor rather than an exact pin and the opset is never
    lowered: a model already at or above it is returned unchanged.
    """
    current_opset = _ai_onnx_opset(model)
    logger.info(f"The current opset version of model is {current_opset}.")
    if upgrade_only and current_opset is not None and current_opset >= target_opset:
        logger.info(f"The model is already at opset {current_opset} >= {target_opset}; skipping the conversion.")
        return model
    converted_model = version_converter.convert_version(model, target_opset)
    opset_version = _ai_onnx_opset(converted_model)
    if opset_version == target_opset:
        logger.info(f"Convert opset version of the model to {target_opset} successfully.")
    else:
        logger.warning(f"Failed to convert opset version of the model to {target_opset}.")
    return converted_model


if __name__ == "__main__":
    args = parse_args()
    model = onnx.load(args.input)
    converted_model = convert_opset_version(model, args.target_opset, upgrade_only=args.upgrade_only)
    onnx.save(converted_model, args.output)
    requested = "a minimum of" if args.upgrade_only else "a target of"
    logger.info(
        f"Wrote the model {args.input} to {args.output} with opset version "
        f"{_ai_onnx_opset(converted_model)} (requested {requested} {args.target_opset})"
    )
