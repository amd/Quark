#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""What an ONNX pass puts into a registered algorithm's ``model`` slot, and what it accepts back out.

**In.** A pre-quant algorithm is handed the float model and needs nothing else: the model it
transforms is the model it reads. A post-quant algorithm is handed the *quantized* model, and every
built-in one also takes the float model it was made from --- BiasCorrection and GPTQ measure error
against it, and AutoMixprecision additionally needs the calibration ranges to re-derive scales at
precisions the graph does not already carry.

Neither is recoverable from the quantized model. ONNX quantizes the weights themselves ---
``quantize_initializer`` replaces a float initializer with integer data plus a scale and zero point
--- so dequantizing gives the rounded value back, not the original. The calibration ranges are a
``TensorsData`` the quantizer consumed; what survives in the graph is the scales for the precision
already chosen.

So every algorithm is handed a :py:class:`~quark.onnx.quantization.pipeline_model.OnnxPipelineModel`, which
carries the model as of now alongside those artifacts. It is the ``model`` argument of the same
three-parameter constructor --- ``(model, config, dataloader)``, one contract on both backends ---
and carries only what a config cannot hold.

**Out.** The ONNX pipeline is model-in, model-out --- each pass rebinds its model to what the
algorithm returned --- so an ONNX algorithm's ``apply`` returns the transformed ``ModelProto``. One
written against the torch habit --- edit the graph in place, return nothing --- would leave
``None`` in the slot, and the run would die somewhere downstream, naming a later pass rather than
the algorithm that emptied it. So each pass passes the return through :py:func:`checked_model`
before rebinding.

**Config.** The ``config`` argument is dispatched by its ``name``, but any config can carry any
name, so :py:func:`check_config_class` confirms it is the class the named algorithm reads before
the model is handed over.
"""

from __future__ import annotations

from typing import Any

import onnx

from quark.common.algorithm import QuarkAlgorithm
from quark.common.config import BaseAlgoConfig

__all__ = ["check_config_class", "checked_model"]


def checked_model(result: Any, name: str) -> onnx.ModelProto:
    """Return ``result`` if it is a model, and raise naming ``name`` if it is not.

    :param Any result: Whatever the algorithm's ``apply`` returned.
    :param str name: The algorithm's name as the config gave it, matching the surrounding log lines.
    :return: ``result``, once it is known to be a model the pass can go on with.
    :rtype: onnx.ModelProto
    :raises TypeError: If ``result`` is not an :py:class:`onnx.ModelProto`.
    """
    if isinstance(result, onnx.ModelProto):
        return result

    raise TypeError(
        f"The {name} algorithm's apply() returned {type(result).__name__}, not an onnx.ModelProto. "
        f"An ONNX algorithm's apply() must return the transformed model; one that edits the model in "
        f"place still has to return it."
    )


def check_config_class(algorithm: type[QuarkAlgorithm], config: BaseAlgoConfig) -> None:
    """Raise unless ``config`` is an instance of ``algorithm.config_class``.

    A registered algorithm is dispatched by ``config.name`` but *run* against ``config``'s fields,
    and nothing ties the two together. A config of the wrong class would reach the algorithm looking
    fine and fail inside it --- on a missing attribute, or on a same-named field meaning something
    else --- once the model has already been rewritten.

    :param type[QuarkAlgorithm] algorithm: The algorithm ``config.name`` resolved to.
    :param BaseAlgoConfig config: The config about to be handed to it.
    :raises TypeError: If ``config`` is not an instance of ``algorithm.config_class``.
    """
    if isinstance(config, algorithm.config_class):
        return

    raise TypeError(
        f"Algorithm config for {config.name!r} must be a {algorithm.config_class.__name__}, got a "
        f"{type(config).__name__}: the {algorithm.backend.value} algorithm registered under that name "
        f"is handed the config as-is and reads the fields of its own config class. Got: {config!r}."
    )
