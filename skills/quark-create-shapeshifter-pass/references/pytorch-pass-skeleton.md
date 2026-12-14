# PyTorch pass skeleton

The PyTorch counterpart to the ONNX skeleton in `SKILL.md`. Same registry, same
decorator, same two methods — the differences are the base class, the filename prefix,
the docs catalog, and that `_run_for_config` takes and returns a `Callable` instead of
an `onnx.ModelProto`.

## The module

`quark/shapeshifter/passes/pytorch_convert_silu_to_relu.py` (core) or
`quark/contrib/shapeshifter_community_passes/pytorch_convert_silu_to_relu.py` (community):

```python
#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from typing import Any, Callable

import torch.nn as nn

from quark.common.utils.log import ScreenLogger
from quark.shapeshifter.pass_base import PytorchPass, register_pass
from quark.shapeshifter.pass_config import PassConfigParam

logger = ScreenLogger(__name__)


@register_pass
class PytorchConvertSiluToReluPass(PytorchPass):
    """Replace every SiLU activation with ReLU."""

    def _default_config(self) -> dict[str, PassConfigParam]:
        config = {
            "convert_silu_to_relu": PassConfigParam(
                type_=bool,
                default_value=True,
                required=True,
                description="Whether to replace SiLU modules with ReLU.",
            ),
        }
        config.update(self.config)
        return config

    def _run_for_config(self, model: Callable[..., Any], config: dict[str, Any]) -> Callable[..., Any]:
        # The engine passes the raw user dict, so apply the default here.
        if not config.get("convert_silu_to_relu", True):
            logger.warning("pytorch_convert_silu_to_relu: convert_silu_to_relu is False, skipping.")
            return model

        converted = 0
        for module in model.modules():
            for child_name, child in list(module.named_children()):
                if isinstance(child, nn.SiLU):
                    setattr(module, child_name, nn.ReLU())
                    converted += 1

        logger.info("pytorch_convert_silu_to_relu: converted %d SiLU module(s).", converted)
        return model
```

## Differences from an ONNX pass

| | ONNX | PyTorch |
|---|---|---|
| Base class | `ONNXPass` | `PytorchPass` |
| Filename prefix | `onnx_` | `pytorch_` |
| Class convention | `ONNX<Thing>Pass` | `Pytorch<Thing>Pass` |
| `_run_for_config` signature | `(model: ModelProto, config) -> ModelProto` | `(model: Callable, config) -> Callable` |
| Docs catalog | `docs/source/quark_shapeshifter_onnx_passes.rst` | `docs/source/quark_shapeshifter_torch_passes.rst` |
| Typical idiom | rebuild or rewrite graph nodes, then `topological_sort()` | walk `named_children()` and `setattr` replacements |

A workflow is all-ONNX or all-PyTorch. Mixing them in one `passes:` block raises
`ValueError` from the Engine, so a transformation needed on both sides is two passes.

## Mutation is in place

A PyTorch pass usually mutates the module tree and returns the same object, which an
ONNX pass cannot do as cleanly. Two consequences:

- Iterate over a **snapshot** when replacing children — `list(module.named_children())`
  above — because `setattr` during a live iteration can skip entries.
- Returning the model is still required. Do not rely on the caller seeing the mutation;
  the engine reassigns `model` from the return value of every pass.

## The test

`test/test_for_cli/test_shapeshifter_pytorch_convert_silu_to_relu.py`:

```python
import torch.nn as nn

from quark.common.utils.testing_utils import use_temporary_directory
from quark.shapeshifter import run_passes


def _model() -> nn.Module:
    return nn.Sequential(nn.Linear(4, 4), nn.SiLU(), nn.Linear(4, 2))


@use_temporary_directory
def test_converts_silu_to_relu() -> None:
    out = run_passes(_model(), {"pytorch_convert_silu_to_relu": {"convert_silu_to_relu": True}})
    kinds = [type(m).__name__ for m in out]
    assert "ReLU" in kinds and "SiLU" not in kinds, kinds


@use_temporary_directory
def test_is_a_no_op_when_disabled() -> None:
    out = run_passes(_model(), {"pytorch_convert_silu_to_relu": {"convert_silu_to_relu": False}})
    assert "SiLU" in [type(m).__name__ for m in out]
```

The second test is the one worth copying into every pass: it pins the enable-flag
behaviour, which is where the defaults gotcha in `SKILL.md` shows up as a silent no-op.

## Docs entry

Add to `docs/source/quark_shapeshifter_torch_passes.rst`, matching the existing style:

```rst
pytorch_convert_silu_to_relu
----------------------------

Replace every ``SiLU`` activation with ``ReLU``.

.. list-table::
   :header-rows: 1

   * - Option
     - Type
     - Default
     - Description
   * - ``convert_silu_to_relu``
     - bool
     - ``True``
     - Whether to replace ``SiLU`` modules with ``ReLU``.

.. code-block:: yaml

   passes:
     pytorch_convert_silu_to_relu:
       convert_silu_to_relu: true
```
