#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The shared algorithm registry, with the torch backend's built-ins registered.

Importing this module is what fills the registry with the torch built-ins. They are imported at the
top of this file and registered at the bottom, so running this module body and populating
``ALGORITHM_REGISTRY`` are the same event --- there is no import order in which a torch caller holds
an under-populated registry, because every torch lookup reaches the registry through here.
"""

from __future__ import annotations

from quark.common.algorithm import ALGORITHM_REGISTRY
from quark.torch.algorithm.imatrix import ImatrixApplyProcessor, ImatrixProcessor
from quark.torch.algorithm.local_hessian import LocalHessianProcessor
from quark.torch.algorithm.rotation.rotation import RotationProcessor

__all__ = ["ALGORITHM_REGISTRY"]

# Quark's built-in algorithms, registered here rather than by the modules that define them. The
# dependency points this way round deliberately. A processor that registered itself -- via a
# decorator, or a call in its own module -- is only registered once something imports it, so
# whether a lookup finds it depends on what the process imported earlier. Registering here ties it
# to the one import every lookup already performs. Adding a built-in is one import above and one
# call below; an out-of-tree algorithm still calls `register` itself, which is unchanged.
ALGORITHM_REGISTRY.register(RotationProcessor)
ALGORITHM_REGISTRY.register(ImatrixProcessor)
ALGORITHM_REGISTRY.register(ImatrixApplyProcessor)
ALGORITHM_REGISTRY.register(LocalHessianProcessor)
