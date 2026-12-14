#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import importlib.util
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from types import ModuleType

import pytest
import torch.nn as nn

import quark.torch.export.nn.modules.qparamslinear as qparamslinear_module
import quark.torch.export.nn.modules.realquantizer as realquantizer_module
from quark.torch.export import utils as export_utils
from quark.torch.utils.device import TPDeviceManager

DTENSOR_MODULES = (
    "torch.distributed._tensor",
    "torch.distributed._tensor.experimental",
    "torch.distributed.tensor",
    "torch.distributed.tensor.experimental",
)


def _block_dtensor_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    for module_name in DTENSOR_MODULES:
        monkeypatch.setitem(sys.modules, module_name, None)


def _load_module_copy(module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    copy_name = f"{module.__name__}_without_dtensor"
    spec = importlib.util.spec_from_file_location(copy_name, module.__file__)
    assert spec is not None and spec.loader is not None
    module_copy = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, copy_name, module_copy)
    spec.loader.exec_module(module_copy)
    return module_copy


def test_import_quark_torch_without_dtensor() -> None:
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys

        # PyTorch Inductor and Transformers use DTensor themselves when it is
        # available. Load those integrations before blocking DTensor so this
        # simulation isolates Quark's optional imports.
        import torch
        import torch._inductor.decomposition
        import torch.distributed
        from transformers import PreTrainedModel

        blocked_prefixes = ("torch.distributed._tensor", "torch.distributed.tensor")

        for module_name in list(sys.modules):
            if module_name.startswith(blocked_prefixes):
                del sys.modules[module_name]

        class BlockDTensorImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.startswith(blocked_prefixes):
                    raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
                return None

        sys.meta_path.insert(0, BlockDTensorImports())

        import quark.torch
        """
    )

    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr


def test_qparamslinear_falls_back_without_dtensor(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_dtensor_imports(monkeypatch)

    module_copy = _load_module_copy(qparamslinear_module, monkeypatch)

    assert module_copy.DTensor is None
    assert module_copy.Replicate is None
    assert module_copy.distribute_tensor is None
    assert not module_copy._is_dtensor(nn.Linear(2, 2).weight)


def test_realquantizer_falls_back_without_dtensor(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_dtensor_imports(monkeypatch)

    module_copy = _load_module_copy(realquantizer_module, monkeypatch)

    assert module_copy.implicit_replication is nullcontext


def test_tp_fp8_conversion_requires_dtensor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TPDeviceManager, "_tp_mesh", object())
    _block_dtensor_imports(monkeypatch)

    with pytest.raises(RuntimeError, match="distributed DTensor support"):
        export_utils._convert_e4m3fn_to_e4m3fnuz(nn.Linear(2, 2))
