# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Only the Iriz-backed features of embedded_quant may require pyvaisw.

The tests hide pyvaisw, so they check the behavior without it even where it is installed.
"""

import importlib
import subprocess
import sys
import types
from importlib.machinery import ModuleSpec

import pytest

from quark.contrib.embedded_quant._pyvaisw import raise_pyvaisw_import_error

_UTILS = "quark.contrib.embedded_quant.utils"
_DEEP_QUANTIZATION = "quark.contrib.embedded_quant.algorithms.deep_quantization"
_EQUIVALENCE = f"{_UTILS}.equivalence"
_DEEP_Q_MODEL_QUANTIZER = f"{_DEEP_QUANTIZATION}.deep_q_model_quantizer"

# (package, module that needs pyvaisw, a name the package loads lazily from that module)
_LAZY_NAMES = [
    (_UTILS, _EQUIVALENCE, "check_iriz_equivalence"),
    (_DEEP_QUANTIZATION, _DEEP_Q_MODEL_QUANTIZER, "DeepQModelQuantizer"),
]


class _HidePyvaisw:
    """Import hook that makes pyvaisw fail to import exactly as if it were not installed."""

    def find_spec(self, name: str, path: object = None, target: object = None) -> ModuleSpec | None:
        if name == "pyvaisw" or name.startswith("pyvaisw."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


@pytest.fixture
def without_pyvaisw(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide pyvaisw and unload the modules that import it, until the end of the test."""
    monkeypatch.setattr(sys, "meta_path", [_HidePyvaisw(), *sys.meta_path])
    for name in list(sys.modules):
        if name.split(".")[0] == "pyvaisw" or name in (_EQUIVALENCE, _DEEP_Q_MODEL_QUANTIZER):
            monkeypatch.delitem(sys.modules, name)
    for package, module, _ in _LAZY_NAMES:
        monkeypatch.delattr(importlib.import_module(package), module.rsplit(".", 1)[1], raising=False)


def test_imports_without_pyvaisw() -> None:
    # A fresh interpreter, so nothing is already imported. A None entry in sys.modules makes
    # any import of pyvaisw fail.
    code = (
        "import sys\n"
        "sys.modules['pyvaisw'] = None\n"
        f"from {_DEEP_QUANTIZATION} import DeepQuantizationAlgoConfig\n"
        "from quark.contrib.embedded_quant.quantization import EmbeddedModelQuantizer\n"
        f"from {_UTILS} import generate_qconfig, preprocess_model, walk_last_convs\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.usefixtures("without_pyvaisw")
@pytest.mark.parametrize("module", [_EQUIVALENCE, _DEEP_Q_MODEL_QUANTIZER])
def test_iriz_module_reports_missing_pyvaisw(module: str) -> None:
    with pytest.raises(ModuleNotFoundError, match="amd-pyvaisw is not installed") as excinfo:
        importlib.import_module(module)
    assert excinfo.value.name == "pyvaisw"


@pytest.mark.usefixtures("without_pyvaisw")
@pytest.mark.parametrize("package, module, name", _LAZY_NAMES)
def test_lazy_name_reports_missing_pyvaisw(package: str, module: str, name: str) -> None:
    with pytest.raises(ModuleNotFoundError, match="amd-pyvaisw is not installed"):
        getattr(importlib.import_module(package), name)


@pytest.mark.parametrize("package, module, name", _LAZY_NAMES)
def test_lazy_name_comes_from_its_module(monkeypatch: pytest.MonkeyPatch, package: str, module: str, name: str) -> None:
    # A stub stands in for the module that needs pyvaisw.
    stub = types.ModuleType(module)
    sentinel = object()
    setattr(stub, name, sentinel)
    monkeypatch.setitem(sys.modules, module, stub)
    package_module = importlib.import_module(package)
    monkeypatch.delattr(package_module, module.rsplit(".", 1)[1], raising=False)
    assert getattr(package_module, name) is sentinel


@pytest.mark.parametrize("package", [_UTILS, _DEEP_QUANTIZATION])
def test_lazy_package_rejects_unknown_names(package: str) -> None:
    # hasattr() is False only when the lazy __getattr__ raises AttributeError.
    assert not hasattr(importlib.import_module(package), "not_a_name")


def test_other_missing_module_is_reraised_unchanged() -> None:
    # pyvaisw is installed but one of its own dependencies is not: not an install-pyvaisw problem.
    error = ModuleNotFoundError("No module named 'timm'", name="timm")
    with pytest.raises(ModuleNotFoundError) as excinfo:
        raise_pyvaisw_import_error(error)
    assert excinfo.value is error
