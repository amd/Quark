#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import pytest

from quark.common.utils import import_utils

_INSTALLED = {"compressed_tensors": "0.13.0"}


@pytest.fixture
def fake_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        import_utils,
        "_is_package_available",
        lambda name: (name in _INSTALLED, _INSTALLED.get(name, "N/A")),
    )


@pytest.mark.parametrize("name", ["compressed-tensors", "compressed_tensors"])
def test_is_package_lower_or_equal_accepts_distribution_and_module_name(fake_packages: None, name: str) -> None:
    assert import_utils.is_package_lower_or_equal(name, "0.18.99")
    assert not import_utils.is_package_lower_or_equal(name, "0.12.99")


def test_is_package_lower_or_equal_missing_package(fake_packages: None) -> None:
    assert not import_utils.is_package_lower_or_equal("not-installed", "99.0")
