#
# Copyright (C) 2024 - 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import sys


def _install_pkg_resources_shim() -> None:
    """Provide a minimal ``pkg_resources`` shim backed by ``importlib.metadata``.

    Background
    ----------
    ``brevitas/__init__.py`` (master branch) still does, at module top::

        from pkg_resources import DistributionNotFound
        from pkg_resources import get_distribution

    ``pkg_resources`` was removed from ``setuptools`` in v82.0.0 (released
    2026-02-08), so importing brevitas on any env that picks up a modern
    setuptools fails at collection time with::

        ModuleNotFoundError: No module named 'pkg_resources'

    Rather than pin our env to an old setuptools, this shim provides only the
    two symbols brevitas actually consumes, implemented on top of the stdlib
    ``importlib.metadata`` (which is the official migration target).

    The shim is registered at ``sys.modules['pkg_resources']`` *before* any
    test module in this directory is collected, so the brevitas import
    succeeds without us ever installing the deprecated package.

    Scope: ``sys.modules`` is process-wide, so every test collected in the
    same pytest session sees the shim, not just the ones in
    ``test/test_for_torch/extensions/brevitas/``. Callers outside brevitas
    probe ``pkg_resources`` too: pytest's ``monkeypatch.syspath_prepend``
    calls ``pkg_resources.fixup_namespace_packages`` whenever
    ``pkg_resources`` is in ``sys.modules``, so the shim provides a no-op for it.

    Remove this shim once brevitas migrates upstream
    (https://github.com/Xilinx/brevitas, src/brevitas/__init__.py).
    Tracking: https://github.com/pypa/setuptools/issues/5174
    """
    # If a real pkg_resources is already installed (e.g. setuptools < 82),
    # don't shadow it.
    import importlib.util

    if importlib.util.find_spec("pkg_resources") is not None:
        return

    import types
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _md_version

    shim = types.ModuleType("pkg_resources")

    class DistributionNotFound(Exception):
        """pkg_resources.DistributionNotFound stub."""

    class _Distribution:
        """Minimal stand-in for ``pkg_resources.Distribution``.

        brevitas only reads ``.version``; other pkg_resources attributes are
        intentionally omitted. Extend if a future brevitas release needs them.
        """

        def __init__(self, project_name: str, version: str) -> None:
            self.project_name = project_name
            self.version = version

    def get_distribution(name: str) -> _Distribution:
        try:
            return _Distribution(name, _md_version(name))
        except PackageNotFoundError as exc:
            raise DistributionNotFound(name) from exc

    def fixup_namespace_packages(path_item: str, parent: str | None = None) -> None:
        """No-op: without a real pkg_resources there are no pkg_resources-style namespace packages to fix up."""

    shim.DistributionNotFound = DistributionNotFound
    shim.get_distribution = get_distribution
    shim.fixup_namespace_packages = fixup_namespace_packages
    sys.modules["pkg_resources"] = shim


# Upstream closed Python 3.13 support and shipped it on PyPI (2026-07-14):
# https://github.com/Xilinx/brevitas/issues/1450
# Collect these tests on 3.13+ as well. The pkg_resources shim is separate:
# setuptools >= 82 removed pkg_resources, which brevitas still imports.
_install_pkg_resources_shim()
collect_ignore_glob = []
