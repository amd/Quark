#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Test doubles for the quark-cli framework: no uv, no GPU probing, no network."""

from __future__ import annotations

import argparse
import os
import sys
import sysconfig
import venv
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from quark.experimental.cli import api
from quark.experimental.cli.base_cli import BaseQuarkCLICommand
from quark.experimental.cli.core.host import HostProbe
from quark.experimental.cli.core.recipe_command import RecipeCommand
from quark.experimental.cli.core.registry import PackageSource, RecipeRegistry

FIXTURE_PACKAGE = "test_for_cli.framework.fixture_recipes"
REPO_ROOT = Path(__file__).resolve().parents[3]
DEMO_PROJECT = Path(__file__).resolve().parent / "fixture_recipes" / "demo"
FIXTURE_SKILLS = Path(__file__).resolve().parent / "fixture_skills"


class FakeProbe(HostProbe):
    """A host with a fixed accelerator; the venv python is the current interpreter."""

    def __init__(self, accelerator: str = "rocm-7.2.3") -> None:
        self.__dict__.update(
            accelerator=accelerator,
            uv="/fake/uv",
            quark_install_spec=("amd-quark==0.14",),
        )


class FakeInstaller:
    """Records calls instead of running uv. ``create_venv`` makes a real venv without pip (fast, and
    the same on every OS) that sees this interpreter's packages through a ``.pth`` file, as a venv
    synced from a lock would hold them, so the subprocess runner really runs a child there."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def create_venv(self, venv_dir: Path, base_python: Path) -> None:
        self.calls.append(("create_venv", venv_dir))
        venv.EnvBuilder(with_pip=False, symlinks=sys.platform != "win32").create(venv_dir)
        dirs = {"base": str(venv_dir), "platbase": str(venv_dir)}
        site_packages = Path(sysconfig.get_path("purelib", scheme="venv", vars=dirs))
        paths = [str(Path(p or os.curdir).resolve()) for p in sys.path if Path(p or os.curdir).is_dir()]
        (site_packages / "_quark_cli_test.pth").write_text("\n".join(paths) + "\n", encoding="utf-8")

    def sync(self, venv_dir: Path, python: Path, project: Path, extras: Sequence[str], *, exact: bool) -> None:
        self.calls.append(("sync", (project, tuple(extras), exact)))

    def install_quark(self, python: Path, quark: Sequence[str]) -> None:
        self.calls.append(("install_quark", tuple(quark)))

    def check_import(self, python: Path, module: str) -> None:
        self.calls.append(("check_import", module))


def fixture_service(
    cache_root: Path, installer: FakeInstaller | None = None, registry: RecipeRegistry | None = None
) -> api.QuarkCLI:
    return api.QuarkCLI(
        registry=registry or RecipeRegistry([PackageSource(FIXTURE_PACKAGE)]),
        probe=FakeProbe(),
        installer=installer or FakeInstaller(),
        cache_root=cache_root,
    )


class LegacyDemo(BaseQuarkCLICommand):
    """Stands in for a flat pre-QUARK-681 command."""

    ran_with: ClassVar[list[argparse.Namespace]] = []

    @staticmethod
    def register_subcommand(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--old_flag")

    def run(self) -> None:
        LegacyDemo.ran_with.append(self.args)


class DemoCommand(RecipeCommand):
    name = "demo"
    help = "Demo recipes (test fixture)"
    legacy = "cli_core_fakes:LegacyDemo"

    @classmethod
    def service(cls) -> api.QuarkCLI:
        return fixture_service(Path(os.environ["QUARK_CLI_TEST_CACHE"]))
