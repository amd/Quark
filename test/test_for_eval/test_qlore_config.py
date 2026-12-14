# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""qlore.yaml: the sources the qlore snapshot is built from (devops tools/qlore). qlore itself checks the file
when it runs; these keep it in step with the repository: every lock it reads exists and pins the package it
names, and the design root is the one the design review skill names."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10, as quark_eval.envs reads locks there
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "qlore.yaml").read_text(encoding="utf-8"))


def _canonical(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def test_every_lock_pins_the_package_it_is_read_for() -> None:
    for source in CONFIG["sources"]:
        package = _canonical(source.get("package", source["name"]))
        for lock in source.get("lock", []):
            path = ROOT / lock
            assert path.is_file(), f"{source['name']}: {lock} does not exist"
            names = {_canonical(p["name"]) for p in tomllib.loads(path.read_text(encoding="utf-8"))["package"]}
            assert package in names, f"{source['name']}: {lock} pins no {package}"


def test_the_design_root_is_the_skills() -> None:
    (design,) = [s for s in CONFIG["sources"] if s["kind"] == "confluence"]
    skill = (ROOT / "skills" / "quark-eval-design-review" / "SKILL.md").read_text(encoding="utf-8")
    assert f"/pages/{design['root']}" in skill


def test_the_docs_it_indexes_exist() -> None:
    for source in CONFIG["sources"]:
        for path in source.get("paths", []):
            assert (ROOT / path).exists(), f"{source['name']}: {path} does not exist"
