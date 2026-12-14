# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""scripts/compute_version.py and the tag names: quark-eval's own releases are ``quark-eval-vX.Y.Z``,
its nightlies ``quark-eval-nightly-*``; the plain ``vX.Y.Z`` / ``nightly-*`` tags here are Quark's and
are never a quark-eval version."""

from __future__ import annotations

import importlib.util
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"


@pytest.fixture(scope="module")
def cv():
    spec = importlib.util.spec_from_file_location("compute_version", ROOT / "scripts" / "compute_version.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["compute_version"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def hatch_version():
    tomllib = pytest.importorskip("tomllib")
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["hatch"]["version"]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with both sets of tags: quark-eval's release at the first commit, then Quark's
    release and both nightlies on later (nearer) commits."""
    _git(tmp_path, "init", "--quiet", "--initial-branch=main")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "test")
    for n, tags in enumerate(
        [
            ["quark-eval-v0.7.0"],
            ["quark-eval-nightly-0.8.0.dev20261124", "nightly-0.15.0.dev20261124"],
            ["v0.15.0rc1", "v0.15.0"],
            [],
        ]
    ):
        _git(tmp_path, "commit", "--quiet", "--allow-empty", "-m", f"fix: change {n}")
        for tag in tags:
            _git(tmp_path, "tag", "-a", tag, "-m", tag)
    return tmp_path


@pytest.mark.parametrize(
    ("text", "parsed"),
    [
        ("quark-eval-v0.7.0", (0, 7, 0)),
        ("0.8.0", (0, 8, 0)),
        ("v0.15.0", None),
        ("v0.14rc1", None),
        ("v0.15.0.post1", None),
        ("nightly-0.15.0.dev20261124", None),
        ("quark-eval-nightly-0.8.0.dev20261124", None),
    ],
)
def test_only_quark_eval_release_tags_are_versions(cv, text, parsed):
    assert cv.parse_semver(text) == parsed


def test_release_tag(cv):
    assert cv.release_tag("0.8.0") == "quark-eval-v0.8.0"


def test_the_last_release_and_the_next_version_ignore_quark_tags(cv, repo, monkeypatch):
    monkeypatch.chdir(repo)
    assert cv.last_tag() == "quark-eval-v0.7.0"
    # Three fix commits since quark-eval-v0.7.0, whatever Quark tagged on them.
    assert cv.compute() == ("0.7.1", "patch", True)


def test_hatch_vcs_describes_from_quark_eval_release_tags_only(hatch_version, repo):
    describe = shlex.split(hatch_version["raw-options"]["git_describe_command"])
    assert _git(repo, *describe[1:]).startswith("quark-eval-v0.7.0-3-g")


def test_hatch_vcs_tag_regex_reads_the_version_of_a_release_tag_only(hatch_version):
    tag_regex = re.compile(hatch_version["raw-options"]["tag_regex"])
    assert tag_regex.match("quark-eval-v0.7.0").group("version") == "0.7.0"
    for other in ("v0.15.0", "v0.15.0rc1", "nightly-0.15.0.dev20261124", "quark-eval-nightly-0.8.0.dev20261124"):
        assert tag_regex.match(other) is None


def test_every_place_that_names_the_tags_uses_the_prefixes_of_compute_version(cv, hatch_version):
    tomllib = pytest.importorskip("tomllib")
    describe = hatch_version["raw-options"]["git_describe_command"]
    assert f"--match {cv.TAG_PREFIX}[0-9]*" in describe
    assert hatch_version["raw-options"]["tag_regex"].startswith(f"^{cv.TAG_PREFIX}(")
    cliff = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["git-cliff"]["git"]
    assert cliff["tag_pattern"] == f"{cv.TAG_PREFIX}[0-9]*"

    def env(workflow: str) -> dict:
        return yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))["env"]

    policy = yaml.safe_load((ROOT / "release" / "policy.yaml").read_text(encoding="utf-8"))
    assert (policy["tag_prefix"], policy["nightly_tag_prefix"]) == (cv.TAG_PREFIX, cv.NIGHTLY_TAG_PREFIX)
    # release.yml names the tag it hands relkit (the policy above) with the same prefix.
    assert f'tag="{cv.TAG_PREFIX}$version"' in (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    assert env("nightly.yml")["NIGHTLY_TAG_PREFIX"] == cv.NIGHTLY_TAG_PREFIX
    assert env("cleanup.yml")["NIGHTLY_TAG_PREFIX"] == cv.NIGHTLY_TAG_PREFIX
