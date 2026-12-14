# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The engines' locked environments (src/quark_eval/engines/<engine>/)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    import tomli as tomllib

VLLM = Path(__file__).parent.parent / "src" / "quark_eval" / "engines" / "vllm"


def _locked_vllm(lock_file: Path) -> dict[str, str]:
    """The vLLM version each extra locked. The lock has one ``vllm`` entry per extra; the ROCm
    one is the one that comes from the ROCm index, the CUDA one is from elsewhere."""
    lock = tomllib.loads(lock_file.read_text(encoding="utf-8"))
    found = {}
    for entry in (p for p in lock["package"] if p["name"] == "vllm"):
        extra = "rocm" if "wheels.vllm.ai/rocm" in entry["source"]["registry"] else "cuda"
        found[extra] = entry["version"]
    return found


def _public(version: str) -> str:
    """The release, without the local label (``+rocm100``, ``+g<sha>``) that names a build."""
    return version.split("+")[0]


def check_vllm_pin(pyproject: Path, lock_file: Path) -> None:
    """Fail unless the vLLM pin is one pin: each extra names vLLM exactly once and with ``==``, both
    name the same release, ``uv.lock`` locked that release for both, and the ROCm index URL is the
    one of that release (or, for a commit pin, of that commit)."""
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    extras = project["project"]["optional-dependencies"]
    assert set(extras) == {"cuda", "rocm"}, set(extras)
    pinned = {}
    for extra, requirements in extras.items():
        (vllm,) = (r for r in map(Requirement, requirements) if r.name == "vllm")
        (spec,) = vllm.specifier
        assert spec.operator == "==", f"the {extra} extra must pin vllm with ==, not {vllm}"
        pinned[extra] = spec.version
    version = pinned["cuda"]
    assert _public(version) == _public(pinned["rocm"]), f"the extras pin different vLLM releases: {pinned}"
    locked = _locked_vllm(lock_file)
    assert set(locked) == {"cuda", "rocm"}, locked
    assert {_public(v) for v in locked.values()} == {_public(version)}, f"uv.lock locked {locked}, not {version}"
    (index,) = (i for i in project["tool"]["uv"]["index"] if i["name"] == "vllm-rocm")
    local = version.partition("+")[2]
    if not local:  # a release: its ROCm index is the release's
        assert f"/rocm/{version}/" in index["url"], (version, index["url"])
        return
    # A commit pin (``+g<short sha>``): the ROCm index is that commit's, named by its full SHA.
    short = re.match(r"g([0-9a-f]+)", local)
    assert short, f"the local version {local!r} of a commit pin starts with g<short sha>"
    segment = index["url"].split("/rocm/")[1].split("/")[0]
    assert re.fullmatch(r"[0-9a-f]{40}", segment) and segment.startswith(short.group(1)), (version, index["url"])


def test_the_vllm_pin_is_one_pin_the_lock_and_the_rocm_index_agree_on():
    check_vllm_pin(VLLM / "pyproject.toml", VLLM / "uv.lock")


SHA = "bfa7e5b7afe40ebe48288801a2baf5c1135cd881"


def _commit_pin(tmp_path: Path, index_sha: str) -> tuple[Path, Path]:
    """The commit-pin layout of docs/source/install.md, as a small pyproject.toml and uv.lock."""
    version = "0.31.1rc1.dev294+gbfa7e5b7a"
    (tmp_path / "pyproject.toml").write_text(
        f"""
[project]
name = "x"
version = "0"
[project.optional-dependencies]
cuda = ["vllm=={version}"]
rocm = ["vllm=={version}.rocm100", "torch"]
[[tool.uv.index]]
name = "vllm-cuda"
url = "https://wheels.vllm.ai/{SHA}/"
[[tool.uv.index]]
name = "vllm-rocm"
url = "https://wheels.vllm.ai/rocm/{index_sha}/rocm100/"
""",
        encoding="utf-8",
    )
    (tmp_path / "uv.lock").write_text(
        f"""
[[package]]
name = "vllm"
version = "{version}"
source = {{ registry = "https://wheels.vllm.ai/{SHA}/" }}

[[package]]
name = "vllm"
version = "{version}.rocm100"
source = {{ registry = "https://wheels.vllm.ai/rocm/{index_sha}/rocm100/" }}
""",
        encoding="utf-8",
    )
    return tmp_path / "pyproject.toml", tmp_path / "uv.lock"


def test_a_commit_pin_passes_the_same_check(tmp_path):
    check_vllm_pin(*_commit_pin(tmp_path, SHA))


def test_a_rocm_index_of_another_commit_fails_the_check(tmp_path):
    with pytest.raises(AssertionError, match="deadbeef"):
        check_vllm_pin(*_commit_pin(tmp_path, "deadbeef" * 5))


def test_no_engine_type_shares_its_name_with_a_backend():
    """The snapshot records interpreters under one name each: a backend's, or a server's ``engine.type``."""
    from quark_eval.registry import BackendRegistry
    from quark_eval.servers import EngineServer

    assert not set(EngineServer.registered()) & set(BackendRegistry().available())


def test_every_launchable_engine_ships_its_lock_and_names_the_accelerators_it_builds():
    from quark_eval.envs import Accelerator
    from quark_eval.servers import EngineServer

    engines = EngineServer.registered()
    assert "vllm" in engines
    # Engines that run from an image only: no lock, so no accelerator builds either, and they must say
    # they do not run on the subprocess runtime, which would build their environment from the lock.
    image_only = {tag for tag, server in engines.items() if server.lock is None}
    assert "sglang" in image_only
    for tag in image_only:
        assert not engines[tag].accelerators, tag
        assert "subprocess" in engines[tag].unsupported_runtimes, f"engine {tag!r} ships no lock but allows subprocess"
    for tag, server in engines.items():
        if tag in image_only:
            continue
        assert server.lock is not None, f"engine {tag!r} ships no lock"
        assert "subprocess" not in server.unsupported_runtimes, f"engine {tag!r} ships a lock but refuses subprocess"
        assert (server.lock / "pyproject.toml").is_file() and (server.lock / "uv.lock").is_file(), tag
        extras = tomllib.loads((server.lock / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        assert {str(a) for a in server.accelerators} == set(extras["optional-dependencies"]), tag
    assert engines["vllm"].accelerators == {Accelerator.CUDA, Accelerator.ROCM}
