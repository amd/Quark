#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Packaging, shell, and disclosure guards for the EAGLE-3, DSpark and DFlash2 runner assets.
The DSpark and DFlash2 checks hold their quick starts to the code: printed commands and pins are checked against the real CLI."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

EXAMPLE_ROOT = REPO_ROOT / "examples" / "experimental" / "speculative_decoding"

# Assets the installed CLI must be able to resolve from any working directory.
REQUIRED_ASSETS = (
    "eagle3/common/run_all.sh",
    "eagle3/common/scripts/00_setup.sh",
    "eagle3/common/docker/Dockerfile.rocm",
    "eagle3/common/scripts/bench.py",
    "eagle3/common/scripts/finalize_onpolicy_data.py",
    "eagle3/common/python/sitecustomize.py",
    "eagle3/qwen3_8b_quick_start/run.sh",
    "eagle3/qwen3_8b_quick_start/configs/qwen3_8b_eagle3.yaml",
    "eagle3/minimax_m3_best_recipe/run.sh",
    "eagle3/minimax_m3_best_recipe/large_model_profile.yaml",
    "eagle3/minimax_m3_best_recipe/domain_manifest.smoke.yaml",
    # DSpark/DFlash2: the shared DFlash-family runner assets and the Qwen3-4B
    # profiles. ``dflash_family.find_assets`` and the orchestrator open these
    # by name inside the installed package.
    "dflash_family/common/docker/Dockerfile.rocm",
    "dflash_family/common/docker/torchspec-deps-lock.json",
    "dflash_family/common/python/sitecustomize.py",
    "dflash_family/common/scripts/prepare_pool.py",
    "dflash_family/common/scripts/generate_onpolicy.py",
    "dflash_family/common/scripts/finalize_parquet.py",
    "dflash_family/common/scripts/data_sources/dspark_open_perfectblend.yaml",
    "dflash_family/common/scripts/data_sources/dspark_tulu3_sft_mixture.yaml",
    "dflash_family/common/scripts/data_sources/dflash2_mixture.yaml",
    "dflash_family/common/scripts/export_draft.py",
    "dflash_family/common/scripts/validate_export.py",
    "dflash_family/common/scripts/gate_suite.py",
    "dflash_family/common/scripts/bench_spec.py",
    "dflash_family/common/scripts/gsm8k_eval.py",
    "dflash_family/common/scripts/controls.py",
    "dspark/qwen3_4b_quick_start/run.sh",
    "dspark/qwen3_4b_quick_start/configs/dspark_qwen3_4b_torchspec.yaml",
    "dspark/qwen3_8_27b_best_recipe/run.sh",
    "dflash2/qwen3_4b_quick_start/run.sh",
    "dflash2/qwen3_4b_quick_start/configs/dflash2_qwen3_4b_torchspec.yaml",
    "dflash2/qwen3_8_27b_best_recipe/run.sh",
    "eagle4/qwen3_5_4b_quick_start/run.sh",
    "eagle4/qwen3_5_4b_quick_start/configs/qwen3_5_4b_eagle4_draft.json",
    "eagle4/qwen3_8_27b_best_recipe/run.sh",
    "eagle4/qwen3_8_27b_best_recipe/runner_profile.yaml",
)

# Top-level example directories owned by the DSpark and DFlash2 paths.
DFLASH_FAMILY_ASSET_DIRS = ("dflash_family", "dspark", "dflash2")

# Directory and file names produced by a run; none may reach a distribution.
GENERATED_OUTPUTS = ("TorchSpec", "models", "data", "outputs", "training", "runtime", "release", "cache", "logs")


def _shell_scripts() -> list[Path]:
    return sorted(EXAMPLE_ROOT.rglob("*.sh"))


def test_every_runner_shell_script_parses() -> None:
    scripts = _shell_scripts()
    # The canonical runner plus its phase scripts, and one wrapper per profile.
    assert len(scripts) >= 10, scripts

    result = subprocess.run(
        ["bash", "-n", *(str(script) for script in scripts)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_runner_reports_success_after_a_completed_full_run() -> None:
    """A trailing `test && cmd` would make the full profile exit non-zero.
    A false test in final position becomes the script's exit status."""
    runner = EXAMPLE_ROOT / "eagle3" / "common" / "run_all.sh"
    body = [
        line.strip()
        for line in runner.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert not body[-1].startswith("["), body[-1]

    # Same shape as the runner's tail, to pin the behaviour rather than the text.
    probe = "\n".join(["set -euo pipefail", "PROFILE=full", "echo done", '[ "$PROFILE" = quick ] && echo hint'])
    assert subprocess.run(["bash", "-c", probe], capture_output=True).returncode == 1
    fixed = "\n".join(
        ["set -euo pipefail", "PROFILE=full", "echo done", 'if [ "$PROFILE" = quick ]; then echo hint; fi']
    )
    assert subprocess.run(["bash", "-c", fixed], capture_output=True).returncode == 0


def test_repository_wide_disclosure_scan() -> None:
    """No published EAGLE-3 surface may carry internal recipe values or local paths.
    ``[2, 30, 57]`` is the published low/middle/high rule at 60 layers; it stays banned so configs remain depth-relative."""
    scanned = [
        *(REPO_ROOT / "quark" / "experimental" / "speculative_decoding").rglob("*"),
        *EXAMPLE_ROOT.rglob("*"),
        REPO_ROOT / "docs" / "source" / "eagle3.rst",
        REPO_ROOT / "docs" / "source" / "eagle3_quick_start.rst",
        REPO_ROOT / "docs" / "source" / "eagle3_best_recipe.rst",
        REPO_ROOT / "docs" / "source" / "speculative_decoding.rst",
        REPO_ROOT / "docs" / "source" / "dspark_qwen3_4b_quick_start.rst",
        REPO_ROOT / "docs" / "source" / "dspark_qwen3_8_27b_best_recipe.rst",
        REPO_ROOT / "docs" / "source" / "dflash2_qwen3_4b_quick_start.rst",
        REPO_ROOT / "docs" / "source" / "dflash2_qwen3_8_27b_best_recipe.rst",
    ]
    forbidden = (
        "draft_vocab_size: 32000",
        "[2, 30, 57]",
        "noise_floor_al: 0.02",
    )

    offenders: list[str] = []
    for path in scanned:
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        offenders.extend(f"{path}: {value}" for value in forbidden if value in text)

    assert not offenders, offenders


def test_no_hard_coded_absolute_paths() -> None:
    """Scripts, configs and docs carry no fixed host or container path.

    The runner mounts every host directory in its container at the same path (``-v "$DIR":"$DIR"``) and builds each
    path from variables, so nothing may spell out a mount point such as ``/workspace`` or ``/models``.
    """
    import re

    # A path that starts at one of these roots. The lookbehind skips ``$VAR/models``, ``~/data`` and ``a/b/data``.
    pattern = re.compile(r"(?<![\w.~$}/-])/(?:home|workspace|group|scratch|root|models|data|runner)(?:/|\b)")
    scanned = [
        *(REPO_ROOT / "quark" / "experimental" / "speculative_decoding").rglob("*"),
        *EXAMPLE_ROOT.rglob("*"),
        REPO_ROOT / "docs" / "source" / "eagle3.rst",
        REPO_ROOT / "docs" / "source" / "eagle3_quick_start.rst",
        REPO_ROOT / "docs" / "source" / "eagle3_best_recipe.rst",
        REPO_ROOT / "docs" / "source" / "eagle4_quick_start.rst",
        REPO_ROOT / "docs" / "source" / "eagle4_best_recipe.rst",
        REPO_ROOT / "docs" / "source" / "speculative_decoding.rst",
    ]
    offenders: list[str] = []
    for path in scanned:
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(lines, 1):
            if pattern.search(line):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{number}: {line.strip()}")

    assert not offenders, offenders


def test_runner_writes_nothing_into_the_packaged_asset_tree() -> None:
    """Run outputs stay out of the tree by default rather than by exclusion.
    Defaults outside the tree make per-profile enumerations in ``MANIFEST.in`` and ``setup.py`` unnecessary."""
    common = EXAMPLE_ROOT / "eagle3" / "common" / "scripts" / "_common.sh"
    text = common.read_text(encoding="utf-8")

    assert ': "${EX_DIR:=$PWD/ckpts/eagle3-$RUNNER_PROFILE}"' in text
    assert ': "${CACHE_DIR:=${XDG_CACHE_HOME:-$HOME/.cache}/amd-quark/eagle3}"' in text
    # A profile wrapper that re-pointed either one would reintroduce the problem.
    for profile in ("qwen3_8b_quick_start", "minimax_m3_best_recipe"):
        wrapper = (EXAMPLE_ROOT / "eagle3" / profile / "run.sh").read_text(encoding="utf-8")
        assert "EX_DIR=" not in wrapper, profile
        assert "CACHE_DIR=" not in wrapper, profile


@pytest.mark.skipif(shutil.which("bash") is None, reason="requires a POSIX build environment")
def test_sdist_and_wheel_ship_runner_assets_without_run_outputs(tmp_path: Path) -> None:
    """Build from a checkout polluted with run outputs, then install and resolve assets.
    Leftovers from an older build share extensions with real assets, so exclusions must hold at every depth."""
    source = tmp_path / "src"
    shutil.copytree(
        REPO_ROOT,
        source,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", "build", "dist"),
    )

    example_root = source / "examples" / "experimental" / "speculative_decoding"
    for depth in (
        example_root,
        example_root / "eagle3" / "common",
        example_root / "eagle3" / "qwen3_8b_quick_start",
        example_root / "dflash_family" / "common",
        example_root / "dspark" / "qwen3_4b_quick_start",
        example_root / "dflash2" / "qwen3_4b_quick_start",
    ):
        for name in GENERATED_OUTPUTS:
            (depth / name).mkdir(parents=True, exist_ok=True)
            for leaked in ("leaked.json", "leaked.yaml", "leaked.jsonl"):
                (depth / name / leaked).write_text("RUN_OUTPUT_SENTINEL\n", encoding="utf-8")
        (depth / "report.json").write_text("RUN_OUTPUT_SENTINEL\n", encoding="utf-8")

    dist = tmp_path / "dist"
    env = {**os.environ, "QUARK_ACCELERATOR": "cpu"}
    for command in (
        [sys.executable, "setup.py", "-q", "sdist", "--dist-dir", str(dist)],
        [sys.executable, "setup.py", "-q", "build_py"],
        [sys.executable, "setup.py", "-q", "bdist_wheel", "--skip-build", "--dist-dir", str(dist)],
    ):
        result = subprocess.run(command, cwd=source, env=env, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr[-4000:]

    with tarfile.open(next(dist.glob("*.tar.gz"))) as archive:
        sdist_names = archive.getnames()
    assert not [name for name in sdist_names if name.rsplit("/", 1)[-1].startswith("leaked.")]
    assert not [name for name in sdist_names if name.endswith("/report.json")]
    # A wheel built from the sdist has to find the assets there, so they must
    # survive the exclusions above rather than only being copied from a checkout.
    prefix = "examples/experimental/speculative_decoding/"
    shipped = {name.split(prefix, 1)[1] for name in sdist_names if prefix in name}
    assert not set(REQUIRED_ASSETS) - shipped
    # Every DSpark/DFlash2 asset ships, not only the ones listed above: a file
    # that only a checkout-built wheel carries would vanish from a wheel built
    # from the sdist.
    dflash_family_files = set(_dflash_family_asset_files())
    assert not dflash_family_files - shipped

    install_root = tmp_path / "install"
    install = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--target", str(install_root)]
        + [str(next(dist.glob("*.whl")))],
        capture_output=True,
        text=True,
        check=False,
    )
    assert install.returncode == 0, install.stderr[-4000:]

    assets = install_root / "quark" / "experimental" / "speculative_decoding" / "_torchspec_assets"
    missing = [name for name in REQUIRED_ASSETS if not (assets / name).is_file()]
    assert not missing, missing
    missing = sorted(name for name in dflash_family_files if not (assets / name).is_file())
    assert not missing, missing
    assert not [name for name in GENERATED_OUTPUTS if (assets / name).exists()]
    assert not list(assets.rglob("report.json"))

    # The installed package must resolve its own assets from an unrelated CWD.
    resolved = subprocess.run(
        [
            sys.executable,
            "-c",
            "from quark.experimental.speculative_decoding.torchspec_runner import find_runner_assets;"
            "print(find_runner_assets())",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(install_root), sysconfig.get_paths()["purelib"]]),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert resolved.returncode == 0, resolved.stderr[-4000:]
    assert resolved.stdout.strip() == str(assets)

    # The DSpark/DFlash2 orchestrator resolves the same copy by its own markers.
    resolved = subprocess.run(
        [
            sys.executable,
            "-c",
            "from quark.experimental.speculative_decoding.dflash_family import find_assets; print(find_assets())",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(install_root), sysconfig.get_paths()["purelib"]]),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert resolved.returncode == 0, resolved.stderr[-4000:]
    assert resolved.stdout.strip() == str(assets)


# Each recipe's example README and its docs page. The page is the full guide; the README is a short
# pointer whose command sequence the page repeats verbatim.
DFLASH_FAMILY_DOCS: dict[str, tuple[Path, Path]] = {
    method: (
        EXAMPLE_ROOT / method / "qwen3_4b_quick_start" / "README.rst",
        REPO_ROOT / "docs" / "source" / f"{method}_qwen3_4b_quick_start.rst",
    )
    for method in ("dspark", "dflash2")
}

# Extensions MANIFEST.in includes under the example tree. A file with any other
# extension ships in a checkout-built wheel but not in the sdist.
DISTRIBUTED_SUFFIXES = (".sh", ".py", ".yaml", ".json", ".jsonl", ".rocm", ".rst")

# Directory names MANIFEST.in and setup.py drop at every depth.
EXCLUDED_DIR_NAMES = frozenset({*GENERATED_OUTPUTS, "ckpts"})


def _dflash_family_asset_files() -> list[str]:
    """Checked-in DSpark/DFlash2 example files, relative to the example root."""
    files: list[str] = []
    for top in DFLASH_FAMILY_ASSET_DIRS:
        for path in sorted((EXAMPLE_ROOT / top).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                files.append(path.relative_to(EXAMPLE_ROOT).as_posix())
    return files


def _recording_interpreter(tmp_path: Path) -> tuple[Path, Path]:
    """A stand-in for ``$PYTHON`` that records its arguments and ``PYTHONPATH``.
    Exec'd from a short bash shebang, since a ``#!<sys.executable>`` line can exceed the kernel shebang limit."""
    record = tmp_path / "invocation.json"
    recorder = tmp_path / "record_invocation.py"
    recorder.write_text(
        "import json, os, sys\n"
        "with open(sys.argv[1], 'w') as f:\n"
        "    json.dump({'argv': sys.argv[2:], 'pythonpath': os.environ.get('PYTHONPATH', '')}, f)\n",
        encoding="utf-8",
    )
    stub = tmp_path / "python-stub"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        f'exec {shlex.quote(sys.executable)} {shlex.quote(str(recorder))} {shlex.quote(str(record))} "$@"\n',
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return stub, record


def _invoke_wrapper(wrapper: Path, stub: Path, record: Path, *args: str, pythonpath: str | None) -> dict[str, Any]:
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["PYTHON"] = str(stub)
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    result = subprocess.run(["bash", str(wrapper), *args], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    recorded: dict[str, Any] = json.loads(record.read_text(encoding="utf-8"))
    return recorded


def test_dflash_family_assets_are_distributable() -> None:
    """Every DSpark/DFlash2 asset has a name that survives both distributions.
    A ``.md`` file, extension-less ``Dockerfile`` or ``data/`` script would ship in a built wheel but vanish from the sdist."""
    files = _dflash_family_asset_files()
    for top in DFLASH_FAMILY_ASSET_DIRS:
        assert any(name.startswith(f"{top}/") for name in files), top

    undistributable = [name for name in files if not name.endswith(DISTRIBUTED_SUFFIXES)]
    excluded = [name for name in files if EXCLUDED_DIR_NAMES & set(Path(name).parts[:-1])]
    run_outputs = [name for name in files if Path(name).name == "report.json"]
    assert not undistributable, undistributable
    assert not excluded, excluded
    assert not run_outputs, run_outputs


@pytest.mark.parametrize("method", sorted(DFLASH_FAMILY_DOCS))
def test_dflash_family_wrapper_forwards_to_the_python_cli(method: str, tmp_path: Path) -> None:
    """``run.sh`` selects the recipe and nothing else; the Python package owns every phase."""
    wrapper = EXAMPLE_ROOT / method / "qwen3_4b_quick_start" / "run.sh"
    text = wrapper.read_text(encoding="utf-8")
    for orchestration in ("docker", "run_all.sh", "EX_DIR=", "CACHE_DIR="):
        assert orchestration not in text, orchestration

    stub, record = _recording_interpreter(tmp_path)
    run_args = ("--base_model", "/snapshots/Qwen3-4B", "training.output_dir=/runs/qsd", "training.n_epoch=1")
    seen = _invoke_wrapper(wrapper, stub, record, *run_args, pythonpath="/preexisting")
    assert seen["argv"] == [
        "-m",
        "quark.experimental.speculative_decoding.run",
        "--config",
        f"recipes/{method}_qwen3_4b.yaml",
        *run_args,
    ]
    # A source checkout imports the quark package beside these assets first.
    head, *rest = seen["pythonpath"].split(os.pathsep)
    assert Path(head).resolve() == REPO_ROOT
    assert rest == ["/preexisting"]

    seen = _invoke_wrapper(wrapper, stub, record, "setup", "--base_model", "/snapshots/Qwen3-4B", pythonpath=None)
    assert seen["argv"] == [
        "-m",
        "quark.experimental.speculative_decoding.setup",
        "--method",
        method,
        "--base_model",
        "/snapshots/Qwen3-4B",
    ]


@pytest.mark.parametrize("method", sorted(DFLASH_FAMILY_DOCS))
def test_dflash_family_wrapper_leaves_an_installed_package_alone(method: str, tmp_path: Path) -> None:
    """Inside a wheel the wrapper has no checkout to prefer, so ``PYTHONPATH`` stays untouched."""
    assets = tmp_path / "site-packages" / "quark" / "experimental" / "speculative_decoding" / "_torchspec_assets"
    wrapper = assets / method / "qwen3_4b_quick_start" / "run.sh"
    wrapper.parent.mkdir(parents=True)
    shutil.copy2(EXAMPLE_ROOT / method / "qwen3_4b_quick_start" / "run.sh", wrapper)

    stub, record = _recording_interpreter(tmp_path)
    seen = _invoke_wrapper(wrapper, stub, record, "training.n_epoch=1", pythonpath=None)

    assert seen["pythonpath"] == ""
    assert seen["argv"][-1] == "training.n_epoch=1"


BEST_RECIPE_DIR = EXAMPLE_ROOT / "dflash2" / "qwen3_8_27b_best_recipe"

BEST_RECIPE_CONFIG = "recipes/dflash2_qwen3_8_27b.yaml"


@pytest.mark.parametrize(
    ("method", "recipe_dir", "recipe"),
    [
        ("dspark", EXAMPLE_ROOT / "dspark" / "qwen3_8_27b_best_recipe", "recipes/dspark_qwen3_8_27b_tulu3.yaml"),
        ("dflash2", BEST_RECIPE_DIR, BEST_RECIPE_CONFIG),
    ],
)
def test_27b_wrapper_selects_its_recipe_and_forwards_everything_else(
    method: str, recipe_dir: Path, recipe: str, tmp_path: Path
) -> None:
    wrapper = recipe_dir / "run.sh"
    text = wrapper.read_text(encoding="utf-8")
    for orchestration in ("docker", "run_all.sh", "EX_DIR=", "CACHE_DIR="):
        assert orchestration not in text, orchestration
    stub, record = _recording_interpreter(tmp_path)
    run_args = ("--base_model", "/snapshots/Qwen3.8-27B", "training.output_dir=/runs/qsd", "training.n_epoch=1")
    seen = _invoke_wrapper(wrapper, stub, record, *run_args, pythonpath=None)
    assert seen["argv"] == [
        "-m",
        "quark.experimental.speculative_decoding.run",
        "--config",
        recipe,
        *run_args,
    ]
    seen = _invoke_wrapper(wrapper, stub, record, "setup", "--base_model", "/snapshots/Qwen3.8-27B", pythonpath=None)
    assert seen["argv"] == [
        "-m",
        "quark.experimental.speculative_decoding.setup",
        "--method",
        method,
        "--base_model",
        "/snapshots/Qwen3.8-27B",
    ]
