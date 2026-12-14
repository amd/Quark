# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Build EvalScope's SciCode-Verified sandbox image with the docker CLI, under the tag EvalScope itself would use.

Run with the evalscope venv's Python: ``<venv>/bin/python scicode_sandbox_image.py <context> <test_data_cleaned.h5>``.
It first writes the build context into ``<context>`` (``<EVALSCOPE_CACHE>/scicode_verified/docker``) as the
adapter's ``load()`` does when a run starts (its Dockerfile, its two grading helpers, and the dataset's test data,
downloaded by scicode_preflight.py), so the image can be built before any run.

Why not leave it to EvalScope: it builds through the docker SDK's classic builder, which sends the context as a
tar carrying each file's numeric owner, and a rootless daemon refuses an owner outside its ``/etc/subuid`` range
(``failed to Lchown "Dockerfile" for UID 97746 ...: invalid argument``; the ROCm runners' range is 65536 wide,
their user's uid is 97746). The CLI's BuildKit does not, and the image it builds is the same. EvalScope's own
code picks the tag (a hash of the context's files) and reuses the image when it exists, so its run then finds it:
``Sandbox image prepared: ... (reused=True)``, which the e2e asserts: a context written differently from
``load()``'s would change the tag, and the run would not reuse it. Only the build itself is swapped.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from evalscope.api.sandbox import docker_image
from evalscope.benchmarks.scicode_verified import scicode_verified_adapter
from evalscope.benchmarks.scicode_verified.scicode_verified_adapter import SciCodeVerifiedAdapter

BUILD_TIMEOUT = 25 * 60  # seconds: a build that hangs on PyPI or a registry fails, saying so
HELPERS = ("process_data.py", "test_util.py")


def build_with_the_cli(image: str, path: str, dockerfile: str = "Dockerfile") -> None:
    """EvalScope's ``build_docker_image``, through ``docker build``."""
    try:
        subprocess.run(
            ["docker", "build", "--tag", image, "--file", str(Path(path) / dockerfile), path],
            check=True,
            timeout=BUILD_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        sys.exit(f"docker build of {image} did not finish in {BUILD_TIMEOUT} s: is PyPI or a registry reachable?")


def write_context(context: Path, test_data: Path) -> None:
    """The build context as ``SciCodeVerifiedAdapter.load()`` writes it, without its dataset download."""
    context.mkdir(parents=True, exist_ok=True)
    for stale in context.iterdir():
        if stale.name not in ("Dockerfile", "test_data.h5", *HELPERS):
            stale.unlink()
    for name in HELPERS:
        shutil.copyfile(scicode_verified_adapter.SCICODE_DOCKER_DIR / name, context / name)
    (context / "Dockerfile").write_text(scicode_verified_adapter.DOCKERFILE)
    shutil.copyfile(test_data, context / "test_data.h5")


def main(context: str, test_data: str) -> None:
    write_context(Path(context), Path(test_data))
    docker_image.build_docker_image = build_with_the_cli  # the name EvalScope's builder calls
    # The adapter's own spec for its image; only ``docker_path`` is read, so no adapter (and no dataset) is needed.
    spec = SciCodeVerifiedAdapter.get_sandbox_image_spec(SimpleNamespace(docker_path=Path(context)))  # type: ignore[arg-type]
    result = docker_image.prepare_docker_image(spec)
    print(f"sandbox image {result.image_tag} (reused={result.reused})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
