# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Prepare the host for the SciCode-Verified end-to-end case, and fail, saying what and why, when a network
step it depends on does not work: the case runs EvalScope's Docker sandbox on the runner's own daemon, whose
first use on a host downloads a 1.1 GB dataset from Hugging Face, pulls two base images from Docker Hub and
builds the grading image with `pip install` from PyPI inside a container (5 to 10 minutes on a good network).
Each step has a timeout and a few retries, so a runner whose egress is restricted or throttled fails here with
the cause instead of hanging inside EvalScope's `docker build`.

Environment: QUARK_EVAL_E2E_SCICODE_CACHE (the host's persistent cache: the dataset goes under it, in the two
layouts EvalScope reads) and QUARK_EVAL_E2E_SCICODE_REVISION (the dataset's pinned revision). Uses the docker
CLI and huggingface_hub; the download ignores HF_HUB_OFFLINE (the shared offline cache has no such dataset).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

DATASET = "shhu2001/SciCode-Verified"
# The base images of the Dockerfile EvalScope writes (evalscope/benchmarks/scicode_verified): moving tags, which
# EvalScope pulls with its `docker build`; pulling them first shows a Docker Hub throttle or outage as such.
BASE_IMAGES = ("python:3.11-slim", "python:3.12-slim")
# What `pip install` in the build reaches, from a container: any HTTP answer shows the host is reachable.
PYPI_HOSTS = ("https://pypi.org/simple/numpy/", "https://files.pythonhosted.org/")
ATTEMPTS = 3
PYPI_PROBE = (
    "import sys, urllib.request, urllib.error\n"
    "for url in sys.argv[1:]:\n"
    "    try:\n"
    "        urllib.request.urlopen(url, timeout=30).read(64)\n"
    "    except urllib.error.HTTPError:\n"
    "        pass  # an answer, so the host is reachable\n"
    "    print('reachable', url)\n"
)


def fail(message: str) -> None:
    sys.exit(f"scicode_preflight: {message}")


def run(argv: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    """``argv`` with a timeout; a command that hangs or cannot start is a failure that says so."""
    try:
        return subprocess.run(argv, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as exc:
        fail(f"`{' '.join(argv)}` did not complete within {timeout} s: {exc}")
        raise


def retried(what: str, argv: list[str], timeout: int, hint: str) -> None:
    """Run ``argv`` until it succeeds, up to ATTEMPTS times with a growing pause; the last output is the error."""
    for attempt in range(1, ATTEMPTS + 1):
        started = time.monotonic()
        proc = run(argv, timeout)
        if proc.returncode == 0:
            print(f"scicode_preflight: {what}: ok in {time.monotonic() - started:.0f} s", flush=True)
            return
        print(f"scicode_preflight: {what}: attempt {attempt} of {ATTEMPTS} failed", flush=True)
        if attempt == ATTEMPTS:
            fail(f"{what} failed: {(proc.stderr or proc.stdout).strip()[-1500:]}\n{hint}")
        time.sleep(20 * attempt)


def check_docker() -> None:
    """The daemon the sandbox will use answers, and the SDK finds it where the CLI does."""
    proc = run(["docker", "version", "--format", "{{.Server.Version}}"], 60)
    if proc.returncode != 0:
        fail(f"the docker daemon does not answer: {proc.stderr.strip()[-1500:]}")
    docker_host = os.environ.get("DOCKER_HOST", "(unset)")
    print(f"scicode_preflight: docker daemon {proc.stdout.strip()}, DOCKER_HOST={docker_host}")
    if not os.environ.get("DOCKER_HOST"):
        # The docker SDK EvalScope uses reads DOCKER_HOST, not the CLI's contexts: on a runner whose CLI finds
        # a rootless daemon through a context, the sandbox would not find it.
        context = run(["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], 60)
        print(f"scicode_preflight: docker context endpoint {context.stdout.strip()}")


def download_dataset(cache: Path, revision: str) -> None:
    """The dataset at its pinned revision, into the layout EvalScope's file download reads (the data's 1.1 GB
    h5 file: ``$MODELSCOPE_CACHE/datasets``); its `datasets` loader fetches the small rest itself, when it runs."""
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    from huggingface_hub import snapshot_download

    target = cache / "modelscope" / "datasets"
    for attempt in range(1, ATTEMPTS + 1):
        started = time.monotonic()
        try:
            path = snapshot_download(DATASET, repo_type="dataset", revision=revision, cache_dir=target)
        except Exception as exc:  # whatever the Hub client raises, the failure is reported with its reason
            print(
                f"scicode_preflight: dataset download: attempt {attempt} of {ATTEMPTS} failed: {exc!r}"[:600],
                flush=True,
            )
            if attempt == ATTEMPTS:
                endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
                fail(
                    f"cannot download {DATASET}@{revision} from {endpoint}: {exc!r}\n"
                    "If this is a network error: the runner must reach Hugging Face (huggingface.co and its CDN "
                    "hosts for large files), or this host's SciCode cache must be seeded by hand; "
                    "if it is a disk error: free space under the cache and HF_HOME."
                )
            time.sleep(20 * attempt)
            continue
        h5 = Path(path) / "test_data_cleaned.h5"
        if not h5.is_file() or h5.stat().st_size < 10**9:
            fail(f"{h5} is missing or too small ({h5.stat().st_size if h5.exists() else 0} bytes)")
        print(
            f"scicode_preflight: dataset {DATASET}@{revision} ({h5.stat().st_size >> 20} MB h5): ok in "
            f"{time.monotonic() - started:.0f} s, at {path}",
            flush=True,
        )
        return


def main() -> None:
    cache = Path(os.environ["QUARK_EVAL_E2E_SCICODE_CACHE"])
    revision = os.environ["QUARK_EVAL_E2E_SCICODE_REVISION"]
    cache.mkdir(parents=True, exist_ok=True)
    check_docker()
    download_dataset(cache, revision)
    for image in BASE_IMAGES:
        retried(
            f"docker pull {image}",
            ["docker", "pull", "--quiet", image],
            900,
            "Docker Hub throttles anonymous pulls per egress IP: the job logs in with the org's token first; "
            "otherwise reach a mirror or pre-load these images on the host.",
        )
    retried(
        "a container reaching PyPI",
        ["docker", "run", "--rm", BASE_IMAGES[1], "python", "-c", PYPI_PROBE, *PYPI_HOSTS],
        180,
        "EvalScope builds the sandbox image with `pip install` inside a container (numpy, scipy, h5py, sympy, "
        "matplotlib): the container network needs egress to pypi.org and files.pythonhosted.org, or an index "
        "mirror, which EvalScope's Dockerfile cannot be given.",
    )
    images = run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}} {{.Size}}", "scicode-verified-benchmark"], 60
    )
    print(
        f"scicode_preflight: sandbox images on this host: {images.stdout.strip() or '(none yet: the run builds one)'}"
    )


if __name__ == "__main__":
    main()
