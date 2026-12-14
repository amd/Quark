# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Print the pinned model's snapshot path in the Hugging Face cache (HF_HOME), after checking
that everything the end-to-end cases read is there.

In CI, HF_HOME is the shared NFS cache and HF_HUB_OFFLINE=1, as in Quark's CI: nothing is
downloaded, and a missing entry fails here, before any backend runs, saying what to seed.
Locally, without HF_HUB_OFFLINE, missing files are downloaded (and the backends prepare the
datasets themselves). MODEL_ID and MODEL_REVISION name the model.

HF_CACHE_SOURCE, if set, is a cache to read from but not write to (the Windows runners reach the
shared one over SMB, read-only, while Hugging Face takes lock files in its cache even offline):
the entries the cases read are copied from it into HF_HOME first.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from quark_eval.backends.swebench import _DATASETS as SWE_BENCH_DATASETS

# lm-eval's lambada_openai and gsm8k tasks and EvalScope's gsm8k and ifbench
# load these with `datasets`, which offline needs the hub files and its prepared cache ($HF_HOME/datasets).
DATASETS = {"EleutherAI/lambada_openai": "default", "openai/gsm8k": "main", "allenai/IFBench_test": "default"}
# The swe-bench cases read SWE-bench Lite at the commit the backend pins. They need only the
# hub files: the backend prepares its own copy next to the run.
SNAPSHOTS = [SWE_BENCH_DATASETS["lite"]]
SEED = (
    "Seed it: run this script once online (HF_HUB_OFFLINE unset), which downloads them into HF_HOME, and run the "
    "end-to-end cases once online, whose backends prepare the datasets."
)


def prepared_name(repo: str) -> str:
    """The directory `datasets` prepares ``repo`` in: ``<owner>___<name>``, the name snake-cased as
    `datasets` writes it (``allenai/IFBench_test`` is ``allenai___if_bench_test``)."""
    owner, name = repo.split("/")
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    name = re.sub(r"([a-z\d])([A-Z])", r"\1_\2", name)
    return f"{owner}___{name.replace('-', '_').lower()}"


def prepared_datasets() -> Path:
    """Where `datasets` keeps the datasets it prepared."""
    return Path(os.environ.get("HF_DATASETS_CACHE") or Path(os.environ["HF_HOME"]) / "datasets")


def copy_from(source: Path, model_id: str) -> None:
    """Copy the model's and the datasets' entries from ``source``, laid out as an HF_HOME, into
    HF_HOME (and the prepared datasets into ``prepared_datasets()``)."""
    hub = Path(os.environ["HF_HOME"]) / "hub"
    entries = {source / "hub" / f"models--{model_id.replace('/', '--')}": hub}
    for repo in DATASETS:
        entries[source / "hub" / f"datasets--{repo.replace('/', '--')}"] = hub
        entries[source / "datasets" / prepared_name(repo)] = prepared_datasets()
    for repo, _ in SNAPSHOTS:
        entries[source / "hub" / f"datasets--{repo.replace('/', '--')}"] = hub
    for entry, into in entries.items():
        if not entry.is_dir():
            sys.exit(f"{entry} is not there.\n{SEED}")
        shutil.copytree(entry, into / entry.name, dirs_exist_ok=True)


def main() -> None:
    model_id, revision = os.environ["MODEL_ID"], os.environ["MODEL_REVISION"]
    if os.environ.get("HF_CACHE_SOURCE"):
        copy_from(Path(os.environ["HF_CACHE_SOURCE"]), model_id)
    try:
        model = snapshot_download(model_id, revision=revision)
        for repo in DATASETS:
            snapshot_download(repo, repo_type="dataset")
        for repo, revision in SNAPSHOTS:
            snapshot_download(repo, revision=revision, repo_type="dataset")
    except LocalEntryNotFoundError as exc:
        sys.exit(f"{exc}\n{SEED}")
    if os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true"):
        prepared = prepared_datasets()
        for repo, config in DATASETS.items():
            if not (prepared / prepared_name(repo) / config).is_dir():
                sys.exit(f"no prepared `datasets` cache for {repo} ({config}) under {prepared}.")
    print(model)


if __name__ == "__main__":
    main()
