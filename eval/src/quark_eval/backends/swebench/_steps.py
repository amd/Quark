# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The swe-bench backend's own steps, run by the backend's interpreter (its venv has
huggingface_hub, datasets, docker and swebench); quark-eval itself never imports this file.

    python _steps.py guard   <task dir> <inputs json> <harness logs dir> <redo: 0|1>
    python _steps.py dataset <repo> <revision> <link> <split>
    python _steps.py check-agent <task dir> <retry|final>
    python _steps.py images  <task dir> <dataset> <split> <run id>
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any


class Steps:
    """The steps quark-eval adds around the agent and the harness; ``run`` takes a command line."""

    @staticmethod
    def guard(task_dir: Path, inputs: str, eval_logs: Path, redo: bool) -> None:
        """Record the run's inputs, which the adapter compares a rerun with before anything runs:
        both tools reuse what an earlier run left (mini-swe-agent skips instances already in
        preds.json, the harness reuses an instance's report.json). With redo-existing, start the
        grades over, since the harness would keep the earlier ones."""
        if redo:
            (task_dir / "images.json").unlink(missing_ok=True)
            shutil.rmtree(task_dir / "grade", ignore_errors=True)
            shutil.rmtree(eval_logs, ignore_errors=True)
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "inputs.json").write_text(
            json.dumps(json.loads(inputs), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    # The exit statuses of mini-swe-agent 2.4.6's runner that are the model's own doing: the agent
    # submitted, hit a limit, kept answering in a format it cannot parse, or filled the context. Any
    # other status is the name of the exception that ended the instance (the server is gone or never
    # answered, the model name or key is wrong, the container did not start): the runner then writes
    # an empty patch, which grades as a model that resolves nothing.
    MODEL_ENDINGS = frozenset(
        {"Submitted", "LimitsExceeded", "TimeExceeded", "RepeatedFormatError", "ContextWindowExceededError"}
    )
    LISTED_IDS = 5  # instance ids named per status in the message; all of them are in agent_errors.json

    @classmethod
    def check_agent(cls, task_dir: Path, final: bool) -> None:
        """Find the instances the agent ended on an exception, not on its own work. Each has an
        empty patch in ``preds.json``, so the grade would count a dead server (or a wrong model
        name or key) as a bad model, and a rerun would skip the instance. They are taken out of
        ``preds.json``, so the next run of the agent runs only them. The first check (``final``
        False) lists them in ``agent/retried.json`` and lets the agent run once more; the final
        one fails the workload for what failed again, listed in ``agent/agent_errors.json``. The
        runner writes ``exit_statuses_<time>.yaml`` per invocation; an instance's latest status counts."""
        import yaml

        agent = task_dir / "agent"
        errors_file, retried_file = agent / "agent_errors.json", agent / "retried.json"
        errors_file.unlink(missing_ok=True)
        if not final:
            retried_file.unlink(missing_ok=True)
        preds_file = agent / "preds.json"
        if not preds_file.is_file():
            return
        latest: dict[str, Any] = {}
        # Named after time.time() when each invocation started: the latest one last.
        for path in sorted(
            agent.glob("exit_statuses_*.yaml"), key=lambda p: float(p.stem.removeprefix("exit_statuses_"))
        ):
            by_status = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("instances_by_exit_status") or {}
            for status, instances in by_status.items():
                latest.update(dict.fromkeys(instances, status))
        preds = json.loads(preds_file.read_text(encoding="utf-8"))
        failed = {name: status for name, status in latest.items() if name in preds and status not in cls.MODEL_ENDINGS}
        if not failed:
            return
        preds_file.write_text(
            json.dumps({k: v for k, v in preds.items() if k not in failed}, indent=2), encoding="utf-8"
        )
        groups: dict[str, list[str]] = {}
        for name, status in sorted(failed.items()):
            groups.setdefault(str(status), []).append(name)
        listing = "; ".join(
            f"{status} x{len(names)} ({', '.join(names[: cls.LISTED_IDS])}{', ...' * (len(names) > cls.LISTED_IDS)})"
            for status, names in groups.items()
        )
        if not final:
            retried_file.write_text(json.dumps(failed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(
                f"mini-swe-agent ended {len(failed)} of {len(preds)} instances on an exception, not on the model's "
                f"own work: {listing}. The agent runs once more on them; all are in {retried_file}.",
                file=sys.stderr,
            )
            return
        errors_file.write_text(json.dumps(failed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        sys.exit(
            f"mini-swe-agent ended {len(failed)} of {len(preds)} instances on an exception, not on the model's "
            f"own work, and again when it ran them once more: {listing}. Their patches are empty, so grading "
            f"them would score a server that is down, or a wrong model name or key, as a model that resolves "
            f"nothing. They are removed from {preds_file}, so a rerun runs only them; all are in {errors_file}. "
            f"Check the server, the model name and the key; mini-swe-agent's log is {agent / 'minisweagent.log'}."
        )

    @staticmethod
    def dataset(repo: str, revision: str, link: Path, split: str) -> None:
        """The dataset at the pinned commit, through the Hugging Face cache (so HF_HUB_OFFLINE
        and a seeded cache work), linked where both tools read it, and the size of the split in
        ``<task>/dataset.json`` (the instances the task has, whatever the run selects)."""
        from huggingface_hub import snapshot_download
        from swebench.harness.utils import load_swebench_dataset

        snapshot = snapshot_download(repo_id=repo, revision=revision, repo_type="dataset")
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.is_dir():
            shutil.rmtree(link)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(snapshot, target_is_directory=True)
        record = {
            "repo": repo,
            "revision": revision,
            "split": split,
            "instances": len(load_swebench_dataset(str(link), split)),
        }
        (link.parent / "dataset.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def images(cls, task_dir: Path, dataset_path: str, split: str, run_id: str) -> None:
        """Record the digest of the image every graded instance ran in. The dataset names each
        image by tag (``:latest``); both tools use that image, the harness pulling it only when it
        is not already local, so on one host they share the copy the agent pulled. The digest is
        what says which build that was. An instance whose grade an earlier run left (the harness
        reuses it) keeps the digest recorded then: the tag may point at another build by now."""
        import docker
        from swebench.harness.utils import load_swebench_dataset

        reports = sorted((task_dir / "grade").glob(f"*.{run_id}.json"))
        if not reports:
            return
        ids = json.loads(reports[-1].read_text(encoding="utf-8")).get("submitted_ids") or []
        record = task_dir / "images.json"
        earlier = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
        recorded_at = record.stat().st_mtime if record.is_file() else 0.0
        client = docker.from_env()
        recorded = {}
        for instance in load_swebench_dataset(dataset_path, split, ids) if ids else []:
            name, image = instance["instance_id"], instance["image"]
            kept = earlier.get(name)
            if kept and kept["image"] == image and kept["digest"] and cls._graded_before(run_id, name, recorded_at):
                recorded[name] = kept
            else:
                recorded[name] = {"image": image, "digest": cls._digest(client, image)}
        record.write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @staticmethod
    def _graded_before(run_id: str, instance_id: str, moment: float) -> bool:
        """Whether the harness's report of the instance is older than ``moment``: this run
        reused that grade. The harness keeps its reports under the fixed ``logs`` path of the
        working directory, which is where this step runs."""
        reports = list(Path("logs/run_evaluation", run_id).glob(f"*/{instance_id}/report.json"))
        return bool(reports) and all(report.stat().st_mtime <= moment for report in reports)

    @staticmethod
    def _digest(client: Any, name: str) -> str | None:
        import docker

        try:
            attrs = client.images.get(name).attrs
        except docker.errors.ImageNotFound:
            return None
        return str((attrs.get("RepoDigests") or [attrs.get("Id")])[0])

    @classmethod
    def run(cls, argv: list[str]) -> None:
        step, *rest = argv
        if step == "guard":
            cls.guard(Path(rest[0]), rest[1], Path(rest[2]), rest[3] == "1")
        elif step == "dataset":
            cls.dataset(rest[0], rest[1], Path(rest[2]), rest[3])
        elif step == "check-agent":
            cls.check_agent(Path(rest[0]), final={"retry": False, "final": True}[rest[1]])
        elif step == "images":
            cls.images(Path(rest[0]), rest[1], rest[2], rest[3])
        else:
            sys.exit(f"unknown step {step!r}")


if __name__ == "__main__":
    Steps.run(sys.argv[1:])
