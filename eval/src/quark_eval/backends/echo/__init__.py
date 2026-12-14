# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Echo backend — a real, dependency-free reference backend.

It proves the subprocess seam end-to-end: build_invocation writes a tiny Python
runner into the workdir and returns an argv that executes it in a real subprocess;
the runner fabricates deterministic per-task metrics and writes a native JSON file;
parse_output reads that file back and normalizes it into a BackendRun. No models,
no network, no backend deps — just the broker machinery exercised for real. Like every
backend it runs in its own managed venv, here an empty one built from its lock.
"""

from __future__ import annotations

import json
from pathlib import Path

from ...backend import BackendAdapter, BackendInfo, Capabilities, Invocation, Phase
from ...config import EvalRequest, Workload
from ...pins import Layer, Pin
from ...result import BackendRun, Metric, TaskResult

_RUNNER = """\
import hashlib, json, sys
tasks = sys.argv[1:]
out = {"backend": "echo", "version": "0.1", "results": []}
for t in tasks:
    # Deterministic pseudo-score from the task name, so runs are reproducible.
    h = int(hashlib.sha256(t.encode()).hexdigest(), 16)
    acc = round(0.30 + (h % 700) / 1000, 4)   # 0.300 .. 0.999
    out["results"].append({"task": t, "acc": acc})
json.dump(out, open("echo_result.json", "w"), indent=2)
print(f"echo: scored {len(tasks)} task(s)")
"""


class EchoBackend(BackendAdapter):
    name = "echo"
    result_env = ()  # no model and no service: nothing in its environment changes a result
    layers = frozenset()
    lock = Path(__file__).parent
    info = BackendInfo(
        summary="A dependency-free demo backend: a real subprocess that scores each task deterministically "
        "from its name.",
        command="a generated Python script, in its own managed venv (which has no packages)",
        notes=("Needs no model and no service; takes no args. The scores mean nothing.",),
    )

    def pins(self, request: EvalRequest, wl: Workload) -> dict[Layer, Pin]:
        return {}  # it scores task names, not a dataset

    def capabilities(self) -> Capabilities:
        return Capabilities(creates_containers=False, needs_url=False)

    def build_invocation(self, request: EvalRequest, wl: Workload, workdir: Path) -> Invocation:
        runner = workdir / "_echo_runner.py"
        argv = [str(self.native_env().python), runner.name, *wl.tasks]
        phase = Phase(
            argv=argv,
            generated_files={runner: _RUNNER},
            output_glob="echo_result.json",
        )
        return Invocation(phases=[phase], cwd=workdir, output_glob="echo_result.json")

    def parse_output(self, request: EvalRequest, wl: Workload, run_dir: Path) -> BackendRun:
        native = run_dir / "echo_result.json"
        data = json.loads(native.read_text(encoding="utf-8"))
        results = [
            TaskResult(
                task=r["task"],
                request_type="echo",
                n_samples={"original": 1, "effective": 1},
                metrics=[Metric(name="acc", value=r["acc"], higher_is_better=True)],
            )
            for r in data["results"]
        ]
        return BackendRun(
            backend={"name": "echo", "version": data.get("version", "0.1")},
            status="completed",
            results=results,
            extensions={"echo": {"note": "deterministic demo scores derived from task name"}},
            raw_backend_output_ref=str(native),
        )
