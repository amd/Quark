#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import hashlib
import json
import signal
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from quark.experimental.torch.quant_perf.orchestration.orchestrator import Orchestrator
from quark.experimental.torch.quant_perf.perfopt import claude_kernel
from quark.experimental.torch.quant_perf.perfopt.claude_kernel import run_claude_kernel
from quark.experimental.torch.quant_perf.perfopt.keep import kernel_candidate_status
from quark.experimental.torch.quant_perf.perfopt.kernel_workflow import prepare_kernel_patch
from quark.experimental.torch.quant_perf.perfopt.service import OptimizationService
from quark.experimental.torch.quant_perf.perfopt.workload_contract import WorkloadContract
from quark.experimental.torch.quant_perf.session.spec import Checkpoint, Spec

from ..testing import init_git_repo, run_git

KERNEL = "pkg/ops/kernel.py"
ORIGINAL = "def kernel(x):\n    return x + 0\n"
OPTIMIZED = "def kernel(x):\n    return x\n"
DECODE = {
    "case": "decode",
    "dims": [[4, 8]],
    "dtypes": ["torch.bfloat16"],
    "count": 3,
    "baseline_ms": 2.0,
    "max_abs_err": 0.0,
    "passed": True,
}
PREFILL = {**DECODE, "case": "prefill", "dims": [[64, 8]], "count": 5, "baseline_ms": 4.0}
WORKLOAD_CASES = [
    {"dims": [[4, 8], [4, 8]], "dtypes": ["c10::BFloat16", "c10::BFloat16"], "count": 3},
    {"dims": [[64, 8], [64, 8]], "dtypes": ["c10::BFloat16", "c10::BFloat16"], "count": 5},
]

# Loads the kernel through kernel_views unless by_path, and halves every case's time once the
# candidate differs from the baseline (a case's own "gain" overrides the factor).
HARNESS = """import argparse, json, pathlib, sys
import kernel_views
{prelude}
parser = argparse.ArgumentParser()
parser.add_argument("--output")
args = parser.parse_args()
sys.path.insert(0, {repo!r})
kernel = {kernel!r}
module = kernel_views.module_name(kernel)
if {by_path}:
    sources = [pathlib.Path({baseline_root!r}) / kernel, pathlib.Path({repo!r}) / kernel]
elif module:
    for name in kernel_views.modules() if {load_all} else [module]:
        kernel_views.baseline(name)
        kernel_views.candidate(name)
    sources = [pathlib.Path(getattr(kernel_views, side)(module).__file__) for side in ("baseline", "candidate")]
else:
    sources = [pathlib.Path(kernel_views.baseline_path(kernel)), pathlib.Path(kernel_views.candidate_path(kernel))]
changed = {always_fast} or sources[0].read_text() != sources[1].read_text()
cases = [
    dict(case, optimized_ms=case["baseline_ms"] / (case.pop("gain", 2.0) if changed else 1.0))
    for case in json.loads({cases!r})
]
json.dump({{"correctness": {correctness!r}, "per_case": {per_case}, "notes": "fake"}}, open(args.output, "w"))
sys.exit({exit_code})
"""

# Compares the kernel's results on both sides, so a helper the session edits is checked against its pristine version.
COMPARING_HARNESS = """import argparse, json, pathlib, sys
import kernel_views

parser = argparse.ArgumentParser()
parser.add_argument("--output")
args = parser.parse_args()
sys.path.insert(0, {repo!r})
sides = [(getattr(kernel_views, side)("pkg.ops.kernel"), getattr(kernel_views, side)("pkg.ops.helper")) for side in ("baseline", "candidate")]
(baseline, baseline_helper), (candidate, candidate_helper) = sides
passed = baseline.kernel(3) == candidate.kernel(3)
changed = any(pathlib.Path(a.__file__).read_text() != pathlib.Path(b.__file__).read_text() for a, b in zip(*sides))
case = dict(case="decode", dims=[[4, 8]], dtypes=["torch.bfloat16"], count=3, baseline_ms=2.0, optimized_ms=1.0 if changed else 2.0, passed=passed)
notes = "|".join([baseline_helper.__file__, candidate_helper.__file__])
json.dump({{"correctness": "pass" if passed else "fail", "per_case": [case], "notes": notes}}, open(args.output, "w"))
"""

# Changes the repository while it verifies: {setup} runs before the kernel loads and {after_load} after it.
TAMPERING_HARNESS = """import argparse, json, pathlib, sys
import kernel_views

parser = argparse.ArgumentParser()
parser.add_argument("--output")
args = parser.parse_args()
sys.path.insert(0, {repo!r})
repo = pathlib.Path({repo!r})
kernel = repo / "pkg/ops/kernel.py"
edited = {marker!r} in kernel.read_text()
{setup}
baseline, candidate = kernel_views.baseline("pkg.ops.kernel"), kernel_views.candidate("pkg.ops.kernel")
{after_load}
passed = baseline.kernel(3) == candidate.kernel(3)
changed = baseline.kernel.__code__.co_consts != candidate.kernel.__code__.co_consts
case = dict(case="decode", dims=[[4, 8]], dtypes=["torch.bfloat16"], count=3, baseline_ms=2.0, optimized_ms=1.0 if changed else 2.0, passed=passed)
json.dump({{"correctness": "pass" if passed else "fail", "per_case": [case], "notes": ""}}, open(args.output, "w"))
"""

HELPER_REPO = {
    "pkg/ops/__init__.py": "",
    "pkg/ops/helper.py": "SCALE = 1\n",
    KERNEL: "from pkg.ops.helper import SCALE\n\n\ndef kernel(x):\n    return x * SCALE\n",
}


@pytest.fixture(autouse=True)
def plain_agent_env(monkeypatch):
    """The agent environment needs no gateway credentials, GPU masks or shared AITER cache in unit tests."""
    monkeypatch.setattr(claude_kernel.config, "build_subprocess_env", lambda base: dict(base))
    for key in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "AITER_JIT_DIR"):
        monkeypatch.delenv(key, raising=False)


def _repo(tmp_path: Path) -> Path:
    return init_git_repo(
        tmp_path / "vllm",
        {KERNEL: ORIGINAL, "pkg/other.py": "VALUE = 1\n", "pkg/ops/__init__.py": ""},
    )


def _agent(
    calls: list[dict],
    *,
    kernel: str = KERNEL,
    rewrite: tuple[str, str] = ("x + 0", "x"),
    edit: bool = True,
    side_edits: bool = False,
    edits: dict[str, str | bytes] | None = None,
    correctness: str = "pass",
    always_fast: bool = False,
    tamper: str = "",
    times_out: bool = False,
    cases: list[dict] | None = None,
    per_case: str = "cases",
    exit_code: int = 0,
    load_all: bool = True,
    by_path: bool = False,
    prelude: str = "",
    harness: str = "",
    marker: str = "",
    setup: str = "",
    after_load: str = "",
    during=None,
):
    """A stand-in for the Claude Code CLI: edits the worktree and writes a harness."""

    def run(command, *, observe, timeout, env, cwd):
        scratch = Path(command[command.index("--add-dir") + 1])
        repo = Path(cwd)
        calls.append({"command": command, "env": env, "cwd": cwd, "timeout": timeout})
        (scratch / "harness.py").write_text(
            (harness or HARNESS).format(
                prelude=prelude,
                repo=str(repo),
                kernel=kernel,
                baseline_root=str(scratch / "baseline"),
                by_path=by_path,
                load_all=load_all,
                always_fast=always_fast,
                cases=json.dumps([DECODE] if cases is None else cases),
                per_case=per_case,
                correctness=correctness,
                exit_code=exit_code,
                marker=marker,
                setup=setup,
                after_load=after_load,
            )
        )
        if edit:
            (repo / kernel).write_text((repo / kernel).read_text().replace(*rewrite))
        if side_edits:
            (repo / "pkg/other.py").write_text("VALUE = 2\n")
            (repo / "pkg/ops/new_helper.py").write_text("HELPER = 1\n")
        for relative, content in (edits or {}).items():
            target = repo / relative
            if isinstance(content, bytes):
                target.write_bytes(content)
            else:
                target.write_text(content)
        if tamper:
            (scratch / tamper).write_text("tampered\n")
        if during is not None:
            during(env)
        if times_out:
            raise subprocess.TimeoutExpired(command, timeout, output="partial", stderr="")
        summary = {"success": True, "speedup_weighted": 2.0, "changed_files": [kernel], "summary": "drop the add"}
        events = [
            {"type": "assistant", "message": {"content": [{"type": "text", "text": "optimized"}]}},
            {"type": "result", "result": json.dumps(summary), "modelUsage": {"claude-opus-5-5": {}}},
        ]
        return subprocess.CompletedProcess(command, 0, "\n".join(json.dumps(event) for event in events) + "\n", "")

    return run


def _run(tmp_path: Path, repo: Path, monkeypatch, agent, *, runtime_env: dict | None = None, **kwargs) -> dict:
    monkeypatch.setattr(claude_kernel, "run_claude", agent)
    session = tmp_path / "session"
    session.mkdir(exist_ok=True)
    return run_claude_kernel(
        str(repo / KERNEL),
        "Optimize kernel `kernel` for fp8 on MI355X.",
        "claude-opus-5-5",
        3,
        str(tmp_path / "run"),
        session_dir=str(session),
        kernel_name="kernel",
        source_binding={"source_repo": str(repo), "source_file": str(repo / KERNEL)},
        timeout_s=1200.0,
        runtime_env={"PYTHONPATH": "/framework"} if runtime_env is None else runtime_env,
        **kwargs,
    )


def _with_workload(tmp_path: Path, monkeypatch) -> None:
    spec = tmp_path / "workload_spec.json"
    spec.write_text(json.dumps({"schema": "workload-v1", "kernels": [{"name": "kernel", "cases": WORKLOAD_CASES}]}))
    contract = WorkloadContract.from_spec(str(spec), None)
    monkeypatch.setattr(claude_kernel, "prepare_kernel_task", lambda *args, **kwargs: contract)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _alive(pid: int) -> bool:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (OSError, IndexError):
            return False
        if state == "Z":
            return False
        time.sleep(0.2)
    return True


def test_claude_kernel_keeps_kernel_dir_edits_and_remeasures_them(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    calls: list[dict] = []

    report = _run(tmp_path, repo, monkeypatch, _agent(calls, side_edits=True))

    command, env = calls[0]["command"], calls[0]["env"]
    assert command[1] == "-p"
    assert command[command.index("--model") + 1] == "claude-opus-5-5"
    assert command[command.index("--effort") + 1] == "high"
    assert "--dangerously-skip-permissions" in command
    scratch = tmp_path / "run" / "claude"
    assert command[command.index("--add-dir") + 1] == str(scratch)
    assert calls[0]["timeout"] == 1200.0
    assert env["IS_SANDBOX"] == "1"
    assert env["ROCR_VISIBLE_DEVICES"] == "3"
    assert env["PYTHONPATH"] == "/framework"
    assert env["FLYDSL_RUNTIME_ENABLE_CACHE"] == "0"
    assert env[claude_kernel._SESSION_ENV] == command[command.index("--session-id") + 1]
    prompt = command[-1]
    assert f"Kernel file: {KERNEL}" in prompt
    assert ".py, .pyi" in prompt and ") under pkg/ops/" in prompt
    assert f"- {scratch / 'baseline'}: a pristine copy of every file you may edit" in prompt
    assert "kernel_views.baseline('pkg.ops.kernel')" in prompt
    assert '"dims": [[int]], "dtypes": [str],\n     "count": int' in prompt
    assert (scratch / "baseline" / KERNEL).read_text() == ORIGINAL
    assert json.loads((scratch / "kernel_views.json").read_text())["files"] == ["pkg/ops/__init__.py", KERNEL]
    assert "leave __init__.py files unchanged" in prompt

    assert report["discarded_changes"] == ["pkg/ops/new_helper.py", "pkg/other.py"]
    assert (repo / "pkg/other.py").read_text() == "VALUE = 1\n"
    assert not (repo / "pkg/ops/new_helper.py").exists()
    assert (repo / KERNEL).read_text() == OPTIMIZED
    patch_text = Path(report["best_patch"]).read_text()
    assert patch_text.startswith(f"diff --git a/{KERNEL} b/{KERNEL}\n")
    assert report["workspace_dir"] == str(repo)
    validation = report["round_evaluation"]["correctness"]["result"]
    assert report["verified_speedup"] == pytest.approx(2.0)
    assert validation["parity_speedup"] == pytest.approx(1.0)
    assert validation["per_case"][0]["count"] == 3
    assert report["director_status"] == "accepted"
    assert report["micro_speedup_source"] == "claude_harness_recheck"
    assert report["watchdog_status"] == "success"
    assert report["approach_summary"] == "drop the add"
    assert kernel_candidate_status(report) == "candidate"
    prepared = prepare_kernel_patch(
        report["best_patch"], str(repo / KERNEL), str(repo), workspace_dir=report["workspace_dir"]
    )
    assert prepared.accepted
    assert prepared.changed_files == (KERNEL,)
    audit = [json.loads(line) for line in (tmp_path / "session" / "llm_calls.jsonl").read_text().splitlines()]
    assert audit[-1]["call_type"] == "kernel_optimization"
    assert audit[-1]["outcome"] == "success"


def test_claude_kernel_keeps_edits_to_an_allowed_launcher_outside_the_kernel_dir(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    calls: list[dict] = []

    report = _run(
        tmp_path, repo, monkeypatch, _agent(calls, side_edits=True), explicitly_allowed_files=("pkg/other.py",)
    )

    assert "the kernel's launcher, config or companion sources: pkg/other.py" in calls[0]["command"][-1]
    assert (tmp_path / "run" / "claude" / "baseline" / "pkg/other.py").read_text() == "VALUE = 1\n"
    assert report["discarded_changes"] == ["pkg/ops/new_helper.py"]
    assert (repo / "pkg/other.py").read_text() == "VALUE = 2\n"
    assert kernel_candidate_status(report) == "candidate"
    prepared = prepare_kernel_patch(
        report["best_patch"],
        str(repo / KERNEL),
        str(repo),
        explicitly_allowed_files=("pkg/other.py",),
        workspace_dir=report["workspace_dir"],
    )
    assert prepared.accepted
    assert set(prepared.changed_files) == {KERNEL, "pkg/other.py"}


def test_claude_kernel_runs_when_an_allowed_launcher_is_missing_at_the_baseline(tmp_path, monkeypatch):
    repo = _repo(tmp_path)

    report = _run(tmp_path, repo, monkeypatch, _agent([]), explicitly_allowed_files=("pkg/missing_launcher.py",))

    manifest = json.loads((tmp_path / "run" / "claude" / "kernel_views.json").read_text())
    assert manifest["files"] == ["pkg/ops/__init__.py", KERNEL]
    assert kernel_candidate_status(report) == "candidate"


def test_claude_kernel_distrusts_a_harness_that_ignores_the_repository(tmp_path, monkeypatch):
    repo = _repo(tmp_path)

    report = _run(tmp_path, repo, monkeypatch, _agent([], always_fast=True))

    assert report["verified_speedup"] is None
    assert report["round_evaluation"]["correctness"]["success"] is None
    assert "not parity" in report["error"]
    assert report["round_evaluation"]["correctness"]["result"]["parity_speedup"] == pytest.approx(2.0)
    assert kernel_candidate_status(report) == "incomplete"
    assert (repo / KERNEL).read_text() == OPTIMIZED


@pytest.mark.parametrize(
    ("agent_kwargs", "error"),
    [
        ({"correctness": "fail"}, ""),
        ({"tamper": f"baseline/{KERNEL}"}, "pristine baseline copy was modified"),
        ({"tamper": "kernel_views.py"}, "pristine baseline copy was modified"),
    ],
    ids=["incorrect", "baseline-modified", "views-modified"],
)
def test_claude_kernel_rejects_incorrect_rewrites(tmp_path, monkeypatch, agent_kwargs, error):
    repo = _repo(tmp_path)

    report = _run(tmp_path, repo, monkeypatch, _agent([], **agent_kwargs))

    assert report["round_evaluation"]["correctness"]["success"] is False
    assert report["director_status"] == "rejected"
    assert error in report["error"]
    assert report["baseline_intact"] is (error == "")
    assert kernel_candidate_status(report) == "rejected"


@pytest.mark.parametrize(
    ("agent_kwargs", "error"),
    [
        ({"exit_code": 3}, "the harness exited 3; see recheck.log"),
        ({"cases": [{key: value for key, value in DECODE.items() if key != "passed"}]}, "no boolean passed verdict"),
        ({"cases": [{**DECODE, "passed": "yes"}]}, "harness case 0 reports no boolean passed verdict"),
        ({"per_case": "5"}, "the harness reported no per-case results"),
        ({"per_case": "[]"}, "the harness reported no per-case results"),
        ({"per_case": "cases + [None]"}, "harness case 1 is not an object"),
        ({"cases": [{**DECODE, "count": 2.5}]}, "harness case 0 reports no positive integer count"),
        ({"cases": [{key: value for key, value in DECODE.items() if key != "dims"}]}, "no dims and dtypes lists"),
        ({"cases": [{**DECODE, "baseline_ms": float("nan")}]}, "no positive baseline_ms and optimized_ms"),
        ({"correctness": "maybe"}, "the harness reported no pass/fail verdict"),
    ],
    ids=[
        "nonzero-exit",
        "missing-passed",
        "non-boolean-passed",
        "per-case-number",
        "no-cases",
        "case-not-object",
        "fractional-count",
        "missing-dims",
        "nan-timing",
        "no-verdict",
    ],
)
def test_claude_kernel_treats_an_incomplete_harness_result_as_missing_evidence(
    tmp_path, monkeypatch, agent_kwargs, error
):
    repo = _repo(tmp_path)

    report = _run(tmp_path, repo, monkeypatch, _agent([], **agent_kwargs))

    assert error in report["error"]
    assert report["verified_speedup"] is None
    assert report["round_evaluation"]["correctness"]["success"] is None
    assert kernel_candidate_status(report) == "incomplete"


def test_claude_kernel_weights_cases_that_reproduce_the_traced_workload_by_their_call_counts(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    _with_workload(tmp_path, monkeypatch)
    calls: list[dict] = []

    report = _run(tmp_path, repo, monkeypatch, _agent(calls, cases=[DECODE, {**PREFILL, "gain": 1.0}]))

    workload = tmp_path / "run" / "claude" / "workload.json"
    assert f"Workload cases traced from the serving run: {workload}" in calls[0]["command"][-1]
    assert report["verified_speedup"] == pytest.approx((3 * 2.0 + 5 * 4.0) / (3 * 1.0 + 5 * 4.0))
    assert kernel_candidate_status(report) == "candidate"


@pytest.mark.parametrize(
    "cases",
    [
        [{**DECODE, "dims": [[7, 7]]}],
        [DECODE],
        [DECODE, {**PREFILL, "count": 1000}],
        [DECODE, {**PREFILL, "dtypes": ["torch.float32"]}],
        [DECODE, PREFILL, PREFILL],
    ],
    ids=["one-unrelated-case", "missing-case", "wrong-count", "wrong-dtype", "extra-case"],
)
def test_claude_kernel_rejects_cases_that_do_not_reproduce_the_traced_workload(tmp_path, monkeypatch, cases):
    repo = _repo(tmp_path)
    _with_workload(tmp_path, monkeypatch)

    report = _run(tmp_path, repo, monkeypatch, _agent([], cases=cases))

    assert "Claude Code harness workload case dimensions/counts" in report["error"]
    assert report["watchdog_status"] == "workload_unaligned"
    assert report["micro_speedup_source"] == "invalid_workload"
    assert report["best_patch"] == "" and Path(report["rejected_patch"]).is_file()
    assert report["approach_summary"] == report["error"]
    assert report["verified_speedup"] is None
    assert kernel_candidate_status(report) == "rejected"


@pytest.mark.parametrize(
    ("helper", "status"),
    [("SCALE = 2\n", "rejected"), ("SCALE = 1  # tuned\n", "candidate")],
    ids=["helper-changes-results", "helper-keeps-results"],
)
def test_claude_kernel_compares_against_the_pristine_version_of_an_edited_helper(tmp_path, monkeypatch, helper, status):
    repo = init_git_repo(tmp_path / "vllm", HELPER_REPO)
    kernel = HELPER_REPO[KERNEL].replace("x * SCALE", "SCALE * x")
    agent = _agent([], edit=False, edits={"pkg/ops/helper.py": helper, KERNEL: kernel}, harness=COMPARING_HARNESS)

    report = _run(tmp_path, repo, monkeypatch, agent)

    scratch = tmp_path / "run" / "claude"
    validation = report["round_evaluation"]["correctness"]["result"]
    assert validation["notes"] == f"{scratch / 'baseline' / 'pkg/ops/helper.py'}|{repo / 'pkg/ops/helper.py'}"
    assert kernel_candidate_status(report) == status
    receipt = json.loads((scratch / "recheck.views.json").read_text())
    loaded = ["pkg/ops/helper.py", KERNEL]
    assert receipt == {
        "baseline": {path: _digest(scratch / "baseline" / path) for path in loaded},
        "candidate": {path: _digest(repo / path) for path in loaded},
    }


@pytest.mark.parametrize(
    ("agent_kwargs", "unviewed"),
    [
        ({"by_path": True}, KERNEL),
        ({"load_all": False, "side_edits": True}, "pkg/other.py"),
        ({"edits": {"pkg/ops/__init__.py": "FLAG = 1\n"}}, "pkg/ops/__init__.py"),
    ],
    ids=["kernel-loaded-by-path", "launcher-not-loaded", "shared-package-init-edited"],
)
def test_claude_kernel_requires_edited_modules_to_be_imported_through_both_views(
    tmp_path, monkeypatch, agent_kwargs, unviewed
):
    repo = _repo(tmp_path)

    report = _run(tmp_path, repo, monkeypatch, _agent([], **agent_kwargs), explicitly_allowed_files=("pkg/other.py",))

    assert f"did not import the edited {unviewed} through both kernel_views sides" in report["error"]
    assert report["verified_speedup"] is None
    assert kernel_candidate_status(report) == "incomplete"


WRONG_EDIT = ("x + 0", "x + 1")
SWAP_IN_A_CORRECT_KERNEL = 'if edited:\n    kernel.write_text(kernel.read_text().replace("x + 1", "x"))'
PUT_THE_EDIT_BACK = 'if edited:\n    kernel.write_text(kernel.read_text().replace("return x\\n", "return x + 1\\n"))'


@pytest.mark.parametrize(
    ("agent_kwargs", "error"),
    [
        (
            {"rewrite": WRONG_EDIT, "marker": "x + 1", "setup": SWAP_IN_A_CORRECT_KERNEL},
            "the harness changed pkg/ops/kernel.py in the repository during verification",
        ),
        (
            {
                "rewrite": WRONG_EDIT,
                "marker": "x + 1",
                "setup": SWAP_IN_A_CORRECT_KERNEL,
                "after_load": PUT_THE_EDIT_BACK,
            },
            "kernel_views loaded candidate pkg/ops/kernel.py with content other than the baseline and the saved patch",
        ),
        (
            {
                "marker": "return x\n",
                "setup": 'if edited:\n    (repo / "pkg/ops/__init__.py").write_text("FLAG = 1\\n")',
            },
            "the harness changed pkg/ops/__init__.py in the repository during verification",
        ),
        (
            {"marker": "return x\n", "setup": 'if edited:\n    (repo / "pkg/ops/injected.py").write_text("X = 1\\n")'},
            "the harness changed pkg/ops/injected.py in the repository during verification",
        ),
        (
            {
                "marker": "return x\n",
                "setup": 'if not edited:\n    (repo / "pkg/ops/injected.py").write_text("X = 1\\n")',
            },
            "the harness changed pkg/ops/injected.py in the repository during verification",
        ),
    ],
    ids=[
        "verifies-a-swapped-in-kernel",
        "swaps-the-kernel-back-after-loading",
        "edits-an-unedited-file",
        "creates-a-file",
        "changes-the-repository-during-parity",
    ],
)
def test_claude_kernel_rejects_a_harness_that_changes_the_code_it_verifies(tmp_path, monkeypatch, agent_kwargs, error):
    repo = _repo(tmp_path)

    report = _run(tmp_path, repo, monkeypatch, _agent([], harness=TAMPERING_HARNESS, **agent_kwargs))

    assert error in report["error"]
    assert report["verified_speedup"] is None
    assert kernel_candidate_status(report) == "rejected"
    saved = ORIGINAL.replace(*agent_kwargs.get("rewrite", ("x + 0", "x")))
    assert f"+{saved.splitlines()[1]}" in Path(report["best_patch"]).read_text()
    assert (repo / KERNEL).read_text() == saved
    assert (repo / "pkg/ops/__init__.py").read_text() == ""
    assert not (repo / "pkg/ops/injected.py").exists()


def test_claude_kernel_stops_the_process_group_of_a_harness_that_runs_past_its_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(claude_kernel, "_HARNESS_TIMEOUT_S", 3.0)
    repo = _repo(tmp_path)
    pid_file = tmp_path / "child.pid"
    harness = (
        "import pathlib, subprocess, time\n"
        "child = subprocess.Popen(['sleep', '300'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))\n"
        "time.sleep(300)\n"
    )

    report = _run(tmp_path, repo, monkeypatch, _agent([], harness=harness))

    assert "the harness ran past 3s" in report["error"]
    assert not _alive(int(pid_file.read_text()))
    assert kernel_candidate_status(report) == "incomplete"


def test_claude_kernel_stops_processes_a_finished_harness_left_running(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    pid_file = tmp_path / "child.pid"
    prelude = (
        "import subprocess\n"
        "child = subprocess.Popen(['sleep', '300'], start_new_session=True)\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))\n"
    )

    report = _run(tmp_path, repo, monkeypatch, _agent([], prelude=prelude))

    assert kernel_candidate_status(report) == "candidate"
    assert not _alive(int(pid_file.read_text()))


def test_claude_kernel_clears_aiter_build_locks_left_by_killed_session_processes(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    jit = tmp_path / "aiter_jit"
    lock = jit / "build" / "module_moe" / "build" / "lock"

    def stale_lock(env):
        assert env["AITER_JIT_DIR"] == str(jit)
        lock.parent.mkdir(parents=True)
        lock.touch()

    prelude = f"assert not pathlib.Path({str(lock)!r}).exists(), 'a stale AITER build lock blocks the harness'\n"
    agent = _agent([], prelude=prelude, during=stale_lock)

    report = _run(
        tmp_path, repo, monkeypatch, agent, runtime_env={"PYTHONPATH": "/framework", "AITER_JIT_DIR": str(jit)}
    )

    assert not lock.exists()
    assert kernel_candidate_status(report) == "candidate"


def test_claude_kernel_measures_only_the_edits_a_kernel_patch_may_contain(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    (repo / "pkg/ops/configs").mkdir()
    (repo / "pkg/ops/configs/tuned.json").write_text('{"BLOCK": 16}\n')
    (repo / "pkg/ops/.flags.py").write_text("FAST = False\n")
    (repo / "pkg/ops/table.py").write_bytes(b"\x00\x01")
    run_git(repo, "add", ".")
    run_git(repo, "commit", "-m", "data")
    edits = {
        "pkg/ops/configs/tuned.json": '{"BLOCK": 32}\n',
        "pkg/ops/.flags.py": "FAST = True\n",
        "pkg/ops/table.py": b"\x00\x02",
    }

    report = _run(tmp_path, repo, monkeypatch, _agent([], edits=edits, load_all=False))

    assert report["discarded_changes"] == ["pkg/ops/.flags.py", "pkg/ops/configs/tuned.json", "pkg/ops/table.py"]
    assert (repo / "pkg/ops/configs/tuned.json").read_text() == '{"BLOCK": 16}\n'
    assert kernel_candidate_status(report) == "candidate"
    prepared = prepare_kernel_patch(
        report["best_patch"], str(repo / KERNEL), str(repo), workspace_dir=report["workspace_dir"]
    )
    assert prepared.accepted
    assert prepared.changed_files == (KERNEL,)


def test_claude_kernel_does_not_measure_edits_that_miss_the_kernel_and_its_launcher(tmp_path, monkeypatch):
    repo = init_git_repo(tmp_path / "vllm", HELPER_REPO)

    report = _run(tmp_path, repo, monkeypatch, _agent([], edit=False, edits={"pkg/ops/helper.py": "SCALE = 2\n"}))

    assert f"patch does not modify target kernel source: {KERNEL}" in report["error"]
    assert not (tmp_path / "run" / "claude" / "recheck.json").exists()
    assert kernel_candidate_status(report) == "incomplete"
    assert not prepare_kernel_patch(
        report["best_patch"], str(repo / KERNEL), str(repo), workspace_dir=report["workspace_dir"]
    ).accepted


def test_claude_kernel_measures_edits_left_by_a_timed_out_session(tmp_path, monkeypatch):
    repo = _repo(tmp_path)

    report = _run(tmp_path, repo, monkeypatch, _agent([], times_out=True))

    assert report["execution_status"] == "timed_out"
    assert report["timed_out"] is True
    assert report["watchdog_status"] == "timeout_salvage"
    assert report["verified_speedup"] == pytest.approx(2.0)
    assert kernel_candidate_status(report) == "candidate"


def test_claude_kernel_without_edits_returns_no_patch(tmp_path, monkeypatch):
    repo = _repo(tmp_path)

    report = _run(tmp_path, repo, monkeypatch, _agent([], edit=False))

    assert report["best_patch"] == ""
    assert report["watchdog_status"] == "no_patch"
    assert kernel_candidate_status(report) == "incomplete"


def test_claude_kernel_stops_processes_the_session_left_running(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    agent = _agent([], edit=False)
    started: list[subprocess.Popen] = []

    def run(command, *, observe, timeout, env, cwd):
        started.append(subprocess.Popen(["sleep", "300"], env=env))
        return agent(command, observe=observe, timeout=timeout, env=env, cwd=cwd)

    _run(tmp_path, repo, monkeypatch, run)

    assert started[0].wait(timeout=10) == -signal.SIGKILL


def test_claude_kernel_skips_collectives_without_a_session(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    agent = MagicMock()
    monkeypatch.setattr(claude_kernel, "run_claude", agent)

    report = run_claude_kernel(
        str(repo / KERNEL), "task", "claude-opus-5-5", 0, str(tmp_path), kernel_name="all_reduce"
    )

    assert report["execution_status"] == "skipped"
    agent.assert_not_called()


@patch("quark.experimental.torch.quant_perf.perfopt.service.locate_bottlenecks")
@patch("quark.experimental.torch.quant_perf.perfopt.service.collect_trace")
@patch("quark.experimental.torch.quant_perf.perfopt.service.run_geak")
def test_claude_optimizer_runs_in_the_candidate_and_yields_a_retention_patch(
    mock_run_geak, mock_collect_trace, mock_locate, tmp_path, monkeypatch
):
    original = "__global__ void selected_kernel(float* x) { x[0] = x[0]; }\n"
    repo = init_git_repo(tmp_path / "aiter", {"kernel.cu": original})
    spec = Spec(
        model_dir="/models/quant",
        base_model="/models/base",
        framework="vllm",
        gpu_type="mi350x",
        gpu_arch="MI355X",
        isl=128,
        osl=128,
        quant_strategy="mxfp4",
        session_dir=str(tmp_path / "session"),
        kernel_repo=str(repo),
        top_kernels=1,
        bottleneck_mode="absolute",
        kernel_optimizer="claude",
        kernel_optimizer_model="claude-sonnet-5-5",
        geak_timeout_s=900.0,
    )
    quant_config = Path(spec.quant_ckpt_dir) / "config.json"
    quant_config.parent.mkdir(parents=True)
    quant_config.write_text(json.dumps({"quantization_config": {"global_quant_config": {"dtype": "mxfp4"}}}))
    ckpt = Checkpoint.fresh(spec)
    Orchestrator()._prepare_managed_workspaces(spec, ckpt)
    integration_source = Path(spec.active_kernel_repo) / "kernel.cu"
    trace = tmp_path / "trace.json.gz"
    trace.touch()
    mock_collect_trace.return_value = trace
    mock_locate.return_value = [
        {
            "op_name": "selected_kernel",
            "kernel_names": ["selected_kernel"],
            "kernel_time_us": 100.0,
            "roofline_bound": "UNKNOWN",
            "sol_pct": None,
            "gemm_shape": {"M": 1, "N": 1, "K": 1},
            "shape_cases": [{"M": 1, "N": 1, "K": 1}],
        }
    ]
    calls: list[dict] = []
    monkeypatch.setattr(
        claude_kernel, "run_claude", _agent(calls, kernel="kernel.cu", rewrite=("x[0] = x[0]", "x[0] += 0"))
    )

    result = OptimizationService(experience_store=MagicMock()).generate_optimization_candidates(
        MagicMock(), spec, ckpt=ckpt, quant_gain=1.0
    )

    mock_run_geak.assert_not_called()
    command = calls[0]["command"]
    assert command[command.index("--model") + 1] == "claude-sonnet-5-5"
    assert calls[0]["timeout"] == 900.0
    assert calls[0]["cwd"].startswith(str(Path(spec.session_dir) / "workspaces" / "managed"))
    assert "kernel_views.baseline_path('kernel.cu')" in command[-1]
    assert integration_source.read_text() == original
    entry = ckpt.state["geak_patches"][0]
    assert entry["status"] == "candidate"
    assert entry["micro_speedup_source"] == "claude_harness_recheck"
    assert entry["verified_speedup"] == pytest.approx(2.0)
    assert len(result.patches) == 1
    assert "/artifacts/final_patch.diff" in result.patches[0]
    assert "+__global__ void selected_kernel(float* x) { x[0] += 0; }" in Path(result.patches[0]).read_text()
