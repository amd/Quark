#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import json
import os
import signal
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from quark.experimental.torch.quant_perf.perfopt import geak_e2e
from quark.experimental.torch.quant_perf.perfopt.geak_e2e import (
    build_handoff,
    run_geak_e2e,
    runtime_candidate,
    summarize,
    validated_kernel_patches,
)
from quark.experimental.torch.quant_perf.runtime.backends import (
    OVERLAY_PYTHONPATH_ENV,
    validation_runtime_env_for_spec,
)
from quark.experimental.torch.quant_perf.session.spec import Checkpoint, RuntimeContext, Spec

from ..testing import init_git_repo, run_git
from ..testing import mock_vllm_parser as _mock_vllm_parser  # noqa: F401


def _spec(tmp_path: Path, **overrides) -> Spec:
    fields = dict(
        model_dir="/models/quant",
        base_model="/models/base",
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=8192,
        osl=1024,
        quant_strategy="fp8",
        session_dir=str(tmp_path / "session"),
        geak_mode="e2e",
        geak_e2e_timeout_s=600.0,
    )
    runtime = RuntimeContext(
        runtime_env=overrides.pop("runtime_env", {"PYTHONPATH": "/framework"}),
        framework_worktree=overrides.pop("framework_worktree", ""),
    )
    fields.update(overrides)
    return Spec(**fields, runtime=runtime)


@pytest.fixture
def served_engine(monkeypatch):
    calls = []

    def fake_launch(model_dir, tp, port, kv_cache_scheme, **kwargs):
        calls.append(kwargs)
        env = {
            **os.environ,
            "PYTHONPATH": "/framework",
            "ROCR_VISIBLE_DEVICES": "4,5",
            "VLLM_PLUGINS": "",
            "TRITON_CACHE_DIR": "/cache/triton",
        }
        flags = ["--max-num-seqs", "64", "--kv-cache-dtype", "fp8"]
        return ["python", "-m", "vllm.entrypoints.openai.api_server", *flags], env, flags

    monkeypatch.setattr("quark.experimental.torch.quant_perf.landing.vllm_adapter.vllm_server_launch", fake_launch)
    return calls


def test_handoff_seeds_geak_with_the_engine_quant_perf_profiles(tmp_path, served_engine, mock_vllm_parser):
    mock_vllm_parser((["--tensor-parallel-size", "2"], {"tensor_parallel_size": 2}))
    spec = _spec(tmp_path, vllm_extra_args=["--tensor-parallel-size", "2"], gpu_id=4)

    handoff = build_handoff(spec, "/ckpt", tmp_path / "geak", anchor_tps=3175.2)

    assert served_engine[0]["engine_defaults"] == {
        "gpu_memory_utilization": spec.vllm_gpu_memory_utilization,
        "max_model_len": 8192 + 1024 + 256,
        "max_num_seqs": 64,
        "enable_prefix_caching": False,
    }
    assert handoff["model_path"] == "/ckpt"
    assert (handoff["framework"], handoff["tp"], handoff["gpu_ids"]) == ("vllm", 2, "4,5")
    assert handoff["workload"] == {"isl": 8192, "osl": 1024, "conc": 64}
    assert handoff["accepted_flags"] == "--max-num-seqs 64 --kv-cache-dtype fp8"
    assert handoff["accepted_env"] == "TRITON_CACHE_DIR=/cache/triton VLLM_PLUGINS="
    assert handoff["exp_root"] == str(tmp_path / "geak")
    assert handoff["bench_protocol"] == {"random_range_ratio": 0, "num_prompts": 192, "seed": 0}
    assert handoff["raw_baseline_tput"] == 3175.2


def test_handoff_refuses_values_geak_would_split(tmp_path, monkeypatch):
    monkeypatch.setattr(geak_e2e, "serving_launch", lambda spec, ckpt: (["--max-num-seqs", "64"], {"A": "x y"}))

    with pytest.raises(ValueError, match="whitespace: A"):
        build_handoff(_spec(tmp_path), "/ckpt", tmp_path / "geak")


@pytest.mark.parametrize(
    ("args", "values", "gpus"),
    [
        (
            ["--tensor-parallel-size", "2", "--pipeline-parallel-size", "2"],
            {"tensor_parallel_size": 2, "pipeline_parallel_size": 2},
            4,
        ),
        (["--data-parallel-size", "2"], {"data_parallel_size": 2}, 2),
    ],
    ids=["pipeline", "data"],
)
def test_handoff_refuses_engines_geak_cannot_serve(tmp_path, served_engine, mock_vllm_parser, args, values, gpus):
    mock_vllm_parser((args, values))
    spec = _spec(tmp_path, vllm_extra_args=args, gpu_id=4)

    with pytest.raises(ValueError, match=rf"tensor parallelism only: .* need {gpus}$"):
        build_handoff(spec, "/ckpt", tmp_path / "geak")


@pytest.fixture(autouse=True)
def claude_home(tmp_path, monkeypatch) -> Path:
    """GEAK e2e usage is read from Claude's config directory; keep the real one out of reach."""
    home = tmp_path / "claude"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))
    return home


def _driver_session(receipt: str | None) -> str:
    """How GEAK's driver leaves its Claude session behind: a transcript opened by the
    launching prompt, and a Workflow receipt once the workflow ends."""
    message = {
        "id": "msg_1",
        "model": "claude-opus-5-5",
        "stop_reason": "end_turn",
        "content": [],
        "usage": {
            "input_tokens": 2,
            "cache_read_input_tokens": 10,
            "cache_creation_input_tokens": 0,
            "output_tokens": 5,
        },
    }
    session = (
        "home = os.path.join(os.environ['CLAUDE_CONFIG_DIR'], 'projects', '-e2e')\n"
        "os.makedirs(os.path.join(home, 'drv', 'workflows'))\n"
        "args = json.dumps({'eval_dir': os.environ['GEAK_EVAL_DIR']})\n"
        "launch = {'type': 'user', 'sessionId': 'drv', 'message': {'role': 'user', 'content': 'Run ' + args}}\n"
        f"line = {{'type': 'assistant', 'sessionId': 'drv', 'message': {message!r}}}\n"
        "open(os.path.join(home, 'drv.jsonl'), 'w').write(json.dumps(launch) + '\\n' + json.dumps(line) + '\\n')\n"
    )
    if receipt is None:
        return session
    return session + (
        f"receipt = {{'runId': 'wf_1', 'status': {receipt!r}, 'args': {{'eval_dir': os.environ['GEAK_EVAL_DIR']}}}}\n"
        "open(os.path.join(home, 'drv', 'workflows', 'wf_1.json'), 'w').write(json.dumps(receipt))\n"
    )


def _fake_geak(tmp_path: Path, result: dict, driver: bool = False, receipt: str | None = None) -> Path:
    root = tmp_path / "GEAK"
    (root / "interface").mkdir(parents=True)
    (root / "interface" / "run_e2e.py").write_text(
        "import json, os, sys\n"
        "with open(os.path.join(os.path.dirname(__file__), 'calls.txt'), 'a') as f:\n"
        "    f.write('call\\n')\n"
        f"result = {json.dumps(result)}\n"
        "result['seen'] = {key: os.environ.get(key) for key in "
        "('PYTHONPATH', 'GEAK_E2E_TIMEOUT_S', 'GEAK_CLAUDE_MODEL', 'GEAK_CLAUDE_BIN', "
        "'VLLM_ROCM_USE_AITER', 'ROCR_VISIBLE_DEVICES', 'GEAK_EVAL_DIR')}\n"
        "result['handoff'] = json.load(open(sys.argv[1]))['model_path']\n"
        + (_driver_session(receipt) if driver else "")
        + "json.dump(result, open(sys.argv[2], 'w'))\n"
    )
    return root


def _usage_rows(spec: Spec) -> list[dict]:
    path = Path(spec.session_dir) / "llm_usage.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_run_geak_e2e_drives_the_runner_and_reuses_a_terminal_result(tmp_path, monkeypatch):
    root = _fake_geak(tmp_path, {"status": "no_gain", "throughput_speedup": 1.0})
    monkeypatch.setattr(geak_e2e.config, "geak_root", lambda: str(root))
    monkeypatch.setattr(geak_e2e.config, "build_subprocess_env", lambda base: dict(base))
    monkeypatch.setattr(geak_e2e.config, "claude_bin", lambda: "/bin/claude")
    # The session enables AITER globally; this checkpoint's server launch removes it.
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    server_env = {key: value for key, value in os.environ.items() if key != "VLLM_ROCM_USE_AITER"}
    server_env.update(PYTHONPATH="/framework", ROCR_VISIBLE_DEVICES="6")
    monkeypatch.setattr(geak_e2e, "serving_launch", lambda spec, ckpt: (["--max-num-seqs", "64"], server_env))
    spec = _spec(tmp_path)
    run_dir = tmp_path / "session" / "geak_e2e"

    result, handoff = run_geak_e2e(spec, "/ckpt", run_dir)
    again, _ = run_geak_e2e(spec, "/ckpt", run_dir)

    assert result["status"] == "no_gain" and result["handoff"] == "/ckpt"
    seen = dict(result["seen"])
    eval_dir = Path(seen.pop("GEAK_EVAL_DIR"))
    assert eval_dir.parent == run_dir / "geak" and eval_dir.name.startswith("e2e_ckpt_")
    assert seen == {
        "PYTHONPATH": "/framework",
        "GEAK_E2E_TIMEOUT_S": "600",
        "GEAK_CLAUDE_MODEL": spec.geak_model,
        "GEAK_CLAUDE_BIN": "/bin/claude",
        "VLLM_ROCM_USE_AITER": None,
        "ROCR_VISIBLE_DEVICES": None,
    }
    assert json.loads((run_dir / "handoff.json").read_text()) == handoff
    assert handoff["exp_root"] == str(run_dir / "geak")
    assert again == result
    assert (root / "interface" / "calls.txt").read_text() == "call\n"
    # The reused result sent no request, so the ledger holds the first run only.
    assert len({row["invocation_id"] for row in _usage_rows(spec)}) == 1


# A run stopped at its budget leaves no Workflow receipt; its launching prompt still owns it.
@pytest.mark.parametrize(
    ("driver", "receipt", "complete"),
    [(True, "completed", True), (True, "running", False), (True, None, False), (False, None, False)],
)
def test_run_geak_e2e_records_the_usage_of_the_session_it_launched(tmp_path, monkeypatch, driver, receipt, complete):
    root = _fake_geak(tmp_path, {"status": "ok"}, driver=driver, receipt=receipt)
    monkeypatch.setattr(geak_e2e.config, "geak_root", lambda: str(root))
    monkeypatch.setattr(geak_e2e.config, "build_subprocess_env", lambda base: dict(base))
    monkeypatch.setattr(geak_e2e, "serving_launch", lambda spec, ckpt: ([], dict(os.environ)))
    spec = _spec(tmp_path)

    result, _ = run_geak_e2e(spec, "/models/quant_ckpt", tmp_path / "run")

    rows = _usage_rows(spec)
    final = [row for row in rows if row["kind"] == "invocation"][-1]
    assert (final["stage"], final["source"], final["call_type"], final["requested_model"]) == (
        "perfopt",
        "geak",
        "e2e_optimization",
        spec.geak_model,
    )
    assert final["source_ref"] == {"kind": "geak_e2e_session", "eval_dir": result["seen"]["GEAK_EVAL_DIR"]}
    assert final["status"] == "completed"
    requests = [row["usage_id"] for row in rows if row["kind"] == "request"]
    assert requests == (["anthropic:message:msg_1"] if driver else [])
    assert final["complete"] is complete
    if not driver:
        assert any("no GEAK driver session" in warning for warning in final["warnings"])
    elif receipt is None:
        assert any("workflow completion is unverified" in warning for warning in final["warnings"])


def test_run_geak_e2e_reports_a_missing_result(tmp_path, monkeypatch):
    root = tmp_path / "GEAK"
    (root / "interface").mkdir(parents=True)
    (root / "interface" / "run_e2e.py").write_text("import sys\nsys.exit(1)\n")
    monkeypatch.setattr(geak_e2e.config, "geak_root", lambda: str(root))
    monkeypatch.setattr(geak_e2e.config, "build_subprocess_env", lambda base: dict(base))
    monkeypatch.setattr(geak_e2e, "serving_launch", lambda spec, ckpt: ([], {}))

    spec = _spec(tmp_path)
    result, _ = run_geak_e2e(spec, "/ckpt", tmp_path / "run")

    assert (result["status"], result["error_class"]) == ("error", "no_result")
    assert "exited 1" in result["error"]
    assert _usage_rows(spec)[-1]["status"] == "error"


def test_run_geak_e2e_reruns_when_the_recorded_handoff_is_unreadable(tmp_path, monkeypatch):
    root = _fake_geak(tmp_path, {"status": "no_gain"})
    monkeypatch.setattr(geak_e2e.config, "geak_root", lambda: str(root))
    monkeypatch.setattr(geak_e2e.config, "build_subprocess_env", lambda base: dict(base))
    monkeypatch.setattr(geak_e2e, "serving_launch", lambda spec, ckpt: ([], {}))
    spec, run_dir = _spec(tmp_path), tmp_path / "run"

    run_geak_e2e(spec, "/ckpt", run_dir)
    (run_dir / "handoff.json").write_text("{")
    result, handoff = run_geak_e2e(spec, "/ckpt", run_dir)

    assert result["status"] == "no_gain"
    assert json.loads((run_dir / "handoff.json").read_text()) == handoff
    assert (root / "interface" / "calls.txt").read_text() == "call\ncall\n"


def test_run_geak_e2e_reports_a_missing_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(geak_e2e.config, "geak_root", lambda: str(tmp_path / "GEAK"))
    monkeypatch.setattr(geak_e2e, "serving_launch", lambda spec, ckpt: ([], {}))
    spec = _spec(tmp_path)

    result, _ = run_geak_e2e(spec, "/ckpt", tmp_path / "run")

    assert (result["status"], result["error_class"]) == ("error", "runner_missing")
    assert _usage_rows(spec) == []


def test_run_geak_e2e_kills_a_runner_that_ignores_its_budget(tmp_path, monkeypatch):
    root = tmp_path / "GEAK"
    (root / "interface").mkdir(parents=True)
    (root / "interface" / "run_e2e.py").write_text(
        "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)\n"
    )
    monkeypatch.setattr(geak_e2e.config, "geak_root", lambda: str(root))
    monkeypatch.setattr(geak_e2e.config, "build_subprocess_env", lambda base: dict(base))
    monkeypatch.setattr(geak_e2e, "serving_launch", lambda spec, ckpt: ([], {}))
    monkeypatch.setattr(geak_e2e, "_FLUSH_GRACE_S", 0.0)
    monkeypatch.setattr(geak_e2e, "_TERMINATE_GRACE_S", 0.2)

    spec = _spec(tmp_path, geak_e2e_timeout_s=2.0)
    result, _ = run_geak_e2e(spec, "/ckpt", tmp_path / "run")

    assert (result["status"], result["error_class"]) == ("error", "no_result")
    assert f"exited {-signal.SIGKILL}" in result["error"]
    assert _usage_rows(spec)[-1]["status"] == "timed_out"


def _ok_result(tmp_path: Path, final_overlay: str = "final/overlay") -> dict:
    overlay = tmp_path / "eval" / "final" / "overlay"
    overlay.mkdir(parents=True)
    (overlay / "sitecustomize.py").write_text("")
    (tmp_path / "eval" / "final" / "final_patch.diff").write_text("")
    return {
        "status": "ok",
        "eval_dir": str(tmp_path / "eval"),
        "throughput_speedup": 1.06,
        "final_overlay": str(tmp_path / "eval" / final_overlay),
        "final_patch": str(tmp_path / "eval" / "final" / "final_patch.diff"),
        "accepted_kernels": [{"short_name": "kernel_unified_attention"}],
        "accepted_heads": ["fused_moe"],
        "accepted_config": {
            "flags": "--max-num-seqs 64 --attention-backend TRITON_ATTN",
            "env": "VLLM_PLUGINS= PYTHONPATH=/elsewhere GEAK_KNOB=1",
        },
    }


# GEAK's result names the overlay itself or the Finalize directory that holds it.
@pytest.mark.parametrize("final_overlay", ["final/overlay", "final"])
def test_runtime_candidate_carries_the_overlay_and_geak_env_changes(tmp_path, final_overlay):
    result = _ok_result(tmp_path, final_overlay)
    handoff = {"accepted_flags": "--max-num-seqs 64", "accepted_env": "VLLM_PLUGINS="}

    candidate = runtime_candidate(result, handoff)

    assert candidate["phase"] == "geak_e2e"
    overlay = str((tmp_path / "eval" / "final" / "overlay").resolve())
    assert candidate["runtime_env"] == {OVERLAY_PYTHONPATH_ENV: overlay, "GEAK_KNOB": "1"}
    assert candidate["micro_speedup"] == 1.06
    assert candidate["artifacts"]["geak_e2e_final_patch"] == result["final_patch"]
    summary = summarize(result, handoff)
    assert summary["accepted_kernels"] == ["kernel_unified_attention"]
    assert summary["accepted_heads"] == ["fused_moe"]
    assert summary["unapplied_flags"] == "--max-num-seqs 64 --attention-backend TRITON_ATTN"


@pytest.mark.parametrize("change", ["no_gain", "no_overlay", "missing_overlay", "not_importable"])
def test_runtime_candidate_needs_a_win_with_an_overlay(tmp_path, change):
    result = _ok_result(tmp_path)
    if change == "no_gain":
        result["status"] = "no_gain"
    elif change == "no_overlay":
        result["final_overlay"] = ""
    elif change == "missing_overlay":
        result["final_overlay"] = str(tmp_path / "absent")
    else:
        (Path(result["final_overlay"]) / "sitecustomize.py").unlink()

    assert runtime_candidate(result, {"accepted_env": ""}) is None


def _integration(eval_dir: Path, name: str, mtime: int, *, gate="accepted", ab_complete=True, overlay=True) -> Path:
    overlay_dir = eval_dir / "overlay" / f"cand_{name}"
    if overlay:
        overlay_dir.mkdir(parents=True)
        (overlay_dir / "sitecustomize.py").write_text("")
    record = eval_dir / "overlay" / f"bench_{name}" / "integrate_result.json"
    record.parent.mkdir(parents=True)
    record.write_text(
        json.dumps(
            {
                "short_name": name,
                "gate": gate,
                "ab_complete": ab_complete,
                "e2e_delta_pct": 4.865,
                "output_parity": "pass",
                "accepted_overlay": str(overlay_dir),
            }
        )
    )
    os.utime(record, (mtime, mtime))
    return overlay_dir


def test_runtime_candidate_falls_back_to_the_last_accepted_integration(tmp_path):
    eval_dir = tmp_path / "eval"
    attention = _integration(eval_dir, "kernel_unified_attention", 100)
    # GEAK copies each decision under the kernel's overlay as well.
    copy = eval_dir / "overlay" / "cand_attention" / "integrate_result_c0.json"
    copy.parent.mkdir(parents=True)
    copy.write_text((eval_dir / "overlay" / "bench_kernel_unified_attention" / "integrate_result.json").read_text())
    os.utime(copy, (150, 150))
    (eval_dir / "overlay" / "cand_interrupted").mkdir()
    (eval_dir / "overlay" / "cand_interrupted" / "integrate_result.json").write_text("{")
    _integration(eval_dir, "fused_moe_kernel", 200, gate="rejected")
    _integration(eval_dir, "unfinished", 300, ab_complete=False)
    _integration(eval_dir, "cleaned_up", 400, overlay=False)
    result = {"status": "no_gain", "eval_dir": str(eval_dir), "final_overlay": str(eval_dir / "final" / "overlay")}

    candidate = runtime_candidate(result, {"accepted_env": ""})

    assert candidate["runtime_env"] == {OVERLAY_PYTHONPATH_ENV: str(attention.resolve())}
    assert candidate["micro_speedup"] == pytest.approx(1.04865)
    assert candidate["artifacts"]["geak_e2e_integrate_result"].endswith(
        "bench_kernel_unified_attention/integrate_result.json"
    )
    assert summarize(result, {})["accepted_integrations"] == [
        {
            "short_name": "kernel_unified_attention",
            "e2e_delta_pct": 4.865,
            "output_parity": "pass",
            "accepted_overlay": str(attention),
        }
    ]
    later = _integration(eval_dir, "fused_moe_fusion", 500)
    assert runtime_candidate(result, {"accepted_env": ""})["runtime_env"][OVERLAY_PYTHONPATH_ENV] == str(
        later.resolve()
    )


_MOE = "def config():\n    return {'num_warps': 8}\n"
_ACT = "def act(x):\n    return x\n"


def _validated_rewrite(
    eval_dir: Path,
    task: str,
    name: str,
    source: str,
    patch: str | bytes,
    *,
    team: str = "team_1",
    extracted: dict[str, str | bytes] | None = None,
    speedup: float = 1.06,
    correctness: str = "pass",
    surgeon: bool = False,
) -> Path:
    """One kernel-layer team of a GEAK e2e run: the extracted task and the director's verdict.

    A surgeon team carries its task as ``baseline`` and records its final patch relative to itself.
    """
    team_dir = eval_dir / "kernels" / "_exp" / team / task
    task_dir = team_dir / "baseline" if surgeon else eval_dir / "kernels" / task
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "meta.json").write_text(json.dumps({"short_name": name, "source_path_in_sglang": source}))
    for file_name, content in (extracted or {}).items():
        path = task_dir / "kernel_src" / file_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
    team_dir.mkdir(parents=True, exist_ok=True)
    (team_dir / "final_patch.diff").write_bytes(patch if isinstance(patch, bytes) else patch.encode())
    (team_dir / "director_validation.json").write_text(
        json.dumps(
            {
                "correctness": correctness,
                "validation_status": "accepted",
                "director_verified_speedup_weighted": speedup,
                "final_patch": "final_patch.diff" if surgeon else str(team_dir / "final_patch.diff"),
            }
        )
    )
    return team_dir


def _new_file_patch(name: str, text: str) -> str:
    """How GEAK's author mode ships a kernel it wrote from scratch."""
    lines = text.splitlines(keepends=True)
    added = "".join(f"+{line}" for line in lines)
    return f"diff --git a/{name} b/{name}\nnew file mode 100644\n--- /dev/null\n+++ b/{name}\n@@ -0,0 +1,{len(lines)} @@\n{added}"


def test_validated_rewrites_become_patches_on_the_framework_worktree(tmp_path):
    repo = init_git_repo(tmp_path / "worktree", {"pkg/ops/moe.py": _MOE, "pkg/ops/act.py": _ACT})
    eval_dir = tmp_path / "eval"
    # GEAK recorded the worktree of the session it ran in.
    source = "/sessions/old/worktree/pkg/ops/moe.py"
    faster = _MOE.replace("8", "4")
    best = _validated_rewrite(
        eval_dir,
        "moe_task",
        "fused_moe_kernel",
        source,
        geak_e2e._file_patch("kernel_src/moe.py", _MOE, faster),
        extracted={"moe.py": _MOE, "act.py": _ACT},
    )
    _validated_rewrite(
        eval_dir,
        "moe_task",
        "fused_moe_kernel",
        source,
        geak_e2e._file_patch("kernel_src/moe.py", _MOE, _MOE.replace("8", "2")),
        team="team_2",
        speedup=1.02,
    )
    _validated_rewrite(eval_dir, "attn_task", "kernel_unified_attention", "/s/pkg/attn.py", "x", speedup=1.4)
    _integration(eval_dir, "kernel_unified_attention[decode]", 100)
    _validated_rewrite(eval_dir, "rope_task", "rope", source, "x", team="team_5", speedup=1.3)
    _validated_rewrite(eval_dir, "norm_task", "rms_norm", source, "x", team="team_3", correctness="fail")
    _validated_rewrite(eval_dir, "act_task", "act", source, "x", team="team_4", speedup=1.0)
    spec = _spec(tmp_path, framework_worktree=str(repo))
    result = {"status": "no_gain", "eval_dir": str(eval_dir), "accepted_heads": ["rope[prefill]"]}

    patches = validated_kernel_patches(result, spec, tmp_path / "out")

    assert [(entry["kernel_name"], entry["verified_speedup"], entry["artifacts_dir"]) for entry in patches] == [
        ("fused_moe_kernel", 1.06, str(best))
    ]
    entry = patches[0]
    assert (entry["kernel_src"], entry["kernel_repo"], entry["kernel_relpath"]) == (
        str(repo / "pkg/ops/moe.py"),
        str(repo),
        "pkg/ops/moe.py",
    )
    assert (entry["patch_changed_files"], entry["patch_requires_rebuild"]) == (["pkg/ops/moe.py"], False)
    run_git(repo, "apply", "-p1", entry["best_patch"])
    assert (repo / "pkg/ops/moe.py").read_text() == faster
    assert validated_kernel_patches({"eval_dir": str(tmp_path / "absent")}, spec, tmp_path / "out") == []


def test_an_authored_kernel_replaces_the_module_it_was_written_for(tmp_path):
    repo = init_git_repo(tmp_path / "worktree", {"pkg/ops/attn.py": "def attn():\n    return 0"})
    eval_dir = tmp_path / "eval"
    authored = "def attn():\n    return 1\n"
    _validated_rewrite(
        eval_dir, "attn_task", "attn", str(repo / "pkg/ops/attn.py"), _new_file_patch("kernel_src/attn.py", authored)
    )

    [entry] = validated_kernel_patches(
        {"eval_dir": str(eval_dir)}, _spec(tmp_path, framework_worktree=str(repo)), tmp_path / "out"
    )

    run_git(repo, "apply", "-p1", entry["best_patch"])
    assert (repo / "pkg/ops/attn.py").read_text() == authored


@pytest.mark.parametrize("surgeon", [False, True])
def test_a_rewrite_extracted_under_its_package_path_maps_onto_the_worktree(tmp_path, surgeon):
    repo = init_git_repo(tmp_path / "worktree", {"pkg/ops/moe.py": _MOE, "pkg/ops/act.py": _ACT})
    eval_dir = tmp_path / "eval"
    faster_moe, faster_act = _MOE.replace("8", "4"), _ACT.replace("x\n", "x * 1\n")
    patch = (
        geak_e2e._file_patch("kernel_src/pkg/ops/moe.py", _MOE, faster_moe)
        + geak_e2e._file_patch("kernel_src/pkg/ops/act.py", _ACT, faster_act)
        + _new_file_patch("validate_capture.py", "print('harness')\n")
    )
    _validated_rewrite(
        eval_dir,
        "surgeon" if surgeon else "moe_task",
        "fused_moe_kernel",
        # GEAK recorded the source relative to the session it ran in.
        "workspaces/managed/framework/integration/worktree/pkg/ops/moe.py",
        patch,
        extracted={
            "pkg/ops/moe.py": _MOE,
            "pkg/ops/act.py": _ACT,
            "pkg/ops/__pycache__/moe.cpython-312.pyc": b"\xcb\r\r\n",
        },
        surgeon=surgeon,
    )

    [entry] = validated_kernel_patches(
        {"eval_dir": str(eval_dir)}, _spec(tmp_path, framework_worktree=str(repo)), tmp_path / "out"
    )

    assert (entry["kernel_relpath"], entry["patch_changed_files"]) == (
        "pkg/ops/moe.py",
        ["pkg/ops/act.py", "pkg/ops/moe.py"],
    )
    run_git(repo, "apply", "-p1", entry["best_patch"])
    assert ((repo / "pkg/ops/moe.py").read_text(), (repo / "pkg/ops/act.py").read_text()) == (faster_moe, faster_act)
    assert not (repo / "validate_capture.py").exists()


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("source_changed", "changed since GEAK extracted it"),
        ("outside", "is not in a managed worktree"),
        ("stale_patch", "does not apply to the sources GEAK extracted"),
        ("no_patch", "GEAK left no final patch"),
        ("unchanged", "changes no source"),
        ("new_file", "helper.py has no counterpart at pkg/ops/helper.py"),
        ("untracked", "not tracked at baseline"),
        ("not_text", "could not rebuild the validated sources"),
    ],
)
def test_validated_rewrites_that_cannot_become_patches_say_why(tmp_path, case, reason):
    repo = init_git_repo(tmp_path / "worktree", {"pkg/ops/moe.py": _MOE})
    source, extracted = "/old/worktree/pkg/ops/moe.py", {"moe.py": _MOE}
    patch = geak_e2e._file_patch("kernel_src/moe.py", _MOE, _MOE.replace("8", "4"))
    if case == "source_changed":
        (repo / "pkg/ops/moe.py").write_text(_MOE.replace("8", "16"))
    elif case == "outside":
        source = "/old/worktree/pkg/norm/rms.py"
    elif case == "stale_patch":
        patch = geak_e2e._file_patch("kernel_src/moe.py", "unrelated\n", "changed\n")
    elif case == "no_patch":
        patch = ""
    elif case == "unchanged":
        extracted, patch = None, _new_file_patch("kernel_src/moe.py", _MOE)
    elif case == "new_file":
        extracted, patch = None, _new_file_patch("kernel_src/helper.py", "x = 1\n")
    elif case == "untracked":
        (repo / "pkg/ops/extra.py").write_text(_ACT)
        source, extracted = "/old/worktree/pkg/ops/extra.py", {"extra.py": _ACT}
        patch = geak_e2e._file_patch("kernel_src/extra.py", _ACT, _ACT.replace("x", "y"))
    elif case == "not_text":
        patch = patch.encode().replace(b"'num_warps': 4", b"'num_warps': \xff")
    eval_dir = tmp_path / "eval"
    _validated_rewrite(eval_dir, "moe_task", "fused_moe_kernel", source, patch, extracted=extracted)

    [entry] = validated_kernel_patches(
        {"eval_dir": str(eval_dir)}, _spec(tmp_path, framework_worktree=str(repo)), tmp_path / "out"
    )

    assert entry["kernel_name"] == "fused_moe_kernel" and "best_patch" not in entry
    assert reason in entry["reason"]


def test_validation_env_prepends_a_retained_overlay(tmp_path, monkeypatch):
    spec = _spec(tmp_path, runtime_env={"PYTHONPATH": "/framework:/kernel"})
    monkeypatch.setenv(OVERLAY_PYTHONPATH_ENV, "/overlay")

    env = validation_runtime_env_for_spec(spec)
    again = validation_runtime_env_for_spec(spec, env)

    assert env["PYTHONPATH"] == os.pathsep.join(["/overlay", "/framework", "/kernel"])
    assert again["PYTHONPATH"] == env["PYTHONPATH"]
    monkeypatch.delenv(OVERLAY_PYTHONPATH_ENV)
    assert validation_runtime_env_for_spec(spec)["PYTHONPATH"] == "/framework:/kernel"


def test_runtime_retention_labels_events_with_the_candidate_phase(tmp_path, monkeypatch):
    from quark.experimental.torch.quant_perf.pipeline import candidate_validation
    from quark.experimental.torch.quant_perf.session.spec import PerfResult

    spec = _spec(tmp_path)
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["baseline_gsm8k"] = 0.73
    monkeypatch.setattr(candidate_validation, "measure_quantized_candidate", lambda spec, ckpt_dir: MagicMock())
    seen = {}

    def failing_accuracy(spec, ckpt_dir):
        seen["overlay"] = os.environ.get(OVERLAY_PYTHONPATH_ENV)
        return "retryable_fault", None, "validation_fault:engine"

    monkeypatch.setattr(candidate_validation, "evaluate_candidate_accuracy", failing_accuracy)
    monkeypatch.delenv(OVERLAY_PYTHONPATH_ENV, raising=False)
    perf = PerfResult(
        patches=[],
        gain=1.0,
        dominant_bound="UNKNOWN",
        runtime_candidates=[
            {"name": "geak_e2e_overlay", "phase": "geak_e2e", "runtime_env": {OVERLAY_PYTHONPATH_ENV: "/overlay"}}
        ],
    )

    candidate_validation.validate_runtime_environment_candidates(
        perf, spec, quant_gain=1.0, quant_ckpt_dir="/ckpt", gate=MagicMock(_source_cache=0.73), ckpt=ckpt
    )

    assert seen["overlay"] == "/overlay"
    assert OVERLAY_PYTHONPATH_ENV not in os.environ
    event = ckpt.state["phase_timeline"][-1]
    assert (event["action"], event["status"], event["candidate"]) == ("geak_e2e", "retryable_fault", "geak_e2e_overlay")


@pytest.mark.parametrize("outcome", ["ok", "handoff_error"])
def test_e2e_mode_hands_the_serving_stack_to_geak(tmp_path, monkeypatch, outcome):
    from quark.experimental.torch.quant_perf.perfopt.service import OptimizationService

    spec = _spec(tmp_path)
    Path(spec.session_dir).mkdir(parents=True)
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["quant_ckpt_dir"] = "/ckpt"
    ckpt.state["performance_measurements"] = [{"role": "quant_only", "mode": "input_anchor", "quantized_tps": 3159.7}]
    calls = {}

    def fake_run(spec, quant_ckpt_dir, run_dir, *, anchor_tps):
        calls.update(ckpt_dir=quant_ckpt_dir, run_dir=str(run_dir), anchor_tps=anchor_tps)
        if outcome == "handoff_error":
            raise ValueError("GEAK e2e cannot pass environment values containing whitespace: A")
        return _ok_result(tmp_path), {"accepted_flags": "", "accepted_env": ""}

    monkeypatch.setattr(geak_e2e, "run_geak_e2e", fake_run)
    server = MagicMock()

    perf = OptimizationService(experience_store=None).generate_optimization_candidates(server, spec, ckpt)

    server.stop.assert_called_once()
    assert calls == {"ckpt_dir": "/ckpt", "run_dir": str(Path(spec.session_dir) / "geak_e2e"), "anchor_tps": 3159.7}
    assert perf.patches == []
    event = ckpt.state["phase_timeline"][-1]
    if outcome == "ok":
        assert [candidate["phase"] for candidate in perf.runtime_candidates] == ["geak_e2e"]
        assert ckpt.state["geak_e2e"]["status"] == "ok"
        assert (event["action"], event["status"], event["speedup"]) == ("geak_e2e", "ok", 1.06)
    else:
        assert perf.runtime_candidates == []
        assert ckpt.state["geak_e2e"]["status"] == "error"
        assert "whitespace" in event["reason"]


def test_e2e_mode_offers_validated_rewrites_as_framework_patches(tmp_path, monkeypatch):
    from quark.experimental.torch.quant_perf.perfopt.service import OptimizationService

    spec = _spec(tmp_path)
    Path(spec.session_dir).mkdir(parents=True)
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["quant_ckpt_dir"] = "/ckpt"
    ckpt.state["geak_patches"] = [
        {"kernel_name": "attn", "best_patch": "/kernel_mode.diff", "status": "candidate"},
        {"kernel_name": "fused_moe_kernel", "best_patch": "/stale.diff", "source": "geak_e2e", "status": "rejected"},
    ]
    moe = {
        "kernel_name": "fused_moe_kernel",
        "verified_speedup": 1.06,
        "artifacts_dir": "/team",
        "best_patch": "/moe.repo.diff",
        "kernel_src": "/wt/pkg/moe.py",
        "kernel_repo": "/wt",
        "kernel_relpath": "pkg/moe.py",
        "patch_changed_files": ["pkg/moe.py"],
        "patch_requires_rebuild": False,
    }
    norm = {"kernel_name": "rms_norm", "verified_speedup": 1.02, "artifacts_dir": "/team2", "reason": "changed"}
    seen = {}

    def fake_validated(result, spec, out_dir):
        seen.update(eval_dir=result["eval_dir"], out_dir=str(out_dir))
        return [moe, norm]

    monkeypatch.setattr(
        geak_e2e,
        "run_geak_e2e",
        lambda spec, ckpt_dir, run_dir, *, anchor_tps: ({"status": "no_gain", "eval_dir": "/eval"}, {}),
    )
    monkeypatch.setattr(geak_e2e, "validated_kernel_patches", fake_validated)

    perf = OptimizationService(experience_store=None).generate_optimization_candidates(MagicMock(), spec, ckpt)

    assert (perf.patches, perf.patch_srcs, perf.patch_repos) == (["/moe.repo.diff"], ["/wt/pkg/moe.py"], ["/wt"])
    assert seen == {"eval_dir": "/eval", "out_dir": str(Path(spec.session_dir) / "geak_e2e" / "validated_patches")}
    assert [(entry["best_patch"], entry.get("source"), entry["status"]) for entry in ckpt.state["geak_patches"]] == [
        ("/kernel_mode.diff", None, "candidate"),
        ("/moe.repo.diff", "geak_e2e", "candidate"),
    ]
    assert ckpt.state["geak_patches"][-1]["kernel_sig"] == "geak_e2e:fused_moe_kernel"
    assert ckpt.state["geak_e2e"]["validated_kernels"] == [
        {"kernel_name": "fused_moe_kernel", "verified_speedup": 1.06, "best_patch": "/moe.repo.diff"},
        {"kernel_name": "rms_norm", "verified_speedup": 1.02, "reason": "changed"},
    ]


def test_spec_restricts_e2e_mode_to_vllm(tmp_path):
    with pytest.raises(ValueError, match="requires framework='vllm'"):
        _spec(tmp_path, framework="atom")
    with pytest.raises(ValueError, match="unsupported geak_mode"):
        _spec(tmp_path, geak_mode="deep")
