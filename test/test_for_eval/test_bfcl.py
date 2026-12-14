# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""BFCL V4 backend: generate then evaluate, and score parsing.

No network, no GPU, no model, no subprocess. The score fixture matches
bfcl-eval 2026.3.23 (JSONL header, then per-entry rows).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quark_eval import envs
from quark_eval.backend import BackendAdapter, Invocation, Phase
from quark_eval.backends.bfcl import _SCORING, BfclBackend, _api_base
from quark_eval.config import EvalRequest
from quark_eval.registry import BackendRegistry


def _one(engine, wl):
    """Request with one ``api`` service; ``engine`` holds its url, id and api_key."""
    workload = {"runtime": {"kind": "subprocess"}, "backend": "bfcl", "service": "m", **wl}
    service = {"engine": {"type": "api", **engine}}
    request = EvalRequest.model_validate({"services": {"m": service}, "workloads": [workload]})
    return request, request.workloads[0]


def _inv(request, wl, tmp_path):
    return BfclBackend().build_invocation(request, wl, tmp_path)


def _flag(argv, name):
    return argv[argv.index(name) + 1]


def test_registered_and_needs_url():
    assert "bfcl" in BackendRegistry().available()
    backend = BfclBackend()
    assert isinstance(backend, BackendAdapter)
    assert backend.capabilities().needs_url is True
    assert backend.native_env().lock.name == "bfcl"


def test_runs_in_its_own_venv(monkeypatch):
    monkeypatch.delenv("QUARK_EVAL_BFCL_PYTHON", raising=False)
    python = BfclBackend().native_env().python
    assert python.parent.parent.parent == envs.VenvCache.default().root
    assert python.parent.parent.name.startswith("bfcl-")


def test_two_phases_for_one_category(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("REMOTE_OPENAI_API_KEY", raising=False)
    request, wl = _one({"url": "http://h:8000/v1", "id": "Qwen/Qwen3-8B-FC"}, {"tasks": ["simple_python"]})
    inv = _inv(request, wl, tmp_path)
    assert inv.services == []
    assert inv.cwd == tmp_path
    assert [phase.argv[3] for phase in inv.phases] == ["generate", "evaluate"]
    generate, evaluate = inv.phases
    assert generate.argv[:4] == [generate.argv[0], "-m", "bfcl_eval", "generate"]
    assert Path(generate.argv[0]).name.startswith("python")
    assert _flag(generate.argv, "--model") == "Qwen/Qwen3-8B-FC"
    assert _flag(generate.argv, "--test-category") == "simple_python"
    assert "--skip-server-setup" in generate.argv
    assert _flag(generate.argv, "--result-dir") == "result"
    assert "--temperature" not in generate.argv
    assert "--run-ids" not in generate.argv
    assert "--partial-eval" not in evaluate.argv
    assert _flag(evaluate.argv, "--score-dir") == "score"
    assert inv.env["BFCL_PROJECT_ROOT"] == str(tmp_path)
    assert inv.env["REMOTE_OPENAI_BASE_URL"] == "http://h:8000/v1"
    assert inv.env["REMOTE_OPENAI_API_KEY"] == "EMPTY"


def test_categories_are_joined_and_route_is_stripped(tmp_path):
    request, wl = _one(
        {"url": "http://h:8000/v1/chat/completions", "id": "Qwen/Qwen3-8B-FC"},
        {"tasks": ["simple_python", "live_simple"]},
    )
    generate = _inv(request, wl, tmp_path).phases[0]
    assert _flag(generate.argv, "--test-category") == "simple_python,live_simple"
    assert generate.env == {}
    assert _inv(request, wl, tmp_path).env["REMOTE_OPENAI_BASE_URL"] == "http://h:8000/v1"


def test_native_flags_and_secrets_stay_out_of_argv(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("REMOTE_OPENAI_API_KEY", raising=False)
    request, wl = _one(
        {"url": "http://h/v1/responses", "id": "Qwen/Qwen3-8B", "api_key": "sk-secret"},
        {
            "tasks": ["multi_turn"],
            "args": {
                "model": "Qwen/Qwen3-8B-FC",
                "temperature": 0.001,
                "include-input-log": True,
                "exclude-state-log": True,
                "num-threads": 4,
                "local-model-path": "/models/qwen",
                "allow-overwrite": True,
                "REMOTE_OPENAI_TOKENIZER_PATH": "/models/tokenizer",
            },
        },
    )
    inv = _inv(request, wl, tmp_path)
    argv = inv.phases[0].argv
    assert all("sk-secret" not in " ".join(phase.argv) for phase in inv.phases)
    assert inv.env["REMOTE_OPENAI_API_KEY"] == "sk-secret"
    assert inv.env["OPENAI_API_KEY"] == "sk-secret"
    assert inv.env["REMOTE_OPENAI_TOKENIZER_PATH"] == "/models/tokenizer"
    assert inv.env["REMOTE_OPENAI_BASE_URL"] == "http://h/v1"
    assert _flag(argv, "--model") == "Qwen/Qwen3-8B-FC"
    assert _flag(argv, "--test-category") == "multi_turn"
    assert _flag(argv, "--temperature") == "0.001"
    assert "--include-input-log" in argv
    assert "--exclude-state-log" in argv
    assert _flag(argv, "--num-threads") == "4"
    assert _flag(argv, "--local-model-path") == "/models/qwen"
    assert "--allow-overwrite" in argv
    for flag in ("--backend", "--num-gpus", "--gpu-memory-utilization", "--enable-lora", "--lora-modules"):
        assert flag not in argv


def test_project_root_is_absolute_for_a_relative_workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": ["simple_python"]})
    inv = BfclBackend().build_invocation(request, wl, Path("out/bfcl"))
    assert inv.env["BFCL_PROJECT_ROOT"] == str(tmp_path / "out" / "bfcl")


def test_run_ids_writes_the_bfcl_file_and_grades_the_subset(tmp_path):
    ids = {"simple_python": ["simple_python_0", "simple_python_1"]}
    request, wl = _one(
        {"url": "http://h/v1", "id": "Qwen/Qwen3-8B-FC"},
        {"tasks": ["simple_python"], "args": {"test_case_ids_to_generate": ids}},
    )
    generate, evaluate = _inv(request, wl, tmp_path).phases
    assert "--run-ids" in generate.argv
    assert "--partial-eval" in evaluate.argv
    path, contents = next(iter(generate.generated_files.items()))
    assert path == tmp_path / "test_case_ids_to_generate.json"
    assert json.loads(contents) == ids


def test_explicit_partial_eval_false_is_honored(tmp_path):
    request, wl = _one(
        {"url": "http://h/v1", "id": "M"},
        {
            "tasks": ["simple_python"],
            "args": {
                "run-ids": True,
                "partial-eval": False,
                "test_case_ids_to_generate": {"simple_python": ["simple_python_0"]},
            },
        },
    )
    generate, evaluate = _inv(request, wl, tmp_path).phases
    assert "--run-ids" in generate.argv
    assert "--partial-eval" not in evaluate.argv


def test_api_key_falls_back_to_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": ["simple_python"]})
    assert _inv(request, wl, tmp_path).env["REMOTE_OPENAI_API_KEY"] == "from-env"
    assert "OPENAI_API_KEY" not in _inv(request, wl, tmp_path).env


def test_input_errors(tmp_path):
    request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": []})
    with pytest.raises(ValueError, match="simple_python"):
        _inv(request, wl, tmp_path)
    request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": ["swebench_lite"]})
    with pytest.raises(ValueError, match="simple_python"):
        _inv(request, wl, tmp_path)
    request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": ["simple_python"], "args": {"limit": 2}})
    with pytest.raises(ValueError, match="test_case_ids_to_generate"):
        _inv(request, wl, tmp_path)
    request, wl = _one(
        {"url": "http://h/v1", "id": "M"},
        {"tasks": ["simple_python"], "args": {"num_fewshot": 5, "grade_workers": 2}},
    )
    with pytest.raises(ValueError, match="num_fewshot"):
        _inv(request, wl, tmp_path)
    request, wl = _one({"url": "http://h/v1"}, {"tasks": ["simple_python"]})
    with pytest.raises(ValueError, match="bfcl models"):
        _inv(request, wl, tmp_path)
    request, wl = _one(
        {"url": "http://h/v1", "id": "M"},
        {"tasks": ["simple_python"], "args": {"run-ids": True}},
    )
    with pytest.raises(ValueError, match="test_case_ids_to_generate"):
        _inv(request, wl, tmp_path)
    request, wl = _one(
        {"url": "http://h/v1", "id": "M"},
        {"tasks": ["simple_python"], "args": {"runtime": {"kind": "subprocess"}, "backend": "vllm", "num-gpus": 2}},
    )
    with pytest.raises(ValueError, match="running server"):
        _inv(request, wl, tmp_path)
    request, wl = _one(
        {"url": "http://h/v1", "id": "M"},
        {"tasks": ["simple_python"], "args": {"test_case_ids_to_generate": {"parallel": ["parallel_0"]}}},
    )
    with pytest.raises(ValueError, match="parallel"):
        _inv(request, wl, tmp_path)
    request, wl = _one(
        {"url": "http://h/v1", "id": "M"},
        {"tasks": ["python"], "args": {"test_case_ids_to_generate": {"live_simple": ["live_simple_0"]}}},
    )
    assert "--run-ids" in _inv(request, wl, tmp_path).phases[0].argv
    request, wl = _one(
        {"url": "http://h/v1", "id": "M"},
        {"tasks": ["simple_python"], "args": {"test_case_ids_to_generate": {"nope": ["x"]}}},
    )
    with pytest.raises(ValueError, match="simple_python_0"):
        _inv(request, wl, tmp_path)
    request, wl = _one(
        {"url": "http://h/v1", "id": "M"},
        {"tasks": ["simple_python"], "args": {"temperature": True}},
    )
    with pytest.raises(ValueError, match="temperature"):
        _inv(request, wl, tmp_path)


def test_args_use_bfcl_flag_names_and_types(tmp_path):
    request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": ["simple_python"], "args": {"num_threads": 4}})
    with pytest.raises(ValueError, match="args.num_threads: not an option.*did you mean 'num-threads'"):
        BfclBackend().check(wl, request.service_for(wl))
    for bad, message in (({"num-threads": "4"}, "args.num-threads"), ({"allow-overwrite": 1}, "args.allow-overwrite")):
        request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": ["simple_python"], "args": bad})
        with pytest.raises(ValueError, match=message):
            BfclBackend().check(wl, request.service_for(wl))
    for refused in ("test-category", "result-dir", "score-dir", "skip-server-setup", "lora-modules"):
        request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": ["simple_python"], "args": {refused: "x"}})
        with pytest.raises(ValueError, match=f"'{refused}' "):
            BfclBackend().check(wl, request.service_for(wl))


def test_check_rejects_unknown_tasks_before_building(tmp_path):
    request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": ["swebench_lite"]})
    with pytest.raises(ValueError, match="unknown task"):
        BfclBackend().check(wl, request.service_for(wl))


def test_register_extensions_is_a_no_op():
    inv = Invocation(phases=[Phase(argv=["stay"])])
    assert BfclBackend().register_extensions(None, inv) is inv


def test_url_helper():
    assert _api_base("http://h/v1/completions") == "http://h/v1"
    assert _api_base("http://h/v1/") == "http://h/v1"


def _write_score(run_dir: Path, model: str, category: str, group: str, accuracy: float, total: int) -> Path:
    dest = run_dir / "score" / model.replace("/", "_") / group
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"BFCL_v4_{category}_score.json"
    header = {"accuracy": accuracy, "correct_count": int(accuracy * total), "total_count": total}
    path.write_text(json.dumps(header) + "\n" + json.dumps({"id": f"{category}_0", "valid": False}) + "\n")
    return path


def test_parse_output_category_accuracy(tmp_path):
    request, wl = _one({"url": "http://h/v1", "id": "Qwen/Qwen3-8B-FC"}, {"tasks": ["simple_python", "memory_kv"]})
    _write_score(tmp_path, "Qwen/Qwen3-8B-FC", "simple_python", "non_live", 0.5, 2)
    _write_score(tmp_path, "Qwen/Qwen3-8B-FC", "memory_kv", "agentic/memory/kv", 1.0, 1)
    (tmp_path / "score" / "data_overall.csv").write_text("Rank,Overall Acc,Model\n1,10.00%,Qwen3-8B (FC)\n")
    run = BfclBackend().parse_output(request, wl, tmp_path)
    assert run.status == "completed"
    assert run.raw_backend_output_ref == str(tmp_path / "score" / "Qwen_Qwen3-8B-FC")
    assert [(item.task, item.metrics[0].value, item.n_samples["original"]) for item in run.results] == [
        ("simple_python", 0.5, 2),
        ("memory_kv", 1.0, 1),
    ]
    assert run.results[0].metrics[0].higher_is_better is True
    assert run.results[0].request_type == "function_call"
    extension = run.extensions["bfcl"]
    assert extension["leaderboard_comparable"] is False
    assert extension["partial_eval"] is False
    assert extension["categories"]["simple_python"]["correct_count"] == 1
    assert extension["overall_acc"] == pytest.approx(0.1)
    # What it ran from (its interpreter, bfcl-eval's version) is the core's record (QUARK-1725).
    assert "version" not in run.backend and "env_spec" not in run.provenance


def test_parse_output_weights_a_collection(tmp_path):
    request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": ["non_python"]})
    _write_score(tmp_path, "M", "simple_java", "non_live", 1.0, 1)
    _write_score(tmp_path, "M", "simple_javascript", "non_live", 0.0, 3)
    run = BfclBackend().parse_output(request, wl, tmp_path)
    assert run.status == "completed"
    assert run.results[0].metrics[0].value == pytest.approx(0.25)
    assert run.results[0].n_samples == {"original": 4, "effective": 4}
    assert set(run.extensions["bfcl"]["categories"]) == {"simple_java", "simple_javascript"}


def test_parse_output_missing_and_malformed_scores(tmp_path):
    request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": ["simple_python", "parallel"]})
    _write_score(tmp_path, "M", "simple_python", "non_live", 1.0, 1)
    run = BfclBackend().parse_output(request, wl, tmp_path)
    assert run.status == "failed"
    assert "parallel" in (run.error or "")

    request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": ["simple_python"]})
    path = _write_score(tmp_path, "M", "simple_python", "non_live", 1.0, 1)
    path.write_text("{not json}\n")
    run = BfclBackend().parse_output(request, wl, tmp_path)
    assert run.status == "failed"
    assert "simple_python" in (run.error or "")


def test_all_ignores_unscored_format_sensitivity(tmp_path):
    request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": ["all"]})
    for category in _SCORING:
        _write_score(tmp_path, "M", category, "group", 0.5, 2)
    run = BfclBackend().parse_output(request, wl, tmp_path)
    assert run.status == "completed"
    assert "format_sensitivity" not in run.extensions["bfcl"]["categories"]
    assert run.results[0].metrics[0].value == pytest.approx(0.5)


def test_full_scoring_run_is_leaderboard_comparable(tmp_path):
    request, wl = _one({"url": "http://h/v1", "id": "M"}, {"tasks": ["all_scoring"]})
    for category in _SCORING:
        _write_score(tmp_path, "M", category, "group", 1.0, 1)
    run = BfclBackend().parse_output(request, wl, tmp_path)
    assert run.status == "completed"
    assert run.extensions["bfcl"]["leaderboard_comparable"] is True
    assert run.results[0].metrics[0].value == pytest.approx(1.0)


def test_subset_via_run_ids_is_not_leaderboard_comparable(tmp_path):
    request, wl = _one(
        {"url": "http://h/v1", "id": "M"},
        {
            "tasks": ["all_scoring"],
            "args": {"test_case_ids_to_generate": {"simple_python": ["simple_python_0"]}},
        },
    )
    for category in _SCORING:
        _write_score(tmp_path, "M", category, "group", 1.0, 1)
    run = BfclBackend().parse_output(request, wl, tmp_path)
    assert run.extensions["bfcl"]["leaderboard_comparable"] is False
    assert run.extensions["bfcl"]["partial_eval"] is True
