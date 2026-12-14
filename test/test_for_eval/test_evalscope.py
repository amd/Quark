# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""EvalScope backend: the argv it generates, its input checks, and parse_output against
reports in EvalScope's own on-disk format. No network, GPU, model or EvalScope install."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from quark_eval.backends.evalscope import EvalScopeBackend
from quark_eval.config import EvalRequest
from quark_eval.registry import BackendRegistry

URL = "http://localhost:8000/v1"


def _request(service=None, **wl):
    service = {"engine": {"type": "api", "url": URL, "id": "M"}} if service is None else service
    r = EvalRequest.model_validate(
        {"services": {"m": service}, "workloads": [{"backend": "evalscope", "service": "m", **wl}]}
    )
    return r, r.workloads[0]


def _inv(tmp_path, service=None, **wl):
    r, w = _request(service, **wl)
    return EvalScopeBackend().build_invocation(r, w, tmp_path)


def _argv(tmp_path, service=None, **wl):
    return _inv(tmp_path, service, **wl).phases[0].argv


GEN = {"max_tokens": 10}


def test_registered():
    assert "evalscope" in BackendRegistry().available()
    assert BackendRegistry().resolve("evalscope").name == "evalscope"


def test_needs_url():
    assert EvalScopeBackend().capabilities().needs_url


def test_argv_matches_a_hand_written_run(tmp_path):
    argv = _argv(
        tmp_path,
        tasks=["gpqa_diamond"],
        args={"eval-batch-size": 32, "generation-config": {"max_tokens": 100000, "timeout": 7200}},
    )
    assert argv[1:4] == ["-m", "evalscope.cli.cli", "eval"]
    rest = argv[4:]
    assert rest[:8] == ["--model", "M", "--eval-type", "openai_api", "--api-url", URL, "--api-key", "EMPTY"]
    assert rest[8:12] == [
        "--datasets",
        "gpqa_diamond",
        "--work-dir",
        str((tmp_path / "runs").resolve()),
    ]
    assert rest[12:14] == ["--eval-batch-size", "32"]
    assert json.loads(rest[rest.index("--generation-config") + 1]) == {"max_tokens": 100000, "timeout": 7200}
    assert "--no-timestamp" not in argv  # timestamped dirs keep a reused workdir from mixing runs


def test_all_tasks_run_in_one_phase(tmp_path):
    inv = _inv(tmp_path, tasks=["gsm8k", "mmlu_pro"], args={"generation-config": GEN})
    assert len(inv.phases) == 1
    argv = inv.phases[0].argv
    i = argv.index("--datasets")
    assert argv[i + 1 : i + 3] == ["gsm8k", "mmlu_pro"] and argv[i + 3] == "--work-dir"
    assert argv[i + 4].endswith("runs")


def test_every_arg_renders_to_its_flag(tmp_path):
    argv = _argv(
        tmp_path,
        tasks=["t"],
        args={
            "dataset-hub": "huggingface",
            "limit": 4,
            "repeats": 2,
            "seed": 7,
            "generation-config": GEN,
            "dataset-args": {"t": {"few_shot_num": 1}},
            "ignore-errors": True,
        },
    )
    joined = " ".join(argv)
    assert "--limit 4" in joined and "--repeats 2" in joined and "--seed 7" in joined
    assert argv[argv.index("--dataset-hub") + 1] == "huggingface"
    assert "--ignore-errors" in argv
    assert json.loads(argv[argv.index("--dataset-args") + 1]) == {"t": {"few_shot_num": 1}}


def test_unset_args_are_not_defaulted(tmp_path):
    argv = _argv(tmp_path, tasks=["t"], args={"generation-config": GEN})
    for flag in ("--eval-batch-size", "--limit", "--repeats", "--seed", "--dataset-args", "--ignore-errors"):
        assert flag not in argv


def test_api_key_flag(tmp_path, monkeypatch):
    argv = _argv(
        tmp_path,
        {"engine": {"type": "api", "url": URL, "id": "M", "api_key": "sk-1"}},
        tasks=["t"],
        args={"generation-config": GEN},
    )
    assert argv[argv.index("--api-key") + 1] == "sk-1"
    # No key configured: EMPTY, as the evalscope CLI defaults; the environment is not read.
    monkeypatch.setenv("EVALSCOPE_API_KEY", "from-env")
    argv = _argv(tmp_path, tasks=["t"], args={"generation-config": GEN})
    assert argv[argv.index("--api-key") + 1] == "EMPTY"


def test_an_unset_generation_config_is_left_to_evalscope(tmp_path, capsys):
    # EvalScope's own default applies (greedy); the guide and `info` say so, the run does not.
    assert "--generation-config" not in _argv(tmp_path, tasks=["t"])
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("service", "wl", "msg"),
    [
        ({"engine": {"type": "api", "url": URL}}, {"tasks": ["t"]}, "services.<name>.engine.id"),
        (None, {"tasks": []}, "at least one task"),
        (None, {"tasks": ["a/b"]}, "not a dataset name.*local_path"),
        (None, {"tasks": ["t"], "args": {"limt": 1}}, "args.limt"),
        (None, {"tasks": ["t"], "args": {"eval_batch_size": 1}}, "did you mean 'eval-batch-size'"),
        (None, {"tasks": ["t"], "args": {"extra_args": ["--stream"]}}, "args.extra_args"),
        (None, {"tasks": ["t"], "args": {"model": "x"}}, "services.<name>.engine.id"),
        (None, {"tasks": ["t"], "args": {"api-url": "x"}}, "services.<name>.engine.url"),
        (None, {"tasks": ["t"], "args": {"work-dir": "x"}}, "set by quark-eval"),
        (None, {"tasks": ["t"], "args": {"generation-config": "{}"}}, "args.generation-config"),
        (None, {"tasks": ["t"], "args": {"use-cache": True}}, "args.use-cache"),
        (None, {"tasks": ["t"], "args": {"use-cache": ""}}, "args.use-cache.*earlier run"),
        (None, {"tasks": ["t"], "extra_args": ["--eval-batch-size=4"]}, "extra_args.*args.eval-batch-size"),
        (None, {"tasks": ["t"], "extra_args": ["--api-url", "x"]}, "extra_args.*sets --api-url"),
        # EvalScope's argparse takes any unambiguous prefix, so the check reads extra_args that way too.
        (None, {"tasks": ["t"], "extra_args": ["--work", "x"]}, "extra_args '--work' sets --work-dir"),
        (None, {"tasks": ["t"], "extra_args": ["--eval-batch=4"]}, "sets --eval-batch-size.*args.eval-batch-size"),
        (None, {"tasks": ["t"], "extra_args": ["--use-cache", "x"]}, "sets --use-cache.*args.use-cache"),
        (None, {"tasks": ["t"], "extra_args": ["--no-timestamp"]}, "sets --no-timestamp.*not allowed"),
        (None, {"tasks": ["t"], "args": {"eval-backend": "Native"}}, "Native backend"),
        (None, {"tasks": ["t"], "extra_args": ["--eval-backend", "OpenCompass"]}, "sets --eval-backend.*Native"),
        (None, {"tasks": ["t"], "extra_args": ["--eval-config=x.yaml"]}, "sets --eval-config.*does not run"),
        (
            {"engine": {"type": "api", "url": URL, "id": "M", "source": "local"}},
            {"tasks": ["t"]},
            "does not use source",
        ),
    ],
)
def test_input_checks(tmp_path, service, wl, msg):
    with pytest.raises(ValueError, match=msg):
        r, w = _request(service, **wl)
        backend = EvalScopeBackend()
        backend.check(w, r.service_for(w))  # before any workload runs
        backend.build_invocation(r, w, tmp_path)


def test_use_cache_is_relative_to_the_work_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = {"generation-config": GEN, "use-cache": "runs/20260101_000000"}
    argv = _argv(tmp_path / "wd", tasks=["a", "b"], args=args)  # several tasks resume together
    assert argv[argv.index("--use-cache") + 1] == str(tmp_path / "wd" / "runs" / "20260101_000000")
    args["use-cache"] = str(tmp_path / "abs")
    assert _argv(tmp_path / "wd", tasks=["t"], args=args)[-1] == str(tmp_path / "abs")


def test_runs_in_the_work_dir_with_the_work_dir_under_runs(tmp_path):
    # A dataset name that exists as a path in the cwd is read as a local dataset, so the work
    # dir must hold no dir named like one: EvalScope's output lives under runs/.
    inv = _inv(tmp_path, tasks=["gsm8k"], args={"generation-config": GEN})
    assert inv.cwd == tmp_path
    assert not (tmp_path / "gsm8k").exists()
    assert inv.phases[0].argv[inv.phases[0].argv.index("--work-dir") + 1] == str(tmp_path / "runs")


def test_dry_run_has_no_side_effects(tmp_path):
    target = tmp_path / "wd"
    target.mkdir()
    _inv(target, tasks=["t"], args={"generation-config": GEN})
    assert list(target.iterdir()) == []


# --- parse_output ---------------------------------------------------------------------


def _metric(name, score, num, aggregation="mean", subsets=None, direction="higher_is_better"):
    subsets = subsets or [("default", score, num)]
    return {
        "identity": {"name": name, "aggregation": aggregation, "dimensions": {}},
        "num": num,
        "score": score,
        "categories": [
            {"name": [n], "num": c, "score": s, "subsets": [{"name": n, "score": s, "num": c, "is_aggregate": False}]}
            for n, s, c in subsets
        ],
        "semantics": {"direction": direction},
    }


def _write_run(
    root: Path, task: str, stamp: str, metrics, *, primary=None, summary=None, model="M", served=None, reason=None
):
    # `model` is the report dir name EvalScope gives the model; `served` the --model it ran with.
    out = root / "runs" / stamp
    (out / "reports" / model).mkdir(parents=True, exist_ok=True)
    (out / "reviews" / model).mkdir(parents=True, exist_ok=True)
    (out / "configs").mkdir(exist_ok=True)
    config = {"evalscope_version": "1.12.0", "model": served or model, "model_id": model}
    (out / "configs" / "task_config.yaml").write_text(yaml.safe_dump(config))
    report = {
        "dataset_name": task,
        "metrics": metrics,
        "primary_metric_identity": primary,
        "primary_metric_unavailable_reason": reason,
        "execution_summary": summary or {"requested": 2, "succeeded": 2, "errored": 0, "incomplete": False},
        "perf_metrics": {"summary": {"n_samples": 2}},
    }
    (out / "reports" / model / f"{task}.json").write_text(json.dumps(report))
    (out / "reviews" / model / f"{task}_default.jsonl").write_text("{}\n")
    return out


def _parse(tmp_path, tasks):
    r, wl = _request(tasks=tasks, args={"generation-config": GEN})
    return EvalScopeBackend().parse_output(r, wl, tmp_path)


def test_parse_single_subset(tmp_path):
    _write_run(tmp_path, "gpqa_diamond", "20261001_000000", [_metric("accuracy", 0.9192, 198)])
    run = _parse(tmp_path, ["gpqa_diamond"])
    assert run.status == "completed"
    assert run.backend["name"] == "evalscope" and run.backend["version"] == "1.12.0"
    assert run.provenance == {}  # the request, and what it ran from, are the core's record, not the backend's
    (res,) = run.results
    assert res.task == "gpqa_diamond" and res.request_type == "generate_until"
    assert res.n_samples == {"effective": 198}
    (m,) = res.metrics
    assert (m.name, m.value, m.higher_is_better) == ("accuracy", 0.9192, True)
    ext = run.extensions["evalscope"]["gpqa_diamond"]
    assert ext["categories"] == {} and ext["incomplete"] is False and ext["perf_summary"] == {"n_samples": 2}
    assert ext["aggregations"] == {"accuracy": "mean"}
    assert [Path(s).name for s in ext["samples"]] == ["gpqa_diamond_default.jsonl"]
    assert json.loads(Path(run.raw_backend_output_ref).read_text())["dataset_name"] == "gpqa_diamond"


def test_parse_multiple_subsets_and_newest_run_wins(tmp_path):
    _write_run(tmp_path, "mmlu_pro", "20260101_000000", [_metric("acc", 0.1, 5)])
    subsets = [("math", 0.5, 4), ("law", 1.0, 2)]
    _write_run(tmp_path, "mmlu_pro", "20261001_000000", [_metric("acc", 0.6667, 6, subsets=subsets)])
    run = _parse(tmp_path, ["mmlu_pro"])
    assert run.results[0].metrics[0].value == 0.6667
    assert run.extensions["evalscope"]["mmlu_pro"]["categories"] == {
        "math": {"score": 0.5, "num": 4},
        "law": {"score": 1.0, "num": 2},
    }


def test_parse_same_name_metrics_are_qualified_and_primary_first(tmp_path):
    metrics = [
        _metric("acc", 0.5, 4, aggregation="pass_at_k"),
        _metric("acc", 0.4, 4, aggregation="mean"),
        _metric("latency", 3.0, 4, direction="lower_is_better"),
    ]
    primary = {"name": "acc", "aggregation": "mean", "dimensions": {}}
    _write_run(tmp_path, "t", "20261001_000000", metrics, primary=primary)
    names = [(m.name, m.value, m.higher_is_better) for m in _parse(tmp_path, ["t"]).results[0].metrics]
    assert names == [("acc:mean", 0.4, True), ("acc:pass_at_k", 0.5, True), ("latency", 3.0, False)]
    ext = _parse(tmp_path, ["t"]).extensions["evalscope"]["t"]
    assert ext["primary_metric"] == "acc:mean" and ext["primary_metric"] in ext["aggregations"]


def test_parse_an_unavailable_primary_metric_is_not_replaced(tmp_path):
    metrics = [_metric("tokens", 120.0, 4), _metric("acc", 0.5, 4)]
    reason = "no metric is marked primary"
    _write_run(tmp_path, "t", "20261001_000000", metrics, reason=reason)
    res = _parse(tmp_path, ["t"])
    (task,) = res.results
    assert [m.name for m in task.metrics] == ["tokens", "acc"]  # report order, none promoted
    ext = res.extensions["evalscope"]["t"]
    assert ext["primary_metric"] is None and ext["primary_metric_unavailable_reason"] == reason
    assert ext["categories"] == {} and task.n_samples == {"effective": 2}


def test_parse_two_tasks_do_not_mix(tmp_path):
    _write_run(tmp_path, "a", "20261001_000000", [_metric("accuracy", 0.1, 1)])
    _write_run(tmp_path, "b", "20261001_000000", [_metric("accuracy", 0.9, 1)])
    run = _parse(tmp_path, ["a", "b"])
    assert [(r.task, r.metrics[0].value) for r in run.results] == [("a", 0.1), ("b", 0.9)]
    # The raw pointer covers both tasks: the folder with each one's untouched report.
    raw = Path(run.raw_backend_output_ref)
    assert raw == tmp_path / "_raw" and sorted(p.name for p in raw.iterdir()) == ["a.json", "b.json"]


def test_parse_incomplete_run_is_flagged(tmp_path, capsys):
    summary = {"requested": 4, "succeeded": 3, "errored": 1, "incomplete": True}
    _write_run(tmp_path, "t", "20261001_000000", [_metric("accuracy", 1.0, 3)], summary=summary)
    run = _parse(tmp_path, ["t"])
    assert run.status == "completed" and run.extensions["evalscope"]["t"]["incomplete"] is True
    assert "incomplete" in capsys.readouterr().err


def test_parse_missing_and_malformed(tmp_path):
    run = _parse(tmp_path, ["t"])
    assert run.status == "failed" and "no evalscope report" in (run.error or "")
    out = _write_run(tmp_path, "t", "20261001_000000", [_metric("accuracy", 1.0, 1)])
    (out / "reports" / "M" / "t.json").write_text("{not json")
    assert "cannot read" in (_parse(tmp_path, ["t"]).error or "")
    (out / "reports" / "M" / "t.json").write_text(json.dumps({"metrics": []}))
    assert "no metrics" in (_parse(tmp_path, ["t"]).error or "")


def test_parse_a_missing_report_keeps_the_finished_tasks(tmp_path):
    _write_run(tmp_path, "a", "20261001_000000", [_metric("accuracy", 0.1, 1)])
    _write_run(tmp_path, "c", "20261001_000000", [_metric("accuracy", 0.3, 1)])
    run = _parse(tmp_path, ["a", "b", "c"])
    assert run.status == "failed" and "no evalscope report for 'b'" in (run.error or "")
    assert [r.task for r in run.results] == ["a", "c"]
    assert set(run.extensions["evalscope"]) == {"a", "c"}


def test_parse_use_cache_reads_the_cached_run(tmp_path):
    # The resumed run is older than another run of the same task; its own report must win.
    cached = _write_run(tmp_path, "t", "20260101_000000", [_metric("acc", 0.25, 4)])
    _write_run(tmp_path, "t", "20261001_000000", [_metric("acc", 0.75, 4)])
    r, wl = _request(tasks=["t"], args={"generation-config": GEN, "use-cache": str(cached)})
    run = EvalScopeBackend().parse_output(r, wl, tmp_path)
    assert run.results[0].metrics[0].value == 0.25
    assert run.extensions["evalscope"]["t"]["native_output_dir"] == str(cached)


def test_parse_use_cache_with_several_models_picks_the_requested_one(tmp_path):
    cached = _write_run(tmp_path, "t", "20260101_000000", [_metric("acc", 0.25, 4)], model="other")
    _write_run(tmp_path, "t", "20260101_000000", [_metric("acc", 0.75, 4)], model="M")
    r, wl = _request(tasks=["t"], args={"generation-config": GEN, "use-cache": str(cached)})
    run = EvalScopeBackend().parse_output(r, wl, tmp_path)
    assert run.results[0].metrics[0].value == 0.75


def test_parse_use_cache_with_no_matching_model_fails_instead_of_guessing(tmp_path):
    cached = _write_run(tmp_path, "t", "20260101_000000", [_metric("acc", 0.25, 4)], model="a")
    _write_run(tmp_path, "t", "20260101_000000", [_metric("acc", 0.75, 4)], model="b")
    r, wl = _request(tasks=["t"], args={"generation-config": GEN, "use-cache": str(cached)})
    run = EvalScopeBackend().parse_output(r, wl, tmp_path)
    assert run.status == "failed" and "cannot tell which" in (run.error or "")


def test_parse_use_cache_finds_the_report_under_evalscope_s_name_for_the_model(tmp_path):
    # EvalScope files Qwen/Qwen3-0.6B's report under Qwen3-0.6B; the name comes from the task
    # config the resumed run wrote, so the served id's slash does not hide it.
    cached = _write_run(
        tmp_path, "t", "20260101_000000", [_metric("acc", 0.25, 4)], model="Model-B", served="Other/Model-B"
    )
    _write_run(
        tmp_path, "t", "20260101_000000", [_metric("acc", 0.75, 4)], model="Qwen3-0.6B", served="Qwen/Qwen3-0.6B"
    )
    service = {"engine": {"type": "api", "url": URL, "id": "Qwen/Qwen3-0.6B"}}
    r, wl = _request(service, tasks=["t"], args={"generation-config": GEN, "use-cache": str(cached)})
    run = EvalScopeBackend().parse_output(r, wl, tmp_path)
    assert run.status == "completed" and run.results[0].metrics[0].value == 0.75


def test_parse_use_cache_last_written_by_another_model_fails_instead_of_guessing(tmp_path):
    cached = _write_run(tmp_path, "t", "20260101_000000", [_metric("acc", 0.25, 4)], model="M")
    _write_run(tmp_path, "t", "20260101_000000", [_metric("acc", 0.75, 4)], model="other")
    r, wl = _request(tasks=["t"], args={"generation-config": GEN, "use-cache": str(cached)})
    run = EvalScopeBackend().parse_output(r, wl, tmp_path)
    assert run.status == "failed" and "cannot tell which" in (run.error or "")
