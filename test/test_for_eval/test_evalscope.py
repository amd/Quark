# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""EvalScope backend: the argv it generates, its input checks, and parse_output against
reports in EvalScope's own on-disk format. No network, GPU, model or EvalScope install."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from quark_eval.backends.evalscope import EvalScopeBackend, EvalScopeSandbox
from quark_eval.config import EvalRequest
from quark_eval.registry import BackendRegistry

URL = "http://localhost:8000/v1"


def _request(service=None, **wl):
    service = {"engine": {"type": "api", "url": URL, "id": "M"}} if service is None else service
    r = EvalRequest.model_validate(
        {
            "services": {"m": service},
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "evalscope", "service": "m", **wl}],
        }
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


# A run that needed no sandbox: EvalScope's own log, whatever else it says, holds none of the lines
# the backend reads it for (see test_a_run_whose_sandbox_...).
PLAIN_LOG = "2026-10-01 00:00:00 - evalscope - INFO: Benchmark finished.\n"


def _write_run(
    root: Path,
    task: str,
    stamp: str,
    metrics,
    *,
    primary=None,
    summary=None,
    model="M",
    served=None,
    reason=None,
    log=PLAIN_LOG,
):
    # `model` is the report dir name EvalScope gives the model; `served` the --model it ran with;
    # `log` the text of its logs/eval_log.log (None: EvalScope wrote none).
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
    if log is not None:
        (out / "logs").mkdir(exist_ok=True)
        (out / "logs" / "eval_log.log").write_text(log, encoding="utf-8")
    return out


SANDBOXED = {"enabled": True, "engine": "docker"}
"""The args.sandbox of a workload that grades code in EvalScope's sandbox: the runs whose log is checked."""


def _parse(tmp_path, tasks, sandbox=None):
    args = {"generation-config": GEN, **({"sandbox": sandbox} if sandbox else {})}
    r, wl = _request(tasks=tasks, args=args)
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


# --- GPQA Diamond, AIME26, MMLU-Pro and SciCode-Verified ----------------------------------

ROOT = Path(__file__).parent.parent
# What each example sets: task, repeats, max_tokens, temperature.
BENCHMARK_EXAMPLES = {
    "gpqa_diamond": ("gpqa_diamond", "8", 200000, 1.0),
    "aime26": ("aime26", "16", 200000, 1.0),
    "mmlu_pro": ("mmlu_pro", "1", 200000, 1.0),
    "scicode_verified": ("scicode_verified", "8", 200000, 0.0),
}


def _example_argv(name, tmp_path):
    request = EvalRequest.model_validate(yaml.safe_load((ROOT / "examples" / f"evalscope_{name}.yaml").read_text()))
    (wl,) = request.workloads
    EvalScopeBackend().check(wl, request.service_for(wl))
    return wl, EvalScopeBackend().build_invocation(request, wl, tmp_path).phases[-1].argv  # after any Docker check


@pytest.mark.parametrize("name", BENCHMARK_EXAMPLES)
def test_the_benchmark_examples_carry_the_team_protocol(name, tmp_path):
    task, repeats, max_tokens, temperature = BENCHMARK_EXAMPLES[name]
    _, argv = _example_argv(name, tmp_path)
    assert argv[argv.index("--datasets") + 1] == task
    assert (argv[argv.index("--repeats") + 1] if "--repeats" in argv else None) == repeats
    sampling = json.loads(argv[argv.index("--generation-config") + 1])
    # a reasoning model needs a long budget and request timeout; an empty sampling would make EvalScope greedy
    assert (
        sampling["max_tokens"] == max_tokens and sampling["temperature"] == temperature and sampling["stream"] is True
    )


def test_the_scicode_verified_example_runs_the_validated_recipe_in_docker_sandboxes(tmp_path):
    wl, argv = _example_argv("scicode_verified", tmp_path)
    assert argv[argv.index("--dataset-hub") + 1] == "huggingface"
    assert json.loads(argv[argv.index("--dataset-args") + 1]) == {
        "scicode_verified": {
            "extra_params": {"provide_background": True, "prompt_mode": "official", "grading_envs": "or"}
        }
    }
    # EvalScope grades only with its sandbox on, which the example sets as args.sandbox
    assert not wl.extra_args
    assert json.loads(argv[argv.index("--sandbox") + 1]) == {
        "enabled": True,
        "engine": "docker",
        "pool_size": 128,
        "default_config": {"network_enabled": False},
    }


def test_sandbox_is_an_arg_and_reaches_evalscope_as_its_json(tmp_path):
    sandbox = {"enabled": True, "pool_size": 4, "default_config": {"network_enabled": False}}
    argv = (
        _inv(tmp_path, tasks=["scicode_verified"], args={"generation-config": GEN, "sandbox": sandbox}).phases[-1].argv
    )
    assert argv[-2] == "--sandbox" and json.loads(argv[-1]) == sandbox  # only the keys set: EvalScope's defaults hold


@pytest.mark.parametrize(
    "sandbox",
    [{"enabled": True, "image": "x"}, {"enabled": "yes"}, {"pool_size": 4.5}],
)
def test_a_sandbox_that_is_not_evalscope_s_is_refused(tmp_path, sandbox):
    with pytest.raises(ValueError, match="sandbox"):
        _inv(tmp_path, tasks=["scicode_verified"], args={"generation-config": GEN, "sandbox": sandbox})


@pytest.mark.parametrize(
    "token, message",
    [
        ("--sandbox", "set it as args.sandbox"),
        ("--sandbox={}", "set it as args.sandbox"),
        ("--use-sandbox", "deprecated in EvalScope for --sandbox: set args.sandbox"),
        ("--sandbox-type", "deprecated in EvalScope for --sandbox: set args.sandbox"),
        ("--sandbox-manager-config", "deprecated in EvalScope for --sandbox: set args.sandbox"),
    ],
)
def test_extra_args_cannot_turn_the_sandbox_on_behind_args(token, message):
    r, wl = _request(tasks=["scicode_verified"], args={"generation-config": GEN}, extra_args=[token, "{}"])
    with pytest.raises(ValueError, match=re.escape(message)):
        EvalScopeBackend().check(wl, r.service_for(wl))


def _parse_real_report(tmp_path, task, log=None, sandbox=None):
    """parse_output on the report of a real `evalscope eval` 1.15.0 run (see tests/fixtures), with
    the text of EvalScope's log for it (a run that needed no sandbox by default)."""
    out = tmp_path / "runs" / "20261119_131452"
    (out / "configs").mkdir(parents=True)
    (out / "logs").mkdir()
    (out / "logs" / "eval_log.log").write_text(PLAIN_LOG if log is None else log, encoding="utf-8")
    (out / "configs" / "task_config.yaml").write_text("evalscope_version: 1.15.0\n")
    (out / "reports" / "pythia-14m").mkdir(parents=True)
    shutil.copy(
        ROOT / "tests" / "fixtures" / f"evalscope_{task}_report.json", out / "reports" / "pythia-14m" / f"{task}.json"
    )
    return _parse(tmp_path, [task], sandbox)


@pytest.mark.parametrize(
    ("task", "n_samples", "score"),
    [("gpqa_diamond", 2, 0.0), ("aime26", 2, 0.0), ("mmlu_pro", 28, 0.0714)],
)
def test_parse_the_accuracy_benchmarks_of_a_real_run(tmp_path, task, n_samples, score):
    # Reports of `evalscope eval --datasets <task> --limit 2` against tools/tiny_openai_server.py (pythia-14m):
    # the answers are noise, so the scores say nothing; the format is what is real.
    run = _parse_real_report(tmp_path, task)
    assert run.status == "completed" and run.backend["version"] == "1.15.0"
    (res,) = run.results
    assert [(m.name, m.value, m.higher_is_better) for m in res.metrics] == [("accuracy", score, True)]
    assert res.n_samples == {"effective": n_samples}
    assert run.extensions["evalscope"][task]["primary_metric"] == "accuracy"


def test_parse_mmlu_pro_keeps_its_fourteen_subjects(tmp_path):
    run = _parse_real_report(tmp_path, "mmlu_pro")
    categories = run.extensions["evalscope"]["mmlu_pro"]["categories"]
    assert len(categories) == 14 and {"law", "computer science", "math"} <= set(categories)
    assert all(entry["num"] == 2 for entry in categories.values())


def test_parse_scicode_verified_reports_both_pass_rates_main_problem_first(tmp_path):
    # Report of `evalscope eval --datasets scicode_verified` (1.15.0 + modelscope/evalscope#1978) graded in the
    # real Docker sandbox: one problem (5) of pythia-14m's noise, every step failing. Both pass rates are
    # "identity" metrics (a ratio over all steps or problems), not means over samples.
    run = _parse_real_report(tmp_path, "scicode_verified")
    assert run.status == "completed"
    (res,) = run.results
    assert [m.name for m in res.metrics] == ["main_problem_pass_rate", "subproblem_pass_rate"]
    assert res.n_samples == {"effective": 1}
    ext = run.extensions["evalscope"]["scicode_verified"]
    assert ext["primary_metric"] == "main_problem_pass_rate"
    assert ext["aggregations"] == {"main_problem_pass_rate": "identity", "subproblem_pass_rate": "identity"}


# --- IFBench ------------------------------------------------------------------------------

IFBENCH_METRICS = ["prompt_level_loose", "prompt_level_strict", "inst_level_strict", "inst_level_loose"]


def test_the_ifbench_example_carries_the_team_protocol(tmp_path):
    request = EvalRequest.model_validate(yaml.safe_load((ROOT / "examples" / "evalscope_ifbench.yaml").read_text()))
    (wl,) = request.workloads
    EvalScopeBackend().check(wl, request.service_for(wl))
    argv = EvalScopeBackend().build_invocation(request, wl, tmp_path).phases[0].argv
    assert argv[argv.index("--datasets") + 1] == "ifbench"
    assert argv[argv.index("--repeats") + 1] == "5"
    assert argv[argv.index("--dataset-hub") + 1] == "huggingface"
    assert json.loads(argv[argv.index("--dataset-args") + 1]) == {"ifbench": {"primary_metric": "prompt_level_loose"}}
    sampling = json.loads(argv[argv.index("--generation-config") + 1])
    assert sampling["max_tokens"] == 200000 and sampling["timeout"] == 7200 and sampling["stream"] is True


def test_parse_ifbench_reports_all_four_metrics_primary_first(tmp_path):
    # Report written by `evalscope eval --datasets ifbench` (1.14.1) through quark-eval: Qwen3-0.6B served by
    # vLLM with its reasoning parser, 3 prompts x 2 repeats. Its constraints are all failed, so every score is 0.0.
    report_dir = tmp_path / "runs" / "20261111_192433" / "reports" / "Qwen3-0.6B"
    (tmp_path / "runs" / "20261111_192433" / "configs").mkdir(parents=True)
    (tmp_path / "runs" / "20261111_192433" / "configs" / "task_config.yaml").write_text("evalscope_version: 1.14.1\n")
    report_dir.mkdir(parents=True)
    shutil.copy(ROOT / "tests" / "fixtures" / "evalscope_ifbench_report.json", report_dir / "ifbench.json")
    run = _parse(tmp_path, ["ifbench"])
    assert run.status == "completed" and run.backend["version"] == "1.14.1"
    (res,) = run.results
    # the primary metric first, then the others in the report's order
    assert [m.name for m in res.metrics] == IFBENCH_METRICS
    assert res.n_samples == {"effective": 6}
    ext = run.extensions["evalscope"]["ifbench"]
    assert ext["primary_metric"] == "prompt_level_loose"
    # inst_level_* is a micro average over instructions; the report says so and quark-eval keeps it.
    assert ext["aggregations"] == {
        "prompt_level_strict": "mean",
        "inst_level_strict": "weighted_mean",
        "prompt_level_loose": "mean",
        "inst_level_loose": "weighted_mean",
    }


# EvalScope's own logs/eval_log.log of two real runs of `evalscope eval --datasets scicode_verified --limit 1
# --sandbox ...` (pythia-14m's noise against tools/tiny_openai_server.py's stand-in, problem 5), the same command
# with a reachable Docker and with DOCKER_HOST=unix:///nonexistent. Both exited 0 with a report of 0.0 scores.
HEALTHY_LOG = (ROOT / "tests" / "fixtures" / "evalscope_scicode_verified_eval_log.log").read_text(encoding="utf-8")
DOCKER_UNREACHABLE_LOG = (
    ROOT / "tests" / "fixtures" / "evalscope_scicode_verified_eval_log_docker_unreachable.log"
).read_text(encoding="utf-8")
NO_SANDBOX = "Code execution in sandbox failed: ValueError('Sandbox pool is empty, call initialize_pool first')"


def _no_verdict(step):
    """EvalScope's line for a graded step none of the grading environments ran."""
    return f"2026-11-19 17:49:15 - evalscope - INFO: Graded subproblem {step}: FAIL, per_env {{}}, seconds {{}}\n"


def test_the_healthy_fixture_has_a_verdict_per_environment():
    # `per_env {'2024': False, '2025': False}`: both grading environments ran, whatever the model wrote.
    assert "per_env {'2024': False, '2025': False}" in HEALTHY_LOG and NO_SANDBOX not in HEALTHY_LOG
    assert "per_env {}" not in HEALTHY_LOG


def _real_run(tmp_path, log):
    return _parse_real_report(tmp_path, "scicode_verified", log, SANDBOXED)


def test_the_real_report_of_a_healthy_sandbox_run_is_completed(tmp_path):
    run = _real_run(tmp_path, HEALTHY_LOG)
    assert run.status == "completed" and run.error is None and len(run.results) == 1


def test_a_run_whose_sandbox_never_ran_is_failed_with_evalscope_s_own_lines(tmp_path):
    # The reproduced silent failure: the report says succeeded 1, errored 0, scores 0.0; only the log tells.
    run = _real_run(tmp_path, DOCKER_UNREACHABLE_LOG)
    assert run.status == "failed"
    assert [m.value for m in run.results[0].metrics] == [0.0, 0.0]  # what was recorded is kept, not re-scored
    error = run.error or ""
    assert "did not grade every step" in error and "1 'Code execution in sandbox failed' and 1 graded step(s)" in error
    assert str(tmp_path / "runs" / "20261119_131452" / "logs" / "eval_log.log") in error
    assert "DOCKER_HOST" in error  # names the fix
    # The cause EvalScope logged, then its failure and the step it graded without a verdict, verbatim.
    quoted = [line for line in error.splitlines() if " - evalscope - " in line]
    in_the_log = DOCKER_UNREACHABLE_LOG.splitlines()
    assert [line for line in in_the_log if line in quoted] == quoted and len(quoted) == 3
    assert "Unable to query docker images: Error while fetching server API version" in quoted[0]
    assert NO_SANDBOX in quoted[1] and "Graded subproblem 5.1: FAIL, per_env {}" in quoted[2]


def test_a_partial_failure_is_failed_too(tmp_path):
    # Some steps graded, one not: lines of a real healthy run and of a real failing one in one log.
    log = HEALTHY_LOG + DOCKER_UNREACHABLE_LOG.split("Grading subproblem 5.1")[1].split("\n", 1)[1]
    run = _real_run(tmp_path, log)
    assert run.status == "failed" and "1 'Code execution in sandbox failed' and 1 graded step(s)" in (run.error or "")


def test_a_step_with_no_verdict_and_no_failure_line_is_failed(tmp_path):
    # A sandbox call that timed out logs no 'failed' line, but the step was not graded.
    run = _real_run(tmp_path, HEALTHY_LOG + _no_verdict("5.2"))
    assert run.status == "failed"
    assert "0 'Code execution in sandbox failed' and 1 graded step(s)" in (run.error or "")


def test_a_failure_line_alone_is_failed(tmp_path):
    # Any benchmark that runs code in EvalScope's sandbox logs it, whatever else it logs.
    log = f"2026-10-01 00:00:00 - evalscope - ERROR: {NO_SANDBOX}\n"
    run = _parse_real_report(tmp_path, "gpqa_diamond", log, SANDBOXED)
    assert run.status == "failed" and "1 'Code execution in sandbox failed' and 0 graded step(s)" in (run.error or "")


def test_the_error_quotes_only_the_last_evidence_lines(tmp_path):
    log = "".join(_no_verdict(f"5.{i}") for i in range(1, 8))
    error = _real_run(tmp_path, log).error or ""
    assert "7 graded step(s)" in error
    assert "Graded subproblem 5.4" not in error
    assert [line for line in error.splitlines() if "Graded subproblem" in line] == [
        _no_verdict(f"5.{i}").rstrip() for i in (5, 6, 7)
    ]


def test_a_missing_log_fails_the_run_instead_of_skipping_the_check(tmp_path):
    _write_run(tmp_path, "t", "20261001_000000", [_metric("accuracy", 1.0, 1)], log=None)
    run = _parse(tmp_path, ["t"], SANDBOXED)
    assert run.status == "failed"
    assert "cannot read evalscope's log" in (run.error or "") and "eval_log.log" in (run.error or "")
    assert [r.task for r in run.results] == ["t"]


def test_a_run_without_a_sandbox_is_not_checked(tmp_path):
    # Only a sandboxed run can have ungraded steps; a run that used none is not failed for its log.
    _write_run(tmp_path, "t", "20261001_000000", [_metric("accuracy", 1.0, 1)], log=None)
    assert _parse(tmp_path, ["t"]).status == "completed"
    log = f"2026-10-01 00:00:00 - evalscope - ERROR: {NO_SANDBOX}\n"
    assert _parse_real_report(tmp_path / "plain", "gpqa_diamond", log).status == "completed"


def test_one_log_holds_the_tasks_of_a_run_so_its_problem_is_reported_once(tmp_path):
    log = f"2026-10-01 00:00:00 - evalscope - ERROR: {NO_SANDBOX}\n"
    _write_run(tmp_path, "a", "20261001_000000", [_metric("accuracy", 0.1, 1)], log=log)
    _write_run(tmp_path, "b", "20261001_000000", [_metric("accuracy", 0.9, 1)], log=log)
    run = _parse(tmp_path, ["a", "b"], SANDBOXED)
    assert run.status == "failed" and (run.error or "").count("did not grade every step") == 1


def test_a_sandbox_problem_comes_with_the_other_errors_of_the_run(tmp_path):
    log = f"2026-10-01 00:00:00 - evalscope - ERROR: {NO_SANDBOX}\n"
    _write_run(tmp_path, "a", "20261001_000000", [_metric("accuracy", 0.1, 1)], log=log)
    run = _parse(tmp_path, ["a", "missing"], SANDBOXED)
    assert run.status == "failed"
    assert "no evalscope report for 'missing'" in (run.error or "") and "did not grade every step" in (run.error or "")


def test_a_resumed_run_is_checked_in_its_own_directory(tmp_path):
    cached = _write_run(tmp_path, "t", "20260101_000000", [_metric("acc", 0.25, 4)], log=DOCKER_UNREACHABLE_LOG)
    _write_run(tmp_path, "t", "20261001_000000", [_metric("acc", 0.75, 4)])  # newer, and clean
    resume = {"generation-config": GEN, "use-cache": str(cached), "rerun-review": True, "sandbox": SANDBOXED}
    r, wl = _request(tasks=["t"], args=resume)
    run = EvalScopeBackend().parse_output(r, wl, tmp_path)
    assert run.status == "failed" and str(cached / "logs" / "eval_log.log") in (run.error or "")


@pytest.mark.parametrize("rerun_review", [None, False])
def test_a_sandboxed_resume_must_grade_again(tmp_path, rerun_review):
    args = {"generation-config": GEN, "use-cache": "runs/20260101_000000", "sandbox": SANDBOXED}
    if rerun_review is not None:
        args["rerun-review"] = rerun_review
    with pytest.raises(ValueError, match="use-cache with the sandbox on needs rerun-review: true"):
        _inv(tmp_path, tasks=["scicode_verified"], args=args)


def test_a_resume_without_the_sandbox_keeps_its_grades(tmp_path):
    args = {"generation-config": GEN, "use-cache": "runs/20260101_000000", "sandbox": {"enabled": False}}
    argv = _inv(tmp_path, tasks=["gsm8k"], args=args).phases[-1].argv
    assert "--use-cache" in argv and "--rerun-review" not in argv


# What EvalScope recorded (reviews/<model>/scicode_verified_default.jsonl) for each step of a real run on a rootless
# Docker daemon (the CI runners'): its image build was refused, and the log says only `per_env {}`.
BUILD_REFUSED = (
    "An error occurred during code execution: 500 Server Error for http+docker://localhost/v1.56/build?"
    "t=scicode-verified-benchmark%3A551272f3a822745bf1078144&q=False&nocache=False&rm=True&forcerm=False&pull=False"
    '&dockerfile=Dockerfile: Internal Server Error ("failed to Lchown "Dockerfile" for UID 97746, GID 1000: '
    'lchownat Dockerfile: invalid argument")'
)


def _review_with(step, explanation):
    return json.dumps({"sample_score": {"score": {"metadata": {step: {"explanation": explanation, "per_env": {}}}}}})


def _reviews_dir(tmp_path):
    """Where EvalScope keeps a run's reviews, for the run `_real_run` writes."""
    reviews = tmp_path / "runs" / "20261119_131452" / "reviews" / "pythia-14m"
    reviews.mkdir(parents=True)
    return reviews


def test_the_error_relays_why_a_step_was_not_graded_from_the_run_s_reviews(tmp_path):
    (_reviews_dir(tmp_path) / "scicode_verified_default.jsonl").write_text(_review_with("5.1", BUILD_REFUSED) + "\n")
    error = _real_run(tmp_path, HEALTHY_LOG + _no_verdict("5.2")).error or ""
    assert "Graded subproblem 5.2" in error
    assert error.endswith(BUILD_REFUSED)  # decoded from the JSON, quotes and all, after the log's own lines


def test_the_error_has_no_explanation_when_the_reviews_hold_none(tmp_path):
    (_reviews_dir(tmp_path) / "scicode_verified_default.jsonl").write_text("{}\n")
    error = _real_run(tmp_path, HEALTHY_LOG + _no_verdict("5.2")).error or ""
    assert error.endswith(_no_verdict("5.2").rstrip())


def test_a_review_that_cannot_be_read_does_not_hide_the_log_s_evidence(tmp_path):
    reviews = _reviews_dir(tmp_path)
    (reviews / "a.jsonl").mkdir()  # sorts first and cannot be read as a file
    (reviews / "b.jsonl").write_text(_review_with("5.1", BUILD_REFUSED))
    error = _real_run(tmp_path, HEALTHY_LOG + _no_verdict("5.2")).error or ""
    assert error.endswith(BUILD_REFUSED) and "Graded subproblem 5.2" in error


# --- The Docker check before a sandboxed run --------------------------------------------------


@pytest.mark.parametrize(
    "sandbox, checked",
    [
        ({"enabled": True, "engine": "docker", "pool_size": 4}, True),
        ({"enabled": True}, True),  # Docker is EvalScope's default engine
        ({"enabled": True, "engine": "Docker"}, True),  # EvalScope reads the engine case-insensitively
        ({"enabled": False, "engine": "docker"}, False),
        ({"engine": "docker"}, False),  # off by EvalScope's default
        ({"enabled": True, "engine": "e2b"}, False),
        (None, False),
    ],
)
def test_a_docker_sandbox_is_checked_before_evalscope_runs(tmp_path, sandbox, checked):
    args = {"generation-config": GEN, **({"sandbox": sandbox} if sandbox else {})}
    inv = _inv(tmp_path, tasks=["scicode_verified"], args=args)
    main = inv.phases[-1]
    assert main.takes_extra_args and "eval" in main.argv
    assert len(inv.phases) == (2 if checked else 1)
    if checked:
        probe = inv.phases[0]
        assert probe.argv == [main.argv[0], "-c", EvalScopeSandbox.DOCKER_PROBE] and not probe.takes_extra_args


def test_a_remote_ms_enclave_server_gets_no_docker_check(tmp_path):
    # manager_config.base_url makes ms-enclave's manager factory pick its HTTP manager: the sandboxes run on that
    # server, and the machine running quark-eval needs no Docker (EvalScope's sandbox guide, "Use Self-Hosted Remote
    # Docker"). The log check after the run still applies.
    sandbox = {"enabled": True, "manager_config": {"base_url": "http://enclave.example:1234"}}
    inv = _inv(tmp_path, tasks=["scicode_verified"], args={"generation-config": GEN, "sandbox": sandbox})
    assert len(inv.phases) == 1 and inv.phases[0].takes_extra_args


def _fake_docker(tmp_path):
    """A stand-in for the docker SDK whose daemon does not answer, as ping() raises then."""
    (tmp_path / "docker.py").write_text(
        "class _Client:\n"
        "    def ping(self):\n"
        "        raise ConnectionError('Error while fetching server API version')\n"
        "def from_env():\n"
        "    return _Client()\n",
        encoding="utf-8",
    )
    return {**os.environ, "PYTHONPATH": str(tmp_path), "DOCKER_HOST": "unix:///nowhere.sock"}


def test_the_docker_check_fails_with_its_reason(tmp_path):
    env = _fake_docker(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-c", EvalScopeSandbox.DOCKER_PROBE], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 1
    assert "DOCKER_HOST=unix:///nowhere.sock" in proc.stderr
    assert "ConnectionError: Error while fetching server API version" in proc.stderr
    assert "nothing was sent to the model" in proc.stderr


def test_the_docker_check_fails_with_its_reason_without_the_docker_sdk(tmp_path):
    (tmp_path / "docker.py").write_text("raise ImportError('No module named docker')\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    proc = subprocess.run(
        [sys.executable, "-c", EvalScopeSandbox.DOCKER_PROBE], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 1 and "ImportError: No module named docker" in proc.stderr


# --- args.judge -------------------------------------------------------------------------------

JUDGE = {"strategy": "llm", "models": [{"model_id": "j", "api_url": "http://127.0.0.1:18300/v1"}]}


def _judged(tmp_path, judge, monkeypatch=None, **env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return _inv(tmp_path, tasks=["aa_lcr"], args={"generation-config": GEN, "judge": judge}).phases[-1]


def test_judge_is_an_arg_and_reaches_evalscope_as_its_json_with_no_key(tmp_path):
    # A model without api_key_env gets EMPTY: EvalScope would otherwise send it MODELSCOPE_SDK_TOKEN.
    phase = _judged(tmp_path, JUDGE)
    argv = phase.argv
    judge = json.loads(argv[argv.index("--judge") + 1])
    assert judge == {
        "strategy": "llm",
        "models": [{"model_id": "j", "api_url": "http://127.0.0.1:18300/v1", "api_key": "EMPTY"}],
    }
    assert "MODELSCOPE_SDK_TOKEN" not in phase.env


def test_a_judge_key_comes_from_the_variable_api_key_env_names_and_is_in_no_command_line(tmp_path, monkeypatch):
    model = {**JUDGE["models"][0], "api_key_env": "JUDGE_KEY"}
    phase = _judged(tmp_path, {**JUDGE, "models": [model]}, monkeypatch, JUDGE_KEY="sk-judge-secret")
    assert phase.env == {"MODELSCOPE_SDK_TOKEN": "sk-judge-secret"}  # EvalScope's judge reads it when the JSON has none
    assert not any("sk-judge-secret" in arg for arg in phase.argv)
    judge = json.loads(phase.argv[phase.argv.index("--judge") + 1])
    assert "api_key" not in judge["models"][0] and "api_key_env" not in judge["models"][0]


def test_a_judge_key_variable_that_is_not_set_stops_the_plan(tmp_path, monkeypatch):
    monkeypatch.delenv("JUDGE_KEY", raising=False)
    with pytest.raises(ValueError, match="api_key_env names JUDGE_KEY, which is not set"):
        _judged(tmp_path, {**JUDGE, "models": [{**JUDGE["models"][0], "api_key_env": "JUDGE_KEY"}]})


@pytest.mark.parametrize(
    ("judge", "match"),
    [
        ({"models": [{"model_id": "j", "api_key": "sk-x"}]}, "api_key.* is never written in the config"),
        (
            {"models": [{"model_id": "a", "api_key_env": "A_KEY"}, {"model_id": "b", "api_key_env": "B_KEY"}]},
            "EvalScope reads one judge key from the environment",
        ),
        ({"models": [{"model_id": "j", "transport": "x"}]}, "transport"),
        ({"models": [{"model_id": "j", "api_key_env": "LUNA_CRED"}]}, "'LUNA_CRED' is not named like a secret"),
    ],
    ids=["a key in the config", "two key variables", "not EvalScope's", "a key variable not named like a secret"],
)
def test_a_judge_evalscope_would_not_take_as_given_is_refused(tmp_path, judge, match):
    with pytest.raises(ValueError, match=match):
        _judged(tmp_path, judge)


@pytest.mark.parametrize(
    ("flag", "match"),
    [
        ("--judge", r"extra_args.*sets --judge.*args\.judge"),
        ("--judge-strategy", "set args.judge"),
        ("--judge-model-args", "set args.judge"),
    ],
)
def test_the_judge_in_extra_args_is_refused_naming_args_judge(tmp_path, flag, match):
    with pytest.raises(ValueError, match=match):
        r, w = _request(tasks=["aa_lcr"], args={"generation-config": GEN}, extra_args=[flag, "{}"])
        EvalScopeBackend().check(w, r.service_for(w))  # before any workload runs


# What EvalScope recorded (reviews/<model>/gsm8k_main.jsonl, strategy llm) for one answer of a real run against
# tools/tiny_openai_server.py: a judge that refused its key, one that was down, and one that answered. The tiny
# model's verdict does not parse (parse_error): the judge answered, and scoring that is EvalScope's.
JUDGE_REVIEWS = {
    name: (ROOT / "tests" / "fixtures" / f"evalscope_judge_review_{name}.jsonl").read_text(encoding="utf-8")
    for name in ("wrong_key", "unreachable", "judged")
}


def _judged_run(tmp_path, reviews, judge=JUDGE):
    out = _write_run(tmp_path, "gsm8k", "20261122_151700", [_metric("accuracy", 0.0, 1)], model="pythia-14m")
    for i, text in enumerate(reviews):
        (out / "reviews" / "pythia-14m" / f"gsm8k_{i}.jsonl").write_text(text, encoding="utf-8")
    r, wl = _request(tasks=["gsm8k"], args={"generation-config": GEN, "judge": judge})
    return EvalScopeBackend().parse_output(r, wl, tmp_path)


@pytest.mark.parametrize(
    ("review", "error"),
    [
        ("wrong_key", "AuthenticationError: Error code: 401"),
        ("unreachable", "APIConnectionError: Connection error."),
    ],
)
def test_a_judge_that_did_not_answer_fails_the_run_with_evalscope_s_error(tmp_path, review, error):
    run = _judged_run(tmp_path, [JUDGE_REVIEWS[review]])
    assert run.status == "failed"
    assert "evalscope's judge did not answer 1 of 1 judge request(s)" in (run.error or "")
    assert "'transport_error'" in (run.error or "") and error in (run.error or "")
    assert run.results  # the scores EvalScope reported are kept, beside why they cannot be trusted


def test_a_judge_that_answered_passes_even_when_its_verdict_does_not_parse(tmp_path):
    assert _judged_run(tmp_path, [JUDGE_REVIEWS["judged"]]).status == "completed"


def test_one_unanswered_judge_request_among_answered_ones_fails_the_run(tmp_path):
    run = _judged_run(tmp_path, [JUDGE_REVIEWS["judged"], JUDGE_REVIEWS["unreachable"]])
    assert run.status == "failed" and "did not answer 1 of 2 judge request(s)" in (run.error or "")


def test_a_run_without_args_judge_is_not_checked_for_judge_answers(tmp_path):
    out = _write_run(tmp_path, "gsm8k", "20261122_151700", [_metric("accuracy", 0.0, 1)], model="pythia-14m")
    (out / "reviews" / "pythia-14m" / "gsm8k_0.jsonl").write_text(JUDGE_REVIEWS["unreachable"], encoding="utf-8")
    assert _parse(tmp_path, ["gsm8k"]).status == "completed"  # its benchmark's own judging is EvalScope's


def test_a_review_that_cannot_be_read_fails_the_judged_run(tmp_path):
    run = _judged_run(tmp_path, ["{not json\n"])
    assert run.status == "failed" and "cannot read evalscope's review" in (run.error or "")
