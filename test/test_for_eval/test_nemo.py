# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""nemo: config mode (NeMo's own config file, the default) and quick mode (args.bench)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from quark_eval.backends.nemo import NemoBackend
from quark_eval.config import EvalRequest, Workload
from quark_eval.extensions import ExtensionManifest
from quark_eval.orchestrator import RunOrchestrator


def _plan(registry, request):
    """``--dry-run``: the request checked and built, nothing run."""
    return RunOrchestrator(registry).plan(request)


def _run(registry, request):
    orchestrator = RunOrchestrator(registry)
    return orchestrator.run(orchestrator.plan(request))


def _one(wl, url="http://h/v1", api_key=None):
    engine = {"type": "api", "url": url, "id": "M", **({"api_key": api_key} if api_key else {})}
    r = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": engine}},
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "nemo", "service": "m", **wl}],
        }
    )
    return r, r.workloads[0]


def _phase(wl, tmp_path, **service):
    r, w = _one(wl, **service)
    inv = NemoBackend().build_invocation(r, w, tmp_path)
    assert len(inv.phases) == 1
    return inv, inv.phases[0]


def _config(phase, tmp_path):
    return yaml.safe_load(phase.generated_files[tmp_path / "nemo_eval.yaml"])


def _check(args, tasks=("gsm8k",)):
    NemoBackend().check(Workload(runtime={"kind": "subprocess"}, backend="nemo", tasks=list(tasks), args=args), None)


# ---- config mode -------------------------------------------------------------------


def test_config_mode_is_the_default_and_runs_every_task_once(tmp_path):
    inv, phase = _phase({"tasks": ["gsm8k", "mmlu"]}, tmp_path)
    assert phase.argv[2:] == ["nemo_evaluator.cli.main", "eval", "run", "nemo_eval.yaml"]
    assert phase.takes_extra_args
    config = _config(phase, tmp_path)
    assert config["services"] == {
        "model": {"type": "api", "url": "http://h/v1/chat/completions", "protocol": "chat_completions", "model": "M"}
    }
    assert config["benchmarks"] == [
        {"name": "gsm8k", "solver": {"type": "simple", "service": "model"}},
        {"name": "mmlu", "solver": {"type": "simple", "service": "model"}},
    ]
    assert config["output"] == {"dir": "."} and config["cluster"] == {"type": "local"}
    assert inv.env["NEL_INNER_EXECUTION"] == "1"


@pytest.mark.parametrize(
    ("url", "protocol"),
    [("http://h/v1/completions", "completions"), ("http://h/v1/responses", "responses")],
)
def test_the_route_sets_the_protocol(tmp_path, url, protocol):
    _, phase = _phase({"tasks": ["gsm8k"]}, tmp_path, url=url)
    assert _config(phase, tmp_path)["services"]["model"]["protocol"] == protocol


def test_nemo_sections_merge_into_the_config(tmp_path):
    args = {
        "services": {
            "model": {"generation": {"temperature": 0.6, "max_tokens": 512, "seed": 7}},
            "judge": {"type": "api", "url": "http://j/v1/chat/completions", "protocol": "chat_completions"},
        },
        "benchmarks": [
            {"name": "gsm8k", "max_problems": 20, "fewshot": 5, "solver": {"system_prompt": "Think."}},
        ],
        "sandboxes": {"box": {"type": "docker"}},
        "output": {"report": ["markdown", "json"]},
        "override": ["benchmarks.1.repeats=3", "benchmarks.0.timeout=60"],
        "resume": True,
        "verbose": True,
    }
    _, phase = _phase({"tasks": ["gsm8k", "mmlu"], "args": args}, tmp_path)
    config = _config(phase, tmp_path)
    model = config["services"]["model"]
    assert model["generation"] == {"temperature": 0.6, "max_tokens": 512, "seed": 7} and model["model"] == "M"
    assert config["services"]["judge"]["url"] == "http://j/v1/chat/completions"
    gsm8k, mmlu = config["benchmarks"]
    assert gsm8k["max_problems"] == 20 and gsm8k["fewshot"] == 5
    assert gsm8k["solver"] == {"type": "simple", "service": "model", "system_prompt": "Think."}
    assert mmlu == {"name": "mmlu", "solver": {"type": "simple", "service": "model"}}
    assert config["sandboxes"] == {"box": {"type": "docker"}}
    assert config["output"] == {"report": ["markdown", "json"], "dir": "."}
    assert phase.argv[-6:] == [
        "--override", "benchmarks.1.repeats=3", "--override", "benchmarks.0.timeout=60", "--resume", "--verbose",
    ]  # fmt: skip


def test_own_config_file_is_layered_with_the_endpoint(tmp_path):
    mine = tmp_path / "mine.yaml"
    mine.write_text("benchmarks: [{name: gsm8k, solver: {type: simple, service: model}}]\n")
    args = {"config_file": str(mine), "services": {"model": {"generation": {"temperature": 0.0}}}}
    _, phase = _phase({"tasks": ["gsm8k"], "args": args}, tmp_path)
    config = _config(phase, tmp_path)
    assert config["defaults"] == [{"_base_": str(mine.resolve())}, "_self_"]
    assert "benchmarks" not in config  # the file's own list stays
    assert config["services"]["model"]["url"] == "http://h/v1/chat/completions"
    assert config["services"]["model"]["generation"] == {"temperature": 0.0}
    assert config["output"] == {"dir": "."}
    assert not phase.links  # no conf/ next to mine.yaml


def test_own_config_file_server_and_cluster_fields_are_cleared(tmp_path):
    """NeMo deep-merges quark-eval's layer over the file, and null deletes a key: a vllm model
    service or a slurm cluster in the file must not leave fields the api service or the local
    cluster reject."""
    mine = tmp_path / "mine.yaml"
    mine.write_text("services: {model: {type: vllm, model: m, port: 9000}}\ncluster: {type: slurm}\n")
    _, phase = _phase({"tasks": ["gsm8k"], "args": {"config_file": str(mine)}}, tmp_path)
    config = _config(phase, tmp_path)
    model, cluster = config["services"]["model"], config["cluster"]
    assert model["type"] == "api" and "port" in model and model["port"] is None
    assert model["tensor_parallel_size"] is None and model["prefill"] is None
    assert cluster["type"] == "local" and cluster["node_pools"] is None and cluster["image"] is None
    assert "generation" not in model and "gpus" not in cluster  # what both types accept stays the file's


def test_own_config_file_keeps_its_conf_fragments(tmp_path):
    """NeMo finds a config's defaults: fragments in conf/ next to the file it runs, which is
    quark-eval's; so the user's conf/ is linked next to it."""
    (tmp_path / "user" / "conf" / "services").mkdir(parents=True)
    mine = tmp_path / "user" / "mine.yaml"
    mine.write_text("defaults: [services/custom, _self_]\n")
    workdir = tmp_path / "work"
    _, phase = _phase({"tasks": ["gsm8k"], "args": {"config_file": str(mine)}}, workdir)
    assert phase.links == {workdir / "conf": (tmp_path / "user" / "conf").resolve()}
    phase.stage()
    phase.stage()  # a second run replaces the link
    assert (workdir / "conf").resolve() == (tmp_path / "user" / "conf").resolve()
    assert (workdir / "conf" / "services").is_dir()


def test_a_dry_run_prints_the_link_without_making_it(tmp_path, monkeypatch):
    monkeypatch.setattr(NemoBackend, "unsupported_hosts", {})  # the command, as it is where nel runs
    (tmp_path / "user" / "conf").mkdir(parents=True)
    mine = tmp_path / "user" / "mine.yaml"
    mine.write_text("benchmarks: [{name: gsm8k, solver: {type: simple, service: model}}]\n")
    r, _ = _one({"tasks": ["gsm8k"], "args": {"config_file": str(mine)}})
    plan = _plan(None, r.model_copy(update={"output_dir": str(tmp_path / "out")}))
    workdir = tmp_path / "out" / "workloads" / "nemo"
    assert f"would link {workdir / 'conf'} -> {(tmp_path / 'user' / 'conf').resolve()}" in plan.commands()
    assert not (workdir / "conf").exists()


def test_an_oracle_solver_gets_no_service(tmp_path):
    args = {"benchmarks": [{"name": "gsm8k", "solver": {"type": "oracle"}}]}
    _, phase = _phase({"tasks": ["gsm8k", "mmlu"], "args": args}, tmp_path)
    gsm8k, mmlu = _config(phase, tmp_path)["benchmarks"]
    assert gsm8k["solver"] == {"type": "oracle"}
    assert mmlu["solver"] == {"type": "simple", "service": "model"}


def test_an_explicit_null_reaches_nemo(tmp_path):
    """NeMo's shuffle_seed defaults to 42; null keeps the dataset order. Unset stays unset."""
    args = {"benchmarks": [{"name": "gsm8k", "shuffle_seed": None}, {"name": "mmlu", "max_problems": 2}]}
    _, phase = _phase({"tasks": ["gsm8k", "mmlu"], "args": args}, tmp_path)
    gsm8k, mmlu = _config(phase, tmp_path)["benchmarks"]
    assert "shuffle_seed" in gsm8k and gsm8k["shuffle_seed"] is None
    assert "shuffle_seed" not in mmlu


def test_api_key_stays_in_the_environment(tmp_path):
    inv, phase = _phase({"tasks": ["gsm8k"]}, tmp_path, api_key="sk-secret")
    text = phase.generated_files[tmp_path / "nemo_eval.yaml"]
    assert "sk-secret" not in text and "sk-secret" not in " ".join(phase.argv)
    assert _config(phase, tmp_path)["services"]["model"]["api_key"] == "${QUARK_EVAL_NEMO_API_KEY}"
    assert inv.env["QUARK_EVAL_NEMO_API_KEY"] == "sk-secret"


@pytest.mark.parametrize(
    ("flag", "where"),
    [
        ("max-problems", "benchmarks\\[\\].max_problems"),
        ("repeats", "benchmarks\\[\\].repeats"),
        ("system-prompt", "benchmarks\\[\\].solver.system_prompt"),
        ("temperature", "services.model.generation.temperature"),
        ("max-tokens", "services.model.generation.max_tokens"),
    ],
)
def test_quick_flags_point_to_their_config_mode_place(flag, where):
    value = "x" if flag == "system-prompt" else 1
    with pytest.raises(
        ValueError, match=f"'{flag}' is a quick-mode option \\(set bench\\); in config mode use {where}"
    ):
        _check({flag: value})


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"benchmarks": [{"name": "mmlu"}]}, "benchmarks \\['mmlu'\\] are not in tasks"),
        ({"benchmarks": [{"name": "gsm8k"}, {"name": "gsm8k"}]}, "must be unique"),
        ({"benchmarks": [{"name": "gsm8k", "max_problem": 3}]}, "args.benchmarks\\[0\\].max_problem"),
        ({"benchmarks": [{"name": "gsm8k", "fewshot": "5"}]}, "args.benchmarks\\[0\\].fewshot"),
        ({"services": {"model": {"url": "http://x"}}}, "args.services.model: 'url' is set by quark-eval"),
        ({"services": {"model": {"generation": {"temperature": 3.0}}}}, "temperature"),
        ({"output": {"dir": "/elsewhere"}}, "args.output: 'dir' is set by quark-eval"),
        ({"config_file": "/does/not/exist.yaml"}, "does not exist"),
        ({"cluster": {"type": "slurm"}}, "nemo runs locally"),
    ],
)
def test_config_mode_errors(args, message):
    with pytest.raises(ValueError, match=message):
        _check(args)


def test_config_mode_needs_tasks():
    with pytest.raises(ValueError, match="set tasks to the NeMo benchmarks"):
        _check({}, tasks=())


def test_benchmarks_and_config_file_do_not_mix(tmp_path):
    mine = tmp_path / "mine.yaml"
    mine.write_text("{}\n")
    with pytest.raises(ValueError, match="cannot be combined with config_file"):
        _check({"config_file": str(mine), "benchmarks": [{"name": "gsm8k"}]})


# ---- quick mode --------------------------------------------------------------------


def test_bench_selects_quick_mode(tmp_path):
    args = {"bench": "gsm8k", "max-problems": 7, "temperature": 0.0, "max-tokens": 16, "repeats": 2}
    inv, phase = _phase({"tasks": ["gsm8k"], "args": args}, tmp_path, api_key="sk-secret")
    argv = " ".join(phase.argv[2:])
    assert argv == (
        "nemo_evaluator.cli.main eval run --model-url http://h/v1/chat/completions --model-id M -o . "
        "--bench gsm8k --repeats 2 --max-problems 7 --temperature 0.0 --max-tokens 16"
    )
    assert not phase.generated_files and phase.takes_extra_args
    assert "sk-secret" not in argv and inv.env["NEMO_API_KEY"] == "sk-secret"


def test_quick_mode_tasks_default_to_the_bench(tmp_path):
    _check({"bench": "gsm8k"}, tasks=())
    with pytest.raises(ValueError, match="set tasks to \\[gsm8k\\] or leave them out"):
        _check({"bench": "gsm8k"}, tasks=("mmlu",))


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"override": ["a=1"]}, "ignores --override with --bench"),
        ({"benchmarks": [{"name": "gsm8k"}]}, "config-mode settings; remove bench"),
        ({"services": {"model": {}}}, "config-mode settings; remove bench"),
    ],
)
def test_quick_mode_refuses_config_mode_settings(args, message):
    with pytest.raises(ValueError, match=message):
        _check({"bench": "gsm8k", **args})


# ---- extensions and output ---------------------------------------------------------


def _manifest(tmp_path):
    (tmp_path / "b.py").write_text("# @benchmark file\n")
    (tmp_path / "manifest.yaml").write_text(
        "extensions:\n"
        "  - {name: b, kind: benchmark, backends: [nemo], path: b.py}\n"
        "  - {name: s, kind: scorer, backends: [nemo], module: pkg.s, attr: s}\n"
    )
    return ExtensionManifest.load(tmp_path)


def test_a_custom_benchmark_runs_as_a_file_benchmark(tmp_path):
    manifest = _manifest(tmp_path)
    r, w = _one({"tasks": ["b", "gsm8k"]})
    inv = NemoBackend().register_extensions(manifest, NemoBackend().build_invocation(r, w, tmp_path))
    names = [b["name"] for b in _config(inv.phases[0], tmp_path)["benchmarks"]]
    assert names == [f"{(tmp_path / 'b.py').resolve()}:b", "gsm8k"]

    r, w = _one({"tasks": ["b"], "args": {"bench": "b"}})
    inv = NemoBackend().register_extensions(manifest, NemoBackend().build_invocation(r, w, tmp_path))
    argv = inv.phases[0].argv
    assert argv.count("--bench") == 1 and argv[argv.index("--bench") + 1] == f"{(tmp_path / 'b.py').resolve()}:b"


def test_a_custom_benchmark_cannot_run_from_a_config_file(tmp_path):
    _manifest(tmp_path)
    mine = tmp_path / "mine.yaml"
    mine.write_text("benchmarks: [{name: b, solver: {type: simple, service: model}}]\n")
    r, w = _one({"tasks": ["b"], "args": {"config_file": str(mine)}})
    r = r.model_copy(update={"ext": str(tmp_path)})
    with pytest.raises(ValueError, match=r"custom benchmarks \['b'\] cannot run from config_file"):
        NemoBackend().build_invocation(r, w, tmp_path / "work")
    r, w = _one({"tasks": ["gsm8k"], "args": {"config_file": str(mine)}})
    NemoBackend().build_invocation(r.model_copy(update={"ext": str(tmp_path)}), w, tmp_path / "work")


def _bundle(directory: Path, accuracy: float, name: str = "eval-20261028.json") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    data = {"benchmark": {"scores": {"accuracy": {"value": accuracy}}, "samples": 2}, "sdk_version": "0.4.0"}
    (directory / name).write_text(json.dumps(data))


def test_parse_output_finds_each_benchmark_in_the_one_run(tmp_path):
    _bundle(tmp_path / "gsm8k", 0.5)
    _bundle(tmp_path / "20261028T120000Z" / "mmlu", 0.25)  # under output.timestamped's run directory
    r, w = _one({"tasks": ["gsm8k", "mmlu"]})
    run = NemoBackend().parse_output(r, w, tmp_path)
    assert run.status == "completed"
    assert [(t.task, t.metrics[0].value) for t in run.results] == [("gsm8k", 0.5), ("mmlu", 0.25)]


def test_parse_output_matches_the_benchmark_directory_exactly(tmp_path):
    """NeMo names the directory after the environment, so a custom file benchmark <file>:b
    writes under b/; another task's directory ending in _b is not b's."""
    _bundle(tmp_path / "b", 0.5, "eval-20261028.json")
    _bundle(tmp_path / "other_b", 0.9, "eval-20261029.json")
    r, w = _one({"tasks": ["b"]})
    assert NemoBackend().parse_output(r, w, tmp_path).results[0].metrics[0].value == 0.5


def test_parse_output_in_quick_mode_uses_the_bench(tmp_path):
    _bundle(tmp_path / "gsm8k", 1.0)
    r, w = _one({"args": {"bench": "gsm8k"}})
    assert NemoBackend().parse_output(r, w, tmp_path).results[0].task == "gsm8k"
