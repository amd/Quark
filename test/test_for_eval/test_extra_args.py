# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""workloads[].extra_args: verbatim tokens for options args do not cover, appended to the
backend's main command with a warning."""

from __future__ import annotations

import warnings

import pytest

from quark_eval.backends.nemo import NemoBackend
from quark_eval.config import EvalRequest, Workload
from quark_eval.errors import ConfigError, UnvalidatedArgsWarning
from quark_eval.evaluator import Evaluator
from quark_eval.registry import BackendRegistry

_API = {"engine": {"type": "api", "url": "http://h/v1", "id": "Qwen/Qwen3-8B-FC"}}


def _request(tmp_path, *workloads, service=_API):
    return EvalRequest.model_validate(
        {"services": {"m": service}, "output_dir": str(tmp_path / "out"), "workloads": list(workloads)}
    )


def _dry_run(request):
    """The dry-run text, with the plan's warnings in it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnvalidatedArgsWarning)
        return str(Evaluator().plan(request))


def _argv_lines(err):
    return [line for line in err.splitlines() if "argv:" in line]


@pytest.mark.parametrize(
    ("backend", "token", "message"),
    [
        ("lm-eval", "--num_fewshot", "sets --num_fewshot: set it as args.num_fewshot, which quark-eval checks"),
        ("lm-eval", "--gen_kwargs={}", "sets --gen_kwargs: set it as args.gen_kwargs"),
        ("lm-eval", "--tasks", "sets --tasks, which is set by quark-eval"),
        ("lm-eval", "-f", "sets --num_fewshot: set it as args.num_fewshot"),
        ("lm-eval", "-f0", "sets --num_fewshot"),
        ("lm-eval", "-f=0", "sets --num_fewshot"),
        ("lm-eval", "-sf0", "sets --log_samples"),
        ("lm-eval", "--num_few", "sets --num_fewshot"),
        ("lm-eval", "--num_few=0", "sets --num_fewshot"),
        ("lm-eval", "-o", "sets --output_path, which is set by quark-eval"),
        ("lm-eval", "--output", "sets --output_path, which is set by quark-eval"),
        ("nemo", "--max-problems", "sets --max-problems: set it as args.max-problems"),
        ("nemo", "--submit", "sets --submit, which would run nemo outside quark-eval"),
        ("nemo", "-n3", "sets --repeats: set it as args.repeats"),
        ("nemo", "-vn3", "sets --verbose"),
        ("nemo", "-O", "sets --override: set it as args.override"),
        ("nemo", "-b", "sets --bench: set it as args.bench"),
        ("nemo", "-o", "sets --output-dir, which is set by quark-eval"),
        ("bfcl", "--num-threads=4", "sets --num-threads: set it as args.num-threads"),
        ("bfcl", "--result-dir", "sets --result-dir, which is set by quark-eval"),
        ("bfcl", "-o", "sets --allow-overwrite: set it as args.allow-overwrite"),
    ],
)
def test_extra_args_cannot_shadow_typed_or_owned_options(backend, token, message):
    adapter = BackendRegistry().resolve(backend)
    with pytest.raises(ValueError, match=message):
        adapter.check(
            Workload(runtime={"kind": "subprocess"}, backend=backend, tasks=["simple_python"], extra_args=[token, "x"]),
            None,
        )


@pytest.mark.parametrize(
    ("backend", "tokens"),
    [
        ("lm-eval", ["--brand_new_flag", "7", "-1"]),  # a negative number is a value, not a short form
        ("nemo", ["--max-prob", "3"]),  # click takes no abbreviations: nemo itself rejects it
        ("bfcl", ["--num-thr", "3"]),
        ("evalscope", ["--no-collect-perf", "--enable-prog"]),  # argparse prefix of an option args do not cover
    ],
)
def test_options_args_do_not_cover_pass_the_check(backend, tokens):
    adapter = BackendRegistry().resolve(backend)
    adapter.check(
        Workload(runtime={"kind": "subprocess"}, backend=backend, tasks=["simple_python"], extra_args=tokens), None
    )


def test_appended_in_order_to_the_lm_eval_command_with_a_warning(tmp_path):
    wl = {
        "runtime": {"kind": "subprocess"},
        "backend": "lm-eval",
        "tasks": ["t"],
        "args": {"limit": 2},
        "extra_args": ["--brand_new_flag", "7"],
    }
    err = _dry_run(_request(tmp_path, wl))
    [argv] = _argv_lines(err)
    assert argv.endswith("--limit 2 --brand_new_flag 7")
    assert "lm-eval: 2 extra_args passed to the backend UNVALIDATED:\n    --brand_new_flag 7" in err
    assert "lm-eval accepts or rejects them" in err


def test_nemo_gets_them_on_its_one_run_and_bfcl_on_generate_only(tmp_path, monkeypatch):
    monkeypatch.setattr(NemoBackend, "unsupported_hosts", {})  # the command, as it is where nel runs
    nemo = {
        "runtime": {"kind": "subprocess"},
        "backend": "nemo",
        "tasks": ["gsm8k", "mmlu"],
        "extra_args": ["--new-nemo-flag"],
    }
    bfcl = {
        "runtime": {"kind": "subprocess"},
        "backend": "bfcl",
        "tasks": ["simple_python"],
        "extra_args": ["--new-bfcl-flag"],
    }
    nemo_line, generate, evaluate = _argv_lines(_dry_run(_request(tmp_path, nemo, bfcl)))
    assert nemo_line.endswith("eval run nemo_eval.yaml --new-nemo-flag")
    assert generate.endswith("--new-bfcl-flag") and "--new-bfcl-flag" not in evaluate


def test_evalscope_gets_them_on_its_one_evalscope_eval_with_a_warning(tmp_path):
    wl = {
        "runtime": {"kind": "subprocess"},
        "backend": "evalscope",
        "tasks": ["gsm8k", "mmlu"],
        "args": {"limit": 2},
        "extra_args": ["--no-collect-perf"],
    }
    err = _dry_run(_request(tmp_path, wl))
    [argv] = _argv_lines(err)
    assert " eval --model " in argv and argv.endswith("--limit 2 --no-collect-perf")
    assert "evalscope: 1 extra_args passed to the backend UNVALIDATED:\n    --no-collect-perf" in err


def test_no_warning_without_extra_args(tmp_path):
    err = _dry_run(_request(tmp_path, {"runtime": {"kind": "subprocess"}, "backend": "lm-eval", "tasks": ["t"]}))
    assert "UNVALIDATED" not in err


def test_a_backend_without_a_main_command_rejects_them_before_anything_runs(tmp_path, caplog):
    good = {"runtime": {"kind": "subprocess"}, "backend": "lm-eval", "tasks": ["t"]}
    echo = {"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["t"], "extra_args": ["--x"]}
    with caplog.at_level("INFO", logger="quark_eval"), pytest.raises(ConfigError, match="'echo' takes no extra_args"):
        Evaluator().run(_request(tmp_path, good, echo))
    assert not (tmp_path / "out").exists()  # no workload ran
    assert "resolved plan" not in caplog.text  # nor was a plan announced


def test_the_warning_is_a_python_warning_on_the_plan_and_the_run(tmp_path):
    wl = {
        "runtime": {"kind": "subprocess"},
        "backend": "lm-eval",
        "tasks": ["t"],
        "extra_args": ["--brand_new_flag", "7"],
    }
    with pytest.warns(UnvalidatedArgsWarning, match="2 extra_args passed to the backend UNVALIDATED"):
        plan = Evaluator().plan(_request(tmp_path, wl))
    [warning] = plan.warnings
    assert isinstance(warning, UnvalidatedArgsWarning) and "--brand_new_flag 7" in str(warning)
