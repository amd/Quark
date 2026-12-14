# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Adapter translation: build_invocation emits the right native argv, and the
backend-native knobs in ``args`` reach each backend in its own vocabulary.

These are dry (no subprocess, no model): they assert *what we generate*, not what
the backend scores."""

from __future__ import annotations

import json
import re

import pytest

from quark_eval.backend import BackendAdapter, Capabilities, Invocation, Phase
from quark_eval.backends.echo import EchoBackend
from quark_eval.backends.lmeval import LmEvalBackend
from quark_eval.backends.nemo import NemoBackend
from quark_eval.config import EvalRequest
from quark_eval.host import Host
from quark_eval.registry import BackendRegistry


def test_adapter_missing_a_method_cannot_be_instantiated():
    class Partial(BackendAdapter):
        layers = frozenset()

        def pins(self, request, wl):
            return {}

        name = "partial"

        def capabilities(self):
            return Capabilities(creates_containers=False)

    with pytest.raises(TypeError, match="build_invocation"):
        Partial()


def test_register_extensions_defaults_to_a_no_op():
    inv = Invocation(phases=[Phase(argv=["x"])])
    assert EchoBackend().register_extensions(None, inv) is inv


def test_registry_rejects_a_class_that_is_not_an_adapter():
    reg = BackendRegistry()
    reg._extra["bogus"] = object
    package = BackendRegistry.__module__.rpartition(".")[0]  # quark_eval, or quark.eval when mounted
    with pytest.raises(TypeError, match=f"must subclass {re.escape(package)}.backend.BackendAdapter"):
        reg.resolve("bogus")


def test_builtin_backends_are_adapters():
    reg = BackendRegistry()
    for name in ("echo", "lm-eval", "nemo", "bfcl"):
        assert isinstance(reg.resolve(name), BackendAdapter)


def _one(backend, service, wl, engine_type="api"):
    r = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": engine_type, **service}}},
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": backend, "service": "m", **wl}],
        }
    )
    return r, r.workloads[0]


def _argv(adapter, r, wl, tmp_path):
    inv = adapter.build_invocation(r, wl, tmp_path)
    return " ".join(inv.phases[0].argv)


def test_lmeval_in_process_args(tmp_path):
    r, wl = _one(
        "lm-eval",
        {"model": "/models/qwen"},
        {
            "tasks": ["hellaswag"],
            "args": {
                "limit": 5,
                "num_fewshot": 2,
                "apply_chat_template": True,
                "gen_kwargs": {"temperature": 0.0, "max_gen_toks": 16},
            },
        },
        engine_type="pytorch",
    )
    argv = _argv(LmEvalBackend(), r, wl, tmp_path)
    assert "--model hf --model_args pretrained=/models/qwen --tasks" in argv
    assert "--device" not in argv  # lm-eval's default: the GPU when there is one
    assert "--limit 5" in argv  # native knob folded from args
    assert "--num_fewshot 2" in argv
    assert "--apply_chat_template" in argv
    assert '--gen_kwargs {"temperature": 0.0, "max_gen_toks": 16}' in argv


def test_lmeval_without_a_service_runs_the_default_model_in_process(tmp_path):
    r = EvalRequest.model_validate(
        {"workloads": [{"runtime": {"kind": "subprocess"}, "backend": "lm-eval", "tasks": ["t"]}]}
    )
    argv = _argv(LmEvalBackend(), r, r.workloads[0], tmp_path)
    assert "--model hf --model_args pretrained=EleutherAI/pythia-14m,dtype=float32" in argv
    assert "--device cpu" in argv  # the demo model runs on CPU


def test_lmeval_load_options_feed_model_args_and_the_workload_wins(tmp_path):
    engine = {"model": "/m", "load_options": {"dtype": "bfloat16", "trust_remote_code": True}}
    args = {"model_args": {"trust_remote_code": False}, "device": "cuda"}
    r, wl = _one("lm-eval", engine, {"tasks": ["t"], "args": args}, engine_type="pytorch")
    argv = _argv(LmEvalBackend(), r, wl, tmp_path)
    assert "--model_args pretrained=/m,dtype=bfloat16,trust_remote_code=False" in argv
    assert "--device cuda" in argv and "--device cpu" not in argv


def test_lmeval_served_when_url_present(tmp_path):
    r, wl = _one("lm-eval", {"url": "http://h/v1", "id": "M"}, {"tasks": ["t"], "args": {}})
    argv = _argv(LmEvalBackend(), r, wl, tmp_path)
    assert "--model local-completions" in argv
    assert "base_url=http://h/v1/completions" in argv and "model=M" in argv


@pytest.mark.parametrize(
    ("url", "model", "base_url"),
    [
        ("http://h/v1", "local-completions", "http://h/v1/completions"),
        ("http://h/v1/", "local-chat-completions", "http://h/v1/chat/completions"),
        ("http://h/v1", "openai-chat-completions", "http://h/v1/chat/completions"),
        ("http://h/v1/chat/completions", "local-completions", "http://h/v1/chat/completions"),  # as given
        ("http://h/custom", "my-plugin-model", "http://h/custom"),  # a model with no known route
    ],
)
def test_lmeval_posts_to_its_models_route_under_a_base_url(tmp_path, url, model, base_url):
    r, wl = _one("lm-eval", {"url": url, "id": "M"}, {"tasks": ["t"], "args": {"model": model}})
    assert f"--model_args base_url={base_url},model=M" in _argv(LmEvalBackend(), r, wl, tmp_path)


def test_lmeval_model_type_is_the_endpoints_source(tmp_path):
    r, wl = _one("lm-eval", {"url": "http://h/v1", "id": "M", "source": "local-chat-completions"}, {"tasks": ["t"]})
    argv = _argv(LmEvalBackend(), r, wl, tmp_path)
    assert "--model local-chat-completions" in argv and "base_url=http://h/v1/chat/completions" in argv


def test_lmeval_sends_the_api_key_through_its_environment(tmp_path):
    r, wl = _one("lm-eval", {"url": "http://h/v1", "id": "M", "api_key": "sk-secret"}, {"tasks": ["t"]})
    inv = LmEvalBackend().build_invocation(r, wl, tmp_path)
    assert inv.phases[0].env["OPENAI_API_KEY"] == "sk-secret"
    assert "sk-secret" not in " ".join(inv.phases[0].argv)
    r, wl = _one("lm-eval", {"url": "http://h/v1", "id": "M"}, {"tasks": ["t"]})
    assert "OPENAI_API_KEY" not in LmEvalBackend().build_invocation(r, wl, tmp_path).phases[0].env


@pytest.mark.parametrize(("limit", "cpus", "serial"), [(None, 128, False), (61, 61, False), (61, 72, True)])
def test_lmeval_bootstraps_serially_where_a_pool_of_one_process_per_cpu_would_deadlock(
    tmp_path, monkeypatch, limit, cpus, serial
):
    # lm-eval's bootstrap opens a pool of os.cpu_count() processes; Windows runs at most 61.
    monkeypatch.setattr(type(Host.current()), "max_pool_processes", limit)
    monkeypatch.setattr("os.cpu_count", lambda: cpus)
    r, wl = _one("lm-eval", {"url": "http://h/v1", "id": "M"}, {"tasks": ["t"]})
    env = LmEvalBackend().build_invocation(r, wl, tmp_path).phases[0].env
    assert ("DISABLE_MULTIPROC" in env) is serial


def test_the_host_names_its_process_pool_limit():
    limit = Host.current().max_pool_processes
    assert limit is None or 1 <= limit <= 61


def test_each_workload_runs_where_its_own_service_says(tmp_path):
    # F8: a served service for one backend and an in-process one for lm-eval, side by side.
    r = EvalRequest.model_validate(
        {
            "services": {
                "served": {"engine": {"type": "api", "url": "http://h/v1", "id": "M"}},
                "local": {"engine": {"type": "pytorch", "model": "/m"}},
            },
            "workloads": [
                {"runtime": {"kind": "subprocess"}, "backend": "nemo", "service": "served", "tasks": ["gsm8k"]},
                {"runtime": {"kind": "subprocess"}, "backend": "lm-eval", "service": "local", "tasks": ["t"]},
            ],
        }
    )
    nemo = NemoBackend().build_invocation(r, r.workloads[0], tmp_path).phases[0]
    assert "url: http://h/v1/chat/completions" in next(iter(nemo.generated_files.values()))
    assert "--model hf --model_args pretrained=/m" in _argv(LmEvalBackend(), r, r.workloads[1], tmp_path)


def test_capabilities_are_the_url_and_the_containers():
    # The universal, enforced requirements: a served endpoint, and labels on the backend's containers.
    for adapter, needs in [(EchoBackend(), False), (LmEvalBackend(), False), (NemoBackend(), True)]:
        caps = adapter.capabilities()
        assert isinstance(caps, Capabilities)
        assert caps.needs_url is needs
        assert not caps.creates_containers and not caps.honors_container_labels
        assert list(Capabilities.__dataclass_fields__) == ["creates_containers", "needs_url", "honors_container_labels"]


def test_every_backend_says_whether_it_creates_containers():
    # No default: a backend that started containers without saying so would leave them unlabelled.
    with pytest.raises(TypeError, match="creates_containers"):
        Capabilities(needs_url=True)  # type: ignore[call-arg]
    reg = BackendRegistry()
    caps = {name: reg.resolve(name).capabilities() for name in reg.available()}
    assert all(isinstance(c.creates_containers, bool) for c in caps.values())
    # The built-in ones that start containers; none carries containers.labels yet (QUARK-1930).
    assert {name for name, c in caps.items() if c.creates_containers} == {"harbor", "pier", "swe-bench"}
    assert not any(c.honors_container_labels for c in caps.values())


def test_echo_build_invocation_is_single_phase(tmp_path):
    r, wl = _one("echo", {"url": "http://h/v1"}, {"tasks": ["a", "b"]})
    inv = EchoBackend().build_invocation(r, wl, tmp_path)
    assert len(inv.phases) == 1
    assert wl.tasks == ["a", "b"]


def test_lmeval_args_map_one_to_one_onto_lm_eval_flags(tmp_path):
    args = {
        "batch_size": 1,
        "log_samples": True,
        "write_out": False,
        "seed": None,
        "metadata": {"max_seq_lengths": [4096]},
        "confirm_run_unsafe_code": True,
        "plugins": ["pkg.a", "pkg.b"],
        "gen_kwargs": {"until": ["\nclass", "\ndef"], "max_gen_toks": 2048},
    }
    r, wl = _one("lm-eval", {"url": "http://h/v1/completions", "id": "M"}, {"tasks": ["humaneval"], "args": args})
    inv = LmEvalBackend().build_invocation(r, wl, tmp_path)
    argv = " ".join(inv.phases[0].argv)
    assert "--batch_size 1" in argv and "--log_samples" in argv
    assert "--plugins pkg.a pkg.b" in argv  # an nargs="+" flag: one flag, several values
    r, wl = _one("lm-eval", {"url": "http://h/v1/completions", "id": "M"}, {"tasks": ["t"], "args": {"plugins": []}})
    assert "--plugins" not in LmEvalBackend().build_invocation(r, wl, tmp_path).phases[0].argv  # nargs="+" needs one
    assert "--write_out" not in argv and "--seed" not in argv  # false / null → omitted
    assert '--metadata {"max_seq_lengths": [4096]}' in argv
    assert '--gen_kwargs {"until": ["\\nclass", "\\ndef"], "max_gen_toks": 2048}' in argv
    assert "--confirm_run_unsafe_code" in argv
    assert "HF_ALLOW_CODE_EVAL" not in inv.phases[0].env  # the user sets it in workloads[].runtime.env


def test_lmeval_adapter_args_are_consumed_not_forwarded(tmp_path):
    margs = {"model": "local-chat-completions", "model_args": {"num_concurrent": 8}}
    r, wl = _one("lm-eval", {"url": "http://h/v1/chat/completions", "id": "M"}, {"tasks": ["t"], "args": margs})
    argv = _argv(LmEvalBackend(), r, wl, tmp_path)
    assert argv.count("--model ") == 1 and "--model local-chat-completions" in argv
    assert "--model_args base_url=http://h/v1/chat/completions,model=M,num_concurrent=8" in argv


@pytest.mark.parametrize("key", ["tasks", "output_path", "config"])
def test_lmeval_refuses_what_quark_eval_owns(tmp_path, key):
    r, wl = _one("lm-eval", {"url": "http://h/v1"}, {"tasks": ["t"], "args": {key: "x"}})
    with pytest.raises(ValueError, match=f"'{key}' is"):
        LmEvalBackend().build_invocation(r, wl, tmp_path)


@pytest.mark.parametrize(("value", "rendered"), [(True, "true"), (False, "false")])
def test_lmeval_fewshot_as_multiturn_false_reaches_lm_eval(tmp_path, value, rendered):
    # Auto-enabled with apply_chat_template, so false must be passed, not dropped.
    args = {"apply_chat_template": True, "fewshot_as_multiturn": value}
    r, wl = _one("lm-eval", {"url": "http://h/v1"}, {"tasks": ["t"], "args": args})
    assert f"--apply_chat_template --fewshot_as_multiturn {rendered}" in _argv(LmEvalBackend(), r, wl, tmp_path)


def test_lmeval_typed_values_keep_lm_eval_types(tmp_path):
    args = {"apply_chat_template": "chatml", "limit": 0.5, "batch_size": "auto:4", "cache_requests": "refresh"}
    r, wl = _one("lm-eval", {"url": "http://h/v1"}, {"tasks": ["t"], "args": args})
    argv = _argv(LmEvalBackend(), r, wl, tmp_path)
    assert "--apply_chat_template chatml --limit 0.5" in argv
    assert "--batch_size auto:4" in argv and "--cache_requests refresh" in argv
    for bad in ({"num_fewshot": "5"}, {"limit": True}, {"cache_requests": "sometimes"}):
        r, wl = _one("lm-eval", {"url": "http://h/v1"}, {"tasks": ["t"], "args": bad})
        with pytest.raises(ValueError, match=f"args.{next(iter(bad))}"):
            LmEvalBackend().build_invocation(r, wl, tmp_path)


def test_lmeval_model_args_written_by_the_user_win_over_the_service(tmp_path):
    margs = {"model_args": {"model": "alias", "num_concurrent": 32}}
    r, wl = _one("lm-eval", {"url": "http://h/v1/completions", "id": "M"}, {"tasks": ["t"], "args": margs})
    argv = _argv(LmEvalBackend(), r, wl, tmp_path)
    assert "--model_args base_url=http://h/v1/completions,model=alias,num_concurrent=32" in argv


def test_lmeval_keeps_numeric_stderrs_and_drops_its_na(tmp_path):
    # With a single sample (limit: 1) lm-eval cannot estimate a stderr and writes "N/A".
    results = {
        "results": {
            "gsm8k": {"alias": "gsm8k", "acc,none": 0.5, "acc_stderr,none": "N/A", "f1,none": 1, "f1_stderr,none": 0.25}
        },
        "n-samples": {"gsm8k": {"original": 1319, "effective": 1}},
    }
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "results_1.json").write_text(json.dumps(results))
    r, wl = _one("lm-eval", {"url": "http://h/v1", "id": "M"}, {"tasks": ["gsm8k"]})
    [task] = LmEvalBackend().parse_output(r, wl, tmp_path).results
    assert [(m.name, m.value, m.stderr) for m in task.metrics] == [("acc", 0.5, None), ("f1", 1.0, 0.25)]
    assert task.n_samples == {"original": 1319, "effective": 1}
