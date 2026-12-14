#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for direct PTQ artifact validation."""

import asyncio
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quark.experimental.torch.quant_perf.quantize.direct_ptq import (
    _build_ptq_prompt,
    check_quant_artifacts,
    run_ptq,
)
from quark.experimental.torch.quant_perf.session.spec import Spec, StageError

from .quant_artifact_fixtures import (
    write_minimal_safetensors,
)


def test_success_when_safetensors_and_config_present(tmp_path):
    write_minimal_safetensors(tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text("{}")
    result = check_quant_artifacts(str(tmp_path))
    assert result["status"] == "success"
    assert result["has_safetensors"] and result["has_config"]


def test_empty_safetensors_is_not_a_valid_checkpoint(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"")
    (tmp_path / "config.json").write_text("{}")

    result = check_quant_artifacts(str(tmp_path))

    assert result["status"] == "failed"
    assert "invalid_safetensors" in result["errors"]


@pytest.mark.parametrize(
    ("directory_exists", "has_safetensors", "has_config"),
    [
        (True, True, False),
        (True, False, True),
        (True, False, False),
        (False, False, False),
    ],
)
def test_failed_artifact_combinations(
    tmp_path,
    directory_exists,
    has_safetensors,
    has_config,
):
    target = tmp_path / "checkpoint"
    if directory_exists:
        target.mkdir()
    if has_safetensors:
        (target / "model.safetensors").write_bytes(b"")
    if has_config:
        (target / "config.json").write_text("{}")

    result = check_quant_artifacts(str(target))

    assert result["status"] == "failed"
    assert result["has_safetensors"] is has_safetensors
    assert result["has_config"] is has_config


def test_ptq_prompt_keeps_runtime_intent_and_adds_advisory_knowledge(tmp_path):
    from quark.experimental.torch.quant_perf.session.spec import Spec

    spec = Spec(
        model_dir="/models/source",
        base_model="/models/source",
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=1024,
        osl=1024,
        quant_strategy="use MXFP4 for routed experts",
        session_dir=str(tmp_path),
    )

    prompt = _build_ptq_prompt(
        spec,
        str(tmp_path),
        knowledge_text="## Retrieved knowledge\n- advisory recipe",
    )

    assert "use MXFP4 for routed experts" in prompt
    assert "## Retrieved knowledge" in prompt
    assert "advisory recipe" in prompt
    assert "verifiers remain authoritative" in prompt
    assert "Do not launch quantization in the background" in prompt
    assert "wait for its foreground process to exit" in prompt
    assert "quark-cli torch-llm-ptq" in prompt
    assert "--skip_evaluation" in prompt
    assert "quantize_quark.py" not in prompt


def test_run_ptq_reports_missing_agent_sdk(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", None)
    spec = Spec(
        model_dir="/models/source",
        base_model="/models/source",
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=128,
        osl=128,
        quant_strategy="FP8",
        session_dir=str(tmp_path),
    )

    with pytest.raises(StageError, match="Quant-Perf optional dependencies") as caught:
        asyncio.run(run_ptq(spec, spec.session_dir, quark_root=str(tmp_path)))

    assert caught.value.code == "missing_agent_sdk"


# The recipe form of the command, as the quark-torch-ptq skill writes it for a Llama model, by what
# follows the recipe's flags; only recipe_cli and recipe_abbreviated may be published.
RECIPE_FORMS = {
    "recipe_cli": ["--no-evaluate", "--no-venv"],
    "recipe_abbreviated": ["--no-eval", "--no-v"],  # prefixes quark-cli accepts
    "recipe_evaluates": ["--no-venv"],
    "recipe_evaluates_last": ["--no-evaluate", "--evaluate", "--no-venv"],  # the last one counts
    "recipe_managed_env": ["--no-evaluate"],  # the recipe's own venv: a released Quark, not the session's
}


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "python_cli",
        "env_python_cli",
        *RECIPE_FORMS,
        "agent_error",
        "wrong_recipe",
        "missing_command",
    ],
)
def test_ptq_publishes_only_the_current_successful_attempt(tmp_path, monkeypatch, failure):
    from types import SimpleNamespace

    from .quant_artifact_fixtures import write_valid_quant_checkpoint

    source = tmp_path / "source"
    source.mkdir()
    (source / "tokenizer_config.json").write_text('{"pad_token":"original"}')
    spec = Spec(
        model_dir=str(source),
        base_model=str(source),
        framework="vllm",
        gpu_type="mi350x",
        gpu_arch="MI350X",
        isl=128,
        osl=128,
        quant_strategy="fp8",
        quantize_only=True,
        session_dir=str(tmp_path),
    )
    monkeypatch.setattr(
        "quark.experimental.torch.quant_perf.runtime.inference.get_backend",
        lambda *a: pytest.fail("inference requested"),
    )
    outputs = []

    async def query(prompt, **kwargs):
        line = next(x for x in prompt.splitlines() if x.startswith("- Output directory"))
        output = Path(line.split(": ", 1)[1])
        outputs.append(output)
        write_valid_quant_checkpoint(output)
        (output / "tokenizer_config.json").write_text('{"pad_token":"changed"}')
        quant_config = {"quant_method": "quark", "global_quant_config": {"weight": {"dtype": "fp8_e4m3"}}}
        (output / "config.json").write_text(json.dumps({"quantization_config": quant_config}))
        (tmp_path / "quant_plan.json").write_text(json.dumps({"global_scheme": "fp8"}))
        if failure != "missing_command":
            argv = ["quark-cli", "torch-llm-ptq", "--skip_evaluation"]
            if failure in RECIPE_FORMS:
                argv = ["quark-cli", "torch-llm-ptq", "llama", *RECIPE_FORMS[failure]]
            for flag, value in {
                "--quant_scheme": "int8" if failure == "wrong_recipe" else "fp8",
                "--model_dir": spec.model_dir,
                "--output_dir": str(output),
                "--dataset": "pileval",
                "--num_calib_data": "512",
                "--seq_len": "512",
            }.items():
                if failure in RECIPE_FORMS:
                    flag = flag.replace("_", "-")
                argv.extend([flag, value])
            if failure in ("python_cli", "env_python_cli"):
                argv.insert(0, "/venv/bin/python")
            if failure == "env_python_cli":
                argv[:0] = ["env", "PYTHONPATH=/worktree"]
            (tmp_path / "ptq_command.json").write_text(json.dumps({"argv": argv, "exit_code": 0}))
        yield SimpleNamespace(is_error=failure == "agent_error")

    monkeypatch.setitem(
        sys.modules, "claude_agent_sdk", SimpleNamespace(query=query, ClaudeAgentOptions=lambda **kw: kw)
    )
    monkeypatch.setattr(
        "quark.experimental.torch.quant_perf.quantize.direct_ptq.config.build_subprocess_env", lambda **_: {}
    )
    result = asyncio.run(run_ptq(spec, str(tmp_path), quark_root=str(tmp_path)))
    success = failure in (None, "python_cli", "env_python_cli", "recipe_cli", "recipe_abbreviated")
    assert result["status"] == ("success" if success else "failed")
    assert outputs[0] != Path(spec.quant_ckpt_dir)
    assert Path(spec.quant_ckpt_dir).exists() is success
    if success:
        assert (Path(spec.quant_ckpt_dir) / "tokenizer_config.json").read_bytes() == (
            source / "tokenizer_config.json"
        ).read_bytes()


def test_ptq_does_not_accept_or_overwrite_an_unowned_checkpoint(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from .quant_artifact_fixtures import write_valid_quant_checkpoint

    spec = Spec(
        model_dir="/model",
        base_model="/model",
        framework="atom",
        gpu_type="mi350x",
        gpu_arch="MI350X",
        isl=128,
        osl=128,
        quant_strategy="fp8",
        session_dir=str(tmp_path),
    )
    write_valid_quant_checkpoint(Path(spec.quant_ckpt_dir))

    async def query(**kwargs):
        if False:
            yield None

    monkeypatch.setitem(
        sys.modules, "claude_agent_sdk", SimpleNamespace(query=query, ClaudeAgentOptions=lambda **kw: kw)
    )
    with pytest.raises(StageError, match="already exists"):
        asyncio.run(run_ptq(spec, str(tmp_path), quark_root=str(tmp_path)))


def test_run_ptq_uses_isolated_quark_workspace_and_experience_kb(
    tmp_path,
    monkeypatch,
):
    captured = {}

    class ClaudeAgentOptions:
        def __init__(self, **kwargs):
            captured["options"] = kwargs

    async def query(**kwargs):
        captured["query"] = kwargs
        if False:
            yield None

    sdk = ModuleType("claude_agent_sdk")
    sdk.ClaudeAgentOptions = ClaudeAgentOptions
    sdk.query = query
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    monkeypatch.setattr(
        "quark.experimental.torch.quant_perf.quantize.direct_ptq.config.build_subprocess_env",
        lambda **_: {},
    )

    quark_workspace = tmp_path / "quark-worktree"
    quark_workspace.mkdir()
    spec = Spec(
        model_dir="/models/source",
        base_model="/models/source",
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=128,
        osl=128,
        quant_strategy="FP8",
        model_arch="qwen3",
        session_dir=str(tmp_path / "session"),
    )

    from quark.experimental.torch.quant_perf.knowledge.store import ExperienceStore

    with ExperienceStore(tmp_path / "experience.sqlite") as store:
        store.record_quantization_experience(
            record_id="session-1:accuracy:1",
            source_session_id="session-1",
            context_fingerprint="fingerprint",
            model_arch="qwen3",
            framework="vllm",
            gpu_type="mi355x",
            outcome="passed",
            verification_status="verified",
            payload={
                "candidate": {"mlp": "fp8"},
                "real_accuracy_gap": 0.0,
            },
        )
        asyncio.run(
            run_ptq(
                spec,
                spec.session_dir,
                experience_store=store,
                state={},
                quark_root=str(quark_workspace),
            )
        )

    assert captured["options"]["cwd"] == str(quark_workspace)
    assert captured["options"]["env"]["QUARK_ROOT"] == str(quark_workspace)
    assert captured["options"]["env"]["PYTHONPATH"].split(":")[0] == str(quark_workspace)
    audit = (Path(spec.session_dir) / "knowledge" / "query_audit.jsonl").read_text()
    assert "experience.quantization." in audit


@pytest.mark.parametrize("abort", [False, True])
def test_ptq_saves_native_usage_before_sdk_exit(tmp_path, monkeypatch, abort):
    import json
    from types import SimpleNamespace

    from quark.experimental.torch.quant_perf.llm.usage import summarize_usage

    home = tmp_path / "claude"
    driver = home / "projects" / "project" / "native-session.jsonl"
    driver.parent.mkdir(parents=True)
    message = {
        "type": "assistant",
        "session_id": "native-session",
        "message": {
            "id": "native-message",
            "model": "actual-model",
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 2,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
        },
    }
    driver.write_text(json.dumps(message) + "\n")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))
    session = tmp_path / "session"

    async def query(**kwargs):
        yield SimpleNamespace(
            session_id="native-session",
            usage=message["message"]["usage"],
            message_id="native-message",
            model="actual-model",
            stop_reason="end_turn",
        )
        assert summarize_usage(session)["total"]["total_tokens"]["known_subtotal"] == 12
        if abort:
            raise RuntimeError("SDK disconnected")
        yield SimpleNamespace(type="result", session_id="native-session")

    monkeypatch.setitem(
        sys.modules, "claude_agent_sdk", SimpleNamespace(query=query, ClaudeAgentOptions=lambda **kwargs: kwargs)
    )
    monkeypatch.setattr(
        "quark.experimental.torch.quant_perf.quantize.direct_ptq.config.build_subprocess_env", lambda **_: {}
    )
    spec = Spec(
        model_dir="/model",
        base_model="/model",
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=128,
        osl=128,
        quant_strategy="FP8",
        session_dir=str(session),
    )
    if abort:
        with pytest.raises(RuntimeError, match="disconnected"):
            asyncio.run(run_ptq(spec, str(session), quark_root=str(tmp_path)))
    else:
        asyncio.run(run_ptq(spec, str(session), quark_root=str(tmp_path)))
    result = summarize_usage(session)
    assert result["total"]["total_tokens"] == {"known_subtotal": 12, "complete_total": None if abort else 12}
    assert result["usage"][0]["model"] == "actual-model"


def test_ptq_settings_are_read_as_quark_cli_reads_them():
    """A repeated flag counts once, the last; a prefix counts as the flag; a left-out flag takes its default."""
    from quark.experimental.torch.quant_perf.quantize.direct_ptq import _ptq_settings

    recipe = ["llama", "--model-dir", "m", "--output-dir", "o", "--quant-scheme", "fp8"]
    assert _ptq_settings([*recipe, "--trust", "--no-venv"])["trust_remote_code"] is True
    defaults = _ptq_settings(recipe)
    assert (defaults["evaluate"], defaults["trust_remote_code"], defaults["no_venv"]) == (True, False, False)
    assert (defaults["dataset"], defaults["num_calib_data"], defaults["seq_len"]) == ("pileval", "512", "512")
    last = _ptq_settings(
        [*recipe, "--trust-remote-code", "--no-trust-remote-code", "--seq-len", "64", "--seq-len", "128"]
    )
    assert last["trust_remote_code"] is False and last["seq_len"] == "128"
    flat = _ptq_settings(["--model_dir", "m", "--quant_scheme", "fp8", "--skip_evaluation"])
    assert (flat["recipe"], flat["evaluate"], flat["trust_remote_code"], flat["output_dir"]) == (
        None,
        False,
        True,
        "exported_model",
    )
    with pytest.raises(ValueError, match="do not parse"):
        _ptq_settings(["no-such-recipe", "--model-dir", "m"])
