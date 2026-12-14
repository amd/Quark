#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from quark.experimental.torch.quant_perf.llm import usage_adapters
from quark.experimental.torch.quant_perf.llm.usage_adapters import (
    anthropic_usage,
    claude_usage,
    collect_geak_usage,
    collect_session_usage,
    run_claude,
)


def _usage(output_tokens=5, **extra):
    return {
        "input_tokens": 2,
        "cache_read_input_tokens": 10,
        "cache_creation_input_tokens": 30,
        "output_tokens": output_tokens,
        **extra,
    }


def _assistant(message_id, output_tokens, stop_reason=None, session_key="sessionId", session="s1"):
    message = {"id": message_id, "model": "claude-opus-4-8", "usage": _usage(output_tokens), "stop_reason": stop_reason}
    message["content"] = [{"type": "text", "text": "secret output"}]
    return {"type": "assistant", session_key: session, "message": message}


def test_anthropic_usage_normalizes_inclusive_totals_and_ttl_sources() -> None:
    record = anthropic_usage(_usage(), "claude-haiku-4-5", "msg_1", cache_ttl="5m")
    assert record["usage_id"] == "anthropic:message:msg_1"
    assert record["kind"] == "request" and record["complete"] is True
    assert record["tokens"] == {
        "input_tokens": 42,
        "output_tokens": 5,
        "total_tokens": 47,
        "input_uncached_tokens": 2,
        "cache_read_tokens": 10,
        "cache_write_tokens": 30,
        "cache_write_5m_tokens": 30,
        "cache_write_1h_tokens": 0,
        "reasoning_tokens": None,
    }
    assert record["usage_raw"] == _usage()
    assert record["unpriced_charges"] == []
    charged = anthropic_usage(_usage(server_tool_use={"web_search_requests": 1}), "m", "charged")
    assert charged["unpriced_charges"]

    split = {"ephemeral_5m_input_tokens": 10, "ephemeral_1h_input_tokens": 20}
    native = anthropic_usage(SimpleNamespace(**_usage(cache_creation=split)), "m", "msg_2")
    assert (native["tokens"]["cache_write_5m_tokens"], native["tokens"]["cache_write_1h_tokens"]) == (10, 20)

    unknown = anthropic_usage(_usage(), "m", "msg_3")["tokens"]
    assert unknown["cache_write_5m_tokens"] is None and unknown["cache_write_1h_tokens"] is None
    missing = anthropic_usage({"input_tokens": 1, "output_tokens": 2}, "m", "msg_4")["tokens"]
    assert missing["input_tokens"] is None and missing["total_tokens"] is None and missing["output_tokens"] == 2
    assert anthropic_usage(None, "m", "msg_5") is None
    reasoning = anthropic_usage(_usage(output_tokens_details={"thinking_tokens": 3}), "m", "msg_6")
    assert reasoning["tokens"]["reasoning_tokens"] == 3 and reasoning["tokens"]["output_tokens"] == 5


def test_claude_usage_reads_stream_sdk_and_summary_shapes_without_content() -> None:
    partial, final = (
        claude_usage(_assistant("msg_a", 3, session_key="session_id"))[0],
        claude_usage(_assistant("msg_a", 90, "end_turn", session_key="session_id"))[0],
    )
    assert partial["usage_id"] == final["usage_id"] == "anthropic:message:msg_a"
    assert (partial["complete"], final["complete"]) == (False, True)
    assert final["native_session_id"] == "s1" and "secret" not in json.dumps(final)

    sdk = SimpleNamespace(
        content=[], model="claude-opus-4-8", usage=_usage(), message_id="msg_b", stop_reason="tool_use"
    )
    assert claude_usage(sdk)[0]["usage_id"] == "anthropic:message:msg_b"
    assert claude_usage(SimpleNamespace(content=[], model="m", usage=None, message_id="msg_c")) == []

    model_usage = {
        "claude-opus-4-8": {
            "inputTokens": 4,
            "outputTokens": 6,
            "cacheReadInputTokens": 8,
            "cacheCreationInputTokens": 2,
            "costUSD": 1.5,
        },
    }
    result = SimpleNamespace(
        subtype="success", session_id="s2", usage=_usage(), model_usage=model_usage, total_cost_usd=1.5
    )
    (summary,) = claude_usage(result)
    assert summary["kind"] == "summary" and summary["usage_id"] == "claude:session:s2:model:claude-opus-4-8"
    assert summary["tokens"]["input_tokens"] == 14 and summary["tokens"]["cache_write_5m_tokens"] is None
    assert summary["unpriced_charges"] == []
    assert summary["reported_cost"] == {"currency": "USD", "amount": 1.5}
    assert (
        claude_usage({"type": "result", "session_id": "s3", "modelUsage": model_usage})[0]["model"] == "claude-opus-4-8"
    )
    model_usage["claude-opus-4-8"]["webSearchRequests"] = 1
    assert claude_usage(result)[0]["unpriced_charges"] == ["Server tool charges"]
    legacy = {"provider": "anthropic", "usage_raw": {"webSearchRequests": 1}}
    assert usage_adapters.normalize_legacy_usage(legacy)["unpriced_charges"] == ["Server tool charges"]


def test_unknown_native_source_does_not_fall_back_to_another_runtime():
    records, warnings = usage_adapters.collect_native_usage({"kind": "unknown_runtime", "session_id": "s1"})
    assert records == [] and any("unknown_runtime" in warning for warning in warnings)


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + "{truncated\n", encoding="utf-8")


def _geak_home(tmp_path, eval_dir, status="completed"):
    home = tmp_path / "claude"
    session_dir = home / "projects" / "-kw" / "drv"
    _write_jsonl(home / "projects" / "-kw" / "drv.jsonl", [_assistant("msg_d", 7, "end_turn", session="drv")])
    agent = session_dir / "subagents" / "workflows" / "wf_1" / "agent-x.jsonl"
    _write_jsonl(agent, [_assistant("msg_e", 3, session="drv"), _assistant("msg_e", 40, "tool_use", session="drv")])
    (session_dir / "workflows").mkdir(parents=True)
    record = {"runId": "wf_1", "taskId": "task_1", "status": status, "args": {"eval_dir": eval_dir}}
    (session_dir / "workflows" / "wf_1.json").write_text(json.dumps(record), encoding="utf-8")
    # Another session that merely mentions the eval dir must never be attributed.
    _write_jsonl(home / "projects" / "-other" / "other.jsonl", [_assistant("msg_z", 9, "end_turn", session=eval_dir)])
    return home


@pytest.mark.parametrize("workflow_id", ["task_1", "wf_1", "background_task"])
def test_collect_geak_usage_reads_only_the_driver_session_and_dedups_flushes(
    tmp_path, monkeypatch, workflow_id
) -> None:
    eval_dir = str(tmp_path / "eval")
    home = _geak_home(tmp_path, eval_dir)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))
    mirror = tmp_path / "eval" / "llm_trace" / "projects" / "-kw" / "drv.jsonl"
    _write_jsonl(mirror, [_assistant("msg_d", 7, "end_turn", session="drv")])

    records, warnings = collect_geak_usage(eval_dir, session_id="drv", workflow_id=workflow_id, claude_homes=[home])
    by_id = {record["usage_id"]: record for record in records}
    assert sorted(by_id) == ["anthropic:message:msg_d", "anthropic:message:msg_e"]
    assert by_id["anthropic:message:msg_e"]["tokens"]["output_tokens"] == 40
    assert all(record["complete"] for record in records)
    assert any("unreadable" in warning for warning in warnings)
    assert not any("workflow completion" in warning for warning in warnings)
    source_ref = {"eval_dir": eval_dir, "session_id": "drv", "workflow_id": workflow_id}
    assert usage_adapters.collect_native_usage(source_ref) == (records, warnings)
    assert usage_adapters.collect_native_usage({"kind": "geak_session", **source_ref}) == (records, warnings)


def test_collect_geak_usage_reports_unverified_scope_instead_of_guessing(tmp_path) -> None:
    eval_dir = str(tmp_path / "eval")
    home = _geak_home(tmp_path, eval_dir, status="running")
    _, warnings = collect_geak_usage(eval_dir, session_id="drv", claude_homes=[home])
    assert any("wf_1" in warning and "running" in warning for warning in warnings)

    _, mismatch = collect_geak_usage(str(tmp_path / "elsewhere"), session_id="drv", claude_homes=[home])
    assert any("eval_dir" in warning for warning in mismatch)

    assert collect_geak_usage(eval_dir, session_id="", claude_homes=[home])[0] == []
    records, missing = collect_geak_usage(eval_dir, session_id="absent", claude_homes=[home])
    assert records == [] and any("absent" in warning for warning in missing)

    receipts = home / "projects" / "-kw" / "drv" / "workflows"
    other = {"runId": "wf_2", "status": "completed", "args": {"eval_dir": eval_dir}}
    (receipts / "wf_2.json").write_text(json.dumps(other))
    _, warnings = collect_geak_usage(eval_dir, session_id="drv", workflow_id="wf_2", claude_homes=[home])
    assert any("wf_1" in warning and "running" in warning for warning in warnings)

    other["args"]["eval_dir"] = str(tmp_path / "elsewhere")
    (receipts / "wf_2.json").write_text(json.dumps(other))
    _, warnings = collect_geak_usage(eval_dir, session_id="drv", workflow_id="wf_2", claude_homes=[home])
    assert any("eval_dir" in warning for warning in warnings)


def test_collect_geak_e2e_usage_finds_the_driver_session_by_its_receipt_or_launch_prompt(tmp_path, monkeypatch) -> None:
    eval_dir = str(tmp_path / "eval")
    home = _geak_home(tmp_path, eval_dir)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))
    # Sessions whose receipts are unreadable or name another run own nothing.
    stray = home / "projects" / "-e2e" / "stray" / "workflows"
    stray.mkdir(parents=True)
    (stray / "wf_3.json").write_text("{")
    elsewhere = {"runId": "wf_4", "status": "completed", "result": {"eval_dir": str(tmp_path / "elsewhere")}}
    (stray / "wf_4.json").write_text(json.dumps(elsewhere))
    (home / "projects" / "-e2e" / "unreadable.jsonl").mkdir()

    records, warnings = usage_adapters.collect_geak_e2e_usage(f"{eval_dir}/")

    assert sorted(record["usage_id"] for record in records) == ["anthropic:message:msg_d", "anthropic:message:msg_e"]
    assert not any("workflow completion" in warning for warning in warnings)
    assert usage_adapters.collect_native_usage({"kind": "geak_e2e_session", "eval_dir": eval_dir}) == (
        records,
        warnings,
    )

    # A run that is still going, or stopped before its receipt, is found by the prompt that launched it.
    running = str(tmp_path / "running")
    launch = {"type": "user", "message": {"content": [{"type": "text", "text": json.dumps({"eval_dir": running})}]}}
    _write_jsonl(home / "projects" / "-e2e" / "run.jsonl", [launch, _assistant("msg_r", 4, "end_turn", session="run")])
    mention = json.dumps({"eval_dir": running})
    later = [{"type": "user", "message": {"content": "hello"}}, {"type": "user", "message": {"content": mention}}]
    _write_jsonl(
        home / "projects" / "-e2e" / "chat.jsonl", [*later, _assistant("msg_c", 2, "end_turn", session="chat")]
    )

    records, warnings = usage_adapters.collect_geak_e2e_usage(running)

    assert [record["usage_id"] for record in records] == ["anthropic:message:msg_r"]
    assert any("workflow completion is unverified" in warning for warning in warnings)
    records, warnings = usage_adapters.collect_geak_e2e_usage(str(tmp_path / "unclaimed"), claude_homes=[home])
    assert records == [] and any("no GEAK driver session" in warning for warning in warnings)


def test_collect_session_usage_completes_a_plain_session_without_workflow_records(tmp_path, monkeypatch) -> None:
    home = tmp_path / "claude"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))
    _write_jsonl(home / "projects" / "-repo" / "cli.jsonl", [_assistant("msg_p", 2, session="cli")])
    agent = home / "projects" / "-repo" / "cli" / "subagents" / "agent-t.jsonl"
    _write_jsonl(agent, [_assistant("msg_p", 50, "end_turn", session="cli"), _assistant("msg_q", 4, "end_turn")])
    records, warnings = collect_session_usage("cli", claude_homes=[home])
    assert {record["usage_id"]: record["tokens"]["output_tokens"] for record in records} == {
        "anthropic:message:msg_p": 50,
        "anthropic:message:msg_q": 4,
    }
    assert not any("workflow" in warning for warning in warnings)
    assert collect_session_usage("", claude_homes=[home])[0] == []
    assert usage_adapters.collect_native_usage({"session_id": "cli"}) == (records, warnings)
    assert usage_adapters.collect_native_usage({"kind": "claude_session", "session_id": "cli"}) == (records, warnings)


_FAKE_CLAUDE = """
import json, sys, time
print(json.dumps({"type": "system", "session_id": "s"}), flush=True)
print("not json", flush=True)
print(json.dumps({"type": "assistant", "session_id": "s", "message": {"id": "msg_f", "model": "m",
      "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 2}}}), flush=True)
print("stderr line", file=sys.stderr, flush=True)
time.sleep(float(sys.argv[1]))
print(json.dumps({"type": "result", "result": "{}"}), flush=True)
"""


def test_run_claude_observes_usage_while_streaming_and_keeps_output(tmp_path) -> None:
    script = tmp_path / "fake_claude.py"
    script.write_text(_FAKE_CLAUDE, encoding="utf-8")
    seen = []

    def observe(event):
        seen.append(event)
        raise RuntimeError("ledger unavailable")  # accounting errors never stop the task

    result = run_claude([sys.executable, str(script), "0"], timeout=30, env=None, cwd=str(tmp_path), observe=observe)
    assert result.returncode == 0 and '"type": "result"' in result.stdout and "not json" in result.stdout
    assert result.stderr == "stderr line\n"
    assert [event["type"] for event in seen] == ["system", "assistant", "result"]

    seen.clear()
    with pytest.raises(subprocess.TimeoutExpired) as raised:
        run_claude([sys.executable, str(script), "30"], timeout=2, env=None, cwd=str(tmp_path), observe=seen.append)
    assert "msg_f" in raised.value.stdout and raised.value.stderr == "stderr line\n"
    assert [event["type"] for event in seen] == ["system", "assistant"]


def test_task_progress_is_not_llm_usage_and_invalid_counts_stay_unknown():
    assert claude_usage(SimpleNamespace(usage={"total_tokens": 25, "tool_uses": 3})) == []
    record = anthropic_usage({"input_tokens": True, "output_tokens": "12", "cache_read_input_tokens": -1}, "m", "id")
    assert record["tokens"]["input_tokens"] is None
    assert record["tokens"]["output_tokens"] is None


def test_cli_exception_preserves_original_process_cleanup(monkeypatch):
    process = SimpleNamespace(stdout=[], stderr=[], returncode=0, killed=False)
    waits = []

    def wait(timeout=None):
        waits.append(timeout)
        if len(waits) == 1:
            raise KeyboardInterrupt

    process.wait = wait
    process.kill = lambda: setattr(process, "killed", True)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    with pytest.raises(KeyboardInterrupt):
        run_claude(["fake"], timeout=10, env=None, cwd=None, observe=lambda _: None)
    assert process.killed
