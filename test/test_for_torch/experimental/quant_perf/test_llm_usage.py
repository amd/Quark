#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Accounting behavior without model calls or GPU execution."""

import json
import subprocess
import sys
from decimal import Decimal
from threading import Event

import pytest

from quark.experimental.torch.quant_perf.llm import usage as usage_module
from quark.experimental.torch.quant_perf.llm import usage_adapters


@pytest.fixture
def usage(tmp_path, monkeypatch):
    rates = tmp_path / "rates.json"
    rates.write_text(
        json.dumps(
            {
                "currency": "USD",
                "basis": "test rates",
                "source": "fixture",
                "aliases": {"other/example": "anthropic/example"},
                "models": {
                    "anthropic/example": {
                        "input_uncached_tokens": "2",
                        "output_tokens": "10",
                        "cache_read_tokens": "0.2",
                        "cache_write_5m_tokens": "2.5",
                        "cache_write_1h_tokens": "4",
                    }
                },
            }
        )
    )
    monkeypatch.setenv("QUARK_QUANT_PERF_LLM_PRICING_FILE", str(rates))
    return usage_module


def response(message_id="message-1", output=200, model="example", **extra):
    return {
        "usage_id": message_id,
        "kind": "request",
        "provider": "anthropic",
        "model": model,
        "complete": True,
        "tokens": {
            "input_tokens": 1000,
            "output_tokens": output,
            "total_tokens": 1000 + output,
            "input_uncached_tokens": 1000,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "cache_write_5m_tokens": 0,
            "cache_write_1h_tokens": 0,
        },
        "usage_raw": {"input_tokens": 1000, "output_tokens": output},
        **extra,
    }


def test_usage_imports_and_cli_help_without_posix_locks():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            'import sys; sys.modules["fcntl"] = None; '
            'from quark.experimental.torch.quant_perf.cli import main; main(["--help"])',
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_unavailable_lock_preserves_ledger(usage, tmp_path, monkeypatch):
    call = usage.Invocation(tmp_path, stage="decision", call_type="decision", source="api")
    call.observe(response())
    ledger = tmp_path / "llm_usage.jsonl"
    original = ledger.read_bytes()
    monkeypatch.setitem(sys.modules, "fcntl", None)
    assert not usage._append(tmp_path, {"kind": "run"})
    assert ledger.read_bytes() == original
    result = usage.summarize_usage(tmp_path)
    assert result["status"] == "unavailable" and result["warnings"]
    assert result["total"]["total_tokens"]["complete_total"] is None


@pytest.mark.parametrize("warnings", [None, "warning", {}, ["saved warning", 3]])
def test_invalid_warning_structure_keeps_known_usage(usage, tmp_path, warnings):
    call = usage.Invocation(tmp_path, stage="decision", call_type="decision", source="api")
    call.observe(response())
    usage._append(
        tmp_path, {**call.metadata, "kind": "invocation", "status": "error", "complete": True, "warnings": warnings}
    )
    result = usage.summarize_usage(tmp_path)
    assert result["status"] == "partial" and result["warnings"]
    assert result["total"]["total_tokens"] == {"known_subtotal": 1200, "complete_total": None}
    assert result["invocations"][0]["status"] == "error"
    assert not result["invocations"][0]["complete"]
    if isinstance(warnings, list):
        assert "saved warning" in result["warnings"]


@pytest.mark.parametrize(
    "damage", [{"kind": {}}, {"invocation_id": []}, {"source_ref": []}, {"tokens": []}, {"usage_raw": []}]
)
def test_invalid_saved_record_preserves_other_observations(usage, tmp_path, damage):
    call = usage.Invocation(tmp_path, stage="decision", call_type="decision", source="api")
    call.observe(response())
    call.finish("returned", complete=True)
    usage._append(tmp_path, {**call.metadata, **response("damaged"), **damage})
    result = usage.summarize_usage(tmp_path)
    assert result["status"] == "partial" and result["warnings"]
    assert result["total"]["total_tokens"] == {"known_subtotal": 1200, "complete_total": None}
    assert len(result["usage"]) == 1


def test_observation_without_invocation_keeps_known_usage(usage, tmp_path):
    usage._append(tmp_path, {**response(), "invocation_id": "missing-call"})
    result = usage.summarize_usage(tmp_path)
    assert result["status"] == "partial"
    assert result["total"]["total_tokens"] == {"known_subtotal": 1200, "complete_total": None}
    assert result["by_model"]["anthropic/example"]["total_tokens"] == result["total"]["total_tokens"]


@pytest.mark.parametrize("input_delta,output_delta", [(0, 0), (0, -100), (3030, 0), (0, 33)])
def test_response_updates_and_summary_do_not_double_count(usage, tmp_path, input_delta, output_delta):
    call = usage.Invocation(tmp_path, stage="repair", call_type="load_repair", source="sdk")
    call.observe(response(output=100, complete=False))
    call.observe(response())
    call.observe(response())
    summary = response("summary-1", kind="summary", model="alias", output=200 + output_delta)
    for field in ("input_uncached_tokens", "input_tokens", "total_tokens"):
        summary["tokens"][field] += input_delta
    summary["reported_cost"] = {"currency": "USD", "amount": "1.8098065"}
    call.observe(summary)
    call.observe(summary)
    call.finish("failed", complete=True)
    result = usage.summarize_usage(tmp_path)
    missing = input_delta > 0 or output_delta > 0
    assert result["total"]["request_count"] == (None if missing else 1)
    assert result["total"]["input_tokens"] == {"known_subtotal": 1000, "complete_total": None if missing else 1000}
    assert result["total"]["cost"]["USD"] == {"known_subtotal": "0.004", "complete_total": None if missing else "0.004"}
    assert result["by_stage"]["repair"] == result["total"]
    assert len(result["usage"]) == 1 and len(result["reported_costs"]) == 1
    assert bool(result["warnings"]) == missing


def test_interrupted_call_keeps_known_usage_and_real_retry(usage, tmp_path):
    interrupted = usage.Invocation(tmp_path, stage="ptq", call_type="ptq", source="sdk")
    interrupted.observe(response())
    retry = usage.Invocation(tmp_path, stage="ptq", call_type="ptq", source="sdk")
    retry.observe(response("message-2"))
    retry.finish("succeeded", complete=True)
    result = usage.summarize_usage(tmp_path)["total"]
    assert result["input_tokens"] == {"known_subtotal": 2000, "complete_total": None}
    assert result["cost"]["USD"] == {"known_subtotal": "0.008", "complete_total": None}


def test_unknown_prices_do_not_hide_complete_tokens(usage, tmp_path):
    call = usage.Invocation(tmp_path, stage="ptq", call_type="ptq", source="sdk")
    call.observe(response(model="unknown"))
    call.finish("succeeded", complete=True)
    result = usage.summarize_usage(tmp_path)
    assert result["total"]["total_tokens"]["complete_total"] == 1200
    assert result["total"]["cost"]["USD"]["complete_total"] is None
    assert any("unknown" in warning for warning in result["warnings"])


@pytest.mark.parametrize("data", [None, "unexpected", [1]])
def test_message_usage_survives_unrelated_data(usage, tmp_path, data):
    call = usage.Invocation(
        tmp_path, stage="repair", call_type="repair", source="cli", adapter=usage_adapters.CLAUDE_ADAPTER
    )
    call.observe_message(
        {
            "type": "assistant",
            "data": data,
            "message": {
                "id": "native",
                "model": "example",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 2},
            },
        }
    )
    assert usage.summarize_usage(tmp_path)["total"]["output_tokens"]["known_subtotal"] == 2


def test_report_is_repeatable_and_uses_original_rates(usage, tmp_path, monkeypatch):
    call = usage.Invocation(tmp_path, stage="decision", call_type="classification", source="api")
    call.observe(response())
    call.finish("succeeded", complete=True)
    first = usage.summarize_usage(tmp_path)
    ledger = (tmp_path / "llm_usage.jsonl").read_bytes()
    (tmp_path / "rates.json").write_text('{"currency":"USD","models":{}}')
    monkeypatch.delenv("QUARK_QUANT_PERF_LLM_PRICING_FILE")
    assert usage.summarize_usage(tmp_path) == first
    assert (tmp_path / "llm_usage.jsonl").read_bytes() == ledger


def test_zero_calls_legacy_and_not_sent_are_distinct(usage, tmp_path):
    assert usage.summarize_usage(tmp_path)["status"] == "unavailable"
    usage.initialize_usage(tmp_path)
    assert usage.summarize_usage(tmp_path)["total"]["total_tokens"]["complete_total"] == 0
    call = usage.Invocation(tmp_path, stage="decision", call_type="throttled", source="api")
    call.finish("not_sent", complete=True)
    assert usage.summarize_usage(tmp_path)["total"]["cost"]["USD"]["complete_total"] == "0"
    (tmp_path / "llm_calls.jsonl").write_text('{"call_type":"old_call"}\n')
    assert usage.summarize_usage(tmp_path)["total"]["total_tokens"]["complete_total"] is None


def test_truncated_tail_is_visible_and_new_records_survive(usage, tmp_path):
    usage.initialize_usage(tmp_path)
    with (tmp_path / "llm_usage.jsonl").open("a") as stream:
        stream.write('{"kind":')
    call = usage.Invocation(tmp_path, stage="repair", call_type="repair", source="sdk")
    call.observe(response())
    call.finish("succeeded", complete=True)
    result = usage.summarize_usage(tmp_path)
    assert result["total"]["input_tokens"]["known_subtotal"] == 1000
    assert result["total"]["input_tokens"]["complete_total"] is None
    assert any("invalid" in warning.lower() for warning in result["warnings"])


def test_incomplete_call_does_not_invalidate_other_stage(usage, tmp_path):
    failed = usage.Invocation(tmp_path, stage="repair", call_type="repair", source="sdk")
    failed.finish("failed", warnings=["missing native session"])
    success = usage.Invocation(tmp_path, stage="decision", call_type="decision", source="api")
    success.observe(response())
    success.finish("succeeded", complete=True)
    result = usage.summarize_usage(tmp_path)
    assert result["by_stage"]["decision"]["total_tokens"]["complete_total"] == 1200
    assert result["by_stage"]["repair"]["request_count"] is None


@pytest.mark.parametrize(
    "extra,unpriced",
    [
        ({"usage_raw": {"server_tool_use": {"web_search_requests": 1}}}, True),
        ({"usage_raw": {"server_tool_use": {"web_search_requests": 0}}}, False),
        ({"provider": "other", "unpriced_charges": ["image generation"]}, True),
        ({"unpriced_charges": None}, True),
        ({"unpriced_charges": [1]}, True),
        ({"unpriced_charges": [], "usage_raw": {"server_tool_use": {"web_search_requests": 1}}}, False),
    ],
)
def test_invalid_pricing_and_non_token_charges_are_explicit(usage, tmp_path, extra, unpriced):
    call = usage.Invocation(tmp_path, stage="decision", call_type="decision", source="api")
    call.observe(response(**extra))
    call.finish("succeeded", complete=True)
    ledger = (tmp_path / "llm_usage.jsonl").read_bytes()
    summary = usage.summarize_usage(tmp_path)
    saved_record = next(json.loads(line) for line in ledger.splitlines() if json.loads(line)["kind"] == "request")
    assert summary["usage"] == [saved_record]
    cost = summary["total"]["cost"]["USD"]
    assert cost == {"known_subtotal": "0.004", "complete_total": None if unpriced else "0.004"}
    assert (tmp_path / "llm_usage.jsonl").read_bytes() == ledger
    (tmp_path / "llm_pricing.json").write_text("[]")
    assert usage.summarize_usage(tmp_path)["total"]["total_tokens"]["complete_total"] == 1200


def test_resume_recovers_only_registered_session(usage, tmp_path, monkeypatch):
    home = tmp_path / "claude"
    driver = home / "projects" / "project" / "owned.jsonl"
    driver.parent.mkdir(parents=True)
    event = {
        "type": "assistant",
        "message": {
            "id": "native",
            "model": "example",
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 2,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
        },
    }
    driver.write_text(json.dumps(event) + "\n")
    (driver.parent / "unrelated.jsonl").write_text(json.dumps(event).replace('"native"', '"other"') + "\n")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))
    call = usage.Invocation(tmp_path, stage="ptq", call_type="ptq", source="sdk")
    call.bind_source(session_id="owned")
    usage.initialize_usage(tmp_path)
    usage.initialize_usage(tmp_path)
    result = usage.summarize_usage(tmp_path)
    assert result["total"]["total_tokens"] == {"known_subtotal": 12, "complete_total": None}
    assert len(result["usage"]) == 1


def test_resumed_response_improvement_preserves_original_call_attribution(usage, tmp_path):
    original = usage.Invocation(tmp_path, stage="perfopt", call_type="fusion_planner", source="sdk")
    original.observe(response(output=100, complete=False))
    original.finish("interrupted")
    resumed = usage.Invocation(tmp_path, stage="perfopt", call_type="fusion_author", source="sdk")
    resumed.observe([response(), response("message-2")])
    resumed.finish("returned", complete=True)
    result = usage.summarize_usage(tmp_path)
    assert result["total"]["total_tokens"]["known_subtotal"] == 2400
    assert result["by_call_type"]["fusion_planner"]["total_tokens"]["known_subtotal"] == 1200
    assert result["by_call_type"]["fusion_author"]["total_tokens"]["complete_total"] == 1200


def test_restart_recovers_scoped_candidate_transcript(usage, tmp_path, monkeypatch):
    home = tmp_path / "candidate/agent-state/claude"
    transcript = home / "projects/project/owned.jsonl"
    transcript.parent.mkdir(parents=True)
    events = [
        {
            "type": "assistant",
            "sessionId": "owned",
            "message": {
                "id": identity,
                "model": "example",
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
            },
        }
        for identity in ("old", "new")
    ]
    events.append(
        {
            "type": "cost-state",
            "sessionId": "owned",
            "modelUsage": {
                "example": {
                    "inputTokens": 20,
                    "outputTokens": 4,
                    "cacheReadInputTokens": 0,
                    "cacheCreationInputTokens": 0,
                }
            },
        }
    )
    transcript.write_text("".join(json.dumps(event) + "\n" for event in events))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "unrelated"))
    call = usage.Invocation(
        tmp_path, stage="perfopt", call_type="fusion_planner", source="sdk", adapter=usage_adapters.CLAUDE_ADAPTER
    )
    call.bind_source(
        session_id="owned",
        claude_homes=[str(home)],
        exclude_usage_ids=["anthropic:message:old"],
        exclude_summaries=True,
    )
    call.observe_message(events[0])
    usage.initialize_usage(tmp_path)
    usage.initialize_usage(tmp_path)
    result = usage.summarize_usage(tmp_path)
    assert result["total"]["total_tokens"] == {"known_subtotal": 12, "complete_total": None}
    assert [row["usage_id"] for row in result["usage"]] == ["anthropic:message:new"]
    assert result["invocations"][0]["status"] == "interrupted"


@pytest.mark.parametrize("interrupted", [False, True])
def test_new_native_source_uses_shared_recording_and_recovery(usage, tmp_path, monkeypatch, interrupted):
    native_file = tmp_path / "native.json"
    native_file.write_text(json.dumps(response()))

    def collect(source_ref):
        assert source_ref == {"kind": "example_runtime", "usage_path": str(native_file)}
        return [json.loads(native_file.read_text())], []

    def decode(message):
        return usage_adapters.UsageEvent(
            records=[message], source_ref={"kind": "other_runtime", "usage_path": "unowned"}, finished=True
        )

    adapter = usage_adapters.UsageAdapter("example_runtime", decode, collect)
    monkeypatch.setitem(usage_adapters.USAGE_ADAPTERS, adapter.kind, adapter)
    call = usage.Invocation(tmp_path, stage="new_stage", call_type="new_task", source="agent", adapter=adapter)
    assert json.loads((tmp_path / "llm_usage.jsonl").read_text().splitlines()[0])["source_ref"] == {
        "kind": adapter.kind
    }
    call.bind_source(kind="other_runtime", usage_path=str(native_file))
    call.observe_message(response(output=100, complete=False))
    assert usage.summarize_usage(tmp_path)["total"]["output_tokens"]["known_subtotal"] == 100
    if interrupted:
        usage.initialize_usage(tmp_path)
    else:
        call.finish_native("returned")
    result = usage.summarize_usage(tmp_path)
    assert result["by_stage"]["new_stage"] == result["total"]
    assert len(result["usage"]) == 1
    assert result["total"]["total_tokens"] == {"known_subtotal": 1200, "complete_total": None if interrupted else 1200}
    assert result["total"]["cost"]["USD"] == {
        "known_subtotal": "0.004",
        "complete_total": None if interrupted else "0.004",
    }


def test_native_usage_updates_before_completion_without_duplicate_rows(usage, tmp_path):
    collected = Event()
    attempts = 0

    def recover(source):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("temporarily unavailable transcript")
        if attempts == 3:
            collected.set()
        return [response()], []

    adapter = usage_adapters.UsageAdapter(
        "example_runtime", lambda _: usage_adapters.UsageEvent([], finished=True), recover
    )
    call = usage.Invocation(tmp_path, stage="perfopt", call_type="optimization", source="agent", adapter=adapter)
    with call.track_native(interval=0.01):
        assert collected.wait(5)
        assert not call.finished
        assert usage.summarize_usage(tmp_path)["total"]["total_tokens"] == {
            "known_subtotal": 1200,
            "complete_total": None,
        }
        call.observe(response())
    call.observe_message(None)
    call.finish_native("returned")
    rows = [json.loads(line) for line in (tmp_path / "llm_usage.jsonl").read_text().splitlines()]
    assert sum(row["kind"] == "request" for row in rows) == 1
    assert usage.summarize_usage(tmp_path)["total"]["total_tokens"]["complete_total"] == 1200


@pytest.mark.parametrize(
    "native_result,expected_output", [(None, 100), (([response(), None], []), 200), (([response()], None), 200)]
)
def test_invalid_recovery_adapter_retains_usage_without_breaking_execution(
    usage, tmp_path, monkeypatch, native_result, expected_output
):
    adapter = usage_adapters.UsageAdapter("broken_runtime", usage_adapters.claude_event, lambda _: native_result)
    monkeypatch.setitem(usage_adapters.USAGE_ADAPTERS, adapter.kind, adapter)
    call = usage.Invocation(tmp_path, stage="new_stage", call_type="new_task", source="agent", adapter=adapter)

    def unavailable_reader(_):
        raise RuntimeError("no reader available")

    monkeypatch.setattr(usage.Thread, "start", unavailable_reader)
    with call.track_native():
        call.observe(response(output=100, complete=False))
    call.native_finished = True
    call.finish_native("returned")
    result = usage.summarize_usage(tmp_path)
    assert result["status"] == "partial" and result["warnings"]
    assert result["total"]["output_tokens"]["known_subtotal"] == expected_output


def test_malformed_saved_sources_do_not_break_resume(usage, tmp_path):
    rows = [
        {"schema_version": 1, "kind": "invocation"},
        {"schema_version": 1, "kind": "invocation", "invocation_id": "broken", "source_ref": "invalid"},
    ]
    (tmp_path / "llm_usage.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    usage.initialize_usage(tmp_path)
    result = usage.summarize_usage(tmp_path)
    assert result["status"] == "partial"
    assert result["warnings"]


def test_malformed_duplicate_cannot_break_valid_usage(usage, tmp_path):
    call = usage.Invocation(tmp_path, stage="decision", call_type="decision", source="api")
    malformed = response()
    malformed["tokens"]["output_tokens"] = "12"
    call.observe(malformed)
    call.observe(response())
    call.finish("returned", complete=True)
    assert usage.summarize_usage(tmp_path)["total"]["total_tokens"]["complete_total"] == 1200


@pytest.mark.parametrize("kind", ["request", "summary"])
def test_unidentified_usage_keeps_subtotal_incomplete(usage, tmp_path, kind):
    call = usage.Invocation(tmp_path, stage="ptq", call_type="ptq", source="sdk")
    call.observe(response())
    call.observe(response(None, kind=kind))
    call.finish("returned", complete=True)
    result = usage.summarize_usage(tmp_path)
    assert result["total"]["total_tokens"] == {"known_subtotal": 1200, "complete_total": None}
    assert result["total"]["cost"]["USD"]["complete_total"] is None
    assert result["status"] == "partial" and result["warnings"]
    assert usage.summarize_usage(tmp_path) == result


@pytest.mark.parametrize("interrupted", [False, True])
def test_adapter_without_recovery_keeps_invocations_independent(usage, tmp_path, monkeypatch, interrupted):
    adapter = usage_adapters.UsageAdapter("stream_only", usage_adapters.claude_event)
    monkeypatch.setitem(usage_adapters.USAGE_ADAPTERS, adapter.kind, adapter)
    calls = [
        usage.Invocation(tmp_path, stage="repair", call_type="repair", source="cli", adapter=adapter) for _ in range(2)
    ]
    for index, call in enumerate(calls):
        call.bind_source(session_id=f"owned-{index}")
        call.observe(response(f"message-{index}"))
        call.observe_message({"type": "result", "session_id": "unowned"})
        assert call.metadata["source_ref"] == {"kind": adapter.kind, "session_id": f"owned-{index}"}
    calls[0].finish_native("returned")
    assert not calls[1].finished
    if interrupted:
        usage.initialize_usage(tmp_path)
    else:
        calls[1].finish_native("returned")
    result = usage.summarize_usage(tmp_path)
    assert result["status"] == ("partial" if interrupted else "complete")
    assert bool(result["warnings"]) == interrupted


def test_token_and_cost_breakdowns_reconcile_across_models_and_duplicate_events(usage, tmp_path):
    cached = response()
    cached["tokens"].update(
        input_uncached_tokens=100,
        cache_read_tokens=200,
        cache_write_tokens=700,
        cache_write_5m_tokens=300,
        cache_write_1h_tokens=400,
        reasoning_tokens=50,
    )
    call = usage.Invocation(tmp_path, stage="repair", call_type="load_repair", source="sdk")
    call.observe([cached, cached])
    call.finish("returned", complete=True)
    second = usage.Invocation(tmp_path, stage="profile", call_type="classification", source="api")
    second.observe(response("message-2", provider="other"))
    second.finish("returned", complete=True)
    result = usage.summarize_usage(tmp_path)
    total = result["total"]
    assert total["invocation_count"] == total["request_count"] == total["observed_request_count"] == 2
    assert total["selected_usage_count"] == 2
    expected = {
        "input_uncached_tokens": (1100, "0.0022"),
        "cache_read_tokens": (200, "0.00004"),
        "cache_write_5m_tokens": (300, "0.00075"),
        "cache_write_1h_tokens": (400, "0.0016"),
        "output_tokens": (400, "0.004"),
    }
    for field, (tokens, cost) in expected.items():
        assert total["token_breakdown"][field] == {"known_subtotal": tokens, "complete_total": tokens}
        assert Decimal(total["cost_breakdown"]["USD"][field]["complete_total"]) == Decimal(cost)
    assert sum(value[0] for value in expected.values()) == total["total_tokens"]["complete_total"] == 2400
    assert sum(Decimal(value[1]) for value in expected.values()) == Decimal(total["cost"]["USD"]["complete_total"])
    assert total["token_breakdown"]["reasoning_tokens"] == {"known_subtotal": 50, "complete_total": None}
    assert result["by_source"]["sdk"] == result["by_stage"]["repair"]
    assert result["by_call_type"]["classification"] == result["by_stage"]["profile"]
    assert len(result["by_model"]) == 2
    assert len(result["accounting_snapshot_id"]) == 64
    assert usage.summarize_usage(tmp_path)["accounting_snapshot_id"] == result["accounting_snapshot_id"]
