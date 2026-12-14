#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Fusion SDK accounting across native transcript recovery and resumed deliveries."""

import json
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_for_torch.experimental.quant_perf.testing import make_spec

from quark.experimental.torch.quant_perf.llm.usage import initialize_usage, summarize_usage
from quark.experimental.torch.quant_perf.perfopt import fusion
from quark.experimental.torch.quant_perf.reporting.service import write_final_artifacts
from quark.experimental.torch.quant_perf.session.spec import DeployPackage


@pytest.fixture
def fake_fusion_sdk(monkeypatch):
    """Emulate SDK messages without usage; native transcripts carry the request counts."""
    deliveries = []
    sessions = {}
    faults = []

    @dataclass
    class ResultMessage:
        session_id: str
        model_usage: dict
        is_error: bool = False
        num_turns: int = 1
        subtype: str = "success"
        structured_output: dict | None = None

    class Client:
        def __init__(self, options):
            self.options = options
            self.session_id = getattr(options, "resume", None) or f"session-{len(sessions)}"
            sessions.setdefault(self.session_id, [])
            deliveries.append(self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def query(self, prompt):
            self.prompt = prompt

        async def receive_messages(self):
            yield SimpleNamespace(subtype="init", data={"session_id": self.session_id})
            rows = sessions[self.session_id]
            rows.append(
                {
                    "type": "assistant",
                    "sessionId": self.session_id,
                    "message": {
                        "id": f"request-{len(deliveries)}",
                        "model": "claude-haiku-4-5",
                        "stop_reason": "end_turn",
                        "content": [{"type": "text", "text": "private model output"}],
                        "usage": {
                            "input_tokens": 10,
                            "output_tokens": 2,
                            "cache_read_input_tokens": 0,
                            "cache_creation_input_tokens": 0,
                        },
                    },
                }
            )
            transcript = Path(self.options.env["CLAUDE_CONFIG_DIR"]) / "projects/project" / f"{self.session_id}.jsonl"
            transcript.parent.mkdir(parents=True, exist_ok=True)
            transcript.write_text("".join(json.dumps(row) + "\n" for row in rows))
            # Current SDK AssistantMessage objects do not expose native usage.
            yield SimpleNamespace(content=[])
            if faults:
                raise faults.pop()
            yield ResultMessage(
                self.session_id,
                {
                    "claude-haiku-4-5": {
                        "inputTokens": len(rows) * 10,
                        "outputTokens": len(rows) * 2,
                        "cacheReadInputTokens": 0,
                        "cacheCreationInputTokens": 0,
                    }
                },
            )

    monkeypatch.setitem(
        sys.modules,
        "claude_agent_sdk",
        SimpleNamespace(
            ClaudeAgentOptions=lambda **kwargs: SimpleNamespace(**kwargs),
            ClaudeSDKClient=Client,
            ResultMessage=ResultMessage,
        ),
    )
    monkeypatch.setattr(fusion.config, "build_subprocess_env", lambda env: dict(env))
    monkeypatch.setattr(fusion.config, "codegen_model", lambda: "claude-haiku-4-5")
    monkeypatch.setattr(fusion.config, "claude_bin", lambda: "")
    return deliveries, faults


@pytest.mark.parametrize("interrupted", [False, True])
def test_fusion_roles_and_retries_enter_final_usage_report(tmp_path, monkeypatch, fake_fusion_sdk, interrupted):
    deliveries, faults = fake_fusion_sdk
    if interrupted:
        faults.append(RuntimeError("transport interrupted"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "unrelated-claude"))
    spec = make_spec(tmp_path / "session", fusion_max_delivery_retries=1)
    root = Path(spec.session_dir) / "fusion/candidate-1"
    root.mkdir(parents=True)
    repo = tmp_path / "framework"
    repo.mkdir()
    receipts = []
    for phase in ("plan", "plan-repair", "fixture", "implement", "review"):
        receipts.append(fusion._agent(spec, root, repo, phase, "Complete the current phase.", review=phase == "review"))

    summary = summarize_usage(spec.session_dir)
    expected_calls = 5 + interrupted
    assert len(summary["invocations"]) == len(deliveries) == expected_calls
    assert len(summary["usage"]) == expected_calls
    assert summary["total"]["total_tokens"]["known_subtotal"] == expected_calls * 12
    assert summary["by_call_type"]["fusion_planner"]["total_tokens"]["known_subtotal"] == (2 + interrupted) * 12
    for role in ("fixture", "author", "review"):
        assert summary["by_call_type"][f"fusion_{role}"]["total_tokens"]["complete_total"] == 12
    assert summary["status"] == ("partial" if interrupted else "complete")
    assert Decimal(summary["total"]["cost"]["USD"]["known_subtotal"]) > 0
    assert all(
        call["source_ref"]["claude_homes"] == [str(root / "agent-state/claude")] for call in summary["invocations"]
    )
    assert len(receipts[0]["deliveries"]) == 1 + interrupted
    assert len({item["invocation_id"] for receipt in receipts for item in receipt["deliveries"]}) == expected_calls
    ledger = Path(spec.session_dir) / "llm_usage.jsonl"
    assert "private model output" not in ledger.read_text()

    paths = write_final_artifacts(spec, {}, DeployPackage(status="failed"))
    final = json.loads(Path(paths["final_json"]).read_text())
    detail = json.loads(Path(paths["llm_usage_json"]).read_text())
    assert final["llm_usage"]["total"] == detail["total"] == summary["total"]
    assert "fusion_planner" in Path(paths["llm_usage_md"]).read_text()
    assert "perfopt" in Path(paths["final_md"]).read_text()
    initialize_usage(spec.session_dir)
    initialize_usage(spec.session_dir)
    assert summarize_usage(spec.session_dir)["total"] == summary["total"]
