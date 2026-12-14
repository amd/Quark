#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

import quark.experimental.torch.quant_perf.llm.client as llm_client


class _FakeAnthropicClient:
    instances: list["_FakeAnthropicClient"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.messages = SimpleNamespace(create=lambda **_kwargs: None)
        self.instances.append(self)


def test_get_client_reuses_matching_credentials_and_rebuilds_after_rotation(monkeypatch) -> None:
    credentials = {
        "key": "first-key",
        "user": "first-user@amd.com",
        "base_url": "https://gateway.example/Anthropic",
    }
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=_FakeAnthropicClient))
    monkeypatch.setattr(llm_client.config, "resolve_api_key", lambda: credentials["key"])
    monkeypatch.setattr(llm_client.config, "resolve_user", lambda: credentials["user"])
    monkeypatch.setattr(llm_client.config, "base_url", lambda: credentials["base_url"])
    monkeypatch.setattr(llm_client, "_client", None)
    monkeypatch.setattr(llm_client, "_client_identity", None, raising=False)
    _FakeAnthropicClient.instances.clear()

    first = llm_client._get_client()
    assert llm_client._get_client() is first

    credentials["key"] = "second-key"
    second = llm_client._get_client()

    assert second is not first
    assert len(_FakeAnthropicClient.instances) == 2
    assert second.kwargs["default_headers"]["Ocp-Apim-Subscription-Key"] == "second-key"


@pytest.mark.parametrize(
    "content,max_tokens",
    [
        ([SimpleNamespace(text="decision")], 512),
        ([SimpleNamespace(type="thinking"), SimpleNamespace(text="de"), SimpleNamespace(text="cision")], 32768),
    ],
)
def test_direct_api_call_uses_client_and_throttles_repeated_tag(monkeypatch, content, max_tokens) -> None:
    calls = []

    def stream(**kwargs):
        calls.append(kwargs)
        return nullcontext(SimpleNamespace(get_final_message=lambda: SimpleNamespace(content=content)))

    fake_client = SimpleNamespace(messages=SimpleNamespace(stream=stream))
    monkeypatch.setattr(llm_client, "_get_client", lambda: fake_client)
    monkeypatch.setattr(llm_client, "_throttle", llm_client._Throttle(cooldown_s=60.0, max_per_round=3))

    result = llm_client.direct_api_call(tag="route", system="system", user="user", round_id=1, max_tokens=max_tokens)
    throttled = llm_client.direct_api_call(
        tag="route",
        system="system",
        user="user",
        round_id=1,
        default="fallback",
    )

    assert result == "decision"
    assert throttled == "fallback"
    assert len(calls) == 1
    assert calls[0]["max_tokens"] == max_tokens


def test_api_persists_usage_even_when_text_is_malformed(tmp_path, monkeypatch):
    from quark.experimental.torch.quant_perf.llm.usage import Invocation, summarize_usage

    response = SimpleNamespace(
        id="native-response",
        model="unknown",
        content=[object()],
        usage={"input_tokens": 10, "output_tokens": 2, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
    )

    def stream(**kwargs):
        return nullcontext(SimpleNamespace(get_final_message=lambda: response))

    monkeypatch.setattr(llm_client, "_get_client", lambda: SimpleNamespace(messages=SimpleNamespace(stream=stream)))
    monkeypatch.setattr(llm_client, "_throttle", llm_client._Throttle())
    call = Invocation(tmp_path, stage="decision", call_type="decision", source="api")
    assert llm_client.direct_api_call(tag="usage", system="s", user="u", usage=call, default="fallback") == "fallback"
    result = summarize_usage(tmp_path)
    assert result["total"]["total_tokens"]["complete_total"] == 12
    assert result["usage"][0]["model"] == "unknown"
