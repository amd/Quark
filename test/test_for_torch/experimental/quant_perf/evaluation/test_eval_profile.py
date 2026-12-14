#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for deterministic GSM8K evaluation profiles."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from quark.experimental.torch.quant_perf.evaluation import profile as eval_profile
from quark.experimental.torch.quant_perf.evaluation.profile import build_eval_profile


def _write_model(tmp_path, config, tokenizer_config=None):
    (tmp_path / "config.json").write_text(json.dumps(config))
    if tokenizer_config is not None:
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))


def test_chat_thinking_model_gets_nothink_profile(tmp_path):
    _write_model(
        tmp_path,
        {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "max_position_embeddings": 40960,
        },
        {"chat_template": ("{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}")},
    )

    profile = build_eval_profile(str(tmp_path))

    assert profile.model_mode == "chat"
    assert profile.apply_chat_template is True
    assert profile.enable_thinking is False
    assert profile.max_model_len == 8192
    assert profile.profile_id == "gsm8k-chat-nothink-v1"


@pytest.mark.parametrize("toggle", ["enable_thinking", "thinking"])
def test_explicit_thinking_uses_template_control_and_end_marker(tmp_path, toggle):
    template = "{{ messages }}{% if " + toggle + " %}<think>{% else %}<think></think>{% endif %}"
    _write_model(tmp_path, {"model_type": "qwen3"}, {"chat_template": template})
    profile = eval_profile.resolve_eval_profile(
        str(tmp_path), discovery="off", allow_llm=False, overrides={"enable_thinking": True}
    )
    assert getattr(profile, "chat_template_kwargs", {}) == {toggle: True}
    assert getattr(profile, "think_end_token", None) == "</think>"
    assert profile.enable_thinking is (True if toggle == "enable_thinking" else None)
    assert profile.profile_id == "gsm8k-chat-think-v3"
    disabled = eval_profile.resolve_eval_profile(
        str(tmp_path), discovery="off", allow_llm=False, overrides={"enable_thinking": False}
    )
    assert disabled.think_end_token is None
    assert disabled.chat_template_kwargs == {toggle: False}
    assert disabled.profile_id == "gsm8k-chat-nothink-v3"
    assert disabled.profile_hash != profile.profile_hash
    assert profile.max_gen_toks == 32768
    assert disabled.max_gen_toks == 1024


@pytest.mark.parametrize(
    "template,expected",
    [
        ("{{ messages }}", 1024),
        ("{# enable_thinking #}{{ messages }}", 1024),
        ("{% if thinking is not defined or thinking %}<think>{% else %}<think></think>{% endif %}", 32768),
    ],
)
def test_default_budget_uses_thinking_control(tmp_path, template, expected):
    _write_model(tmp_path, {"model_type": "llama"}, {"chat_template": template})
    profile = eval_profile.resolve_eval_profile(str(tmp_path), discovery="off")
    assert profile.max_gen_toks == expected
    assert profile.length_sources["max_gen_toks"] == "default"


def test_model_name_and_template_comments_do_not_enable_a_switch(tmp_path):
    _write_model(tmp_path, {"model_type": "qwen3"}, {"chat_template": "{# enable_thinking #}{{ messages }}"})
    assert build_eval_profile(str(tmp_path)).enable_thinking is None
    for enabled in (False, True):
        with pytest.raises(ValueError, match="thinking control"):
            eval_profile.resolve_eval_profile(str(tmp_path), discovery="off", overrides={"enable_thinking": enabled})


@pytest.mark.parametrize(
    "location",
    [
        "deepseek-ai/DeepSeek-R1-0528",
        "DeepSeek-R1-0528",
        "models--deepseek-ai--DeepSeek-R1-0528/snapshots/abc",
        "renamed",
    ],
)
def test_r1_native_recipe_does_not_claim_a_template_switch(tmp_path, location):
    model = tmp_path / location
    model.mkdir(parents=True)
    _write_model(
        model,
        {"model_type": "deepseek_v3", "architectures": ["DeepseekV3ForCausalLM"], "_name_or_path": "."},
        {
            "name_or_path": "deepseek-ai/DeepSeek-R1-0528" if location == "renamed" else "",
            "chat_template": "{% for m in messages %}{{ m.content.split('</think>')[-1] }}{% endfor %}",
        },
    )
    for overrides in ({}, {"enable_thinking": True}):
        profile = eval_profile.resolve_eval_profile(str(model), discovery="off", overrides=overrides)
        assert profile.enable_thinking is None
        assert profile.thinking_control == "native"
        assert profile.max_gen_toks == 32768
        assert profile.think_end_token == "</think>"
        assert profile.chat_template_kwargs == {}
        assert "native" in profile.profile_id
    with pytest.raises(ValueError, match="cannot disable"):
        eval_profile.resolve_eval_profile(str(model), discovery="off", overrides={"enable_thinking": False})


def test_unknown_reasoning_needs_explicit_confirmation(tmp_path, caplog):
    _write_model(tmp_path, {"model_type": "llama"}, {"chat_template": "{{ messages }}<think></think>"})
    unknown = eval_profile.resolve_eval_profile(str(tmp_path), discovery="off")
    assert unknown.thinking_control == "unknown"
    assert unknown.think_end_token is None
    assert unknown.max_gen_toks == 1024
    assert "unverified" in caplog.text
    enabled = eval_profile.resolve_eval_profile(str(tmp_path), discovery="off", overrides={"enable_thinking": True})
    assert enabled.thinking_control == "native"
    assert enabled.max_gen_toks == 32768
    assert enabled.think_end_token == "</think>"
    assert enabled.chat_template_kwargs == {}


@pytest.mark.parametrize("quoted", [False, True])
def test_explicit_thinking_requires_a_matching_recipe_for_other_markers(tmp_path, quoted):
    _write_model(tmp_path, {"model_type": "llama"}, {"chat_template": "{% if enable_thinking %}[reason]{% endif %}"})
    with pytest.raises(ValueError, match="think_end_token"):
        eval_profile.resolve_eval_profile(str(tmp_path), overrides={"enable_thinking": True})
    model_args = 'enable_thinking=True,think_end_token="[end]"'
    if quoted:
        model_args = f"'{model_args}'"
    (tmp_path / "README.md").write_text(
        f"lm_eval --tasks gsm8k --apply_chat_template --num_fewshot 5 --model_args {model_args}\n"
    )
    profile = eval_profile.resolve_eval_profile(str(tmp_path), overrides={"enable_thinking": True})
    assert profile.think_end_token == "[end]"
    assert profile.chat_template_kwargs == {"enable_thinking": True}


def test_matching_recipe_can_identify_native_reasoning(tmp_path):
    _write_model(tmp_path, {"model_type": "llama"}, {"chat_template": "{{ messages }}"})
    (tmp_path / "README.md").write_text(
        'lm_eval --tasks gsm8k --apply_chat_template --num_fewshot 5 --model_args think_end_token="[end]"\n'
    )
    profile = eval_profile.resolve_eval_profile(str(tmp_path), allow_llm=False)
    assert profile.think_end_token == "[end]"
    assert profile.thinking_control == "native"
    assert profile.chat_template_kwargs == {}
    assert eval_profile.resolve_eval_profile(str(tmp_path), discovery="off").think_end_token is None


def test_base_model_omits_chat_and_thinking_settings(tmp_path):
    _write_model(
        tmp_path,
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "max_position_embeddings": 4096,
        },
        {},
    )

    profile = build_eval_profile(str(tmp_path))

    assert profile.model_mode == "base"
    assert profile.apply_chat_template is False
    assert profile.enable_thinking is None
    assert profile.max_model_len == 4096
    assert profile.profile_id == "gsm8k-base-default-v1"


def test_conditional_generation_architecture_is_base_without_template(tmp_path):
    _write_model(
        tmp_path,
        {
            "model_type": "vision_language",
            "architectures": ["VisionLanguageForConditionalGeneration"],
        },
        {},
    )

    profile = build_eval_profile(str(tmp_path))

    assert profile.model_mode == "base"
    assert profile.apply_chat_template is False
    assert profile.detection_reason == "fallback_base"


def test_chat_named_model_without_template_does_not_apply_chat_template(tmp_path):
    _write_model(
        tmp_path,
        {
            "_name_or_path": "org/model-it",
            "model_type": "vision_language",
            "architectures": ["VisionLanguageForConditionalGeneration"],
        },
        {},
    )

    profile = build_eval_profile(str(tmp_path))

    assert profile.model_mode == "chat"
    assert profile.apply_chat_template is False
    assert profile.detection_reason == "model_name"


def test_standalone_chat_template_is_detected(tmp_path):
    _write_model(
        tmp_path,
        {
            "_name_or_path": "org/model-it",
            "model_type": "vision_language",
            "architectures": ["VisionLanguageForConditionalGeneration"],
        },
        {},
    )
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")

    profile = build_eval_profile(str(tmp_path))

    assert profile.model_mode == "chat"
    assert profile.apply_chat_template is True
    assert profile.detection_reason == "chat_template"


def test_profile_hash_is_stable_and_changes_with_settings(tmp_path):
    _write_model(
        tmp_path,
        {"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
        {},
    )

    first = build_eval_profile(str(tmp_path))
    second = build_eval_profile(str(tmp_path))
    changed = replace(first, max_gen_toks=2048).with_computed_hash()

    assert first.profile_hash == second.profile_hash
    assert first.profile_hash != changed.profile_hash


def test_resolved_profile_uses_packaged_gsm8k_policy_default(tmp_path):
    _write_model(
        tmp_path,
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "max_position_embeddings": 4096,
        },
        {},
    )

    resolver = getattr(eval_profile, "resolve_eval_profile", None)
    assert resolver is not None

    profile = resolver(str(tmp_path), discovery="local", allow_llm=False)

    assert profile.task == "gsm8k"
    assert profile.num_fewshot == 5
    assert profile.prompting_strategy == "cot"
    assert profile.settings_source == "quark_policy_default"
    assert profile.source_reference == "quark-quant-perf-gsm8k-v2"
    assert profile.policy_version == eval_profile.EVAL_PROFILE_POLICY_VERSION
    assert profile.profile_hash
    assert profile.evidence_hash


def test_empty_override_values_do_not_claim_user_source(tmp_path):
    _write_model(
        tmp_path,
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
        },
        {},
    )

    profile = eval_profile.resolve_eval_profile(
        str(tmp_path),
        discovery="off",
        allow_llm=False,
        overrides={
            "task": None,
            "num_fewshot": None,
            "prompting_strategy": None,
            "enable_thinking": None,
            "max_gen_toks": None,
        },
    )

    assert profile.settings_source == "quark_policy_default"


def test_resolved_profile_user_overrides_win(tmp_path):
    _write_model(
        tmp_path,
        {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
        },
        {"chat_template": "{{ messages }}{% if enable_thinking %}<think>{% endif %}"},
    )

    resolver = getattr(eval_profile, "resolve_eval_profile", None)
    assert resolver is not None

    profile = resolver(
        str(tmp_path),
        discovery="off",
        allow_llm=False,
        overrides={
            "task": "gsm8k_cot_zeroshot",
            "num_fewshot": 0,
            "prompting_strategy": "cot",
            "enable_thinking": False,
            "max_gen_toks": 768,
        },
    )

    assert profile.task == "gsm8k_cot_zeroshot"
    assert profile.num_fewshot == 0
    assert profile.apply_chat_template is True
    assert profile.enable_thinking is False
    assert profile.max_gen_toks == 768
    assert profile.settings_source == "user"


def test_local_model_card_command_overrides_policy_default(tmp_path):
    _write_model(
        tmp_path,
        {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
        },
        {"chat_template": "{{ messages }}"},
    )
    (tmp_path / "README.md").write_text(
        """
```bash
lm_eval --tasks gsm8k_cot_zeroshot --num_fewshot 0 \
  --apply_chat_template
```
"""
    )

    profile = eval_profile.resolve_eval_profile(
        str(tmp_path),
        discovery="local",
        allow_llm=False,
    )

    assert profile.task == "gsm8k_cot_zeroshot"
    assert profile.num_fewshot == 0
    assert profile.prompting_strategy == "cot"
    assert profile.settings_source == "local_model_card"
    assert profile.source_reference.endswith("README.md")


def test_evidence_hash_addresses_persisted_source_document(tmp_path):
    _write_model(
        tmp_path,
        {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
        },
        {"chat_template": "{{ messages }}"},
    )
    readme = tmp_path / "README.md"
    readme.write_text("lm_eval --tasks gsm8k --num_fewshot 5\n")
    first_dir = tmp_path / "first"
    first = eval_profile.resolve_eval_profile(
        str(tmp_path),
        discovery="local",
        allow_llm=False,
        artifact_dir=first_dir,
    )
    first_document = json.loads((first_dir / "evidence.json").read_text())
    expected_hash = hashlib.sha256(
        json.dumps(
            first_document,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()

    readme.write_text("# Updated documentation\nlm_eval --tasks gsm8k --num_fewshot 5\n")
    second = eval_profile.resolve_eval_profile(
        str(tmp_path),
        discovery="local",
        allow_llm=False,
        artifact_dir=tmp_path / "second",
    )

    assert first.evidence_hash == expected_hash
    assert first_document["sources"]["quark_policy"]["id"] == "quark-quant-perf-gsm8k-v2"
    assert "quark_skill" not in first_document["sources"]
    assert first.profile_hash == second.profile_hash
    assert first.evidence_hash != second.evidence_hash


def test_recomputing_profile_hash_preserves_resolved_evidence_hash(tmp_path):
    _write_model(
        tmp_path,
        {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
        },
        {"chat_template": "{{ messages }}"},
    )
    (tmp_path / "README.md").write_text("lm_eval --tasks gsm8k --num_fewshot 5\n")
    profile = eval_profile.resolve_eval_profile(
        str(tmp_path),
        discovery="local",
        allow_llm=False,
        artifact_dir=tmp_path / "profile",
    )

    refreshed = profile.with_computed_hash()

    assert refreshed.evidence_hash == profile.evidence_hash


def test_llm_evidence_is_used_only_when_grounded_in_source(tmp_path):
    _write_model(
        tmp_path,
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
        },
        {},
    )
    evidence_text = "GSM8K is evaluated using 4-shot chain-of-thought."
    (tmp_path / "README.md").write_text(evidence_text)

    profile = eval_profile.resolve_eval_profile(
        str(tmp_path),
        discovery="local",
        allow_llm=True,
        llm_extractor=lambda _text, _context: json.dumps(
            {
                "task": "gsm8k",
                "num_fewshot": 4,
                "prompting_strategy": "cot",
                "evidence_text": evidence_text,
            }
        ),
    )

    assert profile.num_fewshot == 4
    assert profile.prompting_strategy == "cot"
    assert profile.settings_source == "local_model_card_llm"


def test_ungrounded_llm_evidence_falls_back_to_policy_default(tmp_path):
    _write_model(
        tmp_path,
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
        },
        {},
    )
    (tmp_path / "README.md").write_text("No benchmark details.")

    profile = eval_profile.resolve_eval_profile(
        str(tmp_path),
        discovery="local",
        allow_llm=True,
        llm_extractor=lambda _text, _context: json.dumps(
            {
                "task": "gsm8k",
                "num_fewshot": 2,
                "prompting_strategy": "direct",
                "evidence_text": "This sentence is not in the model card.",
            }
        ),
    )

    assert profile.num_fewshot == 5
    assert profile.prompting_strategy == "cot"
    assert profile.settings_source == "quark_policy_default"


def test_online_discovery_uses_bounded_official_model_card_loader(tmp_path):
    _write_model(
        tmp_path,
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
        },
        {},
    )
    calls = []

    profile = eval_profile.resolve_eval_profile(
        str(tmp_path),
        discovery="online",
        allow_llm=False,
        online_loader=lambda model_ref: (
            calls.append(model_ref)
            or (
                "lm_eval --tasks gsm8k --num_fewshot 3",
                "https://huggingface.co/org/model/raw/main/README.md",
            )
        ),
    )

    assert calls == [str(tmp_path)]
    assert profile.num_fewshot == 3
    assert profile.settings_source == "online_model_card"


def test_local_discovery_never_calls_online_loader(tmp_path):
    _write_model(
        tmp_path,
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
        },
        {},
    )
    calls = []

    profile = eval_profile.resolve_eval_profile(
        str(tmp_path),
        discovery="local",
        allow_llm=False,
        online_loader=lambda model_ref: calls.append(model_ref) or ("", ""),
    )

    assert calls == []
    assert profile.settings_source == "quark_policy_default"


def test_quant_perf_eval_policy_is_self_contained():
    loader = getattr(eval_profile, "load_eval_policy", None)
    assert loader is not None

    policy = loader()

    assert policy["policy_id"] == "quark-quant-perf-gsm8k-v2"
    assert "source" not in policy
    assert policy["benchmarks"]["gsm8k"]["num_fewshot"] == 5
    assert policy["benchmarks"]["gsm8k"]["prompting_strategy"] == "cot"


def test_online_discovery_can_extract_from_explicit_linked_paper(
    tmp_path,
):
    _write_model(
        tmp_path,
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
        },
        {},
    )
    paper_text = "GSM8K uses 4-shot chain-of-thought evaluation."
    paper_calls = []

    profile = eval_profile.resolve_eval_profile(
        str(tmp_path),
        discovery="online",
        allow_llm=True,
        online_loader=lambda _model_ref: (
            "Technical report: https://arxiv.org/abs/2601.01234",
            "https://huggingface.co/org/model/raw/main/README.md",
        ),
        paper_loader=lambda url: paper_calls.append(url) or paper_text,
        llm_extractor=lambda text, _context: json.dumps(
            {
                "task": "gsm8k",
                "num_fewshot": 4,
                "prompting_strategy": "cot",
                "evidence_text": paper_text,
            }
        ),
    )

    assert paper_calls == ["https://arxiv.org/html/2601.01234"]
    assert profile.num_fewshot == 4
    assert profile.settings_source == "online_paper_llm"
    assert profile.source_reference == ("https://arxiv.org/html/2601.01234")


@pytest.mark.parametrize(
    "command,overrides,expected",
    [
        ("", {}, 1024),
        ("lm_eval --tasks gsm8k --gen_kwargs max_gen_toks=65536", {}, 65536),
        ("python3 -m lm_eval --tasks gsm8k --gen_kwargs max_gen_toks=65536", {}, 65536),
        ("accelerate launch --num_processes 1 -m lm_eval --tasks gsm8k --gen_kwargs max_gen_toks=65536", {}, 65536),
        ("echo python3 -m lm_eval --tasks gsm8k --gen_kwargs max_gen_toks=65536", {}, 1024),
        ("lm_eval --tasks gsm8k --model_args max_gen_toks=4096,max_model_len=8192", {}, 4096),
        ("lm_eval --tasks gsm8k --gen_kwargs max_gen_toks=65536", {"max_gen_toks": 2048}, 2048),
        ("lm_eval --tasks gsm8k --gen_kwargs max_gen_toks=65536", {"task": "gsm8k_cot_zeroshot"}, 1024),
        ("lm_eval --tasks gsm8k --apply_chat_template --gen_kwargs max_gen_toks=65536", {}, 1024),
        ("Supports a maximum context of 131072 tokens.", {}, 1024),
    ],
)
def test_accuracy_length_defaults_and_matching_recipe(tmp_path, command, overrides, expected):
    _write_model(tmp_path, {"model_type": "llama", "max_position_embeddings": 131072}, {})
    (tmp_path / "README.md").write_text(command)
    profile = eval_profile.resolve_eval_profile(str(tmp_path), allow_llm=False, overrides=overrides)
    assert profile.max_gen_toks == expected
    assert profile.max_model_len == (8192 if "max_model_len=8192" in command else 0)


@pytest.mark.parametrize(
    "capacity,context,budget,source,prompts,request_budgets,expected",
    [
        (131072, 0, 32768, "default", [1500], [None], (34524, 32768)),
        (4096, 0, 32768, "default", [1024], [None], (4096, 3072)),
        (35000, 0, 32768, "user", [2048], [None], (35000, 32768)),
        (4096, 2048, 1024, "user", [1024], [None], (2048, 1024)),
        (8192, 0, 32768, "default", [100, 400], [4000, 5], (4356, 32768)),
        (4096, 0, 65536, "user", [500], [None], None),
        (4096, 0, 32768, "default", [4096], [None], None),
        (4096, 0, 32768, "default", [1000], [4096], None),
        (4096, 8192, 1024, "user", [100], [None], None),
    ],
)
def test_context_uses_actual_requests(capacity, context, budget, source, prompts, request_budgets, expected, caplog):
    profile = replace(
        build_eval_profile("model", config_json={}, tokenizer_config={"chat_template": "template"}),
        max_model_len=context,
        max_gen_toks=budget,
        length_sources={"max_gen_toks": source},
    )
    resolver = getattr(eval_profile, "resolve_context_lengths", None)
    assert resolver is not None
    if expected is None:
        with pytest.raises(ValueError, match="context"):
            resolver(profile, prompts, request_budgets, capacity)
    else:
        resolved = resolver(profile, prompts, request_budgets, capacity)
        assert (resolved.max_model_len, resolved.max_gen_toks) == expected
        if resolved.max_gen_toks < budget:
            assert str(budget) in caplog.text and str(resolved.max_gen_toks) in caplog.text
            repeated = resolver(resolved, prompts, request_budgets, capacity)
            assert repeated.requested_max_gen_toks == budget
            assert (
                repeated.profile_hash
                == replace(repeated, requested_max_gen_toks=None).with_computed_hash().profile_hash
            )


def test_preparation_removes_obsolete_request_cache_files(tmp_path, monkeypatch):
    profile = replace(
        build_eval_profile("model", config_json={}, tokenizer_config={"chat_template": "template"}),
        requests_hash="prepared",
    )
    destination = tmp_path / "requests" / profile.requests_hash
    destination.mkdir(parents=True)
    (destination / "obsolete.pickle").write_bytes(b"old requests")

    def prepare(command, *, env, **kwargs):
        root = Path(env["LM_HARNESS_CACHE_PATH"])
        (root / "fresh.pickle").write_bytes(b"prepared requests")
        (root / "context.json").write_text(
            json.dumps(
                {
                    "profile": profile.to_dict(),
                    "cache_files": {"fresh.pickle": hashlib.sha256(b"prepared requests").hexdigest()},
                }
            )
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(eval_profile.subprocess, "run", prepare)
    eval_profile.prepare_eval_context("model", profile, num_samples=2, artifact_dir=tmp_path)
    assert {path.name for path in destination.glob("*.pickle")} == {"fresh.pickle"}
    assert (destination / "fresh.pickle").read_bytes() == b"prepared requests"


def test_online_card_uses_snapshot_repository_and_revision(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from quark.experimental.torch.quant_perf.evaluation.profile import _default_online_model_card

    snapshot = tmp_path / "models--org--model" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    card = tmp_path / "README.md"
    card.write_text("model card")
    download = MagicMock(return_value=str(card))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    _, reference = _default_online_model_card(str(snapshot))
    assert download.call_args.kwargs["repo_id"] == "org/model"
    assert download.call_args.kwargs["revision"] == "a" * 40
    assert "/raw/" + "a" * 40 + "/README.md" in reference
