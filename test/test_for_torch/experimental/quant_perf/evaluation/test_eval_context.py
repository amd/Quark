#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Exercise native request preparation without weights or dataset downloads."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from quark.experimental.torch.quant_perf.evaluation.profile import build_eval_profile


@pytest.mark.parametrize(
    "marker,text,expected,invalid",
    [
        (None, "The answer is 18.", "The answer is 18.", False),
        ("</think>", "<think>Maybe 18, still checking.", "", True),
        ("</think>", "<think>18</think>", "", False),
        ("</think>", "<think>18</think> \n", "", False),
        ("</think>", "<think>18</think>The answer is 18.", "The answer is 18.", False),
        ("[end]", "Reasoning[end]The answer is 18.", "The answer is 18.", False),
    ],
)
def test_unfinished_reasoning_is_not_scored_as_an_answer(monkeypatch, marker, text, expected, invalid):
    pytest.importorskip("vllm")
    pytest.importorskip("lm_eval")
    from lm_eval.models import vllm_causallms as native
    from lm_eval.models.utils import postprocess_generated_text

    from quark.experimental.torch.quant_perf.evaluation.lm_eval_context import PreparedVLLM

    model = object.__new__(PreparedVLLM)
    model.think_end_token = marker
    model.statistics = {"num_requests": 0, "length_stops": 0}
    outputs = [
        SimpleNamespace(request_id="0", outputs=[SimpleNamespace(text=text, finish_reason="stop", stop_reason=None)])
    ]
    monkeypatch.setattr(native.VLLM, "_model_generate", lambda *args, **kwargs: outputs)
    result = model._model_generate([], generate=True)
    assert len(result) == 1
    assert postprocess_generated_text(result[0].outputs[0].text, ["Question:"], marker) == expected
    assert bool(model.statistics.get("invalid_reasoning")) == invalid
    if invalid:
        assert model.statistics["invalid_reasoning"][0]["text"] == text
    else:
        assert result[0].outputs[0].text == text


@pytest.mark.parametrize(
    "chat,thinking,toggle",
    [
        (False, None, "enable_thinking"),
        (True, False, "enable_thinking"),
        (True, True, "enable_thinking"),
        (True, True, "thinking"),
    ],
)
def test_native_requests_are_checked_and_reused(tmp_path, monkeypatch, chat, thinking, toggle):
    pytest.importorskip("vllm")
    pytest.importorskip("lm_eval")
    from datasets import Dataset
    from lm_eval.api.task import ConfigurableTask
    from lm_eval.caching import cache
    from lm_eval.models import vllm_causallms as native
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, PreTrainedTokenizerFast

    from quark.experimental.torch.quant_perf.evaluation import lm_eval_context as context

    monkeypatch.setattr(native, "LLM", lambda **kwargs: pytest.fail("preparation loaded weights"))
    monkeypatch.setattr(cache, "PATH", str(tmp_path / "cache"))
    tokenizer = Tokenizer(models.WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2, "question": 3}))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    template = (
        "{{ bos_token }}{% for m in messages %}{{ m.content }} {% endfor %}{% if " + toggle + " %}<think>{% endif %}"
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        chat_template=template,
        additional_special_tokens=["<think>", "</think>"],
    ).save_pretrained(tmp_path)
    LlamaConfig(max_position_embeddings=4096).save_pretrained(tmp_path)

    class LocalTask(ConfigurableTask):
        def download(self, dataset_kwargs=None):
            self.dataset = {
                split: Dataset.from_dict({"question": ["question " * n for n in (3, 30)], "answer": ["1", "2"]})
                for split in ("test", "train")
            }

    task = LocalTask(
        config={
            "task": "local_math",
            "dataset_path": "local",
            "test_split": "test",
            "fewshot_split": "train",
            "output_type": "generate_until",
            "doc_to_text": "{{question}}",
            "doc_to_target": "{{answer}}",
            "num_fewshot": 1,
            "generation_kwargs": {"max_gen_toks": 100},
            "metric_list": [{"metric": "exact_match", "aggregation": "mean", "higher_is_better": True}],
        }
    )
    profile = replace(
        build_eval_profile(str(tmp_path)),
        task="local_math",
        num_fewshot=1,
        apply_chat_template=chat,
        enable_thinking=thinking if toggle == "enable_thinking" else None,
        chat_template_kwargs={toggle: thinking} if thinking is not None else {},
        think_end_token="</think>" if thinking else None,
        max_model_len=0,
    )
    renderer = context.PromptTokenizer(str(tmp_path), profile, trust_remote_code=False)
    lengths, budgets = context.prepare_task_requests(task, profile, renderer, 2)
    expected = [instance.args for instance in task.instances]
    assert lengths == [len(renderer.tok_encode(prompt)) for prompt, _ in expected]
    assert budgets == [100, 100]
    task.build_all_requests(
        limit=2,
        cache_requests=True,
        apply_chat_template=chat,
        fewshot_as_multiturn=chat,
        chat_template=lambda *args, **kwargs: pytest.fail("formal evaluation rebuilt prompts"),
        tokenizer_name=renderer.tokenizer_name if chat else "",
    )
    assert [instance.args for instance in task.instances] == expected
    monkeypatch.setattr(context.TaskManager, "load", lambda self, tasks: {"tasks": {profile.task: task}, "groups": {}})
    result = context.prepare_context(
        {"model": str(tmp_path), "profile": profile.to_dict(), "num_samples": 2, "trust_remote_code": False}
    )
    original_version = context.version
    monkeypatch.setattr(
        context, "version", lambda name: "changed-vllm-build" if name == "vllm" else original_version(name)
    )
    rebuilt = context.prepare_context(
        {"model": str(tmp_path), "profile": profile.to_dict(), "num_samples": 2, "trust_remote_code": False}
    )
    assert rebuilt["profile"]["requests_hash"] == result["profile"]["requests_hash"]
    assert result["profile"]["max_model_len"] == max(lengths) + 100 + 256
    assert result["profile"]["requests_hash"]
    assert result["num_requests"] == 2
    manifest = tmp_path / "context.json"
    manifest.write_text(json.dumps(result))
    monkeypatch.setenv("QUARK_QUANT_PERF_EVAL_CONTEXT", str(manifest))
    loaded = []
    monkeypatch.setattr(native.VLLM, "__init__", lambda self, **kwargs: loaded.append(kwargs))
    options = dict(
        pretrained=str(tmp_path),
        max_model_len=result["profile"]["max_model_len"],
        max_gen_toks=profile.max_gen_toks,
        enable_thinking=profile.enable_thinking,
        think_end_token=profile.think_end_token,
    )
    model = context.PreparedVLLM(**options)
    assert loaded[0]["chat_template_args"] == renderer.chat_template_args
    assert loaded[0]["think_end_token"] == profile.think_end_token
    monkeypatch.setattr(context, "version", lambda name: "changed" if name == "lm_eval" else original_version(name))
    with pytest.raises(ValueError, match="dependencies changed"):
        context.PreparedVLLM(**options)
    monkeypatch.setattr(context, "version", original_version)
    with pytest.raises(ValueError, match="frozen evaluation profile"):
        context.PreparedVLLM(**{**options, "think_end_token": "other"})
    outputs = [SimpleNamespace(outputs=[SimpleNamespace(finish_reason=reason)]) for reason in ("stop", "length")]
    monkeypatch.setattr(native.VLLM, "_model_generate", lambda *args, **kwargs: outputs)
    model.statistics = {"num_requests": 0, "length_stops": 0}
    assert model._model_generate([], generate=True) is outputs
    assert model.statistics == {"num_requests": 2, "length_stops": 1}
    assert len(loaded) == 1
    monkeypatch.setattr(native.VLLM, "generate_until", lambda self, requests, **kwargs: ["ok"] * len(requests))
    assert model.generate_until(task.instances * 2) == ["ok"] * 4
    task.build_all_requests(
        limit=2,
        cache_requests=True,
        apply_chat_template=chat,
        fewshot_as_multiturn=chat,
        chat_template=renderer.apply_chat_template,
        tokenizer_name=renderer.tokenizer_name if chat else "",
        system_instruction="A different prompt",
    )
    assert len(list((tmp_path / "cache").glob("*.pickle"))) == len(result["cache_files"]) + 1
    with pytest.raises(ValueError, match="request cache changed"):
        model.generate_until(task.instances)
    for path in (tmp_path / "cache").glob("*.pickle"):
        if path.name not in result["cache_files"]:
            path.unlink()
    cache_file = next((tmp_path / "cache").glob("*.pickle"))
    cache_file.write_bytes(b"broken cache")
    with pytest.raises(ValueError, match="request cache changed"):
        context.PreparedVLLM(**options)
    assert len(loaded) == 1
