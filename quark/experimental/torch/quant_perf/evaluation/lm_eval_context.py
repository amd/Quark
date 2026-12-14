#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Native lm-eval request preparation; imported only in the evaluation runtime."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import random
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lm_eval.api.registry import register_model
from lm_eval.caching import cache
from lm_eval.models.vllm_causallms import VLLM, configure_pad_token, get_tokenizer, resolve_hf_chat_template
from lm_eval.tasks import TaskManager
from vllm.engine.arg_utils import EngineArgs

from quark.experimental.torch.quant_perf.evaluation.profile import (
    _canonical_hash,
    resolve_context_lengths,
    template_variables,
)
from quark.experimental.torch.quant_perf.session.spec import EvalProfile


class PromptTokenizer(VLLM):
    """Use the native template/encoding methods without constructing an engine.

    Only tokenizer state is initialized. This object is used to build requests,
    never passed to the evaluator as an inference backend.
    """

    def __init__(self, model: str, profile: EvalProfile, *, trust_remote_code: bool) -> None:
        model_config = EngineArgs(model=model, trust_remote_code=trust_remote_code).create_model_config()
        self._config = model_config.hf_config
        self._max_length = model_config.max_model_len
        self.add_bos_token = None
        self.custom_prefix_token_id = None
        self.enable_thinking = profile.enable_thinking
        self.chat_template_args = {
            key: value for key, value in profile.chat_template_kwargs.items() if key != "enable_thinking"
        }
        self.tokenizer = configure_pad_token(
            get_tokenizer(model, trust_remote_code=trust_remote_code), model_config=self._config
        )
        options = {"tokenizer": self.tokenizer, "chat_template": None, "tools": None}
        if "model_config" in inspect.signature(resolve_hf_chat_template).parameters:
            options["model_config"] = model_config
        else:
            options["trust_remote_code"] = trust_remote_code
        self.hf_chat_template = resolve_hf_chat_template(**options)
        if not profile.chat_template_kwargs.keys() <= template_variables(self.hf_chat_template or ""):
            raise ValueError("actual chat template does not support the frozen thinking control")
        if profile.think_end_token:
            tokens = self.tokenizer.encode(profile.think_end_token, add_special_tokens=False)
            if self.tokenizer.decode(tokens, skip_special_tokens=False) != profile.think_end_token:
                raise ValueError("tokenizer cannot represent the frozen think_end_token")


def prepare_task_requests(
    task: Any,
    profile: EvalProfile,
    renderer: PromptTokenizer,
    num_samples: int,
) -> tuple[list[int], list[int | None]]:
    """Build/cache exactly the requests the native CLI will consume."""
    if task.get_config("output_type") != "generate_until":
        raise ValueError("accuracy context preparation requires a generate_until task")
    task.set_config("generation_kwargs", profile.gen_kwargs, update=True)
    if task.get_config("num_fewshot") != 0:
        task.set_config("num_fewshot", profile.num_fewshot)
    task.set_fewshot_seed(1234)
    task.build_all_requests(
        limit=num_samples,
        cache_requests=True,
        rewrite_requests_cache=True,
        system_instruction=profile.system_instruction or None,
        apply_chat_template=profile.apply_chat_template,
        fewshot_as_multiturn=profile.apply_chat_template,
        chat_template=renderer.apply_chat_template if profile.apply_chat_template else None,
        tokenizer_name=renderer.tokenizer_name if profile.apply_chat_template else "",
    )
    prompts, kwargs = zip(*(instance.args for instance in task.instances), strict=True)
    lengths = [len(tokens) for tokens in renderer.tok_encode(list(prompts))]
    # Native normalization resolves max_new_tokens/max_tokens aliases as well.
    budgets = [renderer.modify_gen_kwargs(value, default_max_gen_toks=-1)[2] for value in kwargs]
    return lengths, [None if budget == -1 else budget for budget in budgets]


def tokenizer_hash(renderer: PromptTokenizer) -> str:
    tokenizer = renderer.tokenizer
    backend = getattr(tokenizer, "backend_tokenizer", None)
    return _canonical_hash(
        {
            "encoding": json.loads(backend.to_str()) if backend is not None else tokenizer.get_vocab(),
            "special_tokens": {key: str(value) for key, value in tokenizer.special_tokens_map.items()},
            "template": renderer.hf_chat_template or tokenizer.chat_template,
            "thinking": renderer.enable_thinking,
            "chat_template_kwargs": renderer.chat_template_args,
        }
    )


def _request_cache_hashes() -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in Path(cache.PATH).glob("*.pickle")}


def prepare_context(config: dict[str, Any]) -> dict[str, Any]:
    """Prepare a session's requests using the same seeds as the native CLI."""
    random.seed(0)
    np.random.seed(1234)
    torch.manual_seed(1234)
    profile = EvalProfile.from_dict(config["profile"])
    renderer = PromptTokenizer(config["model"], profile, trust_remote_code=config["trust_remote_code"])
    signature = tokenizer_hash(renderer)
    if profile.length_sources.get("max_model_len") == "auto":
        profile = replace(profile, max_model_len=0)
    task = TaskManager().load([profile.task])["tasks"][profile.task]
    lengths, budgets = prepare_task_requests(task, profile, renderer, config["num_samples"])
    profile = resolve_context_lengths(profile, lengths, budgets, renderer.max_length)
    dependencies = {name: version(name) for name in ("lm_eval", "transformers")}
    fingerprint = _canonical_hash(
        {
            "tokenizer": signature,
            "dependencies": dependencies,
            "requests": [
                [
                    instance.doc_id,
                    instance.doc,
                    instance.args,
                    length,
                    profile.max_gen_toks if budget is None else budget,
                ]
                for instance, length, budget in zip(task.instances, lengths, budgets, strict=True)
            ],
        }
    )
    profile = replace(profile, requests_hash=fingerprint, tokenizer=config["model"]).with_computed_hash()
    return {
        "profile": profile.to_dict(),
        "requested_max_gen_toks": profile.requested_max_gen_toks,
        "tokenizer_hash": signature,
        "dependencies": dependencies,
        "num_requests": len(lengths),
        "max_prompt_tokens": max(lengths),
        "supported_context": renderer.max_length,
        "cache_files": _request_cache_hashes(),
    }


@register_model("quark-prepared-vllm")
class PreparedVLLM(VLLM):
    """Validate prepared inputs before loading weights; observe native outputs."""

    statistics: dict[str, Any] = {"num_requests": 0, "length_stops": 0}

    def __init__(self, pretrained: str, **kwargs: Any) -> None:
        if kwargs.get("enable_thinking") and not kwargs.get("think_end_token"):
            raise ValueError("lm-eval requires think_end_token when enable_thinking=True")
        manifest = json.loads(Path(os.environ["QUARK_QUANT_PERF_EVAL_CONTEXT"]).read_text())
        profile = EvalProfile.from_dict(manifest["profile"])
        renderer = PromptTokenizer(pretrained, profile, trust_remote_code=kwargs.get("trust_remote_code", False))
        if tokenizer_hash(renderer) != manifest["tokenizer_hash"]:
            raise ValueError("evaluation tokenizer differs from the frozen source tokenizer")
        if renderer.max_length < profile.max_model_len:
            raise ValueError("exported model context is smaller than the frozen evaluation context")
        if any(version(name) != value for name, value in manifest["dependencies"].items()):
            raise ValueError("evaluation dependencies changed after request preparation")
        if not manifest["cache_files"]:
            raise ValueError("prepared evaluation request cache is empty")
        self._request_cache_files = manifest["cache_files"]
        self._validate_request_cache()
        for key in ("max_model_len", "max_gen_toks"):
            if int(kwargs[key]) != getattr(profile, key):
                raise ValueError(f"{key} differs from the frozen evaluation profile")
        for key in ("enable_thinking", "think_end_token"):
            if kwargs.get(key) != getattr(profile, key):
                raise ValueError(f"{key} differs from the frozen evaluation profile")
        kwargs["tokenizer"] = profile.tokenizer
        kwargs["chat_template_args"] = dict(renderer.chat_template_args)
        super().__init__(pretrained=pretrained, **kwargs)

    def _validate_request_cache(self) -> None:
        if _request_cache_hashes() != self._request_cache_files:
            raise ValueError("prepared evaluation request cache changed or was rebuilt; prepare requests again")

    def generate_until(self, requests: list[Any], disable_tqdm: bool = False) -> list[str]:
        # lm-eval builds task requests after model initialization; reject a cache
        # miss before native generation can truncate or score unfrozen prompts.
        self._validate_request_cache()
        return super().generate_until(requests, disable_tqdm=disable_tqdm)

    def _model_generate(self, requests: Any, generate: bool = False, sampling_params: Any = None) -> Any:
        outputs = super()._model_generate(requests, generate=generate, sampling_params=sampling_params)
        if generate:
            self.statistics["num_requests"] += len(outputs)
            self.statistics["length_stops"] += sum(output.outputs[0].finish_reason == "length" for output in outputs)
            marker = getattr(self, "think_end_token", None)
            if marker:
                for output in outputs:
                    answer = output.outputs[0]
                    if marker not in answer.text:
                        self.statistics.setdefault("invalid_reasoning", []).append(
                            {
                                "request_id": output.request_id,
                                "reason": "missing_end_marker",
                                "finish_reason": answer.finish_reason,
                                "stop_reason": answer.stop_reason,
                                "text": answer.text,
                            }
                        )
                        # Keep the request in scoring; an empty GSM8K answer is invalid.
                        answer.text = ""
        return outputs
