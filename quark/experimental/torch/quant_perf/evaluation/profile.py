#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Deterministic GSM8K profile generation for Quark Quant-Perf's real accuracy gate."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from typing import Any

from quark.experimental.torch.quant_perf.evaluation.execution import subprocess_text
from quark.experimental.torch.quant_perf.session.spec import EvalProfile

EVAL_PROFILE_RESOLVER_VERSION = 7
EVAL_PROFILE_POLICY_VERSION = "quark-quant-perf-gsm8k-profile-v3"
logger = logging.getLogger(__name__)


class InvalidEvalOptions(ValueError):
    """An evaluation option conflicts with the selected model or template."""

    code = "invalid_eval_options"


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest() if value else ""


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def eval_profile_input_hash(
    model_ref: str,
    *,
    discovery: str,
    allow_llm: bool,
    overrides: dict[str, Any],
) -> str:
    """Hash only the inputs that can change profile resolution."""
    return _canonical_hash(
        {
            "model_ref": model_ref,
            "discovery": discovery,
            "allow_llm": allow_llm,
            "overrides": {key: value for key, value in overrides.items() if value is not None},
        }
    )


def load_eval_policy() -> dict[str, Any]:
    path = files("quark.experimental.torch.quant_perf.evaluation").joinpath("policies/gsm8k.json")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("evaluation policy must be a JSON object")
    return value


def resolve_context_lengths(
    profile: EvalProfile,
    prompt_lengths: list[int],
    request_budgets: list[int | None],
    supported_context: int,
) -> EvalProfile:
    """Fit actual requests before loading weights, preserving explicit budgets."""
    context = profile.max_model_len or supported_context
    if not 0 < context <= supported_context or not prompt_lengths:
        raise ValueError(f"invalid evaluation context {context}; supported context is {supported_context}")
    budget = profile.max_gen_toks
    sources = dict(profile.length_sources)
    if sources.get("max_gen_toks") == "default" and not profile.requests_hash:
        available = [
            context - length for length, limit in zip(prompt_lengths, request_budgets, strict=True) if limit is None
        ]
        budget = min([budget, *available])
        if budget != profile.max_gen_toks:
            sources["max_gen_toks"] = "default_capacity_limited"
            logger.warning(
                "Default evaluation output budget reduced from %s to %s tokens by %s context (%s tokens)",
                profile.max_gen_toks,
                budget,
                "explicit" if profile.max_model_len else "model",
                context,
            )
    required = 0
    for index, (length, limit) in enumerate(zip(prompt_lengths, request_budgets, strict=True)):
        generation = budget if limit is None else limit
        if length < 0 or generation <= 0 or length + generation > context:
            raise ValueError(
                f"evaluation context conflict at request {index}: prompt={length}, "
                f"generation={generation}, context={context}; adjust the evaluation settings before retrying"
            )
        required = max(required, length + generation)
    return replace(
        profile,
        max_model_len=profile.max_model_len or min(supported_context, required + 256),
        max_gen_toks=budget,
        requested_max_gen_toks=profile.requested_max_gen_toks or profile.max_gen_toks,
        length_sources=sources,
    ).with_computed_hash()


def prepare_eval_context(
    model_ref: str,
    profile: EvalProfile,
    *,
    num_samples: int,
    artifact_dir: str | Path,
    runtime_python: str = "",
    runtime_env: dict[str, str] | None = None,
    trust_remote_code: bool = False,
) -> EvalProfile:
    """Prepare CPU requests in the selected runtime before scoring/cache lookup."""
    root = Path(artifact_dir) / "requests"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        env = {**os.environ, **(runtime_env or {}), "VLLM_PLUGINS": "", "LM_HARNESS_CACHE_PATH": temporary}
        try:
            result = subprocess.run(
                [
                    runtime_python or sys.executable,
                    "-m",
                    "quark.experimental.torch.quant_perf.evaluation.lm_eval_launcher",
                    "--prepare-context",
                ],
                input=json.dumps(
                    {
                        "model": profile.tokenizer or model_ref,
                        "profile": profile.to_dict(),
                        "num_samples": num_samples,
                        "trust_remote_code": trust_remote_code,
                    }
                ),
                capture_output=True,
                text=True,
                env=env,
                timeout=600,
            )
        except subprocess.TimeoutExpired as error:
            (root / "preparation.log").write_text(subprocess_text(error.stdout) + subprocess_text(error.stderr))
            raise ValueError(f"evaluation request preparation timed out; see {root / 'preparation.log'}") from error
        (root / "preparation.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise ValueError(f"evaluation context preparation failed before loading weights:\n{result.stderr[-6000:]}")
        manifest = json.loads((Path(temporary) / "context.json").read_text())
        resolved = EvalProfile.from_dict(manifest["profile"])
        destination = root / resolved.requests_hash
        shutil.copytree(temporary, destination, dirs_exist_ok=True)
        for path in destination.glob("*.pickle"):
            if path.name not in manifest["cache_files"]:
                path.unlink()
    profile_dir = Path(artifact_dir) / "profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    (profile_dir / "resolved_profile.json").write_text(json.dumps(resolved.to_dict(), indent=2, sort_keys=True))
    return resolved


def _local_model_card(model_ref: str) -> tuple[str, str]:
    path = Path(model_ref) / "README.md"
    if not path.is_file():
        return "", ""
    try:
        return path.read_text(), str(path)
    except OSError:
        return "", ""


def _default_online_model_card(
    model_ref: str,
) -> tuple[str, str]:
    repo_id = model_ref
    revision = None
    local = Path(model_ref)
    if local.is_dir():
        if local.parent.name != "snapshots" or not local.parent.parent.name.startswith("models--"):
            return "", ""
        repo_id = local.parent.parent.name.removeprefix("models--").replace("--", "/")
        revision = local.name
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=repo_id, filename="README.md", revision=revision)
        return (
            Path(path).read_text(),
            f"https://huggingface.co/{repo_id}/raw/{revision or 'main'}/README.md",
        )
    except Exception:
        return "", ""


def _linked_arxiv_url(text: str) -> str:
    match = re.search(
        r"https?://arxiv\.org/(?:abs|html)/([0-9.]+)",
        text,
    )
    return f"https://arxiv.org/html/{match.group(1)}" if match else ""


def _default_paper_loader(url: str) -> str:
    if not url:
        return ""
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def _parse_model_card_command(text: str) -> dict[str, Any]:
    if "lm_eval" not in text and "lm-eval" not in text:
        return {}
    values: dict[str, Any] = {}
    task = re.search(r"--tasks(?:=|\s+)([A-Za-z0-9_,.-]+)", text)
    if task:
        values["task"] = task.group(1).split(",", 1)[0]
    fewshot = re.search(
        r"--num[_-]fewshot(?:=|\s+)(\d+)",
        text,
    )
    if fewshot:
        values["num_fewshot"] = int(fewshot.group(1))
    if "cot" in str(values.get("task", "")).lower():
        values["prompting_strategy"] = "cot"
    return values


def _evaluation_recipe(text: str, profile: EvalProfile) -> dict[str, Any]:
    """Read settings only from one command matching the selected evaluation."""
    command_pattern = r"(?m)^\s*(?:(?:python3?|accelerate\s+launch[^\n]*?)\s+-m\s+)?lm[_-]eval\b([^\n]*)"
    for command in re.findall(command_pattern, text.replace("\\\n", " ")):
        try:
            tokens = shlex.split(command)
        except ValueError:
            continue
        options = {}
        for index, token in enumerate(tokens):
            if token.startswith("--"):
                key, separator, value = token.partition("=")
                options[key.removeprefix("--").replace("-", "_")] = (
                    value
                    if separator
                    else (
                        tokens[index + 1]
                        if index + 1 < len(tokens) and not tokens[index + 1].startswith("--")
                        else True
                    )
                )
        if options.get("tasks") != profile.task:
            continue
        if bool(options.get("apply_chat_template")) != profile.apply_chat_template:
            continue
        if str(options.get("num_fewshot", profile.num_fewshot)) != str(profile.num_fewshot):
            continue
        settings = {}
        for name in ("model_args", "gen_kwargs"):
            value = str(options.get(name, ""))
            try:
                settings.update(json.loads(value))
            except (ValueError, TypeError):
                settings.update(re.findall(r"(?:^|,)\s*(\w+)\s*=\s*([^,]+)", value))
        if (
            "enable_thinking" in settings
            and str(settings["enable_thinking"]).lower() != str(profile.enable_thinking).lower()
        ):
            continue
        result: dict[str, Any] = {
            key: int(settings[key])
            for key in ("max_gen_toks", "max_model_len")
            if str(settings.get(key, "")).isdigit() and int(settings[key]) > 0
        }
        marker = settings.get("think_end_token")
        if isinstance(marker, str):
            with suppress(ValueError, SyntaxError):
                marker = ast.literal_eval(marker)
        if isinstance(marker, str) and marker:
            result["think_end_token"] = marker
        return result
    return {}


def _parse_llm_evidence(
    output: str,
    source_text: str,
) -> dict[str, Any]:
    try:
        row = json.loads(output)
    except (TypeError, json.JSONDecodeError):
        return {}
    if not isinstance(row, dict):
        return {}
    evidence = row.get("evidence_text")
    if not isinstance(evidence, str) or not evidence:
        return {}
    if evidence not in source_text:
        return {}
    values: dict[str, Any] = {}
    task = row.get("task")
    if isinstance(task, str) and task:
        values["task"] = task
    fewshot = row.get("num_fewshot")
    if isinstance(fewshot, int) and fewshot >= 0:
        values["num_fewshot"] = fewshot
    strategy = row.get("prompting_strategy")
    if strategy in {"cot", "direct", "task_default"}:
        values["prompting_strategy"] = strategy
    return values


def _relevant_model_card_text(text: str) -> str:
    lines = text.splitlines()
    keywords = (
        "gsm8k",
        "evaluation",
        "benchmark",
        "few-shot",
        "few shot",
        "chain-of-thought",
        "thinking",
        "lm_eval",
        "lm-eval",
    )
    selected: set[int] = set()
    for index, line in enumerate(lines):
        lowered = line.lower()
        if any(keyword in lowered for keyword in keywords):
            selected.update(range(max(0, index - 2), min(len(lines), index + 3)))
    if not selected:
        return ""
    return "\n".join(lines[index] for index in sorted(selected))[:12000]


def _default_llm_extractor(
    source_text: str,
    context: dict[str, Any],
    *,
    session_dir: Path | None,
) -> str:
    from quark.experimental.torch.quant_perf import config
    from quark.experimental.torch.quant_perf.llm.audit import append_llm_call
    from quark.experimental.torch.quant_perf.llm.client import direct_api_call

    system = (
        "Extract GSM8K evaluation settings from the supplied source. "
        "Return JSON only with optional task, num_fewshot, "
        "prompting_strategy, and required evidence_text copied exactly "
        "from the source. Use null for unsupported fields. Never infer "
        "settings that are not explicitly stated."
    )
    user = json.dumps(
        {
            "context": context,
            "source": source_text,
        },
        sort_keys=True,
    )
    from quark.experimental.torch.quant_perf.llm.usage import Invocation

    usage = Invocation(
        session_dir, stage="profile", call_type="eval_profile_extraction", source="api", model=config.decision_model()
    )
    output = direct_api_call(
        tag="eval_profile_extract",
        system=system,
        user=user,
        max_tokens=768,
        default="",
        usage=usage,
    )
    if session_dir is not None:
        append_llm_call(
            session_dir,
            invocation_id=usage.invocation_id,
            call_type="eval_profile_extraction",
            model=config.decision_model(),
            round_id=0,
            prompt=user,
            output=output,
            outcome="returned" if output else "fallback",
            knowledge_ids=["evaluation.quark.llm-eval-policy.v1"],
        )
    return output


def _load_json(model_ref: str, filename: str) -> dict[str, Any]:
    local = Path(model_ref) / filename
    if local.exists():
        try:
            return json.loads(local.read_text())
        except Exception:
            return {}
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=model_ref, filename=filename)
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


def _load_text(model_ref: str, filename: str) -> str:
    local = Path(model_ref) / filename
    if local.is_file():
        try:
            return local.read_text()
        except OSError:
            return ""
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=model_ref, filename=filename)).read_text()
    except Exception:
        return ""


def template_variables(template: str) -> set[str]:
    """Inspect the template with the same Jinja extensions as Transformers."""
    from jinja2 import meta
    from transformers.utils.chat_template_utils import _compile_jinja_template

    environment = _compile_jinja_template(template).environment
    return meta.find_undeclared_variables(environment.parse(template))


def _chat_template(model_ref: str, tokenizer: dict[str, Any]) -> str:
    template = tokenizer.get("chat_template") or tokenizer.get("default_chat_template")
    if isinstance(template, list):
        template = {entry["name"]: entry["template"] for entry in template}
    if isinstance(template, dict):
        # No tools are passed by the accuracy evaluator; Transformers selects default.
        template = template.get("default")
        if template is None:
            raise ValueError("evaluation requires a default chat template")
    return template or _load_text(model_ref, "chat_template.jinja")


def _resolve_thinking(
    profile: EvalProfile,
    model_ref: str,
    config: dict[str, Any],
    template: str,
    tokenizer: dict[str, Any],
) -> EvalProfile:
    variables = template_variables(template) if profile.apply_chat_template else set()
    toggle = next((key for key in ("enable_thinking", "thinking") if key in variables), None)
    identities: set[str] = set()
    for value in (
        model_ref,
        config.get("_name_or_path"),
        tokenizer.get("name_or_path"),
        tokenizer.get("_name_or_path"),
    ):
        if not isinstance(value, str) or not value:
            continue
        parts = Path(value).parts
        if not parts:
            continue
        identities.update(("/".join(parts[-2:]).lower(), parts[-1].lower()))
        identities.update(
            part.removeprefix("models--").replace("--", "/").lower() for part in parts if part.startswith("models--")
        )
    model_recipe: dict[str, Any] = next(
        (
            recipe
            for name, recipe in load_eval_policy().get("reasoning_models", {}).items()
            if name.lower() in identities or name.rsplit("/", 1)[-1].lower() in identities
        ),
        {},
    )
    model_recipe = (
        model_recipe
        if (
            profile.apply_chat_template
            and model_recipe.get("model_type") == config.get("model_type")
            and model_recipe.get("architecture") in (config.get("architectures") or [])
            and model_recipe.get("think_end_token", "") in template
        )
        else {}
    )
    requested = profile.enable_thinking
    marker = profile.think_end_token or model_recipe.get("think_end_token")
    # A matching recipe can declare a native protocol without a template switch.
    if not marker and "<think>" in template and "</think>" in template:
        marker = "</think>"
    native = bool(model_recipe) or bool(not toggle and (profile.think_end_token or (requested is True and marker)))
    if native and requested is False:
        raise InvalidEvalOptions("cannot disable thinking for this native reasoning model")
    if not native and not toggle and requested is not None:
        raise InvalidEvalOptions("the selected template does not support the requested thinking control")
    enabled = native or requested is True
    if enabled and not marker:
        raise InvalidEvalOptions("thinking requires a verified think_end_token in the template or evaluation recipe")
    kwargs = {toggle: requested} if toggle and requested is not None and not native else {}
    control = "native" if native else toggle or "unknown"
    label = "native" if native else "think" if requested is True else "nothink" if requested is False else "default"
    return replace(
        profile,
        enable_thinking=kwargs.get("enable_thinking"),
        chat_template_kwargs=kwargs,
        thinking_control=control,
        think_end_token=marker if enabled else None,
        profile_id=f"gsm8k-{profile.model_mode}-{label}-{profile.policy_version.rsplit('-', 1)[-1]}",
    ).with_computed_hash()


def build_eval_profile(
    model_ref: str,
    *,
    config_json: dict[str, Any] | None = None,
    tokenizer_config: dict[str, Any] | None = None,
) -> EvalProfile:
    """Build a versioned profile from local or cached model metadata only."""
    config = config_json if config_json is not None else _load_json(model_ref, "config.json")
    tokenizer = tokenizer_config if tokenizer_config is not None else _load_json(model_ref, "tokenizer_config.json")
    raw_text_config = config.get("text_config")
    text_config = raw_text_config if isinstance(raw_text_config, dict) else {}
    chat_template = _chat_template(model_ref, tokenizer)
    name = " ".join(
        str(value)
        for value in (
            model_ref,
            config.get("_name_or_path"),
            tokenizer.get("name_or_path"),
            config.get("model_type"),
        )
        if value
    )

    if chat_template:
        model_mode = "chat"
        reason = "chat_template"
    elif re.search(r"(?:-instruct|-chat|-it)(?:\b|$)", name, re.I):
        model_mode = "chat"
        reason = "model_name"
    else:
        model_mode = "base"
        reason = "fallback_base"

    thinking = False if "enable_thinking" in template_variables(chat_template) else None

    configured_max = config.get("max_position_embeddings") or text_config.get("max_position_embeddings")
    try:
        configured_max = int(configured_max)
    except (TypeError, ValueError):
        configured_max = 8192
    max_model_len = min(8192, configured_max) if configured_max > 0 else 8192

    profile = EvalProfile(
        profile_id="",
        profile_hash="",
        model_mode=model_mode,
        apply_chat_template=bool(chat_template),
        enable_thinking=thinking,
        detection_reason=reason,
        max_model_len=max_model_len,
    ).with_computed_hash()
    return _resolve_thinking(profile, model_ref, config, chat_template, tokenizer)


def resolve_eval_profile(
    model_ref: str,
    *,
    config_json: dict[str, Any] | None = None,
    tokenizer_config: dict[str, Any] | None = None,
    discovery: str = "local",
    allow_llm: bool = True,
    overrides: dict[str, Any] | None = None,
    llm_extractor: Callable[[str, dict[str, Any]], str] | None = None,
    online_loader: Callable[[str], tuple[str, str]] | None = None,
    paper_loader: Callable[[str], str] | None = None,
    artifact_dir: str | Path | None = None,
) -> EvalProfile:
    """Resolve one real-evaluation profile before GPU work.

    Lengths remain provisional until actual requests have been prepared.
    A zero context selects automatic sizing; saved legacy profiles retain
    their explicit lengths.
    """
    if discovery not in {"local", "online", "off"}:
        raise ValueError("eval discovery must be one of: local, online, off")
    config_json = config_json if config_json is not None else _load_json(model_ref, "config.json")
    tokenizer_config = (
        tokenizer_config if tokenizer_config is not None else _load_json(model_ref, "tokenizer_config.json")
    )
    base = build_eval_profile(
        model_ref,
        config_json=config_json,
        tokenizer_config=tokenizer_config,
    )
    policy = load_eval_policy()
    gsm8k = (policy.get("benchmarks") or {}).get("gsm8k") or {}
    policy_id = str(policy["policy_id"])
    policy_sha256 = _canonical_hash(policy)
    values: dict[str, Any] = {
        "schema_version": 2,
        "policy_version": EVAL_PROFILE_POLICY_VERSION,
        "profile_id": "",
        "task": str(gsm8k.get("task") or "gsm8k"),
        "benchmark": "gsm8k",
        "request_type": str(gsm8k.get("request_type") or "generate_until"),
        "num_fewshot": int(gsm8k.get("num_fewshot") or 0),
        "prompting_strategy": str(gsm8k.get("prompting_strategy") or "cot"),
        "metric": str(gsm8k.get("metric") or "exact_match,flexible-extract"),
        "gen_kwargs": dict(gsm8k.get("gen_kwargs") or {"temperature": 0, "top_p": 1}),
        "evaluation_purpose": "quality_gate",
        "settings_source": "quark_policy_default",
        "source_reference": policy_id,
    }
    card_text = ""
    card_path = ""
    online_text = ""
    online_reference = ""
    paper_text = ""
    paper_reference = ""
    evidence: list[dict[str, Any]] = []
    if discovery != "off":
        card_text, card_path = _local_model_card(model_ref)
        card_values = _parse_model_card_command(card_text)
        if card_values:
            values.update(card_values)
            values["settings_source"] = "local_model_card"
            values["source_reference"] = card_path
            evidence.append(
                {
                    "source": card_path,
                    "source_sha256": _sha256_text(card_text),
                    "method": "structured_command",
                    "values": card_values,
                }
            )
        if not card_values and discovery == "online":
            model_card_loader = online_loader or _default_online_model_card
            online_text, online_reference = model_card_loader(model_ref)
            online_values = _parse_model_card_command(online_text)
            if online_values:
                values.update(online_values)
                values["settings_source"] = "online_model_card"
                values["source_reference"] = online_reference
                evidence.append(
                    {
                        "source": online_reference,
                        "source_sha256": _sha256_text(online_text),
                        "method": "structured_command",
                        "values": online_values,
                    }
                )
                card_values = online_values
            if not card_values:
                paper_reference = _linked_arxiv_url(online_text or card_text)
                if paper_reference:
                    paper_fetcher = paper_loader or _default_paper_loader
                    paper_text = paper_fetcher(paper_reference)
        llm_source = paper_text or card_text or online_text
        llm_reference = paper_reference or card_path or online_reference
        if not card_values and allow_llm and llm_source:
            relevant = _relevant_model_card_text(llm_source)
            extractor = llm_extractor
            artifact_root = Path(artifact_dir) if artifact_dir else None
            session_dir = (
                artifact_root.parents[1] if artifact_root is not None and len(artifact_root.parents) > 1 else None
            )
            output = (
                extractor(
                    relevant,
                    {
                        "benchmark": "gsm8k",
                        "model_ref": model_ref,
                    },
                )
                if extractor is not None
                else _default_llm_extractor(
                    relevant,
                    {
                        "benchmark": "gsm8k",
                        "model_ref": model_ref,
                    },
                    session_dir=session_dir,
                )
            )
            llm_values = _parse_llm_evidence(
                output,
                relevant,
            )
            if llm_values:
                values.update(llm_values)
                if paper_reference:
                    values["settings_source"] = "online_paper_llm"
                elif card_path:
                    values["settings_source"] = "local_model_card_llm"
                else:
                    values["settings_source"] = "online_model_card_llm"
                values["source_reference"] = llm_reference
                evidence.append(
                    {
                        "source": llm_reference,
                        "source_sha256": _sha256_text(llm_source),
                        "method": "llm_extraction",
                        "values": llm_values,
                    }
                )
    if overrides:
        override_values = {key: value for key, value in overrides.items() if value is not None}
        if override_values:
            values.update(override_values)
            values["settings_source"] = "user"
            values["source_reference"] = "Quark Quant-Perf CLI override"

    profile = replace(base, **values).with_computed_hash()
    from .health import model_card_reference

    reference = model_card_reference(card_text or online_text)
    if reference is not None:
        profile = replace(
            profile,
            reference_score=reference[0],
            reference_setting=reference[1],
            source_reference=card_path or online_reference,
        )
    length_sources = {"max_model_len": "auto", "max_gen_toks": "default"}
    recipe = _evaluation_recipe(card_text or online_text, profile)
    if "think_end_token" in recipe:
        profile = replace(profile, think_end_token=recipe.pop("think_end_token"))
    template = _chat_template(model_ref, tokenizer_config)
    profile = _resolve_thinking(profile, model_ref, config_json, template, tokenizer_config)
    if profile.thinking_control == "unknown" and ("<think>" in template or "</think>" in template):
        logger.warning("Reasoning protocol is unverified; final-answer marker checks are disabled for %s", model_ref)
    # An unset template switch may default to thinking, so retain its larger budget.
    reasoning_budget = profile.thinking_control == "native" or (
        profile.thinking_control in ("enable_thinking", "thinking")
        and profile.chat_template_kwargs.get(profile.thinking_control) is not False
    )
    lengths = {"max_model_len": 0, "max_gen_toks": 32768 if reasoning_budget else 1024}
    lengths.update(recipe)
    length_sources.update(dict.fromkeys(recipe, "model_card"))
    for key in lengths:
        if (overrides or {}).get(key) is not None:
            lengths[key] = int(overrides[key])
            if lengths[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
            length_sources[key] = "user"
    profile = replace(profile, **lengths, length_sources=length_sources).with_computed_hash()
    if length_sources["max_gen_toks"] != "default":
        profile = replace(
            profile, gen_kwargs={**profile.gen_kwargs, "max_gen_toks": profile.max_gen_toks}
        ).with_computed_hash()
    sources = {
        "model_ref": model_ref,
        "discovery": discovery,
        "local_model_card": {
            "reference": card_path or None,
            "sha256": _sha256_text(card_text),
        },
        "online_model_card": {
            "reference": online_reference or None,
            "sha256": _sha256_text(online_text),
        },
        "online_paper": {
            "reference": paper_reference or None,
            "sha256": _sha256_text(paper_text),
        },
        "quark_policy": {
            "id": policy_id,
            "sha256": policy_sha256,
        },
    }
    evidence_document = {
        "schema_version": 1,
        "sources": sources,
        "evidence": evidence,
    }
    profile = replace(
        profile,
        evidence_hash=_canonical_hash(evidence_document),
    )
    if artifact_dir:
        root = Path(artifact_dir)
        root.mkdir(parents=True, exist_ok=True)
        (root / "sources.json").write_text(json.dumps(sources, indent=2, sort_keys=True))
        (root / "evidence.json").write_text(
            json.dumps(
                evidence_document,
                indent=2,
                sort_keys=True,
            )
        )
        (root / "resolved_profile.json").write_text(json.dumps(profile.to_dict(), indent=2, sort_keys=True))
    return profile
