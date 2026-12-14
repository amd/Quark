#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""direct_ptq: user-specified PTQ, delegated to Quark's own quark-torch-ptq
workflow skill under the parent request authorization.

Design ref: IMPL_SPEC §2.1.1. Quark Quant-Perf does not reimplement quantization
logic here -- it drives the skill via claude_agent_sdk and judges the result
by Quark Quant-Perf's own artifact criterion (§4.6), independent of the skill's
return format.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from quark.experimental.torch.quant_perf import config
from quark.experimental.torch.quant_perf.knowledge import (
    KnowledgeContext,
    KnowledgeRenderer,
    build_knowledge_router,
)
from quark.experimental.torch.quant_perf.knowledge.audit import append_query_audit
from quark.experimental.torch.quant_perf.quantize.artifacts import validate_quant_checkpoint
from quark.experimental.torch.quant_perf.session.spec import Spec, StageError
from quark.experimental.torch.quant_perf.session.state import SessionState

if TYPE_CHECKING:
    from quark.experimental.torch.quant_perf.knowledge.store import ExperienceStore


def check_quant_artifacts(quant_dir: str, *, record_dir: str | None = None) -> dict[str, Any]:
    """Quark Quant-Perf's own artifact judgement (IMPL_SPEC §4.6): does not trust the
    skill's self-reported status, only what actually landed on disk."""
    result = validate_quant_checkpoint(quant_dir)
    if record_dir is not None and result["status"] == "success":
        try:
            record = json.loads((Path(record_dir) / "ptq_result.json").read_text())
            actual = json.loads((Path(quant_dir) / "config.json").read_text())["quantization_config"]
            if (
                record["status"] != "success"
                or record["quantized_model_dir"] != quant_dir
                or record["quantization_config"] != actual
            ):
                raise ValueError("saved PTQ configuration differs from the validated export")
        except (OSError, ValueError, KeyError, TypeError) as error:
            result["status"] = "failed"
            result["errors"].append(f"invalid_ptq_execution_record: {error}")
    return result


def _extract_text(msg: Any) -> str:
    text = ""
    for block in getattr(msg, "content", None) or []:
        block_text = getattr(block, "text", None)
        if block_text:
            text += block_text
    return text


def _load_agent_sdk() -> Any:
    """Load the Agent SDK required by the direct PTQ workflow.

    :return: Imported Agent SDK module.
    :raises StageError: If the Quant-Perf optional dependencies are missing.
    """
    try:
        import claude_agent_sdk as sdk
    except ImportError as error:
        raise StageError(
            "quantize",
            "Direct PTQ requires the Agent SDK from the Quant-Perf optional dependencies. "
            "Install it with `pip install 'amd-quark[quant_perf]'`.",
            code="missing_agent_sdk",
            diagnostic=f"{type(error).__name__}: {error}",
        ) from error
    return sdk


def _build_ptq_prompt(
    spec: Spec,
    session_dir: str,
    *,
    knowledge_text: str = "",
    quark_root: str = "",
    output_dir: str = "",
) -> str:
    # Prompt structure mirrors Hyperloom's quantization-agent pattern
    # (driver/runner.py:build_attempt_prompt): structured "## Run context" block
    # followed by the verbatim user intent as a separate "## Quantization intent"
    # block.  This separation is intentional -- it lets Quark's quark-torch-ptq
    # skill see the raw user request without metadata noise, while still having
    # all the run-time facts it needs (output dir, eval gap, interactive mode).
    #
    # quant_strategy is treated as a free-form intent string normalised by the
    # Quark Quant-Perf request-intake skill before reaching here; it may be anything
    # from "fp8" to
    # "use FP8 for self_attn, MXFP4 for moe experts and mlp, exclude lm_head".
    # Anything not covered (algorithm, per-layer patterns) is left to Quark's
    # skill through the free-form intent -- Quark Quant-Perf never invents defaults.
    ctx_lines = [
        f"- Source model (READ-ONLY, never modify): {spec.model_dir}",
        f"- Output directory (write quantized model here): {output_dir or spec.quant_ckpt_dir}",
        f"- Session artifacts directory: {session_dir}. Write model_analysis.json, quant_plan.json, run_manifest.yaml here.",
        "- Quark execution workspace (session-owned; source checkout remains "
        f"unchanged): {quark_root or config.quark_root()}",
        f"- Acceptable eval gap: {spec.accuracy_gap:.4f} (max relative GSM8K accuracy drop)",
        "- Parent authorization: the user requested execution of this fixed PTQ workflow. "
        "Model, supplied plan choices, and execution within this context are approved; do not ask again. "
        "This authorization does not cover unrelated environment changes or overwriting existing results.",
        "- Child scope: checkpoint export only. The parent handles any requested accuracy and performance evaluation. "
        "Use --skip_evaluation; do not run a separate evaluation. Pass model/output paths and all calibration "
        "parameters explicitly in the CLI command.",
        "- Quantization GPU allocation: inherit the parent's GPU visibility without narrowing it. "
        "Model placement is independent of inference tensor parallelism. Use --device cuda on ROCm.",
        f"- Calibration dataset: {spec.calib_dataset}",
        f"- Number of calibration samples: {spec.num_calib_data} (use exactly this, do NOT use 512 as default)",
        f"- Calibration sequence length: {spec.calib_seqlen}",
        f"- Transformers trust_remote_code: {spec.hf_trust_remote_code}. Apply this explicitly to model and tokenizer "
        "loading; use --no_trust_remote_code when false. This is independent of vLLM's setting.",
    ]
    if spec.kv_cache_scheme:
        ctx_lines.append(f"- KV cache scheme: {spec.kv_cache_scheme}")
    if spec.exclude_layers:
        ctx_lines.append(f"- Exclude layers: {spec.exclude_layers}")

    # Attach pre-computed plan artifacts if they exist (e.g., from a prior interrupted run).
    # The skill can then reuse them and jump directly to Step 3/4 (Manifest → Execute).
    plan_dir = Path(session_dir)
    if (plan_dir / "model_analysis.json").exists():
        ctx_lines.append(
            f"- Pre-computed model analysis (REUSE THIS — skip Step 1 intake): {plan_dir / 'model_analysis.json'}"
        )
    if (plan_dir / "quant_plan.json").exists():
        ctx_lines.append(
            f"- Pre-computed quant plan (REUSE THIS — skip Step 2 planning, adapt "
            f"output_dir to the Output directory above): {plan_dir / 'quant_plan.json'}"
        )

    knowledge_block = ""
    if knowledge_text:
        knowledge_block = (
            "\n\n## Advisory knowledge\n"
            "Use this only to form candidates and checks; Quark Quant-Perf verifiers "
            "remain authoritative.\n"
            f"{knowledge_text}"
        )
    quant_strategy = spec.quant_strategy
    if quant_strategy is None:
        raise ValueError("direct PTQ requires quant_strategy")
    return (
        "Execute the authorized fixed PTQ request using quark-torch-ptq.\n\n"
        "## Run context\n"
        + "\n".join(ctx_lines)
        + "\n\n## Quantization intent (verbatim from user)\n"
        + quant_strategy
        + knowledge_block
        + "\n\nExecution requirements:\n"
        "1. Run ALL workflow steps (Intake → Plan → Manifest → Execute) without stopping.\n"
        "2. Carry the parent's authorization through the workflow checkpoints.\n"
        "3. If pre-computed analysis/plan files are listed in Run context above, READ and "
        "REUSE them; skip the corresponding steps and jump ahead.\n"
        "4. The final step MUST execute the public quark-cli torch-llm-ptq command, in the form the quark-torch-ptq "
        "skill selects (a recipe such as `quark-cli torch-llm-ptq llama`, or the flat command), with evaluation "
        "skipped: --no-evaluate for a recipe, --skip_evaluation for the flat command. A recipe runs in this "
        "session's environment: pass --no-venv, never its own managed environment. Do not stop until "
        ".safetensors files are written to the Output directory.\n"
        "5. Do not launch quantization in the background, detach it, or use a "
        "background wait-loop. Execute the public CLI directly and wait for "
        "its foreground process to exit.\n"
        "6. After the command exits, verify the Output directory contains "
        "config.json and .safetensors files before reporting completion.\n"
        "7. Save ptq_command.json in the Session artifacts directory with the exact command as "
        "an argv array and the observed exit_code. Summarize the chosen config and final outcome."
    )


def _ptq_settings(args: list[str]) -> dict[str, Any]:
    """What ``quark-cli torch-llm-ptq <args>`` runs with, read by the parser quark-cli itself uses: the
    recipe's (``<recipe> --kebab-flags``, through ``RecipeCommand.parse_request``) or the flat command's
    (``--flags``). A repeated flag counts as its last occurrence and an unambiguous prefix as the flag,
    as they do when the command runs; a flag left out takes the command's default."""
    from quark.experimental.cli.core.errors import QuarkCLIError
    from quark.experimental.cli.core.validation import QuarkArgumentParser
    from quark.experimental.cli.subcommands.torch_llm_ptq.command import TorchLLMPTQCommand
    from quark.experimental.cli.torch_llm_ptq import TorchLLM_PTQ_CLI

    names = ("model_dir", "output_dir", "quant_scheme", "dataset", "num_calib_data", "seq_len")
    try:
        if args and not args[0].startswith("-"):
            request = TorchLLMPTQCommand.parse_request(args)
            params = request.params
            return {
                "recipe": request.recipe,
                "evaluate": params.evaluate,  # type: ignore[attr-defined]
                "trust_remote_code": params.trust_remote_code,  # type: ignore[attr-defined]
                "no_venv": request.environment == "current",
                **{name: str(getattr(params, name)) for name in names},
            }
        parser = QuarkArgumentParser(prog="quark-cli torch-llm-ptq", add_help=False)
        TorchLLM_PTQ_CLI.register_subcommand(parser)
        parsed = vars(parser.parse_known_args(args)[0])
    except (QuarkCLIError, SystemExit) as error:  # an unknown recipe, a value the command would reject
        raise ValueError(f"PTQ command arguments do not parse: {error}") from error
    return {
        "recipe": None,
        "evaluate": not parsed["skip_evaluation"],
        "trust_remote_code": not parsed["no_trust_remote_code"],
        "no_venv": False,
        **{name: None if parsed.get(name) is None else str(parsed[name]) for name in names},
    }


def _validate_ptq_record(spec: Spec, session_dir: str, output_dir: Path) -> dict[str, Any]:
    """Validate the recorded public CLI invocation and exported configuration."""
    plan = json.loads((Path(session_dir) / "quant_plan.json").read_text())
    command = json.loads((Path(session_dir) / "ptq_command.json").read_text())
    argv = command["argv"]
    if command["exit_code"] != 0 or not isinstance(argv, list) or not all(isinstance(token, str) for token in argv):
        raise ValueError("PTQ command must record argv and exit_code 0")
    # Identify the public entry point independently of env/Python launch wrappers.
    cli_index = next((index for index, token in enumerate(argv) if Path(token).name == "quark-cli"), -1)
    if cli_index < 0 or argv[cli_index + 1 : cli_index + 2] != ["torch-llm-ptq"]:
        raise ValueError("PTQ command must invoke quark-cli torch-llm-ptq")
    settings = _ptq_settings(argv[cli_index + 2 :])
    if settings["evaluate"] or (not spec.hf_trust_remote_code and settings["trust_remote_code"]):
        raise ValueError("PTQ command must preserve evaluation and remote-code scope")
    if settings["recipe"] is not None and not settings["no_venv"]:
        # A recipe's default environment installs a released amd-quark: the session's Quark would not run.
        raise ValueError("PTQ recipe command must run in the session environment (--no-venv)")
    expected = {
        "model_dir": spec.model_dir,
        "output_dir": str(output_dir),
        "quant_scheme": plan["global_scheme"],
        "dataset": spec.calib_dataset,
        "num_calib_data": str(spec.num_calib_data),
        "seq_len": str(spec.calib_seqlen),
    }
    for name, value in expected.items():
        if settings[name] != value:
            raise ValueError(f"PTQ command --{name.replace('_', '-')} does not match the authorized plan")
    quant_config = json.loads((output_dir / "config.json").read_text())["quantization_config"]
    if quant_config.get("quant_method") != "quark" or not (quant_config.get("global_quant_config") or {}).get("weight"):
        raise ValueError("exported checkpoint must contain a Quark weight quantization configuration")
    return {"quantization_config": quant_config, "command": command}


async def run_ptq(
    spec: Spec,
    session_dir: str,
    *,
    experience_store: ExperienceStore | None = None,
    state: SessionState | None = None,
    quark_root: str = "",
) -> dict[str, Any]:
    """direct_ptq: drives the quark-torch-ptq workflow via
    claude_agent_sdk in YOLO mode, following the instructions in
    skills/quark-torch-ptq/SKILL.md.

    Returns {status: success|failed, quantized_model_dir, agent_summary}.
    """
    sdk = _load_agent_sdk()
    destination = Path(spec.quant_ckpt_dir)
    if destination.exists():
        raise StageError(
            "quantize", f"PTQ output already exists: {destination}; resume its owning session or use a new session"
        )
    attempts = Path(session_dir) / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    output_dir = Path(tempfile.mkdtemp(prefix="ptq-", dir=attempts)) / "quant_ckpt"

    context = KnowledgeContext(
        domain="quantization",
        stage="direct_ptq",
        model_arch=spec.model_arch,
        arch_fingerprint=spec.arch_fingerprint,
        framework=spec.framework,
        gpu_type=spec.gpu_type,
        quant_signature=spec.quant_strategy or "",
        workload={} if spec.quantize_only else {"tp": spec.tp, "isl": spec.isl, "osl": spec.osl},
    )
    bundle = build_knowledge_router(
        experience_store=experience_store,
        state=state,
    ).query(context)
    knowledge_text = KnowledgeRenderer(max_chars=6000).render(bundle)
    append_query_audit(
        session_dir,
        consumer="direct_ptq",
        context_hash=hashlib.sha256(repr(context).encode()).hexdigest(),
        bundle=bundle,
    )
    prompt = _build_ptq_prompt(
        spec,
        session_dir,
        knowledge_text=knowledge_text,
        quark_root=quark_root,
        output_dir=str(output_dir),
    )
    execution_root = quark_root or config.quark_root()
    env = config.build_subprocess_env(foreground_bash_timeout_ms=2 * 60 * 60 * 1000)
    env["QUARK_ROOT"] = execution_root
    env["PYTHONPATH"] = execution_root + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    options = sdk.ClaudeAgentOptions(
        cwd=execution_root,
        skills=["quark-torch-ptq"],  # explicit directory-based discovery
        allowed_tools=["Read", "Write", "Bash"],
        env=env,  # AMD gateway auth for the spawned `claude` CLI
    )

    from quark.experimental.torch.quant_perf.llm.usage import Invocation
    from quark.experimental.torch.quant_perf.llm.usage_adapters import CLAUDE_ADAPTER

    usage = Invocation(session_dir, stage="quantize", call_type="direct_ptq", source="sdk", adapter=CLAUDE_ADAPTER)
    summary_text = ""
    status = "failed"
    agent_error = False
    try:
        async for msg in sdk.query(prompt=prompt, options=options):
            usage.observe_message(msg)
            summary_text += _extract_text(msg)
            agent_error |= bool(getattr(msg, "is_error", False))
        status = "returned"
    finally:
        usage.finish_native(status)

    result = check_quant_artifacts(str(output_dir))
    if agent_error:
        result["status"] = "failed"
        result.setdefault("errors", []).append("agent_execution_failed")
    if result["status"] == "success":
        try:
            result.update(_validate_ptq_record(spec, session_dir, output_dir))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            result["status"] = "failed"
            result.setdefault("errors", []).append(f"invalid_ptq_execution_record: {error}")
    if result["status"] == "success":
        from quark.torch.export.utils import restore_aux_files

        # The CLI may serialize calibration-time tokenizer state after the exporter.
        restore_aux_files(spec.model_dir, output_dir)
        output_dir.rename(destination)
        result["quantized_model_dir"] = str(destination)
    (Path(session_dir) / "ptq_result.json").write_text(json.dumps(result, indent=2) + "\n")
    result["agent_summary"] = summary_text[-2000:]  # kept truncated, used to locate the failing stage
    from quark.experimental.torch.quant_perf.llm.audit import append_llm_call

    append_llm_call(
        session_dir,
        call_type="direct_ptq",
        model="quark-torch-ptq-skill",
        invocation_id=usage.invocation_id,
        round_id=0,
        prompt=prompt,
        output=summary_text,
        outcome=result["status"],
        knowledge_ids=bundle.source_ids,
    )
    return result
