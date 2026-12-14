#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Managed small-kernel fusion after large-kernel candidate retention.

For each candidate the skill proposes a guarded Python dispatch change. Quant-Perf
owns baseline qualification, independent review, numerical execution, quality,
matched traces, ABBA throughput and saving. Fusion's measured non-regression
policy is separate from GEAK's positive-gain keep floor.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import types
from collections.abc import Callable, Collection
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quark.experimental.torch.quant_perf import config
from quark.experimental.torch.quant_perf.evaluation.execution import preparation_timeout_s
from quark.experimental.torch.quant_perf.llm.usage import Invocation
from quark.experimental.torch.quant_perf.llm.usage_adapters import CLAUDE_ADAPTER, collect_session_usage
from quark.experimental.torch.quant_perf.perfopt.collect import select_engine_rank_traces
from quark.experimental.torch.quant_perf.perfopt.fusion_generation import generate_fusion_candidate
from quark.experimental.torch.quant_perf.perfopt.fusion_knowledge import prepare_fusion_knowledge
from quark.experimental.torch.quant_perf.perfopt.fusion_validation import (
    canonical_count_contract,
)
from quark.experimental.torch.quant_perf.pipeline.fusion_policy import (
    FUSION_POLICY,
    FusionEnvironmentError,
    FusionEvidenceError,
    FusionIntegrityError,
    FusionValidationFailure,
)
from quark.experimental.torch.quant_perf.runtime import fusion_verifier
from quark.experimental.torch.quant_perf.runtime.inference import get_backend
from quark.experimental.torch.quant_perf.runtime.profiling import fusion_profile_window
from quark.experimental.torch.quant_perf.runtime.resources import configure_gpu_visibility, single_engine_resources
from quark.experimental.torch.quant_perf.session.persistence import write_json_atomic
from quark.experimental.torch.quant_perf.session.progress import write_progress
from quark.experimental.torch.quant_perf.session.spec import Checkpoint, PerfResult, Spec, StageError
from quark.experimental.torch.quant_perf.workspace.git import SourceSaveResult, save_selected_changes
from quark.experimental.torch.quant_perf.workspace.source_tree import (
    is_generated_workspace_path,
    iter_source_files,
    source_tree_ignore,
)

FUSION_DISABLED_STATE = {"status": "disabled", "reason": "not enabled; pass --kernel-fusion to enable"}

REVIEW_CHECKS = (
    "dependency",
    "quantization_abi",
    "production_entry",
    "guards_fallback",
    "all_outputs_state",
    "compile_graph",
    "native_receipts",
    "microbenchmark",
)
PLAN_REPAIR_GUIDANCE = (
    "Apply the pinned managed-handoff.md Planning contract: declare repair scope before approval; "
    "the complete approved plan, handoff and ledger remain immutable. "
)
FAILED_IMPLEMENTATION_GUIDANCE = (
    "Apply the pinned managed-handoff.md Planning rules for EVERY preserved valid failure. "
    "Cite each bound failed revision and explain the changed production behavior before revalidation. "
)
IMPLEMENTATION_GUIDANCE = (
    "Apply the pinned managed-handoff.md Numerical fixture contract 2. "
    "Read the bound native verifier; the parent owns execution and fixtures expose actual production tensors. "
)


class ReviewRejected(RuntimeError):
    """An independent review completed and reported blocking findings."""

    def __init__(
        self, phase: str, blocking_findings: list[str], fixture_findings: list[dict[str, Any]] | None = None
    ) -> None:
        super().__init__(f"{phase} rejected: {blocking_findings}")
        self.phase = phase
        self.blocking_findings = blocking_findings
        self.fixture_findings = fixture_findings or []


class ReviewIncomplete(RuntimeError):
    """A review delivery omitted a required citation or obligation; not a verdict on the merits."""


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _read_native_result(path: Path) -> dict[str, Any]:
    """Keep missing or malformed parent receipts out of author repair loops."""
    try:
        result = _read(path)
        if not isinstance(result, dict):
            raise ValueError("native result must be a JSON object")
        return result
    except (OSError, ValueError) as error:
        raise FusionEnvironmentError(f"unreadable native verifier result: {path}: {error}") from error


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


PARENT_ARTIFACT_DIRECTORIES = {
    "evidence",
    "revisions",
    "agent-state",
    "harness",
    "before",
    "after",
    "quality",
    "commands",
    "performance",
    "stack-performance",
    "verifier-artifacts",
}


def _fixture_files(root: Path, *, retained_paths: Collection[str] = ()) -> list[Path]:
    """Select candidate-authored Python, excluding parent evidence and runners."""
    retained = [str(Path(name).relative_to(root)) if Path(name).is_absolute() else name for name in retained_paths]
    return sorted(iter_source_files(root, retained_paths=retained, excluded_roots=PARENT_ARTIFACT_DIRECTORIES))


def _verifier_path(root: Path, name: str) -> Path:
    """Reject invalid fixture locations before freezing the plan and after authoring."""
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.suffix != ".py":
        raise RuntimeError("numerical verifier must be a run-local Python fixture")
    if path.relative_to(root).parts[0] in PARENT_ARTIFACT_DIRECTORIES:
        raise RuntimeError("numerical verifier must be outside parent artifact directories")
    if is_generated_workspace_path(path.relative_to(root)):
        raise RuntimeError("numerical verifier must be outside generated cache directories")
    return path


def _verifier_environment(spec: Spec) -> dict[str, str]:
    """Preserve the physical allocation and publish its logical HIP indices."""
    environment = {**os.environ, **spec.runtime_env}
    count = single_engine_resources({"tensor_parallel_size": getattr(spec, "tp", 1), **spec.vllm_engine_options})[
        "local_gpu_count"
    ]
    configure_gpu_visibility(environment, spec.gpu_id, count)
    # A child must not guess a physical HIP index after ROCR already remapped it.
    environment["HIP_VISIBLE_DEVICES"] = ",".join(str(index) for index in range(count))
    return environment


def _copy_analysis_context(root: Path, origin: str) -> dict[str, Any]:
    """Pin proposals and failed execution diagnostics without reusing any gate."""
    if not origin:
        return {}
    source = Path(origin).resolve()
    if not source.is_dir():
        raise ValueError("fusion context directory does not exist: " + origin)
    destination = root / "evidence/prior-analysis"
    destination.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in ("fusion-plan.json", "optimization-ledger.json", "handoff.json"):
        path = source / name
        if path.is_file():
            if path.is_symlink():
                raise ValueError("fusion analysis context must contain regular files")
            copied = destination / name
            copied.write_bytes(path.read_bytes())
            files[name] = _sha(copied)
    if not files:
        raise ValueError("fusion context has no prior planning artifacts")
    # A planner's historical paraphrase can contradict the actual failed run.
    # Preserve failed native evidence for diagnosis, never successful approvals
    # or validation for reuse. All files remain in the protected context tree.
    failure_files = {}
    decision = source / "decision.json"
    if decision.is_symlink():
        raise ValueError("fusion failure context must contain regular files")
    if decision.is_file() and json.loads(decision.read_text()).get("status") in {"rejected", "fault"}:
        diagnostics = [decision, source / "unit-failure.json", source / "unit.json"]
        comparison = source / "trace-comparison.json"
        if comparison.is_symlink():
            raise ValueError("fusion failure context must contain regular files")
        if comparison.is_file() and _read(comparison).get("expectations_passed") is False:
            diagnostics.extend([comparison, source / "trace-comparison.md", source / "mechanism-failure.json"])
        diagnostics.extend(sorted((source / "verifier-artifacts").glob("receipt*.json")))
        for path in diagnostics:
            if not path.is_file():
                continue
            if path.is_symlink():
                raise ValueError("fusion failure context must contain regular files")
            if path.name == "unit.json" and json.loads(path.read_text()).get("passed") is not False:
                continue
            if path.parent.name == "verifier-artifacts":
                returncode = json.loads(path.read_text()).get("returncode")
                if type(returncode) is not int or returncode == 0:
                    continue
            name = str(path.relative_to(source))
            copied = destination / "failed-execution" / name
            copied.parent.mkdir(parents=True, exist_ok=True)
            copied.write_bytes(path.read_bytes())
            failure_files[name] = _sha(copied)
    return {
        "origin": str(source),
        "directory": str(destination),
        "files": files,
        "failed_execution_files": failure_files,
        "acceptance_gates_reused": False,
    }


GRAPH_LAUNCH_NAMES = frozenset({"hipGraphLaunch", "cudaGraphLaunch"})


def _write_graph_window_trace(source: Path, destination: Path) -> dict[str, Any]:
    """Write ``source`` keeping only GPU kernels launched by its graph replays.

    The frozen count contract describes the matched decode graph window. Eager
    kernels elsewhere in the capture (scheduling, KV block setup) vary between
    otherwise identical captures, so they are reported separately instead of
    being attributed to a candidate.

    :param source: Raw Chrome/PyTorch trace (optionally gzip-compressed).
    :param destination: Filtered trace written as plain JSON.
    :return: Window size plus per-family kernel counts outside the replays.
    """
    with gzip.open(source, "rt") if source.suffix == ".gz" else source.open() as stream:
        data = json.load(stream)
    events = data.get("traceEvents", [])
    launches = {
        event.get("args", {}).get("correlation")
        for event in events
        if event.get("name") in GRAPH_LAUNCH_NAMES and event.get("args", {}).get("correlation") is not None
    }
    kept: list[dict[str, Any]] = []
    outside: dict[str, int] = {}
    inside = 0
    for event in events:
        if event.get("cat") != "kernel":
            kept.append(event)
        elif event.get("args", {}).get("correlation") in launches:
            kept.append(event)
            inside += 1
        else:
            name = event.get("name", "")
            outside[name] = outside.get(name, 0) + 1
    if not launches or not inside:
        raise RuntimeError(f"profile has no GPU kernels bound to graph replays: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({**data, "traceEvents": kept}))
    return {
        "source": str(source),
        "source_sha256": _sha(source),
        "graph_launches": len(launches),
        "graph_kernel_events": inside,
        "outside_kernel_events": sum(outside.values()),
        "outside_kernel_families": dict(sorted(outside.items())),
    }


def _git(repo: Path, *arguments: str) -> bytes:
    return subprocess.run(["git", "--literal-pathspecs", *arguments], cwd=repo, capture_output=True, check=True).stdout


def _added_lines(patch: bytes) -> dict[str, set[int]]:
    """New-file line numbers added by a unified git diff, keyed by repository path."""
    added: dict[str, set[int]] = {}
    current: set[int] | None = None
    line_number = 0
    for raw in patch.decode(errors="replace").splitlines():
        if raw.startswith("+++ "):
            target = raw[4:].strip()
            current = added.setdefault(target[2:], set()) if target.startswith("b/") else None
        elif raw.startswith("@@"):
            match = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", raw)
            line_number = int(match.group(1)) if match else 0
        elif current is not None and raw.startswith("+"):
            current.add(line_number)
            line_number += 1
        elif current is not None and raw.startswith(" "):
            line_number += 1
    return added


def _function_body_lines(source: str, filename: str) -> set[int]:
    """Lines executed only when a function is called, not when its module is imported."""
    try:
        code = compile(source, filename, "exec")
    except SyntaxError:
        return set()
    lines: set[int] = set()
    pending = [code]
    while pending:
        current = pending.pop()
        if current.co_flags & inspect.CO_OPTIMIZED:
            lines.update(
                line for _, _, line in current.co_lines() if line is not None and line > current.co_firstlineno
            )
        pending.extend(const for const in current.co_consts if isinstance(const, types.CodeType))
    return lines


def _changed_function_lines(repo: Path, patch: bytes, paths: Collection[str]) -> dict[str, list[int]]:
    """Candidate-added lines inside function bodies, which only a real call can execute."""
    added = _added_lines(patch)
    result = {}
    for name in paths:
        path = repo / name
        if name in added and path.suffix == ".py" and path.is_file():
            result[name] = sorted(added[name] & _function_body_lines(path.read_text(), str(path)))
    return result


def _engagement_families(count_contract: dict[str, Any]) -> dict[str, list[str]]:
    """Kernel families the frozen contract adds or removes, for local engagement checks."""
    contracts = list(count_contract["ranks"].values()) if "ranks" in count_contract else [count_contract]
    increased, decreased = set(), set()
    for contract in contracts:
        for transition in contract.get("transitions", []):
            if transition["after"] > transition["before"]:
                increased.add(transition["family"])
            elif transition["after"] < transition["before"]:
                decreased.add(transition["family"])
    return {"increased": sorted(increased), "decreased": sorted(decreased)}


# Private Quant-Perf skill shipped as package data.
FUSION_SKILL_DIR = Path(__file__).resolve().parents[1] / "skills" / "fusion"
FUSION_SKILL_DIR_ENV = "QUARK_QUANT_PERF_FUSION_SKILL_DIR"


def discover_fusion_skill(spec: Spec) -> Path | None:
    """Packaged fusion instructions, unless explicitly overridden.

    An explicit missing override is an input error; a missing packaged copy
    leaves the optional fusion stage unavailable.
    """
    explicit = spec.fusion_skill_dir or os.getenv(FUSION_SKILL_DIR_ENV, "")
    if explicit:
        selected = Path(explicit).expanduser().resolve()
        if not (selected / "SKILL.md").is_file():
            raise StageError("perfopt", f"fusion skill directory is missing: {explicit}")
        return selected
    return FUSION_SKILL_DIR if (FUSION_SKILL_DIR / "SKILL.md").is_file() else None


def _optional_quark_root() -> Path | None:
    """Wheel installations need no checkout; explicit overrides must be valid."""
    try:
        source = Path(config.quark_root()).expanduser().resolve()
    except config.ConfigError:
        if os.getenv("QUARK_ROOT"):
            raise
        return None
    if os.getenv("QUARK_ROOT") and not (source / "quark").is_dir():
        raise config.ConfigError(f"QUARK_ROOT is not a Quark checkout: {source}")
    return source


def _validate_schema(path: Path, schema: Path) -> dict[str, Any]:
    import jsonschema

    value = _read(path)
    jsonschema.Draft202012Validator(_read(schema)).validate(value)
    return value


def _run_command(
    root: Path,
    name: str,
    argv: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    accepted_returncodes: tuple[int, ...] = (0,),
) -> subprocess.CompletedProcess[str]:
    directory = root / "commands" / name
    directory.mkdir(parents=True, exist_ok=False)
    started = datetime.now(UTC).isoformat()
    receipt: dict[str, Any] = {"argv": argv, "cwd": str(cwd or root), "started_at": started}
    try:
        result = subprocess.run(argv, cwd=cwd or root, env=env, text=True, capture_output=True, timeout=timeout)
        (directory / "stdout.log").write_text(result.stdout)
        (directory / "stderr.log").write_text(result.stderr)
        receipt["returncode"] = result.returncode
        if result.returncode not in accepted_returncodes:
            raise RuntimeError(f"{name} failed, see {directory}")
        return result
    except BaseException as error:
        receipt.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        receipt["finished_at"] = datetime.now(UTC).isoformat()
        write_json_atomic(directory / "receipt.json", receipt)


def _review_response_schema(paths: list[str] | None = None) -> dict[str, Any]:
    """Bind source citations by file and physical lines; the parent extracts quotes."""
    citation_path: dict[str, Any] = {"type": "string"}
    if paths is not None:
        citation_path["enum"] = paths
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["approved", "blocking_findings", "notes", "citations", "summary", "checks"],
        "properties": {
            "approved": {"type": "boolean"},
            "blocking_findings": {"type": "array", "items": {"type": "string"}},
            "fixture_findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["reason", "citation_indices"],
                    "properties": {
                        "reason": {"type": "string", "minLength": 1},
                        "citation_indices": {
                            "type": "array",
                            "minItems": 1,
                            "items": {"type": "integer", "minimum": 0},
                        },
                    },
                },
            },
            "notes": {"type": "array", "items": {"type": "string"}},
            "summary": {"type": "string", "minLength": 1},
            "citations": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["path", "start_line", "end_line"],
                    "properties": {
                        "path": citation_path,
                        "start_line": {"type": "integer", "minimum": 1},
                        "end_line": {"type": "integer", "minimum": 1},
                    },
                },
            },
            "checks": {
                "type": "object",
                "additionalProperties": False,
                "required": list(REVIEW_CHECKS),
                "properties": {
                    name: {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["passed", "citation_indices"],
                        "properties": {
                            "passed": {"type": "boolean"},
                            "citation_indices": {
                                "type": "array",
                                "minItems": 1,
                                "items": {"type": "integer", "minimum": 0},
                            },
                        },
                    }
                    for name in REVIEW_CHECKS
                },
            },
        },
    }


def _copy_runtime_skill(skill: Path, destination: Path) -> None:
    """Freeze runtime assets, preserving helpers supplied by a skill override."""

    def ignore(directory: str, names: list[str]) -> set[str]:
        excluded = {"__pycache__", ".pytest_cache", ".ruff_cache"}
        if Path(directory).resolve() == skill.resolve():
            excluded.update({"tests", "evals", "agents", "skill-card.md", ".gitignore"})
        return excluded.intersection(names)

    shutil.copytree(skill, destination, ignore=ignore)


def _agent(
    spec: Spec,
    root: Path,
    repo: Path,
    phase: str,
    instruction: str,
    *,
    review: bool = False,
    review_paths: list[str] | None = None,
    on_delivery: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Resume candidate-local role conversations; review remains independent."""
    import claude_agent_sdk as sdk

    environment = config.build_subprocess_env({**os.environ, **spec.runtime_env})
    environment.update(ROCR_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1")
    # Keep the transcript with its candidate, including across process/container
    # restarts that mount the same session directory.
    environment["CLAUDE_CONFIG_DIR"] = str(root / "agent-state" / "claude")
    if spec.fusion_max_turns == 0:
        environment["CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"] = "0"
    phase_tools = ["Read", "Glob", "Grep"] if review else ["Read", "Write", "Edit", "Bash", "Glob", "Grep"]
    options: dict[str, Any] = dict(
        cwd=str(repo),
        env=environment,
        model=config.codegen_model(),
        # The explicit phase allowlist grants the required tools without the
        # CLI's root-forbidden permission bypass. Review still exposes no edits.
        permission_mode="acceptEdits",
        tools=phase_tools,
        allowed_tools=phase_tools,
        setting_sources=[],
        mcp_servers={},
        strict_mcp_config=True,
    )
    if spec.fusion_max_turns:
        options["max_turns"] = spec.fusion_max_turns
    if config.claude_bin():
        options["cli_path"] = config.claude_bin()
    if review:
        options["output_format"] = {
            "type": "json_schema",
            "schema": _review_response_schema(review_paths),
        }
    prompt = (
        f"Read and apply {root / 'evidence/skill/SKILL.md'}. Managed phase: {phase}.\n"
        f"Read {root / 'experiment.json'}, {root / 'managed-contract.md'} and "
        f"{root / 'evidence/skill/references/managed-handoff.md'}.\n{instruction}\n"
        "Do not run GPU workloads, background commands, git commits, external evaluations or benchmarks. "
        "Quant-Perf owns formal execution and all acceptance gates. Do not edit parent contracts or historical evidence. "
        "Wait for your work to finish before returning."
    )
    secrets = [
        value
        for key, value in environment.items()
        if len(value) >= 8 and any(marker in key.upper() for marker in ("KEY", "TOKEN", "SECRET", "AUTH"))
    ]

    def redact(value: str) -> str:
        for secret in secrets:
            value = value.replace(secret, "[REDACTED]")
        return value

    receipt: dict[str, Any] = {
        "phase": phase,
        "status": "incomplete",
        "started_at": datetime.now(UTC).isoformat(),
        "max_turns": spec.fusion_max_turns,
        "permission_mode": options["permission_mode"],
        "allowed_tools": options["allowed_tools"],
    }
    tool_names = []
    role = "fixture" if phase.startswith("fixture") else "author" if phase.startswith("implement") else "planner"
    session_path = root / "agent-state" / (role + ".json")
    binding = {
        "repo": str(repo.resolve()),
        "experiment": _sha(root / "experiment.json") if (root / "experiment.json").is_file() else "",
    }
    try:
        saved = _read(session_path) if not review and session_path.is_file() else {}
    except (OSError, ValueError) as error:
        raise FusionIntegrityError("agent conversation identity cannot be read") from error
    if (
        not review
        and session_path.is_file()
        and (
            not isinstance(saved, dict)
            or saved.get("binding") != binding
            or saved.get("role") != role
            or not isinstance(saved.get("session_id"), str)
            or not saved["session_id"]
        )
    ):
        raise FusionIntegrityError("agent conversation has an invalid source/experiment/role binding")
    session_id = saved.get("session_id")
    if session_id:
        prompt = (
            f"Continue your candidate-local {role} conversation. Managed phase: {phase}.\n"
            "The parent has checked the same experiment binding. Reuse the skill/contracts and source facts "
            "already established in this conversation; inspect changed files and the new failure evidence. "
            "Current parent source identity overrides recalled pre-rollback state.\n"
            + instruction
            + "\nDo not run GPU workloads, background commands, commits or external benchmarks. "
            "The parent owns execution and acceptance. Preserve frozen contracts and historical evidence."
        )
    receipt.update(role="reviewer" if review else role, resumed_from=session_id, deliveries=[])

    def remember(message: Any) -> None:
        nonlocal session_id
        identity = getattr(message, "session_id", None)
        if getattr(message, "subtype", None) == "init":
            identity = (getattr(message, "data", None) or {}).get("session_id", identity)
        if isinstance(identity, str) and identity:
            if session_id and identity != session_id:
                raise FusionIntegrityError("SDK returned a different conversation while resuming")
            session_id = identity
            receipt["session_id"] = identity
            if not review:
                write_json_atomic(session_path, {"binding": binding, "session_id": identity, "role": role})

    async def invoke() -> None:
        with (root / f"{phase}.agent.log").open("x") as log, (root / f"{phase}.stderr.log").open("x") as stderr:

            def save_stderr(value: str) -> None:
                stderr.write(redact(value) + "\n")
                stderr.flush()

            delivery_prompt = prompt
            retries = getattr(spec, "fusion_max_delivery_retries", 2)
            for delivery in range(retries + 1):
                call_options = dict(options, stderr=save_stderr)
                if session_id:
                    call_options["resume"] = session_id
                receipt.update(status="incomplete", result=None, turns=None, subtype=None)
                source_ref: dict[str, Any] = {"claude_homes": [environment["CLAUDE_CONFIG_DIR"]]}
                if session_id:
                    previous, _ = collect_session_usage(session_id, claude_homes=source_ref["claude_homes"])
                    source_ref.update(
                        session_id=session_id,
                        exclude_usage_ids=[row["usage_id"] for row in previous if row.get("complete")],
                        exclude_summaries=True,
                    )
                usage = Invocation(
                    spec.session_dir,
                    stage="perfopt",
                    call_type="fusion_" + ("review" if review else role),
                    source="sdk",
                    model=options["model"],
                    adapter=CLAUDE_ADAPTER,
                )
                usage.bind_source(**source_ref)
                failure: Exception | None = None
                try:
                    with usage.track_native():
                        async with sdk.ClaudeSDKClient(options=sdk.ClaudeAgentOptions(**call_options)) as client:
                            await client.query(delivery_prompt)
                            async for message in client.receive_messages():
                                remember(message)
                                usage.observe_message(message)
                                for block in getattr(message, "content", None) or []:
                                    if getattr(block, "name", None):
                                        tool_names.append(block.name)
                                    value = getattr(block, "text", "")
                                    if value:
                                        log.write(redact(value) + "\n")
                                        log.flush()
                                if isinstance(message, sdk.ResultMessage):
                                    receipt.update(
                                        status="failed" if message.is_error else "completed",
                                        turns=message.num_turns,
                                        result=getattr(message, "structured_output", None),
                                        subtype=message.subtype,
                                    )
                                    # These phases expose no background tools. End only
                                    # after the terminal result, not an assistant text.
                                    break
                    if receipt["status"] != "completed":
                        raise RuntimeError(
                            f"fusion {phase} did not complete: {receipt.get('subtype', 'missing result')}"
                        )
                except FusionIntegrityError:
                    raise
                except Exception as error:
                    failure = error
                finally:
                    usage.finish_native("failed" if failure else receipt["status"])
                    # Capture every delivery, including a turn-limit/transport
                    # exception after the author already changed production bytes.
                    checkpoint_error = None
                    try:
                        if on_delivery is not None:
                            on_delivery()
                    except Exception as error:
                        checkpoint_error = error
                    attempt = {
                        "delivery": delivery + 1,
                        "invocation_id": usage.invocation_id,
                        "session_id": session_id,
                        "status": "failed" if failure or checkpoint_error else receipt["status"],
                        "error": redact(str(failure)) if failure else None,
                        "checkpoint_error": redact(str(checkpoint_error)) if checkpoint_error else None,
                        "turns": receipt.get("turns"),
                        "subtype": receipt.get("subtype"),
                    }
                    receipt["deliveries"].append(attempt)
                    write_json_atomic(root / f"{phase}.delivery-{delivery + 1}.json", attempt)
                    if checkpoint_error is not None:
                        raise checkpoint_error
                if failure is None:
                    return
                if delivery == retries or not session_id:
                    raise failure
                delivery_prompt = (
                    "Your previous delivery was interrupted: " + redact(str(failure)) + ".\n"
                    "Continue this SAME task from your conversation and current files. The parent preserved your "
                    "latest owned edits. Complete the outstanding work and return; do not restart discovery, "
                    "change frozen contracts, run GPU work, or reinterpret this delivery fault as a measured failure."
                )

    try:
        asyncio.run(invoke())
        # The SDK adds StructuredOutput to deliver the requested JSON schema.
        source_tools = [name for name in tool_names if not (review and name == "StructuredOutput")]
        if review and any(name not in phase_tools for name in source_tools):
            raise RuntimeError("reviewer used an unauthorized tool")
        return receipt
    except Exception as error:
        receipt.update(status="failed", error_type=type(error).__name__, error=redact(str(error)))
        raise
    finally:
        receipt.update(finished_at=datetime.now(UTC).isoformat(), tool_names=tool_names)
        receipt["exposed_tools"] = phase_tools
        receipt["response_transport_tools"] = [name for name in tool_names if review and name == "StructuredOutput"]
        write_json_atomic(root / f"{phase}.agent-result.json", receipt)


def _valid_failure_review_evidence(root: Path) -> dict[str, list[Path]]:
    """Bind each measured failed implementation and its native verdict for repair review."""
    evidence = {}
    gate_files = {
        "unit": "unit.json",
        "quality": "quality/paired.json",
        "mechanism": "trace-comparison.json",
        "performance": "performance-managed.json",
    }
    for decision in sorted((root / "revisions").glob("revision-*/decision.json")):
        failure = _read(decision)
        if failure.get("validation_outcome") != "valid_fail":
            continue
        archive = decision.parent
        required = {"decision": decision, "implementation": archive / "candidate.diff"}
        gate = gate_files.get(failure.get("failure_phase"))
        if gate:
            required["gate"] = archive / gate
        if failure.get("failure_phase") == "performance" and (archive / "stack-performance.json").is_file():
            required["stack_gate"] = archive / "stack-performance.json"
        for role, path in required.items():
            if not path.is_file():
                raise FusionEvidenceError(f"preserved valid failure lacks review evidence: {path}")
            evidence[f"{archive.name}_{role}"] = [path.resolve()]
    return evidence


def _implementation_review_citation_roles(root: Path, repo: Path, paths: list[Path]) -> dict[str, dict[str, list[str]]]:
    """Require both production source and fixture evidence for path coverage."""
    baseline_root = (root / "evidence/baseline-source").resolve()
    baseline = [path for path in paths if path.is_relative_to(baseline_root) and path.suffix == ".py"]
    candidate = {str((repo / path.relative_to(baseline_root)).resolve()) for path in baseline}
    bound = {str(path) for path in paths}
    production_roles = {
        "current_baseline": sorted(str(path) for path in baseline),
        "candidate_source": sorted(candidate & bound),
        "fixture": sorted({str(path.resolve()) for path in _fixture_files(root)} & bound),
    }
    return {
        **{name: dict(production_roles) for name in ("production_entry", "compile_graph", "microbenchmark")},
        "guards_fallback": {
            "frozen_plan": sorted({str((root / "fusion-plan.json").resolve())} & bound),
            "candidate_source": production_roles["candidate_source"],
            "fixture": production_roles["fixture"],
        },
    }


def _validate_review_response(result: dict[str, Any], schema: dict[str, Any], phase: str) -> None:
    import jsonschema

    try:
        jsonschema.Draft202012Validator(schema).validate(result)
    except jsonschema.ValidationError as error:
        raise RuntimeError(f"{phase} response does not match its frozen schema: {error.message}") from error


def _review(spec: Spec, root: Path, repo: Path, phase: str, paths: list[Path], instruction: str) -> None:
    """Run an independent review, redelivering incomplete responses before a repair is spent.

    Incomplete deliveries (missing obligations, citations or bound evidence roles)
    say nothing about the reviewed source. A fresh independent reviewer receives
    the parent's completeness feedback, bounded by ``fusion_max_delivery_retries``.
    Substantive rejections are never retried here.
    """
    retries = getattr(spec, "fusion_max_delivery_retries", 2)
    feedback = ""
    for attempt in range(retries + 1):
        name = phase if attempt == 0 else f"{phase}-redelivery-{attempt}"
        try:
            _review_once(spec, root, repo, name, paths, instruction + feedback)
            return
        except ReviewIncomplete as error:
            if attempt == retries:
                raise
            feedback = (
                "\nA previous independent review of this same phase was returned by the parent as incomplete, "
                "not rejected on the merits: " + str(error) + ". Deliver a complete review that cites every "
                "required evidence role and passes every obligation only with source-backed citations."
            )


def _review_once(spec: Spec, root: Path, repo: Path, phase: str, paths: list[Path], instruction: str) -> None:
    failure_evidence = _valid_failure_review_evidence(root) if phase.startswith("implementation-review") else {}
    paths = [*paths, *(path for group in failure_evidence.values() for path in group)]
    paths = list(dict.fromkeys(path.resolve() for path in paths))
    before = {str(path): _sha(path) for path in paths}
    citation_roles = (
        _implementation_review_citation_roles(root, repo, paths) if phase.startswith("implementation-review") else {}
    )
    if failure_evidence:
        citation_roles["production_entry"].update(
            {role: [str(path) for path in group] for role, group in failure_evidence.items()}
        )
    write_json_atomic(
        root / f"{phase}.request.json",
        {
            "citation_contract_version": 2,
            "files": before,
            "instruction": instruction,
            "required_citation_roles": citation_roles,
        },
    )
    schema = _review_response_schema(list(before))
    write_json_atomic(root / f"{phase}.response-schema.json", schema)
    receipt = _agent(
        spec,
        root,
        repo,
        phase,
        instruction
        + "\nReview every file in "
        + str(root / f"{phase}.request.json")
        + ". Citation path MUST equal an exact absolute key in request.files, as enumerated in the response schema; "
        "do not use relative paths or cite unlisted files. Cite inclusive 1-based physical start_line/end_line "
        "numbers from Read output. The parent extracts and hashes the original excerpt; do not reproduce or "
        "reformat the source or JSON in the response. "
        "Put only implementation-blocking defects in blocking_findings. Put PASS evidence, observations and "
        "non-blocking caveats in notes. Approve only with empty blocking_findings and every check passed; "
        "For a proven fixture defect, also return fixture_findings with reason and citation_indices pointing "
        "to the defective bound fixture source. Only these source-backed findings can reopen a qualified harness. "
        "Production bugs, environment/bootstrap failures and incomplete reviewer delivery are not fixture defects. "
        "Each check in request.required_citation_roles must cite at least one bound file from every role. "
        "Verify the behavior required by the pinned managed-handoff.md Planning and Numerical fixture sections. "
        + PLAN_REPAIR_GUIDANCE
        + (
            "For production_entry, cite EVERY bound revision decision, failed implementation and gate listed in "
            "request.required_citation_roles, alongside the current source. " + FAILED_IMPLEMENTATION_GUIDANCE
            if failure_evidence
            else ""
        ),
        review=True,
        review_paths=list(before),
    )
    result = receipt.get("result") or {}
    _validate_review_response(result, schema, phase)
    if {str(path): _sha(path) for path in paths} != before:
        raise FusionIntegrityError("review source or verifier changed during review")
    citations = []
    for citation in result.get("citations", []):
        lines = Path(citation["path"]).read_text().split("\n")
        start, end = citation["start_line"], citation["end_line"]
        if citation["path"] not in before or not 1 <= start <= end <= len(lines):
            raise ReviewIncomplete("review contains an unbound or invalid source line range")
        quote = "\n".join(lines[start - 1 : end])
        if not quote.strip():
            raise ReviewIncomplete("review cites only empty source lines")
        citations.append({**citation, "source_sha256": before[citation["path"]], "quote": quote})
    fixture_paths = {str(path.resolve()) for path in _fixture_files(root)}
    fixture_findings = result.get("fixture_findings", [])
    for finding in fixture_findings:
        if any(index >= len(citations) for index in finding["citation_indices"]) or not any(
            citations[index]["path"] in fixture_paths for index in finding["citation_indices"]
        ):
            raise ReviewIncomplete("fixture defect requires bound fixture source citations")
    if result["approved"] is not True or result["blocking_findings"] or fixture_findings:
        write_json_atomic(
            root / f"{phase}.rejection-evidence.json",
            {"citation_contract_version": 2, "citations": citations, "fixture_findings": fixture_findings},
        )
        raise ReviewRejected(phase, list(result["blocking_findings"]), fixture_findings)
    if not result.get("citations"):
        raise ReviewIncomplete("review approval has no source evidence")
    for name in REVIEW_CHECKS:
        check = result.get("checks", {}).get(name, {})
        if (
            check.get("passed") is not True
            or not check.get("citation_indices")
            or any(index >= len(result["citations"]) for index in check["citation_indices"])
        ):
            raise ReviewIncomplete("review omitted a source-backed obligation: " + name)
    runtime_log = str((root / "before/stdout.log").resolve())
    if runtime_log in before and not any(
        citations[index]["path"] == runtime_log for index in result["checks"]["production_entry"]["citation_indices"]
    ):
        raise ReviewIncomplete("production_entry review must cite the actual baseline runtime log")
    for name, roles in citation_roles.items():
        cited_paths = {citations[index]["path"] for index in result["checks"][name]["citation_indices"]}
        for role, allowed_paths in roles.items():
            if not cited_paths.intersection(allowed_paths):
                raise ReviewIncomplete(f"{name} review lacks bound {role} evidence for production path coverage")
    write_json_atomic(root / f"{phase}.source-evidence.json", {"citation_contract_version": 2, "citations": citations})


class FusionStage:
    """One fusion attempt with immutable revision evidence and in-place repairs.

    Standalone, the stage qualifies its own baseline. Inside a
    :class:`FusionCampaign`, later candidates reuse the campaign's fresh A/A
    scores and the latest profile of the current retained source stack.
    """

    def __init__(
        self,
        spec: Spec,
        ckpt: Checkpoint,
        model: str,
        *,
        root: Path | None = None,
        index: int = 1,
        shared: dict[str, Any] | None = None,
        campaign: FusionCampaign | None = None,
        retention_service: Any = None,
    ):
        self.spec, self.ckpt, self.model = spec, ckpt, model
        if retention_service is None:
            from quark.experimental.torch.quant_perf.pipeline.retention import CandidateRetentionService

            retention_service = CandidateRetentionService()
        self.retention_service = retention_service
        self.root = root or Path(spec.session_dir) / "fusion"
        self.index = index
        self.name = f"fusion-{index}"
        self.shared = shared
        self.campaign = campaign
        self.a0: float | None = None
        self.a1: float | None = None
        self.a0_path: Path | None = None
        self.a1_path: Path | None = None
        self.repo = Path(spec.active_framework_repo).resolve()
        self.base = ""
        self.paths: list[str] = []
        self.patch = b""
        self.current = "baseline"
        self.state: dict[str, Any] = {}
        self.phase = "baseline"
        self.summary: dict[str, Any] = {"policy": dict(FUSION_POLICY), "artifacts_dir": str(self.root)}
        self.protected: dict[str, str] = {}
        self.untracked_sources: dict[str, str] = {}
        self.workload: dict[str, Any] | None = None
        self.baseline_inventory: dict[str, str] = {}
        self.tracked_files: list[str] = []
        self.device_identity: dict[str, Any] | None = None
        self.measured_sources: dict[str, str] = {}
        self.saved: SourceSaveResult | None = None
        self.implementation_started = False
        self.revision = 1
        self.plan_reviewed = False
        self.trace: Path | None = None
        self.previous_failure: dict[str, Any] | None = None
        self.recovery_binding = ""
        self.harness_files: dict[str, str] = {}

    @staticmethod
    def backend() -> Any:
        return get_backend("vllm")

    @staticmethod
    def save_source(*arguments: Any, **options: Any) -> SourceSaveResult:
        return save_selected_changes(*arguments, **options)

    def current_recovery_binding(self) -> str:
        """Bind reusable A/A/profile evidence to checkpoint, runtime and workload."""
        files = {}
        for path in sorted(Path(self.model).rglob("*")):
            if path.is_file():
                stat = path.stat()
                files[str(path.relative_to(self.model))] = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]
        keys = (
            "runtime_python",
            "runtime_env",
            "gpu_type",
            "gpu_id",
            "tp",
            "isl",
            "osl",
            "bench_concurrency",
            "gsm8k_num_samples",
            "accuracy_gap",
            "baseline_floor",
            "fusion_aa_max_absolute_difference",
            "fusion_max_absolute_accuracy_drop",
            "vllm_engine_options",
        )
        payload = {key: getattr(self.spec, key, None) for key in keys}
        payload["model_files"] = files
        payload["eval_profile"] = self.spec.eval_profile.to_dict() if self.spec.eval_profile else None
        from quark.experimental.torch.quant_perf.runtime.fusion_binding import runtime_binding

        payload["native_runtime"] = runtime_binding(self.spec)
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    def save_attempt(self) -> None:
        if not self.base or not self.state:
            return
        fields = (
            "base",
            "paths",
            "current",
            "state",
            "summary",
            "protected",
            "untracked_sources",
            "workload",
            "baseline_inventory",
            "tracked_files",
            "device_identity",
            "measured_sources",
            "a0",
            "a1",
            "implementation_started",
            "revision",
            "plan_reviewed",
            "previous_failure",
            "recovery_binding",
            "harness_files",
        )
        data = {name: getattr(self, name) for name in fields}
        data.update(
            saved=self.saved.to_dict() if self.saved else None,
            a0_path=str(self.a0_path) if self.a0_path else None,
            a1_path=str(self.a1_path) if self.a1_path else None,
            trace=str(self.trace) if self.trace else None,
        )
        write_json_atomic(self.root / "attempt-checkpoint.json", data)

    def load_attempt(self) -> None:
        data = _read(self.root / "attempt-checkpoint.json")
        for name, value in data.items():
            if name == "saved":
                self.saved = SourceSaveResult(**value) if value else None
            else:
                setattr(self, name, Path(value) if name in {"a0_path", "a1_path", "trace"} and value else value)
        self.patch = (self.root / "candidate.diff").read_bytes() if (self.root / "candidate.diff").is_file() else b""
        self.check_integrity()
        if self.summary.get("status") in {"saving", "retained"}:
            self.recover_source_save()
            if self.saved and self.saved.success:
                self.current = "saved"
                self.assert_saved_source()
                return
        # A managed cleanup restores B0 on faults; an interrupted process may
        # have left the exact known candidate applied. Preserve any other drift.
        observed = _git(self.repo, "diff", "--no-ext-diff", "--binary", self.base, "--")
        if self.current == "campaign_baseline" and self.campaign is not None:
            baseline = self.campaign.summary["baseline_commit"]
            expected = _git(self.repo, "diff", "--no-ext-diff", "--binary", self.base, baseline, "--")
            if observed != expected or _git(self.repo, "rev-parse", "HEAD").decode().strip() != self.base:
                raise StageError("perfopt", "interrupted cumulative ABBA has unknown source drift")
            paths = _git(self.repo, "diff", "--name-only", self.base, baseline, "--").decode().splitlines()
            if paths:
                _git(self.repo, "restore", "--source", self.base, "--worktree", "--", *paths)
            observed = b""
        if observed not in (b"", self.patch):
            raise StageError("perfopt", "cannot resume fusion with unknown source drift")
        self.current = "candidate" if observed else "baseline"
        self.restore_failed_candidate()
        self.summary.pop("repair_unchanged", None)

    def archive_revision(self) -> Path:
        """Move mutable artifacts into history before allowing a repair."""
        self.check_integrity()
        archive = self.root / "revisions" / f"revision-{self.revision:04d}"
        archive.mkdir(parents=True, exist_ok=False)
        pinned = {
            "experiment.json",
            "managed-contract.md",
            "fusion-plan.json",
            "optimization-ledger.json",
            "handoff.json",
            "expected-counts.json",
            "skill-provenance.json",
        }
        excluded = {"evidence", "revisions", "before", "quality", "attempt-checkpoint.json", "agent-state", "harness"}
        for path in list(self.root.iterdir()):
            if path.name in pinned:
                shutil.copy2(path, archive / path.name)
            elif path.name not in excluded:
                shutil.move(str(path), archive / path.name)
        qualified = self.state["stages"]["baseline"]["status"] == "pass"
        if (self.root / "before").exists():
            if qualified:
                shutil.copytree(self.root / "before", archive / "before", copy_function=os.link)
            else:
                shutil.move(str(self.root / "before"), archive / "before")
        if (self.root / "quality").exists():
            (archive / "quality").mkdir()
            for path in (self.root / "quality").iterdir():
                if qualified and path.name in {"A0", "A1"}:
                    shutil.copytree(path, archive / "quality" / path.name, copy_function=os.link)
                else:
                    shutil.move(str(path), archive / "quality" / path.name)
        # Only the explicitly reviewed fixture files become editable again.
        for path in list(self.protected):
            relative = Path(path).relative_to(self.root) if Path(path).is_relative_to(self.root) else None
            if relative is not None and relative.parts[0] not in excluded | pinned and path not in self.harness_files:
                del self.protected[path]
        for path in _fixture_files(
            archive, retained_paths=[str(Path(name).relative_to(self.root)) for name in self.harness_files]
        ):
            relative = path.relative_to(archive)
            destination = self.root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        if (archive / "candidate.diff").is_file():
            shutil.copy2(archive / "candidate.diff", self.root / "candidate.diff")
        manifest = {str(path.relative_to(archive)): _sha(path) for path in archive.rglob("*") if path.is_file()}
        write_json_atomic(archive / "manifest.json", manifest)
        self.protect([path for path in archive.rglob("*") if path.is_file()])
        return archive

    def source_inventory(self) -> dict[str, str]:
        tracked = set(_git(self.repo, "ls-files", "-z").decode().split("\0"))
        return {
            str(path.relative_to(self.repo)): _sha(path)
            for path in iter_source_files(self.repo, retained_paths=self.untracked_sources)
            if str(path.relative_to(self.repo)) not in tracked
        }

    def capture_author_patch(self) -> None:
        """Checkpoint the latest owned bytes at every author delivery boundary."""
        count_path = self.root / "expected-counts.json"
        plan_path = self.root / "fusion-plan.json"
        if count_path.is_file() and plan_path.is_file():
            expected = canonical_count_contract(
                _read(plan_path)["validation"]["expected_kernel_transition"], self.spec.tp
            )
            if _read(count_path) != expected:
                raise FusionIntegrityError("implementation changed the frozen kernel-count contract")
            # Preserve the existing allowance for whitespace-only JSON repairs.
            self.protect([count_path])
        self.check_integrity()
        if (
            self.harness_files
            and {str(path): _sha(path) for path in _fixture_files(self.root, retained_paths=self.harness_files)}
            != self.harness_files
        ):
            raise FusionIntegrityError("author changed the frozen fixture inventory")
        if _git(self.repo, "rev-parse", "HEAD").decode().strip() != self.base:
            raise FusionIntegrityError("author changed the baseline HEAD")
        if _git(self.repo, "diff", "--cached", "--binary", "--"):
            raise FusionIntegrityError("author changed the baseline index")
        paths = _git(self.repo, "diff", "--name-only", self.base, "--").decode().splitlines()
        if set(paths) - set(self.paths):
            raise FusionIntegrityError("author changed source outside the approved files")
        patch = _git(self.repo, "diff", "--no-ext-diff", "--binary", self.base, "--")
        destination = self.root / "candidate.diff"
        temporary = destination.with_suffix(".tmp")
        temporary.write_bytes(patch)
        temporary.replace(destination)
        self.patch = patch
        self.current = "candidate" if patch else "baseline"
        self.measured_sources = {name: _sha(self.repo / name) for name in self.paths}
        self.save_attempt()

    def verifier_request(self, handoff: dict[str, Any], root: Path) -> dict[str, Any]:
        from quark.experimental.torch.mix_precision.vllm_args import VllmArgs

        # Reparse original CLI input in the worker: snapshots of native config
        # objects are reporting values, not reconstructible constructor arguments.
        if self.workload is None or "engine_args" not in self.workload:
            raise FusionEvidenceError("native workload engine configuration is required for fixture verification")
        defaults = {
            key: value
            for key, value in self.workload.get("engine_args", {}).items()
            if key not in self.spec.vllm_engine_options and key != "worker_extension_cls"
        }
        request = {
            "root": str(root),
            "model": self.model,
            "tp": self.spec.tp,
            "engine_request": VllmArgs(self.spec.inference_vllm_args, defaults=defaults).to_dict(),
            "fixture": str(_verifier_path(self.root, handoff["verifier"])),
            "sources": {"baseline": str(self.root / "evidence/baseline-source"), "candidate": str(self.repo)},
            "source_paths": self.paths,
            "cases": handoff["cases"],
            "worker_timeout_seconds": preparation_timeout_s(
                _verifier_environment(self.spec), self.model, engine_options=self.spec.vllm_engine_options
            ),
        }
        count_contract = self.root / "expected-counts.json"
        if self.patch:
            # The candidate run must prove that frozen cases reach the changed
            # production code, and that fused/fallback cases launch the kernels
            # the frozen count contract predicts.
            request["candidate_changed_lines"] = _changed_function_lines(self.repo, self.patch, self.paths)
            if count_contract.is_file():
                request["engagement_families"] = _engagement_families(_read(count_contract))
        return request

    def prepare_harness(self, handoff: dict[str, Any], plan_paths: list[Path]) -> None:
        """Have a separate engineer qualify B0 fixtures before editing production."""
        failure = self.previous_failure or {}
        repair = (
            failure.get("validation_outcome") == "invalid_execution"
            and failure.get("repair_owner") == "fixture"
            and failure.get("failure_kind") != "environment"
        )
        if self.harness_files and not repair:
            self.check_integrity()
            return
        # Old attempts may have fixtures without the new qualification receipt.
        # Only this dedicated phase may edit them; production stays at B0.
        self.assert_source(False)
        retained = list(self.harness_files)
        for path in _fixture_files(self.root, retained_paths=retained):
            self.protected.pop(str(path), None)
        self.harness_files = {}
        self.record("fixture", "benchmark engineer prepares the model fixture against frozen B0")
        before = _git(self.repo, "diff", "--binary", self.base, "--")
        try:
            _agent(
                self.spec,
                self.root,
                self.repo,
                "fixture",
                "You are the Benchmark/Fixture Engineer. Write or repair ONLY the run-local fixture and its helpers. "
                "Do not edit production source. The parent runs every frozen case on B0 before implementation. "
                "Prepare both arm call sites from the approved plan, deferring candidate-only symbol lookup until "
                "build_case receives arm=candidate. Reuse the actual model entry, VllmConfig and production "
                "compile/graph configuration recorded in before/managed-source-and-workload.json. "
                "The fixture will be frozen for the optimization engineer. No GPU access; return for parent execution. "
                + ("Previous feedback: " + json.dumps(failure, ensure_ascii=False) if failure else "")
                + "\n"
                + IMPLEMENTATION_GUIDANCE
                + prepare_fusion_knowledge(self, "fixture"),
            )
        finally:
            self.check_integrity()
            if (
                _git(self.repo, "rev-parse", "HEAD").decode().strip() != self.base
                or _git(self.repo, "diff", "--binary", self.base, "--") != before
                or _git(self.repo, "diff", "--cached", "--binary", "--")
            ):
                raise FusionIntegrityError("fixture engineer changed production source or index")
        verifier = _verifier_path(self.root, handoff["verifier"])
        if not verifier.is_file():
            raise FusionEvidenceError("fixture engineer did not deliver the numerical fixture")
        fixtures = _fixture_files(self.root, retained_paths=retained)
        self.record("fixture_review", "independent review of B0 fixture coverage and production entry")
        _review(
            self.spec,
            self.root,
            self.repo,
            "fixture-review",
            [*plan_paths, *fixtures, Path(fusion_verifier.__file__).resolve()],
            "Review the B0 harness before production edits. Check the complete frozen cases, original producer/"
            "consumer sequence, actual model initialization, all tensor/state observations and production compile/"
            "graph entry. Candidate source does not exist yet: this approval qualifies only the baseline fixture; "
            "candidate ABI and engagement receive a separate implementation review.\n" + IMPLEMENTATION_GUIDANCE,
        )
        self.protect(fixtures)
        directory = self.root / "harness" / f"preparation-{self.revision:04d}"
        directory.mkdir(parents=True, exist_ok=False)
        request = directory / "request.json"
        write_json_atomic(request, self.verifier_request(handoff, directory))
        self.protect([request])
        self.record("fixture_baseline", "parent executes every frozen B0 case on all TP ranks")
        try:
            _run_command(
                self.root,
                "fixture-baseline",
                [
                    self.spec.runtime_python or sys.executable,
                    str(Path(fusion_verifier.__file__).resolve()),
                    "--request",
                    str(request),
                    "--baseline-fixture",
                ],
                cwd=self.repo,
                env=_verifier_environment(self.spec),
            )
            result = _read_native_result(directory / "baseline-fixture.json")
            if result.get("passed") is not True or result.get("mode") != "baseline_fixture":
                raise FusionEvidenceError("B0 fixture qualification did not pass")
        except Exception as error:
            result_path = directory / "baseline-fixture.json"
            self.summary["native_failure"] = {"result": str(result_path)}
            result = _read_native_result(result_path)
            self.summary["native_failure"] = {"result": str(result_path), **result}
            if result.get("failure_kind") == "baseline_nondeterminism":
                # B0 cannot reproduce itself under the frozen output policy. No
                # candidate result exists yet, so the plan's comparison policy is
                # repaired from B0-only evidence rather than judged later.
                self.summary["repair_owner"] = "plan"
                raise FusionEvidenceError(
                    "frozen comparison policy is unsatisfiable by B0 itself: " + str(result.get("error"))
                ) from error
            if result.get("mode") != "baseline_fixture" or result.get("failure_phase") not in {
                "fixture",
                "execute",
                "outputs",
                "timing",
                "determinism",
            }:
                raise FusionEnvironmentError(
                    "B0 verifier infrastructure failed before fixture qualification: "
                    + str(result.get("native_error_message") or result.get("error") or error)
                ) from error
            self.summary["repair_owner"] = "fixture"
            raise
        finally:
            self.assert_source(False)
            self.protect([path for path in directory.rglob("*") if path.is_file()])
        self.harness_files = {str(path): _sha(path) for path in fixtures}
        write_json_atomic(
            self.root / "harness" / "binding.json",
            {
                "fixtures": self.harness_files,
                "baseline_commit": self.base,
                "qualification": str(directory / "baseline-fixture.json"),
            },
        )
        self.save_attempt()

    def protect(self, paths: list[Path]) -> None:
        self.protected.update({str(path): _sha(path) for path in paths})
        write_json_atomic(self.root / "evidence/protected-files.json", self.protected)

    def check_integrity(self) -> None:
        if self.recovery_binding and self.current_recovery_binding() != self.recovery_binding:
            raise FusionIntegrityError(
                "checkpoint, runtime or workload changed; baseline evidence needs requalification"
            )
        for filename, digest in self.protected.items():
            path = Path(filename)
            if not path.is_file():
                raise FusionIntegrityError(f"parent-pinned evidence missing or not a file: {path}")
            observed = _sha(path)
            if observed != digest:
                raise FusionIntegrityError(
                    f"parent-pinned evidence changed: {path} (expected sha256={digest}, observed sha256={observed})"
                )
        experiment_path = self.root / "experiment.json"
        native_binding = _read(experiment_path).get("native_verifier") if experiment_path.is_file() else None
        if native_binding is not None:
            driver = Path(fusion_verifier.__file__).resolve()
            if native_binding != {"path": str(driver), "sha256": _sha(driver)}:
                raise FusionIntegrityError("imported native verifier differs from the frozen driver binding")
        if self.source_inventory() != self.untracked_sources:
            raise FusionIntegrityError("unapproved untracked Python source added or changed")
        baseline = self.root / "evidence/baseline-source"
        if (
            self.baseline_inventory
            and {
                str(path.relative_to(baseline)): _sha(path)
                for path in iter_source_files(baseline, retained_paths=self.baseline_inventory)
            }
            != self.baseline_inventory
        ):
            raise FusionIntegrityError("frozen B0 source inventory changed")

    def record(self, status: str, reason: str = "", **facts: Any) -> None:
        self.summary.update(status=status, reason=reason, **facts)
        self.publish()
        label = f"kernel fusion {self.name}" if self.campaign else "kernel fusion"
        write_progress(self.spec.session_dir, stage="perfopt", stage_detail=f"{label}: {status}: {reason}")

    def publish(self) -> None:
        self.summary.update(attempt_id=self.name, revision=self.revision)
        self.save_attempt()
        if self.campaign is not None:
            self.campaign.publish(self)
        else:
            self.ckpt.state["kernel_fusion"] = dict(self.summary)
            self.ckpt.save()

    def adopt_before(self, source: Path) -> Path:
        """Reuse the current stack's latest profile after binding it to live source."""
        directory = self.root / "before"
        shutil.copytree(source, directory)
        observation = _read(directory / "managed-source-and-workload.json")
        self.workload = observation["workload"]
        workers = observation["worker_observations"]
        if self.spec.tp > 1:
            if len(workers) != 2 * self.spec.tp:
                raise RuntimeError("shared profile lacks both observations for every TP rank")
            before = self.worker_ranks(workers[: self.spec.tp])
            after = self.worker_ranks(workers[self.spec.tp :])
            identities = {}
            for rank in range(self.spec.tp):
                identity = self.worker_device(before[rank], rank)
                if self.worker_device(after[rank], rank) != identity:
                    raise RuntimeError("shared profile worker device changed across observations")
                identities[str(rank)] = identity
            self.device_identity = {"ranks": identities}
        for worker in workers:
            for loaded in worker.get("loaded_python", []):
                path = Path(loaded["path"])
                if path.is_relative_to(self.repo) and (not path.is_file() or _sha(path) != loaded["sha256"]):
                    raise RuntimeError("shared profile no longer matches the current retained source stack")
            if self.spec.tp == 1:
                self.device_identity = {
                    field: worker.get(field) for field in ("device", "gpu_name", "gpu_arch", "pci_bus_id", "uuid")
                }
        window = _read(directory / "window.json")
        if self.spec.tp > 1 and (
            window.get("tp") != self.spec.tp or set(window.get("ranks", {})) != {str(r) for r in range(self.spec.tp)}
        ):
            raise RuntimeError("shared profile lacks the complete frozen TP trace window")
        for record in window.get("ranks", {}).values():
            path = (directory / record["path"]).resolve()
            if (
                not path.is_relative_to(directory.resolve())
                or not path.is_file()
                or _sha(path) != record["trace_sha256"]
            ):
                raise RuntimeError("shared TP profile trace is missing or changed")
        digest = window["trace_sha256"]
        if window.get("ranks"):
            ranked = select_engine_rank_traces(
                [directory / row["path"] for row in window["ranks"].values()], self.spec.tp
            )
            if any(ranked[int(rank)] != directory / row["path"] for rank, row in window["ranks"].items()):
                raise RuntimeError("shared profile trace belongs to another TP rank")
            traces = [ranked[0]]
            if _sha(traces[0]) != digest:
                raise RuntimeError("shared rank-0 profile digest differs from its window")
        else:
            traces = [path for path in directory.rglob("*") if path.is_file() and _sha(path) == digest]
        if len(traces) != 1:
            raise RuntimeError("shared profile trace is missing or ambiguous")
        write_json_atomic(directory / "adopted-from.json", {"source": str(source), "trace_sha256": digest})
        return traces[0]

    def stage(self, name: str, status: str, reason: str, artifacts: list[Path] | None = None, **facts: Any) -> None:
        self.phase = name
        if name == "quality" and status != "not_run":
            facts.setdefault("acceptance_mode", "real")
        if name == "performance" and status != "not_run":
            facts.setdefault("scope", "target")
        self.state["stages"][name] = {
            "status": status,
            "reason": reason,
            "artifacts": [
                {"path": str(path.relative_to(self.root)), "sha256": _sha(path)} for path in (artifacts or [])
            ],
            **facts,
        }
        write_json_atomic(self.root / "run-state.json", self.state)

    def assert_source(self, candidate: bool) -> None:
        self.check_integrity()
        if _git(self.repo, "rev-parse", "HEAD").decode().strip() != self.base:
            raise FusionIntegrityError("fusion source HEAD drifted before saving")
        expected = self.patch if candidate else b""
        if _git(self.repo, "diff", "--no-ext-diff", "--binary", "HEAD", "--") != expected:
            raise FusionIntegrityError("fusion source differs from the bound baseline/candidate")

    def activate(self, candidate: bool) -> None:
        if self.current == ("candidate" if candidate else "baseline"):
            self.assert_source(candidate)
            return
        if candidate:
            self.assert_source(False)
            subprocess.run(
                ["git", "apply", str(self.root / "candidate.diff")], cwd=self.repo, check=True, capture_output=True
            )
            self.current = "candidate"
        else:
            self.assert_source(True)
            _git(self.repo, "restore", "--source", self.base, "--worktree", "--", *self.paths)
            self.current = "baseline"
        self.assert_source(candidate)

    def measure_cumulative_stack(self) -> dict[str, Any] | None:
        """Compatibility entry point for the shared verifier's cumulative gate."""
        from quark.experimental.torch.quant_perf.pipeline.fusion_validation import FusionVerificationService

        return FusionVerificationService().measure_cumulative_stack(self)

    def expected_sources(self) -> dict[str, str]:
        paths = ["vllm/__init__.py", *self.paths]
        return {str(self.repo / name): _sha(self.repo / name) for name in paths}

    def assert_saved_source(self) -> None:
        """Bind promotion to the saved HEAD, clean index and measured live bytes."""
        self.check_integrity()
        if self.saved is None or not self.saved.success:
            raise RuntimeError("source saving did not complete")
        if _git(self.repo, "rev-parse", "HEAD").decode().strip() != self.saved.head_after:
            raise RuntimeError("saved source HEAD changed before promotion")
        if _git(self.repo, "diff", "--binary", "HEAD", "--") or _git(self.repo, "diff", "--cached", "--binary", "--"):
            raise RuntimeError("saved worktree or index differs from measured source")
        if {name: _sha(self.repo / name) for name in self.paths} != self.measured_sources:
            raise RuntimeError("saved live source bytes differ from measured candidate")

    def recover_source_save(self) -> None:
        """Recognize only the journaled commit; finish its selected index update."""
        receipt = self.root / "save-result.json"
        if receipt.is_file():
            self.saved = SourceSaveResult(**_read(receipt))
        head = _git(self.repo, "rev-parse", "HEAD").decode().strip()
        if head == self.base:
            return
        saved = self.saved
        if (
            not saved
            or saved.head_before != self.base
            or saved.selected_paths != self.paths
            or not saved.expected_tree
            or _git(self.repo, "rev-parse", head + "^").decode().strip() != self.base
            or _git(self.repo, "rev-parse", head + "^{tree}").decode().strip() != saved.expected_tree
            or _git(self.repo, "show", "-s", "--format=%B", head).decode().strip() != saved.commit_message
            or _git(self.repo, "diff", "--no-ext-diff", "--binary", self.base, head, "--") != self.patch
        ):
            raise StageError("perfopt", "unknown HEAD drift preserved during fusion save recovery")
        indexed = _git(self.repo, "diff", "--cached", "--name-only").decode().splitlines()
        if set(indexed) - set(self.paths) or _git(self.repo, "diff", "--binary", "HEAD", "--"):
            raise StageError("perfopt", "post-save source/index drift preserved")
        for name in indexed:
            if _git(self.repo, "show", ":" + name) not in (
                _git(self.repo, "show", self.base + ":" + name),
                _git(self.repo, "show", head + ":" + name),
            ):
                raise StageError("perfopt", "unknown selected index bytes preserved")
        _git(self.repo, "restore", "--source", head, "--staged", "--", *self.paths)
        saved.head_after = head
        saved.committed = saved.index_synchronized = saved.success = True
        saved.failure_step = ""
        write_json_atomic(receipt, saved.to_dict())
        self.save_attempt()

    def restore_failed_candidate(self) -> None:
        """Restore only known owned changes; preserve unknown source/HEAD drift."""
        if not self.patch or not self.paths or self.current == "baseline":
            return
        head = _git(self.repo, "rev-parse", "HEAD").decode().strip()
        if head == self.base:
            if _git(self.repo, "diff", "--no-ext-diff", "--binary", "HEAD", "--") != self.patch:
                raise StageError("perfopt", "unknown source drift preserved; see fusion candidate evidence")
            if _git(self.repo, "diff", "--cached", "--binary", "--"):
                raise StageError("perfopt", "unknown staged source preserved after fusion failure")
            _git(self.repo, "restore", "--source", self.base, "--worktree", "--", *self.paths)
        else:
            saved = self.saved
            if not saved or not saved.committed or saved.head_after != head or saved.head_before != self.base:
                raise StageError("perfopt", "unknown HEAD drift preserved after fusion failure")
            if _git(self.repo, "rev-parse", head + "^").decode().strip() != self.base:
                raise StageError("perfopt", "saved commit parent drift preserved")
            # A partial private-index save may leave selected index entries at B0.
            # Do not discard any other staged or working-tree changes.
            indexed = _git(self.repo, "diff", "--cached", "--name-only").decode().splitlines()
            for name in indexed:
                staged = _git(self.repo, "show", ":" + name)
                if staged not in (
                    _git(self.repo, "show", self.base + ":" + name),
                    _git(self.repo, "show", head + ":" + name),
                ):
                    raise StageError("perfopt", "unknown selected index bytes preserved")
            if set(indexed) - set(self.paths) or _git(self.repo, "diff", "--binary", "HEAD", "--"):
                raise StageError("perfopt", "post-save source/index drift preserved")
            _git(self.repo, "restore", "--source", head, "--staged", "--", *self.paths)
            receipt = {"created_commit": head, "baseline_commit": self.base, "candidate_diff": "candidate.diff"}
            # Revert the known generated commit without rewriting history.
            _run_command(
                self.root,
                "save-failure-rollback",
                [
                    "git",
                    "-c",
                    "user.name=Quark Quant-Perf",
                    "-c",
                    "user.email=quant-perf@localhost",
                    "revert",
                    "--no-edit",
                    head,
                ],
                cwd=self.repo,
            )
            if _git(self.repo, "diff", "--binary", self.base, "HEAD", "--"):
                raise StageError("perfopt", "owned save rollback did not restore baseline source")
            receipt["restored_head"] = _git(self.repo, "rev-parse", "HEAD").decode().strip()
            write_json_atomic(self.root / "save-failure-rollback.json", receipt)
        self.current = "baseline"

    def worker_ranks(self, workers: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
        """Bind observations by declared rank, never by collective-RPC list order."""
        if self.spec.tp == 1 and len(workers) == 1:
            return {0: workers[0]}
        ranks = {}
        for worker in workers:
            rank = worker.get("rank")
            if (
                type(rank) is not int
                or not 0 <= rank < self.spec.tp
                or rank in ranks
                or worker.get("local_rank") != rank
                or worker.get("tensor_parallel_size") != self.spec.tp
            ):
                raise RuntimeError("native workload has an invalid or duplicate TP worker rank")
            ranks[rank] = worker
        if set(ranks) != set(range(self.spec.tp)):
            raise RuntimeError("native workload lacks every warmed TP worker source observation")
        if len({(w["pid"], w["start_ticks"]) for w in workers}) != self.spec.tp:
            raise RuntimeError("TP workers reused one process identity")
        return dict(sorted(ranks.items()))

    def worker_device(self, worker: dict[str, Any], rank: int) -> dict[str, Any]:
        """Resolve the worker's visible device through its physical ROCm allocation."""
        identity = {field: worker.get(field) for field in ("device", "gpu_name", "gpu_arch", "pci_bus_id", "uuid")}
        allocation = [str(index) for index in range(self.spec.gpu_id, self.spec.gpu_id + self.spec.tp)]
        physical = str(worker.get("rocr_visible_devices", "")).split(",")
        if not physical or len(set(physical)) != len(physical) or not set(physical).issubset(allocation):
            raise RuntimeError("native worker used another physical GPU allocation")
        visible = physical
        for field in ("hip_visible_devices", "cuda_visible_devices"):
            mask = worker.get(field)
            if mask is None:
                continue
            indices = str(mask).split(",")
            if not all(index.isdecimal() and int(index) < len(physical) for index in indices):
                raise RuntimeError("native worker has an invalid logical GPU mask")
            mapped = [physical[int(index)] for index in indices]
            if visible != physical and visible != mapped:
                raise RuntimeError("native worker GPU masks disagree")
            visible = mapped
        device = str(worker.get("device", ""))
        if not device.startswith("cuda:") or not device[5:].isdecimal() or int(device[5:]) >= len(visible):
            raise RuntimeError("native worker used an invalid logical GPU device")
        if visible[int(device[5:])] != allocation[rank]:
            raise RuntimeError("native worker device maps to another TP rank's physical GPU")
        return identity

    def validate_native_workload(self, directory: Path) -> list[dict[str, Any]]:
        lines = (directory / "stdout.log").read_text().splitlines()
        workloads = [json.loads(line.split("=", 1)[1]) for line in lines if line.startswith("WORKLOAD_RECEIPT=")]
        if len(workloads) != 1 or (self.workload is not None and workloads[0] != self.workload):
            raise RuntimeError("native prompt, sampling or resolved engine configuration changed")
        self.workload = workloads[0]
        if self.spec.tp > 1 and self.workload.get("engine_args", {}).get("tensor_parallel_size") != self.spec.tp:
            raise RuntimeError("native workload resolved another tensor parallel size")
        receipts = [json.loads(line.split("=", 1)[1]) for line in lines if line.startswith("SOURCE_RECEIPT=")]
        if [row.get("phase") for row in receipts] != ["before", "after"]:
            raise RuntimeError("native workload lacks both warmed worker source observations")
        observations = [self.worker_ranks(row.get("workers", [])) for row in receipts]
        identities = {}
        for rank in range(self.spec.tp):
            before, after = (rows[rank] for rows in observations)
            if (before["pid"], before["start_ticks"]) != (after["pid"], after["start_ticks"]):
                raise RuntimeError("worker identity changed across measured work")
            for field in ("production_entries", "loaded_python"):
                if before.get(field) != after.get(field):
                    raise RuntimeError("loaded worker code changed across measured work")
            devices = [self.worker_device(worker, rank) for worker in (before, after)]
            if devices[0] != devices[1]:
                raise RuntimeError("worker device identity changed across measured work")
            identities[str(rank)] = devices[0]
            for worker in (before, after):
                for source in worker.get("loaded_python", []):
                    path = Path(source["path"])
                    if not path.is_relative_to(self.repo) or _sha(path) != source["sha256"]:
                        raise RuntimeError("worker loaded source hash differs from active arm")
                for entry in worker.get("production_entries", []):
                    if not Path(entry["code_filename"]).resolve().is_relative_to(self.repo):
                        raise RuntimeError("worker production code came from another source root")
        identity = identities["0"] if self.spec.tp == 1 else {"ranks": identities}
        if self.device_identity is not None and identity != self.device_identity:
            raise RuntimeError("native worker device identity changed across arms")
        self.device_identity = identity
        workers = [worker for rows in observations for worker in rows.values()]
        write_json_atomic(
            directory / "managed-source-and-workload.json", {"workload": self.workload, "worker_observations": workers}
        )
        return workers

    def native(self, operation: Any) -> Any:
        """Run a managed native workload; a baseline-source failure is an environment fault."""
        try:
            return operation()
        except Exception as error:
            if self.current == "candidate":
                raise
            raise FusionEnvironmentError(f"baseline-source native workload failed: {error}") from error

    def profile_files(self, arm: str) -> list[Path]:
        """Include every rank's frozen trace and analysis in review/recovery evidence."""
        directory = self.root / arm
        files = [directory / "trace-analysis.json", directory / "kernel-summary.csv"]
        window = _read(directory / "window.json")
        for rank, record in window.get("ranks", {}).items():
            files.append(directory / record["path"])
            if int(rank) > 0:
                files.extend(
                    [
                        directory / f"rank-{rank}/trace-analysis.json",
                        directory / f"rank-{rank}/kernel-summary.csv",
                    ]
                )
        return [path for path in dict.fromkeys(files) if self.spec.tp > 1 or path.is_file()]

    def profile(self, arm: str) -> Path:
        directory = self.root / arm
        trace = Path(
            self.native(
                lambda: get_backend(self.spec.framework).profile(
                    self.spec, self.model, str(directory), source_expected=self.expected_sources()
                )
            )
        )
        self.validate_native_workload(directory)
        self.assert_source(self.current == "candidate")
        traces = select_engine_rank_traces(
            list(dict.fromkeys([trace, *directory.rglob("*trace.json"), *directory.rglob("*trace.json.gz")])),
            self.spec.tp,
        )
        skill = self.root / "evidence/skill"
        delay, steps = fusion_profile_window(self.spec.osl)
        windows = {}
        for rank, rank_trace in traces.items():
            analysis = directory if rank == 0 else directory / f"rank-{rank}"
            analysis.mkdir(parents=True, exist_ok=True)
            _run_command(
                self.root,
                "analyze-" + arm + (f"-rank-{rank}" if rank else ""),
                [
                    self.spec.runtime_python or sys.executable,
                    str(skill / "scripts/analyze_trace.py"),
                    str(rank_trace),
                    "--output-json",
                    str(analysis / "trace-analysis.json"),
                    "--output-csv",
                    str(analysis / "kernel-summary.csv"),
                    "--output-md",
                    str(analysis / "trace-analysis.md"),
                ],
            )
            with gzip.open(rank_trace, "rt") if rank_trace.suffix == ".gz" else rank_trace.open() as stream:
                events = json.load(stream).get("traceEvents", [])
            graph_calls = sum(1 for event in events if event.get("name") in {"hipGraphLaunch", "cudaGraphLaunch"})
            if graph_calls != steps:
                raise RuntimeError(
                    f"rank {rank} profile must contain {steps} steady graph replays, observed {graph_calls}"
                )
            windows[str(rank)] = {
                "path": str(rank_trace.relative_to(directory)),
                "trace_sha256": _sha(rank_trace),
                "graph_launches": graph_calls,
            }
        write_json_atomic(
            directory / "window.json",
            {
                "graph_launches": windows["0"]["graph_launches"],
                "trace_sha256": windows["0"]["trace_sha256"],
                "ranks": windows,
                "tp": self.spec.tp,
                "stage": "decode",
                "profile_delay_iterations": delay,
            },
        )
        return traces[0]

    def compare_profiles(self, skill: Path) -> dict[str, Any]:
        """Apply the frozen contract independently to every rank's matched graph window.

        Counts cover only GPU kernels bound to each rank's graph replays. Kernels
        outside the replays are recorded per family; a family that appears there
        only after the candidate fails the comparison so new eager work stays visible.
        """
        counts = canonical_count_contract(_read(self.root / "expected-counts.json"), self.spec.tp)
        windows = {arm: _read(self.root / arm / "window.json")["ranks"] for arm in ("before", "after")}
        comparisons = {}
        for rank in range(self.spec.tp):
            analyses, outside = {}, {}
            for arm in ("before", "after"):
                analysis = self.root / arm / "graph-window" / f"rank-{rank}"
                filtered = analysis / "graph-window-trace.json"
                outside[arm] = _write_graph_window_trace(self.root / arm / windows[arm][str(rank)]["path"], filtered)
                write_json_atomic(analysis / "graph-window.json", outside[arm])
                _run_command(
                    self.root,
                    f"analyze-graph-window-{arm}-rank-{rank}",
                    [
                        self.spec.runtime_python or sys.executable,
                        str(skill / "scripts/analyze_trace.py"),
                        str(filtered),
                        "--output-json",
                        str(analysis / "trace-analysis.json"),
                        "--output-csv",
                        str(analysis / "kernel-summary.csv"),
                        "--output-md",
                        str(analysis / "trace-analysis.md"),
                    ],
                )
                analyses[arm] = analysis
            suffix = f"-rank-{rank}" if self.spec.tp > 1 else ""
            contract = self.root / ("expected-counts" + suffix + ".json")
            if self.spec.tp > 1:
                write_json_atomic(contract, counts["ranks"][str(rank)])
            output = self.root / ("trace-comparison" + suffix + ".json")
            _run_command(
                self.root,
                "compare-traces" + suffix,
                [
                    self.spec.runtime_python or sys.executable,
                    str(skill / "scripts/compare_trace_summaries.py"),
                    str(analyses["before"] / "trace-analysis.json"),
                    str(analyses["after"] / "trace-analysis.json"),
                    "--count-contract",
                    str(contract),
                    "--output-json",
                    str(output),
                    "--output-md",
                    str(output.with_suffix(".md")),
                ],
                accepted_returncodes=(0, 2),
            )
            comparison = _read(output)
            new_outside = sorted(
                set(outside["after"]["outside_kernel_families"]) - set(outside["before"]["outside_kernel_families"])
            )
            comparison["outside_graph_window"] = {
                "scope": "diagnostic; the count contract applies to graph-replay kernels only",
                "before": outside["before"],
                "after": outside["after"],
                "new_families_after": new_outside,
            }
            if new_outside:
                comparison["expectations_passed"] = False
            write_json_atomic(output, comparison)
            comparisons[str(rank)] = comparison
        if self.spec.tp == 1:
            return comparisons["0"]
        combined = {
            "expectations_passed": all(row.get("expectations_passed") is True for row in comparisons.values()),
            "ranks": comparisons,
            "count_contract": {
                field: {
                    f"rank-{rank}/{name}": check
                    for rank, row in comparisons.items()
                    for name, check in row["count_contract"][field].items()
                }
                for field in ("transitions", "unchanged_other_families")
            },
        }
        write_json_atomic(self.root / "trace-comparison.json", combined)
        (self.root / "trace-comparison.md").write_text(
            "# Tensor-parallel trace comparison\n\n"
            + "\n".join(
                f"- Rank {rank}: {'PASS' if row.get('expectations_passed') is True else 'FAIL'} "
                f"(trace-comparison-rank-{rank}.json)"
                for rank, row in comparisons.items()
            )
            + "\n"
        )
        return combined

    def quality(self, arm: str) -> tuple[float, Path]:
        directory = self.root / "quality" / arm
        self.record("quality", arm)
        score = self.native(
            lambda: get_backend(self.spec.framework).evaluate(
                self.spec,
                self.model,
                output_dir=directory,
                request_cache_dir=Path(self.spec.session_dir) / "evaluation/requests",
                runtime_env={**self.spec.runtime_env, "PYTHONPYCACHEPREFIX": str((directory / "pycache").resolve())},
            )
        )
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise RuntimeError("accuracy evaluator returned a nonfinite or invalid score")
        self.assert_source(self.current == "candidate")
        result = directory / "managed-score.json"
        write_json_atomic(
            result,
            {
                "score": score,
                "num_samples": self.spec.gsm8k_num_samples,
                "eval_profile": self.spec.eval_profile.to_dict() if self.spec.eval_profile else None,
            },
        )
        return score, result

    def prepare(self, skill: Path) -> None:
        if self.spec.framework != "vllm":
            raise RuntimeError("managed fusion integration requires vLLM")
        resources = single_engine_resources({"tensor_parallel_size": self.spec.tp, **self.spec.vllm_engine_options})
        if resources["pipeline_parallel_size"] != 1 or resources["tensor_parallel_size"] != self.spec.tp:
            raise RuntimeError("managed fusion requires one single-node TP group with PP=1 and DP=1")
        if self.repo != Path(self.spec.framework_worktree).resolve():
            raise RuntimeError("fusion edits require an owned integration worktree")
        self.root.mkdir(parents=True, exist_ok=False)
        native_verifier = Path(fusion_verifier.__file__).resolve()
        self.base = _git(self.repo, "rev-parse", "HEAD").decode().strip()
        self.tracked_files = _git(self.repo, "ls-tree", "-r", "--name-only", "-z", self.base).decode().split("\0")
        self.recovery_binding = self.current_recovery_binding()
        self.untracked_sources = self.source_inventory()
        self.assert_source(False)
        destination = self.root / "evidence/skill"
        _copy_runtime_skill(skill, destination)
        provenance = {
            str(path.relative_to(destination)): _sha(path) for path in sorted(destination.rglob("*")) if path.is_file()
        }
        write_json_atomic(self.root / "skill-provenance.json", {"origin": str(skill), "files": provenance})
        baseline = self.root / "evidence/baseline-source"
        shutil.copytree(
            self.repo,
            baseline,
            symlinks=True,
            ignore=source_tree_ignore(self.repo, retained_paths=self.tracked_files),
        )
        self.baseline_inventory = {
            str(path.relative_to(baseline)): _sha(path)
            for path in iter_source_files(baseline, retained_paths=self.tracked_files)
        }
        write_json_atomic(self.root / "evidence/baseline-inventory.json", self.baseline_inventory)
        context_dir = (self.shared or {}).get("context_dir") or self.spec.fusion_context_dir
        analysis_context = _copy_analysis_context(self.root, str(context_dir or ""))
        profile = self.spec.eval_profile.to_dict() if self.spec.eval_profile else None
        delay, steps = fusion_profile_window(self.spec.osl)
        experiment = {
            "schema_version": 1,
            "experiment_id": self.ckpt.state["session_id"] + "-" + self.name,
            "campaign": {
                "candidate_index": self.index,
                "attempts": str(self.campaign.path) if self.campaign else None,
                "shared_baseline": bool(self.shared),
            },
            "model": self.model,
            "model_config_sha256": _sha(Path(self.model) / "config.json"),
            "baseline_commit": self.base,
            "baseline_source": str(baseline),
            "framework_repo": str(self.repo),
            "kernel_repo": self.spec.active_kernel_repo,
            "runtime_python": self.spec.runtime_python,
            "gpu_type": self.spec.gpu_type,
            "gpu_id": self.spec.gpu_id,
            "tp": self.spec.tp,
            "isl": self.spec.isl,
            "osl": self.spec.osl,
            "concurrency": self.spec.bench_concurrency,
            "profile_delay_iterations": delay,
            "profile_steps": steps,
            "eval_profile": profile,
            "num_samples": self.spec.gsm8k_num_samples,
            "baseline_floor": self.spec.baseline_floor,
            "baseline_aa_max_absolute_difference": self.spec.fusion_aa_max_absolute_difference,
            "fusion_max_absolute_accuracy_drop": getattr(self.spec, "fusion_max_absolute_accuracy_drop", 0.005),
            "policy": dict(FUSION_POLICY),
            "max_turns": self.spec.fusion_max_turns,
            "max_delivery_retries": getattr(self.spec, "fusion_max_delivery_retries", 2),
            "authoring_contract_version": 3,
            "review_citation_contract_version": 2,
            "verifier_bootstrap_contract_version": 2,
            "native_verifier": {"path": str(native_verifier), "sha256": _sha(native_verifier)},
            "candidate_budget": {
                "max_distinct_candidates": self.spec.fusion_max_candidates,
                "max_repair_rounds": getattr(self.spec, "fusion_max_repair_rounds", 0),
            },
            "analysis_context": analysis_context,
            "large_kernel_order": "after existing retention and final reconciliation",
            "retries": {
                "same_implementation_valid_failure": 0,
                "saving": 0,
                "repairs": getattr(self.spec, "fusion_max_repair_rounds", 0),
            },
        }
        write_json_atomic(self.root / "experiment.json", experiment)
        self.state = {
            "schema_version": 1,
            "validation_mode": "managed",
            "experiment_id": experiment["experiment_id"],
            "contract": {"path": "experiment.json", "sha256": _sha(self.root / "experiment.json")},
            "stages": {
                name: {"status": "not_run", "reason": "pending", "artifacts": []}
                for name in ("baseline", "unit", "quality", "mechanism", "performance")
            },
            "verdict": "not_proven",
        }
        write_json_atomic(self.root / "run-state.json", self.state)
        managed_rules = destination / "references/managed-handoff.md"
        (self.root / "managed-contract.md").write_text(
            "# Managed fusion run binding\n\n"
            + f"Experiment: `{self.root / 'experiment.json'}` "
            + f"(SHA256 `{_sha(self.root / 'experiment.json')}`).\n"
            + f"Fixed protocol: `{managed_rules}` (SHA256 `{_sha(managed_rules)}`). "
            "Read and apply its Planning, Numerical fixture contract 2, and Accuracy, mechanism and performance sections.\n"
            + f"Parent native verifier: `{native_verifier}` (SHA256 `{_sha(native_verifier)}`).\n"
            + f"Attempt: {self.index}; campaign index: `{self.campaign.path if self.campaign else 'none'}`.\n"
            + f"B0 source: `{baseline}` (commit `{self.base}`); production worktree: `{self.repo}`.\n"
            + "Runtime, workload, accuracy limits, policy and candidate/delivery/repair budgets are frozen "
            "in experiment.json; the campaign index records earlier attempts and retained changes.\n"
        )
        protected = [native_verifier, *[path for path in destination.rglob("*") if path.is_file()]]
        protected += [path for path in (self.root / "evidence/prior-analysis").rglob("*") if path.is_file()]
        protected += [baseline / name for name in self.baseline_inventory]
        protected += [
            self.root / "experiment.json",
            self.root / "managed-contract.md",
            self.root / "evidence/baseline-inventory.json",
        ]
        source = _optional_quark_root()
        if source:
            tracked = (
                _git(source, "ls-tree", "-r", "--name-only", "-z", "HEAD").decode().split("\0")
                if (source / ".git").exists()
                else []
            )
            protected += list(
                iter_source_files(
                    source / "quark",
                    retained_paths=[name.removeprefix("quark/") for name in tracked if name.startswith("quark/")],
                )
            )
        kernel = Path(self.spec.active_kernel_repo) if self.spec.active_kernel_repo else None
        if kernel and kernel.is_dir():
            tracked = (
                _git(kernel, "ls-tree", "-r", "--name-only", "-z", "HEAD").decode().split("\0")
                if (kernel / ".git").exists()
                else []
            )
            protected += list(
                iter_source_files(kernel, suffixes=(".py", ".cpp", ".cu", ".h", ".hpp"), retained_paths=tracked)
            )
        self.protect(protected)

    def run(self, skill: Path, perf: PerfResult, initial_gain: float, initial_gap: float) -> tuple[float, float]:
        """Repair within this attempt, retaining every failed revision's evidence."""
        if (self.root / "attempt-checkpoint.json").is_file():
            self.load_attempt()
            if self.current == "saved":
                return self.promote_saved_candidate(perf, initial_gain, initial_gap)
            if self.summary.get("status") not in {
                "retained",
                "rejected",
                "awaiting_repair",
                "save_failed",
                "no_candidate",
            }:
                outcome = "invalid_execution"
                unit_path = self.root / "unit.json"
                quality_path = self.root / "quality/paired.json"
                if unit_path.is_file() and _read(unit_path).get("validation_outcome") == "valid_fail":
                    outcome = "valid_fail"
                if quality_path.is_file() and _read(quality_path).get("passed") is False:
                    outcome = "valid_fail"
                mechanism_path = self.root / "trace-comparison.json"
                if mechanism_path.is_file() and _read(mechanism_path).get("expectations_passed") is False:
                    outcome = "valid_fail"
                for name in ("performance-managed.json", "stack-performance.json"):
                    performance_path = self.root / name
                    if performance_path.is_file():
                        performance = _read(performance_path)
                        if performance.get("comparable") is True and performance.get("passed") is False:
                            outcome = "valid_fail"
                self.summary.update(
                    validation_outcome=outcome,
                    failure_phase=self.summary.get("status"),
                    error_type="InterruptedExecution",
                )
                for facts in self.state["stages"].values():
                    if facts["status"] == "running":
                        facts.update(
                            status="inconclusive", reason="interrupted native execution; preserved for diagnosis"
                        )
                self.record(
                    "rejected" if outcome == "valid_fail" else "awaiting_repair",
                    "resume interrupted attempt from preserved evidence",
                )
                write_json_atomic(self.root / "decision.json", self.summary)
        limit = getattr(self.spec, "fusion_max_repair_rounds", 0)
        while True:
            if self.summary.get("status") in {"awaiting_repair", "rejected"}:
                if self.revision > limit or self.summary.get("repair_unchanged"):
                    return initial_gain, initial_gap
                previous = dict(self.summary)
                previous["patch_sha256"] = hashlib.sha256(self.patch).hexdigest()
                previous["repair_evidence_hashes"] = {
                    str(path.relative_to(self.root)): _sha(path) for path in _fixture_files(self.root)
                }
                count_contract = self.root / "expected-counts.json"
                if count_contract.is_file():
                    previous["repair_evidence_hashes"][count_contract.name] = _sha(count_contract)
                archive = self.archive_revision()
                self.previous_failure = {**previous, "artifacts_dir": str(archive)}
                history = [
                    *self.summary.get("revision_history", []),
                    {
                        "revision": self.revision,
                        "status": previous["status"],
                        "validation_outcome": previous.get("validation_outcome"),
                        "reason": previous.get("reason"),
                        "directory": str(archive),
                    },
                ]
                self.revision += 1
                self.summary = {
                    "policy": dict(FUSION_POLICY),
                    "artifacts_dir": str(self.root),
                    "candidate_id": previous.get("candidate_id"),
                    "candidate_admitted": previous.get("candidate_admitted", False),
                    "revision_history": history,
                    "validation_outcome": "not_started",
                }
                for name in ("unit", "quality", "mechanism", "performance"):
                    self.state["stages"][name] = {
                        "status": "not_run",
                        "reason": "pending revised implementation",
                        "artifacts": [],
                    }
                self.state["verdict"] = "not_proven"
                if previous.get("repair_owner") == "plan" and not any(
                    row.get("validation_outcome") == "valid_fail" for row in history
                ):
                    # B0-only evidence showed the frozen comparison policy cannot
                    # be met by B0 itself. Reopen planning and the harness for the
                    # same admitted mechanism; no candidate verdict depends on it.
                    self.plan_reviewed = False
                    self.harness_files = {}
                    for name in (
                        "fusion-plan.json",
                        "optimization-ledger.json",
                        "handoff.json",
                        "expected-counts.json",
                    ):
                        self.protected.pop(str(self.root / name), None)
                self.record("repairing", "repair the existing attempt from preserved native evidence")
            result = self._run_revision(skill, perf, initial_gain, initial_gap)
            if self.summary.get("status") not in {"awaiting_repair", "rejected"}:
                return result
            if self.state.get("stages", {}).get("baseline", {}).get("status") != "pass" or self.summary.get(
                "failure_kind"
            ) in {"integrity", "environment"}:
                return result

    def promote_saved_candidate(self, perf: PerfResult, initial_gain: float, initial_gap: float) -> tuple[float, float]:
        """Resume an exact validated save through the shared retention service."""
        return self.retention_service.promote_saved_fusion_candidate(self, perf, initial_gain, initial_gap)

    def _run_revision(
        self, skill: Path, perf: PerfResult, initial_gain: float, initial_gap: float
    ) -> tuple[float, float]:
        try:
            if not self.base:
                self.prepare(skill)
            *_, trace = self.retention_service.qualify_fusion_reference(self)
            candidate = generate_fusion_candidate(self, trace)
            if candidate is None:
                return initial_gain, initial_gap
            return self.retention_service.validate_and_retain_fusion_candidate(
                self, candidate, self.root / "evidence/skill", perf, initial_gain, initial_gap
            )
        except Exception as error:
            self.summary["failure_phase"] = self.summary.get("status")
            self.summary["error_type"] = type(error).__name__
            if isinstance(error, ReviewRejected) and error.fixture_findings:
                self.summary.update(repair_owner="fixture", fixture_findings=error.fixture_findings)
            if isinstance(error, FusionEnvironmentError):
                self.summary["repair_owner"] = "infrastructure"
            unowned_drift = False
            if self.base and not self.patch and not self.implementation_started:
                observed_patch = _git(self.repo, "diff", "--no-ext-diff", "--binary", self.base, "--")
                if observed_patch:
                    (self.root / "unowned-source-drift.diff").write_bytes(observed_patch)
                    unowned_drift = True
            if self.state:
                valid_failure = isinstance(error, FusionValidationFailure)
                if self.state["stages"][self.phase]["status"] == "running":
                    failure = self.root / f"{self.phase}-failure.json"
                    write_json_atomic(failure, {"error_type": type(error).__name__, "error": str(error)})
                    self.stage(self.phase, "fail" if valid_failure else "inconclusive", str(error), [failure])
                self.state["verdict"] = "rejected" if valid_failure else "not_proven"
            unchanged_failed_implementation = bool(
                self.summary.get("repair_unchanged")
                and self.previous_failure
                and self.previous_failure.get("validation_outcome") == "valid_fail"
            )
            if unchanged_failed_implementation:
                self.summary["last_valid_failure"] = (self.previous_failure or {})["artifacts_dir"]
            valid_failure = isinstance(error, FusionValidationFailure) or unchanged_failed_implementation
            self.summary["validation_outcome"] = "valid_fail" if valid_failure else "invalid_execution"
            self.summary["failure_kind"] = (
                "integrity"
                if isinstance(error, FusionIntegrityError)
                else "environment"
                if isinstance(error, FusionEnvironmentError) or self.summary.get("status") == "save_failed"
                else "candidate"
                if valid_failure
                else "evidence"
            )
            if self.summary.get("status") != "save_failed":
                self.record("rejected" if valid_failure else "awaiting_repair", str(error))
            self.restore_failed_candidate()
            if unowned_drift:
                self.summary["failure_kind"] = "integrity"
                raise StageError(
                    "perfopt", "unowned fusion source drift preserved; see unowned-source-drift.diff"
                ) from error
            return initial_gain, initial_gap
        finally:
            if self.state:
                for facts in self.state["stages"].values():
                    if facts["status"] == "not_run":
                        facts["reason"] = (
                            "not executed after "
                            + str(self.summary.get("status"))
                            + ": "
                            + str(self.summary.get("reason", ""))
                        )
                self.summary["stages"] = self.state["stages"]
                self.publish()
                write_json_atomic(self.root / "run-state.json", self.state)
                write_json_atomic(self.root / "decision.json", self.summary)
                self.save_attempt()
                (self.root / "validation_report.md").write_text(
                    "# Managed kernel fusion validation\n\n"
                    + f"Status: **{self.summary.get('status')}**. {self.summary.get('reason', '')}\n\n"
                    + "Fusion follows existing large-kernel optimization. Eligibility requires a full accuracy drop "
                    "within the frozen fusion_max_absolute_accuracy_drop and session accuracy limit, "
                    "exact matched target kernel reduction and stable complete ABBA multiplier ≥1.0. Noise is reported separately.\n\n"
                    + "```json\n"
                    + json.dumps(self.summary, indent=2, ensure_ascii=False)
                    + "\n```\n\n"
                    + "See `run-state.json`, `quality/paired.json`, `trace-comparison.md`, `performance-managed.json`, "
                    "`save-result.json`, `final-stack.json`, candidate diff and immutable agent/command receipts. "
                    "Files for unexecuted stages are absent; run-state records their reasons.\n"
                )
                try:
                    _run_command(
                        self.root,
                        "final-artifact-audit",
                        [
                            self.spec.runtime_python or sys.executable,
                            str(self.root / "evidence/skill/scripts/audit_run_state.py"),
                            str(self.root / "run-state.json"),
                            "--final",
                            "--output-json",
                            str(self.root / "artifact-audit.json"),
                        ],
                    )
                except Exception as error:
                    self.ckpt.state.setdefault("report_warnings", []).append(
                        f"fusion terminal artifact audit failed: {error}; no new gate evidence was supplied"
                    )
                    self.ckpt.save()


def run_kernel_fusion(
    spec: Spec,
    ckpt: Checkpoint,
    model: str,
    perf: PerfResult,
    gain: float,
    gap: float,
    *,
    retention_service: Any = None,
) -> tuple[float, float]:
    """Keep skipped/failed/retained fusion visible without altering GEAK policy."""
    if not spec.kernel_fusion:
        ckpt.state["kernel_fusion"] = dict(FUSION_DISABLED_STATE)
        ckpt.save()
        return gain, gap
    if spec.osl < 3:
        ckpt.state["kernel_fusion"] = {
            "status": "unsupported",
            "reason": "workload has no steady decode profile window",
        }
        ckpt.save()
        return gain, gap
    if (
        spec.framework != "vllm"
        or spec.workspace_source == "readonly"
        or getattr(spec, "vllm_engine_options", {}).get("pipeline_parallel_size", 1) != 1
        or getattr(spec, "vllm_engine_options", {}).get("data_parallel_size", 1) != 1
    ):
        ckpt.state["kernel_fusion"] = {
            "status": "unsupported",
            "reason": "fusion support requires writable single-node vLLM TP source with PP=1 and DP=1",
        }
        ckpt.save()
        return gain, gap
    existing = ckpt.state.get("kernel_fusion") or {}
    if existing and existing.get("status") not in {"running", "awaiting_repair"}:
        return gain, gap
    skill = discover_fusion_skill(spec)
    if skill is None:
        ckpt.state["kernel_fusion"] = {"status": "unavailable", "reason": "fusion instructions not found"}
        ckpt.save()
        return gain, gap
    return FusionCampaign(spec, ckpt, model, retention_service=retention_service).run(skill, perf, gain, gap)


class FusionCampaign:
    """Try fusion candidates one after another inside the single fusion stage.

    Each candidate is planned against the current source stack, validated with
    its own accuracy, matched trace and ABBA gates, and kept (committed) or
    reverted. Accuracy is always compared with the campaign's first A0, so
    retained candidates cannot accumulate drift. The campaign ends when the
    planner reports no remaining candidate, the candidate budget is used, or
    the baseline cannot be qualified.
    """

    def __init__(self, spec: Spec, ckpt: Checkpoint, model: str, *, retention_service: Any = None):
        self.spec, self.ckpt, self.model = spec, ckpt, model
        self.retention_service = retention_service
        self.root = Path(spec.session_dir) / "fusion"
        self.path = self.root / "campaign.json"
        self.attempts: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {
            "policy": dict(FUSION_POLICY),
            "artifacts_dir": str(self.root),
            "max_candidates": spec.fusion_max_candidates,
            "max_repair_rounds": getattr(spec, "fusion_max_repair_rounds", 0),
            "max_total_attempts": spec.fusion_max_candidates,
            "status": "running",
            "reason": "",
            "candidates": self.attempts,
        }
        if self.path.is_file():
            self.summary = _read(self.path)
            self.attempts = self.summary["candidates"]

    def admit_candidate(self, candidate_id: str) -> None:
        """Allocate a mechanism once; all its revisions belong to that attempt."""
        admitted = [entry for entry in self.attempts if entry.get("candidate_admitted")]
        previous = [entry for entry in admitted if entry.get("candidate_id") == candidate_id]
        identities = {entry["candidate_id"] for entry in admitted}
        limit = self.spec.fusion_max_candidates
        if not previous and limit and len(identities) >= limit:
            raise RuntimeError("distinct fusion candidate budget is exhausted")
        if previous:
            raise RuntimeError("fusion mechanism already owns an attempt; repair or resume it: " + candidate_id)

    def publish(self, stage: FusionStage) -> None:
        entry = {"candidate": stage.name, "directory": str(stage.root), **stage.summary}
        if len(self.attempts) < stage.index:
            self.attempts.append(entry)
        else:
            self.attempts[stage.index - 1] = entry
        self.save()

    def save(self) -> None:
        admitted = [entry for entry in self.attempts if entry.get("candidate_admitted")]
        identities = sorted({entry["candidate_id"] for entry in admitted})
        retryable = []
        for candidate_id in identities:
            previous = [entry for entry in admitted if entry["candidate_id"] == candidate_id]
            if any(entry.get("status") == "awaiting_repair" for entry in previous):
                retryable.append(candidate_id)
        self.summary["distinct_candidate_ids"] = identities
        self.summary["distinct_candidates_tried"] = len(identities)
        self.summary["retryable_candidate_ids"] = retryable
        self.summary["attempts_started"] = len(self.attempts)
        self.ckpt.state["kernel_fusion"] = json.loads(json.dumps(self.summary, default=str))
        self.ckpt.save()
        write_json_atomic(self.path, self.summary)

    def run(self, skill: Path, perf: PerfResult, gain: float, gap: float) -> tuple[float, float]:
        self.root.mkdir(parents=True, exist_ok=bool(self.attempts))
        # The Orchestrator restores the large-kernel result saved at entry.
        # Reconstruct earlier fusion retention before continuing a later attempt.
        for entry in self.ckpt.state.get("fusion_patches", []):
            if not entry.get("active"):
                continue
            if entry["patch"] not in perf.patches:
                perf.patches.append(entry["patch"])
                perf.patch_srcs.append(entry["source"])
                perf.patch_repos.append(entry["repo"])
            gain, gap = entry["gain_after"], entry["accuracy_gap_after"]
        repo = Path(self.spec.active_framework_repo).resolve()
        base = self.summary.get("baseline_commit") or _git(repo, "rev-parse", "HEAD").decode().strip()
        self.summary["baseline_commit"] = base
        self.summary.update(
            status="running",
            max_candidates=self.spec.fusion_max_candidates,
            max_total_attempts=self.spec.fusion_max_candidates,
        )
        self.save()
        shared: dict[str, Any] | None = self.summary.get("shared_baseline")
        limit = self.spec.fusion_max_candidates
        stop = "distinct candidate budget used"
        index = len(self.attempts)
        if self.attempts and self.attempts[-1].get("status") not in {
            "retained",
            "rejected",
            "no_candidate",
            "save_failed",
        }:
            index -= 1
        try:
            while not limit or index < limit:
                index += 1
                stage = FusionStage(
                    self.spec,
                    self.ckpt,
                    self.model,
                    root=self.root / f"candidate-{index:02d}",
                    index=index,
                    shared=shared,
                    campaign=self,
                    retention_service=self.retention_service,
                )
                gain, gap = stage.run(skill, perf, gain, gap)
                status = stage.summary.get("status")
                baseline = (stage.state.get("stages") or {}).get("baseline", {}).get("status")
                if baseline != "pass":
                    stop = "baseline could not be qualified; no candidate validated"
                    break
                if status == "no_candidate":
                    stop = "planner reported no remaining candidate"
                    break
                if stage.summary.get("failure_kind") == "environment":
                    stop = f"recoverable environment fault in {stage.name}: {stage.summary.get('reason', '')}"
                    break
                if status == "awaiting_repair":
                    stop = f"attempt needs further repair: {stage.name}: {stage.summary.get('reason', '')}"
                    break
                retained = status == "retained"
                previous_before = Path(shared["before_dir"]) if shared else stage.root / "before"
                has_plan = (stage.root / "fusion-plan.json").is_file() or (stage.root / "handoff.json").is_file()
                shared = {
                    "a0": stage.a0,
                    "a1": stage.a1,
                    "a0_path": str(stage.a0_path),
                    "a1_path": str(stage.a1_path),
                    "before_dir": str(stage.root / "after" if retained else previous_before),
                    "context_dir": str(stage.root)
                    if has_plan
                    else (shared or {}).get("context_dir", self.spec.fusion_context_dir),
                }
                self.summary["shared_baseline"] = shared
                if limit and self.summary["distinct_candidates_tried"] >= limit:
                    # A preparation failure can still be repaired under the same
                    # mechanism ID. A consumed formal gate is never reopened.
                    if not self.summary["retryable_candidate_ids"]:
                        stop = "distinct candidate budget used"
                        break
        finally:
            statuses = [attempt.get("status") for attempt in self.attempts]
            retained = [attempt["candidate"] for attempt in self.attempts if attempt.get("status") == "retained"]
            closed = {"retained", "rejected", "no_candidate", "save_failed"}
            if any(status not in closed for status in statuses):
                self.summary["status"] = "awaiting_repair"
            elif retained:
                self.summary["status"] = "retained"
            elif statuses and set(statuses) <= {"no_candidate"}:
                self.summary["status"] = "no_candidate"
            elif "save_failed" in statuses:
                self.summary["status"] = "save_failed"
            else:
                self.summary["status"] = "rejected"
            tried = [a for a in self.attempts if a.get("status") != "no_candidate"]
            self.summary["reason"] = (
                f"{self.summary['distinct_candidates_tried']} distinct candidate(s), "
                f"{len(tried)} attempt(s), {len(retained)} retained"
                + (f" ({', '.join(retained)})" if retained else "")
                + f"; stopped: {stop}"
            )
            self.summary["retained"] = retained
            self.save()
            self.write_report()
        return gain, gap

    def write_report(self) -> None:
        lines = [
            "# Managed kernel fusion campaign",
            "",
            f"Status: **{self.summary['status']}**. {self.summary['reason']}",
            "",
            "| Candidate | Status | Reason | Accuracy (A0 → B) | Mechanism | ABBA multiplier |",
            "|---|---|---|---|---|---|",
        ]
        for attempt in self.attempts:
            accuracy = attempt.get("accuracy") or {}
            performance = attempt.get("performance") or {}
            mechanism = attempt.get("mechanism") or {}
            score = (
                f"{accuracy.get('baseline')} → {accuracy.get('candidate')}"
                if accuracy.get("candidate") is not None
                else ""
            )
            reason = str(attempt.get("reason", "")).replace("|", "/").replace("\n", " ")[:200]
            lines.append(
                f"| {attempt['candidate']} | {attempt.get('status')} | {reason} | {score} | "
                f"{'pass' if mechanism.get('passed') else ''} | {performance.get('multiplier', '')} |"
            )
        stack = self.summary.get("stack_performance")
        if stack:
            lines += [
                "",
                f"Whole retained stack vs campaign B0 (required ABBA gate): multiplier {stack.get('multiplier')}, "
                f"passed={stack.get('passed')}.",
            ]
        lines += ["", "Each candidate directory keeps its plan, reviews, verifier receipts, traces and decisions."]
        (self.root / "campaign-report.md").write_text("\n".join(lines) + "\n")
