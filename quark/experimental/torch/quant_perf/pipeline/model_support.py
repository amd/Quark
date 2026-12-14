# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Bounded model support policy, independent of ordinary evaluation and search."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from quark.experimental.torch.quant_perf.repair.evidence import extract_failure_evidence
from quark.experimental.torch.quant_perf.repair.request import build_repair_request
from quark.experimental.torch.quant_perf.repair.service import RepairService
from quark.experimental.torch.quant_perf.runtime import compatibility
from quark.experimental.torch.quant_perf.runtime.inference import get_backend
from quark.experimental.torch.quant_perf.runtime.recovery import classify_failure, release_recovery_failure
from quark.experimental.torch.quant_perf.session.progress import write_progress
from quark.experimental.torch.quant_perf.session.spec import Checkpoint, RuntimeContext, Spec, StageError


def recover_runtime(
    model_ref: str,
    *,
    consumer: str,
    session_dir: Path,
    runtime_python: str = "",
    runtime_env: dict[str, str] | None = None,
    trust_remote_code: bool = False,
    model_impl: str = "auto",
    engine_args: list[str] | None = None,
    source_revision: str = "",
    attempts: list[dict[str, Any]] | None = None,
    retry: bool = False,
    verify: Callable[[dict[str, Any]], tuple[bool, str]] | None = None,
    quark_root: Path | None = None,
    required_extras: list[str] | None = None,
    allow_install: bool = True,
    current_failure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return an isolated candidate only after the requested capability passes."""
    from quark.experimental.torch.mix_precision.vllm_args import VllmArgs
    from quark.experimental.torch.quant_perf.session.spec import option_value

    runtime = {"python_exe": runtime_python or sys.executable, "env": dict(runtime_env or {})}
    policy = model_impl
    parser_error = ""
    if consumer == "vllm" and policy == "auto":
        try:
            policy = (
                VllmArgs(engine_args or [])
                .resolve(python_exe=runtime["python_exe"], env=runtime["env"])
                .get("model_impl", "auto")
            )
        except (ImportError, OSError, ValueError, subprocess.SubprocessError) as error:
            parser_error = f"{type(error).__name__}: {error}"
            # Preserve explicit safety policy only; the candidate still parses every native token.
            policy = option_value(engine_args or [], "--model-impl") or "auto"
            trust_flags = [
                arg.replace("_", "-")
                for arg in engine_args or []
                if arg.replace("_", "-") in {"--trust-remote-code", "--no-trust-remote-code"}
            ]
            if trust_flags:
                trust_remote_code = trust_flags[-1] == "--trust-remote-code"
            if (
                not isinstance(error, ImportError)
                and getattr(error, "code", "") != "runtime_api_error"
                and not any(
                    marker in str(error).lower()
                    for marker in (
                        "no module named",
                        "cannot import",
                        "importerror",
                        "module not found",
                    )
                )
            ):
                allow_install = False
    request = dict(
        consumer=consumer,
        trust_remote_code=trust_remote_code,
        model_impl=policy,
        engine_args=engine_args or [],
        source_revision=source_revision,
    )
    history = list(attempts or [])
    result: dict[str, Any] = dict(
        status="unsupported",
        support={},
        runtime=None,
        manifest=None,
        attempts=history,
        reason="",
    )

    def check(
        selected: dict[str, Any],
        implementation: str,
        attempt: dict[str, Any] | None = None,
        known_failure: dict[str, Any] | None = None,
    ) -> None:
        if attempt is None:
            attempt = {"consumer": consumer, "implementation": implementation}
            history.append(attempt)
        selected["attempt_index"] = len(history) - 1
        support = known_failure or compatibility.probe_support(
            model_ref,
            **{**request, "model_impl": implementation},
            runtime_python=selected["python_exe"],
            runtime_env=selected["env"],
        )
        if parser_error and selected is runtime:
            support = {**support, "parser_status": "unknown", "parser_reason": parser_error}
        selected["model_implementations"] = {consumer: support.get("effective_model_impl", implementation)}
        evidence = {
            "passed": known_failure is None and support["status"] == "supported",
            "reason": support.get("reason", ""),
        }
        if verify is not None and known_failure is None:
            try:
                evidence["passed"], evidence["reason"] = verify(selected)
            except Exception as error:
                from quark.experimental.torch.quant_perf.repair.evidence import (
                    save_failure_evidence,
                )

                diagnostic = extract_failure_evidence(
                    error if getattr(error, "diagnostic", "") else traceback.format_exc()
                )
                saved = save_failure_evidence(diagnostic, Path(session_dir) / f"verification-{len(history) - 1}")
                evidence = {
                    "passed": False,
                    "reason": f"{type(error).__name__}: {error}"[-4000:],
                    "diagnostic_path": saved.evidence_paths[-1],
                }
            if evidence["passed"]:
                support = {**support, "registry_status": support["status"], "status": "supported"}
        result.update(support=support, reason=evidence["reason"], status="unknown")
        if evidence["passed"]:
            result.update(status="supported", runtime=selected)
        elif support["status"] == "unsupported":
            result["status"] = "unsupported"
        attempt.update(
            support={key: value for key, value in support.items() if key != "runtime_identity"},
            runtime_python=selected["python_exe"],
            verification=evidence,
            status="accepted" if evidence["passed"] else "rejected",
        )
        attempt["definitive"] = support["status"] == "unsupported"

    check(runtime, policy, known_failure=current_failure)
    current = result["support"]
    if result["runtime"]:
        return result
    if (
        consumer == "vllm"
        and policy == "auto"
        and not any(
            item.get("consumer") == consumer
            and item.get("implementation") == "transformers"
            and item.get("runtime_python") == runtime["python_exe"]
            for item in history
        )
    ):
        generic = {**runtime, "env": dict(runtime["env"])}
        check(generic, "transformers")
        if result["runtime"]:
            return result
    if not allow_install or consumer not in compatibility._REPOSITORIES:
        return result
    try:
        config_path = Path(model_ref) / "config.json"
        if not config_path.is_file():
            from huggingface_hub import hf_hub_download

            config_path = Path(hf_hub_download(model_ref, "config.json", revision=source_revision or None))
        config = json.loads(config_path.read_text())
        _, config["runtime_versions"] = compatibility.model_runtime_requirements(config_path.parent)
        query = compatibility.discover_stable_releases(consumer, config)
    except (OSError, ValueError) as error:
        result.update(status="unknown", reason=str(error))
        return result
    result["query"] = query
    if not query["candidates"]:
        result.update(status="unknown", reason=query.get("reason", "") or "No official stable release candidate")
        return result
    signature = hashlib.sha256(
        json.dumps(
            {
                "request": request,
                "model_ref": model_ref,
                "config": config,
                "runtime": {key: runtime[key] for key in ("python_exe", "env")},
                "identity": current.get("runtime_identity", {}),
                "task_code": compatibility._code_identity(
                    Path(quark_root or Path(__file__).resolve().parents[5]) / "quark"
                ),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    previous = {(item.get("signature"), item.get("tag")): item for item in history if item.get("tag")}
    installed = sum(bool(item.get("installation_consumed")) for item in history)
    incomplete = False
    Path(session_dir).mkdir(parents=True, exist_ok=True)
    candidates = [candidate for candidate in query["candidates"] if (signature, candidate["tag"]) not in previous]
    if retry:
        candidates.extend(
            candidate
            for candidate in query["candidates"]
            if (signature, candidate["tag"]) in previous
            and not previous[(signature, candidate["tag"])].get("definitive")
        )
    installation_remaining = compatibility._MAX_INSTALLS * compatibility._INSTALL_TIMEOUT - sum(
        float(item.get("install_elapsed_s", 0)) for item in history
    )
    for candidate in candidates:
        if installed >= compatibility._MAX_INSTALLS or installation_remaining <= 0:
            result.update(
                status="unknown",
                reason="Official stable candidate selection/installation budget exhausted; remaining releases are untried",
            )
            break
        attempt = {
            "signature": signature,
            "tag": candidate["tag"],
            "candidate": candidate,
            "consumer": consumer,
            "implementation": policy,
        }
        history.append(attempt)
        manifest: dict[str, Any] = {}
        try:
            attempt["install_attempted"] = True
            installation_started = time.monotonic()
            try:
                selected, manifest = compatibility._install_candidate(
                    candidate,
                    consumer=consumer,
                    session_dir=Path(session_dir),
                    quark_root=Path(quark_root or Path(__file__).resolve().parents[5]),
                    runtime_python=runtime["python_exe"],
                    runtime_env=runtime["env"],
                    required_extras=required_extras or ["quant_perf"],
                    timeout_s=min(compatibility._INSTALL_TIMEOUT, installation_remaining),
                )
            finally:
                attempt["install_elapsed_s"] = time.monotonic() - installation_started
                installation_remaining -= attempt["install_elapsed_s"]
            attempt.update(manifest_path=manifest.get("manifest_path"))
            check(selected, policy, attempt)
            if result["runtime"]:
                result["manifest"] = manifest
                return result
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            manifest = getattr(error, "runtime_manifest", {})
            attempt.update(
                status="failed",
                reason=str(error),
                manifest_path=manifest.get("manifest_path"),
                definitive=manifest.get("definitive", isinstance(error, ValueError)),
            )
            result.update(status="unknown", reason=str(error))
            incomplete = True
        finally:
            attempt["installation_consumed"] = bool(
                not manifest
                or manifest.get("timed_out_phase")
                or any(
                    command.get("phase") in {"dependencies", "source", "quark"}
                    for command in manifest.get("commands", [])
                )
            )
            if attempt["installation_consumed"]:
                installed += 1
            if not result.get("runtime"):
                compatibility._discard_candidate_payload(manifest)
    if not candidates:
        result["status"] = "unknown"
        result["reason"] = query.get("reason", "") or "No untried official stable release candidate"
    if incomplete:
        result["status"] = "unknown"
    return result


def _runtime_candidate(spec: Spec, runtime: dict[str, Any]) -> Spec:
    context = RuntimeContext.from_dict(spec.runtime.to_dict())
    context.runtime_python = runtime["python_exe"]
    context.runtime_env = dict(runtime["env"])
    context.runtime_origins.update(runtime.get("expected_origins") or {})
    for package in runtime.get("replaced_packages", []):
        context.package_worktrees.pop(package, None)
    context.vllm_options = None
    if spec.framework in runtime.get("replaced_packages", []):
        context.framework_worktree = ""
        context.resolved_framework_repo = context.runtime_origins[spec.framework]
    args = list(spec.vllm_extra_args)
    implementation = runtime.get("model_implementations", {}).get("vllm", "auto")
    if implementation != "auto":
        args.append(f"--model-impl={implementation}")
    return replace(spec, runtime=context, vllm_extra_args=args)


class ModelSupportStage:
    """Select support actions; successful preparation is not full workflow success."""

    def __init__(self, repair_service: RepairService) -> None:
        self.repair_service = repair_service

    def _prepare_package_source(self, spec: Spec, ckpt: Checkpoint, package: str) -> None:
        """Use the selected runtime's package in the existing workspace lifecycle."""
        from quark.experimental.torch.quant_perf.workspace.sources import (
            ResolvedSource,
            activate_runtime,
            materialize_source,
        )

        if package in spec.runtime.package_worktrees:
            return
        manager = self.repair_service.workspace_manager
        if manager is None:
            return
        identity = compatibility.probe_runtime(spec.runtime_python, spec.runtime_env)
        origin = identity.get("packages", {}).get(package, {}).get("origin")
        if not origin:
            return
        source = materialize_source(
            ResolvedSource(
                role=package,
                kind="installed_package",
                package_names=(package,),
                package_roots=(str(Path(origin).parent),),
                modifiable=True,
            ),
            session_dir=spec.session_dir,
        )
        workspace = manager.prepare(package, source.source_root)
        ckpt.state.setdefault("resolved_sources", {})[package] = source.to_dict()
        spec.runtime.package_worktrees[package] = str(workspace.integration_path)
        activate_runtime(spec)
        ckpt.save_runtime(spec)

    def prepare_checkpoint_adapter(self, spec: Spec, ckpt: Checkpoint, error: object) -> bool:
        """Let the common repair service propose validated data for a new layout."""
        from quark.experimental.torch.mix_precision.checkpoint_adapter import checkpoint_adapter_hash
        from quark.experimental.torch.mix_precision.checkpoint_metadata import (
            CheckpointMetadata,
            checkpoint_source_stamp,
        )
        from quark.experimental.torch.quant_perf.workspace.sources import _git

        manager = self.repair_service.workspace_manager
        if not (spec.day0_support and spec.workspace_source != "readonly" and manager):
            return False
        if str(error).startswith(("no_requested_recipe:", "policy_disabled:")):
            return False
        try:
            CheckpointMetadata.from_checkpoint(spec.base_model)
        except ValueError:
            pass  # Only actual inventory/layout failures authorize data adaptation.
        else:
            if not str(error).startswith("mapping_unavailable:"):
                return False
        record = ckpt.state.setdefault("checkpoint_adaptation", {})
        if record:
            return False
        record.update(status="repairing", reason=str(error))
        ckpt.save()
        directory = Path(spec.session_dir) / "compatibility"
        source = directory / "adapter-source"
        source.mkdir(parents=True, exist_ok=True)
        filename = "checkpoint_adapter.json"
        data = {
            "schema_version": 1,
            "source_stamp": checkpoint_source_stamp(spec.base_model),
            "config": {},
            "converters": [],
            "partition_patterns": {},
            "evidence": [],
        }
        (source / filename).write_text(json.dumps(data, indent=2))
        _git(source, "init", "-b", "main")
        _git(source, "config", "user.name", "Quark Quant-Perf")
        _git(source, "config", "user.email", "quark-quant-perf@local")
        _git(source, "add", filename)
        _git(source, "commit", "-m", "Checkpoint interpretation baseline")
        workspace = manager.prepare("checkpoint_adapter", str(source))
        request = build_repair_request(
            spec, failure_class="load_run", error=error, quant_ckpt_dir=spec.base_model, verifier_profile="structure"
        )
        request.model_dir = spec.base_model
        request.verifier_profile = request.target_role = "checkpoint_adapter"
        request.source_repos = {"checkpoint_adapter": str(workspace.integration_path)}
        request.allowed_files = (filename,)
        result = self.repair_service.repair(request)
        record["status"] = result.status
        if result.status == "fixed":
            accepted = workspace.integration_path / filename
            CheckpointMetadata.from_checkpoint(spec.base_model, adapter_path=str(accepted))
            destination = directory / filename
            destination.write_bytes(accepted.read_bytes())
            spec.runtime.checkpoint_adapter_path = str(destination.resolve())
            spec.runtime.checkpoint_adapter_hash = checkpoint_adapter_hash(str(destination))
            record.update(path=spec.runtime.checkpoint_adapter_path, fingerprint=spec.runtime.checkpoint_adapter_hash)
            from quark.experimental.torch.quant_perf.workspace.sources import activate_runtime

            activate_runtime(spec)
        ckpt.save_runtime(spec)
        return result.status == "fixed"

    def restore_dependencies(
        self,
        spec: Spec,
        ckpt: Checkpoint,
        error: object,
        *,
        verify: Callable[[Spec, str], None],
        consumer: str = "transformers",
    ) -> Spec | None:
        """Restore dependencies in the selected stack and repeat the failing verification."""
        import re

        if not spec.baseline_repair_enabled or spec.workspace_source == "readonly":
            return None
        evidence = extract_failure_evidence(error)
        native_failure = bool(
            re.search(
                r"operator \w+::.*does not exist|undefined symbol|cannot open shared object", evidence.full_error, re.I
            )
        )
        if not native_failure and not re.search(
            r"No module named|ModuleNotFoundError|ImportError|cannot import name", evidence.full_error
        ):
            return None
        requirements, _ = compatibility.model_runtime_requirements(Path(spec.base_model))
        history = ckpt.state.setdefault("dependency_recovery", [])
        signature = hashlib.sha256(
            json.dumps([evidence.signature, spec.runtime_python, spec.runtime_env], sort_keys=True).encode()
        ).hexdigest()
        if any(item["signature"] == signature for item in history):
            return None
        attempt: dict[str, Any] = {"signature": signature, "requirements": requirements, "status": "building"}
        history.append(attempt)
        manifest: dict[str, Any] = {}
        try:
            identity = compatibility.probe_runtime(spec.runtime_python, spec.runtime_env)
            reinstall = []
            if native_failure or not requirements:
                diagnostics = compatibility.probe_runtime(
                    spec.runtime_python,
                    spec.runtime_env,
                    purpose="dependency_diagnostics",
                    payload={"error": evidence.full_error},
                )
                requirements.extend(diagnostics.get("requirements", []))
                for package in diagnostics.get("native_packages", []):
                    declared = next((value for value in requirements if value.startswith(package + "==")), "")
                    if not declared:
                        raise ValueError(f"No installed version was identified for dependency {package}")
                    reinstall.append(
                        compatibility._torch_requirement(
                            identity["accelerator"],
                            [declared],
                            spec.runtime_python,
                            spec.runtime_env,
                            package=package,
                        )
                        if package in {"torchvision", "torchaudio"}
                        else declared
                    )
            if not requirements:
                attempt.update(status="unresolved", reason="No declared or installed dependency could be identified")
                return None
            version = identity["packages"]["transformers"]["version"]
            root = Path(spec.session_dir) / "runtime" / "dependencies"
            root.mkdir(parents=True, exist_ok=True)
            runtime, manifest = compatibility._install_candidate(
                {"version": version, "tag": f"v{version}"},
                consumer="transformers",
                session_dir=root,
                quark_root=Path(__file__).resolve().parents[5],
                runtime_python=spec.runtime_python or sys.executable,
                runtime_env=dict(spec.runtime_env),
                required_extras=["quant_perf"],
                additional_requirements=requirements,
                **({"reinstall_requirements": reinstall} if reinstall else {}),
            )
            candidate = _runtime_candidate(spec, runtime)
            verify(candidate, consumer)
            attempt.update(
                status="accepted",
                manifest_path=manifest.get("manifest_path"),
                runtime_identity=manifest.get("runtime_identity"),
            )
            return candidate
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as failure:
            manifest = getattr(failure, "runtime_manifest", manifest)
            attempt.update(status="rejected", reason=str(failure), manifest_path=manifest.get("manifest_path"))
            compatibility._discard_candidate_payload(manifest)
            return None
        finally:
            ckpt.save()

    def repair(self, spec: Spec, ckpt: Checkpoint, error: object, *, stage: str = "baseline_execution") -> bool:
        if stage == "structure" and not spec.day0_support:
            return False
        failure = classify_failure(
            error, framework_repo=spec.active_framework_repo, kernel_repo=spec.active_kernel_repo
        )
        measurements = ckpt.state.get("baseline_measurements") or []
        low_baseline = bool(
            measurements
            and (measurements[-1].get("diagnostics") or {}).get("faults")
            and "baseline evaluation fault:" in str(error)
        )
        known_target = (
            low_baseline
            or (bool(failure.target_role) and failure.code != "framework_compatibility")
            or failure.code
            in {
                "quark_biasless_moe",
                "quark_mxfp4_block_scale_as_scalar",
                "tensor_shape_mismatch",
            }
        )
        if not (
            spec.baseline_repair_enabled
            and spec.workspace_source != "readonly"
            and (spec.can_modify_framework or (spec.day0_support and stage == "structure"))
            and not getattr(error, "code", "").startswith(("invalid_", "insufficient_"))
            and (failure.repair_eligible or low_baseline or (spec.day0_support and failure.failure_class == "unknown"))
            and (spec.day0_support or known_target)
        ):
            return False
        history = ckpt.state.setdefault("day0", {}).setdefault("repair_requests", [])
        signature = failure.evidence_signature or (failure.evidence.signature if failure.evidence else str(error))
        if any(item["signature"] == signature for item in history):
            return False
        if spec.day0_support and (stage == "structure" or "/transformers/" in str(error)):
            self._prepare_package_source(spec, ckpt, "transformers")
        try:
            request = build_repair_request(
                spec,
                failure_class="load_run",
                error=failure.evidence.full_error if failure.evidence else str(error),
                diagnosis=failure,
                quant_ckpt_dir=spec.base_model,
                verifier_profile="structure" if stage == "structure" else "load_inference",
                validate_search_bindings=stage != "structure" and not low_baseline,
            )
        except (ImportError, ValueError, StageError) as parser_error:
            ckpt.record_phase_event(
                "repair", "ineligible", reason=f"Cannot resolve verification resources: {parser_error}"
            )
            ckpt.save()
            return False
        if spec.day0_support and not request.target_role:
            request.target_role = "transformers" if stage == "structure" else "framework"
        if low_baseline:
            request.failure_class = request.verifier_profile = "baseline_accuracy"
            request.target_role = "framework"
            request.metrics["baseline_gsm8k"] = measurements[-1]["score"]
            request.immutable_constraints["baseline_faults"] = measurements[-1]["diagnostics"]["faults"]
        history.append({"signature": signature, "stage": stage})
        ckpt.save()
        write_progress(spec.session_dir, stage_detail="repairing model runtime")
        result = self.repair_service.repair(request)
        history[-1]["status"] = result.status
        ckpt.save()
        return result.status == "fixed"

    def recover(
        self, spec: Spec, ckpt: Checkpoint, reason: object, *, stage: str, verify: Callable[[Spec, str], None]
    ) -> Spec | None:
        if not spec.day0_support or spec.skip_quantization:
            return None
        consumer = (
            "transformers" if stage == "structure" else get_backend(spec.framework).execution_engines(spec)["accuracy"]
        )
        eligible = release_recovery_failure(spec, reason, consumer)
        if eligible is None:
            return None
        failure, owned_api_error, missing_roots = eligible
        options = dict(
            runtime_python=spec.runtime_python,
            runtime_env=spec.runtime_env,
            trust_remote_code=spec.hf_trust_remote_code if stage == "structure" else spec.vllm_trust_remote_code,
        )
        support = compatibility.probe_support(
            spec.base_model,
            consumer=consumer,
            engine_args=spec.expanded_vllm_args if consumer == "vllm" else [],
            **options,
        )
        consumers = [(consumer, support)]
        if consumer != "transformers" and (support["status"] != "supported" or "transformers" in missing_roots):
            dependency = compatibility.probe_support(spec.base_model, consumer="transformers", **options)
            if dependency["status"] == "unsupported":
                consumers.insert(0, ("transformers", dependency))
        day0 = ckpt.state.setdefault("day0", {})
        if (
            not owned_api_error
            and not spec.retry_compatibility
            and all(result["status"] == "supported" for _, result in consumers)
        ):
            return None
        accepted: list[Spec] = []

        def verify_candidate(runtime: dict[str, Any]) -> tuple[bool, str]:
            candidate = _runtime_candidate(spec, runtime)
            try:
                verify(candidate, consumer)
            except Exception as error:
                restored = self.restore_dependencies(candidate, ckpt, error, consumer=consumer, verify=verify)
                if restored is None:
                    raise
                candidate = restored
                runtime.update(
                    python_exe=candidate.runtime_python,
                    env=candidate.runtime_env,
                    expected_origins=candidate.runtime_origins,
                )
            accepted.append(candidate)
            return True, f"{stage} verified; full baseline remains required"

        for consumer, support in consumers:
            result = recover_runtime(
                spec.base_model,
                consumer=consumer,
                session_dir=Path(spec.session_dir) / "runtime" / "compatibility",
                **options,
                engine_args=spec.expanded_vllm_args,
                attempts=day0.get("attempts"),
                retry=spec.retry_compatibility,
                verify=verify_candidate,
                quark_root=Path(__file__).resolve().parents[5],
                allow_install=consumer == "transformers" or not bool(spec.framework_repo),
                current_failure={**support, "reason": failure.evidence.full_error if failure.evidence else str(reason)},
            )
            day0["attempts"] = result["attempts"]
            day0["resolution"] = {"status": result["status"], "stage": stage, "reason": result.get("reason", "")}
            day0.setdefault("support", {})[consumer] = result.get("support") or {"status": result["status"]}
            ckpt.save()
            if result.get("runtime"):
                manifest = result.get("manifest") or {}
                day0["active_runtime"] = {
                    key: manifest[key]
                    for key in ("manifest_path", "candidate", "status", "python", "runtime_identity")
                    if key in manifest
                }
                ckpt.save()
                return accepted[-1]
        return None
