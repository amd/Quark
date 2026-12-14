#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Parent-owned native execution for fusion fixtures.

A fixture exports ``build_case(case, context)`` and returns an ``operation(step_id)``
callable yielding a mapping of named tensors. The context contains ``model``,
``arm``, ``device``, ``vllm_config`` and the parent-assigned TP rank/size.
Fixtures own model-specific construction and graph assertions; this module owns
source isolation, runtime lifetime, output capture, comparison and timing.
Run as a script so source selection precedes importing vLLM or Quark.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

# Kernel engagement is observed on eager single-step cases only; graph capture
# cases are covered by the parent's matched decode-graph profile.
ENGAGEMENT_CASE_KINDS = frozenset({"projection", "fallback"})


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tcp_rendezvous() -> str:
    """Select one local TCPStore endpoint for a single-node worker group."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return f"tcp://127.0.0.1:{listener.getsockname()[1]}"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def declared_outputs(case: dict[str, Any]) -> list[str]:
    """Name every step's snapshots; retain support for reading legacy cases."""
    if case.get("steps"):
        names = [f"{step}/{name}" for step in case["steps"] for name in case["outputs"]]
    else:
        names = list(case["outputs"])
    if len(names) != len(set(names)):
        raise RuntimeError("expanded step/output names must be unique")
    return names


def output_comparison(case: dict[str, Any], name: str) -> dict[str, Any]:
    """Resolve a frozen per-tensor policy without inheriting a looser case tolerance."""
    policies = case.get("output_comparisons", {})
    if name in policies:
        policy = policies[name]
    else:
        tolerance = case.get("comparison", {})
        policy = {"mode": "tolerance", "rtol": tolerance.get("rtol", 0), "atol": tolerance.get("atol", 0)}
    if not isinstance(policy, dict):
        raise RuntimeError("output comparison must be a structured policy")
    if policy.get("mode") == "bitwise" and set(policy) == {"mode"}:
        return {"mode": "bitwise"}
    if policy.get("mode") != "tolerance" or set(policy) != {"mode", "rtol", "atol"}:
        raise RuntimeError("output comparison requires bitwise or explicit rtol/atol tolerance")
    if any(
        type(policy[key]) not in (int, float) or not math.isfinite(policy[key]) or policy[key] < 0
        for key in ("rtol", "atol")
    ):
        raise RuntimeError("output comparison tolerances must be finite nonnegative numbers")
    if policy["rtol"] == 0 and policy["atol"] == 0:
        return {"mode": "bitwise"}
    return dict(policy)


def kernel_family(name: str) -> str:
    """Mirror the fusion skill trace analyzer's family names for count contracts."""
    value = re.sub(r"\s+", " ", name.strip())
    value = re.sub(r"0x[0-9a-fA-F]+", "0x#", value)
    if value.startswith("void "):
        value = value[5:]
    if value.startswith(("at::", "ck::", "rocprim::", "cub::")) and "<" in value:
        value = value.split("<", 1)[0]
    return re.sub(r"(_(?:run|kernel|fused|poi|red|persistent)?_?)[0-9]+$", r"\1#", value)


@contextmanager
def changed_line_monitor(source: Path, changed_lines: dict[str, list[int]]) -> Iterator[dict[str, set[int]]]:
    """Record which candidate-changed function-body lines the fixture executes.

    Only code inside function scopes counts, so importing a module (which runs
    its module and class bodies) cannot make a never-called change look covered.
    """
    targets = {os.path.realpath(source / name): (name, set(lines)) for name, lines in changed_lines.items() if lines}
    executed: dict[str, set[int]] = {name: set() for name, _ in targets.values()}
    if not targets:
        yield executed
        return
    resolved: dict[str, tuple[str, set[int]] | None] = {}

    def target_for(code: Any) -> tuple[str, set[int]] | None:
        if not code.co_flags & inspect.CO_OPTIMIZED:
            return None
        filename = code.co_filename
        if filename not in resolved:
            resolved[filename] = targets.get(os.path.realpath(filename))
        return resolved[filename]

    monitoring = getattr(sys, "monitoring", None)
    if monitoring is not None:
        tool = next(
            (candidate for candidate in (monitoring.COVERAGE_ID, 3, 4) if monitoring.get_tool(candidate) is None),
            None,
        )
        if tool is None:
            raise RuntimeError("no free sys.monitoring tool id for production coverage")
        monitoring.use_tool_id(tool, "quark-fusion-production-coverage")

        def on_line(code: Any, line: int) -> Any:
            target = target_for(code)
            if target is not None and line in target[1]:
                executed[target[0]].add(line)
            # Each location is recorded at most once; disable it afterwards.
            return monitoring.DISABLE

        monitoring.register_callback(tool, monitoring.events.LINE, on_line)
        monitoring.set_events(tool, monitoring.events.LINE)
        try:
            yield executed
        finally:
            monitoring.set_events(tool, 0)
            monitoring.register_callback(tool, monitoring.events.LINE, None)
            monitoring.free_tool_id(tool)
        return

    def local_trace(frame: Any, event: str, _argument: Any) -> Any:
        if event == "line":
            target = target_for(frame.f_code)
            if target is not None and frame.f_lineno in target[1]:
                executed[target[0]].add(frame.f_lineno)
        return local_trace

    def global_trace(frame: Any, _event: str, _argument: Any) -> Any:
        return local_trace if target_for(frame.f_code) is not None else None

    previous = sys.gettrace()
    sys.settrace(global_trace)
    try:
        yield executed
    finally:
        sys.settrace(previous)


@contextmanager
def kernel_family_counter(enabled: bool) -> Iterator[dict[str, Any]]:
    """Count launched GPU kernels by family; failures are recorded, not raised."""
    record: dict[str, Any] = {}
    if not enabled:
        yield record
        return
    import torch

    try:
        profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
        profiler.__enter__()
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
        yield record
        return
    try:
        yield record
    finally:
        try:
            torch.cuda.synchronize()
            profiler.__exit__(None, None, None)
            counts: Counter[str] = Counter()
            for event in profiler.events():
                if str(getattr(event, "device_type", "")).endswith(("CUDA", "PrivateUse1")):
                    counts[kernel_family(event.name)] += 1
            record["counts"] = dict(counts)
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"


def capture_outputs(
    operation: Any, case: dict[str, Any], directory: Path, root: Path, receipt: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Snapshot each replay before the next invocation can mutate its storage."""
    import torch

    declared_outputs(case)
    evidence: list[dict[str, Any]] = []
    previous: dict[str, Any] = {}
    for step in case.get("steps") or [None]:
        if receipt is not None:
            receipt["execution_phase"] = "execute"
        outputs = operation(step) if step is not None else operation()
        torch.cuda.synchronize()
        if receipt is not None:
            receipt["execution_phase"] = "outputs"
        if not isinstance(outputs, dict) or set(outputs) != set(case["outputs"]):
            raise RuntimeError("fixture must return exactly every declared input/output/scale/state tensor")
        current = {}
        for name in case["outputs"]:
            tensor = outputs[name]
            if not isinstance(tensor, torch.Tensor):
                raise TypeError("declared output must be a tensor: " + name)
            role = case.get("tensor_roles", {}).get(name)
            if role == "input":
                if tensor.ndim == 0 or tensor.shape[0] != case["rows"]:
                    raise RuntimeError("native input rows differ from the frozen case")
                if case["layout"] == "noncontiguous" and tensor.is_contiguous():
                    raise RuntimeError("declared noncontiguous case used a contiguous input")
            snapshot = tensor.detach().cpu().clone()
            current[name] = snapshot
            if case.get("kind") == "production_graph" and name in previous and role in {"input", "state_input"}:
                if torch.equal(
                    previous[name].contiguous().reshape(-1).view(torch.uint8),
                    snapshot.contiguous().reshape(-1).view(torch.uint8),
                ):
                    raise RuntimeError("graph replay did not change its declared input/state: " + name)
            path = directory / f"output-{len(evidence)}.pt"
            torch.save(snapshot, path)
            evidence.append(
                {
                    "name": f"{step}/{name}" if step is not None else name,
                    "path": str(path.relative_to(root)),
                    "sha256": digest(path),
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "stride": list(tensor.stride()),
                }
            )
        previous = current
    return evidence


@contextmanager
def vllm_runtime(request: dict[str, Any], case: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Keep the current config alive across all dependent initialization/work."""
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.engine.arg_utils import EngineArgs
    from vllm.usage.usage_lib import UsageContext

    from quark.experimental.torch.mix_precision.vllm_args import VllmArgs

    tp, rank = request.get("tp", 1), request.get("rank", 0)
    if type(tp) is not int or tp < 1 or type(rank) is not int or not 0 <= rank < tp:
        raise RuntimeError("invalid parent-assigned tensor parallel rank/size")
    if not torch.cuda.is_available() or torch.cuda.device_count() != tp:
        raise RuntimeError("fusion verifier requires the parent's complete TP GPU allocation")
    torch.cuda.set_device(rank)
    engine_request = VllmArgs.from_dict(request["engine_request"]).with_overrides(skip_tokenizer_init=True)
    if case["kind"] not in {"production_graph", "full_forward"}:
        engine_request = engine_request.with_overrides(enforce_eager=True, compilation_config={"mode": 0})
    options = engine_request.resolve(required={"model": request["model"], "tensor_parallel_size": tp})
    config = EngineArgs(**options).create_engine_config(
        usage_context=UsageContext.LLM_CLASS,
    )
    config.parallel_config.rank = rank
    with set_current_vllm_config(config):
        rendezvous = request.get("rendezvous")
        if tp > 1 and not rendezvous:
            raise RuntimeError("multi-TP verification requires a shared parent-owned rendezvous")
        try:
            if tp > 1:
                from vllm.distributed import set_custom_all_reduce

                set_custom_all_reduce(not config.parallel_config.disable_custom_all_reduce)
            init_distributed_environment(
                world_size=tp,
                rank=rank,
                local_rank=rank,
                backend="nccl",
                distributed_init_method=rendezvous or tcp_rendezvous(),
                **({"timeout": timedelta(seconds=request.get("worker_timeout_seconds", 600))} if tp > 1 else {}),
            )
            dcp = getattr(config.parallel_config, "decode_context_parallel_size", 1) if tp > 1 else 1
            initialize_model_parallel(
                tensor_model_parallel_size=tp,
                **({"decode_context_model_parallel_size": dcp} if dcp != 1 else {}),
            )
            yield {
                "model": request["model"],
                "device": torch.device(f"cuda:{rank}"),
                "vllm_config": config,
                "rank": rank,
                "local_rank": rank,
                "tensor_parallel_rank": rank,
                "tensor_parallel_size": tp,
                "world_size": tp,
            }
        finally:
            # vLLM 0.25 exposes these cleanup functions without annotations.
            cast(Callable[[], None], destroy_model_parallel)()
            cast(Callable[[], None], destroy_distributed_environment)()


def run_worker(request: dict[str, Any], case: dict[str, Any], arm: str, directory: Path, timing: bool) -> int:
    source = Path(request["sources"][arm]).resolve()
    receipt: dict[str, Any] = {
        "case_id": "microbenchmark" if timing else case["id"],
        "arm": arm,
        "rank": request.get("rank", 0),
        "local_rank": request.get("rank", 0),
        "tp": request.get("tp", 1),
        "source_root": str(source),
        "source_files": {},
        # sys.argv omits the interpreter and its flags; the parent records the
        # full Popen command. Use the original process command so both receipts
        # describe the same invocation, including venv paths and Python flags.
        "argv": list(sys.orig_argv),
        "pid": os.getpid(),
        "start_ticks": Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
        "started_at": datetime.now(UTC).isoformat(),
        "outputs": [],
        "execution_phase": "bootstrap",
        "visibility": {
            key: os.environ.get(key) for key in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
        },
    }
    directory.mkdir(parents=True, exist_ok=True)
    try:
        sys.path.insert(0, str(source))
        import torch
        import vllm

        if not Path(vllm.__file__).resolve().is_relative_to(source):
            raise RuntimeError("worker imported vLLM outside its bound source")
        receipt["source_files"] = {name: digest(source / name) for name in request["source_paths"]}
        torch.manual_seed(0)
        changed_lines = (request.get("candidate_changed_lines") or {}) if arm == "candidate" and not timing else {}
        observe_kernels = (
            not timing and bool(request.get("engagement_families")) and case.get("kind") in ENGAGEMENT_CASE_KINDS
        )
        with vllm_runtime(request, case) as context, changed_line_monitor(source, changed_lines) as executed_lines:
            receipt["device"] = str(context["device"])
            receipt["execution_phase"] = "fixture"
            module_spec = importlib.util.spec_from_file_location("fusion_case_fixture", request["fixture"])
            if module_spec is None or module_spec.loader is None:
                raise RuntimeError("cannot import fusion fixture")
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
            operation = module.build_case(case, {**context, "arm": arm})
            if not callable(operation):
                raise TypeError("build_case must return a callable")
            receipt["execution_phase"] = "execute"
            with kernel_family_counter(observe_kernels) as kernels:
                receipt["outputs"] = capture_outputs(operation, case, directory, Path(request["root"]), receipt)
            if observe_kernels:
                receipt["kernel_families"] = kernels
            if changed_lines:
                receipt["candidate_changed_lines_executed"] = {
                    name: sorted(lines) for name, lines in executed_lines.items()
                }
            if timing:
                receipt["execution_phase"] = "timing"

                def timed_operation() -> Any:
                    return operation(case["steps"][0]) if case.get("steps") else operation()

                for _ in range(5):
                    timed_operation()
                torch.cuda.synchronize()
                samples = []
                for _ in range(5):
                    if request.get("tp", 1) > 1:
                        torch.distributed.barrier()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    timed_operation()
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end))
                receipt["samples_ms"] = samples
            receipt["execution_phase"] = "completed"
        receipt["returncode"] = 0
    except Exception as error:
        receipt.update(
            returncode=1, error_type=type(error).__name__, error_message=str(error), traceback=traceback.format_exc()
        )
    finally:
        receipt["finished_at"] = datetime.now(UTC).isoformat()
        write_json(directory / "native.json", receipt)
    return int(receipt["returncode"])


def compare_outputs(root: Path, case: dict[str, Any], receipts: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare actual captured tensors under the predeclared case tolerances."""
    import torch

    comparisons: dict[str, Any] = {}
    mappings = [{output["name"]: output for output in receipt["outputs"]} for receipt in receipts]
    policies = {
        f"{step}/{name}" if step is not None else name: output_comparison(case, name)
        for step in case.get("steps") or [None]
        for name in case["outputs"]
    }
    for name in declared_outputs(case):
        expected = policies[name]
        tensors = []
        for mapping in mappings:
            output = mapping[name]
            path = (root / output["path"]).resolve()
            if not path.is_relative_to(root.resolve()) or digest(path) != output["sha256"]:
                raise RuntimeError("native tensor evidence changed")
            tensors.append(torch.load(path, map_location="cpu", weights_only=True))
        try:
            left, right = tensors
            if left.shape != right.shape or left.dtype != right.dtype:
                raise AssertionError("output shape or dtype differs")
            # CPU arithmetic on float8 is not universally implemented. Compare
            # raw storage for exact contracts, including signed zero and empty
            # tensors; use a supported dtype only for finite/tolerance checks.
            if left.is_floating_point() and not (
                torch.isfinite(left.to(torch.float64)).all() and torch.isfinite(right.to(torch.float64)).all()
            ):
                raise AssertionError("output contains nonfinite values")
            rtol, atol = float(expected.get("rtol", 0)), float(expected.get("atol", 0))
            if (rtol == 0 and atol == 0) or not left.is_floating_point():
                if not torch.equal(
                    left.contiguous().reshape(left.numel()).view(torch.uint8),
                    right.contiguous().reshape(right.numel()).view(torch.uint8),
                ):
                    raise AssertionError("output bytes differ")
            else:
                torch.testing.assert_close(
                    left.to(torch.float64), right.to(torch.float64), rtol=rtol, atol=atol, equal_nan=False
                )
            comparisons[name] = {"passed": True, "policy": expected}
        except AssertionError as error:
            comparisons[name] = {"passed": False, "policy": expected, "error": str(error)}
    return comparisons


def launch_worker(
    request_path: Path, request: dict[str, Any], case_index: int, arm: str, slot: str, timing: bool = False
) -> dict[str, Any]:
    directory = Path(request["root"]) / "verifier-artifacts" / slot
    directory.mkdir(parents=True, exist_ok=False)
    argv = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--request",
        str(request_path),
        "--worker",
        arm,
        "--case-index",
        str(case_index),
        "--slot",
        slot,
    ]
    if timing:
        argv.append("--timing")
    if request.get("tp", 1) > 1:
        return launch_tp_workers(argv, request, directory)
    timeout = worker_timeout(request)
    stopped = None
    started = time.monotonic_ns()
    with (directory / "stdout.log").open("w") as stdout, (directory / "stderr.log").open("w") as stderr:
        # A private session lets cleanup reach any descendants the worker spawned.
        process = subprocess.Popen(argv, env=dict(os.environ), stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            stopped = "worker timeout"
        finally:
            stop_process_group(process)
    path = directory / "native.json"
    receipt = json.loads(path.read_text()) if path.is_file() else {}
    # The driver records completion independently of the worker's report.
    write_json(
        directory / "process.json",
        {
            "argv": argv,
            "pid": process.pid,
            "returncode": process.returncode,
            "started_monotonic_ns": started,
            "finished_monotonic_ns": time.monotonic_ns(),
            "stop_reason": stopped,
        },
    )
    if stopped:
        raise RuntimeError(f"{stopped} after {timeout}s: {slot}")
    if receipt.get("returncode") != process.returncode or not receipt:
        raise RuntimeError("worker completion and native receipt disagree: " + slot)
    return {"path": str(path.relative_to(Path(request["root"]))), "sha256": digest(path), "receipt": receipt}


def worker_timeout(request: dict[str, Any]) -> float:
    """Bound every native worker launch, TP1 or TP>1, by the same validated budget."""
    timeout = request.get("worker_timeout_seconds", 600)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise RuntimeError("invalid worker timeout")
    return timeout


def stop_process_group(process: subprocess.Popen[Any], grace_seconds: float = 5) -> None:
    """Terminate the worker's own session, then reap the leader.

    The worker was started with ``start_new_session=True``, so its process
    group contains only this launch and its descendants.
    """
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def launch_tp_workers(argv: list[str], request: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Launch all ranks before waiting; bound a failed collective's lifetime.

    Only children created by this invocation are cleaned up. Their logs and
    process completions survive even when a worker cannot write a receipt.
    """
    tp = request["tp"]
    if type(tp) is not int or tp < 2:
        raise RuntimeError("invalid TP worker count")
    timeout = worker_timeout(request)
    root = Path(request["root"])
    children: list[tuple[Any, Path, list[str], int]] = []
    stopped = None
    # AITER custom all-reduce needs a TCPStore. All ranks must join the same
    # endpoint; never change production collectives to accommodate the harness.
    rendezvous = tcp_rendezvous()
    with ExitStack() as stack:
        try:
            for rank in range(tp):
                rank_dir = directory / f"rank-{rank}"
                rank_dir.mkdir()
                command = [*argv, "--rank", str(rank), "--rendezvous", rendezvous]
                stdout = stack.enter_context((rank_dir / "stdout.log").open("w"))
                stderr = stack.enter_context((rank_dir / "stderr.log").open("w"))
                started = time.monotonic_ns()
                child = subprocess.Popen(command, env=dict(os.environ), stdout=stdout, stderr=stderr)
                children.append((child, rank_dir, command, started))
            deadline = time.monotonic() + timeout
            failure_deadline = None
            while any(child.poll() is None for child, *_ in children):
                now = time.monotonic()
                if failure_deadline is None and any(child.poll() not in (None, 0) for child, *_ in children):
                    failure_deadline = now + 5
                if now >= deadline or (failure_deadline is not None and now >= failure_deadline):
                    stopped = "worker timeout" if now >= deadline else "another TP rank failed"
                    break
                time.sleep(0.05)
        finally:
            for child, *_ in children:
                if child.poll() is None:
                    child.terminate()
            for child, rank_dir, command, started in children:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                write_json(
                    rank_dir / "process.json",
                    {
                        "argv": command,
                        "pid": child.pid,
                        "returncode": child.returncode,
                        "started_monotonic_ns": started,
                        "finished_monotonic_ns": time.monotonic_ns(),
                        "stop_reason": stopped,
                    },
                )
    references = []
    for rank, (child, rank_dir, command, _) in enumerate(children):
        path = rank_dir / "native.json"
        receipt = json.loads(path.read_text()) if path.is_file() else {}
        if (
            receipt.get("returncode") != child.returncode
            or receipt.get("rank") != rank
            or receipt.get("tp") != tp
            or receipt.get("pid") != child.pid
            or receipt.get("argv") != command
        ):
            raise RuntimeError(f"TP rank {rank} completion and native receipt disagree: {directory.name}; {stopped}")
        references.append({"path": str(path.relative_to(root)), "sha256": digest(path), "receipt": receipt})
    return {"workers": references}


def worker_references(reference: dict[str, Any]) -> list[dict[str, Any]]:
    """Read both the TP1 receipt and a complete multi-rank launch."""
    return reference["workers"] if "workers" in reference else [reference]


def engagement_failure(case: dict[str, Any], receipts: list[dict[str, Any]], families: dict[str, Any]) -> str | None:
    """Explain why a case did not show its declared fused/fallback path, if observable.

    Equal outputs alone cannot distinguish a dormant fused path from a correct
    one. Kernel families come from the frozen count contract: a fused case must
    launch more of an introduced family or fewer of a removed family than B0,
    and a fallback case must launch exactly the same declared families.
    """
    increased, decreased = list(families.get("increased", [])), list(families.get("decreased", []))
    if case.get("kind") not in ENGAGEMENT_CASE_KINDS or not case.get("rows") or not (increased or decreased):
        return None
    totals: dict[str, Counter[str]] = {"baseline": Counter(), "candidate": Counter()}
    for receipt in receipts:
        observed = receipt.get("kernel_families") or {}
        if "counts" not in observed:
            # Profiling is unavailable; the matched decode-graph profile still decides.
            return None
        totals[receipt["arm"]].update(observed["counts"])
    if not sum(totals["baseline"].values()) or not sum(totals["candidate"].values()):
        return None
    declared = {
        family: {"baseline": totals["baseline"][family], "candidate": totals["candidate"][family]}
        for family in [*increased, *decreased]
    }
    engaged = any(totals["candidate"][f] > totals["baseline"][f] for f in increased) or any(
        totals["candidate"][f] < totals["baseline"][f] for f in decreased
    )
    if case.get("expected_path") == "fused" and not engaged:
        return "declared fused case launched the same declared kernel families as B0: " + json.dumps(declared)
    if case.get("expected_path") == "fallback" and any(
        counts["baseline"] != counts["candidate"] for counts in declared.values()
    ):
        return "declared fallback case changed declared kernel families: " + json.dumps(declared)
    return None


def check_baseline_reproducible(
    root: Path,
    case: dict[str, Any],
    first: list[dict[str, Any]],
    repeat: list[dict[str, Any]],
    observed: dict[str, Any],
    result: dict[str, Any],
    tp: int,
) -> None:
    """Require B0 to reproduce itself across processes under the frozen comparison policy.

    Cross-arm comparisons run each arm in a fresh process. If B0 cannot match a
    second B0 run, a candidate mismatch on that tensor carries no information,
    so the instrument is repaired before any candidate result exists: input or
    state snapshots belong to the fixture, output policies to the frozen plan.
    """
    if len(repeat) != tp or any(
        receipt.get("returncode") or receipt.get("execution_phase") != "completed" for receipt in repeat
    ):
        raise RuntimeError("baseline fixture repeat failed: " + str(result.get("native_error_message")))
    differing: dict[str, list[str]] = {}
    for rank in range(tp):
        pair = [next(receipt for receipt in receipts if receipt.get("rank", 0) == rank) for receipts in (first, repeat)]
        failed = [name for name, check in compare_outputs(root, case, pair).items() if not check["passed"]]
        if failed:
            differing[str(rank)] = failed
    if not differing:
        return
    roles = case.get("tensor_roles", {})
    inputs = any(
        roles.get(name.rsplit("/", 1)[-1]) in {"input", "state_input"} for names in differing.values() for name in names
    )
    observed.update(passed=False, nondeterministic_outputs=differing)
    result.update(
        failure_phase="determinism",
        failure_kind="baseline_input_nondeterminism" if inputs else "baseline_nondeterminism",
    )
    raise RuntimeError(
        f"B0 case {case['id']} does not reproduce itself under the frozen comparison policy: " + json.dumps(differing)
    )


def qualify_baseline_fixture(request_path: Path) -> dict[str, Any]:
    """Execute every frozen case on B0 before production implementation starts.

    This proves fixture executability, including all TP ranks and graph steps.
    It is deliberately separate from the two-arm numerical acceptance verdict.
    """
    request = json.loads(request_path.read_text())
    root = Path(request["root"])
    tp = request.get("tp", 1)
    result: dict[str, Any] = {"passed": False, "mode": "baseline_fixture", "cases": [], "tp": tp}

    def launch(index: int, slot: str, observed: dict[str, Any], timing: bool = False) -> list[dict[str, Any]]:
        for key in list(result):
            if key.startswith(("failure_", "native_error_")):
                del result[key]
        result.update(failure_arm="baseline", failure_case=request["cases"][index]["id"], failure_phase="worker_launch")
        try:
            references = worker_references(launch_worker(request_path, request, index, "baseline", slot, timing=timing))
            observed["native_receipts"] = [{k: v for k, v in ref.items() if k != "receipt"} for ref in references]
        finally:
            # A timeout or missing rank receipt must still expose every surviving
            # native/process record to the parent and the repair owner.
            directory = root / "verifier-artifacts" / slot
            for filename, key in (("native.json", "native_receipts"), ("process.json", "process_receipts")):
                if key not in observed:
                    observed[key] = [
                        {"path": str(path.relative_to(root)), "sha256": digest(path)}
                        for path in sorted(directory.rglob(filename))
                    ]
        result["failure_phase"] = "receipt_validation"
        receipts = [ref["receipt"] for ref in references]
        failed = next((receipt for receipt in receipts if receipt.get("returncode")), None)
        if failed:
            result.update(
                failure_rank=failed.get("rank", 0),
                failure_phase=failed.get("execution_phase"),
                native_error_type=failed.get("error_type"),
                native_error_message=failed.get("error_message"),
            )
        return receipts

    try:
        if not request["cases"]:
            raise RuntimeError("baseline fixture requires frozen cases")
        for index, case in enumerate(request["cases"]):
            observed: dict[str, Any] = {"id": case["id"], "passed": False}
            result["cases"].append(observed)
            receipts = launch(index, f"baseline-{index}", observed)
            if len(receipts) != tp or {receipt.get("rank", 0) for receipt in receipts} != set(range(tp)):
                raise RuntimeError("baseline fixture lacks every TP rank")
            for receipt in receipts:
                if receipt.get("arm") != "baseline" or receipt.get("case_id") != case["id"]:
                    raise RuntimeError("baseline fixture receipt belongs to another arm/case")
                if case.get("expected_error_parity"):
                    expected = case.get("expected_error") or {}
                    if not expected or (
                        receipt.get("returncode"),
                        receipt.get("execution_phase"),
                        receipt.get("error_type"),
                        receipt.get("error_message"),
                    ) != (1, "execute", expected.get("error_type"), expected.get("error_message")):
                        raise RuntimeError("baseline did not exercise the frozen expected error")
                elif receipt.get("returncode") or receipt.get("execution_phase") != "completed":
                    raise RuntimeError("baseline fixture failed: " + str(receipt.get("error_message")))
                elif {output["name"] for output in receipt.get("outputs", [])} != set(declared_outputs(case)):
                    raise RuntimeError("baseline fixture lacks declared step/output snapshots")
            observed["passed"] = True
            if not case.get("expected_error_parity"):
                check_baseline_reproducible(
                    root,
                    case,
                    receipts,
                    launch(index, f"baseline-{index}-repeat", observed.setdefault("repeat", {})),
                    observed,
                    result,
                    tp,
                )
        projection = next(index for index, case in enumerate(request["cases"]) if case["kind"] == "projection")
        result["timing"] = {"id": "microbenchmark", "passed": False}
        receipts = launch(projection, "baseline-timing", result["timing"], timing=True)
        result["timing_receipts"] = result["timing"]["native_receipts"]
        if len(receipts) != tp or {receipt.get("rank", 0) for receipt in receipts} != set(range(tp)):
            raise RuntimeError("baseline timing lacks every TP rank")
        if any(
            receipt.get("arm") != "baseline"
            or receipt.get("case_id") != "microbenchmark"
            or receipt.get("returncode")
            or receipt.get("execution_phase") != "completed"
            or not receipt.get("outputs")
            or len(receipt.get("samples_ms", [])) != 5
            or any(not math.isfinite(value) or value <= 0 for value in receipt["samples_ms"])
            for receipt in receipts
        ):
            raise RuntimeError("baseline projection timing did not complete")
        result["baseline_samples_ms"] = [
            max(receipt["samples_ms"][sample] for receipt in receipts) for sample in range(5)
        ]
        result["timing"]["passed"] = True
        for key in list(result):
            if key.startswith(("failure_", "native_error_")):
                del result[key]
        result["passed"] = True
    except Exception as error:
        result.update(error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
    finally:
        write_json(root / "baseline-fixture.json", result)
    return result


def run_driver(request_path: Path) -> dict[str, Any]:
    request = json.loads(request_path.read_text())
    root = Path(request["root"])
    tp = request.get("tp", 1)
    result: dict[str, Any] = {
        "passed": False,
        "validation_outcome": "invalid_execution",
        "cases": [],
        "driver_version": 1,
        "tp": tp,
    }
    try:
        candidate_receipts: list[dict[str, Any]] = []
        for index, case in enumerate(request["cases"]):
            references = []
            for arm in ("baseline", "candidate"):
                try:
                    launched = worker_references(
                        launch_worker(request_path, request, index, arm, f"case-{index}-{arm}")
                    )
                except Exception:
                    result.update(failure_arm=arm, failure_phase="worker_launch")
                    raise
                references.extend(launched)
                failed = next((ref["receipt"] for ref in launched if ref["receipt"]["returncode"]), None)
                if failed is not None and (
                    not case.get("expected_error_parity") or failed["execution_phase"] == "bootstrap"
                ):
                    result["failure_arm"] = arm
                    result["failure_rank"] = failed.get("rank", 0)
                    result["failure_phase"] = failed["execution_phase"]
                    result["error"] = failed.get("error_message")
                    # A callable can contain a fixture defect too. Preserve the
                    # crash for diagnosis; only compared outputs prove a
                    # numerical failure of the candidate implementation.
                    break
            receipts = [reference["receipt"] for reference in references]
            candidate_receipts.extend(receipt for receipt in receipts if receipt.get("arm") == "candidate")
            observed: dict[str, Any] = {
                "id": case["id"],
                "outputs": declared_outputs(case),
                "passed": False,
                "execution": "error",
                "native_receipts": [{k: v for k, v in ref.items() if k != "receipt"} for ref in references],
            }
            result["cases"].append(observed)
            pairs = {(r["arm"], r.get("rank", 0)) for r in receipts}
            complete = len(receipts) == 2 * tp and pairs == {
                (arm, rank) for arm in ("baseline", "candidate") for rank in range(tp)
            }
            if not complete or any(receipt["returncode"] for receipt in receipts):
                if not complete:
                    result["error"] = "case lacks every independent source/TP-rank pair"
                if case.get("expected_error_parity") and complete:
                    errors = {(r["returncode"], r.get("error_type"), r.get("error_message")) for r in receipts}
                    observed["passed"] = len(errors) == 1 and all(r["execution_phase"] == "execute" for r in receipts)
                    if case.get("expected_error"):
                        observed["passed"] = observed["passed"] and errors == {
                            (1, case["expected_error"]["error_type"], case["expected_error"]["error_message"])
                        }
                if not observed["passed"]:
                    return result
            else:
                if case.get("expected_error_parity"):
                    result["error"] = "frozen native error was not exercised"
                    return result
                observed["rank_comparisons"] = {
                    str(rank): compare_outputs(root, case, [r for r in receipts if r.get("rank", 0) == rank])
                    for rank in range(tp)
                }
                observed["comparison"] = (
                    observed["rank_comparisons"]["0"]
                    if tp == 1
                    else {
                        f"rank-{rank}/{name}": check
                        for rank, compared in observed["rank_comparisons"].items()
                        for name, check in compared.items()
                    }
                )
                observed["passed"] = all(item["passed"] for item in observed["comparison"].values())
                if not observed["passed"]:
                    observed["execution"] = "completed"
                    # Preserve the earliest failed step: a real output failure
                    # must not be downgraded by its later recurrent-state drift.
                    for step in case.get("steps") or [None]:
                        roles = {
                            (f"rank-{rank}/" if tp > 1 else "")
                            + (f"{step}/{name}" if step is not None else name): case.get("tensor_roles", {}).get(name)
                            for rank in range(tp)
                            for name in case["outputs"]
                        }
                        failures = [name for name in roles if not observed["comparison"][name]["passed"]]
                        if not failures:
                            continue
                        observed["failure_step"] = step
                        observed["failure_ranks"] = (
                            sorted({int(name.split("/", 1)[0][5:]) for name in failures}) if tp > 1 else [0]
                        )
                        input_mismatches = [name for name in failures if roles[name] in {"input", "state_input"}]
                        if input_mismatches:
                            observed["input_mismatches"] = input_mismatches
                            result["failure_phase"] = "input_comparison"
                            result["failure_kind"] = "input_comparability"
                            result["error"] = (
                                "native input/state snapshots are not comparable under the frozen policy; "
                                "diagnose fixture generation, snapshot timing or production mutation before attribution"
                            )
                        else:
                            result["validation_outcome"] = "valid_fail"
                        return result
                engagement = engagement_failure(case, receipts, request.get("engagement_families") or {})
                if engagement is not None:
                    observed["execution"] = "completed"
                    observed["engagement"] = engagement
                    result.update(failure_phase="engagement", failure_kind="production_engagement", error=engagement)
                    return result
            observed["execution"] = "completed"
        changed_lines = request.get("candidate_changed_lines") or {}
        if changed_lines:
            executed: dict[str, set[int]] = {name: set() for name in changed_lines}
            for receipt in candidate_receipts:
                for name, lines in (receipt.get("candidate_changed_lines_executed") or {}).items():
                    executed.setdefault(name, set()).update(lines)
            result["production_coverage"] = {
                name: {"changed_function_lines": sorted(lines), "executed": sorted(executed.get(name, ()))}
                for name, lines in changed_lines.items()
            }
            unexercised = [name for name, lines in changed_lines.items() if lines and not executed.get(name)]
            if unexercised:
                result.update(
                    failure_phase="production_coverage",
                    failure_kind="fixture_production_coverage",
                    error="no frozen case executed the candidate's changed production code in: "
                    + ", ".join(unexercised),
                )
                return result
        # Interleave fresh native processes, including the second no-change A control.
        projection = next(i for i, case in enumerate(request["cases"]) if case["kind"] == "projection")
        benchmark: dict[str, Any] = {
            "scope": "diagnostic",
            "segment": "producer_quant_consumers",
            "order": [],
            "baseline_ms": [],
            "candidate_ms": [],
            "no_change_control_ms": [],
            "native_receipts": [],
        }
        result["microbenchmark"] = benchmark
        for index, arm in enumerate(("baseline", "candidate", "candidate", "baseline")):
            try:
                references = worker_references(
                    launch_worker(request_path, request, projection, arm, f"timing-{index}-{arm}", timing=True)
                )
            except Exception:
                result.update(failure_arm=arm, failure_phase="worker_launch")
                raise
            receipts = [ref["receipt"] for ref in references]
            benchmark["native_receipts"].extend({k: v for k, v in ref.items() if k != "receipt"} for ref in references)
            benchmark["order"].append("A" if arm == "baseline" else "B")
            if len(receipts) != tp or {r.get("rank", 0) for r in receipts} != set(range(tp)):
                result.update(failure_arm=arm, failure_phase="receipt_validation")
                raise RuntimeError("full-segment timing lacks all TP ranks")
            failed = next((receipt for receipt in receipts if receipt["returncode"]), None)
            if failed is not None:
                result.update(
                    failure_arm=arm,
                    failure_rank=failed.get("rank", 0),
                    failure_phase=failed["execution_phase"],
                    error=failed.get("error_message"),
                )
                return result
            if any(len(r.get("samples_ms", [])) != 5 for r in receipts):
                result.update(failure_arm=arm, failure_phase="receipt_validation")
                raise RuntimeError("full-segment timing requires five aligned samples per rank")
            # Each sample measures one synchronized collective iteration. Its
            # latency is the slowest rank, rather than an average over GPUs.
            samples = [max(r["samples_ms"][sample] for r in receipts) for sample in range(5)]
            benchmark[arm + "_ms"].extend(samples)
            if index == 3:
                benchmark["no_change_control_ms"] = samples
        result.update(passed=True, validation_outcome="valid_pass")
        return result
    except Exception as error:
        result.update(error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        return result
    finally:
        write_json(root / "unit.json", result)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--worker", choices=("baseline", "candidate"))
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--slot", default="")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--baseline-fixture", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--rendezvous")
    args = parser.parse_args()
    if args.worker:
        request = json.loads(args.request.read_text())
        request.update(rank=args.rank, rendezvous=args.rendezvous)
        directory = Path(request["root"]) / "verifier-artifacts" / args.slot
        if request.get("tp", 1) > 1:
            directory /= f"rank-{args.rank}"
        return run_worker(
            request,
            request["cases"][args.case_index],
            args.worker,
            directory,
            args.timing,
        )
    result = qualify_baseline_fixture(args.request) if args.baseline_fixture else run_driver(args.request)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
