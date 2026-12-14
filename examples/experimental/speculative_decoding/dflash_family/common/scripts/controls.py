#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Container-side pieces of the DSpark/DFlash2 controls phase.

Subcommands (JSON via ``--out``; exit 0 ok, 1 not ok, 2 crash): init-checkpoint, torchspec-import, compare-weights, probe-request, forward-eval, gpu-gate."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

SCHEMA_INIT = "dflash_family_controls_init_v1"
SCHEMA_IMPORT = "dflash_family_controls_import_v1"
SCHEMA_COMPARE = "dflash_family_controls_compare_v1"
SCHEMA_PROBE = "dflash_family_controls_probe_v1"
SCHEMA_FORWARD_EVAL = "dflash_family_controls_forward_eval_v1"
SCHEMA_GPU_GATE = "dflash_family_controls_gpu_gate_v1"
GPU_GATE_SCRIPT = Path(__file__).resolve().parent / "gpu_gate.py"
SITECUSTOMIZE_DIR = Path(__file__).resolve().parent.parent / "python"
ITERATION_DIR = "iter_0000001"
TRACKER_FILE = "latest_checkpointed_iteration.txt"
METHODS = ("dspark", "dflash2")
#: Published tensors a ``HF -> TorchSpec -> HF`` round trip may drop: drafts share
#: the target LM head, so TorchSpec neither trains nor exports one.
ROUNDTRIP_DROPPABLE = ("lm_head.weight",)
PROBE_PROMPT = "Briefly explain what speculative decoding is."
#: TorchSpec lines meaning a forward-only control did not evaluate the published weights or lost samples.
#: Tracebacks alone are not checked (Ray prints benign ones on teardown).
FORWARD_EVAL_FORBIDDEN = (
    "Failed to load",
    "skipping load",
    "(lossy)",
    "Engine dispatch failed",
    "Pool insufficient",
)
FORWARD_EVAL_COMPLETION = "Training completed:"
#: Lines the Quark ``sitecustomize`` prints once a patch is armed, as the training container requires
#: (``dflash_family.training``; a test keeps them equal): always-on patches, then opt-in ones with their switch.
ALWAYS_REQUIRED_MARKERS = (
    "[qsd] adamw-patch armed",
    "[qsd] metrics-tee armed",
    "[qsd] adam-step observable armed",
)
PATCH_MARKERS = (
    ("QSD_FLEX_DYNAMIC", "[qsd] flex-dynamic armed"),
    ("QSD_RAY_AMD_USE_CUDA_VISIBLE_DEVICES", "[qsd] ray-amd-visible-devices armed"),
    ("QSD_PINNED_H2D", "[qsd] pinned-h2d armed"),
    ("QSD_NONFINITE_GUARD", "[qsd] nonfinite-guard armed"),
    ("QSD_DFLASH2_COMPONENTS", "[qsd] dflash2-components armed"),
)
_LOADED_INITIAL_RE = re.compile(r"Loaded (\d+) initial draft tensors from (\S+); retained initialization for (\[.*?\])")
_MATCHED_RE = re.compile(r"matched (\d+)/(\d+) target keys")
_FRESH_RE = re.compile(r"left at fresh init \((\d+)\): (\[.*\])")
_IGNORED_RE = re.compile(r"ignored source keys \((\d+)\): (\[.*\])")
_EVAL_LINE_RE = re.compile(
    r"eval: loss=([-+0-9.eE]+|nan|inf), acc=([-+0-9.eE]+|nan|inf), sim_acc_len=([-+0-9.eE]+|nan|inf)"
)


class ControlsError(RuntimeError):
    """Unusable inputs or a crashed tool (exit code 2)."""


def _sibling(name: str) -> ModuleType:
    """Import a sibling script by path (the scripts directory is not a package)."""
    module_name = f"qsd_dflash_family_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path | None, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    if path is None:
        sys.stdout.write(text)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _require_empty_dir(path: Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ControlsError(f"{path} exists and is not empty; every control writes into a fresh directory")


# ── safetensors (stdlib) ────────────────────────────────────────────────────


def read_safetensors_header(path: Path) -> tuple[int, dict[str, dict[str, Any]]]:
    """``(data offset, {name: {dtype, shape, data_offsets}})`` of one safetensors file."""
    with Path(path).open("rb") as handle:
        raw = handle.read(8)
        if len(raw) != 8:
            raise ControlsError(f"{path} is not a safetensors file (no header length)")
        (length,) = struct.unpack("<Q", raw)
        if length <= 0 or length > 100 * 1024 * 1024:
            raise ControlsError(f"{path}: implausible safetensors header length {length}")
        header = json.loads(handle.read(length))
    if not isinstance(header, dict):
        raise ControlsError(f"{path}: safetensors header is not a JSON object")
    header.pop("__metadata__", None)
    return 8 + length, {str(name): dict(entry) for name, entry in header.items()}


def safetensors_files(path: Path) -> list[Path]:
    """Weight files of a checkpoint directory (single file or sharded index), or the file itself."""
    path = Path(path)
    if path.is_file():
        return [path]
    single = path / "model.safetensors"
    if single.is_file():
        return [single]
    index = path / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map") or {}
        return [path / name for name in sorted(set(weight_map.values()))]
    raise ControlsError(f"{path} holds neither model.safetensors nor model.safetensors.index.json")


def tensor_digests(path: Path) -> dict[str, dict[str, Any]]:
    """``{name: {dtype, shape, bytes, sha256}}`` over the raw bytes of every tensor."""
    out: dict[str, dict[str, Any]] = {}
    for weights in safetensors_files(path):
        offset, header = read_safetensors_header(weights)
        with weights.open("rb") as handle:
            for name, entry in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
                begin, end = (int(value) for value in entry["data_offsets"])
                handle.seek(offset + begin)
                digest = hashlib.sha256()
                remaining = end - begin
                while remaining > 0:
                    chunk = handle.read(min(remaining, 8 * 1024 * 1024))
                    if not chunk:
                        raise ControlsError(f"{weights}: tensor {name} is truncated")
                    digest.update(chunk)
                    remaining -= len(chunk)
                if name in out:
                    raise ControlsError(f"{path}: tensor {name} is stored twice")
                out[name] = {
                    "dtype": entry.get("dtype"),
                    "shape": list(entry.get("shape") or []),
                    "bytes": end - begin,
                    "sha256": digest.hexdigest(),
                }
    return out


def compare_weights(
    reference: Mapping[str, Mapping[str, Any]],
    candidate: Mapping[str, Mapping[str, Any]],
    *,
    droppable: Iterable[str] = ROUNDTRIP_DROPPABLE,
) -> dict[str, Any]:
    """Bitwise comparison of two :func:`tensor_digests` maps."""
    allowed = set(droppable)
    common = sorted(set(reference) & set(candidate))
    different = [
        name
        for name in common
        if (reference[name]["dtype"], reference[name]["shape"], reference[name]["sha256"])
        != (candidate[name]["dtype"], candidate[name]["shape"], candidate[name]["sha256"])
    ]
    missing = sorted(set(reference) - set(candidate))
    dropped = [name for name in missing if name in allowed]
    missing = [name for name in missing if name not in allowed]
    extra = sorted(set(candidate) - set(reference))
    problems = []
    if different:
        problems.append(f"{len(different)} tensor(s) differ bitwise: {different[:8]}")
    if missing:
        problems.append(f"the candidate lacks published tensors {missing[:8]}")
    if extra:
        problems.append(f"the candidate has tensors the reference does not: {extra[:8]}")
    if not common:
        problems.append("no tensor in common")
    return {
        "status": "pass" if not problems else "fail",
        "compared": len(common),
        "equal": len(common) - len(different),
        "different": different,
        "missing_in_candidate": missing,
        "dropped": dropped,
        "only_in_candidate": extra,
        "problems": problems,
    }


def run_compare_weights(args: argparse.Namespace) -> dict[str, Any]:
    reference = tensor_digests(args.reference)
    candidate = tensor_digests(args.candidate)
    result = compare_weights(reference, candidate, droppable=args.droppable)
    return {
        "schema": SCHEMA_COMPARE,
        "created_utc": utc_now(),
        "reference": {"path": str(args.reference), "tensors": len(reference)},
        "candidate": {"path": str(args.candidate), "tensors": len(candidate)},
        **result,
    }


# ── init-only checkpoint (fresh cold start) ─────────────────────────────────


def _init_distributed() -> Any:
    import torch.distributed as dist

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 1000))
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=0, world_size=1)
    return dist


def write_checkpoint_meta(iteration_dir: Path, **fields: Any) -> dict[str, Any]:
    """``meta.json`` of a step-0 checkpoint (the exporter requires one per iteration)."""
    meta = {"global_step": 0, "step": 0, "iteration": 1, "world_size": 1, **fields}
    (iteration_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def run_init_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    """Seeded init-only draft weights in TorchSpec's checkpoint layout."""
    output = Path(args.output)
    _require_empty_dir(output)
    sys.path.insert(0, str(args.torchspec_dir))
    import torch
    import torch.distributed.checkpoint as dcp
    from torch import nn
    from torchspec.models.draft import AutoDraftModelConfig, AutoEagle3DraftModel  # type: ignore[import-not-found]
    from torchspec.training.checkpoint import ModelState  # type: ignore[import-not-found]

    class Wrapper(nn.Module):  # type: ignore[misc]
        """The ``draft_model.`` prefix TorchSpec's trainer saves under."""

        def __init__(self, draft_model: nn.Module) -> None:
            super().__init__()
            self.draft_model = draft_model

    dist = _init_distributed()
    try:
        torch.manual_seed(args.seed)
        config = AutoDraftModelConfig.from_file(str(args.config))
        model = AutoEagle3DraftModel.from_config(config)
        with torch.no_grad():
            # The trainer copies the frozen target embedding into every draft.
            model.load_embedding(str(args.target_model_path), embedding_key=args.embedding_key)
        model = model.to(torch.bfloat16)
        state = model.state_dict()
        nonfinite = sorted(
            name
            for name, tensor in state.items()
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all())
        )
        iteration_dir = output / ITERATION_DIR
        model_dir = iteration_dir / "model"
        model_dir.mkdir(parents=True)
        dcp.save({"model_state": ModelState(Wrapper(model))}, checkpoint_id=str(model_dir))
        (output / TRACKER_FILE).write_text("1\n", encoding="utf-8")
        meta = write_checkpoint_meta(
            iteration_dir,
            source="qsd-controls-init",
            note="init-only weights of a fresh cold-start draft (no optimizer step)",
            seed=args.seed,
            draft_config_sha256=sha256_file(args.config),
        )
    finally:
        dist.destroy_process_group()
    parameters = sum(int(tensor.numel()) for tensor in state.values())
    problems = [f"non-finite init tensors: {nonfinite[:8]}"] if nonfinite else []
    return {
        "schema": SCHEMA_INIT,
        "created_utc": utc_now(),
        "method": args.method,
        "status": "pass" if not problems else "fail",
        "problems": problems,
        "checkpoint": str(iteration_dir),
        "load_root": str(output),
        "meta": meta,
        "tensors": len(state),
        "parameters": parameters,
        "seed": args.seed,
        "draft_config": {"path": str(args.config), "sha256": sha256_file(args.config)},
    }


# ── HF -> TorchSpec (convert_to_torchspec.py) ───────────────────────────────


def _parse_key_list(match: re.Match[str] | None) -> list[str] | None:
    if match is None:
        return None
    try:
        value = json.loads(match.group(2).replace("'", '"'))
    except ValueError:
        return None
    return [str(item) for item in value] if isinstance(value, list) else None


def parse_import_log(text: str) -> dict[str, Any]:
    """Matched/fresh-init/ignored keys reported by ``convert_to_torchspec.py``."""
    matched = _MATCHED_RE.search(text)
    return {
        "matched": int(matched.group(1)) if matched else None,
        "model_keys": int(matched.group(2)) if matched else None,
        "fresh_init": _parse_key_list(_FRESH_RE.search(text)),
        "ignored": _parse_key_list(_IGNORED_RE.search(text)) or [],
    }


def import_problems(parsed: Mapping[str, Any], *, allowed_ignored: Iterable[str]) -> list[str]:
    """A control conversion must carry every published tensor except the droppable ones."""
    problems = []
    if parsed["matched"] is None or parsed["model_keys"] is None:
        problems.append("the converter did not report how many keys matched")
    elif parsed["matched"] != parsed["model_keys"]:
        problems.append(f"only {parsed['matched']}/{parsed['model_keys']} draft keys came from the published weights")
    if parsed["fresh_init"] is None:
        problems.append("the converter did not report which keys kept their fresh initialization")
    elif parsed["fresh_init"]:
        problems.append(f"keys left at fresh init: {parsed['fresh_init'][:8]}")
    unexpected = sorted(set(parsed["ignored"]) - set(allowed_ignored))
    if unexpected:
        problems.append(f"published tensors the draft has no slot for: {unexpected[:8]}")
    return problems


def run_torchspec_import(args: argparse.Namespace) -> dict[str, Any]:
    """Run TorchSpec's ``convert_to_torchspec.py`` on a published draft."""
    output = Path(args.output)
    _require_empty_dir(output)
    converter = Path(args.torchspec_dir) / "tools" / "convert_to_torchspec.py"
    if not converter.is_file():
        raise ControlsError(f"{converter} is missing; mount the pinned TorchSpec checkout")
    command = [
        args.python,
        str(converter),
        "--input",
        str(args.input),
        "--config",
        str(args.config),
        "--output",
        str(output),
        "--dtype",
        "bfloat16",
    ]
    env = dict(os.environ)
    env.setdefault("MASTER_PORT", str(29500 + os.getpid() % 1000))
    env["HF_HUB_OFFLINE"] = "1"  # a typo in --input must fail, never download something else
    started = time.time()
    proc = subprocess.run(
        command, cwd=str(args.torchspec_dir), env=env, capture_output=True, text=True, timeout=args.timeout, check=False
    )
    log = f"$ {' '.join(command)}\n{proc.stdout}{proc.stderr}"
    if args.log is not None:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(log, encoding="utf-8")
    parsed = parse_import_log(proc.stdout + proc.stderr)
    problems = [] if proc.returncode == 0 else [f"convert_to_torchspec.py exited {proc.returncode}"]
    iteration_dir = output / ITERATION_DIR
    if proc.returncode == 0 and not (iteration_dir / "model" / ".metadata").is_file():
        problems.append(f"{iteration_dir}/model/.metadata is missing")
    problems += import_problems(parsed, allowed_ignored=args.allow_ignored)
    meta = None
    if (iteration_dir / "model").is_dir():
        meta = write_checkpoint_meta(
            iteration_dir,
            source="convert_to_torchspec",
            note="published draft weights converted for a control; never a training input",
            input_files={path.name: sha256_file(path) for path in safetensors_files(args.input)},
            draft_config_sha256=sha256_file(args.config),
        )
    return {
        "schema": SCHEMA_IMPORT,
        "created_utc": utc_now(),
        "status": "pass" if not problems else "fail",
        "problems": problems,
        "exit_code": proc.returncode,
        "seconds": round(time.time() - started, 1),
        "command": command,
        "checkpoint": str(iteration_dir),
        "load_root": str(output),
        "meta": meta,
        **parsed,
    }


# ── probe-request ───────────────────────────────────────────────────────────


def probe_problems(result: Any, delta: Mapping[str, Any], k: int, *, spec: bool) -> list[str]:
    """Load-only sanity of one T=0 request on a (speculative) server."""
    problems = []
    if not result.ok:
        problems.append(f"request failed: {result.error}")
    else:
        if not (result.completion_tokens or 0) > 0 or not result.text.strip():
            problems.append("empty completion")
        if result.finish_reason not in ("stop", "length"):
            problems.append(f"finish_reason={result.finish_reason!r}")
    if spec:
        drafts, tokens, accepted = delta["drafts"], delta["draft_tokens"], delta["accepted"]
        if drafts <= 0:
            problems.append("the request ran no speculative step (Δdrafts == 0)")
        else:
            if tokens != k * drafts:
                problems.append(f"Δdraft_tokens={tokens:g} != {k}×Δdrafts={k * drafts:g}")
            al = 1.0 + accepted / drafts
            if not 1.0 <= al <= k + 1:
                problems.append(f"AL={al:.3f} outside [1, {k + 1}]")
    if delta.get("preemptions"):
        problems.append(f"Δpreemptions={delta['preemptions']:g}")
    return problems


def run_probe_request(args: argparse.Namespace) -> dict[str, Any]:
    """One T=0 chat request with the counters around it (load-only + single-request probe)."""
    bench = _sibling("bench_spec")
    k = args.num_spec_tokens
    idle_before, before_snapshot = bench.wait_idle(args.base_url, args.model, settle=0.0, timeout=args.idle_timeout)
    before = bench.read_counters(before_snapshot, k)
    payload = bench.chat_payload(
        args.model, [{"role": "user", "content": args.prompt}], bench.Sampling(), args.max_tokens
    )
    result = bench.post_chat(args.base_url, payload, "probe", args.timeout)
    idle_after, after_snapshot = bench.wait_idle(args.base_url, args.model, settle=1.0, timeout=args.idle_timeout)
    after = bench.read_counters(after_snapshot, k)
    delta = bench.counter_delta(before, after)
    spec = k > 0
    problems = probe_problems(result, delta, k, spec=spec)
    if not (idle_before and idle_after):
        problems.append("the server was not idle around the probe")
    metrics = bench.window_metrics(delta, k) if spec and delta["drafts"] > 0 else {}
    return {
        "schema": SCHEMA_PROBE,
        "created_utc": utc_now(),
        "label": args.label,
        "base_url": args.base_url,
        "model": args.model,
        "num_spec_tokens": k,
        "status": "pass" if not problems else "fail",
        "problems": problems,
        "http_status": result.status,
        "finish_reason": result.finish_reason,
        "completion_tokens": result.completion_tokens,
        "text_sha256": hashlib.sha256(result.text.encode("utf-8")).hexdigest(),
        "text_preview": result.text[:200],
        "seconds": (result.t_finish - result.t_send) if result.t_finish is not None else None,
        "delta": delta,
        "al": metrics.get("al"),
        "per_position": metrics.get("per_position"),
    }


# ── forward-only TorchSpec evaluation ───────────────────────────────────────


def forward_eval_env(args: argparse.Namespace, base: Mapping[str, str]) -> dict[str, str]:
    """Environment of the forward-only TorchSpec run.

    Mirrors ``dflash_family.training.train_env`` with the Quark ``sitecustomize`` active; ``PYTHONPATH`` is extended."""
    cache = Path(args.kernel_cache)
    env = dict(base)
    env.update(
        {
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
            "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES": "1",
            "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES": "1",
            "RAY_OVERRIDE_RESOURCES": json.dumps({"CPU": int(args.ray_cpus)}),
            "RAY_DEDUP_LOGS": "0",
            "MC_STORE_MEMCPY": "0",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ROCM_USE_AITER": "0",
            "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
            "TRITON_CACHE_DIR": str(cache / "triton"),
            "NUMBA_CACHE_DIR": str(cache / "numba"),
            "PYTHONPATH": ":".join(part for part in (str(args.sitecustomize_dir), base.get("PYTHONPATH", "")) if part),
            "PYTHONUNBUFFERED": "1",
            "PYTHONFAULTHANDLER": "1",
            "QSD_SITECUSTOMIZE": "1",
            "QSD_METRICS_JSONL": str(args.metrics_jsonl),
            "QSD_EVENTS_JSONL": str(args.events_jsonl),
            "QSD_RAY_AMD_USE_CUDA_VISIBLE_DEVICES": "1",
            "QSD_FLEX_DYNAMIC": "1",
            "QSD_FINGERPRINT": "0",
            "WANDB_MODE": "offline",
            "WANDB_DIR": str(args.output_dir / "wandb"),
            "HF_HUB_OFFLINE": "1",
            "TORCHSPEC_LOG_DIR": str(args.output_dir / "logs" / "torchspec"),
        }
    )
    if "HIP_VISIBLE_DEVICES" in env or "ROCR_VISIBLE_DEVICES" in env:
        raise ControlsError("select GPUs with CUDA_VISIBLE_DEVICES only (HIP/ROCR visibility is set)")
    return env


def required_markers(env: Mapping[str, str]) -> tuple[str, ...]:
    """Lines a run with ``env`` must print: the always-on patches plus every armed opt-in patch."""
    return ALWAYS_REQUIRED_MARKERS + tuple(marker for key, marker in PATCH_MARKERS if env.get(key) == "1")


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def read_eval_metrics(metrics_jsonl: Path) -> dict[str, Any] | None:
    """The last ``eval/*`` payload the metrics tee recorded (``None`` when there is none)."""
    if not Path(metrics_jsonl).is_file():
        return None
    last: dict[str, Any] | None = None
    for line in Path(metrics_jsonl).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and any(str(key).startswith("eval/") for key in record):
            last = record
    return last


def summarize_eval(record: Mapping[str, Any] | None, log_text: str) -> dict[str, Any]:
    """``eval/avg_loss``, ``eval/avg_acc``, ``eval/simulated_acc_len``, ``acc_i`` and loss parts."""
    summary: dict[str, Any] = {"source": None}
    if record:
        summary["source"] = "metrics_tee"
        for key in ("avg_loss", "avg_acc", "simulated_acc_len", "ce_loss", "l1_loss", "confidence_loss"):
            if f"eval/{key}" in record:
                summary[key] = record[f"eval/{key}"]
        positions = sorted(int(str(key).rsplit("_", 1)[1]) for key in record if re.fullmatch(r"eval/acc_\d+", str(key)))
        summary["acc"] = [record[f"eval/acc_{index}"] for index in positions]
        summary["ploss"] = [record.get(f"eval/ploss_{index}") for index in positions]
        summary["step"] = record.get("_step")
        for key, value in record.items():
            if str(key).startswith("eval/") and str(key)[5:] not in summary:
                summary.setdefault("other", {})[str(key)[5:]] = value
    else:
        matches = _EVAL_LINE_RE.findall(log_text)
        if matches:
            loss, acc, sim = (float(value) for value in matches[-1])
            summary.update({"source": "log", "avg_loss": loss, "avg_acc": acc, "simulated_acc_len": sim, "acc": []})
    return summary


def forward_eval_problems(
    summary: Mapping[str, Any],
    log_text: str,
    exit_code: int | None,
    *,
    timed_out: bool,
    required: Sequence[str] = ALWAYS_REQUIRED_MARKERS,
) -> tuple[list[str], dict[str, Any]]:
    """Problems of a forward-only run plus the load facts found in its logs.

    :param required: Patch markers the run must print (:func:`required_markers` of its env).
    """
    problems = []
    if timed_out:
        problems.append("the TorchSpec run timed out")
    elif exit_code != 0:
        problems.append(f"TorchSpec exited {exit_code}")
    missing = [marker for marker in required if marker not in log_text]
    if missing:
        problems.append(
            f"missing {missing}: the Quark sitecustomize did not run or did not arm its patches (check "
            "PYTHONPATH, QSD_SITECUSTOMIZE=1 and the QSD_* switches)"
        )
    loaded = _LOADED_INITIAL_RE.findall(log_text)
    facts: dict[str, Any] = {"initial_draft_loads": len(loaded)}
    if not loaded:
        problems.append("no 'Loaded N initial draft tensors' line: the published weights were not loaded")
    else:
        tensors, path, retained = loaded[-1]
        facts.update({"initial_draft_tensors": int(tensors), "initial_draft_path": path, "retained": retained})
        if retained not in ("[]", "set()"):
            problems.append(f"the draft kept its fresh initialization for {retained}")
    forbidden = sorted({marker for marker in FORWARD_EVAL_FORBIDDEN if marker in log_text})
    if forbidden:
        problems.append(f"forbidden log lines: {forbidden}")
    if FORWARD_EVAL_COMPLETION not in log_text:
        problems.append(f"no {FORWARD_EVAL_COMPLETION!r} line")
    if summary.get("source") != "metrics_tee":
        problems.append("no eval/* payload in the metrics tee (acc_i unavailable)")
    for key in ("avg_loss", "avg_acc", "simulated_acc_len"):
        if not _finite(summary.get(key)):
            problems.append(f"eval/{key} is missing or not finite ({summary.get(key)!r})")
    accs = summary.get("acc") or []
    if summary.get("source") == "metrics_tee" and (not accs or not all(_finite(value) for value in accs)):
        problems.append("eval/acc_i is missing or not finite")
    return problems, facts


def _collect_logs(paths: Sequence[Path]) -> str:
    chunks = []
    for path in paths:
        if path.is_file():
            chunks.append(path.read_text(encoding="utf-8", errors="replace"))
        elif path.is_dir():
            for item in sorted(path.rglob("*")):
                if item.is_file() and item.suffix in (".log", ".txt", ".out", ".err"):
                    chunks.append(item.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


def prune_checkpoints(checkpoints_dir: Path) -> list[str]:
    """Drop the weights/optimizer of a control's checkpoints; keep each ``meta.json`` (eval scalars)."""
    removed: list[str] = []
    if not checkpoints_dir.is_dir():
        return removed
    for iteration in sorted(checkpoints_dir.glob("iter_*")):
        for item in sorted(iteration.iterdir()):
            if item.name == "meta.json":
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
            removed.append(str(item))
    return removed


def chown_tree(root: Path, owner: str) -> None:
    """Hand a root-written control tree back to the invoking user (``uid:gid``)."""
    for path in [root, *(root.rglob("*") if root.is_dir() else ())]:
        chown_path(path, owner)


def chown_path(path: Path, owner: str) -> None:
    """``chown`` one path (never following a symlink) to ``uid:gid``; best effort."""
    uid_text, _, gid_text = owner.partition(":")
    uid, gid = int(uid_text), int(gid_text or uid_text)
    with contextlib.suppress(OSError):
        os.chown(path, uid, gid, follow_symlinks=False)


def remove_eval_caches(root: Path) -> list[str]:
    """Delete TorchSpec eval hidden-state caches under ``root`` (a control attempt never reuses its own)."""
    removed = []
    for cache in sorted(Path(root).rglob("eval_cache")):
        if cache.is_dir():
            shutil.rmtree(cache, ignore_errors=True)
            removed.append(str(cache))
    return removed


def run_forward_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Run ``torchspec.train_entry`` for the control config, then extract its eval metrics."""
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for directory in ("inductor", "triton", "numba"):
        (Path(args.kernel_cache) / directory).mkdir(parents=True, exist_ok=True)
    env = forward_eval_env(args, os.environ)
    command = [args.python, "-m", "torchspec.train_entry", "--config", str(args.config)]
    started = time.time()
    timed_out = False
    exit_code: int | None = None
    try:
        with log_path.open("w", encoding="utf-8") as handle:
            handle.write(f"$ {' '.join(command)}\n")
            handle.flush()
            proc = subprocess.Popen(
                command, cwd=str(output), env=env, stdout=handle, stderr=subprocess.STDOUT, text=True
            )
            try:
                exit_code = proc.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                exit_code = proc.wait()
        log_text = _collect_logs([log_path, output / "logs" / "torchspec"])
        record = read_eval_metrics(args.metrics_jsonl)
        summary = summarize_eval(record, log_text)
        problems, facts = forward_eval_problems(
            summary, log_text, exit_code, timed_out=timed_out, required=required_markers(env)
        )
        pruned = [] if args.keep_checkpoints else prune_checkpoints(Path(args.checkpoints_dir))
    finally:
        # ~32 GB of hidden states per dev set: each attempt has its own step directory and
        # never reads them again, so they go before the tree is handed back.
        if args.chown_root:
            remove_eval_caches(Path(args.chown_root))
        if args.chown:
            for root in (output, log_path.parent, *([Path(args.chown_root)] if args.chown_root else [])):
                chown_tree(root, args.chown)
    return {
        "schema": SCHEMA_FORWARD_EVAL,
        "created_utc": utc_now(),
        "status": "pass" if not problems else "fail",
        "problems": problems,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "seconds": round(time.time() - started, 1),
        "command": command,
        "config": {"path": str(args.config), "sha256": sha256_file(args.config)},
        "eval": summary,
        "facts": facts,
        "pruned": len(pruned),
    }


def gpu_gate_env(args: argparse.Namespace, base: Mapping[str, str]) -> dict[str, str]:
    """Environment of the single-GPU gate: the training container's patch set on one GPU.

    The Quark ``sitecustomize`` and gfx950 dynamic-shape FlexAttention fix are active, as in training; DFlash2 also
    gets the CE/L1 observable the training run logs."""
    cache = Path(args.kernel_cache)
    env = dict(base)
    env.update(
        {
            "PYTHONPATH": ":".join(part for part in (str(args.sitecustomize_dir), base.get("PYTHONPATH", "")) if part),
            "PYTHONUNBUFFERED": "1",
            "PYTHONFAULTHANDLER": "1",
            "QSD_SITECUSTOMIZE": "1",
            "QSD_FLEX_DYNAMIC": "1",
            "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
            "TRITON_CACHE_DIR": str(cache / "triton"),
            "NUMBA_CACHE_DIR": str(cache / "numba"),
            "HF_HUB_OFFLINE": "1",
        }
    )
    if args.method == "dflash2":
        env["QSD_DFLASH2_COMPONENTS"] = "1"
    if "HIP_VISIBLE_DEVICES" in env or "ROCR_VISIBLE_DEVICES" in env:
        raise ControlsError("the GPU gate selects its GPU with CUDA_VISIBLE_DEVICES only")
    return env


def run_gpu_gate(args: argparse.Namespace) -> dict[str, Any]:
    """``gpu_gate.py`` at every ``--seq-lens`` length; one JSON report per length under ``--out-dir``."""
    out_dir = Path(args.out_dir)
    lengths = [int(item) for item in str(args.seq_lens).split(",") if item.strip()]
    if not lengths:
        raise ControlsError("--seq-lens names no length")
    env = gpu_gate_env(args, os.environ)
    runs: list[dict[str, Any]] = []
    problems: list[str] = []
    try:
        (out_dir / "logs").mkdir(parents=True, exist_ok=True)
        for length in lengths:
            report_path = out_dir / f"gpu_gate_L{length}.json"
            log_path = out_dir / "logs" / f"gpu_gate_L{length}.log"
            command = [
                args.python,
                str(args.gate_script),
                "--method",
                args.method,
                "--draft-config",
                str(args.draft_config),
                "--target",
                str(args.target),
                "--out",
                str(report_path),
                "--device",
                "cuda:0",
                "--steps",
                str(args.steps),
                "--seq-len",
                str(length),
                "--embedding-key",
                args.embedding_key,
                "--norm-key",
                args.norm_key,
                "--lm-head-key",
                args.lm_head_key,
                "--regular-vocab",
                str(args.regular_vocab),
                "--learning-rate",
                str(args.learning_rate),
            ]
            timed_out = False
            with log_path.open("w", encoding="utf-8") as handle:
                handle.write(f"$ {' '.join(command)}\n")
                handle.flush()
                try:
                    code = subprocess.run(
                        command, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=args.timeout, check=False
                    ).returncode
                except subprocess.TimeoutExpired:
                    code, timed_out = None, True
            report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
            passed = code == 0 and report.get("passed") is True
            runs.append(
                {
                    "seq_len": length,
                    "exit_code": code,
                    "timed_out": timed_out,
                    "passed": passed,
                    "failed_checks": report.get("failed_checks"),
                    "report": report_path.name,
                    "report_sha256": sha256_file(report_path) if report_path.is_file() else None,
                    "timing": report.get("timing"),
                    "memory": report.get("memory"),
                }
            )
            if not passed:
                reason = "timed out" if timed_out else f"exit {code}, failed checks {report.get('failed_checks')}"
                problems.append(f"L{length}: {reason} (see {log_path.name})")
    finally:
        if args.chown:
            chown_tree(out_dir, args.chown)
    return {
        "schema": SCHEMA_GPU_GATE,
        "created_utc": utc_now(),
        "status": "pass" if not problems else "fail",
        "problems": problems,
        "method": args.method,
        "draft_config": {"path": str(args.draft_config), "sha256": sha256_file(Path(args.draft_config))},
        "runs": runs,
    }


# ── CLI ─────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init-checkpoint", help="init-only weights of a fresh draft as a TorchSpec checkpoint")
    init.add_argument("--method", required=True, choices=METHODS)
    init.add_argument("--config", required=True, type=Path, help="the TorchSpec draft JSON a stage would train")
    init.add_argument("--target-model-path", required=True, type=Path)
    init.add_argument("--embedding-key", default="model.embed_tokens.weight")
    init.add_argument("--seed", type=int, default=0)
    init.add_argument("--torchspec-dir", required=True, type=Path, help="the mounted TorchSpec checkout")
    init.add_argument("--output", required=True, type=Path, help="fresh load root (iter_0000001 + tracker)")
    init.add_argument("--out", type=Path, help="result JSON")

    imp = sub.add_parser("torchspec-import", help="HF -> TorchSpec with tools/convert_to_torchspec.py")
    imp.add_argument("--input", required=True, type=Path, help="published draft directory (safetensors)")
    imp.add_argument("--config", required=True, type=Path, help="the TorchSpec draft JSON of the same algorithm")
    imp.add_argument("--output", required=True, type=Path, help="fresh load root (iter_0000001 + tracker)")
    imp.add_argument("--torchspec-dir", required=True, type=Path, help="the mounted TorchSpec checkout")
    imp.add_argument("--python", default=sys.executable)
    imp.add_argument("--allow-ignored", nargs="*", default=list(ROUNDTRIP_DROPPABLE))
    imp.add_argument("--timeout", type=float, default=3600.0)
    imp.add_argument("--log", type=Path, help="converter log")
    imp.add_argument("--out", type=Path, help="result JSON")

    cmp_ = sub.add_parser("compare-weights", help="bitwise tensor comparison of two safetensors checkpoints")
    cmp_.add_argument("--reference", required=True, type=Path)
    cmp_.add_argument("--candidate", required=True, type=Path)
    cmp_.add_argument("--droppable", nargs="*", default=list(ROUNDTRIP_DROPPABLE))
    cmp_.add_argument("--out", type=Path)

    probe = sub.add_parser("probe-request", help="one T=0 request and the spec-decode counters around it")
    probe.add_argument("--base-url", required=True)
    probe.add_argument("--model", required=True)
    probe.add_argument("--num-spec-tokens", type=int, default=7, help="0 for a target-only server")
    probe.add_argument("--prompt", default=PROBE_PROMPT)
    probe.add_argument("--max-tokens", type=int, default=128)
    probe.add_argument("--timeout", type=float, default=600.0)
    probe.add_argument("--idle-timeout", type=float, default=120.0)
    probe.add_argument("--label", default="")
    probe.add_argument("--out", type=Path)

    fwd = sub.add_parser("forward-eval", help="forward-only TorchSpec eval of published weights")
    fwd.add_argument("--config", required=True, type=Path, help="rendered TorchSpec YAML of the control run")
    fwd.add_argument("--output-dir", required=True, type=Path, help="the YAML's output_dir")
    fwd.add_argument("--checkpoints-dir", required=True, type=Path, help="<output_dir>/checkpoints")
    fwd.add_argument("--metrics-jsonl", required=True, type=Path)
    fwd.add_argument("--events-jsonl", required=True, type=Path)
    fwd.add_argument("--log", required=True, type=Path)
    fwd.add_argument("--kernel-cache", required=True, type=Path)
    fwd.add_argument("--sitecustomize-dir", type=Path, default=SITECUSTOMIZE_DIR)
    fwd.add_argument("--python", default=sys.executable)
    fwd.add_argument("--ray-cpus", type=int, default=64)
    fwd.add_argument("--timeout", type=float, default=3 * 3600.0)
    fwd.add_argument("--keep-checkpoints", action="store_true", help="keep the weights of the single save")
    fwd.add_argument("--chown", help="uid:gid that gets the root-written outputs back")
    fwd.add_argument(
        "--chown-root", type=Path, help="the control's step directory: its eval cache is deleted, the rest chowned"
    )
    fwd.add_argument("--out", type=Path)

    gate = sub.add_parser("gpu-gate", help="the single-GPU hard gate of a draft under the training patches")
    gate.add_argument("--method", required=True, choices=METHODS)
    gate.add_argument("--draft-config", required=True, type=Path, help="the TorchSpec draft JSON a stage would train")
    gate.add_argument("--target", required=True, type=Path, help="the mounted target snapshot")
    gate.add_argument("--seq-lens", required=True, help="comma-separated main-batch lengths, one gate run each")
    gate.add_argument("--steps", type=int, default=5)
    gate.add_argument("--embedding-key", default="model.embed_tokens.weight", help="target embedding tensor name")
    gate.add_argument("--norm-key", default="model.norm.weight", help="target final norm tensor name")
    gate.add_argument("--lm-head-key", default="auto", help="target LM head tensor name ('auto': gpu_gate.py picks)")
    gate.add_argument("--regular-vocab", type=int, default=151643, help="ids below the special-token block")
    gate.add_argument("--learning-rate", type=float, default=6e-4, help="the recipe's peak LR (first AdamW step)")
    gate.add_argument("--out-dir", required=True, type=Path, help="per-length reports and logs")
    gate.add_argument("--kernel-cache", required=True, type=Path)
    gate.add_argument("--sitecustomize-dir", type=Path, default=SITECUSTOMIZE_DIR)
    gate.add_argument("--gate-script", type=Path, default=GPU_GATE_SCRIPT)
    gate.add_argument("--python", default=sys.executable)
    gate.add_argument("--timeout", type=float, default=3600.0, help="per length")
    gate.add_argument("--chown", help="uid:gid that gets the root-written outputs back")
    gate.add_argument("--out", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "init-checkpoint":
            result = run_init_checkpoint(args)
        elif args.command == "torchspec-import":
            result = run_torchspec_import(args)
        elif args.command == "compare-weights":
            result = run_compare_weights(args)
        elif args.command == "probe-request":
            result = run_probe_request(args)
        elif args.command == "gpu-gate":
            result = run_gpu_gate(args)
        else:
            result = run_forward_eval(args)
    except (ControlsError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        logger.error(f"[controls] {type(exc).__name__}: {exc}")
        return 2
    write_json(args.out, result)
    owner = getattr(args, "chown", None)
    if owner and args.out is not None and Path(args.out).is_file():
        chown_path(Path(args.out), owner)  # written after the tree was handed back
    for problem in result.get("problems") or []:
        logger.error(f"[controls] {args.command}: {problem}")
    return 0 if result.get("status") == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
