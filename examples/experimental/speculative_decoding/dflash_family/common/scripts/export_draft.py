#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Export one DSpark/DFlash2 TorchSpec checkpoint as an immutable vLLM draft directory.

Wraps TorchSpec ``tools/convert_to_hf.py`` (exact training draft ``--config`` required), normalizes the serving config
(DSpark and DFlash2 differ), validates it and renames the directory atomically to a content address."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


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


validate_export = _sibling("validate_export")

MANIFEST_SCHEMA = validate_export.MANIFEST_SCHEMA
TORCHSPEC_COMMIT = validate_export.TORCHSPEC_COMMIT
NORMALIZATION_VERSION = 1
CONVERTER_RELPATH = Path("tools") / "convert_to_hf.py"
TRAINING_MODEL_TYPE = {"dspark": "qwen3_dspark", "dflash2": "qwen3_dflash2"}
_ITER_RE = re.compile(r"^iter_(\d+)$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_EXPORTED_FILES = frozenset({validate_export.CONFIG_FILE, validate_export.SINGLE_WEIGHTS_FILE})


class ExportError(RuntimeError):
    """Raised when an export request is unsafe or the conversion fails."""


@dataclass(frozen=True)
class CheckpointRef:
    """A complete TorchSpec checkpoint iteration directory."""

    iter_dir: Path
    model_dir: Path
    iteration: int | None


# ── config normalization ────────────────────────────────────────────────────


def check_training_config(method: str, config: Mapping[str, Any]) -> None:
    """Reject a draft JSON that cannot be the training config of ``method``."""
    architecture = validate_export.ARCHITECTURE[method]
    if config.get("architectures") != [architecture]:
        raise ExportError(
            f"--config architectures {config.get('architectures')!r} do not match --method {method} "
            f"(expected [{architecture!r}]); pass the exact draft JSON used for training"
        )
    if config.get("model_type") != TRAINING_MODEL_TYPE[method]:
        raise ExportError(
            f"--config model_type {config.get('model_type')!r} must be {TRAINING_MODEL_TYPE[method]!r} "
            "(TorchSpec training semantics; the converter remaps it to 'qwen3')"
        )
    vocab = config.get("vocab_size")
    if config.get("draft_vocab_size", vocab) != vocab:
        raise ExportError("draft_vocab_size differs from vocab_size: vocabulary pruning is not supported")
    anchors = validate_export.find_key_paths(config, "sample_from_anchor")
    if method == "dflash2" and anchors:
        raise ExportError(f"DFlash2 draft JSON must not contain sample_from_anchor ({anchors})")
    if method == "dspark" and (
        [path for path in anchors if path != "$.sample_from_anchor"]
        or config.get("sample_from_anchor", True) is not True
    ):
        raise ExportError(
            "DSpark trains anchor-first; sample_from_anchor may only appear top-level and true in the draft JSON"
        )


def normalize_serving_config(method: str, exported: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Turn the converter's ``config.json`` into the serving config vLLM must see.

    :param method: ``dspark`` or ``dflash2``.
    :param exported: ``config.json`` as written by TorchSpec's converter.
    :return: the normalized config and a list of human-readable changes.
    :raises ExportError: when the converter output cannot be normalized safely.
    """
    config: dict[str, Any] = json.loads(json.dumps(exported))
    changes: list[str] = []
    if config.get("architectures") != [validate_export.ARCHITECTURE[method]]:
        raise ExportError(f"converter wrote architectures {config.get('architectures')!r} for method {method}")
    if config.get("model_type") != "qwen3":
        raise ExportError(f"converter wrote model_type {config.get('model_type')!r}; expected the 'qwen3' remap")
    if validate_export.find_key_paths(config, "dspark_target_layer_ids"):
        raise ExportError("dspark_target_layer_ids would override the target layers vLLM captures; remove it")

    if method == "dspark":
        anchors = validate_export.find_key_paths(config, "sample_from_anchor")
        nested_anchor = [path for path in anchors if path != "$.sample_from_anchor"]
        if nested_anchor:
            raise ExportError(f"sample_from_anchor must not be nested (vLLM DFlashSpeculator raises): {nested_anchor}")
        if "dflash_config" in config:
            raise ExportError("DSpark serving configs must not carry dflash_config (vLLM reads its layer ids first)")
        nested_aux = [
            path
            for path in validate_export.find_key_paths(config, "eagle_aux_hidden_state_layer_ids")
            if path != "$.eagle_aux_hidden_state_layer_ids"
        ]
        if nested_aux:
            raise ExportError(f"nested eagle_aux_hidden_state_layer_ids found: {nested_aux}")
        if "eagle_aux_hidden_state_layer_ids" in config:
            removed = config.pop("eagle_aux_hidden_state_layer_ids")
            changes.append(f"dropped eagle_aux_hidden_state_layer_ids={removed!r} (it outranks target_layer_ids)")
        depth = config.get("target_num_hidden_layers")
        if not isinstance(depth, int) or isinstance(depth, bool) or depth <= 0:
            raise ExportError("DSpark draft JSON must carry target_num_hidden_layers (the target depth)")
        if config.get("num_target_layers") != depth:
            changes.append(f"num_target_layers {config.get('num_target_layers')!r} -> {depth} (serving: target depth)")
            config["num_target_layers"] = depth
        block = config.get("block_size")
        if block is None:
            changes.append(f"block_size -> {validate_export.DSPARK_BLOCK_SIZE}")
            config["block_size"] = validate_export.DSPARK_BLOCK_SIZE
        elif block != validate_export.DSPARK_BLOCK_SIZE:
            raise ExportError(
                f"DSpark block_size {block!r} != {validate_export.DSPARK_BLOCK_SIZE} (fixed K=7 recipe); "
                "the training JSON and training.dflash_block_size must both be 7"
            )
        if config.get("sample_from_anchor") is not True:
            if "sample_from_anchor" in config:
                raise ExportError("DSpark sample_from_anchor must be true (TorchSpec trains anchor-first)")
            changes.append("sample_from_anchor -> true (top level)")
            config["sample_from_anchor"] = True
    else:
        anchors = validate_export.find_key_paths(config, "sample_from_anchor")
        if anchors:
            raise ExportError(f"DFlash2 serving configs must not contain sample_from_anchor: {anchors}")
        aux = validate_export.find_key_paths(config, "eagle_aux_hidden_state_layer_ids")
        if aux:
            raise ExportError(f"DFlash2 configs must not carry eagle_aux_hidden_state_layer_ids: {aux}")
        nested = config.get("dflash_config")
        if not isinstance(nested, Mapping):
            raise ExportError("DFlash2 converter output lacks the nested dflash_config (dflash2_config_for_serving)")
        leftovers = sorted(
            key
            for key in (
                "block_size",
                "target_layer_ids",
                "mask_token_id",
                "target_num_hidden_layers",
                "target_hidden_size",
            )
            if key in config
        )
        if leftovers:
            raise ExportError(f"top-level keys {leftovers} survived dflash2_config_for_serving")
        if nested.get("block_size") != validate_export.DFLASH2_BLOCK_SIZE:
            raise ExportError(
                f"DFlash2 dflash_config.block_size {nested.get('block_size')!r} != {validate_export.DFLASH2_BLOCK_SIZE}"
            )
    return config, changes


# ── checkpoint and paths ────────────────────────────────────────────────────


def resolve_checkpoint(path: Path | str) -> CheckpointRef:
    """Resolve ``iter_X`` or ``iter_X/model`` to a complete checkpoint iteration."""
    resolved = Path(path).resolve()
    iter_dir = resolved.parent if resolved.name == "model" else resolved
    model_dir = iter_dir / "model"
    if not (model_dir / ".metadata").is_file():
        raise ExportError(f"{model_dir}/.metadata is missing: {iter_dir} is not a complete TorchSpec checkpoint")
    if not (iter_dir / "meta.json").is_file():
        raise ExportError(f"{iter_dir}/meta.json is missing: the checkpoint save did not finish")
    match = _ITER_RE.match(iter_dir.name)
    return CheckpointRef(iter_dir, model_dir, int(match.group(1)) if match else None)


def checkpoint_digest(ref: CheckpointRef) -> dict[str, Any]:
    """Hash the model shards and ``meta.json`` of a checkpoint iteration.

    ``model_tree_sha256`` is sha256 over ``relpath\\tbytes\\tsha256`` lines of all ``model/`` files."""
    files: dict[str, dict[str, Any]] = {}
    for item in sorted(ref.model_dir.rglob("*"), key=lambda p: p.relative_to(ref.iter_dir).as_posix()):
        if item.is_file():
            files[item.relative_to(ref.iter_dir).as_posix()] = {
                "bytes": item.stat().st_size,
                "sha256": validate_export.sha256_file(item),
            }
    lines = "".join(f"{name}\t{entry['bytes']}\t{entry['sha256']}\n" for name, entry in sorted(files.items()))
    meta_path = ref.iter_dir / "meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(f"cannot read {meta_path}: {exc}") from exc
    return {
        "iter_dir": str(ref.iter_dir),
        "iteration_dir_name": ref.iter_dir.name,
        "iteration": ref.iteration,
        "model_tree_sha256": hashlib.sha256(lines.encode("utf-8")).hexdigest(),
        "meta_json_sha256": validate_export.sha256_file(meta_path),
        "meta": {key: meta.get(key) for key in ("global_step", "step", "iteration", "world_size") if key in meta},
        "files": files,
    }


def assert_outside_checkpoints(exports_root: Path, ref: CheckpointRef) -> None:
    """Refuse an exports root inside the checkpoint or any TorchSpec checkpoints tree."""
    root = exports_root.resolve()
    for forbidden in (ref.iter_dir, ref.iter_dir.parent):
        if root == forbidden or forbidden in root.parents:
            raise ExportError(
                f"--exports-root {root} is inside the checkpoint tree {forbidden}; TorchSpec rotation/resume scans "
                "that tree. Export next to the stage (e.g. <stage>/exports)"
            )
    for ancestor in (root, *root.parents):
        if (ancestor / "latest_checkpointed_iteration.txt").exists() or _ITER_RE.match(ancestor.name):
            raise ExportError(f"--exports-root {root} lies inside a TorchSpec checkpoints directory ({ancestor})")


def detect_git_head(repo: Path) -> str | None:
    """Resolve ``HEAD`` of a git checkout without the git binary (None if unknown)."""
    git_dir = repo / ".git"
    try:
        if git_dir.is_file():
            pointer = git_dir.read_text(encoding="utf-8").strip()
            if not pointer.startswith("gitdir:"):
                return None
            git_dir = (repo / pointer.split(":", 1)[1].strip()).resolve()
        if not git_dir.is_dir():
            return None
        common_dir = git_dir
        if (git_dir / "commondir").is_file():
            common_dir = (git_dir / (git_dir / "commondir").read_text(encoding="utf-8").strip()).resolve()
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if _SHA_RE.match(head):
            return head
        if not head.startswith("ref:"):
            return None
        ref = head.split(":", 1)[1].strip()
        for base in (git_dir, common_dir):
            ref_file = base / ref
            if ref_file.is_file():
                value = ref_file.read_text(encoding="utf-8").strip()
                return value if _SHA_RE.match(value) else None
        packed = common_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref and _SHA_RE.match(parts[0]):
                    return parts[0]
    except OSError:
        return None
    return None


def _embedding_present(target: Path, key: str) -> bool:
    index = target / validate_export.INDEX_FILE
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map") or {}
        return key in weight_map
    single = target / validate_export.SINGLE_WEIGHTS_FILE
    if single.is_file():
        return key in validate_export.read_safetensors_header(single).tensors
    return False


def build_convert_command(
    *,
    python: str,
    converter: Path,
    checkpoint: CheckpointRef,
    output_dir: Path,
    draft_config: Path,
    target_model_path: Path,
    embedding_prefix: str,
) -> list[str]:
    """The exact converter invocation (no --force/--prune-vocab/--trust-remote-code)."""
    return [
        python,
        str(converter),
        "--input-dir",
        str(checkpoint.model_dir),
        "--output-dir",
        str(output_dir),
        "--config",
        str(draft_config),
        "--target-model-path",
        str(target_model_path),
        "--embedding-key",
        embedding_prefix,
        "--dtype",
        "bfloat16",
        "--vllm",
    ]


def _run_converter(command: Sequence[str], torchspec_dir: Path, log_path: Path, cwd: Path) -> int:
    """Run the converter, teeing its combined output to ``log_path`` and stderr."""
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(torchspec_dir) + (os.pathsep + existing if existing else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with tempfile.TemporaryDirectory(prefix="qsd-numba-") as numba_cache, log_path.open("w", encoding="utf-8") as log:
        # numba caches next to the TorchSpec sources by default; the checkout is mounted read-only.
        env.setdefault("NUMBA_CACHE_DIR", numba_cache)
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            list(command),
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            sys.stderr.write(line)
        return process.wait()


# ── export ──────────────────────────────────────────────────────────────────


@dataclass
class ExportRequest:
    """Inputs of :func:`export_draft`."""

    method: str
    checkpoint: Path
    draft_config: Path
    target_model_path: Path
    exports_root: Path
    torchspec_dir: Path
    torchspec_commit: str = TORCHSPEC_COMMIT
    allow_unverified_torchspec: bool = False
    embedding_key: str = "model.embed_tokens.weight"
    python: str = sys.executable
    converter_script: Path | None = None
    profile: str = "qwen3-4b"
    max_model_len: int = validate_export.SERVING_MAX_MODEL_LEN
    aux_layers: tuple[int, ...] | None = None
    validation_report: Path | None = None
    keep_failed: bool = False


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def export_draft(request: ExportRequest) -> dict[str, Any]:
    """Convert, normalize, validate and publish one export; returns the manifest."""
    method = request.method
    if method not in validate_export.METHODS:
        raise ExportError(f"--method must be one of {validate_export.METHODS}")
    draft_config_path = request.draft_config.resolve()
    try:
        training_config = json.loads(draft_config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(f"cannot read --config {draft_config_path}: {exc}") from exc
    check_training_config(method, training_config)

    checkpoint = resolve_checkpoint(request.checkpoint)
    target = request.target_model_path.resolve()
    if not (target / validate_export.CONFIG_FILE).is_file():
        raise ExportError(f"--target-model-path {target} has no config.json")
    embedding_key = (
        request.embedding_key if request.embedding_key.endswith(".weight") else request.embedding_key + ".weight"
    )
    if not _embedding_present(target, embedding_key):
        raise ExportError(f"target {target} has no tensor {embedding_key!r}; pass the right --embedding-key")

    torchspec_dir = request.torchspec_dir.resolve()
    converter = (request.converter_script or torchspec_dir / CONVERTER_RELPATH).resolve()
    if not converter.is_file():
        raise ExportError(f"converter {converter} not found; mount TorchSpec {request.torchspec_commit[:7]}")
    detected = detect_git_head(torchspec_dir)
    if detected is not None and detected != request.torchspec_commit:
        raise ExportError(
            f"TorchSpec checkout {torchspec_dir} is at {detected}, expected {request.torchspec_commit}; "
            "DFlash-family exports are pinned to the reviewed commit"
        )
    if detected is None and not request.allow_unverified_torchspec:
        raise ExportError(
            f"cannot verify the TorchSpec commit of {torchspec_dir} (no .git); mount the pinned checkout or pass "
            "--allow-unverified-torchspec to record it as asserted"
        )

    exports_root = request.exports_root.resolve()
    assert_outside_checkpoints(exports_root, checkpoint)
    exports_root.mkdir(parents=True, exist_ok=True)
    source = checkpoint_digest(checkpoint)
    token = uuid.uuid4().hex[:12]
    staging = exports_root / f".staging-{token}"
    if staging.exists():
        raise ExportError(f"staging directory {staging} already exists")
    log_path = exports_root / f".staging-{token}.convert.log"
    failed_log = exports_root / f".failed-{token}.convert.log"
    command = build_convert_command(
        python=request.python,
        converter=converter,
        checkpoint=checkpoint,
        output_dir=staging,
        draft_config=draft_config_path,
        target_model_path=target,
        embedding_prefix=embedding_key[: -len(".weight")],
    )
    succeeded = False
    try:
        returncode = _run_converter(command, torchspec_dir, log_path, exports_root)
        if returncode != 0:
            raise ExportError(f"converter exited with {returncode}; log kept at {failed_log}")
        produced = {item.name for item in staging.iterdir()} if staging.is_dir() else set()
        if produced != _EXPORTED_FILES:
            raise ExportError(f"converter produced {sorted(produced)}, expected {sorted(_EXPORTED_FILES)}")
        converter_config = json.loads((staging / validate_export.CONFIG_FILE).read_text(encoding="utf-8"))
        serving_config, changes = normalize_serving_config(method, converter_config)
        (staging / validate_export.CONFIG_FILE).write_text(
            json.dumps(serving_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        shutil.move(str(log_path), staging / validate_export.CONVERT_LOG_FILE)
        log_path = staging / validate_export.CONVERT_LOG_FILE

        report = validate_export.validate_export(
            staging,
            validate_export.ValidationOptions(
                method=method,
                profile=request.profile,
                max_model_len=request.max_model_len,
                target_model_path=target,
                training_draft_config=draft_config_path,
                aux_layers=request.aux_layers,
                embedding_key=embedding_key,
            ),
        )
        report_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if request.validation_report is not None:
            request.validation_report.parent.mkdir(parents=True, exist_ok=True)
            request.validation_report.write_text(report_text, encoding="utf-8")
        if report["status"] != "pass":
            raise ExportError(
                "export failed validation: " + "; ".join(report["failures"]) + f" (converter log kept at {failed_log})"
            )

        # The validator hashed every file of the staging directory; nothing changed since.
        hashes = {name: report["files"][name] for name in sorted(_EXPORTED_FILES | {validate_export.CONVERT_LOG_FILE})}
        content = validate_export.content_digest(
            {name: digest for name, digest in hashes.items() if name != validate_export.CONVERT_LOG_FILE}
        )
        final_dir = exports_root / content[:16]
        if final_dir.exists():
            raise ExportError(
                f"export {final_dir} already exists; exports are immutable and never reused "
                "(delete it explicitly to regenerate)"
            )
        manifest = {
            "schema": MANIFEST_SCHEMA,
            "method": method,
            "created_utc": _utc_now(),
            "content_sha256": content,
            "export_dir_name": final_dir.name,
            "files": {
                name: {"sha256": digest, "bytes": (staging / name).stat().st_size} for name, digest in hashes.items()
            },
            "serving": {
                "vllm_method": validate_export.VLLM_METHOD[method],
                "num_speculative_tokens": validate_export.NUM_SPECULATIVE_TOKENS,
                "max_model_len": request.max_model_len,
            },
            "torchspec": {
                "commit": detected or request.torchspec_commit,
                "commit_source": "git" if detected else "asserted",
                "converter": str(converter),
                "command": command,
            },
            "source_checkpoint": source,
            "draft_config": {"path": str(draft_config_path), "sha256": validate_export.sha256_file(draft_config_path)},
            "target_model": {
                "path": str(target),
                "config_sha256": validate_export.sha256_file(target / validate_export.CONFIG_FILE),
                "embedding_key": embedding_key,
            },
            "converter_config": converter_config,
            "normalization": {"version": NORMALIZATION_VERSION, "changes": changes},
            "validation": {
                "status": report["status"],
                "profile": request.profile,
                "checks": len(report["checks"]),
                "report_sha256": hashlib.sha256(report_text.encode("utf-8")).hexdigest(),
            },
        }
        (staging / validate_export.MANIFEST_FILE).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.rename(staging, final_dir)
        succeeded = True
        manifest["export_dir"] = str(final_dir)
        return manifest
    finally:
        if not succeeded:
            # Keep the converter log for diagnosis; drop the staging dir this call created.
            if (staging / validate_export.CONVERT_LOG_FILE).is_file():
                shutil.copyfile(staging / validate_export.CONVERT_LOG_FILE, failed_log)
            elif log_path.is_file():
                os.replace(log_path, failed_log)
            if staging.is_dir() and not request.keep_failed:
                shutil.rmtree(staging)


def _parse_layers(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in text.replace(" ", "").split(",") if item)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {text!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", required=True, choices=validate_export.METHODS)
    parser.add_argument("--checkpoint", required=True, type=Path, help="TorchSpec iter_XXXXXXX (or its model/) dir")
    parser.add_argument("--config", required=True, type=Path, help="the exact draft JSON used for training")
    parser.add_argument("--target-model-path", required=True, type=Path, help="local target model directory")
    parser.add_argument(
        "--exports-root",
        required=True,
        type=Path,
        help="parent of the content-addressed export dirs (outside any checkpoints tree, e.g. <stage>/exports)",
    )
    parser.add_argument("--torchspec-dir", required=True, type=Path, help="the mounted TorchSpec checkout")
    parser.add_argument("--torchspec-commit", default=TORCHSPEC_COMMIT, help="expected TorchSpec commit")
    parser.add_argument(
        "--allow-unverified-torchspec",
        action="store_true",
        help="accept a TorchSpec tree without .git and record --torchspec-commit as asserted",
    )
    parser.add_argument("--embedding-key", default="model.embed_tokens.weight", help="target embedding tensor name")
    parser.add_argument("--python", default=sys.executable, help="interpreter that runs the converter")
    parser.add_argument("--converter-script", type=Path, help="override <torchspec-dir>/tools/convert_to_hf.py")
    parser.add_argument("--profile", default="qwen3-4b", choices=validate_export.PROFILES)
    parser.add_argument("--max-model-len", type=int, default=validate_export.SERVING_MAX_MODEL_LEN)
    parser.add_argument("--aux-layers", type=_parse_layers, help="training inference.aux_hidden_states_layers")
    parser.add_argument("--validation-report", type=Path, help="write the validation report here (outside the export)")
    parser.add_argument("--result-json", type=Path, help="write the export manifest (with export_dir) here")
    parser.add_argument("--keep-failed", action="store_true", help="keep the staging directory when export fails")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    request = ExportRequest(
        method=args.method,
        checkpoint=args.checkpoint,
        draft_config=args.config,
        target_model_path=args.target_model_path,
        exports_root=args.exports_root,
        torchspec_dir=args.torchspec_dir,
        torchspec_commit=args.torchspec_commit,
        allow_unverified_torchspec=args.allow_unverified_torchspec,
        embedding_key=args.embedding_key,
        python=args.python,
        converter_script=args.converter_script,
        profile=args.profile,
        max_model_len=args.max_model_len,
        aux_layers=args.aux_layers,
        validation_report=args.validation_report,
        keep_failed=args.keep_failed,
    )
    try:
        manifest = export_draft(request)
    except (ExportError, validate_export.ExportValidationError) as exc:
        logger.error(f"[export_draft] {exc}")
        sys.stdout.write(json.dumps({"status": "failed", "error": str(exc)}) + "\n")
        return 1
    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(
        json.dumps(
            {"status": "ok", "export_dir": manifest["export_dir"], "content_sha256": manifest["content_sha256"]},
            sort_keys=True,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
