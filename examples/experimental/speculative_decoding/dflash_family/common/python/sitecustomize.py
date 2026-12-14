#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark runtime patches for the DSpark/DFlash2 TorchSpec training container (active only with ``QSD_SITECUSTOMIZE=1``).

Post-import hooks fix AdamW resume and add pinned H2D copies, a non-finite guard, loss logging and a metrics tee."""

from __future__ import annotations

import os
import sys

# ``typing`` is only needed by type checkers; this module runs in every interpreter of the container.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any

ENABLE_ENV = "QSD_SITECUSTOMIZE"
METRICS_ENV = "QSD_METRICS_JSONL"
EVENTS_ENV = "QSD_EVENTS_JSONL"
RAY_AMD_ENV = "QSD_RAY_AMD_USE_CUDA_VISIBLE_DEVICES"
FLEX_ENV = "QSD_FLEX_DYNAMIC"
PINNED_H2D_ENV = "QSD_PINNED_H2D"
NONFINITE_GUARD_ENV = "QSD_NONFINITE_GUARD"
FINGERPRINT_ENV = "QSD_FINGERPRINT"
DFLASH2_COMPONENTS_ENV = "QSD_DFLASH2_COMPONENTS"
TORCHSPEC_COMMIT = "076a738fdd7e64be1495338f055e8188784633c4"
MARKER = "[qsd]"

#: sha256 of each function's source block (decorators included, dedented), see :func:`source_sha256`.
EXPECTED_SOURCE_SHA256: dict[str, dict[str, str]] = {
    "torchspec.training.checkpoint": {
        "OptimizerState.state_dict": "7be6756c1fbb8c0a1184fdd971f9b1cde0ef72c507d9bd1c11ced654baf21998",
        "OptimizerState.load_state_dict": "2942639c977c56f6d623b6befe4c379c5b0dffe61017fac8e005ee8e8aa049ee",
        "resolve_resume_model_dir": "40ca1dcbd5e3ba9a8df0e2b8bee0b2b8d7a2e5a6501f2e74bae0948ced75c01d",
        "load": "3c935740d30895b9a7f386e336edee0b44fac0a2cfe80f2a0084a58691bf4554",
        "_restore_fp32_master_params": "8f8890d6eb6ed976f4533988500916c68087d09b85d224ae149cd7cf0631c9eb",
        "finalize_load": "4e535095dcb491e42e15ff4800fd3821529378f074587fb01bc75886dd866f23",
        "save": "a71fd9fa0e29c0f614987ae8aee9df7fb263002b21eec8e0d462003a6b84d9f6",
    },
    "torchspec.training.optimizer": {
        "BF16Optimizer.__init__": "337abbc3cd0eb7f9ee9042acd2d3682f091f1bc81a4da6fc1b27330c74f1d844",
        "BF16Optimizer.step": "4db2f8cfc7e43ef5b8540633a3a0e836d269653fce8311871ca471d1b465bd98",
        "BF16Optimizer.load_state_dict": "2e01e865b4745f302368d8e28ae841d89be4782e0967adf1c279882a2821e9e4",
        "BF16Optimizer.state_dict": "0d20953b288c560b6fdcc42e201b00eab6ea9bcd6bdce609bbdd93d6cb9cfe26",
    },
    "torchspec.training.dflash_trainer": {
        "DFlashTrainer.init_model": "4bc26f5edafdc9bfa209dcc979d09445d1649ba95d2d63c5cd10e80ca117baa9",
        "DFlashTrainer._aggregate_metrics": "53678134dbd47a6751ff2f4de464792fa29b8cb5359f503f07ba3e97236b2a90",
        "DFlashTrainer._reduce_loss_components": "4e0ccd0201b921609e636869a71cda6f1fa13f5681661073ce61387ae49720e6",
        "DFlashTrainer._train_step": "2dfb328d5d6d0f83748557eb4a6ec0b0fa4f2cbd732f5bcf491113edbbe5937b",
        "DFlashTrainer.eval_forward": "7f699e4be379653081de222f5d9aa514f77377d399c3834c737b596c87178382",
    },
    "torchspec.models.dflash": {
        "DFlashModel.forward": "b7e505ad4edd2f16e302510565225a6529a8edea0871e191206f599afd422ae0",
    },
    "torchspec.models.dflash2": {
        "DFlash2Model.__init__": "641130b34d0c7f4406f484f433728b79b248e7304aa7caf032b06b2596628689",
        "DFlash2Model._extra_training_loss": "13eff3211fa8f5eccaad8b7a628d21800a4e5bf1a8b62ca7fff28f5d9fc991b8",
    },
    "torchspec.training.dflash2_trainer": {
        "DFlash2Trainer": "910814951e391e2a715ffb6f8a4afd9bd839fbd427da38e62942eb259733c7e6",
    },
    "torchspec.training.data_fetcher": {
        "PrefetchedDataFetcher._prefetch_loop": "6245c9f6eee6fbfe03f02692636b7e616b39ad91c98168fec15f9e3ca1f6526e",
        "PrefetchedDataFetcher._to_device": "86e5e3004d7ac8a149c017a17dd5d731b656033918011a2dbea7811a18b0b0ab",
        "PrefetchedDataFetcher.__next__": "ab999eee57b97e62ae5830c4833768121b7a5f9f6a5a18212e5ce4ebd64b273c",
    },
    "torchspec.models.ops.flex_attention": {
        "WrappedFlexAttention.__new__": "727f6f3c7e92928f7a0d08cb078169393ba3248e54269346b18e80e0fae21a8d",
        "WrappedFlexAttention.__init__": "32a71c720fd1ee7d44b9e519d6d3954c8d53a9f54909d03185c04b1bdcd6e4e6",
        "WrappedFlexAttention.__call__": "09a95ac198e29aabab265ae6b3057b02760576a5075336b194e6cea694cc1177",
        "compile_friendly_flex_attention": "20786cba91516570aca200c9b1fa874a587286eaeb1ff64eae72141ea905a8ee",
    },
    "ray._private.accelerators.amd_gpu": {
        "AMDGPUAcceleratorManager.get_current_process_visible_accelerator_ids": (
            "d49126fe953af18b2816ec0ae76a3070278c72ddc1478372faaab0bbd8ece030"
        ),
    },
}

_ADAM_STATE_KEYS = frozenset({"exp_avg", "exp_avg_sq", "step"})
_HOOKS: dict[str, list[Any]] = {}
_TEE_FAILURES = 0
_INSTALLED = False


# --------------------------------------------------------------------------- utilities


def _say(message: str) -> None:
    """One ``[qsd]`` line on stderr; Ray forwards worker stderr to the driver log."""
    sys.stderr.write(f"{MARKER} {message}\n")
    sys.stderr.flush()


def _rank() -> int:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:  # noqa: BLE001 - the rank is informational only
        pass
    return int(os.environ.get("RANK", "0") or 0)


def _emit_event(event: str, **fields: Any) -> None:
    """Append one outcome to ``$QSD_EVENTS_JSONL`` (if set); never raises."""
    path = os.environ.get(EVENTS_ENV)
    if not path:
        return
    import json
    import time

    record = {"event": event, "time": time.time(), "pid": os.getpid(), **fields}
    try:
        _append_line(path, json.dumps(record, sort_keys=True, default=str))
    except OSError as error:
        _say(f"event log {path} is not writable ({error!r}); continuing")


def _append_line(path: str, line: str) -> None:
    """Append ``line`` with one ``write(2)`` on an ``O_APPEND`` descriptor (safe across processes)."""
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (line + "\n").encode("utf-8"))
    finally:
        os.close(fd)


def self_sha256() -> str:
    import hashlib

    with open(os.path.abspath(__file__), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _find_definition(tree: Any, qualname: str) -> Any:
    import ast

    body = tree.body
    node: Any = None
    for part in qualname.split("."):
        for child in body:
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and child.name == part:
                node = child
                body = child.body
                break
        else:
            raise LookupError(f"{qualname} is not defined")
    return node


def source_sha256(path: str, qualname: str) -> str:
    """sha256 of ``qualname``'s source block in ``path`` (decorators to last line, dedented), computed via :mod:`ast`."""
    import ast
    import hashlib
    import textwrap

    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    node = _find_definition(ast.parse(source), qualname)
    lines = source.splitlines()
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    block = textwrap.dedent("\n".join(lines[start - 1 : node.end_lineno]))
    return hashlib.sha256(block.encode("utf-8")).hexdigest()


def _resolve(module: Any, qualname: str) -> Any:
    value = module
    for part in qualname.split("."):
        value = getattr(value, part)
    return value


def verify_sources(module: Any, expected: dict[str, str]) -> None:
    """Raise unless every ``expected`` definition in ``module`` has the pinned source digest."""
    name = getattr(module, "__name__", "?")
    path = getattr(module, "__file__", None)
    if not path or not str(path).endswith(".py"):
        raise RuntimeError(
            f"{MARKER} cannot verify {name}: no Python source file ({path!r}). The Quark patches only run "
            "against a source checkout of the pinned revision."
        )
    real = os.path.realpath(path)
    drift = []
    for qualname, want in expected.items():
        try:
            got = source_sha256(real, qualname)
        except LookupError:
            got = "<missing>"
        if got != want:
            drift.append(f"{qualname}: expected {want[:16] or '<unset>'}, found {got[:16]}")
            continue
        import inspect

        # Decorators that use functools.wraps (e.g. torch.compiler.disable) expose __wrapped__.
        code = getattr(inspect.unwrap(_resolve(module, qualname)), "__code__", None)
        if code is not None and os.path.realpath(code.co_filename) != real:
            drift.append(f"{qualname}: live object comes from {code.co_filename}, not {real}")
    if drift:
        raise RuntimeError(
            f"{MARKER} source drift in {name} ({real}): " + "; ".join(drift) + f". The Quark sitecustomize patches "
            f"TorchSpec {TORCHSPEC_COMMIT} (and Ray 2.59.0) only; mount that exact TorchSpec checkout, or "
            "re-validate the patch and update its pinned hashes before training."
        )


# --------------------------------------------------------------------------- post-import hooks


class _PostImportFinder:
    """Meta-path finder that runs registered hooks right after a module executes."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in _HOOKS:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                break
        if spec is None:
            return None
        from importlib.machinery import ExtensionFileLoader, SourceFileLoader, SourcelessFileLoader

        loader = getattr(spec, "loader", None)
        if not isinstance(loader, SourceFileLoader | SourcelessFileLoader | ExtensionFileLoader):
            raise ImportError(
                f"{MARKER} cannot install the Quark patch for {fullname}: unexpected loader {loader!r} "
                "(expected a source file loader)"
            )
        original = loader.exec_module

        def exec_module(module: Any) -> None:
            original(module)
            for hook in _HOOKS.get(fullname, ()):
                hook(module)

        loader.exec_module = exec_module
        return spec

    def invalidate_caches(self) -> None:
        return None


def register_post_import_hook(fullname: str, hook: Any) -> None:
    _HOOKS.setdefault(fullname, []).append(hook)
    if not any(isinstance(finder, _PostImportFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _PostImportFinder())
    module = sys.modules.get(fullname)
    if module is not None:
        hook(module)


# --------------------------------------------------------------------------- AdamW resume patch


def moment_indices(keys: Any) -> tuple[int, ...]:
    """Parameter indices whose AdamW state (``exp_avg``, ``exp_avg_sq``, ``step``) a DCP optimizer checkpoint holds."""
    import re

    pattern = re.compile(r"^optim_state\.optim\.state\.(\d+)\.([A-Za-z_]+)$")
    found: dict[int, set[str]] = {}
    for key in keys:
        match = pattern.match(str(key))
        if match:
            found.setdefault(int(match.group(1)), set()).add(match.group(2))
    partial = {index: sorted(names) for index, names in found.items() if not names >= _ADAM_STATE_KEYS}
    if partial:
        raise RuntimeError(
            f"{MARKER} adamw-restore FAILED: the optimizer checkpoint has partial AdamW state {partial}; "
            "it was not written by an AdamW BF16Optimizer save"
        )
    return tuple(sorted(found))


def _flat_params(torch_optimizer: Any) -> list[Any]:
    return [p for group in torch_optimizer.param_groups for p in group["params"]]


def _local(tensor: Any) -> Any:
    to_local = getattr(tensor, "to_local", None)
    return to_local() if callable(to_local) else tensor


def masters_match_model(optimizer: Any) -> bool:
    """True when every fp32 master rounds exactly to its BF16 model parameter (local shards)."""
    import torch

    params = optimizer.model_params
    masters = optimizer.fp32_params
    if len(params) != len(masters):
        return False
    with torch.no_grad():
        for param, master in zip(params, masters, strict=True):
            local_param, local_master = _local(param.detach()), _local(master.detach())
            if local_param.shape != local_master.shape:
                return False
            if not torch.equal(local_master.to(local_param.dtype), local_param):
                return False
    return True


def plan_adamw_restore(checkpoint_module: Any, actor: Any) -> tuple[Any, tuple[int, ...]] | None:
    """``(optimizer_dir, moment indices)`` when this load is a BF16 resume with AdamW state; else ``None``."""
    args = getattr(actor, "args", None)
    if args is None or getattr(args, "continual_training", False):
        return None
    optimizer = getattr(actor, "optimizer", None)
    if optimizer is None or not hasattr(optimizer, "sync_fp32_params_from_model"):
        return None
    model_dir = checkpoint_module.resolve_resume_model_dir(args)
    if model_dir is None:
        return None
    optimizer_dir = model_dir.parent / "optimizer"
    if not (optimizer_dir / ".metadata").is_file():
        return None  # TorchSpec raises its own "No optimizer checkpoint" error
    from torch.distributed.checkpoint import FileSystemReader

    metadata = FileSystemReader(str(optimizer_dir)).read_metadata()
    indices = moment_indices(metadata.state_dict_metadata)
    if not indices:
        raise RuntimeError(
            f"{MARKER} adamw-restore FAILED: {optimizer_dir} holds no AdamW moments, so a resume would restart "
            "Adam from zero at the restored learning rate. Use training.continual_training=true for a deliberate "
            "fresh optimizer."
        )
    return optimizer_dir, indices


def init_adamw_state(optimizer: Any, indices: tuple[int, ...]) -> None:
    """Create AdamW state for ``indices`` without changing any parameter (zero gradient at lr 0)."""
    import torch

    inner = optimizer.optimizer
    if len(inner.state) != 0:
        raise RuntimeError(
            f"{MARKER} adamw-restore FAILED: expected a freshly built optimizer before the resume load, "
            f"found {len(inner.state)} AdamW states"
        )
    params = _flat_params(inner)
    if indices and indices[-1] >= len(params):
        raise RuntimeError(
            f"{MARKER} adamw-restore FAILED: the checkpoint has AdamW state for parameter index {indices[-1]} but "
            f"this optimizer has {len(params)} parameters; the trainable parameter set changed. Use "
            "training.continual_training=true to start a fresh optimizer from these weights."
        )
    saved_grads = [p.grad for p in params]
    saved_lrs = [group["lr"] for group in inner.param_groups]
    sentinel = object()
    found_inf = inner.__dict__.pop("found_inf", sentinel)
    try:
        for param in params:
            param.grad = None
        for index in indices:
            params[index].grad = torch.zeros_like(params[index])
        for group in inner.param_groups:
            group["lr"] = torch.tensor(0.0) if isinstance(group["lr"], torch.Tensor) else 0.0
        inner.step()
    finally:
        for group, lr in zip(inner.param_groups, saved_lrs, strict=True):
            group["lr"] = lr
        for param, grad in zip(params, saved_grads, strict=True):
            param.grad = grad
        if found_inf is not sentinel:
            inner.found_inf = found_inf
    missing = [index for index in indices if params[index] not in inner.state]
    if missing:
        raise RuntimeError(f"{MARKER} adamw-restore FAILED: could not initialise AdamW state for indices {missing}")


def verify_adamw_restore(optimizer: Any, indices: tuple[int, ...], *, source: Any) -> tuple[int, int]:
    """Check the restored AdamW state and masters; return ``(n_states, step)`` or raise."""
    inner = optimizer.optimizer
    params = _flat_params(inner)
    states = inner.state
    absent = [index for index in indices if not set(states.get(params[index], {})) >= _ADAM_STATE_KEYS]
    if not states or absent:
        raise RuntimeError(
            f"{MARKER} adamw-restore FAILED: {source} holds AdamW moments for {len(indices)} parameters but "
            f"{len(states)} states were restored (missing indices {absent[:8]}). Refusing to resume with an "
            "empty or partial optimizer."
        )
    steps = sorted({int(float(_local(states[params[i]]["step"]).item())) for i in indices})
    if not masters_match_model(optimizer):
        raise RuntimeError(
            f"{MARKER} adamw-restore FAILED: the fp32 master weights from {source} do not round to the loaded BF16 "
            "model weights; model/ and optimizer/ come from different states. Resume from another checkpoint."
        )
    return len(states), steps[-1]


def fingerprint(actor: Any, tag: str) -> dict[str, Any]:
    """sha256 of the full BF16 weights, fp32 masters and AdamW moments; a collective that every rank must call."""
    import hashlib
    import json

    import torch

    rank = _rank()

    def gathered(tensor: Any) -> bytes | None:
        value = tensor.detach()
        full_tensor = getattr(value, "full_tensor", None)
        if callable(full_tensor):
            value = full_tensor()
        if rank != 0:
            return None
        return bytes(value.contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes())

    model_hash, master_hash, adam_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    for name, param in actor.model.named_parameters():
        data = gathered(param)
        if data is not None:
            model_hash.update(name.encode())
            model_hash.update(data)
    record: dict[str, Any] = {"tag": tag, "rank": rank, "global_step": getattr(actor, "global_step", None)}
    optimizer = getattr(actor, "optimizer", None)
    if optimizer is not None and hasattr(optimizer, "fp32_params"):
        state = optimizer.optimizer.state
        steps = set()
        moments = 0
        for master in optimizer.fp32_params:
            data = gathered(master)
            if data is not None:
                master_hash.update(data)
        for master in optimizer.fp32_params:
            entry = state.get(master, {})
            if "exp_avg" not in entry:
                continue
            moments += 1
            steps.add(int(float(_local(entry["step"]).item())))
            for key in ("exp_avg", "exp_avg_sq"):
                data = gathered(entry[key])
                if data is not None:
                    adam_hash.update(data)
        scheduler = getattr(optimizer, "scheduler", None)
        record.update(
            adam_states=moments,
            trainable_tensors=len(optimizer.fp32_params),
            adam_steps=sorted(steps)[:4],
            lr=optimizer.optimizer.param_groups[0]["lr"],
            scheduler_last_epoch=getattr(scheduler, "last_epoch", None),
        )
        if rank == 0:
            record["fp32_master_sha256"] = master_hash.hexdigest()
            record["adam_sha256"] = adam_hash.hexdigest() if moments else None
    if rank == 0:
        record["model_sha256"] = model_hash.hexdigest()
    _say("fingerprint " + json.dumps(record, sort_keys=True))
    _emit_event("fingerprint", **record)
    return record


def _fingerprints_enabled() -> bool:
    return os.environ.get(FINGERPRINT_ENV) == "1"


def _patch_checkpoint_module(module: Any) -> None:
    verify_sources(module, EXPECTED_SOURCE_SHA256["torchspec.training.checkpoint"])
    original_load = module.load
    original_finalize = module.finalize_load
    original_save = module.save
    if getattr(original_load, "__qsd_patched__", False):
        return
    import functools

    @functools.wraps(original_load)
    def load(actor: Any) -> Any:
        plan = plan_adamw_restore(module, actor)
        if plan is None:
            return original_load(actor)
        optimizer_dir, indices = plan
        optimizer = actor.optimizer
        init_adamw_state(optimizer, indices)
        try:
            payload = original_load(actor)
        except BaseException:
            optimizer.optimizer.state.clear()
            raise
        if payload is None:
            optimizer.optimizer.state.clear()
            _emit_event("adamw-restore", status="failed", rank=_rank(), reason="model load failed")
            raise RuntimeError(
                f"{MARKER} resume FAILED: a checkpoint exists at {optimizer_dir.parent} but TorchSpec did not "
                "load its model (see 'Failed to load model' above); refusing to train from random initialisation."
            )
        try:
            n_states, step = verify_adamw_restore(optimizer, indices, source=optimizer_dir)
        except RuntimeError as error:
            _emit_event("adamw-restore", status="failed", rank=_rank(), reason=str(error))
            raise
        rank = _rank()
        _say(f"adamw-restore ok n_states={n_states} step={step} rank={rank}")
        _emit_event(
            "adamw-restore",
            status="ok",
            rank=rank,
            n_states=n_states,
            step=step,
            iteration=payload.get("iteration"),
            optimizer_dir=str(optimizer_dir),
        )
        return payload

    @functools.wraps(original_finalize)
    def finalize_load(actor: Any, checkpoint_payload: Any) -> None:
        original_finalize(actor, checkpoint_payload)
        _check_continue(actor, checkpoint_payload)
        if _fingerprints_enabled():
            fingerprint(actor, "after-load" if checkpoint_payload is not None else "fresh-init")

    @functools.wraps(original_save)
    def save(actor: Any, step: Any) -> None:
        original_save(actor, step)
        if _fingerprints_enabled():
            fingerprint(actor, f"after-save step={step}")

    def _check_continue(actor: Any, checkpoint_payload: Any) -> None:
        args = getattr(actor, "args", None)
        optimizer = getattr(actor, "optimizer", None)
        if checkpoint_payload is None or not getattr(args, "continual_training", False):
            return
        if optimizer is None or not hasattr(optimizer, "fp32_params"):
            return
        rank = _rank()
        survivors = len(optimizer.optimizer.state)
        if survivors:
            _emit_event("adamw-fresh", status="failed", rank=rank, survivors=survivors)
            raise RuntimeError(
                f"{MARKER} adamw-fresh FAILED: continual_training must start a fresh optimizer, but {survivors} "
                "AdamW states survived the load"
            )
        if not masters_match_model(optimizer):
            _emit_event("adamw-fresh", status="failed", rank=rank, reason="masters do not match the parent weights")
            raise RuntimeError(
                f"{MARKER} continue FAILED: the fp32 masters do not round to the parent's BF16 weights; the parent "
                "checkpoint's model/ and optimizer/ disagree"
            )
        iteration = checkpoint_payload.get("iteration")
        _say(f"adamw-fresh (continue) n_params={len(optimizer.fp32_params)} parent_iteration={iteration} rank={rank}")
        _emit_event("adamw-fresh", status="ok", rank=rank, n_params=len(optimizer.fp32_params), iteration=iteration)

    load.__qsd_patched__ = True
    module.load = load
    module.finalize_load = finalize_load
    module.save = save
    digest = self_sha256()
    _say(f"adamw-patch armed (torchspec {TORCHSPEC_COMMIT[:7]} sources verified) sitecustomize_sha256={digest}")
    _emit_event("adamw-patch", status="armed", rank=_rank(), sitecustomize_sha256=digest)


def _verify_optimizer_module(module: Any) -> None:
    verify_sources(module, EXPECTED_SOURCE_SHA256["torchspec.training.optimizer"])


# --------------------------------------------------------------------------- skip observability


def adam_step_value(optimizer: Any) -> float:
    inner = getattr(optimizer, "optimizer", optimizer)
    for param in _flat_params(inner):
        state = inner.state.get(param)
        if state and "step" in state:
            step = state["step"]
            return float(_local(step).item()) if hasattr(step, "item") else float(step)
    return float("nan")


def _patch_dflash_trainer_module(module: Any) -> None:
    verify_sources(module, EXPECTED_SOURCE_SHA256["torchspec.training.dflash_trainer"])
    trainer_cls = module.DFlashTrainer
    original = trainer_cls._aggregate_metrics
    if getattr(original, "__qsd_patched__", False):
        return
    import functools

    warned: list[bool] = []

    @functools.wraps(original)
    def _aggregate_metrics(self: Any, all_step_metrics: Any, step: Any, *, grad_norm: Any = None) -> Any:
        metrics = original(self, all_step_metrics, step, grad_norm=grad_norm)
        if isinstance(metrics, dict) and metrics:
            try:
                metrics["qsd/adam_step"] = adam_step_value(self.optimizer)
            except Exception as error:  # noqa: BLE001 - observability must never stop training
                metrics["qsd/adam_step"] = float("nan")
                if not warned:
                    warned.append(True)
                    _say(f"adam-step observable unavailable ({error!r}); qsd/adam_step is NaN")
        return metrics

    _aggregate_metrics.__qsd_patched__ = True
    trainer_cls._aggregate_metrics = _aggregate_metrics
    _say("adam-step observable armed")


# --------------------------------------------------------------------------- DFlash2 CE/L1 observable


def objective_position_weights(block_size: int, objective: str, gamma: Any) -> list[float] | None:
    """Per-position weights of the ``decay`` objective (``DFlashModel.forward``); ``None`` for ``dpace``."""
    import math

    if objective != "decay":
        return None
    if gamma is None or float(gamma) <= 0:
        return [1.0] * block_size
    return [math.exp(-max(k - 1, 0) / float(gamma)) for k in range(block_size)]


def dflash2_component_terms(
    loss_per_position: Any,
    count_per_position: Any,
    loss_terms: Any,
    selector_numerator: Any,
    *,
    weights: Any,
    ce_alpha: float,
    l1_alpha: float,
    selector_alpha: float,
) -> dict[str, tuple[Any, Any]]:
    """``{"ce_loss": (num, den)[, "l1_loss": (num, den)]}`` of one DFlash2 forward, rebuilt from the objective's terms."""
    numerator, denominator = loss_terms
    ce_numerator = sum(weights[k] * loss_per_position[k] * count_per_position[k] for k in range(1, len(weights)))
    terms: dict[str, tuple[Any, Any]] = {"ce_loss": (ce_numerator, denominator)}
    if l1_alpha > 0:
        l1_numerator = (numerator - ce_alpha * ce_numerator - selector_alpha * selector_numerator) / l1_alpha
        terms["l1_loss"] = (l1_numerator, denominator)
    return terms


def add_dflash2_components(model: Any, outputs: Any) -> None:
    _loss, _accuracy, loss_pp, _acc_pp, count_pp, components, loss_terms = outputs
    weights = objective_position_weights(int(model.block_size), str(model.loss_objective), model.loss_decay_gamma)
    if weights is None or "selector_loss" not in components:
        raise RuntimeError(f"objective {model.loss_objective!r} has no per-position weights")
    numerator, denominator = loss_terms
    terms = dflash2_component_terms(
        loss_pp.detach().float(),
        count_pp.detach().float(),
        (numerator.detach().float(), denominator.detach().float()),
        components["selector_loss"][0].detach().float(),
        weights=weights,
        ce_alpha=float(model.ce_loss_alpha),
        l1_alpha=float(model.l1_loss_alpha) if model.uses_target_hidden_states else 0.0,
        selector_alpha=float(model.selector_loss_alpha),
    )
    components.update(terms)


def _patch_dflash2_model_module(module: Any) -> None:
    verify_sources(module, EXPECTED_SOURCE_SHA256["torchspec.models.dflash2"])
    verify_sources(sys.modules["torchspec.models.dflash"], EXPECTED_SOURCE_SHA256["torchspec.models.dflash"])
    model_cls = module.DFlash2Model
    original = model_cls.forward
    if getattr(original, "__qsd_patched__", False):
        return
    import functools

    warned: list[bool] = []

    @functools.wraps(original)
    def forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        outputs = original(self, *args, **kwargs)
        try:
            add_dflash2_components(self, outputs)
        except Exception as error:  # noqa: BLE001 - observability never stops training; the verdict sees the gap
            if not warned:
                warned.append(True)
                _say(f"dflash2-components unavailable ({error!r}); train/ce_loss and train/l1_loss are not logged")
        return outputs

    forward.__qsd_patched__ = True
    model_cls.forward = forward


def _patch_dflash2_trainer_module(module: Any) -> None:
    verify_sources(module, EXPECTED_SOURCE_SHA256["torchspec.training.dflash2_trainer"])
    model_module = sys.modules.get("torchspec.models.dflash2")
    if model_module is None or not getattr(model_module.DFlash2Model.forward, "__qsd_patched__", False):
        raise RuntimeError(f"{MARKER} dflash2-components FAILED: DFlash2Model.forward was not patched first")
    trainer_cls = module.DFlash2Trainer
    keys = list(trainer_cls._extra_loss_component_keys)
    trainer_cls._extra_loss_component_keys = keys + [key for key in ("ce_loss", "l1_loss") if key not in keys]
    _say("dflash2-components armed (train/ce_loss and train/l1_loss pooled like the objective)")
    _emit_event("dflash2-components", status="armed", rank=_rank())


# --------------------------------------------------------------------------- pinned H2D batches


def pin_batch(batch: Any) -> Any:
    import torch

    if not isinstance(batch, dict) or not torch.cuda.is_available():
        return batch
    return {
        key: value.pin_memory()
        if isinstance(value, torch.Tensor) and value.device.type == "cpu" and not value.is_pinned()
        else value
        for key, value in batch.items()
    }


PINNED_RELEASE_EVERY = 200
PINNED_LOG_EVERY = 1000


def unpinned_tensors(batch: Any) -> list[str]:
    """Keys of the non-empty CPU tensors of ``batch`` that are not pinned (none without a GPU)."""
    import torch

    if not isinstance(batch, dict) or not torch.cuda.is_available():
        return []
    return [
        key
        for key, value in batch.items()
        if isinstance(value, torch.Tensor) and value.numel() and value.device.type == "cpu" and not value.is_pinned()
    ]


def check_arrival(owner: Any, batch: Any) -> None:
    """Report once, in a line that stops the stage, a batch that reaches ``_to_device`` unpinned."""
    bad = unpinned_tensors(batch)
    if bad and not getattr(owner, "_qsd_unpinned_reported", False):
        owner._qsd_unpinned_reported = True
        _say(f"pinned-h2d FAILED: {bad} reached _to_device unpinned; step time will grow over the run")
        _emit_event("pinned-h2d", status="unpinned", rank=_rank(), keys=bad)


def _host_rss_gib() -> float:
    try:
        import psutil  # a Ray dependency, present wherever this runs
    except ImportError:
        return 0.0
    return psutil.Process().memory_info().rss / 2**30


def _release_pinned_cache() -> None:
    """Free the cached pinned blocks nobody holds: variable-length batches otherwise grow them per size class."""
    import torch

    release = getattr(torch._C, "_host_emptyCache", None)
    if release is not None:
        release()


class PinnedBatches:
    """Iterates the wrapped fetcher and pins each batch; every other attribute is the fetcher's."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __iter__(self) -> Any:
        for count, batch in enumerate(self._inner, start=1):
            yield pin_batch(batch)
            if count % PINNED_RELEASE_EVERY == 0:
                _release_pinned_cache()
            if count % PINNED_LOG_EVERY == 0:
                _say(f"pinned-h2d pool: batches={count} rss={_host_rss_gib():.2f}GiB")


def _patch_data_fetcher_module(module: Any) -> None:
    verify_sources(module, EXPECTED_SOURCE_SHA256["torchspec.training.data_fetcher"])
    fetcher_cls = module.PrefetchedDataFetcher
    original = fetcher_cls._prefetch_loop
    if getattr(original, "__qsd_patched__", False):
        return
    import functools

    # Covers only the prefetch path: ``prefetch_depth: 0`` copies from pageable buffers again,
    # so the launcher refuses ``prefetch_depth < 1``.
    @functools.wraps(original)
    def _prefetch_loop(self: Any) -> None:
        # The pinned loop only iterates ``self.inner``; ``_to_device`` then copies pinned tensors. The
        # collator always allocates new tensors, so a pinned batch never aliases a Mooncake buffer.
        if self.target_device is not None and not isinstance(self.inner, PinnedBatches):
            self.inner = PinnedBatches(self.inner)
        original(self)

    to_device = fetcher_cls._to_device

    @functools.wraps(to_device)
    def _to_device(self: Any, batch: Any) -> Any:
        if self.target_device is not None:
            check_arrival(self, batch)
        return to_device(self, batch)

    _prefetch_loop.__qsd_patched__ = True
    fetcher_cls._prefetch_loop = _prefetch_loop
    fetcher_cls._to_device = _to_device
    _say("pinned-h2d armed (prefetched batches pinned before the host-to-device copy)")


# --------------------------------------------------------------------------- non-finite sample guard

#: Float target tensors whose non-finite values the guard neutralizes.
TARGET_TENSOR_KEYS = ("hidden_states", "last_hidden_states", "target")


def neutralize_nonfinite(batch: Any) -> tuple[Any, Any]:
    """``(batch, count)``: samples with a non-finite target tensor get zeroed values and a zero loss mask.

    Runs on device with no host sync and no full-size temporary; ``count`` is a 0-d tensor, or ``None`` if nothing to guard."""
    import torch

    if not isinstance(batch, dict) or not isinstance(batch.get("loss_mask"), torch.Tensor):
        return batch, None
    keys = [
        key
        for key in TARGET_TENSOR_KEYS
        if isinstance(batch.get(key), torch.Tensor) and batch[key].is_floating_point() and batch[key].dim() >= 2
    ]
    if not keys:
        return batch, None
    bad = None
    for key in keys:
        tensor = batch[key]
        sums = tensor.reshape(tensor.shape[0], -1).sum(dim=1, dtype=torch.float32)
        sample_bad = ~torch.isfinite(sums)
        bad = sample_bad if bad is None else bad | sample_bad
    out = dict(batch)
    for key in keys:
        out[key] = batch[key].nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    mask = batch["loss_mask"]
    keep = (~bad).to(mask.dtype).reshape(-1, *([1] * (mask.dim() - 1)))
    out["loss_mask"] = mask * keep
    return out, bad.sum()


def _report_neutralized(owner: Any, final: bool = False) -> None:
    """Log the counts of earlier batches whose GPU work has finished (all of them with ``final``)."""
    pending = owner._qsd_pending
    while pending and (final or pending[0][0] is None or pending[0][0].query()):
        _, count = pending.pop(0)
        n = int(count)
        if n:
            owner._qsd_neutralized = getattr(owner, "_qsd_neutralized", 0) + n
            _say(f"nonfinite-guard neutralized {n} sample(s) rank={_rank()} total_neutralized={owner._qsd_neutralized}")
            _emit_event("nonfinite-guard", status="neutralized", rank=_rank(), count=n)


def guard_batch(owner: Any, batch: Any) -> Any:
    """Neutralize ``batch`` for ``owner`` (a trainer) and log the counts of finished batches."""
    import torch

    if not hasattr(owner, "_qsd_pending"):
        owner._qsd_pending = []
    out, count = neutralize_nonfinite(batch)
    if count is not None:
        # A CUDA count is read once its event has completed, a later call or two on: never a stall.
        event = None
        if count.is_cuda:
            event = torch.cuda.Event()
            event.record()
        owner._qsd_pending.append((event, count))
    _report_neutralized(owner, final=len(owner._qsd_pending) > 64)
    return out


def _patch_nonfinite_guard_module(module: Any) -> None:
    verify_sources(module, EXPECTED_SOURCE_SHA256["torchspec.training.dflash_trainer"])
    trainer_cls = module.DFlashTrainer
    train_step = trainer_cls._train_step
    eval_forward = trainer_cls.eval_forward
    if getattr(train_step, "__qsd_patched__", False):
        return
    import functools

    @functools.wraps(train_step)
    def _train_step(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
        return train_step(self, guard_batch(self, batch), *args, **kwargs)

    @functools.wraps(eval_forward)
    def _eval_forward(self: Any, batch: Any) -> Any:
        return eval_forward(self, guard_batch(self, batch))

    _train_step.__qsd_patched__ = True
    _eval_forward.__qsd_patched__ = True
    trainer_cls._train_step = _train_step
    trainer_cls.eval_forward = _eval_forward
    _say("nonfinite-guard armed (non-finite target hidden states neutralize their sample)")


# --------------------------------------------------------------------------- metrics tee


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    item = getattr(value, "item", None)
    if callable(item):
        try:
            scalar = item()
        except Exception:  # noqa: BLE001 - not a scalar; fall through to the type marker
            scalar = None
        if isinstance(scalar, bool | int | float):
            return scalar
    return f"<{type(value).__name__}>"


def tee_record(data: Any, step: Any, *, now: float | None = None) -> dict[str, Any]:
    import math
    import time

    record: dict[str, Any] = {
        "_timestamp": time.time() if now is None else now,
        "_step": _jsonable(step),
        "_pid": os.getpid(),
    }
    if isinstance(data, dict):
        for key, value in data.items():
            record[str(key)] = _jsonable(value)
    grad_norm = record.get("train/grad_norm")
    if isinstance(grad_norm, int | float) and not isinstance(grad_norm, bool):
        record["qsd/optimizer_skipped"] = 0.0 if math.isfinite(grad_norm) else 1.0
    return record


def tee_metrics(path: str, data: Any, step: Any) -> None:
    """Append one payload to ``path``; failures are reported once and never interrupt training."""
    global _TEE_FAILURES
    import json

    try:
        line = json.dumps(tee_record(data, step), allow_nan=True, separators=(",", ":"), default=str)
        _append_line(path, line)
    except Exception as error:  # noqa: BLE001 - a full disk must not kill the run; the watchdog sees the stall
        _TEE_FAILURES += 1
        if _TEE_FAILURES == 1:
            _say(f"metrics-tee FAILED writing {path}: {error!r}; later failures are counted silently")


def _patch_wandb_run_module(module: Any) -> None:
    path = os.environ.get(METRICS_ENV, "")
    run_cls = getattr(module, "Run", None)
    original = getattr(run_cls, "log", None)
    if original is None:
        raise RuntimeError(f"{MARKER} metrics tee: wandb.sdk.wandb_run.Run.log not found; check the pinned wandb")
    if getattr(original, "__qsd_tee__", False):
        return
    import functools
    import inspect

    parameters = list(inspect.signature(original).parameters)
    if parameters[:3] != ["self", "data", "step"]:
        raise RuntimeError(
            f"{MARKER} metrics tee: unexpected wandb Run.log signature {parameters}; expected (self, data, step, ...)"
        )
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)

    @functools.wraps(original)
    def log(self: Any, data: Any, step: Any = None, *args: Any, **kwargs: Any) -> Any:
        tee_metrics(path, data, step)
        return original(self, data, step, *args, **kwargs)

    log.__qsd_tee__ = True
    run_cls.log = log
    _say(f"metrics-tee armed -> {path}")
    _emit_event("metrics-tee", status="armed", path=path)


# --------------------------------------------------------------------------- Ray AMD visibility


def visible_ids_from_cuda_env(original_ids: Any) -> Any:
    """Ray's AMD ids, falling back to ``CUDA_VISIBLE_DEVICES`` when ``HIP_VISIBLE_DEVICES`` is unset."""
    if original_ids is not None:
        return original_ids
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        return None
    if cvd in ("", "NoDevFiles"):
        return []
    return [item for item in cvd.split(",") if item]


def _patch_ray_amd_module(module: Any) -> None:
    verify_sources(module, EXPECTED_SOURCE_SHA256["ray._private.accelerators.amd_gpu"])
    manager = module.AMDGPUAcceleratorManager
    original = manager.get_current_process_visible_accelerator_ids
    if getattr(original, "__qsd_patched__", False):
        return

    def get_current_process_visible_accelerator_ids() -> Any:
        return visible_ids_from_cuda_env(original())

    get_current_process_visible_accelerator_ids.__qsd_patched__ = True
    manager.get_current_process_visible_accelerator_ids = staticmethod(get_current_process_visible_accelerator_ids)
    _say("ray-amd-visible-devices armed (CUDA_VISIBLE_DEVICES selects Ray's GPUs)")


# --------------------------------------------------------------------------- flex_attention dynamic shapes


def _patch_flex_attention_module(module: Any) -> None:
    verify_sources(module, EXPECTED_SOURCE_SHA256["torchspec.models.ops.flex_attention"])
    wrapper = module.WrappedFlexAttention
    if getattr(wrapper, "_qsd_dynamic", False):
        return
    if wrapper._instance is not None:
        raise RuntimeError(f"{MARKER} flex-dynamic: flex_attention was compiled before the patch could apply")
    import torch

    # Class attributes, read by the singleton: __init__ sees _is_flex_compiled and keeps this
    # compiled function (a staticmethod, so the instance lookup does not bind it).
    wrapper._compiled_flex_attention = staticmethod(torch.compile(module.flex_attention, dynamic=True))
    wrapper._is_flex_compiled = True
    wrapper._qsd_dynamic = True
    _say("flex-dynamic armed (flex_attention compiled with dynamic=True)")


# --------------------------------------------------------------------------- start-up


def _chain_shadowed_sitecustomize() -> None:
    """Run the ``sitecustomize`` this file shadows (e.g. the distribution's), as ``site.py`` would have."""
    here = os.path.realpath(__file__)
    for entry in sys.path:
        if not entry:
            continue
        candidate = os.path.join(entry, "sitecustomize.py")
        if not os.path.isfile(candidate) or os.path.realpath(candidate) == here:
            continue
        import importlib.util

        spec = importlib.util.spec_from_file_location("_qsd_shadowed_sitecustomize", candidate)
        if spec is None or spec.loader is None:
            return
        shadowed = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(shadowed)
        except Exception as error:  # noqa: BLE001 - mirror site.py: report and carry on
            sys.stderr.write(f"Error in sitecustomize {candidate}; set PYTHONVERBOSE for traceback:\n{error!r}\n")
        return


def install() -> bool:
    """Register the hooks when ``QSD_SITECUSTOMIZE=1``; return whether the patches are active (idempotent)."""
    global _INSTALLED
    if os.environ.get(ENABLE_ENV) != "1":
        return False
    if _INSTALLED:
        return True
    _INSTALLED = True
    register_post_import_hook("torchspec.training.checkpoint", _patch_checkpoint_module)
    register_post_import_hook("torchspec.training.optimizer", _verify_optimizer_module)
    register_post_import_hook("torchspec.training.dflash_trainer", _patch_dflash_trainer_module)
    if os.environ.get(METRICS_ENV):
        register_post_import_hook("wandb.sdk.wandb_run", _patch_wandb_run_module)
    if os.environ.get(RAY_AMD_ENV) == "1":
        register_post_import_hook("ray._private.accelerators.amd_gpu", _patch_ray_amd_module)
    if os.environ.get(FLEX_ENV) == "1":
        register_post_import_hook("torchspec.models.ops.flex_attention", _patch_flex_attention_module)
    if os.environ.get(PINNED_H2D_ENV) == "1":
        register_post_import_hook("torchspec.training.data_fetcher", _patch_data_fetcher_module)
    if os.environ.get(NONFINITE_GUARD_ENV) == "1":
        register_post_import_hook("torchspec.training.dflash_trainer", _patch_nonfinite_guard_module)
    if os.environ.get(DFLASH2_COMPONENTS_ENV) == "1":
        register_post_import_hook("torchspec.models.dflash2", _patch_dflash2_model_module)
        register_post_import_hook("torchspec.training.dflash2_trainer", _patch_dflash2_trainer_module)
    return True


if __name__ == "sitecustomize":
    _chain_shadowed_sitecustomize()
    install()
