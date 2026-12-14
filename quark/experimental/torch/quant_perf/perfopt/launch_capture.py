#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Record the live launches of selected Triton kernels inside a serving process.

The eager shape-evidence server loads this file through a generated ``sitecustomize``
when ``QUARK_QUANT_PERF_LAUNCH_CAPTURE`` names kernels and an output directory. While a
torch profiler window is open (the profiled requests), each launch of a selected kernel
is reduced to a signature: tensor shapes, dtypes and strides, constexpr values and launch
options. The first launch of a signature keeps every argument (storage sizes, offsets and
sharing, scalar values, grid) and the values of its small tensors (block tables, sequence
lengths, query offsets, scales), so a harness can replay the serving call exactly. The
engine's per-step ``execute_context_<n>...`` annotations split steps and launches into
prefill and decode, which gives exact launches per decode step on any trace.

The serving side imports only the standard library here: torch and Triton are patched
after their own import, and the file is loaded by path, not through the quark package.
"""

from __future__ import annotations

import atexit
import hashlib
import importlib.abc
import importlib.util
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

CAPTURE_ENV = "QUARK_QUANT_PERF_LAUNCH_CAPTURE"
_SAVED_INTEGER_BYTES = 4 << 20
_SAVED_FLOAT_NUMEL = 64
_SAVED_BYTES_PER_KERNEL = 256 << 20
# Prefill ramps produce one signature per batch composition before decode starts, so the cap
# must leave room for the steady-state decode signatures that come last.
_MAX_SIGNATURES_PER_KERNEL = 1024
_FLUSH_INTERVAL_S = 5.0
_STEP_CONTEXT_REQUESTS = re.compile(r"^execute_(?:\d+_)?context_(\d+)")

_SITECUSTOMIZE = '''\
"""Quark Quant-Perf launch capture; runs the sitecustomize it shadows first."""
import importlib.util as _util
import os as _os
import sys as _sys

_here = _os.path.dirname(_os.path.abspath(__file__))
for _entry in _sys.path:
    _candidate = _os.path.join(_os.path.abspath(_entry or _os.curdir), "sitecustomize.py")
    if _os.path.dirname(_candidate) != _here and _os.path.isfile(_candidate):
        _spec = _util.spec_from_file_location("_quark_shadowed_sitecustomize", _candidate)
        _spec.loader.exec_module(_util.module_from_spec(_spec))
        break
try:
    _spec = _util.spec_from_file_location("_quark_launch_capture", {module_path!r})
    _module = _util.module_from_spec(_spec)
    _sys.modules["_quark_launch_capture"] = _module
    _spec.loader.exec_module(_module)
    _module.install_from_env()
except Exception as _exc:
    print(f"quark launch capture disabled: {{_exc}}", file=_sys.stderr)
'''


def kernel_key(name: str) -> str:
    """Return the Triton function name a profiler kernel name refers to."""
    return name.removesuffix(".kd")


def capture_runtime_env(
    kernels: Iterable[str],
    out_dir: str | Path,
    hook_dir: str | Path,
    pythonpath: str = "",
) -> dict[str, str]:
    """Return the environment that makes a server process record ``kernels``."""
    hook = Path(hook_dir)
    hook.mkdir(parents=True, exist_ok=True)
    (hook / "sitecustomize.py").write_text(
        _SITECUSTOMIZE.format(module_path=str(Path(__file__).resolve())),
        encoding="utf-8",
    )
    config = {"kernels": sorted({kernel_key(name) for name in kernels if name}), "out": str(out_dir)}
    return {
        CAPTURE_ENV: json.dumps(config, sort_keys=True),
        "PYTHONPATH": os.pathsep.join(entry for entry in (str(hook), pythonpath) if entry),
    }


def install_from_env() -> LaunchRecorder | None:
    """Install the recorder described by ``QUARK_QUANT_PERF_LAUNCH_CAPTURE``, if any."""
    raw = os.environ.get(CAPTURE_ENV, "")
    if not raw:
        return None
    config = json.loads(raw)
    recorder = LaunchRecorder(config.get("kernels") or (), config["out"])
    hooks: dict[str, Callable[[Any], None]] = {
        "triton.runtime.jit": lambda module: patch_triton(module.JITFunction, recorder),
        "torch.profiler.profiler": lambda module: patch_profiler(module.profile, recorder),
        "torch.autograd.profiler": lambda module: patch_record_function(module.record_function, recorder),
    }
    for name in list(hooks):
        module = sys.modules.get(name)
        if module is not None:
            hooks.pop(name)(module)
    if hooks:
        sys.meta_path.insert(0, _AfterImport(hooks))
    atexit.register(recorder.flush)
    return recorder


class _AfterImport(importlib.abc.MetaPathFinder):
    """Run a hook right after a module executes, before importers bind its names."""

    def __init__(self, hooks: dict[str, Callable[[Any], None]]) -> None:
        self._hooks = hooks
        self._resolving: set[str] = set()

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in self._hooks or fullname in self._resolving:
            return None
        self._resolving.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._resolving.discard(fullname)
        loader = getattr(spec, "loader", None)
        if loader is None or not hasattr(loader, "exec_module"):
            return None
        hook = self._hooks.pop(fullname)
        execute = loader.exec_module

        def exec_module(module: Any) -> None:
            execute(module)
            try:
                hook(module)
            except Exception as exc:
                print(f"quark launch capture: patching {fullname} failed: {exc}", file=sys.stderr)

        loader.exec_module = exec_module
        return spec


def patch_triton(jit_function: Any, recorder: LaunchRecorder) -> None:
    run = jit_function.run

    def recorded_run(self: Any, *args: Any, **kwargs: Any) -> Any:
        if recorder.window_open and not kwargs.get("warmup"):
            recorder.record(self, args, kwargs)
        return run(self, *args, **kwargs)

    jit_function.run = recorded_run


def patch_profiler(profile: Any, recorder: LaunchRecorder) -> None:
    start, stop = profile.start, profile.stop

    def recorded_start(self: Any) -> None:
        start(self)
        recorder.open_window()

    def recorded_stop(self: Any) -> None:
        recorder.close_window()
        stop(self)

    profile.start, profile.stop = recorded_start, recorded_stop


def patch_record_function(record_function: Any, recorder: LaunchRecorder) -> None:
    enter = record_function.__enter__

    def recorded_enter(self: Any) -> Any:
        result = enter(self)
        if recorder.window_open:
            recorder.mark_step(str(getattr(self, "name", "")))
        return result

    record_function.__enter__ = recorded_enter


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return str(value)


def _tensor_type() -> Any:
    torch = sys.modules.get("torch")
    return getattr(torch, "Tensor", None)


def _keeps_values(tensor: Any) -> bool:
    if tensor.is_floating_point() or tensor.is_complex():
        return tensor.numel() <= _SAVED_FLOAT_NUMEL
    return tensor.numel() * tensor.element_size() <= _SAVED_INTEGER_BYTES


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class LaunchRecorder:
    """Deduplicate launches of the selected kernels into signature records on disk.

    Files go to ``<out>/<kernel>/<pid>-<signature>.json`` (plus ``.pt`` for saved tensor
    values); counts are flushed periodically and when the profiler window closes.
    """

    def __init__(self, kernels: Iterable[str], out_dir: str | Path) -> None:
        self.kernels = frozenset(kernel_key(name) for name in kernels)
        self.out_dir = Path(out_dir)
        self.window_open = False
        self._records: dict[str, dict[str, Any]] = {}
        self._per_kernel: dict[str, int] = {}
        self._saved_bytes: dict[str, int] = {}
        self._dropped: dict[str, int] = {}
        self._errors: list[str] = []
        self._steps: dict[str, int] = {}
        self._phase = ""
        self._dirty: set[str] = set()
        self._lock = threading.Lock()
        self._last_flush = time.monotonic()

    def open_window(self) -> None:
        self.window_open = True

    def close_window(self) -> None:
        self.window_open = False
        self._phase = ""
        self.flush()

    def mark_step(self, annotation: str) -> None:
        """Start the engine step an ``execute_context_<n>...`` annotation names."""
        match = _STEP_CONTEXT_REQUESTS.match(annotation)
        if match is None:
            return
        self._phase = "prefill" if int(match.group(1)) else "decode"
        with self._lock:
            self._steps[self._phase] = self._steps.get(self._phase, 0) + 1

    def record(self, fn: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        name = str(getattr(fn, "__name__", "") or getattr(getattr(fn, "fn", None), "__name__", ""))
        if name not in self.kernels:
            return
        try:
            self._record(fn, name, args, kwargs)
        except Exception as exc:
            with self._lock:
                if len(self._errors) < 20:
                    self._errors.append(f"{name}: {type(exc).__name__}: {exc}")

    def _record(self, fn: Any, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        tensor = _tensor_type()
        arg_names = list(getattr(fn, "arg_names", ()))
        known = set(arg_names)
        constexprs = {arg_names[index] for index in getattr(fn, "constexprs", ()) if index < len(arg_names)}
        bound = dict(zip(arg_names, args, strict=False))
        bound.update({key: value for key, value in kwargs.items() if key in known})
        options = {key: value for key, value in kwargs.items() if key not in bound and key not in ("grid", "warmup")}
        key = []
        for arg, value in bound.items():
            if arg in constexprs:
                key.append((arg, _plain(value)))
            elif tensor is not None and isinstance(value, tensor):
                key.append((arg, tuple(value.shape), str(value.dtype), tuple(value.stride())))
            else:
                key.append((arg, type(value).__name__))
        signature = hashlib.sha1(repr((name, key, sorted(_plain(options).items()))).encode()).hexdigest()[:16]
        phase = self._phase
        with self._lock:
            record = self._records.get(signature)
            if record is not None:
                record["count"] += 1
                if phase:
                    record["phase_counts"][phase] = record["phase_counts"].get(phase, 0) + 1
                for arg, bounds in record["scalar_ranges"].items():
                    value = bound.get(arg)
                    if isinstance(value, int | float) and not isinstance(value, bool):
                        bounds[0], bounds[1] = min(bounds[0], value), max(bounds[1], value)
            elif self._per_kernel.get(name, 0) >= _MAX_SIGNATURES_PER_KERNEL:
                self._dropped[name] = self._dropped.get(name, 0) + 1
                return
            else:
                self._per_kernel[name] = self._per_kernel.get(name, 0) + 1
                self._records[signature] = self._first_record(
                    name, signature, bound, constexprs, options, kwargs.get("grid")
                )
                self._records[signature]["phase_counts"] = {phase: 1} if phase else {}
            self._dirty.add(signature)
            if time.monotonic() - self._last_flush > _FLUSH_INTERVAL_S:
                self._flush_locked()

    def _first_record(
        self,
        name: str,
        signature: str,
        bound: dict[str, Any],
        constexprs: set[str],
        options: dict[str, Any],
        grid: Any,
    ) -> dict[str, Any]:
        tensor = _tensor_type()
        storages: dict[int, int] = {}
        described: dict[str, Any] = {}
        values: dict[str, Any] = {}
        scalar_ranges: dict[str, list[Any]] = {}
        for arg, value in bound.items():
            if arg in constexprs:
                described[arg] = {"kind": "constexpr", "value": _plain(value)}
            elif tensor is not None and isinstance(value, tensor):
                storage = value.untyped_storage()
                described[arg] = {
                    "kind": "tensor",
                    "shape": list(value.shape),
                    "dtype": str(value.dtype).removeprefix("torch."),
                    "stride": list(value.stride()),
                    "storage_offset": value.storage_offset(),
                    "storage_bytes": storage.nbytes(),
                    "storage": storages.setdefault(storage.data_ptr(), len(storages)),
                    "device": str(value.device),
                }
                nbytes = value.numel() * value.element_size()
                if _keeps_values(value) and self._saved_bytes.get(name, 0) + nbytes <= _SAVED_BYTES_PER_KERNEL:
                    values[arg] = value.detach().to("cpu", copy=True)
                    self._saved_bytes[name] = self._saved_bytes.get(name, 0) + nbytes
            else:
                described[arg] = {"kind": "scalar", "value": _plain(value)}
                if isinstance(value, int | float) and not isinstance(value, bool):
                    scalar_ranges[arg] = [value, value]
        directory = self.out_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"{os.getpid()}-{signature}"
        values_file = ""
        if values:
            torch = sys.modules["torch"]
            torch.save(values, directory / f"{stem}.pt")
            values_file = f"{stem}.pt"
        return {
            "kernel": name,
            "signature": signature,
            "pid": os.getpid(),
            "count": 1,
            "args": described,
            "options": _plain(options),
            "grid": "callable" if callable(grid) else _plain(grid),
            "scalar_ranges": scalar_ranges,
            "values_file": values_file,
            "saved_values": sorted(values),
        }

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        self._last_flush = time.monotonic()
        try:
            for signature in sorted(self._dirty):
                record = self._records[signature]
                _write_json(self.out_dir / record["kernel"] / f"{record['pid']}-{signature}.json", record)
            self._dirty.clear()
            if self._records or self._dropped or self._errors or self._steps:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                _write_json(
                    self.out_dir / f"{os.getpid()}.summary.json",
                    {
                        "kernels": sorted(self.kernels),
                        "steps": dict(self._steps),
                        "signatures": dict(self._per_kernel),
                        "saved_value_bytes": dict(self._saved_bytes),
                        "dropped_launches": dict(self._dropped),
                        "errors": list(self._errors),
                    },
                )
        except OSError as exc:
            print(f"quark launch capture: flush failed: {exc}", file=sys.stderr)


def _add_counts(total: dict[str, int], counts: dict[str, Any]) -> None:
    for key, value in counts.items():
        total[key] = total.get(key, 0) + int(value)


def load_live_launches(capture_dir: str | Path, kernel_name: str, limit: int = 16) -> dict[str, Any] | None:
    """Merge one kernel's recorded signatures across processes, most-launched first.

    ``steps`` counts the engine steps of each phase in the recording window and
    ``phase_launches`` the kernel's launches in them, over every signature.
    """
    root = Path(capture_dir) / kernel_key(kernel_name)
    merged: dict[str, dict[str, Any]] = {}
    for path in sorted(root.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        entry = merged.get(record["signature"])
        if entry is not None:
            entry["count"] += int(record["count"])
            _add_counts(entry["phase_counts"], record.get("phase_counts") or {})
            continue
        merged[record["signature"]] = {
            "signature": record["signature"],
            "count": int(record["count"]),
            "phase_counts": {key: int(value) for key, value in (record.get("phase_counts") or {}).items()},
            "record_file": str(path),
            "values_file": str(path.parent / record["values_file"]) if record.get("values_file") else "",
            "tensor_shapes": {
                arg: desc["shape"] for arg, desc in record["args"].items() if desc.get("kind") == "tensor"
            },
            "constexprs": {
                arg: desc["value"] for arg, desc in record["args"].items() if desc.get("kind") == "constexpr"
            },
            "options": record.get("options", {}),
            "grid": record.get("grid"),
        }
    if not merged:
        return None
    steps: dict[str, int] = {}
    for path in sorted(Path(capture_dir).glob("*.summary.json")):
        try:
            _add_counts(steps, json.loads(path.read_text(encoding="utf-8")).get("steps") or {})
        except (OSError, ValueError):
            continue
    phase_launches: dict[str, int] = {}
    for entry in merged.values():
        _add_counts(phase_launches, entry["phase_counts"])
    ranked = sorted(merged.values(), key=lambda entry: (-entry["count"], entry["signature"]))
    return {
        "capture_dir": str(root),
        "total_signatures": len(ranked),
        "total_launches": sum(entry["count"] for entry in ranked),
        "steps": steps,
        "phase_launches": phase_launches,
        "signatures": ranked[:limit],
    }


def launches_per_decode_step(live_launches: dict[str, Any] | None) -> float | None:
    """The kernel's launches per decode step in the recording window, if it saw decode."""
    if not live_launches:
        return None
    steps = int((live_launches.get("steps") or {}).get("decode") or 0)
    launches = int((live_launches.get("phase_launches") or {}).get("decode") or 0)
    return launches / steps if steps and launches else None
