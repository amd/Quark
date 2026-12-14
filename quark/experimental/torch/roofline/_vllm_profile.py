#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Internal vLLM worker instrumentation for bounded decode profiling.

Imported only inside the profiling worker. Selected ranks export their traces.
Hooks annotate provenance; they never synchronize individual GPU operators.
"""

from __future__ import annotations

import base64
import importlib
import json
import math
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
from typing import Any

import torch
from vllm.v1.worker.gpu_worker import Worker

from ._capture import seal_capture
from .operators import OpDtypeInfo


def _annotation(kind: str, payload: dict[str, Any]) -> str:
    # Some ROCm Kineto versions do not JSON-escape record_function names.
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    return f"quark_roofline_{kind}:{encoded}"


def _native_workload(runner: Any, input_batch: Any = None) -> dict[str, Any]:
    """Snapshot authoritative CPU sequence lengths without synchronizing GPU work."""
    if input_batch is None:
        input_batch = getattr(runner, "input_batch", None)
        lengths = getattr(runner, "optimistic_seq_lens_cpu", None)
        speculative = getattr(runner, "use_async_spec_decode", False)
    else:
        lengths = getattr(input_batch, "seq_lens_cpu_upper_bound", None)
        speculative = getattr(runner, "num_speculative_steps", 0) > 0
    # Speculative rejection can make the optimistic CPU mirror an upper bound.
    if lengths is None or lengths.device.type != "cpu" or speculative:
        return {}
    values = lengths[: input_batch.num_reqs].tolist()
    if not values:
        return {}
    return {
        "sequence_lengths": values,
        "min_sequence_length": min(values),
        "max_sequence_length": max(values),
        "total_sequence_length": sum(values),
        "model_max_sequence_length": runner.max_model_len,
    }


def _source_dtype(layer: Any, *, moe: bool) -> OpDtypeInfo:
    method = layer.quant_method
    while hasattr(method, "old_quant_method"):
        method = method.old_quant_method
    scheme = getattr(layer, "scheme", method)
    backends = [getattr(method, key, "") for key in ("mxfp4_backend", "mxfp8_backend", "nvfp4_backend", "fp8_backend")]
    kernels = [
        type(getattr(value, key, None)).__name__ for value in (method, scheme) for key in ("kernel", "ocp_mx_linear")
    ]
    if any("emulation" in str(value).lower() for value in (*backends, *kernels)):
        raise ValueError("Source uses a quantization emulation backend; low-precision compute is not active")
    label = type(method).__name__.lower()
    weight = getattr(layer, "w13_weight" if moe else "weight", None)
    native = float(getattr(layer, "params_dtype", torch.bfloat16).itemsize)
    if "unquantized" in label:
        if weight is None:
            raise ValueError("Unquantized source layer has no weight tensor")
        w = a = float(weight.element_size())
    elif label == "modeloptlinearmethod" and hasattr(method, "spec"):
        # MiniMax's specialized image uses the generic ModelOpt dispatcher;
        # the method name no longer carries the source compute format.
        def key_width(key: Any) -> float:
            if key is None:
                return native
            dtype = str(key.dtype).lower()
            if "float4" in dtype:
                return 0.5
            if "float8" in dtype:
                return 1.0
            raise ValueError(f"Unsupported source ModelOpt dtype: {dtype}")

        w, a = key_width(method.spec.weight), key_width(method.spec.activation)
    elif "quark" in label:
        scheme = getattr(layer, "scheme", method)
        weight_spec = getattr(scheme, "weight_quant_spec", getattr(scheme, "weight_quant", None))
        input_spec = getattr(scheme, "input_quant_spec", getattr(scheme, "input_quant", None))
        # These vLLM schemes discard the original JSON specs after choosing
        # their fixed compute format. Inspect the concrete scheme, not the
        # generic QuarkLinearMethod wrapper or packed tensor element size.
        known_schemes = {
            "QuarkW8A8Fp8": (1.0, 1.0),
            "QuarkW4A8_MXFP4_FP8": (0.5, 1.0),
        }

        def width(spec: Any, fallback: float) -> float:
            if spec is None:
                return fallback
            if not isinstance(spec, dict):
                raise ValueError("Multistage source quantization is not supported by the profiler")
            tag = spec.get("dtype", "")
            if tag == "fp4":
                return 0.5
            if tag.startswith("fp8"):
                return 1.0
            raise ValueError(f"Unsupported source compute dtype: {tag}")

        if type(scheme).__name__ in ("QuarkOCP_MX", "QuarkOCP_MX_MoEMethod") and hasattr(scheme, "weight_dtype"):

            def ocp_width(dtype: str | None) -> float:
                if dtype is None:
                    return native
                if dtype == "mxfp4":
                    return 0.5
                if dtype in ("mxfp6_e2m3", "mxfp6_e3m2"):
                    return 0.75
                if dtype == "fp8" or dtype.startswith("mxfp8"):
                    return 1.0
                raise ValueError(f"Unsupported source OCP MX dtype: {dtype}")

            w, a = ocp_width(scheme.weight_dtype), ocp_width(scheme.input_dtype)
        elif type(scheme).__name__ in known_schemes:
            w, a = known_schemes[type(scheme).__name__]
        elif weight_spec is None:
            raise ValueError(f"Cannot identify source Quark compute scheme: {type(scheme).__name__}")
        else:
            w, a = width(weight_spec, native), width(input_spec, native)
    elif "mxfp4" in label or "nvfp4" in label:
        w = 0.5
        a = native if getattr(method, "use_a16", False) else 0.5
    elif "mxfp8" in label or "fp8" in label:
        w = a = 1.0
    else:
        raise ValueError(f"Unsupported source quantization method: {type(method).__name__}")
    return OpDtypeInfo(w, native, a, native, f"source_w{w * 8:g}", f"source_a{a * 8:g}", "native", w)


def _suffix(name: str) -> str:
    parts = name.split(".")
    scope = (
        "mtp" if "mtp" in parts else "vision" if any("vision" in part or part == "visual" for part in parts) else "text"
    )
    return scope + ":" + (name[name.index("layers.") :] if "layers." in name else name)


def _mapped_target_index(canonical_names: Sequence[str], mapper: Any) -> dict[str, list[str]]:
    """Index declared runtime weight names while retaining source identities and collisions."""
    targets: dict[str, list[str]] = {}
    if mapper is not None:
        for name in canonical_names:
            weight_name = name if name.endswith(".weight") else name + ".weight"
            for mapped in mapper.apply_list([weight_name]):
                targets.setdefault(_suffix(mapped.removesuffix(".weight")), []).append(name)
    return targets


def _targets(
    name: str,
    canonical_names: list[str],
    *,
    moe: bool,
    packed_modules: Mapping[str, Sequence[str]] | None = None,
    mapped_targets: Mapping[str, Sequence[str]] | None = None,
) -> tuple[str, ...]:
    suffix = _suffix(name)
    if moe:
        # Recent vLLM moves weight storage into an internal RoutedExperts child.
        suffix = suffix.removesuffix(".routed_experts")
        variants = [suffix]
        # Gemma4 wraps the source decoder's direct experts in a MoE module.
        if suffix.endswith(".moe.experts"):
            variants.append(suffix.removesuffix(".moe.experts") + ".experts")
        for variant in variants:
            candidates = [value for value in canonical_names if _suffix(value).startswith(variant + ".")]
            if not candidates and variant.endswith(".experts"):
                candidates = [value for value in canonical_names if _suffix(value) == variant]
            if candidates:
                break
    else:
        variants = [suffix]
        mapping = {
            "qkv_proj": ("q_proj", "k_proj", "v_proj"),
            "gate_up_proj": ("gate_proj", "up_proj"),
            "fused_qkv_a_proj": ("q_a_proj", "kv_a_proj_with_mqa"),
            "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
            "in_proj_ba": ("in_proj_b", "in_proj_a"),
            **(packed_modules or {}),
        }
        for fused, leaves in mapping.items():
            if suffix.endswith("." + fused):
                variants = [suffix[: -len(fused)] + leaf for leaf in leaves]
                break
        matches = [(variant, value) for value in canonical_names if (variant := _suffix(value)) in variants]
        if not matches and mapped_targets:
            matches = [(variant, value) for variant in variants for value in mapped_targets.get(variant, ())]
        # Every fused leaf needs exactly one source projection.
        if len(matches) != len(variants) or {variant for variant, _ in matches} != set(variants):
            return ()
        candidates = [value for _, value in matches]
    return tuple(sorted(set(candidates)))


class ProfileRooflineWorker(Worker):
    """Worker used exclusively by the internal baseline profile collector."""

    _roofline_timing: dict[str, Any] | None
    _roofline_forward_records: list[dict[str, Any]]
    _roofline_annotations: list[dict[str, Any]]
    _roofline_profiler: torch.profiler.profile | None
    _roofline_v2_workload: dict[str, Any]

    @contextmanager
    def _roofline_span(self, kind: str, payload: dict[str, Any]) -> Iterator[None]:
        # Kineto timestamps are Unix nanoseconds minus baseTimeNanoseconds.
        # Record only module/step spans, avoiding per-ATen CPU profiling cost.
        # Encode labels after capture, not in the module's launch-critical path.
        span: dict[str, Any] = {
            "kind": kind,
            "info": payload,
            "tid": threading.get_native_id(),
            "start_ns": time.time_ns(),
        }
        try:
            yield
        finally:
            span["end_ns"] = time.time_ns()
            self._roofline_annotations.append(span)

    def configure_roofline_timing(self, start_decode: int, steps: int, capture_id: str | None = None) -> None:
        self._roofline_timing = {
            "start": start_decode,
            "steps": steps,
            "decode": 0,
            "events": [],
            "tokens": [],
            "capture_id": capture_id,
        }
        self._roofline_forward_records = []
        self._install_roofline_forward_observer()

    def _install_roofline_forward_observer(self) -> None:
        if getattr(self, "_roofline_forward_observer", False):
            return
        if not hasattr(self.model_runner, "_model_forward"):
            self._install_roofline_v2_observer()
            self._roofline_forward_observer = True
            return
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context

        original = self.model_runner._model_forward

        def observed(*args: Any, **kwargs: Any) -> Any:
            context = get_forward_context()
            mode, skip = context.cudagraph_runtime_mode, context.skip_compiled
            template = getattr(self, "_roofline_template_active", False)
            active = getattr(self, "_roofline_active", False)
            timing = getattr(self, "_roofline_timing", None)
            timed = timing and timing["start"] <= timing["decode"] < timing["start"] + timing["steps"]
            if not (active or template or timed):
                return original(*args, **kwargs)
            descriptor = context.batch_descriptor
            info = {
                "mode": mode.name,
                "batch_descriptor": asdict(descriptor) if is_dataclass(descriptor) else str(descriptor),
                "input_tokens": int(kwargs["positions"].shape[-1]),
                "template": template,
            }
            if timed:
                self._roofline_forward_records.append(info)
            if template:
                # Preserve scheduler input, attention metadata and padding.
                # Only this auxiliary invocation bypasses replay/compilation;
                # its kernel times are never used as the performance baseline.
                context.cudagraph_runtime_mode = CUDAGraphMode.NONE
                context.skip_compiled = True
            try:
                if active:
                    with (
                        self._roofline_span("forward", info),
                        self._roofline_span("workload", _native_workload(self.model_runner)),
                    ):
                        return original(*args, **kwargs)
                return original(*args, **kwargs)
            finally:
                context.cudagraph_runtime_mode, context.skip_compiled = mode, skip

        self.model_runner._model_forward = observed
        self._roofline_forward_observer = True

    @contextmanager
    def _observe_v2_forward(self, descriptor: Any) -> Iterator[None]:
        active = getattr(self, "_roofline_active", False)
        timing = getattr(self, "_roofline_timing", None)
        timed = timing and timing["start"] <= timing["decode"] < timing["start"] + timing["steps"]
        info = {
            "mode": descriptor.cg_mode.name,
            "batch_descriptor": {**asdict(descriptor), "cg_mode": descriptor.cg_mode.name},
            "input_tokens": descriptor.num_tokens,
            "template": getattr(self, "_roofline_template_active", False),
        }
        if timed:
            self._roofline_forward_records.append(info)
        if active:
            with (
                self._roofline_span("forward", info),
                self._roofline_span("workload", self._roofline_v2_workload),
            ):
                yield
        else:
            yield

    def _install_roofline_v2_observer(self) -> None:
        """V2 dispatches FULL replay outside set_forward_context/model()."""
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context

        # V1 and V2 expose different dispatch helpers in their runner modules.
        runner: Any = self.model_runner
        runner_module: Any = importlib.import_module(type(runner).__module__)
        manager = getattr(runner, "cudagraph_manager", None)
        if manager is None:
            raise ValueError("V2 graph manager is unavailable after engine initialization")
        dispatch = runner_module.dispatch_cg_and_sync_dp
        forward_context = runner_module.set_forward_context
        fullgraph = manager.run_fullgraph
        prepare_inputs = runner.prepare_inputs
        self._roofline_v2_workload = {}

        def inputs_observed(*args: Any, **kwargs: Any) -> Any:
            batch = prepare_inputs(*args, **kwargs)
            self._roofline_v2_workload = (
                _native_workload(runner, batch) if getattr(self, "_roofline_active", False) else {}
            )
            return batch

        def dispatch_observed(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
            descriptor, across_dp = dispatch(*args, **kwargs)
            self._roofline_v2_descriptor = descriptor
            if getattr(self, "_roofline_template_active", False):
                # Retain the deployment bucket and its padding, but run the
                # auxiliary forward through V2's non-graph metadata path.
                descriptor = replace(descriptor, cg_mode=CUDAGraphMode.NONE)
            return descriptor, across_dp

        @contextmanager
        def context_observed(*args: Any, **kwargs: Any) -> Iterator[None]:
            with forward_context(*args, **kwargs):
                context = get_forward_context()
                if getattr(self, "_roofline_template_active", False):
                    context.skip_compiled = True
                with self._observe_v2_forward(self._roofline_v2_descriptor):
                    yield

        def fullgraph_observed(descriptor: Any) -> Any:
            with self._observe_v2_forward(descriptor):
                return fullgraph(descriptor)

        runner_module.dispatch_cg_and_sync_dp = dispatch_observed
        runner_module.set_forward_context = context_observed
        manager.run_fullgraph = fullgraph_observed
        runner.prepare_inputs = inputs_observed

    def finish_roofline_timing(self) -> dict[str, Any]:
        timing = self._roofline_timing
        assert timing is not None
        self._roofline_timing = None
        torch.cuda.synchronize(self.device)
        events = timing["events"]
        if len(events) != timing["steps"]:
            raise ValueError("Incomplete unprofiled decode timing window")
        return {
            "rank": self.rank,
            "window_time_s": events[1].elapsed_time(events[-1]) * 1e-3,
            "token_count": sum(timing["tokens"][1:-1]),
            "forwards": self._roofline_forward_records,
            "model_runner": type(self.model_runner).__module__,
            "capture_id": timing["capture_id"],
        }

    def configure_roofline_profile(
        self,
        directory: str,
        canonical_names: list[str],
        start_decode: int,
        steps: int,
        profile_rank: int | None = None,
        mode: str = "eager",
        capture_id: str | None = None,
    ) -> dict[str, Any]:
        from vllm.model_executor.layers.linear import LinearBase

        if mode not in ("eager", "graph", "template"):
            raise ValueError(f"Unknown roofline collection mode: {mode}")
        # Every TP rank must take the same auxiliary execution path, even
        # though only the selected rank records a trace and module hooks.
        self._roofline_template_window = (
            {"start": start_decode, "steps": steps, "decode": 0} if mode == "template" else None
        )
        if mode != "eager":
            self._install_roofline_forward_observer()
        if profile_rank is not None and self.rank != profile_rank:
            return {"rank": self.rank, "regions": 0, "unsupported": [], "skipped": True}
        self._roofline_directory = Path(directory)
        self._roofline_directory.mkdir(parents=True, exist_ok=True)
        self._roofline_capture_id = capture_id
        if capture_id:
            seal_capture(self._roofline_directory, self.rank, capture_id, complete=False)
        self._roofline_start = start_decode
        self._roofline_steps = steps
        self._roofline_decode = 0
        self._roofline_profiler = None
        self._roofline_finished = False
        self._roofline_active = False
        self._roofline_hooks = []
        self._roofline_methods = []
        self._roofline_invocation = 0
        self._roofline_unsupported = []
        self._roofline_regions = {}
        self._roofline_annotations = []
        self._roofline_drain = torch.zeros(1, device=self.device)
        model = self.model_runner.get_model()
        packed_modules = getattr(model, "packed_modules_mapping", {})
        mapped_targets = _mapped_target_index(canonical_names, getattr(model, "hf_to_vllm_mapper", None))
        for name, module in model.named_modules():
            is_linear = isinstance(module, LinearBase)
            is_moe = hasattr(module, "w13_weight") and hasattr(module, "w2_weight") and hasattr(module, "quant_method")
            if not is_linear and not is_moe:
                continue
            instance_mapping = packed_modules
            if type(module).__name__ == "MinimaxM3QKVParallelLinearWithIndexer":
                instance_mapping = {
                    **packed_modules,
                    "qkv_proj": ("q_proj", "k_proj", "v_proj", "index_q_proj", "index_k_proj"),
                }
            targets = _targets(
                name, canonical_names, moe=is_moe, packed_modules=instance_mapping, mapped_targets=mapped_targets
            )
            if not targets:
                self._roofline_unsupported.append({"module": name, "reason": "no canonical target mapping"})
                continue
            try:
                source = _source_dtype(module, moe=is_moe)
                if is_moe:
                    k = int(module.hidden_size)
                    n = int(module.intermediate_size_per_partition)
                    experts = int(module.local_num_experts)
                    topk = int(module.top_k)
                else:
                    k = int(getattr(module, "input_size_per_partition", module.input_size))
                    sizes = getattr(module, "output_partition_sizes", None)
                    n = int(sum(sizes) if sizes else getattr(module, "output_size_per_partition", module.output_size))
                    experts = topk = 1
                metadata = dict(
                    name=name,
                    module_names=targets,
                    source_dtype=asdict(source),
                    n=n,
                    k=k,
                    experts=experts,
                    topk=topk,
                    moe=is_moe,
                    quant_method=type(module.quant_method).__name__,
                )
                self._roofline_regions[name] = metadata
            except (ValueError, AttributeError, TypeError) as error:
                self._roofline_unsupported.append({"module": name, "reason": str(error)})
                continue

            if mode == "graph":
                continue

            def before(
                layer: Any, args: tuple[Any, ...], kwargs: dict[str, Any], info: dict[str, Any] = metadata
            ) -> None:
                if not self._roofline_active:
                    return
                tensors = [
                    value for value in (*args, *kwargs.values()) if isinstance(value, torch.Tensor) and value.ndim >= 2
                ]
                if not tensors:
                    return
                m = math.prod(tensors[0].shape[:-1])
                self._roofline_invocation += 1
                context = self._roofline_span(
                    "gemm", {"region": info["name"], "m": m, "invocation": self._roofline_invocation}
                )
                context.__enter__()
                layer.__dict__.setdefault("_roofline_contexts", []).append(context)

            def after(layer: Any, args: tuple[Any, ...], output: Any) -> None:
                contexts = layer.__dict__.get("_roofline_contexts", [])
                if contexts:
                    contexts.pop().__exit__(None, None, None)

            if is_moe:
                # vLLM RoutedExperts deliberately bypasses nn.Module.forward.
                for method_name in ("forward_modular", "forward_monolithic"):
                    original_method: Callable[..., Any] | None = getattr(module, method_name, None)
                    if original_method is None:
                        continue
                    original: Callable[..., Any] = original_method

                    def wrapped(
                        *args: Any,
                        _original: Callable[..., Any] = original,
                        _layer: Any = module,
                        _before: Callable[..., None] = before,
                        _after: Callable[..., None] = after,
                        **kwargs: Any,
                    ) -> Any:
                        _before(_layer, args, kwargs)
                        try:
                            return _original(*args, **kwargs)
                        finally:
                            _after(_layer, args, None)

                    self._roofline_methods.append((module, method_name, original))
                    setattr(module, method_name, wrapped)
            else:
                self._roofline_hooks.append(module.register_forward_pre_hook(before, with_kwargs=True))
                self._roofline_hooks.append(module.register_forward_hook(after, always_call=True))
        (self._roofline_directory / f"rank{self.rank}.mapping.json").write_text(
            json.dumps({"regions": self._roofline_regions, "unsupported": self._roofline_unsupported}, indent=2)
        )
        return {"rank": self.rank, "regions": len(self._roofline_regions), "unsupported": self._roofline_unsupported}

    def execute_model(self, scheduler_output: Any) -> Any:
        template = getattr(self, "_roofline_template_window", None)
        if template is not None:
            counts = list(scheduler_output.num_scheduled_tokens.values())
            if counts and all(value == 1 for value in counts):
                template["decode"] += 1
            self._roofline_template_active = (
                template["start"] <= template["decode"] < (template["start"] + template["steps"])
            )
        streams = []
        try:
            if getattr(self, "_roofline_template_active", False):
                # The deployment graph is already measured. Serialize only
                # the auxiliary shared-expert branch for module provenance.
                for module in self.model_runner.get_model().modules():
                    cls = type(module)
                    if cls.__name__ == "SharedExperts" and cls.__module__.endswith("fused_moe.runner.shared_experts"):
                        streams.append((module, module._stream))
                        module._stream = None
            return self._execute_roofline_model(scheduler_output)
        finally:
            for module, stream in streams:
                module._stream = stream

    def _execute_roofline_model(self, scheduler_output: Any) -> Any:
        timing = getattr(self, "_roofline_timing", None)
        if timing is not None:
            counts = list(scheduler_output.num_scheduled_tokens.values())
            if counts and all(value == 1 for value in counts):
                timing["decode"] += 1
                if timing["start"] <= timing["decode"] < timing["start"] + timing["steps"]:
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                    timing["events"].append(event)
                    timing["tokens"].append(sum(counts))
        if not hasattr(self, "_roofline_decode") or self._roofline_finished:
            return super().execute_model(scheduler_output)
        counts = list(scheduler_output.num_scheduled_tokens.values())
        decode = bool(counts) and all(value == 1 for value in counts)
        if decode:
            self._roofline_decode += 1
        if decode and self._roofline_decode == self._roofline_start:
            self._roofline_profiler = torch.profiler.profile(
                # Retain host correlation records for ROCtracer graph capture.
                # CUDA-only capture has failed during processActivities on ROCm.
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                # Hooks already record actual M/N/K. Avoid profiler tensor
                # retention and the much larger record_shapes overhead.
                record_shapes=False,
            )
            self._roofline_profiler.__enter__()
            self._roofline_active = True
        if self._roofline_active:
            info = {"step": self._roofline_decode, "tokens": sum(counts), "decode": decode}
            with self._roofline_span("step", info):
                result = super().execute_model(scheduler_output)
            if self._roofline_decode >= self._roofline_start + self._roofline_steps - 1:
                self._roofline_active = False
                # Older ROCtracer tracks flush completion using ordinary
                # kernel launch correlations, but does not advance that
                # watermark for hipGraphLaunch. Drain all streams and launch
                # one ordinary kernel after the final replay, outside every
                # annotated step. It is excluded from the measured window.
                torch.cuda.synchronize(self.device)
                self._roofline_drain.add_(1)
                torch.cuda.synchronize(self.device)
                profiler = self._roofline_profiler
                assert profiler is not None
                profiler.__exit__(None, None, None)
                path = self._roofline_directory / f"rank{self.rank}.trace.json"
                profiler.export_chrome_trace(str(path))
                annotations = [
                    {
                        "name": _annotation(span["kind"], span["info"]),
                        **{k: v for k, v in span.items() if k not in ("kind", "info")},
                    }
                    for span in self._roofline_annotations
                ]
                (self._roofline_directory / f"rank{self.rank}.annotations.json").write_text(json.dumps(annotations))
                self._roofline_finished = True
                for hook in self._roofline_hooks:
                    hook.remove()
                for module, name, original in self._roofline_methods:
                    setattr(module, name, original)
                (self._roofline_directory / f"rank{self.rank}.mapping.json").write_text(
                    json.dumps(
                        {
                            "regions": self._roofline_regions,
                            "unsupported": self._roofline_unsupported,
                        },
                        indent=2,
                    )
                )
                if self._roofline_capture_id:
                    seal_capture(self._roofline_directory, self.rank, self._roofline_capture_id, complete=True)
            return result
        return super().execute_model(scheduler_output)
