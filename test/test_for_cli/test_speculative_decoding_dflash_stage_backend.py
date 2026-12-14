#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The DFlash-family train backend (``stage_backend.py``) end to end, without Docker or GPUs.
``run_stage`` runs for real against a scripted ``docker`` CLI whose training container simulates TorchSpec + sitecustomize."""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from quark.experimental.speculative_decoding.config import DFLASH_STAGE_NAME
from quark.experimental.speculative_decoding.dflash_family import (
    checkpoints,
    docker_ops,
    lineage,
    orchestrator,
    pins,
    settings,
    setup_env,
    stage_backend,
    train_config,
    training,
    watchdog,
)
from quark.experimental.speculative_decoding.dflash_family.docker_ops import CommandResult, RunIdentity
from quark.experimental.speculative_decoding.run import load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
SITECUSTOMIZE = (
    REPO_ROOT / "examples" / "experimental" / "speculative_decoding" / "dflash_family" / "common" / "python"
) / "sitecustomize.py"
USER = "tester"

_QWEN3_4B_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "max_position_embeddings": 40960,
    "max_window_layers": 36,
    "model_type": "qwen3",
    "num_attention_heads": 32,
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 1000000,
    "sliding_window": None,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 151936,
}
_LAYER_TENSORS = (
    "input_layernorm.weight",
    "mlp.down_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "post_attention_layernorm.weight",
    "self_attn.k_norm.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
)


# --------------------------------------------------------------------------- the simulated training container


class _Stream:
    """``docker logs -f`` output: chunks are fed from the test thread and read by the LogFollower thread."""

    def __init__(self) -> None:
        self._chunks: queue.Queue[bytes] = queue.Queue()
        self._eof = False

    def feed(self, data: bytes) -> None:
        self._chunks.put(data)

    def close(self) -> None:
        self._chunks.put(b"")

    def read1(self, size: int = -1) -> bytes:
        if self._eof:
            return b""
        chunk = self._chunks.get(timeout=30)
        self._eof = chunk == b""
        return chunk

    def wait_drained(self, timeout: float = 5.0) -> None:
        """Until the follower thread took every chunk (then a moment for its write to land)."""
        deadline = time.monotonic() + timeout
        while not self._chunks.empty() and time.monotonic() < deadline:
            time.sleep(0.001)
        time.sleep(0.005)


class _Proc:
    def __init__(self, stream: _Stream, sim: TrainSim) -> None:
        self.stdout = stream
        self.sim = sim

    def poll(self) -> int | None:
        return None if self.sim.running else self.sim.exit_code

    def wait(self, timeout: float | None = None) -> int:
        return self.sim.exit_code

    def terminate(self) -> None:
        self.sim.detach(self.stdout)


def _fingerprint(stage: Path, step: int) -> dict[str, str]:
    digest = hashlib.sha256(f"{stage.parent.parent.name}/{stage.name}/{step}".encode()).hexdigest()
    return {"model_sha256": f"m{digest}", "fp32_master_sha256": f"f{digest}"}


def _make_iter(root: Path, iteration: int, *, global_step: int, model_only: bool = False) -> Path:
    directory = root / checkpoints.iteration_dir_name(iteration)
    for sub in checkpoints.DCP_SUBDIRS:
        if model_only and sub == "optimizer":
            continue
        (directory / sub).mkdir(parents=True, exist_ok=True)
        (directory / sub / ".metadata").write_bytes(f"meta-{sub}-{iteration}".encode())
        (directory / sub / "__0_0.distcp").write_bytes(f"shard-{sub}-{global_step}".encode() * 8)
    (directory / "rng.pt").write_bytes(b"rng")
    (directory / "meta.json").write_text(json.dumps({"iteration": iteration, "global_step": global_step}))
    return directory


class TrainSim:
    """TorchSpec 076a738 + the Quark sitecustomize as seen from the host, advanced one save interval at a time.
    Knobs inject faults: ``flat_loss``, ``zero_l1``, ``nan_at``, ``crash_at``, ``quit_at``, ``kill_in_presave``,
    ``bad_fingerprint``, ``skip_at``, ``bad_lr`` and ``emit_at`` (``{step: line}`` printed while that step trains).
    ``dflash2_components`` (default true) simulates the Quark observable that logs DFlash2's CE/L1 terms."""

    def __init__(self, docker: FakeDocker, argv: Sequence[str], name: str, container_id: str, knobs: Mapping[str, Any]):
        self.docker, self.name, self.id, self.knobs = docker, name, container_id, dict(knobs)
        self.env = dict(argv[i + 1].split("=", 1) for i, item in enumerate(argv) if item == "-e")
        self.labels = dict(argv[i + 1].split("=", 1) for i, item in enumerate(argv) if item == "--label")
        self.cfg = yaml.safe_load(Path(argv[list(argv).index("--config") + 1]).read_text())
        train = self.cfg["training"]
        self.stage = Path(self.cfg["output_dir"]).parent
        self.ckpts = Path(self.cfg["output_dir"]) / "checkpoints"
        self.metrics = Path(self.env["QSD_METRICS_JSONL"])
        self.events = Path(self.env["QSD_EVENTS_JSONL"])
        self.steps, self.interval = int(train["num_train_steps"]), int(train["save_interval"])
        self.world = int(train["training_num_gpus_per_node"])
        self.gbs = int(train["micro_batch_size"]) * int(train["draft_accumulation_steps"]) * self.world
        self.method = self.labels["qsd.method"]  # the YAML pins both methods' keys
        self.kind = "resume" if train["load_path"] else "fresh"
        self.lines: list[bytes] = []
        self.sinks: list[_Stream] = []
        self.running, self.exit_code, self.step, self.adam = True, 0, 0, 0
        self.sim_steps_at_rm: list[tuple[str, int]] = []
        self._start(train)

    # ---- output

    def emit(self, line: str) -> None:
        data = (line + "\n").encode()
        self.lines.append(data)
        for sink in self.sinks:
            sink.feed(data)

    def event(self, **payload: Any) -> None:
        self.events.parent.mkdir(parents=True, exist_ok=True)
        with self.events.open("a") as handle:
            handle.write(json.dumps({"time": time.time(), **payload}) + "\n")

    def attach(self) -> _Stream:
        stream = _Stream()
        for data in self.lines:
            stream.feed(data)
        if self.running:
            self.sinks.append(stream)
        else:
            stream.close()
        return stream

    def detach(self, stream: _Stream) -> None:
        if stream in self.sinks:
            self.sinks.remove(stream)
        stream.close()

    def finish(self, code: int) -> None:
        if not self.running:
            return
        self.running, self.exit_code = False, code
        for sink in list(self.sinks):
            self.detach(sink)

    # ---- the run

    def _start(self, train: Mapping[str, Any]) -> None:
        digest = checkpoints.file_sha256(SITECUSTOMIZE)
        for rank in range(self.world):
            self.emit(
                f"(TrainerActor pid={100 + rank}) [qsd] adamw-patch armed (torchspec 076a738 sources verified) "
                f"sitecustomize_sha256={digest}"
            )
            self.event(event="adamw-patch", status="armed", rank=rank, sitecustomize_sha256=digest)
        self.emit(f"[qsd] metrics-tee armed -> {self.metrics}")
        self.emit("(TrainerActor pid=100) [qsd] adam-step observable armed")
        self.emit("(pid=4881) [qsd] flex-dynamic armed (flex_attention compiled with dynamic=True)")
        self.emit("(raylet) [qsd] ray-amd-visible-devices armed (CUDA_VISIBLE_DEVICES selects Ray's GPUs)")
        self.emit(
            "(TrainerActor pid=100) [qsd] pinned-h2d armed (prefetched batches pinned before the host-to-device copy)"
        )
        self.emit(
            "(TrainerActor pid=100) [qsd] nonfinite-guard armed (non-finite target hidden states neutralize their sample)"
        )
        if self._components_observable():
            self.emit("(TrainerActor pid=100) [qsd] dflash2-components armed (train/ce_loss and train/l1_loss pooled)")
        steps_per_epoch = 125
        load_path = train["load_path"]
        if self.kind == "resume":
            iteration = checkpoints.read_tracker(load_path)
            assert iteration is not None
            target = Path(load_path) / checkpoints.iteration_dir_name(iteration)
            resumed = checkpoints.inspect_checkpoint(target).global_step or 0
            for rank in range(self.world):
                self.emit(f"(TrainerActor pid={100 + rank}) INFO Loaded model from {target}/model")
                self.emit(f"(TrainerActor pid={100 + rank}) INFO Restored fp32 master params from checkpoint")
                self.emit(f"(TrainerActor pid={100 + rank}) INFO Loaded optimizer from {target}/optimizer")
                self.emit(f"(TrainerActor pid={100 + rank}) INFO Loaded LR scheduler from {target}/lr_scheduler")
                self.emit(
                    f"(TrainerActor pid={100 + rank}) [qsd] adamw-restore ok n_states=62 step={resumed} rank={rank}"
                )
                self.event(event="adamw-restore", status="ok", rank=rank)
            loaded = _fingerprint(self.stage, resumed)
            if self.knobs.get("bad_fingerprint"):
                loaded = _fingerprint(self.stage, resumed + 999)
            self.event(
                event="fingerprint",
                tag="after-load",
                rank=0,
                global_step=resumed,
                adam_states=62,
                lr=1.0e-3 if self.knobs.get("bad_lr") else 6.0e-4,
                scheduler_last_epoch=resumed,
                **loaded,
            )
            skipped = (resumed % steps_per_epoch) * self.gbs
            self.emit(
                f"INFO Starting: num_steps={self.steps}, num_epochs=1, steps_per_epoch={steps_per_epoch}, "
                f"global_batch_size={self.gbs}, accumulation_steps=1"
            )
            self.emit(f"INFO Resuming from step {resumed} (epoch 1)")
            self.emit(f"INFO Prepared dataset (2000 samples, seed 7+0, length group 32, skipped {skipped})")
            self.step = self.adam = resumed
        else:
            self.emit(
                f"INFO Starting: num_steps={self.steps}, num_epochs=1, steps_per_epoch={steps_per_epoch}, "
                f"global_batch_size={self.gbs}, accumulation_steps=1"
            )
            self.emit("INFO Prepared dataset (2000 samples, seed 7+0, length group 32)")

    def _components_observable(self) -> bool:
        return self.env.get("QSD_DFLASH2_COMPONENTS") == "1" and bool(self.knobs.get("dflash2_components", True))

    def _record(self, step: int) -> dict[str, Any]:
        flat = self.knobs.get("flat_loss")
        ce = 6.0 if flat else 2.0 + 8.0 * math.exp(-step / 40)
        l1 = 0.0 if self.knobs.get("zero_l1") else 1.0 if flat else 0.2 + 1.8 * math.exp(-step / 60)
        if self.knobs.get("skip_at") != step:
            self.adam += 1
        record: dict[str, Any] = {
            "_timestamp": time.time(),
            "_step": None,
            "_pid": 1,
            "train/global_step": step,
            "train/step": step,
            "train/avg_loss": ce,
            "train/grad_norm": 1.5,
            "train/lr": 6.0e-4,
            "qsd/adam_step": float(self.adam),
            "qsd/optimizer_skipped": 0.0,
            "perf/train_capacity": 30.0,
            "perf/infer_capacity": 300.0,
        }
        if self.method == "dspark":
            record.update({"train/ce_loss": ce, "train/l1_loss": l1, "train/confidence_loss": 0.5})
        else:
            record["train/selector_loss"] = 4.0 if flat else 1.0 + 3.0 * math.exp(-step / 50)
            if self._components_observable():
                record.update({"train/ce_loss": ce, "train/l1_loss": l1})
        if self.knobs.get("nan_at") == step:
            record["train/avg_loss"] = float("nan")
        return record

    def advance(self) -> None:
        """Run up to and including the next checkpoint save (or the end)."""
        if not self.running:
            return
        stop = min(self.steps, (self.step // self.interval + 1) * self.interval)
        with self.metrics.open("a") as handle:
            for step in range(self.step + 1, stop + 1):
                if self.knobs.get("crash_at") == step:
                    self.emit("Memory access fault by GPU node-6 (Agent handle: 0x1) on address 0x7. Reason: Unknown.")
                    self.finish(134)
                    return
                if self.knobs.get("quit_at") == step:
                    # A crash no watched pattern names (a plain traceback, an RCCL timeout): exit code 1.
                    self.emit("Traceback (most recent call last):")
                    self.emit("KeyError: 'sample_pool'")
                    self.finish(1)
                    return
                handle.write(json.dumps(self._record(step)) + "\n")
                self.emit(f"[2026-10-14 15:00:00,000] loop.py:45 INFO TRAIN_STEP step={step} loss=1.0")
                if step in (self.knobs.get("emit_at") or {}):
                    self.emit(self.knobs["emit_at"][step])
        self.step = stop
        if self.knobs.get("kill_in_presave") == stop:
            partial = self.ckpts / checkpoints.iteration_dir_name(stop + 1) / "model"
            partial.mkdir(parents=True)
            (partial / "__0_0.distcp").write_bytes(b"half")
            self.finish(137)
            return
        self.emit(f"INFO Step {stop} eval: loss=1.0, acc=0.5, sim_acc_len=1.5")
        with self.metrics.open("a") as handle:
            handle.write(json.dumps({"_timestamp": time.time(), "eval/avg_loss": 1.0, "eval/step": stop}) + "\n")
        final = stop == self.steps and stop % self.interval != 0
        self.emit(f"INFO Saving {'final ' if final else ''}checkpoint at step {stop}...")
        _make_iter(self.ckpts, stop + 1, global_step=stop)
        (self.ckpts / checkpoints.TRACKER_FILE).write_text(str(stop + 1))
        # TorchSpec's unary "best": always the first save here, so picking it would be visible.
        if not (self.ckpts / "best_checkpointed_iteration.txt").exists():
            (self.ckpts / "best_checkpointed_iteration.txt").write_text(str(stop + 1))
        fingerprint = _fingerprint(self.stage, stop)
        self.event(
            event="fingerprint",
            tag=f"after-save step={stop}",
            rank=0,
            global_step=stop,
            adam_states=62,
            lr=6.0e-4,
            scheduler_last_epoch=stop,
            **fingerprint,
        )
        self.emit(
            f"(TrainerActor pid=100) INFO Saved checkpoint to {self.ckpts}/{checkpoints.iteration_dir_name(stop + 1)}"
        )
        if self.step >= self.steps:
            self.emit(f"INFO Training completed: {self.steps} steps in 99.0s | avg inference=1.0 entries/s")
            self.finish(0)


class FakeDocker:
    """The ``docker`` CLI as the backend uses it; training containers are :class:`TrainSim`."""

    def __init__(self, knobs: Sequence[Mapping[str, Any]] = ()) -> None:
        self.calls: list[list[str]] = []
        self.knobs = list(knobs)
        self.sims: dict[str, TrainSim] = {}
        self.removed: list[tuple[str, int | None]] = []
        self.rm_containers: list[str] = []

    def _find(self, ref: str) -> TrainSim | None:
        return next((sim for sim in self.sims.values() if ref in (sim.name, sim.id)), None)

    def __call__(self, argv: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        args = [str(a) for a in argv]
        self.calls.append(args)
        ok = CommandResult(tuple(args), 0, "")
        if args[:3] == ["docker", "image", "inspect"]:
            return CommandResult(tuple(args), 0, json.dumps(["PATH=/usr/bin", "PYTHONPATH=/opt/amd_smi"]))
        if args[:2] == ["docker", "inspect"]:
            sim = self._find(args[-1])
            if sim is None:
                return CommandResult(tuple(args), 1, "", f"Error: No such object: {args[-1]}")
            sim.advance()
            for sink in list(sim.sinks):
                sink.wait_drained()  # the LogFollower thread copies what the container just printed
            payload = {
                "Id": sim.id,
                "Name": f"/{sim.name}",
                "Config": {"Labels": sim.labels, "Image": "img"},
                "State": {
                    "Running": sim.running,
                    "Status": "running" if sim.running else "exited",
                    "ExitCode": sim.exit_code,
                },
            }
            return CommandResult(tuple(args), 0, json.dumps([payload]))
        if args[:2] == ["docker", "ps"]:
            filters = [args[i + 1].removeprefix("label=").split("=", 1) for i, a in enumerate(args) if a == "--filter"]
            ids = [
                sim.id
                for sim in self.sims.values()
                if (sim.running or "-a" in args) and all(sim.labels.get(k) == v for k, v in filters)
            ]
            return CommandResult(tuple(args), 0, "\n".join(ids) + ("\n" if ids else ""))
        if args[:2] == ["docker", "run"]:
            if "--entrypoint" in args and args[args.index("--entrypoint") + 1] == "rm":
                target = Path(args[-1])
                running = [sim.step for sim in self.sims.values() if sim.running]
                self.removed.append((str(target), running[0] if running else None))
                shutil.rmtree(target)
                return ok
            if "torchspec.train_entry" in args:
                name = args[args.index("--name") + 1]
                container_id = hashlib.sha256(f"{name}-{len(self.sims)}".encode()).hexdigest()
                self.sims[container_id] = TrainSim(
                    self, args, name, container_id, self.knobs.pop(0) if self.knobs else {}
                )
                return CommandResult(tuple(args), 0, container_id + "\n")
            return ok
        if args[:2] == ["docker", "wait"]:
            sim = self._find(args[-1])
            while sim is not None and sim.running:
                sim.advance()
            return CommandResult(tuple(args), 0, f"{0 if sim is None else sim.exit_code}\n")
        if args[:2] in (["docker", "stop"], ["docker", "kill"]):
            sim = self._find(args[-1])
            if sim is not None:
                sim.finish(143 if args[1] == "stop" else 137)
            return ok
        if args[:3] == ["docker", "rm", "-f"]:
            self.rm_containers.append(args[-1])
            sim = self._find(args[-1])
            if sim is not None:
                del self.sims[sim.id]
            return ok
        if args[:2] == ["docker", "logs"]:
            sim = self._find(args[-1])
            return CommandResult(tuple(args), 0, b"".join(sim.lines).decode() if sim else "")
        return ok

    def popen(self, argv: Sequence[str], **kwargs: Any) -> _Proc:
        sim = self._find(str(argv[-1]))
        assert sim is not None, argv
        return _Proc(sim.attach(), sim)

    def train_runs(self) -> list[list[str]]:
        return [c for c in self.calls if c[:2] == ["docker", "run"] and "torchspec.train_entry" in c]

    def tool_runs(self) -> list[list[str]]:
        return [
            c
            for c in self.calls
            if c[:2] == ["docker", "run"] and "--entrypoint" in c and c[c.index("--entrypoint") + 1] == "rm"
        ]


# --------------------------------------------------------------------------- fixtures


def _write_snapshot(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    weights = {
        f"model.layers.{i}.{name}": "model-00001-of-00003.safetensors" for i in range(36) for name in _LAYER_TENSORS
    }
    weights["model.embed_tokens.weight"] = "model-00001-of-00003.safetensors"
    weights["model.norm.weight"] = "model-00003-of-00003.safetensors"
    (root / "config.json").write_text(json.dumps(_QWEN3_4B_CONFIG))
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weights}))
    added = {str(i): {"content": f"<special_{i}>", "special": True} for i in range(151643, 151669)}
    (root / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": added}))
    (root / "vocab.json").write_text(json.dumps({"!": 0, "a": 151642}))


@pytest.fixture(autouse=True)
def _no_host_gpu_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake containers own no real GPU, so the watchdog must not read the host's KFD/DRM state."""
    monkeypatch.setattr(watchdog, "docker_gpu_probe", lambda *args, **kwargs: lambda: [])


def _resolve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *overrides: str, method: str = "dflash2") -> Any:
    model = tmp_path / "models" / "Qwen3-4B"
    if not (model / "config.json").is_file():
        _write_snapshot(model)
    monkeypatch.setenv(pins.CACHE_DIR_ENV, str(tmp_path / "cache"))
    monkeypatch.delenv("QUARK_EAGLE3_CACHE", raising=False)
    cfg = load_config(
        f"recipes/{method}_qwen3_4b.yaml",
        [
            f"model.target_model_path={model}",
            f"training.output_dir={tmp_path / 'run'}",
            # One epoch over 16000 rows at GBS 128 is 125 steps (the simulated container's epoch).
            "data.pool_size=16000",
            "training.n_epoch=1",
            *overrides,
        ],
    )
    return settings.resolve(cfg)


def _lineage_arg(tmp_path: Path, lineage_id: str, method: str = "dflash2") -> str:
    """``execution.run_dir`` is the path of the lineage directory."""
    return f"execution.run_dir={tmp_path / 'run' / method / 'lineages' / lineage_id}"


def _context(tmp_path: Path, resolved: Any, *, run_id: str = "run-a") -> orchestrator.RunContext:
    final = resolved.paths.data_dir / "final"
    final.mkdir(parents=True, exist_ok=True)
    rows = resolved.stage.train_rows
    train, dev = final / f"train_p{rows}_abcdef012345.parquet", final / "dev_abcdef012345.parquet"
    train.write_bytes(f"train rows {rows}".encode())
    dev.write_bytes(b"dev rows")
    torchspec = tmp_path / "TorchSpec"
    (torchspec / "torchspec").mkdir(parents=True, exist_ok=True)
    (torchspec / "torchspec" / "train_entry.py").write_text("")
    data = orchestrator.DataArtifacts(
        manifest=final / "data_manifest.json",
        manifest_sha256="9" * 64,
        train_parquet=train,
        train_sha256=checkpoints.file_sha256(train),
        train_rows=rows,
        dev_parquet=dev,
        dev_sha256=checkpoints.file_sha256(dev),
        dev_rows=512,
    )
    setup = {
        "schema": setup_env.SETUP_SCHEMA,
        "base_image": {"image_id": "sha256:base"},
        "derived_image": {"image_id": "sha256:derived", "tag": "quark-specdec-dflash-rocm:0123456789abcdef"},
        "torchspec": {"path": str(torchspec), "commit": pins.TORCHSPEC_COMMIT, "clean": True},
        "model": {"name": "Qwen3-4B", "path": str(resolved.paths.base_model_dir)},
    }
    return orchestrator.RunContext(
        resolved=resolved,
        identity=RunIdentity(USER, resolved.method, f"{resolved.method}-{run_id}"),
        runtime=None,  # type: ignore[arg-type]
        train_backend=None,  # type: ignore[arg-type]
        setup=setup,
        assets=setup_env.find_assets(),
        report={},
        lineage_id=resolved.lineage.lineage_id,
        data=data,
    )


@pytest.fixture(autouse=True)
def _host(monkeypatch: pytest.MonkeyPatch) -> None:
    """No host facts leak in: render GID, Ray CPUs and the KFD GPU-load probe are fixed."""
    monkeypatch.setattr(training, "host_render_gid", lambda: 993)
    monkeypatch.setattr(training, "ray_cpu_budget", lambda cap=64: 64)
    monkeypatch.setattr(watchdog, "docker_gpu_probe", lambda identity, gpus, runner=None: lambda: [])


def _backend(docker: FakeDocker, **kwargs: Any) -> stage_backend.TorchSpecStageBackend:
    return stage_backend.TorchSpecStageBackend(
        runner=docker,
        popen=docker.popen,
        poll_interval_s=0.001,
        watchdog_config=watchdog.WatchdogConfig(min_free_bytes=0),
        **kwargs,
    )


def _stage(outcome: orchestrator.TrainOutcome) -> dict[str, Any]:
    return lineage.load_stage(outcome.stage_dir)


# =========================================================================== a new lineage


def test_a_run_trains_a_new_lineage_verifies_retains_and_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    ctx = _context(tmp_path, resolved)
    docker = FakeDocker()
    outcome = _backend(docker).run_stage(ctx)

    stage_dir = outcome.stage_dir
    assert stage_dir.parent.parent.parent == resolved.paths.lineages_dir and stage_dir.name == DFLASH_STAGE_NAME
    stage = _stage(outcome)
    assert stage["status"] == "completed" and stage["final_iteration"] == 126 == stage["selected_iteration"]
    assert stage["budget"]["n_epoch"] == 1 and stage["budget"]["num_train_steps"] == 125
    # The export candidate is the stage-final tracker target, never TorchSpec's unary "best" (iter 16 here).
    assert (stage_dir / "train" / "checkpoints" / "best_checkpointed_iteration.txt").read_text() == "16"
    assert outcome.final_checkpoint == stage_dir / "train" / "checkpoints" / "iter_0000126"
    # One hash convention: what stage.json records is what the outcome reports.
    assert stage["final_checkpoint"]["sha256"] == outcome.checkpoint_sha256
    assert (
        outcome.checkpoint_sha256
        == checkpoints.tree_sha256(outcome.final_checkpoint)
        == lineage.tree_sha256(outcome.final_checkpoint)
    )
    assert stage["final_checkpoint"]["model_sha256"] == checkpoints.model_sha256(outcome.final_checkpoint)
    assert outcome.draft_config_sha256 == checkpoints.file_sha256(stage_dir / "draft_config.json")
    assert outcome.aux_layers == (1, 9, 17, 25, 33)

    verdict = json.loads((stage_dir / stage_backend.TRAIN_VERDICT_FILE).read_text())
    assert verdict["verdict"] == "pass" and verdict["logged_steps"] == 125, verdict["failures"]
    assert verdict["criteria"]["loss_decrease"]["ratio"] <= 0.8
    assert verdict["criteria"]["no_silent_skips"]["adam_step_final"] == 125.0
    assert stage["train_verdict"]["verdict"] == "pass" and outcome.details["train_verdict"]["verdict"] == "pass"
    assert outcome.details["selection"].startswith("stage-final")
    assert outcome.details["throughput"]["topology"] == {"extractors": 4, "trainers": 4}
    assert stage["throughput"]["measured_steps"] > 0

    # Retention ran after every checkpoint and at the end: the planned candidates are model-only,
    # the two newest complete checkpoints stay full, everything else is gone -- via a labelled tool container.
    states = {s.iteration: s for s in checkpoints.list_checkpoints(stage_dir / "train" / "checkpoints")}
    assert stage["retention"]["candidates"] == [31, 61, 91, 126]
    assert set(states) == {31, 61, 91, 121, 126}
    assert states[126].complete and states[121].complete
    assert all(states[i].model_only for i in (31, 61, 91))
    tool = docker.tool_runs()
    assert tool and all("--network=none" in run and "--rm" in run for run in tool)
    assert all(run[run.index("--name") + 1] == ctx.identity.container_name("tool-retention") for run in tool)
    assert any(target.endswith("iter_0000016") and step is not None for target, step in docker.removed)
    audit = [json.loads(line) for line in (stage_dir / "logs" / "retention.jsonl").read_text().splitlines()]
    assert {entry["iteration"] for entry in audit if entry["action"] == "delete"} >= {16, 46, 76, 106}

    # The training container carries the stage in its labels (re-attach) and the bring-up env.
    (run,) = docker.train_runs()
    labels = dict(run[i + 1].split("=", 1) for i, a in enumerate(run) if a == "--label")
    assert labels[training.LABEL_STAGE_DIR] == str(stage_dir) and "qsd.profile" not in labels
    assert labels[training.LABEL_LINEAGE] == outcome.lineage_id and labels[training.LABEL_ATTEMPT] == "1"
    env = dict(run[i + 1].split("=", 1) for i, a in enumerate(run) if a == "-e")
    assert env["QSD_FLEX_DYNAMIC"] == "1" and env["QSD_RAY_AMD_USE_CUDA_VISIBLE_DEVICES"] == "1"
    rendered = yaml.safe_load((stage_dir / "torchspec.yaml").read_text())
    assert rendered["training"]["continual_training"] is False and rendered["training"]["load_path"] is None
    assert rendered["model"]["initial_draft_model_path"] is None

    located = _backend(docker).locate_stage(
        orchestrator.RunContext(**{**ctx.__dict__, "lineage_id": outcome.lineage_id})
    )
    assert (
        located.final_checkpoint == outcome.final_checkpoint and located.checkpoint_sha256 == outcome.checkpoint_sha256
    )


def test_locate_accepts_a_pruned_stage_final_but_refuses_changed_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    ctx = _context(tmp_path, resolved)
    docker = FakeDocker()
    outcome = _backend(docker).run_stage(ctx)
    located_ctx = orchestrator.RunContext(**{**ctx.__dict__, "lineage_id": outcome.lineage_id})
    shutil.rmtree(outcome.final_checkpoint / "optimizer")  # what retention does to a model-only checkpoint
    located = _backend(docker).locate_stage(located_ctx)
    assert located.checkpoint_sha256 == outcome.checkpoint_sha256 and located.details["model_only"] is True
    (outcome.final_checkpoint / "model" / "__0_0.distcp").write_bytes(b"tampered")
    with pytest.raises(orchestrator.OrchestratorError, match="weights .* changed"):
        _backend(docker).locate_stage(located_ctx)


def test_a_flat_loss_is_reported_but_never_fails_the_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    docker = FakeDocker([{"flat_loss": True}])
    outcome = _backend(docker).run_stage(_context(tmp_path, resolved))
    verdict = outcome.details["train_verdict"]
    assert verdict["verdict"] == "pass" and verdict["failures"] == []
    # loss_decrease is a reported criterion, not an enforced one.
    assert "loss_decrease" not in verdict["enforced"]
    assert verdict["criteria"]["loss_decrease"]["ok"] is False and verdict["criteria"]["loss_decrease"]["ratio"] == 1.0
    assert _stage(outcome)["train_verdict"]["verdict"] == "pass"


def test_a_run_that_fails_its_criteria_stops_before_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    ctx = _context(tmp_path, resolved)
    docker = FakeDocker([{"zero_l1": True}])
    with pytest.raises(orchestrator.OrchestratorError, match="failed its training criteria") as raised:
        _backend(docker).run_stage(ctx)
    assert raised.value.train_verdict["verdict"] == "fail"
    assert any(failure.startswith("l1_observable_nonzero") for failure in raised.value.train_verdict["failures"])
    (stage_dir,) = resolved.paths.lineages_dir.glob("*/stages/main")
    stage = lineage.load_stage(stage_dir)
    assert stage["status"] == "completed" and stage["train_verdict"]["verdict"] == "fail"
    assert json.loads((stage_dir / "train_verdict.json").read_text())["verdict"] == "fail"
    # Neither export nor eval can locate a stage whose verdict failed.
    with pytest.raises(orchestrator.OrchestratorError, match="failed its training criteria"):
        _backend(docker).locate_stage(
            orchestrator.RunContext(**{**ctx.__dict__, "lineage_id": stage_dir.parents[1].name})
        )


def test_n_epoch_sets_the_length_of_the_run_and_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch, "training.n_epoch=2")
    docker = FakeDocker()
    outcome = _backend(docker).run_stage(_context(tmp_path, resolved))
    stage = _stage(outcome)
    assert stage["budget"] == {
        "n_epoch": 2,
        "train_rows": 16000,
        "steps_per_epoch": 125,
        "cumulative_sample_passes": 32000,
        "global_batch_size": 128,
        "num_train_steps": 250,
        "warmup_ratio": 0.04,
    }
    assert stage["status"] == "completed" and stage["final_iteration"] == 251
    rendered = yaml.safe_load((outcome.stage_dir / "torchspec.yaml").read_text())
    assert rendered["training"]["num_train_steps"] == rendered["training"]["lr_total_steps"] == 250
    assert rendered["training"]["num_epochs"] == 2 and rendered["training"]["continual_training"] is False
    assert outcome.details["num_train_steps"] == 250 and outcome.details["train_verdict"]["logged_steps"] == 250
    assert stage["identity"]["num_train_steps"] == 250 and stage["identity"]["train_rows"] == 16000


def test_dflash2_without_an_l1_observable_fails_and_never_falls_back_to_ce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = _resolve(tmp_path, monkeypatch, method="dflash2")
    # The DFlash2 launch arms the Quark observable; a container where it did not arm fails its attempt check.
    docker = FakeDocker([{"dflash2_components": False}])
    with pytest.raises(orchestrator.OrchestratorError, match=r"dflash2-components armed"):
        _backend(docker).run_stage(_context(tmp_path, resolved))
    (train,) = docker.train_runs()
    assert "QSD_DFLASH2_COMPONENTS=1" in train
    rendered = yaml.safe_load(next(resolved.paths.lineages_dir.glob("*/stages/main/torchspec.yaml")).read_text())
    assert rendered["training"]["dflash_l1_loss_alpha"] == 0.45  # the L1 objective was trained, not dropped
    # Judged on the keys TorchSpec 076a738 alone logs, the stage fails on the missing terms -- never on pure CE.
    records = [
        {
            "train/global_step": step,
            "train/avg_loss": 10.0 - step * 0.05,
            "train/selector_loss": 6.0 - step * 0.03,
            "train/grad_norm": 1.0,
            "qsd/adam_step": float(step),
        }
        for step in range(1, 126)
    ]
    alphas = stage_backend.loss_alphas(resolved)
    verdict = stage_backend.evaluate_training(records, method="dflash2", alphas=alphas)
    assert verdict["verdict"] == "fail"
    assert "never replaced by pure CE" in verdict["criteria"]["components"]["note"]
    assert verdict["criteria"]["components"]["missing_steps"] == {"ce_loss": 125, "l1_loss": 125}
    assert {name.split(":")[0] for name in verdict["failures"]} == {"components", "l1_observable_nonzero"}


def _torchspec_dflash2_record(step: int, *, l1: float | None) -> dict[str, Any]:
    """One ``wandb.log`` payload of a DFlash2 TorchSpec 076a738 trainer with the Quark observable (tee'd)."""
    ce = 2.0 + 8.0 * math.exp(-step / 40)
    record: dict[str, Any] = {
        "_timestamp": 1_000.0 + step,
        "_step": None,
        "_pid": 4242,
        "train/avg_loss": ce,
        "train/avg_acc": 0.1,
        "train/simulated_acc_len": 0.2,
        "train/grad_norm": 1.25,
        "train/global_step": step,
        "train/lr": 6.0e-4,
        "train/step": step,
        **{f"train/ploss_{i}": ce for i in range(7)},
        **{f"train/acc_{i}": 0.1 for i in range(7)},
        "train/selector_loss": 1.0 + 3.0 * math.exp(-step / 50),
        "train/ce_loss": ce,
        "perf/forward_time": 0.05,
        "perf/backward_time": 0.1,
        "qsd/adam_step": float(step),
        "qsd/optimizer_skipped": 0.0,
    }
    if l1 is not None:
        record["train/l1_loss"] = l1
    return record


def test_dflash2_verdict_on_records_shaped_like_real_torchspec_output() -> None:
    """The DFlash2 verdict on the exact key set the trainer logs with the observable armed."""
    alphas = {"ce_loss": 0.1, "l1_loss": 0.45, "selector_loss": 1.0}
    falling = [_torchspec_dflash2_record(step, l1=0.2 + 1.8 * math.exp(-step / 60)) for step in range(1, 126)]
    evals = [{"_timestamp": 9.0, "eval/avg_loss": 3.0, "eval/selector_loss": 1.4, "eval/step": 125}]
    healthy = stage_backend.evaluate_training([*falling, *evals], method="dflash2", alphas=alphas)
    assert healthy["verdict"] == "pass", healthy["failures"]
    assert healthy["enforced"] == ["losses_finite", "grad_norm_finite", "components", "l1_observable_nonzero"]
    assert healthy["held_out"] == {"eval_step": 125, "eval/avg_loss": 3.0, "eval/selector_loss": 1.4}
    # A flat L1 only needs to be observable and non-zero; its trend is reported, never enforced.
    flat = [_torchspec_dflash2_record(step, l1=0.7) for step in range(1, 126)]
    flat_verdict = stage_backend.evaluate_training(flat, method="dflash2", alphas=alphas)
    assert flat_verdict["verdict"] == "pass" and flat_verdict["criteria"]["l1_nonzero_decreasing"]["ok"] is False
    assert "l1_nonzero_decreasing" not in flat_verdict["enforced"]
    zero = [_torchspec_dflash2_record(step, l1=0.0) for step in range(1, 126)]
    zero_verdict = stage_backend.evaluate_training(zero, method="dflash2", alphas=alphas)
    assert zero_verdict["failures"] == ["l1_observable_nonzero: L1 reached 0 (must stay > 0)"]
    # Every optimized component is required: an observable lost mid-run fails the run.
    lost = [_torchspec_dflash2_record(step, l1=None if step > 100 else 0.5) for step in range(1, 126)]
    lost_verdict = stage_backend.evaluate_training(lost, method="dflash2", alphas=alphas)
    assert {name.split(":")[0] for name in lost_verdict["failures"]} == {"components", "l1_observable_nonzero"}
    # The recorded pure-CE decision (l1_loss_alpha=0) needs no L1 term at all.
    pure_ce = {**alphas, "l1_loss": 0.0}
    no_l1 = [_torchspec_dflash2_record(step, l1=None) for step in range(1, 126)]
    assert stage_backend.evaluate_training(no_l1, method="dflash2", alphas=pure_ce)["verdict"] == "pass"


def test_a_saturated_l1_is_reported_and_is_neither_a_failure_nor_a_warning() -> None:
    """The quick-only saturated-L1 exception is gone: L1 near 2.0 passes like any other observable, non-zero L1."""
    alphas = {"ce_loss": 0.1, "l1_loss": 0.45, "selector_loss": 1.0}
    saturated = [_torchspec_dflash2_record(step, l1=1.99 + 0.0001 * step) for step in range(1, 168)]
    verdict = stage_backend.evaluate_training(saturated, method="dflash2", alphas=alphas)
    assert verdict["verdict"] == "pass" and verdict["failures"] == [] and verdict["warnings"] == []
    assert verdict["criteria"]["l1_nonzero_decreasing"]["ok"] is False
    assert not hasattr(stage_backend, "QUICK_L1_SATURATED_MIN") and not hasattr(stage_backend, "QUICK_ENFORCED")


def test_dflash2_with_ce_l1_and_selector_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch, method="dflash2")
    docker = FakeDocker()
    outcome = _backend(docker).run_stage(_context(tmp_path, resolved))
    verdict = outcome.details["train_verdict"]
    assert verdict["verdict"] == "pass" and "l1_observable_nonzero" in verdict["enforced"]
    assert "l1_nonzero_decreasing" not in verdict["enforced"]
    assert verdict["criteria"]["loss_decrease"]["formula"] == (
        "0.1 x train/ce_loss + 0.45 x train/l1_loss + 1 x train/selector_loss"
    )
    (train,) = docker.train_runs()
    assert "QSD_DFLASH2_COMPONENTS=1" in train


def test_dspark_with_ce_l1_and_confidence_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch, method="dspark")
    docker = FakeDocker()
    outcome = _backend(docker).run_stage(_context(tmp_path, resolved))
    verdict = outcome.details["train_verdict"]
    assert verdict["verdict"] == "pass" and "l1_nonzero_decreasing" not in verdict["enforced"]
    assert verdict["criteria"]["loss_decrease"]["formula"] == (
        "0.1 x train/ce_loss + 0.9 x train/l1_loss + 1 x train/confidence_loss"
    )
    (train,) = docker.train_runs()
    assert "QSD_DFLASH2_COMPONENTS=1" not in train


# =========================================================================== crash resume


def test_crash_resume_discards_the_interrupted_save_and_proves_the_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    # Killed during the pre-save eval of step 60 (GPU bring-up): iter_0000061 is partial, the tracker says 46.
    docker = FakeDocker([{"kill_in_presave": 60}, {}])
    with pytest.raises(orchestrator.OrchestratorError, match="container-exit.*crash resume") as raised:
        _backend(docker).run_stage(_context(tmp_path, resolved))
    (stage_dir,) = resolved.paths.lineages_dir.glob("*/stages/main")
    lineage_id = stage_dir.parents[1].name
    assert _lineage_arg(tmp_path, lineage_id) in str(raised.value)
    assert lineage.load_stage(stage_dir)["status"] == "failed"
    ckpts = stage_dir / "train" / "checkpoints"
    assert checkpoints.read_tracker(ckpts) == 46 and (ckpts / "iter_0000061").is_dir()
    alert = json.loads(resolved.paths.alert_path.read_text())
    assert alert["rule"] == "container-exit" and alert["last_complete_checkpoint"]["iteration"] == 46
    first_yaml = (stage_dir / "torchspec.yaml").read_bytes()

    again = _resolve(tmp_path, monkeypatch, _lineage_arg(tmp_path, lineage_id))
    with pytest.raises(training.TrainLaunchError, match="unacknowledged watchdog alert"):
        _backend(docker).run_stage(_context(tmp_path, again, run_id="run-b"))
    resolved.paths.alert_path.unlink()  # the user looked at the alert and decided to resume
    outcome = _backend(docker).run_stage(_context(tmp_path, again, run_id="run-c"))

    assert outcome.details["action"] == "resume" and outcome.details["train_verdict"]["verdict"] == "pass"
    assert any(target.endswith("iter_0000061") and step is None for target, step in docker.removed)
    rendered = yaml.safe_load((stage_dir / "torchspec.yaml").read_text())
    assert rendered["training"]["load_path"] == str(ckpts) and rendered["training"]["continual_training"] is False
    # Byte identity: only the launch-mode key (the load path) differs from the first launch.
    first = yaml.safe_load(first_yaml)
    for section, key in train_config.LAUNCH_MODE_KEYS:
        first[section].pop(key), rendered[section].pop(key)
    assert first == rendered
    starts = [r for r in training.read_launch_records(stage_dir) if r["event"] == "start"]
    assert [(r["kind"], r["attempt"]) for r in starts] == [("fresh", 1), ("resume", 2)]
    assert starts[-1]["resume_from"] == [46, 45]
    finish = [r for r in training.read_launch_records(stage_dir) if r["event"] == "finish"][-1]
    assert finish["verified"] is True
    facts = outcome.details["verification"]["log"]
    assert facts["resumed_from_step"] == 45 and set(facts["adamw_restore"]) == {"0", "1", "2", "3"}
    # The verdict sees each step once: the replayed steps 46..60 of the dead attempt are superseded.
    assert outcome.details["train_verdict"]["logged_steps"] == 125
    assert outcome.details["train_verdict"]["superseded_records"] == 15


def test_a_resume_must_reproduce_the_stage_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    docker = FakeDocker([{"crash_at": 20}])
    with pytest.raises(orchestrator.OrchestratorError, match="crash resume"):
        _backend(docker).run_stage(_context(tmp_path, resolved))
    resolved.paths.alert_path.unlink()
    (stage_dir,) = resolved.paths.lineages_dir.glob("*/stages/main")
    changed = _resolve(
        tmp_path, monkeypatch, _lineage_arg(tmp_path, stage_dir.parents[1].name), "training.global_batch_size=64"
    )
    with pytest.raises(ValueError, match="identity changed .*global_batch_size: 128 -> 64"):
        _backend(docker).run_stage(_context(tmp_path, changed, run_id="run-b"))
    # A different number of epochs is another run, never a resume of this one.
    longer = _resolve(tmp_path, monkeypatch, _lineage_arg(tmp_path, stage_dir.parents[1].name), "training.n_epoch=2")
    with pytest.raises(ValueError, match="identity changed .*num_train_steps: 125 -> 250"):
        _backend(docker).run_stage(_context(tmp_path, longer, run_id="run-c"))
    assert len(docker.train_runs()) == 1


def test_a_resume_that_loaded_different_weights_is_not_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    docker = FakeDocker([{"crash_at": 40}, {"bad_fingerprint": True}])
    with pytest.raises(orchestrator.OrchestratorError):
        _backend(docker).run_stage(_context(tmp_path, resolved))
    resolved.paths.alert_path.unlink()
    (stage_dir,) = resolved.paths.lineages_dir.glob("*/stages/main")
    again = _resolve(tmp_path, monkeypatch, _lineage_arg(tmp_path, stage_dir.parents[1].name))
    with pytest.raises(orchestrator.OrchestratorError, match="not restored exactly"):
        _backend(docker).run_stage(_context(tmp_path, again, run_id="run-b"))
    assert lineage.load_stage(stage_dir)["status"] == "failed"


def test_a_watchdog_alert_stops_training_and_fails_the_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    docker = FakeDocker([{"nan_at": 33}])
    with pytest.raises(orchestrator.OrchestratorError, match="nonfinite-metric.*crash resume"):
        _backend(docker).run_stage(_context(tmp_path, resolved))
    assert json.loads(resolved.paths.alert_path.read_text())["rule"] == "nonfinite-metric"
    assert [c for c in docker.calls if c[:2] == ["docker", "stop"]]


# =========================================================================== re-attach after an orchestrator restart


def test_a_restarted_orchestrator_reattaches_instead_of_launching_a_second_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    docker = FakeDocker()

    class Killed(BaseException):
        pass

    real_retain = training.retain_stage_checkpoints

    def die(*args: Any, **kwargs: Any) -> Any:
        raise Killed("the orchestrator process died")

    monkeypatch.setattr(training, "retain_stage_checkpoints", die)
    first = _context(tmp_path, resolved, run_id="run-a")
    with pytest.raises(Killed):
        _backend(docker).run_stage(first)
    monkeypatch.setattr(training, "retain_stage_checkpoints", real_retain)
    (sim,) = docker.sims.values()
    assert sim.running and sim.step < sim.steps  # the container survived its orchestrator

    restarted = _context(tmp_path, resolved, run_id="run-b")  # same command line, new run id
    outcome = _backend(docker).run_stage(restarted)
    assert outcome.details["attached"] is True and outcome.details["train_verdict"]["verdict"] == "pass"
    assert len(docker.train_runs()) == 1  # nothing was launched a second time
    assert docker.rm_containers == [sim.id]  # removed when done, label-guarded with its own run id
    stage_dir = outcome.stage_dir
    assert lineage.load_stage(stage_dir)["status"] == "completed"
    assert (stage_dir / "logs" / "train-01.log.attach1").is_file()  # the partial copy is kept
    assert "Training completed" in (stage_dir / "logs" / "train-01.log").read_text()
    finish = [r for r in training.read_launch_records(stage_dir) if r["event"] == "finish"]
    assert len(finish) == 1 and finish[0]["attached"] is True and finish[0]["verified"] is True


def _orphan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, docker: FakeDocker) -> tuple[Any, TrainSim, Path]:
    """Start a run, kill its orchestrator at the first checkpoint, and let the container run to its end."""
    resolved = _resolve(tmp_path, monkeypatch)

    class Killed(BaseException):
        pass

    def die(*args: Any, **kwargs: Any) -> Any:
        raise Killed()

    real_retain = training.retain_stage_checkpoints
    monkeypatch.setattr(training, "retain_stage_checkpoints", die)
    with pytest.raises(Killed):
        _backend(docker).run_stage(_context(tmp_path, resolved))
    monkeypatch.setattr(training, "retain_stage_checkpoints", real_retain)
    (sim,) = docker.sims.values()
    while sim.running:
        sim.advance()  # nobody watches; the container finishes on its own
    (stage_dir,) = resolved.paths.lineages_dir.glob("*/stages/main")
    return resolved, sim, stage_dir


def test_an_attempt_that_finished_unwatched_is_adopted_and_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker = FakeDocker()
    _, sim, stage_dir = _orphan(tmp_path, monkeypatch, docker)
    assert lineage.load_stage(stage_dir)["status"] == "running"
    again = _resolve(tmp_path, monkeypatch, _lineage_arg(tmp_path, stage_dir.parents[1].name))
    backend = _backend(docker)
    target = backend.find_attachable(_context(tmp_path, again, run_id="run-b"))
    assert target is not None and target.identity.run_id == "dflash2-run-a" and not target.state.running
    outcome = backend.run_stage(_context(tmp_path, again, run_id="run-b"))
    assert outcome.details["attached"] is True and outcome.details["train_verdict"]["verdict"] == "pass"
    assert len(docker.train_runs()) == 1 and docker.rm_containers == [sim.id]
    assert lineage.load_stage(stage_dir)["status"] == "completed"


def test_a_resume_with_nothing_left_to_train_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    docker = FakeDocker()
    _, sim, stage_dir = _orphan(tmp_path, monkeypatch, docker)
    del docker.sims[sim.id]  # the finished container was removed, its log with it
    launches = len(lineage.load_stage(stage_dir)["launches"])
    again = _resolve(tmp_path, monkeypatch, _lineage_arg(tmp_path, stage_dir.parents[1].name))
    with pytest.raises(orchestrator.OrchestratorError, match="already saved its final step 125"):
        _backend(docker).run_stage(_context(tmp_path, again, run_id="run-b"))
    assert len(lineage.load_stage(stage_dir)["launches"]) == launches and len(docker.train_runs()) == 1


def test_attach_refuses_a_running_training_of_another_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    docker = FakeDocker()

    class Killed(BaseException):
        pass

    def die(*args: Any, **kwargs: Any) -> Any:
        raise Killed()

    real_retain = training.retain_stage_checkpoints
    monkeypatch.setattr(training, "retain_stage_checkpoints", die)
    with pytest.raises(Killed):
        _backend(docker).run_stage(_context(tmp_path, resolved))
    monkeypatch.setattr(training, "retain_stage_checkpoints", real_retain)
    other = _resolve(tmp_path, monkeypatch, _lineage_arg(tmp_path, "dflash2-20261014T000000Z-abcdef"))
    with pytest.raises(orchestrator.OrchestratorError, match="still running"):
        _backend(docker).run_stage(_context(tmp_path, other, run_id="run-b"))
    changed = _resolve(tmp_path, monkeypatch, "training.global_batch_size=64")
    with pytest.raises(orchestrator.OrchestratorError, match="global_batch_size"):
        _backend(docker).run_stage(_context(tmp_path, changed, run_id="run-c"))
    longer = _resolve(tmp_path, monkeypatch, "training.n_epoch=2")
    with pytest.raises(orchestrator.OrchestratorError, match="num_train_steps"):
        _backend(docker).run_stage(_context(tmp_path, longer, run_id="run-d"))
    assert len(docker.train_runs()) == 1
    # Another run root's training is not ours to adopt (nor to refuse on).
    elsewhere = _resolve(tmp_path / "elsewhere", monkeypatch)
    assert stage_backend.find_attach_target(elsewhere, user=USER, runner=docker) is None
    assert _backend(docker, attach=False).find_attachable(_context(tmp_path, resolved)) is None


# =========================================================================== the training verdict (pure)


def _steps(n: int, **overrides: Callable[[int], Any]) -> list[dict[str, Any]]:
    records = []
    for step in range(1, n + 1):
        record: dict[str, Any] = {
            "_timestamp": 1000.0 + step,
            "train/global_step": step,
            "train/step": step,
            "train/grad_norm": 1.0,
            "train/ce_loss": 6.0 * math.exp(-step / 50) + 1.0,
            "train/l1_loss": 1.5 * math.exp(-step / 80) + 0.2,
            "train/selector_loss": 0.4,
            "train/confidence_loss": 0.4,
            "qsd/adam_step": float(step),
            "qsd/optimizer_skipped": 0.0,
        }
        for key, value in overrides.items():
            record[key.replace("__", "/")] = value(step)
        records.append(record)
    return records


DSPARK_ALPHAS = {"ce_loss": 0.1, "l1_loss": 0.9, "confidence_loss": 1.0}
DFLASH2_ALPHAS = {"ce_loss": 0.1, "l1_loss": 0.45, "selector_loss": 1.0}


def _verdict(records: list[dict[str, Any]], method: str = "dflash2") -> dict[str, Any]:
    alphas = DSPARK_ALPHAS if method == "dspark" else DFLASH2_ALPHAS
    return stage_backend.evaluate_training(records, method=method, alphas=alphas)


def test_verdict_passes_a_healthy_run_and_rebuilds_the_total_loss() -> None:
    verdict = _verdict(_steps(125))
    assert verdict["verdict"] == "pass", verdict["failures"]
    decrease = verdict["criteria"]["loss_decrease"]
    assert decrease["window_steps"] == 13 and decrease["formula"].startswith("0.1 x train/ce_loss + 0.45 x")
    first = _mean([0.1 * r["train/ce_loss"] + 0.45 * r["train/l1_loss"] + 0.4 for r in _steps(13)])
    assert decrease["first_mean"] == pytest.approx(first)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def test_dspark_verdict_on_real_bring_up_numbers() -> None:
    """60 DSpark steps measured on MI350X through the Quark metrics tee (GPU bring-up, GBS 8)."""
    ce = [13.198, 13.176, 9.469, 21.138, 14.602, 13.056, 3.783, 3.763, 4.296, 6.291, 3.823, 3.889]
    l1 = [1.998, 1.997, 1.989, 1.854, 1.972, 1.951, 1.557, 1.6, 1.665, 1.922, 1.574, 1.609]
    conf = [0.624, 0.627, 0.134, 0.546, 12.815, 1.124, 0.487, 0.458, 0.403, 0.207, 0.475, 0.452]
    records = []
    for index, step in enumerate([1, 2, 3, 4, 5, 6, 57, 58, 59, 60, 53, 54]):
        records.append(
            {
                "train/global_step": step,
                "train/grad_norm": 2.0,
                "train/ce_loss": ce[index],
                "train/l1_loss": l1[index],
                "train/confidence_loss": conf[index],
                "qsd/adam_step": float(step),
            }
        )
    verdict = stage_backend.evaluate_training(records, method="dspark", alphas=DSPARK_ALPHAS, min_steps=12)
    assert verdict["verdict"] == "pass", verdict["failures"]
    # Steps 1-2 vs 59-60: 0.1 x CE + 0.9 x L1 + 1.0 x confidence falls from 3.74 to 2.45 (TorchSpec's
    # train/avg_loss is the CE alone and would overstate the drop).
    decrease = verdict["criteria"]["loss_decrease"]
    assert decrease["first_mean"] == pytest.approx(3.742, abs=1e-3) and decrease["ratio"] == pytest.approx(
        0.654, abs=1e-3
    )


def test_dspark_verdict_requires_its_confidence_loss_and_has_no_l1_rule() -> None:
    healthy = _verdict(_steps(125), "dspark")
    assert healthy["verdict"] == "pass", healthy["failures"]
    assert healthy["criteria"]["loss_decrease"]["formula"].startswith("0.1 x train/ce_loss + 0.9 x")
    assert "l1_nonzero_decreasing" not in healthy["enforced"] and "l1_observable_nonzero" not in healthy["enforced"]
    missing = _verdict([{k: v for k, v in r.items() if k != "train/confidence_loss"} for r in _steps(125)], "dspark")
    assert "components" in {name.split(":")[0] for name in missing["failures"]}


@pytest.mark.parametrize(
    "records,criterion",
    [
        (_steps(125, train__ce_loss=lambda s: math.nan if s == 70 else 2.0), "losses_finite"),
        (_steps(125, train__grad_norm=lambda s: math.inf if s == 9 else 1.0), "grad_norm_finite"),
        ([{k: v for k, v in r.items() if k != "train/selector_loss"} for r in _steps(125)], "components"),
    ],
)
def test_verdict_fails_each_enforced_criterion(records: list[dict[str, Any]], criterion: str) -> None:
    verdict = _verdict(records)
    assert verdict["verdict"] == "fail" and any(f.startswith(f"{criterion}:") for f in verdict["failures"]), verdict
    assert criterion in verdict["enforced"]


@pytest.mark.parametrize(
    "records,criterion",
    [
        (_steps(99), "min_steps"),
        (_steps(125, train__ce_loss=lambda s: 5.0, train__l1_loss=lambda s: 1.0), "loss_decrease"),
        (_steps(125, qsd__adam_step=lambda s: float(s if s < 40 else s - 1)), "no_silent_skips"),
        (_steps(125, qsd__optimizer_skipped=lambda s: 1.0 if s == 77 else 0.0), "no_silent_skips"),
        (_steps(125, qsd__adam_step=lambda s: math.nan), "no_silent_skips"),
    ],
)
def test_report_only_criteria_never_fail_the_verdict(records: list[dict[str, Any]], criterion: str) -> None:
    verdict = _verdict(records)
    assert verdict["verdict"] == "pass", verdict["failures"]
    assert criterion not in verdict["enforced"] and verdict["criteria"][criterion]["ok"] is False


def test_verdict_counts_replayed_steps_once_and_enforces_finiteness_only() -> None:
    crashed = _steps(60)
    resumed = [{**r, "_timestamp": r["_timestamp"] + 500} for r in _steps(125)[45:]]
    verdict = _verdict([*crashed, *resumed])
    assert verdict["verdict"] == "pass" and verdict["logged_steps"] == 125 and verdict["superseded_records"] == 15
    flat = _steps(30, train__ce_loss=lambda s: 5.0, train__l1_loss=lambda s: 1.0)
    short_flat = _verdict(flat)
    assert short_flat["verdict"] == "pass" and not short_flat["criteria"]["loss_decrease"]["ok"]
    nan = _verdict(_steps(30, train__l1_loss=lambda s: math.nan))
    assert nan["verdict"] == "fail" and nan["failures"][0].startswith("losses_finite")
    eval_nan = [*_steps(125), {"_timestamp": 9.0, "eval/avg_loss": math.nan, "eval/step": 120}]
    assert _verdict(eval_nan)["failures"][0].startswith("losses_finite")


# =========================================================================== baselines, launch modes, module


def test_throughput_baseline_is_the_newest_completed_stage_on_the_same_topology(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    assert stage_backend.throughput_baseline(resolved) is None

    def stage(name: str, *, rate: float, utc: str, trainers: int = 4, status: str = "completed") -> None:
        directory = resolved.paths.lineages_dir / name / "stages" / DFLASH_STAGE_NAME
        directory.mkdir(parents=True)
        topology = {"extractors": 8 - trainers, "trainers": trainers}
        payload = {
            "status": status,
            "completed_utc": utc,
            "throughput": {"samples_per_s": rate, "measured_steps": 100, "topology": topology},
        }
        (directory / "stage.json").write_text(json.dumps(payload))

    stage("a", rate=30.0, utc="2026-10-14T10:00:00Z")
    stage("b", rate=33.0, utc="2026-10-14T12:00:00Z")
    stage("c", rate=50.0, utc="2026-10-14T13:00:00Z", trainers=5)
    stage("d", rate=99.0, utc="2026-10-14T14:00:00Z", status="failed")
    baseline = stage_backend.throughput_baseline(resolved)
    assert baseline is not None and baseline.samples_per_s == 33.0 and baseline.source == "b/stages/main"
    config = _backend(FakeDocker())._watchdog_config(
        resolved, {"training": {"save_interval": 293, "num_train_steps": 2344}}, baseline
    )
    assert (config.save_interval, config.num_train_steps, config.global_batch_size) == (293, 2344, 128)
    assert stage_backend.TorchSpecStageBackend()._watchdog_config(resolved, {}, baseline).baseline_samples_per_s == 33.0
    # Another split of the 8 GPUs: the newest measurement, scaled by trainers (training is trainer-bound).
    split = _resolve(tmp_path, monkeypatch, "topology.extractors=2", "topology.trainers=6")
    scaled = stage_backend.throughput_baseline(split)
    assert scaled is not None and scaled.samples_per_s == pytest.approx(50.0 * 6 / 5) and "scaled" in scaled.source
    assert stage_backend.trainer_bound("dspark", 2, 6) and not stage_backend.trainer_bound("dspark", 1, 7)
    assert not stage_backend.trainer_bound("dflash2", 1, 7) and stage_backend.trainer_bound("dflash2", 4, 4)


def test_launch_modes_are_cross_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    plan = lineage.plan_stage(resolved, new_lineage_id_value="dflash2-20261014T000000Z-abcdef")
    good = {
        "training": {
            "continual_training": False,
            "load_path": None,
            "num_train_steps": 125,
            "warmup_ratio": 0.04,
            "lr_total_steps": 125,
        }
    }
    stage_backend._check_launch_mode(plan, good, resolved)
    with pytest.raises(orchestrator.OrchestratorError, match="new run must not load"):
        stage_backend._check_launch_mode(plan, {"training": {**good["training"], "load_path": "/x"}}, resolved)
    resume = lineage.StagePlan(**{**plan.__dict__, "action": "resume", "load_path": plan.checkpoints_dir})
    with pytest.raises(orchestrator.OrchestratorError, match="crash resume must load"):
        stage_backend._check_launch_mode(
            resume, {"training": {**good["training"], "continual_training": True}}, resolved
        )
    with pytest.raises(orchestrator.OrchestratorError, match="num_train_steps"):
        stage_backend._check_launch_mode(plan, {"training": {**good["training"], "num_train_steps": 1}}, resolved)
    with pytest.raises(orchestrator.OrchestratorError, match="warmup_ratio 0.02 != stage 0.04"):
        stage_backend._check_launch_mode(plan, {"training": {**good["training"], "warmup_ratio": 0.02}}, resolved)
    # GPU bring-up: a run with too few steps for its warmup ratio got no warmup step at all and its eval CE rose.
    no_warmup = {**good["training"], "lr_total_steps": 10}
    with pytest.raises(orchestrator.OrchestratorError, match="rounds to 0 warmup steps"):
        stage_backend._check_launch_mode(plan, {"training": no_warmup}, resolved)
    stage_backend._check_launch_mode(plan, {"training": {**no_warmup, "lr_total_steps": 125}}, resolved)


def test_backend_module_is_host_side_and_the_default_backend() -> None:
    assert isinstance(stage_backend.default_train_backend(), stage_backend.TorchSpecStageBackend)
    code = (
        "import sys; import quark.experimental.speculative_decoding.dflash_family.stage_backend as m; "
        "heavy = [n for n in ('torch', 'transformers', 'vllm') if n in sys.modules]; "
        "print(heavy, 'quark.experimental.speculative_decoding.dflash_family.orchestrator' in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=REPO_ROOT)
    assert result.stdout.strip() == "[] False"


# =========================================================================== adversarial-review regressions


def test_locate_needs_a_passing_verdict_in_both_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    ctx = _context(tmp_path, resolved)
    docker = FakeDocker()
    outcome = _backend(docker).run_stage(ctx)
    located_ctx = orchestrator.RunContext(**{**ctx.__dict__, "lineage_id": outcome.lineage_id})
    verdict_file = outcome.stage_dir / stage_backend.TRAIN_VERDICT_FILE
    stage_json = outcome.stage_dir / "stage.json"
    recorded = json.loads(stage_json.read_text())
    # A stop between "completed" and the verdict used to leave a stage without one: never located.
    stage_json.write_text(json.dumps({**recorded, "train_verdict": None}))
    with pytest.raises(orchestrator.OrchestratorError, match="has no passing training verdict"):
        _backend(docker).locate_stage(located_ctx)
    # The authoritative train_verdict.json is read too.
    stage_json.write_text(json.dumps(recorded))
    verdict_file.write_text(json.dumps({**json.loads(verdict_file.read_text()), "verdict": "fail"}))
    with pytest.raises(orchestrator.OrchestratorError, match="failed its training criteria"):
        _backend(docker).locate_stage(located_ctx)
    verdict_file.unlink()
    with pytest.raises(orchestrator.OrchestratorError, match="has no passing training verdict"):
        _backend(docker).locate_stage(located_ctx)


def test_the_stage_is_not_bound_to_a_gate_spec_and_hands_root_outputs_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    ctx = _context(tmp_path, resolved)
    # A frozen Gate Spec of the run's evaluation suite is never recorded on the run: any suite can evaluate it.
    ctx.gate = orchestrator.GateArtifacts(spec_path=tmp_path / "gate_spec.json", spec_sha256="g" * 64, spec={})
    docker = FakeDocker()
    outcome = _backend(docker).run_stage(ctx)
    assert "gate_spec_sha256" not in _stage(outcome)
    assert "gate_spec_sha256" not in lineage.load_lineage(outcome.stage_dir.parents[1])
    # TorchSpec writes as root: after the attempt a labelled, networkless tool container chowns the stage tree,
    # the TorchSpec cache of this trainer count and the kernel cache back to the user.
    (chown,) = [
        c for c in docker.calls if c[:2] == ["docker", "run"] and "chown" in c[c.index("--entrypoint") + 1 :][:1]
    ]
    assert chown[chown.index("--name") + 1] == ctx.identity.container_name("tool-chown") and "--network=none" in chown
    targets = chown[chown.index("--") + 1 :]
    assert str(outcome.stage_dir) in targets and f"{os.getuid()}:{os.getgid()}" in chown


def test_a_partial_eval_cache_is_removed_before_the_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    ctx = _context(tmp_path, resolved)
    assert ctx.data is not None
    cache = train_config.eval_cache_dir(resolved, ctx.data.dev_parquet)
    cache.mkdir(parents=True)
    (cache / "eval_rank_0.pt").write_bytes(b"shard")  # a stop left one of four ranks' shards
    docker = FakeDocker()
    _backend(docker).run_stage(ctx)
    assert (str(cache), None) in docker.removed and not cache.exists()
    # A complete shard set of this trainer count is kept.
    other = _resolve(tmp_path / "b", monkeypatch)
    ctx = _context(tmp_path / "b", other)
    assert ctx.data is not None
    cache = train_config.eval_cache_dir(other, ctx.data.dev_parquet)
    cache.mkdir(parents=True)
    for rank in range(4):
        (cache / f"eval_rank_{rank}.pt").write_bytes(b"shard")
    docker = FakeDocker()
    _backend(docker).run_stage(ctx)
    assert all(target != str(cache) for target, _ in docker.removed) and cache.is_dir()


def test_a_refused_reattach_is_stopped_with_an_alert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    ctx = _context(tmp_path, resolved)
    docker = FakeDocker()
    labels = {
        "qsd.owner": USER,
        "qsd.run_id": ctx.identity.run_id,
        "qsd.method": "dflash2",
        "qsd.role": "train",
    }
    sim = TrainSim.__new__(TrainSim)
    sim.name, sim.id, sim.labels, sim.running, sim.exit_code, sim.sinks = "qsd-x-train", "c" * 64, labels, True, 0, []
    sim.step, sim.steps, sim.lines = 0, 1, []
    sim.advance = lambda: None  # type: ignore[method-assign]
    docker.sims[sim.id] = sim
    state = docker_ops.inspect_container(sim.id, runner=docker)
    assert state is not None
    stage_dir = resolved.paths.lineages_dir / "dflash2-20261014T000000Z-abcdef" / "stages" / DFLASH_STAGE_NAME
    target = stage_backend.AttachTarget(
        state=state, identity=ctx.identity, stage_dir=stage_dir, lineage_id=stage_dir.parents[1].name, record={}
    )
    note = _backend(docker).stop_attachable(ctx, target, reason="external GPU load on GPUs 3")
    assert ["docker", "stop", "-t", "120", sim.id] in docker.calls and not sim.running
    alert = json.loads(resolved.paths.alert_path.read_text())
    assert alert["rule"] == "attach-refused" and "external GPU load" in alert["message"] and "ALERT.json" in note


def test_loss_decrease_is_reported_against_one_ratio_for_both_methods() -> None:
    """The total-loss ratio bar (0.85) is the same for both methods and only reported: a healthy DSpark run ended
    at a ratio of 0.809 on a short run."""
    assert stage_backend.MAX_LOSS_RATIO == 0.85 and not hasattr(stage_backend, "QUICK_MAX_LOSS_RATIOS")

    def records(method: str) -> list[dict[str, float]]:
        third = "confidence_loss" if method == "dspark" else "selector_loss"
        return [
            {
                "train/global_step": step,
                "train/step": step,
                "train/ce_loss": 3.115 if step <= 13 else 3.115 * 0.809,
                "train/l1_loss": 3.115 if step <= 13 else 3.115 * 0.809,
                f"train/{third}": 0.0,
                "train/grad_norm": 1.0,
                "qsd/adam_step": float(step),
            }
            for step in range(1, 126)
        ]

    for method, alphas in (("dspark", DSPARK_ALPHAS), ("dflash2", DFLASH2_ALPHAS)):
        verdict = stage_backend.evaluate_training(records(method), method=method, alphas=alphas)
        decrease = verdict["criteria"]["loss_decrease"]
        assert decrease["ok"] and decrease["max_ratio"] == 0.85 and verdict["verdict"] == "pass"
        strict = stage_backend.evaluate_training(records(method), method=method, alphas=alphas, max_loss_ratio=0.8)
        assert not strict["criteria"]["loss_decrease"]["ok"] and strict["verdict"] == "pass"
