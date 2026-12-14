#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Single-GPU hard gate for DFlash-family (DSpark / DFlash2) training on ROCm.

Checks masking, finite loss/gradients, a fused-AdamW step and loss descent; JSON report to ``--out``."""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

METHODS: dict[str, dict[str, Any]] = {
    "dspark": {
        "architectures": ("Qwen3DSparkModel", "DSparkDraftModel"),
        "config_class": "DSparkConfig",
        "block_size": 7,
        "default_seq_len": 4096,
        "loss": {
            "loss_decay_gamma": 4.0,
            "ce_loss_alpha": 0.1,
            "l1_loss_alpha": 0.9,
            "confidence_head_alpha": 1.0,
        },
        "component_keys": ("ce_loss", "l1_loss", "confidence_loss"),
        "head_groups": ("markov_w1", "markov_w2", "confidence_head"),
    },
    "dflash2": {
        "architectures": ("DFlash2DraftModel",),
        "config_class": "DFlash2Config",
        "block_size": 8,
        "default_seq_len": 8192,
        "loss": {
            "loss_objective": "decay",
            "loss_decay_gamma": 4.0,
            "ce_loss_alpha": 0.1,
            "l1_loss_alpha": 0.45,
            "selector_loss_alpha": 1.0,
        },
        "component_keys": ("selector_loss",),
        "head_groups": ("attention_conv", "mlp_conv", "candidate_selector"),
    },
}
# The recipe's peak LR (``--learning-rate``); DSpark and DFlash2 on Qwen3-4B train at 6e-4.
LEARNING_RATE = 6e-4
# The fixed-batch phase checks that repeated steps learn. The recipe LR without warmup makes
# AdamW's first, sign-like updates oscillate on a random-init draft, so that phase uses a
# lower peak LR (the first fused step above still runs at the recipe LR).
OVERFIT_LR = 1e-4
MAX_GRAD_NORM = 1.0
TAP_STDS = (1.0, 2.0, 3.0, 4.0, 6.0)
LAST_HIDDEN_STD = 8.0
FLEX_FWD_REL_TOL = 2e-2
FLEX_BWD_REL_TOL = 5e-2
#: The switch that arms the sitecustomize's gfx950 FlexAttention fix, and the
#: ``torchspec_flex_compile`` mode that proves it ran (unpatched, the compile reads "default").
FLEX_DYNAMIC_ENV = "QSD_FLEX_DYNAMIC"
FLEX_PATCHED_MODE = "dynamic=True (patched)"


class GateReport:
    """Collects named checks; a failed or crashed check fails the gate.

    The report is rewritten after every check, so a hard crash still leaves the finished checks on disk."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.checks: list[dict[str, Any]] = []
        self.data: dict[str, Any] = {}

    def check(self, name: str, passed: bool, **details: Any) -> bool:
        self.checks.append({"name": name, "passed": bool(passed), **details})
        log = logger.info if passed else logger.error
        log(f"[gpu_gate] {'PASS' if passed else 'FAIL'} {name} {json.dumps(details, default=str)[:600]}")
        self.write()
        return bool(passed)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c["passed"] for c in self.checks)

    def to_json(self) -> dict[str, Any]:
        failed = [c["name"] for c in self.checks if not c["passed"]]
        return {"passed": self.passed, "failed_checks": failed, **self.data, "checks": self.checks}

    def write(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_json(), indent=2, default=str) + "\n", encoding="utf-8")
        tmp.replace(self.path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--draft-config", required=True, help="TorchSpec draft JSON used for training")
    parser.add_argument("--target", required=True, help="local target model directory")
    parser.add_argument("--out", required=True, help="JSON report path")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=5, help="timed optimizer steps after the compile step")
    parser.add_argument("--seq-len", type=int, default=None, help="main batch length (default: method max)")
    parser.add_argument("--num-anchors", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--embedding-key", default="model.embed_tokens.weight")
    parser.add_argument("--norm-key", default="model.norm.weight")
    parser.add_argument(
        "--lm-head-key", default="auto", help="'auto' = lm_head.weight if present, else the embedding key (tied)"
    )
    parser.add_argument(
        "--regular-vocab",
        type=int,
        default=151643,
        help="ids below the target's special-token block (synthetic inputs stay inside it; Qwen3-4B 151643)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=LEARNING_RATE,
        help="the recipe's peak LR, used for the first fused AdamW step from random init (Qwen3-4B 6e-4)",
    )
    parser.add_argument(
        "--flex-probe-lengths",
        default="1536,1000,2900",
        help="context lengths for the multi-length FlexAttention probe (run in a child process)",
    )
    parser.add_argument("--flex-probe-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be >= 1")
    return args


# ----------------------------------------------------------------------------------------
# Static checks (no GPU)
# ----------------------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _last_tokenizer_id(target: Path) -> int | None:
    tok_path = target / "tokenizer.json"
    if not tok_path.is_file():
        return None
    tok = _read_json(tok_path)
    ids = list((tok.get("model") or {}).get("vocab", {}).values())
    ids += [int(t["id"]) for t in tok.get("added_tokens", [])]
    return max(ids) if ids else None


def _rope_theta(config: dict[str, Any]) -> float | None:
    """Top-level ``rope_theta`` or transformers-5 ``rope_parameters.rope_theta``; two disagreeing values raise."""
    top = config.get("rope_theta")
    params = config.get("rope_parameters")
    nested = params.get("rope_theta") if isinstance(params, dict) else None
    if top is not None and nested is not None and float(top) != float(nested):
        raise ValueError(f"conflicting target rope_theta: {top} at the top level, {nested} in rope_parameters")
    value = top if top is not None else nested
    return None if value is None else float(value)


def _hybrid_target(tcfg: dict[str, Any]) -> bool:
    """True for targets with non-attention layers (Qwen3.8-27B Gated DeltaNet; a DSpark draft is plain Qwen3 there)."""
    return any(kind != "full_attention" for kind in tcfg.get("layer_types") or ())


def _taps_and_block(method: str, raw: dict[str, Any]) -> tuple[list[int], int | None, int | None]:
    if method == "dflash2":
        nested = raw.get("dflash_config") or {}
        return list(nested.get("target_layer_ids") or []), nested.get("block_size"), nested.get("mask_token_id")
    return list(raw.get("target_layer_ids") or []), raw.get("block_size"), raw.get("mask_token_id")


def static_checks(args: argparse.Namespace, report: GateReport) -> dict[str, Any]:
    """Draft JSON vs target geometry, tied-embedding keys, mask token and taps."""
    profile = METHODS[args.method]
    target = Path(args.target)
    raw = _read_json(Path(args.draft_config))
    tcfg = _read_json(target / "config.json")
    tcfg = tcfg.get("text_config", tcfg)
    index_path = target / "model.safetensors.index.json"
    weight_map = _read_json(index_path)["weight_map"] if index_path.is_file() else {}

    taps, block_size, mask_id = _taps_and_block(args.method, raw)
    target_layers = int(tcfg["num_hidden_layers"])
    target_head_dim = int(tcfg.get("head_dim") or tcfg["hidden_size"] // tcfg["num_attention_heads"])
    target_theta = _rope_theta(tcfg)
    hybrid = args.method == "dspark" and _hybrid_target(tcfg)
    mismatches = []
    # Unless a DSpark draft sits on a hybrid target, the draft layers copy the target's attention/MLP shape.
    shape_pairs = {
        "intermediate_size": (raw.get("intermediate_size"), tcfg["intermediate_size"]),
        "num_attention_heads": (raw.get("num_attention_heads"), tcfg["num_attention_heads"]),
        "num_key_value_heads": (raw.get("num_key_value_heads"), tcfg["num_key_value_heads"]),
        "head_dim": (raw.get("head_dim"), target_head_dim),
    }
    pairs = {
        "hidden_size": (raw.get("hidden_size"), tcfg["hidden_size"]),
        "target_hidden_size": (raw.get("target_hidden_size"), tcfg["hidden_size"]),
        **({} if hybrid else shape_pairs),
        "vocab_size": (raw.get("vocab_size"), tcfg["vocab_size"]),
        "rope_theta": (float(raw.get("rope_theta", -1)), -2.0 if target_theta is None else target_theta),
        "rms_norm_eps": (raw.get("rms_norm_eps"), tcfg["rms_norm_eps"]),
        "target_num_hidden_layers": (raw.get("target_num_hidden_layers"), target_layers),
        "num_target_layers(taps)": (raw.get("num_target_layers"), len(taps)),
        "block_size": (block_size, profile["block_size"]),
    }
    for key, (got, want) in pairs.items():
        if got != want:
            mismatches.append(f"{key}: draft={got} expected={want}")
    if hybrid:
        # Plain Qwen3 draft layers of the target width (TorchSpec's reference hybrid-target draft).
        heads, kv_heads = raw.get("num_attention_heads"), raw.get("num_key_value_heads")
        head_dim, intermediate = raw.get("head_dim"), raw.get("intermediate_size")
        shape_ok = (
            all(isinstance(v, int) and v > 0 for v in (heads, kv_heads, head_dim, intermediate))
            and heads % kv_heads == 0
            and heads * head_dim == tcfg["hidden_size"]
        )
        if not shape_ok:
            mismatches.append(
                f"hybrid target: draft heads={heads} kv_heads={kv_heads} head_dim={head_dim} "
                f"intermediate_size={intermediate} must be a plain Qwen3 layer of width {tcfg['hidden_size']}"
            )
        attention = [i for i, kind in enumerate(tcfg.get("layer_types") or ()) if kind == "full_attention"]
        if not set(taps) <= set(attention):
            mismatches.append(f"hybrid target: taps {taps} must be full-attention layers {attention}")
    if raw.get("architectures", [None])[0] not in profile["architectures"]:
        mismatches.append(f"architectures={raw.get('architectures')} not in {profile['architectures']}")
    if "sample_from_anchor" in json.dumps(raw):
        mismatches.append("sample_from_anchor must not appear in the training JSON")
    if not taps or taps != sorted(set(taps)) or not all(0 <= t < target_layers for t in taps):
        mismatches.append(f"taps {taps} must be strictly ascending within [0, {target_layers})")
    last_tok = _last_tokenizer_id(target)
    if mask_id is None or not (last_tok is None or last_tok < mask_id) or not mask_id < int(tcfg["vocab_size"]):
        mismatches.append(f"mask_token_id={mask_id} must be in ({last_tok}, {tcfg['vocab_size']})")
    if int(raw.get("max_position_embeddings", 0)) < int(tcfg.get("max_position_embeddings", 0)):
        mismatches.append("draft max_position_embeddings is below the target's")
    report.check(
        "config_geometry",
        not mismatches,
        mismatches=mismatches,
        hybrid_target=hybrid,
        taps=taps,
        block_size=block_size,
        mask_token_id=mask_id,
        last_tokenizer_id=last_tok,
    )

    lm_head_key = args.lm_head_key
    if lm_head_key == "auto":
        lm_head_key = "lm_head.weight" if "lm_head.weight" in weight_map else args.embedding_key
    tied = bool(tcfg.get("tie_word_embeddings", False))
    missing = [k for k in (args.embedding_key, args.norm_key, lm_head_key) if k not in weight_map]
    key_ok = (
        not missing
        and (not tied or lm_head_key == args.embedding_key or "lm_head.weight" in weight_map)
        # An untied target trains against its own LM head, never the embedding.
        and (tied or lm_head_key != args.embedding_key)
    )
    report.check(
        "target_weight_keys",
        key_ok,
        embedding_key=args.embedding_key,
        lm_head_key=lm_head_key,
        norm_key=args.norm_key,
        tie_word_embeddings=tied,
        has_lm_head_weight="lm_head.weight" in weight_map,
        missing=missing,
    )
    return {
        "raw": raw,
        "taps": taps,
        "block_size": int(block_size or profile["block_size"]),
        "lm_head_key": lm_head_key,
        "tied": tied,
        "num_layers": target_layers,
    }


# ----------------------------------------------------------------------------------------
# GPU helpers
# ----------------------------------------------------------------------------------------


def _git_head(repo: Path) -> str | None:
    head = repo / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
        if not ref.startswith("ref:"):
            return ref
        name = ref.split(" ", 1)[1]
        ref_file = repo / ".git" / name
        if ref_file.is_file():
            return ref_file.read_text().strip()
        packed = repo / ".git" / "packed-refs"
        for line in packed.read_text().splitlines():
            if line.endswith(" " + name):
                return line.split(" ", 1)[0]
    except OSError:
        return None
    return None


def environment(torch: Any, device: Any) -> dict[str, Any]:
    import torchspec
    from torchspec.models.ops import flex_attention as ts_flex

    def version(dist: str) -> str | None:
        try:
            return md.version(dist)
        except md.PackageNotFoundError:
            return None

    props = torch.cuda.get_device_properties(device)
    ts_root = Path(torchspec.__file__).resolve().parent.parent
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "triton": version("triton") or version("pytorch-triton-rocm"),
        "transformers": version("transformers"),
        "torchspec_path": str(ts_root),
        "torchspec_commit": _git_head(ts_root),
        "torchspec_flex_compile": (
            FLEX_PATCHED_MODE if getattr(ts_flex.WrappedFlexAttention, "_qsd_dynamic", False) else "default"
        ),
        "device": str(device),
        "device_name": props.name,
        "gcn_arch": getattr(props, "gcnArchName", None),
        "device_total_memory_gb": round(props.total_memory / 2**30, 2),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
    }


def make_batch(
    torch: Any, seq_len: int, hidden: int, n_taps: int, seed: int, device: Any, regular_vocab: int
) -> dict[str, Any]:
    """Synthetic chat-like sample: two prompt spans (unsupervised) and two answers.

    Token ids stay below ``regular_vocab`` (the target's special-token block)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    input_ids = torch.randint(0, regular_vocab, (1, seq_len), generator=gen)
    loss_mask = torch.zeros(1, seq_len)
    p1 = max(2, int(seq_len * 0.15))
    a1 = p1 + int(seq_len * 0.35)
    p2 = a1 + int(seq_len * 0.10)
    loss_mask[:, p1:a1] = 1.0
    loss_mask[:, p2 : seq_len - 1] = 1.0
    taps = [
        (torch.randn(1, seq_len, hidden, generator=gen) * TAP_STDS[i % len(TAP_STDS)]).to(torch.bfloat16)
        for i in range(n_taps)
    ]
    last = (torch.randn(1, seq_len, hidden, generator=gen) * LAST_HIDDEN_STD).to(torch.bfloat16)
    return {
        "input_ids": input_ids.to(device),
        "loss_mask": loss_mask.to(device),
        "hidden_states_list": [t.to(device) for t in taps],
        "last_hidden_states": last.to(device),
        "seq_len": seq_len,
        "supervised_tokens": int(loss_mask.sum().item()),
    }


def forward(model: Any, target_head: Any, batch: dict[str, Any]) -> tuple[Any, ...]:
    """Mirror DFlashTrainer._forward: verifier norm on the pre-norm last hidden state."""
    import torch

    last = None
    if model.uses_target_hidden_states:
        with torch.no_grad():
            last = target_head.norm(batch["last_hidden_states"])
    return model(
        input_ids=batch["input_ids"],
        hidden_states_list=batch["hidden_states_list"],
        loss_mask=batch["loss_mask"],
        lm_head_weight=target_head.lm_head.weight,
        last_hidden_states=last,
    )


def fixed_anchors(model: Any, batch: dict[str, Any], seed: int) -> tuple[Any, Any]:
    import torch
    from torchspec.models.ops.anchors import sample_anchor_positions

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return sample_anchor_positions(
        batch["seq_len"], batch["loss_mask"], model.num_anchors, model.block_size, batch["input_ids"].device
    )


def pin_anchors(model: Any, anchors: Any, keep: Any) -> None:
    model._sample_anchor_positions = lambda seq_len, loss_mask, device: (anchors, keep)


def unpin_anchors(model: Any) -> None:
    model.__dict__.pop("_sample_anchor_positions", None)


def param_group(name: str) -> str:
    if name.startswith("embed_tokens."):
        return "frozen_embedding"
    for marker in ("attention_conv", "mlp_conv", "candidate_selector", "markov_w1", "markov_w2", "confidence_head"):
        if marker in name:
            return marker
    return "backbone"


# ----------------------------------------------------------------------------------------
# GPU checks
# ----------------------------------------------------------------------------------------


def flex_probe_one(torch: Any, device: Any, block_size: int, cfg: Any, ctx_len: int, seed: int) -> dict[str, Any]:
    """One compiled FlexAttention fwd+bwd with the DFlash block mask vs a dense fp32 reference."""
    from torchspec.models.dflash import _create_dflash_mask_mod
    from torchspec.models.ops.anchors import sample_anchor_positions
    from torchspec.models.ops.flex_attention import (
        compile_friendly_create_block_mask,
        compile_friendly_flex_attention,
    )

    num_anchors = 512
    heads, kv_heads = int(cfg.num_attention_heads), int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // heads))
    loss_mask = torch.zeros(1, ctx_len, device=device)
    # Supervise ~26% of the context: for short contexts fewer than 512 anchor candidates exist,
    # so some anchor slots stay empty (fully masked query rows), as with real short samples.
    loss_mask[:, int(ctx_len * 0.4) : int(ctx_len * 0.66)] = 1.0
    torch.manual_seed(seed)
    anchors, keep = sample_anchor_positions(ctx_len, loss_mask, num_anchors, block_size, device)
    mask_mod = _create_dflash_mask_mod(anchors, keep, ctx_len, block_size, is_causal=False)
    q_len, kv_len = num_anchors * block_size, ctx_len + num_anchors * block_size
    t0 = time.perf_counter()
    block_mask = compile_friendly_create_block_mask(mask_mod, 1, None, q_len, kv_len, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(1, heads, q_len, head_dim, device=device, generator=gen).to(torch.bfloat16).requires_grad_()
    k = torch.randn(1, kv_heads, kv_len, head_dim, device=device, generator=gen).to(torch.bfloat16).requires_grad_()
    v = torch.randn(1, kv_heads, kv_len, head_dim, device=device, generator=gen).to(torch.bfloat16).requires_grad_()
    out = compile_friendly_flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True)
    grad_out = torch.randn(out.shape, device=device, generator=gen).to(out.dtype)
    out.backward(grad_out)
    torch.cuda.synchronize(device)
    first_call_s = time.perf_counter() - t0

    zero = torch.zeros((), dtype=torch.long, device=device)
    q_idx = torch.arange(q_len, device=device).view(-1, 1)
    kv_idx = torch.arange(kv_len, device=device).view(1, -1)
    dense = mask_mod(zero, zero, q_idx, kv_idx).expand(q_len, kv_len)
    qr, kr, vr = (t.detach().float().requires_grad_() for t in (q, k, v))
    rep = heads // kv_heads
    scores = qr @ kr.repeat_interleave(rep, dim=1).transpose(-1, -2) / math.sqrt(head_dim)
    probs = torch.softmax(scores.masked_fill(~dense, float("-inf")), dim=-1).nan_to_num(0.0)
    ref = probs @ vr.repeat_interleave(rep, dim=1)
    ref.backward(grad_out.float())

    def rel(a: Any, b: Any) -> float:
        return float((a.detach().float() - b.detach().float()).norm() / b.detach().float().norm().clamp_min(1e-12))

    finite = all(bool(torch.isfinite(t).all()) for t in (out, q.grad, k.grad, v.grad))
    return {
        "ctx_len": ctx_len,
        "q_len": q_len,
        "kv_len": kv_len,
        "empty_blocks": int((~keep).sum().item()),
        "finite": finite,
        "rel_err": {
            "out": rel(out, ref),
            "dq": rel(q.grad, qr.grad),
            "dk": rel(k.grad, kr.grad),
            "dv": rel(v.grad, vr.grad),
        },
        "first_call_s": round(first_call_s, 2),
    }


def flex_probe_main(args: argparse.Namespace) -> int:
    """Child-process entry: multi-length flex probe, one JSON line per length on stdout."""
    os.environ.setdefault("TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS", "ATEN,TRITON")
    import torch
    from torchspec.models.draft.auto import AutoDraftModelConfig
    from torchspec.models.ops import flex_attention as ts_flex

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    cfg = AutoDraftModelConfig.from_file(args.draft_config)
    block_size = static_checks(args, GateReport())["block_size"]
    mode = FLEX_PATCHED_MODE if getattr(ts_flex.WrappedFlexAttention, "_qsd_dynamic", False) else "default"
    _emit_probe_line("QSD_FLEX_MODE " + mode)
    for i, ctx_len in enumerate(int(x) for x in args.flex_probe_lengths.split(",")):
        _emit_probe_line("QSD_FLEX_START " + str(ctx_len))
        result = flex_probe_one(torch, device, block_size, cfg, ctx_len, args.seed + i)
        _emit_probe_line("QSD_FLEX_RESULT " + json.dumps(result))
    return 0


def _emit_probe_line(line: str) -> None:
    """Write one line of the flex-probe child protocol; the parent parses the child's stdout."""
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def flex_reference_check(args: argparse.Namespace, report: GateReport) -> bool:
    """Run the multi-length FlexAttention probe in a child process.

    A GPU memory fault kills the child, not the gate; with ``QSD_FLEX_DYNAMIC=1`` it must report the patched compile."""
    cmd = [sys.executable, os.path.abspath(__file__), "--flex-probe-only"]
    for key in (
        "method",
        "draft_config",
        "target",
        "out",
        "device",
        "seed",
        "flex_probe_lengths",
        "embedding_key",
        "norm_key",
        "lm_head_key",
        "regular_vocab",
    ):
        cmd += ["--" + key.replace("_", "-"), str(getattr(args, key))]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    results, mode, started = [], None, []
    for line in proc.stdout.splitlines():
        if line.startswith("QSD_FLEX_RESULT "):
            results.append(json.loads(line.split(" ", 1)[1]))
        elif line.startswith("QSD_FLEX_MODE "):
            mode = line.split(" ", 1)[1]
        elif line.startswith("QSD_FLEX_START "):
            started.append(int(line.split(" ", 1)[1]))
    expected = len(args.flex_probe_lengths.split(","))
    tail = [ln for ln in (proc.stderr or "").splitlines() if ln.strip()][-12:]
    errs_ok = all(
        r["finite"]
        and r["rel_err"]["out"] < FLEX_FWD_REL_TOL
        and max(r["rel_err"]["dq"], r["rel_err"]["dk"], r["rel_err"]["dv"]) < FLEX_BWD_REL_TOL
        for r in results
    )
    crashed_at = started[len(results)] if len(started) > len(results) else None
    wanted_mode = FLEX_PATCHED_MODE if os.environ.get(FLEX_DYNAMIC_ENV) == "1" else None
    return report.check(
        "flex_attention_vs_dense_reference_multi_length",
        proc.returncode == 0 and len(results) == expected and errs_ok and (wanted_mode is None or mode == wanted_mode),
        torchspec_flex_compile=mode,
        expected_flex_compile=wanted_mode,
        child_returncode=proc.returncode,
        crashed_at_ctx_len=crashed_at,
        results=results,
        tolerances={"fwd": FLEX_FWD_REL_TOL, "bwd": FLEX_BWD_REL_TOL},
        stderr_tail=tail if proc.returncode != 0 else [],
        wall_s=round(time.perf_counter() - t0, 1),
    )


def isolation_check(
    torch: Any, report: GateReport, model: Any, batch: dict[str, Any], seed: int, regular_vocab: int
) -> None:
    """Perturb one block's anchor token / one context position; compare per-block outputs."""
    anchors, keep = fixed_anchors(model, batch, seed)
    pin_anchors(model, anchors, keep)
    bs = model.block_size
    try:
        with torch.no_grad():

            def run(ids: Any, hs: list[Any]) -> Any:
                hidden = model._draft_backbone(ids, hs, batch["loss_mask"])[0]
                return hidden.view(-1, bs, hidden.shape[-1]).float()

            base = run(batch["input_ids"], batch["hidden_states_list"])
            again = run(batch["input_ids"], batch["hidden_states_list"])
            finite = bool(torch.isfinite(base).all())
            floor = float((base - again).abs().max())
            valid = keep[0].nonzero().flatten().tolist()
            pos = anchors[0]
            j = next(i for i in valid[len(valid) // 2 :] if int(pos[i]) > 0)
            a_j = int(pos[j])

            ids = batch["input_ids"].clone()
            ids[0, a_j] = (ids[0, a_j] + 7919) % regular_vocab
            diff_tok = (run(ids, batch["hidden_states_list"]) - base).abs().amax(dim=(1, 2))
            others = torch.ones_like(diff_tok, dtype=torch.bool)
            others[j] = False
            tok_ok = float(diff_tok[j]) > 0 and float(diff_tok[others].max()) == 0.0

            gen = torch.Generator(device=base.device).manual_seed(seed + 1)
            hs = [h.clone() for h in batch["hidden_states_list"]]
            for h in hs:
                h[0, a_j] = torch.randn(h.shape[-1], device=h.device, generator=gen).to(h.dtype) * 4
            diff_ctx = (run(batch["input_ids"], hs) - base).abs().amax(dim=(1, 2))
            sees = keep[0] & (pos > a_j)  # blocks whose context window (kv < anchor) contains a_j
            blind = ~sees
            ctx_ok = float(diff_ctx[blind].max()) == 0.0 and bool((diff_ctx[sees] > 0).all())
    finally:
        unpin_anchors(model)
    report.check(
        "block_isolation",
        finite and floor == 0.0 and tok_ok and ctx_ok,
        seq_len=batch["seq_len"],
        num_blocks=int(keep.numel()),
        valid_blocks=len(valid),
        outputs_finite=finite,
        repeat_run_max_abs_diff=floor,
        perturbed_block=j,
        perturbed_anchor_pos=a_j,
        anchor_token_perturbation={
            "own_block_max_abs_diff": float(diff_tok[j]),
            "other_blocks_max_abs_diff": float(diff_tok[others].max()),
        },
        context_perturbation={
            "blocks_that_see_it": int(sees.sum()),
            "min_diff_over_seeing_blocks": float(diff_ctx[sees].min()) if bool(sees.any()) else None,
            "max_diff_over_blind_blocks": float(diff_ctx[blind].max()),
        },
    )


def gradient_check(torch: Any, report: GateReport, method: str, draft: Any, target_head: Any) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    nonfinite, zero, frozen_with_grad = [], [], []
    for name, param in draft.named_parameters():
        group = param_group(name)
        entry = groups.setdefault(group, {"tensors": 0, "numel": 0, "grad_norm_sq": 0.0})
        entry["tensors"] += 1
        entry["numel"] += param.numel()
        if not param.requires_grad:
            if param.grad is not None:
                frozen_with_grad.append(name)
            continue
        if param.grad is None:
            zero.append(name + " (grad is None)")
            continue
        grad = param.grad.float()
        if not bool(torch.isfinite(grad).all()):
            nonfinite.append(name)
            continue
        norm_sq = float(grad.pow(2).sum())
        entry["grad_norm_sq"] += norm_sq
        if norm_sq == 0.0:
            zero.append(name)
    for name, param in target_head.named_parameters():
        if param.requires_grad or param.grad is not None:
            frozen_with_grad.append("target_head." + name)
    summary = {
        g: {"tensors": e["tensors"], "numel": e["numel"], "grad_norm": math.sqrt(e["grad_norm_sq"])}
        for g, e in groups.items()
    }
    required = ("backbone", *METHODS[method]["head_groups"])
    missing_groups = [g for g in required if g not in groups or summary[g]["grad_norm"] == 0.0]
    report.check(
        "gradients",
        not nonfinite and not zero and not frozen_with_grad and not missing_groups,
        groups=summary,
        nonfinite=nonfinite,
        zero_or_missing=zero,
        frozen_with_grad=frozen_with_grad,
        required_groups_without_grad=missing_groups,
        embedding_frozen=bool(not draft.embed_tokens.weight.requires_grad),
    )
    return summary


#: The Quark sitecustomize's DFlash2 CE/L1 observable (``QSD_DFLASH2_COMPONENTS=1``) adds these
#: ``loss_components`` to TorchSpec's selector loss; the gate then checks them against alpha probes.
OBSERVABLE_COMPONENTS = ("ce_loss", "l1_loss")
#: Relative tolerance between the observable and the alpha probes (BF16 per-token terms, other sum order).
OBSERVABLE_RTOL = 0.02


def components_observable(method: str) -> bool:
    return method == "dflash2" and os.environ.get("QSD_DFLASH2_COMPONENTS") == "1"


def loss_components(model: Any, target_head: Any, batch: dict[str, Any], method: str, torch: Any) -> dict[str, float]:
    """DFlash2 logs only selector_loss; recover the CE and L1 terms with alpha probes.

    With the Quark observable armed, the same weights give ``observed_ce``/``observed_l1`` for comparison."""
    if method != "dflash2":
        return {}
    saved = (model.ce_loss_alpha, model.l1_loss_alpha)
    values = {}
    observed: dict[str, float] = {}
    try:
        with torch.no_grad():
            if components_observable(method):
                components = forward(model, target_head, batch)[5]
                observed = {
                    f"observed_{key.split('_')[0]}": float(components[key][0]) / max(float(components[key][1]), 1e-6)
                    for key in OBSERVABLE_COMPONENTS
                    if key in components
                }
            for key, (ce, l1) in {"ce+sel": (1.0, 0.0), "l1+sel": (0.0, 1.0), "sel": (0.0, 0.0)}.items():
                model.ce_loss_alpha, model.l1_loss_alpha = ce, l1
                values[key] = float(forward(model, target_head, batch)[0])
    finally:
        model.ce_loss_alpha, model.l1_loss_alpha = saved
    return {
        "ce_term": values["ce+sel"] - values["sel"],
        "l1_term": values["l1+sel"] - values["sel"],
        "selector_term": values["sel"],
        **observed,
    }


def run_gpu_gate(args: argparse.Namespace, report: GateReport, static: dict[str, Any]) -> None:
    os.environ.setdefault("TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS", "ATEN,TRITON")
    import torch
    from torchspec.models.dflash2 import DFlash2Model
    from torchspec.models.draft.auto import AutoDraftModelConfig
    from torchspec.models.draft.dflash2 import DFlash2DraftModel
    from torchspec.models.draft.dspark import DSparkDraftModel
    from torchspec.models.dspark import DSparkModel
    from torchspec.models.target.target_utils import TargetLMHead
    from torchspec.training.optimizer import BF16Optimizer

    profile = METHODS[args.method]
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    report.data["env"] = environment(torch, device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # --- build exactly like DFlashTrainer.init_model (rank 0: CPU init, embedding, freeze, bf16)
    t0 = time.perf_counter()
    cfg = AutoDraftModelConfig.from_file(args.draft_config)
    if type(cfg).__name__ != profile["config_class"]:
        raise TypeError(f"draft JSON resolved to {type(cfg).__name__}, expected {profile['config_class']}")
    with torch.device("cpu"):
        draft = DSparkDraftModel(cfg) if args.method == "dspark" else DFlash2DraftModel(cfg)
    draft.load_embedding(args.target, embedding_key=args.embedding_key)
    draft.freeze_embedding()
    draft = draft.to(torch.bfloat16)
    loss_cfg = dict(profile["loss"])
    block_size = static["block_size"]
    if args.method == "dspark":
        model = DSparkModel(draft_model=draft, block_size=block_size, num_anchors=args.num_anchors, **loss_cfg)
    else:
        model = DFlash2Model(draft_model=draft, block_size=block_size, num_anchors=args.num_anchors, **loss_cfg)
    model = model.to(device).train()
    target_head = TargetLMHead.from_pretrained(
        args.target,
        lm_head_key=static["lm_head_key"],
        norm_key=args.norm_key,
        load_norm=True,
        device=str(device),
        dtype=torch.bfloat16,
    )
    trainable = sum(p.numel() for p in draft.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in draft.parameters() if not p.requires_grad)
    tied_equal = bool(torch.equal(target_head.lm_head.weight, draft.embed_tokens.weight))
    # Tied: the LM head is the embedding. Untied: a separate head of the embedding's shape.
    lm_head_ok = (
        tied_equal
        if static["tied"]
        else tuple(target_head.lm_head.weight.shape) == tuple(draft.embed_tokens.weight.shape)
    )
    mask_row_norm = float(draft.embed_tokens.weight[draft.mask_token_id].float().norm())
    layer_ids = list(getattr(cfg, "target_layer_ids", []) or [])
    head_dim = getattr(draft.layers[0].self_attn, "head_dim", None)
    build_ok = (
        lm_head_ok
        and target_head.norm is not None
        and layer_ids == static["taps"]
        and head_dim == static["raw"].get("head_dim")
        and int(draft.num_target_layers) == len(static["taps"])
        and int(model.block_size) == block_size
        and mask_row_norm > 0
    )
    report.check(
        "build_and_load",
        build_ok,
        config_class=type(cfg).__name__,
        trainable_params=trainable,
        frozen_params=frozen,
        lm_head_equals_embedding=tied_equal,
        tie_word_embeddings=static["tied"],
        verifier_norm_loaded=target_head.norm is not None,
        target_layer_ids=layer_ids,
        attention_head_dim=head_dim,
        draft_num_target_layers=int(draft.num_target_layers),
        block_size=int(model.block_size),
        mask_token_row_norm=mask_row_norm,
        loss_config=loss_cfg,
        uses_target_hidden_states=bool(model.uses_target_hidden_states),
        build_s=round(time.perf_counter() - t0, 2),
    )

    hidden, n_taps = int(cfg.hidden_size), len(static["taps"])
    iso_batch = make_batch(torch, 768, hidden, n_taps, args.seed + 11, device, args.regular_vocab)
    isolation_check(torch, report, model, iso_batch, args.seed, args.regular_vocab)
    del iso_batch

    seq_len = int(args.seq_len or profile["default_seq_len"])
    batch = make_batch(torch, seq_len, hidden, n_taps, args.seed + 1, device, args.regular_vocab)
    report.data["main_batch"] = {"seq_len": seq_len, "supervised_tokens": batch["supervised_tokens"]}
    anchors, keep = fixed_anchors(model, batch, args.seed + 2)
    pin_anchors(model, anchors, keep)

    total_steps = args.steps + 8
    optimizer = BF16Optimizer(
        draft,
        lr=args.learning_rate,
        weight_decay=0.0,
        max_grad_norm=MAX_GRAD_NORM,
        total_steps=total_steps,
        warmup_ratio=0.0,
        decay_style="cosine",
        min_lr=0.0,
    )

    # --- step 1: compile + forward/backward + checks + one optimizer step
    sync = torch.cuda.synchronize
    sync(device)
    t_start = time.perf_counter()
    outputs = forward(model, target_head, batch)
    sync(device)
    t_fwd = time.perf_counter()
    loss, accuracy, loss_pp, acc_pp, count_pp, components, (numerator, denominator) = outputs
    loss.backward()
    sync(device)
    t_bwd = time.perf_counter()
    comp_values = {k: float(v[0]) / max(float(v[1]), 1e-6) for k, v in components.items()}
    loss_value = float(loss)
    finite = math.isfinite(loss_value) and all(math.isfinite(v) for v in comp_values.values())
    expected_components = set(profile["component_keys"]) | (
        set(OBSERVABLE_COMPONENTS) if components_observable(args.method) else set()
    )
    report.check(
        "forward_backward_compiled",
        finite and set(comp_values) == expected_components and loss_value > 0 and float(denominator) > 0,
        loss=loss_value,
        accuracy=float(accuracy),
        components=comp_values,
        loss_denominator=float(denominator),
        supervised_count_per_position=[float(x) for x in count_pp],
        first_forward_s=round(t_fwd - t_start, 2),
        first_backward_s=round(t_bwd - t_fwd, 2),
    )
    gradient_check(torch, report, args.method, draft, target_head)

    master_before = [p.detach().clone() for p in optimizer.fp32_params]
    model_before = [p.detach().clone() for p in optimizer.model_params]
    names = [n for n, p in draft.named_parameters() if p.requires_grad]
    lr_before = optimizer.get_learning_rate()
    grad_norm = optimizer.step()
    sync(device)
    t_opt = time.perf_counter()
    found_inf = float(optimizer.optimizer.found_inf)
    states = [optimizer.optimizer.state.get(p, {}) for p in optimizer.fp32_params]
    with_moments = sum(1 for s in states if "exp_avg" in s and "exp_avg_sq" in s)
    moment_norm = math.sqrt(sum(float(s["exp_avg"].float().pow(2).sum()) for s in states if "exp_avg" in s))
    master_changed = [not torch.equal(a, b) for a, b in zip(master_before, optimizer.fp32_params, strict=True)]
    model_changed = [not torch.equal(a, b) for a, b in zip(model_before, optimizer.model_params, strict=True)]
    changed_groups: dict[str, list[int]] = {}
    for name, m_changed in zip(names, model_changed, strict=True):
        counts = changed_groups.setdefault(param_group(name), [0, 0])
        counts[0] += int(m_changed)
        counts[1] += 1
    groups_unchanged = [g for g, (changed, _total) in changed_groups.items() if changed == 0]
    del master_before, model_before
    step_counts = sorted({int(float(s["step"])) for s in states if "step" in s})
    report.check(
        "bf16_optimizer_fused_adamw_step",
        math.isfinite(float(grad_norm))
        and found_inf == 0.0
        and lr_before > 0
        and with_moments == len(states)
        and moment_norm > 0
        and all(master_changed)
        and not groups_unchanged
        and step_counts == [1],
        grad_norm_before_clip=float(grad_norm),
        found_inf=found_inf,
        lr_used=lr_before,
        fused=bool(optimizer.optimizer.defaults.get("fused")),
        param_states_with_moments=f"{with_moments}/{len(states)}",
        exp_avg_norm=moment_norm,
        adam_step_values=step_counts,
        fp32_master_changed=f"{sum(master_changed)}/{len(master_changed)}",
        bf16_model_changed=f"{sum(model_changed)}/{len(model_changed)}",
        bf16_changed_per_group={g: f"{c}/{t}" for g, (c, t) in changed_groups.items()},
        first_optimizer_step_s=round(t_opt - t_bwd, 2),
        first_full_step_s=round(t_opt - t_start, 2),
    )
    report.data["first_step_components"] = comp_values
    report.data["dflash2_loss_terms"] = loss_components(model, target_head, batch, args.method, torch)
    if args.method == "dflash2":
        terms = report.data["dflash2_loss_terms"]
        report.check(
            "dflash2_ce_l1_selector_terms",
            all(math.isfinite(v) and v > 0 for v in terms.values()),
            **terms,
        )
        if components_observable(args.method):
            pairs = (("observed_ce", "ce_term"), ("observed_l1", "l1_term"))
            report.check(
                "dflash2_ce_l1_observable_matches_probes",
                all(
                    key in terms and math.isclose(terms[key], terms[probe], rel_tol=OBSERVABLE_RTOL)
                    for key, probe in pairs
                ),
                rel_tol=OBSERVABLE_RTOL,
                **{key: terms.get(key) for key, _ in pairs},
            )

    # --- timed steps on the fixed batch (fixed anchors -> loss must fall)
    for group in optimizer.optimizer.param_groups:
        group["max_lr"] = OVERFIT_LR  # LRSchedulerWithWarmup reads a per-group max_lr first
    torch.cuda.reset_peak_memory_stats(device)
    losses = [loss_value]
    step_s, fwd_ms, bwd_ms, opt_ms = [], [], [], []
    for _ in range(args.steps):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        sync(device)
        t0 = time.perf_counter()
        events[0].record()
        out = forward(model, target_head, batch)
        events[1].record()
        out[0].backward()
        events[2].record()
        gn = optimizer.step()
        events[3].record()
        sync(device)
        step_s.append(time.perf_counter() - t0)
        fwd_ms.append(events[0].elapsed_time(events[1]))
        bwd_ms.append(events[1].elapsed_time(events[2]))
        opt_ms.append(events[2].elapsed_time(events[3]))
        losses.append(float(out[0]))
        if not (math.isfinite(losses[-1]) and math.isfinite(float(gn))):
            break
    peak_alloc = torch.cuda.max_memory_allocated(device) / 2**30
    peak_reserved = torch.cuda.max_memory_reserved(device) / 2**30
    median_step = statistics.median(step_s)
    report.data["timing"] = {
        "seq_len": seq_len,
        "num_anchors": args.num_anchors,
        "block_size": block_size,
        "timed_steps": len(step_s),
        "step_s_median": round(median_step, 4),
        "step_s_all": [round(s, 4) for s in step_s],
        "forward_ms_median": round(statistics.median(fwd_ms), 1),
        "backward_ms_median": round(statistics.median(bwd_ms), 1),
        "optimizer_ms_median": round(statistics.median(opt_ms), 1),
        "samples_per_s_single_gpu": round(1.0 / median_step, 3),
        "target_tokens_per_s_single_gpu": round(seq_len / median_step, 1),
    }
    report.data["memory"] = {"peak_allocated_gib": round(peak_alloc, 2), "peak_reserved_gib": round(peak_reserved, 2)}
    all_finite = all(math.isfinite(x) for x in losses)
    report.check(
        "fixed_batch_loss_decreases",
        all_finite and len(losses) == args.steps + 1 and losses[-1] < losses[0],
        losses=[round(x, 5) for x in losses],
        peak_lr=OVERFIT_LR,
    )
    unpin_anchors(model)

    # --- other lengths: dynamic-shape recompiles and partially empty anchor slots
    extra = []
    for k, length in enumerate((700, max(300, int(seq_len * 0.6) + 37))):
        small = make_batch(torch, length, hidden, n_taps, args.seed + 100 + k, device, args.regular_vocab)
        sync(device)
        t0 = time.perf_counter()
        out = forward(model, target_head, small)
        out[0].backward()
        gn = optimizer.step()
        sync(device)
        extra.append(
            {
                "seq_len": length,
                "loss": float(out[0]),
                "grad_norm": float(gn),
                "found_inf": float(optimizer.optimizer.found_inf),
                "step_s_incl_recompile": round(time.perf_counter() - t0, 2),
            }
        )
        del small
    report.check(
        "dynamic_shapes_and_empty_anchor_slots",
        all(math.isfinite(e["loss"]) and math.isfinite(e["grad_norm"]) and e["found_inf"] == 0 for e in extra),
        steps=extra,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.flex_probe_only:
        return flex_probe_main(args)
    out_path = Path(args.out)
    report = GateReport(out_path)
    report.data["args"] = vars(args)
    report.data["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.perf_counter()
    try:
        static = static_checks(args, report)
        if report.passed and flex_reference_check(args, report):
            run_gpu_gate(args, report, static)
        else:
            report.data["skipped"] = "GPU training checks skipped after a failed prerequisite check"
    except Exception as exc:  # any crash is a gate failure, recorded with its traceback
        report.check("gate_crashed", False, error=repr(exc), traceback=traceback.format_exc()[-4000:])
    report.data["wall_s"] = round(time.perf_counter() - t0, 1)
    report.write()
    log = logger.info if report.passed else logger.error
    log(f"[gpu_gate] {'PASSED' if report.passed else 'FAILED'} -> {out_path}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
