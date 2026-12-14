#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Export a calibrated W4A8 SVDQuant checkpoint for MiniMax-H3.

``SVDQuantProcessor`` drives a *diffusers* pipeline and rewrites ``nn.Linear``
modules in place.  MiniMax-H3 has no diffusers implementation (the Hugging Face
repository ships no modeling code) and vLLM-Omni builds the DiT out of vLLM
``LinearBase`` subclasses with pre-fused QKV and gate/up projections, so neither
requirement holds.  This example therefore applies Quark's SVDQuant math
directly to the transformer's safetensors, layer by layer, and writes the result
in the layout vLLM-Omni's ``quark_svdquant`` loader expects.

The decomposition is Quark's, with ``use_gptq=False`` and ``search_alpha=False``
(see ``quark/torch/algorithm/svdquant/svdquant.py``)::

    s   = clamp(act_max^alpha / colmax(|W|)^(1-alpha), 1e-5, 1e5)   # smoothing
    Ws  = W * s                                                     # per column
    L1, L2, _ = _svd_decompose(Ws, rank)
    Rw  = (Ws - L2 @ L1) / s                                        # fold back
    L1  = L1 / s

so that ``Rw @ x + L2 @ (L1 @ x) == W @ x`` holds exactly.  ``Rw`` is the operand
the FlyDSL A8W4 kernel quantizes to MXFP4 at load time and ``L2``/``L1`` are the
BF16 low-rank branch its epilogue adds back.  ``act_max`` comes from
``calibrate.py``; smoothing is the only place calibration enters, and it is what
makes the residual quantize well.

Fused layers get one *shared* smoothing vector, because every output partition
sees the same input, but an *independent* rank-R factorization per partition,
assembled block-diagonally.  That is what the loader unpacks: it sizes
``proj_up`` as ``(sum(output_partition_sizes), svd_rank * len(output_partition_sizes))``
and narrows it back along the output axis.

Run ``verify_export_math.py`` to check the math against Quark's own
implementation, and see ``README.md`` for the full recipe.

Usage (needs a GPU: ~365 exact SVDs of up to 21504 x 5376)::

    python export_minimax_h3_svdquant.py \
        --model /models/MiniMax-H3/FL2VA \
        --calib calib/absmax.rank0.pt \
        --out /models/MiniMax-H3-svdquant
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Reused rather than reimplemented so this example cannot drift away from the
# algorithm it is meant to reproduce.
from quark.torch.algorithm.svdquant.svdquant import _svd_decompose

# Every vLLM ``LinearBase`` in ``MiniMaxH3DiTModel`` that is constructed with a
# real quant_config.  ``time_embedder``, ``final_layer.{video,audio}_out`` and
# the two ``*_patch_proj`` layers pass ``quant_config=None``, so the quantizer
# never sees them and this exporter must not touch them either.
QUANTIZED = re.compile(
    r"^(?:token_refiner\.)?blocks\.\d+\.(?:attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))$"
    r"|^blocks\.\d+\.adaln_proj\.linear$"
    r"|^final_layer\.adaln_proj\.linear$"
    r"|^condition_proj$"
)

# Fused layers, matching how the model builds them: ``QKVParallelLinear``
# (q, k, v) and ``MergedColumnParallelLinear`` (gate, up).
QKV = re.compile(r"\.attn\.qkv_proj$")
FC1 = re.compile(r"\.mlp\.fc1$")

# The FlyDSL A8W4 kernel's shape gates, inlined so the exporter runs without
# importing vLLM-Omni (which would pull in the whole engine).  Keep in sync with
# ``vllm_omni/quantization/flydsl_w4a8.py``.
_K_MULTIPLE = 256
_DIM_MULTIPLE = 32
_SVD_DIM_MULTIPLE = 256


def supports_shape(in_features: int, out_features: int) -> bool:
    """Whether the plain W4A8 kernel can tile this shape."""
    return in_features >= _K_MULTIPLE and in_features % _K_MULTIPLE == 0 and out_features % _DIM_MULTIPLE == 0


def supports_svd_shape(in_features: int, out_features: int) -> bool:
    """Whether the fused SVD epilogue can tile this shape."""
    return (
        in_features >= _SVD_DIM_MULTIPLE
        and out_features >= _SVD_DIM_MULTIPLE
        and in_features % _SVD_DIM_MULTIPLE == 0
        and out_features % _SVD_DIM_MULTIPLE == 0
    )


def qkv_permutation(out_features: int, num_heads: int, head_dim: int) -> torch.Tensor:
    """Row indices that turn the grouped checkpoint layout into ``[Q; K; V]``.

    Mirrors ``_reorder_grouped_qkv_to_qkv`` in vLLM-Omni's H3 transformer, which
    the loader applies to ``.attn.qkv_proj.weight`` on the way in.  Expressing it
    as an explicit permutation lets us invert it for the residual we write back.
    """
    per_group = 3 * head_dim
    if out_features != num_heads * per_group:
        raise ValueError(f"qkv out_features {out_features} != {num_heads} x {per_group}")
    idx = torch.arange(out_features).reshape(num_heads, per_group)
    q, k, v = idx.split([head_dim, head_dim, head_dim], dim=1)
    return torch.cat([q.reshape(-1), k.reshape(-1), v.reshape(-1)])


def partition_sizes(name: str, out_features: int) -> list[int]:
    """Output partitions of a (possibly fused) layer."""
    if QKV.search(name):
        return [out_features // 3] * 3
    if FC1.search(name):
        return [out_features // 2] * 2
    return [out_features]


def smooth_factor(weight: torch.Tensor, act_max: torch.Tensor, alpha: float) -> torch.Tensor:
    """Quark's per-input-channel SmoothQuant vector.

    Equivalent to ``ActivationSmoother.compute_smooth_factors``, which cannot be
    reused directly because it walks ``named_modules()`` and this exporter never
    builds the model.  ``verify_export_math.py`` asserts the two agree.
    """
    weight_max = weight.abs().amax(dim=0).clamp(min=1e-5)
    s = act_max.clamp(min=1e-8).pow(alpha) / weight_max.pow(1.0 - alpha)
    return s.clamp(min=1e-5, max=1e5)


def svdquant_layer(
    weight: torch.Tensor,
    act_max: torch.Tensor,
    parts: list[int],
    rank: int,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(residual, proj_down, proj_up)`` in float32, model row order.

    ``weight`` is ``(out, in)`` already in the model's row order.  ``proj_up`` is
    block diagonal over the output partitions and ``proj_down`` stacks their
    ``L1`` blocks.
    """
    out_features, in_features = weight.shape
    s = smooth_factor(weight, act_max, alpha)
    inv_s = 1.0 / s
    smoothed = weight * s.unsqueeze(0)

    rank_eff = rank * len(parts)
    residual = torch.empty_like(weight)
    proj_down = weight.new_zeros(rank_eff, in_features)
    proj_up = weight.new_zeros(out_features, rank_eff)

    row = 0
    for i, size in enumerate(parts):
        l1, l2, resid = _svd_decompose(smoothed[row : row + size], rank)
        # Fold 1/s into the residual and into L1 so nothing is needed at
        # runtime -- Quark sets smooth_factor=None on the wrapped module.
        residual[row : row + size] = resid * inv_s.unsqueeze(0)
        proj_down[i * rank : (i + 1) * rank] = l1 * inv_s.unsqueeze(0)
        proj_up[row : row + size, i * rank : (i + 1) * rank] = l2
        row += size

    return residual, proj_down, proj_up


def load_act_max(paths: list[Path]) -> dict[str, torch.Tensor]:
    """Max-reduce the per-worker capture shards into one dict."""
    merged: dict[str, torch.Tensor] = {}
    forwards = 0
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        forwards += int(payload.get("forwards", 0))
        for name, vec in payload["absmax"].items():
            prev = merged.get(name)
            merged[name] = vec.float() if prev is None else torch.maximum(prev, vec.float())
    print(f"calibration: {len(merged)} layers from {len(paths)} shard(s), {forwards} forwards")
    return merged


class ShardWriter:
    """Accumulate tensors and flush ``limit_gb``-sized safetensors shards.

    The transformer is ~62 GB once exported, so buffering all of it would need
    62 GB of host RAM.  The shard count is only known at the end, so files are
    numbered provisionally and renamed into the ``-of-NNNNN`` form by
    ``finalize``.
    """

    def __init__(self, out_dir: Path, limit_gb: float = 4.0) -> None:
        self.out_dir = out_dir
        self.limit = int(limit_gb * 2**30)
        self.buf: dict[str, torch.Tensor] = {}
        self.nbytes = 0
        self.names: list[list[str]] = []
        self.weight_map: dict[str, str] = {}
        self.total_bytes = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        self.buf[name] = tensor
        self.nbytes += tensor.numel() * tensor.element_size()
        if self.nbytes >= self.limit:
            self.flush()

    def _partial(self, i: int) -> Path:
        return self.out_dir / f"model-{i:05d}.partial.safetensors"

    def flush(self) -> None:
        if not self.buf:
            return
        i = len(self.names) + 1
        save_file(self.buf, str(self._partial(i)), metadata={"format": "pt"})
        self.names.append(list(self.buf))
        self.total_bytes += self.nbytes
        print(f"  shard {i}: {len(self.buf)} tensors, {self.nbytes / 2**30:.1f} GB", flush=True)
        self.buf, self.nbytes = {}, 0

    def finalize(self) -> None:
        self.flush()
        n = len(self.names)
        for i, names in enumerate(self.names, start=1):
            fname = f"model-{i:05d}-of-{n:05d}.safetensors"
            self._partial(i).rename(self.out_dir / fname)
            for name in names:
                self.weight_map[name] = fname
        (self.out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": self.total_bytes}, "weight_map": self.weight_map}, indent=2) + "\n"
        )


def iter_source_tensors(src: Path):
    """Yield ``(name, tensor)`` over the source transformer's shards, in index order."""
    index = json.loads((src / "model.safetensors.index.json").read_text())
    by_file: dict[str, list[str]] = {}
    for name, fname in index["weight_map"].items():
        by_file.setdefault(fname, []).append(name)
    for fname in sorted(by_file):
        with safe_open(str(src / fname), framework="pt", device="cpu") as fh:
            for name in sorted(by_file[fname]):
                yield name, fh.get_tensor(name)


def link_pipeline(model: Path, out: Path) -> Path:
    """Materialize a loadable model directory: symlink every component but the DiT.

    vLLM-Omni's H3 pipeline resolves the *repository root* and re-appends the
    partition itself, so the export has to reproduce that level -- otherwise the
    pipeline looks for ``<out>/FL2VA/model_index.json`` and fails.  Returns the
    transformer directory to write into.
    """
    if model.name in {"FL2VA", "Ref2VA"}:
        out = out / model.name
    out.mkdir(parents=True, exist_ok=True)
    for entry in sorted(model.iterdir()):
        if entry.name == "transformer":
            continue
        dest = out / entry.name
        if dest.is_symlink() or dest.exists():
            continue
        dest.symlink_to(entry)
    dst = out / "transformer"
    dst.mkdir(exist_ok=True)
    shutil.copy2(model / "transformer" / "config.json", dst / "config.json")
    return dst


def main() -> None:
    args = parse_args()
    model = Path(args.model)
    src = model / "transformer"
    out = Path(args.out)

    calib_paths = [Path(p) for p in sorted(glob.glob(args.calib))]
    if not calib_paths:
        raise SystemExit(f"no calibration shards matched {args.calib!r}; run calibrate.py first")
    act_max = load_act_max(calib_paths)

    dst = link_pipeline(model, out)
    cfg = json.loads((src / "config.json").read_text())
    num_heads, head_dim = cfg["num_attention_heads"], cfg["attention_head_dim"]

    writer = ShardWriter(dst, args.shard_gb)
    stats = {"svd": 0, "plain": 0, "skip": 0, "passthrough": 0, "missing_calib": 0}
    t0 = time.perf_counter()

    for name, tensor in iter_source_tensors(src):
        layer = name.rsplit(".", 1)[0] if name.endswith((".weight", ".bias")) else None
        if layer is None or not name.endswith(".weight") or not QUANTIZED.match(layer):
            writer.add(name, tensor)
            stats["passthrough"] += 1
            continue

        out_features, in_features = tensor.shape
        if not supports_svd_shape(in_features, out_features):
            # The loader routes these to plain W4A8, or to BF16 when even that
            # shape gate fails; either way the stock weight is what it wants.
            stats["plain" if supports_shape(in_features, out_features) else "skip"] += 1
            writer.add(name, tensor)
            continue

        vec = act_max.get(layer)
        if vec is None:
            stats["missing_calib"] += 1
            print(f"  !! no calibration for {layer}; writing stock weight", flush=True)
            writer.add(name, tensor)
            continue

        is_qkv = bool(QKV.search(layer))
        perm = qkv_permutation(out_features, num_heads, head_dim) if is_qkv else None

        w = tensor.to(device=args.device, dtype=torch.float32)
        if perm is not None:
            w = w[perm.to(w.device)]
        residual, proj_down, proj_up = svdquant_layer(
            w,
            vec.to(w.device, torch.float32),
            partition_sizes(layer, out_features),
            args.rank,
            args.alpha,
        )
        if perm is not None:
            # The loader re-applies the grouped->QKV reorder to ``.weight``, so
            # the residual goes back to disk in grouped order.  ``proj_up`` is
            # not reordered by the loader, so it stays in [Q; K; V] order --
            # which is also the order the fused-module loader splits it in.
            inv = torch.argsort(perm).to(residual.device)
            residual = residual[inv]

        writer.add(name, residual.to(tensor.dtype).cpu())
        writer.add(f"{layer}.proj_down", proj_down.to(tensor.dtype).cpu())
        writer.add(f"{layer}.proj_up", proj_up.to(tensor.dtype).cpu())
        stats["svd"] += 1
        if stats["svd"] % 25 == 0:
            print(f"  {stats['svd']} layers factorized  ({time.perf_counter() - t0:.0f}s)", flush=True)

    writer.finalize()

    (dst / "quant_config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "quark_svdquant",
                    "is_checkpoint_w4a8_serialized": True,
                    "quark_export_format": "bf16",
                    "svd_rank": args.rank,
                    "smooth_alpha": args.alpha,
                    "producer": "examples/torch/experimental/minimax_h3/export_minimax_h3_svdquant.py",
                    "calibration": {"source": [str(p) for p in calib_paths], "layers": len(act_max)},
                }
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\n{stats}\n-> {out}  ({time.perf_counter() - t0:.0f}s)")
    if stats["missing_calib"]:
        raise SystemExit(
            f"{stats['missing_calib']} SVD-eligible layers had no calibration statistics; the checkpoint is incomplete."
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Source partition directory, e.g. /models/MiniMax-H3/FL2VA")
    p.add_argument("--out", required=True, help="Destination directory for the exported checkpoint")
    p.add_argument("--calib", required=True, help="Capture shard glob, e.g. 'calib/absmax.rank*.pt'")
    p.add_argument("--rank", type=int, default=32, help="Matches SVDQuantConfig's svd_rank default.")
    p.add_argument("--alpha", type=float, default=0.5, help="SmoothQuant migration strength.")
    p.add_argument("--device", default="cuda", help="Exact SVD is ~100x faster on the GPU.")
    p.add_argument("--shard-gb", type=float, default=4.0, help="Approximate output shard size.")
    return p.parse_args()


if __name__ == "__main__":
    main()
