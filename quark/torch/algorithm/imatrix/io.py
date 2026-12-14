#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Imatrix file: safetensors keyed by module name, holding ``E[x^2]`` per input channel as float32. llama.cpp's GGUF
and legacy ``.dat`` imatrix files are read too, with ``llama-quantize``'s arithmetic; they are keyed by llama.cpp tensor
name (see `llamacpp_entry`). `export_llamacpp_imatrix` writes a Quark imatrix as llama.cpp's GGUF imatrix.

The formats and the reading rules are llama.cpp's (https://github.com/ggml-org/llama.cpp) at ``749f688fc``:
``common/imatrix-loader.cpp``, ``tools/quantize/quantize.cpp`` (``load_imatrix``) and ``tools/imatrix/imatrix.cpp``."""

from __future__ import annotations

import json
import os
import re
import struct

import torch

from quark.common.utils.import_utils import is_gguf_available_and_minimum_version, is_safetensors_available

if is_gguf_available_and_minimum_version():
    import gguf  # type: ignore
if is_safetensors_available():
    from safetensors import safe_open
    from safetensors.torch import save_file

__all__ = ["save_imatrix", "load_imatrix", "load_module_imatrix", "export_llamacpp_imatrix", "llamacpp_entry"]

COUNTS_METADATA_KEY = "quark_imatrix_counts"
FORMAT_METADATA_KEY = "quark_imatrix_format"
FORMAT_VERSION = "1"


def save_imatrix(
    path: str,
    data: dict[str, torch.Tensor],
    counts: dict[str, int] | None = None,
    metadata: dict[str, str] | None = None,
) -> None:
    if not is_safetensors_available():
        raise ImportError("Saving an imatrix requires `safetensors`. Install it with `pip install safetensors`.")

    meta = {FORMAT_METADATA_KEY: FORMAT_VERSION, **(metadata or {})}
    if counts:
        meta[COUNTS_METADATA_KEY] = json.dumps(counts)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_file({k: v.contiguous().to(torch.float32).cpu() for k, v in data.items()}, path, metadata=meta)


def load_imatrix(path: str, prior_count: int = 0) -> dict[str, torch.Tensor]:
    """The entries of ``path`` keyed as stored. ``prior_count`` virtual rows of value 1 are added to every entry of a
    GGUF file, ``(in_sum2 + prior_count) / (counts + prior_count)``: not llama.cpp's arithmetic, but 1 reproduces the
    GGUF files Unsloth publishes (e.g. ``UD-Q4_K_XL``)."""
    with open(path, "rb") as f:
        head = f.read(9)
    if head[:4] == b"GGUF":
        return _load_gguf(path, prior_count)
    if prior_count:
        raise ValueError(f"`prior_count` needs the per-entry counts of a GGUF imatrix; {path} is not one.")
    if head[8:] != b"{":  # safetensors starts with its u64 header length, then the JSON header
        return _load_legacy_dat(path)
    if not is_safetensors_available():
        raise ImportError("Loading an imatrix requires `safetensors`. Install it with `pip install safetensors`.")

    with safe_open(path, framework="pt") as f:  # type: ignore[no-untyped-call]
        # A future format may store a different statistic, so it must not be read as this one.
        written = (f.metadata() or {}).get(FORMAT_METADATA_KEY)
        if written is not None and written != FORMAT_VERSION:
            raise ValueError(f"{path} has imatrix format version {written!r}; this build reads {FORMAT_VERSION!r}.")
        return {key: f.get_tensor(key) for key in f.keys()}  # noqa: SIM118 - safe_open has no __iter__


def _load_gguf(path: str, prior_count: int) -> dict[str, torch.Tensor]:
    if not is_gguf_available_and_minimum_version():
        raise ImportError("Loading a GGUF imatrix requires `gguf`. Install it with `pip install gguf`.")

    # Memory maps: only the tensors of an imatrix are read, not those of a model GGUF passed by mistake.
    tensors = {t.name: t.data for t in gguf.GGUFReader(path).tensors}
    imatrix = {}
    for name, sums in tensors.items():
        if name.endswith(".in_sum2"):
            key = name.removesuffix(".in_sum2")
            # As llama.cpp: counts rounded half away from zero (`lround`), and importance 1 where a count is not
            # positive (an expert no token reached).
            counts = torch.tensor(tensors[f"{key}.counts"], dtype=torch.float64).reshape(-1, 1)
            counts = (counts.sign() * (counts.abs() + 0.5).floor()).float()
            sums = torch.tensor(sums).reshape(len(counts), -1)
            if prior_count:
                value = (sums + prior_count) / (counts + prior_count)
            else:
                value = torch.where(counts > 0, sums / counts, 1.0)
            # A fused MoE tensor has one count per expert and stays (n_expert, width).
            imatrix[key] = value.squeeze(0)
    return imatrix


def _load_legacy_dat(path: str) -> dict[str, torch.Tensor]:
    """Per entry the name, ``ncall`` and ``ncall * E[x^2]``; llama.cpp's optional trailer is ignored."""
    with open(path, "rb") as f:
        buf = bytearray(f.read())
    imatrix, offset = {}, 4
    for _ in range(struct.unpack_from("<i", buf)[0]):
        (size,) = struct.unpack_from("<i", buf, offset)
        name = buf[offset + 4 : offset + 4 + size].decode()
        ncall, nval = struct.unpack_from("<ii", buf, offset + 4 + size)
        if size < 0 or nval < 1:
            raise ValueError(f"{path} is neither a Quark nor a llama.cpp imatrix.")
        offset += 12 + size
        # llama.cpp divides by `ncall` only when it is positive.
        imatrix[name] = torch.frombuffer(buf, dtype=torch.float32, count=nval, offset=offset) / max(ncall, 1)
        offset += 4 * nval
    return imatrix


# A module under a decoder layer -> the llama.cpp tensors that see its input, its own first: a module the file has
# no entry for takes the entry of one that shares its input (q/k/v, gate/up).
_LLAMACPP_INPUTS = {
    "self_attn.q_proj": ("attn_q", "attn_qkv"),
    "self_attn.k_proj": ("attn_k", "attn_q", "attn_qkv"),
    "self_attn.v_proj": ("attn_v", "attn_q", "attn_qkv"),
    "self_attn.qkv_proj": ("attn_qkv",),  # Phi-3's fused q/k/v, which llama.cpp converts unchanged
    "self_attn.o_proj": ("attn_output",),
    "self_attn.dense": ("attn_output",),  # Phi-2
    "self_attn.gate_proj": ("attn_gate",),
    "mlp.gate_proj": ("ffn_gate",),
    "mlp.up_proj": ("ffn_up", "ffn_gate"),
    "mlp.down_proj": ("ffn_down",),
    "mlp.gate_up_proj": ("ffn_up",),  # Phi-3's and GLM-4's fused gate/up, likewise
    "mlp.fc1": ("ffn_up",),  # Phi-2
    "mlp.fc2": ("ffn_down",),
    "mlp.gate": ("ffn_gate_inp",),
    "mlp.router": ("ffn_gate_inp",),  # GPT-OSS
    "mlp.experts.*.gate_proj": ("ffn_gate_exps",),
    "mlp.experts.*.up_proj": ("ffn_up_exps", "ffn_gate_exps"),
    "mlp.experts.*.down_proj": ("ffn_down_exps",),
    "mlp.experts.*.gate_up_proj": ("ffn_gate_exps", "ffn_up_exps"),  # GPT-OSS: llama.cpp splits it into both
    "mlp.shared_expert.gate_proj": ("ffn_gate_shexp",),
    "mlp.shared_expert.up_proj": ("ffn_up_shexp", "ffn_gate_shexp"),
    "mlp.shared_expert.down_proj": ("ffn_down_shexp",),
    "mlp.shared_experts.gate_proj": ("ffn_gate_shexp",),  # DeepSeek-V3
    "mlp.shared_experts.up_proj": ("ffn_up_shexp", "ffn_gate_shexp"),
    "mlp.shared_experts.down_proj": ("ffn_down_shexp",),
    # Qwen3.5 linear attention. Not out_proj: llama.cpp reorders its input channels (the V heads).
    "linear_attn.in_proj_qkv": ("attn_qkv",),
    "linear_attn.in_proj_z": ("attn_gate",),
    "linear_attn.in_proj_a": ("ssm_alpha",),
    "linear_attn.in_proj_b": ("ssm_beta",),
}
# Modules llama.cpp's converter splits into every tensor of their entry; the export writes each of them.
_LLAMACPP_SPLIT = {"mlp.experts.*.gate_up_proj"}


def llamacpp_entry(
    imatrix: dict[str, torch.Tensor], name: str, width: int, model_decoder_layers: str
) -> torch.Tensor | None:
    """The entry for module ``name`` (``width`` input channels) in an imatrix keyed ``blk.N.<tensor>.weight``."""
    match = re.fullmatch(rf"{re.escape(model_decoder_layers)}\.(\d+)\.(.+)", name)
    if match is None:
        return None
    layer, module = match.groups()
    expert = re.search(r"\.experts\.(\d+)\.", module)
    for tensor in _LLAMACPP_INPUTS.get(re.sub(r"\.experts\.\d+\.", ".experts.*.", module), ()):
        value = imatrix.get(f"blk.{layer}.{tensor}.weight")
        if value is None:
            continue
        if expert:
            # A fused expert tensor is (n_expert, width), or flat expert-major in a file with one count (`.dat`).
            value = value if value.dim() == 2 else value.reshape(-1, width)
            if int(expert.group(1)) >= len(value):  # the file has fewer experts: no entry
                continue
            value = value[int(expert.group(1))]
        return value
    return None


def load_module_imatrix(
    path: str, widths: dict[str, int], model_decoder_layers: str = "model.layers", prior_count: int = 0
) -> dict[str, torch.Tensor]:
    """The entry of each module of ``widths`` (name -> input channels) that the Quark or llama.cpp imatrix at
    ``path`` has, keyed by module name; see `load_imatrix` for ``prior_count``."""
    imatrix = load_imatrix(path, prior_count)
    entries = {}
    for name, width in widths.items():
        value = imatrix[name] if name in imatrix else llamacpp_entry(imatrix, name, width, model_decoder_layers)
        if value is not None:
            entries[name] = value
    return entries


def export_llamacpp_imatrix(imatrix_path: str, output_path: str) -> list[str]:
    """Write the imatrix the `imatrix` collector wrote at ``imatrix_path`` as llama.cpp's GGUF imatrix, as
    `llama-imatrix` writes it (``in_sum2 = E[x^2] * counts``, experts stacked), for ``llama-quantize --imatrix``.

    Only the modules the collector recorded, those its config quantizes, are written: for ``llama-quantize``, collect
    with a config that quantizes every linear (the ``qwen3_5_moe`` template excludes attention: its file has the routed
    experts only). Returns the modules not mapped to a llama.cpp tensor (e.g. Qwen3.5's
    ``linear_attn.out_proj``), not written.
    """
    if not is_gguf_available_and_minimum_version():
        raise ImportError("Writing a GGUF imatrix requires `gguf`. Install it with `pip install gguf`.")

    imatrix = load_imatrix(imatrix_path)
    with safe_open(imatrix_path, framework="pt") as f:  # type: ignore[no-untyped-call]
        meta = f.metadata() or {}
    if COUNTS_METADATA_KEY not in meta:
        raise ValueError(f"{imatrix_path} has no row counts: it was not written by the `imatrix` collector.")
    counts = json.loads(meta[COUNTS_METADATA_KEY])
    layers = meta.get("model_decoder_layers", "model.layers")

    entries: dict[str, dict[int, str]] = {}  # llama.cpp tensor -> expert (0 if none) -> module
    skipped = []
    for name in imatrix:
        match = re.fullmatch(rf"{re.escape(layers)}\.(\d+)\.(.+)", name)
        layer, module = match.groups() if match else ("", "")
        pattern = re.sub(r"\.experts\.\d+\.", ".experts.*.", module)
        tensors = _LLAMACPP_INPUTS.get(pattern)
        if not tensors:
            skipped.append(name)
            continue
        expert = re.search(r"\.experts\.(\d+)\.", module)
        for tensor in tensors if pattern in _LLAMACPP_SPLIT else tensors[:1]:
            entries.setdefault(f"blk.{layer}.{tensor}.weight", {})[int(expert.group(1)) if expert else 0] = name

    # Every fused expert tensor has a row per expert: the largest expert number in the file + 1.
    n_experts = 1 + max((max(m) for t, m in entries.items() if t.endswith("_exps.weight")), default=0)
    num_batches = int(meta.get("num_batches", 1))
    writer = gguf.GGUFWriter(output_path, arch="")  # an empty string is not written: llama-imatrix writes no arch
    writer.add_type("imatrix")
    writer.add_array("imatrix.datasets", [os.path.basename(imatrix_path)])
    writer.add_uint32("imatrix.chunk_count", num_batches)
    writer.add_uint32("imatrix.chunk_size", max(counts.values()) // num_batches)
    for tensor, modules in sorted(entries.items()):
        # An expert no token reached keeps count 0, which llama.cpp reads as importance 1.
        n = n_experts if tensor.endswith("_exps.weight") else 1
        width = imatrix[modules[max(modules)]].numel()
        sums = torch.zeros(n, width, dtype=torch.float32, device="cpu")
        n_rows = torch.zeros(n, 1, dtype=torch.float32, device="cpu")
        for i, name in modules.items():
            sums[i], n_rows[i] = imatrix[name].double() * counts[name], counts[name]  # rounded once to float32
        # ggml drops trailing dimensions of size 1: a single matrix is 1-D.
        writer.add_tensor(f"{tensor}.in_sum2", (sums[0] if n == 1 else sums).numpy())
        writer.add_tensor(f"{tensor}.counts", (n_rows[0] if n == 1 else n_rows).numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return skipped
