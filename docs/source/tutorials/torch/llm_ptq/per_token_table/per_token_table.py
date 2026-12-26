#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# DeepSeekEngram._token_map() is adapted from build_compressed_token_map() in inference/engram.py of
# deepseek-ai/DeepSeek-V4.1-Flash (https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), which carries this notice:
#
#   MIT License
#
#   Copyright (c) 2023 DeepSeek
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
#
"""Per-token tables that replace a hashed n-gram embedding lookup (helper of the AMD Quark tutorial).

At every position the model reads rows of a large hashed n-gram table and concatenates them into a lookup output E:

* Qwen3.8-Flash-Next (PLE): 16 heads of 160 BF16 values; heads 0-7 hash (x_i, x_{i-1}), heads 8-15 hash
  (x_i, x_{i-1}, x_{i-2}); the context is reset after an EOS token.
* DeepSeek-V4.1-Flash (Engram, layers 1 and 14): 24 heads of 256 FP8 E4M3 values with E8M0 scales per 32 values;
  2-, 3- and 4-gram hashes (8 heads each) over compressed token ids; every document starts with BOS.

The per-token table U is keyed by the current token only (Qwen: token id; DeepSeek: compressed id):

    U[c] = mean of E over the calibration positions whose current token is c    (float64 sums, then float32 -> BF16)
    U[c] = fill row for classes that never occur    (Qwen: per-head table mean; DeepSeek: mean over all positions)

E depends only on token ids and on the table, so no forward pass and no GPU are needed: the rows are recomputed with
the model's hash and read from the memory-mapped safetensors files. Dependencies: numpy, ml_dtypes, sympy
(tokenizers for DeepSeek).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import islice
from typing import Any

import ml_dtypes
import numpy as np
import numpy.typing as npt
from sympy import isprime

Array = npt.NDArray[Any]
INDEX_FILE = "model.safetensors.index.json"

# ---------------------------------------------------------------------------------------------------- number formats


def bf16_bits_to_f32(bits: Array) -> Array:
    """uint16 BF16 bit patterns -> float32 (exact)."""
    return np.asarray(bits, np.uint16).view(ml_dtypes.bfloat16).astype(np.float32)


def f32_to_bf16_bits(x: Array) -> Array:
    """float32 -> BF16 bit patterns (uint16), round to nearest even; NaN stays NaN."""
    return np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).view(np.uint16)


_BYTES = np.arange(256, dtype=np.uint8)
FP8_E4M3_LUT = _BYTES.view(ml_dtypes.float8_e4m3fn).astype(np.float32)  # float32 value of every FP8 E4M3FN byte
E8M0_LUT = _BYTES.view(ml_dtypes.float8_e8m0fnu).astype(np.float32)  # 2**(s-127); byte 255 is NaN

# ---------------------------------------------------------------------------------------------------- safetensors

_NP_DTYPES = {
    "BF16": np.uint16,
    "F8_E4M3": np.uint8,
    "F8_E8M0": np.uint8,
    "U8": np.uint8,
    "I32": np.int32,
    "I64": np.int64,
    "F16": np.float16,
    "F32": np.float32,
    "F64": np.float64,
}


def read_header(path: str) -> tuple[dict[str, Any], int]:
    """(header dict, byte offset of the data section) of a safetensors file."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def weight_map(model_dir: str) -> dict[str, str]:
    """Tensor name -> file name, from the index or (without an index) from the safetensors headers."""
    index = os.path.join(model_dir, INDEX_FILE)
    if os.path.exists(index):
        with open(index) as f:
            return dict(json.load(f)["weight_map"])
    files = sorted(n for n in os.listdir(model_dir) if n.endswith(".safetensors"))
    return {k: n for n in files for k in read_header(os.path.join(model_dir, n))[0] if k != "__metadata__"}


def memmap_tensor(path: str, name: str, dtype: str | None = None) -> Array:
    """Memory-map one tensor (BF16 and FP8 as raw uint16 / uint8)."""
    header, base = read_header(path)
    meta = header[name]
    if dtype is not None and meta["dtype"] != dtype:
        raise ValueError(f"{name}: dtype {meta['dtype']}, expected {dtype}")
    np_dtype = np.dtype(_NP_DTYPES[meta["dtype"]])
    shape = tuple(meta["shape"])
    if int(np.prod(shape)) == 0:
        return np.zeros(shape, np_dtype)
    return np.memmap(path, dtype=np_dtype, mode="r", offset=base + meta["data_offsets"][0], shape=shape)


def _pack_header(header: dict[str, Any]) -> bytes:
    """Length-prefixed safetensors header (JSON padded with spaces to a multiple of 8 bytes)."""
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    return struct.pack("<Q", len(hb)) + hb


def write_safetensors(
    path: str, tensors: dict[str, tuple[str, Sequence[int], bytes]], metadata: dict | None = None
) -> None:
    """Write {name: (dtype string, shape, raw bytes)} as a safetensors file (temporary file + rename)."""
    header: dict[str, Any] = {"__metadata__": metadata} if metadata else {}
    off = 0
    for name, (dt, shape, raw) in tensors.items():
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    with open(path + ".tmp", "wb") as f:
        f.write(_pack_header(header))
        for _, _, raw in tensors.values():
            f.write(raw)
    os.replace(path + ".tmp", path)


def load_table(path: str) -> Array:
    """A per-token table as BF16 bit patterns (uint16): tensor *per_token_table.weight of a safetensors file (memory-mapped)."""
    name = next(k for k in read_header(path)[0] if k.endswith("per_token_table.weight"))
    return memmap_tensor(path, name, "BF16")


def _write_json(path: str, obj: Any, ensure_ascii: bool = True) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=ensure_ascii)
    os.replace(path + ".tmp", path)  # replaces a link left by an earlier run instead of writing through it


def rewrite_checkpoint(
    src: str, out: str, drop: Callable[[str], bool], link: str = "symlink", skip: Sequence[str] = ()
) -> tuple[dict[str, Any], list[str], dict[str, str]]:
    """Write <out> = <src> without the tensors for which drop(name) is true.

    Shards that hold dropped tensors are rewritten (other tensors byte for byte, header metadata kept) or omitted when
    nothing is left; every other entry of <src> (except the index and `skip`) is linked or copied (link: "symlink",
    "hardlink" or "copy"). Returns (index without the dropped names, dropped names, {shard: action}); the caller
    writes the index."""
    if os.path.realpath(out) == os.path.realpath(src):
        raise ValueError("the output directory must differ from the source checkpoint")
    index_path = os.path.join(src, INDEX_FILE)
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
    else:
        index = {"metadata": {}, "weight_map": weight_map(src)}
    wm = index["weight_map"]
    unsafe = sorted(n for n in set(wm.values()) if os.path.basename(n) != n or n in ("", ".", ".."))
    if unsafe:
        raise ValueError(f"unsafe shard name(s) in the index of {src}: {unsafe[:3]}")
    missing = sorted(n for n in set(wm.values()) if not os.path.exists(os.path.join(src, n)))
    if missing:
        raise FileNotFoundError(f"{len(missing)} shard(s) of the index are missing in {src}, e.g. {missing[:3]}")
    dropped = sorted(k for k in wm if drop(k))
    touched = {wm[k] for k in dropped}
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(src)):
        p, q = os.path.join(src, name), os.path.join(out, name)
        if name in touched or name == INDEX_FILE or name in skip or name.startswith(".") or os.path.lexists(q):
            continue
        if link == "symlink":
            os.symlink(os.path.abspath(p), q)
        elif os.path.isdir(p):
            shutil.copytree(p, q, copy_function=os.link if link == "hardlink" else shutil.copy2)
        else:
            (os.link if link == "hardlink" else shutil.copy2)(p, q)
    report = {}
    for shard in sorted(touched):
        header, base = read_header(os.path.join(src, shard))
        keep = [(k, v) for k, v in header.items() if k != "__metadata__" and not drop(k)]
        if not keep:
            report[shard] = "omitted (only dropped tensors)"
            continue
        new_header: dict[str, Any] = {"__metadata__": header["__metadata__"]} if "__metadata__" in header else {}
        off = 0
        for k, v in keep:
            a, b = v["data_offsets"]
            new_header[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + b - a]}
            off += b - a
        dst = os.path.join(out, shard)
        with open(os.path.join(src, shard), "rb") as fi, open(dst + ".tmp", "wb") as fo:
            fo.write(_pack_header(new_header))
            for _, v in keep:
                a, b = v["data_offsets"]
                fi.seek(base + a)
                for pos in range(a, b, 1 << 26):
                    fo.write(fi.read(min(1 << 26, b - pos)))
        os.replace(dst + ".tmp", dst)  # never writes through a link left by an earlier run
        report[shard] = f"rewritten ({sum(drop(k) for k in header)} tensors removed)"
    index["weight_map"] = {k: v for k, v in wm.items() if k not in set(dropped)}
    return index, dropped, report


# ---------------------------------------------------------------------------------------------------- shared core


def unique_rows(q: Array) -> tuple[Array, Array]:
    """Distinct rows of an int64 matrix in lexicographic order, with their multiplicities."""
    bits = max(1, int(q.max(initial=0)).bit_length())
    if bits * q.shape[1] <= 63:  # pack the row into one int64 key (column 0 most significant)
        key = q[:, 0].copy()
        for j in range(1, q.shape[1]):
            key = (key << bits) | q[:, j]
        _, first, counts = np.unique(key, return_index=True, return_counts=True)
        return q[first], counts
    return np.unique(q, axis=0, return_counts=True)


def _ordered_map(fn: Callable[[Any], Any], items: Iterable[Any], threads: int) -> Iterator[Any]:
    """map() on a thread pool; results come back in input order, at most 2 x threads in flight."""
    if threads <= 1:
        yield from map(fn, items)
        return
    with ThreadPoolExecutor(threads) as ex:
        pending: deque[Any] = deque()
        for item in items:
            pending.append(ex.submit(fn, item))
            if len(pending) >= 2 * threads:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


@dataclass
class TableSums:
    """float64 sums of the lookup output per class and table, int64 position counts per class."""

    sums: dict[int, Array]  # table (layer) id -> float64 [classes, n_cols * head_dim]
    counts: Array  # int64 [classes]
    classes: Array | None = None  # class ids of the rows when only a subset was accumulated
    positions: int = 0  # all positions read, also those outside a class subset
    documents: int = 0


class _Adapter:
    """What the shared build needs from a model: classes, contexts, hash and table reads."""

    layers: list[int]  # ids of the n-gram tables to accumulate
    groups: list[tuple[int, slice]]  # (context length, heads) per group of heads hashed from the same context
    n_classes: int
    vocab_size: int
    n_cols: int
    head_dim: int

    def prepare(self, ids: Array) -> Array:
        """Token ids of one document -> the positions the model sees."""
        return ids

    def contexts(self, x: Array, doc_start: Array) -> Array:
        """int64 [n, max context]: class of the current token, then its history (model padding rules applied)."""
        raise NotImplementedError

    def rows(self, layer: int, group: int, ctx: Array) -> Array:
        """int64 [m, heads in group]: table row ids of the distinct contexts ctx [m, context length]."""
        raise NotImplementedError

    def gather(self, layer: int, rows: Array) -> Array:
        """float32 [n, head_dim]: dequantized table rows (each distinct row read once, in sorted order)."""
        raise NotImplementedError

    def row_ids(self, ids: Sequence[int], layer: int | None = None) -> Array:
        """int64 [n, n_cols]: row ids at every position of one sequence (no BOS added)."""
        x = np.asarray(ids, np.int64)
        ctx = self.contexts(x, np.arange(len(x)) == 0)
        layer = self.layers[0] if layer is None else layer
        return np.concatenate([self.rows(layer, g, ctx[:, :n]) for g, (n, _) in enumerate(self.groups)], axis=1)

    def lookup(self, ids: Sequence[int], layer: int | None = None) -> Array:
        """float32 [n, n_cols * head_dim]: the lookup output E of the original model for one sequence."""
        layer = self.layers[0] if layer is None else layer
        r = self.row_ids(ids, layer)
        return self.gather(layer, r.reshape(-1)).reshape(len(r), -1)

    def _part_sums(self, L: int, g: int, uq: Array, cnt: Array, key: Array, ab: tuple[int, int]) -> tuple[Array, Array]:
        """Weighted lookup sums of the distinct contexts uq[a:b] per class (segments of the sorted keys)."""
        a, b = ab
        e = self.gather(L, self.rows(L, g, uq[a:b]).reshape(-1)).reshape(b - a, -1).astype(np.float64)
        e *= cnt[a:b, None]
        kk = key[a:b]
        seg = np.flatnonzero(np.concatenate([[True], kk[1:] != kk[:-1]]))
        return kk[seg], np.add.reduceat(e, seg, axis=0)

    def accumulate(
        self,
        documents: Iterable[Sequence[int]],
        classes: Sequence[int] | None = None,
        max_positions: int | None = None,
        chunk_positions: int = 4_000_000,
        threads: int = 8,
        part_size: int = 16384,
    ) -> TableSums:
        """Sum E per class over token-id documents (each document is an independent request).

        Documents are grouped into chunks of >= chunk_positions positions. Per chunk and head group, each distinct
        context is looked up once and weighted by its multiplicity (exact: dequantized values times an integer in
        float64). Results are merged in a fixed order, so they do not depend on `threads`. classes: accumulate only
        these class ids (spot checks of single rows). max_positions: stop after the chunk that reaches it."""
        width = self.n_cols * self.head_dim
        slot = None
        cls = None if classes is None else np.unique(np.asarray(classes, np.int64))
        if cls is not None:
            slot = np.full(self.n_classes, -1, np.int64)
            slot[cls] = np.arange(len(cls))
        k = self.n_classes if cls is None else len(cls)
        res = TableSums({L: np.zeros((k, width)) for L in self.layers}, np.zeros(k, np.int64), cls)

        def add_chunk(docs: list[Array]) -> None:
            x = np.concatenate(docs)
            start = np.zeros(len(x), bool)
            start[np.cumsum([0] + [len(d) for d in docs[:-1]])] = True
            ctx = self.contexts(x, start)
            res.positions += len(x)
            if slot is not None:
                ctx = ctx[slot[ctx[:, 0]] >= 0]
            res.counts += np.bincount(ctx[:, 0] if slot is None else slot[ctx[:, 0]], minlength=k)
            for g, (n, heads) in enumerate(self.groups):
                cols = slice(heads.start * self.head_dim, heads.stop * self.head_dim)
                uq, cnt = unique_rows(ctx[:, :n])  # sorted by the current class
                key = uq[:, 0] if slot is None else slot[uq[:, 0]]
                parts = [(a, min(a + part_size, len(uq))) for a in range(0, len(uq), part_size)]
                for L in self.layers:
                    for kk, red in _ordered_map(partial(self._part_sums, L, g, uq, cnt, key), parts, threads):
                        res.sums[L][kk, cols] += red

        buf: list[Array] = []
        n_buf = 0
        for ids in documents:
            d = self.prepare(np.asarray(ids, np.int64))
            if len(d) == 0:
                continue
            if d.min() < 0 or d.max() >= self.vocab_size:
                raise ValueError("token id out of range")
            buf.append(d)
            n_buf += len(d)
            res.documents += 1
            if n_buf >= chunk_positions:
                add_chunk(buf)
                buf, n_buf = [], 0
                if max_positions and res.positions >= max_positions:
                    break
        if buf:
            add_chunk(buf)
        return res


def finalize(sums: Array, counts: Array, fill: Array | None) -> Array:
    """BF16 bits [classes, width]: float64 mean of seen classes, `fill` (float64 [width]) for the others (NaN if None),
    rounded once to float32, then to BF16 (round to nearest even)."""
    fill = np.full(sums.shape[1], np.nan) if fill is None else np.asarray(fill, np.float64).reshape(-1)
    out = np.empty(sums.shape, np.uint16)
    for a in range(0, len(sums), 8192):
        c = counts[a : a + 8192, None]
        m = np.where(c > 0, sums[a : a + 8192] / np.maximum(c, 1), fill[None])
        out[a : a + 8192] = f32_to_bf16_bits(m.astype(np.float32))
    return out


def validate_table(
    bits: Array, shape: Sequence[int], counts: Array | None = None, fill: Array | None = None
) -> dict[str, Any]:
    """Structural checks: dtype/shape, finite values, and rows of unseen classes bitwise equal to the fill row (float64
    or float32, rounded to float32 and then to BF16 as in finalize)."""
    r: dict[str, Any] = {"shape": list(bits.shape), "shape_ok": bits.dtype == np.uint16 and bits.shape == tuple(shape)}
    flat = bits.reshape(len(bits), -1)
    r["nonfinite"] = sum(
        int((~np.isfinite(bf16_bits_to_f32(flat[a : a + 8192]))).sum()) for a in range(0, len(flat), 8192)
    )
    if counts is not None:
        unseen = np.flatnonzero(counts == 0)
        r["classes_seen"], r["classes_unseen"] = int((counts > 0).sum()), len(unseen)
        if fill is not None:
            fb = f32_to_bf16_bits(np.asarray(fill, np.float64).reshape(-1).astype(np.float32))
            r["unseen_rows_equal_fill"] = bool((np.asarray(flat[unseen]) == fb[None]).all())
            r["rows_equal_fill"] = sum(
                int((flat[a : a + 8192] == fb[None]).all(1).sum()) for a in range(0, len(flat), 8192)
            )
    r["ok"] = bool(r["shape_ok"] and r["nonfinite"] == 0 and r.get("unseen_rows_equal_fill", True))
    return r


def compare_tables(
    a: Array, b: Array, counts: Array | None = None, bins: Sequence[int] = (1, 10, 100, 1000, 10_000)
) -> dict[str, Any]:
    """Rows of two tables (BF16 bits): bit-identical rows, max |difference|, and the median cosine similarity per
    class-count range of `counts` (classes with count 0 skipped)."""
    a2, b2 = a.reshape(len(a), -1), b.reshape(len(b), -1)
    eq, cos, maxd = np.zeros(len(a2), bool), np.zeros(len(a2)), 0.0
    for s in range(0, len(a2), 8192):
        x, y = np.asarray(a2[s : s + 8192]), np.asarray(b2[s : s + 8192])
        eq[s : s + 8192] = (x == y).all(1)
        xf, yf = bf16_bits_to_f32(x).astype(np.float64), bf16_bits_to_f32(y).astype(np.float64)
        maxd = max(maxd, float(np.abs(xf - yf).max(initial=0.0)))
        cos[s : s + 8192] = (xf * yf).sum(1) / np.maximum(
            np.linalg.norm(xf, axis=1) * np.linalg.norm(yf, axis=1), 1e-30
        )
    r: dict[str, Any] = {"rows": len(a2), "rows_bit_identical": int(eq.sum()), "max_abs_diff": maxd}
    if counts is not None:
        edges = [*bins, np.iinfo(np.int64).max]
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            sel = (counts >= lo) & (counts < hi)
            if sel.any():
                r[f"count [{lo}, {hi if hi < edges[-1] else 'inf'})"] = {
                    "classes": int(sel.sum()),
                    "cosine_median": float(np.median(cos[sel])),
                }
    return r


def filter_texts(
    texts: Iterable[str | None], min_chars: int = 0, special_strings: Iterable[str] = (), dedup: bool = False
) -> Iterator[str]:
    """Document filters of the released tables: minimum length (after strip), documents that contain the literal text
    of a special/added token of >= 3 characters are dropped (do not use for chat text), exact duplicates removed."""
    specials = [s for s in special_strings if len(s) >= 3]
    pattern = re.compile("|".join(map(re.escape, specials))) if specials else None
    seen: set[bytes] = set()
    for text in texts:
        if text is None or len(text.strip()) < min_chars or (pattern is not None and pattern.search(text)):
            continue
        if dedup:
            h = hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=8).digest()
            if h in seen:
                continue
            seen.add(h)
        yield text


def tokenize(texts: Iterable[str], tokenizer: Any, batch: int = 256) -> Iterator[Array]:
    """Token ids per text, add_special_tokens=False (a `tokenizers.Tokenizer` or a Hugging Face tokenizer)."""
    it = iter(texts)
    while buf := list(islice(it, batch)):
        if hasattr(tokenizer, "encode_batch"):
            ids = [e.ids for e in tokenizer.encode_batch(buf, add_special_tokens=False)]
        else:
            ids = tokenizer(buf, add_special_tokens=False)["input_ids"]
        yield from (np.asarray(i, np.int64) for i in ids)


# ---------------------------------------------------------------------------------------------------- Qwen3.8-Flash-Next

_MASK64, _GOLDEN = (1 << 64) - 1, 0x9E3779B97F4A7C15
_QWEN_TABLE = re.compile(r"^(?P<prefix>.*\.ple_embedding\.)ngram_embedding\.(?:shard_(?P<shard>\d+)\.)?weight$")
_QWEN_DROP = re.compile(
    r"^(?P<prefix>.*\.ple_embedding\.)(ngram_embedding\..*|ngram_heads_offsets|ngram_heads_vocab_sizes|"
    r"layer_multipliers|hashstats_.*|token_lookup)$"
)


def _splitmix64(v: int) -> int:
    v = (v + _GOLDEN) & _MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


class QwenPLE(_Adapter):
    """Qwen3.8-Flash-Next PLE n-gram embedding (single PLE layer), hash parameters derived from config.json.

    load_table=False gives the hash only (config.json is enough); otherwise the BF16 table is memory-mapped
    (sharded `...ngram_embedding.shard_<i>.weight` or one `...ngram_embedding.weight`) and the hash buffers stored in
    the checkpoint are checked against the formulas."""

    def __init__(self, model_dir: str, load_table: bool = True) -> None:
        with open(os.path.join(model_dir, "config.json")) as f:
            self.config = json.load(f)
        tc = self.config.get("text_config", self.config)
        self.vocab_size = self.n_classes = int(tc["vocab_size"])
        order, per = int(tc.get("ngram_size", 3)), int(tc.get("heads_per_ngram", 8))
        self.n_cols = (order - 1) * per
        self.head_dim = int(tc.get("ple_embed_dim") or tc["hidden_size"]) // self.n_cols
        eos = tc["eos_token_id"]
        self.eos = int(eos[0] if isinstance(eos, list) else eos)
        half = max(1, (((1 << 63) - 1) // self.vocab_size) // 2)
        seed = int(tc.get("seed", 1234))  # PLE layer 0 of the model: seed + 10007 * 0
        self.multipliers = [2 * (_splitmix64((seed + _GOLDEN * (k + 1)) & _MASK64) % half) + 1 for k in range(order)]
        self.sizes, p = [], int(tc.get("ngram_vocab_size_base", 20_000_000)) - 1
        for _ in range(self.n_cols):  # head h has the (h+1)-th prime above base - 1 rows
            p += 1
            while not isprime(p):
                p += 1
            self.sizes.append(p)
        self.offsets = [int(v) for v in np.concatenate([[0], np.cumsum(self.sizes)[:-1]])]
        self.groups = [(g + 2, slice(g * per, (g + 1) * per)) for g in range(order - 1)]
        self.layers = [0]
        if load_table:
            self._open_table(model_dir)

    def _open_table(self, model_dir: str) -> None:
        wm = weight_map(model_dir)
        found = {k: m for k in wm if (m := _QWEN_TABLE.match(k))}
        prefixes = {m.group("prefix") for m in found.values()}
        if len(prefixes) != 1:
            raise ValueError(f"expected one PLE n-gram table, found prefixes {sorted(prefixes)}")
        self.prefix = prefixes.pop()
        keys = sorted(found, key=lambda k: int(found[k].group("shard") or -1))
        self._maps = [memmap_tensor(os.path.join(model_dir, wm[k]), k, "BF16") for k in keys]
        self._starts = np.cumsum([0] + [len(m) for m in self._maps])
        if self.offsets[-1] + self.sizes[-1] > self._starts[-1] or self._maps[0].shape[1] != self.head_dim:
            raise ValueError("the n-gram table does not match the hash layout of config.json")
        formulas = {"layer_multipliers": self.multipliers, "ngram_heads_vocab_sizes": self.sizes}
        formulas["ngram_heads_offsets"] = self.offsets
        for name, value in formulas.items():
            if self.prefix + name in wm:
                stored = memmap_tensor(os.path.join(model_dir, wm[self.prefix + name]), self.prefix + name)
                if [int(v) for v in stored] != value:
                    raise ValueError(f"{name} in the checkpoint differs from the formula")

    def contexts(self, x: Array, doc_start: Array) -> Array:
        """[x_i, x_{i-1}, x_{i-2}, ...]; history before the document start or up to an EOS is EOS (an EOS token itself
        still sees its predecessors)."""
        idx = np.arange(len(x), dtype=np.int64)
        prev = np.maximum.accumulate(np.where(x == self.eos, idx, -1))
        prev = np.concatenate([[-1], prev[:-1]]) if len(x) else prev
        prev = np.maximum(prev, np.maximum.accumulate(np.where(doc_start, idx, 0)) - 1)
        since = idx - prev - 1  # tokens of real history
        cols = [x]
        for k in range(1, len(self.groups) + 1):
            cols.append(np.where(since >= k, x[np.maximum(idx - k, 0)], self.eos))
        return np.stack(cols, axis=1)

    def rows(self, layer: int, group: int, ctx: Array) -> Array:
        z = ctx[:, 0] * self.multipliers[0]  # never overflows: m_k < 2**63 / vocab_size
        for k in range(1, ctx.shape[1]):
            z = z ^ (ctx[:, k] * self.multipliers[k])
        heads = range(self.n_cols)[self.groups[group][1]]
        return np.stack([z % self.sizes[h] + self.offsets[h] for h in heads], axis=1)

    def gather(self, layer: int, rows: Array) -> Array:
        u, inv = np.unique(rows, return_inverse=True)
        out = np.empty((len(u), self.head_dim), np.uint16)
        bounds = np.searchsorted(u, self._starts)
        for s, mm in enumerate(self._maps):
            if bounds[s] < bounds[s + 1]:
                out[bounds[s] : bounds[s + 1]] = mm[u[bounds[s] : bounds[s + 1]] - self._starts[s]]
        return bf16_bits_to_f32(out)[inv.reshape(-1)]

    def head_mean(self, threads: int = 8, block_rows: int = 1 << 20) -> Array:
        """mu float64 [heads, head_dim]: mean of the P_h rows of head h (padding rows excluded); reads the whole table."""
        jobs = [
            (s, lo, min(lo + block_rows, len(m)))
            for s, m in enumerate(self._maps)
            for lo in range(0, len(m), block_rows)
        ]

        def one(job: tuple[int, int, int]) -> Array:
            s, lo, hi = job
            g0, sums, x = int(self._starts[s]), np.zeros((self.n_cols, self.head_dim)), None
            for h in range(self.n_cols):
                a0, a1 = max(self.offsets[h], g0 + lo), min(self.offsets[h] + self.sizes[h], g0 + hi)
                if a0 < a1:
                    x = bf16_bits_to_f32(self._maps[s][lo:hi]) if x is None else x
                    sums[h] += x[a0 - g0 - lo : a1 - g0 - lo].astype(np.float64).sum(0)
            return sums

        total = np.zeros((self.n_cols, self.head_dim))
        for part in _ordered_map(one, jobs, threads):  # summed in job order: deterministic
            total += part
        return total / np.asarray(self.sizes, np.float64)[:, None]

    def save_table(self, bits: Array, path: str, tensor_name: str = "per_token_table.weight") -> str:
        """Write U (BF16 bits [vocab_size, dim]) as a safetensors file; returns the sha256 of the tensor data."""
        raw = np.ascontiguousarray(bits, np.uint16).tobytes()
        write_safetensors(path, {tensor_name: ("BF16", bits.shape, raw)}, {"format": "pt"})
        return hashlib.sha256(raw).hexdigest()

    def install(self, src: str, out: str, table_path: str, link: str = "symlink") -> dict[str, Any]:
        """Write a checkpoint that serves U: n-gram tensors and hash buffers dropped, <prefix>per_token_table.weight in
        model-per_token_table.safetensors, index rewritten, `ple_embedding_mode: "per_token"` in the text config."""
        index, dropped, report = rewrite_checkpoint(
            src, out, lambda k: bool(_QWEN_DROP.match(k)), link, ("config.json",)
        )
        prefixes = {m.group("prefix") for k in dropped if (m := _QWEN_DROP.match(k))}
        if len(prefixes) != 1:
            raise ValueError(f"expected one PLE n-gram table, found prefixes {sorted(prefixes)}")
        name = prefixes.pop() + "per_token_table.weight"
        table = load_table(table_path)
        self.save_table(table, os.path.join(out, "model-per_token_table.safetensors"), name)
        wm = index["weight_map"]
        wm[name] = "model-per_token_table.safetensors"
        meta = dict(index.get("metadata") or {})
        sizes, src_wm = {}, weight_map(src)
        for d, files in ((out, set(wm.values())), (src, {src_wm[k] for k in dropped})):
            for fn in files:
                for k, v in read_header(os.path.join(d, fn))[0].items():
                    if k != "__metadata__":
                        sizes[k] = (v["data_offsets"][1] - v["data_offsets"][0], int(np.prod(v["shape"])))
        meta["total_size"] = sum(sizes[k][0] for k in wm)
        if "total_parameters" in meta:
            meta["total_parameters"] = int(meta["total_parameters"]) - sum(sizes[k][1] for k in dropped) + table.size
        _write_json(os.path.join(out, INDEX_FILE), {"metadata": meta, "weight_map": dict(sorted(wm.items()))})
        with open(os.path.join(src, "config.json")) as f:
            config = json.load(f)
        config.get("text_config", config)["ple_embedding_mode"] = "per_token"
        _write_json(os.path.join(out, "config.json"), config, ensure_ascii=False)
        return {
            "dropped_tensors": len(dropped),
            "files": report,
            "table_tensor": name,
            "total_size": meta["total_size"],
        }


# ---------------------------------------------------------------------------------------------------- DeepSeek-V4.1-Flash

# sha256 of inference/engram.py of deepseek-ai/DeepSeek-V4.1-Flash at the revision pinned in the tutorial
ENGRAM_PY_SHA256 = "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897"


def engram_primes(layer_ids: Sequence[int], max_ngram: int, n_heads: int, engram_vocab_size: int) -> Array:
    """Prime moduli [layers, max_ngram - 1, heads]: searched upward from engram_vocab_size - 1 for every n-gram
    order, a prime is never used twice (over all layers)."""
    primes, seen = [], set()
    for _ in layer_ids:
        per_layer = []
        for _ in range(max_ngram - 1):
            sizes, cur = [], engram_vocab_size - 1
            for _ in range(n_heads):
                cur += 1
                while not isprime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                sizes.append(cur)
            per_layer.append(sizes)
        primes.append(per_layer)
    return np.array(primes, dtype=np.int64)


class DeepSeekEngram(_Adapter):
    """DeepSeek-V4.1-Flash Engram lookup (all Engram layers; the tables of `layers` are memory-mapped).

    Needs config.json and tokenizer.json, plus the shards holding layers.<L>.engram.embed.{weight,scale} unless
    load_tables=False. Each document is [BOS] + tokens; history before the document start is the pad token."""

    def __init__(self, model_dir: str, layers: Sequence[int] | None = None, load_tables: bool = True) -> None:
        from tokenizers import Tokenizer

        self.model_dir = model_dir
        with open(os.path.join(model_dir, "config.json")) as f:
            self.config = json.load(f)
        t = self.config.get("text_config", self.config)
        self.layer_ids = [int(v) for v in t["engram_layer_ids"]]
        self.max_ngram, self.n_heads = int(t["engram_max_ngram_size"]), int(t["engram_n_heads"])
        self.head_dim, self.n_cols = int(t["engram_head_dim"]), (self.max_ngram - 1) * self.n_heads
        self.bos = int(self.config.get("bos_token_id", t.get("bos_token_id")))
        self.tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.vocab_size = self.tokenizer.get_vocab_size(with_added_tokens=True)
        self.token_map = self._token_map()
        self.n_classes = int(self.token_map.max()) + 1
        if self.n_classes != int(t["engram_compressed_vocab_size"]):
            raise ValueError(
                "compressed vocabulary differs from engram_compressed_vocab_size (tokenizer or normalizer)"
            )
        self.pad = int(self.token_map[int(t["engram_pad_token_id"])])
        self.primes = engram_primes(self.layer_ids, self.max_ngram, self.n_heads, int(t["engram_vocab_size"]))
        flat = self.primes.reshape(len(self.layer_ids), -1)
        if flat.sum(1).tolist() != [int(v) for v in t["engram_num_embeddings"]]:
            raise ValueError("sum of the prime moduli differs from engram_num_embeddings")
        self.offsets = np.concatenate([np.zeros((len(flat), 1), np.int64), np.cumsum(flat, axis=1)[:, :-1]], axis=1)
        bound = max(1, (np.iinfo(np.int64).max // self.n_classes) // 2)  # token * multiplier fits in int64
        rngs = [np.random.default_rng(10007 * L) for L in self.layer_ids]
        self.mult = np.stack([r.integers(0, bound, size=(self.max_ngram,), dtype=np.int64) * 2 + 1 for r in rngs])
        self.groups = [(self.max_ngram, slice(0, self.n_cols))]
        self.layers = list(layers or self.layer_ids)
        self._tables: dict[int, tuple[Array, Array]] = {}
        if load_tables:
            wm = weight_map(model_dir)
            for L in self.layers:
                w, s = (f"layers.{L}.engram.embed.weight", "F8_E4M3"), (f"layers.{L}.engram.embed.scale", "F8_E8M0")
                self._tables[L] = (
                    memmap_tensor(os.path.join(model_dir, wm[w[0]]), *w),
                    memmap_tensor(os.path.join(model_dir, wm[s[0]]), *s),
                )

    def _token_map(self) -> Array:
        """Token id -> compressed id: decoded text normalized with NFKC, NFD, strip accents, lowercase, whitespace runs
        to one space, strip (a lone space stays " "); partial UTF-8 tokens keyed by their raw token string."""
        from tokenizers import Regex, normalizers

        sentinel = "\ue000"  # private-use character: keeps a token that is exactly one space as " "
        norm = normalizers.Sequence(
            [
                normalizers.NFKC(),
                normalizers.NFD(),
                normalizers.StripAccents(),
                normalizers.Lowercase(),
                normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
                normalizers.Replace(Regex(r"^ $"), sentinel),
                normalizers.Strip(),
                normalizers.Replace(sentinel, " "),
            ]
        )
        key_to_id: dict[str, int] = {}
        lookup = np.zeros(self.vocab_size, dtype=np.int64)
        for tid in range(self.vocab_size):
            text = self.tokenizer.decode([tid], skip_special_tokens=False)
            key = self.tokenizer.id_to_token(tid) if "\ufffd" in text else (norm.normalize_str(text) or text)
            lookup[tid] = key_to_id.setdefault(key, len(key_to_id))
        return lookup

    def prepare(self, ids: Array) -> Array:
        return np.concatenate([[self.bos], ids]).astype(np.int64)

    def contexts(self, x: Array, doc_start: Array) -> Array:
        comp = self.token_map[x]
        idx = np.arange(len(x))
        pos = idx - np.maximum.accumulate(np.where(doc_start, idx, 0))
        return np.stack([np.where(pos < s, self.pad, comp[np.maximum(idx - s, 0)]) for s in range(self.max_ngram)], 1)

    def rows(self, layer: int, group: int, ctx: Array) -> Array:
        li = self.layer_ids.index(layer)
        prod = ctx * self.mult[li][None, : ctx.shape[1]]
        rolling, out = prod[:, 0], []
        for i in range(1, ctx.shape[1]):
            rolling = np.bitwise_xor(rolling, prod[:, i])
            out.append(rolling[:, None] % self.primes[li, i - 1][None])
        return np.concatenate(out, axis=1) + self.offsets[li][None]

    def gather(self, layer: int, rows: Array) -> Array:
        w, s = self._tables[layer]
        u, inv = np.unique(rows, return_inverse=True)
        vals = FP8_E4M3_LUT[w[u]].reshape(len(u), s.shape[1], -1) * E8M0_LUT[s[u]][:, :, None]  # exact in float32
        return vals.reshape(len(u), self.head_dim)[inv.reshape(-1)]

    def write_tables(self, ts: TableSums, out_dir: str) -> dict[str, Any]:
        """U_L<layer>_bf16.npy (uint16 view of BF16 [classes, n_cols, head_dim]), global_mean_L<layer>.npy (float32
        [n_cols, head_dim], the fill row of unseen classes) and class_counts.npy."""
        if ts.classes is not None:
            raise ValueError("a class-subset build has no global mean; use finalize(sums, counts, None)")
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, "class_counts.npy"), ts.counts)
        for L, s in ts.sums.items():
            g = s.sum(axis=0) / max(int(ts.counts.sum()), 1)
            np.save(os.path.join(out_dir, f"global_mean_L{L}.npy"), g.astype(np.float32).reshape(self.n_cols, -1))
            u = finalize(s, ts.counts, g).reshape(len(s), self.n_cols, self.head_dim)
            np.save(os.path.join(out_dir, f"U_L{L}_bf16.npy"), u)
        return {"positions": ts.positions, "documents": ts.documents, "classes_seen": int((ts.counts > 0).sum())}

    def verify_tables(self, tables_dir: str) -> dict[str, Any]:
        """validate_table() for every U_L<layer>_bf16.npy in tables_dir (unseen rows bitwise equal to the BF16 rounding
        of global_mean_L<layer>.npy); ok is False when no table file is found."""
        counts_path = os.path.join(tables_dir, "class_counts.npy")
        counts = np.load(counts_path) if os.path.exists(counts_path) else None
        res: dict[str, Any] = {"layers": {}}
        for L in self.layer_ids:
            path, gm = os.path.join(tables_dir, f"U_L{L}_bf16.npy"), os.path.join(tables_dir, f"global_mean_L{L}.npy")
            if os.path.exists(path):
                fill = np.load(gm) if os.path.exists(gm) else None
                shape = (self.n_classes, self.n_cols, self.head_dim)
                res["layers"][L] = validate_table(np.load(path, mmap_mode="r"), shape, counts, fill)
        res["ok"] = bool(res["layers"]) and all(r["ok"] for r in res["layers"].values())
        return res

    def bos_rows(self, layer: int) -> Array:
        """Every BOS position hashes the n-grams (BOS, pad, pad, pad), so row comp(BOS) of U holds exactly these
        dequantized rows, whatever the corpus. Returns them as BF16 bits [n_cols, head_dim]."""
        rows = self.row_ids([self.bos], layer)[0]
        return f32_to_bf16_bits(self.gather(layer, rows) + np.float32(0.0))  # -0.0 -> +0.0 as in the float64 sums

    def check_bos_rows(self, tables_dir: str) -> dict[int, bool]:
        """{layer: row comp(BOS) of U_L<layer>_bf16.npy is bitwise equal to bos_rows(layer)}."""
        c = int(self.token_map[self.bos])
        return {
            L: bool(
                np.array_equal(
                    np.load(os.path.join(tables_dir, f"U_L{L}_bf16.npy"), mmap_mode="r")[c], self.bos_rows(L)
                )
            )
            for L in self.layers
        }

    def strip(self, out: str, tables_dir: str | None = None, link: str = "symlink") -> list[str]:
        """Write <out> without the n-gram tables (layers.<L>.engram.embed.*); every other tensor is kept byte for byte.
        Copies U_L<layer>_bf16.npy from tables_dir into <out>/per_token_table. Needs the complete checkpoint."""
        index, dropped, _ = rewrite_checkpoint(self.model_dir, out, lambda k: ".engram.embed." in k, link)
        index.get("metadata", {}).pop("total_size", None)
        _write_json(os.path.join(out, INDEX_FILE), {**index, "weight_map": dict(sorted(index["weight_map"].items()))})
        if tables_dir:
            os.makedirs(os.path.join(out, "per_token_table"), exist_ok=True)
            for L in sorted({int(k.split(".")[1]) for k in dropped}):
                shutil.copy2(os.path.join(tables_dir, f"U_L{L}_bf16.npy"), os.path.join(out, "per_token_table"))
        return dropped

    def check_hash(self, expected_sha256: str | None = ENGRAM_PY_SHA256) -> int:
        """Compare token map, primes, offsets, multipliers and row ids with the model's own inference/engram.py (needs
        torch and transformers, CPU). The file is imported by path only if its sha256 equals expected_sha256 (None
        skips the check). Returns the number of row ids compared."""
        import importlib.util
        import types

        import torch
        from transformers import AutoTokenizer
        from transformers.utils import logging as hf_logging

        path = os.path.join(self.model_dir, "inference", "engram.py")
        if expected_sha256:
            with open(path, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected_sha256:
                    raise RuntimeError(f"{path} differs from the reviewed file (sha256 {expected_sha256})")
        spec = importlib.util.spec_from_file_location("_deepseek_v41_reference_engram", path)
        assert spec is not None and spec.loader is not None
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        verbosity = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()  # only the tokenizer is loaded; transformers does not know the model type
        try:
            hf_tok = AutoTokenizer.from_pretrained(self.model_dir)
        finally:
            hf_logging.set_verbosity(verbosity)
        t = self.config.get("text_config", self.config)
        ns = types.SimpleNamespace(
            **{k: t[k] for k in t if k.startswith("engram_")}, max_batch_size=1, max_seq_len=8192
        )
        ns.engram_pad_id = t["engram_pad_token_id"]
        layout = ref.EngramLayout.from_args(ns)
        state = ref.NgramHashState(ns, layout, hf_tok)
        for what, ok in (
            ("token map", (state.token_map.numpy() == self.token_map).all()),
            ("primes", (np.array(layout.primes) == self.primes).all()),
            ("offsets", (state.offsets.numpy() == self.offsets).all()),
            ("multipliers", (state.multipliers.numpy() == self.mult).all()),
        ):
            if not ok:
                raise RuntimeError(f"{what} differs from the model's inference/engram.py")
        rng = np.random.default_rng(0)
        text = "The quick brown fox. THE QUICK brown fox. Résumé résumé RESUME. 北京是中国的首都。 def f(x):\n    return x*2\n"
        seqs = [
            rng.integers(0, len(hf_tok), 3000),
            np.array(hf_tok(text * 20)["input_ids"]),
            np.array([5]),
            np.array([5, 6]),
        ]
        seqs.append(np.concatenate([[t["engram_pad_token_id"]] * 3, rng.integers(0, len(hf_tok), 500)]))
        n = 0
        for s in seqs:
            state.cache.zero_()
            r = state(torch.tensor(s, dtype=torch.int64)[None], 0).numpy()[0]
            if not (r == np.stack([self.row_ids(s, L) for L in self.layer_ids], 1)).all():
                raise RuntimeError("row ids differ from the model's inference/engram.py")
            n += r.size
        return n


def write_synthetic_engram_checkpoint(
    model_dir: str, out_dir: str, engram_vocab_size: int = 2003, seed: int = 0
) -> dict:
    """Small stand-in checkpoint for demonstrations: config.json and tokenizer.json of model_dir, Engram
    tables with random FP8 E4M3 values and E8M0 scales whose prime moduli start above engram_vocab_size (a few MB per
    layer). Token map, multipliers, BOS/pad handling and layout are the real ones; table contents and moduli are not."""
    with open(os.path.join(model_dir, "config.json")) as f:
        config = json.load(f)
    t = config.get("text_config", config)
    t["engram_vocab_size"] = int(engram_vocab_size)
    primes = engram_primes(t["engram_layer_ids"], t["engram_max_ngram_size"], t["engram_n_heads"], engram_vocab_size)
    t["engram_num_embeddings"] = [int(v) for v in primes.reshape(len(primes), -1).sum(1)]
    os.makedirs(out_dir, exist_ok=True)
    _write_json(os.path.join(out_dir, "config.json"), config)
    shutil.copyfile(os.path.join(model_dir, "tokenizer.json"), os.path.join(out_dir, "tokenizer.json"))
    rng, dim = np.random.default_rng(seed), int(t["engram_head_dim"])
    tensors: dict[str, tuple[str, Sequence[int], bytes]] = {}
    for L, n in zip(t["engram_layer_ids"], t["engram_num_embeddings"], strict=True):
        w = rng.integers(0, 256, size=(n, dim), dtype=np.uint8)
        w[(w & 0x7F) == 0x7F] = 0x38  # no NaN codes
        s = rng.integers(117, 122, size=(n, dim // 32), dtype=np.uint8)  # scales 2**-10 .. 2**-6
        tensors[f"layers.{L}.engram.embed.weight"] = ("F8_E4M3", w.shape, w.tobytes())
        tensors[f"layers.{L}.engram.embed.scale"] = ("F8_E8M0", s.shape, s.tobytes())
    other = {"embed.weight": ("BF16", (4, 8), rng.integers(0, 2**15, 32, dtype=np.uint16).tobytes())}
    write_safetensors(os.path.join(out_dir, "model-00001-of-00002.safetensors"), other)
    write_safetensors(os.path.join(out_dir, "model-00002-of-00002.safetensors"), tensors)
    wm = {
        **dict.fromkeys(tensors, "model-00002-of-00002.safetensors"),
        "embed.weight": "model-00001-of-00002.safetensors",
    }
    _write_json(os.path.join(out_dir, INDEX_FILE), {"metadata": {}, "weight_map": wm})
    return {"engram_num_embeddings": t["engram_num_embeddings"], "bytes": sum(len(v[2]) for v in tensors.values())}
