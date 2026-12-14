#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tune the aiter GEMM shapes that a deployed server reported as untuned.

aiter logs each GEMM shape that misses its tuned-config tables once per
process. This lane collects those shapes from the session's server logs, runs
aiter's own tuners on the session GPUs, and returns the tuned tables as
untrusted runtime-env candidates for the shared accuracy and throughput policy.
The FP8 bpreshuffle tables form their own candidate. A lane whose config env
the launch environment already sets is skipped, so tables the user pinned are
never replaced.

The candidate's config chain lists the aiter default table, the model_configs
tables aiter would otherwise merge, and the new rows. All of them are copied
into the session, so the deployment does not depend on the managed worktree,
and aiter's merge never rewrites a source table: rows that would collide with
an existing key are dropped before the chain is written.

When a lane's candidates exclude the kernels aiter runs for an untuned shape,
the tuner times those default kernels first, and only rows that beat them are
kept.
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quark.experimental.torch.quant_perf.landing.base import session_server_logs
from quark.experimental.torch.quant_perf.perfopt.vendor_gemm import tuning_status
from quark.experimental.torch.quant_perf.runtime.resources import configure_gpu_visibility
from quark.experimental.torch.quant_perf.session.spec import Spec

AITER_GEMM_TUNER_VERSION = 2
_MAX_SHAPES_PER_LANE = 96
_DECODE_M_LIMIT = 512
_MAX_EXACT_DECODE_M = 16
_DEFAULT_KERNEL_TIMINGS = "default_kernels.json"
# aiter's own --update_improved threshold (--min_improvement_pct).
_MIN_GAIN_OVER_DEFAULT = 0.03
_A4W4_ASM_ONLY_TUNER = '''"""A4W4 tuner restricted to the prebuilt f4gemm asm kernels (no CK tune module build)."""

import gemm_a4w4_blockscale_tune as tune_mod

if __name__ == "__main__":
    tune_mod.kernels_list = {}
    tuner = tune_mod.GemmA4W4BlockScaleTuner("GemmA4W4BlockScaleTuner", description="asm-only a4w4 tune")
    tuner.run(tuner.parse_args(), False)
'''
# ck and cktile rows only take effect once aiter rebuilds its bpreshuffle module
# from the tuned table, and FP8 calls never dispatch asm rows, so only FlyDSL rows
# change a deployed server. The default kernels are timed in-process because
# aiter's --compare mode rebuilds that module in the session's shared JIT cache.
_A8W8_BPRESHUFFLE_FLYDSL_TUNER = '''"""A8W8 bpreshuffle tuner over FlyDSL kernels, after timing the default kernels."""

import json

import gemm_a8w8_bpreshuffle_tune as tune_mod

if __name__ == "__main__":
    tuner = tune_mod.GemmA8W8BpreShuffleTuner(
        "GemmA8W8BpreShuffleTuner",
        key=["gfx", "cu_num", "M", "N", "K", "q_dtype_w"],
        resultList=["libtype", "kernelId", "splitK", "us", "kernelName", "tflops", "bw", "errRatio"],
        description="flydsl-only a8w8 bpreshuffle tune",
    )
    args = tuner.parse_args()
    # aiter's tune-task builders read the module-level args that its own __main__ sets.
    tune_mod.args = args
    tuner.pre_process(args)
    shapes = tuner.untunedf.to_dict("records")
    timings = [
        dict(
            M=str(shape["M"]),
            N=str(shape["N"]),
            K=str(shape["K"]),
            q_dtype_w=str(shape["q_dtype_w"]),
            us=float(result["e2e_us"]),
            status=str(result["status"]),
        )
        for shape, result in zip(shapes, tuner.run_config(args))
    ]
    with open(%(timings)r, "w", encoding="utf-8") as handle:
        json.dump(timings, handle, indent=2)
    tuner.run(args, False)
'''


@dataclass(frozen=True)
class AiterGemmLane:
    key: str
    op_name: str
    untuned_name: str
    config_env: str
    columns: tuple[str, ...]
    pattern: re.Pattern[str]
    gpu_types: tuple[str, ...] = ()
    # The tuner's candidates exclude the default kernels, so rows must beat their timings.
    compare_default: bool = False
    # Validated as its own runtime candidate, so a rejection cannot discard the other lanes' tables.
    own_candidate: bool = False


BF16_LANE = AiterGemmLane(
    key="bf16",
    op_name="bf16_tuned_gemm",
    untuned_name="bf16_untuned_gemm",
    config_env="AITER_CONFIG_GEMM_BF16",
    columns=("M", "N", "K", "bias", "dtype", "outdtype", "scaleAB", "bpreshuffle"),
    pattern=re.compile(
        r"shape is M:(?P<M>\d+), N:(?P<N>\d+), K:(?P<K>\d+) "
        r"dtype='?(?P<dtype>[\w.]+)'? otype='?(?P<outdtype>[\w.]+)'? "
        r"bias=(?P<bias>True|False), scaleAB=(?P<scaleAB>True|False), "
        r"bpreshuffle=(?P<bpreshuffle>True|False), not found tuned config"
    ),
)
# aiter's A4W4 and plain A8W8 GEMMs log identical messages apart from the table they searched.
A4W4_LANE = AiterGemmLane(
    key="a4w4",
    op_name="a4w4_blockscale_tuned_gemm",
    untuned_name="a4w4_blockscale_untuned_gemm",
    config_env="AITER_CONFIG_GEMM_A4W4",
    columns=("M", "N", "K"),
    pattern=re.compile(
        r"shape is M:(?P<M>\d+), N:(?P<N>\d+), K:(?P<K>\d+), not found tuned config in "
        r"\S*a4w4_blockscale\S*, will use default config"
    ),
    gpu_types=("mi350x", "mi355x"),
)
A8W8_BPRESHUFFLE_LANE = AiterGemmLane(
    key="a8w8_bpreshuffle",
    op_name="a8w8_bpreshuffle_tuned_gemm",
    untuned_name="a8w8_bpreshuffle_untuned_gemm",
    config_env="AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE",
    columns=("M", "N", "K", "q_dtype_w"),
    # aiter's int8 asm GEMM looks up the same table and runs any row's kernelName as asm.
    pattern=re.compile(
        r"shape is M:(?P<M>\d+), N:(?P<N>\d+), K:(?P<K>\d+), q_dtype_w:(?P<q_dtype_w>torch\.float8_\w+), "
        r"not found tuned config in \S*a8w8_bpreshuffle\S*, will use default config"
    ),
    compare_default=True,
    own_candidate=True,
)
AITER_GEMM_LANES: tuple[AiterGemmLane, ...] = (BF16_LANE, A4W4_LANE, A8W8_BPRESHUFFLE_LANE)


def _column_sort_key(value: str) -> tuple[int, int, str]:
    return (0, int(value), "") if value.isdecimal() else (1, 0, value)


def _shape_sort_key(lane: AiterGemmLane, row: dict[str, str]) -> tuple[Any, ...]:
    return (*(_column_sort_key(row[column]) for column in lane.columns if column != "M"), int(row["M"]))


def _fine_padded_m(m: int) -> int:
    """aiter's getPaddedM(gl=0) for decode-sized M."""
    granularity = 16 if m <= 256 else 32
    return (m + granularity - 1) // granularity * granularity


def select_tuning_shapes(lane: AiterGemmLane, rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Pick the M values whose tuned rows aiter's lookup will hit.

    aiter looks up the exact M, then M padded to 16/32/64/128, then the next
    power of two. Decode batches use a few CUDA-graph sizes, which are tuned
    exactly; when every decode size appears, powers of two and multiples of 16
    cover the rest through the padded lookup. Prefill sizes vary per step, so
    only the largest one (the scheduler chunk) is tuned; a smaller prefill size
    uses that row only when its padded M lands on it.
    """
    groups: dict[tuple[str, ...], dict[int, dict[str, str]]] = {}
    for row in rows:
        key = tuple(row[column] for column in lane.columns if column != "M")
        groups.setdefault(key, {})[int(row["M"])] = row
    selected: list[dict[str, str]] = []
    for by_m in groups.values():
        decode = [m for m in by_m if m <= _DECODE_M_LIMIT]
        prefill = [m for m in by_m if m > _DECODE_M_LIMIT]
        if len(decode) <= _MAX_EXACT_DECODE_M:
            chosen = set(decode)
        else:
            chosen = {m for m in {*decode, *(_fine_padded_m(m) for m in decode)} if m & (m - 1) == 0 or m % 16 == 0}
        if prefill:
            chosen.add(max(prefill))
        template = next(iter(by_m.values()))
        selected.extend({**template, "M": str(m)} for m in chosen)
    selected.sort(key=lambda row: _shape_sort_key(lane, row))
    return selected


def collect_untuned_shapes(log_paths: list[Path]) -> dict[str, list[dict[str, str]]]:
    """Return the distinct untuned shapes per lane reported in server logs."""
    found: dict[str, dict[tuple[str, ...], dict[str, str]]] = {lane.key: {} for lane in AITER_GEMM_LANES}
    for path in log_paths:
        try:
            with Path(path).open(encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if "not found tuned config" not in line:
                        continue
                    for lane in AITER_GEMM_LANES:
                        match = lane.pattern.search(line)
                        if match is None:
                            continue
                        row = {column: match.group(column) for column in lane.columns}
                        found[lane.key][tuple(row[column] for column in lane.columns)] = row
                        break
        except OSError:
            continue
    return {
        lane.key: sorted(found[lane.key].values(), key=lambda row, lane=lane: _shape_sort_key(lane, row))
        for lane in AITER_GEMM_LANES
    }


def _runtime_python(spec: Spec) -> str:
    return spec.runtime_python or sys.executable


def resolve_aiter_root(spec: Spec) -> Path | None:
    """Return the aiter source root the deployed server imports."""
    kernel_repo = spec.active_kernel_repo
    if kernel_repo and (Path(kernel_repo) / "aiter" / "configs").is_dir():
        return Path(kernel_repo).resolve()
    try:
        result = subprocess.run(
            [
                _runtime_python(spec),
                "-c",
                "import importlib.util as u; s = u.find_spec('aiter'); "
                "print(list(s.submodule_search_locations)[0] if s and s.submodule_search_locations else '')",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, **dict(spec.runtime_env)},
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    package = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    if not package or not (Path(package) / "configs").is_dir():
        return None
    return Path(package).resolve().parent


def _tuner_root(aiter_root: Path) -> Path | None:
    for root in (aiter_root, aiter_root / "aiter_meta"):
        if (root / "csrc").is_dir():
            return root
    return None


def _normalize(value: Any) -> str:
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if math.isfinite(number) and number.is_integer() else text


def _read_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _write_table(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _key_columns(aiter_root: Path, lane: AiterGemmLane, fieldnames: list[str]) -> list[str]:
    """Mirror aiter's merge dedup keys: untuned columns, cu_num, then gfx."""
    untuned = aiter_root / "aiter" / "configs" / f"{lane.untuned_name}.csv"
    try:
        columns, _ = _read_table(untuned)
    except OSError:
        columns = []
    columns = list(columns or lane.columns)
    if "cu_num" not in columns:
        columns.append("cu_num")
    if "gfx" in fieldnames and "gfx" not in columns:
        columns.append("gfx")
    return columns


def _chain_sources(aiter_root: Path, lane: AiterGemmLane) -> list[Path]:
    configs = aiter_root / "aiter" / "configs"
    model_tables = sorted(
        path
        for path in (configs / "model_configs").glob(f"*{lane.op_name}*.csv")
        if path.is_file() and "untuned" not in path.name
    )
    default = configs / f"{lane.op_name}.csv"
    return [path for path in (default, *model_tables) if path.is_file()]


def _valid_tuned_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    valid = []
    for row in rows:
        try:
            latency = float(row.get("us") or "nan")
        except ValueError:
            continue
        if math.isfinite(latency) and latency > 0.0:
            valid.append(row)
    return valid


def _rows_faster_than_default(
    lane: AiterGemmLane,
    rows: list[dict[str, str]],
    timings_path: Path,
) -> tuple[list[dict[str, str]], int]:
    """Keep rows clearly faster than the default kernels; shapes without a clean default timing drop."""
    try:
        timings = json.loads(timings_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        timings = []
    default_us: dict[tuple[str, ...], float] = {}
    for timing in timings if isinstance(timings, list) else []:
        try:
            latency = float(timing.get("us"))
        except (AttributeError, TypeError, ValueError):
            continue
        if timing.get("status") == "ok" and math.isfinite(latency) and latency > 0.0:
            default_us[tuple(_normalize(timing.get(column, "")) for column in lane.columns)] = latency
    kept = []
    for row in rows:
        baseline = default_us.get(tuple(_normalize(row.get(column, "")) for column in lane.columns))
        if baseline is not None and float(row["us"]) < baseline * (1.0 - _MIN_GAIN_OVER_DEFAULT):
            kept.append(row)
    return kept, len(rows) - len(kept)


def _drop_colliding_rows(
    rows: list[dict[str, str]],
    key_columns: list[str],
    sources: list[Path],
) -> tuple[list[dict[str, str]], int]:
    """Drop new rows whose key already exists in the chain, and duplicate new keys."""
    best: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        key = tuple(_normalize(row.get(column, "")) for column in key_columns)
        if key not in best or float(row["us"]) < float(best[key]["us"]):
            best[key] = row
    kept = list(best.values())
    dropped = len(rows) - len(kept)
    for source in sources:
        try:
            fieldnames, existing = _read_table(source)
        except OSError:
            continue
        # Legacy tables without gfx are compared on the remaining key columns.
        columns = [column for column in key_columns if column in fieldnames]
        if any(column not in fieldnames for column in key_columns if column != "gfx"):
            continue
        existing_keys = {tuple(_normalize(row.get(column, "")) for column in columns) for row in existing}
        remaining = [
            row for row in kept if tuple(_normalize(row.get(column, "")) for column in columns) not in existing_keys
        ]
        dropped += len(kept) - len(remaining)
        kept = remaining
    return kept, dropped


def _tuner_command(
    lane: AiterGemmLane,
    *,
    python: str,
    tuner_root: Path,
    lane_dir: Path,
    untuned_csv: Path,
    tuned_csv: Path,
    profile_csv: Path,
    mp: int,
) -> tuple[list[str], list[str]]:
    """Return the tuner argv and the extra PYTHONPATH entries it imports from."""
    if lane is BF16_LANE:
        return (
            [
                python,
                str(tuner_root / "csrc" / "gemm_a16w16" / "gemm_tuner.py"),
                "--input_file",
                str(untuned_csv),
                "--tuned_file",
                str(tuned_csv),
                "--with-hipblaslt",
                "--mp",
                str(mp),
                "--shape_grouped",
                "-o2",
                str(profile_csv),
            ],
            [],
        )
    if lane is A8W8_BPRESHUFFLE_LANE:
        wrapper = lane_dir / "tune_a8w8_bpreshuffle_flydsl.py"
        wrapper.write_text(
            _A8W8_BPRESHUFFLE_FLYDSL_TUNER % {"timings": str(lane_dir / _DEFAULT_KERNEL_TIMINGS)},
            encoding="utf-8",
        )
        return (
            [
                python,
                str(wrapper),
                "-i",
                str(untuned_csv),
                "-o",
                str(tuned_csv),
                "--mp",
                str(mp),
                "--shape_grouped",
                "--libtype",
                "flydsl",
                "-o2",
                str(profile_csv),
            ],
            [str(tuner_root / "csrc" / "ck_gemm_a8w8_bpreshuffle")],
        )
    wrapper = lane_dir / "tune_a4w4_asm_only.py"
    wrapper.write_text(_A4W4_ASM_ONLY_TUNER, encoding="utf-8")
    return (
        [
            python,
            str(wrapper),
            "-i",
            str(untuned_csv),
            "-o",
            str(tuned_csv),
            "--mp",
            str(mp),
            "--shape_grouped",
            "-k",
            "-o2",
            str(profile_csv),
        ],
        [str(tuner_root / "csrc" / "ck_gemm_a4w4_blockscale")],
    )


def _skipped_lane(lane: AiterGemmLane, reason: str, **details: Any) -> dict[str, Any]:
    return {
        "lane": f"aiter_{lane.key}",
        "status": "skipped",
        "reason": reason,
        "retryable": False,
        "candidates": [],
        **details,
    }


def _run_lane(
    lane: AiterGemmLane,
    shapes: list[dict[str, str]],
    *,
    spec: Spec,
    aiter_root: Path,
    tuner_root: Path,
    lane_dir: Path,
    timeout_s: int,
) -> dict[str, Any]:
    shutil.rmtree(lane_dir, ignore_errors=True)
    lane_dir.mkdir(parents=True, exist_ok=True)
    untuned_csv = lane_dir / "untuned.csv"
    tuned_csv = lane_dir / "tuned.csv"
    profile_csv = lane_dir / "profile_all.csv"
    _write_table(untuned_csv, list(lane.columns), shapes)
    gpu_count = max(1, int(spec.tp))
    command, extra_paths = _tuner_command(
        lane,
        python=_runtime_python(spec),
        tuner_root=tuner_root,
        lane_dir=lane_dir,
        untuned_csv=untuned_csv,
        tuned_csv=tuned_csv,
        profile_csv=profile_csv,
        mp=max(1, min(gpu_count, len(shapes))),
    )
    env = {**os.environ, **dict(spec.runtime_env)}
    for other in AITER_GEMM_LANES:
        env.pop(other.config_env, None)
    existing = [item for item in env.get("PYTHONPATH", "").split(os.pathsep) if item]
    env["PYTHONPATH"] = os.pathsep.join([str(aiter_root), *extra_paths, *existing])
    configure_gpu_visibility(env, spec.gpu_id, gpu_count)
    log_path = lane_dir / "tuner.log"
    details = {"lane": f"aiter_{lane.key}", "shape_count": len(shapes), "shapes": shapes, "log": str(log_path)}
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                command,
                cwd=aiter_root,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                returncode = process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                # Killing only the tuner leaves its multiprocessing workers on the GPUs.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {**details, "status": "failed", "reason": f"{type(exc).__name__}: {exc}", "retryable": True}
    if not tuned_csv.is_file():
        return {
            **details,
            "status": "failed",
            "reason": f"tuner exited with {returncode} without a tuned table",
            "retryable": False,
            "returncode": returncode,
        }
    try:
        fieldnames, rows = _read_table(tuned_csv)
    except (OSError, ValueError, csv.Error) as exc:
        return {
            **details,
            "status": "failed",
            "reason": f"unreadable tuned table: {exc}",
            "retryable": False,
            "returncode": returncode,
        }
    tuned_rows = _valid_tuned_rows(rows)
    if lane.compare_default:
        tuned_rows, not_faster = _rows_faster_than_default(lane, tuned_rows, lane_dir / _DEFAULT_KERNEL_TIMINGS)
        details["not_faster_than_default_rows"] = not_faster
    sources = _chain_sources(aiter_root, lane)
    tuned_rows, dropped = _drop_colliding_rows(
        tuned_rows,
        _key_columns(aiter_root, lane, fieldnames),
        sources,
    )
    if not tuned_rows:
        return {
            **details,
            "status": "no_improvement",
            "reason": "no_valid_tuned_rows",
            "retryable": False,
            "returncode": returncode,
            "dropped_rows": dropped,
        }
    chain_dir = lane_dir / "config_chain"
    chain: list[Path] = []
    for index, source in enumerate(sources):
        target = chain_dir / f"{index:02d}_{source.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        chain.append(target)
    tuned_table = chain_dir / f"99_quark_session_{lane.op_name}.csv"
    _write_table(tuned_table, fieldnames, tuned_rows)
    chain.append(tuned_table)
    return {
        **details,
        "status": "candidate",
        "reason": "",
        "retryable": False,
        "returncode": returncode,
        "tuned_count": len(tuned_rows),
        "dropped_rows": dropped,
        "config_env": lane.config_env,
        "config_chain": [str(path) for path in chain],
        "tuned_table": str(tuned_table),
    }


def _user_pinned_tables(spec: Spec, lane: AiterGemmLane) -> bool:
    """Whether the launch environment sets the lane's tables outside this session."""
    value = {**os.environ, **dict(spec.runtime_env)}.get(lane.config_env, "")
    paths = [Path(item) for item in value.split(os.pathsep) if item]
    if not paths:
        return False
    if not spec.session_dir:
        return True
    # Chains this session retained are exported again on resume and stay replaceable.
    session = Path(spec.session_dir).resolve()
    return not all(path.resolve().is_relative_to(session) for path in paths)


def _runtime_candidate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "name": "aiter_vendor_gemm:" + "+".join(str(row["lane"]).removeprefix("aiter_") for row in rows),
        "runtime_env": {str(row["config_env"]): os.pathsep.join(row["config_chain"]) for row in rows},
        "phase": "vendor_gemm",
        "artifacts": {f"{row['lane']}_tuned_csv": str(row["tuned_table"]) for row in rows},
        "shape_count": sum(int(row.get("tuned_count") or 0) for row in rows),
    }


def run_aiter_gemm_tuning(
    spec: Spec,
    run_dir: str | Path,
    *,
    timeout_s: int = 3600,
    attempt_count: int = 1,
    log_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Tune server-reported untuned aiter GEMM shapes and return their runtime-env candidates."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    logs = list(log_paths if log_paths is not None else session_server_logs(spec.session_dir))
    observed = collect_untuned_shapes(logs)
    lane_results: list[dict[str, Any]] = []
    aiter_root = resolve_aiter_root(spec) if any(observed.values()) else None
    tuner_root = _tuner_root(aiter_root) if aiter_root is not None else None
    for lane in AITER_GEMM_LANES:
        observed_count = len(observed.get(lane.key) or [])
        selected = select_tuning_shapes(lane, observed.get(lane.key) or [])
        lane_shapes = selected[:_MAX_SHAPES_PER_LANE]
        if not lane_shapes:
            lane_results.append(_skipped_lane(lane, "no_untuned_shapes", shape_count=0, observed_count=0))
        elif lane.gpu_types and spec.gpu_type.lower() not in lane.gpu_types:
            lane_results.append(
                _skipped_lane(
                    lane,
                    "unsupported_gpu_type",
                    shape_count=len(lane_shapes),
                    observed_count=observed_count,
                )
            )
        elif _user_pinned_tables(spec, lane):
            lane_results.append(
                _skipped_lane(
                    lane,
                    f"explicit_env_conflict:{lane.config_env}",
                    shape_count=len(lane_shapes),
                    observed_count=observed_count,
                )
            )
        elif aiter_root is None or tuner_root is None:
            lane_results.append(
                _skipped_lane(
                    lane,
                    "aiter_source_unavailable",
                    shape_count=len(lane_shapes),
                    observed_count=observed_count,
                )
            )
        else:
            lane_results.append(
                {
                    **_run_lane(
                        lane,
                        lane_shapes,
                        spec=spec,
                        aiter_root=aiter_root,
                        tuner_root=tuner_root,
                        lane_dir=run_dir / "lanes" / lane.key,
                        timeout_s=timeout_s,
                    ),
                    "observed_count": observed_count,
                    "truncated_count": len(selected) - len(lane_shapes),
                }
            )

    tuned = [
        (lane, row)
        for lane, row in zip(AITER_GEMM_LANES, lane_results, strict=True)
        if row.get("status") == "candidate"
    ]
    groups = [[row for lane, row in tuned if not lane.own_candidate]]
    groups.extend([row] for lane, row in tuned if lane.own_candidate)
    candidates = [_runtime_candidate(rows) for rows in groups if rows]
    status = tuning_status(candidates, lane_results)
    reasons = list(dict.fromkeys(str(row.get("reason") or "") for row in lane_results if row.get("reason")))
    return {
        "status": status,
        "reason": "; ".join(reasons),
        "candidates": candidates,
        "lanes": lane_results,
        "backend": "aiter",
        "scope": "server_reported_untuned",
        "server_logs": [str(path) for path in logs],
        "aiter_root": str(aiter_root or ""),
        "retryable": any(bool(row.get("retryable")) for row in lane_results),
        "attempt_count": attempt_count,
        "tuner_version": AITER_GEMM_TUNER_VERSION,
    }
