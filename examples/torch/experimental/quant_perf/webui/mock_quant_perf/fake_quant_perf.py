#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Scripted stand-in for the ``quark-quant-perf`` CLI (web UI mock mode).

The web UI's ``--mock`` mode puts ``webui/mock_quant_perf/bin`` first on the agent's ``PATH``, so the agent
runs this instead of the real pipeline. It does no GPU work but reuses Quark Quant-Perf's real pieces
wherever they are cheap:

- argument parsing: the real ``cli.build_parser()`` (invalid flags fail exactly like the real CLI);
- ``progress.json``: the real ``session.progress.write_progress``;
- ``reports/final.json`` / ``reports/final.md``: the real ``build_final_summary`` / ``render_final_markdown``;
- precision modes per GPU type: the real ``quantize.search`` tables.

``state.json`` follows the real layout for the fields the UI and the quark-torch-quant-perf skill
read (``stage``, ``path``, ``mix_precision_search.result``, ``quant_ckpt_dir``, ``accuracy_attempts``,
``baseline_tps`` / ``quant_tps``, ``reporting``). Scenario: ``$QUARK_QP_MOCK_SCENARIO`` (default
``done``) from ``scenarios/*.json``; ``$QUARK_QP_MOCK_SPEED`` divides every delay.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quark.experimental.torch.quant_perf.cli import build_parser
from quark.experimental.torch.quant_perf.quantize.search import _DEFAULT_LAYER_MODES, _GPU_TYPE_TO_QUARK_HARDWARE
from quark.experimental.torch.quant_perf.reporting.service import build_final_summary, render_final_markdown
from quark.experimental.torch.quant_perf.session.persistence import write_json_atomic
from quark.experimental.torch.quant_perf.session.progress import read_progress, write_progress

SCENARIO_DIR = Path(__file__).resolve().parent / "scenarios"
TERMINAL = ("done", "perf_failed", "failed", "base_unhealthy")


def list_scenarios() -> list[str]:
    return sorted(p.stem for p in SCENARIO_DIR.glob("*.json"))


def load_scenario(name: str) -> dict[str, Any]:
    path = SCENARIO_DIR / f"{name}.json"
    if not path.is_file():
        raise SystemExit(f"[mock quark-quant-perf] unknown scenario {name!r}; available: {', '.join(list_scenarios())}")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _log(message: str) -> None:
    print(f"[Quark Quant-Perf] {message}", flush=True)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _tp(vllm_extra_args: list[str]) -> int:
    tokens = " ".join(vllm_extra_args).replace("=", " ").split()
    for i, token in enumerate(tokens):
        if token in ("--tensor-parallel-size", "-tp") and i + 1 < len(tokens):
            return int(tokens[i + 1])
    return 1


class Run:
    def __init__(self, args: Any, scenario: dict[str, Any], speed: float) -> None:
        self.args = args
        self.scenario = scenario
        self.speed = speed
        self.session = Path(args.session_dir).resolve()
        self.session.mkdir(parents=True, exist_ok=True)
        self.state_path = self.session / "state.json"
        self.state: dict[str, Any] = (
            json.loads(self.state_path.read_text()) if self.state_path.exists() else {"phase_timeline": []}
        )

    # -- helpers ---------------------------------------------------------------------------------

    def sleep(self, key: str) -> None:
        time.sleep(float(self.scenario["delays"].get(key, 0.5)) / self.speed)

    def save(self) -> None:
        write_json_atomic(self.state_path, self.state)

    def stage(self, stage: str, detail: str = "", warning: str | None = None, **progress: Any) -> None:
        self.state["stage"] = stage
        self.state["phase_timeline"].append({"ts": _now(), "action": stage, "status": "started", "detail": detail})
        self.save()
        write_progress(self.session, warning=warning, stage=stage, stage_detail=detail, **progress)

    def allowed_modes(self) -> set[str]:
        hardware = _GPU_TYPE_TO_QUARK_HARDWARE[self.args.gpu_type]
        supported = set(_DEFAULT_LAYER_MODES[hardware]) | ({"mxfp6_e2m3"} if hardware == "mi355" else set())
        requested = self.args.layer_precision_candidates
        if requested:
            return {"native"} | (set(requested) & supported)
        return set(_DEFAULT_LAYER_MODES[hardware])

    # -- pipeline --------------------------------------------------------------------------------

    def run(self) -> int:
        args, sc = self.args, self.scenario
        if self.state.get("stage") in TERMINAL and not (args.retry_accuracy_gate or args.retry_perfopt):
            _log(
                f"session already terminal ({self.state['stage']}); nothing to do. Use `report` to regenerate reports."
            )
            return 0 if self.state["stage"] == "done" else 1
        resumed = bool(self.state.get("stage"))
        self.state["mock_attempts"] = int(self.state.get("mock_attempts", 0)) + 1
        self.state.setdefault("run_spec", {k: v for k, v in vars(args).items() if k != "session_dir"})
        self.state["path"] = "direct_ptq" if args.quant_strategy else "mix_precision_search"
        perf_mode = args.performance_mode or ("optimize" if args.target_gain else "off")
        tp = _tp(args.vllm_extra_args)
        summary = {
            "model": args.model_dir,
            "framework": args.framework,
            "gpu": {"type": args.gpu_type, "first_device": args.gpu_id, "tensor_parallel_size": tp},
            "quantization": {"path": self.state["path"], "max_search_candidates": args.max_search_candidates},
            "evaluation": {"accuracy_gap": args.accuracy_gap, "accuracy_gsm8k_num_samples": args.gsm8k_num_samples},
            "optimization": {"performance_mode": perf_mode, "target_gain": args.target_gain},
            "session_dir": str(self.session),
            "mock_scenario": os.environ.get("QUARK_QP_MOCK_SCENARIO", "done"),
        }
        print("[Quark Quant-Perf] Resolved configuration:", file=sys.stderr)
        print(json.dumps(summary, indent=2), file=sys.stderr, flush=True)
        if resumed:
            _log(f"resuming session at stage {self.state['stage']!r} (attempt {self.state['mock_attempts']})")

        # Baseline health.
        if not self.state.get("baseline_gsm8k"):
            self.stage("baseline_health", "baseline health gate: GSM8K on the unquantized model")
            self.sleep("validate")
            self.sleep("baseline")
            baseline = float(sc["baseline_gsm8k"])
            self.state["baseline_gsm8k"] = baseline
            _log(f"[baseline] GSM8K = {baseline:.4f} (floor {args.baseline_floor})")
            if baseline < args.baseline_floor:
                self.stage(
                    "base_unhealthy", "baseline below floor", warning=f"base model unhealthy: GSM8K {baseline:.4f}"
                )
                return self.final("base_unhealthy", perf_mode, tp)
            self.save()

        # Quantization: fixed PTQ or mixed-precision search.
        if not self.state.get("quant_ckpt_dir"):
            if args.quant_strategy:
                self.stage("quantize", f"direct_ptq: {args.quant_strategy}")
                self.sleep("export")
            elif self.search(args):
                return 1  # crashed (resumable)
            else:
                pass
            ckpt = self.session / "quant_ckpt"
            ckpt.mkdir(exist_ok=True)
            (ckpt / "MOCK_CHECKPOINT.txt").write_text("mock quark-quant-perf checkpoint (no weights)\n")
            self.state["quant_ckpt_dir"] = str(ckpt)
            self.save()
            if self.state["path"] == "mix_precision_search" and not self.state.get("best_candidate"):
                self.stage("failed", "no valid search candidate", warning="quantize: no valid artifacts")
                return self.final("failed", perf_mode, tp)

        # Real accuracy gate.
        self.stage("accuracy", f"real accuracy gate: GSM8K {args.gsm8k_num_samples} samples on the exported checkpoint")
        self.sleep("accuracy")
        baseline, quantized = float(self.state["baseline_gsm8k"]), float(sc.get("quantized_gsm8k", 0.0))
        gap = (baseline - quantized) / baseline
        passed = gap <= args.accuracy_gap
        self.state.setdefault("accuracy_attempts", []).append(
            {
                "attempt": len(self.state.get("accuracy_attempts", [])) + 1,
                "baseline": baseline,
                "quantized": quantized,
                "gap": gap,
                "passed": passed,
            }  # fmt: skip
        )
        _log(
            f"[accuracy] baseline={baseline:.4f} quantized={quantized:.4f} gap={gap:.4f} threshold={args.accuracy_gap}"
        )
        if not passed:
            self.stage("failed", "accuracy gate failed", warning=f"accuracy gap {gap:.4f} exceeded threshold")
            return self.final("failed", perf_mode, tp)

        # Performance.
        if perf_mode == "off":
            self.stage(
                "done",
                "accuracy gate passed; performance not requested",
                best_so_far={"accuracy_gap": gap, "perf_gain": None},
            )
            return self.final("done", perf_mode, tp)
        self.stage("perfopt", "throughput benchmark: baseline", best_so_far={"accuracy_gap": gap, "perf_gain": None})
        self.sleep("throughput")
        base_tps = float(sc["baseline_tps"])
        gain = float(sc.get("quant_only_gain", 1.0))
        self.state.update(baseline_tps=base_tps, quant_tps=base_tps * gain, performance_status="measured")
        _log(f"[throughput] baseline={base_tps:.1f} tok/s quantized={base_tps * gain:.1f} tok/s gain={gain:.3f}x")
        write_progress(
            self.session,
            stage_detail="throughput benchmark: quantized",
            best_so_far={"accuracy_gap": gap, "perf_gain": gain},
        )
        target = args.target_gain or (1.2 if perf_mode == "optimize" else None)
        final_gain = gain
        if perf_mode == "optimize" and target and gain < target:
            self.stage(
                "perfopt",
                "TraceLens bottleneck analysis + GEAK kernel optimization",
                best_so_far={"accuracy_gap": gap, "perf_gain": gain},
            )
            self.sleep("kernel")
            final_gain = float(sc.get("optimized_gain", gain))
            self.state["kernel_journey"] = [
                {"kernel": "fused_moe_mxfp4", "decision": "KEEP" if final_gain > gain else "REJECT"}
            ]
            _log(f"[perfopt] kernel attempt finished; final gain {final_gain:.3f}x (target {target}x)")
        self.state["final_gain"] = final_gain
        terminal = "perf_failed" if target and final_gain < target else "done"
        self.stage(terminal, "performance target missed" if terminal == "perf_failed" else "all requested work completed",
                   best_so_far={"accuracy_gap": gap, "perf_gain": final_gain})  # fmt: skip
        return self.final(terminal, perf_mode, tp, target=target)

    def search(self, args: Any) -> bool:
        """Mixed-precision search; returns True if the scripted crash happened."""
        sc = self.scenario
        allowed = self.allowed_modes()
        cands = [c for c in sc["candidates"] if set(c["config"].values()) <= allowed]
        limit = args.max_search_candidates or len(cands)
        cands = cands[:limit]
        search_baseline = float(sc["search_baseline_gsm8k"])
        search_state = self.state.setdefault(
            "mix_precision_search",
            {
                "schema_version": 1,
                "status": "running",
                "candidate_queue": [],
                "candidate_cursor": 0,
                "termination_reason": "",
                "result": None,
            },  # fmt: skip
        )
        prior = (search_state.get("result") or {}).get("all_results") or []
        rows: list[dict[str, Any]] = [] if self.state["mock_attempts"] > 1 else list(prior)
        self.stage("quantize", f"Quark public mixed-precision search (0/{len(cands)} candidates evaluated)")
        hardware = _GPU_TYPE_TO_QUARK_HARDWARE[args.gpu_type]
        best: dict[str, Any] | None = None
        start = time.time()
        for rank, cand in enumerate(cands, 1):
            self.sleep("candidate")
            if sc.get("crash_after") is not None and self.state["mock_attempts"] == 1 and rank > int(sc["crash_after"]):
                print("(EngineCore pid=4242) ERROR [core.py:1231] RuntimeError: Worker failed with error "
                      "'HIP error: an illegal memory access was encountered'", file=sys.stderr, flush=True)  # fmt: skip
                print(
                    "RuntimeError: Engine core initialization failed. See root cause above.",
                    file=sys.stderr,
                    flush=True,
                )
                write_progress(self.session, warning="quantize: isolated search worker exited with code 1 (resumable)")
                return True
            value = float(cand["metric"])
            valid = value >= search_baseline * (1 - args.accuracy_gap)
            rows.append({"config": cand["config"], "metrics": {"gsm8k": value}, "relative_change": {"gsm8k": value / search_baseline - 1},
                         "is_valid": valid, "rank": rank})  # fmt: skip
            if valid and (best is None or cand["roofline"] > best["roofline"]):
                best = cand
            search_state["result"] = {
                "best_config": best["config"] if best else None,
                "all_results": rows,
                "baseline_metrics": {"gsm8k": search_baseline},
                "total_configs_evaluated": len(rows),
                "total_configs_available": len(cands),
                "search_time_seconds": time.time() - start,
                "granularity": "module",
                "hardware": hardware,
            }
            self.save()
            write_progress(self.session, stage="quantize",
                           stage_detail=f"Quark public mixed-precision search ({len(rows)}/{len(cands)} candidates evaluated)")  # fmt: skip
            _log(f"[search] candidate {rank}/{len(cands)}: gsm8k={value:.4f} valid={valid} config={cand['config']}")
        search_state.update(status="completed", candidate_queue=[best["config"]] if best else [], candidate_cursor=0)
        self.state["best_candidate"] = best["config"] if best else None
        self.sleep("export")
        self.save()
        return False

    def final(self, terminal: str, perf_mode: str, tp: int, target: float | None = None) -> int:
        args = self.args
        self.state["terminal_stage"] = terminal
        write_progress(self.session, stage="final", stage_detail="FINAL: generating reports")
        self.sleep("final")
        search = self.state.get("mix_precision_search") or {}
        result = search.get("result") or {}
        attempts = self.state.get("accuracy_attempts") or []
        accepted = next((a for a in reversed(attempts) if a.get("passed")), attempts[-1] if attempts else {})
        base_tps, quant_tps = self.state.get("baseline_tps"), self.state.get("quant_tps")
        final_gain = self.state.get("final_gain")
        performance = (
            {}
            if base_tps is None
            else {
                "baseline_tps": base_tps,
                "quantized_tps": quant_tps,
                "final_tps": base_tps * (final_gain or 1),
                "quant_only_gain": quant_tps / base_tps,
                "final_gain": final_gain,
            }  # fmt: skip
        )
        breakdown = {
            "session": {"session_id": self.session.name, "session_dir": str(self.session), "stop_reason": terminal},
            "workload": {
                "isl": args.isl,
                "osl": args.osl,
                "bench_concurrency": args.bench_concurrency,
                "gpu_type": args.gpu_type,
                "tp": tp,
            },
            "quantization_search": {
                "winner": self.state.get("best_candidate"),
                "status": search.get("status"),
                "termination_reason": search.get("termination_reason"),
                "all_results": result.get("all_results") or [],
                "total_configs_evaluated": result.get("total_configs_evaluated"),
                "total_configs_available": result.get("total_configs_available"),
                "quant_checkpoint": self.state.get("quant_ckpt_dir"),
            },
            "final": {
                "accuracy": {k: accepted.get(k) for k in ("baseline", "quantized", "gap", "passed")}
                if accepted
                else {},
                "performance": performance,
                "retained_patches": [],
            },  # fmt: skip
            "accuracy": {"threshold": args.accuracy_gap},
            "performance": {
                "status": "not_requested" if perf_mode == "off" else ("measured" if base_tps else "not_completed"),
                "target_gain": target,
                "target_met": None if target is None or final_gain is None else final_gain >= target,
            },
            "capability_summary": {"kernel_optimization": {"attempts": len(self.state.get("kernel_journey") or [])}},
            "warnings": (read_progress(self.session) or {}).get("warnings") or [],
            "versions": {"quant_perf": "mock"},
        }
        final = build_final_summary(breakdown)
        reports = self.session / "reports"
        reports.mkdir(exist_ok=True)
        paths = {
            "final_json": str(reports / "final.json"),
            "final_md": str(reports / "final.md"),
            "session_breakdown_json": str(self.session / "session_breakdown.json"),
            "session_report_md": str(self.session / "session_report.md"),
        }
        write_json_atomic(reports / "final.json", final)
        (reports / "final.md").write_text(render_final_markdown(final), encoding="utf-8")
        write_json_atomic(self.session / "session_breakdown.json", breakdown)
        (self.session / "session_report.md").write_text(
            f"# Session report (mock)\n\n- Terminal stage: `{terminal}`\n- Scenario: "
            f"`{os.environ.get('QUARK_QP_MOCK_SCENARIO', 'done')}`\n\nSee reports/final.md.\n",
            encoding="utf-8",
        )
        self.state["stage"] = terminal
        self.state["reporting"] = {"status": "complete", "paths": paths, "error": ""}
        self.save()
        write_progress(
            self.session, stage=terminal, stage_detail=f"terminal: {terminal}", report_status="complete", reports=paths
        )
        status = {
            "done": "success",
            "perf_failed": "perf_below_target",
            "failed": "failed",
            "base_unhealthy": "base_unhealthy",
        }[terminal]
        print(json.dumps({"status": status, "quant_ckpt_dir": self.state.get("quant_ckpt_dir") or "",
                          "message": terminal, "report_status": "complete"}, indent=2), flush=True)  # fmt: skip
        return 0 if terminal == "done" else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "status":
        session = argv[argv.index("--session") + 1] if "--session" in argv else None
        progress = read_progress(Path(session)) if session else None
        if progress is None:
            print(f"no progress.json found under {session}", file=sys.stderr)
            return 1
        print(json.dumps(progress, indent=2))
        return 0
    if argv and argv[0] == "report":
        session = Path(argv[argv.index("--session") + 1]) if "--session" in argv else None
        final = session / "reports" / "final.md" if session else None
        if final is None or not final.exists():
            print("report: session is not terminal yet", file=sys.stderr)
            return 1
        print(final.read_text())
        return 0
    if argv and argv[0] in ("bottlenecks", "gc", "backend-probe", "eval", "knowledge"):
        print(f"[mock quark-quant-perf] subcommand {argv[0]!r} is not simulated in mock mode", file=sys.stderr)
        return 2
    parser = build_parser()
    parser.prog = "quark-quant-perf"
    args = parser.parse_args(argv)
    if args.session_dir is None:
        args.session_dir = f"./runs/{datetime.now():%Y%m%d-%H%M%S}"
    scenario = load_scenario(os.environ.get("QUARK_QP_MOCK_SCENARIO", "done"))
    speed = float(os.environ.get("QUARK_QP_MOCK_SPEED", "1") or 1)
    return Run(args, scenario, speed).run()


if __name__ == "__main__":
    sys.exit(main())
