# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""BFCL V4 backend (Berkeley Function Calling Leaderboard, the ``bfcl-eval`` package).

One workload runs two phases:

1. **generate** — ``bfcl generate`` calls the served OpenAI-compatible endpoint and
   writes ``result/<model>/BFCL_v4_<category>_result.json``.
2. **evaluate** — ``bfcl evaluate`` grades those files and writes
   ``score/<model>/.../BFCL_v4_<category>_score.json`` plus ``score/data_overall.csv``.

The model server is one the user already started. ``--skip-server-setup`` is always
set, and the endpoint is passed as ``REMOTE_OPENAI_BASE_URL``. That variable is read
by bfcl's self-hosted handlers, which send BFCL's own prompt template to
``/v1/completions`` under the handler's Hugging Face id. Hosted-API handlers (OpenAI,
Anthropic, ...) ignore it. ``Invocation.services`` stays empty: quark-eval does not
launch the server.

The headline metric is the category accuracy from each score file (correct / total).
``data_overall.csv`` is the leaderboard formula, which counts categories that were
not run as zero. The broker does not re-score either number.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, ClassVar

from pydantic import Field, ValidationInfo, model_validator

from ...backend import BackendAdapter, BackendArgs, BackendInfo, Capabilities, Invocation, Phase
from ...config import EvalRequest, ServiceConfig, Workload
from ...endpoint import ServedEndpoint
from ...pins import Layer, Pin
from ...result import BackendRun, Metric, TaskResult
from ...upstream import ClickCommand, SourceLiterals, Upstream

_NAME = "bfcl"
_SCORE_PREFIX = "BFCL_v4_"
_SCORE_SUFFIX = "_score.json"

# bfcl-eval 2026.3.23 category_mapping.TEST_COLLECTION_MAPPING, inlined so the
# adapter and its tests do not import the tool. A category added by a later release
# is rejected as an unknown task until it is added here.
_NON_LIVE = [
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
]
_LIVE = [
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
    "live_irrelevance",
    "live_relevance",
]
_MULTI_TURN = [
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
]
_WEB_SEARCH = ["web_search_base", "web_search_no_snippet"]
_MEMORY = ["memory_kv", "memory_vector", "memory_rec_sum"]
_FORMAT = ["format_sensitivity"]
_SCORING = _NON_LIVE + _LIVE + _MULTI_TURN + _WEB_SEARCH + _MEMORY
_COLLECTIONS: dict[str, list[str]] = {
    "all": _SCORING + _FORMAT,
    "all_scoring": list(_SCORING),
    "multi_turn": list(_MULTI_TURN),
    "single_turn": _NON_LIVE + _LIVE,
    "live": list(_LIVE),
    "non_live": list(_NON_LIVE),
    "non_python": ["simple_java", "simple_javascript"],
    "python": [
        "simple_python",
        "irrelevance",
        "parallel",
        "multiple",
        "parallel_multiple",
        "live_simple",
        "live_multiple",
        "live_parallel",
        "live_parallel_multiple",
        "live_irrelevance",
        "live_relevance",
    ],
    "memory": list(_MEMORY),
    "web_search": list(_WEB_SEARCH),
    "agentic": _MEMORY + _WEB_SEARCH,
}
_LEAVES = set(_SCORING + _FORMAT)
_TASKS = set(_COLLECTIONS) | _LEAVES

_NOT_BFCL = "is not a bfcl option; select test entries with test_case_ids_to_generate."
# bfcl generate flags that only configure the vLLM/SGLang server bfcl would launch.
_SERVER = (
    "configures the server bfcl would launch; quark-eval always passes --skip-server-setup and "
    "uses your running server, so set it on that server."
)
_SET_BY_QUARK = "is set by quark-eval: results go under output_dir."


class BfclArgs(BackendArgs):
    """``bfcl generate`` / ``bfcl evaluate`` options, as declared in ``bfcl_eval/__main__.py``
    of the pinned bfcl-eval release, plus the file and environment variable bfcl reads under
    their own names."""

    refused: ClassVar[dict[str, str]] = {
        "limit": _NOT_BFCL,
        "num_fewshot": _NOT_BFCL,
        "backend": _SERVER,
        "num-gpus": _SERVER,
        "gpu-memory-utilization": _SERVER,
        "enable-lora": _SERVER,
        "max-lora-rank": _SERVER,
        "lora-modules": _SERVER,
        "test-category": "is set by quark-eval from the workload's tasks.",
        "skip-server-setup": "is always set by quark-eval.",
        "result-dir": _SET_BY_QUARK,
        "score-dir": _SET_BY_QUARK,
    }
    short_options: ClassVar[dict[str, str]] = {"o": "allow-overwrite"}  # of bfcl generate
    upstream: ClassVar[tuple[Upstream, ...]] = (
        ClickCommand("bfcl_eval.__main__", "cli", ("generate",), prog="bfcl"),
        ClickCommand("bfcl_eval.__main__", "cli", ("evaluate",), main=False, prog="bfcl"),
        SourceLiterals(
            "bfcl_eval",
            {
                "test_case_ids_to_generate": "test_case_ids_to_generate.json",
                "REMOTE_OPENAI_TOKENIZER_PATH": "REMOTE_OPENAI_TOKENIZER_PATH",
            },
        ),
    )
    checked_against: ClassVar[str] = "2026.3.23"

    model: str | None = None
    """BFCL model name (`bfcl models` lists them); defaults to the service's engine.id."""
    temperature: float | None = None
    """The temperature parameter for the model (bfcl's default: 0.001)."""
    include_input_log: bool | None = Field(None, alias="include-input-log")
    """Include the fully-transformed model input in the inference log."""
    exclude_state_log: bool | None = Field(None, alias="exclude-state-log")
    """Exclude the per-turn API state from the inference log (multi-turn categories)."""
    num_threads: int | None = Field(None, alias="num-threads")
    """The number of parallel requests to the server."""
    local_model_path: str | None = Field(None, alias="local-model-path")
    """Local directory with the model's config/tokenizer/weights."""
    allow_overwrite: bool | None = Field(None, alias="allow-overwrite")
    """Allow overwriting existing results for regeneration."""
    run_ids: bool | None = Field(None, alias="run-ids")
    """Also run the entries in test_case_ids_to_generate.json; on whenever test_case_ids_to_generate is set."""
    partial_eval: bool | None = Field(None, alias="partial-eval")
    """Grade only the entries present in the result files (evaluate); defaults to run-ids."""
    test_case_ids_to_generate: dict[str, list[str]] | None = None
    """Contents of bfcl's test_case_ids_to_generate.json: a category mapped to its test ids."""
    REMOTE_OPENAI_TOKENIZER_PATH: str | None = None
    """bfcl's environment variable: the tokenizer self-hosted handlers use."""

    @model_validator(mode="after")
    def _check_ids(self, info: ValidationInfo) -> BfclArgs:
        ids = self.test_case_ids_to_generate
        if self.run_ids and not ids:
            raise ValueError(
                "run-ids reads test_case_ids_to_generate.json; set test_case_ids_to_generate to {category: [ids]}."
            )
        if ids is None:
            return self
        if not ids or not all(category in _LEAVES and values for category, values in ids.items()):
            raise ValueError(
                "test_case_ids_to_generate must map a category to a list of ids, "
                "for example {simple_python: [simple_python_0]}."
            )
        tasks = (info.context or {}).get("tasks", [])
        requested = {leaf for task in tasks for leaf in _COLLECTIONS.get(task, [task])}
        outside = sorted(set(ids) - requested)
        if outside:
            raise ValueError(
                f"test_case_ids_to_generate has {outside}, which tasks {tasks} do not include; "
                "bfcl evaluate would not grade them. Add them to tasks."
            )
        return self

    @property
    def uses_run_ids(self) -> bool:
        return bool(self.run_ids or self.test_case_ids_to_generate)

    @property
    def uses_partial_eval(self) -> bool:
        return self.partial_eval if self.partial_eval is not None else self.uses_run_ids


class BfclBackend(BackendAdapter):
    name = _NAME
    result_env = ("BFCL_*",)  # BFCL's own settings go by its name
    layers = frozenset({Layer.BENCHMARK})
    lock = Path(__file__).parent
    args_model = BfclArgs
    info = BackendInfo(
        summary="Berkeley Function Calling Leaderboard (BFCL V4): does the model call the right functions "
        "with the right arguments.",
        homepage="https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard",
        docs="https://gorilla.cs.berkeley.edu/leaderboard.html",
        license="Apache-2.0",
        package="bfcl-eval",
        command="bfcl generate, then bfcl evaluate (python -m bfcl_eval)",
        notes=(
            "Uses your running server: --skip-server-setup is always on, and quark-eval launches nothing.",
            "args.model, or the service's engine.id, must be a BFCL model name; `bfcl models` lists them.",
            "tasks takes a category (simple_python, ...) or a collection (python, live, multi_turn, ...).",
            "Accuracy is per category (correct / total). Overall Acc in score/data_overall.csv counts "
            "categories not run as zero; it is leaderboard-comparable only for a full all_scoring run.",
            "A service's api_key reaches bfcl through its environment, never its command line. bfcl waits "
            "for the server by polling <url>/models without it, so it never starts against a server that "
            "requires a key there (vLLM or SGLang with --api-key).",
        ),
    )

    def pins(self, request: EvalRequest, wl: Workload) -> dict[Layer, Pin]:
        venv = self.native_env(wl, request.service_for(wl)).managed_venv
        if venv is None:
            return {Layer.BENCHMARK: Pin.unpinned("the data comes from an interpreter of the user's own")}
        return {Layer.BENCHMARK: Pin.lock(venv.lock_digest, source="bundled in the bfcl_eval package")}

    def capabilities(self) -> Capabilities:
        return Capabilities(creates_containers=False, needs_url=True)

    def check(self, wl: Workload, svc: ServiceConfig | None) -> None:
        _check_tasks(wl.tasks)
        super().check(wl, svc)

    def build_invocation(self, request: EvalRequest, wl: Workload, workdir: Path) -> Invocation:
        _check_tasks(wl.tasks)
        args = BfclArgs.parse(wl)
        served = _served(request, wl)
        model = _model_name(args, served)
        categories = ",".join(wl.tasks)
        python = str(self.native_env().python)
        generate = [
            python,
            "-m",
            "bfcl_eval",
            "generate",
            "--model",
            model,
            "--test-category",
            categories,
            "--skip-server-setup",
            "--result-dir",
            "result",
        ]
        # model, the ids file, the env var and the evaluate-phase flag are not generate flags.
        generate += args.flags("model", "test_case_ids_to_generate", "REMOTE_OPENAI_TOKENIZER_PATH", "partial_eval")
        if args.uses_run_ids and not args.run_ids:
            generate.append("--run-ids")
        evaluate = [
            python,
            "-m",
            "bfcl_eval",
            "evaluate",
            "--model",
            model,
            "--test-category",
            categories,
            "--result-dir",
            "result",
            "--score-dir",
            "score",
        ]
        if args.uses_partial_eval:
            evaluate.append("--partial-eval")
        generated: dict[Path, str] = {}
        if args.test_case_ids_to_generate:
            ids = args.test_case_ids_to_generate
            generated[workdir / "test_case_ids_to_generate.json"] = json.dumps(ids, indent=2) + "\n"
        phases = [
            Phase(
                argv=generate,
                generated_files=generated,
                output_glob="result/**/BFCL_v4_*_result.json",
                takes_extra_args=True,
            ),
            Phase(argv=evaluate, output_glob="score/**/BFCL_v4_*_score.json"),
        ]
        return Invocation(
            phases=phases,
            services=[],
            cwd=workdir,
            output_glob="score/**/BFCL_v4_*_score.json",
            env=_phase_env(workdir, served, args),
        )

    def parse_output(self, request: EvalRequest, wl: Workload, run_dir: Path) -> BackendRun:
        args = BfclArgs.parse(wl)
        model = _model_name(args, _served(request, wl))
        found = _score_files(run_dir, model)
        results: list[TaskResult] = []
        categories: dict[str, dict[str, Any]] = {}
        missing: list[str] = []
        score_path: Path | None = None
        for task in wl.tasks:
            leaves = _leaves(task)
            rows: list[dict[str, Any]] = []
            for leaf in leaves:
                path = found.get(leaf)
                if path is None:
                    missing.append(f"score/{model.replace('/', '_')}/BFCL_v4_{leaf}_score.json")
                    continue
                header = _read_header(path)
                if header is None:
                    missing.append(str(path))
                    continue
                score_path = path
                record = {
                    "accuracy": float(header["accuracy"]),
                    "correct_count": int(header.get("correct_count") or 0),
                    "total_count": int(header["total_count"]),
                }
                categories[leaf] = record
                rows.append(record)
            if len(rows) != len(leaves):
                continue
            total = sum(row["total_count"] for row in rows)
            correct = sum(row["accuracy"] * row["total_count"] for row in rows)
            results.append(
                TaskResult(
                    task=task,
                    request_type="function_call",
                    n_samples={"original": total, "effective": total},
                    metrics=[
                        Metric(
                            name="accuracy",
                            value=(correct / total) if total else 0.0,
                            higher_is_better=True,
                        )
                    ],
                )
            )
        if not results or missing:
            return BackendRun(
                backend={"name": _NAME},
                status="failed",
                error=f"no bfcl score for {', '.join(missing) or run_dir}",
            )
        extension: dict[str, Any] = {
            "model": model,
            "partial_eval": args.uses_partial_eval,
            "leaderboard_comparable": _leaderboard_comparable(wl, args),
            "categories": categories,
        }
        overall = _overall_acc(run_dir / "score" / "data_overall.csv")
        if overall is not None:
            extension["overall_acc"] = overall
        raw_ref = run_dir / "score" / model.replace("/", "_")
        if len(categories) == 1 and score_path is not None:
            raw_ref = score_path
        return BackendRun(
            backend={"name": _NAME},  # the core records the installed bfcl-eval as its version
            status="completed",
            results=results,
            extensions={_NAME: extension},
            raw_backend_output_ref=str(raw_ref),
        )


def _check_tasks(tasks: list[str]) -> None:
    if not tasks:
        raise ValueError("bfcl: set tasks to a test category or collection (for example simple_python or python).")
    unknown = [task for task in tasks if task not in _TASKS]
    if unknown:
        raise ValueError(
            f"bfcl: unknown task(s) {unknown}; collections: {sorted(_COLLECTIONS)}; categories: {sorted(_LEAVES)}."
        )


def _served(request: EvalRequest, wl: Workload) -> ServedEndpoint:
    endpoint = request.endpoint_for(wl)
    if not isinstance(endpoint, ServedEndpoint):
        raise ValueError("bfcl: needs a service with engine.type: api and the url of your running server.")
    return endpoint


def _model_name(args: BfclArgs, served: ServedEndpoint) -> str:
    model = args.model or served.model
    if not model:
        raise ValueError(
            "bfcl: set services.<name>.engine.id (or args.model) to a BFCL model name, "
            "for example Qwen/Qwen3-8B-FC. `bfcl models` lists them."
        )
    return model


def _phase_env(workdir: Path, served: ServedEndpoint, args: BfclArgs) -> dict[str, str]:
    env = {
        # Absolute: the phases run with cwd=workdir, so a relative root would nest.
        "BFCL_PROJECT_ROOT": str(workdir.resolve()),
        "REMOTE_OPENAI_BASE_URL": _api_base(served.url),
        "REMOTE_OPENAI_API_KEY": served.api_key
        or os.environ.get("REMOTE_OPENAI_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or "EMPTY",
    }
    if served.api_key:
        env["OPENAI_API_KEY"] = served.api_key
    if args.REMOTE_OPENAI_TOKENIZER_PATH:
        env["REMOTE_OPENAI_TOKENIZER_PATH"] = args.REMOTE_OPENAI_TOKENIZER_PATH
    return env


def _api_base(url: str) -> str:
    """bfcl's REMOTE_OPENAI_BASE_URL is the /v1 root, not a full route."""
    url = url.rstrip("/")
    for route in ("/chat/completions", "/completions", "/responses"):
        if url.endswith(route):
            return url[: -len(route)]
    return url


def _leaves(task: str) -> list[str]:
    """Categories whose accuracy makes up ``task``. A collection counts only scored
    categories: format_sensitivity is unscored, and bfcl skips it for FC models."""
    if task in _COLLECTIONS:
        return [leaf for leaf in _COLLECTIONS[task] if leaf in _SCORING]
    return [task]


def _leaderboard_comparable(wl: Workload, args: BfclArgs) -> bool:
    requested: list[str] = []
    for task in wl.tasks:
        requested.extend(_leaves(task))
    return set(requested) >= set(_SCORING) and not args.uses_partial_eval and not args.uses_run_ids


def _score_files(run_dir: Path, model: str) -> dict[str, Path]:
    root = run_dir / "score" / model.replace("/", "_")
    found: dict[str, Path] = {}
    for path in sorted(root.glob(f"**/{_SCORE_PREFIX}*{_SCORE_SUFFIX}")):
        category = path.name[len(_SCORE_PREFIX) : -len(_SCORE_SUFFIX)]
        found[category] = path
    return found


def _read_header(path: Path) -> dict[str, Any] | None:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return None
    try:
        header = json.loads(text.splitlines()[0])
    except json.JSONDecodeError:
        return None
    if not isinstance(header, dict) or "accuracy" not in header or "total_count" not in header:
        return None
    return header


def _overall_acc(path: Path) -> float | None:
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    raw = str(rows[0].get("Overall Acc") or "").strip()
    if not raw or raw == "N/A":
        return None
    return float(raw.rstrip("%")) / 100.0
