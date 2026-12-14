#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for the scripts shipped with skills/quark-onnx-accuracy-tuning.

Everything runs on CPU against a two-conv model small enough to quantize in well under a second.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
from onnx import TensorProto, helper

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / "skills" / "quark-onnx-accuracy-tuning"
SCRIPTS = SKILL_DIR / "scripts"
CONTRACTS = SKILL_DIR / "references" / "contracts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from plan_configs import plan_configs  # noqa: E402
from render_repro import config_source  # noqa: E402
from tuning_lib.dedupe import Internals, classify, quiet_quark, read_option_names  # noqa: E402
from tuning_lib.qconfig_builder import ConfigError, build_qconfig, convert_exclude  # noqa: E402
from tuning_lib.records import Records, best_record, drop, standard_error, target_met, threshold  # noqa: E402
from tuning_lib.stage2 import run_stage2  # noqa: E402

FINETUNE_KEYS = ("algorithms", "adaround_params", "adaquant_params")

A8W8 = {
    "activation": "Int8Spec",
    "activation_params": {"symmetric": True, "calibration_method": "MinMax"},
    "weight": "Int8Spec",
    "weight_params": {"symmetric": True, "calibration_method": "MinMax"},
}


class DoubleConvModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(16, 1, 3, 1, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1, 1)
        with torch.no_grad():
            self.conv2.weight *= 100.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.flatten(self.pool(self.conv2(self.relu(self.conv1(x)))), 1))


READER_SRC = """
import numpy as np
from onnxruntime.quantization.calibrate import CalibrationDataReader


def samples(seed, n):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, 1, (1, 3, 8, 8)).astype(np.float32) for _ in range(n)]


class Reader(CalibrationDataReader):
    def __init__(self):
        self.data = samples(0, 8)
        self.it = None

    def get_next(self):
        if self.it is None:
            self.it = iter(self.data)
        x = next(self.it, None)
        return None if x is None else {"input": x}

    def rewind(self):
        self.it = None

    def __len__(self):
        return len(self.data)


def make_calib_reader():
    return Reader()


def calib_sample_ids():
    return [f"c{i}" for i in range(8)]
"""

EVALUATOR_SRC = """
import numpy as np
import onnxruntime as ort
from tiny_reader import samples

FLOAT = __FLOAT_MODEL__
X = samples(1, 16)
_ref = None


def _run(path):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"input": x})[0].ravel() for x in X])


def evaluate(model_path):
    global _ref
    if _ref is None:
        _ref = _run(FLOAT)
    out = _run(model_path)
    return float(100.0 * np.mean(np.abs(out - _ref) <= 0.02 * (np.abs(_ref) + 1e-3)))


def eval_sample_ids():
    return [f"e{i}" for i in range(16)]
"""


@pytest.fixture(scope="module")
def ws(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("acc_tuning")
    torch.manual_seed(42)
    model = root / "tiny.onnx"
    torch.onnx.export(
        DoubleConvModel(),
        torch.randn(1, 3, 8, 8),
        str(model),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )
    (root / "tiny_reader.py").write_text(READER_SRC)
    (root / "tiny_eval.py").write_text(EVALUATOR_SRC.replace("__FLOAT_MODEL__", repr(str(model))))
    sys.path.insert(0, str(root))
    import tiny_reader  # noqa: F401  (registers the module the evaluator imports)

    return SimpleNamespace(
        root=root, model=str(model), reader=str(root / "tiny_reader.py"), evaluator=str(root / "tiny_eval.py")
    )


def write_plan(ws: SimpleNamespace, name: str, space: dict, **overrides: object) -> Path:
    workdir = ws.root / name
    workdir.mkdir()
    plan = {
        "workflow": "quark-onnx-accuracy-tuning",
        "model": {"path": ws.model},
        "user_code": {"reader_file": ws.reader, "evaluator_file": ws.evaluator},
        "metric": {"name": "match%", "higher_is_better": True, "scale": "percent", "eval_samples": 16},
        "target": {"type": "none"},
        "deployment_target": "cpu",
        "search_space": space,
        "finetune": {"n_trials": 0},
        "run": {"workdir": str(workdir), "keep_models": "best", "max_identical_failures": 3},
        "requires_confirmation": False,
    }
    plan.update(overrides)
    path = workdir / "tuning_plan.json"
    path.write_text(json.dumps(plan, indent=2))
    return path


def script(name: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPTS / name), *args], capture_output=True, text=True, timeout=900, check=False
    )


def quantize_bytes(ws: SimpleNamespace, params: dict, out: Path) -> bytes:
    import tiny_reader

    from quark.onnx import ModelQuantizer
    from quark.onnx.calibration import CachedDataReader

    with quiet_quark():
        ModelQuantizer(build_qconfig(params)).quantize_model(
            model_input=ws.model,
            model_output=str(out),
            calibration_data_reader=CachedDataReader(tiny_reader.make_calib_reader()),
        )
    return out.read_bytes()


def merged(base: dict, **changes: object) -> dict:
    out = copy.deepcopy(base)
    for key, value in changes.items():
        if "." in key:
            block, sub = key.split(".")
            out[block][sub] = value
        else:
            out[key] = value
    return out


# ----------------------------------------------------------------------------- builder


def test_builder_matches_autosearchpro_mapping(ws: SimpleNamespace) -> None:
    """For every built-in preset config, our QConfig maps exactly as AutoSearchPro's does."""
    from quark.onnx.quantization.auto_search import auto_search_pro as asp
    from quark.onnx.quantization.auto_search.qconfig_mapping import AUTO_SEARCH_CONFIGS
    from quark.onnx.quantization.config.maps import _check_q_config, _map_q_config

    captured = []

    class Capture:
        def __init__(self, qconfig: object) -> None:
            captured.append(qconfig)

        def quantize_model(self, **_: object) -> None:
            return None

    inst = asp.AutoSearchPro.__new__(asp.AutoSearchPro)
    inst.model_input = ws.model
    inst.calib_data_reader = SimpleNamespace(reset_iter=lambda: None)
    inst.logger = logging.getLogger("parity")
    original = asp.ONNXModelQuantizer
    asp.ONNXModelQuantizer = Capture
    try:
        checked = 0
        for name, preset in AUTO_SEARCH_CONFIGS.items():
            space = {k: v for k, v in copy.deepcopy(preset["search_space"]).items() if k not in FINETUNE_KEYS}
            for params in asp.generate_all_configs(space):
                inst._onnx_quantize_model(copy.deepcopy(params), "unused.onnx")
                theirs, ours = copy.deepcopy(captured[-1]), build_qconfig(params)
                with quiet_quark():
                    _check_q_config(theirs, ws.model)
                    _check_q_config(ours, ws.model)
                    assert _map_q_config(ours, ws.model) == _map_q_config(theirs, ws.model), (name, params)
                assert [type(a) for a in ours.algo_config] == [type(a) for a in theirs.algo_config]
                checked += 1
        assert checked == 36 + 3 + 36 + 12
    finally:
        asp.ONNXModelQuantizer = original


def test_exclude_conversion() -> None:
    assert convert_exclude(None) is None
    assert convert_exclude("n1") == ["n1"]
    assert convert_exclude(["a", "b"]) == ["a", "b"]
    got = convert_exclude({"nodes": ["a"], "subgraphs": [{"start": ["s"], "end": ["e"]}], "label": "tail"})
    assert got == ["a", (["s"], ["e"])]
    assert isinstance(got[1], tuple)
    with pytest.raises(ConfigError, match="silently ignored"):
        convert_exclude([["s"], ["e"]])
    with pytest.raises(ConfigError):
        convert_exclude({"nodes": ["a"], "start": ["s"]})


def test_rendered_repro_builds_the_same_qconfig() -> None:
    params = merged(
        A8W8,
        **{"activation_params.calibration_method": "LayerwisePercentile", "weight_params.quant_granularity": "Channel"},
    )
    params.update(
        {
            "cle_algo": "cle",
            "cle_params": {"cle_steps": -1},
            "algorithms": "adaround",
            "adaround_params": {"NumIterLR": [200, 0.05], "optim_device": "cpu"},
            "exclude": {"nodes": ["n1"], "subgraphs": [{"start": ["s"], "end": ["e"]}]},
            "PercentileCandidates": [99.9, 99.99],
            "FoldRelu": True,
        }
    )
    imports, body = config_source(params)
    namespace: dict = {}
    exec(imports + "\n\ndef build_config():\n" + body + "\n", namespace)
    assert namespace["build_config"]().to_dict() == build_qconfig(params).to_dict()


# ------------------------------------------------------------------------ validation


@pytest.mark.parametrize(
    "params, reason",
    [
        (merged(A8W8, **{"activation_params.scale_type": "Int16"}), "Quark rejects it"),
        (
            {
                "activation": "XInt8Spec",
                "activation_params": {"symmetric": False},
                "weight": "XInt8Spec",
                "weight_params": {"symmetric": True},
            },
            "symmetric activations",
        ),
        (
            {"activation": "XInt8Spec", "weight": "XInt8Spec", "weight_params": {"quant_granularity": "Channel"}},
            "per-tensor",
        ),
        (merged(A8W8, activation="Int9Spec"), "unknown activation spec"),
        (merged(A8W8, FoldRelux=True), "unknown option"),
    ],
)
def test_invalid_configs_are_named(ws: SimpleNamespace, params: dict, reason: str) -> None:
    with quiet_quark():
        result = classify(params, ws.model, Internals())
    assert not result["valid"]
    assert reason in result["reason"]


LEGACY_KEYS = [("SmoothAlpha", 0.6), ("CLESteps", 2), ("RMatrixDim", 64), ("AutoMixprecision", {})]


def test_read_but_unlisted_options_are_accepted(ws: SimpleNamespace) -> None:
    """RemoveQDQConvSilu is read by Quark's post-processing but absent from QCONFIG_ALL_PARAMS."""
    internals = Internals()
    with quiet_quark():
        ok = classify(merged(A8W8, RemoveQDQConvSilu=True), ws.model, internals)
        typo = classify(merged(A8W8, FoldRelux=True), ws.model, internals)
    assert ok["valid"], ok["reason"]
    assert "RemoveQDQConvSilu" in internals.read_but_unlisted
    assert not typo["valid"] and "did you mean FoldRelu" in typo["reason"]


def test_legacy_algorithm_keys_are_accepted(ws: SimpleNamespace) -> None:
    """The algorithms read their configs, so only convert_legacy_arguments reads these keys any more."""
    internals = Internals()
    with quiet_quark():
        results = [classify(merged(A8W8, **{key: value}), ws.model, internals) for key, value in LEGACY_KEYS]
    assert all(r["valid"] for r in results), [r["reason"] for r in results if not r["valid"]]
    assert {"SmoothAlpha", "CLESteps", "RMatrixDim", "AutoMixprecision"} <= set(internals.allowed_keys)
    assert read_option_names()["SmoothAlpha"] == "quark/onnx/quantization/config/legacy_arguments.py"


def test_preset_enumeration_counts(ws: SimpleNamespace) -> None:
    from quark.onnx.quantization.auto_search.qconfig_mapping import AUTO_SEARCH_CONFIGS

    expected = {"ADVANCED_SEARCH": (36, 36), "XINT8_SEARCH": (3, 3), "A8W8_SEARCH": (36, 24), "A16W8_SEARCH": (12, 12)}
    for name, (enumerated, to_run) in expected.items():
        plan = {
            "model": {"path": ws.model},
            "search_space": copy.deepcopy(AUTO_SEARCH_CONFIGS[name]["search_space"]),
            "deployment_target": "cpu",
            "run": {"workdir": str(ws.root)},
            "finetune": {"n_trials": 4},
        }
        result = plan_configs(plan, None)
        assert (result["summary"]["enumerated"], result["summary"]["to_run"]) == (enumerated, to_run), name
        assert result["summary"]["dedupe_mode"] == "effective"
        assert result["finetune"]["enabled"]
        if name == "A8W8_SEARCH":
            assert {tuple(c["differs_in"]) for c in result["configs"] if c["status"] == "duplicate"} == {
                ("PercentileCandidates",)
            }


def test_run_order_is_cheapest_first(ws: SimpleNamespace) -> None:
    space = {
        "activation": ["Int16Spec", "Int8Spec"],
        "activation_params": {
            "symmetric": [False, True],
            "calibration_method": ["LayerwisePercentile", "MinMax"],
            "only_if": "activation",
        },
        "weight": ["Int8Spec"],
        "weight_params": {"symmetric": [True], "calibration_method": ["MinMax"], "only_if": "weight"},
        "exclude": [None, {"nodes": ["/conv2/Conv"], "label": "conv2"}],
    }
    plan = {
        "model": {"path": ws.model},
        "search_space": space,
        "deployment_target": "cpu",
        "run": {"workdir": str(ws.root)},
    }
    runs = sorted((c for c in plan_configs(plan, None)["configs"] if c["status"] == "run"), key=lambda c: c["order"])
    first = runs[0]["params"]
    assert first["activation"] == "Int8Spec"
    assert first["activation_params"] == {"symmetric": True, "calibration_method": "MinMax"}
    assert first.get("exclude") is None
    assert runs[-1]["params"]["activation"] == "Int16Spec"
    plan["order"] = {"manual": [runs[-1]["id"]]}
    reordered = sorted(
        (c for c in plan_configs(plan, None)["configs"] if c["status"] == "run"), key=lambda c: c["order"]
    )
    assert reordered[0]["id"] == runs[-1]["id"]


# ----------------------------------------------------------------------------- dedupe

TENSOR_OVERRIDE = {"input": [{"symmetric": True}]}

SAME_MODEL = [
    (
        "PercentileCandidates outside LayerwisePercentile",
        {"PercentileCandidates": [99.9]},
        {"PercentileCandidates": [99.99]},
    ),
    ("Percentile outside Percentile", {"Percentile": 99.9}, {"Percentile": 99.99}),
    ("LWPMetric outside LayerwisePercentile", {"LWPMetric": "mse"}, {"LWPMetric": "mae"}),
    (
        "CalibMovingAverageConstant without moving average",
        {"CalibMovingAverageConstant": 0.5},
        {"CalibMovingAverageConstant": 0.01},
    ),
    ("FoldRelu under Int8 x Int8", {"FoldRelu": True}, {"FoldRelu": False}),
    ("AlignConcat under Int8 x Int8", {"AlignConcat": True}, {"AlignConcat": False}),
    (
        "weight Percentile == MinMax",
        {"weight_params.calibration_method": "Percentile"},
        {"weight_params.calibration_method": "MinMax"},
    ),
    (
        "activation granularity is never read",
        {"activation_params.quant_granularity": "Channel"},
        {"activation_params.quant_granularity": "Tensor"},
    ),
    (
        "CalibOptimizeMem only picks the cache",
        {"activation_params.calibration_method": "Percentile", "CalibOptimizeMem": True},
        {"activation_params.calibration_method": "Percentile", "CalibOptimizeMem": False},
    ),
]

DIFFERENT_MODEL = [
    ("activation method", {"activation_params.calibration_method": "Percentile"}, {}),
    ("activation symmetry", {"activation_params.symmetric": False}, {}),
    ("weight MinMSE", {"weight_params.calibration_method": "MinMSE"}, {}),
    (
        "FoldRelu under A16W8",
        {"activation": "Int16Spec", "FoldRelu": True},
        {"activation": "Int16Spec", "FoldRelu": False},
    ),
    # Quark's summary table tags Convert*ToDPUVersion NPU-CNN only; ExtendedQDQQuantizer reads them too.
    (
        "ConvertLeakyReluToDPUVersion under A16W8",
        {"activation": "Int16Spec", "ConvertLeakyReluToDPUVersion": True},
        {"activation": "Int16Spec", "ConvertLeakyReluToDPUVersion": False},
    ),
    # A non-empty TensorQuantOverrides switches Int8 x Int8 to ExtendedQDQQuantizer (the models differ).
    (
        "AlignPool under Int8 x Int8 with a tensor override",
        {"TensorQuantOverrides": TENSOR_OVERRIDE, "AlignPool": True},
        {"TensorQuantOverrides": TENSOR_OVERRIDE, "AlignPool": False},
    ),
    (
        "AlignEltwiseQuantType under Int8 x Int8 with a tensor override",
        {"TensorQuantOverrides": TENSOR_OVERRIDE, "AlignEltwiseQuantType": True},
        {"TensorQuantOverrides": TENSOR_OVERRIDE},
    ),
]


def test_quantization_is_byte_deterministic(ws: SimpleNamespace, tmp_path: Path) -> None:
    assert quantize_bytes(ws, A8W8, tmp_path / "a.onnx") == quantize_bytes(ws, A8W8, tmp_path / "b.onnx")


@pytest.mark.parametrize("rule, a, b", SAME_MODEL, ids=[r for r, _, _ in SAME_MODEL])
def test_merged_configs_produce_identical_models(
    ws: SimpleNamespace, tmp_path: Path, rule: str, a: dict, b: dict
) -> None:
    """The safety net for every dedupe rule: equal keys must mean byte-identical models."""
    pa, pb = merged(A8W8, **a), merged(A8W8, **b)
    internals = Internals()
    with quiet_quark():
        ka, kb = classify(pa, ws.model, internals), classify(pb, ws.model, internals)
    assert ka["valid"] and kb["valid"]
    assert ka["key"] == kb["key"], rule
    assert quantize_bytes(ws, pa, tmp_path / "a.onnx") == quantize_bytes(ws, pb, tmp_path / "b.onnx"), rule


@pytest.mark.parametrize("rule, a, b", DIFFERENT_MODEL, ids=[r for r, _, _ in DIFFERENT_MODEL])
def test_distinct_configs_keep_distinct_keys(ws: SimpleNamespace, rule: str, a: dict, b: dict) -> None:
    internals = Internals()
    with quiet_quark():
        ka = classify(merged(A8W8, **a), ws.model, internals)
        kb = classify(merged(A8W8, **b), ws.model, internals)
    assert ka["key"] != kb["key"], rule


# ---------------------------------------------------------------------------- records


def test_drop_threshold_and_noise_floor() -> None:
    assert drop(75.0, 76.0, True) == pytest.approx(1.0)
    assert drop(0.30, 0.25, False) == pytest.approx(0.05)
    assert threshold({"type": "max_drop_abs", "value": 1.0}, 76.0, True) == 75.0
    assert threshold({"type": "max_drop_rel", "value": 10}, 0.2, False) == pytest.approx(0.22)
    assert threshold({"type": "absolute", "value": 70}, 76.0, True) == 70
    assert threshold({"type": "none"}, 76.0, True) is None
    assert target_met(75.0, 75.0, True) is True
    assert target_met(0.23, 0.22, False) is False
    assert standard_error(76.0, 1000, "percent") == pytest.approx(100 * math.sqrt(0.76 * 0.24 / 1000))
    assert standard_error(30.0, 1000, "other") is None
    recs = [
        {"stage": 1, "status": "ok", "drop": 1.0, "order": 2, "id": "c2"},
        {"stage": 2, "status": "ok", "drop": 1.0, "order": 0, "id": "t0"},
        {"stage": 1, "status": "ok", "drop": 1.0, "order": 1, "id": "c1"},
        {"stage": 1, "status": "failed", "id": "c3"},
    ]
    assert best_record(recs)["id"] == "c1"


# ------------------------------------------------------------------------ end to end


@pytest.fixture(scope="module")
def e2e(ws: SimpleNamespace) -> SimpleNamespace:
    """One full intake -> baseline -> plan -> run pass, shared by the end-to-end tests."""
    space = {
        "activation": ["Int8Spec", "Int16Spec"],
        "activation_params": {
            "symmetric": [True],
            "calibration_method": ["MinMax", "Percentile"],
            "only_if": "activation",
        },
        "weight": ["Int8Spec"],
        "weight_params": {"symmetric": [True], "calibration_method": ["MinMax"], "only_if": "weight"},
    }
    plan = write_plan(
        ws,
        "e2e",
        space,
        target={"type": "absolute", "value": 50.0},
        metric={
            "name": "match%",
            "higher_is_better": True,
            "scale": "percent",
            "eval_samples": 16,
            "reference_float": 100.0,
        },
    )
    workdir = plan.parent
    assert script("inspect_model.py", ws.model, "--out", str(workdir / "model_facts.json")).returncode == 0
    baseline = script("check_baseline.py", "--plan", str(plan))
    assert baseline.returncode == 0, baseline.stdout + baseline.stderr
    assert script("plan_configs.py", "--plan", str(plan)).returncode == 0
    run = script("run_tuning.py", "--plan", str(plan))
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    return SimpleNamespace(plan=plan, workdir=workdir, records=Records(workdir / "results.jsonl").all())


def test_pipeline_early_stop_resume_and_reproduce(e2e: SimpleNamespace) -> None:
    plan, workdir, records = e2e.plan, e2e.workdir, e2e.records
    met = [r for r in records if r.get("target_met")]
    assert len(met) == 1 and records[-1] is not None and records[-1]["id"] == met[0]["id"], "stops at the first hit"
    assert all(r["params"]["activation"] == "Int8Spec" for r in records[:-1]), "A8W8 runs before A16W8"
    best = json.loads((workdir / "best" / "best_config.json").read_text())
    assert best["id"] == met[0]["id"] and best["target_met"] is True
    assert Path(best["model_path"]).exists()
    log = (workdir / "tuning_log.md").read_text()
    for r in records:
        assert f"`{r['id']}`" in log

    again = script("run_tuning.py", "--plan", str(plan))
    assert again.returncode != 0 and "--resume" in again.stdout + again.stderr
    resumed = script("run_tuning.py", "--plan", str(plan), "--resume")
    assert resumed.returncode == 0
    assert len(Records(workdir / "results.jsonl").all()) == len(records), "resume re-runs nothing"

    repro = subprocess.run(
        [sys.executable, best["reproduce_script"]], capture_output=True, text=True, timeout=600, check=False
    )
    assert repro.returncode == 0, repro.stderr[-3000:]
    assert "difference from the logged result: +0" in repro.stdout


def test_pipeline_artifacts_match_their_schemas(e2e: SimpleNamespace) -> None:
    """Every artifact the run writes validates against the skill's own contract."""
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator
    workdir = e2e.workdir
    for name, path in [
        ("tuning_plan", e2e.plan),
        ("model_facts", workdir / "model_facts.json"),
        ("baseline", workdir / "baseline.json"),
        ("configs", workdir / "configs.json"),
        ("best_config", workdir / "best" / "best_config.json"),
    ]:
        schema = json.loads((CONTRACTS / f"{name}.schema.json").read_text())
        validator.check_schema(schema)
        assert not list(validator(schema).iter_errors(json.loads(path.read_text()))), name
    record_schema = validator(json.loads((CONTRACTS / "result_record.schema.json").read_text()))
    for r in e2e.records:
        assert not list(record_schema.iter_errors(r)), r["id"]


def _forced_configs(workdir: Path, entries: list[tuple[str, dict]]) -> None:
    """Replace configs.json's run list with the given (label, params) entries, in order."""
    configs = json.loads((workdir / "configs.json").read_text())
    template = configs["configs"][0]
    configs["configs"] = [
        {**template, "id": f"c{i:03d}", "index": i, "order": i, "params": params, "label": label, "status": "run"}
        for i, (label, params) in enumerate(entries, 1)
    ]
    (workdir / "configs.json").write_text(json.dumps(configs))


def test_identical_failures_skip_configs_that_share_the_cause(ws: SimpleNamespace) -> None:
    """Configs failing the same way because of shared settings are skipped; the rest still run.

    A config is skipped only if it agrees with every failing config on every setting they all agree on.
    """
    plan = write_plan(ws, "shared_cause", {"activation": ["Int8Spec"], "weight": ["Int8Spec"]})
    plan_data = json.loads(plan.read_text())
    plan_data["run"]["max_identical_failures"] = 2
    plan.write_text(json.dumps(plan_data))
    workdir = plan.parent
    assert script("check_baseline.py", "--plan", str(plan)).returncode == 0
    assert script("plan_configs.py", "--plan", str(plan)).returncode == 0
    # MinMax with ScaleType.Int16 raises ValueError inside quantize_model.
    broken = {"activation_params.scale_type": "Int16"}
    _forced_configs(
        workdir,
        [
            ("broken sym tensor", merged(A8W8, **broken)),
            (
                "broken asym channel",
                merged(
                    A8W8,
                    **broken,
                    **{"activation_params.symmetric": False, "weight_params.quant_granularity": "Channel"},
                ),
            ),
            ("good percentile", merged(A8W8, **{"activation_params.calibration_method": "Percentile"})),
            ("broken sym channel", merged(A8W8, **broken, **{"weight_params.quant_granularity": "Channel"})),
            # Percentile with ScaleType.Int16 is valid: it differs from the failing group's shared MinMax.
            ("percentile int16", merged(A8W8, **broken, **{"activation_params.calibration_method": "Percentile"})),
        ],
    )
    run = script("run_tuning.py", "--plan", str(plan))
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    records = {r["id"]: r for r in Records(workdir / "results.jsonl").all()}
    assert [records[i]["status"] for i in ("c001", "c002", "c003", "c004", "c005")] == [
        "failed",
        "failed",
        "ok",
        "skipped",
        "ok",
    ]
    assert "activation_params.scale_type" in records["c004"]["reason"]
    assert "activation_params.calibration_method" in records["c004"]["reason"]
    assert "skipped" in (workdir / "tuning_log.md").read_text()


BAD_EVALUATOR = """
from tiny_eval import FLOAT, evaluate as _good


def evaluate(model_path):
    if model_path == FLOAT:
        return _good(model_path)
    raise RuntimeError("evaluator cannot open quantized models")
"""


def test_identical_failures_with_nothing_in_common_stop_the_run(ws: SimpleNamespace) -> None:
    bad = ws.root / "bad_eval.py"
    bad.write_text(BAD_EVALUATOR)
    plan = write_plan(ws, "systemic", {"activation": ["Int8Spec"], "weight": ["Int8Spec"]})
    plan_data = json.loads(plan.read_text())
    plan_data["run"]["max_identical_failures"] = 2
    plan_data["user_code"]["evaluator_file"] = str(bad)
    plan.write_text(json.dumps(plan_data))
    workdir = plan.parent
    assert script("check_baseline.py", "--plan", str(plan)).returncode == 0
    assert script("plan_configs.py", "--plan", str(plan)).returncode == 0
    _forced_configs(
        workdir,
        [
            ("minmax sym", A8W8),
            (
                "percentile asym",
                merged(
                    A8W8, **{"activation_params.calibration_method": "Percentile", "activation_params.symmetric": False}
                ),
            ),
            ("minmax asym", merged(A8W8, **{"activation_params.symmetric": False})),
        ],
    )
    run = script("run_tuning.py", "--plan", str(plan))
    records = Records(workdir / "results.jsonl").all()
    assert [r["id"] for r in records] == ["c001", "c002"], "stops before c003"
    assert all(r["status"] == "failed" and r["phase"] == "evaluate" for r in records)
    assert run.returncode == 2
    assert "repeated identical failures" in (workdir / "tuning_log.md").read_text()


def test_per_channel_on_old_opset_is_flagged_at_plan_time(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = tmp_path / "opset12.onnx"
    torch.onnx.export(
        DoubleConvModel(),
        torch.randn(1, 3, 8, 8),
        str(model),
        input_names=["input"],
        output_names=["output"],
        opset_version=12,
        dynamo=False,
    )
    per_channel = merged(A8W8, **{"weight_params.quant_granularity": "Channel"})
    internals = Internals()
    with quiet_quark():
        flagged = classify(per_channel, str(model), internals)
        fixed = classify(merged(per_channel, ConvertOpsetVersion=13), str(model), internals)
        per_tensor = classify(A8W8, str(model), internals)
    assert not flagged["valid"] and "ConvertOpsetVersion" in flagged["reason"]
    assert fixed["valid"] and per_tensor["valid"]
    from inspect_model import inspect

    assert any(t["id"] == "opset_below_13" for t in inspect(str(model))["triggers"])


def test_stage2_pins_the_winner_prunes_failures_and_stops_on_target(ws: SimpleNamespace, tmp_path: Path) -> None:
    import tiny_eval
    import tiny_reader

    finetune = {
        "algorithms": ["adaround"],
        "adaround_params": {
            "num_iterations": {"type": "int", "low": 5, "high": 10, "step": 5},
            "learning_rate": {"type": "float", "low": 0.01, "high": 0.1, "log": True},
            "optim_device": ["cpu"],
            "infer_device": ["cpu"],
            "only_if": {"algorithms": "adaround"},
        },
    }
    pinned = merged(A8W8, activation="Int16Spec", FoldRelu=True, exclude={"nodes": ["/fc/Gemm"]})
    seen: list[dict] = []
    common = {
        "float_model": ws.model,
        "float_metric": 100.0,
        "higher_is_better": True,
        "finetune_space": finetune,
        "make_calib_reader": tiny_reader.make_calib_reader,
        "evaluate": tiny_eval.evaluate,
        "record_sink": seen.append,
        "seq_start": 0,
    }

    # Unreachable target: the full budget runs even though the ranges are continuous,
    # and every trial carries the pinned non-string settings.
    result = run_stage2(thr=1e9, pinned=pinned, n_trials=3, out_dir=tmp_path / "budget", **common)
    assert result["stop_reason"] == "budget_exhausted", result
    assert len(seen) == 3
    for r in seen:
        assert r["status"] == "ok"
        assert r["params"]["FoldRelu"] is True and r["params"]["exclude"] == {"nodes": ["/fc/Gemm"]}
        assert r["params"]["activation"] == "Int16Spec" and r["params"]["algorithms"] == "adaround"

    seen.clear()
    result = run_stage2(thr=-1.0, pinned=pinned, n_trials=3, out_dir=tmp_path / "target", **common)
    assert result["stop_reason"] == "target_met" and len(seen) == 1

    # A range with low == high makes TPE re-sample one point: only the first trial fine-tunes.
    seen.clear()
    fixed_point = copy.deepcopy(finetune)
    fixed_point["adaround_params"]["num_iterations"] = {"type": "int", "low": 5, "high": 5}
    fixed_point["adaround_params"]["learning_rate"] = [0.05]
    result = run_stage2(
        **{**common, "finetune_space": fixed_point}, thr=1e9, pinned=pinned, n_trials=3, out_dir=tmp_path / "repeat"
    )
    assert result["stop_reason"] == "budget_exhausted", result
    assert [r["status"] for r in seen] == ["ok", "duplicate", "duplicate"]
    assert all(r["duplicate_of"] == seen[0]["id"] and r["metric"] == seen[0]["metric"] for r in seen[1:])
    assert not (tmp_path / "repeat" / "quantized_model_1.onnx").exists()

    seen.clear()
    broken = merged(pinned, activation="Int9Spec")
    result = run_stage2(thr=None, pinned=broken, n_trials=2, out_dir=tmp_path / "broken", **common)
    assert result["stop_reason"] == "all_trials_failed", result
    assert [r["status"] for r in seen] == ["failed", "failed"]


def _detection_graph(path: Path, named: bool = True) -> list[onnx.NodeProto]:
    """Stem conv, two head convs, and a 7-node decode tail that converges at a Concat."""

    def conv(name: str, x: str, y: str, w: str) -> onnx.NodeProto:
        return helper.make_node("Conv", [x, w], [y], name=name, pads=[1, 1, 1, 1])

    nodes = [conv("stem", "images", "s", "w0"), conv("head_a", "s", "a", "w1"), conv("head_b", "s", "b", "w2")]
    nodes += [
        helper.make_node("Reshape", ["a", "shape"], ["a_r"], name="tail/reshape_a"),
        helper.make_node("Sigmoid", ["a_r"], ["a_s"], name="tail/sigmoid"),
        helper.make_node("Mul", ["a_s", "scale"], ["a_m"], name="tail/mul_a"),
        helper.make_node("Reshape", ["b", "shape"], ["b_r"], name="tail/reshape_b"),
        helper.make_node("Exp", ["b_r"], ["b_e"], name="tail/exp"),
        helper.make_node("Mul", ["b_e", "scale"], ["b_m"], name="tail/mul_b"),
        helper.make_node("Concat", ["a_m", "b_m"], ["out"], name="tail/concat", axis=1),
    ]
    if not named:
        for node in nodes:
            node.name = ""
    inits = [
        helper.make_tensor(n, TensorProto.FLOAT, [4, c, 3, 3], np.ones(4 * c * 9, np.float32))
        for n, c in (("w0", 3), ("w1", 4), ("w2", 4))
    ]
    inits += [
        helper.make_tensor("shape", TensorProto.INT64, [2], [1, -1]),
        helper.make_tensor("scale", TensorProto.FLOAT, [1], [8.0]),
    ]
    graph = helper.make_graph(
        nodes,
        "det",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 512])],
        inits,
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))
    return nodes


def test_inspect_model_finds_a_decode_tail(tmp_path: Path) -> None:
    from inspect_model import inspect

    nodes = _detection_graph(tmp_path / "det.onnx")
    facts = inspect(str(tmp_path / "det.onnx"))
    tail = facts["tail_candidate"]
    assert tail is not None
    assert set(tail["nodes"]) == {n.name for n in nodes if n.name.startswith("tail/")}
    assert tail["end"] == ["tail/concat"]
    assert set(tail["start"]) == {"tail/reshape_a", "tail/reshape_b"}
    assert tail["feeding_compute_nodes"] == ["head_a", "head_b"]
    assert tail["recommended_exclude"]["nodes"] == tail["nodes"]
    assert tail["unnamed_nodes"] == 0
    assert any(t["id"] == "decode_tail" for t in facts["triggers"])
    assert not facts["already_quantized"]


def test_inspect_model_walks_a_tail_of_unnamed_nodes(tmp_path: Path) -> None:
    """Unnamed nodes are tracked by position, and are never recommended for name-based exclusion."""
    from inspect_model import inspect

    _detection_graph(tmp_path / "det.onnx", named=False)
    tail = inspect(str(tmp_path / "det.onnx"))["tail_candidate"]
    assert tail is not None, "the walk must not collapse unnamed nodes into one entry"
    assert len(tail["nodes"]) == 7 and tail["unnamed_nodes"] == 7
    assert tail["recommended_exclude"] is None


# ------------------------------------------------------------------- review fixes

CONSTANT_EVALUATOR = """
def evaluate(model_path):
    return 50.0
"""

SHAPE_MISMATCH_READER = """
import numpy as np
from onnxruntime.quantization.calibrate import CalibrationDataReader


class Reader(CalibrationDataReader):
    def __init__(self):
        self.it = iter([{"input": np.zeros((1, 3, 4, 4), np.float32)}])

    def get_next(self):
        return next(self.it, None)

    def rewind(self):
        pass


def make_calib_reader():
    return Reader()
"""


def _baselined_plan(ws: SimpleNamespace, name: str, space: dict, **overrides: object) -> Path:
    plan = write_plan(ws, name, space, **overrides)
    baseline = script("check_baseline.py", "--plan", str(plan))
    assert baseline.returncode == 0, baseline.stdout + baseline.stderr
    assert script("plan_configs.py", "--plan", str(plan)).returncode == 0
    return plan


def _edit_plan(plan: Path, **changes: object) -> None:
    data = json.loads(plan.read_text())
    data.update(changes)
    plan.write_text(json.dumps(data, indent=2))


def test_nchw_conversion_does_not_leak_into_later_configs(ws: SimpleNamespace) -> None:
    """Quark transposes cached calibration arrays in place; each config must get its own copies."""
    const = ws.root / "const_eval.py"
    const.write_text(CONSTANT_EVALUATOR)
    plan = _baselined_plan(
        ws,
        "nchw",
        {"activation": ["Int8Spec"], "weight": ["Int8Spec"]},
        user_code={"reader_file": ws.reader, "evaluator_file": str(const)},
    )
    nhwc = {"ConvertNCHWToNHWC": True}
    _forced_configs(
        plan.parent,
        [
            ("nhwc minmax", merged(A8W8, **nhwc)),
            ("nhwc percentile", merged(A8W8, **nhwc, **{"activation_params.calibration_method": "Percentile"})),
            ("nhwc asym", merged(A8W8, **nhwc, **{"activation_params.symmetric": False})),
        ],
    )
    run = script("run_tuning.py", "--plan", str(plan))
    records = Records(plan.parent / "results.jsonl").all()
    assert [r["status"] for r in records] == ["ok", "ok", "ok"], run.stdout[-3000:] + str(
        [r.get("error") for r in records]
    )


def test_target_changed_after_the_baseline_applies(ws: SimpleNamespace) -> None:
    """The plan's current target wins over the threshold baseline.json stored.

    The baseline runs with an unreachable target; the plan is then changed to a target every
    score meets. This holds whatever the quantized scores are on a given torch/ORT build.
    """
    space = {
        "activation": ["Int8Spec", "Int16Spec"],
        "activation_params": {
            "symmetric": [True],
            "calibration_method": ["MinMax", "Percentile"],
            "only_if": "activation",
        },
        "weight": ["Int8Spec"],
        "weight_params": {"symmetric": [True], "calibration_method": ["MinMax"], "only_if": "weight"},
    }
    plan = _baselined_plan(ws, "retarget", space, target={"type": "absolute", "value": 1000.0})
    assert json.loads((plan.parent / "baseline.json").read_text())["target_threshold"] == 1000.0
    _edit_plan(plan, target={"type": "absolute", "value": 0.0})  # changed at Checkpoint 3, baseline not re-run
    run = script("run_tuning.py", "--plan", str(plan))
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    records = Records(plan.parent / "results.jsonl").all()
    best = json.loads((plan.parent / "best" / "best_config.json").read_text())
    assert best["target_threshold"] == 0.0 and best["target_met"] is True
    assert best["stop"]["stage1"]["stop_reason"] == "target_met"
    assert len(records) == 1, "the first config meets the new target; the stale threshold would run all four"


def test_resume_retries_failed_configs(ws: SimpleNamespace) -> None:
    plan = _baselined_plan(ws, "retry", {"activation": ["Int8Spec"], "weight": ["Int8Spec"]})
    broken = merged(A8W8, **{"activation_params.scale_type": "Int16"})  # MinMax + Int16 scale raises
    _forced_configs(plan.parent, [("broken", broken), ("good", A8W8)])
    script("run_tuning.py", "--plan", str(plan))
    assert [r["status"] for r in Records(plan.parent / "results.jsonl").all()] == ["failed", "ok"]
    # The user fixes the cause, then resumes.
    _forced_configs(
        plan.parent, [("fixed", merged(A8W8, **{"activation_params.calibration_method": "Percentile"})), ("good", A8W8)]
    )
    resumed = script("run_tuning.py", "--plan", str(plan), "--resume")
    assert resumed.returncode == 0, resumed.stdout[-3000:]
    records = Records(plan.parent / "results.jsonl").all()
    assert [(r["id"], r["status"]) for r in records] == [("c001", "failed"), ("c002", "ok"), ("c001", "ok")]


def test_resume_does_not_rerun_stage2_after_its_target_was_met(ws: SimpleNamespace) -> None:
    space = {
        "activation": ["Int8Spec"],
        "weight": ["Int8Spec"],
        "algorithms": ["adaround"],
        "adaround_params": {
            "num_iterations": [5],
            "optim_device": ["cpu"],
            "infer_device": ["cpu"],
            "only_if": {"algorithms": "adaround"},
        },
    }
    plan = _baselined_plan(
        ws, "stage2_resume", space, target={"type": "absolute", "value": 50.0}, finetune={"n_trials": 3}
    )
    workdir = plan.parent
    configs = [c for c in json.loads((workdir / "configs.json").read_text())["configs"] if c["status"] == "run"]
    trial_model = workdir / "models" / "stage2" / "quantized_model_0.onnx"
    trial_model.parent.mkdir(parents=True)
    shutil.copy(ws.model, trial_model)
    records = Records(workdir / "results.jsonl")
    for seq, c in enumerate(configs, 1):
        records.append(
            {
                "stage": 1,
                "id": c["id"],
                "order": c["order"],
                "seq": seq,
                "label": c["label"],
                "params": c["params"],
                "status": "ok",
                "metric": 10.0,
                "drop": 90.0,
                "target_met": False,
                "model_path": str(trial_model),
                "timestamp": "t",
            }
        )
    trial_params = {**configs[0]["params"], "algorithms": "adaround", "adaround_params": {"num_iterations": 5}}
    records.append(
        {
            "stage": 2,
            "id": "t000",
            "order": 0,
            "seq": len(configs) + 1,
            "label": "t000",
            "params": trial_params,
            "status": "ok",
            "metric": 60.0,
            "drop": 40.0,
            "target_met": True,
            "model_path": str(trial_model),
            "timestamp": "t",
        }
    )
    before = len(records.all())
    resumed = script("run_tuning.py", "--plan", str(plan), "--resume")
    assert resumed.returncode == 0, resumed.stdout[-3000:] + resumed.stderr[-3000:]
    assert "stage 2 stopped: target_met" in resumed.stdout
    assert len(records.all()) == before, "no new fine-tune trial is started"
    assert json.loads((workdir / "best" / "best_config.json").read_text())["id"] == "t000"


def test_a_stale_model_file_is_never_scored(ws: SimpleNamespace) -> None:
    plan = _baselined_plan(ws, "stale", {"activation": ["Int8Spec"], "weight": ["Int8Spec"]})
    bad_reader = ws.root / "bad_reader.py"
    bad_reader.write_text(SHAPE_MISMATCH_READER)
    # quantize_static logs the failed float run and returns None without writing a model.
    _edit_plan(plan, user_code={"reader_file": str(bad_reader), "evaluator_file": ws.evaluator})
    _forced_configs(plan.parent, [("a8w8", A8W8)])
    stale = plan.parent / "models" / "stage1" / "c001.onnx"
    stale.parent.mkdir(parents=True)
    shutil.copy(ws.model, stale)  # left behind by an interrupted attempt
    script("run_tuning.py", "--plan", str(plan))
    (record,) = Records(plan.parent / "results.jsonl").all()
    assert record["status"] == "failed"
    assert "without writing a model" in record["error"]


def test_metric_coercion_accepts_numpy_scalars() -> None:
    from tuning_lib.common import as_metric

    assert as_metric(np.float32(0.5)) == pytest.approx(0.5)
    assert as_metric(np.int64(3)) == 3.0
    for bad in (float("nan"), float("inf"), True, "0.5x", None):
        with pytest.raises(ValueError):
            as_metric(bad)


def test_unexpected_quark_errors_mark_the_config_invalid(ws: SimpleNamespace) -> None:
    internals = Internals()
    with quiet_quark():
        layered = classify(merged(A8W8, layer_type_config={"Conv": "Int16Spec"}), ws.model, internals)
    assert not layered["valid"] and "not supported in the search space" in layered["reason"]

    def broken_mapping(*_: object) -> None:
        raise AttributeError("'str' object has no attribute 'input_tensors'")

    internals.map_q_config = broken_mapping
    with quiet_quark():
        result = classify(A8W8, ws.model, internals)
    assert not result["valid"] and "AttributeError" in result["reason"]


def test_manual_order_drops_repeats_and_rejects_unknown_ids() -> None:
    from tuning_lib.ordering import apply_manual

    assert apply_manual(["c1", "c2", "c3"], ["c3", "c3", "c1"]) == ["c3", "c1", "c2"]
    with pytest.raises(ValueError, match="c9"):
        apply_manual(["c1", "c2"], ["c9"])


def test_records_survive_an_interrupted_append(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text('{"id": "c001"}\n{"id": "c002"}\n{"id": "c0')
    records = Records(path)
    assert [r["id"] for r in records.all()] == ["c001", "c002"]
    assert records.repair() is True
    records.append({"id": "c003"})
    assert [r["id"] for r in records.all()] == ["c001", "c002", "c003"]
    assert records.repair() is False
    path.write_text('{"id": "c001"}\n{"id": "c0\n{"id": "c003"}\n')
    with pytest.raises(ValueError, match=":2"):
        records.all()


def test_record_ids_match_what_the_code_generates() -> None:
    """The schema accepts exactly the ids the scripts write; an unknown trial file name stops stage 2."""
    from tuning_lib.stage2 import trial_id

    pattern = json.loads((CONTRACTS / "result_record.schema.json").read_text())["properties"]["id"]["pattern"]
    assert trial_id("/w/models/stage2/quantized_model_7.onnx") == ("t007", 7)
    for good in ("c001", "c1234", trial_id("quantized_model_0.onnx")[0], trial_id("quantized_model_1234.onnx")[0]):
        assert re.fullmatch(pattern, good), good
    for bad in ("t-001", "t-01", "c01", "t1"):
        assert not re.fullmatch(pattern, bad), bad
    with pytest.raises(RuntimeError, match="quantized_model_<N>.onnx"):
        trial_id("quantized_model7.onnx")


def test_error_keys_ignore_paths_and_ids() -> None:
    from tuning_lib.records import error_key

    def failure(cid: str) -> dict:
        return {"error_type": "Fail", "error": f"Fail: Load model from /w/models/stage1/{cid}.onnx failed: bad"}

    assert error_key(failure("c001")) == error_key(failure("c014"))
    opset = {"error_type": "ValueError", "error": "ValueError: requires onnx opset version 13 or above."}
    assert error_key(opset)[1] == "ValueError: requires onnx opset version 13 or above."


def test_default_order_prefers_float_scale_int8_off_npu() -> None:
    from tuning_lib.ordering import order_key

    xint8 = {"activation": "XInt8Spec", "weight": "XInt8Spec"}
    a8w8 = {"activation": "Int8Spec", "weight": "Int8Spec"}
    assert order_key(a8w8, 1, {}, "cpu") < order_key(xint8, 0, {}, "cpu")
    assert order_key(xint8, 1, {}, "npu_cnn") < order_key(a8w8, 0, {}, "npu_cnn")
    spec_default = {**a8w8, "activation_params": {}}  # Int8Spec calibrates with Percentile by default
    minmse = {**a8w8, "activation_params": {"calibration_method": "MinMSE"}}
    assert order_key(spec_default, 1, {}, "cpu") < order_key(minmse, 0, {}, "cpu")


# ------------------------------------------------------------ second review fixes

FINETUNE_SPACE = {
    "activation": ["Int8Spec"],
    "weight": ["Int8Spec"],
    "algorithms": ["adaround"],
    "adaround_params": {
        "num_iterations": [5],
        "optim_device": ["cpu"],
        "infer_device": ["cpu"],
        "only_if": {"algorithms": "adaround"},
    },
}


def _scored_stage1(ws: SimpleNamespace, name: str, n_trials: int) -> tuple[Path, Records, list[dict]]:
    """A fine-tune plan whose stage-1 configs already have hand-written scores."""
    plan = _baselined_plan(ws, name, FINETUNE_SPACE, finetune={"n_trials": n_trials})
    workdir = plan.parent
    configs = [c for c in json.loads((workdir / "configs.json").read_text())["configs"] if c["status"] == "run"]
    model = workdir / "models" / "stage1" / "c000.onnx"
    model.parent.mkdir(parents=True)
    shutil.copy(ws.model, model)
    records = Records(workdir / "results.jsonl")
    for seq, c in enumerate(configs, 1):
        records.append(
            {
                "stage": 1,
                "id": c["id"],
                "order": c["order"],
                "seq": seq,
                "label": c["label"],
                "params": c["params"],
                "status": "ok",
                "metric": 10.0,
                "drop": 90.0,
                "target_met": None,
                "model_path": str(model),
                "timestamp": "t",
            }
        )
    return plan, records, configs


def _run_main(monkeypatch: pytest.MonkeyPatch, plan: Path, fake_stage2: object) -> int:
    import run_tuning
    import tuning_lib.stage2

    monkeypatch.setattr(tuning_lib.stage2, "run_stage2", fake_stage2)
    monkeypatch.setattr(sys, "argv", ["run_tuning.py", "--plan", str(plan), "--resume"])
    return run_tuning.main()


def test_stage2_setup_error_still_delivers_stage1(ws: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, _records, configs = _scored_stage1(ws, "stage2_setup_error", 2)

    def broken(**_: object) -> dict:
        raise ImportError("No module named 'optuna'")

    assert _run_main(monkeypatch, plan, broken) == 0
    best = json.loads((plan.parent / "best" / "best_config.json").read_text())
    assert best["id"] == configs[0]["id"] and best["stage"] == 1
    assert best["stop"]["stage2"]["stop_reason"] == "error" and "optuna" in best["stop"]["stage2"]["error"]
    assert Path(best["reproduce_script"]).exists()


def test_failed_stage2_trials_do_not_use_up_the_budget(ws: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, records, configs = _scored_stage1(ws, "stage2_retry", 2)
    for n in range(2):
        records.append(
            {
                "stage": 2,
                "id": f"t{n:03d}",
                "order": n,
                "seq": 10 + n,
                "label": "t",
                "params": configs[0]["params"],
                "status": "failed",
                "error": "RuntimeError: CUDA out of memory",
                "error_type": "RuntimeError",
                "model_path": None,
                "timestamp": "t",
            }
        )
    asked: list[int] = []

    def fake(**kwargs: object) -> dict:
        asked.append(kwargs["n_trials"])
        return {"stop_reason": "budget_exhausted", "error": None}

    assert _run_main(monkeypatch, plan, fake) == 0
    assert asked == [2], "both failed trials are retried after the fix"


SELECTIVE_EVALUATOR = """
import os

from tiny_eval import FLOAT, evaluate as _good


def evaluate(model_path):
    if os.path.basename(model_path) in ("c001.onnx", "c002.onnx", "c004.onnx"):
        raise RuntimeError("boom")
    return _good(model_path)
"""


def test_a_later_failure_does_not_turn_a_skip_rule_into_a_systemic_stop(ws: SimpleNamespace) -> None:
    selective = ws.root / "selective_eval.py"
    selective.write_text(SELECTIVE_EVALUATOR)
    plan = _baselined_plan(
        ws,
        "regroup",
        {"activation": ["Int8Spec"], "weight": ["Int8Spec"]},
        user_code={"reader_file": ws.reader, "evaluator_file": str(selective)},
    )
    _edit_plan(plan, run={**json.loads(plan.read_text())["run"], "max_identical_failures": 2})
    percentile = {"activation_params.calibration_method": "Percentile"}
    asym = {"activation_params.symmetric": False}
    _forced_configs(
        plan.parent,
        [
            ("minmax sym", A8W8),  # fails
            ("percentile sym", merged(A8W8, **percentile)),  # fails: the two share symmetric=True
            ("minmax asym", merged(A8W8, **asym)),
            # fails, and shares no varying setting with both earlier failures
            (
                "percentile asym tensor",
                merged(A8W8, **percentile, **asym, **{"weight_params.quant_granularity": "Tensor"}),
            ),
            ("minmax asym channel", merged(A8W8, **asym, **{"weight_params.quant_granularity": "Channel"})),
        ],
    )
    run = script("run_tuning.py", "--plan", str(plan))
    records = {r["id"]: r for r in Records(plan.parent / "results.jsonl").all()}
    assert run.returncode == 0, run.stdout[-2000:]
    assert [records[i]["status"] for i in ("c001", "c002", "c003", "c004")] == ["failed", "failed", "ok", "failed"]
    assert records["c005"]["status"] == "ok", "the run continues past the third failure"


def test_resume_refuses_results_from_a_different_float_baseline(ws: SimpleNamespace) -> None:
    plan = _baselined_plan(ws, "rebaselined", {"activation": ["Int8Spec"], "weight": ["Int8Spec"]})
    Records(plan.parent / "results.jsonl").append(
        {
            "stage": 1,
            "id": "c000",
            "order": 1,
            "seq": 1,
            "label": "x",
            "params": A8W8,
            "status": "ok",
            "metric": 70.0,
            "drop": 6.0,
            "model_path": "x.onnx",
            "timestamp": "t",
        }  # measured against float 76
    )
    resumed = script("run_tuning.py", "--plan", str(plan), "--resume")
    assert resumed.returncode != 0 and "not comparable" in resumed.stdout + resumed.stderr


PICKLING_EVALUATOR = """
import pickle
from dataclasses import dataclass


@dataclass
class Score:
    value: float = 12.5


def evaluate(model_path):
    # Pickling finds the class through sys.modules, as multiprocessing data loaders do.
    return pickle.loads(pickle.dumps(Score())).value
"""


def test_reproduce_script_registers_user_modules(ws: SimpleNamespace, tmp_path: Path) -> None:
    from render_repro import render_repro

    evaluator = tmp_path / "dc_eval.py"
    evaluator.write_text(PICKLING_EVALUATOR)
    plan = {
        "model": {"path": ws.model},
        "metric": {"name": "m", "higher_is_better": True},
        "user_code": {"reader_file": str(evaluator), "evaluator_file": str(evaluator)},
    }
    best = {
        "id": "c000",
        "stage": 1,
        "label": "a8w8",
        "params": A8W8,
        "metric": 12.5,
        "float_metric": 12.5,
        "drop": 0.0,
        "target_met": None,
    }
    path = render_repro(plan, best, tmp_path / "reproduce.py")
    run = subprocess.run(
        [sys.executable, str(path), "--skip-quantize", "--output", ws.model],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert "quantized 12.5" in run.stdout


def test_relative_drop_threshold_on_negative_metrics() -> None:
    rel = {"type": "max_drop_rel", "value": 5}
    assert threshold(rel, -2.0, True) == pytest.approx(-2.1)
    assert threshold(rel, -2.0, False) == pytest.approx(-1.9)
    assert threshold(rel, 80.0, True) == pytest.approx(76.0)


def test_subgraph_ends_given_as_strings_are_not_split() -> None:
    got = convert_exclude({"subgraphs": [{"start": "/head/Conv", "end": ["/head/Concat"]}]})
    assert got == [(["/head/Conv"], ["/head/Concat"])]
    with pytest.raises(ConfigError, match="list of node names"):
        convert_exclude({"subgraphs": [{"start": [1], "end": ["e"]}]})


def test_log_keeps_small_values_and_unjudged_references_honest() -> None:
    from tuning_lib.markdown_log import _fmt, render

    assert _fmt(0.00003) == "3e-05" and _fmt(-0.00004) == "-4e-05"
    assert _fmt(0.0) == "0" and _fmt(74.2) == "74.2"
    plan = {"model": {"path": "m.onnx"}, "metric": {"name": "mAP", "higher_is_better": True}, "user_code": {}}
    baseline = {
        "float_metric": 37.2,
        "float_runs": [{"metric": 37.2, "seconds": 1.0}],
        "deterministic": True,
        "reference": {"value": 37.2, "difference": 0.0, "tolerance": None, "reproduced": None},
    }
    text = render(plan, baseline, None, [], "running")
    assert "not judged" in text and "NOT reproduced" not in text


def test_skill_files_are_consistent() -> None:
    """Every script and reference the SKILL.md names exists."""
    text = (SKILL_DIR / "SKILL.md").read_text()
    for name in ("inspect_model.py", "check_baseline.py", "plan_configs.py", "run_tuning.py", "render_repro.py"):
        assert name in text and (SCRIPTS / name).exists(), name
    for link in re.findall(r"\]\((references/[^)#]+)", text):
        assert (SKILL_DIR / link).exists(), link
