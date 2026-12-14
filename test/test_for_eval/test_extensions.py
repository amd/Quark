# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The quark_ext custom-extension system: manifest parsing, per-backend resolution,
adapter wiring, and live end-to-end registration through each backend's plugin surface."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from quark_eval.backend import Invocation, Phase
from quark_eval.backends.lmeval import LmEvalBackend
from quark_eval.backends.nemo import NemoBackend
from quark_eval.config import EvalRequest, SubprocessRuntimeSpec
from quark_eval.errors import UnsupportedError
from quark_eval.extensions import ExtensionManifest
from quark_eval.orchestrator import RunOrchestrator

_BUNDLE = Path(__file__).resolve().parent.parent / "examples" / "quark_ext"


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


# ── Manifest parsing / validation ──────────────────────────────────────────────


def test_manifest_load_reads_example_bundle():
    m = ExtensionManifest.load(_BUNDLE)
    names = {e.name for e in m.entries}
    assert {"quark_lastword", "quark_lastword_task", "quark_contains"} <= names


def test_for_backend_splits_by_target():
    m = ExtensionManifest.load(_BUNDLE)
    lm = {e.name for e in m.for_backend("lm-eval")}
    nemo = {e.name for e in m.for_backend("nemo")}
    assert "quark_lastword" in lm and "quark_lastword_task" in lm
    assert "quark_contains" in nemo
    assert "quark_contains" not in lm and "quark_lastword" not in nemo


def test_metric_on_nemo_is_normalized_to_scorer(tmp_path):
    # A manifest declaring `kind: metric` targeting nemo → nemo sees it as `scorer`.
    (tmp_path / "manifest.yaml").write_text(
        "extensions:\n  - name: m\n    kind: metric\n    backends: [nemo]\n    module: pkg.mod\n    attr: m\n"
    )
    m = ExtensionManifest.load(tmp_path)
    nemo = m.for_backend("nemo")
    assert len(nemo) == 1 and nemo[0].kind == "scorer"


def test_entries_a_backend_cannot_load_are_unusable_for_it(tmp_path):
    (tmp_path / "manifest.yaml").write_text(
        "extensions:\n"
        "  - {name: t, kind: task, backends: [lm-eval, nemo]}\n"
        "  - {name: s, kind: scorer, backends: [nemo]}\n"
        "  - {name: m, kind: metric, backends: [nemo, swe-bench]}\n"
    )
    m = ExtensionManifest.load(tmp_path)
    assert [e.name for e in m.unusable("lm-eval")] == []
    assert [e.name for e in m.unusable("nemo")] == ["t"]  # a metric is nemo's scorer, a task is not nemo's
    assert [e.name for e in m.unusable("swe-bench")] == ["m"]
    assert m.unusable("echo") == []  # no entry names it
    assert ExtensionManifest.kinds("harbor") == frozenset()


def test_a_bundle_with_entries_a_workloads_backend_cannot_load_fails_the_plan(tmp_path):
    (tmp_path / "manifest.yaml").write_text(
        "extensions:\n  - {name: quark_contains, kind: scorer, backends: [nemo, echo]}\n"
    )
    request = EvalRequest.for_backend(
        "echo", ["a"], output_dir=tmp_path / "out", ext=tmp_path, runtime=SubprocessRuntimeSpec()
    )
    with pytest.raises(UnsupportedError) as info:
        RunOrchestrator().plan(request)
    assert str(info.value) == (
        f"ext {tmp_path}: the bundle has entries for backend 'echo' that it cannot load: quark_contains (kind "
        "scorer). 'echo' loads no extensions; remove them from the manifest, or name another backend in their "
        "backends."
    )
    assert not (tmp_path / "out").exists()  # refused before anything ran


def test_a_bundle_whose_entries_name_other_backends_plans(tmp_path):
    (tmp_path / "manifest.yaml").write_text("extensions:\n  - {name: quark_contains, kind: scorer, backends: [nemo]}\n")
    request = EvalRequest.for_backend(
        "echo", ["a"], output_dir=tmp_path / "out", ext=tmp_path, runtime=SubprocessRuntimeSpec()
    )
    assert RunOrchestrator().plan(request).manifest is not None


def test_unknown_kind_rejected(tmp_path):
    (tmp_path / "manifest.yaml").write_text("extensions:\n  - name: x\n    kind: bogus\n    backends: [lm-eval]\n")
    with pytest.raises(ValueError, match="unknown kind"):
        ExtensionManifest.load(tmp_path)


def test_entry_without_backends_rejected(tmp_path):
    (tmp_path / "manifest.yaml").write_text("extensions:\n  - name: x\n    kind: metric\n")
    with pytest.raises(ValueError, match="at least one backend"):
        ExtensionManifest.load(tmp_path)


def test_missing_manifest_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ExtensionManifest.load(tmp_path)


def test_a_path_outside_the_bundle_is_rejected(tmp_path):
    """The bundle's digest covers the files under its root: an entry elsewhere would change the run
    without changing the pin."""
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    root = tmp_path / "ext"
    root.mkdir()
    for path in (str(outside), "../elsewhere"):
        (root / "manifest.yaml").write_text(
            f"extensions:\n  - name: t\n    kind: task\n    backends: [lm-eval]\n    path: {path}\n"
        )
        with pytest.raises(ValueError, match="is outside the bundle"):
            ExtensionManifest.load(root)


def test_bad_path_rejected(tmp_path):
    (tmp_path / "manifest.yaml").write_text(
        "extensions:\n  - name: t\n    kind: task\n    backends: [lm-eval]\n    path: nope/\n"
    )
    with pytest.raises(FileNotFoundError, match="not found"):
        ExtensionManifest.load(tmp_path)


# ── Adapter wiring (register_extensions synthesizes the right flags) ────────────


def _one_phase_inv() -> Invocation:
    return Invocation(phases=[Phase(argv=["python", "-m", "lm_eval", "run"])], cwd=Path("."))


def test_lmeval_register_extensions_adds_include_path_and_plugins():
    m = ExtensionManifest.load(_BUNDLE)
    inv = LmEvalBackend().register_extensions(m, _one_phase_inv())
    argv = inv.phases[0].argv
    assert "--include_path" in argv
    assert "--plugins" in argv
    assert any("quark_lastword_metric" in a for a in argv)
    # The task's include_path points at the bundle's task dir.
    ip = argv[argv.index("--include_path") + 1]
    assert Path(ip).is_dir() and (Path(ip) / "quark_lastword.yaml").is_file()


def test_nemo_register_extensions_scorer_needs_no_argv():
    # Scorers register via entry points once installed → no --bench, no argv change.
    m = ExtensionManifest.load(_BUNDLE)
    inv = NemoBackend().register_extensions(m, _one_phase_inv())
    assert "--bench" not in inv.phases[0].argv


def test_register_extensions_noop_when_no_entries(tmp_path):
    (tmp_path / "manifest.yaml").write_text(
        "extensions:\n  - name: x\n    kind: scorer\n    backends: [nemo]\n    module: m\n"
    )
    m = ExtensionManifest.load(tmp_path)
    before = _one_phase_inv()
    after = LmEvalBackend().register_extensions(m, before)  # lm-eval has no entries here
    assert after.phases[0].argv == before.phases[0].argv


# ── Live: custom code resolves through each backend's real plugin surface ───────


@pytest.mark.skipif(not _has("lm_eval"), reason="lm_eval not importable")
def test_live_lmeval_metric_resolves_via_plugins():
    # Import the bundle module the way --plugins would, then resolve via lm-eval's registry.
    import sys

    sys.path.insert(0, str(_BUNDLE))
    import quark_ext.lmeval.quark_lastword_metric  # noqa: F401  (decorator side effect)
    from lm_eval.api.registry import get_metric

    assert get_metric("quark_lastword") is not None


@pytest.mark.skipif(not _has("nemo_evaluator"), reason="nemo_evaluator (fork PR#1) not importable")
def test_live_nemo_scorer_resolves_via_register():
    # Import the scorer module (its @register_scorer runs), then resolve through the fork API.
    import sys

    sys.path.insert(0, str(_BUNDLE))
    import quark_ext.nemo.quark_scorer  # noqa: F401  (decorator side effect)
    from nemo_evaluator.scoring import get_scorer
    from nemo_evaluator.scoring.types import ScorerInput

    fn = get_scorer("quark_contains")
    assert fn(ScorerInput(response="answer: Paris", target="Paris")) == {"correct": True}
