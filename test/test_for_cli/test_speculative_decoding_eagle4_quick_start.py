#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""CPU tests for the Qwen3.5-4B EAGLE-4 quick start and the eagle4/ layout shared with the 27B best recipe."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from quark.experimental.speculative_decoding import run as run_module
from quark.experimental.speculative_decoding import torchspec_runner

QUICK = "qwen3_5_4b_quick_start"
BEST = "qwen3_8_27b_best_recipe"
EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "experimental" / "speculative_decoding"
QUICK_DIR = EXAMPLES / "eagle4" / QUICK
SHARED = EXAMPLES / "eagle3" / "common"


def _recipe(tmp_path: Path, *overrides: str) -> dict:
    return run_module.load_config(
        "recipes/eagle4_qwen3_5_4b.yaml",
        [f"training.output_dir={tmp_path / 'run'}", f"execution.cache_dir={tmp_path / 'cache'}", *overrides],
    )


def test_quick_start_environment(tmp_path: Path) -> None:
    env, _ = torchspec_runner.build_runner_environment(_recipe(tmp_path))

    assert env["RUNNER_PROFILE"] == QUICK
    assert env["BASE_MODEL"] == "Qwen/Qwen3.5-4B"
    assert env["CHAT_TEMPLATE"] == "qwen3.5-thinking"
    assert env["TARGET_EMBEDDING_KEY"] == "model.language_model.embed_tokens.weight"
    # The 4B target ties its output head to the embedding: its checkpoint has no lm_head tensor.
    assert env["TARGET_LM_HEAD_KEY"] == "model.language_model.embed_tokens.weight"
    assert env["DRAFT_CONFIG_SOURCE"].endswith(f"eagle4/{QUICK}/configs/qwen3_5_4b_eagle4_draft.json")
    assert env["DRAFT_CONFIG_MODEL"] == "Qwen3.5-4B" and env["DRAFT_CONFIG_REQUIRED"] == "1"
    assert env["EXPORT_VLLM"] == "0" and env["SKIP_BENCH"] == "1" and env["PROMPT_OPENS_THINK"] == "1"


def test_profiles_resolve_from_the_eagle4_directory(tmp_path: Path) -> None:
    for name in (QUICK, BEST):
        assert torchspec_runner.profile_family(name) == "eagle4"
        assert (EXAMPLES / "eagle4" / name / "run.sh").is_file()
        assert not (EXAMPLES / "eagle3" / name).exists()
    assert torchspec_runner.profile_family("qwen3_8b_quick_start") == "eagle3"
    # An installed package resolves to its bundled copy of the assets, so name the checkout's explicitly.
    resolved = torchspec_runner.resolve_runner_asset_profile(_recipe(tmp_path), asset_root=EXAMPLES)
    assert resolved.profile_dir == QUICK_DIR and resolved.default_base_model == "Qwen/Qwen3.5-4B"


def test_aliases() -> None:
    for alias in ("eagle4", "eagle4_quick_start", "qwen3_5_4b", "qwen3-5-4b-quick-start"):
        assert torchspec_runner._runner_profile_name({"execution": {"runner_profile": alias}}) == QUICK
    # The 27B profile's old name still resolves, to its new one.
    for alias in ("qwen3_8_27b_eagle4", "eagle4_best_recipe"):
        assert torchspec_runner._runner_profile_name({"execution": {"runner_profile": alias}}) == BEST


def test_draft_matches_the_target_and_the_27b_structure() -> None:
    draft = json.loads((QUICK_DIR / "configs" / "qwen3_5_4b_eagle4_draft.json").read_text(encoding="utf-8"))
    big = json.loads(
        (EXAMPLES / "eagle4" / BEST / "configs" / "qwen3_8_27b_eagle4_draft.json").read_text(encoding="utf-8")
    )

    assert draft["hidden_size"] == draft["target_hidden_size"] == 2560  # Qwen3.5-4B's text hidden size
    assert draft["vocab_size"] == draft["draft_vocab_size"] == 248320
    assert draft["num_attention_heads"] * draft["head_dim"] == draft["hidden_size"]
    # Same EAGLE-4 structure as the 27B draft: only the dimensions and the tapped layers differ.
    differing = {key for key in draft if draft[key] != big.get(key)}
    assert differing == {
        "hidden_size",
        "target_hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "eagle_config",
    }
    # The taps sit on full-attention layers (every fourth layer of the 32-layer hybrid target) and below the last one.
    layers = draft["eagle_config"]["eagle_aux_hidden_state_layer_ids"]
    assert layers == sorted(layers) and all(layer % 4 == 3 and layer < 32 for layer in layers)
    assert len(layers) == draft["num_aux_hidden_states"]


def test_training_config_adapter_and_manifest_agree() -> None:
    train = yaml.safe_load((QUICK_DIR / "configs" / "qwen3_5_4b_eagle4.yaml").read_text(encoding="utf-8"))
    adapter = yaml.safe_load((QUICK_DIR / "qwen3_5_4b_quick_start_adapter.yaml").read_text(encoding="utf-8"))
    manifest = yaml.safe_load((QUICK_DIR / "runner_profile.yaml").read_text(encoding="utf-8"))
    big_manifest = yaml.safe_load((EXAMPLES / "eagle4" / BEST / "runner_profile.yaml").read_text(encoding="utf-8"))

    for key in ("embedding_key", "lm_head_key", "norm_key"):
        assert train["model"][key] == adapter["model"][key]
    assert train["dataset"]["chat_template"] == adapter["model"]["chat_template"] == "qwen3.5-thinking"
    assert train["training"]["attention_backend"] == "sdpa" and train["training"]["ttt_length"] == 7
    assert adapter["runner"]["profile"] == manifest["runner_profile"] == QUICK
    # One TorchSpec revision for both EAGLE-4 profiles, so they share a cache directory.
    assert manifest["torchspec_commit"] == big_manifest["torchspec_commit"]
    for reference in (*manifest["assets"].values(), manifest["model_adapter"]):
        assert (QUICK_DIR / reference).exists(), reference


def test_wrapper_reaches_the_shared_runner() -> None:
    wrapper = QUICK_DIR / "run.sh"
    assert (QUICK_DIR / ".." / ".." / "eagle3" / "common" / "run_all.sh").resolve().is_file()
    assert '"$PROFILE_DIR/../../eagle3/common/run_all.sh"' in wrapper.read_text(encoding="utf-8")
    assert not wrapper.is_symlink()


def test_packaged_recipe_has_no_inert_keys(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        run_module.load_config("recipes/eagle4_qwen3_5_4b.yaml", [])
    assert not [record for record in caplog.records if "no consumer" in record.getMessage().lower()]


@pytest.mark.parametrize("recipe", ["recipes/eagle4_qwen3_5_4b.yaml", "recipes/eagle4_qwen3_8_27b.yaml"])
def test_the_documented_run_command_reaches_the_torchspec_runner(recipe: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """``run --config recipes/eagle4_*.yaml``, the command in both EAGLE-4 guides, dispatches to TorchSpec."""
    calls: list[dict] = []
    monkeypatch.setattr(torchspec_runner, "run_torchspec_from_config", lambda cfg: calls.append(cfg) or {})
    cfg = run_module.load_config(recipe, [])
    assert cfg["method"] == "eagle4"
    run_module.run_from_config(cfg)
    assert calls == [cfg]


def test_eagle4_is_refused_by_the_native_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    native = Mock()
    monkeypatch.setattr(run_module, "_run_native_from_config", native)
    cfg = run_module.load_config("recipes/eagle4_qwen3_5_4b.yaml", ["execution.backend=native"])
    with pytest.raises(ValueError, match="method='eagle4' is not supported by execution.backend=native"):
        run_module.run_from_config(cfg)
    native.assert_not_called()


@pytest.mark.parametrize("profile", [QUICK, BEST, "eagle4", "eagle4_best_recipe", "qwen3_8_27b_eagle4"])
def test_shell_resolution_finds_the_eagle4_configs(profile: str, tmp_path: Path) -> None:
    """``_common.sh`` is sourced by every phase; it must find this profile's configs and flag it as EAGLE-4."""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "RUNNER_PROFILE": profile}
    probe = (
        f'ASSET_DIR="{SHARED}"; source "{SHARED / "scripts" / "_common.sh"}"; '
        'echo "$RUNNER_PROFILE|$TRAIN_CONFIG|$DRAFT_CONFIG_SOURCE|$IS_EAGLE4|$TARGET_LM_HEAD_KEY"'
    )
    result = subprocess.run(["bash", "-c", probe], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    name, train, draft, is_eagle4, lm_head = result.stdout.strip().splitlines()[-1].split("|")
    assert is_eagle4 == "1" and Path(train).is_file() and Path(draft).is_file()
    assert name == (BEST if "27b" in profile or profile == "eagle4_best_recipe" else QUICK)
    assert (lm_head == "model.language_model.embed_tokens.weight") == (name == QUICK)


def test_the_eagle3_profiles_are_not_flagged_as_eagle4(tmp_path: Path) -> None:
    for profile in ("qwen3_8b_quick_start", "minimax_m3_best_recipe"):
        env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "RUNNER_PROFILE": profile}
        probe = f'ASSET_DIR="{SHARED}"; source "{SHARED / "scripts" / "_common.sh"}"; echo "$IS_EAGLE4"'
        result = subprocess.run(["bash", "-c", probe], env=env, capture_output=True, text=True)
        assert result.stdout.strip().splitlines()[-1] == "0", profile


def test_both_qwen_thinking_templates_register_the_same_delimiters(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import sys
    import types

    registered: dict[str, object] = {}

    class Registry:
        @staticmethod
        def get_all_template_names() -> list[str]:
            return list(registered)

        @staticmethod
        def register(name: str, template: object) -> None:
            registered[name] = template

    class ChatTemplate:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)

    module = types.ModuleType("torchspec.data.template")
    module.TEMPLATE_REGISTRY = Registry  # type: ignore[attr-defined]
    module.ChatTemplate = ChatTemplate  # type: ignore[attr-defined]
    for name in ("torchspec", "torchspec.data"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "torchspec.data.template", module)

    spec = importlib.util.spec_from_file_location("qsd_site", SHARED / "python" / "sitecustomize.py")
    assert spec is not None and spec.loader is not None
    site = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(site)
    site._REGISTRARS["qwen3.8-thinking"]()
    site._REGISTRARS["qwen3.5-thinking"]()

    assert set(registered) == {"qwen3.8-thinking", "qwen3.5-thinking"}
    assert registered["qwen3.5-thinking"].__dict__ == registered["qwen3.8-thinking"].__dict__
    assert registered["qwen3.5-thinking"].assistant_header == "<|im_start|>assistant\n<think>\n"  # type: ignore[attr-defined]


def test_nonthinking_template_makes_the_parser_pass_enable_thinking_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """The thinking parser only passes the flag when true, and the published template reads "unset" as thinking on."""
    import importlib.util
    import sys
    import types

    registered: dict[str, object] = {}

    class Registry:
        @staticmethod
        def get_all_template_names() -> list[str]:
            return list(registered)

        @staticmethod
        def register(name: str, template: object) -> None:
            registered[name] = template

    class ChatTemplate:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)

    class ThinkingParser:
        def __init__(self, chat_template: object) -> None:
            self.chat_template = chat_template

        def format(self, conversation: object, **kwargs: object) -> dict[str, object]:
            return kwargs

    template_module = types.ModuleType("torchspec.data.template")
    template_module.TEMPLATE_REGISTRY = Registry  # type: ignore[attr-defined]
    template_module.ChatTemplate = ChatTemplate  # type: ignore[attr-defined]
    parse_module = types.ModuleType("torchspec.data.parse")
    parse_module.ThinkingParser = ThinkingParser  # type: ignore[attr-defined]
    data_module = types.ModuleType("torchspec.data")
    data_module.parse = parse_module  # type: ignore[attr-defined]
    for name, module in (
        ("torchspec", types.ModuleType("torchspec")),
        ("torchspec.data", data_module),
        ("torchspec.data.template", template_module),
        ("torchspec.data.parse", parse_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location("qsd_site", SHARED / "python" / "sitecustomize.py")
    assert spec is not None and spec.loader is not None
    site = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(site)
    site._REGISTRARS["qwen3.8-nonthinking"]()
    site._REGISTRARS["qwen3.8-nonthinking"]()  # registering twice must not wrap the parser twice

    template = registered["qwen3.8-nonthinking"]
    assert template.assistant_header == "<|im_start|>assistant\n<think>\n\n</think>\n\n"  # type: ignore[attr-defined]
    assert template.parser_type == "thinking" and template.enable_thinking is False  # type: ignore[attr-defined]
    assert ThinkingParser(template).format([]) == {"enable_thinking": False}
    # Any other template keeps the parser's own behaviour.
    assert ThinkingParser(ChatTemplate()).format([]) == {}


@pytest.mark.parametrize("profile", [QUICK, BEST])
def test_a_run_without_a_benchmark_finishes_instead_of_reading_a_speedup(
    profile: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EAGLE-4 run skips the benchmark; its report has no speedup and the runner must not ask for one."""
    from unittest.mock import Mock

    output_dir, data_dir = tmp_path / "run", tmp_path / "data"
    output_dir.mkdir()
    data_dir.mkdir()
    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps({"status": "benchmark_skipped", "draft_path": str(output_dir / "release" / "draft_hf")}),
        encoding="utf-8",
    )
    cfg = {
        "execution": {"backend": "torchspec", "runner_profile": profile},
        "model": {"target_model_path": "Qwen/Qwen3.5-4B"},
        "training": {"output_dir": str(output_dir)},
    }
    env = {
        "CACHE_DIR": str(tmp_path / "cache"),
        "EX_DIR": str(output_dir),
        "DATA_DIR": str(data_dir),
        "RUNNER_PROFILE": profile,
        "NUM_PROMPTS": "15",
        "EPOCHS": "1",
    }
    monkeypatch.setattr(torchspec_runner, "build_runner_environment", lambda _cfg: (env, report_path))
    monkeypatch.setattr(torchspec_runner, "_environment_ready", lambda *_args: True)
    monkeypatch.setattr(torchspec_runner, "find_runner_assets", lambda: tmp_path / "assets")
    runner = Mock()
    monkeypatch.setattr(torchspec_runner.subprocess, "run", runner)

    report = torchspec_runner.run_torchspec_from_config(cfg)

    assert report["status"] == "benchmark_skipped"
    # The wrapper is dispatched from the profile's own family directory.
    assert runner.call_args.args[0][1] == str(tmp_path / "assets" / "eagle4" / profile / "run.sh")
