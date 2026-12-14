#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""CPU tests for the Qwen3.8-27B EAGLE-4 stage-1 runner profile (TorchSpec backend)."""

from __future__ import annotations

import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from quark.experimental.speculative_decoding import run as run_module
from quark.experimental.speculative_decoding import setup as eagle3_setup
from quark.experimental.speculative_decoding import torchspec_runner

PROFILE = "qwen3_8_27b_best_recipe"
PIN = "a4e5c1085bfc5990ddcae6cf5832bb26380b38d3"
EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "experimental" / "speculative_decoding"
EAGLE3_DIR = EXAMPLES / "eagle3"
PROFILE_DIR = EXAMPLES / "eagle4" / PROFILE


def _recipe(tmp_path: Path, *overrides: str) -> dict:
    return run_module.load_config(
        "recipes/eagle4_qwen3_8_27b.yaml",
        [f"training.output_dir={tmp_path / 'run'}", f"execution.cache_dir={tmp_path / 'cache'}", *overrides],
    )


def test_profile_environment_carries_the_eagle4_settings(tmp_path: Path) -> None:
    env, _ = torchspec_runner.build_runner_environment(_recipe(tmp_path))

    assert env["RUNNER_PROFILE"] == PROFILE
    assert env["BASE_MODEL"] == "Qwen/Qwen3.8-27B"
    assert env["CHAT_TEMPLATE"] == "qwen3.8-thinking"
    assert env["TARGET_EMBEDDING_KEY"] == "model.language_model.embed_tokens.weight"
    assert env["TARGET_LM_HEAD_KEY"] == "lm_head.weight"
    assert env["TARGET_NORM_KEY"] == "model.language_model.norm.weight"
    assert env["TARGET_TP_SIZE"] == "1"
    assert env["QSD_TORCHSPEC_PIN"] == PIN
    assert env["DRAFT_CONFIG_SOURCE"].endswith(f"{PROFILE}/configs/qwen3_8_27b_eagle4_draft.json")
    assert env["DRAFT_CONFIG_MODEL"] == "Qwen3.8-27B"
    assert env["DRAFT_CONFIG_REQUIRED"] == "1"
    # The draft is exported natively and not benchmarked: vLLM's `eagle3` method cannot serve it.
    assert env["EXPORT_VLLM"] == "0"
    assert env["SKIP_BENCH"] == "1"
    assert env["PROMPT_OPENS_THINK"] == "1"
    assert env["SERVE_EXTRA_ARGS"] == "--language-model-only"
    assert "DOMAIN_MANIFEST" not in env


def test_existing_profiles_are_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("EXPORT_VLLM", "SKIP_BENCH"):
        monkeypatch.delenv(name, raising=False)
    # A pin variable left in the operator's shell must not turn the check on for profiles that do not pin.
    monkeypatch.setenv("QSD_TORCHSPEC_PIN", "0" * 40)
    monkeypatch.setenv("QUARK_EAGLE3_CACHE", str(tmp_path / "cache"))
    qwen = run_module.load_config("recipes/eagle3_default.yaml", [f"training.output_dir={tmp_path / 'q'}"])
    env, _ = torchspec_runner.build_runner_environment(qwen)
    assert env["RUNNER_PROFILE"] == "qwen3_8b_quick_start"
    assert "QSD_TORCHSPEC_PIN" not in env
    assert env["DRAFT_CONFIG_REQUIRED"] == "0"
    assert env["DRAFT_CONFIG_MODEL"] == "Qwen3-8B"
    assert "EXPORT_VLLM" not in env and "SKIP_BENCH" not in env

    # The quick start still derives a config for any other target instead of failing.
    other = run_module.load_config(
        "recipes/eagle3_default.yaml",
        [f"training.output_dir={tmp_path / 'o'}", "model.target_model_path=Qwen/Qwen3-4B"],
    )
    assert torchspec_runner.build_runner_environment(other)[0]["DRAFT_CONFIG_SOURCE"] == ""

    minimax = run_module.load_config("recipes/eagle3_mxfp4_moe.yaml", [f"training.output_dir={tmp_path / 'm'}"])
    env, _ = torchspec_runner.build_runner_environment(minimax)
    assert env["RUNNER_PROFILE"] == "minimax_m3_best_recipe"
    assert "QSD_TORCHSPEC_PIN" not in env
    assert env["DOMAIN_MANIFEST"].endswith("domain_manifest.smoke.yaml")


def test_profile_refuses_a_different_target_instead_of_deriving_a_draft(tmp_path: Path) -> None:
    cfg = _recipe(tmp_path, "model.target_model_path=Qwen/Qwen3-8B")
    with pytest.raises(ValueError, match="ships a draft config for Qwen3.8-27B"):
        torchspec_runner.build_runner_environment(cfg)


def test_profile_aliases_resolve_to_the_profile() -> None:
    for alias in ("eagle4_best_recipe", "qwen3_8_27b", "qwen3-8-27b-eagle4"):
        cfg = {"execution": {"runner_profile": alias}}
        assert torchspec_runner._runner_profile_name(cfg) == PROFILE
    # Nothing selects it implicitly: a Qwen3.8 target without the explicit profile keeps the old default.
    implicit = {"model": {"target_model_path": "Qwen/Qwen3.8-27B"}}
    assert torchspec_runner._runner_profile_name(implicit) == "qwen3_8b_quick_start"


def _git_head(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torchspec_runner.subprocess, "check_output", lambda *_a, **_k: value + "\n")


def test_checkout_at_another_revision_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _git_head("d230a3f13212e8a3eb35e04f99fbdd8fa45241f0", monkeypatch)
    with pytest.raises(RuntimeError, match=r"--runner-profile qwen3_8_27b_best_recipe --cache-dir"):
        torchspec_runner._check_torchspec_revision(tmp_path, PIN, PROFILE, "Qwen/Qwen3.8-27B")
    _git_head(PIN, monkeypatch)
    torchspec_runner._check_torchspec_revision(tmp_path, PIN, PROFILE, "Qwen/Qwen3.8-27B")


def test_launch_verifies_the_checkout_before_running_anything(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torchspec_runner, "_environment_ready", lambda *_a: True)
    _git_head("d230a3f13212e8a3eb35e04f99fbdd8fa45241f0", monkeypatch)
    run = Mock()
    monkeypatch.setattr(torchspec_runner.subprocess, "run", run)
    with pytest.raises(RuntimeError, match=PIN):
        torchspec_runner.run_torchspec_from_config(_recipe(tmp_path))
    run.assert_not_called()


def test_setup_uses_the_profile_pin_and_profile_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = Mock()
    monkeypatch.setattr(eagle3_setup.subprocess, "run", run)
    monkeypatch.setattr(eagle3_setup, "_write_manifest", lambda *_a: tmp_path / "manifest.json")

    eagle3_setup.prepare_environment(
        "Qwen/Qwen3.8-27B", cache_dir=str(tmp_path / "c"), image="img", runner_profile=PROFILE
    )
    env = run.call_args.kwargs["env"]
    assert env["TORCHSPEC_COMMIT"] == PIN
    assert env["RUNNER_PROFILE"] == PROFILE

    eagle3_setup.prepare_environment(
        "Qwen/Qwen3.8-27B", cache_dir=str(tmp_path / "c"), image="img", runner_profile=PROFILE, torchspec_commit="abc"
    )
    assert run.call_args.kwargs["env"]["TORCHSPEC_COMMIT"] == "abc"

    # Without a profile the shared pin and the old profile choice are untouched.
    eagle3_setup.prepare_environment("Qwen/Qwen3-8B", cache_dir=str(tmp_path / "c"), image="img")
    env = run.call_args.kwargs["env"]
    assert env["TORCHSPEC_COMMIT"] == eagle3_setup._DEFAULT_TORCHSPEC_COMMIT
    assert env["RUNNER_PROFILE"] == "qwen3_8b_quick_start"


def test_setup_defaults_to_the_eagle4_cache_only_for_a_profile_that_pins_a_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = Mock()
    monkeypatch.setattr(eagle3_setup.subprocess, "run", run)
    monkeypatch.setattr(eagle3_setup, "_write_manifest", lambda *_a: tmp_path / "manifest.json")
    monkeypatch.delenv("QUARK_EAGLE3_CACHE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))

    eagle3_setup.prepare_environment("Qwen/Qwen3.8-27B", image="img", runner_profile=PROFILE)
    assert run.call_args.kwargs["env"]["CACHE_DIR"] == str(tmp_path / ".cache/amd-quark/eagle4")

    eagle3_setup.prepare_environment("Qwen/Qwen3-8B", image="img")
    assert run.call_args.kwargs["env"]["CACHE_DIR"] == str(tmp_path / ".cache/amd-quark/eagle3")

    eagle3_setup.prepare_environment(
        "Qwen/Qwen3.8-27B", cache_dir=str(tmp_path / "c"), image="img", runner_profile=PROFILE
    )
    assert run.call_args.kwargs["env"]["CACHE_DIR"] == str(tmp_path / "c")


def test_a_recipe_without_cache_dir_runs_in_its_family_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The EAGLE-4 profiles pin their own TorchSpec revision, so a run must look where setup prepared them.
    monkeypatch.setenv("HOME", str(tmp_path))
    for recipe, family in (("recipes/eagle4_qwen3_8_27b.yaml", "eagle4"), ("recipes/eagle3_default.yaml", "eagle3")):
        cfg = run_module.load_config(recipe, [f"training.output_dir={tmp_path / 'run'}"])
        assert "cache_dir" not in cfg["execution"]
        settings = torchspec_runner.resolve_torchspec_settings(cfg)
        assert settings.cache_dir == str(tmp_path / ".cache" / "amd-quark" / family)


def test_hint_carries_the_cache_dir_when_given() -> None:
    hint = torchspec_runner.setup_hint("Qwen/Qwen3.8-27B", PROFILE, Path("/x/eagle4"))
    assert hint.endswith(f"--runner-profile {PROFILE} --cache-dir /x/eagle4")
    assert "--cache-dir" not in torchspec_runner.setup_hint("Qwen/Qwen3.8-27B", PROFILE)


def test_hint_names_the_profile_only_when_it_is_not_a_default() -> None:
    assert "--runner-profile" not in torchspec_runner.setup_hint("Qwen/Qwen3-8B", "qwen3_8b_quick_start")
    assert "--runner-profile" not in torchspec_runner.setup_hint("amd/MiniMax-M3-MXFP4", "minimax_m3_best_recipe")
    assert torchspec_runner.setup_hint("Qwen/Qwen3.8-27B", PROFILE).endswith(f"--runner-profile {PROFILE}")


def _profile_copy(tmp_path: Path) -> Path:
    root = tmp_path / "assets"
    shutil.copytree(EXAMPLES, root, ignore=shutil.ignore_patterns("__pycache__"))
    return root


def test_profile_manifest_rejects_a_malformed_pin_and_unknown_fields(tmp_path: Path) -> None:
    root = _profile_copy(tmp_path)
    manifest = root / "eagle4" / PROFILE / "runner_profile.yaml"
    original = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    cfg = {"execution": {"runner_profile": PROFILE}}

    assert torchspec_runner.resolve_runner_asset_profile(cfg, asset_root=root).torchspec_commit == PIN

    manifest.write_text(yaml.safe_dump({**original, "torchspec_commit": "main"}), encoding="utf-8")
    with pytest.raises(ValueError, match="40-character"):
        torchspec_runner.resolve_runner_asset_profile(cfg, asset_root=root)

    manifest.write_text(yaml.safe_dump({**original, "benchmark": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fields: benchmark"):
        torchspec_runner.resolve_runner_asset_profile(cfg, asset_root=root)


def test_shipped_draft_config_is_the_official_stage1_structure() -> None:
    draft = json.loads((PROFILE_DIR / "configs" / "qwen3_8_27b_eagle4_draft.json").read_text(encoding="utf-8"))

    assert draft["architectures"] == ["LlamaForCausalLMEagle4"]
    assert (draft["hidden_size"], draft["intermediate_size"], draft["head_dim"]) == (5120, 16384, 128)
    assert (draft["num_attention_heads"], draft["num_key_value_heads"], draft["num_hidden_layers"]) == (40, 40, 1)
    assert draft["eagle_config"]["eagle_aux_hidden_state_layer_ids"] == [3, 31, 59]
    assert draft["num_aux_hidden_states"] == 3
    assert draft["layer_types"] == ["sliding_attention"] and draft["sliding_window"] == 4096
    assert draft["use_sliding_window"] is True
    assert draft["fc_norm"] is True and draft["norm_output"] is True
    assert draft["rope_parameters"]["rope_theta"] == 1e7
    assert draft["vocab_size"] == draft["draft_vocab_size"] == 248320  # full vocabulary, no d2t mapping
    # Stage 2 (the low-rank candidate head) is out of scope: a dense draft has no such config.
    assert "efficient_lm_head_config" not in draft


def test_training_config_matches_the_draft_and_the_adapter() -> None:
    train = yaml.safe_load((PROFILE_DIR / "configs" / "qwen3_8_27b_eagle4.yaml").read_text(encoding="utf-8"))
    adapter = yaml.safe_load((PROFILE_DIR / "qwen3_8_27b_best_recipe_adapter.yaml").read_text(encoding="utf-8"))

    # A sliding-window draft is only masked by the sdpa attention backend.
    assert train["training"]["attention_backend"] == "sdpa"
    assert train["training"]["loss_type"] == "forward_kl"
    assert train["training"]["ttt_length"] == 7
    for key in ("embedding_key", "lm_head_key", "norm_key"):
        assert train["model"][key] == adapter["model"][key]
    assert train["dataset"]["chat_template"] == adapter["model"]["chat_template"]
    assert adapter["runner"]["profile"] == PROFILE


def test_profile_assets_are_wired_and_every_reference_resolves() -> None:
    profile = yaml.safe_load((PROFILE_DIR / "runner_profile.yaml").read_text(encoding="utf-8"))
    assert profile["runner_profile"] == PROFILE
    for reference in (*profile["assets"].values(), profile["model_adapter"]):
        assert (PROFILE_DIR / reference).exists(), reference
    wrapper = (PROFILE_DIR / "run.sh").read_text(encoding="utf-8")
    assert "common/run_all.sh" in wrapper and not (PROFILE_DIR / "run.sh").is_symlink()
    assert 'RUNNER_PROFILE="qwen3_8_27b_best_recipe"' in wrapper


def test_packaged_recipe_has_no_inert_keys(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        run_module.load_config("recipes/eagle4_qwen3_8_27b.yaml", [])
    assert not [record for record in caplog.records if "no consumer" in record.getMessage().lower()]


def test_template_registered_from_the_published_delimiters(monkeypatch: pytest.MonkeyPatch) -> None:
    registered: dict[str, object] = {}

    class Registry:
        @staticmethod
        def get_all_template_names() -> list[str]:
            return list(registered)

        @staticmethod
        def register(name: str, template: object) -> None:
            registered[name] = template

    module = types.ModuleType("torchspec.data.template")
    module.TEMPLATE_REGISTRY = Registry()
    module.ChatTemplate = lambda **kwargs: kwargs
    for name in ("torchspec", "torchspec.data"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "torchspec.data.template", module)
    monkeypatch.setenv("TORCHSPEC_CHAT_TEMPLATE_PROFILE", "qwen3.8-thinking")

    runpy.run_path(str(EAGLE3_DIR / "common" / "python" / "sitecustomize.py"))

    template = registered["qwen3.8-thinking"]
    assert isinstance(template, dict)
    assert template["assistant_header"] == "<|im_start|>assistant\n<think>\n"  # the generation prompt opens thinking
    assert template["system_prompt"] is None  # the target's own template decides; no injected default
    assert template["parser_type"] == "thinking"
    assert template["end_of_turn_token"] == "<|im_end|>\n"


@pytest.mark.parametrize(("export_vllm", "expected"), [("0", 0), ("1", 1), (None, 1)])
def test_convert_passes_vllm_only_when_asked(tmp_path: Path, export_vllm: str | None, expected: int) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    docker = bin_dir / "docker"
    docker.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "{tmp_path}/args.txt"\n', encoding="utf-8")
    docker.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "BASE_MODEL": "Qwen/Qwen3.8-27B",
        "RUNNER_PROFILE": PROFILE,
        "CONFIG_DIR": str(tmp_path),
        "TRAIN_CONFIG": str(tmp_path / "x.yaml"),
        "EX_DIR": str(tmp_path / "ex"),
        "CACHE_DIR": str(tmp_path / "cache"),
        "HOME": str(tmp_path),
    }
    if export_vllm is not None:
        env["EXPORT_VLLM"] = export_vllm
    script = EAGLE3_DIR / "common" / "scripts" / "convert.sh"
    result = subprocess.run(
        ["bash", str(script), "iter_1", "out"], env=env, capture_output=True, text=True, cwd=tmp_path
    )
    assert result.returncode == 0, result.stderr
    args = (tmp_path / "args.txt").read_text(encoding="utf-8").split()
    assert args.count("--vllm") == expected
    assert "--force" in args  # the rest of the command is intact either way


def _aux_ids_snippet() -> str:
    text = (EAGLE3_DIR / "common" / "run_all.sh").read_text(encoding="utf-8")
    match = re.search(r"AUX_HIDDEN_LAYERS=\"\$\(\n\s*python3 -c '(.*?)' \\\n", text, re.S)
    assert match, "the aux-layer extraction moved"
    return match.group(1)


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"eagle_aux_hidden_state_layer_ids": [2, 12, 21]}, "[2, 12, 21]"),  # EAGLE-3 layout: top level
        ({"eagle_config": {"eagle_aux_hidden_state_layer_ids": [3, 31, 59]}}, "[3, 31, 59]"),  # EAGLE-4: nested
        ({}, ""),
    ],
)
def test_aux_layers_are_read_from_either_config_layout(tmp_path: Path, config: dict, expected: str) -> None:
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    out = subprocess.run(["python3", "-c", _aux_ids_snippet(), str(path)], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == expected


def test_pipeline_guards_a_mismatched_target_and_reports_a_skipped_benchmark() -> None:
    text = (EAGLE3_DIR / "common" / "run_all.sh").read_text(encoding="utf-8")
    assert 'DRAFT_CONFIG_REQUIRED:-0}" = "1"' in text and "die " in text
    assert '"${DRAFT_CONFIG_MODEL:-Qwen3-8B}"' in text  # the quick start keeps its own default
    assert "benchmark_skipped" in text  # the Python runner always expects a report
    result = subprocess.run(["bash", "-n", str(EAGLE3_DIR / "common" / "run_all.sh")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_setup_script_environment_resolves_the_profile_without_extra_variables(tmp_path: Path) -> None:
    """`setup` sources `_common.sh` with only the variables `prepare_environment` exports.

    A profile unknown to the `case` there is treated as custom and demands CONFIG_DIR, which `setup` never
    sets, so the first setup on real hardware fails. A mocked subprocess cannot see that.
    """
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "BASE_MODEL": "Qwen/Qwen3.8-27B",
        "CACHE_DIR": str(tmp_path / "cache"),
        "TORCHSPEC_DIR": str(tmp_path / "cache" / "TorchSpec"),
        "MODELS": str(tmp_path / "cache" / "models"),
        "IMG": "img",
        "TORCHSPEC_COMMIT": PIN,
        "FORCE_BUILD": "0",
        "RUNNER_PROFILE": PROFILE,
    }
    script = EAGLE3_DIR / "common" / "scripts" / "_common.sh"
    probe = f'ASSET_DIR="{EAGLE3_DIR / "common"}"; source "{script}"; echo "$RUNNER_PROFILE|$TRAIN_CONFIG|$REQUIRED_FREE_GB"'
    result = subprocess.run(["bash", "-c", probe], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    profile, train_config, free_gb = result.stdout.strip().splitlines()[-1].split("|")
    assert profile == PROFILE
    assert train_config.endswith(f"{PROFILE}/configs/qwen3_8_27b_eagle4.yaml")
    assert free_gb == "300"


def test_reasoning_profile_oversamples_prompts_and_keys_the_data_cache_on_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GENERATE_OVERSAMPLE_PCT", raising=False)
    env, _ = torchspec_runner.build_runner_environment(_recipe(tmp_path))
    assert env["GENERATE_OVERSAMPLE_PCT"] == "130"
    assert "6144" in env["GENERATION_MAX_TOKENS"]

    # The cache path changes with the ratio, and the default ratio keeps the identity existing profiles have.
    settings = torchspec_runner.resolve_torchspec_settings(_recipe(tmp_path))
    default = torchspec_runner._data_cache_path(tmp_path, "m", settings, "t", None)
    assert default == torchspec_runner._data_cache_path(tmp_path, "m", settings, "t", None, 110)
    assert default != torchspec_runner._data_cache_path(tmp_path, "m", settings, "t", None, 130)

    # An exported value wins over the profile, and nonsense is rejected rather than shrinking the data.
    monkeypatch.setenv("GENERATE_OVERSAMPLE_PCT", "150")
    assert torchspec_runner.build_runner_environment(_recipe(tmp_path))[0]["GENERATE_OVERSAMPLE_PCT"] == "150"
    monkeypatch.setenv("GENERATE_OVERSAMPLE_PCT", "90")
    with pytest.raises(ValueError, match="at least 100"):
        torchspec_runner.build_runner_environment(_recipe(tmp_path))


def test_run_all_applies_the_oversample_percentage() -> None:
    text = (EAGLE3_DIR / "common" / "run_all.sh").read_text(encoding="utf-8")
    assert "NUM_PROMPTS * ${GENERATE_OVERSAMPLE_PCT:-110} + 99" in text  # the old 10% stays the default


SHARED_PATCH_DIR = EXAMPLES / "dflash_family" / "common" / "python"


def test_profile_arms_the_shared_adamw_patch_and_other_profiles_do_not(tmp_path: Path) -> None:
    env, _ = torchspec_runner.build_runner_environment(_recipe(tmp_path))
    assert env["QSD_SITECUSTOMIZE"] == "1"

    other = run_module.load_config(
        "recipes/eagle3_default.yaml",
        [f"training.output_dir={tmp_path / 'run'}", f"execution.cache_dir={tmp_path / 'cache'}"],
    )
    other_env, _ = torchspec_runner.build_runner_environment(other)
    assert "QSD_SITECUSTOMIZE" not in other_env


def test_shared_patch_is_where_train_sh_looks_for_it() -> None:
    # `train.sh` resolves it as $ASSET_DIR/../../dflash_family/common/python, with ASSET_DIR = eagle3/common.
    resolved = (EAGLE3_DIR / "common" / ".." / ".." / "dflash_family" / "common" / "python").resolve()
    assert resolved == SHARED_PATCH_DIR.resolve()
    assert (SHARED_PATCH_DIR / "sitecustomize.py").is_file()


def test_shared_patch_sits_in_front_of_and_chains_to_the_chat_template_sitecustomize(tmp_path: Path) -> None:
    ours = EAGLE3_DIR / "common" / "python"
    fakes = tmp_path / "fakes" / "torchspec" / "data"
    fakes.mkdir(parents=True)
    (fakes.parent / "__init__.py").write_text("", encoding="utf-8")
    (fakes / "__init__.py").write_text("", encoding="utf-8")
    # Just enough of TorchSpec's template registry to observe what our sitecustomize registers.
    (fakes / "template.py").write_text(
        "class ChatTemplate:\n    def __init__(self, **kw):\n        self.__dict__.update(kw)\n"
        "class _Registry:\n    def __init__(self):\n        self.templates = {}\n"
        "    def get_all_template_names(self):\n        return list(self.templates)\n"
        "    def register(self, name, template):\n        self.templates[name] = template\n"
        "TEMPLATE_REGISTRY = _Registry()\n",
        encoding="utf-8",
    )
    probe = (
        "import json, sitecustomize\n"
        "from torchspec.data.template import TEMPLATE_REGISTRY\n"
        "print(json.dumps({'file': sitecustomize.__file__, 'hooks': sorted(sitecustomize._HOOKS),"
        " 'templates': TEMPLATE_REGISTRY.get_all_template_names()}))\n"
    )
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "QSD_SITECUSTOMIZE": "1",
        "TORCHSPEC_CHAT_TEMPLATE_PROFILE": "qwen3.8-thinking",
        "PYTHONPATH": os.pathsep.join([str(SHARED_PATCH_DIR), str(ours), str(tmp_path / "fakes")]),
    }
    result = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["file"] == str(SHARED_PATCH_DIR / "sitecustomize.py")
    # Both are active: the shared patch hooks the optimizer load, and the chat-template registration still runs.
    assert {"torchspec.training.checkpoint", "torchspec.training.optimizer"} <= set(payload["hooks"])
    assert payload["templates"] == ["qwen3.8-thinking"]


def _train_sh_docker_run(tmp_path: Path, **extra_env: str) -> list[str]:
    """Run the real `train.sh` with a `docker` that only records its arguments; return the `docker run` argv."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    log = tmp_path / "docker.log"
    docker = bin_dir / "docker"
    docker.write_text(f'#!/usr/bin/env bash\nprintf \'%s\\n\' "$*" >> "{log}"\n', encoding="utf-8")
    docker.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "RUNNER_PROFILE": PROFILE,
        "BASE_MODEL": "Qwen/Qwen3.8-27B",
        "CACHE_DIR": str(tmp_path / "cache"),
        "TORCHSPEC_DIR": str(tmp_path / "cache" / "TorchSpec"),
        "MODELS": str(tmp_path / "cache" / "models"),
        "EX_DIR": str(tmp_path / "run"),
        "DATA_DIR": str(tmp_path / "data"),
        "IMG": "img",
        "WORLD_SIZE": "4",
        "CHAT_TEMPLATE": "qwen3.8-thinking",
        **extra_env,
    }
    script = EAGLE3_DIR / "common" / "scripts" / "train.sh"
    result = subprocess.run(
        ["bash", str(script), str(tmp_path / "run" / "cfg.yaml"), "qsd-train"], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return next(line for line in log.read_text().splitlines() if line.startswith("run ")).split()


def test_train_sh_mounts_the_shared_patch_first_only_when_asked(tmp_path: Path) -> None:
    on = _train_sh_docker_run(tmp_path / "on", QSD_SITECUSTOMIZE="1")
    patch_dir, assets = SHARED_PATCH_DIR.resolve(), EAGLE3_DIR / "common"
    torchspec = tmp_path / "on" / "cache" / "TorchSpec"
    assert f"{patch_dir}:{patch_dir}:ro" in on
    assert "QSD_SITECUSTOMIZE=1" in on
    assert f"PYTHONPATH={patch_dir}:{assets}/python:{torchspec}" in on

    off = _train_sh_docker_run(tmp_path / "off")
    assert not any(str(patch_dir) in arg or arg.startswith("QSD_SITECUSTOMIZE") for arg in off)
    assert f"PYTHONPATH={assets}/python:{tmp_path / 'off' / 'cache' / 'TorchSpec'}" in off


def test_candidate_head_is_off_unless_the_recipe_enables_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A value left in the operator's shell must not switch the phase on for a recipe that did not ask for it.
    monkeypatch.setenv("STAGE2", "1")
    monkeypatch.setenv("STAGE2_RANK", "7")
    env, _ = torchspec_runner.build_runner_environment(_recipe(tmp_path))
    assert not any(key.startswith("STAGE2") for key in env)


def test_candidate_head_settings_reach_the_runner_environment(tmp_path: Path) -> None:
    env, _ = torchspec_runner.build_runner_environment(
        _recipe(
            tmp_path,
            "candidate_head.enabled=true",
            "candidate_head.rank=64",
            "candidate_head.num_candidates=96",
            "candidate_head.cache_rows=512",
            "candidate_head.epochs=2",
            "candidate_head.learning_rate=3.0e-4",
        )
    )
    assert env["STAGE2"] == "1" and env["STAGE2_RANK"] == "64" and env["STAGE2_K"] == "96"
    assert env["STAGE2_CACHE_ROWS"] == "512" and env["STAGE2_EPOCHS"] == "2" and float(env["STAGE2_LR"]) == 3e-4
    defaults, _ = torchspec_runner.build_runner_environment(_recipe(tmp_path, "candidate_head.enabled=true"))
    assert (defaults["STAGE2_RANK"], defaults["STAGE2_K"], defaults["STAGE2_CACHE_ROWS"]) == ("128", "128", "4096")
    assert defaults["STAGE2_EPOCHS"] == "3" and float(defaults["STAGE2_LR"]) == 1e-3


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("candidate_head.rank=0", "candidate_head.rank"),
        ("candidate_head.cache_rows=-5", "candidate_head.cache_rows"),
        ("candidate_head.learning_rate=2", "learning_rate"),
    ],
)
def test_candidate_head_rejects_unusable_settings(tmp_path: Path, override: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        torchspec_runner.build_runner_environment(_recipe(tmp_path, "candidate_head.enabled=true", override))


def test_candidate_head_needs_a_profile_with_a_dense_eagle4_draft(tmp_path: Path) -> None:
    cfg = run_module.load_config(
        "recipes/eagle3_default.yaml", [f"training.output_dir={tmp_path / 'run'}", "candidate_head.enabled=true"]
    )
    with pytest.raises(ValueError, match="needs a runner profile with a trained dense EAGLE-4 draft"):
        torchspec_runner.build_runner_environment(cfg)


def test_candidate_head_phase_sits_between_the_export_and_the_benchmark_and_is_guarded() -> None:
    text = (EAGLE3_DIR / "common" / "run_all.sh").read_text(encoding="utf-8")
    convert = text.index("Phase 3/4: convert checkpoint")
    phase = text.index("Phase 3b: EAGLE-4 candidate head")
    benchmark = text.index("Phase 4: baseline + spec serves")
    assert convert < phase < benchmark
    block = text[phase:benchmark]
    assert 'if [ "${STAGE2:-0}" = "1" ]; then' in block
    assert (
        'die "STAGE2=1 is only implemented for the EAGLE-4 profiles (qwen3_8_27b_best_recipe, qwen3_5_4b_quick_start)."'
        in block
    )
    assert 'EXPORT_VLLM:-1}" != "1"' in block  # the native export is required
    # The dense draft is never rewritten: the head goes to its own directory.
    assert 'STAGE2_RELEASE_REL="release/draft_hf_stage2"' in text and "release/draft_hf_stage2" in block
    # Every stage-2 tool runs through the launcher that caps the GPUs at four.
    assert 'GPUS="${S2_GPUS:-0,1,2,3}"' in block and block.count("stage2_cache.sh") == 1
    # The exporter is not a distributed tool: it runs on one GPU, so one process writes the files.
    assert "S2_GPUS=0 s2_tool stage2_export.py" in block
    for tool in ("stage2_train.py", "stage2_export.py", "stage2_eval.py"):
        assert f"s2_tool {tool}" in block
    # The run is reused only for the same stage-1 draft and settings.
    assert "stage1_draft=$S1_SHA" in block and "rank=$STAGE2_RANK" in block and "lr=$STAGE2_LR" in block


def test_candidate_head_results_are_merged_into_the_report() -> None:
    text = (EAGLE3_DIR / "common" / "run_all.sh").read_text(encoding="utf-8")
    skipped = text.index('"status": "benchmark_skipped"')
    merged = text.index('report["candidate_head"]')
    copied = text.index('if [ "$REPORT_PATH" != "$EX_DIR/report.json" ]')
    assert skipped < merged < copied  # after the report exists, before it is copied to its final path
