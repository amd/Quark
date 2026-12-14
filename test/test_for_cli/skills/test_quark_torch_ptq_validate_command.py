#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""``quark-cli skill quark-torch-ptq-validate``: the quark-torch-ptq skill's result validation as a command.

The checkpoints are two tiny safetensors directories written here; the checks read only their
headers, configs and a few bytes, so no torch, GPU or download is needed.
"""

from __future__ import annotations

import importlib
import json
import struct
from pathlib import Path
from typing import Any

import pytest
from test_for_cli.framework.cli_core_fakes import FakeInstaller, fixture_service

from quark.experimental.cli import api
from quark.experimental.cli import main as cli_main
from quark.experimental.cli.core.errors import ValidationError
from quark.experimental.cli.core.registry import RecipeRegistry, SkillSource, bundled_skills_roots
from quark.experimental.cli.core.runner import RunResult

SKILL = "quark-torch-ptq-validate"


def write_checkpoint(directory: Path, weight: tuple[str, bytes], lm_head: bytes, quantized: bool) -> Path:
    tensors = {"model.layers.0.mlp.up_proj.weight": weight, "lm_head.weight": ("BF16", lm_head)}
    header, data = {}, b""
    for name, (dtype, payload) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": [2, len(payload) // 4],
            "data_offsets": [len(data), len(data) + len(payload)],
        }
        data += payload
    directory.mkdir(parents=True)
    encoded = json.dumps(header).encode()
    (directory / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    config: dict[str, Any] = {"model_type": "llama", "hidden_size": 2}
    if quantized:
        config["quantization_config"] = {"quant_method": "quark"}
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
    return directory


@pytest.fixture
def checkpoints(tmp_path: Path) -> tuple[Path, Path]:
    source = write_checkpoint(tmp_path / "source", ("BF16", b"\x01\x02" * 4), b"\x05\x06" * 4, quantized=False)
    quantized = write_checkpoint(tmp_path / "quantized", ("F8_E4M3", b"\x03" * 4), b"\x05\x06" * 4, quantized=True)
    return source, quantized


def validate(tmp_path: Path, **values: Any) -> RunResult:
    qcli = api.QuarkCLI(registry=RecipeRegistry([SkillSource(bundled_skills_roots())]), cache_root=tmp_path / "cache")
    return qcli.run(qcli.plan("skill", SKILL, environment="current", **values))


def events(result: RunResult) -> list[dict[str, Any]]:
    lines = (result.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_the_four_checks_run_cheapest_first(tmp_path: Path, checkpoints: tuple[Path, Path]) -> None:
    source, quantized = checkpoints
    result = validate(tmp_path, quantized_model_dir=quantized, source_model_dir=source, exclude=["lm_head*"])
    assert result.ok, result.error
    assert result.metrics == {"fuzzy_patterns": 2.0, "auxiliary_ok": 1.0, "config_ok": 1.0, "md5_ok": 1.0}
    assert [e["check"] for e in events(result) if e["kind"] == "progress"] == ["fuzzy", "auxiliary", "config", "md5"]
    md5 = json.loads(Path(result.artifacts["md5"]).read_text(encoding="utf-8"))
    assert md5["ok"] is True and Path(result.artifacts["md5"]).parent == result.run_dir


def test_by_default_the_checks_run_in_the_commands_own_venv(tmp_path: Path, checkpoints: tuple[Path, Path]) -> None:
    """The pinned environment is built from the lock the skill's commands share in ``cli/``, and the
    child process mounts the skill to run its scripts there. uv is faked; the venv and the child process are real."""
    source, quantized = checkpoints
    installer = FakeInstaller()
    registry = RecipeRegistry([SkillSource(bundled_skills_roots())])
    qcli = fixture_service(tmp_path / "cache", installer, registry=registry)
    plan = qcli.plan("skill", SKILL, quantized_model_dir=quantized, source_model_dir=source, exclude=["lm_head*"])
    project = registry.load("skill", SKILL).directory.parent  # cli/, shared by the skill's commands
    assert (plan.environment.kind, plan.environment.in_process, plan.environment.project) == ("managed", False, project)
    result = qcli.run(plan, yes=True)
    assert result.ok, result.error
    assert result.metrics == {"fuzzy_patterns": 2.0, "auxiliary_ok": 1.0, "config_ok": 1.0, "md5_ok": 1.0}
    assert ("sync", (project, ("rocm",), True)) in installer.calls
    assert (result.run_dir / "params.json").is_file()  # what the child process read


def test_a_failed_check_is_a_finished_run(tmp_path: Path, checkpoints: tuple[Path, Path]) -> None:
    source, _ = checkpoints
    changed = write_checkpoint(tmp_path / "changed", ("F8_E4M3", b"\x03" * 4), b"\x07\x08" * 4, quantized=True)
    result = validate(tmp_path, step="md5", quantized_model_dir=changed, source_model_dir=source, exclude=["lm_head*"])
    assert result.ok and result.metrics == {"md5_ok": 0.0}


def test_the_exclude_rules_default_to_the_ones_the_quantized_config_lists(
    tmp_path: Path, checkpoints: tuple[Path, Path]
) -> None:
    """A Quark export names every excluded module in ``quantization_config.exclude``; ``--exclude`` wins."""
    source, quantized = checkpoints
    config = json.loads((quantized / "config.json").read_text(encoding="utf-8"))
    config["quantization_config"]["exclude"] = ["lm_head"]
    (quantized / "config.json").write_text(json.dumps(config), encoding="utf-8")
    result = validate(tmp_path, step="md5", quantized_model_dir=quantized, source_model_dir=source)
    assert result.ok and result.metrics == {"md5_ok": 1.0}
    md5 = json.loads(Path(result.artifacts["md5"]).read_text(encoding="utf-8"))
    assert md5["exclude_patterns"] == ["lm_head"] and md5["checked_count"] == 1
    result = validate(
        tmp_path, step="md5", quantized_model_dir=quantized, source_model_dir=source, exclude=["*up_proj*"]
    )
    assert result.ok and result.metrics == {"md5_ok": 0.0}  # the quantized up_proj is not byte-identical


def test_a_single_exclude_string_is_one_pattern(tmp_path: Path, checkpoints: tuple[Path, Path]) -> None:
    """``"exclude": "lm_head"`` in config.json is one rule, as the script reads it, not seven letters."""
    source, quantized = checkpoints
    config = json.loads((quantized / "config.json").read_text(encoding="utf-8"))
    config["quantization_config"]["exclude"] = "lm_head"
    (quantized / "config.json").write_text(json.dumps(config), encoding="utf-8")
    result = validate(tmp_path, step="md5", quantized_model_dir=quantized, source_model_dir=source)
    assert result.ok and result.metrics == {"md5_ok": 1.0}
    assert json.loads(Path(result.artifacts["md5"]).read_text(encoding="utf-8"))["exclude_patterns"] == ["lm_head"]


def shard_into(directory: Path, subfolder: str) -> None:
    """Move the checkpoint's one shard into ``subfolder`` and list it in an index, as sharded exports do."""
    shard = Path(subfolder) / "model-00001-of-00001.safetensors"
    (directory / shard).parent.mkdir(parents=True)
    (directory / "model.safetensors").rename(directory / shard)
    header_size = struct.unpack("<Q", (directory / shard).read_bytes()[:8])[0]
    names = json.loads((directory / shard).read_bytes()[8 : 8 + header_size])
    index = {"metadata": {}, "weight_map": dict.fromkeys(names, shard.as_posix())}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")


def test_shards_in_a_subfolder_are_found_through_the_index(tmp_path: Path, checkpoints: tuple[Path, Path]) -> None:
    source, quantized = checkpoints
    for directory in checkpoints:
        shard_into(directory, "weights")
    result = validate(tmp_path, quantized_model_dir=quantized, source_model_dir=source, exclude=["lm_head*"])
    assert result.ok and result.metrics == {"fuzzy_patterns": 2.0, "auxiliary_ok": 1.0, "config_ok": 1.0, "md5_ok": 1.0}


def test_a_shard_missing_from_the_index_gets_the_scripts_verdict(
    tmp_path: Path, checkpoints: tuple[Path, Path]
) -> None:
    """The command decides nothing the skill's script does not: on a checkpoint whose index lists a shard
    that is not there, its md5 verdict is the script's (whether that is a failure is the script's call)."""
    source, quantized = checkpoints
    for directory in checkpoints:
        shard_into(directory, "weights")
    index = json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))
    index["weight_map"]["model.layers.1.mlp.up_proj.weight"] = "weights/model-00002-of-00002.safetensors"
    (source / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    result = validate(
        tmp_path, step="md5", quantized_model_dir=quantized, source_model_dir=source, exclude=["lm_head*"]
    )
    loaded = RecipeRegistry([SkillSource(bundled_skills_roots())]).load("skill", SKILL)
    qv = importlib.import_module(loaded.mount[0] + ".scripts.quant_validation")  # type: ignore[index]  # mounted by the source
    script = qv.check_non_quantized_tensors_md5_unchanged(
        source, quantized, {"exclude": ["lm_head*"], "max_samples": 200}
    )
    assert result.ok and result.metrics == {"md5_ok": 1.0 if script["ok"] else 0.0}
    md5 = json.loads(Path(result.artifacts["md5"]).read_text(encoding="utf-8"))
    assert md5["ok"] == script["ok"] and md5["errors"] == script["errors"]


def test_a_malformed_index_fails_the_run_instead_of_skipping_it(tmp_path: Path, checkpoints: tuple[Path, Path]) -> None:
    _, quantized = checkpoints
    (quantized / "model.safetensors").unlink()
    (quantized / "model.safetensors.index.json").write_text("{not json", encoding="utf-8")
    result = validate(tmp_path, step="fuzzy", quantized_model_dir=quantized)
    assert result.exit_code == 5 and result.error is not None and "JSONDecodeError" in result.error["message"]


def test_a_readme_the_export_does_not_copy_is_not_a_difference(tmp_path: Path, checkpoints: tuple[Path, Path]) -> None:
    """Neither quantization flow copies README Markdown files, so ``auxiliary`` never compares them."""
    source, quantized = checkpoints
    (source / "README.md").write_text("# model card\n", encoding="utf-8")
    (source / "LICENSE").write_text("license\n", encoding="utf-8")
    result = validate(tmp_path, step="auxiliary", quantized_model_dir=quantized, source_model_dir=source)
    assert result.ok and result.metrics == {"auxiliary_ok": 0.0}  # LICENSE is still compared
    result = validate(
        tmp_path, step="auxiliary", quantized_model_dir=quantized, source_model_dir=source, ignore=["LICENSE"]
    )
    assert result.ok and result.metrics == {"auxiliary_ok": 1.0}


def test_checks_without_their_inputs_are_skipped(tmp_path: Path, checkpoints: tuple[Path, Path]) -> None:
    source, quantized = checkpoints
    result = validate(tmp_path, quantized_model_dir=quantized)
    assert result.ok and set(result.metrics) == {"fuzzy_patterns"}
    skipped = {e["check"]: e["reason"] for e in events(result) if e.get("message") == "skipped"}
    assert skipped == dict.fromkeys(("auxiliary", "config", "md5"), "no --source-model-dir")
    result = validate(tmp_path, quantized_model_dir=quantized, source_model_dir=source)
    assert (
        "md5_ok" not in result.metrics
        and {
            "check": "md5",
            "reason": "no exclude rules: no --exclude, and the quantized config.json lists none",
        }.items()
        <= events(result)[-1].items()
    )


def test_checks_of_tensors_are_skipped_without_safetensors(tmp_path: Path, checkpoints: tuple[Path, Path]) -> None:
    source, quantized = checkpoints
    (quantized / "model.safetensors").unlink()
    result = validate(tmp_path, quantized_model_dir=quantized, source_model_dir=source, exclude=["lm_head*"])
    assert result.ok and result.metrics == {"auxiliary_ok": 1.0, "config_ok": 1.0}  # weights are not auxiliary files
    skipped = {e["check"]: e["reason"] for e in events(result) if e.get("message") == "skipped"}
    assert skipped == dict.fromkeys(("fuzzy", "md5"), "no safetensors in --quantized-model-dir")
    result = validate(tmp_path, step="md5", quantized_model_dir=source, source_model_dir=quantized, exclude=["x"])
    assert (
        result.ok
        and {"check": "md5", "reason": "no safetensors in --source-model-dir"}.items() <= events(result)[-1].items()
    )


@pytest.mark.parametrize(
    "values,message",
    [
        ({}, "--step all needs --quantized-model-dir"),
        ({"step": "config", "quantized_model_dir": "q"}, "--step config needs --source-model-dir"),
        ({"step": "md5", "quantized_model_dir": "q", "source_model_dir": "s"}, "--step md5 needs exclude rules"),
    ],
)
def test_requests_missing_an_input_are_refused_before_running(
    tmp_path: Path, checkpoints: tuple[Path, Path], values: dict[str, Any], message: str
) -> None:
    source, quantized = checkpoints
    paths = {"q": quantized, "s": source}
    values = {k: paths.get(v, v) if isinstance(v, str) else v for k, v in values.items()}
    qcli = api.QuarkCLI(registry=RecipeRegistry([SkillSource(bundled_skills_roots())]), cache_root=tmp_path / "cache")
    with pytest.raises(ValidationError, match=message):
        qcli.plan("skill", SKILL, environment="current", **values)


def test_the_self_test_checks_the_skills_scripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = validate(tmp_path, step="self-test")
    assert result.ok and result.metrics == {"self_test_ok": 1.0}
    loaded = RecipeRegistry([SkillSource(bundled_skills_roots())]).load("skill", SKILL)
    qv = importlib.import_module(loaded.mount[0] + ".scripts.quant_validation")  # type: ignore[index]  # mounted by the source

    monkeypatch.setattr(qv, "run_selftest", lambda: 1)
    result = validate(tmp_path, step="self-test")
    assert result.exit_code == 5 and result.error is not None and "not intact" in result.error["message"]


def test_quark_cli_skill_validates_with_json_output(
    tmp_path: Path, checkpoints: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("QUARK_CLI_CACHE", str(tmp_path / "cache"))
    source, quantized = checkpoints
    flags = ["--step", "config", "--quantized-model-dir", str(quantized), "--source-model-dir", str(source)]
    cli_main.main(["skill", SKILL, *flags, "--no-venv", "--format", "json"])
    (line,) = capsys.readouterr().out.splitlines()
    result = json.loads(line)
    assert result["kind"] == "result" and result["data"]["metrics"] == {"config_ok": 1.0}
