# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``${VAR}`` in the config: expanded from the environment after the overrides, an unset one an
error, ``$${`` a literal, and the snapshot recording the value (``***`` for a secret-named one)."""

from __future__ import annotations

import re

import pytest
import yaml

from quark_eval import interpolation
from quark_eval.config import EvalRequest
from quark_eval.errors import ConfigError


def _write(tmp_path, body):
    path = tmp_path / "eval.yaml"
    path.write_text(yaml.safe_dump(body))
    return path


def _config(tmp_path, **top):
    return _write(
        tmp_path,
        {
            "services": {"main": {"engine": {"type": "api", "url": "http://h/v1"}}},
            "workloads": [
                {
                    "backend": "echo",
                    "service": "main",
                    "tasks": ["t"],
                    "runtime": {"kind": "subprocess", "env": {"X": "1"}},
                }
            ],
            **top,
        },
    )


def test_a_variable_takes_its_value_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    request = EvalRequest.load(_config(tmp_path, containers={"labels": {"slurm_job_id": "${SLURM_JOB_ID}"}}))
    assert request.containers.labels == {"slurm_job_id": "4242"}


def test_a_variable_can_be_part_of_a_value_and_appear_twice(tmp_path, monkeypatch):
    monkeypatch.setenv("JOB", "7")
    request = EvalRequest.load(_config(tmp_path, output_dir="./runs/job-${JOB}/${JOB}"))
    assert request.output_dir == "./runs/job-7/7"


def test_an_unset_variable_is_an_error_naming_the_field(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    config = _config(tmp_path, containers={"labels": {"slurm_job_id": "${SLURM_JOB_ID}"}})
    with pytest.raises(ConfigError, match=r"containers\.labels\.slurm_job_id: the environment variable SLURM_JOB_ID"):
        EvalRequest.load(config)


def test_an_empty_variable_is_set(tmp_path, monkeypatch):
    monkeypatch.setenv("EMPTY", "")
    assert EvalRequest.load(_config(tmp_path, containers={"labels": {"a": "x${EMPTY}"}})).containers.labels == {
        "a": "x"
    }


@pytest.mark.parametrize("value", ["${JOB:-1}", "${JOB-1}", "${}", "${1JOB}", "${JOB", "a ${ b }"])
def test_anything_but_a_plain_name_is_refused(tmp_path, monkeypatch, value):
    monkeypatch.setenv("JOB", "7")
    with pytest.raises(ConfigError, match=r"workloads\[0\]\.runtime\.env\.X: .*'\$\$\{'"):
        EvalRequest.load(
            _config(
                tmp_path,
                workloads=[{"backend": "echo", "tasks": ["t"], "runtime": {"kind": "subprocess", "env": {"X": value}}}],
            )
        )


def test_a_doubled_dollar_is_a_literal(tmp_path, monkeypatch):
    monkeypatch.delenv("HOME_X", raising=False)
    config = _config(
        tmp_path,
        workloads=[
            {"backend": "echo", "tasks": ["t"], "runtime": {"kind": "subprocess", "env": {"X": "$${HOME_X} $HOME $$"}}}
        ],
    )
    assert EvalRequest.load(config).workloads[0].runtime.env == {"X": "${HOME_X} $HOME $$"}


def test_keys_and_non_strings_are_not_expanded(tmp_path, monkeypatch):
    monkeypatch.delenv("K", raising=False)
    expanded = interpolation.expand({"${K}": 1, "n": [2, None, True]}, {})
    assert expanded.data == {"${K}": 1, "n": [2, None, True]}


def test_an_override_is_expanded_too(tmp_path, monkeypatch):
    monkeypatch.setenv("JOB", "9")
    request = EvalRequest.load(_config(tmp_path), overrides={"containers.labels.job": "${JOB}"})
    assert request.containers.labels == {"job": "9"}
    # The change is recorded as written.
    assert [c.record() for c in request.changes] == [
        {"path": "containers", "from": None, "to": {"labels": {"job": "${JOB}"}}, "source": "api"}
    ]


def test_an_override_can_replace_a_variable_that_is_not_set(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSET_JOB", raising=False)
    config = _config(tmp_path, containers={"labels": {"job": "${UNSET_JOB}"}})
    assert EvalRequest.load(config, overrides={"containers.labels.job": "1"}).containers.labels == {"job": "1"}


def test_the_snapshot_records_the_value_and_re_runs_the_same(tmp_path, monkeypatch):
    monkeypatch.setenv("JOB", "4242")
    config = _config(
        tmp_path, containers={"labels": {"job": "${JOB}", "raw": "$${NOT_A_VAR}"}}, output_dir=str(tmp_path / "o")
    )
    request = EvalRequest.load(config)
    snapshot = request.write_snapshot(tmp_path / "o")
    body = yaml.safe_load(snapshot.read_text())
    assert body["containers"]["labels"] == {"job": "4242", "raw": "$${NOT_A_VAR}"}
    monkeypatch.delenv("JOB")  # the snapshot no longer needs it
    again = EvalRequest.load(snapshot)
    assert again.containers.labels == {"job": "4242", "raw": "${NOT_A_VAR}"}
    assert again.config_hash() == request.config_hash()


def test_a_value_from_a_secret_named_variable_is_recorded_masked(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_TOKEN", "hf_SECRET")
    monkeypatch.setenv("JOB", "1")
    config = _config(tmp_path, output_dir="runs/${MY_TOKEN}-${JOB}")
    request = EvalRequest.load(config)
    assert request.output_dir == "runs/hf_SECRET-1"  # the run uses the value
    text = request.snapshot()
    assert "hf_SECRET" not in text
    assert yaml.safe_load(text)["output_dir"] == "runs/***-1"
    assert "*** stands for a secret ${VAR}; put its value back to re-run: output_dir." in text
    monkeypatch.setenv("MY_TOKEN", "hf_OTHER")
    assert EvalRequest.load(config).config_hash() == request.config_hash()  # the secret is not hashed


_DOCKER = {"engine": {"type": "vllm", "model": "m"}, "runtime": {"kind": "docker", "image": "i"}}


@pytest.mark.parametrize(
    ("top", "overrides", "label"),
    [
        ({"containers": {"labels": {"auth": "Bearer ${MY_TOKEN}"}}}, {}, "containers.labels.auth"),
        ({}, {"containers.labels.auth": "Bearer ${MY_TOKEN}"}, "containers.labels.auth"),
        (
            {
                "services": {
                    "main": {**_DOCKER, "runtime": {**_DOCKER["runtime"], "labels": {"auth": "Bearer ${MY_TOKEN}"}}}
                }
            },
            {},
            "services.main.runtime.labels.auth",
        ),
    ],
)
def test_a_label_does_not_take_a_secret_named_variable(tmp_path, monkeypatch, top, overrides, label):
    # A label shows in ps, docker inspect, the plan and the result, so the value never gets there.
    monkeypatch.setenv("MY_TOKEN", "hf_SECRET")
    with pytest.raises(ConfigError, match=re.escape(f"{label} takes a variable named like a secret")) as refused:
        EvalRequest.load(_config(tmp_path, **top), overrides=overrides)
    assert "'Bearer ***'" in str(refused.value)
    assert "hf_SECRET" not in str(refused.value)


def test_a_secret_named_variable_reaches_the_container_in_its_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_TOKEN", "hf_SECRET")
    service = {**_DOCKER, "runtime": {**_DOCKER["runtime"], "env": {"HF_TOKEN": "${MY_TOKEN}"}, "labels": {"a": "b"}}}
    request = EvalRequest.load(_config(tmp_path, services={"main": service}))
    assert request.services["main"].runtime.env == {"HF_TOKEN": "hf_SECRET"}


def test_a_request_without_containers_hashes_as_before(tmp_path):
    # containers is optional and left out of the effective config when unset.
    request = EvalRequest.load(_config(tmp_path))
    assert "containers" not in yaml.safe_load(request.snapshot())


def test_a_request_built_in_python_keeps_a_literal_through_with_overrides(tmp_path):
    request = EvalRequest.model_validate(
        {
            "workloads": [
                {"backend": "echo", "tasks": ["t"], "runtime": {"kind": "subprocess", "env": {"X": "${NOT_EXPANDED}"}}}
            ]
        }
    )
    assert request.with_overrides({"workloads.0.tasks": ["u"]}).workloads[0].runtime.env == {"X": "${NOT_EXPANDED}"}


def test_escape_inverts_expand():
    data = {"a": ["${x}", "$${y}", "$$${z", "plain"]}
    assert interpolation.expand(interpolation.escape(data), {}).data == data
