# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The hip-ep wheels workflows (.github/workflows/hip-ep-wheels.yml and hip-ep-release-watch.yml): what
they must never do, whatever else changes. The wheels workflow builds on pull requests and publishes only
from main (by hand, or its weekly dev build), with the devpi token; the watcher only dispatches it, and
locking a published version in lm-eval stays a person's decision."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"


@pytest.fixture(scope="module")
def workflow():
    return yaml.safe_load((WORKFLOWS / "hip-ep-wheels.yml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def watch():
    return yaml.safe_load((WORKFLOWS / "hip-ep-release-watch.yml").read_text(encoding="utf-8"))


def plan_script(workflow):
    return next(s["run"] for s in workflow["jobs"]["plan"]["steps"] if s.get("id") == "plan")


def triggers(workflow):
    return workflow.get("on") or workflow[True]  # YAML 1.1 reads a bare `on` as True


def test_it_runs_by_hand_weekly_and_on_the_pull_requests_that_change_what_it_builds(workflow):
    on = triggers(workflow)
    assert set(on) == {"workflow_dispatch", "schedule", "pull_request"}
    [schedule] = on["schedule"]
    minute, _, _, _, weekday = schedule["cron"].split()
    assert minute not in ("0", "30") and weekday not in ("6", "1")  # clear of the Saturday e2e and Monday runs
    assert {"tools/hip_ep/**", ".github/workflows/hip-ep-wheels.yml"} <= set(on["pull_request"]["paths"])
    assert on["workflow_dispatch"]["inputs"]["publish"]["default"] is False
    assert on["workflow_dispatch"]["inputs"]["channel"]["options"] == ["nightly", "stable"]


def test_only_the_publish_job_sees_the_token_and_never_for_a_pull_request(workflow):
    jobs = workflow["jobs"]
    for name, job in jobs.items():
        mentions = "secrets." in yaml.safe_dump(job)
        assert mentions is (name == "publish"), name
    condition = " ".join(jobs["publish"]["if"].split())
    assert "github.event_name == 'workflow_dispatch' || github.event_name == 'schedule'" in condition
    assert "pull_request" not in condition
    assert "needs.plan.outputs.publish == 'true'" in condition
    assert workflow["permissions"] == {"contents": "read"}
    assert not any("permissions" in job for job in jobs.values())  # no job asks for more


def test_the_weekly_run_builds_hip_eps_main_to_the_nightly_index(workflow):
    plan = plan_script(workflow)
    schedule = plan[plan.index('if [ "$EVENT" = schedule ]') :]
    schedule = schedule[: schedule.index("fi")]
    assert "INPUT_REF=main" in schedule and "channel=nightly" in schedule and "publish=true" in schedule
    assert plan.index('if [ "$EVENT" = schedule ]') < plan.index("refs/heads/main")  # the main-only guard still applies


def test_any_publish_needs_main_and_a_stable_one_both_platforms_and_an_unpublished_version(workflow):
    plan = plan_script(workflow)
    guard = plan[plan.index('if [ "$publish" = true ]; then') :]
    assert guard.index("refs/heads/main") < guard.index('"$channel" = stable')  # main is asked of every channel
    assert "needs both platforms" in plan
    assert "wheel_version.py published" in plan
    publish = yaml.safe_dump(workflow["jobs"]["publish"])
    assert "wheel_version.py published" in publish  # checked again right before the upload


def test_both_builds_take_the_commit_and_the_version_from_the_plan(workflow):
    for name in ("linux", "windows"):
        job = workflow["jobs"][name]
        assert job["needs"] == "plan"
        text = yaml.safe_dump(job)
        assert "needs.plan.outputs.commit" in text and "needs.plan.outputs.version" in text
        assert job["concurrency"]["cancel-in-progress"] is False  # one build at a time per work directory


@pytest.mark.parametrize("job", ["linux", "windows"])
def test_a_build_that_publishes_reuses_nothing_an_earlier_build_left(workflow, job):
    """A pull request's build runs its own scripts on the shared runners, so a publishing build must
    not reuse its work directory or Docker's layer cache, and deletes its own afterwards."""
    steps = workflow["jobs"][job]["steps"]
    build = next(s for s in steps if s.get("id") == "build")
    assert build["env"]["PUBLISH"] == "${{ needs.plan.outputs.publish }}"
    script = build["run"]
    start = script.index("true")
    publish_branch = script[start : script.index("else", start)]
    assert "could not empty" in publish_branch  # emptied, or the build stops
    assert "GITHUB_RUN_ID" in publish_branch  # a directory of its own, which no other run uses
    if job == "linux":
        assert "HIP_EP_DOCKER_NO_CACHE=1" in publish_branch
    # A group of its own too: a group keeps one pending job, the newest, so a pull request's build queued
    # later would otherwise cancel a publishing build that waits for the runner.
    group = workflow["jobs"][job]["concurrency"]["group"]
    assert "needs.plan.outputs.publish == 'true'" in group and "github.run_id" in group
    delete = next(s for s in steps if s.get("name") == "Delete the work directory of a build that publishes")
    assert "always()" in delete["if"] and "needs.plan.outputs.publish == 'true'" in delete["if"]
    assert "steps.build.outputs.work" in yaml.safe_dump(delete)


def test_the_publish_job_waits_for_the_builds_and_ignores_a_skipped_platform(workflow):
    publish = workflow["jobs"]["publish"]
    assert set(publish["needs"]) == {"plan", "linux", "windows"}
    condition = " ".join(publish["if"].split())
    assert "needs.linux.result != 'failure'" in condition and "needs.windows.result != 'failure'" in condition


def test_the_watcher_only_dispatches_a_stable_build_of_a_newer_release(watch):
    on = triggers(watch)
    assert set(on) == {"schedule", "workflow_dispatch"}
    assert on["workflow_dispatch"]["inputs"]["dry_run"]["default"] is True
    [schedule] = on["schedule"]
    minute, _, _, _, weekday = schedule["cron"].split()
    assert minute not in ("0", "30") and weekday not in ("6", "1")
    assert watch["permissions"] == {"contents": "read"}
    job = watch["jobs"]["watch"]
    first = job["steps"][0]
    assert first["name"] == "Run on main only" and "refs/heads/main" in first["run"]  # main's pin, not a branch's
    assert job["permissions"] == {"contents": "read", "actions": "write"}
    assert "secrets." not in yaml.safe_dump(job)
    scripts = "\n".join(step.get("run", "") for step in job["steps"])
    assert "wheel_version.py pinned" in scripts and "wheel_version.py newest-release" in scripts
    assert "wheel_version.py published" in scripts  # a published version is not rebuilt
    dispatch = next(s for s in job["steps"] if s.get("name") == "Dispatch the stable build of the release")
    assert "inputs.dry_run" in dispatch["if"]
    assert '"channel": "stable"' in dispatch["run"] and '"platforms": "both"' in dispatch["run"]
    assert '"publish": "true"' in dispatch["run"]
    assert "jira" not in dispatch["run"] and "bump-pin.yml/dispatches" not in scripts  # locking stays a person's call


def test_bump_pin_trusts_the_quark_index_that_lm_evals_lock_reads():
    """Locking a quark-hip-ep goes through bump-pin.yml, whose uv lock reaches pypi.quark.amd.com: uv's
    own roots do not include its AMD-IAM certificate, so the bump fails without the AMD CA."""
    steps = yaml.safe_load((WORKFLOWS / "bump-pin.yml").read_text(encoding="utf-8"))["jobs"]["bump"]["steps"]
    names = [step.get("name", step.get("run", "")) for step in steps]
    trust = names.index("Trust the AMD CA for the quark index")
    assert trust < names.index("Bump")
    script = steps[trust]["run"]
    assert "ci/amd-ca-bundle.pem" in script and "SSL_CERT_FILE" in script
