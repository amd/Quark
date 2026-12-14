# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The "Bump pull request review" workflow: a bump pull request is approved by someone other than
whoever requested it, on whichever commit.

The check's own script runs here, with a ``gh`` that answers from a file.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
HEAD, OLD = "h" * 40, "o" * 40
BRANCH = "user/requester_amdeng/QUARK-7-bump-lmeval"

needs_tools = pytest.mark.skipif(
    not (shutil.which("bash") and shutil.which("jq") and shutil.which("awk")) or os.name == "nt",
    reason="runs the step with bash, jq and awk",
)


def _workflow() -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / "bump-pin-review.yml").read_text(encoding="utf-8"))


def _review(user: str, state: str, commit: str = HEAD) -> dict:
    return {"user": {"login": user}, "state": state, "commit_id": commit}


def _check(
    tmp_path: Path, reviews: list[dict], branch: str = BRANCH, permissions: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the step's script against ``reviews`` and the users' ``permissions`` (write unless said
    otherwise; ``none`` when the lookup fails); ``gh api`` answers from them."""
    (step,) = [s for s in _workflow()["jobs"]["approved"]["steps"] if "run" in s]
    (tmp_path / "reviews.json").write_text(json.dumps(reviews), encoding="utf-8")
    (tmp_path / "permissions.json").write_text(json.dumps(permissions or {}), encoding="utf-8")
    gh = tmp_path / "bin" / "gh"
    gh.parent.mkdir()
    gh.write_text(
        "#!/usr/bin/env bash\n"
        'for arg in "$@"; do case "$arg" in repos/*/collaborators/*/permission) path="$arg";; esac; done\n'
        'while [ $# -gt 0 ]; do case "$1" in --jq) expr="$2"; shift 2;; *) shift;; esac; done\n'
        'if [ -n "${path:-}" ]; then\n'
        '  user="$(basename "$(dirname "$path")")"\n'
        f'  jq -r --arg u "$user" \'.[$u] // "write"\' {tmp_path / "permissions.json"} | grep -v "^error$" || exit 1\n'
        "  exit 0\n"
        "fi\n"
        f'jq -r "$expr" {tmp_path / "reviews.json"}\n',
        encoding="utf-8",
    )
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    env = {
        "PATH": f"{gh.parent}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_REPOSITORY": "org/repo",
        "HEAD_REF": branch,
        "PR": "1",
    }
    return subprocess.run(["bash", "-c", step["run"]], env=env, capture_output=True, text=True)


@needs_tools
def test_an_approval_by_someone_else_passes(tmp_path):
    done = _check(tmp_path, [_review("Reviewer", "APPROVED")])
    assert done.returncode == 0, done.stdout + done.stderr
    assert "approved by: reviewer" in done.stdout


@needs_tools
def test_the_requester_approving_alone_does_not_pass_whatever_the_case(tmp_path):
    done = _check(tmp_path, [_review("Requester_AMDENG", "APPROVED")])
    assert done.returncode == 1 and "No approval from anyone with write access but @requester_amdeng" in done.stdout


@needs_tools
def test_an_approval_of_an_earlier_commit_counts(tmp_path):
    # Whether an approval must be of the latest push is branch protection's setting.
    done = _check(tmp_path, [_review("reviewer", "APPROVED", OLD)])
    assert done.returncode == 0, done.stdout + done.stderr


@needs_tools
@pytest.mark.parametrize("later", ["CHANGES_REQUESTED", "DISMISSED"])
def test_a_later_decision_replaces_the_approval(tmp_path, later):
    done = _check(tmp_path, [_review("reviewer", "APPROVED"), _review("reviewer", later)])
    assert done.returncode == 1


@needs_tools
def test_a_later_comment_does_not(tmp_path):
    assert _check(tmp_path, [_review("reviewer", "APPROVED"), _review("reviewer", "COMMENTED")]).returncode == 0


@needs_tools
def test_one_reviewers_dismissal_leaves_another_reviewers_approval(tmp_path):
    reviews = [_review("a", "APPROVED"), _review("b", "APPROVED"), _review("a", "DISMISSED")]
    done = _check(tmp_path, reviews)
    assert done.returncode == 0 and "by: b" in done.stdout


@needs_tools
@pytest.mark.parametrize("permission", ["read", "none", "triage", "error"])
def test_an_approval_from_someone_without_write_access_does_not_count(tmp_path, permission):
    # Branch protection ignores it, so counting it would let the requester's own approval be enough.
    reviews = [_review("requester_amdeng", "APPROVED"), _review("outsider", "APPROVED")]
    done = _check(tmp_path, reviews, permissions={"outsider": permission})
    assert done.returncode == 1 and "write access" in done.stdout


@needs_tools
def test_a_failed_permission_lookup_says_so_and_counts_as_none(tmp_path):
    reviews = [_review("outsider", "APPROVED")]
    done = _check(tmp_path, reviews, permissions={"outsider": "error"})
    assert done.returncode == 1 and "::warning::could not read the permission of outsider" in done.stdout


@needs_tools
def test_an_admin_or_writer_counts_whatever_the_others_do(tmp_path):
    reviews = [_review("outsider", "APPROVED"), _review("maintainer", "APPROVED")]
    done = _check(tmp_path, reviews, permissions={"outsider": "read", "maintainer": "admin"})
    assert done.returncode == 0 and "by: maintainer" in done.stdout


@needs_tools
def test_a_bot_is_not_a_reviewer(tmp_path):
    assert _check(tmp_path, [_review("copilot[bot]", "APPROVED")]).returncode == 1


@needs_tools
def test_no_reviews_does_not_pass(tmp_path):
    assert _check(tmp_path, []).returncode == 1


@needs_tools
@pytest.mark.parametrize(
    "branch",
    ["user/x/QUARK-7-bump-", "user/x/QUARK-7-bump-lmeval/extra", "user/x/other-bump-lmeval", "user/-/QUARK-7-bump-a"],
)
def test_a_branch_the_workflow_does_not_make_fails_instead_of_skipping(tmp_path, branch):
    # The job's `if` lets a bot's pull request from user/*-bump-* branches in; it must be one the
    # bump workflow makes.
    done = _check(tmp_path, [_review("reviewer", "APPROVED")], branch)
    assert done.returncode == 1 and "is not a branch the Bump a backend pin workflow makes" in done.stdout


def test_the_check_reads_reviews_and_runs_nothing_from_the_pull_request():
    workflow = _workflow()
    job = workflow["jobs"]["approved"]
    # No checkout, and no action but install-gh: the scale set has no gh, and the action reads
    # nothing from the workspace.
    assert [step["uses"] for step in job["steps"] if "uses" in step] == ["AMD-NeuralOpt/devops/actions/install-gh@main"]
    assert workflow["permissions"] == {"pull-requests": "read"}
    # PyYAML reads the `on:` key as True: main's workflow for the pull request, reviews as they happen.
    triggers = workflow[True]
    assert set(triggers) == {"pull_request_target", "pull_request_review"}
    assert "synchronize" in triggers["pull_request_target"]["types"]
    assert set(triggers["pull_request_review"]["types"]) == {"submitted", "dismissed"}


def test_only_the_apps_bump_pull_requests_are_held_to_it():
    condition = " ".join(str(_workflow()["jobs"]["approved"]["if"]).split())
    for part in (
        "head.repo.full_name == github.repository",
        "user.type == 'Bot'",
        "startsWith(github.event.pull_request.head.ref, 'user/')",
        "contains(github.event.pull_request.head.ref, '-bump-')",
    ):
        assert part in condition, part


def test_the_check_is_named_as_the_bump_workflow_and_the_docs_say():
    name = _workflow()["jobs"]["approved"]["name"]
    assert name == "Bump pull request approved by someone else"
    assert name in (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")


def test_the_bump_workflow_makes_the_branch_the_check_reads():
    steps = yaml.safe_load((ROOT / ".github" / "workflows" / "bump-pin.yml").read_text(encoding="utf-8"))["jobs"][
        "publish"
    ]["steps"]
    runs = "\n".join(step.get("run", "") for step in steps)
    assert 'branch="user/${GITHUB_ACTOR}/${JIRA}-bump-${BACKEND}"' in runs


def test_the_e2e_jobs_of_a_bump_pull_request_get_no_token():
    text = (ROOT / ".github" / "workflows" / "e2e-weekly.yml").read_text(encoding="utf-8")
    guard = (
        "!(startsWith(github.head_ref, 'user/') && contains(github.head_ref, '-bump-'))"
        " && secrets.HF_TOKEN_READONLY || ''"
    )
    # Every use, however many there are: one added unguarded is the failure this test is for.
    assert text.count("secrets.HF_TOKEN_READONLY") == text.count(guard) >= 3


def test_the_ci_jobs_that_run_what_a_pull_request_locks_reference_no_secret():
    # `upstream` builds each backend's venv from the lock a pull request changed, a bump's included,
    # and imports the evaluators: a secret in its scope, used or not, is one of their reach.
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))["jobs"]
    for name in ("upstream", "locks", "unit"):
        if name in jobs:
            assert "secrets." not in json.dumps(jobs[name]), name
    assert "secrets." in json.dumps(jobs["record-dependabot"])
    assert jobs["record-dependabot"]["if"] == "startsWith(github.head_ref, 'dependabot/')"
    # The test job waits for the Dependabot one, so it sees the pins that one pushed, and runs whatever
    # that one did: skipped, it would count as passing, and it must fail when the recording failed.
    assert jobs["upstream"]["needs"] == "record-dependabot"
    assert "failure" not in str(jobs["upstream"]["if"]) and "!cancelled()" in str(jobs["upstream"]["if"])
