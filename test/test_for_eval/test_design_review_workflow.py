# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The "/design-review" command: a maintainer's comment (or "Run workflow") checks one pull request's compliance
with the quark-eval design, once, through the org's reusable design review with quark-eval's own skill, against
the design docs as main has them and the design pages in Confluence; nothing reviews pushes on its own. Its
warning matches what the skill writes when it no longer fits the code. How the review runs (the read-only
agent, the one comment, the summary) is the devops workflow's, and tested there."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


WORKFLOWS = ROOT / ".github" / "workflows"
HANDLER = WORKFLOWS / "__design_review_command.yml"


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _on(doc: dict[str, Any]) -> dict[str, Any]:
    return doc.get("on", doc.get(True))  # YAML reads a bare `on:` key as True


def _job(name: str = "review") -> dict[str, Any]:
    return _load(HANDLER)["jobs"][name]


def test_a_review_is_asked_for_never_automatic() -> None:
    """Only the /design-review dispatch or a manual run starts a review: no workflow reviews pushes."""
    assert set(_on(_load(HANDLER))) == {"repository_dispatch", "workflow_dispatch"}
    assert _on(_load(HANDLER))["repository_dispatch"]["types"] == ["design-review-command"]
    assert _job()["with"]["pr-number"] == "${{ github.event.client_payload.pull_request.number || inputs.pr }}"
    for reusable in ("devops/.github/workflows/design-review.yml", "devops/.github/workflows/design-review-batch.yml"):
        callers = [w.name for w in WORKFLOWS.glob("*.yml") if reusable in w.read_text(encoding="utf-8")]
        assert callers == [HANDLER.name]


def test_all_or_several_pull_requests_go_to_the_batch_review() -> None:
    """`/design-review all`, or "Run workflow" with `all` or a list: the batch; anything else: one review."""
    review, batch = _job("review"), _job("batch")
    assert batch["uses"] == "AMD-NeuralOpt/devops/.github/workflows/design-review-batch.yml@main"
    condition = batch["if"].removeprefix("${{ ").removesuffix(" }}")
    assert review["if"] == "${{ !(" + condition + ") }}"
    assert "slash_command.args.unnamed.arg1 == 'all'" in condition and "inputs.pr == 'all'" in condition
    assert batch["with"]["pr-numbers"] == "${{ inputs.pr || 'all' }}"
    # Both run the same review: every setting but the pull request(s) is the same.
    single = {k: v for k, v in review["with"].items() if k != "pr-number"}
    many = {k: v for k, v in batch["with"].items() if k not in ("pr-numbers", "max-parallel")}
    assert single == many and review["secrets"] == batch["secrets"] and review["permissions"] == batch["permissions"]


def test_the_review_reads_the_qlore_snapshot_and_can_be_measured_without_posting() -> None:
    job = _job()
    assert job["with"]["qlore-branch"] == "${{ vars.DESIGN_REVIEW_QLORE_BRANCH || 'qlore' }}"
    assert job["with"]["max-report-chars"] == "${{ vars.DESIGN_REVIEW_MAX_REPORT_CHARS || '15000' }}"
    assert _on(_load(HANDLER))["workflow_dispatch"]["inputs"]["post"]["default"] is True
    assert "inputs.post" in job["with"]["post"]


def test_the_comment_dispatcher_takes_design_review_for_writers() -> None:
    job = _load(WORKFLOWS / "__rebase_slash_command_dispatch.yml")["jobs"]["slashCommandDispatch"]
    assert job["uses"] == "AMD-NeuralOpt/devops/.github/workflows/rebase-slash-command.yml@main"
    assert job["with"]["commands"].split(",") == ["rebase", "design-review"]


def test_it_calls_the_reusable_design_review_with_the_skill() -> None:
    job = _job()
    # The org's reusable review at main: a branch or a fork would run code that is not the reviewed release.
    assert job["uses"] == "AMD-NeuralOpt/devops/.github/workflows/design-review.yml@main"
    assert (ROOT / job["with"]["skill"]).is_file()
    assert job["with"]["name"] == "quark-eval-design-review"
    # The rules come from the base branch (the devops default): the skill's own folder.
    assert "rules-from" not in job["with"] or job["with"]["rules-from"] == "base"
    assert "rules-paths" not in job["with"]
    assert job["secrets"] == {
        "LLM_API_KEY": "${{ secrets.QUARK_LLM_API_KEY }}",
        "ATLASSIAN_API_TOKEN": "${{ secrets.JIRA_API_TOKEN }}",
    }
    # Read-only Atlassian, bounded to quark-eval's design space and Jira project.
    assert (job["with"]["jira-projects"], job["with"]["confluence-spaces"]) == ("QUARK", "Q")
    assert job["with"]["atlassian-url"] == "${{ vars.JIRA_BASE_URL }}"
    assert job["with"]["atlassian-user"] == "${{ vars.JIRA_USER_EMAIL }}"
    assert job["permissions"] == {"contents": "read", "checks": "read", "pull-requests": "write"}


def test_the_design_is_the_docs_and_the_pages_the_skill_names() -> None:
    """The docs the handler hands over as the contract exist, and the design pages are the root page the skill
    names, in the Confluence space the agent may read."""
    job = _job()
    for path in job["with"]["design-paths"].split():
        assert (ROOT / path).exists(), f"design-paths names {path}, which the repository does not have"
    skill = (ROOT / job["with"]["skill"]).read_text(encoding="utf-8")
    (page,) = job["with"]["design-pages"].split()
    root = re.search(r"https://amd\.atlassian\.net/wiki/spaces/Q/pages/\d+", page)
    assert root and root.group(0) in skill
    assert f"/spaces/{job['with']['confluence-spaces']}/" in page


def test_the_warning_matches_what_the_skill_writes_when_it_is_stale() -> None:
    pattern = re.compile(_job()["with"]["warn-pattern"])
    skill = (ROOT / _job()["with"]["skill"]).read_text(encoding="utf-8")
    assert "`Skill compatibility: STALE`" in skill and "`Skill compatibility: OK`" in skill
    assert pattern.search("Skill compatibility: STALE\n- gone")
    assert pattern.search("**Skill compatibility: STALE**")
    assert not pattern.search("Skill compatibility: OK")


def test_every_setting_comes_from_a_documented_variable() -> None:
    """Each setting is a DESIGN_REVIEW_* repository variable, listed in the workflow's header."""
    header = HANDLER.read_text(encoding="utf-8").split("\nname:", 1)[0]
    settings = {key: value for key, value in _job()["with"].items() if "vars.DESIGN_REVIEW_" in str(value)}
    assert set(settings) == {
        "model",
        "fallback-model",
        "effort",
        "max-turns",
        "max-budget-usd",
        "agent-timeout-minutes",
        "claude-code-version",
        "runs-on",
        "inline-suggestions",
        "timeout-minutes",
        "qlore-branch",
        "max-report-chars",
        "models-by-class",
        "prompt-cache-ttl",
    }
    for value in settings.values():
        name = re.search(r"vars\.(DESIGN_REVIEW_[A-Z_]+)", value).group(1)
        assert name in header, f"{name} is not in the workflow's header"
