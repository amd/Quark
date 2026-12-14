#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Check a Quark agent skill against the public catalog's mechanical rules.

This is the catalog contract, not this repository's older layered one: frontmatter
carries ``name`` and ``description`` only, and the entry ships ``SKILL.md``,
``skill-card.md``, and ``evals/evals.json``.

What it checks
--------------
1.  The three required files exist.
2.  ``name`` is lowercase-with-hyphens, <= 64 characters, matches the directory,
    and contains no forbidden substring.
3.  ``description`` is non-empty and <= 1024 characters.
4.  Frontmatter carries no key beyond ``name`` and ``description``.
5.  The body is <= 500 lines.
6.  Every relative markdown link resolves and none escapes the skill directory,
    which is what keeps a copied skill working.
7.  ``skill-card.md`` has non-empty Description, Owner, and License sections.
8.  ``evals/evals.json`` parses, uses only known fields, keeps expectation fields
    off non-triggering cases, and meets 3 triggering / 2 non-triggering / 2 with
    behavioral expectations.
9.  ``evals/`` holds ``evals.json`` and, when cases need them, the fixtures under
    ``files/`` and the checks in ``hooks.py``; nothing else.

What it cannot check: whether the prose is any good, whether the triggers route,
or whether the expectations are discriminating. Those need review and the graded
eval run.

Usage::

    python3 scripts/validate_skill.py skills/quark-foo
    python3 scripts/validate_skill.py skills/quark-*        # several at once

Exit status is 1 when any skill has a BLOCK finding, 0 otherwise.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
NAME_MAX_LENGTH = 64
DESCRIPTION_MAX_LENGTH = 1024
BODY_MAX_LINES = 500
FORBIDDEN_NAME_SUBSTRINGS = ("anthropic", "claude")

REQUIRED_FILES = ("SKILL.md", "skill-card.md", "evals/evals.json")
ALLOWED_FRONTMATTER = {"name", "description"}
REQUIRED_CARD_SECTIONS = ("Description", "Owner", "License")

# Mirrors the catalog dataset schema. Expectation fields are valid only when
# skill_should_trigger is true; a non-triggering case never runs.
CASE_REQUIRED = {"id", "prompt", "skill_should_trigger"}
CASE_SHARED_OPTIONAL = {"note"}
CASE_TRIGGERING_ONLY = {"expected_behavior", "unexpected_behavior", "logs_contain", "files_exist", "workspace"}
# What may sit in evals/: the dataset, the fixtures a case names as its
# ``workspace``, and the checks a dataset cannot express.
EVALS_DIR_ENTRIES = {"evals.json", "files", "hooks.py"}

FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
TOP_LEVEL_KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):", re.MULTILINE)
MARKDOWN_LINK = re.compile(r"\[[^\]]*\]\((?!https?:|mailto:|#)([^)]+)\)")
CARD_SECTION = re.compile(r"^##[ \t]+(.+?)[ \t]*$\n(.*?)(?=^##[ \t]|\Z)", re.MULTILINE | re.DOTALL)


class Report:
    """Findings for one skill. BLOCK fails the run; WARN is advisory."""

    def __init__(self, skill_dir: Path) -> None:
        self.skill_dir = skill_dir
        self.blocks: list[str] = []
        self.warns: list[str] = []

    def block(self, message: str) -> None:
        self.blocks.append(message)

    def warn(self, message: str) -> None:
        self.warns.append(message)

    def render(self) -> str:
        lines = [f"validate_skill: {self.skill_dir}"]
        lines.extend(f"  BLOCK: {item}" for item in self.blocks)
        lines.extend(f"  WARN:  {item}" for item in self.warns)
        if not self.blocks and not self.warns:
            lines.append("  ok")
        return "\n".join(lines)


def check_frontmatter(skill_dir: Path, text: str, report: Report) -> str:
    match = FRONTMATTER.match(text)
    if match is None:
        report.block("SKILL.md has no YAML frontmatter block")
        return text

    block = match.group(1)
    keys = set(TOP_LEVEL_KEY.findall(block))
    for extra in sorted(keys - ALLOWED_FRONTMATTER):
        report.block(f"frontmatter carries {extra!r}; the catalog reads name and description only")
    for missing in sorted(ALLOWED_FRONTMATTER - keys):
        report.block(f"frontmatter is missing {missing!r}")

    name_match = re.search(r"^name:[ \t]*(\S+)[ \t]*$", block, re.MULTILINE)
    if name_match is None:
        report.block("frontmatter name is missing or not a plain scalar")
    else:
        name = name_match.group(1)
        if name != skill_dir.name:
            report.block(f"name {name!r} does not match directory {skill_dir.name!r}")
        if not NAME_PATTERN.fullmatch(name):
            report.block(f"name {name!r} is not lowercase-with-hyphens")
        if len(name) > NAME_MAX_LENGTH:
            report.block(f"name is {len(name)} characters; the limit is {NAME_MAX_LENGTH}")
        for forbidden in FORBIDDEN_NAME_SUBSTRINGS:
            if forbidden in name:
                report.block(f"name contains the forbidden substring {forbidden!r}")

    if "description:" in block:
        description = " ".join(block.split("description:", 1)[1].split())
        if not description:
            report.block("description is empty")
        elif len(description) > DESCRIPTION_MAX_LENGTH:
            report.block(f"description is {len(description)} characters; the limit is {DESCRIPTION_MAX_LENGTH}")
        elif not re.search(r"\b(use|trigger|triggers|when)\b", description, re.IGNORECASE):
            report.warn("description states what but maybe not when; add explicit trigger phrases")

    return text[match.end() :]


def check_body(skill_dir: Path, body: str, report: Report) -> None:
    line_count = len(body.rstrip().splitlines())
    if line_count > BODY_MAX_LINES:
        report.block(f"body is {line_count} lines; the limit is {BODY_MAX_LINES}. Move material into references/")


def check_links(skill_dir: Path, report: Report) -> None:
    skill_root = skill_dir.resolve()
    for markdown in sorted(skill_dir.rglob("*.md")):
        for target in MARKDOWN_LINK.findall(markdown.read_text(encoding="utf-8")):
            relative = target.split("#", 1)[0]
            if not relative:
                continue
            # `..` is fine as long as it stays inside the skill, e.g. a file under
            # references/ linking ../scripts/. What matters is where it lands.
            resolved = (markdown.parent / relative).resolve()
            if not resolved.is_relative_to(skill_root):
                report.block(f"{markdown.relative_to(skill_dir)}: link escapes the skill directory: {target}")
            elif not resolved.exists():
                report.block(f"{markdown.relative_to(skill_dir)}: dead link: {target}")


def check_card(skill_dir: Path, report: Report) -> None:
    card = skill_dir / "skill-card.md"
    if not card.is_file():
        return
    sections = {name.strip(): body.strip() for name, body in CARD_SECTION.findall(card.read_text(encoding="utf-8"))}
    for required in REQUIRED_CARD_SECTIONS:
        if not sections.get(required):
            report.block(f"skill-card.md is missing a non-empty '{required}' section")


def check_evals(skill_dir: Path, report: Report) -> None:
    evals_dir = skill_dir / "evals"
    dataset_path = evals_dir / "evals.json"
    if not dataset_path.is_file():
        return

    stray = sorted(path.name for path in evals_dir.iterdir() if path.name not in EVALS_DIR_ENTRIES)
    if stray:
        report.warn(f"evals/ also holds {', '.join(stray)}; keep only evals.json, files/, and hooks.py there")

    try:
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        report.block(f"evals/evals.json does not parse: {error}")
        return

    if not isinstance(dataset, dict) or "evaluations" not in dataset:
        report.block("evals/evals.json must be an object with an 'evaluations' array")
        return
    for extra in sorted(set(dataset) - {"comment", "evaluations"}):
        report.block(f"evals/evals.json has an unknown top-level key: {extra!r}")

    triggering: list[dict[str, Any]] = []
    non_triggering: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for index, case in enumerate(dataset["evaluations"]):
        label = case.get("id", f"#{index}")
        for missing in sorted(CASE_REQUIRED - set(case)):
            report.block(f"eval {label}: missing required field {missing!r}")
        if not isinstance(case.get("skill_should_trigger"), bool):
            report.block(f"eval {label}: skill_should_trigger must be a boolean")
            continue
        if label in seen_ids:
            report.block(f"eval {label}: duplicate id (ids must be unique across the whole repo)")
        seen_ids.add(label)

        allowed = CASE_REQUIRED | CASE_SHARED_OPTIONAL
        if case["skill_should_trigger"]:
            allowed |= CASE_TRIGGERING_ONLY
            triggering.append(case)
        else:
            non_triggering.append(case)
        for extra in sorted(set(case) - allowed):
            where = "a triggering" if case["skill_should_trigger"] else "a non-triggering"
            report.block(f"eval {label}: {extra!r} is not a known field on {where} case")

        workspace = case.get("workspace")
        if workspace and not (skill_dir / workspace).is_dir():
            report.block(f"eval {label}: workspace does not exist: {workspace}")
        if "TODO" in case.get("prompt", ""):
            report.warn(f"eval {label}: prompt is still a scaffold placeholder")

    behavioral = [c for c in triggering if "expected_behavior" in c or "unexpected_behavior" in c]
    if len(triggering) < 3:
        report.block(f"{len(triggering)} triggering evaluations; the catalog requires at least 3")
    if len(non_triggering) < 2:
        report.block(f"{len(non_triggering)} non-triggering evaluations; the catalog requires at least 2")
    if len(behavioral) < 2:
        report.block(f"{len(behavioral)} evaluations grade behavior; this repo requires at least 2")


def validate(skill_dir: Path) -> Report:
    report = Report(skill_dir)
    if not skill_dir.is_dir():
        report.block("not a directory")
        return report

    for required in REQUIRED_FILES:
        if not (skill_dir / required).is_file():
            report.block(f"missing required file: {required}")

    skill_md = skill_dir / "SKILL.md"
    if skill_md.is_file():
        text = skill_md.read_text(encoding="utf-8")
        body = check_frontmatter(skill_dir, text, report)
        check_body(skill_dir, body, report)

    check_links(skill_dir, report)
    check_card(skill_dir, report)
    check_evals(skill_dir, report)
    return report


def main(argv: list[str] | None = None) -> int:
    paths = [Path(arg) for arg in (argv if argv is not None else sys.argv[1:])]
    if not paths:
        print(__doc__)
        return 2

    failed = False
    for path in paths:
        report = validate(path)
        print(report.render())
        failed = failed or bool(report.blocks)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
