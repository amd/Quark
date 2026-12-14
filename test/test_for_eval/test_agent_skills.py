# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The agent skills under skills/: each has the files it needs, its discovery adapters match it, and it
links nothing outside its own directory."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SKILLS = sorted(path.parent for path in (ROOT / "skills").glob("quark-eval-*/SKILL.md"))


def _frontmatter(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{path} has no frontmatter"
    return yaml.safe_load(text.split("---\n", 2)[1])


def test_skills_exist() -> None:
    assert {skill.name for skill in SKILLS} >= {
        "quark-eval-design-review",
        "quark-eval-pr-review",
        "quark-eval-dev-guidelines",
    }


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.name)
def test_skill_has_its_files_and_its_name(skill: Path) -> None:
    for name in ("SKILL.md", "skill-card.md", "evals/evals.json"):
        assert (skill / name).is_file(), f"skills/{skill.name} has no {name}"
    frontmatter = _frontmatter(skill / "SKILL.md")
    assert set(frontmatter) == {"name", "description"}
    assert frontmatter["name"] == skill.name
    card = (skill / "skill-card.md").read_text(encoding="utf-8")
    for section in ("## Description", "## Owner", "## License"):
        assert section in card, f"skills/{skill.name}/skill-card.md has no {section}"
    evals = json.loads((skill / "evals" / "evals.json").read_text(encoding="utf-8"))
    triggers = {case["skill_should_trigger"] for case in evals["evaluations"]}
    assert triggers == {True, False}, "give examples it handles and near misses it leaves alone"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.name)
def test_discovery_adapters_match_the_skill(skill: Path) -> None:
    canonical = _frontmatter(skill / "SKILL.md")
    expected = {"name": canonical["name"], "description": canonical["description"].strip()}
    for adapters in (".claude/skills", ".agents/skills"):
        adapter = ROOT / adapters / skill.name / "SKILL.md"
        assert adapter.is_file(), f"missing discovery adapter {adapter.relative_to(ROOT).as_posix()}"
        found = _frontmatter(adapter)
        found["description"] = found.get("description", "").strip()
        assert found == expected, (
            f"{adapter.relative_to(ROOT).as_posix()} does not match skills/{skill.name}/SKILL.md; "
            "copy its name and description into the adapter"
        )
        assert f"(../../../skills/{skill.name}/SKILL.md)" in adapter.read_text(encoding="utf-8")


def test_every_adapter_has_a_skill() -> None:
    for adapters in (".claude/skills", ".agents/skills"):
        for adapter in (ROOT / adapters).glob("*/SKILL.md"):
            assert (ROOT / "skills" / adapter.parent.name / "SKILL.md").is_file(), f"{adapter} forwards to nothing"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.name)
def test_skill_links_stay_inside_it(skill: Path) -> None:
    """A skill reads its own files at runtime; another skill it relies on is named, not linked."""
    escaping = []
    for markdown in skill.glob("**/*.md"):
        for target in re.findall(r"\[[^\]]*\]\((?!https?:|mailto:|#)([^)]+)\)", markdown.read_text(encoding="utf-8")):
            relative = target.split("#", 1)[0]
            if not (markdown.parent / relative).is_file():
                escaping.append(f"{markdown.relative_to(skill).as_posix()} -> {target} (missing)")
            elif not (markdown.parent / relative).resolve().is_relative_to(skill.resolve()):
                escaping.append(f"{markdown.relative_to(skill).as_posix()} -> {target} (outside the skill)")
    assert not escaping


def test_skills_named_by_other_skills_exist() -> None:
    names = {skill.name for skill in SKILLS}
    for skill in SKILLS:
        for markdown in skill.glob("**/*.md"):
            for named in re.findall(r"`(quark-eval-[a-z-]+)` skill", markdown.read_text(encoding="utf-8")):
                assert named in names, f"skills/{skill.name} names a skill that does not exist: {named}"


ANCHORED = [skill for skill in SKILLS if (skill / "references" / "anchors.json").is_file()]


def _anchors(key: str) -> list[tuple[str, dict]]:
    """Every skill's anchors of one kind, as (skill name, anchor)."""
    return [
        (skill.name, anchor)
        for skill in ANCHORED
        for anchor in json.loads((skill / "references" / "anchors.json").read_text(encoding="utf-8")).get(key, [])
    ]


def test_the_review_skills_have_anchors() -> None:
    assert {skill.name for skill in ANCHORED} >= {"quark-eval-design-review", "quark-eval-pr-review"}


@pytest.mark.parametrize(("skill", "anchor"), _anchors("files"), ids=lambda v: v if isinstance(v, str) else v["role"])
def test_skill_file_anchors_resolve(skill: str, anchor: dict) -> None:
    """Everything a skill relies on is where its anchors say. A PR that moves or renames one updates
    skills/<skill>/references/anchors.json (and the skill's text) in the same PR."""
    path = ROOT / anchor["path"]
    hint = f"; update skills/{skill}/references/anchors.json and the skill in this PR"
    assert path.exists(), f"the {skill} skill's {anchor['role']} is not at {anchor['path']}{hint}"
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8")
    headings = {m.group(1).strip() for m in re.finditer(r"^#+\s+(.+?)\s*$", text, re.MULTILINE)}
    for heading in anchor.get("headings", []):
        assert heading in headings, f"{anchor['path']} has no heading {heading!r} ({anchor['role']}){hint}"
    for needle in anchor.get("contains", []):
        assert needle in text, f"{anchor['path']} no longer contains {needle!r} ({anchor['role']}){hint}"


@pytest.mark.parametrize(
    ("skill", "anchor"), _anchors("identifiers"), ids=lambda v: v if isinstance(v, str) else v["name"]
)
def test_skill_identifier_anchors_resolve(skill: str, anchor: dict) -> None:
    pattern = re.compile(anchor["pattern"])
    found = any(
        pattern.search(source.read_text(encoding="utf-8")) for source in (ROOT / "src" / "quark_eval").rglob("*.py")
    )
    assert found, (
        f"the {skill} skill relies on {anchor['name']}, which src/quark_eval no longer has; "
        f"update skills/{skill}/references/anchors.json and the skill in this PR"
    )
