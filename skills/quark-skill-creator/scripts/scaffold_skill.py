#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Scaffold a self-contained Quark agent skill that satisfies the public catalog.

Writes the three files the catalog requires into ``skills/<name>/``:

* ``SKILL.md``          -- ``name`` + ``description`` frontmatter and a TODO body
* ``skill-card.md``     -- the governance card, with its three required sections
* ``evals/evals.json``  -- a dataset skeleton that already clears the coverage bar

The scaffold guarantees *structural* conformance only. Every ``TODO:`` is authored
content the skill writer must replace, and the eval prompts in particular are
placeholders: a dataset of unedited placeholders passes the counts and fails review.

Usage::

    python3 scripts/scaffold_skill.py --name quark-foo --description "..."
    python3 scripts/scaffold_skill.py --name quark-foo --description "..." \\
        --references quant-plan troubleshooting --with-scripts --force
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SKILLS_ROOT = REPO_ROOT / "skills"

# Catalog rules this scaffold must not violate on the way out.
NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
NAME_MAX_LENGTH = 64
DESCRIPTION_MAX_LENGTH = 1024
FORBIDDEN_NAME_SUBSTRINGS = ("anthropic", "claude")

SKILL_TEMPLATE = """---
name: {name}
description: >
{description}
---

# {title}

## Purpose

TODO: one paragraph on what this skill produces and why it exists as its own
skill. State what it deliberately does *not* do.

## Prerequisites

TODO: what must already be true -- packages and version ranges, accelerator and
ROCm or CUDA version, container image, environment variables that silently change
behaviour. Give the read-only command that confirms each one.

## Inputs

- **Required**: TODO
- **Optional**: TODO

Do not require pre-existing workflow artifacts. Ask for what is missing.

## Outputs

TODO: name each artifact and where it is written. Write into the user's working
directory -- never into an installed package, a source checkout, or `examples/`.

## Interaction Flow

TODO: the ordered steps. Put a confirmation checkpoint before anything expensive,
mutating, or destructive, and say what the user is shown before approving.

## Rules

- TODO: the guard rails. Prefer rules that name the specific mistake this skill
  exists to prevent.

## Recovery

| Failure | Action |
|---------|--------|
| TODO | TODO |
"""

CARD_TEMPLATE = """# Skill Card

## Description

TODO: one sentence naming the outcome for the user, not the mechanics.

## Owner

AMD

## License

MIT
"""


def _eval_case(skill: str, slug: str, note: str, trigger: bool, behavioral: bool) -> dict[str, object]:
    case: dict[str, object] = {
        "id": f"{skill}-{slug}",
        "skill_should_trigger": trigger,
        "note": note,
        "prompt": "TODO: a realistic request, phrased the way a user would phrase it.",
    }
    if behavioral:
        case["expected_behavior"] = ["TODO: a step the agent must take, in plain language."]
        case["unexpected_behavior"] = ["TODO: the mistake this skill exists to prevent."]
    return case


def build_dataset(skill: str) -> dict[str, object]:
    """Return a dataset skeleton meeting the 3 / 2 / 2 coverage bar."""
    return {
        "comment": f"TODO: why these cases, for {skill}. Delete this line once the dataset is real.",
        "evaluations": [
            _eval_case(skill, "primary-flow", "TODO: the core use.", True, True),
            _eval_case(skill, "guard-rail", "TODO: the case that pins a guard rail.", True, True),
            _eval_case(skill, "plain-request", "TODO: the plainest phrasing.", True, False),
            _eval_case(skill, "no-trigger-neighbour", "TODO: a tempting near miss owned elsewhere.", False, False),
            _eval_case(skill, "no-trigger-out-of-scope", "TODO: adjacent but out of scope.", False, False),
        ],
    }


def validate_name(name: str) -> None:
    if not NAME_PATTERN.fullmatch(name):
        raise SystemExit(f"error: name must be lowercase-with-hyphens: {name!r}")
    if len(name) > NAME_MAX_LENGTH:
        raise SystemExit(f"error: name exceeds {NAME_MAX_LENGTH} characters: {name!r}")
    for forbidden in FORBIDDEN_NAME_SUBSTRINGS:
        if forbidden in name:
            raise SystemExit(f"error: name may not contain {forbidden!r}: {name!r}")


def wrap_description(description: str) -> str:
    """Fold a description into the indented YAML block the frontmatter uses."""
    collapsed = " ".join(description.split())
    if not collapsed:
        raise SystemExit("error: description is empty")
    if len(collapsed) > DESCRIPTION_MAX_LENGTH:
        raise SystemExit(f"error: description is {len(collapsed)} characters; the limit is {DESCRIPTION_MAX_LENGTH}")

    lines: list[str] = []
    current = "  "
    for word in collapsed.split(" "):
        candidate = f"{current}{word}" if current == "  " else f"{current} {word}"
        if len(candidate) > 100 and current != "  ":
            lines.append(current)
            current = f"  {word}"
        else:
            current = candidate
    lines.append(current)
    return "\n".join(lines)


def title_for(name: str) -> str:
    words = name.split("-")
    return " ".join(word.upper() if word in {"onnx", "ptq", "llm"} else word.capitalize() for word in words)


def scaffold(args: argparse.Namespace) -> Path:
    validate_name(args.name)
    destination: Path = SKILLS_ROOT / args.name

    if destination.exists() and not args.force:
        existing = sorted(path.name for path in destination.iterdir())
        raise SystemExit(
            f"error: {destination} already exists (holds: {', '.join(existing) or 'nothing'}).\nRe-run with --force to overwrite."
        )

    (destination / "evals").mkdir(parents=True, exist_ok=True)
    (destination / "SKILL.md").write_text(
        SKILL_TEMPLATE.format(
            name=args.name,
            description=wrap_description(args.description),
            title=title_for(args.name),
        ),
        encoding="utf-8",
    )
    (destination / "skill-card.md").write_text(CARD_TEMPLATE, encoding="utf-8")
    (destination / "evals" / "evals.json").write_text(
        json.dumps(build_dataset(args.name), indent=2) + "\n", encoding="utf-8"
    )

    for reference in args.references:
        path = destination / "references" / f"{reference}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {reference.replace('-', ' ').capitalize()}\n\nTODO\n", encoding="utf-8")

    if args.with_scripts:
        (destination / "scripts").mkdir(exist_ok=True)

    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="skill name, lowercase-with-hyphens, matches the directory")
    parser.add_argument("--description", required=True, help="what the skill does and when to use it, with triggers")
    parser.add_argument("--references", nargs="*", default=[], help="reference file stems to stub under references/")
    parser.add_argument("--with-scripts", action="store_true", help="also create an empty scripts/ directory")
    parser.add_argument("--force", action="store_true", help="overwrite an existing skill directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    destination = scaffold(args)
    print(f"scaffolded {destination.relative_to(REPO_ROOT)}")
    print("  SKILL.md, skill-card.md, evals/evals.json")
    print("Next: replace every TODO, then run scripts/validate_skill.py on the directory.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
