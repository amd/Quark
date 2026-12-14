# Public catalog requirements

What a Quark skill must satisfy to be accepted into the public catalog at
`github.com/amd/skills`. Every rule here is mechanically checked by
[`../scripts/validate_skill.py`](../scripts/validate_skill.py) except where noted.

New skills reach the catalog only as **federated** submissions: the skill is authored in this
repository, the catalog vendors a mirror nightly, and this repository stays the source of truth.
The `amd/Quark` source is tracked at `branch: "release/*"`, so a catalog-bound skill is not
importable until it lands on a release branch.

## Required files

Three files, in the skill's own directory. A skill missing any of them is rejected.

```text
skills/<skill-name>/
├── SKILL.md          # frontmatter + instructions
├── skill-card.md     # governance card
└── evals/evals.json  # routing + behavior dataset
```

In this repository `evals/` holds `evals.json` and, only when a case needs them, fixtures under
`evals/files/<name>/` and deterministic checks in `evals/hooks.py`.

## SKILL.md

| Field | Rule |
|---|---|
| `name` | lowercase-with-hyphens, ≤ 64 chars, matches the directory name, unique across the catalog, no `anthropic` or `claude` substring |
| `description` | third person, states **what** the skill does and **when** to use it with concrete trigger phrases, ≤ 1024 characters |
| body | ≤ 500 lines; overflow moves to sibling files under `references/`, linked **one level deep** |

`name` and `description` are the only frontmatter fields the catalog reads. Carry just those two
and record repository paths under a `## Provenance` heading in the body — `layer`,
`primary_artifact`, and `source_knowledge` are this repository's older internal metadata and mean
nothing in the catalog.

Also required, and judged by a reviewer rather than a script: prerequisites stated explicitly
(package version ranges, accelerator and ROCm or CUDA version, container image, footgun
environment variables); one opinionated default per decision; forward slashes in every path; no
dead links and no unresolved anchors.

## skill-card.md

Three `##` sections, each with non-empty body text. Keep Description to **one sentence** naming
the outcome, not the mechanics.

```markdown
# Skill Card

## Description

<one sentence: what the skill does, for whom>

## Owner

AMD

## License

MIT
```

Good: *"Diagnose why ROCm, PyTorch, or llama.cpp isn't working on an AMD GPU and propose the next
step."* Bad: *"Runs a series of Python scripts that parse logs and apply regex rules."*

## evals/evals.json

```json
{
  "evaluations": [
    {
      "id": "quark-foo-happy-path",
      "skill_should_trigger": true,
      "note": "Why this case exists. JSON has no comments; this is the sanctioned place.",
      "prompt": "A realistic user request, phrased the way a user would phrase it.",
      "expected_behavior": ["A step the agent must take, in plain language."],
      "unexpected_behavior": ["The mistake this skill exists to prevent."]
    },
    {
      "id": "quark-foo-no-trigger-neighbour",
      "skill_should_trigger": false,
      "note": "Close enough to be tempting, wrong enough that firing would be a bug.",
      "prompt": "A near miss that belongs to a different skill."
    }
  ]
}
```

Coverage, counted over `evals.json` alone:

| | Minimum |
|---|---|
| `skill_should_trigger: true` | **3** |
| `skill_should_trigger: false` | **2** |
| `true` cases carrying `expected_behavior` / `unexpected_behavior` | **2** |

The catalog's own schema requires only 1 behavioral case; the program's acceptance criteria
require 2. Write 2.

Fields — the schema sets `additionalProperties: false`, so a typo'd or invented key is a hard
error, not a silently dropped expectation:

| Scope | Allowed |
|---|---|
| Required on every case | `id`, `prompt`, `skill_should_trigger` |
| Any case | `note` (ignored by the runner) |
| **`true` cases only** | `expected_behavior`, `unexpected_behavior` (LLM judge), `logs_contain` (substring), `files_exist` (filesystem), `workspace` |

A `false` case carries only `id`, `prompt`, `skill_should_trigger`, and optionally `note`; the
expectation fields are rejected there rather than ignored. The top level accepts `comment` and
`evaluations` and nothing else.

### Rules that are easy to miss

- **No case may name a skill.** The containing folder decides which skill `skill_should_trigger`
  refers to. There is no `expected_skill` field, and naming a sibling skill in a prompt or note is
  a review finding.
- **`id` must be unique across the whole repository**, because routing pools every skill's cases
  into one run. Prefix ids with the skill name.
- **A prompt that references a file must stage it** via `workspace` (conventionally
  `evals/files/<name>`) or link a real URL. The routing workspace holds nothing but the skills
  tree. This repository prefers prompts that need no fixture at all.
- **Expectations must be satisfiable.** A prompt alone grades routing only; adding expectations
  makes the case run end to end. An expectation whose precondition cannot be met — asserting an
  artifact for a file the agent was never given — fails the behavioral leg. With no fixture
  staged, grade the method, the ordering, and the guard rails instead, and add "does not fabricate
  results for a file it could not read" as `unexpected_behavior`.
- **`logs_contain` must never assert the skill's own name.** Triggering is already graded.

## Do not touch

Never edit `.claude-plugin/marketplace.json`, `.cursor-plugin/marketplace.json`, or
`.agents/plugins/marketplace.json` in a submission, and never run `publish.sh`. Which skills ship
in the published bundle is decided separately, after merge — a skill can live in the catalog
unpublished.

## Discovery adapters

A public skill in this repository also needs two adapter files that forward to the canonical
entry:

```text
.claude/skills/<skill-name>/SKILL.md
.agents/skills/<skill-name>/SKILL.md
```

Each repeats only the canonical `name` and `description`, then links to
`../../../skills/<skill-name>/SKILL.md`. Never copy the instruction body into an adapter.

## Before calling a skill done

- [ ] `SKILL.md`, `skill-card.md`, and `evals/evals.json` all present
- [ ] `name` matches the directory, lowercase-with-hyphens, ≤ 64 chars, no forbidden substring
- [ ] `description` ≤ 1024 chars, third person, with trigger phrases
- [ ] Body ≤ 500 lines; references one level deep; no dead links
- [ ] `skill-card.md` has non-empty Description, Owner, and License
- [ ] `evals.json`: ≥ 3 true, ≥ 2 false, ≥ 2 with behavioral expectations
- [ ] Eval ids unique repo-wide; no case names a skill; every `workspace` path exists
- [ ] Both discovery adapters present
- [ ] `python3 skills/quark-skill-creator/scripts/validate_skill.py skills/<name>` reports no BLOCK
