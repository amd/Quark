---
name: quark-skill-creator
description: >
  Author or restructure a Quark agent skill so it is self-contained and passes the public AMD
  Skills catalog requirements. Use when a maintainer says "create a new skill", "add a skill for
  X", "scaffold a skill", "draft a SKILL.md", "write evals for my skill", "why is my skill failing
  structural review", or when an existing skill needs a rewrite to match the catalog contract.
  Walks through capture, draft, scaffold, evals, validation, and review. Covers the two-field
  frontmatter, the governance card, the eval dataset schema, and the portability rules.
  Maintainer-facing authoring tool, not an end-user quantization step.
---

# Quark Skill Creator

## Purpose

Codify the authoring conventions so a new Quark skill is correct the first time and clears the
public catalog's structural review without a second pass. The rules live in several places — the
catalog's requirements, this repository's layout, and the ONNX-specific conventions — and reading
them all before every authoring task is slow and error-prone. This skill replays them in workflow
order and pairs the conversation with a scaffolder and a validator so structural conformance is
mechanical and the human effort goes into content.

This skill produces a skill directory. It does not quantize anything, register the skill with the
public catalog, or edit `.github/federation.json` — submission is a separate maintainer step.

## Prerequisites

- A writable checkout of this repository. The scaffolder writes into `skills/<name>/`.
- Python 3.11+ for the bundled scripts. They use only the standard library.

```bash
ls skills/ .claude/skills/   # confirm you are in a Quark checkout
```

If those paths do not exist, stop: this skill authors repository source and cannot run against an
installed package.

## Inputs

- **Required**: the skill name in `lowercase-with-hyphens`, a one-sentence statement of what it
  does, and the concrete phrases that should trigger it.
- **Optional**: reference files to stub, whether the skill needs executable helpers, and any prior
  conversation describing a workflow the maintainer wants captured as a skill.

If the maintainer brought a draft from earlier conversation, extract what you can from it and ask
only for the gaps.

## Outputs

A skill directory at `skills/<name>/` containing at least:

```text
skills/<name>/
├── SKILL.md          # two-field frontmatter + authored body
├── skill-card.md     # Description / Owner / License
└── evals/evals.json  # >= 3 triggering, >= 2 non-triggering, >= 2 behavioral
```

Plus the two discovery adapters at `.claude/skills/<name>/SKILL.md` and
`.agents/skills/<name>/SKILL.md`, each repeating only the canonical name and description and
linking to the canonical entry.

Optional, as the skill needs them: `references/*.md` one level deep, `references/contracts/*.json`
for artifacts the skill writes, and `scripts/` for executable helpers.

## Bundled resources

| Path | Use |
|---|---|
| [`references/catalog-requirements.md`](references/catalog-requirements.md) | The catalog contract: required files, frontmatter, card, eval schema, adapters. Read this first. |
| [`references/writing-patterns.md`](references/writing-patterns.md) | Template, examples, workflow, conditional, and feedback-loop patterns; length discipline. |
| [`references/onnx-skill-workflow.md`](references/onnx-skill-workflow.md) | Extra rules for a `quark-onnx-*` skill. Overrides the general guidance where they conflict. |
| [`references/reviewer-prompt.md`](references/reviewer-prompt.md) | Sub-agent prompt for the independent structural and contractual review. |
| [`scripts/scaffold_skill.py`](scripts/scaffold_skill.py) | Writes the three required files with every field pre-stubbed `TODO:`. |
| [`scripts/validate_skill.py`](scripts/validate_skill.py) | Checks a directory against the catalog's mechanical rules. |

## Interaction Flow

### Phase 1 — Capture intent

Pull what is already known from the conversation before asking. Then confirm:

1. What does this skill do, in one sentence?
2. When should it trigger? Collect concrete user phrasings, not abstractions.
3. What does it produce, and where does that land?
4. What is deliberately out of scope — which neighbouring skill owns the adjacent work?

Question 4 matters more than it looks: the non-triggering eval cases come straight out of it, and
a skill whose boundary is vague routes badly against its neighbours.

### Phase 2 — Research

Read [`references/catalog-requirements.md`](references/catalog-requirements.md), then at least one
comparable shipped skill. `quark-onnx-ptq` is the reference for a multi-step workflow with
artifacts and checkpoints; `quark-torch-shrink-model` for a small script-backed skill;
`quark-onnx-debug` for a diagnostic skill with no artifacts of its own.

For a `quark-onnx-*` skill, also read
[`references/onnx-skill-workflow.md`](references/onnx-skill-workflow.md) before drafting.

### Phase 3 — Plan, then confirm

Present the proposed name, the description draft, the section outline, and the exact file paths
**before writing anything**. Check the name does not collide with an existing entry
(`ls skills/`) and that the description carries real trigger phrases.

Get explicit approval before running the scaffolder — it writes files — and before any `--force`
overwrite.

### Phase 4 — Scaffold

```bash
python3 skills/quark-skill-creator/scripts/scaffold_skill.py \
  --name quark-foo \
  --description "What it does. Use when ... Trigger for ..." \
  [--references troubleshooting environment] \
  [--with-scripts] \
  [--force]
```

The scaffolder refuses a name that is not lowercase-with-hyphens, is over 64 characters, or
contains a forbidden substring, and it refuses to overwrite without `--force`. It guarantees
structural conformance, not content quality: every `TODO:` is authored content.

### Phase 5 — Write the body

Apply [`references/writing-patterns.md`](references/writing-patterns.md). Keep the body under 500
lines; move detail into `references/` one level deep rather than letting the body sprawl.

State prerequisites explicitly — package version ranges, accelerator and ROCm or CUDA version,
container image, and any environment variable that silently changes behaviour — and give the
read-only command that confirms each.

Treat version-dependent catalogs as version-dependent: probe presets, algorithms, and provider
names from the installed package rather than freezing a list into the body. A frozen list is the
single most common source of drift.

### Phase 6 — Write the evals

The dataset is not paperwork; it is how the skill proves it routes and behaves. Replace every
scaffolded placeholder.

- Write prompts the way a user would phrase them, with concrete model names, paths, and error
  messages. Never paraphrase the description — that measures string matching, not routing.
- Non-triggering cases are the near misses only this skill's owner knows to write: close enough
  to be tempting, wrong enough that firing would be a bug. Phase 1 question 4 is the source.
- At least two triggering cases must carry `expected_behavior` / `unexpected_behavior`. Grade the
  specific mistake the skill exists to prevent, not "produces correct output".
- Keep expectations satisfiable. With no fixture staged, grade the method, the ordering, and the
  guard rails rather than an artifact the agent was never given the inputs to produce.

The full field table and the rules that are easy to miss are in
[`references/catalog-requirements.md`](references/catalog-requirements.md).

### Phase 7 — Validate and review

Run the mechanical check first, fix every `BLOCK`, then get a second opinion:

```bash
python3 skills/quark-skill-creator/scripts/validate_skill.py skills/quark-foo
```

Then spawn a sub-agent with [`references/reviewer-prompt.md`](references/reviewer-prompt.md). It
reads the draft against the catalog contract and returns a structured report. Apply blocking
findings; weigh the rest.

The validator cannot judge whether the prose is good, whether the triggers actually route, or
whether the expectations discriminate. A clean validator run means the skill is well formed, not
that it is finished.

### Phase 8 — Hand off

Summarize what was created and state plainly what remains outside this skill's scope: adding the
entry to `.github/federation.json` in the catalog repository, and landing the work on a
`release/*` branch, since the importer tracks release branches rather than `main`.

Add the `.claude/skills` and `.agents/skills` discovery adapters, and document the skill where
`docs/source/agent_skills.rst` says ("Adding a skill"): its purpose and runtime requirements in
the PyTorch or ONNX user guide.

## Rules

- **Never write a skill that delegates its body.** A public entry owns its instructions. Only the
  skill directory is installed, so a link that escapes it points at nothing in the user's project.
- **Two frontmatter keys, always.** `name` and `description`. Repository paths go under a
  `## Provenance` heading in the body, labelled as maintainer records rather than runtime
  dependencies.
- **Confirm before writing.** The scaffolder creates files; present the plan and get approval.
- **Never overwrite silently.** `--force` is a deliberate, re-confirmed choice.
- **Fix findings, do not bypass them.** A one-time fix costs less than an inconsistent skill
  compounding across the catalog.
- **Do not invent trigger phrases.** If the maintainer cannot say how a user would ask for this,
  the skill's boundary is not yet clear enough to write.

## Recovery

| Failure | Action |
|---------|--------|
| Name collides with an existing entry | Stop. List the existing directory and ask whether this is a rewrite or a genuinely new skill. |
| Target directory exists | Refuse the write, list what is there, ask for `--force` or a different name. |
| Description over 1024 characters | Return it to the maintainer with the count and the over-budget clause highlighted; never silently truncate. |
| Body over 500 lines | Move the largest self-contained section into `references/` one level deep and link it; do not compress prose to fit. |
| Validator reports a third frontmatter key | Delete the key and move its content into `## Provenance`. |
| Validator reports a dead or escaping link | Either copy the target into the skill directory or drop the link. A link out of the directory breaks once the skill is vendored. |
| Eval dataset fails the counts | Add cases; do not relabel a non-triggering case to reach the triggering minimum. |
| Maintainer wants a shared helper used by two skills | Copy it into both. Duplication is the cost of portability here; a shared import is not. |

## Provenance

Maintainer drift-check references. These are **not** runtime dependencies of this skill:

- `docs/source/agent_skills.rst`
