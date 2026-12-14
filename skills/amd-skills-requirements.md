# AMD Skills requirements

What a Quark agent skill must satisfy to be accepted into the public catalog at
`github.com/amd/skills`. This is the repository-level reference; read it before authoring a new
skill or changing an existing one.

Sources: the AMD Skills Program acceptance criteria, `docs/skill-requirements.md` and
`docs/evals.md` in the catalog repository, and the enforcing `evals.schema.json` in
[amd/skillscope](https://github.com/amd/skillscope).

> `quark-skill-creator` carries its own copy of this material at
> `quark-skill-creator/references/catalog-requirements.md`. The duplication is deliberate: a skill
> may not link outside its own directory, because only that directory is installed. Change both
> when the requirements move.

## The model: federated contributions only

Incubated skills are no longer accepted. The skill is authored **here**, in the product repository,
and `amd/skills` vendors a mirror nightly. This repository stays the source of truth — an edit made
in the catalog is overwritten by the next import.

The `amd/Quark` source is tracked at `branch: "release/*"`, so **work on `main` is invisible to the
importer**. A skill is not importable until it lands on a release branch.

## Three review stages

| Stage | Who | When |
|---|---|---|
| 1. Eligibility and compliance | Maintainer | First submission from a repository only |
| 2. Structural screening | CI (`skillscope structural`) | Every pull request |
| 3. Agentic testing — routing and behavioral | CI (`skillscope`) | Every pull request |

Everything up to and including the merge is gating.

## Stage 1 — Eligibility

- The skill and its underlying product share **one repository**.
- That repository is **open source** and AMD-owned or officially supported.
- A **"Product Intake"** issue, approved by both the engineering owner and the PM, with the product
  at tech-preview or GA. Pull requests without approval are closed automatically.

Already satisfied for Quark: `amd/Quark` is registered in `.github/federation.json` and
`.github/skill_owners.json`. Clearance is **not** repeated for additional skills — but align with
the PM before submitting one.

## Stage 2 — Structural

### Required files

Three files, in the skill's own directory. A skill missing any of them is rejected.

```text
skills/<skill-name>/
├── SKILL.md          # frontmatter + instructions
├── skill-card.md     # governance card
└── evals/evals.json  # routing + behavior dataset
```

In this repository `evals/` holds `evals.json` and, only when a case needs them, fixtures under
`evals/files/<name>/` and deterministic checks in `evals/hooks.py`.

### SKILL.md

| Field | Rule |
|---|---|
| `name` | lowercase-with-hyphens, ≤ 64 chars, matches the directory name, unique across the catalog, no `anthropic` or `claude` substring |
| `description` | third person, states **what** the skill does and **when** to use it with concrete trigger phrases, ≤ 1024 characters |
| body | ≤ 500 lines; overflow moves to sibling files under `references/`, linked **one level deep** |

`name` and `description` are the only frontmatter fields the catalog reads. Carry just those two.
Repository-relative paths used for drift checks go under a `## Provenance` heading in the body,
where they are maintainer records rather than runtime dependencies.

Also required, and judged by a reviewer rather than a script:

- Prerequisites stated explicitly — package version ranges, accelerator and ROCm or CUDA version,
  container image, and any environment variable that silently changes behaviour.
- One opinionated default per decision; consistent terminology; forward slashes in every path.
- No dead links and no unresolved anchors. **No link may resolve outside the skill directory** —
  only that directory is installed, so an escaping link points at nothing in the user's project.

### skill-card.md

Three `##` sections, each with non-empty body text. Keep Description to **one sentence** naming the
outcome, not the mechanics.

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

## Stage 3 — Evals

`evals/evals.json` holds an `evaluations` array. Each case is a prompt plus `skill_should_trigger`.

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

### Coverage

Counted over `evals.json` alone:

| | Minimum |
|---|---|
| `skill_should_trigger: true` | **3** |
| `skill_should_trigger: false` | **2** |
| `true` cases carrying `expected_behavior` / `unexpected_behavior` | **2** |

The catalog's schema enforces only the 3 / 2 counts, and its `docs/skill-requirements.md` files the
behavioral bar under *"a reviewer will push back"* rather than *"CI will reject"*. The program's
acceptance criteria make **2** behavioral cases Required. Write 2 — a skill can pass automated
screening and still fail human review on this.

### Fields

The schema sets `additionalProperties: false`, so a typo'd or invented key is a hard error, not a
silently dropped expectation.

| Scope | Allowed |
|---|---|
| Required on every case | `id`, `prompt`, `skill_should_trigger` |
| Any case | `note` (ignored by the runner) |
| **`true` cases only** | `expected_behavior`, `unexpected_behavior` (LLM judge), `logs_contain` (substring), `files_exist` (filesystem), `workspace` |

A `false` case carries only `id`, `prompt`, `skill_should_trigger`, and optionally `note`; the
expectation fields are rejected there rather than ignored. The top level accepts `comment` and
`evaluations`, nothing else.

### Rules that are easy to miss

- **No case may name a skill.** The containing folder decides which skill `skill_should_trigger`
  refers to. There is no `expected_skill` field, and naming a sibling skill in a prompt or note is a
  review finding.
- **`id` must be unique across the whole repository**, because routing pools every skill's cases
  into one run. Prefix ids with the skill name.
- **A prompt that references a file must stage it** via `workspace` (conventionally
  `evals/files/<name>`) or link a real URL. The routing workspace holds nothing but the skills tree.
  This repository prefers prompts that need no fixture at all.
- **Expectations must be satisfiable.** A prompt alone grades routing only; adding expectations
  makes the case run end to end. An expectation whose precondition cannot be met — asserting an
  artifact for a file the agent was never given — fails the behavioral leg. With no fixture staged,
  grade the method, the ordering, and the guard rails instead, and add "does not fabricate results
  for a file it could not read" as `unexpected_behavior`.
- **`logs_contain` must never assert the skill's own name.** Triggering is already graded.

### Optional neighbours

`evals/machine.yml` requests non-default runner hardware; `evals/hooks.py` provides setup and
checks the dataset cannot express; `evals/extended_evals.json` carries no coverage bar and is graded
only in the product repository. This repository uses `evals/hooks.py` in `quark-install` and
`quark-torch-ptq`, where its `check()` validates the artifacts a case produces against the skill's
contracts. It uses neither of the other two.

## Do not touch

Never edit `.claude-plugin/marketplace.json`, `.cursor-plugin/marketplace.json`, or
`.agents/plugins/marketplace.json` in a submission, and never run `publish.sh`.

**Merging is not publishing.** The catalog runs a "canonical catalog, curated publish" model: a
skill can live in `skills/` without shipping in the published bundle. Which skills ship is a
separate maintainer decision that edits both the marketplace manifest and the `routing_room` list in
`.github/workflows/evals.yml`.

## Discovery adapters

A skill in this repository also needs two adapter files that forward to the canonical entry:

```text
.claude/skills/<skill-name>/SKILL.md
.agents/skills/<skill-name>/SKILL.md
```

Each repeats only the canonical `name` and `description`, then links to
`../../../skills/<skill-name>/SKILL.md`. Never copy the instruction body into an adapter.

## Submitting

1. Get the evals green in this repository.
2. Add the skill's path to `.github/federation.json` in the catalog repository.
3. Run `uv run .github/scripts/federate_skills.py --only <skill>` and `git add` the imported files.
4. Open the pull request **from a branch, not a fork** — forked pull requests lack the permissions
   the eval workflows need.
5. `./.github/scripts/check.sh` must pass locally; it runs the same `skillscope` pin CI grades with.

Recommended but not required: a walkthrough at `walkthroughs/<name>.md`. One per product repository
is acceptable when several skills share a scope, so a single Quark walkthrough would cover them all.

## Local checks

```bash
# Mechanical, in this repository, no agent and no tokens
python3 skills/quark-skill-creator/scripts/validate_skill.py skills/quark-*

# In a checkout of the catalog repository
./.github/scripts/check.sh
skillscope routing --routing-room all
skillscope behavioral --skill <your-skill>
```

## After the merge

Federation pulls changes nightly, one pull request per bumped skill; a run that finds no upstream
content change produces no diff. Skills are re-tested on an ongoing basis and can be removed from
the catalog if they go stale and the issues are not addressed.

The catalog **cannot** issue Claude API keys, and GitHub secrets do not cross repositories, so the
routing and behavioral graders need a key in your own repository. Running structural on every pull
request and the graded legs manually is an explicitly supported setup.
