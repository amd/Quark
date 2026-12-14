# Writing Patterns

Concrete formats authors can copy when drafting a SKILL.md body. Grounded in this project's existing skills (`quark-torch-ptq`, `quark-onnx-ptq`, `quark-install`, etc.). For the rules that gate acceptance rather than the formats that make a skill readable, see [`catalog-requirements.md`](catalog-requirements.md).

## 1. Default to no comments; explain *why*, not *what*

The model is smart. Only add context it does not already have. Challenge each paragraph: "would a future reader of this skill be confused without it?" If no, delete it. Preserve the **why** behind a rule (a past incident, a stable invariant, an upstream constraint) — that is what survives across edits.

Bad — verbose, narrates what the reader can already see:
> PDF (Portable Document Format) files are a common format. To extract text you need a library. There are many libraries…

Good — terse, names the choice and the reason:
> Use `pdfplumber`. Falls back to `pdf2image` + `pytesseract` when the input is scanned (no embedded text layer).

## 2. Imperative voice, third-person frontmatter

Skill bodies talk to the executing agent ("Use X. Read Y. Do not Z."). Frontmatter `description` talks *about* the skill in third person ("Quantize a Torch LLM…", not "I will quantize…" or "You can use this to quantize…").

## 3. Set the right freedom level

| Freedom | When | Example |
|---------|------|---------|
| High — text instructions | multiple valid approaches, context-dependent | code review guidance |
| Medium — pseudocode / templates | preferred pattern, acceptable variation | report generation |
| Low — specific scripts | fragile operations, consistency critical | database migrations, CI install commands |

In this repo: PTQ scheme selection sits at *medium* (decision tables); validation and inspection steps sit at *low* (scripts the skill ships under its own `scripts/`); user-facing routing sits at *high* (the agent reads the description and decides).

## 4. Template pattern — name the output structure exactly

```markdown
## Report structure

Use this exact template:

# Skill Sync Report

## Summary
- Checked: N skills
- Mechanical drift: N findings
- Breaking drift: N findings

## Breaking Drift
### <skill>: <one-line summary>
- **Skill says**: ...
- **Source says**: ...
- **Impact**: ...
- **Fix**: ...
```

## 5. Examples pattern — input → output pairs

```markdown
## Scope boundary examples

**Example 1**
Input: "validates that the user's model path resolves and contains config.json"
Output: in scope for an intake skill — a read-only check, no installs, no quantization decisions.

**Example 2**
Input: "picks fp8 vs int4 based on model size and accelerator"
Output: a planning responsibility — it belongs inside the workflow skill that owns the run, not in intake.
```

## 6. Workflow pattern — checklist + steps

For multi-step skills, lead with a checklist the agent can tick through, then define each step. The checklist makes progress visible in the transcript.

```markdown
## PTQ workflow

Track progress through this checklist:

- [ ] Step 1: Validate environment
- [ ] Step 2: Inspect model
- [ ] Step 3: Plan quantization
- [ ] Step 4: Confirm with user
- [ ] Step 5: Execute or summarize

**Step 1: Validate environment**
Record the resolved interpreter, the installed package versions, and the detected accelerator. Halt if no GPU is detected and CPU mode was not explicitly confirmed.
```

Keep every step inside the skill. A step that says "run `<other-skill>`" makes the entry
non-portable, because a copied directory has no sibling skills; state the check the step performs
instead.

## 7. Conditional pattern — branch on intent

```markdown
## Decide what to do

Look at the user's intent:

**Wants quantization end-to-end?** → Run the PTQ workflow.
**Just wants a plan?** → Stop after the planning step and emit `quant_plan.json`.
**Reports a crash or stack trace?** → Follow this skill's bounded `## Recovery` instructions.
```

## 8. Feedback loop pattern — validate → fix → re-validate

```markdown
1. Generate the artifact.
2. **Validate immediately**: `python scripts/validate_skill.py <skill-dir>`.
3. If validation fails:
   - Read the error message
   - Apply the smallest fix
   - Re-validate
4. **Only proceed when validation passes.** Do not commit a half-validated skill.
```

## 9. Anti-patterns specific to this project

- **Misplacing artifact schemas.** A skill owns its artifacts, so its schemas live beside it under `references/contracts/` and are resolved from the producing skill's own directory. There is no shared schema directory, and a familiar filename does not select a global schema — `model_analysis.json` and `validation_report.json` each exist in several entries with backend-specific fields. See the authoring rules in `docs/source/agent_skills.rst`.
- **Reaching outside the skill directory at runtime.** Instructions that read a repository path, or that delegate to a sibling skill, break the moment the directory is copied into a user's project. Record repository paths under a `## Provenance` heading as maintainer drift-check records, and have the body inspect the installed package or the user's inputs instead.
- **Time-sensitive instructions.** "If you're on Quark 0.10 or earlier…" rots. Use a "current method" plus a collapsed "deprecated" section instead, and resolve version-dependent names against the installed package at runtime rather than pinning them in prose.
- **Inconsistent terminology.** Pick one term and stick with it: `artifact` (not "output file"/"artefact"), `scheme` (not "method"/"mode"), `entry` (not "tier"/"level"/"layer" — the old layer hierarchy is gone, and every skill is now a peer entry).
- **Vague names.** `quark-helper`, `quark-utils`, `quark-tools` will be rejected. Names align to user goals.
- **Skipping `## Recovery`.** Every skill must say what to do when it cannot continue. `## Recovery` returning "TODO" fails review.

## 10. Length discipline

The catalog's hard ceiling is **500 body lines**, enforced by
[`../scripts/validate_skill.py`](../scripts/validate_skill.py). It is a ceiling, not a target —
aim for 150–250, and treat anything past ~250 as a prompt to move material out:

1. **Move detail into `references/`.** A skill body should read like a one-page brief; references are for the appendix. Link them **one level deep** from `SKILL.md`; the catalog does not follow a reference that only another reference links to.
2. **Move repeatable mechanics into `scripts/`.** If you find yourself describing five Python lines, ship a script that does them.
3. **Move artifact schemas into `references/contracts/`.** A JSON Schema inlined in the body costs tokens on every load and cannot be validated against.

Everything you move stays inside the skill directory. Moving material into the repository at large
trades a long body for a broken copy.
