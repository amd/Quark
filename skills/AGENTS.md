# Agent Instructions For `skills/`

Before editing or adding a Quark agent skill, read
[docs/source/agent_skills.rst](../docs/source/agent_skills.rst): it holds the authoring rules, the
safety gates every skill follows, and how CI checks the skills.

When you change a skill:

- Keep it self-contained: nothing its instructions use at runtime may live outside its directory.
- Update its `evals/evals.json` in the same change when its behavior changes.
- When you change its `name` or `description`, copy them into `.claude/skills/<name>/SKILL.md`
  and `.agents/skills/<name>/SKILL.md`.
- Run `python3 skills/quark-skill-creator/scripts/validate_skill.py skills/<name>` before opening
  a PR.

Use the `quark-skill-creator` skill to author or restructure a skill.
