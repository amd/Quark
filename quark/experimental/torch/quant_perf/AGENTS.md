# Quant-Perf Agent Bootstrap

Read and follow `agent-instructions/PROJECT_RULES.md` for every task in this
module.

This module owns the Quant-Perf Orchestrator, managed session lifecycle,
stage execution, and final reports. Its workflow instructions live in the
discovered `quark-torch-quant-perf` skill. Preserve the user's requested
deliverables; working in this directory does not add evaluation, performance
work, or session management to a task.
In a Quark source checkout, the module-local discovery entry is
`.agents/skills/quark-torch-quant-perf`. In a wheel installation or standalone
copy without the repository metadata and discovery directories, use a project-
or user-level installation of the same skill.

Treat `cli.py` as the source of truth for CLI options and defaults. Keep
detailed workflow instructions in the canonical skill rather than duplicating
them here.
