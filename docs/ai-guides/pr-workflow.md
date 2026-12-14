# PR Workflow

Guidelines for branches, commits, and pull requests.

## Accountability

- Do not open a PR autonomously. All PRs must be reviewed and submitted by a human.
- The submitting human must review every changed line and run relevant tests.
- PR descriptions for AI-assisted work **must** include:
  - Clear and to-the-point motivation statement and solution description.
  - Test commands run and results.
  - Clear statement that AI assistance was used.

## Commit Requirements

Use a short commit title only, and attribution using commit trailers such as `Co-authored-by:`. For example:

```text
Your short commit title here

Co-authored-by: GitHub Copilot
Co-authored-by: Claude
Co-authored-by: gemini-code-assist
```

## Branch Naming

Enforced by the shared `pr-policy` check (the `AMD-NeuralOpt/devops/actions/pr-policy` action,
run as the `pr-policy` leg of the required `ci-gate`); branches created before the migration
are exempt.

- `user/<username>/QUARK-<jira-id>[_or-optional-suffix]`: Temporary personal development
  (e.g. `user/luow/QUARK-1234_fp8_kv_cache`). The `QUARK-<jira-id>` is **required**; the
  optional suffix may be separated by `_` or `-`. Auto-deleted after merge.
- `feature/<name>`: Long-term feature development
- `release/<name>`: Release branches

## PR Labels

Labels are automatically applied by CI based on modified file paths. See `.github/workflows/update_pr_based_on_paths.yml` for configuration.

## PR Requirements

1. One story per PR (single bug fix or feature)
2. Update release notes for features/deprecations
3. Run `./tools/run_linting.sh` before committing
4. Ensure 95%+ code coverage
5. Never merge a PR without human intervention
6. PRs require rebase (use "Update with rebase", NOT "Update with merge commit")

## CI Labels

- `include-quark-kernel-build`: Force kernel build tests
- `include-jupyter-notebook-build`: Build all notebooks regardless of changes which can take almost 24h
- `skip-jupyter-notebook-build`: Skip notebook execution for faster doc builds
- `/rebase`: Comment on PR to auto-rebase

## Release Notes (MANDATORY for features/deprecations)

When adding features or deprecating code, ALWAYS update `docs/source/release_notes.md`, then run `./tools/run_linting.sh`.

Follow the entry templates and placement rules in the *Update release notes* section of [CONTRIBUTING.md](../../CONTRIBUTING.md#update-release-notes), which is the single source of truth for release notes format.
