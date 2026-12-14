# Mixed Precision Planner: Agent Instructions

Before changing code under this directory, read `docs/DESIGN.md` in this directory. It defines the
pipeline, the artifact contract, the extension points, and the hard constraints.

Hard rules:

- Add new algorithms only through the extension points in `docs/DESIGN.md` (deployment backend, sensitivity
  method, search algorithm, evaluator backend, quality metric, selection policy, scheme/hardware). Each one is a
  package with a `base.py` and a registry; see "Package Layout" in `docs/DESIGN.md`. Do not add parallel
  pipelines or bypass `api.MixedPrecisionPlanner`.
- Every Strategy field must be validated in `__post_init__`. If it affects a stage's output, it must also
  be fingerprinted into that stage's artifact inputs.
- Never fall back silently. Raise an error from `errors.py` instead.
- Do not import this package from core `quark/torch/`.
- When you change a contract, update `docs/DESIGN.md` in the same change.
- Tests go in `test/test_for_torch/experimental/mixed_precision_planner/`. Run that directory with
  `pytest` before you finish.

Experiments:

- Run every planner experiment (profiling, search, plan selection, export, scoring) through
  `examples/torch/experimental/mixed_precision_planner/run_experiment.sh`, never directly. It records the command,
  log, environment and uncommitted Quark changes; see the "Recording runs" section of that directory's `README.md`.
- Pass `--output-dir "$OUT_DIR"` to the planner and write metrics to `$RUN_DIR/results.json`. Refer to earlier
  outputs as `$RUNS_ROOT/outputs/<run_id>/...`; they are read-only, so never write into them or copy and modify them.
- If the script warns that Quark files changed after a reused output was made, show the user the list and ask
  whether to regenerate that output. Do not delete records or outputs unless the user asks.
