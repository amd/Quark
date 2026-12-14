# Quark Quant-Perf Project Rules

## Ask Before Pausing or Stopping

Ask the user for explicit approval before pausing, interrupting, or terminating
any running Quant-Perf, GEAK, vLLM, evaluation, benchmark, or related task.

A status request, parameter correction, turn interruption, or new message is
not permission to stop an existing task. Stop without approval only to prevent
an immediate system-safety or data-loss risk, and report the reason promptly.

## Use the Managed Pipeline

Run a Quant-Perf session's requested stages, including quantization,
mixed-precision search, accuracy evaluation, throughput benchmarking, kernel
optimization, and final reporting, through the `quark-quant-perf` CLI and
Quant-Perf Orchestrator.

Do not replace pipeline stages with custom GSM8K or throughput scripts, and do
not substitute proxy metrics for the required measurements. Treat `cli.py` as
the source of truth for CLI options and defaults.

## Maintain Dynamic Run Status

For every multi-stage run, follow the Plan and Monitor and summarize sections
of the canonical [Quant-Perf skill](../../../../../skills/quark-torch-quant-perf/SKILL.md).
They define conversation progress, native task tools, monitoring, and resume;
the linked progress display guide owns layout, status labels, and metrics.

## Use Descriptive Names

Prefer function and variable names that make their purpose clear at the point
of use. Name functions for the action or result they provide, variables for the
value or state they represent, and files or modules for their primary
responsibility. Avoid opaque abbreviations and generic placeholders.

## Preserve User Work

Preserve dirty worktrees and unrelated user changes. Do not discard, overwrite,
or include unrelated changes in a task commit. Do not run destructive Git
cleanup or history-changing commands without explicit user approval.
