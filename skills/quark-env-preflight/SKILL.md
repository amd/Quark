---
name: quark-env-preflight
description: >
  Collect and normalize environment facts (OS, Python, GPU, CUDA/ROCm, container state) before Quark installation or PTQ planning.
  Trigger for "check my environment", "what GPU do I have", "is my setup ready for Quark", or when any accelerator-related
  assumption is unconfirmed. Also trigger before any install/quantization step where hardware facts are missing.
---

# Quark Environment Preflight

## Purpose

Collect raw environment facts and normalize them into `env_context.json` so that later steps —
install, model intake, PTQ planning — can make correct decisions without guessing. Getting this
wrong cascades into wrong install commands, incompatible packages, or failed quantization runs.

This skill only reports. It never installs, upgrades, or changes anything, and it never chooses an
install command or a quantization scheme.

## Prerequisites

None. Every command below is read-only and the skill degrades gracefully when a tool is absent: a
missing `nvidia-smi` or `rocm-smi` is evidence, not a blocker.

## Inputs

- None required — the skill reads the environment directly.
- Optional: the downstream task the user is heading toward (install, PTQ, or just checking), which
  decides which facts are critical versus nice-to-have.

## Outputs: env_context.json

Carries OS, Python, and hardware facts collected at preflight. Write it into the user's working
directory, validated against
[`references/contracts/env_context.schema.json`](references/contracts/env_context.schema.json).

```json
{
  "environment": {
    "os": "linux",
    "python": "3.13",
    "containerized": false
  },
  "hardware": {
    "accelerator": "nvidia-cuda",
    "cuda_version": "12.6",
    "gpu_count": 1,
    "gpu_model": "RTX 4090",
    "memory_gb": 24
  }
}
```

`env_context.json` is for raw machine facts only — no installation results, and no user goal.
Record anything that could not be resolved as an explicit open question in the summary you show
the user, so the ambiguity travels with the facts instead of being silently dropped.

## What to Detect

### OS and Python

- OS family and version (Linux distro, Windows version, WSL)
- Python version — Quark requires `>=3.11, <3.14`
- Whether running inside conda/venv/virtualenv, and the environment name
- Container state: Docker, Podman, or bare metal

### Accelerator

- **AMD ROCm**: check `ROCM_PATH`, `HIP_VISIBLE_DEVICES`, `rocm-smi` output, and the ROCm version
- **NVIDIA CUDA**: check `CUDA_HOME`, `CUDA_VISIBLE_DEVICES`, `nvidia-smi` output, and the CUDA version
- **CPU-only**: set `cpu` only when the user explicitly requests it, or when no GPU evidence exists
  after thorough checking
- Normalize to one of: `amd-rocm`, `nvidia-cuda`, `cpu`, `unknown`

Treat the supported ROCm and CUDA version lists as version-dependent: resolve them against the
installed `amd-quark` distribution rather than asserting a fixed list from memory.

### Existing Quark Installation

- `python -c "import quark; print(quark.__version__)"`
- PyTorch version and its CUDA/ROCm build tag (`torch.version.cuda`, `torch.version.hip`)
- Whether `torch` and the accelerator backend are from the same family — never mix a CUDA torch
  build with a ROCm environment

## Detection Commands

```bash
# OS and Python
python --version
uname -a                      # or systeminfo on Windows

# GPU detection (try both; one will fail gracefully)
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null
rocm-smi --showproductname 2>/dev/null

# Environment variables
echo $CUDA_HOME $CUDA_VISIBLE_DEVICES $ROCM_PATH $HIP_VISIBLE_DEVICES

# Existing packages
pip show amd-quark torch 2>/dev/null
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.version.hip)"
```

Run only the commands available on the host. A command-not-found result is evidence about the
environment; it is not permission to install the missing utility.

## Rules

- **Only collect and normalize facts.** Do not choose install commands, PTQ schemes, or workflow
  branches.
- **Prefer explicit user input** over heuristic inference when they conflict. If the user says
  "I'm on ROCm" but `CUDA_HOME` is also set, trust the user and record the conflict.
- **Missing evidence is not CPU.** Treat an absent `CUDA_VISIBLE_DEVICES`, `ROCM_PATH`, or
  `HIP_VISIBLE_DEVICES` as insufficient evidence. Keep the accelerator `unknown` until something
  definitive is found.
- **Never upgrade `unknown` to `cpu`** unless the user explicitly says CPU-only, or detection
  confirms zero GPU hardware.
- **Capture partial version facts.** If the user mentions "ROCm" without a version, record
  `accelerator: amd-rocm, rocm_version: unknown` rather than dropping the fact.
- **Never install anything.** This skill is read-only, including when a detection tool is missing.

## Interaction Flow

1. **Intake**: Ask what downstream task the user is headed toward (install? PTQ? just checking?).
   This determines which facts are critical versus nice-to-have.
2. **Detect**: Run the detection commands above. Present what was found in a clear summary table.
3. **Clarify**: If the accelerator is ambiguous or versions are uncertain, ask the user — do not
   guess. Show them the conflicting evidence.
4. **Emit**: Write the confirmed facts to `env_context.json` and report its path, listing any
   unresolved items explicitly alongside it.

## Recovery

- If environment evidence is contradictory (for example both CUDA and ROCm libraries present), keep
  both raw facts in the summary, set `accelerator: unknown`, and explain the conflict rather than
  picking a winner.
- If a detection command cannot run (for example no permission for `nvidia-smi`), report exactly
  which signal is blocked and suggest the smallest manual check: "Run `nvidia-smi` in a terminal
  with GPU access and paste the output."
- If the Python version is outside `3.11`–`3.13`, flag it immediately — Quark will not work there.
- If no accelerator evidence is found at all, report `unknown` and ask whether the user intends a
  CPU-only setup; do not record `cpu` on their behalf.

## Provenance

Maintainer drift-check references into the Quark source tree. These are **not** runtime
dependencies of this skill:

- `docs/source/install.rst`
- `pyproject.toml`
- `tools/ci/install_torch.sh`
