# Authoring a `quark-onnx-*` skill

Read this during the Route phase whenever the skill being authored operates on
the ONNX backend. It supplements [`catalog-requirements.md`](catalog-requirements.md)
with the rules that are specific to ONNX, and it overrides them where they conflict.

## When this applies

The skill is ONNX-scoped when any of these is true:

- it reads or writes a `.onnx` file, with or without a sibling `.onnx_data`;
- it imports from `quark.onnx`, or drives `onnxruntime`;
- it reasons about ONNX execution providers, opsets, QDQ nodes, or the
  `com.amd.quark` custom-op domain.

Name it `quark-onnx-<verb>`. The infix is load-bearing: it is how the router,
the governance trio, and the user's own reading disambiguate backends.

If the skill operates on safetensors or a Hugging Face repository id, it is a
`quark-torch-*` skill and this file does not apply. A skill must not straddle
both backends — split it.

## Profile: self-contained, always

Every new public ONNX skill is authored in the **self-contained** layout under
`skills/quark-onnx-<verb>/`.

`scripts/scaffold_skill.py` writes exactly this layout, so use it and then fill in
the ONNX-specific body described below.

## Directory layout

```text
skills/quark-onnx-<verb>/
├── SKILL.md
├── skill-card.md
├── evals/
│   └── evals.json
└── references/
    ├── <topic>.md                 # one file per decision surface
    ├── example-<scheme>-<model>.md
    └── contracts/
        └── <artifact>.schema.json # every artifact the skill writes
```

Plus two discovery adapters, which repeat the canonical `name` and
`description` **verbatim** and forward to the canonical entry:

```text
.claude/skills/quark-onnx-<verb>/SKILL.md
.agents/skills/quark-onnx-<verb>/SKILL.md
```

An adapter carries no instruction body and no resources. If the canonical
description changes, both adapters change in the same commit.

## Frontmatter

Exactly two keys, `name` and `description`. No `layer`, no `primary_artifact`,
no `source_knowledge` — those keys make the directory non-portable once copied
out of this repository.

`scripts/validate_skill.py` enforces this: any third frontmatter key is a blocking
finding.

Write the description so it triggers on what users actually type: a `.onnx`
path, a preset name, a provider name, an error string. State the boundary
explicitly — "Not for PyTorch / Hugging Face safetensors checkpoints" — so the
router does not have to infer it.

## Body shape

The five required sections still apply: `## Purpose`, `## Inputs`,
`## Outputs`, `## Interaction Flow`, `## Recovery`.

For any skill that runs something, structure the flow as four steps with four
checkpoints, and make the third an execution gate:

| Step | Produces | Checkpoint |
|---|---|---|
| 1. Intake | `model_analysis.json` | Confirm the facts |
| 2. Plan | the skill's plan artifact | Confirm the decisions |
| 3. Manifest + exact command | `run_manifest.yaml` | **Approve execution** |
| 4. Execute and verify | observed outputs | Accept the result |

The gate must show the exact command before asking, and must forbid creating
directories, downloading, installing, or running before approval. A prior plan
confirmation is not execution approval.

Read-only skills (intake, validation, partitioning) do not need four steps, but
still need a `## Recovery` section that names the blocker and the smallest
unblocking action.

## Contracts are locally owned

Every artifact the skill writes gets a schema under `references/contracts/`,
valid against JSON Schema draft 2020-12. Validate a realistic sample against it
before shipping — a schema no instance has ever been checked against is
decoration.

A novel artifact is a local decision here. It does **not** require an entry in
any shared document, and it does **not** require a schema
anywhere outside the skill. Every contract a skill needs is its own.

Name the artifact for what it is. If it is not the same thing as an existing
artifact, do not reuse the existing name — a search plan that records a space
and a budget is not a `quant_plan.json`.

## Probe the catalog; never freeze it

This is the ONNX-specific trap, and it is the most common blocking finding.

Quark's ONNX catalogs change every release: quantization presets, calibration
methods, algorithms, auto-search presets, samplers, metrics, CLI options, and
supported package ranges. A list pasted into a skill is wrong at the next
release and silently misleads the user.

**Do not write a catalog into a skill as fact.** Write a probe that reads it
from the installed package:

```bash
# Quantization presets
python3 -c "
from quark.onnx.quantization.config.custom_config import DefaultConfigMapping
print(len(DefaultConfigMapping)); print(sorted(DefaultConfigMapping))"

# Resolve one preset and read its real defaults (raises on an unknown name)
python3 -c "
from quark.onnx.quantization.config.custom_config import get_default_config
c = get_default_config('<PRESET>')
print(c.calibrate_method, c.enable_npu_cnn, c.execution_providers)"

# Auto-search presets, metrics, samplers
python3 -c "
import logging
from quark.onnx.quantization.auto_search.qconfig_mapping import AUTO_SEARCH_CONFIGS, get_sampler_dict
from quark.onnx.quantization.auto_search.auto_search_pro import METRICS
print(list(AUTO_SEARCH_CONFIGS)); print(sorted(METRICS))
print(sorted(get_sampler_dict(logging.getLogger('probe'))))"

# Execution providers actually available in this build
python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"

# CLI surface
quark-cli <subcommand> --help
```

A table is acceptable **only** when it is orientation for a human choosing
among options — and then it must be marked illustrative and paired with the
probe that returns the authoritative answer. Never present a count ("65
presets") or an exhaustive list as a durable fact.

The same rule covers version pins. Read `requirements.txt`,
`requirements-cli.txt`, and the installed metadata; do not hardcode a range
into prose.

## Choosing the executor

An ONNX skill that runs work has two options, and the choice must be stated in
the skill with its reason.

1. **A public `quark-cli` subcommand**, when one exists and actually expresses
   the skill's decisions. Preferred — it keeps execution aligned with the
   installed package and avoids vendoring a runner.
2. **A generated standalone script** in the user's working directory that
   imports from `quark.onnx`, when the CLI cannot express what the skill needs.

Verify option 1 before choosing it. A subcommand existing is not evidence that
it does the right thing: check which API it drives, which flags it actually
consumes, and whether its built-in data readers fit the user's data. Both
outcomes have precedent among the migrated skills — one drives the CLI for the
common case and falls back to a script, and one uses a script only, because the
matching subcommand drives an older API with a hard-coded search space.

In either case the skill must forbid writing into an installed package, a Quark
source checkout, `examples/`, or `tutorials/`. A generated script goes in the
user's workspace and its **full body** is shown before the gate.

## Environment facts every ONNX skill must confirm

Do not assume any of these; check and report them:

- **Exactly one `onnxruntime` variant.** CPU, GPU, and ROCm builds share an
  import name. Two installed is a blocking finding, not a warning.
- **The requested execution provider is present** in the installed build, and
  is actually being requested. Quark's configuration defaults to CPU, so a
  GPU-capable install can still run entirely on CPU.
- **The custom-ops library compiles**, for any block-format path.
- **Backend-specific extras** — for example `optuna` for a search skill.

Never resolve a provider gap by quietly switching to CPU.

## Evals

Include `evals/evals.json` with both trigger and no-trigger cases. Beyond the
usual shape, an ONNX skill needs a **cross-backend guard**: at least one
no-trigger case whose prompt is a plausible safetensors / Hugging Face request,
confirming the skill does not claim it.

Write prompts a user would really type — a concrete `.onnx` path, a real preset
name, a real error string — not abstract restatements of the description.

## Registering the skill

A new ONNX entry is not finished until it is discoverable and indexed:

- Add the two discovery adapters, `.claude/skills/<name>/SKILL.md` and
  `.agents/skills/<name>/SKILL.md`. Each repeats only the canonical `name` and
  `description`, then links to `../../../skills/<name>/SKILL.md`.
- Add the skill to `docs/source/onnx/agent_skills_onnx.rst`: its row in
  "ONNX skills at a glance" and in "Runtime requirements". If the skill changes which backend
  handles an input, update the backend-selection rules in the root `AGENTS.md`.

Record the preset, calibration, custom-op, and provider facts the skill relies
on under its `## Provenance` heading, so a later drift check knows which
upstream paths to re-verify. Provenance is a maintainer record, not a runtime
dependency: the body itself must probe the installed package.

## Before shipping

Run all of these and cite the results:

```bash
# 1. Every bundled schema is a valid draft 2020-12 schema,
#    and a realistic sample instance validates against it.
# 2. Every relative link resolves inside the skill directory.
# 3. The directory works once copied out of this repo.
python3 -c "
import pathlib, sys
sys.path.insert(0, '.')
from quark.skills import install_skills
install_skills(agent='claude-code', target=pathlib.Path('/tmp/skillcheck'),
               bundle_root=pathlib.Path('skills'))"
# then re-run the link check against /tmp/skillcheck/.claude/skills/<name>/

# 4. The Agent Skill tests still pass.
python3 -m pytest test/test_for_ci/test_agent_skills_installer.py test/test_for_ci/test_agent_skills_layout.py -q
```

The portability check is the one that matters most: if a relative link escapes
the skill directory, or any instruction reads a sibling skill or a file outside
the directory, the skill is not self-contained and must be fixed before it
ships.

## Worked examples

Read at least one before authoring:

- `skills/quark-onnx-ptq/` — four-step PTQ with an execution-mode decision
  between the CLI and a generated script.
- `skills/quark-onnx-autosearch-pro/` — script-only execution, with a documented
  reason why the matching CLI subcommand is unsuitable.
- `skills/quark-torch-ptq/` — the original migration, for the same shape on the
  other backend.
