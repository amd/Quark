---
name: quark-torch-shrink-model
description: >
  Shrink a Hugging Face safetensors model to a single hidden layer for fast debugging of Quark
  workflows, without loading the full model into memory. Trigger for "shrink my model", "make a
  tiny version of this checkpoint", "I need a 1-layer model to debug with", "extract a
  representative layer", or when a quantization or export bug needs a small reproducer. Produces a
  structurally valid checkpoint, not an accurate one.
---

# Quark Torch Shrink Model

## Purpose

Produce a minimal one-layer copy of a Hugging Face safetensors model for debugging Quark
workflows. The tool reads `model.safetensors.index.json` to determine the layer structure and
rewrites only the necessary shards — the full model is never loaded into memory.

Non-layer weights (embeddings, final norm, `lm_head`) are always preserved, so the output is a
structurally valid model that `transformers` can load.

The result is a **debugging fixture, not a usable model**. Its outputs are meaningless; never
benchmark it, evaluate its accuracy, or ship it.

## Prerequisites

- `safetensors` installed (`pip install safetensors`).
- Read access to the source model directory, and write access to the destination.
- Enough free disk for one layer plus the non-layer weights — far less than the source, but not
  nothing for a large-vocabulary model, whose embeddings dominate the copy.

## Inputs

- **Required**: `source_model_directory` — a local directory containing safetensors files and
  `config.json`.
- **Required**: `destination_model_directory` — where to write the shrunk model.
- **Optional**: test mode — write only the JSON files, with no tensor data, for a fast structural
  check.

## How to invoke

### Understand the user's intent first

Ask, or infer from context:

1. **Source path**: where is the model? (required)
2. **Destination path**: where should the shrunk model go? (required)
3. **Test mode?**: does the user want structure only, without writing tensors?
   - "quick check", "just test", "no tensors", "only json" → use `--test`
   - "real model", "load and run", "actual weights" → full mode (no `--test`)

Confirm the destination before writing. If it already exists, say what is there and ask rather than
overwriting someone's checkpoint.

### CLI invocation

The script ships with this skill, in its own `scripts/` directory. Set `SKILL_DIR` to the directory
containing this `SKILL.md`:

```bash
SKILL_DIR=<absolute path to this skill directory>

# Full shrink (writes real safetensors shards)
python "$SKILL_DIR/scripts/shrink_model.py" \
    --src /path/to/source/model \
    --dst /path/to/output/tiny_model

# Test mode (JSON only, no safetensors — fast structural validation)
python "$SKILL_DIR/scripts/shrink_model.py" \
    --src /path/to/source/model \
    --dst /path/to/output/tiny_model \
    --test
```

### Python API

```python
import sys
from pathlib import Path

sys.path.insert(0, "<SKILL_DIR>/scripts")
from shrink_model import shrink_model

shrink_model(
    source_model_directory=Path("/path/to/source/model"),
    destination_model_directory=Path("/path/to/output/tiny_model"),
    test_mode=False,  # True for JSON-only structural validation
)
```

## Supported architectures

The tool auto-detects the layer naming convention from the weight keys:

| Pattern | Architectures |
|---------|--------------|
| `model.layers.N.` | LLaMA, Qwen, Mistral, Gemma, DeepSeek-V3/R1 |
| `layers.N.` (no prefix) | DeepSeek-V4 |
| `transformer.h.N.` | GPT-2, Falcon |
| `model.blocks.N.` | MPT |
| `model.transformer.layer.N.` | BERT-style |

A model using a different convention needs a new entry in `_LAYER_INDEX_PATTERNS` in
`scripts/shrink_model.py`. That is a change to this skill's bundled script — propose it, and get
approval before editing.

## Output: shrink_result.md

After running, produce a brief report in the user's working directory:

```markdown
## Shrink Result

- **Source**: /path/to/source/model
- **Destination**: /path/to/output/tiny_model
- **Mode**: full / test
- **Layers detected**: 80 (0 ... 79)
- **Layer kept**: 0 → remapped to 0
- **Keys kept**: 12 / 723
- **config.json**: num_hidden_layers 80 → 1
- **Status**: success
```

Report the counts the run actually produced; do not restate the requested shape as though it were
the result.

## Recovery

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| `Could not detect any layer indices in weight_map` | Unsupported key naming convention | Inspect the weight keys, then propose a new entry in `_LAYER_INDEX_PATTERNS` |
| `Neither model.safetensors.index.json nor model.safetensors found in ...` | Wrong source path, or a sharded model whose index is missing | Verify `--src` points at the model directory itself |
| `ImportError: safetensors is required` | `safetensors` not installed | `pip install safetensors` |
| Destination already exists | Earlier run, or a real checkpoint at that path | Stop and confirm with the user before overwriting |
| Output will not load in `transformers` | A non-layer weight was dropped, or `config.json` was not rewritten | Re-run and check the key count in the report; embeddings, final norm, and `lm_head` must survive |

## Provenance

Maintainer drift-check references into the Quark source tree. These are **not** runtime
dependencies of this skill:

- `quark/torch/export/api.py`
- `examples/torch/language_modeling/llm_ptq/quantize_quark.py`
