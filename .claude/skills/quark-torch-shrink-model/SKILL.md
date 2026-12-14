---
name: quark-torch-shrink-model
description: "Shrink a Hugging Face safetensors model to a single hidden layer for fast debugging of Quark workflows, without loading the full model into memory. Trigger for \"shrink my model\", \"make a tiny version of this checkpoint\", \"I need a 1-layer model to debug with\", \"extract a representative layer\", or when a quantization or export bug needs a small reproducer. Produces a structurally valid checkpoint, not an accurate one."
---

<!-- Discovery adapter; keep name and description aligned with the canonical skill. -->

Read and follow [the authoritative skill instructions](../../../skills/quark-torch-shrink-model/SKILL.md).
