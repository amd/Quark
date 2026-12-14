---
name: quark-onnx-accuracy-tuning
description: "Recover or tune the task accuracy of an AMD Quark ONNX quantization with the user's own evaluation: the user brings a float .onnx, a labelled dataset, and their own evaluator or metric script (top-1, mAP, mIoU, F1, ...). Reproduces the float accuracy first, builds a search space (data types, calibration, graph-preparation and decode-tail exclusion suggestions), quantizes and scores each valid, unique config cheapest-first with early stop at an accuracy target, optionally fine-tunes the winner with AutoSearchPro, and delivers the tuned .onnx, a reproduce script, and a log of every config and its accuracy. Use when a Quark-quantized .onnx lost accuracy on the user's metric, or the user wants a config that meets an accuracy target measured by their own evaluator. Not for letting Quark sweep or auto-search settings without the user's evaluator (use quark-onnx-autosearch-pro), not for a single fixed-config PTQ run, and not for PyTorch / Hugging Face safetensors checkpoints."
---

<!-- Discovery adapter; keep name and description aligned with the canonical skill. -->

Read and follow [the authoritative skill instructions](../../../skills/quark-onnx-accuracy-tuning/SKILL.md).
