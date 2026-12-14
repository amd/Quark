---
name: quark-torch-ptq
description: "Runs an end-to-end AMD Quark post-training quantization workflow for PyTorch / Hugging Face LLMs: inspect a Hub or local model, choose a quantization plan, create reproducible artifacts, request execution approval, produce a quantized model, and validate the output. Applies to Llama, Qwen, Mistral, and similar transformer LLM requests involving FP8, INT4, or another Quark scheme. Quantizes file2file, shard by shard without loading the model, when the plan allows it; use for \"run file2file quantization\" or a file2file run that fails. Also use to write or fix an AMD Quark algorithm config such as AWQConfig or GPTQConfig, to register an LLMTemplate for an unsupported architecture, to validate a Quark-quantized checkpoint (\"are the excluded layers byte-identical\", \"did quantization change my config.json\"), and for read-only questions such as \"can Quark quantize this model\" or \"analyze this checkpoint first\". Does not evaluate accuracy or throughput, and does not handle .onnx models or ONNX PTQ."
---

<!-- Discovery adapter; keep name and description aligned with the canonical skill. -->

Read and follow [the authoritative skill instructions](../../../skills/quark-torch-ptq/SKILL.md).
