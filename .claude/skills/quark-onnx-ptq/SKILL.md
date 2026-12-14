---
name: quark-onnx-ptq
description: "Run an end-to-end AMD Quark post-training quantization workflow for ONNX models: inspect a `.onnx` graph, choose a quantization plan, create reproducible artifacts, request execution approval, and produce a quantized `.onnx`. Use for CNN, transformer, and detection models targeting CPU, CUDA, ROCm, or AMD NPU with XINT8, A8W8, A16W8, BF16, BFP16, MX/MXFP, or another Quark ONNX preset. Also use for read-only questions before quantizing, such as \"can Quark quantize this .onnx\", \"what opset is this\", \"is my model NPU-compatible\", or \"does it already have QDQ nodes\": it reads the graph without loading external weights and stops after the model analysis. Not for PyTorch / Hugging Face safetensors checkpoints."
---

<!-- Discovery adapter; keep name and description aligned with the canonical skill. -->

Read and follow [the authoritative skill instructions](../../../skills/quark-onnx-ptq/SKILL.md).
