---
name: quark-torch-qat-qad
description: "Implements quantization-aware training (QAT) and quantization-aware distillation (QAD) for PyTorch / Hugging Face models with the modern AMD Quark training API, `quark.torch.training` (`QATTrainer`, `QADTrainer`, `QADLoss`). Use whenever the user asks to fine-tune a quantized model, run QAT or QAD, distill a full-precision teacher into a quantized student, train quantization scales (LSQ, TQT, EfficientQAT, LLM-QAT, learned scale / zero point), or implement a QAT / QAD / KD / low-bit fine-tuning paper with Quark. Always route paper implementations here instead of writing a manual training loop or using the legacy `quark.torch.algorithm.qad_trainer.QADTrainer`. Does not handle ONNX models or PTQ."
---

<!-- Discovery adapter; keep name and description aligned with the canonical skill. -->

Read and follow [the authoritative skill instructions](../../../skills/quark-torch-qat-qad/SKILL.md).
