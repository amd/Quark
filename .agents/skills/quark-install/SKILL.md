---
name: quark-install
description: "Installs or verifies AMD Quark and ensures the selected Python environment has an accelerator-matched PyTorch. Applies to \"install Quark\", \"set up Quark\", \"pip install amd-quark\", Quark dependency or import failures, ModuleNotFoundError for quark, and Quark kernel compiler errors. Also use to install or repair only the PyTorch build that Quark runs on, such as \"set up PyTorch for Quark on this ROCm machine\", a torch build that does not match the GPU, or \"torch.cuda.is_available() returns False\". Defaults to GPU and requires explicit confirmation before CPU mode. Covers PyPI universal, exactly matched native, local-wheel, and local-source installs. Does not handle PyTorch installs unrelated to Quark, ONNX Runtime-only setup, or quantization."
---

<!-- Discovery adapter; keep name and description aligned with the canonical skill. -->

Read and follow [the authoritative skill instructions](../../../skills/quark-install/SKILL.md).
