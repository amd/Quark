.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

Using Quark Agent Skills for PyTorch
====================================

AMD Quark provides Agent Skills for Claude Code, Cursor, and Codex.
The skills turn plain-language PyTorch and Hugging Face requests into planned, confirmation-gated Quark workflows.

Prerequisites
-------------

- Install and start Claude Code, Cursor, or Codex.
- For the complete skill suite, check out this repository and start the agent from the repository root.
- Install the runtime required by the selected workflow as described in :ref:`torch-skills-runtime`.

Discovery and invocation
------------------------

The canonical skill tree is the repository-root ``skills/`` directory.
Claude Code discovers it through real-file adapters in ``.claude/skills``, while Cursor and Codex use the adapters in ``.agents/skills``.

Every public entry is self-contained: each carries its own instructions, references, contracts, executable helpers, and evaluation dataset, and can be copied out of this repository on its own.
What a copied entry still needs from outside itself is its runtime, described in :ref:`torch-skills-runtime`, rather than another skill.
The one exception is ``quark-torch-quant-perf``: a copied entry supports automatic search, while a fixed ``--quant-strategy`` also requires a Quark checkout containing ``skills/quark-torch-ptq``.
The ``amd-quark`` wheel bundles the complete skill tree; after installation, run ``quark-skills install --agent {claude-code,cursor,codex,all}`` to copy it into a workspace.
The command targets the current directory by default, and ``--target <path>`` selects another existing project directory. Existing Quark entries are replaced only with ``--force``, and unrelated skills are kept.

Describe the task in natural language:

.. code-block:: text

   Quantize Qwen/Qwen3-8B to FP8 and validate the result.

You can also name the public entry:

.. code-block:: text

   Use quark-torch-ptq to quantize Qwen/Qwen3-8B to FP8.

Claude Code may expose the entry as ``/quark-torch-ptq``.

For more example prompts, open the skill's ``evals/evals.json``: ``skills/<name>/evals/evals.json`` in this repository, or ``.claude/skills/<name>/evals/evals.json`` (``.agents/skills`` for Cursor and Codex) after ``quark-skills install``.
Entries with ``"skill_should_trigger": true`` are requests the skill handles; entries with ``false`` are similar requests it leaves to other tools.
Route Hugging Face repository IDs, ``config.json`` plus SafeTensors checkpoints, and ``torch`` or ``transformers`` workflows to Torch skills.
If the model format is ambiguous, confirm it before routing, and never send an ONNX model through a Torch workflow.

Available skills
----------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Skill
     - Purpose
   * - ``quark-env-preflight``
     - Report OS, Python, accelerator, and container facts before installation or quantization.
   * - ``quark-install``
     - Install or verify ``amd-quark``, the PyTorch build that matches the accelerator, and the selected runtime capabilities.
   * - ``quark-torch-ptq``
     - Run confirmed end-to-end quantization for a PyTorch or Hugging Face LLM and validate the quantized output: file-to-file, without loading the whole model, when the plan allows it, and calibrated PTQ otherwise. Also write algorithm configs, register a template for an architecture Quark does not support yet, validate an existing quantized checkpoint, or only check whether Quark supports the model.
   * - ``quark-torch-qat-qad``
     - Implement quantization-aware training or distillation, including QAT / QAD papers, with ``quark.torch.training``.
   * - ``quark-torch-quant-perf``
     - Run managed quantization with an accuracy gate, optional throughput and performance optimization, and final reports.
   * - ``quark-torch-llm-eval``
     - Evaluate LLM accuracy on AMD ROCm through supported serving and benchmark frameworks.
   * - ``quark-torch-shrink-model``
     - Create a small representative SafeTensors model for faster debugging and workflow tests.

.. _torch-skills-runtime:

Runtime requirements
--------------------

What each skill needs beyond a compatible ``amd-quark``. None of these packages installs the skill
directory.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Skill
     - Requirement
   * - ``quark-env-preflight``, ``quark-install``
     - None. Both run against a bare environment.
   * - ``quark-torch-ptq``
     - A PyTorch build that matches the accelerator, installed separately. Calibrated PTQ also
       requires ``amd-quark[cli]`` and ``datasets``, which provide ``quark-cli torch-llm-ptq`` and its
       runtime dependencies; file-to-file quantization also requires ``safetensors``. Validating a
       quantized checkpoint needs only Python.
   * - ``quark-torch-qat-qad``
     - A PyTorch build that matches the accelerator, ``transformers``, ``accelerate``, and
       ``datasets``.
   * - ``quark-torch-quant-perf``
     - ``amd-quark[quant_perf]`` plus its documented accelerator, vLLM, and optional backend/tool
       stack (see below).
   * - ``quark-torch-llm-eval``
     - An AMD ROCm host with visible GPUs, plus a serving backend. ROCm only.
   * - ``quark-torch-shrink-model``
     - A PyTorch build that matches the accelerator and ``safetensors``.

``quark-torch-quant-perf`` does not require a Quark source checkout for automatic search.
A fixed ``--quant-strategy`` requires a checkout containing ``skills/quark-torch-ptq``; Quant-Perf discovers one from an editable package or the current directory and its ancestors, and ``QUARK_ROOT`` selects one explicitly when needed.

Before a skill acts
-------------------

A skill shows its assumptions, the exact commands, the paths they change, and the expected outputs,
then waits for your explicit approval before it installs packages, overwrites or deletes files,
runs a quantization or an evaluation, or writes a script. Reading and inspecting needs no approval.
Approving a plan is not approving its execution, and a skill reports what it observed rather than
trusting an exit code. When it is blocked, it says why, proposes the smallest safe fix, and names the
step to resume from. These are the :ref:`safety gates <agent-skills-safety-gates>` every Quark skill
follows.

PTQ workflow
------------

The self-contained ``quark-torch-ptq`` workflow uses these four checkpoints:

1. **Model analysis:** inspect configuration without loading model weights, write ``model_analysis.json``, and ask the user to accept or correct the findings.
2. **Quantization plan:** choose the execution flow, write and validate ``quant_plan.json``, then ask the user to confirm the flow, scheme, exclusions, algorithms, and calibration choices.
3. **Execution:** write ``run_manifest.yaml``, show the exact command and affected paths, and wait for explicit approval before running the quantization.
4. **Verification:** inspect the output files, validate them against the source checkpoint, write ``validation_report.json``, update the manifest with observed status, and ask the user to accept the verified result.

A request that only asks whether Quark supports a model, or for its analysis, ends at the first checkpoint.
A request that only asks for an algorithm config or a model template is answered without running the workflow.

The plan uses file-to-file quantization when two conditions hold.
First, it needs no calibration: the scheme leaves activations in floating point or quantizes them dynamically, and no calibration-based algorithm or KV-cache quantization is planned.
Second, a check that ships with the skill confirms that Quark can load what file-to-file writes for the scheme, as it can for MXFP4.
File-to-file writes its output without the exporter, and for some schemes, such as INT4, the result is not a loadable Quark export.
The skill then generates a ``run_file2file.py`` script that calls ``ModelQuantizer.direct_quantize_checkpoint()``, runs it first on a few shards as an experiment, and starts the full run only after that output validates.
See :doc:`file2file_quantization` for the flow itself.

Any other plan loads the model and uses calibrated PTQ. A typical execution command is:

.. code-block:: bash

   quark-cli torch-llm-ptq \
     --model_dir "Qwen/Qwen3-8B" \
     --output_dir "$PWD/qwen3-8b-fp8" \
     --quant_scheme fp8 \
     --device cuda \
     --no_trust_remote_code \
     --skip_evaluation

Plan approval is not execution approval, and an exit code alone is not proof that the expected model, configuration, and tokenizer files were produced.

Post-quantization checks
------------------------

``quark-torch-ptq`` validates its own output at the last checkpoint with four lightweight checks: tensor name patterns and dtypes, auxiliary files, ``config.json`` outside the quantization settings, and byte identity of the excluded tensors.
The same checks run on their own against a quantized checkpoint that already exists, and need only Python.
Accuracy evaluation is a separate follow-up skill: use ``quark-torch-llm-eval`` when ROCm accuracy evaluation is requested.
That follow-up applies its own environment checks, execution gates, and recovery rules.
