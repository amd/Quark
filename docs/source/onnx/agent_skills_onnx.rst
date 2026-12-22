.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

Using Quark Agent Skills for ONNX
=================================

.. note::

    In this documentation, **AMD Quark** is sometimes referred to simply as **"Quark"** for ease of
    reference. When you encounter the term "Quark" without the "AMD" prefix, it refers to the AMD Quark
    quantizer unless otherwise stated.

The AMD Quark distribution bundles a collection of **agent skills** for
`Claude Code <https://claude.com/claude-code>`__, Cursor, and Codex. Instead of recalling the exact
``ModelQuantizer`` arguments, calibration boilerplate, and execution-provider settings, you simply state
what you want — *"quantize my resnet50.onnx to XINT8"* — and the agent picks the matching skill, examines
the model, prepares the run, and carries it out once you give the go-ahead.

Everything documented here is specific to the **ONNX** backend. Read it as a practical how-to for end
users: the internal design and layering of the skills are out of scope and you do not need to know them
to get work done.

Prerequisites
-------------

- `Claude Code <https://claude.com/claude-code>`__, Cursor, or Codex installed and available on your
  machine.
- A local clone of this repository. The agent **discovers the skills automatically** the moment it is
  launched from the repository root (Claude Code from ``.claude/skills/``, Cursor and Codex from
  ``.agents/skills/``), so there is nothing to register by hand.
  Without a clone, ``quark-skills install --agent {claude-code,cursor,codex,all}`` copies the skills
  bundled with an installed ``amd-quark`` into the current project (``--target <path>`` for another one;
  existing Quark entries are replaced only with ``--force``).
- A working AMD Quark install plus a matching ONNX Runtime build. If you are unsure, let the agent
  handle the setup for you (see :ref:`onnx-skills-common-tasks`), or walk through :doc:`../install`.

How to invoke a skill
---------------------

You can start a skill in either of two ways:

1. **State the task in natural language.** The agent interprets your request and dispatches the right
   skill on its own. For example:

   .. code-block:: text

      Quantize my resnet50.onnx to XINT8 and validate the result.

2. **Name the skill directly** whenever you already know which one you need:

   .. code-block:: text

      Use quark-onnx-ptq to quantize my resnet50.onnx to XINT8.

   Claude Code also exposes each skill as a slash command, for example ``/quark-onnx-ptq``.

For more example prompts, open the `skills directory on GitHub <https://github.com/amd/Quark/tree/HEAD/skills>`__,
select the release branch for your Quark version, and open ``<name>/evals/evals.json``.
The wheel omits these evaluation files.
Entries with ``"skill_should_trigger": true`` are requests the skill handles; entries with ``false`` are
similar requests it leaves to other tools.

Which skill runs is decided by the **kind of input you hand over**. Anything that signals ONNX work — a
``.onnx`` file (optionally paired with an ``.onnx_data`` external-weights sidecar), code that calls
``quantize_static`` / ``ModelQuantizer``, or a reference to an ONNX Runtime execution provider — is
served by the ``quark-onnx-*`` skills on this page. A Hugging Face repo id or a ``config.json`` +
``*.safetensors`` checkpoint goes to the PyTorch skills instead. Quark keeps the two backends strictly
apart, and whenever the intent is unclear (for instance, *"quantize my model"* with no file named) it
checks with you first.

ONNX skills at a glance
-----------------------

The table below summarizes the ONNX skills together with the two backend-neutral helpers that most users
reach for first. You will rarely call any of them by name — a plain description of your goal is normally
enough — but the example phrases show what each skill listens for.

+----------------------------------------+----------------------------------------------------------+--------------------------------------------------------+
| Skill                                  | What it does                                             | Say this to trigger                                    |
+========================================+==========================================================+========================================================+
| ``quark-env-preflight``                | Surveys your OS, Python, GPU, and CUDA / ROCm setup      | "check my environment", "what GPU do I have"           |
|                                        | before anything is installed or quantized.               |                                                        |
+----------------------------------------+----------------------------------------------------------+--------------------------------------------------------+
| ``quark-install``                      | Sets up or confirms the ``amd-quark`` package, the       | "install Quark", "pip install amd-quark", "set up      |
|                                        | dependencies it relies on, and the ``onnxruntime`` /     | onnxruntime for Quark", "onnxruntime-gpu vs            |
|                                        | ``onnxruntime-gpu`` / ROCm build that matches your       | onnxruntime"                                           |
|                                        | accelerator.                                             |                                                        |
+----------------------------------------+----------------------------------------------------------+--------------------------------------------------------+
| ``quark-onnx-shapeshifter-run``        | Applies ShapeShifter graph passes to a ``.onnx`` model   | "run ShapeShifter on my .onnx",                        |
|                                        | via the ``quark-cli shapeshifter`` CLI or a ShapeShifter | "apply an ``onnx_`` pass", "fold batch norm /          |
|                                        | YAML: preprocessing (fold BatchNorm, simplify, convert   | simplify / convert opset / fuse LayerNorm on my        |
|                                        | opset, fuse LayerNorm) before quantization and           | ONNX model", "preprocess/postprocess my .onnx"         |
|                                        | postprocessing (Q/DQ cleanup, scale alignment, XINT8 /   |                                                        |
|                                        | NPU adaptation) after.                                   |                                                        |
+----------------------------------------+----------------------------------------------------------+--------------------------------------------------------+
| ``quark-onnx-ptq``                     | Runs the full ONNX PTQ pipeline: intake, planning,       | "quantize my .onnx", "quantize yolov8/resnet50 with    |
|                                        | calibration-script generation, manifest, and confirmed   | XINT8/A8W8/BFP16", "can Quark quantize this .onnx",    |
|                                        | execution for schemes such as XINT8, A8W8, BFP16, and    | "what opset is this"                                   |
|                                        | MXFP\*. Asked only whether a model can be quantized, it  |                                                        |
|                                        | stops after the model analysis (opset / IR version, I/O  |                                                        |
|                                        | shapes, op-type histogram, existing QDQ, target          |                                                        |
|                                        | compatibility).                                          |                                                        |
+----------------------------------------+----------------------------------------------------------+--------------------------------------------------------+
| ``quark-onnx-accuracy-tuning``         | Tunes quantization against your own evaluator and        | "my Quark-quantized .onnx lost accuracy", "tune        |
|                                        | dataset: reproduces the float accuracy, searches unique  | it with my own evaluator and dataset", "meet a 1%      |
|                                        | configs cheapest-first with early stop at a target,      | accuracy-drop target"                                  |
|                                        | optionally fine-tunes with AutoSearchPro, and logs every |                                                        |
|                                        | config with its accuracy.                                |                                                        |
+----------------------------------------+----------------------------------------------------------+--------------------------------------------------------+
| ``quark-onnx-autosearch-pro``          | Drives ``quark.onnx.AutoSearchPro`` (Optuna-based        | "auto search", "tune quantization", "find best quant   |
|                                        | hyperparameter search) to find the best activation /     | config", "ADVANCED_SEARCH / XINT8_SEARCH / A8W8_SEARCH |
|                                        | weight spec, calibration method, and tuning params.      | / A16W8_SEARCH for my .onnx"                           |
+----------------------------------------+----------------------------------------------------------+--------------------------------------------------------+
| ``quark-onnx-subgraph-partitioner``    | Partitions an ONNX graph into named functional           | "partition my ONNX model", "generate a subgraph        |
|                                        | subgraphs and writes ``subgraph_partition.json`` for     | JSON", "group layers for AMP"                          |
|                                        | mixed-precision quantization, profiling, or partial      |                                                        |
|                                        | deployment.                                              |                                                        |
+----------------------------------------+----------------------------------------------------------+--------------------------------------------------------+
| ``quark-onnx-result-validator``        | Inspects a quantized ``model.onnx`` (and                 | "validate ONNX quantization result", "verify ONNX      |
|                                        | ``model.onnx_data``) to confirm QDQ insertion and        | initializers", "did QDQ insertion happen"              |
|                                        | initializer byte-identity on non-quantized tensors.      |                                                        |
+----------------------------------------+----------------------------------------------------------+--------------------------------------------------------+
| ``quark-onnx-debug``                   | Diagnoses failed install, calibration, quantization,     | "Quark ONNX error", "quantize_static failed",          |
|                                        | custom-op compilation, or export attempts.               | "CUDAExecutionProvider not available", "custom op      |
|                                        |                                                          | library load failed"                                   |
+----------------------------------------+----------------------------------------------------------+--------------------------------------------------------+

.. _onnx-skills-runtime:

Runtime requirements
--------------------

What each skill needs beyond a compatible ``amd-quark``:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Skill
     - Requirement
   * - ``quark-env-preflight``, ``quark-install``
     - None. Both run against a bare environment.
   * - ``quark-onnx-ptq``, ``quark-onnx-debug``, ``quark-onnx-result-validator``,
       ``quark-onnx-shapeshifter-run``, ``quark-onnx-subgraph-partitioner``
     - ``onnx``, and exactly one ``onnxruntime`` variant matching the accelerator.
   * - ``quark-onnx-autosearch-pro``
     - The ONNX requirements plus ``optuna``.
   * - ``quark-onnx-accuracy-tuning``
     - The ONNX requirements and your own reader and evaluator; ``optuna`` and PyTorch only for the
       optional fine-tune stage.

Before a skill acts
-------------------

A skill shows its assumptions, the exact commands, the paths they change, and the expected outputs,
then waits for your explicit approval before it installs packages, overwrites or deletes files,
runs a quantization, or writes a script. Reading and inspecting needs no approval. Approving a plan is
not approving its execution, and a skill reports what it observed rather than trusting an exit code.
When it is blocked, it says why, proposes the smallest safe fix, and names the step to resume from.
These are the :ref:`safety gates <agent-skills-safety-gates>` every Quark skill follows.

Walkthrough: quantize an ONNX model end to end
----------------------------------------------

In this example we take ``resnet50.onnx``, quantize it to ``XINT8``, and verify the output. Only the
lines prefixed with ``You`` are things you type; the agent takes care of the rest.

**1. (Optional) Confirm your environment is ready.**

.. code-block:: text

   You: Check my environment and make sure Quark is ready to quantize an ONNX model.

The agent invokes ``quark-env-preflight`` (pulling in ``quark-install`` to fill any gaps, including the
``onnxruntime`` build), then summarizes your GPU, the CUDA / ROCm stack it detected, the
``onnxruntime`` build in place, and whether ``amd-quark`` imports without errors.

**2. (Optional) Analyze the model.**

.. code-block:: text

   You: Analyze resnet50.onnx and tell me whether it can be quantized.

This triggers ``quark-onnx-ptq``, which stops after the model analysis because you only asked whether
the model can be quantized. It returns the opset / IR version, the shapes and dtypes of every input and
output, a histogram of op types, the count of quantizable ops, whether external-data crosses the 2 GB
threshold, whether QDQ nodes are already in the graph, and the deployment targets (CPU / CUDA / ROCm /
AMD NPU) the model supports.

**3. Ask for the quantization.**

.. code-block:: text

   You: Quantize resnet50.onnx to XINT8.

Here ``quark-onnx-ptq`` continues past the analysis. After studying the model it lays out a plan plus the
precise calibration script it intends to run — covering the calibration data, the quant scheme, the
chosen execution provider, and the output location — and then pauses for your approval.

**4. Confirm execution.**

Because quantization is an expensive step, the skill **holds for your explicit confirmation** before it
proceeds. Once you approve, it runs the script and tells you where the quantized model was written.

**5. Validate the result.**

.. code-block:: text

   You: Validate the quantized model.

This routes to ``quark-onnx-result-validator``, which checks that the output is well-formed: it looks for
QDQ / ``com.amd.quark`` custom ops, confirms the auxiliary files were copied consistently, compares model
metadata after dropping quantization-only opset entries, and verifies that the non-quantized initializers
are byte-for-byte unchanged.

When a single fixed scheme is not enough and you want to push accuracy as far as it will go, ask for an
automated search instead:

.. code-block:: text

   You: Auto search the best quant config for resnet50.onnx targeting XINT8.

That request goes to ``quark-onnx-autosearch-pro``, which performs an Optuna-driven exploration across
activation / weight specs, calibration methods, and tuning knobs (CLE, AdaRound / AdaQuant, FastFinetune),
drawing on built-in presets such as ``ADVANCED_SEARCH``, ``XINT8_SEARCH``, ``A8W8_SEARCH``, and
``A16W8_SEARCH``.

.. _onnx-skills-common-tasks:

Common tasks and which skill handles them
-----------------------------------------

- **Check hardware / readiness** → ``quark-env-preflight``
- **Install Quark** → ``quark-install``
- **Install / fix the ONNX Runtime build** → ``quark-install``
- **See whether a model is supported and what will be quantized** → ``quark-onnx-ptq`` (it stops after the model analysis)
- **Preprocess / postprocess a .onnx graph (fold BatchNorm, simplify, convert opset, fuse LayerNorm, align Q/DQ for XINT8 / NPU)** → ``quark-onnx-shapeshifter-run``
- **Quantize a .onnx model (XINT8 / A8W8 / BFP16 / MXFP\*)** → ``quark-onnx-ptq``
- **Find the best quant config automatically** → ``quark-onnx-autosearch-pro``
- **Split a model into named blocks for mixed precision** → ``quark-onnx-subgraph-partitioner``
- **Recover accuracy against your own metric, or meet an accuracy target** → ``quark-onnx-accuracy-tuning``
- **Check a quantized model is structurally correct** → ``quark-onnx-result-validator``
- **Diagnose a failed install / calibration / quantization run** → ``quark-onnx-debug``

There is no need to commit this table to memory: describe what you are after and the agent selects the
skill. It is laid out here only so the routing stays transparent.
