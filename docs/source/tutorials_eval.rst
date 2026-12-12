.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

Quark Eval Tutorials
====================

.. warning::

   Quark Eval is an **experimental** feature. It lives in ``quark.experimental.eval`` and its APIs, command line
   and file formats may change or be removed without notice. Install it with ``pip install "amd-quark[eval]"``.

These notebooks run :doc:`Quark Eval <eval/index>` end to end. You can find them in ``tutorials/eval`` of
``amd_quark.zip`` (refer to :doc:`Installation Guide <install>`) and of the AMD Quark repository. Each notebook writes
the files it needs, so it runs from any folder.

.. toctree::
   :hidden:
   :caption: Quark Eval Tutorials
   :maxdepth: 1

   tutorials/eval/lm-eval
   tutorials/eval/swe-bench

* :doc:`lm-evaluation-harness <tutorials/eval/lm-eval>`: evaluates a small model on a built-in task, then on a
  custom task scored by a custom metric. It runs on a CPU and downloads the model and the dataset.
* :doc:`SWE-bench <tutorials/eval/swe-bench>`: has an agent fix real GitHub issues with your model, then grades the
  fixes. It needs Docker and an OpenAI-compatible model server that supports tool calling.
