.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

AMD Quark Eval APIs
===================

.. warning::

   Quark Eval is an **experimental** feature. It lives in ``quark.experimental.eval`` and its APIs, command line
   and file formats may change or be removed without notice. Install it with ``pip install "amd-quark[eval]"``.

Everything ``quark-cli eval`` does is available from Python, with typed results and exceptions instead of files and
exit codes. The command line and the evaluators are described in :doc:`/eval/index`.

**User facing APIs:**

.. toctree::
   :hidden:
   :caption: Quark Eval APIs
   :maxdepth: 1

   Python API <../eval/python_api>
   API Reference <../eval/api>

* :doc:`Python API <../eval/python_api>`: ``Evaluator``, requests, plans and results, with examples.
* :doc:`API Reference <../eval/api>`: every public module, generated from its docstrings.
