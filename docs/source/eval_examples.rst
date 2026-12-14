.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

Quark Eval Examples
===================

.. warning::

   Quark Eval is an **experimental** feature. It lives in ``quark.experimental.eval`` and its APIs, command line
   and file formats may change or be removed without notice. Install it with ``pip install "amd-quark[eval]"``.

:doc:`Quark Eval <eval/index>` runs benchmarks described in a configuration file. The examples are such files. You
can find them in ``examples/eval`` of ``amd_quark.zip`` (refer to :doc:`Installation Guide <install>`) and in
``eval/examples`` of the AMD Quark repository. Do a dry run first to see what an example would run:

.. code-block:: bash

   quark-cli eval run --config examples/eval/echo.yaml --dry-run
   quark-cli eval run --config examples/eval/echo.yaml

Most examples evaluate a model server you already run: set its address and model name in the file first. Some
start the model server themselves, in a container or from a virtual environment Quark Eval builds.

.. list-table::
   :header-rows: 1
   :widths: 30 45 25

   * - Example
     - What it runs
     - Guide
   * - ``echo.yaml``
     - A stand-in backend that needs no model: checks the installation.
     -
   * - ``bfcl_simple.yaml``
     - The Berkeley Function Calling Leaderboard (BFCL), against your model server.
     - :doc:`eval/getting_started_bfcl`
   * - ``swebench_lite.yaml``, ``swebench_lite_docker.yaml``
     - SWE-bench Lite, against your model server or a vLLM server Quark Eval starts in a container. Needs Docker.
     - :doc:`eval/getting_started_swebench`
   * - ``evalscope.yaml``
     - GSM8K through EvalScope, against your model server.
     - :doc:`eval/evalscope`
   * - ``evalscope_gpqa_diamond.yaml``, ``evalscope_aime26.yaml``, ``evalscope_mmlu_pro.yaml``,
       ``evalscope_ifbench.yaml``, ``evalscope_scicode_verified.yaml``, ``evalscope_aa_lcr.yaml``,
       ``evalscope_mmmu_pro_standard.yaml``, ``evalscope_mmmu_pro_vision.yaml``
     - One frontier benchmark each, through EvalScope, against your model server. SciCode-Verified needs Docker,
       AA-LCR an LLM judge, MMMU-Pro a vision-language model.
     - :doc:`eval/evalscope`
   * - ``frontier_stage1.yaml``
     - All the frontier benchmarks above in one run, against a vLLM server Quark Eval starts in a container.
     - :doc:`eval/evalscope`
   * - ``harbor_terminal_bench_2_1.yaml``, ``harbor_terminal_bench_4_0.yaml``
     - Terminal-Bench through Harbor, against your model server. Needs Docker.
     - :doc:`eval/harbor_workflow`
   * - ``pier_deepswe.yaml``
     - DeepSWE through Pier, against your model server. Needs Docker.
     - :doc:`eval/pier`
   * - ``api_humaneval.yaml``
     - HumanEval through lm-evaluation-harness, against your model server.
     -
   * - ``multi.yaml``, ``three.yaml``, ``real_multi.yaml``, ``repeated_backend.yaml``
     - Several evaluations in one run: several backends, or one backend on two models.
     -
   * - ``vllm_subprocess.yaml``, ``vllm_docker.yaml``, ``sglang_docker.yaml``, ``two_servers.yaml``
     - lm-evaluation-harness against a model server Quark Eval starts for the run: vLLM from its own virtual
       environment, or vLLM and SGLang in containers. Needs a GPU.
     -

``quark_ext`` is a bundle of custom extensions (a metric and a task for lm-evaluation-harness) that ``multi.yaml``
uses. Every field of a configuration file is described in :doc:`eval/overview`.
