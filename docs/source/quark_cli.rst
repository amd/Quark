.. Copyright (C) 2025 - 2026, Advanced Micro Devices, Inc. All rights reserved.

Quark Command Line Interface (CLI)
==================================

The Quark command-line interface (CLI) provides tools for interacting with the Quark framework.

``quark-cli eval`` evaluates models on benchmarks with Quark Eval, an experimental feature; see :doc:`eval/index`.

Recipes
-------

A subcommand can be made of *recipes*: small, tested ways to do one thing, each run as

.. code-block:: bash

   quark-cli <subcommand> <recipe> [flags]

Each recipe has typed flags with checked values, a list of the combinations it was validated on,
answers in JSON for scripts and agents, and a pinned environment of its own. Two subcommands are
made of recipes: ``torch-llm-ptq`` (see :ref:`quark-cli-torch-llm-ptq`) and ``skill``, the commands
Quark's agent skills ship (see :ref:`quark-cli-skill`). The other subcommands (``onnx-ptq``,
``shapeshifter``, ``eval``, ...) work as before.

The same recipes can be used from Python; see :doc:`CLI APIs <autoapi/cli_apis>`.

Finding a recipe and its options
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   quark-cli torch-llm-ptq --help                  # the recipes of a subcommand
   quark-cli torch-llm-ptq llama --help            # a recipe's flags, examples and validated models
   quark-cli torch-llm-ptq llama --list-supported  # the combinations it was validated on
   quark-cli torch-llm-ptq llama --describe        # everything above, as JSON

``--check`` says whether a combination is supported before anything runs. It exits with ``0``, or
with ``3`` and the closest supported combinations:

.. code-block:: bash

   quark-cli torch-llm-ptq llama --quant-scheme nvfp4 --algo awq --check

A combination that is not in the list is refused the same way when you run it, before anything is
downloaded or installed.

Running a recipe
^^^^^^^^^^^^^^^^

.. code-block:: bash

   quark-cli torch-llm-ptq llama --model-dir meta-llama/Llama-3.2-1B --output-dir llama-fp8 \
     --quant-scheme fp8 --kv-cache-dtype fp8

``--dry-run`` checks the request and prints what would run, and where, without installing or
running anything. To check the model type it reads the model's ``config.json``: for a Hugging Face
model id that file (a few KB) is downloaded into the Hugging Face cache.

Where a recipe runs
^^^^^^^^^^^^^^^^^^^

By default a recipe runs in its own pinned environment: a virtual environment built with
`uv <https://docs.astral.sh/uv/>`_ from the locked packages of its subcommand
(``pyproject.toml`` + ``uv.lock``), with PyTorch for the accelerator detected on this machine and
the released ``amd-quark`` this ``quark-cli`` belongs to. A recipe that a later Quark no longer
updates is *frozen* on the release it was validated with: its environment holds that release, so it
keeps working the same after you upgrade. The first run builds the environment, which downloads
several gigabytes, and asks before it does; later runs reuse it.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Option
     - Runs the recipe
   * - (default)
     - In its pinned environment. In text mode on a terminal, ``quark-cli`` asks before building
       it. With ``--format json``, or without a terminal, it never asks: ``--yes`` approves in
       advance, and without it nothing is installed and the command exits with ``4``.
   * - ``--no-venv``
     - In the current Python environment, as it is: nothing is installed. It must already have
       ``amd-quark``, PyTorch and the recipe's packages. Use it to run a Quark checkout or a build of
       your own.
   * - ``--venv PATH``
     - In a virtual environment you prepared, as it is: nothing is installed there.

The pinned environment takes ``amd-quark`` from a package index, so a Quark checkout or local build
cannot run in it: use ``--no-venv`` or ``--venv PATH`` for those (a frozen recipe is the exception,
as its environment brings its own release). A nightly build of Quark needs the nightly index in
``UV_INDEX``.

Environment variables:

* ``QUARK_CLI_CACHE``: where the environments and logs go. Default: ``~/.cache/quark-cli`` on Linux
  (``$XDG_CACHE_HOME/quark-cli`` when set), ``~/Library/Caches/quark-cli`` on macOS,
  ``%LOCALAPPDATA%\quark-cli`` on Windows.
* ``QUARK_CLI_ACCELERATOR``: ``cpu``, ``cuda`` or ``rocm``, to choose the PyTorch build instead of
  detecting it.

Output for scripts and agents
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``--format json`` every recipe command (``quark-cli <subcommand> <recipe> ...``) prints
exactly one JSON object on stdout, errors included, a mistyped recipe name too (exit code ``2``);
logs and the recipe's own output go to stderr. ``--help`` prints text, and the previous commands of
a subcommand (``quark-cli torch-llm-ptq --model_dir ...``) keep their own text output.

.. code-block:: json

   {"schema_version": 1, "kind": "result", "data": {"status": "succeeded", "exit_code": 0, "...": "..."}}

``kind`` is ``describe``, ``supported``, ``check``, ``plan`` (``--dry-run``), ``result`` or
``error``. Each run also writes a run directory, ``<output-dir>/.quark-cli/<recipe>-<time>-<id>/``:

* ``plan.json``: what was approved and run;
* ``result.json``: the result, with the artifacts, the metrics and the error, if any;
* ``events.jsonl``: one JSON event per line (``progress``, ``artifact``, ``metric``), to follow a
  long run;
* ``params.json``: the parameters the recipe process read, when it runs in a virtual environment;
* ``error.log``: the traceback, when the recipe raised an unexpected exception.

What the recipe prints goes to the terminal (stdout in text mode, stderr with ``--format json``).
From the Python API, which prints nothing, it goes to ``output.log`` in the run directory.

From Python
^^^^^^^^^^^

Everything a recipe command does is a call of :py:mod:`quark.experimental.cli.api`: flags are keyword
arguments named after the recipe's fields (``--quant-scheme`` is ``quant_scheme=``, a list flag takes a
list), answers are objects, and errors are exceptions with the exit code the command would give
(:doc:`CLI APIs <autoapi/cli_apis>`).

.. code-block:: python

   from quark.experimental.cli import api as qcli
   from quark.experimental.cli.core.errors import UnsupportedError

   qcli.check("torch-llm-ptq", "llama", quant_scheme="int4_wo_128", algo=["rotation", "gptq"]).ok  # --check: True

   plan = qcli.plan(                     # --dry-run: validates, installs and runs nothing
       "torch-llm-ptq",
       "llama",
       environment="current",            # this interpreter, as --no-venv; the default is the recipe's own
       model_dir="meta-llama/Llama-3.2-1B",
       output_dir="llama-w4",
       quant_scheme="int4_wo_128",
       algo=["rotation", "gptq"],
       num_calib_data=128,
   )
   result = qcli.run(plan)               # the managed environment needs yes=True to be built
   print(result.status, result.metrics["perplexity"], result.artifacts["model"], result.run_dir)

``plan()`` raises ``UnsupportedError`` (exit code ``3``) for a combination outside the supported ones
and ``ValidationError`` (``2``) for an invalid value, before anything runs; a recipe that fails while
running returns a result whose ``status`` is ``failed``, with ``result.error``.

Agent skills
^^^^^^^^^^^^

The ``quark-torch-ptq`` agent skill quantizes a model through the recipe of its model type when the
installed Quark has one: the recipe named after ``model_type`` in ``config.json``, in lowercase with
dashes for underscores (``llama`` for Llama models). When ``quark-cli torch-llm-ptq <recipe>
--describe`` exits ``2``, there is no such recipe and the skill uses the flat command. It drives a
recipe only through the answers above:

* ``--describe`` and ``--list-supported`` give the choices it plans with;
* ``--check`` is kept in the plan the user confirms;
* the ``--dry-run`` answer is kept in the run manifest the user approves; building the recipe's
  environment is part of that approval, and only then does the command get ``--yes``;
* the run is followed through ``events.jsonl`` and read from the JSON result and the exit code.

The skill's own instructions for this are in its directory,
``skills/quark-torch-ptq/references/recipe-command.md``, because a skill is installed as one
self-contained directory of Markdown files that the agent reads.

A skill can also ship commands of its own, run as ``quark-cli skill <skill-name>-<command>``; see
:ref:`quark-cli-skill`.

Exit codes
^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 10 90

   * - Code
     - Meaning
   * - 0
     - Succeeded.
   * - 1
     - Framework or environment failure: uv missing, an install failed, another run writing the same
       output directory.
   * - 2
     - Invalid value or flag, unknown recipe.
   * - 3
     - Not supported: the combination is not in the list, or the model is of another type.
   * - 4
     - The environment must be installed and nobody approved it (``--yes``).
   * - 5
     - The recipe failed: the error is in the result (and ``result.json``), with the traceback in
       ``error.log`` when the recipe raised an unexpected exception.
   * - 130
     - Interrupted (Ctrl-C).

.. _quark-cli-torch-llm-ptq:

torch-llm-ptq
-------------

Post-training quantization of LLMs from Hugging Face checkpoints. ``quark-cli torch-llm-ptq --help``
lists the recipes.

quark-cli torch-llm-ptq llama
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Quantizes Llama-family checkpoints with the configuration of Quark's ``llama`` LLM template, exports
them as safetensors and, unless ``--no-evaluate`` is given, reports their WikiText-2 perplexity.

.. code-block:: bash

   quark-cli torch-llm-ptq llama --model-dir meta-llama/Llama-3.2-1B --output-dir llama-fp8 \
     --quant-scheme fp8 --kv-cache-dtype fp8
   quark-cli torch-llm-ptq llama --model-dir meta-llama/Llama-3.2-1B --output-dir llama-w4 \
     --quant-scheme int4_wo_128 --algo awq --dataset pileval_for_awq_benchmark --num-calib-data 128

Supported combinations (``--list-supported``):

.. quark-cli-support:: torch-llm-ptq llama

They are every combination the previous ``torch-llm-ptq`` command ran on a Llama checkpoint: each
one runs and gives the previous command's perplexity on ``JackFram/llama-68m``, and one of each family
was measured on ``unsloth/Llama-3.2-1B``. ``--help`` also offers schemes and algorithms that are in
none of them, because they fail with the previous command as well: ``bf16``, ``bfp16``,
``amdfp4_global16``, ``amdfp4_global32`` and the ``gguf_*`` schemes (their weights cannot be exported as
safetensors; use the GGUF flow). ``autoround`` is not in them yet either: it runs with the per-group
``int4``/``uint4`` and MXFP4 schemes, and refuses the others.

* A checkpoint whose ``model_type`` is not ``llama`` is refused with exit code ``3``, before the
  environment is built when its ``config.json`` can be read.
* MXFP4 schemes with AutoSmoothQuant need a ``float16`` or ``bfloat16`` checkpoint: the MXFP4 kernel
  refuses ``float32`` inputs.
* AWQ and GPTQ pass every calibration sample through a layer at once: with the default 512 samples
  of 512 tokens, AWQ runs out of memory on an 80 GB GPU even for a 1B model. Give them fewer
  samples, for example ``--num-calib-data 128``.
* The recipe does not run code that ships with the model unless ``--trust-remote-code`` is given.
* Without ``--exclude-layers`` the template's exclusions apply (``lm_head``).
* ``--algo`` takes several algorithms, run in the order given (``--algo rotation gptq``); the
  supported combinations list which sequences were validated.
* ``--exclude-layers`` with no pattern quantizes every layer, ``lm_head`` included.
* ``--layer-quant-scheme PATTERN=SCHEME`` (repeatable), ``--multi-device`` and ``--template-file``
  carry the previous command's per-layer schemes, multi-device placement and custom templates. The
  supported combinations do not cover their effect, ``--multi-device`` runs without ``--algo``, and
  ``--template-file`` takes a template of the ``llama`` model type, for that run only.

One path per model
^^^^^^^^^^^^^^^^^^

Without a recipe name, ``quark-cli torch-llm-ptq --model_dir ...`` runs the previous
``torch-llm-ptq`` command, with its own flags (``quark-cli torch-llm-ptq --model_dir <model> --help``),
for the models that have no recipe yet. A model that has a recipe is quantized only through it: the
previous command refuses a Llama checkpoint with exit code ``3`` and names the recipe. The recipe
takes every option the previous command took for a Llama model; a combination outside its supported
combinations is refused with exit code ``3``.

.. _quark-cli-skill:

skill
-----

``quark-cli skill <skill-name>-<command>`` runs a command that one of Quark's agent skills (see the
:doc:`PyTorch <pytorch/agent_skills_torch>` and :doc:`ONNX <onnx/agent_skills_onnx>` guides) ships in
its own directory; a skill can ship several. It is a
recipe like any other: typed flags, ``--describe``, ``--format json``, the exit codes above and a
pinned environment. ``quark-cli skill --help`` lists the commands. Each command runs the skill's own
scripts, so the skill also works without it.

The pinned environment of a skill command is built from the locked packages in the skill's ``cli/``
directory, as for any recipe (see `Where a recipe runs`_). A skill command has no output directory,
so its run directory is under the ``quark-cli`` cache, in
``runs/skill/<skill-name>-<command>-<time>-<id>/``.
How to add a command to a skill is in :ref:`agent-skills-cli-command`.

quark-cli skill quark-torch-ptq-validate
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Checks a quantized Hugging Face checkpoint against the checkpoint it was quantized from, with the
four checks the ``quark-torch-ptq`` skill validates its output with.

.. code-block:: bash

   quark-cli skill quark-torch-ptq-validate --quantized-model-dir llama-fp8 \
     --source-model-dir Llama-3.2-1B
   quark-cli skill quark-torch-ptq-validate --step md5 --quantized-model-dir llama-fp8 \
     --source-model-dir Llama-3.2-1B --exclude '*lm_head*'
   quark-cli skill quark-torch-ptq-validate --step self-test

.. list-table::
   :header-rows: 1
   :widths: 15 55 30

   * - ``--step``
     - Checks
     - Needs
   * - ``fuzzy``
     - The tensor names and data types of the quantized checkpoint, summarized as patterns.
     - ``--quantized-model-dir`` with safetensors files
   * - ``auxiliary``
     - The files other than the weights (tokenizer, generation configuration, ...) are copied
       unchanged. ``--ignore`` lists file patterns not to compare.
     - both directories
   * - ``config``
     - ``config.json`` is unchanged apart from the quantization settings.
     - both directories
   * - ``md5``
     - The tensors that must not be quantized are byte-identical. Their name patterns are
       ``--exclude``, else the modules the quantized ``config.json`` lists in
       ``quantization_config.exclude``, as a Quark export does. ``--max-samples`` limits how many
       tensors it reads, and ``--seed`` sets which.
     - both directories with safetensors files, and exclude rules

* ``--step all``, the default, runs the four checks cheapest first: ``fuzzy``, ``auxiliary``,
  ``config``, ``md5``. ``--step self-test`` checks that the skill's scripts are intact.
* ``--quantized-model-dir`` is required, except for ``self-test``. With ``--step all``, a check
  whose other inputs are missing (``--source-model-dir``, exclude rules, safetensors files) is
  skipped, never passed: it is reported as a ``skipped`` progress event, with the reason, in
  ``events.jsonl``. With a single ``--step``, a missing directory or missing exclude rules are an
  error (exit code ``2``) before anything runs. Exclude rules are never guessed.
* Each check that ran writes its report to the run directory as ``<check>.json``, listed under
  ``artifacts``; it is the JSON the skill's ``scripts/run_validation.py`` prints. The metrics are
  ``<check>_ok`` (``1.0`` or ``0.0``) and ``fuzzy_patterns``, the number of patterns;
  ``--step self-test`` reports ``self_test_ok``.
* Exit code ``0`` means the checks ran, not that they passed: read each ``<check>_ok``. A check that
  fails is a finished run, not an error.
* Its pinned environment holds ``amd-quark`` and its requirements, without PyTorch: the first run
  builds it in under a minute and takes several hundred MB. The checks themselves use only the
  Python standard library, so ``--no-venv`` also runs them in any Python environment with
  ``amd-quark``.

.. toctree::
   :hidden:
   :caption: Getting Started with AMD Quark
   :maxdepth: 1

   Shapeshifter <quark_shapeshifter>
   Writing quark-cli Recipes <quark_cli_recipes>
