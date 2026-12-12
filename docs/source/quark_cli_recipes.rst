.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

Writing quark-cli Recipes
=========================

A recipe is one workflow for one model family, run as ``quark-cli <subcommand> <recipe> [flags]``
(see :doc:`quark_cli`). It is a folder with a ``recipe.py``; its family, the subcommand's folder,
provides the parameters every recipe shares and the environment. The classes used below are
described in :doc:`CLI APIs <autoapi/cli_apis>`.

.. code-block:: text

   quark/experimental/cli/subcommands/
     <family>/                   e.g. torch_llm_ptq/ for the subcommand torch-llm-ptq
       __init__.py
       command.py                the subcommand: a RecipeCommand, registered in main.py
       params.py                 the Params every recipe of the family shares
       template.py               torch-llm-ptq: template_recipe(), for a model Quark's LLMTemplate knows
       pyproject.toml, uv.lock   the family's environment: exact pins, cpu/cuda/rocm extras
       <recipe>/                 e.g. llama/ for the recipe llama; fail_hard/ for fail-hard
         __init__.py
         recipe.py               recipe = Recipe(...), with a module docstring

The recipe
----------

A model type with a built-in LLM template
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When Quark has a built-in LLM template for the model type (``LLMTemplate.get("<model_type>")``
returns one), the ``torch-llm-ptq`` recipe for that model type does not write ``run()`` or
``validate()``. ``template_recipe()`` provides both, and they are the same for every model type:
check the model type, load the model, calibrate when the configuration needs data, quantize, export
and evaluate. The recipe declares only its choices and the combinations it validated. This is the
whole ``torch_llm_ptq/qwen2/recipe.py``, after its docstring:

.. code-block:: python

   from typing import Annotated, Literal

   from quark.experimental.cli.core.support_matrix import SupportMatrix
   from quark.experimental.cli.subcommands.torch_llm_ptq.template import (
       TemplateParams, algo_field, kv_cache_field, one_or_more, scheme_field, template_recipe,
   )

   TEMPLATE = "qwen2"  # config.json's model_type, the key of LLMTemplate.get


   class Qwen2Params(TemplateParams):
       quant_scheme: Literal["fp8", "int4_wo_128"] = scheme_field()
       algo: Annotated[list[Literal["awq"]], one_or_more] | None = algo_field()
       kv_cache_dtype: Literal["fp8"] | None = kv_cache_field()


   recipe = template_recipe(
       TEMPLATE,
       Qwen2Params,
       SupportMatrix.product(quant_scheme=["fp8"], algo=[None], kv_cache_dtype=[None, "fp8"])
       | SupportMatrix.product(quant_scheme=["int4_wo_128"], algo=[["awq"]], kv_cache_dtype=[None]),
       examples=("quark-cli torch-llm-ptq qwen2 --model-dir Qwen/Qwen2.5-0.5B --output-dir q-fp8 --quant-scheme fp8",),
       validated_on=("Qwen/Qwen2.5-0.5B",),
   )

The recipe is named after the template, dashes for underscores (``qwen3_moe`` is ``qwen3-moe``, in
``qwen3_moe/``), and refuses a checkpoint of any other model type. ``torch_llm_ptq/llama/recipe.py``
is the reference. The choices are the narrowed ``Literal`` types; the allowlist picks the validated
combinations of them. A model whose run differs (another loader, extra steps) writes its own
``run`` and ``validate`` as below.

Any recipe
^^^^^^^^^^

A recipe of another family, or one with its own ``run``, defines ``recipe = Recipe(...)``:

* **The module docstring** says what the recipe does; it is the recipe's page in the API reference.
* **name**: lowercase kebab-case, starting with a letter. The folder is the name with dashes as
  underscores (``fail-hard`` lives in ``fail_hard/``), so that it is a Python package; a
  ``fail-hard/`` folder is not found.
  A ``torch-llm-ptq`` recipe is named after the model type it quantizes (``model_type`` in lowercase,
  dashes for underscores), also when it has a ``run()`` of its own: the ``quark-torch-ptq`` skill
  looks for a model's recipe by that name, and ``template_recipe()`` names a template recipe so.
* **Params**: subclass the family's (``TorchLLMParams``) and add at most 10 fields of your own. Use
  ``Literal[...]`` for choices, and ``PositiveInt``, ``OutputDir`` and ``ExistingDir`` for checked
  values. A field's ``description`` is its help text. No aliases, and no field named like a
  quark-cli option (``check``, ``format``, ``venv``, ...).
* **support**: the combinations you validated, built with ``SupportMatrix.product(...) | ...``.
  Any other combination is refused with exit code ``3`` before anything runs.
* **run(params, ctx)**: import heavy packages (torch, transformers, ``quark.torch``) inside it, never
  at module level, because ``quark-cli`` imports the module to build its flags. Reach everything slow
  through ``quark.experimental.cli.shared`` (model loading, calibration data, quantization
  configuration, export, evaluation), so the tests can replace it. Report with
  ``ctx.progress(...)``, ``ctx.artifact(...)`` and ``ctx.metric(...)``; raise ``UnsupportedError``
  or ``ValidationError`` for a request you refuse.
* **validate(params)** (optional): a quick check the list of combinations cannot express, run before
  any environment is built. A template recipe refuses another model type from its ``config.json``.
* **examples** and **validated_on**: at least one example command (the tests run each one as a dry
  run) and the models the combinations were validated on.
* A ``torch-llm-ptq`` recipe pins its Quark LLM template in a module-level
  ``TEMPLATE = "<model_type>"``; the tests use a model of that type.
* **Transition fields**: options of the previous command a recipe keeps for now, until it is decided
  whether they stay (``torch-llm-ptq`` has none: its family's ``Params`` carry every option of the
  previous command as regular fields). Declare them with
  ``core.params.transition(...)`` in the family's ``Params``: ``--help`` shows ``[transition]``,
  ``--describe`` shows ``"transition": true``, the supported combinations do not cover them, and the
  lint allows at most 5. Once several recipes rely on one, make it a regular field higher in the
  ``Params`` hierarchy.

Document the recipe in :doc:`quark_cli`: what it does, an example, its supported combinations and
what to know before running it. The combinations come from the allowlist, so they never drift:

.. code-block:: rst

   Supported combinations (``--list-supported``):

   .. quark-cli-support:: torch-llm-ptq llama

renders a table headed by the flags, one line per block of combinations, and the ``validated_on``
models. A recipe needs no other change: ``quark-cli <subcommand> --help``
and the Python API list it as soon as its folder exists.

Its environment
---------------

The recipe uses its family's ``pyproject.toml`` + ``uv.lock``. If it needs packages the family's
base lacks, add an extra named after the recipe to the family's ``pyproject.toml`` (exact pins), set
``extras=("<name>",)`` in the ``Recipe``, and run ``uv lock`` in the family's folder. If it cannot
share the family's versions at all (for example a newer transformers), give the recipe's folder its
own ``pyproject.toml`` + ``uv.lock`` and say why in ``[tool.quark-cli] own-environment = "..."``:
the most specific environment wins, and the recipe gets its own virtual environment.

The project also decides which Quark the environment holds:

* **Current** (every project, until a recipe is frozen): it lists Quark's own requirements, the
  repository's ``requirements.txt`` as it is, instead of ``amd-quark``. The lock then holds exactly
  what the Quark it ships in needs, and ``quark-cli`` adds the user's ``amd-quark`` (the same
  release or nightly as ``quark-cli``) without dependencies, then checks with ``uv pip check`` that
  the lock had them all. A change to ``requirements.txt`` fails the recipe lint until every project
  repeats it and is locked again. A current project cannot name its own release: it does not exist
  yet while it is developed.
* **Frozen**: when a release stops updating a recipe, its folder gets its own project that requires
  ``amd-quark==<the last release that maintained it>``, locked with ``uv lock`` (the release exists by
  then). Its environment holds that Quark whatever the user has installed, and its code stays as it
  was. The earliest release a recipe can be frozen on is 0.14, the first with recipes.

Its tests
---------

``test/test_for_cli/recipes/test_recipes.py`` tests every recipe of a family that has fakes in
``recipe_kit.py``, with nothing to write: every supported combination runs with the slow parts
replaced, a combination outside the list is refused, the environment is planned and never built,
the recipe describes itself, and every example parses and plans. ``test_torch_llm_ptq_template.py`` also builds a real Quark config for every combination of every
template recipe. Add a ``test_<family>_<recipe>.py`` only for what is particular to the recipe (see
``test_torch_llm_ptq_llama.py``).

.. code-block:: bash

   pytest test/test_for_cli/recipes test/test_for_cli/lint            # the tests and the recipe lint
   quark-cli <subcommand> <recipe> --describe                          # what an agent sees
   quark-cli <subcommand> <recipe> --check --<column> <value> ...      # exit 0, or 3 with near matches
   quark-cli <subcommand> <recipe> ... --no-venv                       # a real run in your environment

The recipe lint
---------------

``test/test_for_cli/lint`` checks every recipe:

* ``recipe.py`` has at most 200 lines of code, and each helper at most 50 (longer ones go to
  ``shared``);
* no if/elif chain or ``match`` on a model family, model type, dtype or scheme: use separate recipes
  or a registry;
* no module-level import of heavy packages, no change to ``sys.path``, no import from another recipe,
  in any module of the recipe's folder;
* at most 10 parameters of its own, at most 15 from its family, and at most 5 transition fields;
* every supported combination is a valid value of its field;
* ``recipe.py`` has a module docstring, and a recipe in Quark appears in :doc:`quark_cli`, with its
  ``quark-cli-support`` table;
* the recipe and its family are Python packages (``__init__.py``);
* the environment is a ``pyproject.toml`` + ``uv.lock`` with exact pins, ``cpu``, ``cuda`` and
  ``rocm`` extras, and either Quark's own requirements (current) or an ``amd-quark`` release
  (frozen); no ``requirements.txt`` next to the recipe.

Migrating a model from the previous command
-------------------------------------------

The flat command of a subcommand (``quark-cli torch-llm-ptq --model_dir ...``) keeps serving the
models that have no recipe yet. Moving one model family to a recipe takes these steps, in this
order; ``llama`` went through all of them and is the example to compare with.

1. **List what the previous command offers for the model.** Read its flags
   (``quark-cli torch-llm-ptq --model_dir <model> --help``) and decide, for each, whether the recipe
   takes it as a regular field, as a transition field (see above), or not at all. What it does not
   take, users of that model lose: say so in the release notes. Kebab-case replaces underscores
   (``--num_calib_data`` is ``--num-calib-data``), and ``--no-evaluate`` replaces
   ``--skip_evaluation``.
2. **Write the recipe** (`The recipe`_). For a ``torch-llm-ptq`` model type with a built-in LLM
   template, the recipe is a ``template_recipe()`` call. Start from the combinations the previous command's tests and
   the CI already run on the model, so none of them loses its path.
3. **Validate every supported combination on a real model, on a GPU,** against the previous command,
   with ``tools/dev/validate_cli_recipe.py``, in the developer's environment and on the models you list
   in ``validated_on``. It runs each supported combination through the Python API (as ``--no-venv``
   does) and through the previous command, with the same model and settings. A combination passes when
   the recipe's WikiText-2 perplexity matches the previous command's within ``--tolerance`` (1% by
   default); one the previous command cannot run passes when its perplexity is at most
   ``--max-ratio`` (1.5 by default) times the unquantized model's (``--baseline``). Keep the
   combinations that pass. ``validation.md`` holds the table for the pull request: both perplexities,
   the verdict, the time, the failures and the environment.

   .. code-block:: bash

      python tools/dev/validate_cli_recipe.py torch-llm-ptq <recipe> --model-dir <model> \
        --set device=cuda --set num_calib_data=128 --baseline
      # only some combinations: --where quant_scheme=int4_wo_128 --where algo=awq (none is None)

   AWQ and GPTQ pass every calibration sample through a layer at once: use ``num_calib_data=128`` on
   an 80 GB GPU.
4. **Check the environment.** If the model needs packages the family's lock lacks, add an extra or a
   lock of the recipe's own (`Its environment`_). Then, with a released ``amd-quark`` installed (a
   checkout cannot go in the pinned environment), build it once with
   ``quark-cli <subcommand> <recipe> ... --yes`` to see that the lock installs.
5. **Test it.** The test kit already covers the recipe. If the CI has a small checkpoint of the model
   type, add rows of a real run on it, as ``test_tiny_llama_quantizes_and_exports`` does.
6. **Document it** in :doc:`quark_cli`: what it does, an example, the supported combinations (the
   ``quark-cli-support`` directive, above), and what to know before running it. The recipe lint fails until the command appears there.
7. **Close the previous path.** Add the model type to the family command's ``migrated``
   (``{"llama": "llama", "<model_type>": "<recipe>"}``): the previous command then refuses the model
   with exit code ``3`` and names the recipe. Before that, move every caller of the previous command
   on that model type to the recipe:

   * tests that run ``quark-cli <subcommand> --model_dir ...`` on such a checkpoint
     (``git grep -n "torch-llm-ptq"`` in ``test/``; the Tiny-LLM checkpoint of the CI is a Llama);
   * the CLI regression matrix (``.github/workflows/ci_quick_cli_regression.yml``,
     ``tools/ci/run_torch_llm_ptq_cli_model_regression_test.sh``);
   * other tools that run the previous command on that model type.

   The ``quark-torch-ptq`` agent skill and the direct PTQ of Quant-Perf need no change: the skill uses
   the recipe named after the model type when ``--describe`` finds it (``template_recipe()`` names
   it so, and ``test_torch_llm_ptq_skill_contract.py`` checks every recipe), and Quant-Perf accepts
   the recipe form of the command.
8. **Write the release note:** the new recipe, the model type the previous command now refuses, and
   anything users of that model lose.

A pull request that migrates a model passes ``pytest test/test_for_cli`` (framework, lint, recipes
and skills), mypy, pre-commit and the docs build, and its description holds the validation table.

A new family
------------

Add ``subcommands/<family>/`` with ``__init__.py``, ``command.py`` (a ``RecipeCommand`` subclass
naming the subcommand), ``params.py`` and ``pyproject.toml`` + ``uv.lock`` (copy
``torch_llm_ptq``'s and change the packages), register the command in ``COMMANDS`` in ``main.py``,
and add the family's fakes to ``test/test_for_cli/recipes/recipe_kit.py``. If the family replaces a
previous command, set the command's ``legacy`` to it. A model has one path: once its recipe exists,
add its ``model_type`` to the command's ``migrated`` (``{"llama": "llama"}``) and override
``RecipeCommand.flat_model_type(flat_args)``, so the previous command refuses it (exit code ``3``)
and names the recipe. The recipe must then cover what users of that command need for the model, or
the gap is stated in the release notes. All of this is migration only: it is deleted with the
previous command.
