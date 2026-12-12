.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

AMD Quark CLI APIs
==================

``quark-cli <subcommand> <recipe>`` is a thin layer over a Python API: the same recipes, checks and
runs are available from Python, with typed answers and exceptions instead of text and exit codes.
The command line itself is described in :doc:`/quark_cli`.

**User facing APIs:**

.. toctree::
   :hidden:
   :caption: CLI APIs
   :maxdepth: 1

   Python API <../autoapi/quark/experimental/cli/api/index>
   Errors and Exit Codes <../autoapi/quark/experimental/cli/core/errors/index>
   torch-llm-ptq <../autoapi/quark/experimental/cli/subcommands/torch_llm_ptq/index>
   skill <../autoapi/quark/experimental/cli/subcommands/skill/index>

* :doc:`Python API <../autoapi/quark/experimental/cli/api/index>`: list recipes, check, plan and run.
* :doc:`Errors and Exit Codes <../autoapi/quark/experimental/cli/core/errors/index>`
* :doc:`torch-llm-ptq <../autoapi/quark/experimental/cli/subcommands/torch_llm_ptq/index>`: LLM
  post-training quantization recipes.
* :doc:`skill <../autoapi/quark/experimental/cli/subcommands/skill/index>`: the commands Quark's
  agent skills ship.

**Writing recipes:**

.. toctree::
   :hidden:
   :caption: Writing recipes
   :maxdepth: 1

   Recipes <../autoapi/quark/experimental/cli/core/recipe/index>
   Recipe Parameters <../autoapi/quark/experimental/cli/core/params/index>
   Supported Combinations <../autoapi/quark/experimental/cli/core/support_matrix/index>
   Recipe Registry <../autoapi/quark/experimental/cli/core/registry/index>
   Environments <../autoapi/quark/experimental/cli/core/environment/index>
   Runs and Results <../autoapi/quark/experimental/cli/core/runner/index>
   Recipe Subcommands <../autoapi/quark/experimental/cli/core/recipe_command/index>

* :doc:`Recipes <../autoapi/quark/experimental/cli/core/recipe/index>`
* :doc:`Recipe Parameters <../autoapi/quark/experimental/cli/core/params/index>`
* :doc:`Supported Combinations <../autoapi/quark/experimental/cli/core/support_matrix/index>`
* :doc:`Recipe Registry <../autoapi/quark/experimental/cli/core/registry/index>`
* :doc:`Environments <../autoapi/quark/experimental/cli/core/environment/index>`
* :doc:`Runs and Results <../autoapi/quark/experimental/cli/core/runner/index>`
* :doc:`Recipe Subcommands <../autoapi/quark/experimental/cli/core/recipe_command/index>`
