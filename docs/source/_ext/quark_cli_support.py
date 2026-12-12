#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""The ``quark-cli-support`` directive: a recipe's supported combinations, from its allowlist.

.. code-block:: rst

   .. quark-cli-support:: torch-llm-ptq llama

renders the recipe's ``SupportMatrix`` as a table headed by its flags, followed by the models it was
validated on, so the user guide always shows what ``--list-supported`` prints.
"""

from docutils import nodes
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective


class QuarkCLISupport(SphinxDirective):
    required_arguments = 2  # the subcommand and the recipe

    def run(self) -> list[nodes.Node]:
        from quark.experimental.cli.core.registry import PackageSource, RecipeRegistry

        subcommand, name = self.arguments
        loaded = RecipeRegistry([PackageSource()]).load(subcommand, name)
        recipe = loaded.recipe
        # The table comes from recipe.py: an incremental build rereads this page when it changes.
        self.env.note_dependency(str(loaded.directory / "recipe.py"))
        lines = recipe.support.to_rst().splitlines()
        if recipe.validated_on:
            lines += ["", "Validated on " + ", ".join(f"``{model}``" for model in recipe.validated_on) + "."]
        container = nodes.container()
        self.state.nested_parse(StringList(lines, source=self.get_source_info()[0]), self.content_offset, container)
        return container.children


def setup(app):
    app.add_directive("quark-cli-support", QuarkCLISupport)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
