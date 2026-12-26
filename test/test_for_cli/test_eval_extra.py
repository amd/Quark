#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""The `eval` extra is quark-eval's own dependency list, copied into pyproject.toml: it must not drift."""

import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Temporary (QUARK-2564): uv 0.14 refuses the rocm-sdk-core wheel (its console script "amdclang++" is an invalid
# name), so Quark caps uv below 0.14 in the extra before quark-eval does (AMD-NeuralOpt/quark-eval#247). Each
# entry maps the requirement in the extra to the one quark-eval still has. Once the eval/ pin includes the cap,
# this test fails on the mapped entry: delete the entry then.
QUARK_ONLY_CAPS = {"uv>=0.12,<0.14": "uv>=0.12"}


def python_311_dependencies(requirements: list[str]) -> list[str]:
    """What the dependency list asks for on Python >= 3.11 (the floor Quark supports)."""
    return sorted(r for r in requirements if "python_version <" not in r)


class TestEvalExtra(unittest.TestCase):
    def test_the_extra_equals_quark_evals_dependencies(self) -> None:
        quark = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["eval"]
        eval_ = tomllib.loads((ROOT / "eval" / "pyproject.toml").read_text())["project"]["dependencies"]
        self.assertEqual(sorted(QUARK_ONLY_CAPS.get(r, r) for r in quark), python_311_dependencies(eval_))

    def test_the_docs_environment_installs_the_extras_packages(self) -> None:
        """The docs build imports quark.experimental.eval (autodoc), so each package of the extra must be in the docs
        requirements or in Quark's own."""
        quark = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["eval"]
        compiled = (ROOT / "docs" / "source" / "sphinx" / "requirements.txt").read_text().lower()
        quarks_own = (ROOT / "requirements.txt").read_text().lower()
        for requirement in quark:
            name = re.split(r"[<>=!~\[; ]", requirement)[0].lower()
            self.assertTrue(
                re.search(rf"^{re.escape(name)}\b", compiled + "\n" + quarks_own, re.M),
                f"{name} is in the eval extra but in neither docs/source/sphinx/requirements.txt nor requirements.txt",
            )


if __name__ == "__main__":
    unittest.main()
