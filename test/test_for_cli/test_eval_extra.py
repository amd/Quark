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


def python_311_dependencies(requirements: list[str]) -> list[str]:
    """What the dependency list asks for on Python >= 3.11 (the floor Quark supports)."""
    return sorted(r for r in requirements if "python_version <" not in r)


class TestEvalExtra(unittest.TestCase):
    def test_the_extra_equals_quark_evals_dependencies(self) -> None:
        quark = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["eval"]
        eval_ = tomllib.loads((ROOT / "eval" / "pyproject.toml").read_text())["project"]["dependencies"]
        self.assertEqual(sorted(quark), python_311_dependencies(eval_))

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
