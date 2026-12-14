#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""`quark-cli eval` is quark-eval's own command line: it gets everything after `eval` unchanged."""

import argparse
import contextlib
import importlib
import io
import subprocess
import sys
import unittest
from unittest import mock

from quark.experimental.cli.main import get_cli_parser
from quark.experimental.cli.main import main as cli
from quark.experimental.cli.quark_eval import QuarkEval_CLI


def run_eval(*args: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), self_exit() as code:
        cli(["eval", *args])
    return code[0], out.getvalue(), err.getvalue()


@contextlib.contextmanager
def self_exit():
    code = [0]
    try:
        yield code
    except SystemExit as exit_:
        code[0] = exit_.code if isinstance(exit_.code, int) else 1


class TestQuarkEvalCli(unittest.TestCase):
    def test_eval_is_listed_in_the_command_help(self) -> None:
        self.assertIn("eval", get_cli_parser().format_help())

    def test_ls_lists_the_builtin_backends(self) -> None:
        code, out, _ = run_eval("ls")
        self.assertEqual(code, 0)
        for backend in ("echo", "lm-eval", "evalscope", "bfcl"):
            self.assertIn(backend, out)

    def test_a_leading_option_reaches_quark_eval_not_argparse(self) -> None:
        code, out, _ = run_eval("--help")
        self.assertEqual(code, 0)
        self.assertIn("Usage: quark-cli eval", out)

    def test_quark_eval_exit_codes_pass_through(self) -> None:
        code, _, err = run_eval("run", "--no-such-option")
        self.assertEqual(code, 2)
        self.assertIn("quark-cli eval run", err)

    def test_quark_evals_messages_name_the_command_the_user_typed(self) -> None:
        code, _, err = run_eval("run", "--tasks", "hellaswag")
        self.assertEqual(code, 2)
        self.assertIn("'quark-cli eval <backend> run'", err)
        _, out, _ = run_eval("ls", "--help")
        self.assertIn("`quark-cli eval <backend> info`", out)
        self.assertNotIn("quark-eval <backend>", out)

    def test_the_python_api_names_quark_cli_eval_without_the_command_line(self) -> None:
        # A user of `from quark.experimental.eval import ...` never runs quark-cli; the snapshot header and the hints
        # quark-eval writes must still name a command a Quark install has.
        done = subprocess.run(
            [
                sys.executable,
                "-c",
                "from quark.experimental.eval.command import Command; print(Command.of('run --config x.yaml'))",
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "quark-cli eval run --config x.yaml")

    def test_quark_cli_eval_says_it_is_experimental(self) -> None:
        # In a process of its own: the package warns once, when it is first imported.
        done = subprocess.run(
            [sys.executable, "-c", "from quark.experimental.cli.main import main; main(['eval', '--help'])"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        warning = "quark.experimental.eval is an experimental feature: its Python API, command line (quark-cli eval)"
        self.assertIn(f"quark-cli eval: warning: {warning}", done.stderr)
        self.assertIn("you use it at your own risk", done.stderr)
        self.assertIn(warning, " ".join(done.stdout.split()))  # and its help says it too

    def test_importing_quark_experimental_eval_warns_that_it_is_experimental(self) -> None:
        code = (
            "import warnings\n"
            "with warnings.catch_warnings(record=True) as raised:\n"
            "    warnings.simplefilter('always')\n"
            "    import quark.experimental.eval\n"
            "print([type(w.message).__name__ for w in raised])"
        )
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", errors="replace")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "['ExperimentalWarning']")

    def _run_with_import_failing(self, missing: str) -> BaseException:
        """What `quark-cli eval ls` does when importing quark.experimental.eval raises ModuleNotFoundError for
        `missing`."""
        real_import_module = importlib.import_module

        def failing(name, *args, **kwargs):
            if name.startswith("quark.experimental.eval"):
                raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)
            return real_import_module(name, *args, **kwargs)

        command = QuarkEval_CLI(argparse.ArgumentParser(), argparse.Namespace(eval_args=["ls"]))
        with mock.patch("importlib.import_module", side_effect=failing), self.assertRaises(BaseException) as caught:
            command.run()
        return caught.exception

    def test_a_missing_package_of_the_eval_extra_names_the_extra(self) -> None:
        stopped = self._run_with_import_failing("click")
        self.assertIsInstance(stopped, SystemExit)
        self.assertIn("'click'", str(stopped))
        self.assertIn("pip install amd-quark[eval]", str(stopped))

    def test_any_other_missing_module_is_not_blamed_on_the_extra(self) -> None:
        self.assertIsInstance(self._run_with_import_failing("something_else"), ModuleNotFoundError)

    def test_a_dry_run_plans_without_running(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as out_dir:
            code, out, err = run_eval(
                "echo", "run", "--runtime", "subprocess", "--tasks", "hellaswag", "--dry-run", "-o", out_dir
            )
        self.assertEqual(code, 0, err)
        self.assertIn("dry-run", out)


if __name__ == "__main__":
    unittest.main()
