# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Adapt these docs for a project that mounts quark-eval as a package of its own (Quark: ``quark.experimental.eval``).

    python docs/embed.py --package quark.experimental.eval --command "quark-cli eval" --host "AMD Quark" \\
        --install-command 'pip install "amd-quark[eval]"' --python-range "3.11 to 3.14" --experimental --out DIR

copies ``docs/source/*.md`` into DIR, changing only what is true of the standalone repository alone:

- the package: ``quark_eval`` and ``quark_eval.<module>`` become ``<package>`` and ``<package>.<module>``. What
  keeps its name: the entry-point groups (``quark_eval.backends`` ...), which are strings, not modules; the
  ``quark_eval`` logger; names that continue with ``_`` (``quark_eval_result.yaml``); and the ``quark_eval`` of a
  path, which is the directory the sources live in;
- the command: ``quark-eval <verb>`` in code becomes ``<command> <verb>``, and so does the ``quark-eval: `` that
  starts a line of sample output (the prefix of what it prints to stderr); prose that names the product stays;
- paths of the checkout (``src/quark_eval/...``, ``examples/...``) gain the directory the host keeps it in
  (``eval/``), and a link to a file of the repository's own host becomes that path;
- the installation: the part of ``install.md`` about installing from the standalone index or from source is
  replaced by how the host installs it (its name, install command and supported Pythons are arguments: nothing
  about the host is written here); the rest of the page stays, so links into it keep working. A code block that
  uses a path of the checkout says what that path is for an installed package, which has no checkout;
- the autodoc options: the standalone docs configuration gives every ``automodule`` its members, their base
  classes and source order, which a host's configuration does not, so each directive here carries them itself;
- the heading anchors the rewriting changed, in every link that points at them;
- with ``--experimental`` (a host that ships it as an experimental feature; Quark does), a warning under every page's
  title that it is experimental, may change at any time and is used at the user's own risk. The standalone docs have
  none.

Every page is adapted before any is written, and the ``*.md`` files of DIR that are no longer produced are
removed, so a failure leaves DIR as it was and a deleted page does not linger.

This lives with the docs, not with the host's, so taking quark-eval out again takes the host's copy of it away.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable
from pathlib import Path

# The entry-point groups; strings an installed package registers under, whatever the package is called.
GROUPS = ("backends", "engines", "runtimes", "executions")

# What a user types after the command in the docs: a verb, or a backend (the built-in ones, or the placeholder).
VERBS = ("run", "ls", "envs", "--help")
BACKENDS = ("lm-eval", "evalscope", "bfcl", "harbor", "pier", "swe-bench", "echo")

# What docs/source/conf.py gives every ``automodule`` by default, so a directive written without them still gets them.
AUTODOC_OPTIONS = (":members:", ":show-inheritance:", ":member-order: bysource")

INSTALL_HEAD = """# Installation

quark-eval ships inside {host} as the `{package}` package, so there is nothing separate to install: install
{host} with the extra that carries its dependencies.

```bash
{install_command}
```

Then the Python API is `from {package} import EvalRequest, Evaluator`, and the command line is `{command}`
(`{command} --help`).

## Requirements

- Python {python_range}, the versions {host} supports
- Linux or Windows (x86-64); see [Platforms](#platforms)

"""

# What follows every page's title for a host that ships quark-eval as an experimental feature: Quark's wording for
# its experimental features, with the usual "as is" clause.
EXPERIMENTAL = (
    "```{{warning}}\n"
    "`{package}` is an **experimental** feature of {host}: its Python API, command line (`{command}`), "
    "configuration and result formats may change or be removed at any time, without notice. It is provided "
    '"as is", without warranty of any kind, and you use it at your own risk.\n'
    "```\n"
)

# What a block of code that uses a path of the checkout is followed by: an installed package has no checkout, and
# the directory the path stands for is the package's own.
CHECKOUT_NOTE = (
    "> In an installed {host} there is no checkout: `{directory}/src/quark_eval` is the package's own directory, "
    'printed by `python -c "import {package}, pathlib; print(pathlib.Path({package}.__file__).parent)"`.'
)

# Sentences that only make sense for the standalone repository: (file, old, new). Each must apply exactly once, so
# a change to the docs that moves one is noticed here and not published as it was.
PROSE = (
    (
        "index.md",
        "Install from the internal index or from source — see [Installation](install.md).",
        "quark-eval ships inside {host}; see [Installation](install.md).",
    ),
    (
        "adding_a_backend.md",
        "[Installation](install.md) and `CONTRIBUTING.md`)",
        "[Installation](install.md))",
    ),
    (
        "getting_started_bfcl.md",
        "python3 -m venv ~/venvs/quark-eval && source ~/venvs/quark-eval/bin/activate\npip install -e .\n",
        "python3 -m venv ~/venvs/quark-eval && source ~/venvs/quark-eval/bin/activate\n{install_command}\n",
    ),
)

_BOUNDARY = r"(?<![\w/\\.~-])"  # not inside a word, a path or a file name
_MODULE = re.compile(_BOUNDARY + r"quark_eval((?:\.[A-Za-z_]\w*)*)(?!\w)")
_COMMAND = re.compile(
    _BOUNDARY + r"quark-eval(?=\s(?:" + "|".join(re.escape(word) for word in (*VERBS, *BACKENDS)) + r")(?![\w-])|\s<)"
)
_STDERR_PREFIX = re.compile(r"^(\s*)quark-eval(?=: )")  # a sample line of what the command printed
_CHECKOUT_PATH = re.compile(r"(?<![\w/.-])(src/quark_eval/|examples/)")
# [text](https://<host>/<owner>/quark-eval/blob/<ref>/<path>): a file of this repository on its own host.
_REPOSITORY_LINK = re.compile(r"\[[^\]]*\]\(https://[\w.-]+/[\w.-]+/quark-eval/blob/[\w.-]+/([^)\s#]+)\)")
_INLINE_CODE = re.compile(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)")
_FRAGMENT_LINK = re.compile(r"\]\(([\w./-]*\.md)?#([^)\s]+)\)")


class Slug:
    """The anchor of a heading, as the docs' Markdown parser makes it: lower case, punctuation dropped, every
    space a hyphen (so ``Model servers — `quark_eval.servers``` is ``model-servers--quark_evalservers``)."""

    @staticmethod
    def of(heading: str) -> str:
        return re.sub(r"[^\w\s-]", "", heading.lower()).replace(" ", "-")


class Page:
    """One Markdown file, read as lines with fenced code told apart from prose."""

    def __init__(self, text: str) -> None:
        self.text = text

    def lines(self) -> list[tuple[str, bool]]:
        """Each line, and whether it is inside a code fence (the fence's own lines are not)."""
        result: list[tuple[str, bool]] = []
        fenced = False
        for line in self.text.split("\n"):
            if line.lstrip().startswith("```"):
                fenced = not fenced
                result.append((line, False))
            else:
                result.append((line, fenced))
        return result

    def headings(self) -> list[str]:
        return [line.lstrip("#").strip() for line, fenced in self.lines() if line.startswith("#") and not fenced]


class Embedding:
    """How quark-eval's docs read when a host mounts it as ``package`` (``host`` is what the host is called), its
    command line is ``command``, and it is installed with ``install_command`` on the Pythons ``python_range``;
    ``experimental`` when the host ships it as an experimental feature."""

    def __init__(
        self,
        package: str,
        command: str,
        host: str,
        install_command: str,
        python_range: str,
        *,
        experimental: bool = False,
    ) -> None:
        self.package = package
        self.experimental = experimental
        self.command = command
        self.host = host
        self.install_command = install_command
        self.python_range = python_range
        self.directory = package.rsplit(".", 1)[-1]  # quark.experimental.eval is checked out in eval/

    def _module(self, match: re.Match[str]) -> str:
        tail, after = match.group(1), match.string[match.end() : match.end() + 8]
        if not tail and re.match(r"`? logger", after):
            return match.group(0)  # the logger keeps its name
        if tail[1:] in GROUPS and not after.startswith((".", ":")):
            return match.group(0)  # an entry-point group, not a module
        return self.package + tail

    def _anywhere(self, line: str) -> str:
        line = _REPOSITORY_LINK.sub(lambda m: f"`{self.directory}/{m.group(1)}`", line)
        line = _MODULE.sub(self._module, line)
        return _CHECKOUT_PATH.sub(lambda m: f"{self.directory}/{m.group(1)}", line)

    def _command(self, code: str) -> str:
        code = _STDERR_PREFIX.sub(lambda m: m.group(1) + self.command, code)
        return _COMMAND.sub(self.command, code)

    def line(self, line: str, fenced: bool) -> str:
        line = self._anywhere(line)
        if fenced:
            return self._command(line)
        return _INLINE_CODE.sub(lambda m: m.group(1) + self._command(m.group(2)) + m.group(1), line)

    def text(self, text: str) -> str:
        out: list[str] = []
        block: list[str] = []
        opening = ""
        for line, fenced in Page(text).lines():
            adapted = self.line(line, fenced)
            if fenced:
                block.append(adapted)
            elif line.lstrip().startswith("```") and not opening:
                opening, block = adapted, []
            elif line.lstrip().startswith("```"):  # the fence that closes the block
                out += [opening, *block, adapted]
                if any(f"{self.directory}/src/quark_eval" in code for code in block):
                    out += [
                        "",
                        CHECKOUT_NOTE.format(host=self.host, directory=self.directory, package=self.package),
                        "",
                    ]
                opening = ""
            else:
                out.append(adapted)
        if opening:  # a fence that never closes: keep what follows it as it is
            out += [opening, *block]
        return "\n".join(out)

    def heading(self, heading: str) -> str:
        return self.line(heading, False)

    def install(self, text: str) -> str:
        """``install.md`` from "Backend environments" on, under the host's own way to install it."""
        marker = "\n## Backend environments\n"
        if marker not in text:
            raise SystemExit("install.md has no '## Backend environments' section to keep: update docs/embed.py.")
        kept = text.split(marker, 1)[1]
        head = INSTALL_HEAD.format(
            package=self.package,
            command=self.command,
            host=self.host,
            install_command=self.install_command,
            python_range=self.python_range,
        )
        return head + "## Backend environments\n" + kept

    @staticmethod
    def automodule(text: str) -> str:
        """Give each ``.. automodule::`` the autodoc options it lacks, below the ones it has."""
        lines = text.split("\n")
        out: list[str] = []
        i = 0
        while i < len(lines):
            match = re.match(r"^(\s*)\.\. automodule::", lines[i])
            out.append(lines[i])
            i += 1
            if not match:
                continue
            option_indent = match.group(1) + "   "
            given = []
            while i < len(lines) and lines[i].startswith(option_indent + ":"):
                given.append(lines[i].strip())
                out.append(lines[i])
                i += 1
            have = {option.split(":")[1] for option in given}
            out.extend(option_indent + option for option in AUTODOC_OPTIONS if option.split(":")[1] not in have)
        return "\n".join(out)

    def anchors(self, source: Path) -> dict[str, dict[str, str]]:
        """Per file, each heading anchor the rewriting changed, and what it became."""
        changed: dict[str, dict[str, str]] = {}
        for path in sorted(source.glob("*.md")):
            moved = {}
            for heading in Page(path.read_text(encoding="utf-8")).headings():
                old, new = Slug.of(heading), Slug.of(self.heading(heading))
                if old != new:
                    moved[old] = new
            changed[path.name] = moved
        return changed

    def relink(self, name: str, text: str, anchors: dict[str, dict[str, str]]) -> str:
        def fix(match: re.Match[str]) -> str:
            target, fragment = match.group(1), match.group(2)
            moved = anchors.get(target or name, {})
            return match.group(0).replace(f"#{fragment})", f"#{moved.get(fragment, fragment)})")

        return _FRAGMENT_LINK.sub(fix, text)

    def prose(self, name: str, text: str) -> str:
        for file, old, new in PROSE:
            if file == name:
                if text.count(old) != 1:
                    raise SystemExit(f"{file}: expected one occurrence of {old!r} to adapt, found {text.count(old)}.")
                text = text.replace(old, new.format(host=self.host, install_command=self.install_command))
        return text

    def pages(self, source: Path) -> dict[str, str]:
        """Every page of ``source``, adapted, by file name. Nothing is written."""
        anchors = self.anchors(source)
        adapted = {}
        for path in sorted(source.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            adapt: Callable[[str], str] = self.install if path.name == "install.md" else str
            text = self.automodule(self.text(self.prose(path.name, adapt(text))))
            adapted[path.name] = self.warn(path.name, self.relink(path.name, text, anchors))
        return adapted

    def warn(self, name: str, text: str) -> str:
        """``text`` with the experimental warning under its title, for a host that ships it as experimental."""
        if not self.experimental:
            return text
        title, sep, rest = text.partition("\n")
        if not title.startswith("# ") or not sep:
            raise SystemExit(
                f"{name}: the page does not start with its title, so the experimental warning has no place."
            )
        warning = EXPERIMENTAL.format(package=self.package, host=self.host, command=self.command)
        return f"{title}\n\n{warning}{rest}"

    def embed(self, source: Path, out: Path) -> list[Path]:
        """Write the adapted copy of every ``*.md`` in ``source`` into ``out``, and remove the ``*.md`` there that
        are no longer produced; the files written. Every page is adapted first: a failure writes nothing."""
        adapted = self.pages(source)
        out.mkdir(parents=True, exist_ok=True)
        for stale in sorted(out.glob("*.md")):
            if stale.name not in adapted:
                stale.unlink()
        written = []
        for name, text in adapted.items():
            target = out / name
            target.write_text(text, encoding="utf-8", newline="\n")
            written.append(target)
        return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument(
        "--package", required=True, help="what the host mounts quark_eval as, e.g. quark.experimental.eval"
    )
    parser.add_argument(
        "--command", required=True, help='how the host\'s users type its commands, e.g. "quark-cli eval"'
    )
    parser.add_argument(
        "--host", required=True, help="what the host project is called (an example is in the module docstring)"
    )
    parser.add_argument(
        "--install-command", required=True, help="how the host installs it (an example is in the module docstring)"
    )
    parser.add_argument(
        "--python-range", required=True, help="the Pythons the host supports (an example is in the module docstring)"
    )
    parser.add_argument(
        "--experimental",
        action="store_true",
        help="the host ships it as an experimental feature: say so under every page's title",
    )
    parser.add_argument("--out", required=True, type=Path, help="the directory to write the adapted docs into")
    parser.add_argument("--source", type=Path, default=Path(__file__).parent / "source", help="default: docs/source")
    args = parser.parse_args(argv)
    embedding = Embedding(
        args.package, args.command, args.host, args.install_command, args.python_range, experimental=args.experimental
    )
    for path in embedding.embed(args.source, args.out):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
