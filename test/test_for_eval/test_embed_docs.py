# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``docs/embed.py``: the docs as a host that mounts quark-eval as ``quark.experimental.eval`` reads them."""

from __future__ import annotations

import ast
import importlib.util
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from quark_eval.registry import _BUILTIN

DOCS = Path(__file__).parent.parent / "docs"
SOURCE = DOCS / "source"

_spec = importlib.util.spec_from_file_location("embed_docs", DOCS / "embed.py")
assert _spec is not None and _spec.loader is not None
embed = importlib.util.module_from_spec(_spec)
sys.modules["embed_docs"] = embed
_spec.loader.exec_module(embed)

PACKAGE = "quark.experimental.eval"
COMMAND = "quark-cli eval"
# A host that is not Quark, to show that nothing about one is written in embed.py: the script is given these.
HOST = "Hosty"
INSTALL_COMMAND = 'pip install "hosty[eval]"'
PYTHON_RANGE = "3.10 to 3.12"


@pytest.fixture(scope="module")
def embedding():
    return embed.Embedding(PACKAGE, COMMAND, HOST, INSTALL_COMMAND, PYTHON_RANGE)


@pytest.fixture(scope="module")
def embedded(tmp_path_factory, embedding):
    out = tmp_path_factory.mktemp("embedded")
    embedding.embed(SOURCE, out)
    return out


# ---- the package ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("`import quark_eval`", "`import quark.experimental.eval`"),
        ("from quark_eval import EvalRequest", "from quark.experimental.eval import EvalRequest"),
        (".. automodule:: quark_eval.config", ".. automodule:: quark.experimental.eval.config"),
        ("## Model servers — `quark_eval.servers`", "## Model servers — `quark.experimental.eval.servers`"),
        (
            'mybench = "quark_eval.backends.mybench:MyBenchBackend"',
            'mybench = "quark.experimental.eval.backends.mybench:MyBenchBackend"',
        ),
        ("see `quark_eval.upstream`.", "see `quark.experimental.eval.upstream`."),
        ("(from `quark_eval`)", "(from `quark.experimental.eval`)"),
    ],
)
def test_a_module_reference_names_the_mounted_package(embedding, text, expected):
    assert embedding.text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "the `quark_eval.backends` group",  # an entry-point group is a string, not a module
        '[project.entry-points."quark_eval.backends"]',
        "| engine | `@engines.register` | `quark_eval.engines` | its server |",
        "`quark_eval.runtimes` / `quark_eval.executions`",
        "goes to the `quark_eval` logger",
        "writes `quark_eval_result.yaml`",
        'result.config["quark_eval_env"]',
        "`UV_PROJECT_ENVIRONMENT=~/venvs/x uv sync --frozen --project src/quark_eval/backends/x`".replace(
            "src/quark_eval", "eval/src/quark_eval"
        ),
    ],
)
def test_what_is_not_a_module_keeps_its_name(embedding, text):
    assert embedding.text(text) == text


def test_a_group_name_followed_by_a_module_or_a_colon_is_a_module(embedding):
    assert embedding.text("quark_eval.backends.lmeval") == "quark.experimental.eval.backends.lmeval"
    assert embedding.text("quark_eval.backends:MyBackend") == "quark.experimental.eval.backends:MyBackend"


# ---- the command ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("`quark-eval run --dry-run`", f"`{COMMAND} run --dry-run`"),
        ("`quark-eval <backend> info`", f"`{COMMAND} <backend> info`"),
        ("`quark-eval envs clean --all`", f"`{COMMAND} envs clean --all`"),
        ("`quark-eval ls`", f"`{COMMAND} ls`"),
        ("`quark-eval --help`", f"`{COMMAND} --help`"),
        ("`quark-eval bfcl info`", f"`{COMMAND} bfcl info`"),
        ("`quark-eval lm-eval run --tasks a`", f"`{COMMAND} lm-eval run --tasks a`"),
    ],
)
def test_a_command_in_code_becomes_the_hosts(embedding, text, expected):
    assert embedding.text(text) == expected


def test_a_command_in_a_fence_becomes_the_hosts(embedding):
    text = "```bash\nquark-eval run --config c.yaml  # quark-eval run\n```\n"
    assert embedding.text(text) == f"```bash\n{COMMAND} run --config c.yaml  # {COMMAND} run\n```\n"


@pytest.mark.parametrize(
    "text",
    [
        "quark-eval run is prose, outside code",
        "`quark-eval`",
        "api_version: quark-eval/v1",
        "pip install quark-eval",
        "`~/.cache/quark-eval/envs/`",
        "%USERPROFILE%\\.cache\\quark-eval\\envs\\",
        "`quark-eval's venv`",
        "docker ps --filter label=quark-eval.service",
        "container: quark-eval-model-c4d8610",
        "quark-eval does not check it",  # a comment in a fence
        "`quark-eval runs` the backend",
        "`python3 -m venv ~/venvs/quark-eval && source x`",
        "is set by quark-eval: results go under output_dir",
    ],
)
def test_the_product_name_and_paths_keep_it(embedding, text):
    fenced = f"```\n{text}\n```" if "does not check" in text else text
    assert embedding.text(fenced) == fenced


# ---- paths of the checkout ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("`src/quark_eval/backends/x/uv.lock`", "`eval/src/quark_eval/backends/x/uv.lock`"),
        ("cp examples/bfcl_simple.yaml my.yaml", "cp eval/examples/bfcl_simple.yaml my.yaml"),
        ("An example in `examples/` (checked)", "An example in `eval/examples/` (checked)"),
        ("`eval/examples/x.yaml` stays", "`eval/examples/x.yaml` stays"),
        ("--config examples/evalscope.yaml", "--config eval/examples/evalscope.yaml"),
    ],
)
def test_a_path_of_the_checkout_gains_the_directory_it_is_in(embedding, text, expected):
    assert embedding.text(text) == expected


def test_a_link_to_a_file_of_the_repository_becomes_its_path(embedding):
    link = "[`examples/evalscope.yaml`](https://git.example.org/acme/quark-eval/blob/main/examples/evalscope.yaml)."
    assert embedding.text(link) == "`eval/examples/evalscope.yaml`."


def test_a_link_to_another_project_stays(embedding):
    link = "[evalscope](https://github.com/modelscope/evalscope)"
    assert embedding.text(link) == link


# ---- anchors --------------------------------------------------------------------------------


def test_a_heading_anchor_is_made_the_way_the_docs_parser_makes_it():
    assert embed.Slug.of("Model servers — `quark_eval.servers`") == "model-servers--quark_evalservers"
    assert embed.Slug.of("`extra_args`: the unvalidated escape hatch") == "extra_args-the-unvalidated-escape-hatch"


def test_a_link_follows_the_heading_the_rewriting_renamed(tmp_path, embedding):
    source = tmp_path / "source"
    source.mkdir()
    (source / "api.md").write_text("# API\n\n## Model servers — `quark_eval.servers`\n\ntext\n", encoding="utf-8")
    (source / "a.md").write_text(
        "[servers](api.md#model-servers--quark_evalservers) [here](#intro)\n\n# Intro\n", encoding="utf-8"
    )
    out = tmp_path / "out"
    embedding.embed(source, out)
    assert (
        (out / "a.md")
        .read_text(encoding="utf-8")
        .startswith("[servers](api.md#model-servers--quarkexperimentalevalservers) [here](#intro)")
    )


# ---- install.md -----------------------------------------------------------------------------


def test_the_installation_is_how_the_host_installs_it(embedded):
    text = (embedded / "install.md").read_text(encoding="utf-8")
    assert text.startswith("# Installation\n\nquark-eval ships inside Hosty as the `quark.experimental.eval` package")
    assert INSTALL_COMMAND in text
    assert f"- Python {PYTHON_RANGE}, the versions Hosty supports" in text
    assert "from quark.experimental.eval import EvalRequest, Evaluator" in text
    assert "`quark-cli eval --help`" in text
    assert "--index-url" not in text and "pip install -e ." not in text


def test_the_rest_of_the_install_page_is_kept(embedded):
    kept = (embedded / "install.md").read_text(encoding="utf-8")
    for heading in (
        "## Backend environments",
        "### Using an interpreter you prepared",
        "## Platforms",
        "## Model servers",
    ):
        assert f"\n{heading}\n" in kept


def test_a_changed_install_page_is_noticed(tmp_path, embedding):
    (tmp_path / "install.md").write_text("# Installation\n\nsomething else\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no '## Backend environments' section"):
        embedding.embed(tmp_path, tmp_path / "out")


def test_a_sentence_that_moved_is_noticed(tmp_path, embedding):
    (tmp_path / "index.md").write_text("# quark-eval\n\nInstall it somehow.\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="expected one occurrence"):
        embedding.embed(tmp_path, tmp_path / "out")


# ---- the real docs --------------------------------------------------------------------------

# Everything of the form quark_eval... that stays in the adapted docs, and why.
ALLOWED_LEFTOVERS = {
    "quark_eval.backends": "the entry-point group plugins register in",
    "quark_eval.engines": "the entry-point group of engine specs",
    "quark_eval.runtimes": "the entry-point group of runtime specs",
    "quark_eval.executions": "the entry-point group of execution specs",
    "quark_eval_result.yaml": "the result file's name",
    "quark_eval_workload.yaml": "the name of a workload's record file",
    "quark_eval_env": "a key of the config a run records",
    "eval/src/quark_eval": "the directory the sources are in, in the host's checkout",
    "quark_eval": "the logger's name",
}


def _leftovers(text: str) -> Counter[str]:
    found: Counter[str] = Counter()
    for token in re.findall(r"[\w/.-]*quark_eval[\w.-]*", text):
        token = re.sub(r"^.*/(quark_eval_result\.yaml)$", r"\1", token)
        token = re.sub(r"^(eval/src/quark_eval)(/.*)?$", r"\1", token)
        token = re.sub(r"^config\.(quark_eval_env)$", r"\1", token)
        token = re.sub(r"^.*/(quark_eval_result\.yaml)$", r"\1", token)
        found[token] += 1
    return found


def test_no_module_reference_is_left_but_the_allowed_ones(embedded):
    found: Counter[str] = Counter()
    for path in embedded.glob("*.md"):
        found += _leftovers(path.read_text(encoding="utf-8"))
    assert set(found) <= set(ALLOWED_LEFTOVERS), set(found) - set(ALLOWED_LEFTOVERS)


# `quark-eval <word>` in code that is a sentence about the product, not a command: a sample output line's comment, a
# sample warning's own text.
PROSE_IN_CODE = ("set", "does", "venv", "detects")
_ANY_COMMAND = re.compile(r"(?<![\w/.~-])quark-eval +(?P<next>[a-z<{]|--)[\w<>{}-]*")


def test_every_command_in_code_is_the_hosts(embedded):
    """No ``quark-eval`` followed by a word or flag is left in code, whatever the word: a verb the script does not
    know would otherwise be missed by it and by a check that used its own list."""
    inline = re.compile(r"`[^`]+`")
    wrong = []
    for path in embedded.glob("*.md"):
        fenced = False
        for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
            if line.lstrip().startswith("```"):
                fenced = not fenced
                continue
            for code in [line] if fenced else inline.findall(line):
                wrong += [
                    f"{path.name}:{number}: {code}"
                    for found in _ANY_COMMAND.finditer(code)
                    if found.group(0).split()[1] not in PROSE_IN_CODE
                ]
    assert not wrong, wrong
    assert any(f"{COMMAND} run" in p.read_text(encoding="utf-8") for p in embedded.glob("*.md"))


def test_no_private_address_is_published(embedded):
    text = "\n".join(path.read_text(encoding="utf-8") for path in embedded.glob("*.md"))
    for private in ("AMD-NeuralOpt", "amd.com", "xilinx"):
        assert private.lower() not in text.lower(), private
    assert "pypi.quark" not in text and "gitenterprise" not in text
    source = (DOCS / "embed.py").read_text(encoding="utf-8").lower()
    assert "pypi.quark" not in source and "xilinx" not in source and "amd-neuralopt" not in source
    assert "amd.com" not in source


def test_every_link_into_a_page_finds_its_heading(embedded):
    pages = {path.name: path.read_text(encoding="utf-8") for path in embedded.glob("*.md")}
    anchors = {
        name: {embed.Slug.of(heading) for heading in embed.Page(text).headings()} for name, text in pages.items()
    }
    broken = []
    for name, text in pages.items():
        for target, fragment in re.findall(r"\]\(([\w./-]*\.md)?#([^)\s]+)\)", text):
            if fragment not in anchors[target or name]:
                broken.append(f"{name} -> {target or name}#{fragment}")
    assert not broken, broken


def test_the_headings_the_rewriting_renamed_are_the_api_ones(embedding):
    renamed = embedding.anchors(SOURCE)
    assert renamed["api.md"]["model-servers--quark_evalservers"] == "model-servers--quarkexperimentalevalservers"
    assert {name for name, moved in renamed.items() if moved} == {"api.md"}


def test_running_it_again_changes_nothing(embedding, embedded, tmp_path):
    again = tmp_path / "again"
    embedding.embed(SOURCE, again)
    embedding.embed(SOURCE, again)
    assert {p.name: p.read_text(encoding="utf-8") for p in again.glob("*.md")} == {
        p.name: p.read_text(encoding="utf-8") for p in embedded.glob("*.md")
    }


def test_what_the_rewriting_leaves_alone_is_copied_as_it_was(embedded):
    for name in ("backends.md", "services.md"):
        original, adapted = (SOURCE / name).read_text(encoding="utf-8"), (embedded / name).read_text(encoding="utf-8")
        keep = [line for line in original.split("\n") if "quark" not in line and "examples/" not in line]
        assert all(line in adapted.split("\n") for line in keep)


def test_the_standalone_docs_are_not_touched():
    assert (
        not (SOURCE / "install.md").read_text(encoding="utf-8").startswith("# Installation\n\nquark-eval ships inside")
    )
    assert "quark_eval.config" in (SOURCE / "api.md").read_text(encoding="utf-8")


def test_the_backends_it_knows_are_the_built_in_ones():
    assert set(embed.BACKENDS) == set(_BUILTIN)


def test_the_command_line_writes_the_pages(tmp_path):
    out = tmp_path / "out"
    done = subprocess.run(
        [
            sys.executable,
            str(DOCS / "embed.py"),
            *("--package", PACKAGE, "--command", COMMAND, "--host", HOST),
            *("--install-command", INSTALL_COMMAND, "--python-range", PYTHON_RANGE, "--out", str(out)),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert done.returncode == 0, done.stderr
    assert sorted(done.stdout.splitlines()) == sorted(str(p) for p in out.glob("*.md"))
    assert {p.name for p in out.glob("*.md")} == {p.name for p in SOURCE.glob("*.md")}


def test_each_automodule_gets_the_options_the_standalone_configuration_gives_it(embedding):
    text = "```{eval-rst}\n.. automodule:: quark_eval.config\n   :members:\n```\n"
    assert embedding.automodule(text) == (
        "```{eval-rst}\n.. automodule:: quark_eval.config\n   :members:\n"
        "   :show-inheritance:\n   :member-order: bysource\n```\n"
    )


def test_an_option_an_automodule_already_has_is_not_repeated_or_changed(embedding):
    text = ".. automodule:: m\n   :members:\n   :member-order: alphabetical\n   :show-inheritance:\n\ntext\n"
    assert embedding.automodule(text) == text


def test_every_automodule_of_the_embedded_docs_has_all_the_options(embedded):
    blocks = re.findall(
        r"^\.\. automodule:: .*\n((?:   :.*\n)+)", (embedded / "api.md").read_text(encoding="utf-8"), re.M
    )
    assert blocks
    for options in blocks:
        for option in embed.AUTODOC_OPTIONS:
            name = option.split(":")[1]  # by name: some directives list their members after it
            assert re.search(rf"^   :{name}:", options, re.M), option


def test_the_options_the_embedding_adds_are_the_ones_the_standalone_configuration_sets():
    conf = (SOURCE / "conf.py").read_text(encoding="utf-8")
    assert '"members": True, "show-inheritance": True' in conf
    assert 'autodoc_member_order = "bysource"' in conf
    assert embed.AUTODOC_OPTIONS == (":members:", ":show-inheritance:", ":member-order: bysource")


def test_the_roles_in_the_docstrings_name_their_domain():
    """A host whose default Sphinx domain is not Python (Quark's is C) cannot resolve ``:meth:`` or ``:attr:``."""
    role = re.compile(r"(?<!py)(?<![\w:]):(meth|attr|class|func|mod|exc|data|obj):")
    bare = {
        f"{path.relative_to(SOURCE.parents[1])}:{number}"
        for path in (SOURCE.parents[1] / "src").rglob("*.py")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if role.search(line)
    }
    assert not bare, f"write :py:meth: (and :py:attr:, ...): {sorted(bare)}"


def test_the_prefix_of_sample_output_names_the_hosts_command(embedding):
    fenced = "```\n  quark-eval: warning: careful\nquark-eval: wrote ./out\n```\n"
    assert embedding.text(fenced) == "```\n  quark-cli eval: warning: careful\nquark-cli eval: wrote ./out\n```\n"
    assert embedding.text("it prints `quark-eval: wrote ./out`.") == "it prints `quark-cli eval: wrote ./out`."


def test_the_product_name_in_a_sentence_is_not_a_prefix(embedding):
    for prose in ("quark-eval: a broker.", "Note that quark-eval: it is a broker.", "`pip install quark-eval`"):
        assert embedding.text(prose) == prose


def test_no_line_of_sample_output_is_left_with_the_standalone_prefix(embedded):
    left = [
        f"{page.name}:{number}"
        for page in embedded.glob("*.md")
        for number, (line, fenced) in enumerate(embed.Page(page.read_text(encoding="utf-8")).lines(), 1)
        if fenced and re.match(r"^\s*quark-eval: ", line)
    ]
    assert not left, left


def test_the_published_sources_name_no_internal_address():
    """The public mirror publishes docs/source as it is, before embed.py adapts it: what must not be public (the
    internal package index, the private repository) lives in the README, which it does not publish."""
    internal = re.compile(r"amd\.com|xilinx|AMD LAN|devpi|amd-neuralopt", re.I)
    found = {
        f"{page.name}:{number}"
        for page in SOURCE.glob("*.md")
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1)
        if internal.search(line)
    }
    assert not found, f"move it to README.md, which the mirror does not publish: {sorted(found)}"


def test_nothing_about_the_host_is_written_in_the_script():
    """The module docstring shows Quark's values as the example; the code names no host."""
    script = (DOCS / "embed.py").read_text(encoding="utf-8")
    tree = ast.parse(script)
    code = "\n".join(script.splitlines()[tree.body[0].end_lineno :])  # after the module docstring
    assert "amd-quark" not in code and "AMD Quark" not in code


def test_a_block_that_uses_a_checkout_path_says_what_the_path_is_for_an_installed_package(embedding):
    text = "```bash\nuv sync --project src/quark_eval/backends/bfcl\n```\n\nAfter.\n"
    adapted = embedding.text(text)
    assert "uv sync --project eval/src/quark_eval/backends/bfcl" in adapted
    assert (
        "> In an installed Hosty there is no checkout: `eval/src/quark_eval` is the package's own directory" in adapted
    )
    assert "pathlib.Path(quark.experimental.eval.__file__).parent" in adapted
    assert adapted.index("```\n\n> In an installed") < adapted.index("After.")
    assert embedding.text("```bash\nuv lock\n```\n") == "```bash\nuv lock\n```\n", "no note without a path"


def test_a_code_fence_that_never_closes_loses_nothing(embedding):
    assert embedding.text("```bash\nuv sync\nmore") == "```bash\nuv sync\nmore"


def test_a_failure_writes_nothing_and_a_page_no_longer_produced_is_removed(tmp_path, embedding):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.md").write_text("# A\n", encoding="utf-8")
    out = tmp_path / "out"
    embedding.embed(source, out)
    (out / "gone.md").write_text("# a page the sources no longer have\n", encoding="utf-8")
    (out / "notes.txt").write_text("not a page", encoding="utf-8")
    embedding.embed(source, out)
    assert sorted(p.name for p in out.iterdir()) == ["a.md", "notes.txt"]

    (source / "install.md").write_text("# Installation\n\nsomething else\n", encoding="utf-8")
    (source / "a.md").write_text("# A changed\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        embedding.embed(source, out)
    assert (out / "a.md").read_text(encoding="utf-8") == "# A\n", "a failed run leaves the output as it was"


# ---- a host that ships it as an experimental feature ----------------------------------------


def test_a_host_that_ships_it_as_experimental_gets_the_warning_under_every_title(tmp_path):
    out = tmp_path / "out"
    embed.Embedding(PACKAGE, COMMAND, HOST, INSTALL_COMMAND, PYTHON_RANGE, experimental=True).embed(SOURCE, out)
    warning = (
        "```{warning}\n"
        f"`{PACKAGE}` is an **experimental** feature of {HOST}: its Python API, command line (`{COMMAND}`), "
        "configuration and result formats may change or be removed at any time, without notice. It is provided "
        '"as is", without warranty of any kind, and you use it at your own risk.\n'
        "```\n"
    )
    pages = sorted(out.glob("*.md"))
    assert pages and [p.name for p in pages] == sorted(p.name for p in SOURCE.glob("*.md"))
    for page in pages:
        title, _, rest = page.read_text(encoding="utf-8").partition("\n")
        assert title.startswith("# ") and rest.startswith("\n" + warning), page.name


def test_the_standalone_docs_and_a_host_that_does_not_ask_get_no_warning(embedded):
    marker = "is an **experimental** feature of"
    assert not [p.name for p in SOURCE.glob("*.md") if marker in p.read_text(encoding="utf-8")]
    assert not [p.name for p in embedded.glob("*.md") if marker in p.read_text(encoding="utf-8")]


def test_a_page_without_a_title_has_no_place_for_the_warning(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.md").write_text("no title\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="a.md: the page does not start with its title"):
        embed.Embedding(PACKAGE, COMMAND, HOST, INSTALL_COMMAND, PYTHON_RANGE, experimental=True).embed(
            source, tmp_path / "out"
        )
