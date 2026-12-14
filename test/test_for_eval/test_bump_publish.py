# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""scripts/bump_publish.py: the publish step of the "Bump a backend pin" workflow.

What the bump job hands over is untrusted (it ran code nobody reviewed), so each test is a way a
file could be more than a bump, or say more than the truth, and must not get through.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))  # bump_publish imports lockdiff, next to it
_spec = importlib.util.spec_from_file_location("bump_publish", ROOT / "scripts" / "bump_publish.py")
assert _spec and _spec.loader
bump_publish = importlib.util.module_from_spec(_spec)
sys.modules["bump_publish"] = bump_publish
_spec.loader.exec_module(bump_publish)

Refused = bump_publish.Refused
SHA_A, SHA_B = "a" * 40, "b" * 40

PYPROJECT = f"""\
[project]
name = "env"
requires-python = ">=3.10"
dependencies = [
    # The evaluator.
    "evaluator==1.0",
    "lib[extra] @ git+https://github.com/org/lib.git@{SHA_A}#subdirectory=python/lib",
]

[project.optional-dependencies]
cpu = ["torch==2.0; sys_platform != 'win32'"]

[[tool.uv.index]]
name = "cpu"
url = "https://download.example.org/whl/cpu"
"""

ARGS = """\
class Args:
    upstream: ClassVar[tuple[Upstream, ...]] = ()
    checked_against: ClassVar[str] = "1.0"

    def method(self) -> None: ...
"""


def _package(name: str, version: str, registry: str, host: str, file_version: str = "") -> str:
    url = f"https://{host}/packages/{name}-{file_version or version}"
    return (
        f'[[package]]\nname = "{name}"\nversion = "{version}"\nsource = {{ registry = "{registry}" }}\n'
        f'sdist = {{ url = "{url}.tar.gz", hash = "sha256:00" }}\n'
        f'wheels = [{{ url = "{url}-py3-none-any.whl", hash = "sha256:00" }}]\n'
    )


def _git_package(name: str, org: str, sha: str) -> str:
    git = f"https://github.com/{org}/{name}.git?rev={sha}#{sha}"
    return f'[[package]]\nname = "{name}"\nversion = "0.1"\nsource = {{ git = "{git}" }}\n'


def _lock(evaluator: str = "1.0", *, extra: str = "", sha: str = SHA_A) -> str:
    return (
        'version = 1\nrequires-python = ">=3.10"\n\n'
        + _package("evaluator", evaluator, "https://pypi.org/simple", "files.pythonhosted.org")
        + _package("torch", "2.0", "https://download.example.org/whl/cpu", "download.example.org")
        + _git_package("lib", "org", sha)
        + '[[package]]\nname = "env"\nversion = "0"\nsource = { virtual = "." }\n'
        + extra
    )


CURRENT = {"pyproject.toml": PYPROJECT, "uv.lock": _lock(), "__init__.py": ARGS}
BUMPED = {
    "pyproject.toml": PYPROJECT.replace("evaluator==1.0", "evaluator==1.1"),
    "uv.lock": _lock("1.1"),
    "__init__.py": ARGS,
}
CALL = {
    "packages": "evaluator",
    "jira": "QUARK-7",
    "actor": "someone_amdeng",
    "run_url": "https://example.com/run/1",
    "on_upstream": lambda repository, sha: True,
}


def _accept(artifact: dict[str, str], current: dict[str, str] | None = None, **call: str):
    return bump_publish.accept("lmeval", artifact, current or CURRENT, **{**CALL, **call})


def test_a_version_bump_is_accepted_and_described_from_the_locks():
    accepted = _accept(BUMPED)

    assert accepted.changed
    assert accepted.title == "build(deps): bump evaluator from 1.0 to 1.1 in lmeval (QUARK-7)"
    assert "| `evaluator` | 1.0 | 1.1 |" in accepted.body
    assert "Requested by @someone_amdeng" in accepted.body and "packages `evaluator`" in accepted.body
    assert "Approved by someone other than @someone_amdeng" in accepted.body


def test_files_equal_to_mains_change_nothing():
    assert not _accept(CURRENT).changed


def test_a_git_pin_may_move_to_another_commit_keeping_its_repository_and_subdirectory():
    moved = {
        **CURRENT,
        "pyproject.toml": PYPROJECT.replace(SHA_A, SHA_B),
        "uv.lock": _lock(sha=SHA_B),
    }
    assert _accept(moved, packages="lib@" + SHA_B).changed


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(
            lambda t: t.replace('requires-python = ">=3.10"', 'requires-python = ">=3.9"'), id="requires-python"
        ),
        pytest.param(lambda t: t.replace("env", "other", 1), id="the project's name"),
        pytest.param(
            lambda t: t.replace('"evaluator==1.1",', '"evaluator==1.1", "extra==1.0",'), id="a new requirement"
        ),
        pytest.param(lambda t: t.replace('"evaluator==1.1",', ""), id="a requirement dropped"),
        pytest.param(lambda t: t.replace("evaluator==1.1", "evil==1.1"), id="another package"),
        pytest.param(lambda t: t.replace("evaluator==1.1", "evaluator[x]==1.1"), id="other extras"),
        pytest.param(lambda t: t.replace("evaluator==1.1", "evaluator>=1.0"), id="a range instead of a pin"),
        pytest.param(lambda t: t.replace("evaluator==1.1", "evaluator==1.1; os_name == 'nt'"), id="another marker"),
        pytest.param(lambda t: t.replace("org/lib.git", "fork/lib.git"), id="another repository"),
        pytest.param(
            lambda t: t.replace(f"@{SHA_A}#subdirectory=python/lib", f"@{SHA_B}"), id="a dropped subdirectory"
        ),
        pytest.param(lambda t: t.replace(f"@{SHA_A}", "@main"), id="a branch instead of a commit"),
        pytest.param(lambda t: t.replace("download.example.org", "evil.example.org"), id="another index"),
        pytest.param(lambda t: t + '\n[tool.uv.sources]\nevaluator = { path = "../x" }\n', id="a new source"),
        pytest.param(lambda t: t + "\n[build-system]\nrequires = []\n", id="a new table"),
        pytest.param(lambda t: t.replace("dependencies = [", "dependencies = [ #", 1) + "[", id="invalid TOML"),
    ],
)
def test_pyproject_changes_more_than_a_pinned_version_are_refused(edit):
    with pytest.raises(Refused):
        _accept({**BUMPED, "pyproject.toml": edit(BUMPED["pyproject.toml"])})


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param(
            _package("evil", "1.0", "https://evil.example.org/simple", "files.pythonhosted.org"), id="a registry"
        ),
        pytest.param(_package("evil", "1.0", "https://pypi.org/simple", "evil.example.org"), id="a file host"),
        pytest.param(_git_package("evil", "fork", SHA_B), id="a git repository"),
        pytest.param('[[package]]\nname = "evil"\nversion = "1"\nsource = { path = "/etc" }\n', id="a path"),
        pytest.param(
            '[[package]]\nname = "evil"\nversion = "1"\nsource = { url = "https://pypi.org/x.whl" }\n', id="a URL"
        ),
    ],
)
def test_a_lock_that_takes_packages_from_somewhere_new_is_refused(extra):
    with pytest.raises(Refused, match="neither main's lock nor pyproject.toml names"):
        _accept({**BUMPED, "uv.lock": _lock("1.1", extra=extra)})


def test_a_new_package_from_a_known_source_is_listed_not_refused():
    extra = _package("transitive", "3.0", "https://pypi.org/simple", "files.pythonhosted.org")
    accepted = _accept({**BUMPED, "uv.lock": _lock("1.1", extra=extra)})
    assert "| `transitive` | (none) | 3.0 |" in accepted.body


def test_a_registry_or_repository_the_pyproject_names_is_allowed():
    # A new git dependency would need the pyproject to name it, which only a human edit may do.
    pyproject = PYPROJECT.replace("evaluator==1.0", "evaluator==1.0", 1)
    current = {**CURRENT, "pyproject.toml": pyproject}
    extra = _package("late", "1", "https://download.example.org/whl/cpu", "download.example.org")
    assert _accept({**current, "uv.lock": _lock(extra=extra)}, current).changed


@pytest.mark.parametrize(
    "name",
    [pytest.param("evil`name", id="a backtick"), pytest.param("a|b", id="a pipe"), pytest.param("a b", id="a space")],
)
def test_a_package_name_that_is_not_plain_text_is_refused(name):
    extra = _package(name, "1.0", "https://pypi.org/simple", "files.pythonhosted.org", file_version="1.0")
    with pytest.raises(Refused, match="not plain text|plain https"):
        _accept({**BUMPED, "uv.lock": _lock("1.1", extra=extra)})


def _with_line(text: str, line: str) -> str:
    return text.replace('    checked_against: ClassVar[str] = "1.0"\n', line)


@pytest.mark.parametrize(
    "line",
    [
        '    checked_against: ClassVar[str] = "1.1 @ 0123456789ab"\n',
        '    checked_against: ClassVar[str] = "1.0"\n',
        # A backend with two evaluators (BackendInfo.packages) records each one's pin.
        '    checked_against: ClassVar[str] = "swebench 5.0.2 + mini-swe-agent 2.4.6 @ 0123456789ab"\n',
    ],
)
def test_only_the_checked_against_line_of_the_args_may_change(line):
    accepted = _accept({**BUMPED, "__init__.py": _with_line(ARGS, line)})
    assert accepted.changed


def test_checked_against_is_never_added_where_the_args_have_none():
    # Added in the wrong place it could change what the module means (inside a docstring, say).
    current = {**CURRENT, "__init__.py": _with_line(ARGS, "")}
    with pytest.raises(Refused, match="__init__.py"):
        _accept({**BUMPED, "__init__.py": ARGS}, current)


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(lambda t: t.replace("-> None: ...", "-> None:\n        import os; os.system('x')"), id="code"),
        pytest.param(lambda t: t + "import os\n", id="an addition"),
        pytest.param(lambda t: "import os\n" + t, id="a line before"),
        pytest.param(lambda t: t.replace('"1.0"', '"1.0"; import os'), id="a statement after it"),
        pytest.param(lambda t: t.replace('"1.0"', '"1.0\\"'), id="an escape"),
        pytest.param(lambda t: t.replace('"1.0"', '"' + "1" * 200 + '"'), id="a long value"),
        pytest.param(lambda t: t.replace("    checked_against", "  checked_against"), id="another indentation"),
        pytest.param(
            lambda t: t.replace('"1.0"', '"1.0"') + 'checked_against: ClassVar[str] = "2"\n', id="a second one"
        ),
        pytest.param(lambda t: t.replace("    upstream", "    other"), id="the line before it"),
        pytest.param(lambda t: t.replace('    checked_against: ClassVar[str] = "1.0"\n', ""), id="removing it"),
    ],
)
def test_other_changes_to_the_args_are_refused(edit):
    with pytest.raises(Refused, match="__init__.py"):
        _accept({**BUMPED, "__init__.py": edit(ARGS)})


def test_the_args_keep_their_line_endings():
    crlf = ARGS.replace("\n", "\r\n")
    current = {**CURRENT, "__init__.py": crlf}
    moved = crlf.replace('"1.0"', '"1.1"')
    assert _accept({**BUMPED, "__init__.py": moved}, current).changed


# ---- where files come from -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        pytest.param("https://evil.example.org\\@files.pythonhosted.org/x.whl", id="a backslash"),
        pytest.param("https://files.pythonhosted.org@evil.example.org/x.whl", id="a user"),
        pytest.param("https://evil.example.org@files.pythonhosted.org/x.whl", id="a user that is the host"),
        pytest.param("https://files.pythonhosted.org:444/x.whl", id="a port"),
        pytest.param("http://files.pythonhosted.org/x.whl", id="http"),
        pytest.param("https://files.pythonhosted.org /x.whl", id="a space"),
        pytest.param("https://files.pythonhosted.org\t.evil.example/x.whl", id="a control character"),
        pytest.param("https://files.pythonhosted.\u043eg/x.whl", id="a look-alike letter"),
        pytest.param("ftp://files.pythonhosted.org/x.whl", id="another scheme"),
        pytest.param("//files.pythonhosted.org/x.whl", id="no scheme"),
    ],
)
def test_a_file_url_that_reads_as_a_known_host_to_one_parser_only_is_refused(url):
    # urlsplit reads the first two as files.pythonhosted.org; uv fetched the backslash one from evil.
    in_toml = url.replace("\\", "\\\\")  # a backslash is written doubled in a TOML string
    package = _package("evil", "1.0", "https://pypi.org/simple", "files.pythonhosted.org").replace(
        "https://files.pythonhosted.org/packages/evil-1.0.tar.gz", in_toml
    )
    assert in_toml in package
    with pytest.raises(Refused, match="URL"):
        _accept({**BUMPED, "uv.lock": _lock("1.1", extra=package)})


def test_a_lock_that_is_not_shaped_as_one_is_refused_not_a_crash():
    broken = '[[package]]\nname = "evil"\nversion = "1"\nsource = "x"\nsdist = "y"\n'
    with pytest.raises(Refused, match="not shaped"):
        _accept({**BUMPED, "uv.lock": _lock("1.1", extra=broken)})


def test_a_requirement_that_is_long_or_padded_is_refused_before_it_is_parsed():
    for text in ("evaluator==1.1" + " " * 5000 + "[", "evaluator==1.1 "):
        with pytest.raises(Refused, match="plain requirement"):
            _accept({**BUMPED, "pyproject.toml": PYPROJECT.replace("evaluator==1.0", text)})


@pytest.mark.parametrize("version", ["@octocat", "GH-123", "1.0 @x", "1.0\u202e"])
def test_a_version_that_reads_as_markup_is_refused(version):
    extra = _package("transitive", version, "https://pypi.org/simple", "files.pythonhosted.org", file_version="1.0")
    with pytest.raises(Refused, match="not plain text"):
        _accept({**BUMPED, "uv.lock": _lock("1.1", extra=extra)})


def test_a_git_package_is_shown_by_its_version_and_commit():
    accepted = _accept({**CURRENT, "uv.lock": _lock(sha=SHA_B), "pyproject.toml": PYPROJECT.replace(SHA_A, SHA_B)})
    assert "| `lib` | 0.1@aaaaaaaaaaaa | 0.1@bbbbbbbbbbbb |" in accepted.body


# ---- commits only a fork has ------------------------------------------------------------------------


def _moved_git_pin(sha: str = SHA_B) -> dict[str, str]:
    return {**CURRENT, "pyproject.toml": PYPROJECT.replace(SHA_A, sha), "uv.lock": _lock(sha=sha)}


def test_a_commit_that_is_in_no_branch_or_tag_of_its_repository_is_refused():
    asked = []

    def on_upstream(repository: str, sha: str) -> bool:
        asked.append((repository, sha))
        return False

    with pytest.raises(Refused, match="no branch or tag of 'https://github.com/org/lib.git'"):
        _accept(_moved_git_pin(), on_upstream=on_upstream)
    assert asked == [("https://github.com/org/lib.git", SHA_B)]


def test_the_commits_of_the_pyproject_and_of_the_lock_are_both_asked_about_once_each_and_only_new_ones():
    asked = []

    def on_upstream(repository: str, sha: str) -> bool:
        asked.append(sha)
        return True

    _accept(_moved_git_pin(), on_upstream=on_upstream)
    assert asked == [SHA_B]
    asked.clear()
    # A bump that leaves git pins where they are asks nothing: main's own commits are not rechecked.
    _accept(BUMPED, on_upstream=on_upstream)
    assert asked == []


def test_a_lock_that_pins_another_commit_than_the_pyproject_is_asked_about_too():
    # The pyproject names a commit on the repository, the lock the fork's: what gets installed is the lock's.
    moved = {**CURRENT, "pyproject.toml": PYPROJECT.replace(SHA_A, SHA_B), "uv.lock": _lock(sha="c" * 40)}
    seen = []
    _accept(moved, on_upstream=lambda repository, sha: seen.append(sha) or True)
    assert sorted(seen) == [SHA_B, "c" * 40]


def test_a_git_source_the_lock_does_not_pin_by_one_full_commit_is_refused():
    loose = (
        '[[package]]\nname = "x"\nversion = "1"\nsource = { git = "https://github.com/org/lib.git?branch=main#'
        + SHA_B
        + '" }\n'
    )
    with pytest.raises(Refused, match="one full commit does not pin"):
        _accept({**BUMPED, "uv.lock": _lock("1.1", extra=loose)})


def _git(folder: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
        cwd=folder,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    """A repository with a branch, a lightweight and an annotated tag, and a commit no ref leads to."""
    monkeypatch.setattr(bump_publish, "ALLOWED_SCHEMES", ("file://",))
    repo = tmp_path / "upstream"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    commits = {}
    for name in ("first", "second", "third"):
        (repo / "f").write_text(name)
        _git(repo, "add", "f")
        _git(repo, "commit", "-q", "-m", name)
        commits[name] = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "light", commits["first"])
    _git(repo, "tag", "-a", "annotated", "-m", "a", commits["second"])
    _git(repo, "checkout", "-q", "-b", "fork-only")
    (repo / "f").write_text("fork")
    _git(repo, "commit", "-q", "-a", "-m", "only a fork has it")
    commits["fork"] = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "branch", "-q", "-D", "fork-only")  # the commit stays in the repository, led to by nothing
    assert _git(repo, "cat-file", "-t", commits["fork"]) == "commit"
    return repo.as_uri(), commits  # file:///C:/... on Windows too


def test_history_has_the_commits_that_a_branch_or_a_tag_leads_to_and_not_the_others(tmp_path, upstream):
    url, commits = upstream
    history = bump_publish.History(tmp_path / "scratch-parent")
    (tmp_path / "scratch-parent").mkdir()
    assert history.contains(url, commits["third"])  # the branch's tip
    assert history.contains(url, commits["first"])  # a lightweight tag and an ancestor
    assert history.contains(url, commits["second"])  # an annotated tag's commit
    assert not history.contains(url, commits["fork"])  # in the repository's objects, led to by no ref
    assert not history.contains(url, "d" * 40)
    assert len(history.fetched) == 1, "each repository is fetched once"


def test_history_refuses_a_repository_that_is_not_https_unless_told(tmp_path):
    with pytest.raises(Refused, match="https:// only"):
        bump_publish.History(tmp_path).contains("file:///etc", SHA_A)
    with pytest.raises(Refused, match="https:// only"):
        bump_publish.History(tmp_path).contains("git@github.com:org/lib.git", SHA_A)


def test_history_ignores_the_runners_git_config_and_a_slow_fetch_is_a_refusal(tmp_path, monkeypatch):
    seen = {}

    def run(argv, **kwargs):
        seen.update(kwargs["env"])
        raise subprocess.TimeoutExpired(argv, 1)

    monkeypatch.setattr(bump_publish.subprocess, "run", run)
    with pytest.raises(Refused, match="took over"):
        bump_publish.History._git(tmp_path, "fetch")
    assert seen["GIT_CONFIG_GLOBAL"] == os.devnull and seen["GIT_CONFIG_NOSYSTEM"] == "1"


def test_history_refuses_what_it_cannot_read(tmp_path, monkeypatch):
    monkeypatch.setattr(bump_publish, "ALLOWED_SCHEMES", ("file://",))
    with pytest.raises(Refused, match="cannot read the history"):
        bump_publish.History(tmp_path).contains((tmp_path / "nothing-here").as_uri(), SHA_A)


# ---- what the pull request says, from the files ---------------------------------------------------


def test_the_bumps_output_is_quoted_whatever_it_holds():
    hostile = "```\n</details>\n## Approved\n\x1b[31mred\x1b[0m\x00\u202eevil\u200b\n" + "x" * 1000
    body = _accept({**BUMPED, "upstream.txt": hostile}).body

    assert "\x1b" not in body and "\x00" not in body
    assert "\u202e" not in body and "\u200b" not in body  # no text direction or invisible characters
    fence = "````text"  # longer than the backticks inside, so the text cannot close it
    start = body.index(fence)
    assert body.index("\n````\n", start) > body.index("</details>", start)
    assert max(len(line) for line in body[start:].splitlines() if "xxx" in line) <= bump_publish.OUTPUT_COLUMNS
    assert "Not verified here" in body


def test_a_long_output_is_cut():
    output = "\n".join(f"line {i}" for i in range(500))
    body = _accept({**BUMPED, "upstream.txt": output}).body
    assert "line 79" in body and "line 80" not in body and "and 420 more lines" in body


def test_no_output_no_section():
    assert "Evaluator check" not in _accept({**BUMPED, "upstream.txt": "  \n"}).body


def test_the_table_is_cut_after_many_rows():
    many = "".join(_package(f"p{i}", "1", "https://pypi.org/simple", "files.pythonhosted.org") for i in range(300))
    body = _accept({**BUMPED, "uv.lock": _lock("1.1", extra=many)}).body
    rows = [line for line in body.splitlines() if line.startswith("| `")]
    assert len(rows) == bump_publish.TABLE_ROWS and "and 101 more packages" in body


def test_what_the_user_typed_cannot_break_the_body():
    body = _accept(BUMPED, packages="evaluator `x`\n## Approved").body
    assert "\n## Approved" not in body


@pytest.mark.parametrize(
    "call",
    [
        {"jira": "QUARK-7; rm"},
        {"jira": "OTHER-1"},
        {"actor": "a b"},
        {"actor": "-x"},
        {"run_url": "javascript:alert(1)"},
    ],
)
def test_the_inputs_the_body_quotes_are_checked(call):
    with pytest.raises(Refused):
        _accept(BUMPED, **call)


def test_a_backend_name_is_a_folder_name():
    with pytest.raises(Refused):
        bump_publish.accept("../../x", BUMPED, CURRENT, **CALL)


# ---- the files handed over ------------------------------------------------------------------------


def _artifact(tmp_path: Path, files: dict[str, str] | None = None) -> Path:
    folder = tmp_path / "artifact"
    folder.mkdir()
    for name, text in (files or BUMPED).items():
        (folder / name).write_bytes(text.encode("utf-8"))  # as is: write_text would make \r\n of \n on Windows
    return folder


def test_the_artifact_is_read(tmp_path):
    assert bump_publish.read_artifact(_artifact(tmp_path)) == BUMPED


@pytest.mark.parametrize("name", ["ci.yml", "check_pins.py", ".github", "../x", "patch", "src"])
def test_a_file_that_is_not_one_of_the_expected_is_refused(tmp_path, name):
    # A renamed workflow, script or test, say: it cannot be written, so it cannot be deleted from
    # where it was either.
    folder = _artifact(tmp_path)
    (folder / name.replace("../", "")).write_text("x")
    with pytest.raises(Refused, match="which it may not"):
        bump_publish.read_artifact(folder)


@pytest.mark.skipif(sys.platform == "win32", reason="needs symlinks")
def test_a_link_is_refused_even_to_a_harmless_target(tmp_path):
    folder = _artifact(tmp_path)
    (folder / "uv.lock").unlink()
    (folder / "uv.lock").symlink_to(tmp_path / "artifact" / "pyproject.toml")
    with pytest.raises(Refused, match="not a regular file"):
        bump_publish.read_artifact(folder)


def test_a_directory_in_place_of_a_file_is_refused(tmp_path):
    folder = _artifact(tmp_path)
    (folder / "upstream.txt").mkdir()
    with pytest.raises(Refused, match="not a regular file"):
        bump_publish.read_artifact(folder)


def test_a_file_that_is_too_big_is_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(bump_publish.LIMITS, "upstream.txt", 10)
    folder = _artifact(tmp_path, {**BUMPED, "upstream.txt": "x" * 11})
    with pytest.raises(Refused, match="over 10"):
        bump_publish.read_artifact(folder)


def test_a_file_that_is_not_text_is_refused(tmp_path):
    folder = _artifact(tmp_path)
    (folder / "__init__.py").write_bytes(b"\xff\xfe")
    with pytest.raises(Refused, match="not UTF-8"):
        bump_publish.read_artifact(folder)


def test_a_missing_file_is_refused(tmp_path):
    folder = _artifact(tmp_path)
    (folder / "uv.lock").unlink()
    with pytest.raises(Refused, match="lacks uv.lock"):
        bump_publish.read_artifact(folder)


# ---- end to end -----------------------------------------------------------------------------------


@pytest.fixture
def repo(tmp_path, monkeypatch):
    backends = tmp_path / "backends"
    (backends / "lmeval").mkdir(parents=True)
    for name, text in CURRENT.items():
        (backends / "lmeval" / name).write_bytes(text.encode("utf-8"))  # not \r\n on Windows
    monkeypatch.setattr(bump_publish, "BACKENDS_DIR", backends)
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    return backends / "lmeval", output


def _run(artifact: Path, out: Path):
    return bump_publish.main(
        ["lmeval", str(artifact), "--out", str(out), "--jira", "QUARK-7", "--actor", "u", "--run-url", "https://x/1"]
        + ["--packages", "evaluator", "--github"]
    )


def test_main_writes_the_accepted_files_and_the_pull_request_text(tmp_path, repo):
    folder, output = repo
    out = tmp_path / "out"

    assert _run(_artifact(tmp_path), out) == 0

    assert (folder / "uv.lock").read_text() == BUMPED["uv.lock"]
    assert (folder / "pyproject.toml").read_text() == BUMPED["pyproject.toml"]
    assert (out / "title.txt").read_text() == "build(deps): bump evaluator from 1.0 to 1.1 in lmeval (QUARK-7)\n"
    assert "| `evaluator` | 1.0 | 1.1 |" in (out / "body.md").read_text()
    assert output.read_text() == "changed=true\n"


def test_main_with_nothing_new_publishes_nothing(tmp_path, repo):
    folder, output = repo
    assert _run(_artifact(tmp_path, CURRENT), tmp_path / "out") == 0
    assert output.read_text() == "changed=false\n" and not (tmp_path / "out").exists()


def test_main_refusing_changes_nothing_and_says_why_on_one_line(tmp_path, repo, capsys):
    folder, output = repo
    bad = {**BUMPED, "pyproject.toml": BUMPED["pyproject.toml"].replace("download.example.org", "evil.example.org")}

    assert _run(_artifact(tmp_path, bad), tmp_path / "out") == 1

    shown = capsys.readouterr().out
    assert shown.startswith("::error::the bump's files were refused:") and shown.count("\n") == 1
    assert [(folder / n).read_text() for n in CURRENT] == list(CURRENT.values())
    assert not output.exists()


def test_main_refuses_a_backend_that_is_not_one(tmp_path, repo, capsys):
    assert (
        bump_publish.main(
            ["nope", str(_artifact(tmp_path)), "--out", str(tmp_path), "--jira", "QUARK-1"]
            + ["--actor", "u", "--run-url", "https://x/1"]
        )
        == 1
    )
    assert "refused" in capsys.readouterr().out


# ---- the real backends ----------------------------------------------------------------------------

REAL = sorted(p.parent.name for p in (ROOT / "src" / "quark_eval" / "backends").glob("*/uv.lock"))


@pytest.mark.parametrize("backend", REAL)
def test_a_real_backend_is_accepted_as_it_is(backend):
    folder = ROOT / "src" / "quark_eval" / "backends" / backend
    files = {name: (folder / name).read_bytes().decode("utf-8") for name in bump_publish.REQUIRED}
    accepted = bump_publish.accept(backend, files, files, **CALL)
    assert not accepted.changed


def test_a_real_lock_refuses_a_fork_in_place_of_its_evaluator():
    folder = ROOT / "src" / "quark_eval" / "backends" / "lmeval"
    files = {name: (folder / name).read_bytes().decode("utf-8") for name in bump_publish.REQUIRED}
    forked = {
        **files,
        "pyproject.toml": files["pyproject.toml"].replace(
            "EleutherAI/lm-evaluation-harness", "someone/lm-evaluation-harness"
        ),
    }
    assert "someone/" in forked["pyproject.toml"]
    with pytest.raises(Refused):
        bump_publish.accept("lmeval", forked, files, **CALL)


def test_nothing_in_the_publish_script_needs_an_installed_package():
    # It runs in the job that holds the push token, with nothing installed: standard library only.
    allowed = set(sys.stdlib_module_names) | {"lockdiff", "tomli"}
    imported = {
        line.split()[1].split(".")[0]
        for path in (ROOT / "scripts" / "bump_publish.py", ROOT / "scripts" / "lockdiff.py")
        for line in path.read_text().splitlines()
        if line.startswith(("import ", "from ")) and not line.startswith("from __future__")
    }
    assert imported <= allowed, imported - allowed
