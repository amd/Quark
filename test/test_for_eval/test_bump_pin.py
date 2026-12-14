# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""scripts/bump_pin.py, which the "Bump a backend pin" workflow runs.

uv is faked: a fake ``uv lock`` writes the versions the test says it resolved. git is faked too,
filtering its listing the way ``git ls-remote`` filters by pattern, and run for real on a throwaway
repository.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))  # bump_pin imports lockdiff, next to it
_spec = importlib.util.spec_from_file_location("bump_pin", ROOT / "scripts" / "bump_pin.py")
assert _spec and _spec.loader
bump_pin = importlib.util.module_from_spec(_spec)
sys.modules["bump_pin"] = bump_pin
_spec.loader.exec_module(bump_pin)

SHA_A = "a" * 40
SHA_B = "b" * 40


def _lock(packages: dict[str, list[str]]) -> str:
    entries = []
    for name, versions in packages.items():
        for version in versions:
            if version.startswith("git:"):
                entries.append(
                    f'[[package]]\nname = "{name}"\nversion = "1.0"\n'
                    f'source = {{ git = "https://x/{name}.git?rev={version[4:]}#{version[4:]}" }}\n'
                )
            else:
                entries.append(f'[[package]]\nname = "{name}"\nversion = "{version}"\n')
    return "version = 1\n\n" + "\n".join(entries)


class FakeUv:
    """Records each ``uv lock`` and writes the next lock the test queued."""

    def __init__(self, *locks: dict[str, list[str]]) -> None:
        self.locks = list(locks)
        self.calls: list[tuple[str, ...]] = []
        self.started_from: list[str] = []  # the lock each run found

    def lock(self, project: Path, *args: str) -> None:
        self.calls.append(args)
        self.started_from.append((project / "uv.lock").read_text())
        if not self.locks:
            raise AssertionError(f"unexpected uv lock {args}")
        (project / "uv.lock").write_text(_lock(self.locks.pop(0)))


class FakeGit(bump_pin.Git):
    """A remote with ``listing``'s refs, answering as ``git ls-remote URL PATTERN...`` does: only
    the refs a pattern matches, the pattern being the ref's whole name or its last components."""

    def __init__(self, listing: str) -> None:
        self.listing = listing
        self.asked: list[tuple[str, ...]] = []

    def ls_remote(self, url: str, *refs: str) -> str:
        self.asked.append((url, *refs))
        lines = [line for line in self.listing.splitlines() if "\t" in line]
        return "".join(
            f"{line}\n"
            for line in lines
            if any(line.split("\t")[1] == ref or line.split("\t")[1].endswith(f"/{ref}") for ref in refs)
        )


def _project(tmp_path, pyproject: str, locked: dict[str, list[str]], uv, git=None):
    (tmp_path / "pyproject.toml").write_text(pyproject)
    (tmp_path / "uv.lock").write_text(_lock(locked))
    return bump_pin.BackendProject(tmp_path, uv=uv, git=git)


PINNED = """\
[project]
name = "env"
dependencies = [
    # The evaluator.
    "evaluator==1.0",
]

[project.optional-dependencies]
cpu = ["torch==2.0"]
rocm = ["torch==2.0", "triton-rocm==3.0"]
"""


def test_a_version_rewrites_every_occurrence_of_the_pin_and_keeps_comments(tmp_path):
    uv = FakeUv({"evaluator": ["1.0"], "torch": ["2.1+cpu", "2.1+rocm"], "triton-rocm": ["3.0"]})
    project = _project(tmp_path, PINNED, {"evaluator": ["1.0"], "torch": ["2.0+cpu", "2.0+rocm"]}, uv)

    changes = project.bump([bump_pin.Target.parse("torch==2.1")])

    text = project.pyproject.read_text()
    assert text.count('"torch==2.1"') == 2 and "torch==2.0" not in text
    assert "# The evaluator." in text
    assert uv.calls == [("--upgrade-package", "torch")]
    assert [c.name for c in changes] == ["torch", "triton-rocm"]
    assert bump_pin.subject("lmeval", [bump_pin.Target("torch")], changes) == "bump torch from 2.0 to 2.1"


def test_no_version_pins_the_release_uv_resolves(tmp_path):
    # The first lock runs with the pin dropped; the second records the exact pin.
    resolved = {"evaluator": ["1.4"]}
    uv = FakeUv(resolved, resolved)
    project = _project(tmp_path, PINNED, {"evaluator": ["1.0"]}, uv)

    original = project.lockfile.read_text()
    changes = project.bump([bump_pin.Target("evaluator")])

    assert '"evaluator==1.4"' in project.pyproject.read_text()
    assert uv.calls == [("--upgrade-package", "evaluator"), ()]
    # The pinned lock starts from the original, not from the probe: nothing else moves.
    assert uv.started_from == [original, original]
    assert changes == [bump_pin.Change("evaluator", ("1.0",), ("1.4",))]


def test_no_version_pins_the_newest_release_every_index_has(tmp_path, capsys):
    uv = FakeUv({"torch": ["2.2+cpu", "2.1+rocm"]}, {"torch": ["2.1+cpu", "2.1+rocm"]})
    project = _project(tmp_path, PINNED, {"torch": ["2.0+cpu", "2.0+rocm"]}, uv)

    project.bump([bump_pin.Target("torch")])

    assert project.pyproject.read_text().count('"torch==2.1"') == 2
    assert "torch 2.2 is not on every index yet; pinning 2.1" in capsys.readouterr().err


def test_a_transitive_package_only_moves_in_the_lock(tmp_path):
    uv = FakeUv({"evaluator": ["1.0"], "transformers": ["5.2"], "tokenizers": ["0.3"]})
    locked = {"evaluator": ["1.0"], "transformers": ["5.1"], "tokenizers": ["0.2"]}
    project = _project(tmp_path, PINNED, locked, uv)
    before = project.pyproject.read_text()

    targets = [bump_pin.Target.parse("transformers==5.2"), bump_pin.Target.parse("tokenizers")]
    changes = project.bump(targets)

    assert project.pyproject.read_text() == before
    assert uv.calls == [("--upgrade-package", "transformers==5.2", "--upgrade-package", "tokenizers")]
    assert bump_pin.subject("lmeval", targets, changes) == (
        "bump tokenizers from 0.2 to 0.3 and transformers from 5.1 to 5.2"
    )


GIT = f"""\
[project]
name = "env"
dependencies = ["evaluator[hf] @ git+https://github.com/org/evaluator.git@{SHA_A}"]
"""


@pytest.mark.parametrize(
    ("revision", "listing", "ref"),
    [
        ("", f"{SHA_B}\tHEAD\n", "HEAD"),
        ("main", f"{SHA_B}\trefs/heads/main\n{SHA_A}\trefs/heads/fork/main\n", "main"),
        # An annotated tag: the tag object, and the commit it points at.
        ("v1", f"{'c' * 40}\trefs/tags/v1\n{SHA_B}\trefs/tags/v1^{{}}\n", "v1"),
    ],
)
def test_a_git_pin_moves_to_the_full_sha_its_revision_names(tmp_path, revision, listing, ref):
    git = FakeGit(listing)
    project = _project(tmp_path, GIT, {"evaluator": [f"git:{SHA_A}"]}, FakeUv({"evaluator": [f"git:{SHA_B}"]}), git)

    changes = project.bump([bump_pin.Target("evaluator", revision)])

    assert git.asked == [("https://github.com/org/evaluator.git", ref, f"refs/tags/{ref}^{{}}")]
    assert f'"evaluator[hf] @ git+https://github.com/org/evaluator.git@{SHA_B}"' in project.pyproject.read_text()
    assert changes[0].after == (f"1.0@{SHA_B[:12]}",)


def _git(cwd: Path, *args: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.com")
    done = subprocess.run(["git", *identity, *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_each_revision_resolves_to_the_commit_on_a_real_repository(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "first")
    first = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "light")
    _git(repo, "tag", "-a", "annotated", "-m", "a tag object")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "second")
    second = _git(repo, "rev-parse", "HEAD")
    assert _git(repo, "rev-parse", "annotated") != first  # the tag object, not the commit
    url = repo.as_uri()

    git = bump_pin.Git()
    assert git.resolve(url, "light") == first
    assert git.resolve(url, "annotated") == first
    assert git.resolve(url, "main") == second
    assert git.resolve(url, "") == second
    # After "--", a ref is never an option: this one names nothing and runs nothing.
    with pytest.raises(ValueError, match="does not name exactly one commit"):
        git.resolve(url, f"--upload-pack=touch {tmp_path / 'ran'}")
    assert not (tmp_path / "ran").exists()


def test_a_full_sha_needs_no_lookup_and_a_short_one_is_refused(tmp_path):
    git = FakeGit("")
    project = _project(tmp_path, GIT, {"evaluator": [f"git:{SHA_A}"]}, FakeUv({"evaluator": [f"git:{SHA_B}"]}), git)
    project.bump([bump_pin.Target("evaluator", SHA_B)])
    assert git.asked == []
    with pytest.raises(ValueError, match="short SHA"):
        project.bump([bump_pin.Target("evaluator", "bbbbbbb")])


def test_a_failed_lock_leaves_both_files_as_they_were(tmp_path):
    project = _project(tmp_path, PINNED, {"evaluator": ["1.0"]}, FakeUv())
    before = (project.pyproject.read_text(), project.lockfile.read_text())
    with pytest.raises(AssertionError, match="unexpected uv lock"):
        project.bump([bump_pin.Target("evaluator", "9.9")])
    assert (project.pyproject.read_text(), project.lockfile.read_text()) == before


def test_an_unknown_package_or_backend_is_an_error(tmp_path):
    project = _project(tmp_path, PINNED, {"evaluator": ["1.0"]}, FakeUv())
    with pytest.raises(ValueError, match="'nope' is not in"):
        project.bump([bump_pin.Target("nope")])
    with pytest.raises(ValueError, match="has no uv.lock; backends with one: .*lmeval"):
        bump_pin.BackendProject(bump_pin.BACKENDS_DIR / "nope")


def test_no_package_refreshes_the_whole_lock(tmp_path):
    uv = FakeUv({"evaluator": ["1.0"], "numpy": ["2.1"]})
    project = _project(tmp_path, PINNED, {"evaluator": ["1.0"], "numpy": ["2.0"]}, uv)
    changes = project.bump()
    assert uv.calls == [("--upgrade",)]
    assert bump_pin.subject("bfcl", [], changes) == "refresh the bfcl lock"


@pytest.mark.parametrize(
    ("text", "target"),
    [
        ("Transformers", bump_pin.Target("transformers")),
        ("torch==2.15.0", bump_pin.Target("torch", "2.15.0")),
        ("lm_eval@main", bump_pin.Target("lm-eval", "main")),
    ],
)
def test_target_spellings(text, target):
    assert bump_pin.Target.parse(text) == target


def test_the_workflow_offers_every_backend_with_dependencies():
    # PyYAML reads the `on:` key as True.
    options = _workflow()[True]["workflow_dispatch"]["inputs"]["backend"]["options"]
    with_dependencies = sorted(
        lock.parent.name
        for lock in bump_pin.BACKENDS_DIR.glob("*/uv.lock")
        if bump_pin.BackendProject(lock.parent).requirements()
    )
    assert options == with_dependencies


MARKED = """\
[project]
name = "env"
dependencies = ["evaluator==1.0"]

[project.optional-dependencies]
cpu = ["torch==2.0"]
rocm = [
    "torch==2.0; sys_platform != 'win32'",
    "triton-rocm; sys_platform != 'win32'",
    "torch==1.9; sys_platform == 'win32'",  # another index, which lags
]
"""


def test_a_version_moves_the_newest_pins_keeps_their_markers_and_leaves_the_lagging_one(tmp_path, capsys):
    uv = FakeUv({"torch": ["2.1+cpu", "2.1+rocm", "1.9+rocm"]})
    project = _project(tmp_path, MARKED, {"torch": ["2.0+cpu", "2.0+rocm", "1.9+rocm"]}, uv)

    project.bump([bump_pin.Target.parse("torch==2.1")])

    text = project.pyproject.read_text()
    assert '"torch==2.1"' in text and "\"torch==2.1; sys_platform != 'win32'\"" in text
    assert "\"torch==1.9; sys_platform == 'win32'\"" in text
    assert "\"torch==1.9; sys_platform == 'win32'\" in rocm stays: name its list or marker" in capsys.readouterr().err


def test_no_version_pins_the_newest_release_not_the_lagging_pin(tmp_path):
    # Unpinned, torch resolves to 2.1 on the CPU and Linux ROCm indexes; Windows ROCm stays 1.9.
    resolved = {"torch": ["2.1+cpu", "2.1+rocm", "1.9+rocm"]}
    uv = FakeUv(resolved, resolved)
    project = _project(tmp_path, MARKED, {"torch": ["2.0+cpu", "2.0+rocm", "1.9+rocm"], "numpy": ["2.0"]}, uv)

    project.bump([bump_pin.Target("torch"), bump_pin.Target("numpy")])

    text = project.pyproject.read_text()
    assert text.count("torch==2.1") == 2 and "\"torch==1.9; sys_platform == 'win32'\"" in text
    # numpy, not pinned, moves in the pinned lock too.
    assert uv.calls == [("--upgrade-package", "torch", "--upgrade-package", "numpy"), ("--upgrade-package", "numpy")]


def test_a_marker_moves_only_the_pins_under_it_however_it_is_spelt(tmp_path):
    uv = FakeUv({"torch": ["2.0+cpu", "2.0+rocm", "2.0+rocm"]})
    project = _project(tmp_path, MARKED, {"torch": ["2.0+cpu", "2.0+rocm", "1.9+rocm"]}, uv)

    project.bump([bump_pin.Target.parse('torch==2.0 ; sys_platform=="win32"')])

    text = project.pyproject.read_text()
    assert "\"torch==2.0; sys_platform == 'win32'\"" in text and "torch==1.9" not in text
    assert text.count("torch==2.0") == 3


def test_a_marker_no_requirement_has_is_an_error(tmp_path):
    project = _project(tmp_path, MARKED, {"torch": ["2.0+cpu"]}, FakeUv())
    with pytest.raises(ValueError, match="no torch requirement under 'sys_platform == \"darwin\"'"):
        project.bump([bump_pin.Target.parse("torch==2.1; sys_platform == 'darwin'")])


@pytest.mark.parametrize(
    ("text", "targets"),
    [
        ("torch==2.1 triton-rocm", [bump_pin.Target("torch", "2.1"), bump_pin.Target("triton-rocm")]),
        (
            "torch==2.1; sys_platform == 'win32', triton-rocm",
            [bump_pin.Target("torch", "2.1", 'sys_platform == "win32"'), bump_pin.Target("triton-rocm")],
        ),
    ],
)
def test_a_marker_runs_to_the_next_comma(text, targets):
    assert bump_pin.Target.parse_all(text) == targets


def test_every_requirement_uv_resolves_can_be_bumped(tmp_path):
    pyproject = (
        PINNED
        + """
[dependency-groups]
dev = ["pytest==8.0", { include-group = "other" }]
other = []

[tool.uv]
constraint-dependencies = ["numpy==2.0"]
"""
    )
    uv = FakeUv({"evaluator": ["1.0"], "numpy": ["2.1"], "pytest": ["8.0"]})
    project = _project(tmp_path, pyproject, {"evaluator": ["1.0"], "numpy": ["2.0"], "pytest": ["8.0"]}, uv)

    assert {r.name for r in project.requirements()} >= {"pytest", "numpy"}
    project.bump([bump_pin.Target.parse("numpy==2.1")])

    assert 'constraint-dependencies = ["numpy==2.1"]' in project.pyproject.read_text()


def test_a_bump_keeps_the_files_line_endings(tmp_path):
    # A Windows checkout may have CRLF files; the bump changes the pins, not every line.
    uv = FakeUv({"evaluator": ["1.1"]})
    project = _project(tmp_path, PINNED, {"evaluator": ["1.0"]}, uv)
    project.pyproject.write_bytes(PINNED.replace("\n", "\r\n").encode())

    project.bump([bump_pin.Target.parse("evaluator==1.1")])

    data = project.pyproject.read_bytes()
    assert b'"evaluator==1.1",\r\n' in data and b"\r\r" not in data and data.count(b"\n") == data.count(b"\r\n")


def _workflow() -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / "bump-pin.yml").read_text(encoding="utf-8"))


def _runs(job: dict) -> str:
    """What the job's steps run: their actions and commands, without the text they echo."""
    lines = "\n".join(f"{step.get('uses', '')}\n{step.get('run', '')}" for step in job["steps"]).splitlines()
    return "\n".join(line for line in lines if not line.strip().startswith("echo"))


def test_the_job_that_runs_the_bump_holds_no_token_that_can_push():
    # The bump builds and imports unreviewed packages: no App token there, and checkout keeps none.
    bump = _workflow()["jobs"]["bump"]
    assert "create-github-app-token" not in _runs(bump)
    checkout = next(step for step in bump["steps"] if str(step.get("uses", "")).startswith("actions/checkout"))
    assert checkout["with"]["persist-credentials"] is False


def _checkout(job: dict) -> dict:
    return next(step for step in job["steps"] if str(step.get("uses", "")).startswith("actions/checkout"))


def _index(job: dict, wanted) -> int:
    return next(i for i, step in enumerate(job["steps"]) if wanted(step))


def test_both_jobs_start_from_the_dispatched_commit_of_main_and_none_keeps_a_token_in_git_config():
    for job in _workflow()["jobs"].values():
        assert str(_checkout(job)["with"]["ref"]).startswith("${{ github.sha }}")
        assert _checkout(job)["with"]["persist-credentials"] is False
        assert "github.ref == 'refs/heads/main'" in job["if"]


def test_no_git_hook_or_user_config_of_the_runner_reaches_the_step_that_holds_the_token():
    publish = _workflow()["jobs"]["publish"]
    assert (
        publish["env"]["GIT_CONFIG_KEY_0"] == "core.hooksPath" and publish["env"]["GIT_CONFIG_VALUE_0"] == "/dev/null"
    )
    push = next(step for step in publish["steps"] if step.get("name") == "Open the pull request")
    assert push["env"]["GIT_CONFIG_GLOBAL"] == "/dev/null" and push["env"]["GIT_CONFIG_NOSYSTEM"] == "1"


def test_the_job_that_pushes_installs_nothing_and_runs_only_the_checker():
    publish = _workflow()["jobs"]["publish"]
    runs = _runs(publish)
    assert "create-github-app-token" in runs
    for installs in ("pip ", "uv ", "quark_eval.", "-e ."):
        assert installs not in runs, installs
    # The one thing it runs is main's standard-library-only checker, without environment or user site.
    python = [line.strip() for line in runs.splitlines() if "python" in line and "setup-python" not in line]
    assert python and all(line.startswith("python -E -s scripts/bump_publish.py ") for line in python)
    assert "core.hooksPath=/dev/null" in runs and "--force-with-lease" in runs and "--force " not in runs
    # A rerun stops for anyone else's commit, an amended bot commit too (whose author stays the bot).
    assert "--format='%an%n%cn'" in runs


def test_the_token_is_made_only_after_the_files_are_checked_and_has_only_the_scopes_it_needs():
    publish = _workflow()["jobs"]["publish"]
    accept = _index(publish, lambda step: step.get("id") == "accept")
    token = _index(publish, lambda step: "create-github-app-token" in str(step.get("uses", "")))
    assert accept < token
    scopes = {k: v for k, v in publish["steps"][token]["with"].items() if k.startswith("permission-")}
    assert scopes == {"permission-contents": "write", "permission-pull-requests": "write"}
    # Nothing that runs before the token is made can see it, and it is not in the job's own env.
    assert "GH_TOKEN" not in publish.get("env", {})
    assert all("app-token" not in str(step) for step in publish["steps"][:token])


def test_the_job_that_pushes_applies_no_patch_and_commits_only_the_backends_three_files():
    runs = _runs(_workflow()["jobs"]["publish"])
    for forbidden in ("git apply", "--name-only", "git add -A", "git add .", "git add --all", "commit -a", "git am"):
        assert forbidden not in runs, forbidden
    assert any(line.strip().startswith("git add -- ") for line in runs.splitlines())
    for name in ("pyproject.toml", "uv.lock", "__init__.py"):
        assert f"backends/${{BACKEND}}/{name}" in runs
    # Whatever else is different from main stops the job.
    assert "git status --porcelain --untracked-files=all" in runs


def test_what_the_bump_hands_over_is_plain_files_and_it_decides_nothing_the_publish_trusts():
    bump = _workflow()["jobs"]["bump"]
    assert set(bump["outputs"]) == {"changed"}
    handover = next(step for step in bump["steps"] if step.get("name") == "Hand the files over")
    assert "cp --" in handover["run"] and "git diff" not in handover["run"] and "--binary" not in handover["run"]
    for name in ("pyproject.toml", "uv.lock", "__init__.py", "upstream.txt"):
        assert name in handover["run"]


def test_the_job_that_runs_the_bump_keeps_what_it_builds_in_the_temp_folder():
    bump = _workflow()["jobs"]["bump"]
    keep = _index(bump, lambda step: "temp folder" in step.get("name", ""))
    script = bump["steps"][keep]["run"]
    for variable in (
        "HOME",
        "TMPDIR",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "PIP_CACHE_DIR",
        "UV_CACHE_DIR",
    ):
        assert f"{variable}=" in script, variable
    assert "-m venv" in script and "GITHUB_PATH" in script
    # Every install, and every run of code that was not reviewed, comes after: into that venv and home.
    for i, step in enumerate(bump["steps"]):
        if "pip install" in step.get("run", "") or "scripts/" in step.get("run", ""):
            assert i > keep, step


def test_a_bare_name_outside_a_list_stays(tmp_path):
    # A versionless bump drops the pin for a moment ("torch"), which is also a table's value here.
    pyproject = (
        PINNED
        + """
[[tool.uv.dependency-metadata]]
name = "torch"
version = "2.0"
"""
    )
    resolved = {"torch": ["2.1+cpu", "2.1+rocm"]}
    project = _project(tmp_path, pyproject, {"torch": ["2.0+cpu", "2.0+rocm"]}, FakeUv(resolved, resolved))

    project.bump([bump_pin.Target("torch")])

    text = project.pyproject.read_text()
    assert text.count('"torch==2.1"') == 2 and 'name = "torch"\n' in text


def test_a_git_pin_keeps_its_subdirectory(tmp_path):
    pyproject = f"""\
[project]
name = "env"
dependencies = ["evaluator @ git+https://github.com/org/mono.git@{SHA_A}#subdirectory=python/pkg"]
"""
    git = FakeGit(f"{SHA_B}\trefs/heads/main\n")
    project = _project(
        tmp_path, pyproject, {"evaluator": [f"git:{SHA_A}"]}, FakeUv({"evaluator": [f"git:{SHA_B}"]}), git
    )

    project.bump([bump_pin.Target("evaluator", "main")])

    assert git.asked[0][0] == "https://github.com/org/mono.git"
    pinned = f'"evaluator @ git+https://github.com/org/mono.git@{SHA_B}#subdirectory=python/pkg"'
    assert pinned in project.pyproject.read_text()


LISTS = """\
[project]
name = "env"
dependencies = []

[project.optional-dependencies]
cpu = ["torch==2.0"]
cuda = ["torch==2.0", "onnxruntime-gpu==1.31"]
cuda12 = [
    "torch==2.0",
    "onnxruntime-gpu[cuda,cudnn]==1.27",  # the newest CUDA 12 build
]
"""


def test_a_list_moves_the_pins_in_it_alone_even_an_older_one(tmp_path, capsys):
    uv = FakeUv({"onnxruntime-gpu": ["1.31", "1.28"]})
    project = _project(tmp_path, LISTS, {"onnxruntime-gpu": ["1.31", "1.27"]}, uv)

    project.bump([bump_pin.Target.parse("cuda12:onnxruntime-gpu==1.28")])

    text = project.pyproject.read_text()
    assert '"onnxruntime-gpu[cuda,cudnn]==1.28",  # the newest CUDA 12 build' in text
    assert '"onnxruntime-gpu==1.31"' in text


def test_without_a_list_the_older_pin_stays_and_the_note_says_how_to_move_it(tmp_path, capsys):
    project = _project(
        tmp_path, LISTS, {"onnxruntime-gpu": ["1.31", "1.27"]}, FakeUv({"onnxruntime-gpu": ["1.32", "1.27"]})
    )

    project.bump([bump_pin.Target.parse("onnxruntime-gpu==1.32")])

    assert '"onnxruntime-gpu==1.32"' in project.pyproject.read_text()
    assert '"onnxruntime-gpu[cuda,cudnn]==1.27" in cuda12 stays: name its list or marker' in capsys.readouterr().err


def test_a_pin_moves_only_in_its_own_list_when_another_list_has_the_same_string(tmp_path):
    project = _project(tmp_path, LISTS, {"torch": ["2.0"]}, FakeUv({"torch": ["2.0", "1.9"]}))

    project.bump([bump_pin.Target.parse("cuda12:torch==1.9")])

    text = project.pyproject.read_text()
    assert 'cpu = ["torch==2.0"]' in text and 'cuda = ["torch==2.0",' in text
    assert '    "torch==1.9",\n' in text


def test_a_list_or_marker_no_requirement_is_in_is_an_error(tmp_path):
    project = _project(tmp_path, LISTS, {"torch": ["2.0"]}, FakeUv())
    with pytest.raises(ValueError, match="no torch requirement in 'rocm'"):
        project.bump([bump_pin.Target.parse("rocm:torch==2.1")])


def test_versions_are_ordered_as_python_packaging_orders_them(tmp_path):
    assert bump_pin.version_key("1.0rc1") < bump_pin.version_key("1.0") < bump_pin.version_key("1.0.post1")
    assert bump_pin.version_key("1!0.5") > bump_pin.version_key("2.0")  # an epoch outranks the release
    pyproject = """\
[project]
name = "env"
dependencies = []

[project.optional-dependencies]
a = ["x==1.0"]
b = ["x==1.0rc1"]
"""
    project = _project(tmp_path, pyproject, {"x": ["1.0"]}, FakeUv())
    moved, held = project.pins(bump_pin.Target("x"))
    assert [r.text for r in moved] == ["x==1.0"] and [r.text for r in held] == ["x==1.0rc1"]


@pytest.mark.parametrize(
    ("text", "target"),
    [
        ("cuda12:onnxruntime-gpu==1.28", bump_pin.Target("onnxruntime-gpu", "1.28", "", "cuda12")),
        ("dev:pytest", bump_pin.Target("pytest", where="dev")),
    ],
)
def test_a_list_prefix_spelling(text, target):
    assert bump_pin.Target.parse(text) == target


def test_a_pin_that_changes_without_moving_a_locked_version_is_a_change(tmp_path, monkeypatch):
    # The pin names the build already locked: pyproject.toml changes, the lock's versions do not.
    backend = tmp_path / "demo"
    backend.mkdir()
    (backend / "pyproject.toml").write_text(PINNED)
    lock = _lock({"evaluator": ["1.0"], "torch": ["2.0+cpu"]})
    (backend / "uv.lock").write_text(lock)
    monkeypatch.setattr(bump_pin, "BACKENDS_DIR", tmp_path)
    monkeypatch.setattr(bump_pin.Uv, "lock", lambda self, project, *args: (project / "uv.lock").write_text(lock))
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    assert bump_pin.main(["demo", "torch==2.0+cpu", "--github", "--body-file", str(tmp_path / "body.md")]) == 0

    assert '"torch==2.0+cpu"' in (backend / "pyproject.toml").read_text()
    assert output.read_text() == "changed=true\nsubject=update the torch pin\n"
    assert (tmp_path / "body.md").read_text().startswith("No locked version changed")


def test_the_subject_shows_the_builds_when_only_a_labelled_one_moved():
    # cuda12's torch moved from 2.14.1 to 2.14.0, which Windows ROCm was on already: without the
    # labels, both sides read "2.14.0, 2.14.1".
    before = ("2.14.0+rocm", "2.14.1+cpu", "2.14.1+cu126")
    after = ("2.14.0+cu126", "2.14.0+rocm", "2.14.1+cpu")
    change = bump_pin.Change("torch", before, after)
    assert bump_pin.subject("lmeval", [bump_pin.Target("torch")], [change]) == (
        "bump torch from 2.14.0+rocm, 2.14.1+cpu, 2.14.1+cu126 to 2.14.0+cu126, 2.14.0+rocm, 2.14.1+cpu"
    )
    plain = bump_pin.Change("torch", ("2.0+cpu", "2.0+rocm"), ("2.1+cpu", "2.1+rocm"))
    assert bump_pin.subject("lmeval", [bump_pin.Target("torch")], [plain]) == "bump torch from 2.0 to 2.1"


def test_the_job_that_holds_the_apps_key_names_the_environment_it_belongs_to():
    assert _workflow()["jobs"]["publish"]["environment"] == "bump-publish"
