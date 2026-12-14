# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""tools/hip_ep/wheel_version.py: the version of a quark-hip-ep wheel, and whether it is published.
The tools script is loaded by path (it is not part of the package)."""

from __future__ import annotations

import importlib.util
import io
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def wv():
    spec = importlib.util.spec_from_file_location(
        "hip_ep_wheel_version", ROOT / "tools" / "hip_ep" / "wheel_version.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


@pytest.mark.parametrize(
    ("describe", "version"),
    [
        ("v0.5.2-65-g6b8ac752", "0.5.2.post65"),
        ("v0.6.0-0-g1a2b3c4d", "0.6.0"),
        ("v0.6.0", "0.6.0"),
        ("0.7", "0.7"),
        ("v1.2.3-4-gabcdef0\n", "1.2.3.post4"),
    ],
)
def test_the_base_version_comes_from_the_describe(wv, describe, version):
    assert wv.base_version(describe) == version


@pytest.mark.parametrize("describe", ["", "main", "v0.5.2-g6b8ac752", "release-1", "v0.5.2-65-6b8ac752"])
def test_a_describe_that_is_not_one_is_refused(wv, describe):
    with pytest.raises(ValueError, match="not a git describe"):
        wv.base_version(describe)


def test_a_local_label_is_written_in_its_normal_form_lowercase(wv):
    assert wv.wheel_version("v0.5.2-65-g6b8ac752", "stable", suffix="R4") == "0.5.2.post65+r4"
    assert wv.wheel_version("v0.5.2-65-g6b8ac752", "stable", suffix="ROCm7.3") == "0.5.2.post65+rocm7.3"


def test_the_stable_channel_is_the_base_version_with_an_optional_local_label(wv):
    assert wv.wheel_version("v0.5.2-65-g6b8ac752", "stable") == "0.5.2.post65"
    assert wv.wheel_version("v0.5.2-65-g6b8ac752", "stable", suffix="r4") == "0.5.2.post65+r4"
    assert wv.wheel_version("v0.6.0-0-g1a2b3c4d", "stable", suffix="rocm7.3") == "0.6.0+rocm7.3"


def test_the_nightly_channel_adds_a_dev_stamp_that_sorts_before_the_release(wv):
    nightly = wv.wheel_version("v0.5.2-65-g6b8ac752", "nightly", stamp="202611060530")
    assert nightly == "0.5.2.post65.dev202611060530"
    assert wv.wheel_version("v0.5.2-65-g6b8ac752", "nightly", stamp="202611060530", suffix="r2").endswith(
        ".dev202611060530+r2"
    )
    packaging_version = pytest.importorskip("packaging.version")
    assert packaging_version.Version(nightly) < packaging_version.Version("0.5.2.post65")  # a dev release of it
    assert packaging_version.Version(nightly) > packaging_version.Version("0.5.2.post64")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"channel": "weekly"}, "channel must be one of"),
        ({"channel": "nightly"}, "needs a numeric --stamp"),
        ({"channel": "nightly", "stamp": "20261106-0530"}, "needs a numeric --stamp"),
        ({"channel": "stable", "suffix": "r 4"}, "suffix must be"),
        ({"channel": "stable", "suffix": "+r4"}, "suffix must be"),
    ],
)
def test_bad_inputs_are_refused(wv, kwargs, message):
    with pytest.raises(ValueError, match=message):
        wv.wheel_version("v0.5.2-65-g6b8ac752", **kwargs)


PAGE = """<a href="../../+f/013/17d56b/quark_hip_ep-0.5.2.post65-py3-none-manylinux_2_27_x86_64.whl#sha256=aa">x</a>
<a href="../../+f/350/348f21/quark_hip_ep-0.5.2.post65%2Br3-py3-none-win_amd64.whl#sha256=bb">y</a>
"""


@pytest.mark.parametrize(
    ("version", "published"),
    [
        ("0.5.2.post65", True),
        ("0.5.2.post65+r3", True),
        ("0.5.2.post65+r4", False),
        ("0.5.2.post6", False),
        ("0.5.2", False),
    ],
)
def test_a_version_is_published_when_a_file_of_it_is_listed(wv, version, published):
    assert wv.is_published(PAGE, version) is published


@pytest.mark.parametrize("version", ["0.5.2.post65+R3", "0.5.2.POST65+r3"])
def test_a_version_spelled_in_another_case_is_the_same_published_version(wv, version):
    assert wv.is_published(PAGE, version) is True  # PEP 440 compares them case-insensitively


def test_nothing_is_published_on_an_empty_page(wv):
    assert wv.is_published("", "0.5.2.post65") is False


def test_the_cli_prints_the_version_and_reports_a_published_one(wv, capsys, monkeypatch):
    assert wv.main(["version", "v0.5.2-65-g6b8ac752", "--channel", "nightly", "--stamp", "1", "--suffix", "r1"]) == 0
    assert capsys.readouterr().out.strip() == "0.5.2.post65.dev1+r1"
    assert wv.main(["version", "main", "--channel", "stable"]) == 2
    assert "not a git describe" in capsys.readouterr().err
    monkeypatch.setattr(wv, "fetch_simple_page", lambda index, cafile=None: PAGE)
    assert wv.main(["published", "--index", "https://example/build_bot/stable", "--version", "0.5.2.post65"]) == 4
    assert "already on" in capsys.readouterr().err
    assert wv.main(["published", "--index", "https://example/build_bot/stable", "--version", "0.9"]) == 0


def test_a_missing_package_page_means_nothing_is_published(wv, monkeypatch):
    def not_found(url, timeout, context):
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO())  # type: ignore[arg-type]

    monkeypatch.setattr(wv.urllib.request, "urlopen", not_found)
    assert wv.fetch_simple_page("https://example/build_bot/stable/") == ""


def test_an_index_it_cannot_read_is_status_3_not_published(wv, monkeypatch, capsys):
    # 1 means "published": an outage must not read as that, or the release watch would skip a release.
    def unreachable(index, cafile=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(wv, "fetch_simple_page", unreachable)
    assert wv.main(["published", "--index", "https://example/build_bot/stable", "--version", "0.6.0"]) == 3
    assert "could not read https://example/build_bot/stable" in capsys.readouterr().err


def test_a_truncated_response_is_status_3_too(wv, monkeypatch, capsys):
    def truncated(index, cafile=None):
        raise wv.http.client.IncompleteRead(b"<a href", 1000)

    monkeypatch.setattr(wv, "fetch_simple_page", truncated)
    assert wv.main(["published", "--index", "https://example/build_bot/stable", "--version", "0.6.0"]) == 3


def test_published_is_never_the_status_of_a_crash(wv):
    # Python exits 1 on an exception nothing handles: "published" must be another status.
    assert wv.PUBLISHED not in (0, 1, 2, 3)


def test_any_other_http_error_is_raised(wv, monkeypatch):
    def broken(url, timeout, context):
        raise urllib.error.HTTPError(url, 500, "Server Error", {}, io.BytesIO())  # type: ignore[arg-type]

    monkeypatch.setattr(wv.urllib.request, "urlopen", broken)
    with pytest.raises(urllib.error.HTTPError):
        wv.fetch_simple_page("https://example/build_bot/stable/")


@pytest.mark.parametrize(
    ("older", "newer"),
    [
        ("0.5.2", "0.5.2.post1"),
        ("0.5.2.post65", "0.5.3"),
        ("0.5.2.post65.dev202611060045", "0.5.2.post65"),
        ("0.5.2.post9", "0.5.2.post65"),
        ("0.5.9", "0.6"),
        ("0.6", "0.6.0.post1"),
    ],
)
def test_versions_sort_as_pep_440_sorts_them(wv, older, newer):
    assert wv.ordering(older) < wv.ordering(newer)
    packaging_version = pytest.importorskip("packaging.version")
    assert packaging_version.Version(older) < packaging_version.Version(newer)


def test_a_local_label_and_a_missing_zero_do_not_change_the_order(wv):
    assert wv.ordering("0.5.2.post65+r4") == wv.ordering("0.5.2.post65")
    assert wv.ordering("0.6") == wv.ordering("0.6.0")


PYPROJECT = """
[project.optional-dependencies]
rocm = [
    "torch==2.14.1; sys_platform != 'win32'",
    "quark-hip-ep==0.5.2.post65+r3",
]
"""


def test_the_pinned_version_is_read_from_lm_evals_pyproject(wv):
    assert wv.pinned_version(PYPROJECT) == "0.5.2.post65+r3"


@pytest.mark.parametrize(
    "text",
    [
        "rocm = []",
        PYPROJECT + '\nwindows = ["quark-hip-ep==0.6.0"]\n',
    ],
)
def test_no_pin_or_two_different_pins_is_an_error(wv, text):
    with pytest.raises(ValueError, match="expected one quark-hip-ep==<version> pin"):
        wv.pinned_version(text)


TAGS = ["v0.4.0", "v0.5.2", "v0.6.0-rc1", "nightly-20261101", "v0.5.10", "release-0.7"]


@pytest.mark.parametrize(
    ("pinned", "newest"),
    [
        ("0.5.2.post65+r3", "v0.5.10"),  # 0.5.10 is newer than 0.5.2.post65 (10 > 2)
        ("0.5.10", None),  # nothing newer: the lock is already there
        ("0.5.11", None),
        ("0.3", "v0.5.10"),
    ],
)
def test_the_newest_release_is_a_plain_tag_newer_than_the_pin(wv, pinned, newest):
    assert wv.newest_release(TAGS, pinned) == newest


def test_an_older_release_than_the_pin_is_never_picked(wv):
    # hip-ep's v0.5.2 is 65 commits older than a pinned 0.5.2.post65: picking it would lock a downgrade.
    assert wv.newest_release(["v0.5.2"], "0.5.2.post65+r3") is None


def test_the_cli_reads_the_pin_and_lists_the_remote_tags(wv, capsys, monkeypatch, tmp_path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(PYPROJECT)
    assert wv.main(["pinned", str(pyproject)]) == 0
    assert capsys.readouterr().out.strip() == "0.5.2.post65+r3"
    monkeypatch.setattr(wv, "remote_tags", lambda repo: ["v0.5.2", "v0.6.0"])
    assert wv.main(["newest-release", "--pinned", "0.5.2.post65+r3"]) == 0
    assert capsys.readouterr().out.strip() == "v0.6.0"
    monkeypatch.setattr(wv, "remote_tags", lambda repo: ["v0.5.2"])
    assert wv.main(["newest-release", "--pinned", "0.5.2.post65+r3"]) == 0
    assert capsys.readouterr().out.strip() == ""
