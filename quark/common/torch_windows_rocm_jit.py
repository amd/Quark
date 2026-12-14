#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Windows ROCm fixes for Quark's JIT kernel builds (QUARK-1582).

Every amd-quark release on PyPI is a universal wheel, so a Windows ROCm user builds Quark's
kernels on import through ``torch.utils.cpp_extension``. On Windows ROCm that build fails
for four reasons, each fixed here for the duration of one build:

* torch's hipify skips every source on Windows and mishandles Windows paths in the includes
  it rewrites; fixed upstream after torch 2.15 (pytorch/pytorch#194641 and #199665).
  :class:`HipifyBackport` applies both fixes to the installed torch.
* torch up to 2.14 does not find the ROCm SDK that ``rocm[devel]`` unpacks
  (pytorch/pytorch#196503), and hipcc reads ``HIP_PATH``, which a Windows HIP SDK install
  points at its own, older release. :class:`WindowsRocmJitEnvironment` points both at the
  ROCm SDK installed with torch.
* MSVC's ``cl`` cannot parse the HIP runtime headers some host sources include, so the
  build uses that SDK's ``clang-cl``.
* torch's ROCm JIT hands ``extra_cflags`` to hipcc as well, so MSVC-only flags break it:
  :meth:`WindowsRocmJitEnvironment.host_flags` keeps flags both compilers accept.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, TracebackType
from typing import Any, ClassVar

import torch

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


def _rel_path_for_hipify(path: str, output_directory: str) -> tuple[str, str]:
    """``(base, rel)`` with ``rel`` relative to ``base``, as pytorch/pytorch#199665 adds it."""
    try:
        return output_directory, os.path.relpath(path, output_directory).replace(os.sep, "/")
    except ValueError:
        # On Windows no relative path exists across drives, so anchor at the drive root instead.
        drive, rest = os.path.splitdrive(os.path.abspath(path))
        return drive + os.sep, rest.replace(os.sep, "/").lstrip("/")


class HipifyBackport:
    """Back-port of pytorch/pytorch#194641 and #199665 onto ``torch.utils.hipify.hipify_python``.

    Each function is rewritten only when its source is one of ``KNOWN_SOURCES``: the
    ``hipify`` and ``preprocessor`` of every torch release from 2.9.0 to 2.15.0, against
    which ``EDITS`` were checked. A function that already has the fix is left as is; one
    with any other source is left alone with a warning.

    TODO(QUARK-1596): remove once the minimum supported torch is 2.16.
    """

    KNOWN_SOURCES: ClassVar[dict[str, dict[str, str]]] = {
        "hipify": {
            "d5293cdfe7e12dd54663e6982ffe3e65e360311811241b1d529a3d62235cc8ce": "2.9.0, 2.9.1",
            "a0879f9dba64f49623c093fef3500010dea04e715cc3961971be43d921e043a5": "2.10.0",
            "cad21b9e8e9f80d938a4d395124c137ab4c327c8fae82bd19463320dddc929de": "2.11.0 to 2.15.0",
        },
        "preprocessor": {
            "1c111f390f002ed50c90bb2582849dd791b9f040a809a14d2dc34982b82b445d": "2.9.0 to 2.10.0",
            "8f6476598969a750a4bb17ae7c18de0164a693b9c32a910d485d8f6c5f4963d7": "2.11.0 to 2.15.0",
        },
    }

    # A function whose source has its marker already carries the upstream fix.
    FIXED_MARKERS: ClassVar[dict[str, str]] = {
        "hipify": "normalized_extra_files",
        "preprocessor": "_rel_path_for_hipify(",
    }

    # (old, new) pairs, applied in order; each ``old`` must occur exactly once.
    EDITS: ClassVar[dict[str, tuple[tuple[str, str], ...]]] = {
        # pytorch/pytorch@96879fdb (#194641): ``extra_files`` and the header paths are
        # compared with the forward-slash paths ``preprocessor`` tests, so on Windows no
        # source matched and every one was skipped, unhipified.
        "hipify": (
            (
                "        if f not in all_files_set:\n            all_files.append(f)\n",
                "        f = _to_unix_path(f)\n"
                "        normalized_extra_files.append(f)\n"
                "        if f not in all_files_set:\n"
                "            all_files.append(f)\n"
                "            all_files_set.add(f)\n"
                "    extra_files = normalized_extra_files\n",
            ),
            ("    for f in extra_files:\n", "    normalized_extra_files = []\n    for f in extra_files:\n"),
            (
                "str(path) for path in header_include_dir_path.rglob('*') if path.is_file()\n"
                "            and _fnmatch(str(path), includes)\n"
                "            and (not _fnmatch(str(path), ignores))",
                "_to_unix_path(str(path)) for path in header_include_dir_path.rglob('*') if path.is_file()\n"
                "            and _fnmatch(_to_unix_path(str(path)), includes)\n"
                "            and (not _fnmatch(_to_unix_path(str(path)), ignores))",
            ),
        ),
        # pytorch/pytorch@b76ca616 (#199665): relative paths across drives, and the
        # includes it rewrites, use forward slashes.
        "preprocessor": (
            (
                "rel_filepath = _to_unix_path(os.path.relpath(filepath, output_directory))",
                "rel_base, rel_filepath = _rel_path_for_hipify(fin_path, output_directory)",
            ),
            (
                "fout_path = os.path.abspath(os.path.join(output_directory, "
                "get_hip_file_path(rel_filepath, is_pytorch_extension)))",
                "fout_path = os.path.abspath(os.path.join(rel_base, get_hip_file_path(rel_filepath, is_pytorch_extension)))",
            ),
            (
                "return templ.format(get_hip_file_path(m.group(1), is_pytorch_extension))",
                "return templ.format(_to_unix_path(get_hip_file_path(m.group(1), is_pytorch_extension)))",
            ),
            (
                "header_rel_path = os.path.relpath(header_filepath, output_directory)\n"
                "                        header_fout_path = os.path.abspath(os.path.join(output_directory,",
                "header_rel_base, header_rel_path = _rel_path_for_hipify(header_filepath, output_directory)\n"
                "                        header_fout_path = os.path.abspath(os.path.join(header_rel_base,",
            ),
            (
                "return templ.format(os.path.relpath(header_fout_path if header_fout_path is not None\n"
                "                                                            else header_filepath, header_dir))",
                "return templ.format(_to_unix_path(os.path.relpath(header_fout_path if header_fout_path is not None\n"
                "                                                            else header_filepath, header_dir)))",
            ),
        ),
    }

    _patched: ClassVar[set[int]] = set()
    _originals: ClassVar[dict[int, dict[str, Callable[..., Any]]]] = {}

    @staticmethod
    def digest(source: str) -> str:
        return hashlib.sha256(source.encode()).hexdigest()

    @classmethod
    def original(cls, module: ModuleType, name: str) -> Callable[..., Any]:
        """``module.<name>`` as torch ships it, even after :meth:`apply` replaced it."""
        return cls._originals.get(id(module), {}).get(name) or getattr(module, name)

    @classmethod
    def source(cls, module: ModuleType, name: str) -> str:
        return inspect.getsource(cls.original(module, name))

    @classmethod
    def edited(cls, name: str, source: str) -> str:
        """``source`` with ``EDITS[name]`` applied; ``ValueError`` if an edit does not match once."""
        for old, new in cls.EDITS[name]:
            if source.count(old) != 1:
                raise ValueError(f"hipify {name}() does not match the back-port: {old.strip()[:60]!r}")
            source = source.replace(old, new)
        return source

    @classmethod
    def apply(cls, module: ModuleType | None = None) -> list[str]:
        """Rewrite the functions of ``module`` (default: torch's ``hipify_python``) that need
        the back-port; return their names. Idempotent."""
        if module is None:
            from torch.utils.hipify import hipify_python

            module = hipify_python
        if id(module) in cls._patched:
            return []
        rewritten: dict[str, str] = {}
        for name in cls.EDITS:
            source = cls.source(module, name)
            if cls.FIXED_MARKERS[name] in source:
                continue
            if cls.digest(source) not in cls.KNOWN_SOURCES[name]:
                logger.warning(
                    f"torch {torch.__version__}: hipify {name}() is not one this back-port was checked "
                    "against (QUARK-1582), so it is left as is; Quark's kernels may fail to build on Windows ROCm."
                )
                continue
            rewritten[name] = cls.edited(name, source)
        namespace = vars(module)
        namespace.setdefault("_rel_path_for_hipify", _rel_path_for_hipify)
        # Its own file name, so a traceback does not point at the wrong lines of torch's file.
        filename = f"<QUARK-1582 back-port of {inspect.getsourcefile(module)}>"
        originals = cls._originals.setdefault(id(module), {})
        for name, source in rewritten.items():
            originals[name] = getattr(module, name)
            exec(compile(source, filename, "exec"), namespace)  # noqa: S102 - torch's own source, edited above
        cls._patched.add(id(module))
        if rewritten:
            logger.info(
                f"Back-ported pytorch/pytorch#194641 and #199665 onto torch {torch.__version__}'s hipify: {sorted(rewritten)}."
            )
        return sorted(rewritten)


@functools.cache
def rocm_sdk_root() -> Path | None:
    """The ROCm SDK installed with torch (``rocm[devel]``), when it has ``hipcc``."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "rocm_sdk", "path", "--root"], capture_output=True, text=True, check=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = result.stdout.strip().splitlines()
    root = Path(lines[-1].strip()) if lines else None
    return root if root is not None and (root / "bin" / "hipcc.exe").is_file() else None


class WindowsRocmJitEnvironment:
    """Set up one JIT build of Quark's kernels on Windows ROCm; a no-op everywhere else.

    On entry: back-port torch's hipify fixes (torch < 2.16) and point ``ROCM_HOME``,
    ``ROCM_PATH``, ``HIP_PATH`` and ``HIP_DEVICE_LIB_PATH`` (and torch's own ``ROCM_HOME``,
    which torch up to 2.14 resolves wrongly) at the ROCm SDK installed with torch. On exit,
    restore them.

    ``sdk_clang_cl`` also compiles host code with the SDK's ``clang-cl`` (unless ``CXX`` is
    set): the non-stable-ABI modules include HIP headers in host sources, which MSVC's ``cl``
    cannot parse. On Windows ROCm torch (>= 2.11) only the tests build those modules; the
    stable-ABI module that users build keeps ``cl``.
    """

    def __init__(self, *, sdk_clang_cl: bool = False) -> None:
        self._sdk_clang_cl = sdk_clang_cl
        self._saved_env: dict[str, str | None] = {}
        self._saved_rocm_home: tuple[ModuleType, str | None] | None = None

    @staticmethod
    def applies() -> bool:
        return sys.platform == "win32" and torch.version.hip is not None

    @classmethod
    def host_flags(cls, flags: list[str]) -> list[str]:
        """``flags`` that both the host compiler and hipcc accept. torch's ROCm JIT hands
        ``extra_cflags`` to hipcc as well, which reads MSVC's ``/O2`` as a file name; the
        C++ standard needs no flag, since torch sets the same one for both compilers."""
        if not cls.applies():
            return flags
        return ["-O2" if flag == "/O2" else flag for flag in flags if flag != "/std:c++17"]

    def __enter__(self) -> WindowsRocmJitEnvironment:
        if not self.applies():
            return self
        if torch.torch_version.TorchVersion(torch.__version__) < "2.16":
            HipifyBackport.apply()
        root = rocm_sdk_root()
        if root is None:
            rocm_release = torch.__version__.partition("+rocm")[2] or "<your torch's ROCm version>"
            logger.warning(
                "No ROCm SDK found (`python -m rocm_sdk path --root`), so Quark's kernels are built with "
                "whatever ROCm torch finds, which usually fails. Install the ROCm SDK that matches your "
                f'PyTorch with `pip install "rocm[devel]=={rocm_release}"` from the index you installed '
                "PyTorch from, then run `rocm-sdk init`; or install Quark's pre-built ROCm wheel, which "
                "needs no compiler."
            )
            return self
        env = {
            "ROCM_HOME": str(root),
            "ROCM_PATH": str(root),
            "HIP_PATH": str(root),
            "HIP_DEVICE_LIB_PATH": str(root / "lib" / "llvm" / "amdgcn" / "bitcode"),
        }
        clang_cl = root / "lib" / "llvm" / "bin" / "clang-cl.exe"
        if self._sdk_clang_cl and "CXX" not in os.environ and clang_cl.is_file():
            env["CXX"] = str(clang_cl)
        for key, value in env.items():
            self._saved_env[key] = os.environ.get(key)
            os.environ[key] = value
        from torch.utils import cpp_extension

        current = cpp_extension.ROCM_HOME
        if current is None or not (Path(current) / "bin" / "hipcc.exe").is_file():
            self._saved_rocm_home = (cpp_extension, current)
            cpp_extension.ROCM_HOME = str(root)
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, exc_traceback: TracebackType | None
    ) -> None:
        for key, value in self._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._saved_env.clear()
        if self._saved_rocm_home is not None:
            module, value = self._saved_rocm_home
            module.ROCM_HOME = value  # type: ignore[attr-defined]
            self._saved_rocm_home = None
