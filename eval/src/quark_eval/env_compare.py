# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The environment variables that change a run's results, which a re-run compares (QUARK-1657).

A run records the whole environment each of its processes received (``RanFrom.record``, QUARK-1725);
this says which of those variables can change what the run computes, so a re-run can say when one
of them differs from the snapshot's run. Each part of a run declares its own patterns in
``result_env``, as it declares ``unsupported_hosts``: a backend, an engine and a GPU vendor
(:py:class:`DeclaresResultEnv`). :py:class:`ComparedEnv` takes them for the parts of one run.

A pattern is a shell-style glob, upper case, as the variables are named: ``CUDA_*`` or
``*_VISIBLE_DEVICES``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any, ClassVar

from .envs import ACCELERATOR_VAR
from .errors import EnvironmentChangedWarning
from .overrides import Secrets


class DeclaresResultEnv:
    """A part of a run whose results environment variables can change: a backend, an engine, a GPU
    vendor. It declares them in ``result_env``, which is checked when the class is defined, as
    ``unsupported_hosts`` is (``HostSupport``), so a mistake fails at import, not by comparing too
    much or nothing."""

    result_env: ClassVar[tuple[str, ...]] = ()
    """The environment variables (glob patterns, upper case: ``VLLM_*``, ``*_VISIBLE_DEVICES``) that
    change this part's results: a re-run warns when one differs from the snapshot's run. The core
    adds the ones every run has (``ComparedEnv.CORE``, ``ComparedEnv.MODEL_STACK``); a location
    (``ComparedEnv.EXCLUDED``) is never compared."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Reject a ``result_env`` that is not a tuple of patterns: ``("VLLM_*")``, a string for want
        of a comma, would compare each of its letters, ``*`` among them, so every variable."""
        super().__init_subclass__(**kwargs)
        declared = cls.result_env
        owner = f"{cls.__name__}.result_env"
        if not isinstance(declared, tuple):
            raise TypeError(f"{owner} is {declared!r}, not a tuple of patterns (one pattern is ('VLLM_*',))")
        try:
            ComparedEnv.check(declared, owner)
        except ValueError as exc:
            raise TypeError(str(exc)) from None


@dataclass(frozen=True)
class _Part:
    """One part of a run that gets this machine's environment: the patterns it compares, and the
    variables its config sets for it (``runtime.env``), which are the config's, not the machine's."""

    patterns: tuple[str, ...]
    set_by_config: frozenset[str]

    def takes(self, name: str) -> bool:
        return name not in self.set_by_config and any(fnmatchcase(name, p) for p in self.patterns)


class ComparedEnv:
    """The environment variables of this machine that change one run's results: for each part of the
    run that gets this machine's environment (a backend or a launched server run as a process here),
    what the core adds, what the part declares, the GPU vendor's and the user's ``compare_env``,
    except a location and what the part's own config sets. A variable some part takes is recorded
    (``recorded``) and compared on a re-run (``warning``)."""

    CORE: ClassVar[tuple[str, ...]] = (ACCELERATOR_VAR,)
    """What quark-eval itself reads that changes results, among its declared variables
    (``QuarkEvalEnv``): the accelerator, which picks the torch build and the venvs. Its other
    variables do not: ``QUARK_EVAL_CACHE`` is a location, ``QUARK_EVAL_<NAME>_PYTHON`` an
    interpreter (``_interpreters`` records it), and ``QUARK_EVAL_NEMO_API_KEY`` is one quark-eval
    sets for NeMo. Declared names, not ``QUARK_EVAL_*``, which would also catch a harness's own
    variables (CI's ``QUARK_EVAL_E2E_*``, a run id among them)."""
    MODEL_STACK: ClassVar[tuple[str, ...]] = (
        "PYTORCH_*",
        "TORCH_*",
        "TORCHINDUCTOR_*",
        "TRITON_*",
        "TRANSFORMERS_*",
        "HF_*",
    )
    """The libraries under every backend and engine that most results depend on (the model stack of
    ``RanFrom.MODEL_STACK``): how they load and run a model."""
    EXCLUDED: ClassVar[tuple[str, ...]] = (
        "QUARK_EVAL_*_PYTHON",  # an interpreter, recorded by ``_interpreters``
        "*_DIR",
        "*_PATH",
        "*_HOME",
        "*_ROOT",
        "*CACHE*",
    )
    """Locations: variables that say where something is or where it caches (``HF_HOME``,
    ``HF_HUB_CACHE``, ``VLLM_CACHE_ROOT``, ``TORCHINDUCTOR_CACHE_DIR``), which differ between machines
    without changing a result, whoever declares them. ``QUARK_EVAL_<NAME>_PYTHON`` is excluded as
    well: it is an interpreter, which ``_interpreters`` records."""
    SET: ClassVar[str] = "set"
    """What the snapshot records for a variable named like a secret: that it was set, never its value."""
    UNSET: ClassVar[str] = "unset"

    _PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"^[A-Z0-9_*]+$")
    _PREFIX: ClassVar[re.Pattern[str]] = re.compile(r"[A-Z][A-Z0-9_]*")

    def __init__(self, parts: Iterable[_Part] = ()) -> None:
        self.parts = tuple(parts)

    @classmethod
    def of(
        cls,
        parts: Iterable[tuple[Iterable[str], Iterable[str]]],
        gpus: Iterable[str] = (),
        compare_env: Sequence[str] | None = None,
    ) -> ComparedEnv:
        """The variables a run compares. ``parts`` are its parts that get this machine's environment,
        each as what it declares (``result_env``) and the names its config sets for it
        (``runtime.env``); ``gpus`` is the machine's GPU vendor's ``result_env``; ``compare_env``
        the request's list of prefixes. A run with no such part compares nothing."""
        shared = (*cls.CORE, *cls.MODEL_STACK, *gpus, *cls.user_patterns(compare_env or ()))
        return cls(
            _Part(tuple(dict.fromkeys((*shared, *declared))), frozenset(set_by_config))
            for declared, set_by_config in parts
        )

    @classmethod
    def check(cls, patterns: Iterable[str], owner: str) -> tuple[str, ...]:
        """``patterns`` as declared by ``owner`` (``<class>.result_env``), each checked: upper case
        letters, digits, ``_`` and ``*``, and not only ``*``, which would compare every variable.

        Raises:
            ValueError: when one is not a pattern.
        """
        checked = tuple(patterns)
        for pattern in checked:
            if not cls._PATTERN.match(pattern) or pattern.strip("*_") == "":
                raise ValueError(
                    f"{owner}: {pattern!r} is not a variable pattern: upper case letters, digits, '_' and '*', "
                    "such as 'CUDA_*' or '*_VISIBLE_DEVICES'"
                )
        return checked

    @classmethod
    def user_patterns(cls, prefixes: Iterable[str]) -> tuple[str, ...]:
        """The patterns for the run-level list of prefixes a user adds (``compare_env``: ``AITER_``):
        each prefix, then ``*``. An empty iterable gives none; the config refuses an empty list itself.

        Raises:
            ValueError: when a prefix adds nothing, naming why: it is not upper case letters, digits
                and ``_``; it is set twice, or another one of the list already covers it; every run
                compares it already (``HF_``); or every name it matches is a location (``MY_CACHE_``).
        """
        always = [p.removesuffix("*") for p in (*cls.CORE, *cls.MODEL_STACK) if p.endswith("*")]
        seen: list[str] = []
        for prefix in prefixes:
            if not cls._PREFIX.fullmatch(prefix):
                raise ValueError(
                    f"{prefix!r} is not a variable prefix: upper case letters, digits and '_', starting with a "
                    "letter, such as 'AITER_' (it matches AITER_ and every name that starts with it)"
                )
            if prefix in seen:
                raise ValueError(f"the prefix {prefix!r} is set twice")
            covering = next((p for p in always if prefix.startswith(p)), None)
            if covering is not None:
                raise ValueError(f"every run compares {covering}* already: remove {prefix!r}")
            pair = next(((p, prefix) for p in seen if prefix.startswith(p)), None) or next(
                ((prefix, p) for p in seen if p.startswith(prefix)), None
            )
            if pair is not None:
                raise ValueError(f"{pair[0]!r} covers {pair[1]!r} already: remove one")
            if "CACHE" in prefix:
                raise ValueError(f"every variable {prefix!r} matches is a location (has CACHE in it), never compared")
            seen.append(prefix)
        return tuple(f"{prefix}*" for prefix in seen)

    def compares(self, name: str) -> bool:
        """Whether a part of the run takes ``name`` from this machine and it is not a location."""
        return any(part.takes(name) for part in self.parts) and not any(fnmatchcase(name, p) for p in self.EXCLUDED)

    def recorded(self, environ: Mapping[str, str]) -> dict[str, str]:
        """The variables of ``environ`` this run compares, sorted by name, as the snapshot records
        them (``_env``): a variable named like a secret (``Secrets.env_name``) as ``SET``, not by its
        value, since a snapshot is kept and shared."""
        return {
            name: self.SET if Secrets.env_name(name) else value
            for name, value in sorted(environ.items())
            if self.compares(name)
        }

    def changes(self, before: Mapping[str, str], now: Mapping[str, str]) -> dict[str, tuple[str | None, str | None]]:
        """The variables that differ between a snapshot's recording (``before``) and this run's
        (``now``), each as ``(was, is)``, None for unset, by name. A recorded variable this run does
        not compare at all (its part is not in this run, or its config sets it now) is not a
        difference; one it compares and finds unset is."""
        return {
            name: (before.get(name), now.get(name))
            for name in sorted({*before, *now})
            if before.get(name) != now.get(name) and (name in now or self.compares(name))
        }

    def warning(self, before: Mapping[str, str] | None, now: Mapping[str, str]) -> EnvironmentChangedWarning | None:
        """One warning naming each variable added, removed or changed since the snapshot's run
        (``before``, its ``_env``); None when nothing differs, or for a snapshot written before they
        were recorded, or a config that is not a snapshot (``before`` None)."""
        found = self.changes(before, now) if before is not None else {}
        if not found:
            return None
        lines = "\n".join(f"  {self.describe(name, was, is_now)}" for name, (was, is_now) in found.items())
        return EnvironmentChangedWarning(
            "the environment differs from the snapshot's run, in variables that change results; "
            f"this run may not reproduce its scores:\n{lines}\n"
            "To re-run it the same way, set them as the snapshot's run had them."
        )

    @classmethod
    def describe(cls, name: str, was: str | None, is_now: str | None) -> str:
        """One variable's difference for a warning: ``NAME: 'old' → 'new'``, ``unset`` for none, and
        ``set`` and ``unset`` only for a secret."""
        if Secrets.env_name(name):
            was, is_now = (cls.SET if was is not None else None), (cls.SET if is_now is not None else None)
            return f"{name}: {was or cls.UNSET} → {is_now or cls.UNSET}"
        return f"{name}: {cls.UNSET if was is None else repr(was)} → {cls.UNSET if is_now is None else repr(is_now)}"
