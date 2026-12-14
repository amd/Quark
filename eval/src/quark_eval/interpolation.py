# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``${VAR}`` in the config: a string value takes a variable from the environment quark-eval runs
in, so one config serves every job (``containers.labels: {slurm_job_id: "${SLURM_JOB_ID}"}``).

The config is expanded once it is loaded and every override applied, before it is validated, so
an ``-O`` value can use a variable too. Only ``${NAME}`` is a variable, with ``NAME`` made of
letters, digits and ``_``, not starting with a digit. A variable that is not set is an error:
there are no defaults (``${VAR:-x}``), so a run never quietly takes a value nobody chose. Write
``$${`` for a literal ``${``; a ``$`` anywhere else is left as it is.

The snapshot records the value a variable had, so it re-runs the same; a variable named like a
secret (``Secrets.env_name``: KEY, TOKEN, SECRET or PASSWORD in its name) is recorded as
:py:data:`MASK` instead, in the snapshot and the config hash. The list of changes the overrides
made shows a value as written, ``${VAR}`` and all.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .errors import ConfigError
from .overrides import Secrets

MASK = "***"
"""What the snapshot records in place of a variable named like a secret."""

Path = tuple[str | int, ...]
"""Where a value sits in the config: its keys and list positions, from the top."""

# ``$${`` (a literal ``${``), or ``${`` and what follows it up to the first ``}``.
_TOKEN = re.compile(r"\$\$\{|\$\{([^}]*)(\}?)")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def render(path: Path) -> str:
    """``path`` as a config path: ``services.main.runtime.labels.job``, ``workloads[0].runtime.env.X``."""
    return "".join(f"[{step}]" if isinstance(step, int) else f".{step}" for step in path).lstrip(".")


@dataclass
class Expanded:
    """A config with every ``${VAR}`` replaced by its value (``data``), and, by path, each string
    that took a secret-named variable, as it is recorded instead (``masked``)."""

    data: Any
    masked: dict[Path, str] = field(default_factory=dict)


def expand(data: Any, environ: Mapping[str, str]) -> Expanded:
    """``data`` (a loaded config: mappings, lists and scalars) with each ``${VAR}`` in its string
    values replaced from ``environ``, and ``$${`` by ``${``. Keys are not expanded.

    Raises:
        ConfigError: naming the field, when a variable is not set or a ``${`` is not a variable.
    """
    expanded = Expanded(None)
    expanded.data = _expand(data, (), environ, expanded.masked)
    return expanded


def _expand(value: Any, path: Path, environ: Mapping[str, str], masked: dict[Path, str]) -> Any:
    if isinstance(value, dict):
        return {k: _expand(v, (*path, str(k)), environ, masked) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, (*path, i), environ, masked) for i, v in enumerate(value)]
    if not isinstance(value, str) or "${" not in value:
        return value
    return _expand_string(value, path, environ, masked)


def _expand_string(value: str, path: Path, environ: Mapping[str, str], masked: dict[Path, str]) -> str:
    secret = False

    def substitute(match: re.Match[str], *, mask: bool) -> str:
        nonlocal secret
        if match.group(0) == "$${":
            return "${"
        name, closed = match.group(1), match.group(2)
        if not closed:
            raise ConfigError(
                f"{render(path)}: '${{' starts a variable that has no closing '}}' in {value!r}; "
                "write '$${' for a literal '${'."
            )
        if not _NAME.fullmatch(name):
            hint = " (defaults are not supported)" if ":" in name or "-" in name else ""
            raise ConfigError(
                f"{render(path)}: '${{{name}}}' is not a variable{hint}: write ${{NAME}}, NAME being letters, "
                "digits and '_', or '$${' for a literal '${'."
            )
        if name not in environ:
            raise ConfigError(f"{render(path)}: the environment variable {name} is not set (used as ${{{name}}}).")
        if Secrets.env_name(name):
            secret = True
            if mask:
                return MASK
        return environ[name]

    result = _TOKEN.sub(lambda m: substitute(m, mask=False), value)
    if secret:
        masked[path] = _TOKEN.sub(lambda m: substitute(m, mask=True), value)
    return result


def escape(data: Any) -> Any:
    """``data`` with every ``${`` in its string values written ``$${``, so expanding it gives
    ``data`` back: how a config whose values are already expanded is written down."""
    if isinstance(data, dict):
        return {k: escape(v) for k, v in data.items()}
    if isinstance(data, list):
        return [escape(v) for v in data]
    if isinstance(data, str):
        return data.replace("${", "$${")
    return data


def mask(data: Any, masked: Mapping[Path, str]) -> list[str]:
    """Put each recorded form in ``masked`` in place, in ``data`` (the validated config, dumped);
    the paths masked. A value validation made something other than a string is masked whole."""
    done = []
    for path, recorded in masked.items():
        parent: Any = data
        for step in path[:-1]:
            try:
                parent = parent[step]
            except (KeyError, IndexError, TypeError):
                break
        else:
            last = path[-1]
            try:
                parent[last]
            except (KeyError, IndexError, TypeError):
                continue
            parent[last] = recorded if isinstance(parent[last], str) else MASK
            done.append(render(path))
    return done
