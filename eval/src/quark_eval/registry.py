# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Backend discovery — resolve a backend name to a BackendAdapter.

Two-tier discovery (mirrors lm-eval's own model-plugin pattern):

1. entry-point group ``quark_eval.backends`` (pip-installed adapters auto-register),
2. explicit escape hatch ``--backend-plugin mod.path:Class`` (``Evaluator(plugins=[...])``) for
   local/unpublished code.

The built-in backends are listed in ``_BUILTIN`` below, relative to this package so the same sources work as
``quark_eval`` and as ``quark.eval``; they load exactly like an installed plugin's entry point, so the discovery
path is identical for first-party and third-party backends. A plugin whose name is a built-in's, by either of the
two ways to register one, is an error.
"""

from __future__ import annotations

import importlib
import importlib.metadata as md
from collections.abc import Callable

from .backend import BackendAdapter
from .errors import PluginError, UnknownBackendError

ENTRY_POINT_GROUP = "quark_eval.backends"

# Built-in backends, named relative to this package so they resolve whether it is mounted as ``quark_eval``
# or as ``quark.eval``. They are loaded exactly like an installed plugin's entry point.
_BUILTIN = {
    "echo": ".backends.echo:EchoBackend",
    "lm-eval": ".backends.lmeval:LmEvalBackend",
    "nemo": ".backends.nemo:NemoBackend",
    "evalscope": ".backends.evalscope:EvalScopeBackend",
    "bfcl": ".backends.bfcl:BfclBackend",
    "harbor": ".backends.harbor:HarborBackend",
    "pier": ".backends.pier:PierBackend",
    "swe-bench": ".backends.swebench:SweBenchBackend",
}


class BackendRegistry:
    def __init__(self) -> None:
        self._extra: dict[str, Callable[[], BackendAdapter]] = {}

    def register_plugin(self, spec: str) -> str:
        """Load an explicit ``module.path:ClassName`` backend adapter. Returns its name."""
        mod_path, _, cls_name = spec.partition(":")
        if not mod_path or not cls_name:
            raise PluginError(f"a backend plugin must be 'module.path:ClassName', got {spec!r}")
        try:
            cls = getattr(importlib.import_module(mod_path), cls_name)
            inst = _adapter(cls(), spec)
        except (ImportError, AttributeError, TypeError) as exc:
            raise PluginError(f"backend plugin {spec!r}: {exc}") from exc
        taken = self._discovered().get(inst.name)
        if taken is not None:
            raise PluginError(
                f"backend plugin {spec!r} is named {inst.name!r}, which is already registered as {taken.value!r}; "
                f"rename the plugin's backend"
            )
        if inst.name in self._extra:
            raise PluginError(
                f"backend plugin {spec!r} is named {inst.name!r}, like another backend plugin of this run; "
                f"rename one of them"
            )
        self._extra[inst.name] = cls
        return inst.name

    def _discovered(self) -> dict[str, md.EntryPoint]:
        builtin = {
            name: md.EntryPoint(name, f"{__package__}{spec}", ENTRY_POINT_GROUP) for name, spec in _BUILTIN.items()
        }
        found = dict(builtin)
        for ep in md.entry_points(group=ENTRY_POINT_GROUP):
            if ep.name in builtin:
                # The metadata of a quark-eval installed before the built-ins moved into _BUILTIN (an editable
                # install, or one beside the mounted package) still lists them, by the standalone name: the same
                # backend, not a plugin.
                if ep.value in (builtin[ep.name].value, f"quark_eval{_BUILTIN[ep.name]}"):
                    continue
                raise PluginError(
                    f"backend {ep.name!r} is registered twice: built in as {builtin[ep.name].value!r} and by an "
                    f"installed plugin as {ep.value!r}; rename the plugin's entry point"
                )
            found[ep.name] = ep
        return found

    def available(self) -> list[str]:
        names = set(self._discovered()) | set(self._extra)
        return sorted(names)

    def resolve(self, name: str) -> BackendAdapter:
        if name in self._extra:
            return _adapter(self._extra[name](), name)
        eps = self._discovered()
        if name in eps:
            try:
                return _adapter(eps[name].load()(), name)
            except (ImportError, AttributeError, TypeError) as exc:
                raise PluginError(f"backend {name!r} failed to load: {exc}") from exc
        raise UnknownBackendError(f"Unknown backend {name!r}. Available: {', '.join(self.available()) or '(none)'}")


def _adapter(obj: object, source: str) -> BackendAdapter:
    if not isinstance(obj, BackendAdapter):
        raise TypeError(
            f"backend {source!r}: {type(obj).__qualname__} must subclass {__package__}.backend.BackendAdapter"
        )
    return obj
