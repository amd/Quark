# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How each layer of a run is pinned, and the one set of keys a result records it under (QUARK-1703).

A result depends on seven kinds of input, known to quark-eval in two ways:

- The core handles four itself, for every backend, and fills them (:py:class:`CorePins`): the
  harness (the evaluator and the venv built for it from the backend's lock), the server and the
  model's weights (the request's ``services``), and the ``quark_ext`` extensions (the request's
  ``ext`` bundle).
- Three exist only inside a harness: the benchmark (dataset or tasks), the images a harness
  starts and the agent of an agent benchmark. A backend is the adapter for one harness, so only
  it knows them: it declares which it uses (``layers``) and, before the run, how each is pinned
  (:py:meth:`~.BackendAdapter.pins`); what it observed comes back from
  ``parse_output`` in ``BackendRun.observed_pins``.

For reporting, all seven go in one table (:py:class:`PinTable`), and a **layer** is one row of it.
The word means nothing more: no stacking and no order of execution (and nothing to do with Docker
image layers), and nothing that builds or runs a workload uses it. Each row is one :py:class:`Pin` of
one of five kinds:

- ``lock``: it comes from a lock file (the backend's venv);
- ``ref``: a dataset commit or tag, a Hugging Face revision;
- ``digest``: an image or a bundle by its content digest;
- ``recorded``: not pinned, but what ran is recorded;
- ``unpinned``: neither, with the reason.

A result records the table under ``provenance.pins``, and the dry run prints the same table. Pins
describe a run and never block one; the only pin failure is a backend not matching its own
declaration.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .envs import _StrEnum, override_var
from .errors import PinError

if TYPE_CHECKING:
    # ``quark_eval.config`` imports the runtime plugins when it loads, and a plugin that imports
    # ``quark_eval.runtime`` reaches ``servers``, which imports this module: so ``config`` is not
    # imported here at import time, or ``import quark_eval`` fails with that plugin installed.
    from .backend import EnvSpec
    from .config import ServiceConfig
    from .extensions import ExtensionManifest
    from .servers import ServerRuntime


class Layer(_StrEnum):
    """One row of the pin table: a kind of input that changes a result, in the order a result lists them."""

    HARNESS = "harness"
    SERVER = "server"
    MODEL = "model"
    BENCHMARK = "benchmark"
    IMAGES = "images"
    AGENT = "agent"
    EXTENSIONS = "extensions"

    @classmethod
    def backend_layers(cls) -> frozenset[Layer]:
        """The layers only a backend knows, and so declares: ``BackendAdapter.layers`` is a subset."""
        return frozenset({cls.BENCHMARK, cls.IMAGES, cls.AGENT})

    @classmethod
    def core_layers(cls) -> frozenset[Layer]:
        """The layers the core fills for every backend (:py:class:`CorePins`)."""
        return frozenset(cls) - cls.backend_layers()


class PinKind(_StrEnum):
    """How a layer is pinned. ``lock``, ``ref`` and ``digest`` pin it; ``recorded`` and
    ``unpinned`` say it is not, the first with a record of what ran."""

    LOCK = "lock"
    REF = "ref"
    DIGEST = "digest"
    RECORDED = "recorded"
    UNPINNED = "unpinned"

    @property
    def pinned(self) -> bool:
        """Whether the kind pins the layer (``lock``, ``ref``, ``digest``)."""
        return self in (PinKind.LOCK, PinKind.REF, PinKind.DIGEST)

    @property
    def strength(self) -> int:
        """How much the kind guarantees: a pinned kind, then ``recorded``, then ``unpinned``. A run
        may report a weaker kind than its backend declared (what it could not pin after all), never
        a stronger one."""
        return 2 if self.pinned else 1 if self is PinKind.RECORDED else 0


class Pin(BaseModel):
    """How one layer of a run is pinned, or that it is not (``recorded``, ``unpinned``).

    ``value`` is what identifies it: a lock digest, a ``name@commit``, an image digest. It is
    required for ``lock``, ``ref`` and ``digest`` in the result (:py:meth:`settled`), but a backend
    may declare the kind before the run, when the value is not known yet; a ``recorded`` pin may
    carry one too, when something identifies what ran (a digest over the images a job used).
    ``reason`` is required for ``recorded`` and ``unpinned``. ``detail`` holds what was recorded
    (versions, per-task digests, what a server reported); a backend must not put a secret in it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: PinKind
    value: str | None = None
    reason: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Pin:
        if self.kind in (PinKind.RECORDED, PinKind.UNPINNED) and not self.reason:
            raise ValueError(f"a {self.kind.value} pin needs a reason")
        if self.kind is PinKind.UNPINNED and self.value is not None:
            raise ValueError("an unpinned pin has no value")
        return self

    @classmethod
    def lock(cls, value: str | None = None, **detail: Any) -> Pin:
        return cls(kind=PinKind.LOCK, value=value, detail=detail)

    @classmethod
    def ref(cls, value: str | None = None, **detail: Any) -> Pin:
        return cls(kind=PinKind.REF, value=value, detail=detail)

    @classmethod
    def digest(cls, value: str | None = None, **detail: Any) -> Pin:
        return cls(kind=PinKind.DIGEST, value=value, detail=detail)

    @classmethod
    def recorded(cls, reason: str, **detail: Any) -> Pin:
        return cls(kind=PinKind.RECORDED, reason=reason, detail=detail)

    @classmethod
    def unpinned(cls, reason: str, **detail: Any) -> Pin:
        return cls(kind=PinKind.UNPINNED, reason=reason, detail=detail)

    @classmethod
    def combined(cls, kind: PinKind, items: Mapping[str, str], **detail: Any) -> Pin:
        """One pin for a layer made of several items pinned the same way: several datasets of a
        workload, one image per task. ``value`` is ``sha256:`` over the sorted ``name=value`` lines,
        so two runs over the same items get the same value, and ``detail.items`` keeps each item's
        own. ``kind`` is ``lock``, ``ref`` or ``digest``; items pinned in different ways, or some
        not at all, take the weakest kind instead (``Pin.recorded`` with the items in ``detail``).

        Raises:
            ValueError: for a kind that does not pin, or no items.
        """
        if not kind.pinned:
            raise ValueError(f"combined pins are {', '.join(k.value for k in PinKind if k.pinned)}, not {kind.value}")
        if not items:
            raise ValueError("a combined pin needs at least one item")
        lines = "".join(f"{name}={items[name]}\n" for name in sorted(items))
        value = f"sha256:{hashlib.sha256(lines.encode('utf-8')).hexdigest()}"
        return cls(kind=kind, value=value, detail={**detail, "items": {name: items[name] for name in sorted(items)}})

    @property
    def pending(self) -> bool:
        """True for a ``lock``, ``ref`` or ``digest`` pin that has no value yet."""
        return self.kind.pinned and not self.value

    def merged(self, observed: Pin) -> Pin:
        """This declared pin with what the run observed.

        The observed value fills a declared pin that had none, and the observed reason and
        ``detail`` are added. A run may report a weaker kind than was declared (``recorded`` or
        ``unpinned`` for a layer declared pinned, with its reason): the observed pin is taken as
        it is, with the details merged.

        Raises:
            PinError: for an observed value other than the declared one (the declaration was
                wrong, and the result must not carry either in silence), for another pinned kind
                than the declared one, or for a stronger kind than declared.
        """
        if observed.kind is not self.kind:
            if self.kind.pinned and observed.kind.pinned or observed.kind.strength > self.kind.strength:
                raise PinError(f"declared as {self.kind.value}, but the run observed it as {observed.kind.value}")
            return Pin(
                kind=observed.kind,
                value=observed.value,
                reason=observed.reason,
                detail={**self.detail, **observed.detail},
            )
        if self.value and observed.value and observed.value != self.value:
            raise PinError(f"declared as {self.kind.value} {self.value}, but the run observed {observed.value}")
        return Pin(
            kind=self.kind,
            value=observed.value or self.value,
            reason=observed.reason or self.reason,
            detail={**self.detail, **observed.detail},
        )

    def settled(self) -> Pin:
        """This pin, when it is complete; ``PinError`` for a ``lock``, ``ref`` or ``digest`` without a value."""
        if self.pending:
            raise PinError(f"declared as {self.kind.value}, but no value was returned for it")
        return self

    def record(self) -> dict[str, Any]:
        """The pin as a result records it: ``kind``, then ``value``, ``reason`` and ``detail`` when set."""
        found: dict[str, Any] = {"kind": self.kind.value}
        if self.value is not None:
            found["value"] = self.value
        if self.reason is not None:
            found["reason"] = self.reason
        if self.detail:
            found["detail"] = dict(self.detail)
        return found

    def summary(self) -> str:
        """What the dry run shows for it: its value, its reason, or that the value comes when it runs."""
        if self.value:
            return self.value
        return self.reason or "(known when the run starts)"


class PinTable(Mapping[Layer, Pin]):
    """The pins of one run, by layer, in the order a result lists them."""

    def __init__(self, pins: Mapping[Layer, Pin] | None = None) -> None:
        pins = pins or {}
        self._pins = {layer: pins[layer] for layer in Layer if layer in pins}

    def __getitem__(self, layer: Layer) -> Pin:
        return self._pins[layer]

    def __iter__(self) -> Iterator[Layer]:
        return iter(self._pins)

    def __len__(self) -> int:
        return len(self._pins)

    def replaced(self, layer: Layer, pin: Pin | None) -> PinTable:
        """This table with ``layer`` set to ``pin`` (removed when None)."""
        pins = {key: value for key, value in self._pins.items() if key is not layer}
        if pin is not None:
            pins[layer] = pin
        return PinTable(pins)

    def merged(self, found: Mapping[Layer | str, Pin], *, allowed: frozenset[Layer] | None = None) -> PinTable:
        """This table with what a run observed merged into its declared layers (:py:meth:`Pin.merged`).

        Args:
            found: The observed pins, by layer (a layer's name is accepted too).
            allowed: The layers ``found`` may name; by default the ones a backend declares
                (:py:meth:`Layer.backend_layers`). The core merges its own observations with every layer allowed.

        Raises:
            PinError: for a layer not in ``allowed`` or not declared, a name that is no layer, or an
                observation :py:meth:`Pin.merged` refuses.
        """
        allowed = Layer.backend_layers() if allowed is None else allowed
        pins = dict(self._pins)
        for key, pin in found.items():
            try:
                layer = Layer(key)
            except ValueError:
                raise PinError(f"the run returned a pin for '{key}', which is not a layer") from None
            if layer not in pins or layer not in allowed:
                raise PinError(f"the run returned a pin for layer '{layer.value}', which the backend did not declare")
            try:
                pins[layer] = pins[layer].merged(pin)
            except PinError as exc:
                raise PinError(f"layer '{layer.value}': {exc}") from exc
        return PinTable(pins)

    def settled(self) -> PinTable:
        """This table when every pin is complete.

        Raises:
            PinError: naming each layer declared ``lock``, ``ref`` or ``digest`` with no value.
        """
        missing = [layer.value for layer, pin in self._pins.items() if pin.pending]
        if missing:
            raise PinError(f"layer(s) {', '.join(missing)}: declared pinned, but no value was returned for them")
        return self

    def record(self) -> dict[str, dict[str, Any]]:
        """``provenance.pins``: each layer's :py:meth:`Pin.record`."""
        return {layer.value: pin.record() for layer, pin in self._pins.items()}

    def lines(self) -> list[str]:
        """The table as the dry run prints it: one line per layer."""
        return [f"{layer.value:<11} {pin.kind.value:<9} {pin.summary()}" for layer, pin in self._pins.items()]


class CorePins:
    """The four layers the core knows, filled for every backend: no backend declares them."""

    @staticmethod
    def harness(env: EnvSpec) -> Pin:
        """The evaluator and its venv: ``lock`` by the digest of the lock the venv was built from,
        ``unpinned`` for an interpreter of the user's own, and for a backend that runs with an
        image's own packages the image by its digest, which the run supplies once it pulled it."""
        if env.image is not None:
            return Pin.digest(image=env.image)
        venv = env.managed_venv
        if venv is not None:
            return Pin.lock(venv.lock_digest)
        variable = override_var(env.backend)
        whose = f" ({variable})" if os.environ.get(variable) else ""
        return Pin.unpinned(f"an interpreter of the user's own{whose}, not quark-eval's locked environment")

    @staticmethod
    def server(svc: ServiceConfig | None, runtime: ServerRuntime | None) -> Pin | None:
        """The server the workload's model is served by: its runtime's own pin for one quark-eval
        launches, ``recorded`` for one it does not (it cannot be pinned), and no layer at all for a
        model the backend loads in its own process."""
        from .config import ApiEngine, ServedEngine  # see the note on imports above

        if svc is None:
            return None
        engine = svc.engine
        if isinstance(engine, ApiEngine):
            detail = {"url": CorePins.masked_url(engine.url)}
            if engine.id:
                detail["model"] = engine.id
            return Pin.recorded("a server quark-eval does not launch cannot be pinned", **detail)
        if isinstance(engine, ServedEngine) and runtime is not None:
            return runtime.pin()
        return None

    @staticmethod
    def model(svc: ServiceConfig | None) -> Pin | None:
        """The model's weights, as the workload's service names them: not pinned to a revision yet;
        unknowable behind an external server. No layer when the workload has no service (the
        backend's own default model, which the backend's output names)."""
        from .config import ApiEngine  # see the note on imports above

        if svc is None:
            return None
        engine = svc.engine
        if isinstance(engine, ApiEngine):
            detail = {"id": engine.id} if engine.id else {}
            return Pin.unpinned("the weights behind an external server are unknown", **detail)
        return Pin.unpinned("the model is named, but its revision is not recorded", id=getattr(engine, "model", None))

    @staticmethod
    def extensions(manifest: ExtensionManifest | None) -> Pin | None:
        """The ``quark_ext`` bundle, by the digest of its files; no layer without one."""
        return None if manifest is None else Pin.digest(f"sha256:{manifest.digest()}")

    @classmethod
    def of(
        cls,
        env: EnvSpec,
        svc: ServiceConfig | None,
        runtime: ServerRuntime | None,
        manifest: ExtensionManifest | None,
    ) -> dict[Layer, Pin]:
        """Every core layer a workload has."""
        found: dict[Layer, Pin | None] = {
            Layer.HARNESS: cls.harness(env),
            Layer.SERVER: cls.server(svc, runtime),
            Layer.MODEL: cls.model(svc),
            Layer.EXTENSIONS: cls.extensions(manifest),
        }
        return {layer: pin for layer, pin in found.items() if pin is not None}

    @staticmethod
    def masked_url(url: str) -> str:
        """``url`` without its user info, query and fragment: they can hold a credential."""
        parts = urlsplit(url)
        host = parts.hostname or ""
        host = f"[{host}]" if ":" in host else host
        netloc = f"{host}:{parts.port}" if parts.port else host
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
