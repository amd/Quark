#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The algorithm registry: every ``QuarkAlgorithm`` Quark knows about, on either backend, and the
accessor core looks them up through.

Each backend fills it with its own built-ins; the torch ones are registered by importing
``quark.torch.algorithm.registry``. An out-of-tree algorithm calls ``register`` itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from quark.common.algorithm.processor import AlgorithmStage, Backend, QuarkAlgorithm
from quark.common.config import BaseAlgoConfig
from quark.common.utils.log import ScreenLogger

__all__ = ["ALGORITHM_REGISTRY", "UnknownAlgorithmError"]

logger = ScreenLogger(__name__)

_Config = TypeVar("_Config", bound=BaseAlgoConfig)


class UnknownAlgorithmError(ValueError):
    """No algorithm is registered under the requested ``(backend, name)``.

    A :py:class:`ValueError` so that a caller written against the plain exception still catches it,
    and its own type so that a caller can catch *only* this --- not the :py:class:`ValueError` a
    config's ``from_dict`` raises when it rejects one of its own fields.
    """


class _AlgorithmRegistry:
    """The registry behind ``ALGORITHM_REGISTRY``, which is its only instance.

    The algorithms it holds are private to it, reachable through ``register``, ``get``, ``resolve``,
    ``get_names`` and ``get_algorithms_for_stage``: there is no second way to add an entry, and no
    way to remove or replace one.
    """

    def __init__(self) -> None:
        # Keyed by `(backend, name)`, because a name alone does not identify an algorithm: both
        # backends ship a `gptq`, each with its own config class and processor.
        self._algorithms: dict[tuple[Backend, str], type[QuarkAlgorithm]] = {}

    def register(self, algorithm: type[QuarkAlgorithm]) -> None:
        """Register an algorithm, making it visible to every core lookup on its backend.

        The ``QuarkAlgorithm`` contract is checked here, by the class's own
        :py:meth:`~quark.common.algorithm.processor.QuarkAlgorithm.validate`: Python does not check
        class-level annotations, so an algorithm that never set ``name`` or ``config_class``, or an
        ONNX one with no ``stage``, is a perfectly valid class that would otherwise fail much later
        --- or, for the missing stage, never run at all.

        Registering the same class twice is a no-op. Registering a *different* algorithm under a
        name already taken on the same backend raises: silently replacing one would change the
        behaviour of every lookup site at once, and which of the two won would depend on import
        order. The same name on the other backend is a different entry.

        Registering an algorithm that leaves its backend's ``dependencies`` with no valid order also
        raises: a cycle, or a pre-quant algorithm that depends on a post-quant one, which the
        pre-quant pass would have to run before the model is quantized. A dependency nothing has
        registered yet is not an error; it is checked when it is registered.

        .. code-block:: python

            ALGORITHM_REGISTRY.register(MyAlgoProcessor)

        :param type[QuarkAlgorithm] algorithm: The algorithm class to register.
        :raises TypeError: If ``algorithm`` is not a ``QuarkAlgorithm`` subclass, or does not
            satisfy the contract.
        :raises ValueError: If ``algorithm`` is an ONNX algorithm with no ``stage``, a different
            algorithm is already registered under the same name on the same backend, or its
            ``dependencies`` leave no valid order.
        """
        if not (isinstance(algorithm, type) and issubclass(algorithm, QuarkAlgorithm)):
            raise TypeError(f"register expects a QuarkAlgorithm subclass, got {algorithm!r}.")

        algorithm.validate()

        # Names are matched case-insensitively everywhere, so normalize once here rather than
        # lower-casing at every lookup site.
        key = (algorithm.backend, algorithm.name.strip().lower())

        registered = self._algorithms.get(key)
        if registered is algorithm:
            return

        if registered is not None:
            raise ValueError(
                f"An algorithm named {key[1]!r} is already registered for the {key[0].value} backend "
                f"({registered.__name__}); cannot register {algorithm.__name__} under the same name."
            )

        self._check_dependencies(algorithm, key)
        self._algorithms[key] = algorithm

    def _check_dependencies(self, algorithm: type[QuarkAlgorithm], key: tuple[Backend, str]) -> None:
        """Raise unless ``algorithm``'s backend still has a valid order with ``algorithm`` added."""
        algorithms = {name: registered for (backend, name), registered in self._algorithms.items() if backend is key[0]}
        algorithms[key[1]] = algorithm
        # Only the registered dependencies constrain anything yet.
        edges = {
            name: [d for d in (d.strip().lower() for d in registered.dependencies) if d in algorithms]
            for name, registered in algorithms.items()
        }

        stages = list(AlgorithmStage)
        for name, dependencies in edges.items():
            for dependency in dependencies:
                stage, dependency_stage = algorithms[name].stage, algorithms[dependency].stage
                if (
                    stage is not None
                    and dependency_stage is not None
                    and stages.index(stage) < stages.index(dependency_stage)
                ):
                    raise ValueError(
                        f"Cannot register {algorithm.__name__}: {name!r} runs in the {stage.value} pass and "
                        f"depends on {dependency!r}, which runs in the later {dependency_stage.value} pass."
                    )

        # Depth-first search: reaching a name still on the path closes a cycle.
        done: set[str] = set()
        path: list[str] = []

        def visit(name: str) -> None:
            if name in done:
                return
            if name in path:
                cycle = " -> ".join([*path[path.index(name) :], name])
                raise ValueError(
                    f"Cannot register {algorithm.__name__}: the {key[0].value} algorithms' dependencies form "
                    f"a cycle ({cycle}), so there is no order to run them in."
                )
            path.append(name)
            for dependency in edges[name]:
                visit(dependency)
            path.pop()
            done.add(name)

        for name in edges:
            visit(name)

    def in_dependency_order(
        self, backend: Backend, configs: Sequence[_Config], stage: AlgorithmStage | None = None
    ) -> list[_Config]:
        """Order ``configs`` so that each runs after the configs its algorithm depends on.

        A dependency no config requests is skipped, and so is the order it would have implied: when
        A depends on B and B on C, but only A and C are requested, A runs after C only if it lists C
        too. Of the orders the dependencies allow, this is the one closest to the order listed: each
        step takes the first config still listed whose dependencies have all run.

        A dependency that names no algorithm registered for ``backend`` is logged as a warning, as it
        is most likely a misspelled or renamed algorithm, which would otherwise order nothing.

        :param Backend backend: The backend whose algorithms the configs name.
        :param Sequence[BaseAlgoConfig] configs: The configs to order.
        :param AlgorithmStage stage: Return only the configs whose algorithm runs in this pass.
            All of ``configs`` are ordered first, so the order within a pass is the same either way.
        :return: The configs, in an order their dependencies allow.
        :rtype: list[BaseAlgoConfig]
        :raises UnknownAlgorithmError: If a config names nothing registered for ``backend``.
        """
        dependencies = [{d.strip().lower() for d in self.get(backend, c.name).dependencies} for c in configs]
        for config, names in zip(configs, dependencies, strict=False):
            algorithm = self.get(backend, config.name)
            if stage is not None and algorithm.stage is not stage:
                continue
            for name in sorted(names):
                if (backend, name) not in self._algorithms:
                    logger.warning(
                        f"{algorithm.__name__} depends on {name!r}, which no {backend.value} algorithm is "
                        f"registered as, so that dependency orders nothing. Check the name, or import the "
                        f"module that registers it."
                    )
        remaining = list(range(len(configs)))
        ordered: list[_Config] = []
        while remaining:
            waiting = {configs[i].name.strip().lower() for i in remaining}
            # `register` refuses a cycle, so some config is always free to run.
            index = next(i for i in remaining if not dependencies[i] & waiting)
            remaining.remove(index)
            ordered.append(configs[index])
        return [c for c in ordered if stage is None or self.get(backend, c.name).stage is stage]

    def get(self, backend: Backend, name: str) -> type[QuarkAlgorithm]:
        """Look up the algorithm registered under ``name`` for ``backend``.

        Matched case-insensitively. Raises rather than returning ``None``; a caller with a fallback
        of its own asks :py:meth:`resolve` first.

        :param Backend backend: The backend doing the lookup. Algorithms registered for the other
            one are not candidates.
        :param str name: The algorithm name, as it appears in a config's ``name`` field.
        :return: The registered algorithm class.
        :rtype: type[QuarkAlgorithm]
        :raises UnknownAlgorithmError: If no algorithm is registered under ``name`` for ``backend``.
        """
        normalized = name.strip().lower()
        algorithm = self._algorithms.get((backend, normalized))
        if algorithm is not None:
            return algorithm

        # A miss on the requested backend. Worth saying if the name is taken on the other one, since
        # "registered for the wrong backend" is the more useful thing to read than "unknown".
        other = next((key[0] for key in self._algorithms if key[1] == normalized), None)
        reason = (
            f"it is registered for the {other.value} backend, not {backend.value}"
            if other is not None
            else f"nothing is registered under that name for the {backend.value} backend"
        )
        raise UnknownAlgorithmError(
            f"Unknown algorithm {name!r} for the {backend.value} backend: {reason}. If it is a "
            f"QuarkAlgorithm, import the module that registers it first: registration happens at "
            f"import time, so a module that was never imported leaves its name unknown."
        )

    def resolve(self, backend: Backend, name: str) -> bool:
        """Tell whether an algorithm is registered under ``name`` for ``backend``.

        What a caller with a fallback of its own --- core's built-in tables --- asks before
        :py:meth:`get`, so the registry keeps precedence over core for any name it claims.

        :param Backend backend: The backend doing the lookup.
        :param str name: The algorithm name, as it appears in a config's ``name`` field.
        :return: ``True`` if :py:meth:`get` would return an algorithm.
        :rtype: bool
        """
        return (backend, name.strip().lower()) in self._algorithms

    def get_names(self, backend: Backend) -> tuple[str, ...]:
        """Return the name of every algorithm registered for ``backend``, normalized, in
        registration order.

        The normalized name, not ``algorithm.name``: an algorithm registered as ``"ReviewAlgo"`` is
        reachable only as ``"reviewalgo"``, so that is the name to hand to anything that will feed
        it back to a lookup.

        :param Backend backend: The backend whose algorithms to list.
        :return: The registered names.
        :rtype: tuple[str, ...]
        """
        return tuple(name for algorithm_backend, name in self._algorithms if algorithm_backend is backend)

    def get_algorithms_for_stage(self, backend: Backend, stage: AlgorithmStage) -> tuple[type[QuarkAlgorithm], ...]:
        """Return every algorithm registered for ``backend`` that runs in ``stage``, in registration
        order.

        A tuple, not a view: the caller gets a snapshot it cannot use to add, remove or reorder
        the registry's entries.

        :param Backend backend: The backend whose algorithms to return.
        :param AlgorithmStage stage: The pass whose algorithms to return.
        :return: The matching algorithm classes.
        :rtype: tuple[type[QuarkAlgorithm], ...]
        """
        return tuple(
            algorithm
            for (algorithm_backend, _), algorithm in self._algorithms.items()
            if algorithm_backend is backend and algorithm.stage is stage
        )

    def __repr__(self) -> str:
        # Qualified by backend, because the same name can appear once per backend.
        entries = ", ".join(f"{backend.value}:{name}" for backend, name in self._algorithms)
        return f"{type(self).__name__}({entries})"


ALGORITHM_REGISTRY = _AlgorithmRegistry()
