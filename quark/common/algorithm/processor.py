#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The processor contract shared by the torch and ONNX backends, and ``QuarkAlgorithm``, the
processor ``ALGORITHM_REGISTRY`` dispatches to by name.

One contract on both backends: a processor is constructed with ``(model, config, dataloader)``,
positionally, then ``apply()`` runs it. Only what ``model`` is differs --- an ``nn.Module`` on torch,
a ``quark.onnx.quantization.pipeline_model.OnnxPipelineModel`` on ONNX.

This module imports neither ``torch`` nor ``onnx``, so the ONNX backend can use it without pulling
in the torch one.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import fields
from enum import Enum
from typing import Any, ClassVar

from quark.common.config import BaseAlgoConfig

__all__ = ["AlgorithmStage", "Backend", "BaseAlgoProcessor", "QuarkAlgorithm"]


class Backend(Enum):
    """Which engine runs an algorithm.

    Recorded rather than inferred. ``stage`` cannot stand in for it: ``stage`` says *which pass*,
    and torch already has the same two phases ONNX does (``PreQuantOptConfig`` beside ``AlgoConfig``),
    so a torch algorithm carrying an :py:class:`AlgorithmStage` is a matter of time. Reading "has a
    stage" as "is ONNX" would then hand that algorithm a ``ModelProto`` instead of an ``nn.Module``.

    Half of an algorithm's identity in the registry, which is keyed by ``(backend, name)``: that is
    what lets the two backends' builds of ``gptq`` be registered together.
    """

    TORCH = "torch"
    ONNX = "onnx"


class AlgorithmStage(Enum):
    """Which of a pipeline's two passes runs an algorithm.

    Replaces the ``include_*`` flag and dispatch branch a built-in ONNX algorithm needs. Orthogonal
    to :py:class:`Backend`: this is position in the pipeline, not which engine.
    """

    PRE_QUANT = "pre_quant"
    POST_QUANT = "post_quant"


class BaseAlgoProcessor(ABC):
    """The common ancestor of both backends' processors. It encapsulates the logic to transform a
    model according to algorithm-specific configuration."""

    @abstractmethod
    def __init__(self, model: Any, config: Any, dataloader: Any) -> None:
        """Take the three arguments every pipeline constructs a processor with.

        :param Any model: The model to transform.
        :param Any config: This algorithm's own config, and the source of truth for every setting it
            reads.
        :param Any dataloader: Calibration data, for algorithms that run inference. ``None`` where
            the pipeline has none to offer.
        """

    @abstractmethod
    def apply(self) -> Any:
        """Run the algorithm.

        :return: ``None`` from a torch processor, which has rewritten the model in place; the
            transformed ``ModelProto`` from an ONNX one.
        :rtype: Any
        """


class QuarkAlgorithm(BaseAlgoProcessor):
    """A ``BaseAlgoProcessor`` that ``ALGORITHM_REGISTRY`` can dispatch to by name.

    A registered algorithm *is* its processor class, on either backend. The class variables state
    the contract a processor must satisfy to be registered, so that core never has to name the
    algorithm:

    * ``name`` --- the algorithm name as it appears in ``{"name": ...}`` in a config file.
      Matched case-insensitively. Unique per backend, not globally. Replaces a ``PROCESSOR_MAP``
      key, or an ``apply_*`` wrapper and its dispatch branch on ONNX.
    * ``config_class`` --- the config class this algorithm's JSON deserializes into, through its
      ``from_dict``. Replaces a branch of ``_load_quant_algo_config_from_dict``, or an
      ``ALGO_NAME_TO_CLASS`` entry on ONNX.
    * ``backend`` --- the :py:class:`Backend` that runs this algorithm. Only that backend's lookups
      can find it.
    * ``stage`` --- which :py:class:`AlgorithmStage` runs this algorithm. **Required when**
      ``backend`` **is** :py:attr:`Backend.ONNX`: each ONNX pass dispatches only its own stage, so an
      algorithm with none would be skipped by both. Torch does not dispatch on it and may leave it
      unset.
    * ``presets`` --- optional ready-made configs per model architecture, keyed by Hugging Face
      ``model_type`` (``"llama"``, ``"qwen2"``, ...). An algorithm config usually names the modules
      it walks (decoder layers, ``self_attn.v_proj``, ...), and those names differ per architecture;
      a preset fills them in, so a torch LLM user can ask for ``rotation`` without writing them out.
      Torch reads these through ``get_algo_config`` in place of an ``ALGORITHM_CONFIG_MAPS`` entry.
      ONNX has no such lookup, so an ONNX algorithm that sets ``presets`` is rejected rather than
      having them silently ignored. Like core's maps its values are shared singletons, so build a
      fresh config per model type rather than reusing one. An algorithm whose config names no
      module of the model uses :py:class:`EveryArchitecture` instead, which serves every
      architecture, including a template built directly.
    * ``dependencies`` --- optional names of the registered algorithms this one must run after, on
      its own backend. A dependency the config does not request is skipped, not an error: the
      dependencies order the algorithms a config requests, and add none. ``ALGORITHM_REGISTRY``
      refuses a registration that leaves no valid order. ONNX only for now, as torch runs its
      algorithms in the order they are listed.

    ``__init__`` keeps its three arguments as ``self.model``, ``self.config`` and
    ``self.dataloader``; override it when the algorithm needs more setup, and ``apply`` to run it.

    The class-level annotations below are annotations only --- Python does not enforce them.
    :py:meth:`validate` is what checks them, and ``ALGORITHM_REGISTRY.register`` calls it, so a
    processor that breaks the contract is rejected at registration rather than failing at some
    later lookup.

    .. code-block:: python

        class MyAlgoProcessor(QuarkAlgorithm):
            name = "myalgo"
            config_class = MyAlgoConfig
            backend = Backend.ONNX
            stage = AlgorithmStage.PRE_QUANT

            def apply(self):
                ...
    """

    name: ClassVar[str]
    config_class: ClassVar[type[BaseAlgoConfig]]
    backend: ClassVar[Backend]
    stage: ClassVar[AlgorithmStage | None] = None
    presets: ClassVar[Mapping[str, BaseAlgoConfig]] = {}
    dependencies: ClassVar[tuple[str, ...]] = ()

    def __init__(self, model: Any, config: Any, dataloader: Any) -> None:
        """Keep the three arguments every pipeline constructs a processor with.

        :param Any model: The model to transform --- an ``nn.Module`` on torch, a
            ``quark.onnx.quantization.pipeline_model.OnnxPipelineModel`` on ONNX, which bundles the model with
            the float reference model and calibration ranges that cannot be recovered from it.
        :param Any config: An instance of ``config_class``, and the source of truth for every
            setting the algorithm reads.
        :param Any dataloader: Calibration data, for algorithms that run inference. ``None`` where
            the pipeline has none to offer.
        """
        self.model = model
        self.config = config
        self.dataloader = dataloader

    @abstractmethod
    def apply(self) -> Any:
        """Run the algorithm.

        :return: ``None`` on torch, where the model is rewritten in place; the transformed
            ``ModelProto`` on ONNX, where each pass rebinds its model to what this returns.
        :rtype: Any
        """

    @classmethod
    def validate(cls) -> None:
        """Check this class satisfies the ``QuarkAlgorithm`` contract.

        Called by ``ALGORITHM_REGISTRY.register``, so a broken algorithm is reported against its
        class at registration, before any pipeline has selected it.

        :raises TypeError: If ``name``, ``config_class``, ``backend`` or ``stage`` is missing or of
            the wrong type, or if ``config_class`` does not declare ``name`` as a dataclass field.
        :raises ValueError: If ``backend`` is :py:attr:`Backend.ONNX` and ``stage`` is unset.
        :raises NotImplementedError: If ``backend`` is :py:attr:`Backend.ONNX` and ``presets`` is set,
            or :py:attr:`Backend.TORCH` and ``dependencies`` is set.
        """
        name = getattr(cls, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise TypeError(f"{cls.__name__}.name must be a non-empty string, got {name!r}.")

        dependencies = cls.dependencies
        if not isinstance(dependencies, tuple) or not all(isinstance(d, str) and d.strip() for d in dependencies):
            raise TypeError(f"{cls.__name__}.dependencies must be a tuple of algorithm names, got {dependencies!r}.")

        config_class = getattr(cls, "config_class", None)
        if not (isinstance(config_class, type) and issubclass(config_class, BaseAlgoConfig)):
            raise TypeError(f"{cls.__name__}.config_class must be a subclass of BaseAlgoConfig, got {config_class!r}.")

        # `to_dict` is `asdict`, which keeps fields only. A `name` set as a plain class attribute
        # dispatches fine but is dropped on save, so the saved config cannot be loaded back.
        if "name" not in {f.name for f in fields(config_class)}:
            raise TypeError(
                f"{config_class.__name__}.name must be a dataclass field (name: str = {name!r}), not a "
                f"plain class attribute: to_dict() would drop it and the saved config could not be loaded."
            )

        backend = getattr(cls, "backend", None)
        if not isinstance(backend, Backend):
            raise TypeError(f"{cls.__name__}.backend must be a Backend, got {backend!r}.")

        if cls.stage is not None and not isinstance(cls.stage, AlgorithmStage):
            raise TypeError(f"{cls.__name__}.stage must be an AlgorithmStage, got {cls.stage!r}.")

        # Each ONNX pass dispatches only the algorithms carrying its own stage, so a stageless ONNX
        # algorithm would register cleanly, be skipped by both passes, and quantization would finish
        # without ever running it.
        if backend is Backend.ONNX and cls.stage is None:
            raise ValueError(
                f"{cls.__name__}.stage is required for the onnx backend: an algorithm with no stage "
                f"is dispatched by neither ONNX pass, so quantization would finish without running "
                f"it. Set stage = AlgorithmStage.PRE_QUANT or stage = AlgorithmStage.POST_QUANT."
            )

        # Presets are read only by torch's `get_algo_config`; nothing on ONNX looks them up, so
        # accepting them would silently ignore what the author configured.
        if backend is Backend.ONNX and cls.presets:
            raise NotImplementedError(
                f"{cls.__name__}.presets is not supported on the onnx backend: per-architecture "
                f"presets are only read by the torch backend. Remove presets from this algorithm."
            )

        # Torch runs its algorithms in the order they are listed, so nothing there would honour them.
        if backend is Backend.TORCH and cls.dependencies:
            raise NotImplementedError(
                f"{cls.__name__}.dependencies is not supported on the torch backend: torch runs its "
                f"algorithms in the order they are listed. Remove dependencies from this algorithm."
            )
