.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

How to Add a New ``contrib`` Algorithm
======================================

This page is the algorithm-specific companion to :doc:`intro_contrib`. It describes the mechanism
Quark provides for contributing a **quantization algorithm** for the PyTorch or ONNX backend:
``QuarkAlgorithm``. Everything in :doc:`intro_contrib` — the contribution principles,
ownership, testing and legal requirements — still applies; this page only covers the code you
write.

The walkthrough is written for the PyTorch backend. :ref:`onnx_algorithms` covers what an ONNX
algorithm does differently.

.. note::

    The scope of this mechanism is to give a developer friendly and safe way to stage new algorithms in Quark that can be optionally used. The sections below describe it in general terms; :ref:`a_worked_example` walks through the one algorithm in the Quark tree that uses it today.

.. _why_quark_algorithm:

Why ``QuarkAlgorithm``
----------------------

Historically, adding a quantization algorithm to Quark meant editing three core files:

* ``quark/torch/quantization/config/config.py`` — a branch in ``_load_quant_algo_config_from_dict``
  so the algorithm's JSON is parsed into a config object.
* ``quark/torch/quantization/config/algo_configs.py`` — an ``ALGORITHM_CONFIG_MAPS`` entry holding
  the per-model-architecture default settings.
* ``quark/torch/algorithm/api.py`` — a ``PROCESSOR_MAP`` entry so the algorithm is dispatched.

Three files owned by the Quark Core Team, edited for every algorithm, by every author. The ONNX
backend had the same problem in its own files: an ``ALGO_NAME_TO_CLASS`` entry, an ``include_*``
flag, and an ``apply_*`` wrapper with a dispatch branch.

``QuarkAlgorithm`` folds all of these contributions into the processor class you were writing
anyway, so your algorithm is a file you own plus one registration call. It is both the algorithm
and its processor: a ``BaseAlgoProcessor`` — the same contract on both backends — that also states
what core needs to dispatch to it without naming it. It lives in ``quark.common.algorithm``, which
imports neither ``torch`` nor ``onnx``, together with the one registry both backends share,
``ALGORITHM_REGISTRY``.

.. _anatomy_of_an_algorithm:

Anatomy of an Algorithm
-----------------------

A ``QuarkAlgorithm`` subclass declares these class attributes:

.. list-table::
    :header-rows: 1
    :widths: 25 75

    * - Member
      - What it is
    * - ``name``
      - The algorithm name as it appears in ``{"name": ...}`` in a config file. Matched
        case-insensitively, and unique per backend. Replaces a ``PROCESSOR_MAP`` key, or an
        ``apply_*`` wrapper and its dispatch branch on ONNX.
    * - ``config_class``
      - The config dataclass your algorithm's JSON is deserialized into, through its ``from_dict``.
        Replaces a branch of ``_load_quant_algo_config_from_dict``, or an ``ALGO_NAME_TO_CLASS``
        entry on ONNX.
    * - ``backend``
      - ``Backend.TORCH`` or ``Backend.ONNX`` — the engine that runs your algorithm. Required: only
        lookups on that backend can find it, so a PyTorch config never dispatches an ONNX algorithm of
        the same name, or the other way round.
    * - ``stage``
      - Which pass of the ONNX pipeline runs your algorithm, ``AlgorithmStage.PRE_QUANT`` or
        ``AlgorithmStage.POST_QUANT``. **Required when** ``backend`` **is** ``Backend.ONNX``. Left
        unset by PyTorch algorithms, whose order comes from the user's config.
    * - ``presets``
      - Optional, **PyTorch only**. Ready-made configs per model architecture, keyed by Hugging
        Face ``model_type`` (``"llama"``, ``"qwen2"``, ...). An algorithm config usually names the
        modules it walks (decoder layers, ``self_attn.v_proj``, ...), and those names differ per
        architecture; a preset fills them in, so an LLM user can select your algorithm by name
        without writing them out. Read by ``get_algo_config`` in place of an
        ``ALGORITHM_CONFIG_MAPS`` entry. ONNX has no such lookup, so registering an ONNX algorithm
        that sets ``presets`` raises ``NotImplementedError``.

and the two methods of every processor:

* ``__init__(model, config, dataloader)`` — the constructor both backends call. The inherited one
  keeps its arguments as ``self.model``, ``self.config`` and ``self.dataloader``; override it when
  your algorithm needs more setup, and call ``super().__init__`` so the three attributes are there.
* ``apply()`` — runs the algorithm. Abstract, so you must write it.

Python does not enforce class-level annotations, so ``ALGORITHM_REGISTRY.register`` checks the
contract, through ``QuarkAlgorithm.validate``. A class that omits ``name``, ``config_class`` or
``backend``, an ONNX algorithm without a ``stage``, or an ONNX algorithm with ``presets``, is
rejected there, at import, rather than failing later inside a lookup — or, for the missing stage
or ignored presets, never taking effect at all.

.. code-block:: python

    from quark.common.algorithm import ALGORITHM_REGISTRY, Backend, QuarkAlgorithm


    class MyAlgoProcessor(QuarkAlgorithm):
        name = "myalgo"
        config_class = MyAlgoConfig
        backend = Backend.TORCH
        presets = {"llama": MyAlgoConfig(bits=4)}

        def apply(self):
            ...  # self.model, self.config, self.dataloader


    ALGORITHM_REGISTRY.register(MyAlgoProcessor)

.. _algorithm_checklist:

Checklist
---------

* Config class subclasses ``AlgoConfig`` or ``PreQuantOptConfig`` on PyTorch, or ``BaseAlgoConfig``
  on ONNX, with a default for every field.
* Config class declares ``name`` as a dataclass field (``name: str = "myalgo"``), not a plain class
  attribute; ``register`` rejects it otherwise, since ``to_dict()`` would drop it.
* Processor subclasses ``QuarkAlgorithm`` and sets ``name``, ``config_class`` and ``backend``.
* ONNX algorithms set ``stage``; PyTorch algorithms leave it unset.
* ``apply`` implemented. On ONNX it returns the transformed model.
* Per-model defaults, if any, build a fresh config object per model type.
* Processor class passed to ``ALGORITHM_REGISTRY.register``, under a name no other algorithm on the
  same backend uses. A name matching a built-in algorithm's overrides the built-in, both when a
  config is run and when it is loaded. An algorithm shipped with Quark is registered from
  ``quark/torch/algorithm/registry.py``, which imports it; an out-of-tree algorithm calls
  ``register`` from a module its caller imports.
* Tests, ``README.md``, ``CODEOWNERS`` entry and documentation as required by :doc:`intro_contrib`.

.. _using_your_algorithm:

Using Your Algorithm
--------------------

Once registered, your algorithm behaves exactly like a built-in algorithm, and Quark uses it in
the same way:

* ``{"name": "myalgo", ...}`` in a config file deserializes to ``MyAlgoConfig``.
* ``get_supported_algorithm_types()`` lists ``"myalgo"``, and
  ``get_algo_config("myalgo", "llama")`` returns your per-model default.
* ``get_processor("myalgo")`` dispatches to ``MyAlgoProcessor``.

.. code-block:: python

    from quark.torch.quantization.config.algo_configs import get_algo_config

    algo_config = get_algo_config("myalgo", "llama")

The registry itself answers by backend and name:

.. code-block:: python

    ALGORITHM_REGISTRY.resolve(Backend.TORCH, "myalgo")  # True
    ALGORITHM_REGISTRY.get(Backend.TORCH, "myalgo")  # MyAlgoProcessor
    ALGORITHM_REGISTRY.get_algorithms_for_stage(Backend.ONNX, AlgorithmStage.PRE_QUANT)

``get`` raises ``UnknownAlgorithmError`` for a name nothing registered on that backend, and says so
when the name is registered on the other one.

.. _onnx_algorithms:

For the ONNX Backend
--------------------

An ONNX algorithm is the same ``QuarkAlgorithm``, with ``backend = Backend.ONNX`` and a
``config_class`` subclassing ``BaseAlgoConfig``. Two things differ, because the ONNX pipeline is a
model-in, model-out sequence of passes rather than an in-place rewrite.

**Return the model.** Each ONNX pass rebinds its model to what your ``apply`` returned, so it
returns the transformed ``onnx.ModelProto``, even if it edited the graph in place. The pass checks:
anything that is not an ``onnx.ModelProto`` is rejected with an error naming your algorithm.

**Set** ``stage``. It replaces the ``include_*`` flag and the ``if``/``elif`` branch an ONNX
algorithm used to need, and an ONNX algorithm has to have one: each pass dispatches only the algorithms
carrying its own stage, so ``register`` rejects an ONNX algorithm that leaves it unset rather than
let it be skipped by both passes.

.. code-block:: python

    import onnx

    from quark.common.algorithm import ALGORITHM_REGISTRY, AlgorithmStage, Backend, QuarkAlgorithm


    class MyOnnxProcessor(QuarkAlgorithm):
        name = "myonnxalgo"
        config_class = MyOnnxAlgoConfig
        backend = Backend.ONNX
        stage = AlgorithmStage.PRE_QUANT

        def apply(self) -> onnx.ModelProto:
            ...  # transform self.model, reading settings from self.config
            return self.model


    ALGORITHM_REGISTRY.register(MyOnnxProcessor)

On ONNX, ``self.model`` is an ``OnnxPipelineModel``, in both passes. ``model.model`` is the
model as of now --- the float model in the pre-quant pass, the quantized one in the post-quant pass
--- and ``apply`` returns the transformed ``ModelProto``; the pass rebinds ``model.model`` to it.

**A post-quant algorithm also reads what quantization produced.** ONNX quantizes the weights
themselves, so neither the float model nor the calibration ranges can be recovered from the
quantized model. The pipeline records them on the same object:

.. code-block:: python

    from quark.onnx.quantization.pipeline_model import OnnxPipelineModel


    class MyPostQuantProcessor(QuarkAlgorithm):
        name = "mypostalgo"
        config_class = MyPostAlgoConfig
        backend = Backend.ONNX
        stage = AlgorithmStage.POST_QUANT

        def apply(self) -> onnx.ModelProto:
            model: OnnxPipelineModel = self.model
            ...  # model.model, model.float_model, model.tensors_range, model.applied
            return model.model

Each of ``float_model``, ``node_selection``, ``tensors_range`` and ``applied`` exists from one
point of the pipeline on; reading one earlier --- ``tensors_range`` from a pre-quant algorithm, say
--- raises ``PipelineFieldNotSetError`` naming the stage that sets it.

The config goes in ``QConfig.algo_config``, the same list built-in algorithms use. Registered
algorithms run in their stage's pass of ``quantize_static`` (``quark/onnx/quantization/quantize.py``),
in the order the user listed them. To run after other algorithms, list their names in ``dependencies``:

.. code-block:: python

    class MyPostQuantProcessor(QuarkAlgorithm):
        ...
        dependencies = ("gptq",)

Each pass runs the algorithms the config requests in an order their dependencies allow; a dependency
the config does not request is skipped. Dependencies are not transitive: if ``A`` depends on ``B``
and ``B`` on ``C``, a config requesting ``A`` and ``C`` without ``B`` runs ``A`` after ``C`` only if
``A`` lists ``C`` too, which is why each built-in lists every built-in of its pass it must follow.
A dependency that names no registered algorithm is logged as a warning when the algorithm runs,
since a misspelled name would otherwise order nothing. ``ALGORITHM_REGISTRY.register`` raises if
the dependencies leave no valid order --- a cycle, or a pre-quant algorithm that depends on a
post-quant one --- so the module that registers such an algorithm fails to import. In a config
file it is the same one list: a ``{"name": ...}`` entry is looked up in ``ALGORITHM_REGISTRY``.

Quark's built-in ONNX algorithms are registered the same way, in
``quark/onnx/algorithm/builtin.py``, under the names ``cle``, ``smooth_quant``, ``quarot``,
``gptq``, ``bias_correction``, ``auto_mixprecision``, ``adaround`` and ``adaquant``. Those names are
taken, and they are the names to list in ``dependencies``. Each built-in takes its arguments from
its own config (``CLEConfig``, ``GPTQConfig``, ...) and from nothing else: the legacy ``include_*``
arguments and algorithm keys of ``extra_options`` are converted to those configs before any
algorithm runs, by ``quark/onnx/quantization/config/legacy_arguments.py``. A new algorithm needs no
entry there --- it has no legacy arguments to convert.

.. _a_worked_example:

A Worked Example: ``rotation``
------------------------------

Quark's QuaRot/SpinQuant ``rotation`` algorithm is registered through this mechanism, and is the
example to read. It lives in ``quark/torch/algorithm/rotation/rotation.py`` --- the same file as
the implementation, because the registration *is* four class attributes on the processor:

.. code-block:: python

    class RotationProcessor(QuarkAlgorithm):
        name = "rotation"
        config_class = RotationConfig
        backend = Backend.TORCH
        presets = ROTATION_MAP

and ``registry.py`` imports the class and registers it:

.. code-block:: python

    from quark.common.algorithm import ALGORITHM_REGISTRY
    from quark.torch.algorithm.rotation.rotation import RotationProcessor

    ALGORITHM_REGISTRY.register(RotationProcessor)

Two further things it demonstrates that the general description above does not.

**The direction of the registration matters.** If the rotation module registered itself — with a
decorator, or a call in its own body — it would only be registered once something imported it, and
whether a lookup found ``"rotation"`` would depend on what the process had imported earlier.
Registering from ``registry.py`` makes running the registry module and filling it the same event,
so a caller holding the ``ALGORITHM_REGISTRY`` of the torch backend is holding a complete one. An
out-of-tree algorithm has no such guarantee available and must make sure its own module is
imported.

**Backward-compatibility rewrites belong on the config class.** Rotation has one:
``online_config.shared_input_rotation``, a removed key that Quark wrote into the exported
``config.json`` of every online-rotation model while it existed, dropped on the way in so those
checkpoints still load. Core used to rewrite it before parsing. It now lives in
``RotationConfig.from_dict``, which means every path that builds a ``RotationConfig`` gets it and
not just the two config loaders, and retiring it later is a deletion inside one method.

Not every deprecation earns a rewrite: rotation's ``random`` field was removed outright, and a
config still setting it now fails with a ``TypeError``.

That is the property the whole mechanism exists to provide: an algorithm's behaviour, its
deprecations and its eventual removal are all edits inside files its author owns, with no config
loader, ``PROCESSOR_MAP`` or ``ALGORITHM_CONFIG_MAPS`` change.

.. _algorithm_tests_and_docs:

Tests and Documentation
-----------------------

The requirements in :ref:`testing_contribution` and :ref:`documenting_contribution` apply
unchanged. For a contributed algorithm specifically, please cover at least:

* Your config class deserializes from a representative config dict, including any migration its
  ``from_dict`` performs.
* ``get_processor`` returns your processor, and ``get_algo_config`` your per-model defaults, for
  your algorithm's name.
* Each entry of your ``presets`` is an independent object.
* On ONNX: your algorithm runs in its stage and returns a model.

Quark's own tests live in ``test/test_for_torch/test_algo_registry.py`` and
``test/test_for_onnx/test_onnx_algo_registry.py``, which cover the registry machinery against test
doubles, and ``test/test_for_torch/test_rotation_algorithm.py``, which covers the registered
``rotation`` algorithm described in :ref:`a_worked_example` and is the closer model for your own.
Your tests belong in ``quark/contrib/your-component-name/tests/`` and should cover your algorithm.

.. _algorithm_registry_migration:

Migrating from 0.13
-------------------

In 0.13, ``ALGORITHM_REGISTRY.register`` took a ``QuarkAlgorithm`` instance, ``get(name)`` returned
``None`` for an unknown name, and ``get_algorithms()`` listed every algorithm. Now ``register``
takes a ``QuarkAlgorithm`` subclass from ``quark.common.algorithm``; ``get(backend, name)`` requires
a ``Backend`` and raises ``UnknownAlgorithmError`` for an unknown name, so use
``resolve(backend, name)`` to test for one without raising; and ``get_algorithms()`` is removed in
favour of ``get_names(backend)`` and ``get_algorithms_for_stage(backend, stage)``.
