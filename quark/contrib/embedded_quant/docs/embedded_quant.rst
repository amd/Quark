.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

EMBEDDED_QUANT:
===============

.. note::

   EMBEDDED_QUANT is a community contribution in Quark's ``contrib`` area.
   For questions, bugs, or feedback, please open a GitHub issue and tag
   ``@mhenriet``.

EMBEDDED_QUANT wraps PyVaisw algorithms so that users can prepare a network for embedded
execution with FlexML. It provides an end-to-end pipeline that combines **Quark
quantization** (through ``generate_qconfig``, described below) with **Iriz
Deep Quantization** fine-tuning to produce highly optimized ONNX models targeting AMD
embedded inference hardware. It supports VINT8, MX6 and mixed MX6/BF16 models. For MX6
the ONNX/Iriz equivalence check is skipped.

Package and examples
--------------------

The importable core lives in the ``quark.contrib.embedded_quant`` package
(``deep_q_model_quantizer``, ``deep_quantization_algo_config``), with unit tests under
``quark/contrib/embedded_quant/test``. The runnable CLIs (``deep_quantization.py``) live
under ``examples/contrib/embedded_quant``.

The end-to-end walkthrough — generate a fine-tuned quantized onnx.

Main and mixed quantization types
---------------------------------

``generate_qconfig(model, main_quantization_type, mixed_quantization_type, mixed_selection)``
builds the Quark ``QConfig``. The three parameters are case-insensitive, and every main type
can be combined with every mixed type.

- ``main_quantization_type``: the precision of the network.

  - ``"VINT8"`` (default): ``XInt8Spec``, INT8 with power-of-two scales.
  - ``"MX6"``: MX6 on the Convs and the nodes detected around them; the other nodes are
    excluded.
  - ``"BF16"``: BF16 everywhere.
  - ``"MX6_BF16"`` and ``"MX6_VINT8"``: MX6 on the Convs and the nodes detected around
    them, the rest in BF16 and in VINT8. The name lists MX6 first although the global
    precision is the second type.

  A depthwise ``Conv`` (``group == C_in``, ``group != 1``, 2D) cannot be MX6. It takes the
  global precision (BF16 or VINT8), and is excluded (FP32) under ``"MX6"``.

  Under ``"MX6_BF16"`` the BFP nodes convert as the device does. The device keeps the output
  of an MX6 Conv and its fused activation in bf16, and converts the result to MX6 only for a
  consumer that is a Conv: ``Conv -> bf16 -> SiLU -> bf16`` when an Add reads the SiLU,
  ``Conv -> bf16 -> SiLU -> bf16 -> MX6 -> Conv`` when a Conv reads it. The config sets
  ``RefineBF16RoundingMode``, which decides this for each BFP node from its consumers and sets
  the device's bf16 rounding modes (activations half away from zero, weights and bias truncated).
  ``DedicatedQDQPair`` is on, so a tensor read by a Conv and by a BF16 node, such as a MaxPool,
  is converted to MX6 for the Conv only. ``RemoveQDQConvSilu`` stays off:
  it removes the bf16 node between the ``Sigmoid`` and the ``Mul`` of a SiLU, and the device
  rounds the ``Sigmoid`` output to bf16. ``RefineBF16RoundingMode`` and ``RemoveQDQConvSilu``
  are in Quark 0.14; Quark 0.13 ignores them with a warning.

  Under ``"MX6"`` the config sets ``RefineBF16RoundingMode``, with ``DedicatedQDQPair`` off.
  It also sets ``RemoveQDQConvSilu``, so that no node sits between the ``Sigmoid`` and the
  ``Mul`` and the SiLU is detected as ``Mul(x, Sigmoid(x))``.

- ``mixed_selection``: which nodes are selected, ignored when ``mixed_quantization_type`` is
  ``"NONE"``. It ports the VAISW mixed presets ``BeforeLastConv`` and ``AfterLastConv``.

  - ``"BEFORE_LAST_CONV"`` (default): ``T ∪ C``.
  - ``"AFTER_LAST_CONV"``: ``T``.
  - ``"NONE"``: no node; the main config is returned.

  with

  - **T** (tail): the nodes found by walking backward from every graph output until the
    last Convs are reached.
  - **C** (last Convs): the stopping nodes where the walk ends, each alone (conv) or with the
    activation the device fuses into it (conv_with_fused_act, see Walk rules).

- ``mixed_quantization_type``: the precision of the selected nodes.

  - ``"NONE"`` (default): no selection; the main config is returned.
  - ``"FP32"``: the selected nodes are excluded from quantization.
  - ``"BF16"``: the selected nodes are quantized in BF16.

A typical use case is the detection head of a YOLO model, where box decoding loses accuracy
in INT8 or MX6.

The selected nodes are removed from every per-node list and from the exclusion list of the
main config, then put in the mixed precision. The op-type rules of the MX6 main types
(``Concat``) are first expanded into node names, so that a selected node does not keep its
MX6 rule.

**Preprocessing.** Quark's graph preprocessing folds and renames nodes: onnxslim folds a
``Conv`` followed by a ``BatchNormalization`` into one ``Conv`` named after its output tensor,
and the ``Split`` to ``Slice`` conversion replaces a ``Split`` by ``Slice`` nodes with new
names. A config naming the nodes of the float model would not apply to the renamed ones.
``preprocess_model`` therefore runs the preprocessing first, with the ShapeShifter passes of
the built-in steps, and ``generate_qconfig`` names the nodes of the preprocessed model. Every
config it returns sets ``SkipPreprocess=True``, so Quark does not preprocess the model again.
One step differs from the built-in one: the ONNX Runtime optimization runs with
``SliceConcatToSpaceToDepthFusion`` disabled, so the four ``Slice`` nodes and the ``Concat`` of
a YOLO Focus layer stay in the graph. ONNX Runtime releases that have this optimization, such
as 1.31.1, otherwise replace them with a ``SpaceToDepth`` and a ``Gather``.

Every ``Split`` is replaced by ``Slice`` nodes before the selection, so the selected
``Slice`` nodes take the mixed precision.

.. code-block:: python

   import onnx

   from quark.contrib.embedded_quant.quantization import EmbeddedModelQuantizer
   from quark.contrib.embedded_quant.utils import generate_qconfig, preprocess_model

   model = preprocess_model("model.onnx")
   config = generate_qconfig(model, "VINT8", "BF16", "AFTER_LAST_CONV")
   onnx.save(model, "preprocessed.onnx")
   quantized = EmbeddedModelQuantizer(config).quantize_model("preprocessed.onnx", None, data_reader)

Walk rules
~~~~~~~~~~

**Stopping nodes.** The walk stops at every ``Conv`` (grouped, depthwise, 3D),
``ConvTranspose``, ``Gemm``, and ``MatMul`` whose second input is a constant.

**Fused and unfused activations.** An activation after a stopping node is either fused, merged
into the stopping node by the device later in the flow, or unfused. A fused activation is in
``C`` with its stopping node (conv_with_fused_act); otherwise the stopping node is in ``C``
alone (conv). An unfused activation is in ``T``.

An activation is fused when the device supports it for the layer type, the precision of the
Convs following from the main type (MX6 under the three MX6 main types).

A depthwise ``Conv`` is its own layer type and is never MX6: VINT8 under ``"VINT8"`` and
``"MX6_VINT8"``, BF16 under ``"BF16"`` and ``"MX6_BF16"``, FP32 (excluded) under ``"MX6"``,
where no activation is fused into it.

VINT8 and BF16 ``Conv``, ``ConvTranspose`` and depthwise ``Conv``, ``Gemm`` and constant-weight
``MatMul``:

- ``Relu``, ``LeakyRelu``, ``Sigmoid``, ``HardSigmoid``, ``HardSwish``, ``Tanh``,
  ``Elu``, ``Exp``, ``Sqrt``, ``Gelu``, ``Mish``;
- ``Clip`` with constant or absent bounds, ``Pow`` with a constant scalar exponent;
- SiLU (``Mul(x, Sigmoid(x))``), and GELU and Mish in their decomposed forms
  (``Mul(Mul(x, Add(Erf(Div(x, c)), c)), c)`` with constant ``c``, ``Mul(x, Tanh(Softplus(x)))``).

MX6 ``Conv`` and ``ConvTranspose``: ``Relu``, ``Sigmoid``, SiLU (``Mul(x, Sigmoid(x))``).

An activation is also fused only when nothing else reads the output of the stopping node,
since fusing removes that output. ``Reshape`` and ``Transpose`` nodes between the stopping node and the activation are
fused with them, under the same condition.

**When the fused activation matters.** Whether an activation is in ``C`` or in ``T`` only
changes the result of ``"AFTER_LAST_CONV"``:

- ``"AFTER_LAST_CONV"`` selects ``T`` only. A fused activation is in ``C``, so it keeps the
  main precision together with its Conv, as the device merges the two. An unfused activation
  is in ``T`` and takes the mixed precision.
- ``"BEFORE_LAST_CONV"`` selects ``T`` and ``C``, so the activation takes the mixed precision
  wherever it is.

The decision depends only on the Conv precision, given by the main type, and never on the
mixed type: the selection is the same whatever precision the selected nodes are put in.

**Fixed decoding Conv (exception).** A 1x1 ``Conv`` with ``strides`` and ``dilations`` 1, no
padding, constant weights and bias on a 0.25 grid, and no fused activation after it does *not*
stop the walk: it belongs to ``T``. This covers the DFL Conv in YOLOv8 detection heads,
and matches any other 1x1 Conv whose weights happen to sit on that grid (quantized or
hand-initialized).

**Skipped nodes.** ``Constant`` nodes and nodes with no float output (shape and index
computations) are neither selected nor traversed.

**Precision at the edges.** A tensor entering the selection keeps the quantization of the
node that produces it. With ``"BF16"``, the graph outputs of the selection are BF16.

**Empty selection.** When the model ends on a stopping node, as a classifier ending with its
FC, ``"AFTER_LAST_CONV"`` selects nothing and the main config is returned.
