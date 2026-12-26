Quark ONNX FP8 + FP16 Mixed-Precision Tutorial (ResNet50)
=========================================================

.. container:: alert alert-block alert-info

   NOTE This tutorial can be downloaded for local execution on a Jupyter
   Notebook environment. Click here to download the source file.

This tutorial builds a **mixed-precision ONNX graph** in which the
GEMM-core operators (``Conv``, ``ConvTranspose``, ``Gemm``, ``MatMul``)
run in **FP8 E4M3FN** and *every other* operator runs in **FP16** — with
no FP32 tensor anywhere in the output. ResNet50-v1-12 is the running
example.

The pipeline has five steps, one section each:

-  **Step 1** — detect the model’s ``ai.onnx`` opset and raise it to
   Quark’s FP8 floor.
-  **Step 2** — fold ``BatchNormalization`` into the preceding ``Conv``.
-  **Step 3** — convert the graph from FP32 to FP16, including its
   inputs and outputs.
-  **Step 4** — insert FP8 E4M3FN QDQ nodes on the target operators with
   ``ModelQuantizer``.
-  **Step 5** — post-process the graph so FP8 does not leak into
   non-target operators.

Steps 1 to 3 are all **ShapeShifter** passes — Quark’s pass-based
graph-transformation framework — so the preparation happens entirely
inside Quark.

Two further sections inspect the result: a per-operator dtype report,
and a load-and-run smoke test in ONNX Runtime. A final section shows
that steps 1 to 4 are also available as a single Quark preset, ``FP8``.

1) The FP8 + FP16 Policy
------------------------

**FP8 E4M3FN** (``FLOAT8E4M3FN``) is 1 sign bit, 4 exponent bits and 3
mantissa bits, with a maximum finite value of 448.0. Quark computes its
scale with a symmetric MinMax rule, ``scale = absmax / fp8_max``, and
stores a zero-point of ``0`` in the FP8 dtype itself. The other ONNX FP8
variant, E5M2, trades a mantissa bit for exponent range; this tutorial
uses E4M3FN throughout because weights and activations in a CNN benefit
more from precision than from range.

The policy this notebook implements is:

+-----------------------+-----------------------+-----------------------+
| Operator class        | Precision             | Notes                 |
+=======================+=======================+=======================+
| ``Conv``,             | FP8 E4M3FN,           | Depthwise ``Conv`` is |
| ``ConvTranspose``,    | per-channel weights   | covered automatically |
| ``Gemm``, ``MatMul``  |                       | — see below           |
+-----------------------+-----------------------+-----------------------+
| ``Relu``,             | FP8 E4M3FN,           | No weight to          |
| ``LeakyRelu``,        | activation only       | quantize; they are    |
| ``Clip``              |                       | quantized through     |
|                       |                       | their input/output    |
|                       |                       | tensors               |
+-----------------------+-----------------------+-----------------------+
| Everything else       | FP16                  |                       |
| (``Add``,             |                       |                       |
| ``MaxPool``,          |                       |                       |
| `                     |                       |                       |
| `GlobalAveragePool``, |                       |                       |
| ``Flatten``, …)       |                       |                       |
+-----------------------+-----------------------+-----------------------+
| Shape and             | FP16                  | ``Reshape``,          |
| data-movement         |                       | ``Transpose``,        |
| operators             |                       | ``Squeeze``,          |
|                       |                       | ``Concat``, …         |
+-----------------------+-----------------------+-----------------------+
| Anywhere in the graph | **never FP32**        |                       |
+-----------------------+-----------------------+-----------------------+

Two details are worth stating explicitly because they are easy to get
wrong:

-  **Depthwise convolution needs no entry of its own.** A DWC is an
   ordinary ``Conv`` with ``group > 1`` and a weight of shape
   ``[M, 1, kH, kW]``, so quantizing ``Conv`` quantizes it too. ResNet50
   happens to be built from dense convolutions only, so the DWC clause
   is vacuous here; the report in section 9 still breaks DWC out as a
   separate row for models that have them.
-  **Activation-only targets are a different thing from weighted
   targets.** ``Relu``, ``LeakyRelu`` and ``Clip`` carry no weight
   initializer, so the weight-side checks and report columns have to
   skip them. That is why the notebook keeps two constants,
   ``FP8_TARGET_OPS`` and ``FP8_WEIGHTED_OPS``, rather than one. (Note
   that ``Relu6`` and ``Clamp`` are *not* ONNX operator types — ONNX
   spells both ``Clip``. Listing them would match no nodes at all.)

**Why an FP16 base graph rather than FP32?** The requirement is that no
FP32 tensor survives. If the graph were left in FP32, every tensor
outside the FP8 region would violate that, and every
``DequantizeLinear`` would emit FP32. Converting to FP16 first (step 3)
and keeping scales in FP16 (``UseFP32Scale=False``) makes FP16 the
default precision of the whole graph, with FP8 as a local exception
around the GEMM-core operators.

**Why opset 21?** Float8 ``QuantizeLinear`` / ``DequantizeLinear`` only
load in ONNX Runtime at ``ai.onnx`` opset 21 or above. Quark records
that floor as ``FP8_MIN_OPSET``.

2) Install the Necessary Python Packages
----------------------------------------

In addition to Quark, which must be installed as
`documented <https://quark.docs.amd.com/latest/install.html>`__, extra
packages are required for this tutorial.

.. code:: ipython3

    %pip install amd-quark
    %pip install -r ./requirements.txt

3) Download the ResNet50-v1-12 Model
------------------------------------

The model is publicly available and can be downloaded from this link:
https://github.com/onnx/models/blob/new-models/vision/classification/resnet/model/resnet50-v1-12.onnx

It ships at ``ai.onnx`` opset 12 with a symbolic batch dimension, which
makes it a good example: step 1 has real work to do, and so does the
input-shape resolution in step 4.

.. code:: ipython3

    !mkdir -p models
    !wget -nc -O models/resnet50-v1-12.onnx https://github.com/onnx/models/raw/new-models/vision/classification/resnet/model/resnet50-v1-12.onnx

Parse optional command-line arguments (used when this notebook is
executed headless in CI). When run interactively you can ignore these —
sensible defaults are applied.

.. code:: ipython3

    import argparse
    import os
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace_dir", default="")
    args, _ = parser.parse_known_args()
    workspace_dir = args.workspace_dir
    print("Working root dir:", workspace_dir or os.getcwd())
    
    MODEL_DIR = os.path.join(workspace_dir, "models")
    
    FLOAT_MODEL = os.path.join(MODEL_DIR, "resnet50-v1-12.onnx")
    OPSET_MODEL = os.path.join(MODEL_DIR, "resnet50_opset21.onnx")  # step 1
    FOLDED_MODEL = os.path.join(MODEL_DIR, "resnet50_folded.onnx")  # step 2
    FP16_MODEL = os.path.join(MODEL_DIR, "resnet50_fp16.onnx")  # step 3
    QUANT_MODEL = os.path.join(MODEL_DIR, "resnet50_fp8e4m3_fp16.onnx")  # steps 4-5
    
    # A symbolic axis 0 becomes BATCH_SIZE; any other symbolic axis becomes DYNAMIC_DIM.
    BATCH_SIZE = 1
    DYNAMIC_DIM = 1
    
    
    def size_mb(path: str) -> float:
        """Size of a file in MiB."""
        return os.path.getsize(path) / 1024 / 1024
    
    
    print(f"Float model: {FLOAT_MODEL} ({size_mb(FLOAT_MODEL):.1f} MB)")

4) Step 1 — Raise the Opset to the FP8 Floor
--------------------------------------------

The conversion runs through **ShapeShifter**, Quark’s pass-based
graph-transformation framework: the ``onnx_convert_opset_version`` pass
wraps ``onnx.version_converter``. The target is Quark’s own
``FP8_MIN_OPSET`` rather than a hard-coded 21, so the notebook tracks
whatever Quark considers the minimum.

**Quark already does this bump itself**, inside ``quantize_model``
(``quark/onnx/quantization/quantize.py``, via
``check_fp8_opset_conversion_required``). So this step is not what makes
FP8 work. Doing it first only moves the conversion to the front, so that
the folding passes in step 2 and the FP32 → FP16 pass in step 3 also run
against the final opset instead of the original one.

By default the pass treats ``target_opset_version`` as an **exact
version** and converts to it in either direction, so handing it a lower
target would *downgrade* the graph. Here the target is a floor, not a
version we want: opset 21 is the minimum at which float8
``QuantizeLinear`` / ``DequantizeLinear`` load in ONNX Runtime, and a
model that already exceeds it should keep its own opset. That is what
**``upgrade_only``** expresses — set it and the pass returns a model
already at or above the target untouched.

The ``upgrade_opset`` helper below adds the one thing the pass still
does not do: **fall back when conversion fails.**
``onnx.version_converter`` cannot convert every graph. When it raises,
the helper rewrites the ``ai.onnx`` ``opset_import`` in place and lifts
``ir_version`` — the same fallback Quark uses internally — and says so
loudly, because a bumped import without a real conversion can leave
operators carrying their old semantics.

.. code:: ipython3

    import onnx
    
    from quark.onnx.quantization.quant_utils import FP8_MIN_OPSET, get_opset_version
    from quark.shapeshifter import RunConfig, shapeshifter
    
    
    def upgrade_opset(model: onnx.ModelProto, target: int) -> tuple[onnx.ModelProto, int, int]:
        """Raise the model's ai.onnx opset to at least `target`.
    
        Returns (model, source_opset, final_opset). `upgrade_only` makes the pass itself leave a
        model that already meets the target alone, so there is no guard to repeat here.
        """
        source = get_opset_version(model)
    
        try:
            model = shapeshifter(
                RunConfig(
                    passes={
                        "onnx_convert_opset_version": {
                            "target_opset_version": target,
                            "upgrade_only": True,  # a floor, not an exact version: never lower the opset
                        }
                    }
                ),
                model=model,
            )
        except Exception as e:  # noqa: BLE001 - fall back the way Quark does
            print(f"  WARNING: onnx.version_converter failed ({type(e).__name__}: {str(e)[:120]})")
            print(f"  WARNING: bumping opset_import to {target} without converting operators;")
            print("           node semantics are unchanged and may not match the declared opset.")
            for opset in model.opset_import:
                if opset.domain in ("", "ai.onnx"):
                    opset.version = target
            model.ir_version = max(model.ir_version, 9)
    
        return model, source, get_opset_version(model)
    
    
    model, src_opset, final_opset = upgrade_opset(onnx.load(FLOAT_MODEL), FP8_MIN_OPSET)
    
    step1_model = FLOAT_MODEL
    if final_opset != src_opset:
        onnx.save(model, OPSET_MODEL)
        step1_model = OPSET_MODEL
        print(f"ai.onnx opset: {src_opset} -> {final_opset}  (wrote {OPSET_MODEL})")
    else:
        print(f"ai.onnx opset: {src_opset}, already >= {FP8_MIN_OPSET}; nothing to do")
    
    assert final_opset >= FP8_MIN_OPSET, f"opset {final_opset} is below the FP8 floor {FP8_MIN_OPSET}"

5) Step 2 — Fold BatchNormalization with Quark ShapeShifter
-----------------------------------------------------------

Folding each ``BatchNormalization`` into the operator that feeds it
matters for FP8 for two reasons: it removes an operator that would
otherwise have to stay FP16 in the middle of the FP8 region, and it
folds the normalization statistics into the ``Conv`` weight *before*
that weight is quantized, so the per-channel FP8 scales are computed
from the final weight values.

This takes **two** ShapeShifter passes, and it is worth understanding
why rather than reaching for the one whose name matches:

+-----------------------+-----------------------+-----------------------+
| Pass                  | Mechanism             | Folds BatchNorm after |
+=======================+=======================+=======================+
| ``onn                 | Loads the graph into  | ``Conv``              |
| x_optimize_with_ort`` | ONNX Runtime at       |                       |
|                       | ``ORT_ENABLE_BASIC``, |                       |
|                       | which runs            |                       |
|                       | ``ConvBNFusion``      |                       |
|                       | among other basic     |                       |
|                       | optimizations         |                       |
+-----------------------+-----------------------+-----------------------+
| ``o                   | Quark’s own folding   | ``ConvTranspose``,    |
| nnx_fold_batch_norm`` | implementation        | ``Gemm``              |
+-----------------------+-----------------------+-----------------------+

``onnx_fold_batch_norm`` declares
``TARGET_OPS = ("ConvTranspose", "Gemm")``
(``quark/shapeshifter/passes/onnx_fold_batch_norm.py``) — it does
**not** handle ``Conv``. On a graph like ResNet50, whose 53 BatchNorms
all follow a ``Conv``, running it alone is a silent no-op. Pairing it
with ``onnx_optimize_with_ort`` is what gives full coverage, and it is
exactly what Quark’s own preprocessing template does
(``get_pre_defined_preprocess_config`` in
``quark/onnx/quantization/quant_utils.py``).

Because ``onnx_optimize_with_ort`` round-trips the graph through ONNX
Runtime, it also applies ORT’s other basic optimizations — constant
folding, ``ConvAddFusion``, ``ConvMulFusion`` — and leaves behind a
batch of unused opset imports (``com.microsoft``,
``com.microsoft.nchwc``, ``org.pytorch.aten``, …). Those are pruned in
step 5.

For a fuller tour of ShapeShifter, including the ``quark-cli`` route and
the ``ShapeShifterYaml`` ``extra_options`` entry that lets the quantizer
run passes for you, see the `ShapeShifter
tutorial <https://quark.docs.amd.com/latest/tutorials/onnx/shapeshifter/onnx_shapeshifter_resnet50_tutorial.html>`__,
which uses this same ResNet50.

.. code:: ipython3

    from collections import Counter
    
    model = onnx.load(step1_model)
    bn_before = sum(1 for n in model.graph.node if n.op_type == "BatchNormalization")
    
    model = shapeshifter(
        RunConfig(
            passes={
                # ORT's ORT_ENABLE_BASIC ConvBNFusion: folds BatchNorm into a preceding Conv.
                "onnx_optimize_with_ort": {"optimize_with_ort": True},
                # Quark's own pass: covers the ConvTranspose and Gemm cases ORT does not.
                "onnx_fold_batch_norm": {"fold_batch_norm": True},
            }
        ),
        model=model,
    )
    
    bn_after = sum(1 for n in model.graph.node if n.op_type == "BatchNormalization")
    onnx.save(model, FOLDED_MODEL)
    
    print(f"BatchNormalization: {bn_before} -> {bn_after}")
    print(f"Nodes: {dict(Counter(n.op_type for n in model.graph.node))}")
    print(f"Folded model: {FOLDED_MODEL} ({size_mb(FOLDED_MODEL):.1f} MB)")

6) Step 3 — Convert the Graph from FP32 to FP16
-----------------------------------------------

The third and last preparation step is another ShapeShifter pass,
``onnx_convert_fp32_to_fp16``. It wraps ONNX Runtime’s float16 converter
followed by Quark’s ``repair_float16_model``, which cleans up the
duplicate ``Cast`` nodes the converter emits for always-float operator
inputs.

+-----------------------+-----------------------+-----------------------+
| Parameter             | Value here            | Why                   |
+=======================+=======================+=======================+
| ``c                   | ``True``              | Runs the pass. Set    |
| onvert_fp32_to_fp16`` |                       | ``False`` and it logs |
|                       |                       | a warning and returns |
|                       |                       | the model untouched.  |
+-----------------------+-----------------------+-----------------------+
| ``keep_io_types``     | ``False``             | **This is what makes  |
|                       |                       | the graph inputs and  |
|                       |                       | outputs FP16 too.**   |
|                       |                       | ``True`` keeps the    |
|                       |                       | I/O in FP32 and       |
|                       |                       | inserts ``Cast``      |
|                       |                       | nodes at the model    |
|                       |                       | boundary.             |
+-----------------------+-----------------------+-----------------------+
| ``                    | ``False``             | Shape inference runs  |
| disable_shape_infer`` |                       | before the            |
|                       |                       | conversion, and its   |
|                       |                       | ``value_info`` feeds  |
|                       |                       | the dtype report in   |
|                       |                       | section 9.            |
+-----------------------+-----------------------+-----------------------+

Quark also ships this conversion as the
``quark.onnx.tools.convert_fp32_to_fp16`` command-line tool. The two
produce byte-identical output; the pass has the smaller surface because
it drops the options that only make sense for a standalone tool — there
is no ``not_simplify`` (the pass never runs ``onnxslim``;
``onnx_simplify`` is a separate pass when you want it) and no
``save_as_external_data`` / ``all_tensors_to_one_file`` (passes work in
memory, and the caller decides how to save).

   **Worth knowing when writing any pass config:** the ShapeShifter
   engine hands ``_run_for_config`` the raw dict you wrote, not the
   pass’s declared defaults. A key you omit is a key the pass never
   sees. Spelling every parameter out, as below, is the habit to keep.

After this step the only FP32 tensors that can survive are the ones the
converter deliberately keeps in FP32 because the operator consuming them
is always-float — ``Resize`` scales and sizes, ``NonMaxSuppression``
thresholds, and similar — bridged by ``Cast`` nodes. ResNet50 contains
none of those, so it converts cleanly.

.. code:: ipython3

    from onnx import TensorProto
    
    model_fp16 = shapeshifter(
        RunConfig(
            passes={
                "onnx_convert_fp32_to_fp16": {
                    "convert_fp32_to_fp16": True,
                    "keep_io_types": False,  # convert the graph I/O as well, not just the body
                    "disable_shape_infer": False,
                }
            }
        ),
        model=onnx.load(FOLDED_MODEL),
    )
    onnx.save(model_fp16, FP16_MODEL)
    
    init_dtypes = Counter(TensorProto.DataType.Name(t.data_type) for t in model_fp16.graph.initializer)
    graph_io = [
        (v.name, TensorProto.DataType.Name(v.type.tensor_type.elem_type))
        for v in list(model_fp16.graph.input) + list(model_fp16.graph.output)
    ]
    
    print(f"Initializer dtypes: {dict(init_dtypes)}")
    print(f"FP32 initializers remaining: {init_dtypes['FLOAT']}")
    print(f"Cast nodes: {sum(1 for n in model_fp16.graph.node if n.op_type == 'Cast')}")
    print(f"Graph I/O: {graph_io}")
    print(f"FP16 model: {FP16_MODEL} ({size_mb(FP16_MODEL):.1f} MB)")

7) Step 4 — The FP8 Quantization Configuration
----------------------------------------------

Standard FP8 is reachable two ways. This step uses the legacy
``QuantizationConfig`` API with ONNX Runtime’s
``QuantType.QFLOAT8E4M3FN``, because it keeps every setting visible in
one place — which is what this section is here to explain. The same
recipe is also available through the newer ``QConfig`` API as
``FP8E4M3FNSpec``, and as the named preset
``get_default_config("FP8")``; section 11 shows that form. Either way,
do not confuse it with ``MXFP8E4M3Spec``, which is a *different* format
(microscaling, via a custom operator).

Constructing ``ModelQuantizer(Config(...))`` as below logs a “Config has
been replaced by QConfig” deprecation warning — expected for the legacy
form, and absent from the ``QConfig`` form in section 11.

The settings that are not self-explanatory:

+-----------------------------------+-----------------------------------+
| Setting                           | Why                               |
+===================================+===================================+
| ``calibrate_                      | On an FP16 graph,                 |
| method=CalibrationMethod.MinMax`` | ``Distribution`` aborts with      |
|                                   | *“Too many bins for data range.   |
|                                   | Cannot create 2048 finite-sized   |
|                                   | bins”* and Quark retries with     |
|                                   | MinMax anyway. Asking for MinMax  |
|                                   | up front skips a wasted           |
|                                   | calibration pass. Only MinMax and |
|                                   | Distribution are supported for    |
|                                   | FP8.                              |
+-----------------------------------+-----------------------------------+
| ``per_channel=True``              | One FP8 scale per weight output   |
|                                   | channel instead of one per        |
|                                   | tensor.                           |
+-----------------------------------+-----------------------------------+
| ``include_cle=False``             | Cross-layer equalization divides  |
|                                   | in FP16 and overflows on an FP16  |
|                                   | graph.                            |
+-----------------------------------+-----------------------------------+
| ``QuantizeFP16=True``             | Quark auto-detects an FP16 model  |
|                                   | and sets this; being explicit     |
|                                   | stops it being silently           |
|                                   | overridden.                       |
+-----------------------------------+-----------------------------------+
| ``UseFP32Scale=False``            | Keeps the scales in FP16, so      |
|                                   | every ``DequantizeLinear`` output |
|                                   | is FP16 rather than FP32.         |
+-----------------------------------+-----------------------------------+
| ``ActivationSymmetric=True``      | FP8 uses a zero-point of 0;       |
|                                   | symmetric activations match that. |
+-----------------------------------+-----------------------------------+
| `                                 | Needed for activation-only        |
| `ForceQuantizeNoInputCheck=True`` | targets. ONNX Runtime’s           |
|                                   | pass-through quantizer only acts  |
|                                   | when the operator’s input is      |
|                                   | *already* quantized, so listing   |
|                                   | an activation in                  |
|                                   | ``op_types_to_quantize`` is not   |
|                                   | sufficient on its own. The blast  |
|                                   | radius is bounded by              |
|                                   | ``op_types_to_quantize``: a       |
|                                   | quantizer is only ever invoked    |
|                                   | for an op type in that list, so   |
|                                   | ``Flatten`` /                     |
|                                   | ``GlobalAveragePool`` / ``Add``   |
|                                   | are never considered.             |
+-----------------------------------+-----------------------------------+
| ``QuantizeBias=False``            | Bias stays FP16; quantizing it    |
|                                   | would force an FP32 round trip.   |
+-----------------------------------+-----------------------------------+

``FP8_TARGET_OPS`` is the policy knob. Editing it is how you change
which operators end up in FP8; the per-operator report in section 9
shows the effect.

.. code:: ipython3

    from onnxruntime.quantization.calibrate import CalibrationMethod
    from onnxruntime.quantization.quant_utils import QuantFormat, QuantType
    
    from quark.onnx.quantization.config.legacy import QuantizationConfig
    
    # Operators allowed to be FP8. Depthwise Conv needs no separate entry: it is a Conv with
    # group > 1 and weight shape [M, 1, kH, kW], so quantizing Conv covers it.
    FP8_TARGET_OPS = ("Conv", "ConvTranspose", "Gemm", "MatMul", "Relu", "LeakyRelu", "Clip")
    
    # The subset of the targets that carry a weight initializer. The others are activation-only:
    # they are quantized through their input/output tensors and have nothing to weight-quantize,
    # so the weight-side checks and report columns must skip them.
    FP8_WEIGHTED_OPS = ("Conv", "ConvTranspose", "Gemm", "MatMul")
    
    QDQ_OPS = ("QuantizeLinear", "DequantizeLinear")
    
    
    def fp8_quant_config() -> QuantizationConfig:
        """FP8 E4M3FN, per-channel weights, restricted to the operators in FP8_TARGET_OPS."""
        return QuantizationConfig(
            calibrate_method=CalibrationMethod.MinMax,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QFLOAT8E4M3FN,
            weight_type=QuantType.QFLOAT8E4M3FN,
            op_types_to_quantize=list(FP8_TARGET_OPS),
            per_channel=True,
            include_cle=False,
            extra_options={
                "ActivationSymmetric": True,
                "QuantizeFP16": True,
                "UseFP32Scale": False,
                "ForceQuantizeNoInputCheck": True,
                "QuantizeBias": False,
            },
        )
    
    
    print("FP8 targets :", ", ".join(FP8_TARGET_OPS))
    print("Weighted    :", ", ".join(FP8_WEIGHTED_OPS))
    print("Activation  :", ", ".join(op for op in FP8_TARGET_OPS if op not in FP8_WEIGHTED_OPS))

Calibration with Quark’s built-in random data reader
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Passing ``calibration_data_reader=None`` is what hands calibration to
Quark’s own ``RandomDataReader``. On its own that raises ``ValueError``;
``extra_options["UseRandomData"] = True`` is what permits it. The reader
is then configured entirely through ``extra_options``:

.. code:: python

   extra_options["UseRandomData"] = True
   extra_options["RandomDataReaderInputShape"] = {name: shape, ...}
   extra_options["RandomDataReaderInputDataRange"] = {name: [low, high], ...}   # optional

What the reader actually does, since it is not configurable beyond the
above:

-  it yields **exactly one batch** — ``iter([enum_data])`` — so
   calibration always sees a single sample regardless of any other
   setting;
-  values are drawn under a fixed ``np.random.seed(42)``, uniform
   ``[0, 1)`` by default;
-  with ``RandomDataReaderInputDataRange`` the draw becomes
   ``uniform(low, high)`` for float inputs and
   ``randint(low, high + 1)`` for integer inputs.

**Input shapes are resolved here rather than left to Quark.** Given an
empty shape dict, Quark guesses symbolic axes silently (axis 0 becomes
1; for a 4-D input C becomes 3, H and W become 32). ResNet50’s input is
``data`` with shape ``['N', 3, 224, 224]``, so letting it guess would
calibrate on a 1x3x32x32 tensor. Reading the model’s signature and
passing a concrete shape for *every* input keeps the generated data
deterministic and makes ``BATCH_SIZE`` meaningful. Supplying every input
is also required: Quark rejects a non-empty shape dict that is missing a
name.

   **Random tensors exercise the pipeline, not the model’s real
   activation statistics.** The calibrated activation scales are
   therefore arbitrary and the resulting model’s accuracy is
   meaningless. This notebook validates the *shape* of the quantized
   graph — dtypes, Q/DQ placement, operator coverage — not its quality.
   Use a task-specific
   ```CalibrationDataReader`` <https://quark.docs.amd.com/latest/onnx/calibration_datasets.html>`__
   when accuracy matters; the `ResNet50 Ryzen AI
   tutorial <https://quark.docs.amd.com/latest/tutorials/onnx/ryzen_ai/resnet50/onnx_ryzen_ai_resnet50_tutorial.html>`__
   shows one built on ImageNet.

.. code:: ipython3

    import onnxruntime
    
    
    def resolve_shape(model_input, batch_size: int, dynamic_dim: int, overrides: dict[str, list[int]]) -> list[int]:
        """Concrete shape for one model input, resolving symbolic dimensions."""
        if model_input.name in overrides:
            return list(overrides[model_input.name])
        return [
            dim if isinstance(dim, int) and dim > 0 else (batch_size if axis == 0 else dynamic_dim)
            for axis, dim in enumerate(model_input.shape)
        ]
    
    
    def random_data_reader_shapes(
        model_path: str, batch_size: int, dynamic_dim: int, overrides: dict[str, list[int]]
    ) -> dict[str, list[int]]:
        """Concrete shape for every model input, for RandomDataReaderInputShape."""
        session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        known = {i.name for i in session.get_inputs()}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise ValueError(
                f"shape override names not in the model: {', '.join(unknown)}; model inputs are {', '.join(sorted(known))}"
            )
    
        shapes = {}
        for model_input in session.get_inputs():
            shapes[model_input.name] = resolve_shape(model_input, batch_size, dynamic_dim, overrides)
            print(f"Calibration input: {model_input.name} shape={shapes[model_input.name]} type={model_input.type}")
        return shapes
    
    
    # Override an individual input outright by adding it here, e.g. {"data": [1, 3, 320, 320]}.
    SHAPE_OVERRIDES: dict[str, list[int]] = {}
    # Optional per-input [low, high] for the random draw. If used it must cover *every* input.
    DATA_RANGE: dict[str, list[int]] = {}
    
    shapes = random_data_reader_shapes(FP16_MODEL, BATCH_SIZE, DYNAMIC_DIM, SHAPE_OVERRIDES)
    
    quant_config = fp8_quant_config()
    quant_config.extra_options["UseRandomData"] = True
    quant_config.extra_options["RandomDataReaderInputShape"] = shapes
    if DATA_RANGE:
        missing = sorted(set(shapes) - set(DATA_RANGE))
        if missing:
            # Quark raises mid-calibration on the first unlisted input; fail now, naming all of them.
            raise ValueError(f"DATA_RANGE must cover every model input when used; missing: {', '.join(missing)}")
        quant_config.extra_options["RandomDataReaderInputDataRange"] = DATA_RANGE
    
    print(f"Data range: {DATA_RANGE or 'uniform [0, 1) (Quark default)'}")

Now run the quantizer. Quark prints two summary tables when it finishes:
the operator counts of the input float model, and the dtype each
operator type ended up with.

.. code:: ipython3

    from quark.onnx import ModelQuantizer
    from quark.onnx.quantization.config.config import Config
    
    quantizer = ModelQuantizer(Config(global_quant_config=quant_config))
    
    # calibration_data_reader=None is what hands calibration to Quark's own RandomDataReader;
    # UseRandomData above is what keeps that from raising.
    quantizer.quantize_model(FP16_MODEL, QUANT_MODEL, calibration_data_reader=None)
    
    print(f"Quantized model: {QUANT_MODEL} ({size_mb(QUANT_MODEL):.1f} MB)")

8) Step 5 — Graph Post-Processing
---------------------------------

Three small passes over the quantized graph, then a shape-inference pass
so the dtype report in section 9 has something to read.

**``retag_qdq_to_ai_onnx``** moves any ``QuantizeLinear`` /
``DequantizeLinear`` node that was emitted into the ``com.microsoft``
domain back to the standard ``ai.onnx`` domain.

**``unshare_input_quant_spans``** stops an FP8 span from being read by
operators it was not created for. In a residual block the ``Relu``
output feeds both the next ``Conv`` and the skip-connection ``Add``. The
quantizer emits a single Q/DQ pair on that tensor, and the ``Add`` then
consumes the *dequantized* tensor — so the skip path silently carries
FP8-rounded values even though ``Add`` is supposed to stay FP16:

.. code:: text

   Relu -> Q -> DQ -+-> Conv
                    `-> Add        <- FP8-rounded, violates the policy

The pass rewires the non-target consumers back onto the pre-Q tensor, so
the FP8 span feeds only the operators it exists for and the residual add
keeps full FP16 precision:

.. code:: text

   Relu -+-> Q -> DQ -> Conv
         `-----------------> Add   <- true FP16

Only spans whose *producer* is a non-target op are touched. When the
producer is a target op, the span carries that operator’s genuine FP8
output and every consumer is meant to read it, so it is left alone.
**With the policy in this notebook that is exactly the ResNet50 case** —
``Relu`` is in ``FP8_TARGET_OPS``, so its output span counts as genuine
and the pass reports zero rewires. Drop the activations from
``FP8_TARGET_OPS`` and the same pass starts firing on every residual
block. The cell is kept because the pass is load-bearing for the many
models where the producer is *not* a target op.

**``prune_unused_opsets``** drops opset imports that no node actually
uses. Two stages leave them behind: the ONNX Runtime round trip in step
2 adds ``com.microsoft``, ``com.microsoft.nchwc``, ``org.pytorch.aten``
and several ``ai.onnx.*`` domains, and quantization adds
``com.amd.quark``. None of them is referenced by a node, and a stale
non-standard domain is the kind of thing a downstream compiler
validation pass rejects.

.. code:: ipython3

    from onnx import shape_inference
    
    
    def retag_qdq_to_ai_onnx(model: onnx.ModelProto) -> int:
        """Move any com.microsoft QDQ nodes to the standard ai.onnx domain."""
        retagged = 0
        for node in model.graph.node:
            if node.op_type in QDQ_OPS and node.domain == "com.microsoft":
                node.domain = ""
                retagged += 1
        return retagged
    
    
    def unshare_input_quant_spans(model: onnx.ModelProto) -> list[str]:
        """Bypass input-quantization Q/DQ spans for their non-target consumers."""
        producer = {o: n for n in model.graph.node for o in n.output}
        rewired = []
        for dq in model.graph.node:
            if dq.op_type != "DequantizeLinear":
                continue
            q = producer.get(dq.input[0])
            if q is None or q.op_type != "QuantizeLinear":
                continue
            src = producer.get(q.input[0])
            if src is None or src.op_type in FP8_TARGET_OPS:
                continue  # genuine output quantization of a target op
            source_tensor = q.input[0]
            for consumer in model.graph.node:
                if consumer.op_type in FP8_TARGET_OPS or consumer.op_type in QDQ_OPS:
                    continue
                for i, name in enumerate(consumer.input):
                    if name == dq.output[0]:
                        consumer.input[i] = source_tensor
                        rewired.append(
                            f"{consumer.op_type} ({consumer.name}) input[{i}]: {dq.output[0]} -> {source_tensor}"
                        )
        return rewired
    
    
    def prune_unused_opsets(model: onnx.ModelProto) -> list[str]:
        """Drop opset imports no node actually uses."""
        used = {(n.domain or "") for n in model.graph.node}
        used.add("")  # always keep the default ai.onnx import
        dropped = [(o.domain or "ai.onnx") for o in model.opset_import if (o.domain or "") not in used]
        keep = [o for o in model.opset_import if (o.domain or "") in used]
        del model.opset_import[:]
        model.opset_import.extend(keep)
        return dropped
    
    
    quant_model = onnx.load(QUANT_MODEL)
    
    print(f"Retagged com.microsoft -> ai.onnx : {retag_qdq_to_ai_onnx(quant_model)} QDQ nodes")
    
    rewired = unshare_input_quant_spans(quant_model)
    print(f"Unshared FP8 spans                : {len(rewired)}")
    for entry in rewired[:5]:
        print(f"    {entry}")
    
    print(f"Pruned unused opset imports       : {prune_unused_opsets(quant_model) or 'none'}")
    
    quant_model = shape_inference.infer_shapes(quant_model)
    onnx.save(quant_model, QUANT_MODEL)
    print(f"Opsets now                        : {[(o.domain or 'ai.onnx', o.version) for o in quant_model.opset_import]}")
    
    # Schema validation on the finished graph. This checks the model is well-formed ONNX; it says
    # nothing about whether a given runtime or compiler will accept it (see section 10).
    try:
        onnx.checker.check_model(quant_model, full_check=True)
        print("\n[PASS] onnx.checker.check_model(full_check=True)")
    except Exception as e:  # noqa: BLE001 - report, do not mask
        print(f"\n[FAIL] onnx.checker: {str(e)[:200]}")

.. code:: ipython3

    from collections import defaultdict
    
    
    class GraphIndex:
        """Producer / consumer / dtype lookups over a quantized graph."""
    
        def __init__(self, model: onnx.ModelProto):
            self.model = model
            graph = model.graph
            self.inits = {t.name: t for t in graph.initializer}
            self.producer = {o: n for n in graph.node for o in n.output}
            self.consumers = defaultdict(list)
            for node in graph.node:
                for name in node.input:
                    self.consumers[name].append(node)
            self.value_info = {v.name: v for v in list(graph.value_info) + list(graph.input) + list(graph.output)}
    
        def dtype(self, tensor: str) -> str:
            """Elem-type name of a tensor, or '?' when shape inference had no answer."""
            init = self.inits.get(tensor)
            if init is not None:
                return TensorProto.DataType.Name(init.data_type)
            value = self.value_info.get(tensor)
            if value is not None and value.type.HasField("tensor_type"):
                return TensorProto.DataType.Name(value.type.tensor_type.elem_type)
            return "?"
    
        def weight_init(self, node: onnx.NodeProto) -> onnx.TensorProto | None:
            """Weight initializer of a target op, tracing back through its DequantizeLinear."""
            if len(node.input) < 2:
                return None
            name = node.input[1]
            if name in self.inits:
                return self.inits[name]
            prod = self.producer.get(name)
            if prod is not None and prod.op_type == "DequantizeLinear":
                return self.inits.get(prod.input[0])
            return None
    
    
    def is_depthwise(node: onnx.NodeProto, weight: onnx.TensorProto | None) -> bool:
        """True for a depthwise Conv: group > 1 and weight shape [M, 1, kH, kW]."""
        if node.op_type != "Conv" or weight is None or len(weight.dims) < 2:
            return False
        group = next((a.i for a in node.attribute if a.name == "group"), 1)
        return group > 1 and weight.dims[1] == 1
    
    
    def node_class(node: onnx.NodeProto, idx: GraphIndex) -> str:
        """Report bucket for a node: 'Conv (depthwise/DWC)', 'Conv', 'Gemm', ..., or 'QDQ'."""
        if node.op_type in QDQ_OPS:
            return "QDQ"
        if is_depthwise(node, idx.weight_init(node)):
            return "Conv (depthwise/DWC)"
        return node.op_type
    
    
    def in_fp8_region(node: onnx.NodeProto, idx: GraphIndex) -> tuple[bool, bool]:
        """(consumes a dequantized tensor, produces a tensor that gets re-quantized)."""
        from_dq = any((p := idx.producer.get(i)) is not None and p.op_type == "DequantizeLinear" for i in node.input)
        to_q = any(c.op_type == "QuantizeLinear" for o in node.output for c in idx.consumers[o])
        return from_dq, to_q

9) Per-Operator Dtype Report
----------------------------

One row per operator class. ``Conv (depthwise/DWC)`` is broken out
separately from dense ``Conv`` even though both come from the same
``Conv`` entry in the configuration, so that models containing depthwise
convolutions show their coverage explicitly.

-  **Weights** — the dtype of the weight initializer, traced back
   through its ``DequantizeLinear``. Blank for operators that have no
   weight.
-  **Activation in** — the dtype the operator’s first input *arrives
   in*. For an operator fed by a ``DequantizeLinear``, this is the dtype
   on the FP8 side of that node, not the dequantized FP16.
-  **Node output** — the dtype of the operator’s own output.
-  **FP8** — how many nodes of this class ended up quantized. For a
   weighted target that means an FP8 weight initializer; for an
   activation-only target it means sitting inside the FP8 region.

.. code:: ipython3

    from IPython.display import Markdown, display
    
    
    def per_operator_report(model: onnx.ModelProto) -> str:
        """Render the per-operator dtype table as markdown."""
        idx = GraphIndex(model)
        per_op: dict[str, dict] = {}
    
        for node in model.graph.node:
            cls = node_class(node, idx)
            entry = per_op.setdefault(
                cls, {"count": 0, "out": Counter(), "weight": Counter(), "act_in": Counter(), "fp8": 0}
            )
            entry["count"] += 1
            for out in node.output:
                entry["out"][idx.dtype(out)] += 1
    
            if node.op_type not in FP8_TARGET_OPS:
                continue
    
            src = idx.producer.get(node.input[0])
            in_is_dq = src is not None and src.op_type == "DequantizeLinear"
            entry["act_in"][idx.dtype(src.input[0]) if in_is_dq else idx.dtype(node.input[0])] += 1
    
            if node.op_type in FP8_WEIGHTED_OPS:
                weight = idx.weight_init(node)
                entry["weight"][TensorProto.DataType.Name(weight.data_type) if weight is not None else "none"] += 1
                if weight is not None and weight.data_type == TensorProto.FLOAT8E4M3FN:
                    entry["fp8"] += 1
            else:
                # Activation-only target: "quantized" means it sits inside the FP8 region,
                # since it has no weight to check.
                _, to_q = in_fp8_region(node, idx)
                if in_is_dq and to_q:
                    entry["fp8"] += 1
    
        def fmt(counter: Counter) -> str:
            return ", ".join(f"{k} x{v}" for k, v in sorted(counter.items())) if counter else "—"
    
        lines = [
            "| Operator | Count | Policy | Weights | Activation in | Node output | FP8 |",
            "|---|---|---|---|---|---|---|",
        ]
        for cls in sorted(per_op, key=lambda k: (-per_op[k]["count"], k)):
            entry = per_op[cls]
            is_target = cls.split(" ")[0] in FP8_TARGET_OPS
            policy = "FP8" if is_target else ("QDQ" if cls == "QDQ" else "FP16")
            fp8_col = f"{entry['fp8']}/{entry['count']}" if is_target else "—"
            lines.append(
                f"| {cls} | {entry['count']} | {policy} | {fmt(entry['weight'])} | "
                f"{fmt(entry['act_in'])} | {fmt(entry['out'])} | {fp8_col} |"
            )
        return "\n".join(lines)
    
    
    display(Markdown(per_operator_report(quant_model)))
    
    init_dtypes = Counter(TensorProto.DataType.Name(t.data_type) for t in quant_model.graph.initializer)
    graph_io = [
        (v.name, TensorProto.DataType.Name(v.type.tensor_type.elem_type))
        for v in list(quant_model.graph.input) + list(quant_model.graph.output)
    ]
    print(f"Initializers: {dict(init_dtypes)}")
    print(f"Graph I/O   : {graph_io}")

10) Load and Run the Quantized Model
------------------------------------

The quantized model passes ``onnx.checker`` and loads in ONNX Runtime —
but **not at ONNX Runtime’s default graph optimization level**. The
extended-level fusions rewrite ``Q -> DQ -> Gemm`` into ``QGemm`` and
``Q -> DQ -> Conv`` into ``QLinearConv``, and those fused kernels are
int8/uint8 only, so loading fails with:

.. code:: text

   INVALID_GRAPH : Type 'tensor(float8e4m3fn)' of input parameter (...) of operator (QGemm) ... is invalid

The same limitation is documented for ``QLinearConv`` in the
`Qwen1.5-0.5B FP8
tutorial <https://quark.docs.amd.com/latest/tutorials/onnx/ryzen_ai/fp8_quantization/onnx_ryzen_ai_fp8_tutorial.html>`__.
Setting ``graph_optimization_level = ORT_DISABLE_ALL`` keeps the Q/DQ
nodes intact and the model runs. This is a property of ONNX Runtime’s
CPU fusions, not of the quantized graph: passing
``onnx.checker.check_model(full_check=True)`` is not by itself evidence
that a downstream compiler will accept the model, so validate against
your actual deployment target.

Note also that ONNX Runtime has no FP8 compute kernels —
``DequantizeLinear`` unpacks to FP16 and the maths runs in FP16. The win
here is model size and memory bandwidth, not CPU throughput.

.. code:: ipython3

    import numpy as np
    
    input_name = next(iter(shapes))
    sample = np.random.rand(*shapes[input_name]).astype(np.float16)
    
    for level_name in ("ORT_ENABLE_ALL", "ORT_DISABLE_ALL"):
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = getattr(onnxruntime.GraphOptimizationLevel, level_name)
        try:
            session = onnxruntime.InferenceSession(QUANT_MODEL, sess_options=options, providers=["CPUExecutionProvider"])
            output = session.run(None, {input_name: sample})[0]
            print(f"[{level_name:15}] loads and runs - output {output.shape} {output.dtype}")
        except Exception as e:  # noqa: BLE001 - this failure is the point of the cell
            print(f"[{level_name:15}] FAILED: {str(e)[:160]}")

11) The Same Recipe as a Single Preset: ``FP8``
-----------------------------------------------

Everything from section 4 to section 7 is available as a named Quark
preset. ``FP8`` pairs the quantization config from section 7 with a
ShapeShifter preprocessing template, ``fp8``, that runs steps 1 to 3 for
you:

+-----------------------------------+-----------------------------------+
| Template pass                     | Replaces                          |
+===================================+===================================+
| ``onnx_convert_opset_version``    | Step 1                            |
+-----------------------------------+-----------------------------------+
| ``onnx_optimize_with_ort`` +      | Step 2                            |
| ``onnx_fold_batch_norm``          |                                   |
+-----------------------------------+-----------------------------------+
| ``onnx_convert_fp32_to_fp16``     | Step 3                            |
+-----------------------------------+-----------------------------------+
| ``onnx_simplify`` +               | The equivalent work               |
| ``onnx_remove_input_init``        | ``quantize_model`` does           |
|                                   | internally, which declaring a     |
|                                   | template turns off                |
+-----------------------------------+-----------------------------------+

So the preset takes the **raw FP32 model** — no manual preparation.

The preset ships in two equivalent forms. ``FP8_QCONFIG`` uses the
current ``QConfig`` API and is the one to prefer;
``get_default_config("FP8")`` returns the legacy ``QuantizationConfig``
form, which still works but makes ``ModelQuantizer`` log *“Config has
been replaced by QConfig”*. The two produce byte-identical output. In
the ``QConfig`` form the settings section 7 spells out in
``extra_options`` are carried by the specs instead:

.. code:: python

   FP8_QCONFIG = QConfig(
       global_config=QLayerConfig(
           input_tensors=FP8E4M3FNSpec(),                                      # MinMax, symmetric, per-tensor
           weight=FP8E4M3FNSpec(quant_granularity=QuantGranularity.Channel),   # per-channel scales
       ),
       OpTypesToQuantize=[...],
       ShapeShifterYaml="fp8",
       ...
   )

``FP8E4M3FNSpec`` is standard FP8, distinct from ``MXFP8E4M3Spec``,
which is the microscaling format and runs through a custom operator.

Two things to know before using the preset:

-  Declaring a ShapeShifter template sets ``SkipPreprocess``, making the
   template the single source of truth for preprocessing, and writes the
   preprocessed float model to ``<input_model_name>_preprocessed.onnx``
   beside the input.
-  The preset covers steps 1 to 4. **Step 5 is not included** —
   ``retag_qdq_to_ai_onnx``, ``unshare_input_quant_spans`` and
   ``prune_unused_opsets`` are specific to this notebook, so the
   preset’s output keeps the unused opset imports that step 5 prunes.
   Everything else matches.

The preset deliberately does not pin calibration data, so the
``UseRandomData`` options from section 7 are still supplied by the
caller.

.. code:: ipython3

    import copy
    
    from quark.onnx import FP8_QCONFIG
    
    PRESET_MODEL = os.path.join(MODEL_DIR, "resnet50_fp8_preset.onnx")
    
    # Copied because the preset is a module-level singleton; mutating it would leak into later uses.
    preset_config = copy.deepcopy(FP8_QCONFIG)
    preset_config.extra_options["UseRandomData"] = True
    preset_config.extra_options["RandomDataReaderInputShape"] = {"data": [BATCH_SIZE, 3, 224, 224]}
    
    # The raw FP32 model goes straight in; the fp8 template handles steps 1-3.
    ModelQuantizer(preset_config).quantize_model(FLOAT_MODEL, PRESET_MODEL, calibration_data_reader=None)
    
    preset_model = onnx.load(PRESET_MODEL)
    
    
    def graph_summary(model: onnx.ModelProto) -> dict:
        """The facts the two pipelines should agree on."""
        return {
            "nodes": dict(Counter(n.op_type for n in model.graph.node)),
            "initializers": dict(Counter(TensorProto.DataType.Name(t.data_type) for t in model.graph.initializer)),
            "graph_io": [
                (v.name, TensorProto.DataType.Name(v.type.tensor_type.elem_type))
                for v in list(model.graph.input) + list(model.graph.output)
            ],
            "per_operator": per_operator_report(model),
        }
    
    
    preset_summary = graph_summary(preset_model)
    notebook_summary = graph_summary(quant_model)
    
    for key in preset_summary:
        match = preset_summary[key] == notebook_summary[key]
        print(f"{key:13} {'identical' if match else 'DIFFERS'}")
        if not match:
            print(f"    preset  : {preset_summary[key]}")
            print(f"    notebook: {notebook_summary[key]}")
    
    print(f"\nPreset model: {PRESET_MODEL} ({size_mb(PRESET_MODEL):.1f} MB)")
    print("Opset imports (step 5 pruning not applied):")
    print(f"  preset  : {[(o.domain or 'ai.onnx', o.version) for o in preset_model.opset_import]}")
    print(f"  notebook: {[(o.domain or 'ai.onnx', o.version) for o in quant_model.opset_import]}")

12) Expected Results and Takeaways
----------------------------------

Model size through the pipeline:

.. code:: ipython3

    stages = [
        ("FP32 source (opset 12)", FLOAT_MODEL),
        ("Opset 21", OPSET_MODEL),
        ("BN folded", FOLDED_MODEL),
        ("FP16", FP16_MODEL),
        ("FP8 E4M3 + FP16", QUANT_MODEL),
    ]
    for label, path in stages:
        if os.path.exists(path):
            print(f"{label:24} {size_mb(path):7.1f} MB")

The following table contains the expected results, but please note that
different machines can lead to minor variations.

+-----------------------+-----------------------+-----------------------+
| Stage                 | Size                  | Notes                 |
+=======================+=======================+=======================+
| FP32 source           | 97.8 MB               | ``ai.onnx`` opset 12, |
|                       |                       | input ``data`` of     |
|                       |                       | shape                 |
|                       |                       | `                     |
|                       |                       | `['N', 3, 224, 224]`` |
+-----------------------+-----------------------+-----------------------+
| Opset 21              | 97.8 MB               | ShapeShifter          |
|                       |                       | ``onnx_co             |
|                       |                       | nvert_opset_version`` |
+-----------------------+-----------------------+-----------------------+
| BN folded             | 97.4 MB               | 53                    |
|                       |                       | `                     |
|                       |                       | `BatchNormalization`` |
|                       |                       | folded into their     |
|                       |                       | preceding ``Conv``,   |
|                       |                       | leaving 0             |
+-----------------------+-----------------------+-----------------------+
| FP16                  | 48.7 MB               | 0 FP32 initializers,  |
|                       |                       | 0 ``Cast`` nodes,     |
|                       |                       | FP16 graph I/O        |
+-----------------------+-----------------------+-----------------------+
| FP8 E4M3 + FP16       | 24.6 MB               | 180 FP8E4M3FN + 180   |
|                       |                       | FP16 initializers     |
+-----------------------+-----------------------+-----------------------+

Quantization coverage:

+----------------------------------+----------------------------------+
|                                  | Value                            |
+==================================+==================================+
| ``Conv`` quantized               | 53 / 53, FP8E4M3FN per-channel   |
|                                  | weights                          |
+----------------------------------+----------------------------------+
| ``Gemm`` quantized               | 1 / 1, FP8E4M3FN per-channel     |
|                                  | weights                          |
+----------------------------------+----------------------------------+
| ``Relu`` inside the FP8 region   | 0 / 49 — see section 9           |
+----------------------------------+----------------------------------+
| QDQ nodes                        | 198 (72 FP8 outputs, 126 FP16    |
|                                  | outputs)                         |
+----------------------------------+----------------------------------+
| `                                | PASS                             |
| `onnx.checker(full_check=True)`` |                                  |
+----------------------------------+----------------------------------+
| Loads at ``ORT_ENABLE_ALL``      | No — ``QGemm`` rejects           |
|                                  | ``tensor(float8e4m3fn)``         |
+----------------------------------+----------------------------------+
| Loads at ``ORT_DISABLE_ALL``     | Yes, output ``(1, 1000)``        |
|                                  | float16                          |
+----------------------------------+----------------------------------+

**Key takeaways:**

-  **FP8 plus FP16 is a graph-level policy, not a single flag.**
   ``op_types_to_quantize`` decides where the Q/DQ nodes go, but keeping
   the *rest* of the graph at FP16 takes an explicit FP32 → FP16
   conversion, FP16 scales (``UseFP32Scale=False``), unquantized bias,
   and a post-processing pass.
-  **Verify the graph, not the configuration.** Several settings here
   are necessary but not sufficient — ``ForceQuantizeNoInputCheck`` is
   the clearest example. The report in section 9 reads node dtypes and
   Q/DQ topology straight off the graph, which is how the ``Relu``
   result below turns up rather than being assumed from the config.
-  **Where you put the FP8 boundary is a real design choice.** ``Relu``
   is in ``FP8_TARGET_OPS``, but the report shows 0 / 49 inside the FP8
   region: Quark’s ``Conv``-``Relu`` fusion cleanup moves the boundary
   past the activation, so the ``Conv`` consumes FP8 and the ``Relu``
   runs on its FP16 output. Dropping the activations from
   ``FP8_TARGET_OPS`` instead puts a dequantize/requantize round trip at
   every activation. Change one constant and re-run section 7 onwards to
   compare.
-  **Random calibration validates structure, not accuracy.** The
   activation scales produced here are arbitrary. Swap in a
   task-specific ``CalibrationDataReader`` before drawing any conclusion
   about model quality.
-  **``onnx.checker`` passing is not deployment readiness.** This model
   does not load at ONNX Runtime’s default optimization level. Always
   validate against the runtime or compiler you actually ship to.

**Further reading:**

-  `FP8 quantization on
   Qwen1.5-0.5B <https://quark.docs.amd.com/latest/tutorials/onnx/ryzen_ai/fp8_quantization/onnx_ryzen_ai_fp8_tutorial.html>`__
   — the weights-only FP8 recipe for LLMs
-  `ResNet50 on Ryzen
   AI <https://quark.docs.amd.com/latest/tutorials/onnx/ryzen_ai/resnet50/onnx_ryzen_ai_resnet50_tutorial.html>`__
   — INT8/INT16 recipes and an ImageNet calibration reader
-  `Supported operator types and data
   types <https://quark.docs.amd.com/latest/onnx/user_guide_supported_optype_datatype.html>`__
   — including the standard FP8 section
