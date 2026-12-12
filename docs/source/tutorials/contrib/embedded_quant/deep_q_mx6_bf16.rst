AMD Quark Embedded Quant Contrib — MX6-BF16 Deep Quantization Tutorial
======================================================================

.. container:: alert alert-block alert-info

   NOTE This tutorial can be downloaded for local execution on a Jupyter
   Notebook environment.

This tutorial demonstrates how to apply **Quark MX6-BF16 mixed
quantization** followed by **Iriz Deep Quantization** fine-tuning to a
timm classification model using the ``embedded_quant`` contrib.

MX6 uses block floating-point quantization for selected compute layers,
while BF16 is used as the global fallback specification. Deep
Quantization then uses distillation to recover accuracy lost during
mixed quantization without requiring labelled ground-truth data.

The tutorial covers the following steps:

0.  Configure the Notebook
1.  Verify the Python Environment
2.  Configuration
3.  Export the timm Model to ONNX
4.  Build the Calibration Data Reader
5.  Apply Quark MX6-BF16 Mixed Quantization
6.  Apply Iriz Deep Quantization Fine-Tuning
7.  Save and Inspect the Output Model
8.  Reference Results
9.  Reproduce the ImageNet Measurements
10. Summary

0) Configure the Notebook
-------------------------

Cell runtime and working directory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run the monitoring cell below once before the other code cells. Each
cell then prints its **current working directory** and **ETA** at the
start, followed by its directory, status, and actual elapsed time at the
end, including failed cells. Re-running the monitoring cell replaces its
callbacks. Paths such as ``models/`` are relative to the displayed
directory; the monitor does not change it. Markdown cells do not execute
and have no runtime ETA.

The measured times below come from a local **ResNet34 CPU smoke test
with 4 synthetic images, 1 epoch, cached pretrained weights, and one
OMP/MKL thread**. Both GPU visibility and accelerator execution were
disabled for this measurement. These measurements include imports and
ONNX export, and are not accuracy benchmarks.

The existing MX6/BF16 regression log records about **34 min overall**,
but does not record image count, epoch count, or training device. The
longer ETAs below are **planning estimates**, informed by that total and
the smoke test, rather than measured per-cell durations for 200 images
and 100 epochs. The configuration below uses 200 images and up to 100
epochs. Early stopping, model size, CPU/GPU selection, shared-machine
load, downloads, and initial custom-op compilation can change the
duration substantially; a full CPU run may exceed these ranges. Use
``NB_IMAGES = 4`` and ``NB_EPOCHS = 1`` for the measured smoke-test
workload. The printed elapsed time is the actual duration of your run.

+-----------------------+-----------------------+-----------------------+
| Code cell             | Measured CPU smoke    | ETA / planning range  |
|                       | test                  |                       |
+=======================+=======================+=======================+
| Environment check     | 0.02 s                | 1-5 s — verify the    |
|                       |                       | Python environment.   |
+-----------------------+-----------------------+-----------------------+
| Notebook arguments    | 0.00 s                | less than 1 s — read  |
|                       |                       | notebook arguments.   |
+-----------------------+-----------------------+-----------------------+
| Configuration         | 0.01 s                | 1-5 s — configure the |
|                       |                       | model, data, and      |
|                       |                       | output paths.         |
+-----------------------+-----------------------+-----------------------+
| ONNX export           | 7.64 s                | 5-30 s with cached    |
|                       |                       | weights; 1-5 min for  |
|                       |                       | a first download —    |
|                       |                       | export ONNX.          |
+-----------------------+-----------------------+-----------------------+
| Calibration reader    | 2.15 s                | 2-15 s — initialize   |
|                       |                       | the calibration       |
|                       |                       | reader and inspect    |
|                       |                       | one sample.           |
+-----------------------+-----------------------+-----------------------+
| Quark quantization    | 10.11 s               | 1-5 min for 200       |
|                       |                       | images; 10-30 s for 4 |
|                       |                       | images — Quark        |
|                       |                       | quantization.         |
+-----------------------+-----------------------+-----------------------+
| Deep Q fine-tuning    | 16.38 s               | 25-45 min as a        |
| and export            |                       | full-run planning     |
|                       |                       | range; 10-30 s for 4  |
|                       |                       | images / 1 epoch —    |
|                       |                       | Deep Q.               |
+-----------------------+-----------------------+-----------------------+
| Save, check, and one  | 1.81 s                | 1-15 s with CPU       |
| inference             |                       | custom operators      |
|                       |                       | already built; allow  |
|                       |                       | extra minutes for     |
|                       |                       | compilation — save    |
|                       |                       | and inspect.          |
+-----------------------+-----------------------+-----------------------+
| Regression report     | 0.01 s                | less than 1 s — write |
|                       |                       | the regression report |
|                       |                       | (reference values, no |
|                       |                       | dataset evaluation).  |
+-----------------------+-----------------------+-----------------------+

.. code:: ipython3

    # ETA: 1-5 s — initialize cell timing and working-directory reminders.
    from pathlib import Path
    from time import perf_counter
    
    from IPython import get_ipython
    
    _notebook_shell = get_ipython()
    if _notebook_shell is None:
        raise RuntimeError("Run this notebook in a Jupyter/IPython kernel.")
    
    # Re-running this setup cell replaces the callbacks instead of duplicating them.
    _previous_monitor = globals().get("_notebook_monitor")
    if _previous_monitor is not None:
        _notebook_shell.events.unregister("pre_run_cell", _previous_monitor["start"])
        _notebook_shell.events.unregister("post_run_cell", _previous_monitor["finish"])
    
    _notebook_monitor = {
        "started": _previous_monitor["started"] if _previous_monitor is not None else perf_counter(),
    }
    
    
    def _notebook_cell_start(info):
        _notebook_monitor["started"] = perf_counter()
        eta = next(
            (line.removeprefix("# ") for line in info.raw_cell.splitlines() if line.startswith("# ETA:")),
            "ETA: not specified for this cell.",
        )
        print(f"[START] Working directory: {Path.cwd()}", flush=True)
        print(eta, flush=True)
    
    
    def _notebook_cell_finish(result):
        elapsed = perf_counter() - _notebook_monitor["started"]
        status = "ERROR" if result.error_before_exec is not None or result.error_in_exec is not None else "OK"
        print(f"[END: {status}] Working directory: {Path.cwd()}", flush=True)
        print(f"Elapsed: {elapsed:.1f} s ({elapsed / 60:.2f} min)", flush=True)
    
    
    _notebook_monitor.update(start=_notebook_cell_start, finish=_notebook_cell_finish)
    _notebook_shell.events.register("pre_run_cell", _notebook_cell_start)
    _notebook_shell.events.register("post_run_cell", _notebook_cell_finish)
    if _previous_monitor is None:
        print(f"[START] Working directory: {Path.cwd()}", flush=True)
        print("ETA: 1-5 s — initialize cell timing and working-directory reminders.", flush=True)
    print("Cell monitoring enabled; the current directory is unchanged.")

1) Verify the Python Environment
--------------------------------

Install AMD Quark and its dependencies **before** starting the Jupyter
kernel, following the `installation
guide <https://quark.docs.amd.com/latest/install.html>`__. This is
especially important on GPU systems, where installing packages from a
notebook can trigger a large PyTorch download or a custom-op
compilation.

The next cell only verifies that the active kernel provides the modules
needed by this tutorial; it does not modify the environment.

Run on a GPU host
~~~~~~~~~~~~~~~~~

Start Jupyter on the machine that has the GPU, from a Python environment
with matching PyTorch and ONNX Runtime GPU builds. Activate your ROCm
environment and its runtime library paths before starting the server.
The kernel inherits these settings; selecting a GPU kernel name on a CPU
host does not move execution to another machine.

For a remote GPU host, run the following there. The cache directory must
be writable and accessible on that host; these settings also avoid
inherited machine-local cache paths. Set them before importing timm or
Hugging Face.

.. code:: bash

   # Activate your GPU Python environment and ROCm runtime first.
   export HF_HOME="$PWD/.cache/huggingface"
   export HF_HUB_CACHE="$HF_HOME/hub"
   export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
   export HF_XET_CACHE="$HF_HOME/xet"
   export TORCH_HOME="$PWD/.cache/torch"
   export IPYTHONDIR="$PWD/.cache/ipython"
   mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE" "$TORCH_HOME" "$IPYTHONDIR"
   python -m jupyter lab --no-browser --ip=127.0.0.1 --port=8888

On your workstation, forward the server port:

.. code:: bash

   ssh -N -L 8889:127.0.0.1:8888 <gpu-host>

Open ``http://localhost:8889/lab``, log in using the server’s
authentication information, and select the kernel from your GPU
environment. The next cell prints the kernel’s hostname and GPU
visibility. In section 2, use ``ORT_DEVICE = "rocm"`` to require ROCm
execution. Restart the server and kernel when changing runtime library
paths or cache variables.

.. code:: ipython3

    # ETA: 1-5 s — verify the Python environment.
    import importlib.util
    import socket
    import sys
    
    import torch
    
    required_modules = {
        "quark": "AMD Quark",
        "pyvaisw": "AMD pyvaisw",
        "timm": "timm",
        "onnx": "onnx",
        "onnxruntime": "onnxruntime",
        "numpy": "numpy",
        "PIL": "Pillow",
    }
    missing_packages = [
        package_name
        for module_name, package_name in required_modules.items()
        if importlib.util.find_spec(module_name) is None
    ]
    if missing_packages:
        raise ModuleNotFoundError(
            "The active Jupyter kernel is missing: "
            + ", ".join(missing_packages)
            + ". Install them in the environment before running this notebook."
        )
    
    print(f"Python executable: {sys.executable}")
    
    print("Machine:", socket.gethostname())
    print("PyTorch GPU available:", torch.cuda.is_available())
    print("GPU count:", torch.cuda.device_count())
    print("Environment check passed.")

2) Configuration
----------------

Adjust the variables below to match your environment. All subsequent
cells read from this single configuration block.

-  ``MODEL_NAME``, ``NB_IMAGES``, ``NB_EPOCHS``, and
   ``CALIB_IMAGE_FOLDER`` control the model, calibration / distillation
   workload, and image source. Leave ``CALIB_IMAGE_FOLDER = None`` only
   for a functional run with synthetic data; use real ImageNet images to
   compare accuracy with the reference results.
-  ``OUTPUT_DIR`` selects where the three ONNX files are saved, relative
   to the working directory printed by the notebook monitor.
-  The optional arguments at the top support automated notebook
   execution: ``--calib_n_samples N`` overrides ``NB_IMAGES``; its
   default ``None`` keeps the configured count. ``--workspace_dir PATH``
   selects the parent of ``logs_regression_test/``; its default empty
   string uses the current directory. It does not change the working
   directory or the ONNX output paths.

For interactive use, edit the variables directly; no command-line
arguments are required. Evaluation is a separate, optional terminal
workflow in section 9, so this notebook does not require the full
validation dataset.

``ORT_DEVICE = "auto"`` prefers ROCm, then CUDA, after a small execution
probe, and otherwise uses CPU. Set ``"cpu"`` to force CPU or ``"rocm"``
to require ROCm and raise an error if it cannot initialize. A provider
being listed is not sufficient: its runtime libraries and GPU must also
be accessible to this kernel.

This setting controls ONNX Runtime calibration and inspection. DeepQ
training uses the separate PyTorch/Iriz backend, which automatically
selects an available GPU. ROCm PyTorch exposes it as ``cuda:0``; ONNX
Runtime provider availability does not establish that PyTorch can access
a GPU.

.. code:: ipython3

    # ETA: 1-5 s — configure the model, data, and output paths.
    import argparse
    import sys
    from datetime import datetime
    from pathlib import Path
    
    # Optional overrides used by automated notebook execution.
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace_dir", default="")
    parser.add_argument("--calib_n_samples", type=int, default=None)
    args, _ = parser.parse_known_args()
    workspace_dir = args.workspace_dir
    start_exe_time = datetime.now().replace(second=0, microsecond=0)
    
    # ── Model and quantization ────────────────────────────────────────────────────
    MODEL_NAME = "resnet34"
    QUANT_TYPE = "MX6_BF16"
    
    # ONNX Runtime calibration and inspection: auto, rocm, cuda, or cpu.
    ORT_DEVICE = "auto"
    
    # ── Calibration / Deep Quantization data ─────────────────────────────────────
    # The reference results use 200 real ImageNet images. Override with
    # --calib_n_samples for a smaller smoke test.
    NB_IMAGES = 200
    if args.calib_n_samples is not None:
        NB_IMAGES = args.calib_n_samples
    
    # ── Deep Quantization hyperparameters ─────────────────────────────────────────
    NB_EPOCHS = 100
    LEARNING_RATE = 1e-5
    DATA_SPLITTING_RATIO = 0.8
    TRAINING_BATCH_SIZE = 1
    VALIDATION_BATCH_SIZE = 1
    
    # ── Paths ─────────────────────────────────────────────────────────────────────
    OUTPUT_DIR = Path("models")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    ONNX_FLOAT_PATH = OUTPUT_DIR / f"{MODEL_NAME}.onnx"
    ONNX_PREPROCESSED_PATH = OUTPUT_DIR / f"{MODEL_NAME}_preprocessed.onnx"
    ONNX_QUANT_PATH = OUTPUT_DIR / f"{MODEL_NAME}_mx6_bf16_quant.onnx"
    ONNX_DEEP_Q_PATH = OUTPUT_DIR / f"{MODEL_NAME}_mx6_bf16_deep_quant.onnx"
    IRIZ_WORKSPACE = OUTPUT_DIR / "iriz_workspace_mx6_bf16"
    IRIZ_WORKSPACE.mkdir(parents=True, exist_ok=True)
    
    # ── Calibration images ────────────────────────────────────────────────────────
    # Set this to a folder containing real JPEG/PNG images to reproduce the
    # reference benchmark. Leave as None only for a functional smoke test with
    # synthetic random data.
    CALIB_IMAGE_FOLDER = None  # e.g. "/data/imagenet/calib_200"
    
    # ── Quark root auto-detection ──────────────────────────────────────────────────
    _notebook_dir = Path().resolve()
    _quark_root = _notebook_dir
    for _ in range(8):
        if (_quark_root / "setup.py").exists() or (_quark_root / "pyproject.toml").exists():
            break
        _quark_root = _quark_root.parent
    else:
        raise RuntimeError("Could not find Quark root directory.\nPlease set _quark_root manually in this cell.")
    
    QUARK_ROOT = _quark_root
    if str(QUARK_ROOT) not in sys.path:
        sys.path.insert(0, str(QUARK_ROOT))
    
    print(f"Model          : {MODEL_NAME}")
    print(f"Quant type     : {QUANT_TYPE}")
    print(f"Nb images      : {NB_IMAGES}")
    print(f"Quark root     : {QUARK_ROOT}")
    print(f"Float model    : {ONNX_FLOAT_PATH}")
    print(f"Quant model    : {ONNX_QUANT_PATH}")
    print(f"Deep-Q model   : {ONNX_DEEP_Q_PATH}")
    print(f"Regression reports: {Path(workspace_dir or Path.cwd()) / 'logs_regression_test'}")

3) Export the timm Model to ONNX
--------------------------------

The ``export_timm_model_to_onnx`` helper loads the pretrained timm
model, creates a dummy input tensor of the correct shape, and exports it
to ONNX using a dynamic batch dimension.

You don’t need to download the model manually — timm downloads it
automatically from HuggingFace Hub on first use.

.. code:: ipython3

    # ETA: 5-30 s with cached weights; 1-5 min for a first download — export ONNX.
    from examples.contrib.embedded_quant.networks import export_timm_model_to_onnx
    
    input_name, input_shape = export_timm_model_to_onnx(
        model_name=MODEL_NAME,
        output_path=ONNX_FLOAT_PATH,
        image_dim=224,
        opset_version=17,
    )
    
    print(f"ONNX model exported to : {ONNX_FLOAT_PATH}")
    print(f"Input name             : {input_name}")
    print(f"Input shape            : {input_shape}")

4) Build the Calibration Data Reader
------------------------------------

``TimmCalibrationDataReader`` uses the timm model’s data configuration
(mean, std, crop ratio, input size) to preprocess images consistently.

-  When ``calibration_image_folder`` is ``None``, **synthetic random
   images** are generated from the model input shape.
-  When a folder path is provided, real images are loaded and
   preprocessed using the timm transform pipeline.

.. code:: ipython3

    # ETA: 2-15 s — initialize the calibration reader and inspect one sample.
    import numpy as np
    
    from examples.contrib.embedded_quant.networks import TimmCalibrationDataReader
    
    calibration_reader = TimmCalibrationDataReader(
        model_name=MODEL_NAME,
        input_name=input_name,
        calibration_image_folder=CALIB_IMAGE_FOLDER,
        max_items=NB_IMAGES,
        use_real_images=CALIB_IMAGE_FOLDER is not None,
    )
    
    sample = calibration_reader.get_next()
    assert sample is not None, "Calibration reader returned None on first call."
    arr = sample[input_name]
    print(f"First calibration sample — shape: {arr.shape}, dtype: {arr.dtype}")
    assert arr.ndim == 4 and arr.shape[0] == 1, f"Expected (1, C, H, W), got {arr.shape}"
    
    calibration_reader.reset_iter()
    print(f"Calibration reader ready: {NB_IMAGES} images")

5) Apply Quark MX6-BF16 Mixed Quantization
------------------------------------------

``EmbeddedModelQuantizer`` is a thin wrapper around Quark’s
``ModelQuantizer``. For ``MX6_BF16``, ``generate_qconfig`` assigns BF16
tensor specifications globally and applies ``MX6Spec`` to the supported
compute layers selected by the embedded quantization configuration.

The resulting ONNX graph contains Quark ``BFPQuantizeDequantize`` custom
operators for MX6 tensors.

``preprocess_model`` first applies Quark’s graph preprocessing and the
result is saved. The config names the nodes of the preprocessed model
and turns Quark’s own preprocessing off, so the quantizer reads that
saved model.

.. code:: ipython3

    # ETA: 1-5 min for 200 images; 10-30 s for 4 images — Quark quantization.
    import onnx
    import torch
    
    from examples.contrib.embedded_quant.notebook_utils import select_notebook_provider
    from quark.contrib.embedded_quant.quantization import EmbeddedModelQuantizer
    from quark.contrib.embedded_quant.utils.generate_qconfig import generate_qconfig
    from quark.contrib.embedded_quant.utils.preprocess import preprocess_model
    
    ORT_PROVIDER = select_notebook_provider(ORT_DEVICE)
    print(f"PyTorch/Iriz GPU available: {torch.cuda.is_available()}; HIP version: {torch.version.hip}")
    
    preprocessed_model = preprocess_model(ONNX_FLOAT_PATH)
    onnx.save(preprocessed_model, str(ONNX_PREPROCESSED_PATH))
    quark_config = generate_qconfig(preprocessed_model, QUANT_TYPE)
    quark_config.extra_options["ExecutionProviders"] = (
        [ORT_PROVIDER, "CPUExecutionProvider"] if ORT_PROVIDER != "CPUExecutionProvider" else [ORT_PROVIDER]
    )
    
    print(f"[QUARK] Running {QUANT_TYPE} quantization...")
    quark_quantizer = EmbeddedModelQuantizer(quark_config)
    quantized_model = quark_quantizer.quantize_model(
        model_input=str(ONNX_PREPROCESSED_PATH),
        model_output=str(ONNX_QUANT_PATH),
        calibration_data_reader=calibration_reader,
    )
    
    op_types = {node.op_type for node in quantized_model.graph.node}
    has_bfp = "BFPQuantizeDequantize" in op_types
    print(f"[QUARK] BFP custom ops present : {has_bfp}")
    print(f"[QUARK] Quantized model        : {ONNX_QUANT_PATH}")
    
    calibration_reader.reset_iter()

6) Apply Iriz Deep Quantization Fine-Tuning
-------------------------------------------

``DeepQModelQuantizer`` applies the Iriz Deep Quantization algorithm to
the MX6-BF16 ONNX model. The pipeline executed internally is:

1. **ONNX → Iriz conversion** — the mixed-quantized ONNX model is loaded
   into the Iriz graph representation.
2. **Equivalence check** — skipped automatically because the
   configuration contains MX6 tensor specifications.
3. **Deep Quantization training loop** — distillation fine-tuning for
   ``nb_epochs`` epochs. The de-quantized graph acts as teacher and the
   quantized graph is the student.
4. **Iriz → ONNX re-export** — the fine-tuned graph is exported back to
   ONNX.

Key hyperparameters of ``DeepQuantizationAlgoConfig``:

+------------------------+------------------------+-----------------+
| Parameter              | Description            | Reference value |
+========================+========================+=================+
| ``nb_images``          | Total images used for  | 200             |
|                        | training and           |                 |
|                        | validation             |                 |
+------------------------+------------------------+-----------------+
| ``nb_epochs``          | Maximum training       | 100             |
|                        | epochs                 |                 |
+------------------------+------------------------+-----------------+
| ``learning_rate``      | Initial learning rate  | 1e-5            |
+------------------------+------------------------+-----------------+
| ``                     | Fraction used for      | 0.8             |
| data_splitting_ratio`` | training               |                 |
+------------------------+------------------------+-----------------+

.. code:: ipython3

    # ETA: 25-45 min as a full-run planning range; 10-30 s for 4 images / 1 epoch — Deep Q.
    from quark.contrib.embedded_quant.algorithms.deep_quantization import (
        DeepQModelQuantizer,
        DeepQuantizationAlgoConfig,
    )
    
    deep_q_config = DeepQuantizationAlgoConfig(
        nb_images=NB_IMAGES,
        nb_epochs=NB_EPOCHS,
        learning_rate=LEARNING_RATE,
        data_splitting_ratio=DATA_SPLITTING_RATIO,
        training_batch_size=TRAINING_BATCH_SIZE,
        validation_batch_size=VALIDATION_BATCH_SIZE,
        iriz_workspace=str(IRIZ_WORKSPACE),
    )
    deep_q_config.validate()
    
    deep_q_quantizer = DeepQModelQuantizer(quant_config=quark_config)
    
    print("[DEEP-Q] Starting Iriz Deep Quantization fine-tuning...")
    deep_quantized_model = deep_q_quantizer.quantize_model(
        model_input=quantized_model,
        calibration_data_reader=calibration_reader,
        cfg=deep_q_config,
    )
    assert deep_quantized_model is not None, "Deep Quantization returned None."
    print("[DEEP-Q] Deep Quantization complete.")

7) Save and Inspect the Output Model
------------------------------------

The inspection uses the working ONNX Runtime provider selected in
section 5. For MX6 custom operators, the session registers the matching
GPU or CPU Quark library. In automatic mode, a GPU model initialization
or execution failure is reported and retried with a new CPU session and
CPU custom operators. Explicit ``ORT_DEVICE = "rocm"`` or ``"cuda"``
requests fail instead of falling back.

The printed providers show the active session backends; individual
unsupported operators may still be placed on CPU. This single synthetic
input checks model execution. The reference accuracy tables below come
from separate dataset runs.

.. code:: ipython3

    # ETA: 1-15 s with CPU custom operators already built; allow extra minutes for compilation — save and inspect.
    from collections import Counter
    
    import onnx
    
    from examples.contrib.embedded_quant.notebook_utils import make_notebook_session
    from quark.onnx.utils.model_utils import save_onnx_model_with_external_data
    
    save_onnx_model_with_external_data(
        deep_quantized_model,
        str(ONNX_DEEP_Q_PATH),
        save_as_external_data=False,
    )
    print(f"[DEEP-Q] Model saved to: {ONNX_DEEP_Q_PATH}")
    
    float_size = ONNX_FLOAT_PATH.stat().st_size / (1024 * 1024)
    quant_size = ONNX_QUANT_PATH.stat().st_size / (1024 * 1024)
    deepq_size = ONNX_DEEP_Q_PATH.stat().st_size / (1024 * 1024)
    
    print("\nModel size comparison:")
    print(f"  Float model     : {float_size:.2f} MB")
    print(f"  Quark MX6-BF16 : {quant_size:.2f} MB")
    print(f"  Deep-quantized  : {deepq_size:.2f} MB")
    
    model = onnx.load(str(ONNX_DEEP_Q_PATH))
    onnx.checker.check_model(model)
    print("\nONNX model check passed.")
    
    op_counts = Counter(node.op_type for node in model.graph.node)
    print("\nTop operator types:")
    for op, count in op_counts.most_common(8):
        print(f"  {op:<30} {count:>4}")
    
    
    def inspect_with_provider(provider):
        inspection_session = make_notebook_session(str(ONNX_DEEP_Q_PATH), provider)
        input_meta = inspection_session.get_inputs()[0]
        shape = [1 if (isinstance(d, str) or d == 0) else d for d in input_meta.shape]
        dummy = np.random.randn(*shape).astype(np.float32)
        inspection_outputs = inspection_session.run(None, {input_meta.name: dummy})
        return inspection_session, inspection_outputs
    
    
    try:
        session, outputs = inspect_with_provider(ORT_PROVIDER)
    except Exception as exc:
        if ORT_DEVICE != "auto" or ORT_PROVIDER == "CPUExecutionProvider":
            raise
        print(f"GPU model inspection failed: {exc}")
        print("Retrying on CPU with the CPU custom-op library.")
        session, outputs = inspect_with_provider("CPUExecutionProvider")
    print(f"\nONNX Runtime providers: {session.get_providers()}")
    print(f"Inference OK — output shape: {outputs[0].shape}")

8) Reference Results
--------------------

The following results were measured on **ImageNet-1k** using **200 real
images** for calibration / Deep Quantization and all **50 000 validation
images** for evaluation. Evaluation used **ONNX Runtime on ROCm GPU**,
with the Quark custom ops rebuilt after the BFPPrime rounding fix.

ResNet34
~~~~~~~~

===================== ======== ============== ==============
Metric                Float    Quark MX6-BF16 Deep-Quantized
===================== ======== ============== ==============
**Model size**        83.14 MB 83.25 MB       83.49 MB
**Prec@1**            75.948 % 71.232 %       75.102 %
**Prec@5**            92.722 % 89.700 %       92.174 %
**Δ Prec@1 vs Float** —        −4.716 %       **−0.846 %**
**Δ Prec@5 vs Float** —        −3.022 %       **−0.548 %**
===================== ======== ============== ==============

Deep Quantization recovers **3.870 percentage points of top-1
accuracy**, or approximately **82 %** of the loss introduced by MX6-BF16
quantization.

MobileNetV2 (``mobilenetv2_100``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

===================== ======== ============== ==============
Metric                Float    Quark MX6-BF16 Deep-Quantized
===================== ======== ============== ==============
**Model size**        13.34 MB 13.53 MB       13.83 MB
**Prec@1**            72.890 % 34.448 %       70.114 %
**Prec@5**            90.998 % 58.408 %       89.270 %
**Δ Prec@1 vs Float** —        −38.442 %      **−2.776 %**
**Δ Prec@5 vs Float** —        −32.590 %      **−1.728 %**
===================== ======== ============== ==============

MobileNetV2 is substantially more sensitive to the initial MX6-BF16 PTQ
configuration because its depthwise-separable convolutions do not mix
errors across channels as effectively as conventional convolutions. Deep
Quantization recovers **35.666 percentage points of top-1 accuracy**, or
approximately **93 %** of the loss introduced by the initial
quantization. These tables are historical measurements from separate
benchmark runs. The model inspection in section 7 runs one synthetic
input and verifies that the exported graph executes; it does not measure
ImageNet accuracy. Section 9 provides commands to measure the saved
models on all 50,000 validation images. A model fine-tuned on synthetic
inputs is not expected to reproduce the accuracy measured with 200 real
images.

.. code:: ipython3

    # ETA: less than 1 s — write the regression report (reference values, no dataset evaluation).
    # This cell should have the remove-input tag — not rendered in documentation.
    # It creates results for submission to the CI dashboard.
    import json
    import os
    
    model_name = "embedded_quant_deep_q_mx6_bf16"
    
    # Golden values from resnet34 MX6-BF16 + Deep Quantization: 200 training images, 50K ImageNet-1k eval images
    benchmarks = {model_name: {"acc1": 75.102, "acc5": 92.174}}
    
    # This report records historical reference values, not measured accuracy.
    # Use the separate evaluation commands in section 9 to obtain current metrics.
    golden = benchmarks[model_name]
    _top1 = golden["acc1"]
    _top5 = golden["acc5"]
    
    
    def _diff(golden_val, current_val):
        delta = current_val - golden_val
        if delta == 0:
            return "no change"
        return f"{'rises' if delta > 0 else 'drops'} by {delta:.3f}"
    
    
    output = {
        "version": 1,
        "data": [
            {
                "experiment": {
                    "name": model_name,
                    "model": "ResNet34",
                    "timestamp": str(start_exe_time),
                    "settings": {
                        "quantization_scheme": "MX6_BF16",
                        "quantization_algorithm": "DeepQuantization",
                        "reference_evaluation_backend": "ONNX Runtime ROCm GPU",
                        "metrics_source": "reference",
                        "dataset_evaluation_performed": False,
                    },
                },
                "metrics": [
                    {
                        "name": "Prec@1",
                        "value": _top1,
                        "metadata": str({"golden": golden["acc1"], "difference": _diff(golden["acc1"], _top1)}),
                    },
                    {
                        "name": "Prec@5",
                        "value": _top5,
                        "metadata": str({"golden": golden["acc5"], "difference": _diff(golden["acc5"], _top5)}),
                    },
                ],
                "metadata": {"duration": str(datetime.now().replace(second=0, microsecond=0) - start_exe_time)},
            }
        ],
    }
    
    root_path = os.path.join(workspace_dir, "logs_regression_test") if workspace_dir else "logs_regression_test"
    os.makedirs(root_path, exist_ok=True)
    file_path = f"{root_path}/{model_name}.json"
    with open(file_path, "w") as f:
        json.dump(output, f)
    print(f"Reference values saved to: {file_path}; no dataset evaluation was run.")

9) Reproduce the ImageNet Measurements
--------------------------------------

Full-dataset evaluation is optional and runs from a terminal,
independently of the notebook. Run the commands below from the **Quark
repository root** using the Python environment prepared in section 1.

Use ImageNet-1k validation in ImageFolder layout
(``val/<class-id>/*.JPEG``), with all 1,000 classes and 50,000 labelled
images. The shared loader uses the timm model’s validation transforms
and deterministic image ordering. An explicit local path avoids
downloading another dataset or falling back to Tiny-ImageNet, which is
not comparable with the reference tables.

Evaluate the ONNX files saved by this notebook
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``MODEL_DIR`` to the absolute path of ``OUTPUT_DIR`` printed in
section 2. Set ``MODEL_NAME`` to the same timm model used in the
notebook. The following command requests **ONNX Runtime ROCm GPU**
evaluation and uses the metric helper from the CLI example. It does not
quantize or fine-tune again. It writes freshly measured Prec@1 / Prec@5
and model sizes to ``imagenet_mx6_bf16_metrics.json`` alongside the
models.

.. code:: bash

   export MODEL_DIR=/absolute/path/to/notebook/models
   export MODEL_NAME=resnet34
   export IMAGENET_VAL_DIR=/data/imagenet/val

   python - <<'PY_EVAL'
   import json
   import os
   from pathlib import Path

   from examples.contrib.embedded_quant.deep_quantization import _make_ort_session, _run_metrics
   from examples.contrib.embedded_quant.imagenet import load_loader

   model_dir = Path(os.environ["MODEL_DIR"])
   model_name = os.environ["MODEL_NAME"]
   float_model_path = model_dir / f"{model_name}.onnx"
   if not float_model_path.is_file():
       raise FileNotFoundError(float_model_path)
   validation_dir = Path(os.environ["IMAGENET_VAL_DIR"])
   if not validation_dir.is_dir():
       raise FileNotFoundError(validation_dir)
   loader, using_tiny_imagenet = load_loader(
       model_name=model_name,
       data_dir=str(validation_dir),
       batch_size=20,
       workers=4,
       model_path=str(float_model_path),  # Use the exported input resolution.
       max_samples=None,  # Evaluate the entire local validation dataset.
   )
   assert not using_tiny_imagenet and len(loader.dataset) == 50000
   models = [
       ("Float", float_model_path),
       ("Quark MX6_BF16", model_dir / f"{model_name}_mx6_bf16_quant.onnx"),
       ("Deep-Quantized", model_dir / f"{model_name}_mx6_bf16_deep_quant.onnx"),
   ]
   results = []
   for label, model_path in models:
       if not model_path.is_file():
           raise FileNotFoundError(model_path)
       # Check provider initialization before reporting these as ROCm measurements.
       session = _make_ort_session(str(model_path), use_gpu=True)
       if "ROCMExecutionProvider" not in session.get_providers():
           raise RuntimeError(f"ROCm did not initialize for {model_path}")
       del session
       top1, top5 = _run_metrics(
           str(model_path), loader, use_gpu=True, print_freq=50, eval_backend="ort",
       )
       results.append({
           "label": label, "path": str(model_path),
           "top1": top1.avg, "top5": top5.avg,
           "size_mb": model_path.stat().st_size / (1024 * 1024),
       })
   report_path = model_dir / "imagenet_mx6_bf16_metrics.json"
   report_path.write_text(json.dumps({
       "model_name": model_name, "num_images": len(loader.dataset),
       "evaluation_backend": "ONNX Runtime ROCm GPU", "results": results,
   }, indent=2) + "\n")
   print(json.dumps(results, indent=2))
   print(f"Measured results saved to: {report_path}")
   PY_EVAL

The command needs a working ROCm execution provider and the GPU Quark
custom operators for the mixed BFP model. For CPU accuracy evaluation,
remove the ROCm provider check and set both ``use_gpu`` arguments to
``False``; label the report backend accordingly. Evaluation runtime
depends on the model, batch size, backend, and machine load; it is
additional to the notebook cell ETAs.

Re-run calibration, Deep Quantization, and evaluation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To reproduce the real-data workflow behind the reference tables, use 200
real calibration images and up to 100 fine-tuning epochs.
``--eval_max_samples 50000`` selects the full validation set;
``--eval_float_model`` includes the Float baseline and the CLI also
evaluates the Quark model before Deep Quantization. Use a separate
output directory to preserve the ONNX files from the notebook.

.. code:: bash

   python -m examples.contrib.embedded_quant.deep_quantization \
     --model_name resnet34 \
     --mx6_bf16_quant \
     --calib_data_path /data/imagenet/calib_200 \
     --nb_images 200 --nb_epochs 100 \
     --learning_rate 1e-5 --data_splitting_ratio 0.8 \
     --training_batch_size 1 --validation_batch_size 1 \
     --iriz_workspace /data/results/resnet34_mx6_bf16/iriz_workspace \
     --output_model_path /data/results/resnet34_mx6_bf16/deep_quant.onnx \
     --eval --eval_float_model \
     --eval_data_path /data/imagenet/val \
     --eval_max_samples 50000 --eval_batch_size 20 \
     --eval_print_freq 50 --eval_backend ort --eval_use_gpu

For MobileNetV2 in the MX6-BF16 table, replace ``resnet34`` with
``mobilenetv2_100`` and choose a separate output/workspace directory.
Compare results only when the dataset, preprocessing, model weights,
quantization implementation, and calibration data agree. The exact
historical calibration image list and random state are not embedded in
these notebooks, so the commands reproduce the measurement workflow
rather than guarantee identical fine-tuned accuracy. Small datasets are
useful for a smoke test, but do not establish the full ImageNet accuracy
reported in section 8.

10) Summary
-----------

This notebook applied two successive optimization steps to a timm image
classification model (ResNet34 by default):

+-----------------------+-----------------------+-----------------------+
| Step                  | Component             | Output                |
+=======================+=======================+=======================+
| 1 — ONNX export       | ``export              | ``resnet34.onnx``     |
|                       | _timm_model_to_onnx`` |                       |
+-----------------------+-----------------------+-----------------------+
| 2 — Calibration       | ``TimmCa              | Preprocessed images   |
|                       | librationDataReader`` |                       |
+-----------------------+-----------------------+-----------------------+
| 3 — MX6-BF16          | ``Emb                 | ``resnet34_           |
| quantization          | eddedModelQuantizer`` | mx6_bf16_quant.onnx`` |
|                       | +                     |                       |
|                       | ``generate_qconfig``  |                       |
+-----------------------+-----------------------+-----------------------+
| 4 — Deep Quantization | ``                    | ``resnet34_mx6_b      |
|                       | DeepQModelQuantizer`` | f16_deep_quant.onnx`` |
|                       | +                     |                       |
|                       | ``DeepQua             |                       |
|                       | ntizationAlgoConfig`` |                       |
+-----------------------+-----------------------+-----------------------+

**Key points:**

-  MX6-BF16 combines MX6 block floating-point tensors with a BF16 global
   fallback configuration.
-  The ONNX↔Iriz equivalence check is skipped for graphs containing MX6.
-  ONNX Runtime GPU evaluation requires Quark’s custom-op library
   compiled for the accelerator, including the deterministic BFPPrime
   rounding fix.
-  ORT ROCm and Iriz now produce closely aligned ImageNet accuracy.
-  On ResNet34, Deep Quantization reduces the top-1 gap from **−4.716
   %** to **−0.846 %**.
-  On MobileNetV2, the initial MX6-BF16 configuration is much more
   challenging for depthwise-separable layers, but Deep Quantization
   reduces the top-1 gap from **−38.442 %** to **−2.776 %**.

For CLI usage, see
``examples/contrib/embedded_quant/deep_quantization.py``.
