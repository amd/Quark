.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
.. SPDX-License-Identifier: MIT

.. _embedded-quant-deep-quantization:

Deep Quantization
=================

.. note::

   **Contact / Bug reports:** open a GitHub issue or reach out via the
   AMD Quark community channels.

Overview
--------

This contrib provides an end-to-end pipeline that combines **Quark quantization**
(VINT8, MX6, or mixed MX6/BF16) with **Iriz Deep Quantization** fine-tuning
to produce highly optimized ONNX models targeting AMD embedded inference hardware.

The pipeline proceeds in four stages:

.. code-block:: text

   FP32 ONNX model
         │
         ▼
   ┌─────────────────────┐
   │  EmbeddedModelQuantizer │  Quark VINT8 quantization
   └─────────────────────┘
         │  QDQ-annotated ONNX model
         ▼
   ┌─────────────────────┐
   │  ONNX → Iriz        │  Format conversion
   └─────────────────────┘
         │  Iriz graph
         ▼
   ┌─────────────────────┐
   │  Deep Quantization  │  Iriz fine-tuning loop (run_deep_quantization)
   └─────────────────────┘
         │  Fine-tuned Iriz graph
         ▼
   ┌─────────────────────┐
   │  Iriz → ONNX        │  Re-export
   └─────────────────────┘
         │
         ▼
   Deep-quantized ONNX model

Requirements
------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Package
     - Notes
   * - ``quark``
     - AMD Quark model optimization library
   * - ``pyvaisw``
     - Iriz graph manipulation and Deep Quantization runtime
   * - ``onnx``
     - ONNX model loading and validation
   * - ``onnxruntime``
     - Calibration and inference
   * - ``torch``
     - Required by Iriz ONNX export
   * - ``timm``
     - Optional — only needed for timm model integration
   * - ``Pillow``
     - Optional — only needed when loading real calibration images

Install optional dependencies:

.. code-block:: bash

   pip install timm Pillow

Quickstart
----------

Using the CLI
~~~~~~~~~~~~~

The easiest way to run the full pipeline is via the provided example script.

**From an existing ONNX model with real calibration images**

.. code-block:: bash

   python -m examples.contrib.embedded_quant.deep_quantization \
       --input_model_path  /data/resnet50.onnx \
       --output_model_path /data/resnet50_deep_quant.onnx \
       --calib_data_path   /data/images/ \
       --nb_images         100 \
       --vint8_quant

**From a timm model with synthetic calibration data**

No ONNX model or calibration images required — the model is exported from
timm automatically and synthetic calibration tensors are generated from
the model's data configuration.

.. code-block:: bash

   python -m examples.contrib.embedded_quant.deep_quantization \
       --model_name        resnet50 \
       --output_model_path /data/resnet50_deep_quant.onnx \
       --nb_images         100 \
       --vint8_quant

**Skip Quark quantization (model already quantized)**

.. code-block:: bash

   python -m examples.contrib.embedded_quant.deep_quantization \
       --input_model_path  /data/already_quantized.onnx \
       --output_model_path /data/already_quantized_deep_quant.onnx \
       --calib_data_path   /data/images/ \
       --nb_images         100

Using the Python API
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import onnx
   from quark.contrib.embedded_quant.quantization import EmbeddedModelQuantizer
   from quark.contrib.embedded_quant.algorithms.deep_quantization import (
       DeepQModelQuantizer,
       DeepQuantizationAlgoConfig,
   )
   from quark.contrib.embedded_quant.utils.generate_qconfig import generate_qconfig

   # ── 1. Build calibration reader ───────────────────────────────────────────
   # Use your own CalibrationDataReader implementation here.
   calibration_reader = ...  # implements get_next() and reset_iter()

   # ── 2. Quark quantization ─────────────────────────────────────────────────
   quark_config = generate_qconfig(onnx.load("model.onnx"), "Vint8")
   quark_quantizer = EmbeddedModelQuantizer(quark_config)
   quantized_model = quark_quantizer.quantize_model(
       model_input="model.onnx",
       calibration_data_reader=calibration_reader,
   )
   calibration_reader.reset_iter()

   # ── 3. Deep Quantization ──────────────────────────────────────────────────
   algo = DeepQuantizationAlgoConfig(
       nb_images=100,
       nb_epochs=50,
       learning_rate=1e-5,
       data_splitting_ratio=0.8,
   )
   deep_q = DeepQModelQuantizer(quant_config=quark_config)
   output_model = deep_q.quantize_model(
       model_input=quantized_model,
       calibration_data_reader=calibration_reader,
       cfg=algo,
   )

**With a timm model**

.. code-block:: python

   from pathlib import Path
   from examples.contrib.embedded_quant.networks import (
       TimmCalibrationDataReader,
       export_timm_model_to_onnx,
   )
   from quark.contrib.embedded_quant.quantization import EmbeddedModelQuantizer
   from quark.contrib.embedded_quant.algorithms.deep_quantization import (
       DeepQModelQuantizer,
       DeepQuantizationAlgoConfig,
   )
   from quark.contrib.embedded_quant.utils.generate_qconfig import generate_qconfig
   import onnx

   # ── 1. Export timm model to ONNX ──────────────────────────────────────────
   input_name, _ = export_timm_model_to_onnx(
       model_name="resnet34",
       output_path=Path("/tmp/resnet34.onnx"),
   )

   # ── 2. Build timm calibration reader ─────────────────────────────────────
   #    Pass calibration_image_folder="/data/images/" to use real images.
   calibration_reader = TimmCalibrationDataReader(
       model_name="resnet34",
       input_name=input_name,
       max_items=100,
   )

   # ── 3. Quark quantization ─────────────────────────────────────────────────
   quark_config = generate_qconfig(onnx.load("/tmp/resnet34.onnx"), "Vint8")
   quark_quantizer = EmbeddedModelQuantizer(quark_config)
   quantized_model = quark_quantizer.quantize_model(
       model_input="/tmp/resnet34.onnx",
       calibration_data_reader=calibration_reader,
   )
   calibration_reader.reset_iter()

   # ── 4. Deep Quantization ──────────────────────────────────────────────────
   algo = DeepQuantizationAlgoConfig(nb_images=100, nb_epochs=50)
   deep_q = DeepQModelQuantizer(quant_config=quark_config)
   output_model = deep_q.quantize_model(
       model_input=quantized_model,
       calibration_data_reader=calibration_reader,
       cfg=algo,
   )

CLI Reference
-------------

``deep_quantization.py``
~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Argument
     - Default
     - Description
   * - ``--input_model_path``
     - ``None``
     - Path to the input ONNX model. Optional if ``--model_name`` is set.
   * - ``--output_model_path``
     - required
     - Path where the deep-quantized ONNX model will be saved.
   * - ``--calib_data_path``
     - ``None``
     - Folder of calibration images. Optional if ``--model_name`` is set.
   * - ``--model_name``
     - ``None``
     - timm model name. If set, the model is exported automatically and
       takes priority over ``--input_model_path``.
   * - ``--nb_images``
     - ``100``
     - Number of calibration images.
   * - ``--image_dim``
     - ``224``
     - Square image size for preprocessing.
   * - ``--vint8_quant``
     - ``False``
     - Activate VINT8 quantization.
   * - ``--mx6_quant``
     - ``False``
     - Activate MX6 (BFP 13-bit) quantization. Mutually exclusive with
       ``--vint8_quant`` and ``--mx6_bf16_quant``.
   * - ``--learning_rate``
     - ``1e-5``
     - Learning rate for the Deep Quantization loop.
   * - ``--nb_epochs``
     - ``100``
     - Number of training epochs.
   * - ``--data_splitting_ratio``
     - ``0.8``
     - Fraction of images used for training.
   * - ``--training_batch_size``
     - ``1``
     - Batch size for Deep Quantization training.
   * - ``--validation_batch_size``
     - ``1``
     - Batch size for Deep Quantization validation.
   * - ``--iriz_workspace``
     - auto
     - Directory for temporary Iriz artifacts.
   * - ``--deep_quant_alpha``
     - ``1.0``
     - Deep Quantization alpha hyperparameter.
   * - ``--deep_quant_loss``
     - ``mse``
     - Loss function for the Deep Quantization loop.
   * - ``--iriz_export_opset``
     - ``18``
     - ONNX opset version for Iriz re-export.
   * - ``--keep_intermediate_iriz_model``
     - ``False``
     - Keep intermediate Iriz files for debugging.
   * - ``--save_as_external_data``
     - ``False``
     - Save large tensors using the ONNX external data format.

Running Tests
-------------

Tests are located in ``quark/contrib/embedded_quant/test/``.

**Unit tests only**

.. code-block:: bash

   cd <quark_root>
   ./quark/contrib/embedded_quant/test/run_coverage.sh

**Unit tests + custom system test**

.. code-block:: bash

   SYSTEM_MODEL_NAME=resnet50 \
   SYSTEM_OUTPUT_MODEL=/tmp/resnet50_deep_quant.onnx \
   ./quark/contrib/embedded_quant/test/run_coverage.sh --with-system-test

**Predefined timm system tests (resnet34 + vgg16, VINT8)**

.. code-block:: bash

   ./quark/contrib/embedded_quant/test/run_coverage.sh --timm-system-tests

With a custom output directory:

.. code-block:: bash

   TIMM_OUTPUT_DIR=/scratch/$USER/timm_tests \
   ./quark/contrib/embedded_quant/test/run_coverage.sh --timm-system-tests

**Disk quota issues (HuggingFace cache / tmp)**

If your home directory or ``/tmp`` runs out of space when downloading timm
models, redirect the HuggingFace cache and temp directory to a scratch
partition:

.. code-block:: bash

   SCRATCH_DIR=/scratch/$USER \
   TIMM_OUTPUT_DIR=/scratch/$USER/timm_tests \
   ./quark/contrib/embedded_quant/test/run_coverage.sh --timm-system-tests

Architecture
------------

.. code-block:: text

   quark/contrib/embedded_quant/
   ├── algorithms/
   │   └── deep_quantization/
   │       ├── deep_q_model_quantizer.py        # DeepQModelQuantizer
   │       ├── deep_quantization_algo_config.py # DeepQuantizationAlgoConfig
   │       └── __init__.py
   ├── quantization/
   │   └── embedded_model_quantizer.py           # EmbeddedModelQuantizer
   ├── utils/
   │   ├── generate_qconfig.py                  # QConfig generation helpers
   │   ├── equivalence.py                       # ONNX ↔ Iriz equivalence check
   │   └── __init__.py
   ├── test/
   │   ├── run_coverage.sh                      # Test runner + coverage
   │   └── ...
   └── docs/
       ├── index.rst
       └── deep_quantization.rst                # This file

Key Classes
~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Class
     - Module
     - Role
   * - ``EmbeddedModelQuantizer``
     - ``quantization``
     - Wraps Quark ``ModelQuantizer`` for VINT8 / MX6 quantization
   * - ``DeepQModelQuantizer``
     - ``algorithms.deep_quantization``
     - Applies Iriz Deep Quantization to a Quark-quantized model
   * - ``DeepQuantizationAlgoConfig``
     - ``algorithms.deep_quantization``
     - Configuration dataclass for the Deep Quantization loop
   * - ``TimmCalibrationDataReader``
     - ``examples.contrib.embedded_quant.networks``
     - Calibration reader backed by timm preprocessing (real or synthetic)

Calibration Data Readers
~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Class
     - When to use
   * - ``TimmCalibrationDataReader``
     - When ``--model_name`` is provided. Handles real images and synthetic
       data. Resolves image size automatically from the timm model config.
   * - ``LimitedImageDataReader``
     - When a calibration image folder is provided without a timm model
       name. Wraps ``ImageDataReader`` and limits the number of samples.

Notes
-----

- ``--vint8_quant`` and ``--mx6_quant`` are **mutually exclusive**. If
  neither is set, Quark quantization is skipped and the input model is
  assumed to be already quantized.
- When ``--model_name`` is provided, it takes **priority** over
  ``--input_model_path`` and ``--calib_data_path``.
- Deep Quantization supports MX6 as well as VINT8 and mixed MX6/BF16.
- The ONNX ↔ Iriz equivalence check is automatically skipped for MX6
  models.
- The timm model is downloaded from HuggingFace Hub on first use and
  cached locally. Set ``SCRATCH_DIR`` to redirect the cache if your home
  quota is limited.

License
-------

Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

SPDX-License-Identifier: MIT
