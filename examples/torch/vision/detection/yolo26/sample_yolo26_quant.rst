.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

YOLO26 FX Graph Quantization
============================

This example quantizes the `Ultralytics YOLO26 <https://docs.ultralytics.com/models/yolo26/>`_ object detection model with Quark FX graph mode, using PTQ (Post-Training Quantization) and QAT (Quantization-Aware Training), and exports a batch-size-1 quantized ONNX model.

Highlight Overview
------------------

- **Quantization schema**: INT8, symmetric, per-tensor, power-of-2 scale for weight, bias, and activation.
- **NPU-oriented export**: ``quantizer.freeze()`` applies the AMD NPU hardware constraints of Quark FX graph mode before export, and the exported ONNX model has batch size 1. In ONNX Runtime, the COCO mAP of the exported model is within 0.0001 of the frozen PyTorch model.
- **No third-party source changes**: The quantization scope is set by a small wrapper module in the example script. The Ultralytics package is used as installed.

Preparation
-----------

1. Install PyTorch and torchvision for your accelerator, then install the example requirements:

   .. code-block:: shell

       pip install -r requirements.txt

   .. note::

       Ultralytics is licensed under `AGPL-3.0 <https://github.com/ultralytics/ultralytics/blob/main/LICENSE>`_. Review its license terms before you use it.

2. The ``yolo26s.pt`` weights are downloaded automatically from the Ultralytics GitHub releases on the first run. You can also pass a local file with ``--weights``.

3. Download the `COCO 2017 dataset <https://cocodataset.org/#download>`_ (`annotations <http://images.cocodataset.org/annotations/annotations_trainval2017.zip>`_, `train2017 <http://images.cocodataset.org/zips/train2017.zip>`_, `val2017 <http://images.cocodataset.org/zips/val2017.zip>`_) and unzip all archives into one directory:

   .. parsed-literal::

       COCO_dataset
       ├── annotations
       │      ├─ instances_train2017.json
       │      └─ instances_val2017.json
       ├── train2017
       │      ├─ 000000000009.jpg
       │      └─ ...
       └── val2017
              └─ ...

   train2017 is used for calibration and QAT, and val2017 for evaluation. If ``train2017`` and ``val2017`` are under ``images/`` instead, as in the layout of the previous YOLO-NAS example, the script also finds them there.

Quick Start
-----------

.. code-block:: shell

    # PTQ
    python yolo26_pow2_int_quant.py --data_dir {DATA_PATH}/COCO_dataset

    # PTQ followed by QAT
    python yolo26_pow2_int_quant.py --data_dir {DATA_PATH}/COCO_dataset --qat

The script evaluates the float model, the PTQ model, the QAT model (with ``--qat``), and the frozen model on COCO val2017, then exports ``quant_result/quark_model.onnx``. Add ``--model_export onnx torch_save`` to also save the frozen model as a ``torch.export`` program (see section 4).

How the Example Works
---------------------

1. Quantization scope
^^^^^^^^^^^^^^^^^^^^^

YOLO26 has an NMS-free one-to-one detection head. In inference mode, the head decodes the box offsets into pixel-space boxes and concatenates them with the 0..1 class scores. One INT8 per-tensor scale cannot represent both ranges, so all class scores would be rounded to zero.

The example therefore wraps the model in ``YOLO26RawHead``. It runs the backbone and neck, then returns the raw box and class outputs of the one-to-one head:

.. code-block:: python

    class YOLO26RawHead(torch.nn.Module):
        def forward(self, x):
            ...
            head = self.layers[-1]
            preds = head.forward_head([x if j == -1 else y[j] for j in head.f], **head.one2one)
            return preds["boxes"], preds["scores"]

Only this graph is quantized. Box decoding, sigmoid, and top-k selection run outside the graph in float with the Ultralytics head methods (``decode_bboxes`` and ``postprocess``), so no ``QuantStub`` or other source edits are needed.

2. FX graph and PTQ
^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from quark.common.utils.import_utils import export_for_training
    from quark.torch import ModelQuantizer

    example_input = torch.rand(args.batch_size, 3, 640, 640, device=device)
    graph_model = export_for_training(model, (example_input,)).module()

    int8_pow2_spec = QTensorConfig(dtype=Dtype.int8,
                                   qscheme=QSchemeType.per_tensor,
                                   observer_cls=PerTensorPowOf2MinMSEObserver,
                                   symmetric=True,
                                   scale_type=ScaleType.float,
                                   round_method=RoundType.half_even,
                                   is_dynamic=False)
    layer_config = QLayerConfig(weight=int8_pow2_spec, input_tensors=int8_pow2_spec,
                                output_tensors=int8_pow2_spec, bias=int8_pow2_spec)
    quant_config = QConfig(global_quant_config=layer_config, quant_mode=QuantizationMode.fx_graph_mode)
    quantizer = ModelQuantizer(quant_config)
    quantized_model = quantizer.quantize_model(graph_model, calib_data)

- The graph is exported with a static batch size. The last incomplete validation batch is zero-padded.
- Calibration uses 256 random train2017 images. The MSE observer gives clearly higher PTQ accuracy than the MinMax observer for this model.
- For the AMD NPU, Quark FX graph mode always rewrites each ``SiLU`` as ``x * sigmoid(x)`` and then replaces every ``sigmoid`` with ``hardsigmoid`` before quantization, so each SiLU is computed as ``x * hardsigmoid(x)``, which equals ``hardswish(x)``. YOLO26s was trained with SiLU and has 87 SiLU activations in the quantized graph. On COCO val2017, this replacement alone, without INT8 quantization, lowers the accuracy from 0.4771 to 0.3528 mAP@0.50:0.95, and INT8 PTQ alone, with the replacement disabled in Quark, gives 0.3756. PTQ as run by the example has both and gives 0.2782. QAT lets the model adapt to both.

3. QAT
^^^^^^

QAT fine-tunes the fake-quantized graph with the Ultralytics one-to-one detection loss (``v8DetectionLoss`` with YOLO26's one-to-one assignment) on train2017 images, with letterbox resizing and random horizontal flips:

- AdamW, learning rate 1e-5 with cosine decay, batch size 16, one epoch over train2017 (``--qat_epochs``).
- The PTQ scales are kept fixed and only the weights and biases are trained. ``GraphModule.train()`` re-enables the observers, so the example disables them again; running the MSE scale search on every training step is very slow.

.. code-block:: python

    quantized_model.train()
    for m in quantized_model.modules():
        if isinstance(m, FakeQuantizeBase):
            m.disable_observer()
    ...
    boxes, scores = quantized_model(imgs)
    loss, items = criterion.loss({"boxes": boxes, "scores": scores, "feats": feats}, targets)
    loss.sum().backward()

4. Freeze and export
^^^^^^^^^^^^^^^^^^^^

``quantizer.freeze()`` applies the AMD NPU hardware constraints of Quark FX graph mode (for example, the inputs and the output of each ``Concat`` get the same scale), so the accuracy may change slightly. The Quark ONNX documentation states that AMD ``NPU_CNN`` platforms accept only batch size 1, so the example exports a batch-1 graph, quantizes it without calibration, loads the trained weights and scales into it, and then exports it:

.. code-block:: python

    graph_model = export_for_training(model, (torch.rand(1, 3, 640, 640, device=device),)).module()
    quantizer = ModelQuantizer(quant_config)
    quantized_model = quantizer.quantize_model(graph_model, [])
    quantized_model.load_state_dict(state_dict)
    frozen_model = quantizer.freeze(quantized_model.eval())
    export_onnx(model=frozen_model, output_dir=args.export_dir, input_args=example_input)

The ONNX model takes a ``[1, 3, 640, 640]`` RGB image in the 0..1 range and returns the raw box output ``[1, 4, 8400]`` and class logits ``[1, 80, 8400]``. Decode them as in the ``evaluate`` function of the script.

With ``--model_export torch_save``, the example also calls ``save_params`` to save the frozen batch-1 model to ``quant_result/yolo26s_quantized.pth``. The file uses Quark custom operators, so load it with Quark instead of calling ``torch.export.load`` directly:

.. code-block:: python

    from quark.torch.quantization.api import load_params

    model = load_params(pth_path="quant_result/yolo26s_quantized.pth", quant_mode=QuantizationMode.fx_graph_mode)

On a COCO val2017 test image, the reloaded model returned the same outputs as the ONNX model in ONNX Runtime.

Quantization Result
-------------------

COCO val2017 (5000 images), YOLO26s, input size 640:

.. list-table::
   :header-rows: 1

   * - Model
     - mAP@0.50
     - mAP@0.50:0.95
   * - FP32
     - 0.6431
     - 0.4771
   * - PTQ
     - 0.4571
     - 0.2782
   * - PTQ, frozen
     - 0.4596
     - 0.2770
   * - QAT
     - 0.5826
     - 0.4021
   * - QAT, frozen
     - 0.5815
     - 0.3971

.. note::

    Measured with the Quick Start commands (default arguments) on one AMD Instinct MI300X GPU with Python 3.13, PyTorch 2.13.0 (ROCm 7.2), and Ultralytics 8.4.183. The QAT rows are the mean of three runs, which differed by at most 0.0024 mAP@0.50:0.95. As a check of the evaluation code, the predictions of the Ultralytics validator for the same one-to-one head (``model.val(nms=False)``), scored with ``pycocotools``, give 0.4773 mAP@0.50:0.95, and Ultralytics publishes 47.8 for YOLO26s end-to-end. A PTQ run took about 25 minutes, and a run with QAT took 43 to 86 minutes. The MSE observer searches the scales on the CPU, so the run time also depends on the CPU load of the host. The exported batch-1 ONNX model, run with the ONNX Runtime CPU execution provider, gives 0.5838 mAP@0.50 and 0.3975 mAP@0.50:0.95; the frozen PyTorch model of the same run gives 0.5837 and 0.3974. Compilation and execution on an AMD NPU were not tested.
