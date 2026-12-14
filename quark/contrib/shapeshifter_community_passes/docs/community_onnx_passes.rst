..  Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

Community ONNX Passes
=====================

Community-contributed ONNX passes operate on ONNX graph models
(``onnx.ModelProto``) and use the ``onnx_`` pass-name prefix, exactly like core
ONNX passes. For the implementation contract, naming conventions, and worked
examples, see :doc:`ONNX Model Passes </quark_shapeshifter_onnx_passes>` and
:doc:`Adding New Passes </quark_shapeshifter>`.

When you contribute a pass, document it here with its pass name, configuration
parameters, and behavior, matching the style of the core ONNX pass reference.

Preprocessing Passes
^^^^^^^^^^^^^^^^^^^^

**Operator Conversion**

*  **onnx_convert_upsample_conv_to_subpixel_conv**:

   -  **convert_upsample_conv_to_subpixel_conv**: (bool). Replace a nearest-neighbor ×2 Resize followed by a 3×3 Conv (stride 1, padding 1, dilation 1, group 1) with an equivalent sub-pixel convolution: a 2×2 Conv with padding 1 and four times the output channels, a DepthToSpace (``blocksize`` 2, ``CRD`` mode) and a Slice that crops one pixel on each side of H and W. After the nearest ×2 Resize every 3×3 window reads only 2×2 distinct input pixels, so the taps that read the same pixel are summed into one 2×2 tap and the bias is repeated four times. The output is unchanged, the Conv runs at the input resolution with about 55% fewer multiply-accumulate operations and the 2H×2W intermediate tensor is no longer produced. This pattern is common in decoder and segmentation networks. If the Conv output feeds only an element-wise activation (``Relu``, ``LeakyRelu``, ``Clip``, ``Sigmoid``, ``HardSigmoid``, ``HardSwish``, ``Tanh``, ``Elu``, ``Selu``, ``Celu``, ``Softplus`` or ``Gelu``), the activation is moved between the 2×2 Conv and the DepthToSpace, so a Conv + activation pattern that the quantizer fuses (for example Conv + Relu or Conv + LeakyRelu) is kept, and other activations are quantized as in the original model; this is exact because these activations act on each value independently. PRelu (per-channel slope) is not moved, so a Conv + PRelu pattern is not kept. An inference BatchNormalization that is the only consumer of the Conv is folded into the Conv weights and bias first (its statistics must be constants); left after the Slice it could no longer be folded by the quantizer, and the activation that follows it is then kept next to the 2×2 Conv as above. The pass works on float models only, so run it in ``preprocess_passes`` before quantization; Resize/Conv pairs already in Q/DQ form are skipped. A Resize is converted only when it is an exact ×2 pixel repeat on H and W of a 4D tensor (``scales`` or ``sizes``, and opset 18 ``axes``, with ``coordinate_transformation_mode`` and ``nearest_mode`` evaluated per the ONNX specification), feeds a single Conv and is not a graph output; the model needs opset 11 or later. The Conv weight, bias and the Resize ``scales``/``sizes`` must be initializers or Constant nodes that are not also listed as graph inputs, because a graph input can be overridden at run time; run ``onnx_remove_input_init`` first on models that list their initializers as graph inputs. Only the main graph is rewritten: nodes inside If, Loop and Scan bodies are left unchanged, and a Resize whose output is also read inside such a body is skipped. The number of skipped Resize nodes is logged; set ``QUARK_LOG_LEVEL=debug`` to see the reason for each. For QAT, apply the same rewrite to the PyTorch model instead: in FX graph mode set ``QConfig(enable_subpixel_conv=True)``, or rewrite the module by hand (``Conv2d`` 2×2 with padding 1, ``PixelShuffle(2)`` and a one-pixel crop) and compute the merged weights with ``subpixel_weights`` in this pass module.
