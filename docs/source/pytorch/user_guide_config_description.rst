.. Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.

Configuring PyTorch Quantization
================================

This topic describes the steps on how to set the quantization configuration in AMD Quark for PyTorch.

.. note::

   The configuration objects described here (``QTensorConfig``, ``QLayerConfig``,
   ``QConfig``) are model-agnostic and apply to diffusion model submodules
   (UNet, transformer) exactly as they do to LLMs.  For diffusion-specific
   examples and calibration, see
   :doc:`Quantizing Diffusion Models with Quark <example_quark_torch_diffusers>`.

Configuration of quantization in ``AMD Quark for PyTorch`` is set using Python ``dataclass`` because it is rigorous and helps you avoid typos. The class ``Config`` in ``quark.torch.quantization.config.config`` is provided for configuration. There are several steps to set up the configuration:

- **Step 1**: Configure :py:class:`.QTensorConfig` for ``torch.Tensors``. Specify attributes such as ``dtype``, ``observer_cls``, etc.
- **Step 2**: Establish ``QLayerConfig`` for ``nn.Module``. Define the ``QTensorConfig`` of ``input_tensors``, ``output_tensors``, ``weight``, and ``bias``.
- **Step 3** [Optional]: Set ``AlgoConfig`` for the model.
- **Step 4**: Set up the overall ``Config`` for the model. This includes:


.. toctree::
  :hidden:
  :caption: Calibration Methods
  :maxdepth: 1

  Calibration Methods <calibration_methods>
  Calibration Datasets <calibration_datasets>
  Quantization Strategies <quantization_strategies>
  Quantization Schemes <quantization_schemes>
  Quantization Symmetry <quantization_symmetry>

Step 1: Configuring ``QTensorConfig`` for torch.Tensors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The class :py:class:`.QTensorConfig` aims to describe the quantization specification for each tensor, including dtype, observer_cls, qscheme, is_dynamic, symmetric, etc. For example:

.. code-block:: python

   from quark.torch.quantization.config.config import QTensorConfig, Int8PerTensorSpec
   from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType, RoundType
   from quark.torch.quantization.observer.observer import PlaceholderObserver, PerTensorMinMaxObserver, PerGroupMinMaxObserver

   BFLOAT16_SPEC = QTensorConfig(dtype=Dtype.bfloat16, observer_cls=PlaceholderObserver)

   FP8_PER_TENSOR_SPEC = QTensorConfig(dtype=Dtype.fp8_e4m3,
                                       qscheme=QSchemeType.per_tensor,
                                       observer_cls=PerTensorMinMaxObserver,
                                       is_dynamic=False)

   # The helper classes such as Int8PerTensorSpec take scale_type and round_method as strings.
   INT8_PER_TENSOR_SPEC = Int8PerTensorSpec(observer_method="min_max",
                                           symmetric=True,
                                           scale_type="float",
                                           round_method="half_even",
                                           is_dynamic=False).to_quantization_spec()

   UINT4_PER_GROUP_ASYM_SPEC = QTensorConfig(dtype=Dtype.uint4,
                                             observer_cls=PerGroupMinMaxObserver,
                                             symmetric=False,
                                             scale_type=ScaleType.float,
                                             round_method=RoundType.half_even,
                                             qscheme=QSchemeType.per_group,
                                             ch_axis=1,
                                             is_dynamic=False,
                                             group_size=128)

Details about each parameters of :py:class:`.QTensorConfig` as well as of each utility classes (as :py:class:`.Int8PerTensorSpec` to define more easily the quantization spec) are available in :doc:`the API documentation <../autoapi/quark/torch/quantization/config/config/index>`.

Step 2: Establishing ``QLayerConfig`` for nn.Module
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The class :py:class:`.QLayerConfig` is used to describe the global, layer-type-wise, or layer-wise quantization information for each ``nn.Module``, such as ``nn.Linear``. For example:

.. code-block:: python

   from quark.torch.quantization.config.config import QLayerConfig

   W_FP8_A_FP8_PER_TENSOR_CONFIG = QLayerConfig(input_tensors=FP8_PER_TENSOR_SPEC,
                                                weight=FP8_PER_TENSOR_SPEC)

   W_INT8_A_INT8_PER_TENSOR_CONFIG = QLayerConfig(input_tensors=INT8_PER_TENSOR_SPEC,
                                                  weight=INT8_PER_TENSOR_SPEC)

   W_UINT4_PER_GROUP_CONFIG = QLayerConfig(weight=UINT4_PER_GROUP_ASYM_SPEC)

Details about each parameters of :py:class:`.QLayerConfig` are available in :doc:`the API documentation <../autoapi/quark/torch/quantization/config/config/index>`.

Step 3: [Optional] Setting ``AlgoConfig`` for the model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you want to use AMD Quark's advanced algorithms such as AWQ, you should set up the required configuration.

You should possess a thorough understanding of the methods and hyperparameters associated with the algorithms before configuring them. Algorithms only support certain ``QTensorConfig``. Ensure compatibility before running.

Here is the algorithms configuration of Llama2-7b as an example:

.. code-block:: python

   from quark.torch.quantization.config.config import AWQConfig, SmoothQuantConfig, GPTQConfig, RotationConfig, QronosConfig
   from quark.torch.algorithm.imatrix import ImatrixApplyConfig, ImatrixConfig

   ALGORITHM_CONFIG=AWQConfig(
     scaling_layers=[
       {'prev_op': 'input_layernorm', 'layers': ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'], 'inp': 'self_attn.q_proj', 'module2inspect': 'self_attn'},
       {'prev_op': 'self_attn.v_proj', 'layers': ['self_attn.o_proj'], 'inp': 'self_attn.o_proj'},
       {'prev_op': 'post_attention_layernorm', 'layers': ['mlp.gate_proj', 'mlp.up_proj'], 'inp': 'mlp.gate_proj', 'module2inspect': 'mlp', 'help': 'linear 1'},
       {'prev_op': 'mlp.up_proj', 'layers': ['mlp.down_proj'], 'inp': 'mlp.down_proj',  'help': 'linear 2'}],
     model_decoder_layers='model.layers')

   ALGORITHM_CONFIG=SmoothQuantConfig(
     alpha=0.5,
     scale_clamp_min=0.001,
     scaling_layers=[
       {'prev_op': 'input_layernorm', 'layers': ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'], 'inp': 'self_attn.q_proj', 'module2inspect': 'self_attn'},
       {'prev_op': 'self_attn.v_proj', 'layers': ['self_attn.o_proj'], 'inp': 'self_attn.o_proj'},
       {'prev_op': 'post_attention_layernorm', 'layers': ['mlp.gate_proj', 'mlp.up_proj'], 'inp': 'mlp.gate_proj', 'module2inspect': 'mlp', 'help': 'linear 1'},
       {'prev_op': 'mlp.up_proj', 'layers': ['mlp.down_proj'], 'inp': 'mlp.down_proj',   'help': 'linear 2'}],
     model_decoder_layers='model.layers')

   ALGORITHM_CONFIG = GPTQConfig(
       damp_percent=0.01,
       desc_act=True,
       static_groups=True,
       true_sequential=True,
       inside_layer_modules=['self_attn.k_proj', 'self_attn.v_proj', 'self_attn.q_proj', 'self_attn.o_proj', 'mlp.up_proj', 'mlp.gate_proj', 'mlp.down_proj'],
       model_decoder_layers='model.layers'
   )

   ALGORITHM_CONFIG = RotationConfig(
       model_decoder_layers="model.layers",
       scaling_layers = {
           "first_layer": [
               {"prev_modules": ["model.embed_tokens"],
                "norm_module": "model.layers.layer_id.input_layernorm",
                "next_modules": ["model.layers.layer_id.self_attn.q_proj", "model.layers.layer_id.self_attn.k_proj", "model.layers.layer_id.self_attn.v_proj"]},
               {"prev_modules": ["model.layers.layer_id.self_attn.o_proj"],
                "norm_module": "model.layers.layer_id.post_attention_layernorm",
                "next_modules": ["model.layers.layer_id.mlp.up_proj", "model.layers.layer_id.mlp.gate_proj"]}],
           "middle_layers": [
               {"prev_modules": ["model.layers.pre_layer_id.mlp.down_proj"],
                "norm_module": "model.layers.layer_id.input_layernorm",
                "next_modules": ["model.layers.layer_id.self_attn.q_proj", "model.layers.layer_id.self_attn.k_proj", "model.layers.layer_id.self_attn.v_proj"]},
               {"prev_modules": ["model.layers.layer_id.self_attn.o_proj"],
                "norm_module": "model.layers.layer_id.post_attention_layernorm",
                "next_modules": ["model.layers.layer_id.mlp.up_proj", "model.layers.layer_id.mlp.gate_proj"]}],
           "last_layer": [
               {"prev_modules": ["model.layers.layer_id.mlp.down_proj"],
                "norm_module": "model.norm",
                "next_modules": ["lm_head"]}]
       }
   )

   ALGORITHM_CONFIG = QronosConfig(
       inside_layer_modules=['self_attn.k_proj', 'self_attn.v_proj', 'self_attn.q_proj', 'self_attn.o_proj', 'mlp.up_proj', 'mlp.gate_proj', 'mlp.down_proj'],
       model_decoder_layers='model.layers',
       block_size=128,
       desc_act=True,
       static_groups=True,
       alpha=1e-3,
       beta=1e4
   )

   ALGORITHM_CONFIG = [
       ImatrixConfig(model_decoder_layers='model.layers', output_path='imatrix.safetensors'),
       ImatrixApplyConfig(imatrix_path='imatrix.safetensors'),
   ]

For AWQ, AMD Quark for PyTorch only supports ``AWQ`` with quantization data type as ``uint4/int4`` and ``per group``, running on ``Linux`` with the ``GPU mode`` for now. More details are available in the :py:class:`.AWQConfig` documentation.


For SmoothQuant, more details are available in the :py:class:`.SmoothQuantConfig` documentation. A high-level explanation about SmoothQuant is available in :doc:`Activation/weight smoothing (SmoothQuant) documentation <smoothquant>`.

For GPTQ, AMD Quark for PyTorch only supports ``GPTQ`` with quantization
data type as ``uint4/int4`` and ``per group``, or as one of the GGUF block formats (``gguf_*``, see :doc:`GGUF Exporting <export/quark_export_gguf>`), running on ``Linux`` with
the ``GPU mode`` for now. More details are available in the :py:class:`.GPTQConfig` documentation.

For Qronos, AMD Quark for PyTorch only supports ``Qronos`` with quantization data type as one of ``[int3, int4, uint4, mxfp4]``, and ``per group``, running on ``Linux`` with the ``GPU mode`` for now. More details are available in the :py:class:`.QronosConfig` documentation.

For imatrix, AMD Quark for PyTorch only supports ``imatrix_apply`` with quantization data type as ``int2/uint2``, ``int4/uint4``, ``int8/uint8`` and ``per group``, or as ``mxfp4`` or ``nvfp4``, and ``imatrix`` must run before it. It applies to a weight specification that keeps Quark's default observer, and ``direct_quantize_checkpoint()`` does not support it. A high-level explanation about imatrix is available in :doc:`imatrix documentation <imatrix>`.

Step 4: Setting up the overall ``QConfig`` for the model.
----------------------------------------------------------

In :py:class:`.quark.torch.quantization.config.config.QConfig`, you should set instances for all information of quantization (all instances are optional except ``global_quant_config``).

For example:

.. code-block:: python

   # Example 1: W_INT8_A_INT8_PER_TENSOR
   quant_config = QConfig(global_quant_config=W_INT8_A_INT8_PER_TENSOR_CONFIG)

   # Example 2: W_UINT4_PER_GROUP with advanced algorithm
   quant_config = QConfig(global_quant_config=W_UINT4_PER_GROUP_CONFIG, algo_config=ALGORITHM_CONFIG)
   EXCLUDE_LAYERS = ["lm_head"] # For language models
   quant_config = replace(quant_config, exclude=EXCLUDE_LAYERS)

   # Example 3: W_FP8_A_FP8_PER_TENSOR with KV_CACHE_FP8
   quant_config = QConfig(global_quant_config=W_FP8_A_FP8_PER_TENSOR_CONFIG)
   KV_CACHE_CFG = {
       "*v_proj":
       QLayerConfig(input_tensors=quant_config.global_quant_config.input_tensors,
                    weight=quant_config.global_quant_config.weight,
                    output_tensors=FP8_PER_TENSOR_SPEC),
       "*k_proj":
       QLayerConfig(input_tensors=quant_config.global_quant_config.input_tensors,
                    weight=quant_config.global_quant_config.weight,
                    output_tensors=FP8_PER_TENSOR_SPEC),
   }
   quant_config = replace(quant_config, layer_quant_config=KV_CACHE_CFG)

More details are available in the :py:class:`.quark.torch.quantization.config.config.QConfig` documentation.

Optional subpixel convolution conversion in FX mode
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``enable_subpixel_conv=True`` to have Quark replace supported nearest-neighbor
x2 upsampling followed by a 3x3 convolution during FX preparation. The default is
``False``. The model's Python source does not need to change:

.. code-block:: python

   from quark.torch.quantization.config.config import QConfig
   from quark.torch.quantization.config.type import QuantizationMode

   quant_config = QConfig(
       global_quant_config=W_INT8_A_INT8_PER_TENSOR_CONFIG,
       quant_mode=QuantizationMode.fx_graph_mode,
       enable_subpixel_conv=True,
   )

Keep the existing model export, calibration, training and ONNX export calls.
Both ``ModelQuantizer`` in FX mode and ``FxGraphQuantizer`` apply the conversion
before fake-quant insertion and calibration. The replacement is a 2x2 convolution
with four times the output channels, ``PixelShuffle(2)``, and a one-pixel crop on
every side. Initial float outputs agree up to floating-point rounding. Subsequent
QAT trains the new parameters, so trained weights need not map back to a 3x3
convolution. Create the optimizer **after** quantization preparation, and prepare
the same converted architecture before loading its QAT checkpoint.

Supported patterns have static rank-four NCHW shapes, an exact x2 nearest resize,
and a 3x3 convolution with stride/dilation one. The convolution may use groups,
including depthwise groups, and may omit bias. Padding is either implicit zero
padding of one pixel, or an explicit one-pixel zero/replicate pad between resize
and convolution. Replicate padding is moved to the low-resolution input. Parameter
device, dtype and trainability are retained on CPU and CUDA/ROCm. Supported dtypes
are float16, bfloat16, float32 and float64; overflowing merged weights are skipped.

If the convolution output feeds only an element-wise activation with scalar
arguments (ReLU, ReLU6/``hardtanh``, clamp, LeakyReLU, sigmoid, hardsigmoid,
hardswish, SiLU or GELU), the activation stays directly after the 2x2
convolution and the pixel shuffle and crop follow it, so a convolution +
activation pattern that Quark quantizes together (for example ReLU) is kept.
Other activations are quantized as without the rewrite. Pixel shuffle and crop
only move values: the output quantizer of the convolution (or activation) is
moved to the end of the crop, as for other shape operations, so it is
calibrated on the cropped tensor and following operations share it. The
activation quantizers therefore match the model without the rewrite. Other
activations such as ``PReLU`` (per-channel slope) stay after the crop.

Convolutions immediately followed by ``BatchNorm`` are left unchanged so the
existing Conv-BN fusion, running statistics updates and freezing behavior are
preserved during QAT. The combined Resize-Conv-BN pattern is not currently
optimized by this option. Moving BN across pixel shuffle or folding it before
training would require a separate rewrite that preserves BN training semantics.

Dynamic sizes, unsupported padding, reused upsample/pad outputs and shared or
aliased parameters are left unchanged with a logged reason. ``QConfig.exclude``
module-name patterns and explicit non-quantized scopes are respected. The option
is specific to the PyTorch FX pipeline; it does not configure ONNX PTQ. Enable it
only for deployment targets that support the resulting convolution groups,
``DepthToSpace`` and crop, and validate accuracy and latency on that target.
