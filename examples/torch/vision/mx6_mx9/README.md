## MX6/MX9 quantization and packed export

This example shows how to quantize models with the two-level MX6 and MX9 data types (see [Two-level quantization](/docs/source/pytorch/adv_two_level.rst)), export them with packed `torch.uint8` weights, reload the exported model and check that its accuracy is unchanged.

Two models are covered:

* **ResNet18 on ImageNet** (`quantize_resnet18_mx.py` in this folder): weight-only MX6/MX9 PTQ, optional knowledge-distillation QAT (KD-QAT), export, reload and top-1/top-5 accuracy.
* **LLMs** (`examples/torch/language_modeling/llm_ptq/quantize_quark.py`): MX6/MX9 PTQ of a Hugging Face model, `real_quantized` safetensors export, reload and wikitext perplexity.

### Packed layout

With `export_weight_format="real_quantized"`, every block of 16 weights along the last dimension of an `nn.Linear` weight is stored as:

| Data type | Bytes per 16 values | Packed weight shape for `[out, in]` |
|-----------|---------------------|-------------------------------------|
| MX6       | 12                  | `[out, in / 16 * 12]`               |
| MX9       | 18                  | `[out, in / 16 * 18]`               |

The shared block exponent and the subblock shifts are stored inside these bytes, so no separate scale tensor is saved, and unpacking restores exactly the frozen quantized weights. `in` must be a multiple of 16.

### ResNet18 on ImageNet

The script only needs Quark and a `torchvision` build matching the installed PyTorch. The ImageNet root passed with `--data_dir` must contain `val/` (and `train/` when `--qat` is used) in the `torchvision.datasets.ImageFolder` layout. The torchvision `IMAGENET1K_V1` checkpoint is downloaded unless a local checkpoint is given with `--pretrained`.

PTQ, then export, reload and evaluate again:

```bash
python quantize_resnet18_mx.py --data_dir /path/to/imagenet --quant_scheme mx6 \
    --export_dir ./resnet18_mx6 --output_json ./resnet18_mx6.json
```

PTQ followed by KD-QAT (2000 steps of batch 128, the BN-folded FP32 model is the teacher), then export and reload:

```bash
python quantize_resnet18_mx.py --data_dir /path/to/imagenet --quant_scheme mx9 --qat \
    --export_dir ./resnet18_mx9_qat --output_json ./resnet18_mx9_qat.json
```

For quick testing, evaluate on a subset of the validation set with `--eval_samples 5000`. Use `--quant_scheme mx9` or `mx6` to switch the data type.

The script folds the batch normalization layers into the convolutions, then quantizes the weights of every `nn.Conv2d` (blocks along the input channels) and of the classifier `fc`. With `--export_dir`, the model is frozen, `fc` is converted to `QParamsLinear` with packed `torch.uint8` weights, and the `state_dict` is saved to `<export_dir>/resnet18_<scheme>.pth`. A new quantized model is then built from randomly initialized weights, the checkpoint is loaded with `strict=True`, and evaluated again. The script also records in `--output_json` whether the reloaded `state_dict` and the dequantized `fc` weight are bit-exact with the exported model (`state_dict_bit_exact`, `fc_dequantized_bit_exact`), together with all metrics.

> **Note:** Quark only provides a packed export path for `nn.Linear` (`QParamsLinear`). The convolution weights are therefore saved as their frozen MX6/MX9 fake-quantized values in floating point, not as packed bytes.

#### Results

Full ImageNet-1k validation set (50k images), torchvision ResNet18 `IMAGENET1K_V1` checkpoint, block size 16:

| Model                      | Top-1  | Top-5  |
|----------------------------|--------|--------|
| FP32                       | 69.760 | 89.082 |
| MX9 PTQ                    | 69.786 | 89.112 |
| MX9 KD-QAT                 | 69.708 | 89.022 |
| MX6 PTQ                    | 69.290 | 88.794 |
| MX6 KD-QAT                 | 69.406 | 88.956 |

Packing is lossless with respect to the frozen quantized model: the reloaded weights are bit-exact, so in every run the accuracy after export and reload is identical to the accuracy before export. Measured on an AMD Instinct MI300X with PyTorch 2.10.0+rocm7.0 and torchvision 0.25.0; KD-QAT uses the default `--qat_steps 2000 --train_batch_size 128 --lr 1e-5 --seed 0`.

### LLMs

The LLM PTQ example supports `--quant_scheme mx6` and `--quant_scheme mx9`, which quantize the weights and the inputs of the linear layers. From `examples/torch/language_modeling/llm_ptq`, quantize, export packed weights and evaluate perplexity:

```bash
python quantize_quark.py --model_dir facebook/opt-125m --quant_scheme mx6 --exclude_layers lm_head \
    --num_calib_data 16 --seq_len 512 \
    --model_export hf_format --export_weight_format real_quantized --output_dir ./opt-125m-mx6
```

Reload the exported model and evaluate it again:

```bash
python quantize_quark.py --model_dir facebook/opt-125m --model_reload --import_model_dir ./opt-125m-mx6 --seq_len 512
```

Wikitext perplexity of `facebook/opt-125m` with `--seq_len 512`:

| Model | Exported | Reloaded |
|-------|----------|----------|
| FP32  | 27.654   | -        |
| MX9   | 27.689   | 27.689   |
| MX6   | 28.441   | 28.441   |

From Python, the same flow is:

```python
from quark.torch import LLMTemplate, ModelQuantizer, export_safetensors, import_model_from_safetensors

quant_config = LLMTemplate.get(model.config.model_type).get_config(scheme="mx6", exclude_layers=["lm_head"])
quantizer = ModelQuantizer(quant_config)
model = quantizer.quantize_model(model, calib_dataloader)
model = quantizer.freeze(model)
export_safetensors(model, output_dir, weight_format="real_quantized", pack_method="reorder")

reloaded = import_model_from_safetensors(original_model, model_dir=output_dir, multi_device=False)
```

### Tests

`test/test_for_torch/test_mx6_mx9_end_to_end.py` runs both flows:

```bash
# opt-125m: MX6/MX9, weight-only and weight + input, export, reload and perplexity checks.
pytest test/test_for_torch/test_mx6_mx9_end_to_end.py -k llm

# ResNet18 on 5000 ImageNet validation images, PTQ + export + reload.
QUARK_TEST_WITH_SLOW=1 QUARK_IMAGENET_DIR=/path/to/imagenet \
    pytest test/test_for_torch/test_mx6_mx9_end_to_end.py -k resnet
```

Set `QUARK_RESNET18_CHECKPOINT=/path/to/resnet18-f37072fd.pth` to avoid downloading the torchvision checkpoint.

<!--
## License
Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
