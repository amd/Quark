---
name: quark-torch-qat-qad
description: >
  Implements quantization-aware training (QAT) and quantization-aware distillation
  (QAD) for PyTorch / Hugging Face models with the modern AMD Quark training API,
  `quark.torch.training` (`QATTrainer`, `QADTrainer`, `QADLoss`). Use whenever the
  user asks to fine-tune a quantized model, run QAT or QAD, distill a full-precision
  teacher into a quantized student, train quantization scales (LSQ, TQT, EfficientQAT,
  LLM-QAT, learned scale / zero point), or implement a QAT / QAD / KD / low-bit
  fine-tuning paper with Quark. Always route paper implementations here instead of
  writing a manual training loop or using the legacy
  `quark.torch.algorithm.qad_trainer.QADTrainer`. Does not handle ONNX models or PTQ.
---

# Quark Torch QAT / QAD

## Purpose

Implement quantization-aware training or distillation of a PyTorch / Hugging Face
model on top of `quark.torch.training`. This is the supported training interface:
express every QAT / QAD method (including papers) by composing it, and extend it
through its documented extension points, not by replacing it.

## Default API (hard rules)

1. **Train with `QATTrainer` or `QADTrainer`.** Both subclass the Hugging Face
   `Trainer`, so `TrainingArguments`, callbacks, `optimizers`, `compute_metrics`,
   gradient accumulation, FSDP / DDP and checkpointing all work unchanged. Never
   write a manual `for batch in loader: loss.backward()` loop.
2. **Distillation losses are `QADLoss` subclasses.** Use the built-ins (`KDLoss`,
   `KLDivergenceLoss`, `JSDLoss`, `HiddenStateLoss`, `AttentionLoss`,
   `CompletionMaskedLoss`, `OnPolicyLoss`, combined with `SumLoss`) or subclass
   `QADLoss` and implement `__call__(student_outputs, teacher_outputs, inputs)`.
   Never fork `QADTrainer.compute_loss`.
3. **The trainer does not quantize.** Quantize first with
   `ModelQuantizer(quant_config).quantize_model(model, calib_loader)`, train, then
   `ModelQuantizer.freeze(trainer.model)` and export. Do not call `freeze` before
   training: frozen weight quantizers stop fake-quantizing the weights in forward.
4. **Never use** `quark.torch.algorithm.qad_trainer.QADTrainer` or `QADSFTTrainer`
   (legacy; they expect `model.teacher` and are being removed), even if an older
   example in the repository does. Only the loss kernels in
   `quark.torch.algorithm.qad_trainer.losses` remain relevant, behind the
   `quark.torch.training` losses.
5. **Quantizer-level training features are config, not code.** Use `QTensorConfig`
   options and observers (`clipped_ste=True`, `LSQObserver`, `TQTObserver`,
   `LearnedAffineObserver` for a learned scale / zero point) rather than
   reimplementing a straight-through estimator or a learnable scale in the training
   script. If a paper needs a quantizer behavior Quark does not expose (for example
   learned rounding), see [When the API does not fit](#when-the-api-does-not-fit).
6. **Datasets come from `quark.torch.datasets`** (`PackedDataset`, `MixtureDataset`,
   `tasks`) unless the user supplies their own dataset.

If the request cannot be expressed with these pieces, do not fall back to a
hand-written loop, a forked trainer or the legacy trainer. Follow
[When the API does not fit](#when-the-api-does-not-fit).

## When the API does not fit

A method the API cannot express is a gap in the API. It is reported as an issue so
that the API can be extended, and it is not worked around.

1. **Try every extension point that could apply**, with the smallest code that
   exercises it, and record why each one fails (run it, or read the installed
   source):
   - a `QADLoss` subclass (it receives the full student and teacher outputs and the
     batch, and `model_kwargs` adds forward arguments);
   - `compute_loss_func` on `QATTrainer`;
   - a `TrainerCallback` (staged training, schedules, updating the teacher);
   - `optimizers=` or `optimizer_cls_and_kwargs=` (parameter groups, optimizers);
   - `requires_grad_` before the trainer is built (what is trained);
   - the quantizer config (`QTensorConfig`, `QATSpec`, observers).

   A name missing from `quark.torch.training.__all__` is not a gap: a `QADLoss`
   subclass covers it.
2. **If it still does not fit, stop.** Do not write a manual training loop, fork
   `compute_loss`, subclass the trainer to replace its step, or use the legacy
   trainer, not even as a prototype.
3. **Write an issue draft** to `qat_qad_api_gap.md` in the working directory with the
   template in [`references/api-gap-issue.md`](references/api-gap-issue.md): what is
   needed, what was tried at each extension point, a minimal reproduction with the
   installed `amd-quark` version, and the smallest API extension that would help.
4. **The user files it.** Show the draft and ask the user to file it in the Quark
   issue tracker (the reference names it). Do not file it or contact anyone
   yourself.
5. **Implement the part that fits.** Everything the API does express is still built
   on it. Say plainly which part of the request is not implemented and is waiting on
   the issue.

## Reference documentation

The API is documented in the docstrings of the installed package, and this skill
does not repeat them. Read the relevant ones before writing code:

```bash
python -c "import quark.torch.training as t; help(t.QATTrainer); help(t.QADTrainer)"
python -c "import quark.torch.training.losses as m; help(m)"
python -c "import quark.torch.quantization.observer as o; help(o.LearnedAffineObserver); help(o.get_learnable_qparams)"
python -c "import quark.torch.quantization.config.config as c; help(c.QATSpec); help(c.QTensorConfig)"
python -c "import quark.torch.datasets as d; help(d)"
```

The same text is rendered in the Quark documentation under "PyTorch APIs".

## Prerequisites

- Python 3.11 to 3.14, accelerator-matched PyTorch, `amd-quark`, `transformers`,
  `accelerate`, and `datasets`.
- `quark.torch.training.QATTrainer` / `QADTrainer` are placeholders that raise on
  use when `transformers` is not installed.

Verify the installed API before writing code (the skill is read from a checkout that
may be older or newer than the install):

```bash
python -c "import quark.torch.training as t; print(t.__all__)"
python -c "import quark.torch.quantization.observer as o; print(o.__all__)"
```

If `quark.torch.training` is missing, the installed `amd-quark` predates the API:
ask the user to upgrade it and stop; do not substitute another trainer. Use only the
names that `__all__` lists: a loss that is not exported is not part of the installed
API, so write it as a `QADLoss` subclass.

## Inputs

- Model: Hugging Face repo ID or local directory (a `.onnx` model is out of scope).
- Intent: QAT (the model's own loss) or QAD (distill from a teacher), and the paper
  or method to reproduce, if any.
- Quantization scheme (dtype, granularity, symmetric, group size), or "same as the
  PTQ recipe".
- Data, budget (steps / epochs, GPUs), output directory.

## Workflow

Follow these steps in order. Show concrete code and commands, and wait for the user
before any expensive step (model download, training launch).

### Step 1 - Pick the trainer and loss

| Intent | Trainer | Loss |
|---|---|---|
| Fine-tune quantized model on labels (LLM-QAT-style data, EfficientQAT, LSQ) | `QATTrainer` | the model's own loss, or `compute_loss_func=` |
| Distill FP teacher into quantized student | `QADTrainer(teacher_model=..., loss_fn=...)` | `KDLoss.KL` (default), `KDLoss.JSD`, `KDLoss.KL_BATCHMEAN` |
| Distill plus the label loss | `QADTrainer(..., kd_alpha=0.5)` | a `KDLoss`, mixed with the model loss by `kd_alpha` |
| Hidden-state, attention, completion-only or on-policy distillation | `QADTrainer(loss_fn=SumLoss(...))` | `HiddenStateLoss`, `AttentionLoss`, `CompletionMaskedLoss`, `OnPolicyLoss` |
| Anything else in a paper (weighted KD, regularizers) | `QADTrainer` | a `QADLoss` subclass, see [`references/paper-implementation.md`](references/paper-implementation.md) |

### Step 2 - Quantize and configure the quantizers

Build a `QConfig`, quantize with calibration data, and keep the model unfrozen. For
paper-specific quantizer settings (learned scales, STE clipping), read
[`references/paper-implementation.md`](references/paper-implementation.md).

### Step 3 - Train

Write the script with the templates in [`references/api.md`](references/api.md).
Give the quantizer parameters a separate optimizer group when the paper trains them
with a different learning rate, by passing `optimizers=(optimizer, None)`.
`get_learnable_qparams` returns the learned scales and zero points of `LSQObserver`
and `LearnedAffineObserver` only. The thresholds of `TQTObserver` are not included,
so collect them as well; the template is in
[`references/api.md`](references/api.md#separate-learning-rate-for-the-quantizer-parameters).

### Step 4 - Freeze and export

```python
model = ModelQuantizer.freeze(trainer.model)
if trainer.is_world_process_zero():
    export_safetensors(model, output_dir)
trainer.accelerator.wait_for_everyone()
```

Under DDP every rank runs the script, so an unguarded `export_safetensors` makes all
of them write the same files. Export on rank 0 only, and synchronize after the
guarded block. Under FSDP `trainer.model` holds sharded parameters and cannot be
exported as is: follow
[`references/api.md`](references/api.md#export-after-distributed-training).

### Step 5 - Validate

Do not infer success from the exit code. List the output directory and report the
files written, the training loss curve, and any warning logged by the trainer.

Accuracy evaluation and a tensor-level check of the export are separate tasks; offer
them instead of running them here. Tell whoever checks the export that training
changes every tensor with `requires_grad=True`, including ones excluded from
quantization (an unquantized `lm_head`, for example), so a comparison of excluded
tensors against the original checkpoint only holds for tensors that were not
trained.

## Gotchas

- `QADTrainer` forces `model_accepts_loss_kwargs = False` because its loss is a
  micro-batch mean; the HF `Trainer` then divides it by the gradient accumulation
  steps. Set it to `True` only to reproduce a recipe that sums the loss.
- A `QATTrainer` warning that trainable weights sit behind a frozen weight
  quantizer means `freeze` was called before training.
- Older Quark examples and scripts may still import the legacy trainer. Do not copy
  that part into new code.

## Provenance

Maintainer-only; not a runtime dependency.

- Source: `quark/torch/training/`, `quark/torch/quantization/observer/`,
  `quark/torch/datasets/`.
- API reference: `docs/source/autoapi/quark/torch/training/api/` and the guide
  `docs/source/pytorch/qat_qad.rst`.
- Distributed export (rank-0 guard, FSDP full state dict):
  `examples/torch/language_modeling/llm_qat/main.py`.
- Issue tracker: `[project.urls]` in `pyproject.toml`, and `CONTRIBUTING.md`.
