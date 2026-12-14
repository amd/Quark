# Implementing a QAT / QAD paper with the Quark training API

Decompose the paper into four independent pieces and map each to the Quark
extension point. Do not write a training loop.

| Paper element | Quark extension point |
|---|---|
| Quantizer: grid, granularity, rounding, STE, learned scale / zero point | `QConfig` / `QTensorConfig` and the observer (`observer_cls`, `qat_spec`, `clipped_ste`) |
| Training objective (CE, KD, feature matching, regularizers) | `QATTrainer(compute_loss_func=)`, or the built-in losses / a `QADLoss` subclass with `QADTrainer` |
| Optimization (per-group learning rates, staged training, schedules, freezing) | `optimizers=`, `TrainingArguments`, `TrainerCallback`, `requires_grad_` before `trainer.train()` |
| Data (calibration, mixture, distillation corpus) | `quark.torch.datasets`, or the user's dataset and `data_collator` |

## Quantizer methods

- **LSQ (learned step size)**: `observer_cls=LSQObserver`.
- **TQT (trained thresholds)**: `observer_cls=TQTObserver` with `qat_spec=TQTSpec(...)`.
  `get_learnable_qparams` does not return its thresholds; see the optimizer-group
  template in [`api.md`](api.md#separate-learning-rate-for-the-quantizer-parameters).
- **Learned scale and / or zero point**: `observer_cls=LearnedAffineObserver` with
  `qat_spec=QATSpec(...)`, and `get_learnable_qparams(model)` for their optimizer
  group. The options and constraints are in the `QATSpec` and
  `LearnedAffineObserver` docstrings.
- **STE variants**: `clipped_ste=True` on the `QTensorConfig` (clipped STE).
- **Learned rounding** (AdaRound-style soft rounding, learned rounding offsets): not
  provided by the library. Do not implement it inside the training script. It is an
  API gap: write the issue draft in [`api-gap-issue.md`](api-gap-issue.md) and
  implement the rest.
- Before relying on any of the above, check that the installed Quark lists the
  observer in `quark.torch.quantization.observer.__all__`.
- **Per-tensor-type settings** (weights vs. activations, KV cache) are expressed in
  `QLayerConfig` / `QConfig`; their docstrings in
  `quark.torch.quantization.config.config` list the options.

## Objectives

- **LLM-QAT / data-free distillation**: `QADTrainer` with `KDLoss.KL` or `JSD`, and a
  dataset of generated or mixed text (`MixtureDataset.for_distillation`).
- **EfficientQAT (block-wise, then end-to-end)**: the block-wise stage is PTQ-side
  (`quark.torch.algorithm`, blockwise tuning); the end-to-end stage is `QATTrainer`
  with only the scales trainable (`requires_grad_(False)` on the rest, before
  creating the trainer).
- **Feature / attention distillation (TinyBERT-style)**: `HiddenStateLoss` and
  `AttentionLoss`, summed with a logit loss:
  `SumLoss((1.0, KDLoss.KL.build()), (0.5, HiddenStateLoss()))`. A different layer
  mapping or distance is a `QADLoss` subclass with
  `model_kwargs = {"output_hidden_states": True}`.
- **Reasoning / completion-only distillation**:
  `CompletionMaskedLoss(kd_loss, tokenizer, marker=...)`, which applies `kd_loss` to
  the tokens after the marker only.
- **On-policy distillation**: `OnPolicyLoss(kd_loss, student, teacher, every=...,
  alpha=...)`, added to the off-policy loss with `SumLoss`. The student generates
  inside the loss, so tell the user what it costs per step before launching.
- If the installed `quark.torch.training.__all__` lacks one of these, write it as a
  `QADLoss` subclass.
- **Custom objective** (a regularizer on scales, a per-token weighted KD, a
  temperature schedule): subclass `QADLoss`, and hold schedules as instance state.
  For a QAT-only objective use `compute_loss_func`.

## Optimization

- Different learning rates for weights and scales: separate parameter groups, passed
  as `optimizers=(optimizer, None)`.
- Staged training (freeze weights, then unfreeze): a `TrainerCallback` that changes
  `requires_grad`. Verify that the optimizer picks up the change (parameters frozen
  when the optimizer is built are not in its groups).
- Gradient accumulation and distributed training are inherited from `Trainer`.

## Reporting the mapping

Before writing code, give the user a short table, one row per paper element, naming
the Quark class or option used, and flag every element with no Quark equivalent.
Implement only what maps. Anything that needs more than a `QADLoss`, callback,
optimizer or config is an API gap: do not build it another way, write the issue
draft in [`api-gap-issue.md`](api-gap-issue.md) for the user to file.
