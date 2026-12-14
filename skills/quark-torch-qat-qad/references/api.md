# Using `quark.torch.training`

Trainer arguments, loss signatures and options, and the learned quantization
parameters are documented in the docstrings of the installed package. Read them
before writing code; this file holds only the workflow templates.

| Topic | Docstring |
|---|---|
| `QATTrainer`, `QADTrainer` (arguments, `loss_fn`, `temperature`, `kd_alpha`, teacher handling) | `help(quark.torch.training.QADTrainer)` |
| `QADLoss` and the built-in losses | `help(quark.torch.training.losses)` |
| `LearnedAffineObserver`, `LSQObserver`, `TQTObserver`, `get_learnable_qparams` | `help(quark.torch.quantization.observer.LearnedAffineObserver)` |
| `QATSpec`, `TQTSpec`, `QTensorConfig` options | `help(quark.torch.quantization.config.config.QATSpec)` |
| Datasets | `help(quark.torch.datasets)` |

```python
from quark.torch import ModelQuantizer, export_safetensors
from quark.torch.training import QATTrainer, QADTrainer, QADLoss, KDLoss, SumLoss
```

## Combined and custom losses

`SumLoss` is the weighted sum of `QADLoss` terms, built-in or custom:

```python
from quark.torch.training import HiddenStateLoss

loss_fn = SumLoss((1.0, KDLoss.KL.build(2.0)), (0.5, HiddenStateLoss()))
trainer = QADTrainer(model=student, teacher_model=teacher, loss_fn=loss_fn, ...)
```

`temperature=` on the trainer applies to a `KDLoss` member only. A `QADLoss`
instance carries its own, as in `KDLoss.KL.build(2.0)`.

A loss that is not built in is a `QADLoss` subclass:

```python
class PaddingWeightedKL(QADLoss):
    def __call__(self, student_outputs, teacher_outputs, inputs):
        ...  # a mean over the micro-batch, from the logits and inputs["attention_mask"]
```

A term that needs more than the logits declares the forward arguments in
`model_kwargs`, and `QADTrainer` passes them to both the student and the teacher:
`model_kwargs = {"output_hidden_states": True}`, then read
`student_outputs["hidden_states"]`. `SumLoss` merges the `model_kwargs` of its
terms.

If the installed `quark.torch.training.__all__` lacks `SumLoss` or one of the
built-in terms, write it as a `QADLoss` subclass (`SumLoss` is a loop over
`(weight, loss)` pairs).

## Templates

### QAT

```python
quantizer = ModelQuantizer(quant_config)
model = quantizer.quantize_model(model, calib_loader)      # not frozen
trainer = QATTrainer(model=model, args=args, train_dataset=train_ds,
                     data_collator=collator, processing_class=tokenizer)
trainer.train()
model = ModelQuantizer.freeze(trainer.model)
if trainer.is_world_process_zero():
    export_safetensors(model, output_dir)
trainer.accelerator.wait_for_everyone()
```

### QAD

```python
teacher = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(device)
student = ModelQuantizer(quant_config).quantize_model(
    AutoModelForCausalLM.from_pretrained(path), calib_loader
)
trainer = QADTrainer(
    model=student, teacher_model=teacher,
    loss_fn=KDLoss.JSD, temperature=2.0, kd_alpha=0.9,
    args=args, train_dataset=train_ds, data_collator=collator, processing_class=tokenizer,
)
trainer.train()
model = ModelQuantizer.freeze(trainer.model)
if trainer.is_world_process_zero():
    export_safetensors(model, output_dir)
trainer.accelerator.wait_for_everyone()
```

## Separate learning rate for the quantizer parameters

`get_learnable_qparams(model)` returns the trainable parameters of the
`LearnedQParamsObserver` subclasses, which are `LSQObserver` and
`LearnedAffineObserver`. `TQTObserver` is not one of them: its trained threshold is
`TQTObserver.log_threshold`. Collect both, so that no quantizer parameter is left in
the weight group:

```python
from quark.torch.quantization.observer import TQTObserver, get_learnable_qparams

qparams = get_learnable_qparams(model)
qparams += [m.log_threshold for m in model.modules()
            if isinstance(m, TQTObserver) and m.log_threshold.requires_grad]
qparam_ids = {id(p) for p in qparams}
weights = [p for p in model.parameters() if p.requires_grad and id(p) not in qparam_ids]
optimizer = torch.optim.AdamW([{"params": weights, "lr": 1e-5}, {"params": qparams, "lr": 1e-3}])
trainer = QATTrainer(model=model, args=args, train_dataset=train_ds, optimizers=(optimizer, None))
```

Check the result before training: `len(qparams)` must not be zero when the paper
trains the quantizer parameters.

## Export after distributed training

**DDP.** Every rank runs the whole script, so an unguarded `export_safetensors` runs
once per rank and the ranks write the same files concurrently. Keep the export inside
`if trainer.is_world_process_zero():` and call
`trainer.accelerator.wait_for_everyone()` after the guarded block, never inside it.
The other ranks wait at that barrier for the whole export. If the export outlasts
the process-group timeout the waiting ranks are aborted, so set `ddp_timeout` in
`TrainingArguments` to cover it.

**FSDP.** The parameters of `trainer.model` are sharded across ranks, and
`export_safetensors` cannot read them. Gather the full state dict, rebuild an
unsharded quantized model on rank 0, and export that one:

```python
from pathlib import Path
from safetensors.torch import load_file

if trainer.is_fsdp_enabled:
    # 1. Every rank takes part in gathering; rank 0 writes the full state dict.
    trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    trainer.save_model(state_dir)                      # a directory other than output_dir
    trainer.accelerator.wait_for_everyone()

if trainer.is_world_process_zero():
    if trainer.is_fsdp_enabled:
        # 2. Rebuild the quantized model exactly as before training (same model,
        #    same quant_config), then load the trained state into it.
        model = ModelQuantizer(quant_config).quantize_model(load_float_model(), calib_loader)
        state = {}
        for file in sorted(Path(state_dir).glob("*.safetensors")):
            state.update(load_file(file))
        model.load_state_dict(state)
    else:
        model = trainer.model
    # 3. Freeze and export on rank 0 only.
    model = ModelQuantizer.freeze(model)
    export_safetensors(model, output_dir)
trainer.accelerator.wait_for_everyone()
```

`load_float_model()` stands for the code that loaded the model before quantization.
`load_state_dict` is strict: a missing or unexpected key means the rebuilt model was
not quantized with the same config, so fix that instead of passing `strict=False`.
