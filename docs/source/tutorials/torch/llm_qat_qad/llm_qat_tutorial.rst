Quantization-Aware Training (QAT) of an LLM with AMD Quark
==========================================================

.. container:: alert alert-block alert-info

   NOTE This tutorial can be downloaded for local execution on a Jupyter
   Notebook environment. Click here to download the source file.

Post-training quantization (PTQ) quantizes a trained model in minutes,
and for formats such as FP8 or INT8 it is usually all you need. Push the
format further, to 4-bit weights for example, and the model starts to
lose accuracy. **Quantization-aware training (QAT)** gets that accuracy
back by training the quantized model for a little while, so that its
weights learn to live with the quantization error.

In this tutorial you will:

1. Quantize the weights of
   `OPT-125M <https://huggingface.co/facebook/opt-125m>`__ to int4 with
   PTQ, and measure how much perplexity it loses.
2. Look inside a quantized layer, to see what QAT actually trains.
3. Recover a large part of the lost perplexity with Quark’s
   ``QATTrainer``.
4. Go one step further and learn the quantization scales along with the
   weights.
5. Freeze and export the trained model, ready for deployment.

The tutorial is deliberately small: a 125M-parameter model, about a
million training tokens and a few hundred optimizer steps. It runs in a
few minutes on a single GPU (a CPU works too, but slowly). The goal is
to understand the mechanics and see the trend, not to set a record. For
the concepts behind QAT, see the `Quantization-Aware Training and
Distillation <../../../pytorch/qat_qad.rst>`__ guide, and for the
distillation variant, the `QAD tutorial <llm_qad_tutorial.ipynb>`__.

1. Setup
--------

Install AMD Quark (see the `installation
guide <../../../install.rst>`__), and the packages this tutorial uses:

.. code:: console

   pip install amd-quark transformers datasets accelerate matplotlib

.. code:: ipython3

    import copy
    import dataclasses
    import math
    import os
    import time
    
    import matplotlib.pyplot as plt
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, default_data_collator
    
    from quark.torch import ModelQuantizer, export_safetensors
    from quark.torch.datasets import PackedDataset, Pile, WikiText
    from quark.torch.quantization import Int4PerChannelSpec, QConfig, QLayerConfig
    from quark.torch.quantization.config.config import QATSpec
    from quark.torch.quantization.observer import LearnedAffineObserver, get_learnable_qparams
    from quark.torch.training import QATTrainer

All the knobs of the tutorial are in the next cell. The defaults train
for one pass over 2,400 windows of 512 tokens, about 1.2 million tokens.
With more steps and more data the results keep improving, at the cost of
time.

.. code:: ipython3

    MODEL_ID = "facebook/opt-125m"
    SEQ_LEN = 512  # Tokens per training and evaluation window.
    NUM_TRAIN_WINDOWS = 2400  # About 1.2M training tokens.
    NUM_EVAL_WINDOWS = None  # None: the whole WikiText-2 test split.
    BATCH_SIZE = 8
    MAX_STEPS = NUM_TRAIN_WINDOWS // BATCH_SIZE  # One pass over the training data.
    LEARNING_RATE = 2e-5  # Learning rate of the weights.
    QPARAM_LEARNING_RATE = 1e-3  # Learning rate of the learned scales (section 5).
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    print(f"Running on {device}")

2. The model and the data
-------------------------

We load the full-precision model, and prepare two datasets with
``quark.torch.datasets``, which tokenizes text and packs it into
fixed-length windows:

-  **Training data**: general web text from the validation split of `the
   Pile <https://huggingface.co/datasets/mit-han-lab/pile-val-backup>`__,
   close to the data OPT was pre-trained on. Each window holds
   ``input_ids`` and ``labels``, the targets of the causal language
   modeling loss.
-  **Evaluation data**: the test split of WikiText-2, another source
   than the training data. Evaluating on held-out text from another
   source makes sure that we measure recovered accuracy, and not a model
   that got better at the training data.

.. code:: ipython3

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    # Train in float32: the OPT-125M checkpoint is stored in float16, which is too coarse for training.
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
    
    train_ds = PackedDataset.from_source(tokenizer, Pile(max_raw=2000), SEQ_LEN, max_samples=NUM_TRAIN_WINDOWS)
    eval_ds = PackedDataset.from_source(tokenizer, WikiText("test"), SEQ_LEN, max_samples=NUM_EVAL_WINDOWS)
    print(f"{len(train_ds)} training windows and {len(eval_ds)} evaluation windows of {SEQ_LEN} tokens")
    print(f"A training sample has the keys {list(train_ds[0])}")

We measure the quality of a model with its **perplexity** on WikiText-2:
the exponential of the average next-token cross-entropy. Roughly, it is
the number of tokens the model hesitates between at each step, so lower
is better.

.. code:: ipython3

    @torch.no_grad()
    def perplexity(model: torch.nn.Module) -> float:
        """Perplexity on the WikiText-2 test windows."""
        model.eval()
        total_loss, total_windows = 0.0, 0
        for batch in DataLoader(eval_ds, batch_size=16, collate_fn=default_data_collator):
            batch = {key: value.to(device) for key, value in batch.items()}
            total_loss += model(**batch).loss.item() * len(batch["input_ids"])
            total_windows += len(batch["input_ids"])
        return math.exp(total_loss / total_windows)
    
    
    results = {"Full precision": perplexity(model)}
    print(f"Full-precision perplexity: {results['Full precision']:.2f}")

3. Post-training quantization to int4
-------------------------------------

We quantize the weights of every linear layer to **int4 with one scale
per output channel**: each row of a weight matrix gets 16 evenly spaced
levels, and its largest weight sets the step between them. We keep
``lm_head`` in full precision (in OPT, it shares its weights with the
token embeddings).

This is weight-only quantization: the scales come from the weights
themselves, so no calibration data is needed.
``ModelQuantizer.quantize_model`` replaces each ``nn.Linear`` by a
``QuantLinear``, which fake quantizes its weight in the forward pass.

.. code:: ipython3

    weight_spec = Int4PerChannelSpec(ch_axis=0).to_quantization_spec()
    quant_config = QConfig(global_quant_config=QLayerConfig(weight=weight_spec), exclude=["lm_head"])
    
    ptq_model = ModelQuantizer(quant_config).quantize_model(copy.deepcopy(model))
    results["PTQ"] = perplexity(ptq_model)
    print(f"PTQ int4 perplexity: {results['PTQ']:.2f} (full precision: {results['Full precision']:.2f})")

That is a large drop. A small model has little redundancy to absorb the
error, and one scale per row is coarse: the largest weight of a row sets
the step, and all its smaller weights get rounded to just a few levels.

Inside a quantized layer
~~~~~~~~~~~~~~~~~~~~~~~~

Let us look at the first query projection. Its weight is still stored in
full precision: this is what QAT trains. In the forward pass, the weight
quantizer rounds it to the int4 grid and dequantizes it back (*fake
quantization*), so the layer computes with exactly the values of the
quantized model.

.. code:: ipython3

    layer = ptq_model.model.decoder.layers[0].self_attn.q_proj
    print(f"{type(layer).__name__} with a {type(layer._weight_quantizer).__name__} weight quantizer")
    
    with torch.no_grad():
        weight = layer.weight[0].detach().float().cpu()
        fake_quantized = layer.get_quant_weight(layer.weight)[0].detach().float().cpu()
    
    print(f"Row 0: {weight.numel()} weights, {fake_quantized.unique().numel()} distinct values after quantization")
    
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(weight, fake_quantized, s=6, alpha=0.6, color="#C8102E")
    ax.plot([weight.min(), weight.max()], [weight.min(), weight.max()], "--", color="#4A5568", linewidth=1)
    ax.set_xlabel("full-precision weight W")
    ax.set_ylabel("fake-quantized weight Ŵ")
    ax.set_title("Row 0 of the first q_proj, int4 PTQ")
    plt.show()

Each horizontal band of points is one level of the int4 grid, and the
vertical distance to the dashed diagonal is the quantization error of
each weight. PTQ chooses the grid and rounds once. QAT keeps the
full-precision weights trainable instead, and lets the loss move them,
so that after rounding they still produce good outputs.

4. Quantization-aware training
------------------------------

During QAT, the gradient has to go through the rounding, whose
derivative is zero almost everywhere. Quark uses the *straight-through
estimator*: in the backward pass, the fake quantizer behaves as the
identity, so the full-precision weights receive the gradient of the loss
computed with the quantized weights.

``QATTrainer`` is a Hugging Face ``Trainer``, so the usual
``TrainingArguments`` apply. The loss is the model’s own loss, here the
next-token cross-entropy. We start again from a fresh PTQ model, and use
a small learning rate with a short warmup and a cosine decay: the model
is already good, it only needs to adapt to its quantization error.

.. code:: ipython3

    def training_args(output_dir: str) -> TrainingArguments:
        return TrainingArguments(
            output_dir=output_dir,
            max_steps=MAX_STEPS,
            per_device_train_batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            lr_scheduler_type="cosine",
            warmup_steps=MAX_STEPS // 10,
            weight_decay=0.0,
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            disable_tqdm=True,
            seed=0,
            use_cpu=device == "cpu",
        )
    
    
    qat_model = ModelQuantizer(quant_config).quantize_model(copy.deepcopy(model))
    trainer = QATTrainer(
        model=qat_model,
        args=training_args("qat_output"),
        train_dataset=train_ds,
        data_collator=default_data_collator,
    )
    
    start = time.time()
    trainer.train()
    print(f"QAT took {time.time() - start:.0f} seconds")
    
    results["QAT"] = perplexity(qat_model)
    print(
        f"QAT perplexity: {results['QAT']:.2f} (PTQ: {results['PTQ']:.2f}, full precision: {results['Full precision']:.2f})"
    )

The training loss tells the same story. As references, we compute the
loss of the PTQ and of the full-precision models on the first training
windows: QAT starts at the PTQ loss, and closes a large part of the gap
to the full-precision model.

.. code:: ipython3

    @torch.no_grad()
    def train_loss(model: torch.nn.Module, num_windows: int = 64) -> float:
        """Average loss on the first `num_windows` training windows."""
        model.eval()
        num_windows = min(num_windows, len(train_ds))
        batch = default_data_collator([train_ds[i] for i in range(num_windows)])
        losses = [
            model(**{key: value[i : i + 16].to(device) for key, value in batch.items()}).loss.item()
            for i in range(0, num_windows, 16)
        ]
        return sum(losses) / len(losses)
    
    
    def plot_losses(histories: dict[str, list[dict]], references: dict[str, float]) -> None:
        fig, ax = plt.subplots(figsize=(7, 4))
        for name, history in histories.items():
            logs = [log for log in history if "loss" in log]
            ax.plot([log["step"] for log in logs], [log["loss"] for log in logs], label=name)
        for i, (name, value) in enumerate(references.items()):
            ax.axhline(value, linestyle=[":", "--"][i % 2], color="#4A5568", label=name)
        ax.set_xlabel("step")
        ax.set_ylabel("training loss")
        ax.legend()
        plt.show()
    
    
    references = {"PTQ model": train_loss(ptq_model), "full-precision model": train_loss(model)}
    plot_losses({"QAT": trainer.state.log_history}, references)

5. Learning the scales too
--------------------------

So far the scales kept the values chosen by PTQ, and only the weights
moved. With `learned step size quantization
(LSQ) <https://arxiv.org/abs/1902.08153>`__, the scales are trained too:
each row can then find its own trade-off between clipping its few large
weights and rounding its many small ones more finely.

In Quark, this only takes a different observer on the quantization spec:

-  ``LearnedAffineObserver`` calibrates the scale like the min/max
   observer of PTQ, then makes it an ``nn.Parameter``.
-  ``QATSpec(learn_scale=True)`` selects what is learned. By default,
   the scale is trained in the log domain: every step changes it by a
   relative amount, and it stays positive.

The scales want a much larger learning rate than the weights, so we give
them their own optimizer parameter group, with
``get_learnable_qparams``, and pass the optimizer to the trainer.

.. code:: ipython3

    learned_weight_spec = dataclasses.replace(
        weight_spec, observer_cls=LearnedAffineObserver, qat_spec=QATSpec(learn_scale=True)
    )
    learned_config = QConfig(global_quant_config=QLayerConfig(weight=learned_weight_spec), exclude=["lm_head"])
    lsq_model = ModelQuantizer(learned_config).quantize_model(copy.deepcopy(model))
    print(f"Before training, perplexity: {perplexity(lsq_model):.2f} (PTQ: {results['PTQ']:.2f})")
    
    qparams = get_learnable_qparams(lsq_model)
    qparam_ids = {id(param) for param in qparams}
    weights = [param for param in lsq_model.parameters() if param.requires_grad and id(param) not in qparam_ids]
    print(f"{len(qparams)} learned scale tensors, {sum(param.numel() for param in qparams)} scales in total")
    
    optimizer = torch.optim.AdamW(
        [{"params": weights, "lr": LEARNING_RATE}, {"params": qparams, "lr": QPARAM_LEARNING_RATE}], weight_decay=0.0
    )
    lsq_trainer = QATTrainer(
        model=lsq_model,
        args=training_args("qat_lsq_output"),
        train_dataset=train_ds,
        data_collator=default_data_collator,
        optimizers=(optimizer, None),  # The trainer builds the cosine schedule of both groups.
    )
    lsq_trainer.train()
    
    results["QAT + learned scales"] = perplexity(lsq_model)
    print(f"QAT + learned scales perplexity: {results['QAT + learned scales']:.2f} (QAT: {results['QAT']:.2f})")

The learned-scale model starts very close to the PTQ model (its
quantizer only breaks the rounding ties of a few weights differently),
and the extra freedom pays off most at low bit widths, and with enough
training steps for the scales to settle. With a run as short as this
one, it may land close to plain QAT, slightly above or below it. Try a
longer run, or a 3-bit format with ``Int3PerChannelSpec``, to explore
when the scales make a difference.

6. Results
----------

Let us put all the models side by side. The number that matters is the
share of the perplexity gap, between the PTQ model and the
full-precision model, that training recovered.

.. code:: ipython3

    gap = results["PTQ"] - results["Full precision"]
    print(f"{'Model':<24}{'Perplexity':>12}{'Gap recovered':>16}")
    for name, value in results.items():
        recovered = "" if name in ("Full precision", "PTQ") else f"{100 * (results['PTQ'] - value) / gap:.0f}%"
        print(f"{name:<24}{value:>12.2f}{recovered:>16}")
    
    # Sanity check: training must improve on PTQ.
    for name in ("QAT", "QAT + learned scales"):
        assert results[name] < results["PTQ"], f"{name} did not improve on PTQ: {results[name]:.2f} >= {results['PTQ']:.2f}"
    
    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.bar(list(results), list(results.values()), color=["#2B6CB0", "#A0AEC0", "#C8102E", "#822727"])
    ax.bar_label(bars, fmt="%.1f")
    ax.set_ylabel("WikiText-2 perplexity\n(lower is better)")
    ax.set_ylim(0, max(results.values()) * 1.15)
    plt.show()
    
    plot_losses({"QAT": trainer.state.log_history, "QAT + learned scales": lsq_trainer.state.log_history}, references)

7. Freeze and export
--------------------

Training is done, so the fake quantizers no longer need to be trainable.
``ModelQuantizer.freeze`` replaces them with their frozen version, and
stores the fake-quantized weights in the model, with the trained scales.
The frozen model gives the same outputs, and exports like any PTQ model.

Freeze **after** training: a frozen model would train without fake
quantization, and ``QATTrainer`` warns about it.

.. code:: ipython3

    frozen_model = ModelQuantizer.freeze(lsq_model)
    print(f"Frozen model perplexity: {perplexity(frozen_model):.2f}")
    
    export_dir = "opt-125m-int4-qat"
    with torch.no_grad():
        export_safetensors(frozen_model, output_dir=export_dir)
    tokenizer.save_pretrained(export_dir)
    
    for name in sorted(os.listdir(export_dir)):
        print(f"{name:<32}{os.path.getsize(os.path.join(export_dir, name)) / 1e6:>8.2f} MB")

The exported checkpoint holds the int4 weights with their scales, and a
``quantization_config`` in ``config.json``. It reloads in Quark with
``import_model_from_safetensors``, and runs in the inference engines
that support Quark checkpoints, such as vLLM.

Conclusion
----------

In a few minutes, you took a model that int4 PTQ had badly hurt, and
gave a large part of its quality back:

-  **PTQ is the starting point.** It sets the quantization grid in
   minutes, without training, but at low bit widths its rounding error
   can be large.
-  **QAT trains through the quantizers.** Fake quantization puts the
   quantization error inside the loss, the straight-through estimator
   lets the gradients reach the full-precision weights, and the weights
   move to values that survive the rounding.
-  **The scales can learn too.** With ``LearnedAffineObserver`` and
   ``QATSpec``, each channel tunes its own step size, with its own
   learning rate.
-  **Nothing changes for deployment.** The trained model is frozen and
   exported like a PTQ model, in the same format and with the same
   inference cost. It is only more accurate.

The same few lines scale to real models: change the model id, pick a
group-wise or MX format, quantize the activations too, train longer on
better data, and distribute the training with the usual Hugging Face
tools.

Next, the `QAD tutorial <llm_qad_tutorial.ipynb>`__ uses the
full-precision model itself as the teacher: instead of one correct token
per position, the quantized model learns from the whole next-token
distribution of the original.
