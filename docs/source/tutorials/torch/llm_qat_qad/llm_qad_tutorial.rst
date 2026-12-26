Quantization-Aware Distillation (QAD) of an LLM with AMD Quark
==============================================================

.. container:: alert alert-block alert-info

   NOTE This tutorial can be downloaded for local execution on a Jupyter
   Notebook environment. Click here to download the source file.

When a quantized model loses too much accuracy, you could fine-tune it
on labeled data, as in the `QAT tutorial <llm_qat_tutorial.ipynb>`__.
But we have a better teacher at hand: **the full-precision model it was
quantized from**. For every token, the full-precision model gives a
whole probability distribution over the vocabulary, which says much more
than the single correct token of a label. In **quantization-aware
distillation (QAD)**, the quantized model, the *student*, learns to
reproduce the outputs of the full-precision model, the *teacher*.

In this tutorial you will:

1. Quantize `OPT-125M <https://huggingface.co/facebook/opt-125m>`__ to
   int4, and measure how far the student drifts from its teacher.
2. Look at what the teacher knows that a label does not.
3. Distill the teacher into the student with Quark’s ``QADTrainer``.
4. Compare QAD with QAT, for the same data and the same training budget.
5. Plug in your own distillation loss.
6. Freeze and export the distilled model.

Like the QAT tutorial, it is deliberately small, and runs in a few
minutes on a single GPU. For the concepts, see the `Quantization-Aware
Training and Distillation <../../../pytorch/qat_qad.rst>`__ guide.

1. Setup
--------

Install AMD Quark (see the `installation
guide <../../../install.rst>`__), and the packages this tutorial uses:

.. code:: console

   pip install amd-quark transformers datasets accelerate matplotlib

.. code:: ipython3

    import copy
    import math
    import os
    import time
    
    import matplotlib.pyplot as plt
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, default_data_collator
    
    from quark.torch import ModelQuantizer, export_safetensors
    from quark.torch.datasets import PackedDataset, Pile, WikiText
    from quark.torch.quantization import Int4PerChannelSpec, QConfig, QLayerConfig
    from quark.torch.training import KDLoss, QADLoss, QADTrainer, QATTrainer

.. code:: ipython3

    MODEL_ID = "facebook/opt-125m"
    SEQ_LEN = 512  # Tokens per training and evaluation window.
    NUM_TRAIN_WINDOWS = 2400  # About 1.2M training tokens.
    NUM_EVAL_WINDOWS = None  # None: the whole WikiText-2 test split.
    BATCH_SIZE = 8
    MAX_STEPS = NUM_TRAIN_WINDOWS // BATCH_SIZE  # One pass over the training data.
    LEARNING_RATE = 2e-5
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    print(f"Running on {device}")

2. Teacher, student and data
----------------------------

The teacher is the full-precision model. The student is a copy of it
with int4 weights, one scale per output channel, exactly as in the QAT
tutorial.

The training data is general web text from `the
Pile <https://huggingface.co/datasets/mit-han-lab/pile-val-backup>`__,
packed into windows of 512 tokens with ``quark.torch.datasets``. QAD
does not need the labels of the windows: the teacher provides the
targets. We evaluate on the test split of WikiText-2, another source
than the training data.

.. code:: ipython3

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    # Train in float32: the OPT-125M checkpoint is stored in float16, which is too coarse for training.
    teacher = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device).eval()
    
    weight_spec = Int4PerChannelSpec(ch_axis=0).to_quantization_spec()
    quant_config = QConfig(global_quant_config=QLayerConfig(weight=weight_spec), exclude=["lm_head"])
    
    
    def quantized_student() -> torch.nn.Module:
        """A fresh, trainable int4 PTQ copy of the teacher."""
        # `QADTrainer` freezes its teacher in place, so the copy is made trainable again.
        student = copy.deepcopy(teacher).requires_grad_(True)
        return ModelQuantizer(quant_config).quantize_model(student)
    
    
    ptq_student = quantized_student()
    
    train_ds = PackedDataset.from_source(tokenizer, Pile(max_raw=2000), SEQ_LEN, max_samples=NUM_TRAIN_WINDOWS)
    eval_ds = PackedDataset.from_source(tokenizer, WikiText("test"), SEQ_LEN, max_samples=NUM_EVAL_WINDOWS)
    print(f"{len(train_ds)} training windows and {len(eval_ds)} evaluation windows of {SEQ_LEN} tokens")

3. How far is the student from its teacher?
-------------------------------------------

Besides the perplexity, distillation calls for two more metrics, which
compare the student with its teacher token by token on the evaluation
text:

-  **KL to the teacher**: the average KL divergence between the
   next-token distributions of the teacher and of the student. It is 0
   when the student predicts exactly like the teacher.
-  **Top-1 agreement**: how often the most likely next token of the
   student is the one of the teacher.

.. code:: ipython3

    @torch.no_grad()
    def evaluate(model: torch.nn.Module) -> dict[str, float]:
        """Perplexity, KL to the teacher and top-1 agreement with the teacher on the WikiText-2 test windows."""
        model.eval()
        loss, kl, agreement, windows = 0.0, 0.0, 0.0, 0
        for batch in DataLoader(eval_ds, batch_size=16, collate_fn=default_data_collator):
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs, teacher_logits = model(**batch), teacher(input_ids=batch["input_ids"]).logits
            log_p_student = F.log_softmax(outputs.logits.float(), dim=-1)
            log_p_teacher = F.log_softmax(teacher_logits.float(), dim=-1)
            n = len(batch["input_ids"])
            loss += outputs.loss.item() * n
            kl += (log_p_teacher.exp() * (log_p_teacher - log_p_student)).sum(-1).mean().item() * n
            agreement += (outputs.logits.argmax(-1) == teacher_logits.argmax(-1)).float().mean().item() * n
            windows += n
        return {
            "perplexity": math.exp(loss / windows),
            "KL to teacher": kl / windows,
            "top-1 agreement": agreement / windows,
        }
    
    
    def print_results(results: dict[str, dict[str, float]]) -> None:
        print(f"{'Model':<22}{'Perplexity':>12}{'KL to teacher':>16}{'Top-1 agreement':>18}")
        for name, metrics in results.items():
            print(
                f"{name:<22}{metrics['perplexity']:>12.2f}{metrics['KL to teacher']:>16.4f}"
                f"{100 * metrics['top-1 agreement']:>17.1f}%"
            )
    
    
    results = {"Teacher": evaluate(teacher), "PTQ": evaluate(ptq_student)}
    print_results(results)

The int4 student has a much higher perplexity, and on a good share of
the tokens, it would not even pick the same next token as its teacher.

4. What does the teacher know that a label does not?
----------------------------------------------------

Let us ask both models for the next token of a prompt. A label only says
which token came next in the text. The teacher says which tokens are
plausible, and how much: this is the *dark knowledge* that distillation
transfers.

.. code:: ipython3

    PROMPT = "The capital of France is Paris, and the capital of Germany is"
    
    
    @torch.no_grad()
    def top_next_tokens(models: dict[str, torch.nn.Module], prompt: str = PROMPT, k: int = 5) -> None:
        """Print the `k` most likely next tokens of each model, with their probabilities."""
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        print(f"Prompt: {prompt!r}\n")
        columns = []
        for name, model in models.items():
            probs = model.eval()(input_ids=input_ids).logits[0, -1].float().softmax(-1)
            top = probs.topk(k)
            columns.append([f"{tokenizer.decode(i)!r:>12} {p:6.1%}" for p, i in zip(top.values, top.indices, strict=True)])
        print("".join(f"{name:>22}" for name in models))
        for row in zip(*columns, strict=True):
            print("".join(f"{cell:>22}" for cell in row))
    
    
    top_next_tokens({"Teacher": teacher, "PTQ student": ptq_student})

5. Quantization-aware distillation
----------------------------------

At every step, ``QADTrainer`` runs the batch through the teacher,
without gradients, and through the fake-quantized student. The default
loss, ``KDLoss.KL``, is the KL divergence between their next-token
distributions, averaged over the tokens. Its gradient flows through the
fake quantizers, with the straight-through estimator, into the
full-precision weights of the student.

``QADTrainer`` is a Hugging Face ``Trainer`` with three more arguments:

-  ``teacher_model``: the full-precision model. It is put in eval mode
   and frozen, and never saved in the checkpoints.
-  ``loss_fn`` and ``temperature``: the distillation loss, ``KDLoss.KL``
   at temperature 1 by default.
-  ``kd_alpha``: the weight of the distillation loss. With the default
   1.0, the student’s own loss on the labels is not even computed.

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
    
    
    qad_student = quantized_student()
    qad_trainer = QADTrainer(
        model=qad_student,
        teacher_model=teacher,
        loss_fn=KDLoss.KL,
        temperature=1.0,
        kd_alpha=1.0,
        args=training_args("qad_output"),
        train_dataset=train_ds,
        data_collator=default_data_collator,
    )
    
    start = time.time()
    qad_trainer.train()
    print(f"QAD took {time.time() - start:.0f} seconds")
    
    results["QAD"] = evaluate(qad_student)
    print_results(results)

The training loss is the KL divergence to the teacher on the training
data, so it directly shows the student getting closer to its teacher:

.. code:: ipython3

    def plot_history(history: list[dict], title: str) -> None:
        logs = [log for log in history if "loss" in log]
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot([log["step"] for log in logs], [log["loss"] for log in logs], color="#C8102E")
        ax.set_xlabel("step")
        ax.set_ylabel(title)
        plt.show()
    
    
    plot_history(qad_trainer.state.log_history, "KL to the teacher (training)")
    top_next_tokens({"Teacher": teacher, "PTQ student": ptq_student, "QAD student": qad_student})

6. QAD or QAT?
--------------

For a fair comparison, we now train another fresh PTQ student with
``QATTrainer``: the same data, steps and learning rate, but with the
model’s own next-token cross-entropy on the labels as the loss, instead
of the teacher.

.. code:: ipython3

    qat_student = quantized_student()
    qat_trainer = QATTrainer(
        model=qat_student,
        args=training_args("qat_output"),
        train_dataset=train_ds,
        data_collator=default_data_collator,
    )
    qat_trainer.train()
    
    results["QAT"] = evaluate(qat_student)
    print_results(results)

Compare the rows. QAT optimizes the cross-entropy on the training text:
it improves the perplexity, but nothing asks it to stay close to the
original model. QAD optimizes the distance to the teacher: it is the
method of choice to **preserve the behavior of the original model**,
which is what accuracy recovery is about. The difference grows with the
model: an instruction-tuned or reasoning model was trained on data that
you usually do not have, and QAT on generic text slowly pulls it toward
that text, while QAD keeps reproducing the original model, and needs no
labels.

7. Your own distillation loss
-----------------------------

The loss of ``QADTrainer`` is a ``QADLoss``: a callable that receives
the outputs of the student and of the teacher, and the batch. Quark
ships the forward KL (``KDLoss.KL``, ``KDLoss.KL_BATCHMEAN``) and the
Jensen-Shannon divergence (``KDLoss.JSD``), and writing another one
takes a few lines.

As an example, here is the **reverse KL divergence**, KL(student ‖
teacher). The forward KL penalizes the student when it gives a low
probability to a token that the teacher finds likely, so it spreads the
student over all the plausible tokens. The reverse KL penalizes the
student when it gives a high probability to a token that the teacher
finds unlikely, so it focuses the student on the modes of the teacher.

.. code:: ipython3

    class ReverseKLLoss(QADLoss):
        """KL(student || teacher) between the next-token distributions, averaged over the tokens."""
    
        def __call__(self, student_outputs, teacher_outputs, inputs) -> torch.Tensor:
            log_p_student = F.log_softmax(student_outputs["logits"].float(), dim=-1)
            log_p_teacher = F.log_softmax(teacher_outputs["logits"].float(), dim=-1)
            return (log_p_student.exp() * (log_p_student - log_p_teacher)).sum(-1).mean()
    
    
    reverse_kl_student = quantized_student()
    QADTrainer(
        model=reverse_kl_student,
        teacher_model=teacher,
        loss_fn=ReverseKLLoss(),
        args=training_args("qad_reverse_kl_output"),
        train_dataset=train_ds,
        data_collator=default_data_collator,
    ).train()
    
    results["QAD, reverse KL"] = evaluate(reverse_kl_student)
    print_results(results)

8. Results
----------

.. code:: ipython3

    names = list(results)
    colors = ["#2B6CB0", "#A0AEC0", "#C8102E", "#B7791F", "#822727"][: len(names)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, metric, scale in zip(axes, ["perplexity", "KL to teacher", "top-1 agreement"], [1, 1, 100], strict=True):
        bars = ax.bar(names, [scale * results[name][metric] for name in names], color=colors)
        ax.bar_label(bars, fmt="%.1f" if metric != "KL to teacher" else "%.3f")
        ax.set_title(metric + (" (%)" if scale == 100 else ""))
        ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    plt.show()
    
    gap = results["PTQ"]["perplexity"] - results["Teacher"]["perplexity"]
    for name in names[2:]:
        recovered = (results["PTQ"]["perplexity"] - results[name]["perplexity"]) / gap
        print(f"{name}: recovered {recovered:.0%} of the perplexity gap between PTQ and the teacher")
    
    # Sanity check: training must bring the student closer to its teacher than PTQ.
    for name in names[2:]:
        for metric in ("perplexity", "KL to teacher"):
            assert results[name][metric] < results["PTQ"][metric], f"{name} did not improve the {metric} of PTQ"

9. Freeze and export
--------------------

The distilled student is frozen and exported like any quantized model.
The teacher is not part of it: it was only needed during training.

.. code:: ipython3

    frozen_student = ModelQuantizer.freeze(qad_student)
    print(f"Frozen student perplexity: {evaluate(frozen_student)['perplexity']:.2f}")
    
    export_dir = "opt-125m-int4-qad"
    with torch.no_grad():
        export_safetensors(frozen_student, output_dir=export_dir)
    tokenizer.save_pretrained(export_dir)
    print(sorted(os.listdir(export_dir)))

Conclusion
----------

You quantized a model to int4, watched it drift away from its
full-precision self, and brought it back by letting the original model
teach it. Along the way:

-  **The teacher is a better signal than the labels.** A full next-token
   distribution at every position carries far more information than one
   correct token, and it needs no labeled data at all.
-  **QAD is QAT with a different loss.** The same fake quantizers and
   straight-through estimator are at work, so everything you know about
   QAT, its learning rates, schedules and learned scales, carries over.
-  **Distance to the teacher is the metric to watch.** Perplexity tells
   you how good the model is, KL and top-1 agreement tell you how
   faithfully it reproduces the model you started from.
-  **The loss is yours to choose.** Forward KL, JSD, a temperature, a
   mix with the labels through ``kd_alpha``, or your own ``QADLoss``:
   the trainer stays the same.

Distillation shines brightest on exactly the models where it is hardest
to do anything else: large instruction-tuned and reasoning models, whose
training data and recipes are out of reach. With ``QADTrainer``, a
teacher and a few million tokens of text, their quantized versions can
stay remarkably close to the original. Try it on your own model, with
your target format, and see how much of the gap you can close.
