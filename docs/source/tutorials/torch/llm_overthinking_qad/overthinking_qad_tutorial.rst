Overthinking QAD: train a quantized model to hesitate less
==========================================================

.. container:: alert alert-block alert-info

   NOTE This tutorial can be downloaded for local execution on a Jupyter
   Notebook environment. Click here to download the source file.

Low-bit AWQ models often spend more tokens reconsidering. **Overthinking
QAD** trains that behaviour out of the weights with Quark’s
``QADTrainer``. The recipe below is the one that produced the int3 and
int4 AWQ students with shorter traces and no accuracy drop:

1. Quantize the student with Quark AWQ (fake quantizers stay in the
   graph).
2. Keep a frozen full-precision copy of the base model as the teacher.
3. Freeze a second copy of the **starting** quantized student as the
   anchor.
4. Train with ``OverthinkingLoss``: KL to the teacher with hesitation
   logits lowered by ``strength``, KL to the anchor, and next-token
   cross-entropy.
5. Freeze and export. The export has no teacher and no logit bias.

**Assumed knowledge.** Quark PTQ with ``ModelQuantizer``, and the `QAD
tutorial <../llm_qat_qad/llm_qad_tutorial>`__. For the concepts, see
`Quantization-Aware Training and
Distillation <../../../pytorch/qat_qad.rst>`__.

**What this notebook runs by default.** A tiny CPU model that checks the
same wiring as the real runs (separate teacher, frozen quantized anchor,
leading-space hesitation ids). The 1.5B and 27B sections keep the exact
hyperparameters of those runs; the heavy cells are tagged so CI does not
download the large models.

1. Setup
--------

Install AMD Quark (see the `installation
guide <../../../install.rst>`__), and the packages this tutorial uses:

.. code:: console

   pip install amd-quark transformers datasets accelerate

.. code:: ipython3

    import copy
    
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset
    from transformers import TrainingArguments
    from transformers.modeling_outputs import CausalLMOutput
    
    from quark.torch.training import HESITATION_WORDS, OverthinkingLoss, QADTrainer, resolve_hesitation_token_ids
    
    print(f"HESITATION_WORDS = {len(HESITATION_WORDS)}")
    print(f"first three: {HESITATION_WORDS[:3]}")
    assert len(HESITATION_WORDS) == 50
    assert all(word.startswith(" ") for word in HESITATION_WORDS)

2. Smoke test: the same wiring as the real runs
-----------------------------------------------

The teacher is a **separate** module from the student. The anchor is a
**frozen** copy of the student, taken before training.
``resolve_hesitation_token_ids`` keeps only leading-space forms that
encode as a single token. That is the same contract the 1.5B and 27B
trainers used.

On the DeepSeek-R1-Distill-Qwen-1.5B and Qwen3.8-27B tokenizers the
unique count is **49** (the string ``" recheck"`` is the only
multi-token drop). Assert that before a real run.

.. code:: ipython3

    class _WordTokenizer:
        def __init__(self, words):
            self._id = {word: i + 1 for i, word in enumerate(words)}
    
        def encode(self, text, add_special_tokens=False):
            del add_special_tokens
            if text not in self._id:
                return [0, 0]
            return [self._id[text]]
    
    
    class _TinyLM(nn.Module):
        def __init__(self, vocab=32, width=8):
            super().__init__()
            self.emb = nn.Embedding(vocab, width)
            self.head = nn.Linear(width, vocab)
    
        def forward(self, input_ids=None, labels=None, attention_mask=None, **_kwargs):
            del labels, attention_mask
            return CausalLMOutput(logits=self.head(self.emb(input_ids)))
    
    
    class _LineDataset(Dataset):
        def __init__(self, rows):
            self.rows = rows
    
        def __len__(self):
            return len(self.rows)
    
        def __getitem__(self, index):
            return self.rows[index]
    
    
    tokenizer = _WordTokenizer([" Wait", " Hmm", " Alternatively", " answer", " is", " 4"])
    token_ids = resolve_hesitation_token_ids(tokenizer)
    assert token_ids == [tokenizer._id[" Wait"], tokenizer._id[" Hmm"], tokenizer._id[" Alternatively"]]
    print(f"hesitation token ids: {token_ids}")
    
    student = _TinyLM()
    teacher = _TinyLM()  # stand-in for the frozen full-precision base model
    anchor = copy.deepcopy(student).requires_grad_(False).eval()
    assert student is not teacher
    assert student is not anchor
    assert all(not p.requires_grad for p in anchor.parameters())
    
    rows = []
    for _ in range(2):
        ids = torch.arange(8) % 32
        rows.append({"input_ids": ids, "labels": ids.clone()})
    dataset = _LineDataset(rows)
    
    args = TrainingArguments(
        output_dir="overthinking_qad_smoke",
        max_steps=2,
        per_device_train_batch_size=1,
        learning_rate=1e-3,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
        remove_unused_columns=False,
    )
    trainer = QADTrainer(
        model=student,
        teacher_model=teacher,
        loss_fn=OverthinkingLoss(
            token_ids,
            strength=1.0,
            anchor=anchor,
            teacher_kl_weight=0.4,
            anchor_kl_weight=0.6,
            ce_weight=0.2,
        ),
        kd_alpha=1.0,
        args=args,
        train_dataset=dataset,
    )
    trainer.train()
    print("smoke train finished; teacher and anchor stayed separate from the student")

3. 1.5B recipe (DeepSeek-R1-Distill-Qwen-1.5B)
----------------------------------------------

This is the recipe used for the 1.5B int4 AWQ student. The student is
rebuilt with Quark AWQ so the fake quantizers stay in the graph. The
teacher is a frozen BF16 copy of the base model. The anchor is a frozen
copy of the quantized student, taken before any optimizer step.

===================== =============================================
Setting               Value
===================== =============================================
Base                  ``deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B``
Scheme                ``int4_wo_128`` (AWQ)
``strength`` (λ)      ``2.0``
``teacher_kl_weight`` ``0.4``
``anchor_kl_weight``  ``0.4``
``ce_weight``         ``0.2``
``kd_alpha``          ``1.0``
Steps / lr            ``130`` / ``1e-4``
===================== =============================================

The cell below is skipped in CI. Run it on a GPU after installing Quark.
It trains on a few inline short traces so you can check the wiring;
replace ``TRACES`` with your short correct training traces for a real
run.

.. code:: ipython3

    import contextlib
    import copy
    
    import torch
    from torch.utils.data import Dataset
    from transformers import TrainingArguments, default_data_collator
    
    from quark.torch import LLMTemplate, ModelQuantizer, export_safetensors
    from quark.torch.quantization.config.config import Int4PerGroupSpec, QLayerConfig
    from quark.torch.training import OverthinkingLoss, QADTrainer, resolve_hesitation_token_ids
    from quark.torch.utils.llm import get_calib_dataloader, get_model, get_tokenizer, preprocess_for_quantization
    
    MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    SCHEME = "int4_wo_128"
    STRENGTH = 2.0
    TEACHER_KL = 0.4
    ANCHOR_KL = 0.4
    CE_WEIGHT = 0.2
    MAX_STEPS = 130
    LR = 1e-4
    NUM_CALIB = 128
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    OUTPUT_DIR = "overthinking_qad_1p5b_int4"
    
    # Short correct traces. Replace with your held-out training set for a real run.
    TRACES = [
        "The answer is 4.",
        "The answer is 7.",
    ]
    
    with contextlib.suppress(ValueError):
        LLMTemplate.register_scheme(
            "int4_wo_128",
            config=QLayerConfig(
                weight=Int4PerGroupSpec(
                    ch_axis=-1, is_dynamic=False, scale_type="float", group_size=128
                ).to_quantization_spec()
            ),
        )
    
    tokenizer = get_tokenizer(MODEL_ID, max_seq_len=512, trust_remote_code=True)
    token_ids = resolve_hesitation_token_ids(tokenizer)
    print(f"hesitation ids for this tokenizer: {len(token_ids)}")
    assert len(token_ids) == 49, f"expected 49 single-token leading-space ids, got {len(token_ids)}"
    
    teacher, _ = get_model(MODEL_ID, "bfloat16", DEVICE, False, False, "eager", trust_remote_code=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    
    student, _ = get_model(MODEL_ID, "bfloat16", DEVICE, False, False, "eager", trust_remote_code=True)
    model_type = getattr(student.config, "model_type", None) or student.config.architectures[0]
    calib = get_calib_dataloader(
        dataset_name="pileval", tokenizer=tokenizer, batch_size=1, num_calib_data=NUM_CALIB, seqlen=512, device=DEVICE
    )
    preprocess_for_quantization(student)
    quant_config = LLMTemplate.get(model_type).get_config(scheme=SCHEME, algorithm="awq")
    quantizer = ModelQuantizer(quant_config, False)
    student = quantizer.quantize_model(student, calib)
    anchor = copy.deepcopy(student).requires_grad_(False).eval()
    
    
    class TraceDataset(Dataset):
        def __init__(self, tokenizer, texts, max_length=128):
            self.rows = []
            for text in texts:
                ids = tokenizer.encode(text, add_special_tokens=False)[:max_length]
                if len(ids) < 2:
                    continue
                tensor = torch.tensor(ids, dtype=torch.long)
                self.rows.append({"input_ids": tensor, "labels": tensor.clone()})
            if not self.rows:
                raise ValueError("no usable traces")
    
        def __len__(self):
            return len(self.rows)
    
        def __getitem__(self, index):
            return self.rows[index]
    
    
    train_ds = TraceDataset(tokenizer, TRACES)
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        max_steps=MAX_STEPS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, MAX_STEPS // 10),
        weight_decay=0.0,
        max_grad_norm=1.0,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        bf16=torch.cuda.is_available(),
        use_cpu=not torch.cuda.is_available(),
        remove_unused_columns=False,
    )
    trainer = QADTrainer(
        model=student,
        teacher_model=teacher,
        loss_fn=OverthinkingLoss(
            token_ids,
            strength=STRENGTH,
            anchor=anchor,
            teacher_kl_weight=TEACHER_KL,
            anchor_kl_weight=ANCHOR_KL,
            ce_weight=CE_WEIGHT,
        ),
        kd_alpha=1.0,
        args=training_args,
        train_dataset=train_ds,
        data_collator=default_data_collator,
    )
    trainer.train()
    frozen = ModelQuantizer.freeze(trainer.model)
    export_safetensors(frozen, output_dir=OUTPUT_DIR, custom_mode="quark", weight_format="fake_quantized")
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"exported student to {OUTPUT_DIR}")

4. 27B int3 and int4 settings
-----------------------------

The evaluated 27B AWQ int3 and int4 students (``num_int3r2``,
``num_int4r2``) used the same ``OverthinkingLoss`` shape, with these
values:

+-----------------------+-----------------------+-------------------+
| Setting               | int3                  | int4              |
+=======================+=======================+===================+
| Base                  | ``Qwen/Qwen3.8-27B``  | same              |
+-----------------------+-----------------------+-------------------+
| Scheme                | ``int3_wo_128``       | ``int4_wo_128``   |
|                       | (register with        |                   |
|                       | ``Int3PerGroupSpec``, |                   |
|                       | group 128)            |                   |
+-----------------------+-----------------------+-------------------+
| ``strength`` (λ)      | ``0.3``               | ``0.3``           |
+-----------------------+-----------------------+-------------------+
| ``teacher_kl_weight`` | ``0.4``               | ``0.4``           |
+-----------------------+-----------------------+-------------------+
| ``anchor_kl_weight``  | ``0.6``               | ``0.6``           |
+-----------------------+-----------------------+-------------------+
| ``ce_weight``         | ``0.2``               | ``0.2``           |
+-----------------------+-----------------------+-------------------+
| ``kd_alpha``          | ``1.0``               | ``1.0``           |
+-----------------------+-----------------------+-------------------+
| Steps / lr            | ``120`` / ``1e-4``    | ``70`` / ``3e-5`` |
+-----------------------+-----------------------+-------------------+
| Devices               | student on one GPU,   | same              |
|                       | teacher+anchor on a   |                   |
|                       | second GPU            |                   |
+-----------------------+-----------------------+-------------------+

Register the int3 scheme once before
``LLMTemplate.get(...).get_config(scheme="int3_wo_128", algorithm="awq")``:

.. code:: python

   from quark.torch import LLMTemplate
   from quark.torch.quantization.config.config import Int3PerGroupSpec, QLayerConfig

   LLMTemplate.register_scheme(
       "int3_wo_128",
       config=QLayerConfig(
           weight=Int3PerGroupSpec(
               ch_axis=-1, is_dynamic=False, scale_type="float", group_size=128
           ).to_quantization_spec()
       ),
   )

``resolve_hesitation_token_ids`` returns 49 ids on both the 1.5B and the
27B tokenizers. Assert that count before training.

Summary
-------

-  The teacher is a **frozen full-precision** model. The hesitation
   penalty is a constant subtracted from selected logits inside the
   loss.
-  The anchor is a **frozen copy of the starting quantized student**. It
   is not the live student.
-  Pass ``kd_alpha=1.0``. Cross-entropy is already inside
   ``OverthinkingLoss``.
-  Quantize before training. Call ``ModelQuantizer.freeze`` after
   training, then ``export_safetensors``.

Troubleshooting
~~~~~~~~~~~~~~~

-  **Fewer than 49 hesitation ids.** The tokenizer changed, or a
   no-space form was passed. Use the leading-space strings in
   ``HESITATION_WORDS`` as they are.
-  **Anchor KL is about zero.** The anchor is still the live student.
   Deepcopy the quantized student before training and freeze that copy.
-  **Exported weights are off the grid.** Freeze after training, not
   before. Train through the fake quantizers.
