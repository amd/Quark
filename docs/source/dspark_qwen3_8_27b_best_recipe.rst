.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

.. _dspark-qwen3-8-27b-best-recipe:

DSpark Qwen3.8-27B Best Recipe
==============================

Train a **cold-start** DSpark draft for a local BF16 ``Qwen/Qwen3.8-27B`` target
on the whole Tulu 3 SFT mixture for ``training.n_epoch`` epochs, export it, serve
it with vLLM speculative decoding (method ``dspark``, fixed K=7) on ROCm, and
measure acceptance length (AL), correctness and speedup against the target's own
autoregressive baseline.

An epoch is one pass over the whole data pool. Training does not export or
evaluate: it ends with the final checkpoint saved, and export and evaluation are
separate commands on the same run. The Python CLI drives every phase; ``run.sh`` in
the example directory only forwards to it with
``--config recipes/dspark_qwen3_8_27b_tulu3.yaml``.

Replace ``<QWEN3_8_27B_DIR>`` (local BF16 snapshot), ``<RUN_ROOT>`` (run root),
``<RUN_DIR>`` (the run's directory), ``<EXPORT_DIR>`` (the exported draft under
``<RUN_DIR>/stages/main/exports/``) and ``<PORT>`` in the commands below.

Training data
-------------

The draft trains on the Tulu 3 SFT mixture (``allenai/tulu-3-sft-mixture``, pinned
revision): about 939k conversations from 19 subsets covering chat, math, code,
instruction following and safety. The non-commercial No Robots subset is excluded.
Conversations are deduplicated by their first user turn; 512 form a dev set and the
other 852,398 the training pool. Every user turn is answered again by the target
itself (non-thinking), so the draft learns the target's own outputs. Check the
subsets' licenses before publishing a trained draft.

Step 1: target model and setup
------------------------------

.. code-block:: bash

   hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 \
       --local-dir <QWEN3_8_27B_DIR>

   cd examples/experimental/speculative_decoding/dspark/qwen3_8_27b_best_recipe

   # One time: TorchSpec checkout, ROCm image, check of the downloaded model.
   bash run.sh setup --base_model <QWEN3_8_27B_DIR>

Step 2: data, controls and evaluation settings
----------------------------------------------

Build the data, run the controls and freeze the evaluation settings (the ``gate``
phase):

.. code-block:: bash

   bash run.sh --base_model <QWEN3_8_27B_DIR> training.output_dir=<RUN_ROOT> \
       execution.phases=data,controls,gate

The data phase regenerates all ~852k conversations of the Tulu 3 pool with the target
on eight generation servers. This dominates the cost and resumes where it stopped.
To skip the attention-backend calibration, see
`Optional: skip the attention-backend calibration`_.

Step 3: train
-------------

``training.n_epoch`` is the number of epochs over the whole pool, any integer of 1 or
more. The recipe sets 3:

.. code-block:: bash

   bash run.sh --base_model <QWEN3_8_27B_DIR> training.output_dir=<RUN_ROOT> \
       training.n_epoch=3

The run trains ``training.n_epoch`` epochs on one learning-rate schedule and ends
with the final checkpoint saved for any later use. If it stops, re-run the same
command with ``execution.run_dir=<RUN_DIR>`` to resume from the last checkpoint:

.. code-block:: bash

   bash run.sh --base_model <QWEN3_8_27B_DIR> training.output_dir=<RUN_ROOT> \
       training.n_epoch=3 execution.run_dir=<RUN_DIR>

Without ``execution.run_dir``, a train command starts a new run; a different
``training.n_epoch`` is always a new run.

Step 4: export and evaluate
---------------------------

Export the final checkpoint, then evaluate the export. They are separate commands:

.. code-block:: bash

   bash run.sh --base_model <QWEN3_8_27B_DIR> training.output_dir=<RUN_ROOT> \
       execution.run_dir=<RUN_DIR> execution.phases=export

   bash run.sh --base_model <QWEN3_8_27B_DIR> training.output_dir=<RUN_ROOT> \
       execution.run_dir=<RUN_DIR> execution.phases=eval,report

A run whose training criteria failed is neither exported nor evaluated. Outputs and
reports are under ``<RUN_ROOT>/dspark/``.

Evaluation runs on Spec-Bench by default: 480 prompts in six categories (multi-turn
conversation, translation, summarization, question answering, math reasoning and
retrieval-augmented generation); the 80 conversation prompts are evaluated over both
turns. Choose another evaluation suite with ``gate.suite=<name>``. The checkpoint is
not tied to a suite, so the same export can be evaluated on several. The report gives
the acceptance length per category and overall, the speedup at each concurrency, and
the correctness checks.

Deploy with vLLM
----------------

.. code-block:: bash

   docker run -d --name "qsd-$USER-dspark-serve" \
       --device=/dev/kfd --device=/dev/dri --group-add video \
       --group-add "$(getent group render | cut -d: -f3)" \
       --ipc=host --network=host --shm-size 64G --security-opt seccomp=unconfined \
       -e CUDA_VISIBLE_DEVICES=0 -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_ROCM_USE_AITER=0 \
       -e HF_HUB_OFFLINE=1 \
       -v <QWEN3_8_27B_DIR>:/models/Qwen3.8-27B:ro -v <EXPORT_DIR>:/draft:ro \
       --entrypoint vllm \
       vllm/vllm-openai-rocm:nightly-rocm100-77154ca6116ae34cbfe314beef1016bde9b63989 \
       serve /models/Qwen3.8-27B --served-model-name qwen3-8-27b-dspark \
       --tensor-parallel-size 1 --max-model-len 16384 --host 127.0.0.1 --port <PORT> \
       --generation-config vllm \
       --default-chat-template-kwargs '{"enable_thinking": false}' \
       --no-enable-prefix-caching \
       --language-model-only \
       --speculative-config '{"method": "dspark", "model": "/draft", "num_speculative_tokens": 7, "attention_backend": "TRITON_ATTN", "draft_sample_method": "greedy"}'

   curl -s http://127.0.0.1:<PORT>/v1/chat/completions -H 'Content-Type: application/json' -d '{
     "model": "qwen3-8-27b-dspark",
     "messages": [{"role": "user", "content": "Explain speculative decoding in two sentences."}],
     "chat_template_kwargs": {"enable_thinking": false},
     "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0, "presence_penalty": 1.5,
     "max_tokens": 256}'

Keep every flag, including ``--language-model-only`` (the vision tower is never
loaded), and keep ``enable_thinking: false`` in every request. Remove the server with
``docker rm -f "qsd-$USER-dspark-serve"``.

Result
------

K=7, with ``training.n_epoch=3``:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Metric
     - Value
   * - Acceptance length (AL)
     - 3.76
   * - Speedup over the autoregressive baseline
     - 2.37x

Per-position acceptance rate, positions 1 to 7:

.. list-table::
   :header-rows: 1

   * - 1
     - 2
     - 3
     - 4
     - 5
     - 6
     - 7
   * - 0.782
     - 0.583
     - 0.434
     - 0.332
     - 0.260
     - 0.207
     - 0.167

Optional: skip the attention-backend calibration
------------------------------------------------

To use known attention backends instead of measuring them in Step 2, write this file
before Step 2, naming a backend for both the baseline and the speculative server:

.. code-block:: bash

   mkdir -p <RUN_ROOT>/dspark/gate/spec-bench
   cat > <RUN_ROOT>/dspark/gate/spec-bench/serving_backends.json <<'EOF'
   {"baseline": {"attention_backend": "<BASELINE_BACKEND>", "aiter": null},
    "spec": {"attention_backend": "<SPEC_BACKEND>", "aiter": null}}
   EOF

The ``spec-bench`` directory is the evaluation suite; if you set ``gate.suite``,
use that name instead.
