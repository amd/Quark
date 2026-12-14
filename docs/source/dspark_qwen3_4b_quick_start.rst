.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

.. _dspark-qwen3-4b-quick-start:

DSpark Qwen3-4B Quick Start
===========================

DSpark (`paper <https://arxiv.org/abs/2607.05147>`_,
`DeepSpec <https://github.com/deepseek-ai/DeepSpec>`_) is a speculative decoding
method whose draft generates a block of tokens in parallel. This quick start
trains a **cold-start** DSpark draft for ``Qwen/Qwen3-4B`` for ``training.n_epoch``
epochs, exports it, serves it with vLLM (method ``dspark``, K=7) on ROCm, and
measures acceptance length (AL), correctness and speedup.

An epoch is one pass over the whole data pool. Training does not export or
evaluate: it ends with the final checkpoint saved, and export and evaluation are
separate commands on the same run.

Replace ``<QWEN3_4B_DIR>`` (local BF16 snapshot), ``<RUN_ROOT>`` (run root),
``<RUN_DIR>`` (the run's directory), ``<EXPORT_DIR>`` (the exported draft under
``<RUN_DIR>/stages/main/exports/``) and ``<PORT>`` in the commands below.

Training data
-------------

The draft trains on Open-PerfectBlend (``mlabonne/open-perfectblend``, pinned
revision): about 1.42M conversations from eight sources covering math, code, chat
and instruction following. A ranked pool of 618,000 conversations and a separate
512-conversation dev set are drawn from it, and every user turn is answered again by
the target itself (non-thinking), so the draft learns the target's own outputs.

Step 1: target model and setup
------------------------------

.. code-block:: bash

   hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c \
       --local-dir <QWEN3_4B_DIR>

   # One time: TorchSpec checkout and ROCm image.
   python3 -m quark.experimental.speculative_decoding.setup \
       --method dspark --base_model <QWEN3_4B_DIR>

Step 2: data, controls and evaluation settings
----------------------------------------------

Build the data, run the controls and freeze the evaluation settings (the ``gate``
phase):

.. code-block:: bash

   python3 -m quark.experimental.speculative_decoding.run \
       --config recipes/dspark_qwen3_4b.yaml --base_model <QWEN3_4B_DIR> \
       training.output_dir=<RUN_ROOT> execution.phases=data,controls,gate

The data phase regenerates every conversation of the pool with the target on eight
generation servers. This dominates the cost and resumes where it stopped.

To skip the attention-backend calibration, see
`Optional: skip the attention-backend calibration`_.

Step 3: train
-------------

``training.n_epoch`` is the number of epochs, any integer of 1 or more. The recipe
sets 2:

.. code-block:: bash

   python3 -m quark.experimental.speculative_decoding.run \
       --config recipes/dspark_qwen3_4b.yaml --base_model <QWEN3_4B_DIR> \
       training.output_dir=<RUN_ROOT> training.n_epoch=2

The run trains ``training.n_epoch`` epochs on one learning-rate schedule and ends
with the final checkpoint saved for any later use. If it stops, re-run the same
command with ``execution.run_dir=<RUN_DIR>`` to resume from the last
checkpoint. Without it, the command starts a new run; a different ``training.n_epoch``
is always a new run.

For a cheaper run, lower ``data.pool_size`` (the recipe default is 618,000
conversations) and pass the same value on every command of this page, for example
``data.pool_size=150000 training.n_epoch=2``.

Step 4: export and evaluate
---------------------------

Export the final checkpoint, then evaluate the export. They are separate commands:

.. code-block:: bash

   python3 -m quark.experimental.speculative_decoding.run \
       --config recipes/dspark_qwen3_4b.yaml --base_model <QWEN3_4B_DIR> \
       training.output_dir=<RUN_ROOT> execution.run_dir=<RUN_DIR> \
       execution.phases=export

   python3 -m quark.experimental.speculative_decoding.run \
       --config recipes/dspark_qwen3_4b.yaml --base_model <QWEN3_4B_DIR> \
       training.output_dir=<RUN_ROOT> execution.run_dir=<RUN_DIR> \
       execution.phases=eval,report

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
       -v <QWEN3_4B_DIR>:/models/Qwen3-4B:ro -v <EXPORT_DIR>:/draft:ro \
       --entrypoint vllm \
       vllm/vllm-openai-rocm:nightly-rocm100-77154ca6116ae34cbfe314beef1016bde9b63989 \
       serve /models/Qwen3-4B --served-model-name qwen3-4b-dspark \
       --tensor-parallel-size 1 --max-model-len 16384 --host 127.0.0.1 --port <PORT> \
       --generation-config vllm \
       --default-chat-template-kwargs '{"enable_thinking": false}' \
       --no-enable-prefix-caching \
       --speculative-config '{"method": "dspark", "model": "/draft", "num_speculative_tokens": 7, "attention_backend": "TRITON_ATTN", "draft_sample_method": "greedy"}'

   curl -s http://127.0.0.1:<PORT>/v1/chat/completions -H 'Content-Type: application/json' -d '{
     "model": "qwen3-4b-dspark",
     "messages": [{"role": "user", "content": "Explain speculative decoding in two sentences."}],
     "chat_template_kwargs": {"enable_thinking": false},
     "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0, "max_tokens": 256}'

Keep ``enable_thinking: false`` in every request.

Results
-------

The draft below was trained on the first 150k conversations of the ranked pool
for two passes. ``data.pool_size=150000 training.n_epoch=2`` is a comparable run.

.. list-table:: DSpark result
   :header-rows: 1
   :widths: 40 60

   * - Measure
     - DSpark
   * - Training
     - 2,500 steps, 2 epochs over 150k conversations
   * - Task-macro acceptance length (AL)
     - 4.198
   * - Speedup at concurrency 1 / 8 / 32
     - 2.33x / 2.29x / 1.74x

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
