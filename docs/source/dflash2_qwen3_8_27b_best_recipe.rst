.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

.. _dflash2-qwen3-8-27b-best-recipe:

DFlash2 Qwen3.8-27B Best Recipe
===============================

Train a **cold-start** DFlash2 draft for a local BF16 ``Qwen/Qwen3.8-27B`` target for
``training.n_epoch`` epochs with TorchSpec, serve it with vLLM speculative decoding
(method ``dflash``, fixed K=7) on ROCm, and measure acceptance length (AL), correctness
and speedup against the target's own autoregressive baseline.

An epoch is one pass over the whole data pool. Training does not export or
evaluate: it ends with the final checkpoint saved, and export and evaluation are
separate commands on the same run. The Python CLI drives every phase; ``run.sh`` in
the example directory only forwards to it with ``--config recipes/dflash2_qwen3_8_27b.yaml``.

Replace ``<QWEN3_8_27B_DIR>`` (local BF16 snapshot) and ``<RUN_ROOT>`` (run root) in the
commands below. ``RUN_DIR`` is the run's directory, ``<RUN_ROOT>/dflash2/lineages/<id>``,
created by the train command.

Training data
-------------

The draft trains on DFlash2's own frozen mixture, weighted chat 18% / math 39% /
code 39% / instruction following 4%. About a third comes from five subsets of the
Tulu 3 SFT mixture (``allenai/tulu-3-sft-mixture``: WildChat, Persona math, Persona
code, Persona instruction following and Evol CodeAlpaca); the rest comes from
UltraChat, UltraFeedback, Orca-Math, NuminaMath-CoT, MetaMathQA, OpenCodeInstruct,
Magicoder OSS-Instruct and self-oss-instruct, each at a pinned revision. A ranked pool
of 618,000 conversations and a separate 512-conversation dev set are drawn from it,
and every user turn is answered again by the target itself (non-thinking, up to 8,192
tokens). Prompts that overlap an evaluation suite are removed from the pool.

Step 1: target model and setup
------------------------------

.. code-block:: bash

   hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 \
       --local-dir <QWEN3_8_27B_DIR>

   cd examples/experimental/speculative_decoding/dflash2/qwen3_8_27b_best_recipe

   # One time: TorchSpec checkout, ROCm image, check of the downloaded model.
   bash run.sh setup --base_model <QWEN3_8_27B_DIR>

Step 2: data, controls and evaluation settings
----------------------------------------------

Build the data, run the controls and freeze the evaluation settings (the ``gate``
phase), without training:

.. code-block:: bash

   bash run.sh --base_model <QWEN3_8_27B_DIR> training.output_dir=<RUN_ROOT> \
       execution.phases=data,controls,gate

Step 3: train
-------------

``training.n_epoch`` is the number of epochs over the whole pool, any integer of 1 or
more. The recipe sets 3:

.. code-block:: bash

   bash run.sh --base_model <QWEN3_8_27B_DIR> training.output_dir=<RUN_ROOT> \
       training.n_epoch=3

The run trains ``training.n_epoch`` epochs on one learning-rate schedule and ends with
the final checkpoint saved for any later use. If it stops, re-run the same command with
``execution.run_dir`` set to the run's directory (the newest one below) to resume from
the last checkpoint:

.. code-block:: bash

   RUN_DIR=$(ls -dt <RUN_ROOT>/dflash2/lineages/* | head -1)
   bash run.sh --base_model <QWEN3_8_27B_DIR> training.output_dir=<RUN_ROOT> \
       training.n_epoch=3 execution.run_dir=$RUN_DIR

Without ``execution.run_dir``, a train command starts a new run; a different
``training.n_epoch`` is always a new run. For a cheaper run, lower ``data.pool_size``
(the default is 618,000 conversations) and pass the same value on every command.

Step 4: export and evaluate
---------------------------

Export the final checkpoint, then evaluate the export. They are separate commands on
the run's directory:

.. code-block:: bash

   RUN_DIR=$(ls -dt <RUN_ROOT>/dflash2/lineages/* | head -1)

   bash run.sh --base_model <QWEN3_8_27B_DIR> training.output_dir=<RUN_ROOT> \
       execution.run_dir=$RUN_DIR execution.phases=export

   bash run.sh --base_model <QWEN3_8_27B_DIR> training.output_dir=<RUN_ROOT> \
       execution.run_dir=$RUN_DIR execution.phases=eval,report

Evaluation runs on Spec-Bench by default: 480 prompts in six categories (multi-turn
conversation, translation, summarization, question answering, math reasoning and
retrieval-augmented generation); the 80 conversation prompts are evaluated over both
turns. Choose another evaluation suite with ``gate.suite=<name>``. The checkpoint is
not tied to a suite, so the same export can be evaluated on several. The report gives
the acceptance length per category and overall, the speedup at each concurrency, and
the correctness checks.

Deploy with vLLM
----------------

Serve the export of the run you evaluated:

.. code-block:: bash

   RUN_DIR=$(ls -dt <RUN_ROOT>/dflash2/lineages/* | head -1)
   EXPORT=$(ls -d $RUN_DIR/stages/main/exports/* | head -1)

   docker run -d --name "qsd-$USER-dflash2-serve" \
       --device=/dev/kfd --device=/dev/dri --group-add video \
       --group-add "$(getent group render | cut -d: -f3)" \
       --ipc=host --network=host --shm-size 64G --security-opt seccomp=unconfined \
       -e CUDA_VISIBLE_DEVICES=0 -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_ROCM_USE_AITER=0 \
       -e HF_HUB_OFFLINE=1 \
       -v <QWEN3_8_27B_DIR>:<QWEN3_8_27B_DIR>:ro -v $EXPORT:$EXPORT:ro \
       --entrypoint vllm \
       vllm/vllm-openai-rocm@sha256:7164f874815b44cfd639126cee25d80a5c4872a6f8e59c4495a2b172cc7e5d15 \
       serve <QWEN3_8_27B_DIR> --served-model-name qwen3-8-27b-dflash2 \
       --tensor-parallel-size 1 --max-model-len 16384 --host 127.0.0.1 --port 8000 \
       --generation-config vllm \
       --default-chat-template-kwargs '{"enable_thinking": false}' \
       --no-enable-prefix-caching \
       --language-model-only \
       --speculative-config "{\"method\": \"dflash\", \"model\": \"$EXPORT\", \"num_speculative_tokens\": 7, \"attention_backend\": \"TRITON_ATTN\", \"draft_sample_method\": \"greedy\"}"

   curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
     "model": "qwen3-8-27b-dflash2",
     "messages": [{"role": "user", "content": "Explain speculative decoding in two sentences."}],
     "chat_template_kwargs": {"enable_thinking": false},
     "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0, "max_tokens": 256}'

Keep every flag, including ``--language-model-only`` (the vision tower is never loaded).
The draft is for non-thinking traffic only: send no system prompt and keep
``enable_thinking: false`` in every request. Remove the server with
``docker rm -f "qsd-$USER-dflash2-serve"``.

Result
------

A draft trained with this recipe, served with vLLM (method ``dflash``, K=7), reached an
acceptance length (AL) of 3.67 and a speedup of 2.31x over the target's own autoregressive
baseline. The acceptance rate at each draft position:

.. list-table::
   :header-rows: 1

   * - Position
     - 1
     - 2
     - 3
     - 4
     - 5
     - 6
     - 7
   * - Acceptance rate
     - 0.781
     - 0.568
     - 0.415
     - 0.312
     - 0.244
     - 0.194
     - 0.158
