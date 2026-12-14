.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

.. _dflash2-qwen3-4b-quick-start:

DFlash2 Qwen3-4B Quick Start
============================

DFlash2 is a block-draft speculative decoding method: a draft proposes a whole
block of tokens in one pass and vLLM verifies them. This quick start trains a
**cold-start** DFlash2 draft for a local BF16 ``Qwen/Qwen3-4B`` target with
TorchSpec for ``training.n_epoch`` epochs, serves it with vLLM (method ``dflash``,
fixed K=7) on ROCm, and measures acceptance length (AL), correctness and speedup
against the target's own autoregressive baseline.

An epoch is one pass over the whole data pool. Training does not export or
evaluate: it ends with the final checkpoint saved, and export and evaluation are
separate commands on the same run.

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

Prepare the target
------------------

.. code-block:: bash

   hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c \
       --local-dir $PWD/Qwen3-4B

Train
-----

.. code-block:: bash

   # 1. One time: TorchSpec checkout and ROCm image.
   python3 -m quark.experimental.speculative_decoding.setup \
       --method dflash2 --base_model $PWD/Qwen3-4B

   # 2. Data (frozen pool, dev set and on-policy generations), controls and the
   #    evaluation settings, without training. The data phase regenerates every
   #    conversation of the pool and resumes where it stopped.
   python3 -m quark.experimental.speculative_decoding.run \
       --config recipes/dflash2_qwen3_4b.yaml --base_model $PWD/Qwen3-4B \
       training.output_dir=$PWD/dflash2_run execution.phases=data,controls,gate

   # 3. Train training.n_epoch epochs (the recipe sets 2). It opens a run and ends
   #    with the final checkpoint saved.
   python3 -m quark.experimental.speculative_decoding.run \
       --config recipes/dflash2_qwen3_4b.yaml --base_model $PWD/Qwen3-4B \
       training.output_dir=$PWD/dflash2_run training.n_epoch=2

``training.n_epoch`` is any integer of 1 or more, trained on one learning-rate
schedule. If the run stops, re-run the same command with
``execution.run_dir=$RUN_DIR`` (below) to resume from the last checkpoint. Without
it, the command starts a new run; a different ``training.n_epoch`` is always a new run.

For a cheaper run, lower ``data.pool_size`` (the recipe default is 618,000
conversations) and pass the same value on every command of this page, for example
``data.pool_size=150000 training.n_epoch=2``.

Export and evaluate
-------------------

Export the final checkpoint, then evaluate the export. They are separate commands
on the run's directory:

.. code-block:: bash

   # The run directory created by the train command (newest first).
   RUN_DIR=$(ls -dt $PWD/dflash2_run/dflash2/lineages/* | head -1)

   python3 -m quark.experimental.speculative_decoding.run \
       --config recipes/dflash2_qwen3_4b.yaml --base_model $PWD/Qwen3-4B \
       training.output_dir=$PWD/dflash2_run execution.run_dir=$RUN_DIR \
       execution.phases=export

   python3 -m quark.experimental.speculative_decoding.run \
       --config recipes/dflash2_qwen3_4b.yaml --base_model $PWD/Qwen3-4B \
       training.output_dir=$PWD/dflash2_run execution.run_dir=$RUN_DIR \
       execution.phases=eval,report

Evaluation runs on Spec-Bench by default: 480 prompts in six categories (multi-turn
conversation, translation, summarization, question answering, math reasoning and
retrieval-augmented generation); the 80 conversation prompts are evaluated over both
turns. Choose another evaluation suite with ``gate.suite=<name>``. The checkpoint is
not tied to a suite, so the same export can be evaluated on several. The report gives
the acceptance length per category and overall, the speedup at each concurrency, and the correctness checks.

Deploy with vLLM
----------------

Serve the export of the run you evaluated:

.. code-block:: bash

   RUN_DIR=$(ls -dt $PWD/dflash2_run/dflash2/lineages/* | head -1)
   EXPORT=$(ls -d $RUN_DIR/stages/main/exports/* | head -1)

   docker run -d --name "qsd-$USER-dflash2-serve" \
       --device=/dev/kfd --device=/dev/dri --group-add video \
       --group-add "$(getent group render | cut -d: -f3)" \
       --ipc=host --network=host --shm-size 64G --security-opt seccomp=unconfined \
       -e CUDA_VISIBLE_DEVICES=0 -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_ROCM_USE_AITER=0 \
       -e HF_HUB_OFFLINE=1 \
       -v $PWD/Qwen3-4B:$PWD/Qwen3-4B:ro -v $EXPORT:$EXPORT:ro \
       --entrypoint vllm \
       vllm/vllm-openai-rocm@sha256:7164f874815b44cfd639126cee25d80a5c4872a6f8e59c4495a2b172cc7e5d15 \
       serve $PWD/Qwen3-4B --served-model-name qwen3-4b-dflash2 \
       --tensor-parallel-size 1 --max-model-len 16384 --host 127.0.0.1 --port 8000 \
       --generation-config vllm \
       --default-chat-template-kwargs '{"enable_thinking": false}' \
       --no-enable-prefix-caching \
       --speculative-config "{\"method\": \"dflash\", \"model\": \"$EXPORT\", \"num_speculative_tokens\": 7, \"attention_backend\": \"TRITON_ATTN\", \"draft_sample_method\": \"greedy\"}"

   curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
     "model": "qwen3-4b-dflash2",
     "messages": [{"role": "user", "content": "Explain speculative decoding in two sentences."}],
     "chat_template_kwargs": {"enable_thinking": false},
     "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0, "max_tokens": 256}'

Keep every flag. The draft is for non-thinking traffic only: send no system
prompt and keep ``enable_thinking: false`` in every request. Remove the server
with ``docker rm -f "qsd-$USER-dflash2-serve"``.
