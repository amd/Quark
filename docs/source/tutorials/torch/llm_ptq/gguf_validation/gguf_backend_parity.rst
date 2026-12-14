Evaluating a GGUF checkpoint through a Safetensors export
=========================================================

This tutorial dequantizes a GGUF checkpoint to a BF16 Hugging Face
checkpoint with ``quark-cli gguf-to-safetensors``, serves it with vLLM,
and evaluates it with lm-eval (GSM8K and GPQA-Diamond). Optionally, the
same GGUF can be evaluated directly with ``vllm-gguf-plugin`` and
``llama.cpp`` for backend parity.

Prerequisites
-------------

-  An AMD ROCm GPU (the original run used one MI355X, ``gfx950``) with
   enough memory for a BF16 copy of the model.
-  Docker, and the ``vllm/vllm-openai-rocm:qwen38-flash-next`` image (or
   another ROCm vLLM image that ships ``vllm`` and ``lm_eval``).
-  A local directory with the GGUF files, for example
   ``Qwen3.8-27B-UD-IQ1_M.gguf`` and ``Qwen3.8-27B-UD-Q4_K_M.gguf`` from
   ``unsloth/Qwen3.8-27B-GGUF``.
-  A Hugging Face token with access to the gated
   ```Idavidrein/gpqa`` <https://huggingface.co/datasets/Idavidrein/gpqa>`__
   dataset.
-  This repository checked out on the host.

Start the container and this notebook
-------------------------------------

Run this on the host. Every command below runs **inside** the container.

.. code:: bash

   docker run --rm -it --network host --ipc host \
       --device /dev/kfd --device /dev/dri --group-add video --group-add render \
       -e HF_TOKEN -e HIP_VISIBLE_DEVICES=0 \
       -v /path/to/quark:/quark -v /path/to/gguf:/gguf:ro -v /path/to/work:/work \
       --entrypoint bash vllm/vllm-openai-rocm:qwen38-flash-next \
       -c "pip install -q jupyterlab && jupyter lab --allow-root --no-browser --ip 0.0.0.0 --notebook-dir /quark/tutorials/torch/llm_ptq/gguf_validation"

1. Configuration
----------------

.. code:: ipython3

    import os
    
    os.environ.update(
        GGUF_DIR="/gguf",
        WORK="/work",
        GGUF_NAME="Qwen3.8-27B-UD-Q4_K_M",  # file name without .gguf
        TOKENIZER="Qwen/Qwen3.8-27B",
        MODEL_NAME="qwen38",
        EXPORT_DTYPE="bfloat16",
        SEED="1234",
        PORT="18000",
        PYTHONPATH="/quark",  # run Quark from the source tree; no install needed
        QUARK_DISABLE_VLLM_PLUGIN="1",
        VLLM_ROCM_USE_AITER="1",
        AITER_CONFIG_GEMM_BF16="/opt/aiter-qsa-pr4882/aiter/configs/bf16_tuned_gemm.csv",  # image-specific tuned GEMM table
    )
    assert os.environ.get("HF_TOKEN"), "Set HF_TOKEN when starting the container."

2. Install the pinned GGUF dependencies
---------------------------------------

``gguf-to-safetensors`` needs ``transformers>=5.17,<5.20`` and the
``gguf`` package, which the vLLM ROCm image does not ship (it has an
older ``transformers``), so the cell below installs the versions this
comparison was validated with (``transformers==5.17.0``,
``tokenizers==0.23.2``, ``gguf==0.19.0``). The CLI imports every
subcommand, so it also needs ``onnxruntime``. Quark runs straight from
the mounted source tree via ``PYTHONPATH``, so no ``pip install`` of
Quark (and no kernel build) is needed; the cell only stubs the generated
``quark/version.py``.

.. code:: bash

    %%bash
    set -euo pipefail
    # quark/version.py is generated at build time and gitignored; stub it for a source checkout
    [ -f /quark/quark/version.py ] || printf "__version__ = '0+src'\ngit_version = 'unknown'\n" > /quark/quark/version.py
    # The image ships an older transformers without GGUF support. quark-cli also imports its ONNX subcommand,
    # so onnxruntime is needed. --no-deps leaves the image's torch/vLLM stack untouched.
    pip install -q --user --no-deps transformers==5.17.0 tokenizers==0.23.2 gguf==0.19.0 "onnxruntime>=1.22.2,<=1.31.1"
    pip list 2>/dev/null | grep -iE "^(transformers|tokenizers|gguf|vllm|lm.eval) "
    python -m quark.experimental.cli.main gguf-to-safetensors --help

Output from the run above:

.. code:: text

   gguf                                     0.19.0
   lm_eval                                  0.4.12
   tokenizers                               0.23.2
   transformers                             5.17.0
   vllm                                     0.1.dev20052+gb0731de1c.rocm723 /workspace/wef-pr16-exact
   usage: quark-cli gguf-to-safetensors [-h] --model MODEL --gguf-file GGUF_FILE
                                        [--tokenizer TOKENIZER]
                                        [--dequant-device DEQUANT_DEVICE]
                                        [--dtype {bfloat16,float16,float32}]
                                        --output-dir OUTPUT_DIR
   options:
     -h, --help            show this help message and exit
     --model MODEL         Hugging Face model repository or local directory.
     --gguf-file GGUF_FILE
                           GGUF filename in --model, or a local GGUF path.
     --tokenizer TOKENIZER
                           Base Hugging Face model repository or local directory
                           containing canonical tokenizer files. Defaults to
                           --model.
     --dequant-device DEQUANT_DEVICE
                           Device map used for GGUF dequantization (default:
                           cuda; ROCm also uses the cuda device name). Use auto
                           to distribute a model across the visible devices.
     --dtype {bfloat16,float16,float32}
                           Storage/compute dtype for the exported checkpoint
                           (default: bfloat16).
     --output-dir OUTPUT_DIR
                           Empty directory for the exported checkpoint.
   [aiter] WARNING: NUMA balancing is enabled, which may cause errors. It is recommended to disable NUMA balancing by running "sudo sh -c 'echo 0 > /proc/sys/kernel/numa_balancing'" for more details: https://rocm.docs.amd.com/en/latest/how-to/system-optimization/mi300x.html#disable-numa-auto-balancing
   [aiter] import [module_aiter_core] under /usr/local/lib/python3.12/dist-packages/aiter/jit/module_aiter_core.so
   [QUARK-INFO]: Checking custom ops library ...
   [QUARK-INFO]: Compiling stable ABI custom ops extension via JIT. First-time compilation may take a few minutes...
   Successfully preprocessed all matching files.
   [QUARK-INFO]: Stable ABI custom ops JIT compilation complete.
   [QUARK-INFO]: PyTorch 2.12.0+git6bbd260: deferring torch-legacy build to first test consumer.
   [QUARK-INFO]: Registered 0 community passes: 
   [QUARK-INFO]: C++ kernel loading check start.
   [QUARK-INFO]: Compiling stable ABI hw_emulation extension via JIT. First-time compilation may take a few minutes...
   Successfully preprocessed all matching files.
   [QUARK-INFO]: Stable ABI hw_emulation JIT compilation complete.
   [QUARK-INFO]: C++ kernel loading/compilation is complete. Total time: 0.1832 seconds

3. Dequantize the GGUF to a Safetensors checkpoint
--------------------------------------------------

Hugging Face dequantizes the GGUF tensors on the GPU and writes a BF16
checkpoint. Tensor types Transformers cannot dequantize natively (for
example IQ1) fall back to the ``gguf`` package on the CPU.
``--tokenizer`` must point at the base model’s canonical tokenizer
files, and ``--output-dir`` must be empty.

.. code:: bash

    %%bash
    set -euo pipefail
    python -m quark.experimental.cli.main gguf-to-safetensors \
        --model "$GGUF_DIR" \
        --gguf-file "$GGUF_NAME.gguf" \
        --tokenizer "$TOKENIZER" \
        --dequant-device cuda \
        --dtype "$EXPORT_DTYPE" \
        --output-dir "$WORK/$GGUF_NAME-bf16"
    ls -lh "$WORK/$GGUF_NAME-bf16"

Output from the run above:

.. code:: text

   [aiter] WARNING: NUMA balancing is enabled, which may cause errors. It is recommended to disable NUMA balancing by running "sudo sh -c 'echo 0 > /proc/sys/kernel/numa_balancing'" for more details: https://rocm.docs.amd.com/en/latest/how-to/system-optimization/mi300x.html#disable-numa-auto-balancing
   [aiter] import [module_aiter_core] under /usr/local/lib/python3.12/dist-packages/aiter/jit/module_aiter_core.so
   [QUARK-INFO]: Checking custom ops library ...
   [QUARK-INFO]: Compiling stable ABI custom ops extension via JIT. First-time compilation may take a few minutes...
   Successfully preprocessed all matching files.
   [QUARK-INFO]: Stable ABI custom ops JIT compilation complete.
   [QUARK-INFO]: PyTorch 2.12.0+git6bbd260: deferring torch-legacy build to first test consumer.
   [QUARK-INFO]: Registered 0 community passes: 
   [QUARK-INFO]: C++ kernel loading check start.
   [QUARK-INFO]: Compiling stable ABI hw_emulation extension via JIT. First-time compilation may take a few minutes...
   Successfully preprocessed all matching files.
   [QUARK-INFO]: Stable ABI hw_emulation JIT compilation complete.
   [QUARK-INFO]: C++ kernel loading/compilation is complete. Total time: 0.1749 seconds
   [QUARK-INFO]: Loading and converting the GGUF checkpoint to bfloat16 on cuda ...
   [QUARK-INFO]: Registered gguf's CPU dequantizers for tensor types not native to Transformers: Q4_0, Q4_1, Q5_0, Q5_1, Q8_1, Q2_K, Q3_K, Q8_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, I8, I16, I32, I64, F64, IQ1_M, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0
   INFO:httpx:HTTP Request: HEAD https://huggingface.co/Qwen/Qwen3.8-27B/resolve/main/config.json "HTTP/1.1 307 Temporary Redirect"
   INFO:httpx:HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/Qwen/Qwen3.8-27B/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/config.json "HTTP/1.1 200 OK"
   INFO:httpx:HTTP Request: HEAD https://huggingface.co/Qwen/Qwen3.8-27B/resolve/main/tokenizer_config.json "HTTP/1.1 307 Temporary Redirect"
   INFO:httpx:HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/Qwen/Qwen3.8-27B/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/tokenizer_config.json "HTTP/1.1 200 OK"
   INFO:httpx:HTTP Request: HEAD https://huggingface.co/Qwen/Qwen3.8-27B/resolve/main/tokenizer_config.json "HTTP/1.1 307 Temporary Redirect"
   INFO:httpx:HTTP Request: HEAD https://huggingface.co/api/resolve-cache/models/Qwen/Qwen3.8-27B/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/tokenizer_config.json "HTTP/1.1 200 OK"
   INFO:httpx:HTTP Request: GET https://huggingface.co/api/models/Qwen/Qwen3.8-27B/tree/main/additional_chat_templates?recursive=false&expand=false "HTTP/1.1 404 Not Found"
   INFO:httpx:HTTP Request: GET https://huggingface.co/api/models/Qwen/Qwen3.8-27B/tree/main?recursive=true&expand=false "HTTP/1.1 200 OK"
   INFO:httpx:HTTP Request: GET https://huggingface.co/api/models/Qwen/Qwen3.8-27B "HTTP/1.1 200 OK"
   Loading weights: 100%|██████████| 851/851 [01:53<00:00,  7.47it/s]
   Writing model shards: 100%|██████████| 2/2 [00:27<00:00, 13.76s/it]
   [QUARK-INFO]: bfloat16 Safetensors checkpoint: /work/Qwen3.8-27B-UD-Q4_K_M-bf16
   total 51G
   -rw-r--r-- 1 14270 14270 8.8K Oct  9 16:49 chat_template.jinja
   -rw-r--r-- 1 14270 14270 2.6K Oct  9 16:49 config.json
   -rw-r--r-- 1 14270 14270  231 Oct  9 16:49 generation_config.json
   -rw------- 1 14270 14270  47G Oct  9 16:49 model-00001-of-00002.safetensors
   -rw------- 1 14270 14270 3.6G Oct  9 16:49 model-00002-of-00002.safetensors
   -rw-r--r-- 1 14270 14270  70K Oct  9 16:49 model.safetensors.index.json
   -rw-r--r-- 1 14270 14270  20M Oct  9 16:49 tokenizer.json
   -rw-r--r-- 1 14270 14270 1.1K Oct  9 16:49 tokenizer_config.json

4. Serve the exported checkpoint with vLLM
------------------------------------------

The server runs in the background and logs to
``$WORK/vllm-thinking.log``. Thinking mode is enabled for the first
evaluation.

.. code:: bash

    %%bash
    set -euo pipefail
    nohup vllm serve "$WORK/$GGUF_NAME-bf16" \
        --tokenizer "$WORK/$GGUF_NAME-bf16" --served-model-name "$MODEL_NAME" \
        --dtype "$EXPORT_DTYPE" --enforce-eager --seed "$SEED" \
        --max-model-len 8192 --gpu-memory-utilization 0.50 \
        --default-chat-template-kwargs '{"enable_thinking":true,"reasoning_effort":"low"}' \
        --port "$PORT" >"$WORK/vllm-thinking.log" 2>&1 &
    echo $! >"$WORK/vllm.pid"
    
    for _ in $(seq 1 180); do
        curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { echo "server is up"; exit 0; }
        sleep 5
    done
    echo "server failed; see $WORK/vllm-thinking.log" >&2
    exit 1

Output from the run above:

.. code:: text

   server is up

5. Evaluate with thinking enabled (GSM8K CoT, GPQA-Diamond CoT)
---------------------------------------------------------------

.. code:: bash

    %%bash
    set -euo pipefail
    for task in gsm8k_cot_zeroshot gpqa_diamond_cot_zeroshot; do
        lm_eval run --model local-chat-completions \
            --model_args "model=$MODEL_NAME,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$WORK/$GGUF_NAME-bf16,tokenizer_backend=huggingface,max_length=8192,max_gen_toks=4096,num_concurrent=16,timeout=1200,seed=$SEED" \
            --tasks "$task" --apply_chat_template \
            --gen_kwargs "temperature=0,do_sample=False,max_gen_toks=4096" \
            --seed "$SEED" --batch_size 1 --log_samples \
            --output_path "$WORK/results/$GGUF_NAME/thinking/$task"
    done

Output from the run above:

.. code:: text

   2026-10-09:16:51:21 INFO     [config.evaluate_config:307] Using default fewshot_as_multiturn=True.
   2026-10-09:16:51:25 INFO     [_cli.run:388] Selected Tasks: ['gsm8k_cot_zeroshot']
   2026-10-09:16:51:26 INFO     [evaluator:214] Setting random seed to 1234 | Setting numpy seed to 1234 | Setting torch manual seed to 1234 | Setting fewshot manual seed to 1234
   2026-10-09:16:51:26 WARNING  [evaluator:226] generation_kwargs: {'temperature': 0, 'do_sample': False, 'max_gen_toks': 4096} specified through cli, these settings will update set parameters in yaml tasks. Ensure 'do_sample=True' for non-greedy decoding!
   2026-10-09:16:51:26 INFO     [evaluator:239] Initializing local-chat-completions model, with arguments: {'model': 'qwen38', 'base_url': 'http://127.0.0.1:18000/v1/chat/completions', 'tokenizer': '/work/Qwen3.8-27B-UD-Q4_K_M-bf16', 'tokenizer_backend': 'huggingface', 'max_length': 8192, 'max_gen_toks': 4096, 'num_concurrent': 16, 'timeout': 1200, 'seed': 1234}
   2026-10-09:16:51:26 INFO     [models.api_models:179] Using max length 8192 - 1
   2026-10-09:16:51:26 INFO     [models.api_models:200] Using tokenizer huggingface
   Generating train split: 100%|██████████| 7473/7473 [00:00<00:00, 345327.92 examples/s]
   Generating test split: 100%|██████████| 1319/1319 [00:00<00:00, 772342.17 examples/s]
   2026-10-09:16:51:34 INFO     [evaluator_utils:446] Selected tasks:
   2026-10-09:16:51:34 INFO     [evaluator_utils:480] Task: gsm8k_cot_zeroshot (gsm8k/gsm8k-cot-zeroshot.yaml)
   2026-10-09:16:51:34 INFO     [evaluator:314] gsm8k_cot_zeroshot: Using gen_kwargs: {'until': ['Q:', '</s>', '<|im_end|>'], 'do_sample': False, 'temperature': 0, 'max_gen_toks': 4096}
   2026-10-09:16:51:34 INFO     [api.task:312] Building contexts for gsm8k_cot_zeroshot on rank 0...
   100%|██████████| 1319/1319 [00:00<00:00, 4477.16it/s]
   2026-10-09:16:51:34 INFO     [evaluator:585] Running generate_until requests
   2026-10-09:16:51:35 INFO     [models.api_models:747] Tokenized requests are disabled. Context + generation length is not checked.
   Requesting API: 100%|██████████| 1319/1319 [19:15<00:00,  1.14it/s]
   fatal: not a git repository (or any parent up to mount point /)
   Stopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).
   2026-10-09:17:10:51 INFO     [loggers.evaluation_tracker:247] Saving results aggregated
   2026-10-09:17:10:51 INFO     [loggers.evaluation_tracker:119] Saving per-task samples to /work/results/Qwen3.8-27B-UD-Q4_K_M/thinking/gsm8k_cot_zeroshot/qwen38/*.jsonl
   2026-10-09:17:10:52 INFO     [config.evaluate_config:307] Using default fewshot_as_multiturn=True.
   2026-10-09:17:10:55 INFO     [_cli.run:388] Selected Tasks: ['gpqa_diamond_cot_zeroshot']
   2026-10-09:17:10:57 INFO     [evaluator:214] Setting random seed to 1234 | Setting numpy seed to 1234 | Setting torch manual seed to 1234 | Setting fewshot manual seed to 1234
   2026-10-09:17:10:57 WARNING  [evaluator:226] generation_kwargs: {'temperature': 0, 'do_sample': False, 'max_gen_toks': 4096} specified through cli, these settings will update set parameters in yaml tasks. Ensure 'do_sample=True' for non-greedy decoding!
   2026-10-09:17:10:57 INFO     [evaluator:239] Initializing local-chat-completions model, with arguments: {'model': 'qwen38', 'base_url': 'http://127.0.0.1:18000/v1/chat/completions', 'tokenizer': '/work/Qwen3.8-27B-UD-Q4_K_M-bf16', 'tokenizer_backend': 'huggingface', 'max_length': 8192, 'max_gen_toks': 4096, 'num_concurrent': 16, 'timeout': 1200, 'seed': 1234}
   2026-10-09:17:10:57 INFO     [models.api_models:179] Using max length 8192 - 1
   2026-10-09:17:10:57 INFO     [models.api_models:200] Using tokenizer huggingface
   Generating train split: 100%|██████████| 198/198 [00:00<00:00, 10012.08 examples/s]
   Map: 100%|██████████| 198/198 [00:00<00:00, 4129.52 examples/s]
   2026-10-09:17:11:01 INFO     [evaluator_utils:446] Selected tasks:
   2026-10-09:17:11:01 INFO     [evaluator_utils:480] Task: gpqa_diamond_cot_zeroshot (gpqa/cot_zeroshot/gpqa_diamond_cot_zeroshot.yaml)
   2026-10-09:17:11:01 INFO     [evaluator:314] gpqa_diamond_cot_zeroshot: Using gen_kwargs: {'until': ['</s>'], 'do_sample': False, 'temperature': 0, 'max_gen_toks': 4096}
   2026-10-09:17:11:01 INFO     [api.task:312] Building contexts for gpqa_diamond_cot_zeroshot on rank 0...
   100%|██████████| 198/198 [00:00<00:00, 3626.31it/s]
   2026-10-09:17:11:01 INFO     [evaluator:585] Running generate_until requests
   2026-10-09:17:11:01 INFO     [models.api_models:747] Tokenized requests are disabled. Context + generation length is not checked.
   Requesting API: 100%|██████████| 198/198 [23:43<00:00,  7.19s/it]
   fatal: not a git repository (or any parent up to mount point /)
   Stopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).
   2026-10-09:17:34:46 INFO     [loggers.evaluation_tracker:247] Saving results aggregated
   2026-10-09:17:34:46 INFO     [loggers.evaluation_tracker:119] Saving per-task samples to /work/results/Qwen3.8-27B-UD-Q4_K_M/thinking/gpqa_diamond_cot_zeroshot/qwen38/*.jsonl
   local-chat-completions ({'model': 'qwen38', 'base_url': 'http://127.0.0.1:18000/v1/chat/completions', 'tokenizer': '/work/Qwen3.8-27B-UD-Q4_K_M-bf16', 'tokenizer_backend': 'huggingface', 'max_length': 8192, 'max_gen_toks': 4096, 'num_concurrent': 16, 'timeout': 1200, 'seed': 1234}), gen_kwargs: ({'temperature': 0, 'do_sample': False, 'max_gen_toks': 4096}), limit: None, num_fewshot: None, batch_size: 1
   |      Tasks       |Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
   |------------------|------:|----------------|-----:|-----------|---|-----:|---|-----:|
   |gsm8k_cot_zeroshot|      3|flexible-extract|     0|exact_match|↑  |0.8529|±  |0.0098|
   |                  |       |strict-match    |     0|exact_match|↑  |0.0432|±  |0.0056|
   local-chat-completions ({'model': 'qwen38', 'base_url': 'http://127.0.0.1:18000/v1/chat/completions', 'tokenizer': '/work/Qwen3.8-27B-UD-Q4_K_M-bf16', 'tokenizer_backend': 'huggingface', 'max_length': 8192, 'max_gen_toks': 4096, 'num_concurrent': 16, 'timeout': 1200, 'seed': 1234}), gen_kwargs: ({'temperature': 0, 'do_sample': False, 'max_gen_toks': 4096}), limit: None, num_fewshot: None, batch_size: 1
   |          Tasks          |Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
   |-------------------------|------:|----------------|-----:|-----------|---|-----:|---|-----:|
   |gpqa_diamond_cot_zeroshot|    2.2|flexible-extract|     0|exact_match|↑  |0.7020|±  |0.0326|
   |                         |       |strict-match    |     0|exact_match|↑  |0.1869|±  |0.0278|

6. Restart without thinking and evaluate GSM8K
----------------------------------------------

.. code:: bash

    %%bash
    set -euo pipefail
    kill "$(cat "$WORK/vllm.pid")"; sleep 10
    
    nohup vllm serve "$WORK/$GGUF_NAME-bf16" \
        --tokenizer "$WORK/$GGUF_NAME-bf16" --served-model-name "$MODEL_NAME" \
        --dtype "$EXPORT_DTYPE" --enforce-eager --seed "$SEED" \
        --max-model-len 8192 --gpu-memory-utilization 0.50 \
        --default-chat-template-kwargs '{"enable_thinking":false,"reasoning_effort":"low"}' \
        --port "$PORT" >"$WORK/vllm-no-thinking.log" 2>&1 &
    echo $! >"$WORK/vllm.pid"
    
    for _ in $(seq 1 180); do
        curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
        sleep 5
    done
    
    lm_eval run --model local-chat-completions \
        --model_args "model=$MODEL_NAME,base_url=http://127.0.0.1:$PORT/v1/chat/completions,tokenizer=$WORK/$GGUF_NAME-bf16,tokenizer_backend=huggingface,max_length=8192,max_gen_toks=4096,num_concurrent=16,timeout=1200,seed=$SEED" \
        --tasks gsm8k --apply_chat_template \
        --gen_kwargs "temperature=0,do_sample=False,max_gen_toks=4096" \
        --seed "$SEED" --batch_size 1 --log_samples \
        --output_path "$WORK/results/$GGUF_NAME/no-thinking/gsm8k"
    
    kill "$(cat "$WORK/vllm.pid")"

Output from the run above:

.. code:: text

   2026-10-09:17:35:37 INFO     [config.evaluate_config:307] Using default fewshot_as_multiturn=True.
   2026-10-09:17:35:40 INFO     [_cli.run:388] Selected Tasks: ['gsm8k']
   2026-10-09:17:35:41 INFO     [evaluator:214] Setting random seed to 1234 | Setting numpy seed to 1234 | Setting torch manual seed to 1234 | Setting fewshot manual seed to 1234
   2026-10-09:17:35:41 WARNING  [evaluator:226] generation_kwargs: {'temperature': 0, 'do_sample': False, 'max_gen_toks': 4096} specified through cli, these settings will update set parameters in yaml tasks. Ensure 'do_sample=True' for non-greedy decoding!
   2026-10-09:17:35:41 INFO     [evaluator:239] Initializing local-chat-completions model, with arguments: {'model': 'qwen38', 'base_url': 'http://127.0.0.1:18000/v1/chat/completions', 'tokenizer': '/work/Qwen3.8-27B-UD-Q4_K_M-bf16', 'tokenizer_backend': 'huggingface', 'max_length': 8192, 'max_gen_toks': 4096, 'num_concurrent': 16, 'timeout': 1200, 'seed': 1234}
   2026-10-09:17:35:41 INFO     [models.api_models:179] Using max length 8192 - 1
   2026-10-09:17:35:41 INFO     [models.api_models:200] Using tokenizer huggingface
   2026-10-09:17:35:45 INFO     [evaluator_utils:446] Selected tasks:
   2026-10-09:17:35:45 INFO     [evaluator_utils:480] Task: gsm8k (gsm8k/gsm8k.yaml)
   2026-10-09:17:35:45 INFO     [evaluator:314] gsm8k: Using gen_kwargs: {'until': ['Question:', '</s>', '<|im_end|>'], 'do_sample': False, 'temperature': 0, 'max_gen_toks': 4096}
   2026-10-09:17:35:45 INFO     [api.task:312] Building contexts for gsm8k on rank 0...
   100%|██████████| 1319/1319 [00:01<00:00, 782.43it/s]
   2026-10-09:17:35:47 INFO     [evaluator:585] Running generate_until requests
   2026-10-09:17:35:47 INFO     [models.api_models:747] Tokenized requests are disabled. Context + generation length is not checked.
   Requesting API: 100%|██████████| 1319/1319 [12:14<00:00,  1.80it/s]
   fatal: not a git repository (or any parent up to mount point /)
   Stopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).
   2026-10-09:17:48:02 INFO     [loggers.evaluation_tracker:247] Saving results aggregated
   2026-10-09:17:48:02 INFO     [loggers.evaluation_tracker:119] Saving per-task samples to /work/results/Qwen3.8-27B-UD-Q4_K_M/no-thinking/gsm8k/qwen38/*.jsonl
   local-chat-completions ({'model': 'qwen38', 'base_url': 'http://127.0.0.1:18000/v1/chat/completions', 'tokenizer': '/work/Qwen3.8-27B-UD-Q4_K_M-bf16', 'tokenizer_backend': 'huggingface', 'max_length': 8192, 'max_gen_toks': 4096, 'num_concurrent': 16, 'timeout': 1200, 'seed': 1234}), gen_kwargs: ({'temperature': 0, 'do_sample': False, 'max_gen_toks': 4096}), limit: None, num_fewshot: None, batch_size: 1
   |Tasks|Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
   |-----|------:|----------------|-----:|-----------|---|-----:|---|-----:|
   |gsm8k|      3|flexible-extract|     5|exact_match|↑  |0.9704|±  |0.0047|
   |     |       |strict-match    |     5|exact_match|↑  |0.9712|±  |0.0046|

Optional: compare against the raw GGUF
--------------------------------------

Run the same three evaluations against the unconverted GGUF to check
backend parity. Repeat steps 4-6 with the server command replaced by one
of the following; the lm-eval commands are unchanged. The
thinking/no-thinking chat template kwargs and ``--port`` stay the same.
These commands are not executed in this notebook.

**vllm-gguf-plugin** (pinned revision; also needs ``mmproj-BF16.gguf``
next to the GGUF files):

.. code:: bash

   git clone -q https://github.com/vllm-project/vllm-gguf-plugin.git /work/vllm-gguf-plugin
   git -C /work/vllm-gguf-plugin checkout -q --detach d4c1f0d082fc7cd4350da56689109a01c1f29d6c
   pip install -q --no-deps --no-build-isolation /work/vllm-gguf-plugin

   vllm serve "/gguf/$GGUF_NAME.gguf" --hf-config-path "$WORK/$GGUF_NAME-bf16" \
       --tokenizer "$WORK/$GGUF_NAME-bf16" --served-model-name "$MODEL_NAME" \
       --dtype "$EXPORT_DTYPE" --enforce-eager --seed "$SEED" --max-model-len 8192 \
       --gpu-memory-utilization 0.50 --limit-mm-per-prompt '{"image":0,"video":0}' \
       --default-chat-template-kwargs '{"enable_thinking":true,"reasoning_effort":"low"}' --port "$PORT"

**llama.cpp** (pinned revision; needs CMake and the ROCm toolchain):

.. code:: bash

   git clone -q https://github.com/ggml-org/llama.cpp.git /work/llama.cpp
   git -C /work/llama.cpp checkout -q --detach b96806d96061049a5b574269b049bf6241d63d46
   cmake -S /work/llama.cpp -B /work/llama-build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx950 \
       -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=ON -DCMAKE_BUILD_TYPE=Release
   cmake --build /work/llama-build --target llama-server --parallel "$(nproc)"

   /work/llama-build/bin/llama-server --model "/gguf/$GGUF_NAME.gguf" --alias "$MODEL_NAME" \
       --host 127.0.0.1 --port "$PORT" --ctx-size 65536 --parallel 8 --n-gpu-layers 999 \
       --seed "$SEED" --reasoning on --reasoning-effort low --reasoning-format none --jinja

Use ``--ctx-size 8192 --parallel 1 --reasoning off`` for the
non-thinking GSM8K run.

Reference results
-----------------

One full run of the steps above on a single MI355X (Q4_K_M, BF16 export
served by vLLM) gave: GSM8K thinking 85.29%, GSM8K no-thinking 97.04%
(``flexible-extract``), and GPQA-Diamond 70.2% with the packaged task
(``flexible-extract``; 18.7% ``strict-match``).

The table below holds results from an earlier full run of this
comparison on MI355X (``gfx950``), ROCm 7.2, with the pinned
``vllm-gguf-plugin`` and ``llama.cpp`` revisions above. These are saved
reference numbers, not the output of the cells above. GPQA-Diamond there
used a local copy of the task (``exact_match,answer-line``, all 198
examples), so its numbers can differ slightly from the packaged
``gpqa_diamond_cot_zeroshot`` task used in this notebook. GSM8K uses
``exact_match,flexible-extract`` over all 1,319 test examples;
“thinking” is ``gsm8k_cot_zeroshot`` (0-shot) and “no-thinking” is stock
``gsm8k`` (5-shot). All runs use ``temperature=0``, seed 1234, the
canonical ``Qwen/Qwen3.8-27B`` tokenizer, max model length 8192 and max
generation length 4096.

+--------------+--------------+--------+--------------+--------------+
| Model        | Backend      | GPQA-D | GSM8K        | GSM8K        |
|              |              |        | thinking     | no-thinking  |
+==============+==============+========+==============+==============+
| Qwen3.8-     | vLLM (BF16   | 23.74% | 82.49%       | 72.63%       |
| 27B-UD-IQ1_M | export)      |        |              |              |
+--------------+--------------+--------+--------------+--------------+
| Qwen3.8-     | vLLM GGUF    | 22.22% | 82.56%       | 74.45%       |
| 27B-UD-IQ1_M | plugin       |        |              |              |
+--------------+--------------+--------+--------------+--------------+
| Qwen3.8-     | llama.cpp    | 23.23% | 83.17%       | 74.07%       |
| 27B-UD-IQ1_M |              |        |              |              |
+--------------+--------------+--------+--------------+--------------+
| Qwen3.8-2    | vLLM (BF16   | 62.63% | 85.60%       | 97.19%       |
| 7B-UD-Q4_K_M | export)      |        |              |              |
+--------------+--------------+--------+--------------+--------------+
| Qwen3.8-2    | vLLM GGUF    | 62.12% | 85.52%       | 97.19%       |
| 7B-UD-Q4_K_M | plugin       |        |              |              |
+--------------+--------------+--------+--------------+--------------+
| Qwen3.8-2    | llama.cpp    | 61.11% | 85.37%       | 96.97%       |
| 7B-UD-Q4_K_M |              |        |              |              |
+--------------+--------------+--------+--------------+--------------+
