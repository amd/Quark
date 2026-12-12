Per-Token Embedding Tables for Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash
=========================================================================

.. container:: alert alert-block alert-info

   NOTE This tutorial can be downloaded for local execution on a Jupyter
   Notebook environment. Click here to download the source file.

Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash add an embedding that is read
from a large hashed n-gram table at every position. This tutorial shows
how to replace that table with a small per-token table:

-  **Qwen3.8-Flash-Next:** the 102.4 GB PLE n-gram table becomes a 1.27
   GB per-token table, which also works with an AMD Quark quantized
   checkpoint;
-  **DeepSeek-V4.1-Flash:** the two Engram n-gram tables (202.8 GB
   together) become two “Token Engram” tables of 1.218 GB each.

You will learn how to:

-  compute the per-token table from a calibration corpus, on CPU,
   without running the model;
-  validate the table (structure, coverage, agreement with a brute-force
   reference);
-  write a checkpoint that uses the table (Qwen3.8-Flash-Next: BF16 or
   Quark-quantized; DeepSeek-V4.1-Flash: a serving checkpoint without
   the n-gram tables);
-  serve the result with vLLM.

**How to run this notebook**

-  Select the model in Section 1 and run every cell in order from the
   top: later cells use variables of earlier ones, and the cells of the
   other model’s subsections do nothing. Restart the kernel when you
   change ``MODEL``.
-  Qwen3.8-Flash-Next uses Sections 2.1, 4.1, 5.1, 7.1, 8.1, 9.1 and
   10.1. DeepSeek-V4.1-Flash uses Sections 2.2, 4.2, 5.2, 7.2, 8.2, 9.2
   and 10.2. The other sections are shared.
-  The demo uses a small stand-in checkpoint and about 2M public tokens
   and finishes in a few minutes per model on a CPU. It writes up to 5
   GB into ``per_token_table_demo/`` next to the notebook; delete that
   folder when you are done and do not commit it.
-  Stop before Section 8: its cells need the full-size checkpoints.
-  The documentation build does not execute the cells. The output of
   every demo cell is shown below it under “Expected output”.
-  The expected output is standard output only, without log messages and
   progress bars, from a CPU run with the tested versions
   (Prerequisites). Other package versions can print other sums and
   hashes.

Assumed knowledge: Python, NumPy, Hugging Face checkpoints (safetensors
shards and ``model.safetensors.index.json``), the basic AMD Quark flow
(``LLMTemplate``, ``ModelQuantizer``, ``export_safetensors``), and the
BF16, FP8 E4M3 and E8M0 (power-of-two scale) number formats.

Overview
--------

**The hashed n-gram lookup.** At every position, both models read rows
of a hashed n-gram table, concatenate them into a lookup output ``E``,
and feed ``E`` to the rest of the module:

+-----------------------+-----------------------+-----------------------+
|                       | Qwen3.8-Flash-Next    | DeepSeek-V4.1-Flash   |
+=======================+=======================+=======================+
| Module                | PLE (per-layer        | Engram in decoder     |
|                       | embedding) in decoder | layers 1 and 14       |
|                       | layer index 1         |                       |
|                       | (``                   |                       |
|                       | ple_layer_ids: [2]``, |                       |
|                       | 1-based)              |                       |
+-----------------------+-----------------------+-----------------------+
| Rows read per         | 16 heads: 0-7 hash    | 24 heads: 8 each for  |
| position              | ``(x_i, x_{i-1})``,   | the 2-, 3- and 4-gram |
|                       | 8-15 hash             | of compressed token   |
|                       | ``(x_i                | ids                   |
|                       | , x_{i-1}, x_{i-2})`` |                       |
+-----------------------+-----------------------+-----------------------+
| Lookup output ``E``   | 16 x 160 = 2,560 BF16 | 24 x 256 = 6,144      |
|                       | values                | values per layer (FP8 |
|                       |                       | E4M3, one E8M0 scale  |
|                       |                       | per 32 values)        |
+-----------------------+-----------------------+-----------------------+
| Table size            | 320,001,536 rows      | about 384M rows and   |
|                       | (320,001,446 hashed   | 101.4 GB per layer,   |
|                       | rows plus 90 padding  | 202.8 GB together     |
|                       | rows), 102.4 GB       | (about 40% of the 510 |
|                       | (about 28% of the     | GB checkpoint)        |
|                       | parameters)           |                       |
+-----------------------+-----------------------+-----------------------+
| After the lookup      | key/value             | bias-free projection  |
|                       | projections, gate and | ``wkv``, gate,        |
|                       | convolution of the    | residual add          |
|                       | PLE layer             |                       |
+-----------------------+-----------------------+-----------------------+

**The per-token table ``U``.** The per-token mode replaces only the
hashed lookup by a row keyed by the current token:

-  ``U[c]`` is the mean of ``E`` over all calibration positions whose
   current token is ``c`` (Qwen3.8-Flash-Next: the token id;
   DeepSeek-V4.1-Flash: the compressed id of the token, Section 2);
-  classes that never occur in the calibration corpus get a fill row:
   the per-head mean of the n-gram table (Qwen3.8-Flash-Next) or the
   global mean of ``E`` over all calibration positions
   (DeepSeek-V4.1-Flash);
-  everything after the lookup is unchanged.

``U[c]`` is the least-squares token-only approximation of ``E`` on the
calibration corpus: it keeps the token-dependent part of the n-gram
embedding and drops the context-dependent part. For DeepSeek-V4.1-Flash,
because ``wkv`` is linear and has no bias, the key and value computed
from ``U`` are the conditional means of the original key and value given
the token.

+-----------------------+-----------------------+-----------------------+
|                       | Qwen3.8-Flash-Next    | DeepSeek-V4.1-Flash   |
+=======================+=======================+=======================+
| Per-token table       | ``per                 | ``U_L1_bf16.npy`` and |
|                       | _token_table.weight`` | ``U_L14_bf16.npy``,   |
|                       | [248,320, 2,560]      | each [99,092, 24,     |
|                       | BF16, 1.27 GB         | 256] BF16 (stored as  |
|                       |                       | ``uint16`` bits),     |
|                       |                       | 1.218 GB              |
+-----------------------+-----------------------+-----------------------+
| Checkpoint            | BF16: about 360 GB -> | about 510 GB -> about |
|                       | 258.87 GB             | 310 GB                |
+-----------------------+-----------------------+-----------------------+
| Memory at load        | BF16, tensor parallel | tensor parallel 2:    |
|                       | 4: 85.42 -> 62.77 GiB | 141.12 GiB per GPU    |
|                       | per GPU               | plus 47.21 GiB of     |
|                       |                       | pinned host memory    |
|                       |                       | per rank (tables      |
|                       |                       | offloaded to the      |
|                       |                       | host) -> 142.25 GiB   |
|                       |                       | per GPU, no host      |
|                       |                       | tables                |
+-----------------------+-----------------------+-----------------------+

**No forward pass is needed.** ``E`` depends only on the token ids and
on the n-gram table. The build recomputes the model’s hash for every
corpus position, reads the rows directly from the memory-mapped
safetensors files and averages them per class. It runs on CPU; no GPU
and no other weight is involved.

**Relation to AMD Quark.**

-  Qwen3.8-Flash-Next: the Quark ``qwen4_exp`` template excludes
   ``*.ple.*`` from quantization, so the n-gram table stays BF16 in a
   Quark export. The per-token table is computed from the original table
   and installed into the BF16 or the Quark-quantized checkpoint after
   export (Section 7.1).
-  DeepSeek-V4.1-Flash: AMD Quark has no template for this model yet,
   and this tutorial does not quantize it. The FP8 linear layers and FP4
   routed experts stay as released; the tables are separate BF16 files
   that vLLM loads next to the checkpoint. The build reads only the
   Engram tables, so it does not depend on how the rest of the
   checkpoint is quantized, as long as the Engram tables are the
   original ones.

Prerequisites
-------------

+-----------------------+-----------------------+-----------------------+
| Path                  | Hardware              | Data                  |
+=======================+=======================+=======================+
| Demo (this notebook)  | CPU;                  | about 45 MB           |
|                       | Qwen3.8-Flash-Next: 4 | (Qwen3.8-Flash-Next)  |
|                       | GB RAM, 1 GB of free  | or 15 MB              |
|                       | disk;                 | (DeepSeek-V4.1-Flash) |
|                       | DeepSeek-V4.1-Flash:  | of downloads:         |
|                       | 16 GB RAM (peak about | configuration,        |
|                       | 14 GB), 5 GB of free  | tokenizer, model      |
|                       | disk                  | reference code, small |
|                       |                       | datasets              |
+-----------------------+-----------------------+-----------------------+
| Full-size             | CPU (16 cores         | the original          |
| Qwen3.8-Flash-Next    | recommended), 128 GB  | checkpoint (about 360 |
| table                 | RAM or more           | GB, of which the      |
|                       | recommended           | n-gram table is 102.4 |
|                       |                       | GB and is read once), |
|                       |                       | a calibration corpus  |
+-----------------------+-----------------------+-----------------------+
| Full-size             | CPU (16 or more       | ``config.json``,      |
| DeepSeek-V4.1-Flash   | cores), 256 GB RAM or | ``tokenizer.json``    |
| tables                | more recommended (to  | and the two shards    |
|                       | keep both table       | with the Engram       |
|                       | shards in the page    | tables (203 GB), a    |
|                       | cache)                | calibration corpus    |
+-----------------------+-----------------------+-----------------------+
| Serving               | four AMD Instinct     | the per-token         |
| Qwen3.8-Flash-Next    | MI355X GPUs for BF16, | checkpoint            |
|                       | one for the AWQ uint4 |                       |
|                       | checkpoint            |                       |
+-----------------------+-----------------------+-----------------------+
| Serving               | two AMD Instinct      | the checkpoint        |
| DeepSeek-V4.1-Flash   | MI355X GPUs (tensor   | without the n-gram    |
|                       | parallel 2)           | tables (about 307.5   |
|                       |                       | GB) plus the two      |
|                       |                       | table files           |
+-----------------------+-----------------------+-----------------------+

Serving needs vLLM changes that are not public yet (Section 9).

Installation
~~~~~~~~~~~~

The notebook imports the helper module ``per_token_table.py``. It is in
the same folder as this notebook in the AMD Quark repository; if you
downloaded only the notebook, also download
`per_token_table.py <https://github.com/amd/Quark/blob/release/@version@/tutorials/torch/llm_ptq/per_token_table/per_token_table.py>`__
into the folder of the notebook.

Install PyTorch for your platform first (the CPU build is enough for
this notebook; on ROCm systems, follow the `AMD Quark installation
guide <https://quark.docs.amd.com/latest/install.html>`__), then:

``pip install "amd-quark>=0.13" "transformers>=5.16,<5.22" datasets``

The other packages that the notebook and the helper import (``numpy``,
``ml_dtypes``, ``sympy``, ``tokenizers``, ``huggingface-hub``) are
installed together with ``amd-quark``, PyTorch and ``transformers``. You
also need Jupyter (for example ``pip install jupyterlab``) to open the
notebook.

-  Quark 0.13 is the first release with the ``qwen4_exp`` template, and
   ``transformers`` 5.16 is the first release with the ``qwen4_exp``
   model classes. Importing ``quark.torch`` compiles a small CPU
   extension on first use, which needs a C++ compiler. Only the
   Qwen3.8-Flash-Next path uses Quark.
-  The helper needs Python 3.11 or newer and imports only ``numpy``,
   ``ml_dtypes`` and ``sympy`` (``tokenizers`` for DeepSeek-V4.1-Flash);
   ``torch`` and ``transformers`` are used for the comparison with the
   model’s reference code (Section 2.2) and the loader check (Section
   7.2).
-  Tested with Python 3.12, torch 2.14.1 (CPU), transformers 5.21.0,
   amd-quark 0.13, datasets 5.1.0, tokenizers 0.23.3, huggingface-hub
   2.3.0, numpy 2.5.4, safetensors 0.8.0, ml_dtypes 0.6.0 and sympy
   1.14.0.
-  The downloads are pinned to fixed revisions and stay in the Hugging
   Face cache. After the first run, you can rerun the notebook without
   network access by setting ``HF_HUB_OFFLINE=1`` before you start
   Jupyter.

.. code:: ipython3

    import itertools
    import json
    import os
    from pathlib import Path
    
    import numpy as np
    import per_token_table as ptt
    import torch
    import transformers
    from huggingface_hub import hf_hub_download, snapshot_download
    
    QWEN, DEEPSEEK = "qwen3.8-flash-next", "deepseek-v4.1-flash"
    THREADS = min(8, os.cpu_count() or 1)
    torch.set_num_threads(THREADS)
    print("torch", torch.__version__, "| transformers", transformers.__version__, "| numpy", np.__version__)

**Expected output** (both models):

.. code:: text

   torch 2.14.1+cpu | transformers 5.21.0 | numpy 2.5.4

1. Select the model
-------------------

+-----------------------+-----------------------+-----------------------+
| ``MODEL``             | Base model id         | Table produced        |
+=======================+=======================+=======================+
| ``QWEN``              | ``Qwen                | ``per                 |
| (``"q                 | /Qwen3.8-Flash-Next`` | _token_table.weight`` |
| wen3.8-flash-next"``) |                       | [248,320, 2,560],     |
|                       |                       | BF16                  |
+-----------------------+-----------------------+-----------------------+
| ``DEEPSEEK``          | ``deepseek-ai/        | ``U_L1_bf16.npy``,    |
| (``"de                | DeepSeek-V4.1-Flash`` | ``U_L14_bf16.npy``,   |
| epseek-v4.1-flash"``) |                       | each [99,092, 24,     |
|                       |                       | 256], BF16 bits as    |
|                       |                       | ``uint16``            |
+-----------------------+-----------------------+-----------------------+

The table generation needs the configuration, the tokenizer and the
n-gram table of the original checkpoint. The demo downloads only the
configuration and tokenizer files (and, for DeepSeek-V4.1-Flash, the
model’s reference Engram code ``inference/engram.py``, used in Section
2.2) at a pinned revision. Each model writes its demo files into its own
folder.

.. code:: ipython3

    MODEL = QWEN  # QWEN or DEEPSEEK
    
    SOURCES = {
        QWEN: dict(
            repo="Qwen/Qwen3.8-Flash-Next",
            revision="de4b8e4d43b917e7706784d8bb445c9af86a3540",  # pinned commit of the model repository
            files=["config.json", "tokenizer*", "vocab.json", "merges.txt", "*.jinja"],
            keys=[
                "vocab_size",
                "ple_layer_ids",
                "ple_embed_dim",
                "ngram_size",
                "heads_per_ngram",
                "ngram_vocab_size_base",
                "eos_token_id",
            ],
        ),
        DEEPSEEK: dict(
            repo="deepseek-ai/DeepSeek-V4.1-Flash",
            revision="314113f8a7dadb388215396ba5fbee2c610a04d6",  # pinned commit of the model repository
            files=["config.json", "tokenizer.json", "tokenizer_config.json", "inference/engram.py"],
            keys=[
                "vocab_size",
                "engram_layer_ids",
                "engram_max_ngram_size",
                "engram_n_heads",
                "engram_head_dim",
                "engram_vocab_size",
                "engram_num_embeddings",
                "engram_compressed_vocab_size",
                "engram_pad_token_id",
            ],
        ),
    }
    src = SOURCES[MODEL]
    base_dir = snapshot_download(src["repo"], revision=src["revision"], allow_patterns=src["files"])
    with open(os.path.join(base_dir, "config.json")) as f:
        config = json.load(f)
    text_cfg = config.get("text_config", config)
    for key in src["keys"]:
        print(f"{key:30s} {text_cfg[key]}")
    WORK = Path("per_token_table_demo") / MODEL
    WORK.mkdir(parents=True, exist_ok=True)

**Expected output** (``MODEL = QWEN``):

.. code:: text

   vocab_size                     248320
   ple_layer_ids                  [2]
   ple_embed_dim                  2560
   ngram_size                     3
   heads_per_ngram                8
   ngram_vocab_size_base          20000000
   eos_token_id                   248044

**Expected output** (``MODEL = DEEPSEEK``):

.. code:: text

   vocab_size                     129280
   engram_layer_ids               [1, 14]
   engram_max_ngram_size          4
   engram_n_heads                 8
   engram_head_dim                256
   engram_vocab_size              16000000
   engram_num_embeddings          [384006168, 384016682]
   engram_compressed_vocab_size   99092
   engram_pad_token_id            2

2. The n-gram hash
------------------

The helper rebuilds each model’s hash from ``config.json`` (and, for
DeepSeek-V4.1-Flash, ``tokenizer.json``), so that it can compute the
table rows that the model reads at every position from the token ids
alone.

2.1 Qwen3.8-Flash-Next: token-id hash, 16 heads
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

-  ``H = (ngram_size - 1) x heads_per_ngram = 16`` heads of
   ``ple_embed_dim / H = 160`` values;
-  head ``h`` owns a prime number ``P_h`` of rows (the ``h+1``-th prime
   above ``ngram_vocab_size_base - 1``) starting at offset ``o_h``;
-  multipliers ``m_k`` come from a SplitMix64 sequence seeded with 1234
   (odd, and small enough that ``token * m_k`` never overflows int64);
-  ``z_2 = (s_0 * m_0) XOR (s_1 * m_1)``, ``z_3 = z_2 XOR (s_2 * m_2)``,
   and ``row_h = o_h + (z_order(h) mod P_h)``;
-  context rule: ``s_k = x_{i-k}``, except before the start of the
   sequence or across an end-of-text token, where ``s_k`` is the EOS id.
   The first token of every request sees ``(EOS, EOS)``.

The cell below derives the constants for the real model and prints the
16 row ids of the last token of " of the world".

.. code:: ipython3

    if MODEL == QWEN:
        hasher = ptt.QwenPLE(base_dir, load_table=False)  # config.json is enough for the hash
        print("heads", hasher.n_cols, "x head_dim", hasher.head_dim, "=", hasher.n_cols * hasher.head_dim)
        print("multipliers", hasher.multipliers)
        print("rows per head", hasher.sizes[0], "...", hasher.sizes[-1], "| table rows used", sum(hasher.sizes))
    
        tokenizer = transformers.AutoTokenizer.from_pretrained(base_dir)
        special_strings = list(tokenizer.get_added_vocab())  # used by the document filter in Section 3
        ids = tokenizer(" of the world", add_special_tokens=False)["input_ids"]
        print("token ids", ids)
        print("row ids of the last position (heads 0-15):", hasher.row_ids(ids)[-1].tolist())

**Expected output** (``MODEL = QWEN``):

.. code:: text

   heads 16 x head_dim 160 = 2560
   multipliers [23703573157769, 20109073645365, 8052911324071]
   rows per head 20000003 ... 20000171 | table rows used 320001446
   token ids [314, 279, 1814]
   row ids of the last position (heads 0-15): [18248404, 24770341, 58060734, 76700166, 92707386, 118049457, 126068349, 156771250, 166791461, 180640027, 203497167, 223289191, 250283785, 277285069, 286286983, 311307532]

2.2 DeepSeek-V4.1-Flash: compressed ids, 2- to 4-gram hash, two layers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

-  **Compressed ids:** every token id is first mapped to a compressed
   id. Tokens whose decoded text normalizes alike (NFKC, accents
   stripped, lowercase, whitespace collapsed and stripped) share an id;
   ids are assigned in order of first appearance over token ids 0 to
   129,279; a token that is exactly one space stays " "; tokens that
   decode to partial UTF-8 bytes are keyed by their raw token string.
   The result must have exactly ``engram_compressed_vocab_size``
   (99,092) ids. The per-token table is keyed by this compressed id.
-  **Primes:** for each layer and n-gram order, 8 primes searched upward
   from ``engram_vocab_size - 1``, never reusing a prime over all layers
   (48 distinct primes). The row offsets of a layer are the cumulative
   sums of its 24 primes.
-  **Multipliers:**
   ``numpy.random.default_rng(10007 * layer_id).integers(0, bound, size=4) * 2 + 1``,
   with ``bound = (int64_max // 99,092) // 2``.
-  **Hash:** ``rolling = t0 * m0``, then for ``i = 1..3``:
   ``rolling ^= t_i * m_i``, and the ``(i+1)``-gram row of head ``h`` is
   ``rolling % prime[i-1][h] + offset``. History before the start of the
   sequence is the compressed id of the pad token
   (``engram_pad_token_id``). Every document (and every request) starts
   with BOS.
-  **Two layers:** layers 1 and 14 have their own primes, multipliers
   and tables, so each gets its own table ``U_L``.

.. code:: ipython3

    if MODEL == DEEPSEEK:
        hasher = ptt.DeepSeekEngram(base_dir, load_tables=False)  # config.json and tokenizer.json are enough
        tokenizer = hasher.tokenizer
        special_strings = [t.content for t in tokenizer.get_added_tokens_decoder().values()]  # for Section 3
        print(f"token map: {len(hasher.token_map):,} token ids -> {hasher.n_classes:,} compressed ids")
        for text in (" The", " the", " THE", "The", " café", " cafe"):
            tid = tokenizer.encode(text, add_special_tokens=False).ids[0]
            print(f"{text!r:9s} token {tid:6d} -> compressed id {hasher.token_map[tid]}")
        for li, layer in enumerate(hasher.layer_ids):
            print(
                f"layer {layer}: primes {hasher.primes[li, 0, 0]:,} ... {hasher.primes[li, -1, -1]:,} |",
                f"rows {int(hasher.primes[li].sum()):,} | multipliers {hasher.mult[li].tolist()}",
            )
        ids = [hasher.bos] + tokenizer.encode("The quick brown fox", add_special_tokens=False).ids
        print("layer 1 row ids of the last position (2-gram heads):", hasher.row_ids(ids, 1)[-1, :8].tolist())

**Expected output** (``MODEL = DEEPSEEK``):

.. code:: text

   token map: 129,280 token ids -> 99,092 compressed ids
   ' The'    token    455 -> compressed id 237
   ' the'    token    270 -> compressed id 237
   ' THE'    token   6367 -> compressed id 237
   'The'     token    671 -> compressed id 237
   ' café'   token  57664 -> compressed id 44373
   ' cafe'   token  69292 -> compressed id 44373
   layer 1: primes 16,000,057 ... 16,000,463 | rows 384,006,168 | multipliers [76632096046245, 4839876093313, 35959672319349, 73987337458391]
   layer 14: primes 16,000,477 ... 16,000,889 | rows 384,016,682 | multipliers [67716810739261, 51510806800915, 30921347202721, 82619226485591]
   layer 1 row ids of the last position (2-gram heads): [3548953, 26746392, 33486740, 57016354, 65667189, 80645972, 96403260, 116433114]

The next cell compares the helper with the reference implementation
shipped in the model repository (``inference/engram.py``): token map,
primes, offsets, multipliers and the row ids of several sequences must
be identical. It imports and runs that file on CPU. Before importing it,
the helper checks the file’s sha256 against the reviewed version
(``ptt.ENGRAM_PY_SHA256``, the file of the revision pinned in Section 1)
and stops if it differs; review a changed file before you pass
``expected_sha256=None``.

.. code:: ipython3

    if MODEL == DEEPSEEK:
        print("row ids identical to inference/engram.py:", f"{hasher.check_hash():,}", "values compared")

**Expected output** (``MODEL = DEEPSEEK``):

.. code:: text

   row ids identical to inference/engram.py: 200,928 values compared

3. Calibration data
-------------------

3.1 Demo corpus
~~~~~~~~~~~~~~~

The demo uses about 2M tokens of the ``wikitext-2-raw-v1`` training
split of ``Salesforce/wikitext`` (Wikipedia articles, one paragraph per
line), read at a pinned revision, with the minimum-length,
special-token-text and exact-duplicate filters of ``ptt.filter_texts``
(Section 3.2 lists all the filters of the released tables). The
documents are lists of token ids; the helper does not read datasets
itself, so any corpus can be used. A few million tokens show the
mechanics but leave most rare tokens at the fill row.

.. code:: ipython3

    from datasets import load_dataset
    
    wikitext = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split="train", revision="b08601e04326c79dfdd32d625aee71d232d685c3"
    )["text"]
    texts = ptt.filter_texts(wikitext, min_chars=50, special_strings=special_strings, dedup=True)
    docs, n_tokens = [], 0
    for ids in ptt.tokenize(texts, tokenizer):
        docs.append(ids)
        n_tokens += len(ids)
        if n_tokens >= 2_000_000:
            break
    print(f"wikitext-2-raw-v1 train: {len(docs):,} documents, {n_tokens:,} tokens")

**Expected output** (``MODEL = QWEN``):

.. code:: text

   wikitext-2-raw-v1 train: 13,225 documents, 2,000,062 tokens

**Expected output** (``MODEL = DEEPSEEK``):

.. code:: text

   wikitext-2-raw-v1 train: 13,643 documents, 2,000,009 tokens

**Qwen3.8-Flash-Next only: chat data.** For Qwen3.8-Flash-Next, the demo
adds the first 300 ``databricks/databricks-dolly-15k`` conversations,
each rendered twice with the chat template, so that the chat-template
tokens are calibrated too. Rendered chat text contains special-token
text by design, so it skips the special-token-text filter. The file is
read at a pinned revision of the dataset repository. The
DeepSeek-V4.1-Flash demo uses no chat data, so its chat tokens keep the
global mean.

.. code:: ipython3

    if MODEL == QWEN:
        path = hf_hub_download(
            "databricks/databricks-dolly-15k",
            "databricks-dolly-15k.jsonl",
            repo_type="dataset",
            revision="bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
        )
        chats = []
        with open(path) as f:
            for line in itertools.islice(f, 300):
                ex = json.loads(line)
                user = ex["instruction"] + (f"\n\n{ex['context']}" if ex["context"] else "")
                messages = [{"role": "user", "content": user}, {"role": "assistant", "content": ex["response"]}]
                for thinking in (True, False):
                    chats.append(tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=thinking))
        chat_docs = list(ptt.tokenize(ptt.filter_texts(chats, min_chars=50, dedup=True), tokenizer))
        docs += chat_docs
        tags = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
        print("chat-template tokens in the last document:", [t for t in tags if t in chats[-1]])
        print(f"... dolly: {len(chat_docs)} rendered conversations, {sum(map(len, chat_docs)):,} tokens")

**Expected output** (``MODEL = QWEN``):

.. code:: text

   chat-template tokens in the last document: ['<|im_start|>', '<|im_end|>', '<think>', '</think>']
   ... dolly: 600 rendered conversations, 120,694 tokens

3.2 Corpus of the released tables (reference)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This section documents the corpus of the released tables; you need it
only for Section 8.

The released Qwen3.8-Flash-Next table was computed on 2,456,940,889
tokens in 2,070,596 documents from 16 public Hugging Face datasets,
grouped into 15 sources (the two chat datasets form one source). The
released DeepSeek-V4.1-Flash tables were computed on a subset of about
23% of the same cleaned documents: 473,472 documents, 567.1M DeepSeek
tokens, 567,608,203 positions including one BOS token per document. The
subset is made of whole corpus shards, so the token counts per source
are roughly proportional to the full corpus, but several sources cover
fewer dumps, sites or languages (“DeepSeek:” notes in the table). Token
counts are after all the filters listed below.

+-----------+-----------+---------------+---------------+---------------+
| Dataset   | Content   | Qwen tokens   | Share         | DeepSeek      |
|           |           |               |               | tokens        |
+===========+===========+===============+===============+===============+
| ``wik     | 20231101  | 489.7M        | 19.9%         | 100.9M        |
| imedia/wi | dump, 105 |               |               |               |
| kipedia`` | languages |               |               |               |
|           | (         |               |               |               |
|           | DeepSeek: |               |               |               |
|           | 24 of     |               |               |               |
|           | them, af  |               |               |               |
|           | to cy),   |               |               |               |
|           | about     |               |               |               |
|           | 4-6M      |               |               |               |
|           | tokens    |               |               |               |
|           | per       |               |               |               |
|           | language  |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| ``Hugging | 22        | 483.0M        | 19.7%         | 112.0M        |
| FaceFW/fi | non-Lat   |               |               |               |
| neweb-2`` | in-script |               |               |               |
|           | languages |               |               |               |
|           | (         |               |               |               |
|           | DeepSeek: |               |               |               |
|           | 11 of     |               |               |               |
|           | them),    |               |               |               |
|           | dumps up  |               |               |               |
|           | to        |               |               |               |
|           | CC-MAI    |               |               |               |
|           | N-2023-14 |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| ``        | sam       | 249.2M        | 10.1%         | 56.8M         |
| HuggingFa | ple-10BT, |               |               |               |
| ceFW/fine | ed        |               |               |               |
| web-edu`` | ucational |               |               |               |
|           | score 3   |               |               |               |
|           | or        |               |               |               |
|           | higher,   |               |               |               |
|           | dumps     |               |               |               |
|           | CC-MAI    |               |               |               |
|           | N-2013-20 |               |               |               |
|           | to        |               |               |               |
|           | CC-MAI    |               |               |               |
|           | N-2022-40 |               |               |               |
|           | (         |               |               |               |
|           | DeepSeek: |               |               |               |
|           | to        |               |               |               |
|           | CC-MAIN   |               |               |               |
|           | -2015-40) |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| ``com     | per       | 245.1M        | 10.0%         | 45.3M         |
| mon-pile/ | missively |               |               |               |
| stackv2`` | licensed  |               |               |               |
|           | code, 29  |               |               |               |
|           | language  |               |               |               |
|           | labels,   |               |               |               |
|           | d         |               |               |               |
|           | ata-like, |               |               |               |
|           | generated |               |               |               |
|           | and       |               |               |               |
|           | compe     |               |               |               |
|           | titive-pr |               |               |               |
|           | ogramming |               |               |               |
|           | files     |               |               |               |
|           | removed   |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| ``        | questions | 150.4M        | 6.1%          | 30.0M         |
| common-pi | with      |               |               |               |
| le/stacke | answers   |               |               |               |
| xchange`` | and       |               |               |               |
|           | comments  |               |               |               |
|           | as one    |               |               |               |
|           | document, |               |               |               |
|           | meta      |               |               |               |
|           | sites     |               |               |               |
|           | excluded  |               |               |               |
|           | (         |               |               |               |
|           | DeepSeek: |               |               |               |
|           | 16 sites) |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| ``PleI    | “Open     | 148.7M        | 6.1%          | 38.7M         |
| As/common | Culture”  |               |               |               |
| _corpus`` | subset    |               |               |               |
|           | (public   |               |               |               |
|           | domain,   |               |               |               |
|           | CC0,      |               |               |               |
|           | CC-BY)    |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| ``common- | educatio  | 119.6M        | 4.9%          | 28.6M         |
| pile/stac | nal-score |               |               |               |
| kv2_edu_f | filtered  |               |               |               |
| iltered`` | code in 9 |               |               |               |
|           | languages |               |               |               |
|           | (         |               |               |               |
|           | DeepSeek: |               |               |               |
|           | Java,     |               |               |               |
|           | Ja        |               |               |               |
|           | vaScript, |               |               |               |
|           | PHP)      |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| ``comm    | books,    | 97.9M         | 4.0%          | 27.8M         |
| on-pile/p | Gutenberg |               |               |               |
| roject_gu | header    |               |               |               |
| tenberg`` | and       |               |               |               |
|           | footer    |               |               |               |
|           | removed,  |               |               |               |
|           | length    |               |               |               |
|           | capped    |               |               |               |
|           | per book  |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| ``Huggin  | finema    | 97.6M         | 4.0%          | 26.7M         |
| gFaceTB/f | th-4plus, |               |               |               |
| inemath`` | dumps up  |               |               |               |
|           | to        |               |               |               |
|           | CC-MAI    |               |               |               |
|           | N-2023-14 |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| `         | papers    | 96.2M         | 3.9%          | 25.0M         |
| `common-p | under     |               |               |               |
| ile/arxiv | CC-BY,    |               |               |               |
| _papers`` | CC-BY-SA, |               |               |               |
|           | CC0 or    |               |               |               |
|           | publ      |               |               |               |
|           | ic-domain |               |               |               |
|           | terms     |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| ``        | Creative  | 94.0M         | 3.8%          | 21.7M         |
| common-pi | Commons   |               |               |               |
| le/cccc`` | Common    |               |               |               |
|           | Crawl     |               |               |               |
|           | pages,    |               |               |               |
|           | dumps up  |               |               |               |
|           | to        |               |               |               |
|           | CC-MAI    |               |               |               |
|           | N-2022-05 |               |               |               |
|           | (         |               |               |               |
|           | DeepSeek: |               |               |               |
|           | CC-MAI    |               |               |               |
|           | N-2013-20 |               |               |               |
|           | to        |               |               |               |
|           | CC-MAIN   |               |               |               |
|           | -2014-52) |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| ``op      | mat       | 77.2M         | 3.1%          | 17.8M         |
| en-web-ma | hematical |               |               |               |
| th/open-w | web pages |               |               |               |
| eb-math`` | crawled   |               |               |               |
|           | before    |               |               |               |
|           | 2         |               |               |               |
|           | 023-04-03 |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| ``commo   | W         | 58.7M         | 2.4%          | 18.9M         |
| n-pile/wi | ikibooks, |               |               |               |
| kimedia`` | Wi        |               |               |               |
|           | kisource, |               |               |               |
|           | Wik       |               |               |               |
|           | iversity, |               |               |               |
|           | W         |               |               |               |
|           | ikivoyage |               |               |               |
|           | main      |               |               |               |
|           | namespace |               |               |               |
|           | (         |               |               |               |
|           | DeepSeek: |               |               |               |
|           | Wikibooks |               |               |               |
|           | and       |               |               |               |
|           | Wi        |               |               |               |
|           | kisource) |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| ``c       | pre-1929  | 32.0M         | 1.3%          | 10.2M         |
| ommon-pil | books     |               |               |               |
| e/pre_192 | (OCR)     |               |               |               |
| 9_books`` | that pass |               |               |               |
|           | an OCR    |               |               |               |
|           | quality   |               |               |               |
|           | filter    |               |               |               |
+-----------+-----------+---------------+---------------+---------------+
| ``OpenA   | one       | 17.5M         | 0.7%          | 6.8M          |
| ssistant/ | con       |               |               |               |
| oasst2``, | versation |               |               |               |
| ``databr  | path per  |               |               |               |
| icks/data | ready     |               |               |               |
| bricks-do | oasst2    |               |               |               |
| lly-15k`` | tree plus |               |               |               |
|           | dolly     |               |               |               |
|           | pairs,    |               |               |               |
|           | rendered  |               |               |               |
|           | twice     |               |               |               |
|           | with the  |               |               |               |
|           | Qwen3.8-F |               |               |               |
|           | lash-Next |               |               |               |
|           | chat      |               |               |               |
|           | template  |               |               |               |
|           | (         |               |               |               |
|           | DeepSeek: |               |               |               |
|           | dolly     |               |               |               |
|           | only)     |               |               |               |
+-----------+-----------+---------------+---------------+---------------+

Document preparation used for the released tables. Filters remove whole
documents; only the personal-data rule, the Gutenberg header and footer
removal and the per-book length cap change document text.
``ptt.filter_texts`` implements the minimum-length, special-token-text
and exact-duplicate filters; the other rules are described so that you
can apply them with your own tools, and their code is not part of this
tutorial.

-  **Minimum length:** 50 characters (200 for ``wikimedia/wikipedia``
   and ``common-pile/wikimedia``).
-  **Special-token text:** non-chat documents that contain the literal
   text of an added token of 3 or more characters (for example
   ``<|im_start|>``) are removed, so that special-token ids come only
   from the chat sources.
-  **Exact duplicates:** removed within each dataset (hash of the
   cleaned text); duplicates across datasets are kept.
-  **Personal data (regex-based, best effort):** e-mail addresses are
   replaced by ``email@example.com``; outside code, IPv4 addresses by
   ``192.0.2.1`` and phone numbers that match strict US or international
   patterns by ``+1 555 010 0000``. Documents that still contain a
   labelled phone number (“Tel”, “Phone”, “Fax”, “Mobile”, “Cell”,
   “Call” or “Ph” followed by 9 or more digits) are removed.
-  **Secrets:** documents with secret-like strings are removed:
   private-key headers, AWS access key ids, Google API keys, GitHub
   tokens, Slack tokens and live Stripe keys.
-  **Code:** removed are data-like and generated files, files over 200k
   characters, files with lines over 1,000 characters or a mean line
   length over 100, files with less than 25% alphanumeric characters,
   competitive-programming files (repository paths such as ``leetcode``,
   ``codeforces``, ``atcoder`` or ``contest``, and texts with
   contest-site URLs, ``class Solution`` or ``bits/stdc++.h``), and
   ``common-pile/stackv2`` files with an empty license field.
-  **Licenses and dates:** ``PleIAs/common_corpus`` documents labelled
   public domain but dated after 1929 are removed. The date limits of
   the web sources are listed in the table above.
-  **OCR text:** ``common-pile/pre_1929_books`` documents need at least
   60% letters in their first 200k characters.
-  **Chat:** oasst2 contributes one conversation path per ready message
   tree (highest-ranked replies, no deleted or synthetic messages,
   ending on an assistant turn), dolly its instruction (with context)
   and response. Conversations in which the assistant refers to itself
   as an AI or a language model (“as an AI language model” and similar)
   are removed, to keep model-generated text out of the chat data (a
   heuristic phrase filter; a few such conversations remain). Each
   remaining conversation is rendered with the Qwen3.8-Flash-Next chat
   template (``tokenizer.apply_chat_template(..., tokenize=False)``)
   twice, with ``enable_thinking=True`` and ``enable_thinking=False``.
-  **Benchmark decontamination:** the reference sets are MMLU-Pro, GPQA,
   GSM8K, BFCL V4, LiveCodeBench, HumanEval, HumanEval+, MBPP and MBPP+,
   and with the same rules MATH, MATH-500, MetaMathQA, GSM-Plus and
   GSM-Hard. A document is removed if it contains a canary string,
   equals a reference item, contains a reference item as a word-aligned
   substring, has 3 or more distinct 13-gram hits (on tokens or on
   normalized words), or has one 13-gram hit on an answer-bearing field;
   in the chat datasets one 13-gram hit is enough. Documents whose URL
   or path names a benchmark or a contest site (for example ``gsm8k``,
   ``mmlu``, ``humaneval``, ``leetcode``, ``codeforces``) and
   LeetCode-style problem statements are removed as well. An independent
   scan with character 50-grams and word 8-grams then found 4
   near-verbatim benchmark questions, which were removed too.
-  **Tokenization:** the model tokenizer with
   ``add_special_tokens=False`` (no BOS or EOS is appended).

Model-specific rules:

-  **Qwen3.8-Flash-Next:** every document is an independent request (its
   first position sees ``(EOS, EOS)``; documents are never concatenated
   for hashing). On held-out text, the agreement of ``U`` with the
   n-gram lookup grows slowly with the corpus size (explained variance
   0.069 at 0.5B tokens, 0.071 at 1B, 0.073 at 2.2B), and token coverage
   reaches 240.8k ids at 0.5B tokens and 246.5k at 2.2B. A 0.5-1B-token
   mix of the same sources should therefore give a table close to the
   released one.
-  **DeepSeek-V4.1-Flash:** the documents were stored as
   Qwen3.8-Flash-Next token ids, decoded and re-encoded with the
   DeepSeek tokenizer (a lossless round trip). Every document is
   ``[BOS] + tokens``; every position counts, including BOS, and the
   history before the document start is the pad id, as for a fresh
   request at serving time. Because the chat data was rendered with the
   Qwen3.8-Flash-Next chat template, ``<think>`` and ``</think>`` are
   calibrated (29,958 occurrences each, in the empty-block context that
   both renderings contain), while the DeepSeek role tokens and the
   end-of-sentence token never occur and hold the global mean. Rendering
   the chat data with the DeepSeek chat template instead would calibrate
   those rows; that deviates from the released tables and its effect has
   not been measured. Coverage: 96,592 of the 99,092 compressed ids are
   seen; 99.8% of the token mass is in ids seen at least 100 times.

4. A small stand-in checkpoint for the demo
-------------------------------------------

The real n-gram tables are 102.4 GB (Qwen3.8-Flash-Next) and 202.8 GB
(DeepSeek-V4.1-Flash). To keep the demo small, the next cells write a
stand-in checkpoint with the real configuration, tokenizer and hash, the
same tensor names and table layout, but small random tables. The helper
reads the stand-in exactly like the real checkpoint (``adapter`` below).
Both cells write into the new directory ``ckpt_dir``, which replaces the
model files of a directory: never point ``ckpt_dir`` at an existing
checkpoint. For the real tables, Section 8 runs the same steps on the
original checkpoint directory, which the build only reads.

4.1 Qwen3.8-Flash-Next: a randomly initialised model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A randomly initialised ``Qwen4ExpForCausalLM`` from the real
configuration with smaller dimensions: same vocabulary, EOS id, n-gram
order, 16 heads and hash formulas; 16 values per head instead of 160 and
about 10,000 rows per head instead of 20,000,000 (a 5 MB table); 4
decoder layers, small hidden size and 4 experts. It is written with
``save_pretrained``, with the text-only tensor prefix
``model.layers.1.ple.ple_embedding.``.

.. code:: ipython3

    if MODEL == QWEN:
        from transformers import Qwen4ExpForCausalLM, Qwen4ExpTextConfig
    
        demo_cfg = dict(text_cfg)
        demo_cfg.pop("model_type", None)
        demo_cfg.update(
            hidden_size=128,
            num_hidden_layers=4,
            layer_types=text_cfg["layer_types"][:4],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=64,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
            num_experts=4,
            num_experts_per_tok=2,
            hc_lowrank=8,
            indexer_head_dim=32,
            indexer_n_heads=2,
            mtp_num_hidden_layers=0,
            ple_embed_dim=256,
            ngram_vocab_size_base=10007,
            split_ngram_parts=4,
        )
        torch.manual_seed(0)
        demo_model = Qwen4ExpForCausalLM(Qwen4ExpTextConfig(**demo_cfg)).to(torch.bfloat16).eval()
        ckpt_dir = str(WORK / "demo_checkpoint")
        demo_model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
    
        adapter = ptt.QwenPLE(ckpt_dir)  # memory-maps the table; checks the stored hash buffers against the formulas
        ple_embedding = demo_model.model.layers[1].ple.ple_embedding  # the PLE embedding module (Sections 4.1 and 7.1)
        sentences = [
            "The quick brown fox jumps over the lazy dog.",
            "def f(x):\n    return x * 2",
            "東京は日本の首都です。",
        ]
        n_tensors = sum(".ngram_embedding." in k for k in ptt.weight_map(ckpt_dir))
        print(
            "n-gram table:",
            adapter.prefix + "ngram_embedding.*",
            "|",
            n_tensors,
            "tensors |",
            sum(adapter.sizes),
            "rows x",
            adapter.head_dim,
            "values",
        )

**Expected output** (``MODEL = QWEN``):

.. code:: text

   n-gram table: model.layers.1.ple.ple_embedding.ngram_embedding.* | 4 tensors | 161278 rows x 16 values

Before building anything, check that the helper’s hash and table reads
give exactly what the model computes in its forward pass. A forward hook
captures the output of the PLE embedding module of the Hugging Face
model, and the helper recomputes it from the token ids alone.

.. code:: ipython3

    if MODEL == QWEN:
        captured = []
        hook = ple_embedding.register_forward_hook(lambda mod, inp, out: captured.append(out.detach()[0].float().numpy()))
        with torch.no_grad():
            for s in sentences:
                ids = tokenizer(s, add_special_tokens=False)["input_ids"]
                captured.clear()
                demo_model(input_ids=torch.tensor([ids]), use_cache=False)
                same = np.array_equal(captured[0].view(np.uint32), adapter.lookup(ids).view(np.uint32))
                print(f"{len(ids):3d} positions, bitwise identical: {same}")
                assert same
        hook.remove()

**Expected output** (``MODEL = QWEN``):

.. code:: text

    10 positions, bitwise identical: True
    11 positions, bitwise identical: True
     6 positions, bitwise identical: True

4.2 DeepSeek-V4.1-Flash: random Engram tables of the real layout
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``write_synthetic_engram_checkpoint`` writes a stand-in with the real
``config.json`` and ``tokenizer.json``, and with Engram tables of the
real layout (FP8 E4M3 rows of 256 values, E8M0 scales, same tensor
names) but random contents and small prime moduli (starting at 2,003
instead of 16,000,000). The token map, multipliers and BOS/pad handling
are the real ones; Section 2.2 checked them against the model’s
reference code.

.. code:: ipython3

    if MODEL == DEEPSEEK:
        ckpt_dir = str(WORK / "demo_checkpoint")
        info = ptt.write_synthetic_engram_checkpoint(base_dir, ckpt_dir, engram_vocab_size=2003, seed=0)
        print(json.dumps(info))
        adapter = ptt.DeepSeekEngram(ckpt_dir)  # memory-maps the tables of layers 1 and 14
        print(
            "layers",
            adapter.layers,
            "|",
            adapter.n_cols,
            "heads x",
            adapter.head_dim,
            "values |",
            adapter.n_classes,
            "classes",
        )

**Expected output** (``MODEL = DEEPSEEK``):

.. code:: text

   {"engram_num_embeddings": [50148, 54840], "bytes": 27716832}
   layers [1, 14] | 24 heads x 256 values | 99092 classes

5. Build the table
------------------

The build is the same for both models; only the classes, the contexts
and the table reads differ:

1. **Accumulation** over the corpus: for every class ``c``, the count
   ``N[c]`` and the float64 sum ``S[c]`` of ``E`` over the positions
   whose current token has class ``c``. The documents are processed in
   chunks; per chunk, each distinct n-gram context is looked up once and
   weighted by its multiplicity. The products of the dequantized table
   values and integer counts are exact in float64, and results are
   merged in a fixed order, so they do not depend on ``threads``.
2. **Fill row** for unseen classes: the per-head mean ``mu_h`` of all
   ``P_h`` rows of head ``h`` (Qwen3.8-Flash-Next, padding rows
   excluded), or the global mean ``G_L = sum_c S_L[c] / sum_c N[c]`` of
   each layer (DeepSeek-V4.1-Flash).
3. **Finalize**: ``U[c] = S[c] / N[c]`` for seen classes, the fill row
   otherwise; float64, then float32, then BF16 (round to nearest even).
   The released tables use this plain mean (no shrinkage, minimum count
   1); for Qwen3.8-Flash-Next, shrinkage ``(S + k mu) / (N + k)`` and
   higher minimum counts were evaluated on held-out data and did not
   help.

``adapter.accumulate`` takes any iterable of token-id documents (each
one an independent request), so a corpus can be streamed from disk.

.. code:: ipython3

    ts = adapter.accumulate(docs, chunk_positions=250_000, threads=THREADS)
    print(
        f"{ts.positions:,} positions in {ts.documents:,} documents |",
        f"{int((ts.counts > 0).sum()):,} of {adapter.n_classes:,} classes seen",
    )

**Expected output** (``MODEL = QWEN``):

.. code:: text

   2,120,756 positions in 13,825 documents | 40,718 of 248,320 classes seen

**Expected output** (``MODEL = DEEPSEEK``):

.. code:: text

   2,013,652 positions in 13,643 documents | 30,284 of 99,092 classes seen

5.1 Qwen3.8-Flash-Next: per-head mean and the table file
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The fill row needs one pass over the whole n-gram table (memory-mapped;
for the full-size table about 6 s on 16 threads when the table is in the
page cache). The table is saved as a safetensors file with one BF16
tensor; ``save_table`` returns the sha256 of the tensor data.

.. code:: ipython3

    if MODEL == QWEN:
        fill = adapter.head_mean(threads=THREADS)  # [16 heads, head_dim] float64
        table_bits = ptt.finalize(ts.sums[0], ts.counts, fill)  # BF16 bit patterns (uint16)
        table_path = str(WORK / "per_token_table.safetensors")
        sha = adapter.save_table(table_bits, table_path)
        print("table", table_bits.shape, "BF16 | tensor sha256", sha[:16], "...")

**Expected output** (``MODEL = QWEN``):

.. code:: text

   table (248320, 256) BF16 | tensor sha256 879fc1824b5f0f3a ...

5.2 DeepSeek-V4.1-Flash: two layers, global mean, the table files
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``write_tables`` finalizes both layers and writes, per layer,
``U_L<layer>_bf16.npy`` (the ``uint16`` view of the BF16 table, shape
[classes, 24, 256]) and ``global_mean_L<layer>.npy`` (the float32 fill
row), plus ``class_counts.npy``.

.. code:: ipython3

    if MODEL == DEEPSEEK:
        tables_dir = str(WORK / "tables")
        print(adapter.write_tables(ts, tables_dir))
        print(sorted(os.listdir(tables_dir)))

**Expected output** (``MODEL = DEEPSEEK``):

.. code:: text

   {'positions': 2013652, 'documents': 13643, 'classes_seen': 30284}
   ['U_L14_bf16.npy', 'U_L1_bf16.npy', 'class_counts.npy', 'global_mean_L1.npy', 'global_mean_L14.npy']

6. Validate the table
---------------------

Structure and coverage
~~~~~~~~~~~~~~~~~~~~~~

The checks: shape and dtype, no non-finite value, and unseen classes
hold exactly the fill row (bitwise equal to its BF16 rounding, for both
models). Expected values for the released full-size tables:

-  Qwen3.8-Flash-Next: shape [248320, 2560], 0 non-finite values,
   246,566 seen tokens, and 1,754 rows equal to the head mean (243
   embedding padding ids, 29 unused added tokens including
   ``<|endoftext|>``, which never occurs because no EOS is appended to
   documents, and 1,482 rare tokens);
-  DeepSeek-V4.1-Flash: shape [99092, 24, 256] per layer, 0 non-finite
   values, 96,592 ids seen and 2,500 unseen.

For DeepSeek-V4.1-Flash there is also a corpus-independent bitwise
check: all BOS positions hash the same n-grams (BOS followed by pad
history), so ``U_L[comp(BOS)]`` is exactly the dequantized rows of that
one n-gram, whatever the corpus. Anyone can run this check against a
released table without the calibration corpus.

.. code:: ipython3

    if MODEL == QWEN:
        bits = ptt.load_table(table_path)  # memory-mapped BF16 bits
        width = adapter.n_cols * adapter.head_dim
        print(json.dumps(ptt.validate_table(bits, (adapter.vocab_size, width), ts.counts, fill), indent=1))
        for tok in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>"):
            print(f"{tok:14s} count {int(ts.counts[tokenizer.convert_tokens_to_ids(tok)]):,}")
    if MODEL == DEEPSEEK:
        report = adapter.verify_tables(tables_dir)
        for L, r in report["layers"].items():
            print(f"layer {L}:", json.dumps(r))
        print("ok:", report["ok"])
        print("BOS rows equal to the table rows of (BOS, pad, pad, pad):", adapter.check_bos_rows(tables_dir))

**Expected output** (``MODEL = QWEN``):

.. code:: text

   {
    "shape": [
     248320,
     256
    ],
    "shape_ok": true,
    "nonfinite": 0,
    "classes_seen": 40718,
    "classes_unseen": 207602,
    "unseen_rows_equal_fill": true,
    "rows_equal_fill": 207602,
    "ok": true
   }
   <|im_start|>   count 1,500
   <|im_end|>     count 1,500
   <think>        count 600
   </think>       count 600
   <|endoftext|>  count 0

**Expected output** (``MODEL = DEEPSEEK``):

.. code:: text

   layer 1: {"shape": [99092, 24, 256], "shape_ok": true, "nonfinite": 0, "classes_seen": 30284, "classes_unseen": 68808, "unseen_rows_equal_fill": true, "rows_equal_fill": 68808, "ok": true}
   layer 14: {"shape": [99092, 24, 256], "shape_ok": true, "nonfinite": 0, "classes_seen": 30284, "classes_unseen": 68808, "unseen_rows_equal_fill": true, "rows_equal_fill": 68808, "ok": true}
   ok: True
   BOS rows equal to the table rows of (BOS, pad, pad, pad): {1: True, 14: True}

Agreement with a brute-force reference
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The efficient build deduplicates n-gram contexts and merges weighted
sums. The next cell recomputes the sums of a few classes for 40
documents position by position, directly from the definition (hash,
read, dequantize at every position), and compares them with a
class-subset build of the same documents. Class-subset builds
(``classes=...``) are also how single rows of a released table can be
checked cheaply when its calibration token stream is available.

.. code:: ipython3

    layer = adapter.layers[0]
    seqs = [adapter.prepare(np.asarray(d)) for d in docs[:40]]  # the positions the model sees (DeepSeek: BOS added)
    seq_classes = [s if MODEL == QWEN else adapter.token_map[s] for s in seqs]
    values, counts = np.unique(np.concatenate(seq_classes), return_counts=True)
    classes = sorted({*values[np.argsort(-counts)[:3]].tolist(), *values[counts == 1][:2].tolist()})
    
    ref_sum = {c: np.zeros(adapter.n_cols * adapter.head_dim) for c in classes}
    ref_n = dict.fromkeys(classes, 0)
    for s, cls in zip(seqs, seq_classes, strict=True):
        E = adapter.lookup(s, layer)  # lookup output at every position of the sequence
        for p, c in enumerate(cls.tolist()):
            if c in ref_n:
                ref_sum[c] += E[p]
                ref_n[c] += 1
    
    sub = adapter.accumulate(docs[:40], classes=classes, chunk_positions=1000, threads=THREADS)
    for i, c in enumerate(sub.classes.tolist()):
        same = np.array_equal(sub.sums[layer][i], ref_sum[c])
        print(f"class {c:6d}: count {ref_n[c]:4d} (build {int(sub.counts[i]):4d}) | sums bitwise identical: {same}")
        assert same

**Expected output** (``MODEL = QWEN``):

.. code:: text

   class     38: count    1 (build    1) | sums bitwise identical: True
   class     40: count    1 (build    1) | sums bitwise identical: True
   class    279: count  370 (build  370) | sums bitwise identical: True
   class    641: count  201 (build  201) | sums bitwise identical: True
   class   1116: count  288 (build  288) | sums bitwise identical: True

**Expected output** (``MODEL = DEEPSEEK``):

.. code:: text

   class     14: count  288 (build  288) | sums bitwise identical: True
   class     16: count  214 (build  214) | sums bitwise identical: True
   class     17: count    1 (build    1) | sums bitwise identical: True
   class     37: count    1 (build    1) | sums bitwise identical: True
   class    237: count  425 (build  425) | sums bitwise identical: True

7. Write a checkpoint that uses the table
-----------------------------------------

7.1 Qwen3.8-Flash-Next: quantize with Quark, then install the table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The order used for the released AWQ checkpoint is:

1. quantize the original model with Quark (the n-gram table is excluded
   by the template and stays BF16);
2. build ``U`` from the original table (identical in the BF16 and the
   quantized checkpoint);
3. install ``U`` into the exported checkpoint.

The demo applies the same steps to the stand-in checkpoint with a
weight-only uint4 scheme (no calibration data needed). First, confirm
that the template excludes the PLE module:

.. code:: ipython3

    if MODEL == QWEN:
        from quark.torch import LLMTemplate, ModelQuantizer, export_safetensors
    
        template = LLMTemplate.get(demo_model.config.model_type)
        print(demo_model.config.model_type, "| excluded:", template.exclude_layers_name)
        assert "*.ple.*" in template.exclude_layers_name

**Expected output** (``MODEL = QWEN``):

.. code:: text

   qwen4_exp_text | excluded: ['lm_head', 'model.visual.*', 'mtp.*', '*mlp.gate', '*shared_expert_gate*', '*.linear_attn.*', '*.self_attn.*', '*hyper_connection*', '*.ple.*']

.. code:: ipython3

    if MODEL == QWEN:
        model_q = Qwen4ExpForCausalLM.from_pretrained(ckpt_dir, dtype=torch.bfloat16).eval()
        quantizer = ModelQuantizer(template.get_config(scheme="uint4_wo_128"))
        model_q = quantizer.freeze(quantizer.quantize_model(model_q, None))
        quark_dir = str(WORK / "demo_checkpoint_quark_uint4")
        export_safetensors(model_q, quark_dir)
        tokenizer.save_pretrained(quark_dir)
    
        wm = ptt.weight_map(quark_dir)
        print("quantized weights:", sum(k.endswith("weight_scale") for k in wm))
        print("PLE tensors:", sorted(k.removeprefix(adapter.prefix) for k in wm if k.startswith(adapter.prefix)))
        ids = tokenizer(sentences[0], add_special_tokens=False)["input_ids"]  # the export keeps the original n-gram table
        print(
            "n-gram lookup unchanged by the export:",
            np.array_equal(adapter.lookup(ids), ptt.QwenPLE(quark_dir).lookup(ids)),
        )

**Expected output** (``MODEL = QWEN``):

.. code:: text

   quantized weights: 12
   PLE tensors: ['layer_multipliers', 'ngram_embedding.weight', 'ngram_heads_offsets', 'ngram_heads_vocab_sizes']
   n-gram lookup unchanged by the export: True

``install`` writes a new checkpoint directory that uses the table:

-  it drops every ``<prefix>ngram_embedding.*`` tensor and the hash
   buffers (``ngram_heads_offsets``, ``ngram_heads_vocab_sizes``,
   ``layer_multipliers``); shards left empty are omitted, shards holding
   other tensors too are rewritten (other tensors byte for byte),
   unchanged files are linked or copied;
-  it adds ``model-per_token_table.safetensors`` with one BF16 tensor
   ``<prefix>per_token_table.weight``; the prefix follows the checkpoint
   (``model.language_model.layers.1.ple.ple_embedding.`` for the
   released multimodal layout, ``model.layers.1.ple.ple_embedding.`` for
   a text-only export such as this demo);
-  it rewrites ``model.safetensors.index.json`` (weight map and
   ``metadata.total_size``);
-  it sets ``"ple_embedding_mode": "per_token"`` in ``text_config`` of
   ``config.json`` (top level for a text-only config), and leaves
   ``quantization_config`` unchanged: the table is a plain BF16
   embedding and is never quantized;
-  it refuses to write into the source directory.

.. code:: ipython3

    if MODEL == QWEN:
        per_token_dir = str(WORK / "demo_checkpoint_quark_uint4_per_token")
        print(json.dumps(adapter.install(quark_dir, per_token_dir, table_path, link="copy"), indent=1))
        with open(os.path.join(per_token_dir, "config.json")) as f:
            cfg_pt = json.load(f)
        print("ple_embedding_mode:", cfg_pt.get("text_config", cfg_pt)["ple_embedding_mode"])
        print("quantization_config kept:", cfg_pt["quantization_config"]["quant_method"])
        print(sorted(os.listdir(per_token_dir)))

**Expected output** (``MODEL = QWEN``):

.. code:: text

   {
    "dropped_tensors": 4,
    "files": {
     "model.safetensors": "rewritten (4 tensors removed)"
    },
    "table_tensor": "model.layers.1.ple.ple_embedding.per_token_table.weight",
    "total_size": 256893784
   }
   ple_embedding_mode: per_token
   quantization_config kept: quark
   ['chat_template.jinja', 'config.json', 'generation_config.json', 'model-per_token_table.safetensors', 'model.safetensors', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json']

Hugging Face ``transformers`` implements only the n-gram mode of this
embedding. To see the per-token path run end to end on CPU, the next
cell temporarily replaces the forward method of the PLE embedding module
by the table lookup ``U[input_ids]`` in the BF16 stand-in model. On a
randomly initialised model the outputs are not meaningful; the cell only
shows that the rest of the layer is unchanged and accepts the table. Use
vLLM (Section 9) for real inference.

.. code:: ipython3

    if MODEL == QWEN:
        U = torch.from_numpy(np.array(ptt.load_table(table_path)).view(np.int16)).view(torch.bfloat16)
        x = torch.tensor([tokenizer(sentences[0], add_special_tokens=False)["input_ids"]])
        original_forward = ple_embedding.forward
        # matches the forward signature of the PLE embedding module in transformers 5.16 to 5.21
        ple_embedding.forward = lambda input_ids, past_key_values=None: U[input_ids.long()]
        try:
            with torch.no_grad():
                logits_per_token = demo_model(input_ids=x, use_cache=False).logits.float()
        finally:
            ple_embedding.forward = original_forward
        print("per-token path logits finite:", bool(torch.isfinite(logits_per_token).all()), tuple(logits_per_token.shape))

**Expected output** (``MODEL = QWEN``):

.. code:: text

   per-token path logits finite: True (1, 10, 248320)

7.2 DeepSeek-V4.1-Flash: write the serving checkpoint
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the per-token mode, vLLM creates no parameters for the n-gram tables,
so the serving checkpoint must not contain them. ``strip``:

-  rewrites the shards that hold ``layers.{1,14}.engram.embed.weight``
   and ``.scale``, keeping every other tensor byte for byte (shards that
   hold only these tensors are omitted);
-  removes these names from ``model.safetensors.index.json``;
-  links or copies all other files, and copies ``U_L<layer>_bf16.npy``
   into ``<output>/per_token_table/``;
-  refuses to write into the source directory, and refuses an incomplete
   checkpoint (it needs every shard of the index).

``config.json`` stays the base model’s: the mode is selected when the
server starts (Section 9). The vLLM loader reads each table with
``np.load`` and views the ``uint16`` values as ``torch.bfloat16``, as
the last lines of the cell do.

.. code:: ipython3

    if MODEL == DEEPSEEK:
        serve_dir = str(WORK / "demo_checkpoint_token_engram")
        print("dropped:", adapter.strip(serve_dir, tables_dir, link="copy"))
        with open(os.path.join(serve_dir, "model.safetensors.index.json")) as f:
            print("tensors left in the index:", sorted(json.load(f)["weight_map"]))
        print(sorted(os.listdir(serve_dir)), sorted(os.listdir(os.path.join(serve_dir, "per_token_table"))))
    
        u = np.load(os.path.join(serve_dir, "per_token_table", f"U_L{adapter.layers[0]}_bf16.npy"), mmap_mode="r")
        t = torch.from_numpy(np.array(u[:4]).view(np.int16)).view(torch.bfloat16)  # copy of 4 rows, BF16 view
        print(u.dtype, u.shape, "->", t.dtype, tuple(t.shape), "| finite:", bool(torch.isfinite(t.float()).all()))

**Expected output** (``MODEL = DEEPSEEK``):

.. code:: text

   dropped: ['layers.1.engram.embed.scale', 'layers.1.engram.embed.weight', 'layers.14.engram.embed.scale', 'layers.14.engram.embed.weight']
   tensors left in the index: ['embed.weight']
   ['config.json', 'model-00001-of-00002.safetensors', 'model.safetensors.index.json', 'per_token_table', 'tokenizer.json'] ['U_L14_bf16.npy', 'U_L1_bf16.npy']
   uint16 (99092, 24, 256) -> torch.bfloat16 (4, 24, 256) | finite: True

8. Full-size tables
-------------------

The cells of this section need the original checkpoints and a
calibration corpus; they are not part of the demo. Measured with the
helper on 16 threads, with the n-gram tables in the page cache and the
corpus already tokenized:

-  Qwen3.8-Flash-Next: about 1.5M positions per second, about 30 minutes
   for the 2.46B positions of the released table;
-  DeepSeek-V4.1-Flash: about 164k positions per second for both layers,
   about 1 hour for the 567.6M positions of the released tables (325.0M
   distinct 4-grams).

Both take longer when other jobs share the CPU.

Tokenization comes on top; if you build more than once, tokenize the
corpus once and keep the token ids. The table reads are random: from a
cold disk they are 75 to 250 times slower than from the page cache, so
read the table shards once before the build (for example with
``cat <shard> > /dev/null``) and keep them on a local disk. Memory: the
float64 sums take 5.1 GB (Qwen3.8-Flash-Next) or 4.87 GB per layer
(DeepSeek-V4.1-Flash), plus working memory that grows with ``threads``
and ``chunk_positions``; the tables themselves are memory-mapped.

In the cells below, ``<...>`` are placeholders for your paths. Write
each prepared source of Section 3.2 as a JSONL file with one document
per line in a ``text`` field.

8.1 Qwen3.8-Flash-Next
~~~~~~~~~~~~~~~~~~~~~~

Build, validate and save the table from the original BF16 checkpoint
(``MODEL_DIR``, read only):

.. code:: ipython3

    MODEL_DIR = "<path-to-model>"  # original Qwen3.8-Flash-Next checkpoint
    assert MODEL == QWEN and "<" not in MODEL_DIR, "Section 8.1: set MODEL = QWEN, fill in the <...> paths"
    OUT_DIR = Path("build")
    OUT_DIR.mkdir(exist_ok=True)
    qwen = ptt.QwenPLE(MODEL_DIR)
    qwen_tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_DIR)
    added = list(qwen_tokenizer.get_added_vocab())
    SOURCES_FULL = [  # (JSONL file, minimum characters, rendered chat text)
        ("<corpus-dir>/wikipedia.jsonl", 200, False),
        ("<corpus-dir>/common_pile_wikimedia.jsonl", 200, False),
        ("<corpus-dir>/fineweb_edu.jsonl", 50, False),
        ("<corpus-dir>/chat_rendered.jsonl", 50, True),
    ]
    
    
    def qwen_corpus():
        for path, min_chars, chat in SOURCES_FULL:
            with open(path) as f:
                texts = ptt.filter_texts(
                    (json.loads(line)["text"] for line in f),
                    min_chars=min_chars,
                    special_strings=() if chat else added,
                    dedup=True,
                )
                yield from ptt.tokenize(texts, qwen_tokenizer, batch=1024)
    
    
    fill_full = qwen.head_mean(threads=16)
    ts_full = qwen.accumulate(qwen_corpus(), chunk_positions=4_000_000, threads=16)
    bits_full = ptt.finalize(ts_full.sums[0], ts_full.counts, fill_full)
    np.save(OUT_DIR / "counts.npy", ts_full.counts)
    print("tensor sha256", qwen.save_table(bits_full, str(OUT_DIR / "per_token_table.safetensors")))
    shape = (qwen.vocab_size, qwen.n_cols * qwen.head_dim)
    print(json.dumps(ptt.validate_table(bits_full, shape, ts_full.counts, fill_full), indent=1))

**Compare with the released table.** With the exact tokenized corpus of
the released table, the helper reproduces its rows bit for bit (tensor
sha256
``7866de26989e23d322d15addec74f1cf36b4c7a935dfa6e6fc9b201eb5efb99f``).
That corpus is not published; with a corpus re-created from the public
datasets the rows differ slightly, most for rare tokens, because
document selection depends on dataset revisions, caps and filters. This
comparison needs the released per-token checkpoint ([FILL IN: released
model id]), which is not public yet. Once it is available, download it
to ``<released-model-dir>`` and run:

.. code:: ipython3

    reference = ptt.load_table("<released-model-dir>/model-per_token_table.safetensors")
    print(json.dumps(ptt.compare_tables(bits_full, reference, ts_full.counts), indent=1))  # median cosine per count range

**Quantize with Quark, then install.** The released AWQ uint4 checkpoint
was quantized from the original BF16 model with the Quark LLM PTQ
example script
(``examples/torch/language_modeling/llm_ptq/quantize_quark.py``), and
the table was installed into the export. The script writes a text-only
checkpoint (``Qwen4ExpForCausalLM``, tensor prefix ``model.layers.``);
the released checkpoint was then converted to the multimodal layout of
the base model (``Qwen4ExpForConditionalGeneration``, tensor prefix
``model.language_model.``). vLLM serves both layouts. The script is part
of the Quark source tree, not of the ``amd-quark`` wheel: run it from a
source checkout of the installed Quark version, with the packages of the
Installation section (the example’s own ``requirements.txt`` pins
``transformers<5.16``). With the public calibration set of the script,
on four GPUs:

.. code:: bash

   CUDA_VISIBLE_DEVICES=0,1,2,3 python <quark-source>/examples/torch/language_modeling/llm_ptq/quantize_quark.py \
       --model_dir <path-to-model> --output_dir <awq-dir> \
       --quant_scheme uint4_wo_128 --quant_algo awq --dataset pileval --num_calib_data 128 --seq_len 512 \
       --data_type bfloat16 --device cuda --multi_device \
       --model_export hf_format --custom_mode quark --export_weight_format real_quantized --skip_evaluation

The released AWQ checkpoint was calibrated on 128 sequences of 512
tokens drawn from the calibration corpus of Section 3.2, not on
``pileval``. The table does not depend on this choice, because the
n-gram table is not quantized. The release run took about three hours on
four GPUs. Then install the table into the BF16 and the AWQ checkpoints
(new output directories; ``link="symlink"`` links the unchanged shards
instead of copying them):

.. code:: ipython3

    table_file = str(OUT_DIR / "per_token_table.safetensors")
    print(qwen.install(MODEL_DIR, "<path-to-per-token-checkpoint>", table_file, link="symlink"))
    print(qwen.install("<awq-dir>", "<path-to-awq-per-token-checkpoint>", table_file, link="symlink"))

8.2 DeepSeek-V4.1-Flash
~~~~~~~~~~~~~~~~~~~~~~~

Building and validating the tables needs only the configuration, the
tokenizer, the model’s reference code (``inference/``, for
``check_hash``) and the two shards that hold the Engram tables (203 GB).
Writing the serving checkpoint with ``strip`` needs the complete base
checkpoint (about 510 GB, 48 shards); if you also want to serve,
download everything instead, with
``snapshot_download(repo, revision=revision, local_dir=model_dir)``.

.. code:: ipython3

    DS_REPO, DS_REVISION = "deepseek-ai/DeepSeek-V4.1-Flash", "314113f8a7dadb388215396ba5fbee2c610a04d6"
    model_dir = "<path-to-model>"
    assert MODEL == DEEPSEEK and "<" not in model_dir, "Section 8.2: set MODEL = DEEPSEEK, fill in the <...> paths"
    snapshot_download(DS_REPO, revision=DS_REVISION, allow_patterns=["model.safetensors.index.json"], local_dir=model_dir)
    table_files = sorted({v for k, v in ptt.weight_map(model_dir).items() if ".engram.embed." in k})
    print(table_files)  # model-00047-of-00048.safetensors and model-00048-of-00048.safetensors
    snapshot_download(
        DS_REPO,
        revision=DS_REVISION,
        local_dir=model_dir,
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json", "inference/*", *table_files],
    )

Build and verify the tables. To save memory, build one layer at a time
with ``ptt.DeepSeekEngram(model_dir, layers=[1])``, then
``layers=[14]``, into two output directories, and put the two
``U_L<layer>_bf16.npy`` files together afterwards.

.. code:: ipython3

    ds = ptt.DeepSeekEngram(model_dir)  # memory-maps the tables of layers 1 and 14
    print("row ids compared with inference/engram.py:", ds.check_hash())
    
    
    def deepseek_corpus():
        for path in ["<corpus-dir>/corpus.jsonl"]:
            with open(path) as f:
                yield from ptt.tokenize((json.loads(line)["text"] for line in f), ds.tokenizer, batch=1024)
    
    
    ts_ds = ds.accumulate(deepseek_corpus(), chunk_positions=4_000_000, threads=16)  # each document becomes [BOS] + tokens
    print(ds.write_tables(ts_ds, "tables"))
    print(json.dumps(ds.verify_tables("tables"), indent=1), ds.check_bos_rows("tables"))

To serve, download the complete checkpoint first
(``snapshot_download(DS_REPO, revision=DS_REVISION, local_dir=model_dir)``,
all 48 shards), then write the serving checkpoint into a new directory:

.. code:: ipython3

    ds.strip("<path-to-token-engram-checkpoint>", "tables", link="symlink")  # needs every shard of the index

**Compare with the released tables.** With the exact calibration token
stream, the helper reproduces the released tables bit for bit (all
99,092 rows of both layers; tensor sha256
``c465b3af80393156d489ea0e51d297a1166c0ed71da0f408f2ca33a5da544d0f`` for
layer 1 and
``634c02aa4e2ec62f73f6b027d1c5ee3be5ab9e89cb6dfa094b6dc389913eb91e`` for
layer 14). That token stream is not published; with a corpus re-created
from the public datasets, rows of frequent ids come close and rows of
rare ids differ. The BOS row is the exception: it must match bitwise for
any corpus. This comparison needs the released Token Engram checkpoint
([FILL IN: released model id]), which is not public yet. Once it is
available, download its ``per_token_table/`` folder to
``<released-model-dir>`` and run the cell below.

Expected agreement of a build on 10.7M public ``fineweb-edu`` tokens
(42,267 ids seen) with the released tables, median cosine similarity by
how often an id occurs in the small build:

======================== ==== ===== ======= =========== ==============
Count in the small build 1-9  10-99 100-999 1,000-9,999 10,000 or more
======================== ==== ===== ======= =========== ==============
Layer 1                  0.30 0.67  0.89    0.97        0.99
Layer 14                 0.30 0.67  0.89    0.97        0.99
======================== ==== ===== ======= =========== ==============

.. code:: ipython3

    released = "<released-model-dir>/per_token_table"
    print("BOS rows:", ds.check_bos_rows(released))
    counts_ds = np.load("tables/class_counts.npy")
    for L in ds.layer_ids:
        mine, theirs = (np.load(f"{d}/U_L{L}_bf16.npy", mmap_mode="r") for d in ("tables", released))
        print(L, json.dumps(ptt.compare_tables(mine, theirs, counts_ds), indent=1))

9. Serve with vLLM
------------------

9.1 Qwen3.8-Flash-Next: ``ple_embedding_mode: "per_token"``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: alert alert-block alert-warning

   PENDING Serving the per-token table needs the vLLM change for
   ple_embedding_mode, which is not public yet. Released vLLM versions
   do not read ple_embedding_mode and cannot load a per-token
   checkpoint.

vLLM change: [FILL IN: vLLM PR: ]. With it, vLLM reads
``ple_embedding_mode`` from ``config.json``; no extra option is needed.
BF16 checkpoint, four GPUs, with the settings of the measurements in
Section 10:

.. code:: bash

   VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=0 \
   vllm serve <path-to-per-token-checkpoint> --tensor-parallel-size 4 --max-model-len 262144 \
       --gpu-memory-utilization 0.85 --trust-remote-code --reasoning-parser qwen3 \
       --default-chat-template-kwargs '{"enable_thinking": true}'

``--trust-remote-code`` is the setting of the measured runs; the
Qwen3.8-Flash-Next checkpoints contain no custom code, and you can omit
the flag. The AWQ uint4 checkpoint fits on one MI355X (about 71 GiB at
load). Its measurements used no AITER environment variables:

.. code:: bash

   vllm serve <path-to-awq-per-token-checkpoint> --tensor-parallel-size 1 --max-model-len 262144 \
       --gpu-memory-utilization 0.85 --trust-remote-code --reasoning-parser qwen3 \
       --default-chat-template-kwargs '{"enable_thinking": true}'

What to check:

-  the server log shows
   ``PLE ple_embedding_mode=per_token table_rows=248320``;
-  the table is replicated on every tensor-parallel rank (1.18 GiB
   each);
-  a missing ``per_token_table.weight`` tensor is a load-time error.

Constraints of the vLLM change: one PLE layer only; ``ple_embed_dim``
must equal heads x head dim; the ``per_token`` and ``zero`` modes are
implemented for ROCm (other platforms raise ``NotImplementedError``);
sequence parallelism is not supported in these modes yet. The ``zero``
mode (no table, ``E = 0``) is an ablation baseline.

9.2 DeepSeek-V4.1-Flash: ``--engram-config`` (pending)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: alert alert-block alert-warning

   PENDING The –engram-config option below requires the Engram serving
   patch for vLLM, which is not public yet. Released vLLM versions do
   not have this option and cannot serve the Token Engram tables.

Engram serving patch: [FILL IN: vLLM PR: ]. The mode is selected with
``--engram-config``; the table directory holds ``U_L1_bf16.npy`` and
``U_L14_bf16.npy``. Measured with the patched vLLM on two MI355X GPUs:

.. code:: bash

   VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 \
   vllm serve <path-to-token-engram-checkpoint> --tokenizer-mode deepseek_v41 --trust-remote-code \
       --tensor-parallel-size 2 --max-model-len 262144 --gpu-memory-utilization 0.75 \
       --attention-backend ROCM_FLASHMLA_SPARSE_DSV4 --moe-backend aiter \
       --compilation-config '{"mode": 3, "cudagraph_mode": "FULL_AND_PIECEWISE"}' \
       --engram-config '{"mode": "per_token", "replacement_tables": "<path-to-token-engram-checkpoint>/per_token_table"}'

If your vLLM build lists ``ROCM_FLASHMLA_SPARSE_DSV41``
(``vllm serve --help``), pass that backend instead of
``ROCM_FLASHMLA_SPARSE_DSV4``.

What the engine does and what to check:

-  the log shows ``Resolved Engram configuration`` with
   ``mode='per_token'``;
-  it maps the input ids to compressed ids once per step, and each
   Engram layer fills its rows with an index lookup into ``U``;
   projection, gate and residual are unchanged;
-  with tensor parallelism, each rank keeps a slice of the 24 hash
   columns of ``U`` (1.218 GB / TP per layer), and the rows are
   all-gathered as for the original lookup;
-  other modes: ``"ngram"`` (default, original tables), ``"zero"`` (no
   lookup, an ablation baseline) and ``"global_mean"`` (needs
   ``global_mean_L<layer>.npy``, written by the build);
-  restrictions: ``embedding_across_dp``, ``dp_shared_memory`` and
   ``use_thp`` must be off, and each file must load with ``np.load`` as
   shape (99092, 24, 256).

Thinking is on by default (reasoning effort 75, the chat template
default). Pass ``chat_template_kwargs`` ``{"reasoning_effort": 100}`` to
set the effort, or ``{"enable_thinking": false}`` for non-thinking.

10. Results of the released tables
----------------------------------

Measured with the vLLM changes of Section 9 on AMD Instinct MI355X GPUs;
5 runs (seeds 1234 to 1238) unless noted; scores are accuracy in %
(pass@1 for LiveCodeBench), mean ± standard error. BFCL v4 is the
Berkeley Function Call Leaderboard (a fork at commit ``dac44e7`` with
local patches; for DeepSeek-V4.1-Flash with a DeepSeek-V4.1 model
handler) without the ``web_search`` category. LiveCodeBench v6 uses the
131 problems from 2025-02-01 to 2025-05-01 (official runner at commit
``28fef95e``, dataset ``livecodebench/code_generation_lite`` at revision
``0fe84c39``). GSM8K is scored differently for the two models (Sections
10.1 and 10.2), so do not compare GSM8K across models. Results with
other hardware, software or settings can differ.

10.1 Qwen3.8-Flash-Next
~~~~~~~~~~~~~~~~~~~~~~~

Thinking enabled, reasoning effort xhigh (the chat template default);
temperature 1.0, top_p 0.95, top_k 20; maximum generation 253,952
tokens. Harnesses: lm-evaluation-harness 0.4.13 (GSM8K, MMLU-Pro,
GPQA-Diamond; GSM8K scored by strict match), BFCL and LiveCodeBench as
above. The difference is ``U`` minus the original table, paired per
question.

BF16, tensor parallel 4:

+-------------+------------------+------------------+------------------+
| Benchmark   | Original n-gram  | Per-token table  | Difference       |
|             | table            | ``U``            |                  |
+=============+==================+==================+==================+
| GSM8K       | 97.00 ± 0.08     | 95.98 ± 0.16     | -1.02 ± 0.25     |
| (5-shot)    |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| MMLU-Pro    | 87.97 ± 0.11     | 86.79 ± 0.06     | -1.18 ± 0.13     |
| (5-shot,    |                  |                  |                  |
| all 12,032  |                  |                  |                  |
| questions)  |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| G           | 92.12 ± 0.72     | 92.02 ± 0.49     | -0.10 ± 0.90     |
| PQA-Diamond |                  |                  |                  |
| (0-shot)    |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| BFCL v4     | 66.21 ± 0.23     | 66.46 ± 0.20     | +0.25 ± 0.53     |
| (overall)   |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| Li          | 88.09 ± 1.17     | 86.41 ± 1.04     | -1.68 ± 1.15     |
| veCodeBench |                  |                  |                  |
| v6          |                  |                  |                  |
+-------------+------------------+------------------+------------------+

Quark AWQ uint4 g128 (routed experts quantized with Quark, same table
``U``), one GPU; the baseline is the same AWQ checkpoint with the
original n-gram table:

+-------------+------------------+------------------+------------------+
| Benchmark   | Original n-gram  | Per-token table  | Difference       |
|             | table            | ``U``            |                  |
+=============+==================+==================+==================+
| GSM8K       | 97.07 ± 0.11     | 96.38 ± 0.20     | -0.70 ± 0.23     |
| (5-shot)    |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| MMLU-Pro    | 87.79 ± 0.07     | 86.72 ± 0.03     | -1.07 ± 0.13     |
| (5-shot,    |                  |                  |                  |
| all 12,032  |                  |                  |                  |
| questions)  |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| G           | 92.12 ± 0.34     | 91.11 ± 0.71     | -1.01 ± 0.88     |
| PQA-Diamond |                  |                  |                  |
| (0-shot)    |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| BFCL v4     | 67.50 ± 0.34     | 65.55 ± 0.37     | -1.95 ± 0.51     |
| (overall)   |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| Li          | 87.63 ± 0.82     | 88.24 ± 0.92     | +0.61 ± 1.04     |
| veCodeBench |                  |                  |                  |
| v6          |                  |                  |                  |
+-------------+------------------+------------------+------------------+

-  The largest changes are GSM8K and MMLU-Pro for both checkpoints (-0.7
   to -1.2 points, 3 to 9 standard errors) and BFCL v4 for the AWQ
   checkpoint (-1.95 ± 0.51).
-  The GPQA-Diamond and LiveCodeBench differences are within 1.5
   standard errors.

10.2 DeepSeek-V4.1-Flash
~~~~~~~~~~~~~~~~~~~~~~~~

Two MI355X GPUs, tensor parallel 2 (the serve command of Section 9.2);
temperature 1.0, top_p 0.95; maximum generation 253,952 tokens with
thinking, 8,192 without (GPQA-Diamond 16,384, LiveCodeBench 32,768);
``--max-model-len`` 262,144 with thinking, 65,536 without (BFCL and
LiveCodeBench 262,144). The original tables were served from host memory
(``--engram-config '{}'``); “Zero lookup” sets the Engram lookup output
to 0 (``--engram-config '{"mode": "zero"}'``, the tables removed without
a replacement). GSM8K is scored format-aware (the number after ``####``,
else a boxed answer, else an ``Answer:`` line, else the last number),
MMLU-Pro and GPQA-Diamond by strict match. With thinking, MMLU-Pro uses
a 3,000-question stratified subset and 3 runs, and BFCL entries that
exceed the 262,144-token context count as failures.

+-------------+------------------+------------------+------------------+
| Thinking,   | Original tables  | Zero lookup      | Token Engram     |
| reasoning   |                  |                  | ``U``            |
| effort 100  |                  |                  |                  |
+=============+==================+==================+==================+
| GSM8K       | 97.24 ± 0.10     | 96.47 ± 0.18     | 97.15 ± 0.07     |
| (5-shot,    |                  |                  |                  |
| fo          |                  |                  |                  |
| rmat-aware) |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| MMLU-Pro    | 87.07 ± 0.11     | 84.23 ± 0.10     | 85.73 ± 0.22     |
| (5-shot,    |                  |                  |                  |
| 3,0         |                  |                  |                  |
| 00-question |                  |                  |                  |
| subset, 3   |                  |                  |                  |
| runs)       |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| G           | 90.10 ± 0.72     | 88.99 ± 0.56     | 89.60 ± 0.61     |
| PQA-Diamond |                  |                  |                  |
| (0-shot)    |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| BFCL v4     | 72.72 ± 0.31     | 61.88 ± 1.01     | 74.03 ± 0.33     |
| (overall)   |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| Li          | 89.92 ± 0.74     | 90.38 ± 0.57     | 89.77 ± 0.39     |
| veCodeBench |                  |                  |                  |
| v6          |                  |                  |                  |
+-------------+------------------+------------------+------------------+

+-------------+------------------+------------------+------------------+
| Thinking,   | Original tables  | Zero lookup      | Token Engram     |
| reasoning   |                  |                  | ``U``            |
| effort 75   |                  |                  |                  |
| (chat       |                  |                  |                  |
| template    |                  |                  |                  |
| default)    |                  |                  |                  |
+=============+==================+==================+==================+
| GSM8K       | 96.92 ± 0.15     | 96.68 ± 0.07     | 97.13 ± 0.06     |
| (5-shot,    |                  |                  |                  |
| fo          |                  |                  |                  |
| rmat-aware) |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| MMLU-Pro    | 87.20 ± 0.20     | 84.51 ± 0.08     | 85.13 ± 0.25     |
| (5-shot,    |                  |                  |                  |
| 3,0         |                  |                  |                  |
| 00-question |                  |                  |                  |
| subset, 3   |                  |                  |                  |
| runs)       |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| G           | 90.00 ± 0.54     | 89.19 ± 0.41     | 88.69 ± 0.41     |
| PQA-Diamond |                  |                  |                  |
| (0-shot)    |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| BFCL v4     | 74.10 ± 0.12     | 59.80 ± 0.59     | 74.51 ± 0.52     |
| (overall)   |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| Li          | 89.16 ± 0.78     | 87.48 ± 0.75     | 86.56 ± 0.39     |
| veCodeBench |                  |                  |                  |
| v6          |                  |                  |                  |
+-------------+------------------+------------------+------------------+

+-------------+------------------+------------------+------------------+
| Thinking,   | Original tables  | Zero lookup      | Token Engram     |
| reasoning   |                  |                  | ``U``            |
| effort 50   |                  |                  |                  |
+=============+==================+==================+==================+
| GSM8K       | 96.97 ± 0.19     | 96.65 ± 0.06     | 96.89 ± 0.15     |
| (5-shot,    |                  |                  |                  |
| fo          |                  |                  |                  |
| rmat-aware) |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| MMLU-Pro    | 86.89 ± 0.14     | 84.31 ± 0.02     | 85.02 ± 0.22     |
| (5-shot,    |                  |                  |                  |
| 3,0         |                  |                  |                  |
| 00-question |                  |                  |                  |
| subset, 3   |                  |                  |                  |
| runs)       |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| G           | 89.60 ± 0.52     | 88.38 ± 0.83     | 89.39 ± 0.32     |
| PQA-Diamond |                  |                  |                  |
| (0-shot)    |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| BFCL v4     | 74.54 ± 0.43     | 58.25 ± 0.62     | 74.13 ± 0.40     |
| (overall)   |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| Li          | 87.79 ± 0.93     | 87.79 ± 0.54     | 87.79 ± 0.68     |
| veCodeBench |                  |                  |                  |
| v6          |                  |                  |                  |
+-------------+------------------+------------------+------------------+

+-------------+------------------+------------------+------------------+
| N           | Original tables  | Zero lookup      | Token Engram     |
| on-thinking |                  |                  | ``U``            |
+=============+==================+==================+==================+
| GSM8K       | 96.79 ± 0.07     | 95.28 ± 0.05     | 95.95 ± 0.20     |
| (5-shot,    |                  |                  |                  |
| fo          |                  |                  |                  |
| rmat-aware) |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| MMLU-Pro    | 83.69 ± 0.05     | 79.54 ± 0.13     | 80.28 ± 0.10     |
| (5-shot,    |                  |                  |                  |
| all 12,032  |                  |                  |                  |
| questions)  |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| G           | 77.47 ± 0.44     | 71.11 ± 0.80     | 74.55 ± 0.91     |
| PQA-Diamond |                  |                  |                  |
| (0-shot)    |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| BFCL v4     | 63.23 ± 0.34     | 45.34 ± 0.17     | 55.71 ± 0.75     |
| (overall)   |                  |                  |                  |
+-------------+------------------+------------------+------------------+
| Li          | 67.02 ± 0.88     | 61.53 ± 1.73     | 69.47 ± 1.00     |
| veCodeBench |                  |                  |                  |
| v6          |                  |                  |                  |
+-------------+------------------+------------------+------------------+

-  With thinking, ``U`` is within 2.6 points of the original tables on
   every benchmark and effort level.
-  Without thinking, ``U`` recovers part of the loss of the zero lookup
   but stays 2.9 to 7.5 points below the original tables on
   GPQA-Diamond, MMLU-Pro and BFCL v4.

11. Troubleshooting
-------------------

Both models:

-  **``token id out of range``**: the documents were tokenized with
   another tokenizer than the model’s.
-  **``... dtype ..., expected BF16`` / ``expected F8_E4M3``**: the
   n-gram table was converted or quantized by another tool. Build from
   the original tables (Qwen3.8-Flash-Next: BF16, which Quark keeps
   because the template excludes ``*.ple.*``; DeepSeek-V4.1-Flash: FP8
   E4M3 with E8M0 scales).
-  **``the output directory must differ from the source checkpoint``**
   or **``... shard(s) of the index are missing``**: ``install`` and
   ``strip`` write a new directory and need every shard of the source
   checkpoint.
-  **Out of memory**: lower ``threads`` or ``chunk_positions``; the
   float64 sums alone take 5.1 GB (Qwen3.8-Flash-Next) or 4.87 GB per
   layer (DeepSeek-V4.1-Flash; build one layer at a time, Section 8.2).
-  **Slow build**: the table rows are random reads. Put the table shards
   in the page cache before the build and keep them on a local disk.
-  **Few seen classes**: expected for small corpora; unseen classes use
   the fill row.

Qwen3.8-Flash-Next:

-  **``expected one PLE n-gram table``**: the directory is not a
   Qwen3.8-Flash-Next checkpoint with the original table, or the table
   was already removed (a per-token checkpoint cannot be used as the
   build source).
-  **``... in the checkpoint differs from the formula``** or
   **``the n-gram table does not match the hash layout``**:
   ``config.json`` does not match the checkpoint (for example an edited
   ``ngram_vocab_size_base`` or ``seed``).
-  **Chat-template tokens at the head mean**: the chat source went
   through the special-token-text filter; call ``filter_texts`` without
   ``special_strings`` for rendered chat text.
-  **vLLM ``NotImplementedError`` for ``per_token``**: the mode is
   implemented for ROCm only in the vLLM change.
-  **vLLM error about a missing per-token table tensor**:
   ``config.json`` says ``per_token`` but the table file or its index
   entry is missing; rerun ``install``.

DeepSeek-V4.1-Flash:

-  **``compressed vocabulary differs from engram_compressed_vocab_size``**:
   the tokenizer or the normalization differs from the model’s. Use the
   model’s own ``tokenizer.json`` and a recent ``tokenizers`` release;
   run ``check_hash``.
-  **``sum of the prime moduli differs from engram_num_embeddings``**:
   ``config.json`` does not belong to the checkpoint.
-  **``inference/engram.py differs from the reviewed file``**: the
   reference code changed; review it before you pass
   ``expected_sha256=None`` to ``check_hash``.
-  **vLLM fails to load ``engram.embed.*`` tensors in the per-token
   mode**: the checkpoint still contains the n-gram tables; run
   ``strip``.
-  **vLLM rejects the table file**: check
   ``np.load(path).shape == (99092, 24, 256)`` and dtype ``uint16``.
-  **Role tokens at the global mean**: expected with the released chat
   rendering (Section 3.2); add chat data rendered with the DeepSeek
   chat template if you want those rows calibrated.

Summary
-------

-  The per-token table is the per-class mean of the hashed n-gram lookup
   output over a calibration corpus (Qwen3.8-Flash-Next: per token id;
   DeepSeek-V4.1-Flash: per compressed id and Engram layer); unseen
   classes use a fill row.
-  It is computed on CPU from the configuration, the tokenizer and the
   table shards; no forward pass and no GPU are needed. One helper,
   ``per_token_table.py``, covers both models.
-  It replaces 102.4 GB of n-gram table with 1.27 GB
   (Qwen3.8-Flash-Next) and 202.8 GB with 2 x 1.218 GB
   (DeepSeek-V4.1-Flash). For Qwen3.8-Flash-Next it combines with
   Quark-quantized checkpoints, because the Quark ``qwen4_exp`` template
   keeps the PLE module in BF16.

Caveats:

-  The table keeps only the token-dependent part of the n-gram
   embedding. Expect a small accuracy change; for DeepSeek-V4.1-Flash
   without thinking the losses reach 7.5 points on BFCL v4 (Section 10).
-  Classes that are rare in your corpus get noisy rows; use a corpus of
   0.5B tokens or more for a production table. A demo-sized corpus is
   not a substitute for the released tables.
-  Hugging Face ``transformers`` does not implement the per-token modes;
   serving needs the vLLM changes of Section 9, which are not public
   yet. For DeepSeek-V4.1-Flash the mode is selected at serve time, not
   in ``config.json``.

Further reading:

-  `AMD Quark
   documentation <https://quark.docs.amd.com/latest/index.html>`__
-  `Exporting to Hugging Face format with
   Quark <https://quark.docs.amd.com/latest/pytorch/export/quark_export_hf.html>`__
-  `Language model PTQ with
   Quark <https://quark.docs.amd.com/latest/pytorch/llm_quark.html>`__
-  `Qwen/Qwen3.8-Flash-Next <https://huggingface.co/Qwen/Qwen3.8-Flash-Next>`__
-  `deepseek-ai/DeepSeek-V4.1-Flash <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash>`__,
   including the reference ``inference/engram.py``

License
-------

-  This tutorial and the tables it builds are not provided, evaluated or
   endorsed by the Qwen team or by DeepSeek-AI.
-  **Tutorial code:** MIT license, like AMD Quark.
   ``DeepSeekEngram._token_map()`` in ``per_token_table.py`` is adapted
   from the model’s ``inference/engram.py`` (MIT, Copyright (c) 2023
   DeepSeek; the notice is in the module header).
-  **Models:**

   -  Qwen3.8-Flash-Next, checkpoints derived from it and per-token
      tables built from its weights are under the Qwen Community License
      1.0 (see the ``LICENSE`` file of the `model
      repository <https://huggingface.co/Qwen/Qwen3.8-Flash-Next>`__).
      The license requires the model name to be shown in products above
      100 million monthly active users or 20 million US dollars of
      monthly revenue, and a separate license from Qwen for
      Model-as-a-Service or AI Work Assistant businesses; read it before
      you serve the model to third parties.
   -  DeepSeek-V4.1-Flash, including the reference
      ``inference/engram.py`` that Section 2.2 runs, is released under
      the MIT license (see the ``LICENSE`` file of the `model
      repository <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash>`__).

-  **Datasets:** the notebook downloads its data at run time and does
   not redistribute it. Check each dataset card before use:

   -  demo: ``Salesforce/wikitext`` (CC BY-SA 3.0 and GFDL),
      ``databricks/databricks-dolly-15k`` (CC BY-SA 3.0);
   -  released corpora (Section 3.2), in addition:
      ``wikimedia/wikipedia`` (CC BY-SA 3.0 and GFDL),
      ``HuggingFaceFW/fineweb-edu``, ``HuggingFaceFW/fineweb-2``,
      ``HuggingFaceTB/finemath`` and ``open-web-math/open-web-math``
      (ODC-By 1.0, also subject to the Common Crawl terms of use),
      ``OpenAssistant/oasst2`` (Apache 2.0; Qwen3.8-Flash-Next corpus
      only), ``common-pile/stackexchange`` (CC BY-SA 2.5, 3.0 or 4.0 per
      post), ``common-pile/wikimedia`` (CC BY-SA 4.0),
      ``common-pile/arxiv_papers`` (CC BY, CC BY-SA, CC0 or public
      domain per paper), ``common-pile/stackv2`` and
      ``common-pile/stackv2_edu_filtered`` (Blue Oak Council certified
      permissive licenses, per file), ``common-pile/project_gutenberg``
      and ``common-pile/pre_1929_books`` (public domain in the US),
      ``common-pile/cccc`` (pages from domains that Common Pile lists as
      Creative Commons; no per-page license is recorded; the Common
      Crawl terms of use apply) and ``PleIAs/common_corpus`` (public
      domain, CC0 or CC BY, as labelled by the publisher);
   -  the Qwen3.8-Flash-Next chat template, also used to render the chat
      data of the DeepSeek-V4.1-Flash corpus, is part of a repository
      under the Qwen Community License 1.0;
   -  the AWQ command of Section 8.1 uses the ``pileval`` calibration
      set of the Quark example script (``mit-han-lab/pile-val-backup``,
      a sample of The Pile validation split; its card declares no
      license, so check the terms of The Pile before use).
