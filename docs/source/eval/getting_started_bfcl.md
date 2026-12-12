# Getting started with BFCL

```{warning}
`quark.experimental.eval` is an **experimental** feature of AMD Quark: its Python API, command line (`quark-cli eval`), configuration and result formats may change or be removed at any time, without notice. It is provided "as is", without warranty of any kind, and you use it at your own risk.
```

This page runs two [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html)
(BFCL V4) cases through quark-eval against a model server you already run.

## What it measures

Each case gives the model some functions and a user request, and checks that the model
calls the right functions with the right arguments. The metric is `accuracy`: correct
cases divided by total cases.

`tasks` takes a BFCL category (`simple_python`, `live_multiple`, ...) or a collection
(`non_live`, `live`, `multi_turn`, `web_search`, `memory`, `agentic`, `all_scoring`).
`bfcl test-categories` lists them.

## How a run works

One `quark-cli eval run` runs two steps: `bfcl generate` sends the cases to your server,
then `bfcl evaluate` grades the responses. quark-eval does not start the server.

## Prerequisites

- An OpenAI-compatible server that serves `/v1/completions` (vLLM and SGLang do by default):
  `curl -sS http://127.0.0.1:8000/v1/models`
- Internet access on first use: PyPI, and the Hugging Face hub for the model's tokenizer.
- Optional: a [SerpAPI](https://serpapi.com/) key in `SERPAPI_API_KEY`, only if you run the
  `web_search` categories. Every other category runs without it.

## Install

Install quark-eval only; it installs BFCL itself, so do not install BFCL next to it:

```bash
python3 -m venv ~/venvs/quark-eval && source ~/venvs/quark-eval/bin/activate
pip install "amd-quark[eval]"
```

The first real run builds BFCL's own virtualenv under `~/.cache/quark-eval/envs/` from
the lock file quark-eval ships (`eval/src/quark_eval/backends/bfcl/uv.lock`), which pins
`bfcl-eval` 2026.3.23 and every package it needs. BFCL's packages (for example
`numpy==1.26.4`) never meet quark-eval's or another backend's. Later runs reuse the
virtualenv. A dry run never builds it.

If you must use a virtualenv you prepared yourself (offline machines, pre-built images),
install the same locked packages into it and set `QUARK_EVAL_BFCL_PYTHON` to its
`bin/python` (`Scripts\python.exe` on Windows). quark-eval warns that such a run is outside its pinned environment and records
the interpreter in the result:

```bash
UV_PROJECT_ENVIRONMENT=~/venvs/bfcl uv sync --frozen --project eval/src/quark_eval/backends/bfcl
export QUARK_EVAL_BFCL_PYTHON=~/venvs/bfcl/bin/python
```

> In an installed AMD Quark there is no checkout: `eval/src/quark_eval` is the package's own directory, printed by `python -c "import quark.experimental.eval, pathlib; print(pathlib.Path(quark.experimental.eval.__file__).parent)"`.


## The model

`services.main.engine.id` must be a model name BFCL knows (`bfcl models`), for example
`Qwen/Qwen3-8B-FC`. BFCL builds the prompt itself and sends it to `/v1/completions` with
the model's Hugging Face id (`Qwen/Qwen3-8B`), so serve it under that name. No tool-call
flags are needed:

```bash
vllm serve Qwen/Qwen3-8B --port 8000
```

## Config

```bash
cp eval/examples/bfcl_simple.yaml my_bfcl.yaml
```

The service is `engine.type: api`, a server you run, at `engine.url`. The example grades
`simple_python_0` and `simple_python_1`. Delete `test_case_ids_to_generate` to grade the
whole category. The `args` keys are bfcl's own option names, so `num-threads` is
`bfcl generate --num-threads`: the number of parallel requests to your server. The
[bfcl reference](backends.md#bfcl) lists them all. An `engine.api_key` is passed through
the environment, never on the command line.

## Dry run

```bash
quark-cli eval run --config my_bfcl.yaml --dry-run
```

You should see two steps: `python -m bfcl_eval generate ... --skip-server-setup` and
`python -m bfcl_eval evaluate ... --partial-eval`.

## Run

```bash
quark-cli eval run --config my_bfcl.yaml
```

The example takes under a minute. It ends with
`quark-cli eval: wrote ./out/bfcl_simple/quark_eval_result.yaml`.

## Results

In `quark_eval_result.yaml`, `runs[0].results[0].metrics` holds `accuracy`.
`extensions.bfcl.categories` has the per-category counts. BFCL's own files are under
`./out/bfcl_simple/workloads/bfcl/` (`result/`, `score/`).

`score/data_overall.csv` has an `Overall Acc` that counts categories you did not run as
zero, so use the per-category `accuracy` unless `extensions.bfcl.leaderboard_comparable`
is true (a full `all_scoring` run).

## Clean up

Stop the model server, then `rm -rf ./out/bfcl_simple`.

## Troubleshooting

- **`building the 'bfcl' venv failed`**: the install into BFCL's virtualenv failed; the
  message ends with uv's error. Fix it (often network access to PyPI) and rerun.
- **`QUARK_EVAL_BFCL_PYTHON=... does not have bfcl-eval installed`** (or `does not exist`, `is not an
  executable file`, `is not a working Python 3 interpreter`): the variable points at something
  quark-eval cannot use. Install the locked packages into that environment (see Install) or unset the
  variable. A package BFCL needs but quark-eval does not check, such as `soundfile`, shows up as
  `No module named soundfile` in the logs: install it into the same environment.
- **`Unknown model_name`**: the model is not in `bfcl models`. Use a listed name.
- **The server returns 404 for the model**: serve it under the Hugging Face id, for
  example `vllm serve ... --served-model-name Qwen/Qwen3-8B`.
- **Every case fails**: the server must serve `/v1/completions`, not only
  `/v1/chat/completions`.
- **`no bfcl score for ...`**: the evaluate step failed. See `./out/bfcl_simple/workloads/bfcl/_logs/` (`phase-2.stderr.log` is the evaluate step).
