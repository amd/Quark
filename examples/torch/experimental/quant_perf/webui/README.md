# Quant-Perf Web UI (agent-driven)

A local web UI for [`quark-quant-perf`](../../../../../quark/experimental/torch/quant_perf): quantize a model, check its accuracy, and measure or optimize its throughput. You configure a run in a form, and a **Claude Code agent** runs it through [`claude-agent-sdk`](https://pypi.org/project/claude-agent-sdk/). The agent:

- reads a short request from web form;
- builds the `quark-quant-perf` command with the repo's `quark-torch-quant-perf` skill and runs it;
- watches the session and resumes it if it stops early;
- writes a summary.

While it works, you follow along live, chat with it, answer its questions, approve or deny commands outside the permission policy, switch its model, and cancel.

The server runs the real pipeline by default. Developers can use [mock mode](#mock-mode) to exercise the UI without GPU work.

## Prerequisites

Set up the Quant-Perf environment first: follow steps 1–3 of the [Quant-Perf Quick Start](../../../../../quark/experimental/torch/quant_perf/QUICKSTART.md) (start the vLLM ROCm container, install Claude Code, install Quark with the `quant_perf` extra and check GPU profiling). Follow step 4 for `optimize` runs. The [Quant-Perf README](../../../../../quark/experimental/torch/quant_perf/README.md#installation) covers the runtime components and environment variables in detail. Then install the UI dependencies in the same container:

```bash
pip install fastapi uvicorn claude-agent-sdk
```

The agent needs Claude Code to be authenticated. Either log in once with `claude auth login`, or export `ANTHROPIC_API_KEY` before starting the server. The agent loads only the repository's project settings, so an `apiKeyHelper` configured in `~/.claude/settings.json` is not used; put it in the repository's `.claude/settings.json` instead. The form checks authentication in exactly the agent's context, and Start is disabled while the agent is unavailable.

For **real mode**, `quark-quant-perf` must be on `PATH`, and the container needs vLLM and `lm-eval` (the accuracy gate uses GSM8K). Check with `quark-quant-perf --help`.

## Start the server

Run from the `quant_perf` example directory:

```bash
cd examples/torch/experimental/quant_perf

python -m webui --model-root /models
```

The server prints a URL with an access token, for example `http://127.0.0.1:8090/?token=...`. Open that URL. The token is then kept in a cookie.

If the server runs on a remote GPU host, tunnel the port and open the printed URL locally:

```bash
ssh -L 8090:localhost:8090 <gpu-host>
```

| Option | Default | Description |
|--------|---------|-------------|
| `--port` | `8090` | UI port. The `quark-quant-perf` vLLM server uses 8080, so keep them different |
| `--host` | `127.0.0.1` | Bind address. Anything other than `localhost` prints a warning; prefer an SSH tunnel |
| `--model-root` | `/` | Folders that can be browsed and used for model paths; the agent may also read anything under them. Repeatable; pass specific folders (e.g. `--model-root /models`) to restrict both |
| `--runs-dir` | `~/.quark/mix_precision_runs` (or `$QUARK_MP_RUNS_DIR`) | Where run records are stored |
| `--agent-model` | `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-fable-5-1` | Models offered in the form. Repeatable; the first is the default |
| `--mock` | off | [Development mode](#mock-mode) with a scripted pipeline |
| `--no-token` | off | Disable the access token (not recommended) |

## Start a run

1. **Fill in the form.** The fields map one-to-one to `quark-quant-perf` options; each field shows its flag and help text under it. The main ones:
   - **Model**: a local folder (use **Browse…**) or a Hugging Face repo id such as `Qwen/Qwen3-8B`;
   - **GPU type**, **Layer precision modes**, **KV cache modes**, or a **Fixed quantization recipe** instead of a search;
   - **Max relative accuracy loss** (the accuracy gap) and the GSM8K sample counts;
   - **Performance mode** and **Target throughput gain**;
   - **GPUs**: pick consecutive GPUs; their count is the tensor-parallel size;
   - less common options are in the collapsed advanced groups.
2. **Pick the agent settings.** Choose the Claude model and the autonomy level:
   - `full` (default): the agent never waits for an approval. Every command and tool is allowed, it resumes or relaunches the session as often as needed, and it decides on its own instead of asking you. Only three guards remain, and they redirect the agent without waiting for you: a second concurrent launch of the same session, `sleep` polling, and printing secret environment variables;
   - `assisted`: commands outside the policy wait for your approval; the agent resumes a stopped session on its own, up to 3 times;
   - `strict`: like `assisted`, and every resume also needs your approval.

   You can also add instructions for the agent.
3. **Check the pre-flight results.** Blockers (for example a missing model or a port clash) disable Start. Warnings (for example a busy GPU) do not.
4. **Optionally review what will run.** The **Command** tab shows the equivalent `quark-quant-perf` command. The **Prompt** button shows the request the agent will receive, and you can edit it there before starting. When the run starts, the server appends fixed instructions for the UI tools (and, in mock mode, a note that the CLI is a mock); they are not shown on the page.
5. Click **Start agent run**.

## Complete example: accuracy-only search

This run uses the [accuracy-only mode](../../../../../quark/experimental/torch/quant_perf/README.md#accuracy-only) from the UI: search at most 5 MXFP4 / PTPC-FP8 configurations of `Qwen3.5-35B-A3B` on one MI350X GPU and accept at most 5% relative GSM8K loss.

1. Start the server (`python -m webui --model-root /models`) and open the printed URL.
2. Fill in the form:

   | Field | Value |
   |---|---|
   | Day-0 model support | Unchecked (default); enable for new-model compatibility exploration |
   | Model | `/models/Qwen3.5-35B-A3B` (**Browse…** works too) |
   | GPU type | `mi350x` (the detected type is pre-selected; MI350X and MI355X both report gfx950) |
   | Layer precision modes | `mxfp4`, `ptpc_fp8` |
   | KV cache modes | `native` only (untick `fp8`) |
   | Max relative accuracy loss | `0.05` |
   | Max search candidates | `5` |
   | GSM8K samples per search candidate | `64` |
   | GSM8K samples for the accuracy gate | `1319` |
   | Performance mode | `off` |
   | GPUs | `0` (tensor parallel 1) |
   | Agent model / autonomy | defaults (`claude-opus-5-5`, `full`) |

3. Check the **Command** tab. It shows the accuracy-only command for these settings, with `--session-dir <runs-dir>/<run-id>/session`:

   ```bash
   quark-quant-perf \
     --model /models/Qwen3.5-35B-A3B \
     --gpu-type mi350x \
     --accuracy-gap 0.05 \
     --performance-mode off \
     --max-search-candidates 5 \
     --layer-precision-candidates mxfp4 ptpc_fp8 \
     --kv-cache-precision-candidates native \
     --search-gsm8k-num-samples 64 \
     --gpu-id 0 \
     --vllm-extra-arg '--tensor-parallel-size 1' \
     --session-dir ~/.quark/mix_precision_runs/<run-id>/session
   ```

   Options left at their CLI default (here `--gsm8k-num-samples 1319`) are omitted. The pre-flight list must show no blocker; then click **Start agent run**.
4. Follow the run page. The stage tiles move through *Baseline health*, *Quantize / search* (the candidate table and charts fill in), *Accuracy gate* and *FINAL reports*. Expect a few hours for a model of this size.
5. Check the final status. When the session ends, the stage tile and the **Runs** page show the verdict, for example `done`. The agent's summary card shows the **Accepted config**: the configuration of the exported checkpoint. If the search winner failed the full accuracy gate and `quark-quant-perf` exported a fallback, the summary also shows that **Screening winner** separately. The same status is available outside the UI:

   ```bash
   quark-quant-perf status --session ~/.quark/mix_precision_runs/<run-id>/session
   ```

6. Read the report: the **`quark-quant-perf` final report** card renders `session/reports/final.md`. It and `final.json`, `session_report.md` and `state.json` can also be downloaded from the run page.
7. Use the exported checkpoint: once the session ends, the run page shows its path in a **Quantized checkpoint** banner (the `quant_ckpt_dir` field of `session/state.json`), by default `~/.quark/mix_precision_runs/<run-id>/session/quant_ckpt/`. It is a Hugging Face checkpoint that vLLM can serve directly. Copy it out before deleting the run: **Delete** removes the whole run directory, including this checkpoint.

## Follow a run

The run page shows:

- A **current progress panel** above the conversation, with the active stage, operation detail and a running indicator. Available log counters describe the current operation, rather than a percentage of the entire pipeline;
- **Tiles** for the stage, pipeline LLM cost, search progress, accuracy gap, throughput gain and elapsed time, read from the `quark-quant-perf` session files (never from the agent's text);
- the **search table and charts**, the **final report** when the session ends, and the live `quark-quant-perf` log;
- the **agent activity**: its messages, tool calls and every permission decision, plus its cost.

The stage order is baseline health → quantize/search → load quantized model → accuracy gate → optional throughput/PerfOpt → FINAL reports. Loading the exported model is shown in every performance mode; only throughput/PerfOpt is omitted when performance is off.

Agent cost updates after each API response using token-rate estimates, then reconciles with the SDK result at the end of the turn. Pipeline LLM cost is accounted for separately from the supervising agent and refreshes from the saved usage ledger every second. Estimates and partial known subtotals are labelled; unavailable pricing is displayed as a dash.

Run-page warnings and terminal errors use compact notices. Full diagnostics are available in collapsed details with scrolling, which stay open during live status updates when expanded.

The final report keeps its conclusions and metrics visible. Its Data Quality Notes section shows a brief diagnostic summary with the full warnings in collapsed details with scrolling. Report updates preserve expanded details; the downloadable report retains all diagnostic text.

Resuming a session hides the previous final report from the run page until the current attempt reaches a terminal stage and finishes reporting. Existing report files remain downloadable while the new attempt runs.

From there you can:

- **Chat** with the agent at any time; it answers within seconds, even mid-run;
- **Approve** or **Deny** commands outside the policy (`assisted` and `strict` autonomy), and answer the agent's questions;
- switch the agent's model, or **Interrupt agent**;
- **Cancel run**: the agent stops `quark-quant-perf`; if any of its processes (vLLM workers included) still run 30 s later, the server sends `SIGTERM`, then `SIGKILL` to whatever ignores it;
- **Reattach agent** after a server restart: the agent resumes, and so does the `quark-quant-perf` session;
- apply a **suggested next run**, or **Clone** a run, to open a pre-filled form (nothing starts on its own).

The **Runs** page lists all runs with their verdict: `done`, `perf_failed`, `failed`, `base_unhealthy`, `cancelled` or `stopped`. The agent can only record a verdict that the session supports: a terminal stage from `state.json`, `cancelled` after you cancelled, or `stopped` for an unfinished session, and never while `quark-quant-perf` is still running.

If an agent turn fails (for example Claude Code is not logged in, or the API rate-limits it), the agent state turns to **error** with the cause and what to do next.

## Run directory

Each run is stored in `<runs-dir>/<run-id>/`:

| File | Contents |
|------|----------|
| `request.json` | The submitted form, the equivalent command arguments, GPUs and tensor parallelism |
| `prompt.md` | The prompt sent to the agent (`prompt.generated.md` too if you edited it) |
| `command.sh` | The equivalent `quark-quant-perf` command, for running by hand |
| `transcript.jsonl` | Every agent message and every permission decision |
| `agent.json` | Agent state, model history and cost |
| `summary.json` | The agent's summary and suggested next runs |
| `session/` | The `quark-quant-perf` session: `progress.json`, `state.json`, `reports/final.md`, `quant_perf.log`, … |

To resume or inspect a session outside the UI, use `quark-quant-perf status --session <run>/session` or rerun `command.sh`.

## Safety

- The server binds to `localhost` and requires the access token.
- With `assisted` or `strict` autonomy, the agent can only read the model roots, the run directory and the repo without approval, and can only write inside the run directory.
- With `full` autonomy (the default) the agent has the server user's full permissions: it can run any command, edit files, install packages and launch `quark-quant-perf` with options that differ from the form, without asking. Every decision is still logged in the transcript. Choose `assisted` or `strict` to keep the approval cards.
- With `assisted` or `strict` autonomy, a `quark-quant-perf` launch is approved automatically only if every option matches the form (model, precision modes, accuracy limit, candidate count, session directory, GPU, tensor parallelism, ...). On a relaunch the agent may add the recovery flags (`--retry-accuracy-gate`, `--retry-perfopt`, `--recheck-baseline`, `--fix-base-framework`, `--retry-compatibility`). Anything else needs your approval.
- The server never runs GPU work itself and never initializes a GPU context.
- There is no budget cap; the cost is shown live on the run page.

## Development and testing

### Mock mode

Use the current Python environment with Quark, the UI dependencies and Claude authentication configured as above. From `examples/torch/experimental/quant_perf`, run:

```bash
python -m webui --model-root /models --mock
```

Only `quark-quant-perf` is replaced by the [mock pipeline](mock_quant_perf). The supervising Claude agent still calls the API and incurs usage charges; the scripted pipeline does no GPU work. The form shows **Mock scenario** and **Mock speed** (0.1–100) only when the server starts with `--mock`.

| Scenario | What happens |
|---|---|
| `done` | Happy path: the search finds a winner and the accuracy gate passes; throughput 1.62x |
| `perf_failed` | Accuracy passes, but the throughput gain (1.18x) stays below the target |
| `accuracy_failed` | The search passes, but the full 1319-sample accuracy gate fails |
| `base_unhealthy` | The unquantized model scores about 0 on GSM8K |
| `crash_resume` | Crashes after 2 candidates; rerunning the same session resumes and finishes like `done`. Use it to test automatic resume (`assisted`) or the approval card (`strict`) |
| `slow` | Like `done`, but 20 s per candidate. Use it to test chat, cancel and reattach |

For `perf_failed`, set a **Target throughput gain** (for example 1.5) so there is a target to miss.

The server puts `webui/mock_quant_perf/bin` first on the agent's `PATH` and passes `QUARK_QP_MOCK_SCENARIO` and `QUARK_QP_MOCK_SPEED`. The fake CLI reuses Quark's argument parser and report writers. To run it directly from the same example directory:

```bash
PATH="$PWD/webui/mock_quant_perf/bin:$PATH" QUARK_QP_MOCK_SCENARIO=done QUARK_QP_MOCK_SPEED=10 \
  quark-quant-perf --model /models/any --gpu-type mi300x --session-dir /tmp/qp-mock
```
