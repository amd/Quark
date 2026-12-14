Quark Eval × SWE-bench
======================

This notebook checks that your served model answers with a tool call, as
mini-swe-agent needs, then runs the **swe-bench** backend on two
SWE-bench Lite instances and prints ``resolved``, the official harness’s
resolve rate.

You need a host where ``docker ps`` works and an OpenAI-compatible
server with tool calling (for Qwen3 on vLLM:
``--enable-auto-tool-choice --tool-call-parser hermes``). Set
``MODEL_URL`` and ``MODEL_ID`` (the served model name) before starting,
and install AMD Quark with its eval extra
(``pip install "amd-quark[eval]"``). The Quark Eval docs have the whole
walkthrough: Getting started with SWE-bench.

.. code:: python

    import json
    import os
    import urllib.request
    
    from quark.experimental.eval import ApiEngine, EvalRequest, Evaluator, ServiceConfig, SubprocessRuntimeSpec
    
    MODEL_URL = os.environ.get("MODEL_URL", "http://127.0.0.1:8000/v1").rstrip("/")
    MODEL_ID = os.environ.get("MODEL_ID", "Qwen3-8B")
    print("model:", MODEL_ID, "at", MODEL_URL)
    
    ev = Evaluator(accept_backend_install=True)  # installs the backend on first use (opt-in)
    print(ev.backend("swe-bench"))

1. The model answers with a tool call
-------------------------------------

One chat completion that offers a ``bash`` tool. mini-swe-agent works
only through tool calls, so a reply without one means the server’s
tool-call parser is missing. This starts no container.

.. code:: python

    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": "List the files in the current directory."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Run a shell command",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "max_tokens": 256,
    }
    request = urllib.request.Request(
        f"{MODEL_URL}/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    choice = json.load(urllib.request.urlopen(request, timeout=120))["choices"][0]
    print("finish_reason:", choice["finish_reason"])
    print("tool calls:", choice["message"].get("tool_calls"))

2. The request
--------------

Two SWE-bench Lite instances against your server: mini-swe-agent writes
a patch for each, then the official harness grades them.

.. code:: python

    eval_request = EvalRequest.for_backend(
        "swe-bench",
        ["lite"],
        runtime=SubprocessRuntimeSpec(),  # in the backend's own venv
        service=ServiceConfig(engine=ApiEngine(url=MODEL_URL, id=MODEL_ID)),  # a server you already run
        args={
            "instance": ["astropy__astropy-12907", "django__django-11099"],
            "workers": 2,  # agent containers at once
            "config": ["swebench.yaml", "model.model_kwargs.temperature=0.0"],  # mini-swe-agent's configs, merged in order
            "eval": {"workers": 2},  # graded at once
        },
        output_dir="./out/swebench_notebook",
    )

3. Dry run
----------

The commands the run would start, in order: the rerun guard, the pinned
dataset, mini-swe-agent (checked, then run once more for the instances
it ended on an error, such as a dropped connection), the official
harness’s ``swebench eval``, then the record of the images it used.
Nothing runs.

.. code:: python

    print(ev.plan(eval_request))  # what the command line's `run --dry-run` prints

4. Run, then the resolve rate
-----------------------------

The agent works on each instance in its own container, then the harness
grades the patches. The first run builds the backend’s venv and pulls
the two instance images.

.. code:: python

    result = ev.run(eval_request)
    for run in result.runs:
        print(f"status={run.status}")
        for task in run.results:
            for metric in task.metrics:
                print(f"  {task.task}: {metric.name} = {metric.value:.3f}")
        lite = run.extensions["swe-bench"]["tasks"].get("lite", {})
        print("  resolved:", lite.get("resolved_ids"), "| unresolved:", lite.get("unresolved_ids"))
