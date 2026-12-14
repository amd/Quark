# quark-eval

```{warning}
`quark.experimental.eval` is an **experimental** feature of AMD Quark: its Python API, command line (`quark-cli eval`), configuration and result formats may change or be removed at any time, without notice. It is provided "as is", without warranty of any kind, and you use it at your own risk.
```

A Quark-branded, backend-neutral **evaluation broker**. `quark-eval` dispatches
benchmark requests to *existing* evaluators (lm-evaluation-harness, EvalScope, BFCL, …)
behind one uniform CLI, input schema, and result schema — re-implementing no evaluator
internals. Each backend runs in its own subprocess and its own virtual environment, so
conflicting dependencies never meet.

```{toctree}
:maxdepth: 2
:caption: Contents

install
overview
python_api
services
backends
evalscope
getting_started_bfcl
getting_started_swebench
harbor_workflow
pier
adding_a_backend
api
```

## Quickstart

quark-eval ships inside AMD Quark; see [Installation](install.md).
Then run a single-backend evaluation:

```bash
quark-cli eval lm-eval run --runtime subprocess --model-url http://localhost:8000/v1 --tasks hellaswag --output-dir ./out
```

Or from a config file that pairs a `services:` map with a `workloads:` list:

```yaml
api_version: quark-eval/v1
services:
  main: { engine: { type: api, id: meta-llama/Llama-3.1-8B, url: http://localhost:8000/v1 } }
output_dir: ./results/run
workloads:
  - backend: lm-eval
    runtime: { kind: subprocess }
    service: main
    tasks: [hellaswag, mmlu]
    args: { apply_chat_template: true, limit: 100, gen_kwargs: { temperature: 0.0 } }
```

```bash
quark-cli eval run --config run.yaml
```
