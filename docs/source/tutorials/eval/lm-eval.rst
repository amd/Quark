Quark Eval × lm-evaluation-harness
==================================

This notebook runs the **lm-eval** backend end to end:

1. a plain run (tiny ``pythia-14m`` on CPU, a built-in task), and
2. a **custom-extension** run: a metric and a task of your own, written
   below, which lm-eval runs without a fork.

Both write the same backend-neutral ``quark_eval_result.yaml``. Install
AMD Quark with its eval extra first (``pip install "amd-quark[eval]"``).
The first run downloads the model and the datasets from the Hugging Face
hub; set ``HF_HUB_OFFLINE=1`` before starting to run from your cache
instead.

.. code:: ipython3

    import logging
    from pathlib import Path
    
    from quark.experimental.eval import EvalRequest, Evaluator, PytorchEngine, ServiceConfig, SubprocessRuntimeSpec
    
    logging.basicConfig(level=logging.INFO, format="%(message)s")  # Quark Eval's progress
    ev = Evaluator(accept_backend_install=True)  # installs the backend on first use (opt-in)
    
    
    def show(result):
        for run in result.runs:
            print(f"workload={run.id} backend={run.backend['name']} status={run.status}")
            if run.error:
                print(f"  error: {run.error}")
            for task in run.results:
                for m in task.metrics:
                    print(f"  {task.task}: {m.name} = {m.value}")

1. Plain run
------------

One uniform config → lm-eval’s native ``python -m lm_eval run`` argv.
See the exact command with ``ev.plan`` (the CLI’s ``--dry-run``) first.

.. code:: ipython3

    plain = EvalRequest.for_backend(
        "lm-eval",
        ["lambada_openai"],
        runtime=SubprocessRuntimeSpec(),  # in the backend's own venv
        service=ServiceConfig(engine=PytorchEngine(model="EleutherAI/pythia-14m")),
        args={"limit": 3},
        output_dir="./out/nb_lmeval_plain",
    )
    print(ev.plan(plain))  # what the command line's `run --dry-run` prints

.. code:: ipython3

    show(ev.run(plain))

2. Custom-extension run
-----------------------

A bundle of extensions is a folder whose ``manifest.yaml`` names each
extension, the backends it is for and the code behind it. This one holds
a custom metric (``quark_lastword``) and a custom task that scores with
it. Its ``pyproject.toml`` makes it a package whose entry point lm-eval
finds the metric through. A request points at the bundle with ``ext``:
Quark Eval installs it into lm-eval’s environment and passes lm-eval its
``--include_path`` (the task) and ``--plugins`` (the metric). No fork,
no upstream edit.

.. code:: ipython3

    bundle = Path("my_ext")
    (bundle / "quark_ext" / "lmeval" / "tasks").mkdir(parents=True, exist_ok=True)
    for package in (bundle / "quark_ext", bundle / "quark_ext" / "lmeval"):
        (package / "__init__.py").touch()

.. code:: ipython3

    %%writefile my_ext/manifest.yaml
    extensions:
      # The metric: lm-eval imports the module (--plugins), whose decorator registers it.
      - name: quark_lastword
        kind: metric
        backends: [lm-eval]
        module: quark_ext.lmeval.quark_lastword_metric
        attr: quark_lastword
    
      # The task: lm-eval reads the YAML files of this folder (--include_path).
      - name: quark_lastword_task
        kind: task
        backends: [lm-eval]
        path: quark_ext/lmeval/tasks

.. code:: ipython3

    %%writefile my_ext/quark_ext/lmeval/quark_lastword_metric.py
    import lm_eval.api.metrics  # noqa: F401  (fills lm-eval's aggregation registry, which register_metric reads)
    from lm_eval.api.registry import register_metric
    
    
    @register_metric(metric="quark_lastword", higher_is_better=True, aggregation="mean")
    def quark_lastword(items: list) -> float:
        """1.0 if the generation contains the passage's last word; lm-eval passes [gold, prediction] per document."""
        gold, pred = items
        gold = str(gold).strip()
        return 1.0 if gold and gold in str(pred) else 0.0

.. code:: ipython3

    %%writefile my_ext/quark_ext/lmeval/tasks/quark_lastword.yaml
    # LAMBADA's passages without their last word; the model writes it, the custom metric scores it.
    task: quark_lastword
    dataset_path: EleutherAI/lambada_openai
    dataset_name: default
    output_type: generate_until
    test_split: test
    doc_to_text: "{{text.split(' ')[:-1]|join(' ')}}"
    doc_to_target: "{{' '+text.split(' ')[-1]}}"
    generation_kwargs:
      until: ["\n", "."]
      max_gen_toks: 5
    metric_list:
      - metric: quark_lastword
        aggregation: mean
        higher_is_better: true
    metadata:
      version: 1.0

.. code:: ipython3

    %%writefile my_ext/pyproject.toml
    # Quark Eval installs the bundle into lm-eval's environment, so lm-eval finds the metric through this entry point.
    [build-system]
    requires = ["setuptools>=61"]
    build-backend = "setuptools.build_meta"
    
    [project]
    name = "my-ext"
    version = "0.1.0"
    
    [project.entry-points."lm_eval.metrics"]
    quark_lastword = "quark_ext.lmeval.quark_lastword_metric:quark_lastword"
    
    [tool.setuptools.packages.find]
    include = ["quark_ext*"]
    
    [tool.setuptools.package-data]
    "quark_ext.lmeval" = ["tasks/*.yaml"]

.. code:: ipython3

    ext = EvalRequest.for_backend(
        "lm-eval",
        ["quark_lastword"],  # the custom task, scored by the custom metric
        runtime=SubprocessRuntimeSpec(),
        service=ServiceConfig(engine=PytorchEngine(model="EleutherAI/pythia-14m")),
        args={"limit": 3},
        ext=bundle,
        output_dir="./out/lmeval_ext",
    )
    print(ev.plan(ext))

.. code:: ipython3

    show(ev.run(ext))

The ``quark_lastword`` metric, defined only in ``my_ext/`` and never
merged into lm-eval, comes back in ``quark_eval_result.yaml`` like a
built-in one. (Scores are about 0 because ``pythia-14m`` is tiny: the
machinery is the point.)
