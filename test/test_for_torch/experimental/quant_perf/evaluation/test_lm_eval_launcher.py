#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Exercise model-import compatibility across real evaluator process boundaries."""

import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

import quark


@pytest.mark.parametrize("exit_code,native_request", [(0, False), (7, False), (0, True)])
def test_lm_eval_launcher_preserves_cli_and_patches_spawned_workers(tmp_path, exit_code, native_request):
    (tmp_path / "recorder_probe.py").write_text(
        dedent(
            """\
            import sys

            def recorder_details():
                from transformers.utils.generic import OutputRecorder
                try:
                    from transformers.utils.output_capturing import OutputRecorder as upstream
                except ModuleNotFoundError:
                    upstream = OutputRecorder
                return {
                    "same_upstream_class": OutputRecorder is upstream,
                    "main_module": sys.modules["__main__"].__spec__.name,
                    "quantizer_loaded": "quark.experimental.torch.mix_precision.quantizer" in sys.modules,
                }

            def send_recorder_details(queue):
                queue.put(recorder_details())
            """
        )
    )
    evaluator = tmp_path / "lm_eval"
    evaluator.mkdir()
    (evaluator / "__init__.py").write_text("")
    (evaluator / "utils.py").write_text("def setup_logging(): pass\n")
    (evaluator / "_cli.py").write_text(
        dedent(
            """\
            import json
            import multiprocessing
            import sys
            from types import SimpleNamespace

            # Remote modeling code can import this before the CLI is called.
            from transformers.utils.generic import OutputRecorder
            from recorder_probe import recorder_details, send_recorder_details

            class HarnessCLI:
                def parse_args(self):
                    return SimpleNamespace(model_args={"pretrained": "/models/kimi"})

                def execute(self, args):
                    cli_evaluate(args)

            def cli_evaluate(args):
                context = multiprocessing.get_context("spawn")
                queue = context.Queue()
                worker = context.Process(target=send_recorder_details, args=(queue,))
                worker.start()
                child = queue.get(timeout=30)
                worker.join(timeout=30)
                assert worker.exitcode == 0
                queue.close()
                queue.join_thread()
                print("RECORDER_PROBE=" + json.dumps({
                    "argv": sys.argv[1:],
                    "model_args": args.model_args,
                    "parent": recorder_details(),
                    "child": child,
                }))
                raise SystemExit(int(sys.argv[sys.argv.index("--exit-code") + 1]))
            """
        )
    )
    launcher = "quark.experimental.torch.quant_perf.evaluation.lm_eval_launcher"
    arguments = ["--model", "vllm", "--model_args", "pretrained=/models/kimi,trust_remote_code=True"]
    arguments.extend(["--exit-code", str(exit_code)])
    env = dict(os.environ)
    env.pop("QUARK_QUANT_PERF_VLLM_ARGS", None)
    if native_request:
        from quark.experimental.torch.mix_precision.vllm_args import VllmArgs

        request = VllmArgs(
            ["--no-trust-remote-code", "--max-model-len=8k", '--hf-overrides={"a": false}'],
            defaults={"trust_remote_code": True},
        )
        # The child imports a package, so parent-process sys.modules mocks do not apply.
        vllm = tmp_path / "vllm"
        vllm.mkdir()
        (vllm / "__init__.py").write_text(
            "class EngineArgs:\n    @staticmethod\n    def add_cli_args(parser): return parser\n"
        )
        (vllm / "utils.py").write_text(
            "from argparse import ArgumentParser, Namespace\n"
            "class FlexibleArgumentParser(ArgumentParser):\n"
            "    def parse_args(self, args):\n"
            f"        assert args == {request.args!r}, args\n"
            "        return Namespace(trust_remote_code=False, max_model_len=8000, hf_overrides={'a': False})\n"
        )
        request_path = tmp_path / "request.json"
        request_path.write_text(
            json.dumps(
                {
                    "request": request.to_dict(),
                    "required": {"model": "/models/kimi"},
                    "minimum_context": 4096,
                }
            )
        )
        env["QUARK_QUANT_PERF_VLLM_ARGS"] = str(request_path)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(tmp_path), str(Path(quark.__file__).resolve().parent.parent), env.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        [sys.executable, "-m", launcher, *arguments],
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
    )

    assert result.returncode == exit_code, result.stderr
    payload = json.loads(
        next(
            line.removeprefix("RECORDER_PROBE=")
            for line in result.stdout.splitlines()
            if line.startswith("RECORDER_PROBE=")
        )
    )
    assert payload["argv"] == arguments
    if native_request:
        assert payload["model_args"] == {
            "pretrained": "/models/kimi",
            "trust_remote_code": False,
            "max_model_len": 8000,
            "hf_overrides": {"a": False},
        }
    for process in ("parent", "child"):
        assert payload[process] == {
            "same_upstream_class": True,
            "main_module": launcher,
            "quantizer_loaded": False,
        }
