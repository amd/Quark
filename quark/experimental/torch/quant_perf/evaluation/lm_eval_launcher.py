#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Run lm-eval with model-import compatibility in the evaluator and its workers."""

if __name__ in {"__main__", "__mp_main__"}:
    # A spawned worker reimports this module before unpickling its target and
    # model config. Hold the alias for the process lifetime, including lazy
    # model imports after startup. Forked workers inherit the same alias.
    # Keep setup local so evaluator workers do not import the quantization stack.
    from transformers.utils import generic

    if not hasattr(generic, "OutputRecorder"):
        try:
            from transformers.utils.output_capturing import OutputRecorder
        except ModuleNotFoundError as error:
            if error.name != "transformers.utils.output_capturing":
                raise
        else:
            generic.OutputRecorder = OutputRecorder

if __name__ == "__main__":
    import json
    import os
    import sys
    from pathlib import Path

    if sys.argv[1:] == ["--prepare-context"]:
        from quark.experimental.torch.quant_perf.evaluation.lm_eval_context import prepare_context

        context = prepare_context(json.load(sys.stdin))
        (Path(os.environ["LM_HARNESS_CACHE_PATH"]) / "context.json").write_text(json.dumps(context, indent=2))
        raise SystemExit(0)

    from lm_eval._cli import HarnessCLI
    from lm_eval.utils import setup_logging

    from quark.experimental.torch.mix_precision.vllm_args import VllmArgs, validate_context_length
    from quark.experimental.torch.quant_perf.evaluation.preparation import resolve_prepared_executor

    context_path = os.environ.get("QUARK_QUANT_PERF_EVAL_CONTEXT")
    if context_path:
        from quark.experimental.torch.quant_perf.evaluation.lm_eval_context import PreparedVLLM

    # Keep this module as __main__; runpy(alter_sys=True) would lose the
    # compatibility setup when multiprocessing reconstructs spawned workers.
    setup_logging()
    parser = HarnessCLI()
    args = parser.parse_args()
    request_path = os.environ.get("QUARK_QUANT_PERF_VLLM_ARGS")
    if request_path:
        payload = json.loads(Path(request_path).read_text())
        values = VllmArgs.from_dict(payload["request"]).resolve(required=payload["required"])
        validate_context_length(values, payload["minimum_context"])
        values.pop("model")  # lm-eval calls this argument pretrained.
        args.model_args.update(resolve_prepared_executor(values))
    completed = False
    try:
        parser.execute(args)
        completed = True
    finally:
        if context_path:
            context = json.loads(Path(context_path).read_text())
            diagnostics = {key: context[key] for key in ("profile", "max_prompt_tokens", "supported_context")}
            diagnostics.update(PreparedVLLM.statistics)
            diagnostics.update(completed=completed, requested_max_gen_toks=context.get("requested_max_gen_toks"))
            Path(os.environ["QUARK_QUANT_PERF_EVAL_DIAGNOSTICS"]).write_text(json.dumps(diagnostics, indent=2))
