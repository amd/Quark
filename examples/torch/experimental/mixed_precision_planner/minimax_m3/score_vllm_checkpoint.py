#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Score a vLLM-loadable checkpoint written for a planner run, in plain vLLM (no fake-quant worker).

Scores the run's eval tokens (``eval_tokens.json``) with the same token-PPL code plan selection uses, prints the
Plan's fake-quantized measurements next to it, and runs a few greedy generations that start with the tokenizer's
BOS. Results go to ``<run-dir>/score.json`` (or ``--output``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from quark.experimental.torch.mixed_precision_planner import MixedPrecisionPlan, TokenDataset
from quark.experimental.torch.mixed_precision_planner.evaluators.vllm import evaluate_manifest_ppl

PROMPTS = ("The capital of France is", "Question: What is 12 + 30?\nAnswer:", "The quick brown fox")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="Planner output directory.")
    parser.add_argument("--tensor-parallel-size", type=int, default=4)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    from vllm import LLM, SamplingParams

    args = parse_args()
    tokens = TokenDataset.load(args.run_dir / "eval_tokens.json")
    plan = MixedPrecisionPlan.load(args.run_dir / "mixed_precision_plan.json")
    selected = next(
        evaluation
        for evaluation in plan.payload.evaluations
        if evaluation.candidate_id == plan.payload.selected_candidate.candidate_id
    )
    llm = LLM(
        model=str(args.checkpoint),
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    ppl = evaluate_manifest_ppl(llm, tokens, SamplingParams)
    tokenizer = llm.get_tokenizer()
    bos = tokenizer.bos_token_id
    outputs = llm.generate(
        [
            {"prompt_token_ids": ([bos] if bos is not None else []) + tokenizer.encode(text, add_special_tokens=False)}
            for text in PROMPTS
        ],
        SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens),
        use_tqdm=False,
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "plain_vllm_ppl": ppl.value,
        "scored_tokens": ppl.count,
        "plan_fake_quant_baseline": [item.to_dict() for item in plan.payload.baseline],
        "plan_fake_quant_selected": [item.to_dict() for item in selected.metrics or ()],
        "generations": {text: output.outputs[0].text for text, output in zip(PROMPTS, outputs, strict=True)},
    }
    output_path = args.output or args.run_dir / "score.json"
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Plain vLLM PPL {ppl.value:.4f} over {ppl.count} tokens", flush=True)
    for text, generated in result["generations"].items():
        print(f"{text!r} -> {generated!r}", flush=True)
    print(f"Wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
