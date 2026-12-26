#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Capture SVDQuant calibration statistics for MiniMax-H3.

Runs the **BF16** pipeline over a pool of held-out prompts with the
activation-absmax hook installed and throws the videos away -- only the
per-input-channel absmax of every linear's input is kept.  Quantizing the model
we are collecting statistics from would fold quantization error into the
smoothing factors, so the calibration pass is always BF16.

The hook lives in ``calib_hook/sitecustomize.py`` and must be on ``PYTHONPATH``,
because the transformer runs in a worker subprocess::

    PYTHONPATH=calib_hook H3_CALIB_OUT=calib/absmax \
        python calibrate.py --model /models/MiniMax-H3/FL2VA \
            --prompt-file calib_prompts.txt

Calibration deliberately uses the *serving* resolution, step count and task: the
absmax of an activation channel depends on sequence length and on the timestep
schedule, so statistics collected at a different operating point do not transfer.
Prompts should come from a pool disjoint from whatever set the result is
evaluated on, so the SVD factors are not fit on the evaluation prompts.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

# vLLM-Omni's shipped H3 perf case: 1344x768, 209 frames, 8 steps, task t2va.
# The native 16:9 canvas is 1344 wide, not 1365 -- the short edge is pinned to
# 768 and the 768*1344 pixel-area cap pulls the raw 16:9 canvas back down.
HEIGHT, WIDTH = 768, 1344
NUM_FRAMES, FPS = 209, 24


def build_engine(model: str, cpu_offload: bool, eager: bool, trust_remote_code: bool):
    from vllm_omni.diffusion.data import DiffusionParallelConfig
    from vllm_omni.entrypoints.omni import Omni

    return Omni(
        model=model,
        quantization_config=None,
        parallel_config=DiffusionParallelConfig(ulysses_degree=1),
        trust_remote_code=trust_remote_code,
        enable_cpu_offload=cpu_offload,
        enforce_eager=eager,
    )


def generate_one(engine, prompt: str, seed: int, steps: int):
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    return engine.generate(
        prompt,
        OmniDiffusionSamplingParams(
            height=HEIGHT,
            width=WIDTH,
            num_frames=NUM_FRAMES,
            fps=FPS,
            num_inference_steps=steps,
            seed=seed,
            output_type="np",
            extra_args={
                "task": "t2va",
                "duration": NUM_FRAMES / FPS,
                "aspect_ratio": "16:9",
                "flow_shift": 12.0,
                "audio_flow_shift": 3.0,
            },
        ),
        use_tqdm=False,
    )


def read_prompts(path: Path, limit: int) -> list[str]:
    prompts = [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    return prompts[:limit] if limit else prompts


def main() -> None:
    args = parse_args()
    if not os.environ.get("H3_CALIB_OUT"):
        raise SystemExit(
            "H3_CALIB_OUT is unset, so the capture hook is inert. Set it and put "
            "calib_hook/ on PYTHONPATH -- see the module docstring."
        )

    prompts = read_prompts(Path(args.prompt_file), args.num_prompts)
    print(f"[calib] {len(prompts)} prompts x {args.steps} steps", flush=True)

    engine = build_engine(args.model, args.cpu_offload, args.eager, args.trust_remote_code)
    try:
        for i, prompt in enumerate(prompts):
            t = time.perf_counter()
            generate_one(engine, prompt, args.seed + i, args.steps)
            print(f"[calib] {i + 1}/{len(prompts)}  {time.perf_counter() - t:.1f}s", flush=True)
    finally:
        engine.close()
    print("[calib] done; check $H3_CALIB_OUT.rank*.pt", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="BF16 partition directory, e.g. /models/MiniMax-H3/FL2VA")
    p.add_argument("--prompt-file", default="calib_prompts.txt", help="One prompt per line; '#' starts a comment.")
    p.add_argument("--num-prompts", type=int, default=0, help="0 = every prompt in the file.")
    p.add_argument("--steps", type=int, default=8, help="Must match the serving step count.")
    p.add_argument("--seed", type=int, default=7)
    # CPU offload is off: with it on, staging the video VAE back onto the GPU for
    # decode overruns vLLM-Omni's 30 s async-output timeout.
    p.add_argument("--cpu-offload", action="store_true", default=False)
    p.add_argument("--eager", action="store_true", default=False, help="Set enforce_eager on the engine.")
    p.add_argument(
        "--trust_remote_code",
        action="store_true",
        default=False,
        help="Run the model code bundled in the checkpoint. Default: off. MiniMax-H3 needs it: its diffusion "
        "transformer is a diffusers custom pipeline (MiniMaxH3DiTModel), so pass this flag for the stock checkpoint.",
    )
    return p.parse_args()


if __name__ == "__main__":
    main()
