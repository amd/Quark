#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
LoRA Fine-Tuning on PTQ Model with Knowledge Distillation from BF16 Teacher

Three distillation modes:
  1. output   — KL-divergence on final logits
  2. layer    — MSE on hidden states at each transformer layer + KL on logits
  3. attention — MSE on hidden states + KL on attention maps + KL on logits

The teacher is the original (unquantized) BF16 model.
The student is the PTQ model with LoRA adapters.
"""

import argparse
import csv
import math
import os

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
    TrainingArguments,
    default_data_collator,
)

from quark.common.utils.log import ScreenLogger
from quark.torch.algorithm.qad_trainer import build_completion_mask
from quark.torch.datasets import (
    MixtureDataset,
    NormalizeMath,
    PackedDataset,
    Pile,
    SlimPajama,
    Task,
    TextSource,
    WikiText,
    tasks,
)
from quark.torch.training import (
    AttentionLoss,
    CompletionMaskedLoss,
    HiddenStateLoss,
    KDLoss,
    OnPolicyLoss,
    QADTrainer,
    SumLoss,
)
from quark.torch.utils.llm.model_preparation import get_model, prepare_for_moe_quant

logger = ScreenLogger(__name__)


# Load order of the training tasks. A seeded mix depends on it: reordering changes which samples a fixed seed
# produces. Selected tasks missing from this list load last, in registration order.
TASK_ORDER = [
    "arc",
    "hellaswag",
    "winogrande",
    "boolq",
    "openbookqa",
    "sciq",
    "commonsenseqa",
    "piqa",
    "siqa",
    "race",
    "swag",
    "qasc",
    "copa",
    "copa_sg",
    "mmlu",
    "triviaqa",
    "slimpajama",
    "gsm8k",
    "gsm8k_short",
    "rte",
    "cb",
    "multirc",
    "record",
    "wic",
    "aqua_rat",
    "svamp",
    "metamathqa",
    "mathinstruct",
    "orcamath",
    "openthoughts",
    "reasoning_jsonl",
    "gptoss_bf16_traces",
    "phi4_bf16_traces",
]


def select_tasks(*selection: str) -> list[Task]:
    """The registered tasks matching ``selection`` (names / tags), in :data:`TASK_ORDER`."""
    rank = {name: i for i, name in enumerate(TASK_ORDER)}
    return sorted(tasks.select(*selection), key=lambda t: rank.get(t.name, len(rank)))


# ---------------------------------------------------------------------------
# PPL evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_ppl(model, dataloader, device, multi_gpu=False):
    model.eval()
    losses = []
    for i, batch in enumerate(dataloader):
        if multi_gpu:
            input_ids = batch["input_ids"]
            labels = batch["labels"]
        else:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
        loss = model(input_ids=input_ids, labels=labels).loss
        losses.append(loss.item())
        if (i + 1) % 100 == 0:
            logger.info(f"[KD] Eval: {i + 1}/{len(dataloader)} batches")
    return math.exp(sum(losses) / max(1, len(losses)))


class PPLEvalCallback(TrainerCallback):
    """Evaluates the PPL every ``eval_every`` optimizer steps and adds it to ``state.log_history``."""

    def __init__(self, eval_loader, device, multi_gpu, eval_every):
        self.eval_loader, self.device, self.multi_gpu, self.eval_every = eval_loader, device, multi_gpu, eval_every

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.eval_every == 0 and state.is_world_process_zero:
            ppl = evaluate_ppl(model, self.eval_loader, self.device, multi_gpu=self.multi_gpu)
            logger.info(f"[KD] >>> step {state.global_step} eval PPL: {ppl:.4f}")
            state.log_history.append({"step": state.global_step, "eval_ppl": ppl})
            model.train()


class LossCurveCallback(TrainerCallback):
    """Logs the loss at every logging step and writes the training log (``state.log_history``) to a CSV file."""

    FIELDS = ["step", "loss", "learning_rate", "eval_ppl"]

    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            logger.info(
                f"[KD] step {state.global_step}/{state.max_steps}  loss={logs['loss']:.4f}  lr={logs.get('learning_rate', 0.0):.2e}"
            )

    def on_train_end(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        rows = sorted((r for r in state.log_history if "loss" in r or "eval_ppl" in r), key=lambda r: r["step"])
        with open(self.path, "w", newline="") as f:
            writer = csv.DictWriter(f, self.FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"[KD] Loss curve saved to {self.path}")


def _parse_block_ranges(spec: str) -> set:
    """Parse block range spec like '0-6,56-63' into a set of ints."""
    blocks = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            blocks.update(range(int(lo), int(hi) + 1))
        else:
            blocks.add(int(part))
    return blocks


def _build_selective_targets(model, full_blocks_spec, partial_blocks_spec, partial_projs_spec, logger):
    """Build explicit list of module names for selective LoRA placement.

    Args:
        full_blocks_spec: blocks getting all projections (e.g., '0-6,56-63')
        partial_blocks_spec: blocks getting only specific projections (e.g., '7-55')
        partial_projs_spec: which projections for partial blocks (e.g., 'down_proj')
    Returns:
        List of module name strings matching PEFT's target_modules format.
    """
    full_blocks = _parse_block_ranges(full_blocks_spec)
    partial_blocks = _parse_block_ranges(partial_blocks_spec) if partial_blocks_spec else set()
    partial_projs = {p.strip() for p in partial_projs_spec.split(",")}
    all_projs = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}

    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        proj = name.split(".")[-1]
        if proj not in all_projs:
            continue

        block_num = None
        for part in name.split("."):
            if part.isdigit():
                block_num = int(part)
                break
        if block_num is None:
            continue

        if block_num in full_blocks or block_num in partial_blocks and proj in partial_projs:
            targets.append(name)

    logger.info(
        f"[KD] Selective LoRA: {len(full_blocks)} full blocks, {len(partial_blocks)} partial blocks ({partial_projs})"
    )
    logger.info(
        f"[KD] Total LoRA target modules: {len(targets)} / "
        f"{sum(1 for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.split('.')[-1] in all_projs)}"
    )

    full_count = sum(
        1 for t in targets if any(f".{b}." in t or t.endswith(f".{b}") for b in [str(x) for x in full_blocks])
    )
    partial_count = len(targets) - full_count
    logger.info(f"[KD]   Full blocks: {full_count} modules, Partial blocks: {partial_count} modules")

    return targets


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="LoRA + Knowledge Distillation on PTQ model")

    # Models
    p.add_argument("--student_model_dir", type=str, required=True, help="Path to PTQ (student) model")
    p.add_argument("--teacher_model_dir", type=str, required=True, help="Path to BF16 (teacher) model")
    p.add_argument(
        "--student_base_model",
        type=str,
        default="",
        help="For MoE models (GPT-OSS): original model path. Architecture is loaded from here, "
        "then PTQ weights from --student_model_dir are overlaid after module replacement.",
    )
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--multi_gpu", action="store_true", help="Enable multi-GPU model parallelism via device_map='auto'")

    # Data
    p.add_argument(
        "--dataset",
        type=str,
        default="pile",
        choices=["wikitext", "pile", "taskmix"],
        help="Training dataset: 'taskmix' (task+pile, best), 'pile' (diverse), or 'wikitext' (narrow)",
    )
    p.add_argument(
        "--pile_ratio",
        type=float,
        default=0.5,
        help="For taskmix: fraction of general LM data (Pile+SlimPajama) vs task data (0.5 = equal)",
    )
    p.add_argument(
        "--task_include",
        type=str,
        default="all",
        help="For taskmix: comma-separated task names to include, or 'all'. "
        "Available: arc,hellaswag,winogrande,boolq,openbookqa,sciq,commonsenseqa,"
        "piqa,siqa,race,swag,qasc,copa,copa_sg,mmlu,gsm8k,gsm8k_short,rte,cb,multirc,record,wic,"
        "aqua_rat,svamp,metamathqa,mathinstruct,orcamath,openthoughts,reasoning_jsonl,"
        "gptoss_bf16_traces,phi4_bf16_traces",
    )
    p.add_argument(
        "--use_slimpajama",
        action="store_true",
        help="Add SlimPajama data alongside Pile for richer general LM coverage",
    )
    p.add_argument(
        "--max_raw_slimpajama",
        type=int,
        default=30000,
        help="Max entries to load from SlimPajama (streamed from validation split)",
    )
    p.add_argument(
        "--max_per_task",
        type=int,
        default=0,
        help="Cap each task to at most N examples (0=no cap). "
        "Prevents large datasets like MetaMathQA from dominating the mix.",
    )
    p.add_argument(
        "--normalize_math_answers",
        action="store_true",
        help="Post-process math tasks (svamp, metamathqa, mathinstruct, orcamath, "
        "openthoughts, reasoning_jsonl, gptoss_bf16_traces, phi4_bf16_traces) to end with "
        "GSM8K-compatible #### <number> format. Off by default.",
    )
    p.add_argument(
        "--max_reasoning_chars",
        type=int,
        default=1500,
        help="Max chars of reasoning before #### answer in normalized math data. "
        "Use ~150 for 2-bit models that degenerate during long generation.",
    )
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--max_train_samples", type=int, default=5000)
    p.add_argument("--max_eval_samples", type=int, default=512)

    # Training
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num_steps", type=int, default=300)
    p.add_argument("--warmup_steps", type=int, default=50, help="Linear warmup steps")
    p.add_argument("--eval_every", type=int, default=0, help="Eval PPL every N steps (0=disabled)")
    p.add_argument("--grad_accum_steps", type=int, default=1, help="Gradient accumulation steps")
    p.add_argument(
        "--gradient_checkpointing",
        type=str,
        default="auto",
        choices=["auto", "on", "off"],
        help="Gradient checkpointing: 'auto' enables for dense models, disables for MoE; "
        "'on' forces enable; 'off' forces disable.",
    )

    # LoRA
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=128)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument(
        "--lora_target_modules",
        type=str,
        default="",
        help="Override LoRA target modules (comma-separated). "
        "Default for dense: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj. "
        "Use gate_up_proj,down_proj for GPT-OSS MoE experts.",
    )
    p.add_argument(
        "--lora_full_blocks",
        type=str,
        default="",
        help="Selective LoRA: blocks that get ALL projections (e.g., '0-6,56-63'). "
        "When set, enables selective LoRA mode.",
    )
    p.add_argument(
        "--lora_partial_blocks",
        type=str,
        default="",
        help="Selective LoRA: blocks that get only specified projections (e.g., '7-55')",
    )
    p.add_argument(
        "--lora_partial_projs",
        type=str,
        default="down_proj",
        help="Selective LoRA: which projections for partial blocks (comma-separated, default: 'down_proj')",
    )

    # Snap frozen weights to visible 2-bit (4 Lloyd-Max levels × per-row scale)
    p.add_argument(
        "--snap_to_2bit",
        action="store_true",
        help="Re-quantize frozen PTQ weights to exactly 4 levels per row per group.",
    )
    p.add_argument("--snap_group_size", type=int, default=64, help="Group size for snap_to_2bit (default: 64)")
    p.add_argument(
        "--snap_exclude",
        type=str,
        default="*embed_tokens*,*lm_head*",
        help="Comma-separated glob patterns to exclude from snapping",
    )
    p.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Run the model code bundled in the teacher or student checkpoint. Default: off. "
        "Only enable it for checkpoints you fully trust.",
    )

    # Distillation
    p.add_argument(
        "--kd_mode",
        type=str,
        default="output",
        choices=["output", "layer", "attention"],
        help="Distillation mode: output (logit KD), layer (hidden + logit), attention (attn + hidden + logit)",
    )
    p.add_argument("--kd_temperature", type=float, default=2.0, help="Softmax temperature for logit KD")
    p.add_argument(
        "--kd_alpha", type=float, default=0.5, help="Balance: loss = alpha * KD_loss + (1 - alpha) * CE_loss"
    )
    p.add_argument("--kd_hidden_weight", type=float, default=1.0, help="Weight for hidden-state MSE loss")
    p.add_argument("--kd_attn_weight", type=float, default=1.0, help="Weight for attention KL loss")
    p.add_argument(
        "--kd_loss_type",
        type=str,
        default="kl",
        choices=["kl", "jsd"],
        help="Logit distillation loss: 'kl' (standard KL-div) or 'jsd' (Jensen-Shannon)",
    )

    # On-policy KD: student generates, teacher supervises (addresses error compounding)
    p.add_argument(
        "--on_policy_kd",
        action="store_true",
        help="Enable on-policy KD: periodically have the student generate sequences "
        "and compute KD loss on student-generated tokens. This directly addresses "
        "error compounding in autoregressive generation. Off by default (v7 behavior).",
    )
    p.add_argument(
        "--on_policy_every",
        type=int,
        default=5,
        help="Run on-policy KD every N steps (default: 5). Only used when --on_policy_kd is set.",
    )
    p.add_argument(
        "--on_policy_max_gen_len",
        type=int,
        default=256,
        help="Max tokens to generate during on-policy steps (default: 256).",
    )
    p.add_argument(
        "--on_policy_prompt_len",
        type=int,
        default=64,
        help="Number of prompt tokens from training data to seed generation (default: 64).",
    )
    p.add_argument(
        "--on_policy_temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for student generation in on-policy steps (default: 0.7).",
    )
    p.add_argument(
        "--on_policy_alpha",
        type=float,
        default=0.0,
        help="Weight for on-policy loss relative to off-policy. 0.0 = auto-ramp from 0 to 0.5 "
        "over training. Set >0 for fixed weight (e.g. 0.3).",
    )

    # Prompt-completion masking: only compute loss on completion tokens
    p.add_argument(
        "--completion_loss_only",
        action="store_true",
        help="Only compute KD/CE loss on completion tokens (after the prompt/question). "
        "Focuses learning on generation quality. Off by default (v7 behavior).",
    )
    p.add_argument(
        "--completion_marker",
        type=str,
        default="Answer:",
        help="Token sequence marking the start of the completion in formatted examples. "
        "Loss is computed only on tokens after this marker. Default: 'Answer:'",
    )

    p.add_argument("--save_model", action="store_true")
    p.add_argument(
        "--save_lora_adapters",
        action="store_true",
        help="Save LoRA adapter weights separately (adapter_model.safetensors + adapter_config.json) "
        "in addition to the merged model. Enables smaller storage and on-the-fly merging at eval time.",
    )
    p.add_argument(
        "--results_file",
        type=str,
        default="",
        help="Append results as JSON line to this file (for comparison across runs)",
    )

    # Post-training benchmark evaluation
    p.add_argument(
        "--eval_tasks",
        type=str,
        default="",
        help="Comma-separated lm_eval benchmark tasks to run after training "
        "(e.g. arc_challenge,hellaswag,winogrande,boolq,openbookqa)",
    )
    p.add_argument("--eval_batch_size", type=str, default="auto:4", help="Batch size for lm_eval benchmarks")
    p.add_argument("--num_fewshot", type=int, default=0, help="Number of few-shot examples for benchmarks")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    multi_gpu = args.multi_gpu
    device = args.device

    # ------------------------------------------------------------------
    # 1. Load teacher (BF16, frozen, no LoRA)
    # ------------------------------------------------------------------
    logger.info(f"[KD] Loading TEACHER from {args.teacher_model_dir}")
    teacher, _ = get_model(
        ckpt_path=args.teacher_model_dir,
        data_type="bfloat16",
        device=device,
        multi_gpu=multi_gpu,
        trust_remote_code=args.trust_remote_code,
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    logger.info("[KD] Teacher loaded and frozen")

    # ------------------------------------------------------------------
    # 2. Load student (PTQ model)
    # ------------------------------------------------------------------
    if args.student_base_model:
        # MoE models (GPT-OSS): load architecture from base, overlay PTQ weights
        logger.info(f"[KD] Loading STUDENT base architecture from {args.student_base_model}")
        logger.info(f"[KD] PTQ weights will be loaded from {args.student_model_dir}")
        tokenizer = AutoTokenizer.from_pretrained(args.student_base_model, trust_remote_code=args.trust_remote_code)
        student, _ = get_model(
            ckpt_path=args.student_base_model,
            data_type="bfloat16",
            device=device,
            multi_gpu=multi_gpu,
            trust_remote_code=args.trust_remote_code,
        )
        prepare_for_moe_quant(student)
        logger.info("[KD] Module replacement applied, loading PTQ weights...")
        from safetensors.torch import load_file

        ptq_weights_path = os.path.join(args.student_model_dir, "model.safetensors")
        ptq_state_dict = load_file(ptq_weights_path)
        missing, unexpected = student.load_state_dict(ptq_state_dict, strict=False)
        if missing:
            logger.info(f"[KD] PTQ load — missing keys ({len(missing)}): {missing[:5]}...")
        if unexpected:
            logger.info(f"[KD] PTQ load — unexpected keys ({len(unexpected)}): {unexpected[:5]}...")
        logger.info(f"[KD] PTQ weights loaded from {ptq_weights_path}")
    else:
        logger.info(f"[KD] Loading STUDENT from {args.student_model_dir}")
        tokenizer = AutoTokenizer.from_pretrained(args.student_model_dir, trust_remote_code=args.trust_remote_code)
        # The PTQ student is a *fake-quantized* export: the 2-bit error is already
        # baked into plain bf16 weights, and its config.json carries an
        # (informational) quark `quantization_config`. Loading it through the HF
        # quark quantizer would try to rebuild the quantizer from that config and
        # fail for some export schemes (e.g. bfp16 raises "Serialization of bfp16
        # models is not yet supported"). Since there is nothing to re-quantize,
        # drop the quant config and load the bf16 weights directly.
        student_cfg = AutoConfig.from_pretrained(args.student_model_dir, trust_remote_code=args.trust_remote_code)
        if hasattr(student_cfg, "quantization_config"):
            logger.info("[KD] Student is fake-quantized; ignoring its quantization_config and loading bf16 weights")
            del student_cfg.quantization_config
        student = AutoModelForCausalLM.from_pretrained(
            args.student_model_dir,
            config=student_cfg,
            torch_dtype=torch.bfloat16,
            device_map=("auto" if multi_gpu else device),
            trust_remote_code=args.trust_remote_code,
            attn_implementation="eager",
        )

    # ------------------------------------------------------------------
    # 2b. (Optional) Snap frozen weights to visible 2-bit (4 levels × scale)
    # ------------------------------------------------------------------
    if getattr(args, "snap_to_2bit", False):
        from quark.experimental.torch.twobitscalar import snap_to_2bit

        exclude_pats = [p.strip() for p in args.snap_exclude.split(",") if p.strip()]
        logger.info(
            f"[KD] Snapping frozen weights to 4-level 2-bit (group_size={args.snap_group_size}, exclude={exclude_pats})"
        )
        snap_stats = snap_to_2bit(
            student, group_size=args.snap_group_size, use_lloyd_max=True, exclude_patterns=exclude_pats
        )
        for lname, lstat in list(snap_stats.items())[:5]:
            logger.info(f"  {lname}: SQNR={lstat['sqnr_db']} dB, shape={lstat['shape']}")
        logger.info(f"[KD] Snapped {len(snap_stats)} layers to visible 2-bit values")

    # ------------------------------------------------------------------
    # 3. Datasets — train on diverse data, eval on WikiText for PPL comparability
    # ------------------------------------------------------------------
    if args.dataset == "taskmix":
        logger.info("[KD] Using TaskMix (task-formatted + Pile) for training")
        task_list = select_tasks(*args.task_include.split(","))
        if getattr(args, "normalize_math_answers", False):
            max_chars = getattr(args, "max_reasoning_chars", 1500)

            def normalize(task: Task) -> Task:
                return NormalizeMath(task, max_chars) if "normalize_math" in task.tags else task

            task_list = [normalize(t) for t in task_list]
        corpora: list[TextSource] = [Pile(max_raw=30000)]
        if args.use_slimpajama:
            corpora.append(SlimPajama(max_raw=args.max_raw_slimpajama))
        train_dataset = MixtureDataset.for_distillation(
            tokenizer,
            args.seq_len,
            tasks=task_list,
            lm_ratio=args.pile_ratio,
            corpora=corpora,
            max_per_task=args.max_per_task,
            max_samples=args.max_train_samples,
        )
    elif args.dataset == "pile":
        logger.info("[KD] Using Pile (diverse) for training")
        train_dataset = PackedDataset.from_source(tokenizer, Pile(), args.seq_len, args.max_train_samples)
    else:
        logger.info("[KD] Using WikiText-2 for training")
        train_dataset = PackedDataset.from_source(tokenizer, WikiText("train"), args.seq_len, args.max_train_samples)
    eval_dataset = PackedDataset.from_source(tokenizer, WikiText("validation"), args.seq_len, args.max_eval_samples)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False)

    # ------------------------------------------------------------------
    # 4. Baseline PPL (before LoRA)
    # ------------------------------------------------------------------
    logger.info("[KD] Evaluating baseline student PPL...")
    base_ppl = evaluate_ppl(student, eval_loader, device, multi_gpu=multi_gpu)
    logger.info(f"[KD] Baseline student PPL: {base_ppl:.4f}")

    logger.info("[KD] Evaluating teacher PPL...")
    teacher_ppl = evaluate_ppl(teacher, eval_loader, device, multi_gpu=multi_gpu)
    logger.info(f"[KD] Teacher PPL: {teacher_ppl:.4f}")

    # ------------------------------------------------------------------
    # 5. Add LoRA to student
    # ------------------------------------------------------------------
    if args.lora_full_blocks:
        target_modules = _build_selective_targets(
            student, args.lora_full_blocks, args.lora_partial_blocks, args.lora_partial_projs, logger
        )
    elif args.lora_target_modules:
        target_modules = [m.strip() for m in args.lora_target_modules.split(",")]
    else:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    logger.info(
        f"[KD] Adding LoRA (r={args.lora_r}, alpha={args.lora_alpha}, "
        f"targets={'selective (' + str(len(target_modules)) + ' modules)' if args.lora_full_blocks else target_modules})"
    )
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    student = get_peft_model(student, lora_config)
    if not multi_gpu:
        student.to(device)
    student.print_trainable_parameters()

    # Gradient checkpointing: trades compute for memory (no accuracy impact).
    # 'auto' disables for MoE models (non-deterministic routing causes shape
    # mismatches during recomputation) and enables for dense models.
    gc_mode = args.gradient_checkpointing
    if gc_mode == "auto":
        gc_mode = "off" if args.student_base_model else "on"
    if gc_mode == "on" and hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()
        logger.info("[KD] Gradient checkpointing enabled (saves ~10-15GB VRAM)")
    else:
        if hasattr(student, "gradient_checkpointing_disable"):
            student.gradient_checkpointing_disable()
        logger.info("[KD] Gradient checkpointing disabled")

    # ------------------------------------------------------------------
    # 6. Train with QADTrainer: loss = alpha * KD + (1 - alpha) * CE
    # ------------------------------------------------------------------
    if args.completion_loss_only:
        kd_loss = CompletionMaskedLoss(
            KDLoss(args.kd_loss_type).build(args.kd_temperature), tokenizer, args.completion_marker
        )
    else:
        kd_loss = KDLoss(args.kd_loss_type).build(args.kd_temperature)
    losses = [(1.0, kd_loss)]
    if args.kd_mode in ("layer", "attention"):
        losses.append((args.kd_hidden_weight, HiddenStateLoss()))
    if args.kd_mode == "attention":
        losses.append((args.kd_attn_weight, AttentionLoss()))
    if args.on_policy_kd:
        gas = args.grad_accum_steps
        # --on_policy_alpha 0: ramp the weight from 0 to 0.5 over the first 60% of training.
        on_policy_alpha, ramp_calls = (
            (args.on_policy_alpha, 0) if args.on_policy_alpha > 0 else (0.5, int(0.6 * args.num_steps * gas))
        )
        on_policy = OnPolicyLoss(
            KDLoss(args.kd_loss_type).build(args.kd_temperature),
            student,
            teacher,
            every=args.on_policy_every * gas,
            alpha=on_policy_alpha,
            ramp_calls=ramp_calls,
            prompt_len=args.on_policy_prompt_len,
            max_gen_len=args.on_policy_max_gen_len,
            gen_temperature=args.on_policy_temperature,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )
        losses.append((1.0, on_policy))

    def collate(samples: list[dict]) -> dict:
        batch = default_data_collator(samples)
        if args.completion_loss_only:  # CE on the completion tokens only, like the KD loss
            mask = build_completion_mask(batch["input_ids"], tokenizer, args.completion_marker)
            masked_labels = batch["labels"].masked_fill(mask == 0, -100)
            # With no target left (the marker ends every sequence), the mean CE would be NaN: keep the labels.
            if (masked_labels[:, 1:] != -100).any():
                batch["labels"] = masked_labels
        return batch

    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    # Cosine schedule with linear warmup, floored at 5% of the peak LR.
    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, args.num_steps - args.warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    os.makedirs(args.output_dir, exist_ok=True)
    callbacks = [LossCurveCallback(os.path.join(args.output_dir, "loss_curve.csv"))]
    if args.eval_every > 0:
        callbacks.append(PPLEvalCallback(eval_loader, device, multi_gpu, args.eval_every))

    targs = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.num_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        bf16=True,
        remove_unused_columns=False,
    )
    trainer = QADTrainer(
        model=student,
        teacher_model=teacher,
        loss_fn=SumLoss(*losses),
        kd_alpha=args.kd_alpha,
        args=targs,
        train_dataset=train_dataset,
        data_collator=collate,
        processing_class=tokenizer,
        optimizers=(optimizer, scheduler),
        callbacks=callbacks,
    )
    logger.info(
        f"[KD] Starting LoRA+KD training for {args.num_steps} steps (kd_mode={args.kd_mode}, "
        f"kd_loss={args.kd_loss_type}, T={args.kd_temperature}, alpha={args.kd_alpha})"
    )
    trainer.train()

    # ------------------------------------------------------------------
    # 7. Final evaluation
    # ------------------------------------------------------------------
    logger.info("[KD] Evaluating student after LoRA+KD...")
    final_ppl = evaluate_ppl(student, eval_loader, device, multi_gpu=multi_gpu)

    logger.info("=" * 80)
    logger.info("[KD] RESULTS:")
    logger.info(f"  Teacher PPL:          {teacher_ppl:.4f}")
    logger.info(f"  Student baseline PPL: {base_ppl:.4f}")
    logger.info(f"  Student LoRA+KD PPL:  {final_ppl:.4f}")
    logger.info(f"  Improvement:          {base_ppl - final_ppl:.4f} PPL")
    logger.info(f"  Relative:             {((base_ppl - final_ppl) / base_ppl * 100):.2f}%")
    logger.info(f"  Gap to teacher:       {final_ppl - teacher_ppl:.4f} PPL")
    logger.info("=" * 80)

    # ------------------------------------------------------------------
    # 8. Write results to shared file for comparison
    # ------------------------------------------------------------------
    if args.results_file:
        import json as _json

        result = {
            "kd_mode": args.kd_mode,
            "dataset": args.dataset,
            "teacher_ppl": round(teacher_ppl, 4),
            "baseline_ppl": round(base_ppl, 4),
            "final_ppl": round(final_ppl, 4),
            "improvement": round(base_ppl - final_ppl, 4),
            "gap_to_teacher": round(final_ppl - teacher_ppl, 4),
            "num_steps": args.num_steps,
            "lora_r": args.lora_r,
            "lr": args.lr,
            "kd_alpha": args.kd_alpha,
            "output_dir": args.output_dir,
        }
        with open(args.results_file, "a") as rf:
            rf.write(_json.dumps(result) + "\n")
        logger.info(f"[KD] Results appended to {args.results_file}")

    # ------------------------------------------------------------------
    # 9. Save
    # ------------------------------------------------------------------
    merged = None
    if args.save_lora_adapters:
        adapter_dir = os.path.join(args.output_dir, "lora_adapters")
        logger.info(f"[KD] Saving LoRA adapters to {adapter_dir}")
        student.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        logger.info(f"[KD] LoRA adapters saved ({adapter_dir}/adapter_model.safetensors + adapter_config.json)")

    if args.save_model:
        logger.info("[KD] Merging LoRA adapters and saving...")
        merged = student.merge_and_unload()
        try:
            merged.save_pretrained(args.output_dir)
        except NotImplementedError:
            logger.info("[KD] save_pretrained failed (MoE weight conversion), using manual safetensors export")
            from safetensors.torch import save_file as _save_file

            _save_file(merged.state_dict(), os.path.join(args.output_dir, "model.safetensors"))
            merged.config.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        logger.info(f"[KD] Merged model saved to {args.output_dir}")
    else:
        logger.info("[KD] Skipping save (use --save_model to enable)")

    # ------------------------------------------------------------------
    # 10. Post-training benchmark evaluation
    # ------------------------------------------------------------------
    if args.eval_tasks:
        logger.info(f"[KD] Running benchmark evaluation: {args.eval_tasks}")
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        task_names = [t.strip() for t in args.eval_tasks.split(",")]

        # Use the merged model if available, otherwise the student (still has LoRA)
        eval_model_obj = merged if merged is not None else student
        eval_model_obj.eval()

        from lm_eval.evaluator import simple_evaluate
        from lm_eval.models.huggingface import HFLM
        from lm_eval.utils import make_table

        lm = HFLM(
            pretrained=eval_model_obj,
            tokenizer=tokenizer,
            batch_size=args.eval_batch_size,
        )

        results = simple_evaluate(
            model=lm,
            tasks=task_names,
            num_fewshot=args.num_fewshot,
            batch_size=args.eval_batch_size,
        )

        logger.info("[KD] Benchmark Results:")
        print(make_table(results))

        results_path = os.path.join(args.output_dir, "benchmark_results.json")
        import json as _json

        with open(results_path, "w") as rf:
            rf.write(_json.dumps(results["results"], indent=2, default=str))
        logger.info(f"[KD] Benchmark results saved to {results_path}")


if __name__ == "__main__":
    main()
