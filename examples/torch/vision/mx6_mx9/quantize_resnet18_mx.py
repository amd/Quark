#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""MX6/MX9 weight-only quantization of torchvision ResNet18 on ImageNet.

The script evaluates the FP32 model, applies MX6 or MX9 weight-only PTQ, optionally
runs knowledge-distillation QAT (KD-QAT) with the FP32 model as teacher, then exports
the quantized model, reloads it and evaluates it again.

Only ``nn.Linear`` layers have a packed export path in Quark (``QParamsLinear``), so the
classifier (``fc``) is exported as packed ``torch.uint8`` MX6/MX9 blocks while the
convolution weights are exported as their frozen fake-quantized values.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from quark.common.utils.log import ScreenLogger
from quark.torch import ModelQuantizer
from quark.torch.export.nn.modules.qparamslinear import QParamsLinear
from quark.torch.quantization import MX6Spec, MX9Spec
from quark.torch.quantization.config.config import QConfig, QLayerConfig

logger = ScreenLogger(__name__)

SPECS = {"mx6": MX6Spec, "mx9": MX9Spec}
# Packed bytes per block of 16 elements, see `real_quantize_mx6_mx9`.
BYTES_PER_BLOCK = {"mx6": 12, "mx9": 18}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True, help="ImageNet root containing `val/` (and `train/` for QAT).")
    parser.add_argument(
        "--pretrained",
        default=None,
        help="Path to a torchvision ResNet18 checkpoint. Defaults to downloading `ResNet18_Weights.IMAGENET1K_V1`.",
    )
    parser.add_argument("--quant_scheme", choices=sorted(SPECS), required=True)
    parser.add_argument("--block_size", type=int, default=16, help="First-level MX block size.")
    parser.add_argument("--skip_fp32_eval", action="store_true", help="Do not evaluate the FP32 model.")
    parser.add_argument("--eval_samples", type=int, default=0, help="Evaluate on N evenly spaced images; 0 uses all.")
    parser.add_argument("--val_batch_size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=16)

    parser.add_argument("--qat", action="store_true", help="Run KD-QAT after PTQ.")
    parser.add_argument("--qat_steps", type=int, default=2000)
    parser.add_argument("--train_batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kd_temperature", type=float, default=1.0)

    parser.add_argument("--export_dir", default=None, help="Export, reload and re-evaluate the quantized model.")
    parser.add_argument("--output_json", default=None, help="Write the metrics to this JSON file.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_val_loader(args: argparse.Namespace) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    dataset = datasets.ImageFolder(os.path.join(args.data_dir, "val"), transform)
    if args.eval_samples > 0:
        # ImageFolder sorts samples by class, so take an evenly spaced subset to cover all classes.
        step = max(len(dataset) // args.eval_samples, 1)
        dataset = Subset(dataset, list(range(0, len(dataset), step))[: args.eval_samples])
    return DataLoader(dataset, batch_size=args.val_batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)


def build_train_loader(args: argparse.Namespace) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    dataset = datasets.ImageFolder(os.path.join(args.data_dir, "train"), transform)
    generator = torch.Generator().manual_seed(args.seed)
    return DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        generator=generator,
    )


def load_resnet18(pretrained: str | None) -> nn.Module:
    if pretrained is None:
        return models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model = models.resnet18(weights=None)
    model.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
    return model


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    correct1 = correct5 = total = 0
    for images, targets in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        top5 = model(images).topk(5, dim=1).indices
        correct1 += (top5[:, 0] == targets).sum().item()
        correct5 += (top5 == targets[:, None]).any(dim=1).sum().item()
        total += targets.numel()
    return {"top1": 100.0 * correct1 / total, "top5": 100.0 * correct5 / total, "num_images": total}


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> None:
    bias = conv.bias.detach() if conv.bias is not None else torch.zeros_like(bn.running_mean)
    scale = bn.weight.detach() * torch.rsqrt(bn.running_var + bn.eps)
    conv.weight.data.mul_(scale.reshape(-1, 1, 1, 1))
    conv.bias = nn.Parameter(bn.bias.detach() + (bias - bn.running_mean) * scale)


def fold_resnet18_bn(model: nn.Module) -> nn.Module:
    """Fold every BatchNorm into the preceding convolution so that the quantized weights are the deployed ones."""
    model = copy.deepcopy(model).eval()
    fold_conv_bn(model.conv1, model.bn1)
    model.bn1 = nn.Identity()
    for layer in [model.layer1, model.layer2, model.layer3, model.layer4]:
        for block in layer:
            fold_conv_bn(block.conv1, block.bn1)
            block.bn1 = nn.Identity()
            fold_conv_bn(block.conv2, block.bn2)
            block.bn2 = nn.Identity()
            if block.downsample is not None:
                fold_conv_bn(block.downsample[0], block.downsample[1])
                block.downsample[1] = nn.Identity()
    return model


def build_quant_config(quant_scheme: str, block_size: int) -> QConfig:
    spec_cls = SPECS[quant_scheme]
    # Conv2d weights are [out_channels, in_channels, kH, kW]: block along the input channels.
    conv_spec = spec_cls(ch_axis=1, block_size=block_size).to_quantization_spec()
    linear_spec = spec_cls(ch_axis=-1, block_size=block_size).to_quantization_spec()
    return QConfig(
        global_quant_config=QLayerConfig(),
        layer_type_quant_config={
            nn.Conv2d: QLayerConfig(weight=conv_spec),
            nn.Linear: QLayerConfig(weight=linear_spec),
        },
    )


def quantize(float_model: nn.Module, quant_config: QConfig, device: torch.device) -> nn.Module:
    return ModelQuantizer(quant_config).quantize_model(fold_resnet18_bn(float_model).to(device))


def kd_qat(
    student: nn.Module, teacher: nn.Module, loader: DataLoader, args: argparse.Namespace, device: torch.device
) -> None:
    teacher.eval()
    student.train()
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    temperature = args.kd_temperature
    step = 0
    start = time.time()
    while step < args.qat_steps:
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            with torch.no_grad():
                teacher_logits = teacher(images)
            student_logits = student(images)
            loss = F.kl_div(
                F.log_softmax(student_logits / temperature, dim=1),
                F.softmax(teacher_logits / temperature, dim=1),
                reduction="batchmean",
            ) * (temperature**2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            if step % 100 == 0 or step == args.qat_steps:
                logger.info(f"KD-QAT step {step}/{args.qat_steps} loss {loss.item():.5f} ({time.time() - start:.0f} s)")
            if step >= args.qat_steps:
                break
    student.eval()


def to_export_model(frozen_model: nn.Module) -> nn.Module:
    """Replace the frozen classifier with a `QParamsLinear` holding the packed MX6/MX9 weight."""
    frozen_model.fc = QParamsLinear(frozen_model.fc, custom_mode="quark", pack_method="reorder")
    return frozen_model


@torch.no_grad()
def linear_weight(fc: nn.Module) -> torch.Tensor:
    """Return the dense weight used by the forward pass of `fc`, i.e. the dequantized weight for `QParamsLinear`."""
    fc = copy.deepcopy(fc)
    if fc.bias is not None:
        fc.bias.zero_()
    eye = torch.eye(fc.in_features, device=fc.bias.device if fc.bias is not None else None)
    return fc(eye).T.contiguous()


def export_and_reload(
    quant_model: nn.Module,
    quant_config: QConfig,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    frozen_model = ModelQuantizer.freeze(quant_model)
    fake_quant_fc_weight = linear_weight(frozen_model.fc)
    export_model = to_export_model(frozen_model)
    packed_weight = export_model.fc.weight
    expected_shape = (
        export_model.fc.out_features,
        export_model.fc.in_features // args.block_size * BYTES_PER_BLOCK[args.quant_scheme],
    )
    if packed_weight.dtype != torch.uint8 or tuple(packed_weight.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected packed fc weight: dtype={packed_weight.dtype}, shape={tuple(packed_weight.shape)}, "
            f"expected torch.uint8 {expected_shape}."
        )
    checkpoint = export_dir / f"resnet18_{args.quant_scheme}.pth"
    torch.save(export_model.state_dict(), checkpoint)

    # Rebuild the quantized structure from randomly initialized weights, so that every weight comes from the checkpoint.
    reloaded = to_export_model(ModelQuantizer.freeze(quantize(models.resnet18(weights=None), quant_config, device)))
    reloaded.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    exported_state, reloaded_state = export_model.state_dict(), reloaded.state_dict()
    info = {
        "checkpoint": str(checkpoint),
        "fc_packed_dtype": str(packed_weight.dtype),
        "fc_packed_shape": list(packed_weight.shape),
        "state_dict_bit_exact": all(torch.equal(exported_state[k], reloaded_state[k]) for k in exported_state),
        "fc_dequantized_bit_exact": torch.equal(linear_weight(reloaded.fc), fake_quant_fc_weight),
    }
    return reloaded.eval(), info


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)
    val_loader = build_val_loader(args)
    float_model = load_resnet18(args.pretrained).eval()
    quant_config = build_quant_config(args.quant_scheme, args.block_size)
    results: dict[str, Any] = {"quant_scheme": args.quant_scheme, "block_size": args.block_size}

    if not args.skip_fp32_eval:
        results["fp32"] = evaluate(float_model.to(device), val_loader, device)
        logger.info(f"FP32: {results['fp32']}")

    quant_model = quantize(float_model, quant_config, device)
    results["ptq"] = evaluate(quant_model, val_loader, device)
    logger.info(f"{args.quant_scheme.upper()} PTQ: {results['ptq']}")

    if args.qat:
        teacher = fold_resnet18_bn(float_model).to(device)
        kd_qat(quant_model, teacher, build_train_loader(args), args, device)
        results["qat"] = evaluate(quant_model, val_loader, device)
        results["qat_config"] = {
            "steps": args.qat_steps,
            "train_batch_size": args.train_batch_size,
            "lr": args.lr,
            "kd_temperature": args.kd_temperature,
        }
        logger.info(f"{args.quant_scheme.upper()} KD-QAT: {results['qat']}")

    if args.export_dir is not None:
        reloaded, export_info = export_and_reload(quant_model, quant_config, args, device)
        results["export"] = export_info
        results["reloaded"] = evaluate(reloaded, val_loader, device)
        logger.info(f"{args.quant_scheme.upper()} exported and reloaded: {results['reloaded']}")

    if args.output_json is not None:
        Path(args.output_json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
