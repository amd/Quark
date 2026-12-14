#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import argparse
import math
import os
import random

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import LetterBox
from ultralytics.data.converter import coco80_to_coco91_class
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.ops import scale_boxes
from ultralytics.utils.tal import make_anchors

from quark.common.utils.import_utils import export_for_training
from quark.torch import ModelQuantizer, export_onnx
from quark.torch.export.api import save_params
from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, QuantizationMode, RoundType, ScaleType
from quark.torch.quantization.observer.observer import PerTensorPowOf2MinMSEObserver
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase

parser = argparse.ArgumentParser()
parser.add_argument(
    "--data_dir",
    default="{DATA_PATH}/COCO_dataset",
    help="Root directory of COCO 2017 that contains 'annotations/' and the 'train2017/' and 'val2017/' image "
    "directories, either directly or under 'images/'.",
)
parser.add_argument("--weights", default="yolo26s.pt", help="Ultralytics YOLO26 detection weights.")
parser.add_argument("--imgsz", default=640, type=int, help="Input image size.")
parser.add_argument("--batch_size", default=16, type=int, help="Batch size for calibration, QAT and validation.")
parser.add_argument("--calib_size", default=256, type=int, help="Number of train2017 images used for calibration.")
parser.add_argument("--val_size", default=None, type=int, help="Number of val2017 images to evaluate (default: all).")
parser.add_argument("--qat", action="store_true", help="Perform QAT after PTQ to further improve accuracy.")
parser.add_argument("--qat_epochs", default=1.0, type=float, help="Number of QAT epochs over train2017.")
parser.add_argument("--qat_lr", default=1e-5, type=float, help="Initial learning rate of QAT.")
parser.add_argument("--workers", default=8, type=int, help="Number of data loading workers.")
parser.add_argument("--seed", default=0, type=int, help="Random seed.")
parser.add_argument("--export_dir", default="./quant_result", help="Directory to save the exported models.")
parser.add_argument(
    "--model_export",
    nargs="+",
    default=["onnx"],
    choices=["onnx", "torch_save"],
    help="Export formats of the frozen batch-1 model: 'onnx' writes quark_model.onnx, and 'torch_save' writes a "
    "torch.export program (<weights name>_quantized.pth) that quark.torch.quantization.api.load_params can reload.",
)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"


class YOLO26RawHead(torch.nn.Module):
    """Runs YOLO26 and returns the raw outputs of its one-to-one (NMS-free) detection head.

    Box decoding and top-k selection stay outside the quantized graph and run in float: the decoded output
    concatenates pixel-space boxes with 0..1 class scores, which one INT8 per-tensor scale cannot represent.
    """

    def __init__(self, detection_model):
        super().__init__()
        self.layers = detection_model.model
        self.save = detection_model.save

    def forward(self, x):
        y = []
        for m in self.layers[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        head = self.layers[-1]
        preds = head.forward_head([x if j == -1 else y[j] for j in head.f], **head.one2one)
        return preds["boxes"], preds["scores"]


def build_float_model():
    detection_model = YOLO(args.weights).model.float().eval()
    detection_model.end2end = True
    detection_model.fuse()  # folds Conv + BN and drops the unused one-to-many head
    for p in detection_model.parameters():
        p.requires_grad_(False)
    return YOLO26RawHead(detection_model).to(device).eval(), detection_model


def image_dir(split):
    nested = os.path.join(args.data_dir, "images", split)
    return nested if os.path.isdir(nested) else os.path.join(args.data_dir, split)


def load_letterboxed(path, letterbox):
    """Resizes the long side to imgsz and letterboxes, as Ultralytics validation does."""
    img0 = cv2.imread(path)
    h0, w0 = img0.shape[:2]
    r = args.imgsz / max(h0, w0)
    img = img0
    if r != 1:
        size = (min(math.ceil(w0 * r), args.imgsz), min(math.ceil(h0 * r), args.imgsz))
        img = cv2.resize(img0, size, interpolation=cv2.INTER_LINEAR)
    return img, letterbox(image=img), (h0, w0)


def to_tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))).float() / 255.0


class CocoImages(Dataset):
    """COCO images for calibration and validation: returns (image, image id, original shape)."""

    def __init__(self, coco, img_dir, ids):
        self.coco, self.img_dir, self.ids = coco, img_dir, ids
        self.letterbox = LetterBox(new_shape=(args.imgsz, args.imgsz), auto=False, scaleup=False, center=True)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        path = os.path.join(self.img_dir, self.coco.imgs[self.ids[i]]["file_name"])
        _, img, shape = load_letterboxed(path, self.letterbox)
        return to_tensor(img), self.ids[i], torch.tensor(shape)


class CocoTrain(CocoImages):
    """COCO training images with labels in the Ultralytics format (class, normalized center xywh)."""

    def __init__(self, coco, img_dir):
        ids = sorted(i for i in coco.getImgIds() if coco.getAnnIds(imgIds=i, iscrowd=False))
        super().__init__(coco, img_dir, ids)
        self.class_index = {c: i for i, c in enumerate(coco80_to_coco91_class())}

    def __getitem__(self, i):
        path = os.path.join(self.img_dir, self.coco.imgs[self.ids[i]]["file_name"])
        resized, img, (h0, w0) = load_letterboxed(path, self.letterbox)
        h1, w1 = resized.shape[:2]
        pad_w, pad_h = (args.imgsz - w1) / 2, (args.imgsz - h1) / 2
        boxes, classes = [], []
        for ann in self.coco.loadAnns(self.coco.getAnnIds(imgIds=self.ids[i], iscrowd=False)):
            x, y, w, h = ann["bbox"]
            if w < 1 or h < 1:
                continue
            sx, sy = w1 / w0, h1 / h0
            boxes.append([(x + w / 2) * sx + pad_w, (y + h / 2) * sy + pad_h, w * sx, h * sy])
            classes.append(self.class_index[ann["category_id"]])
        boxes = np.array(boxes, dtype=np.float32).reshape(-1, 4) / args.imgsz
        if random.random() < 0.5:
            img = img[:, ::-1]
            boxes[:, 0] = 1 - boxes[:, 0]
        return to_tensor(img), torch.from_numpy(boxes), torch.tensor(classes, dtype=torch.float32)


def collate_train(items):
    imgs, boxes, classes = zip(*items, strict=True)
    batch_idx = torch.cat([torch.full((len(c),), i, dtype=torch.float32) for i, c in enumerate(classes)])
    return torch.stack(imgs), {"batch_idx": batch_idx, "cls": torch.cat(classes), "bboxes": torch.cat(boxes)}


def feature_maps(head):
    """Empty tensors with the head's feature map shapes, used to build anchors."""
    return [torch.empty(1, 1, args.imgsz // int(s), args.imgsz // int(s), device=device) for s in head.stride]


def pad_to_batch(imgs):
    """The graph is exported with a static batch size, so the last incomplete batch is zero-padded."""
    n = imgs.shape[0]
    if n < args.batch_size:
        imgs = torch.cat([imgs, imgs.new_zeros(args.batch_size - n, *imgs.shape[1:])])
    return imgs.to(device), n


@torch.no_grad()
def evaluate(model, head, coco_val, stage):
    ids = sorted(coco_val.getImgIds())[: args.val_size]
    loader = DataLoader(
        CocoImages(coco_val, image_dir("val2017"), ids),
        batch_size=args.batch_size,
        num_workers=args.workers,
    )
    anchors, strides = (a.transpose(0, 1) for a in make_anchors(feature_maps(head), head.stride, 0.5))
    category_ids = coco80_to_coco91_class()
    detections = []
    for imgs, img_ids, shapes in loader:
        imgs, n = pad_to_batch(imgs)
        boxes, scores = model(imgs)
        boxes = head.decode_bboxes(head.dfl(boxes[:n].float()), anchors.unsqueeze(0)) * strides
        preds = head.postprocess(torch.cat((boxes, scores[:n].float().sigmoid()), 1).permute(0, 2, 1))
        for pred, img_id, shape in zip(preds, img_ids.tolist(), shapes.tolist(), strict=True):
            pred = pred[pred[:, 4] > 0.001]
            xyxy = scale_boxes((args.imgsz, args.imgsz), pred[:, :4].clone(), tuple(shape))
            xywh = torch.cat((xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]), 1)
            for box, score, cls in zip(xywh.tolist(), pred[:, 4].tolist(), pred[:, 5].tolist(), strict=True):
                detections.append(
                    {"image_id": img_id, "category_id": category_ids[int(cls)], "bbox": box, "score": score}
                )
    coco_eval = COCOeval(coco_val, coco_val.loadRes(detections), "bbox")
    coco_eval.params.imgIds = ids
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    print(f"[{stage}] mAP@0.50:0.95 {coco_eval.stats[0]:.4f}, mAP@0.50 {coco_eval.stats[1]:.4f}")


def get_quant_config():
    # INT8, symmetric, per-tensor, power-of-2 scale for weight, bias and activation.
    int8_pow2_spec = QTensorConfig(
        dtype=Dtype.int8,
        qscheme=QSchemeType.per_tensor,
        observer_cls=PerTensorPowOf2MinMSEObserver,
        symmetric=True,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )
    layer_config = QLayerConfig(
        weight=int8_pow2_spec, input_tensors=int8_pow2_spec, output_tensors=int8_pow2_spec, bias=int8_pow2_spec
    )
    return QConfig(global_quant_config=layer_config, quant_mode=QuantizationMode.fx_graph_mode)


def train_qat(quantized_model, detection_model, head, coco_train):
    detection_model.args = get_cfg()
    criterion = v8DetectionLoss(detection_model, tal_topk=7, tal_topk2=1)  # YOLO26 one-to-one assignment
    feats = feature_maps(head)
    params = [p for name, p in quantized_model.named_parameters() if "quantizer" not in name]
    for p in params:
        p.requires_grad_(True)
    loader = DataLoader(
        CocoTrain(coco_train, image_dir("train2017")),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
        collate_fn=collate_train,
    )
    total_steps = max(1, int(args.qat_epochs * len(loader)))
    optimizer = torch.optim.AdamW(params, lr=args.qat_lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.5 * (1 + math.cos(math.pi * step / total_steps))
    )

    quantized_model.train()
    # GraphModule.train() re-enables the observers. Keep the PTQ scales fixed: re-running the MSE scale search on
    # every training step is very slow.
    for m in quantized_model.modules():
        if isinstance(m, FakeQuantizeBase):
            m.disable_observer()
    step = 0
    while step < total_steps:
        for imgs, targets in loader:
            boxes, scores = quantized_model(imgs.to(device))
            loss, items = criterion.loss({"boxes": boxes, "scores": scores, "feats": feats}, targets)
            loss = loss.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            optimizer.step()
            scheduler.step()
            step += 1
            if step % 100 == 0:
                print(
                    f"QAT step {step}/{total_steps}, loss {loss.item():.3f}, "
                    + ", ".join(f"{k} {v.item():.3f}" for k, v in items.items())
                )
            if step == total_steps:
                break
    quantized_model.eval()


def export_batch1(state_dict):
    """Exports the frozen model with batch size 1, the only batch size that AMD NPU_CNN platforms accept.

    The quantized graph has a static batch size, so a batch-1 graph is quantized without calibration and receives the
    trained weights and quantization scales.
    """
    model, _ = build_float_model()
    example_input = torch.rand(1, 3, args.imgsz, args.imgsz, device=device)
    graph_model = export_for_training(model, (example_input,)).module()
    quantizer = ModelQuantizer(get_quant_config())
    quantized_model = quantizer.quantize_model(graph_model, [])
    quantized_model.load_state_dict(state_dict)
    frozen_model = quantizer.freeze(quantized_model.eval())
    if "onnx" in args.model_export:
        export_onnx(model=frozen_model, output_dir=args.export_dir, input_args=example_input)
    if "torch_save" in args.model_export:
        save_params(
            frozen_model,
            model_type=os.path.splitext(os.path.basename(args.weights))[0],
            args=(example_input,),
            export_dir=args.export_dir,
            quant_mode=QuantizationMode.fx_graph_mode,
        )


def main():
    print("Used arguments:", args)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    coco_val = COCO(os.path.join(args.data_dir, "annotations", "instances_val2017.json"))
    coco_train = COCO(os.path.join(args.data_dir, "annotations", "instances_train2017.json"))

    # 1. Prepare the float model and evaluate it.
    model, detection_model = build_float_model()
    head = detection_model.model[-1]
    evaluate(model, head, coco_val, "FP32")

    # 2. Get the FX graph with torch.export. The batch size is static.
    example_input = torch.rand(args.batch_size, 3, args.imgsz, args.imgsz, device=device)
    graph_model = export_for_training(model, (example_input,)).module()

    # 3. PTQ, calibrated on train2017 images.
    calib_ids = random.Random(args.seed).sample(sorted(coco_train.getImgIds()), args.calib_size)
    calib_loader = DataLoader(
        CocoImages(coco_train, image_dir("train2017"), calib_ids),
        batch_size=args.batch_size,
        num_workers=args.workers,
    )
    calib_data = [pad_to_batch(imgs)[0] for imgs, _, _ in calib_loader]
    quantizer = ModelQuantizer(get_quant_config())
    quantized_model = quantizer.quantize_model(graph_model, calib_data)
    evaluate(quantized_model, head, coco_val, "PTQ")

    # 4. QAT (optional).
    if args.qat:
        train_qat(quantized_model, detection_model, head, coco_train)
        evaluate(quantized_model, head, coco_val, "QAT")

    # 5. Freeze (applies the NPU hardware constraints), evaluate and export.
    state_dict = {k: v.clone() for k, v in quantized_model.state_dict().items()}
    frozen_model = quantizer.freeze(quantized_model.eval())
    evaluate(frozen_model, head, coco_val, "QAT frozen" if args.qat else "PTQ frozen")
    export_batch1(state_dict)


if __name__ == "__main__":
    main()
