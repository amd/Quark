# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import argparse
import os
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader

from examples.contrib.embedded_quant.imagenet import AverageMeter
from examples.contrib.embedded_quant.networks import (
    TimmCalibrationDataReader,
    export_timm_model_to_onnx,
)
from quark.common.utils.log import ScreenLogger
from quark.contrib.embedded_quant.algorithms.deep_quantization import DeepQModelQuantizer
from quark.contrib.embedded_quant.algorithms.deep_quantization.deep_quantization_algo_config import (
    deepq_algo_config_build,
)
from quark.contrib.embedded_quant.quantization import EmbeddedModelQuantizer
from quark.contrib.embedded_quant.utils import validate_paths
from quark.contrib.embedded_quant.utils.generate_qconfig import generate_qconfig
from quark.contrib.embedded_quant.utils.preprocess import preprocess_model
from quark.experimental.cli.quark_onnx.helper_utils import (
    ImageDataReader,
    get_model_input_name,
)
from quark.onnx.quantization.config.config import QConfig
from quark.onnx.utils.model_utils import save_onnx_model_with_external_data

logger = ScreenLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Accuracy evaluation  (mirrors the BFP AdaQuant tutorial pattern)
# ─────────────────────────────────────────────────────────────────────────────


def _get_providers(use_gpu: bool) -> list[str]:
    """Return the ORT execution providers to use.

    Args:
        use_gpu: If ``True``, prefer GPU providers over CPU.

    Returns:
        A list of ORT provider strings.
    """
    if not use_gpu:
        return ["CPUExecutionProvider"]

    available = ort.get_available_providers()
    if "ROCMExecutionProvider" in available:
        logger.info("[EVAL] Using ROCm GPU provider.")
        return ["ROCMExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        logger.info("[EVAL] Using CUDA GPU provider.")
        return ["CUDAExecutionProvider"]

    logger.warning(
        "[EVAL] GPU requested (--eval_use_gpu) but neither CUDA nor ROCm "
        "providers are available. Falling back to CPU.\n"
        "       Check that onnxruntime-gpu is installed:\n"
        "         pip install onnxruntime-gpu"
    )
    return ["CPUExecutionProvider"]


def _make_ort_session(
    model_path: str,
    use_gpu: bool = False,
) -> ort.InferenceSession:
    """Create an ORT session with Quark custom ops registered.

    Mirrors pyvaisw's ``make_onnx_session`` — determines the custom ops
    library device (CPU vs GPU) from the active providers, cross-checked
    against physical device presence (``/dev/kfd`` for ROCm,
    ``/dev/nvidia0`` for CUDA).

    On machines where the ORT build does not match the installed GPU
    (e.g. ``onnxruntime-gpu`` CUDA on a ROCm-only machine), this falls
    back to CPU gracefully.

    Args:
        model_path: Path to the ONNX model.
        use_gpu:    If ``True``, prefer GPU execution providers.

    Returns:
        An :class:`onnxruntime.InferenceSession`.
    """
    from quark.onnx.operators.custom_ops import get_library_path

    providers = _get_providers(use_gpu)

    def _is_cuda_device_present():
        return os.path.exists("/dev/nvidia0") or os.path.exists("/dev/nvidiactl")

    # Mirror pyvaisw: lib_device derived from active providers
    # Only use GPU lib when a real GPU provider is active — not when
    # CUDAExecutionProvider is listed by ORT but no CUDA device is present.
    if any("ROCM" in p for p in providers) or any("CUDA" in p for p in providers) and _is_cuda_device_present():
        lib_device = "GPU"
    else:
        lib_device = "CPU"

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    try:
        sess_options.register_custom_ops_library(get_library_path(lib_device))
    except Exception as e:
        logger.warning(f"[EVAL] Could not register custom ops library: {e}")

    return ort.InferenceSession(
        model_path,
        sess_options=sess_options,
        providers=providers,
    )


def _get_model_expected_batch_size(model_path: str) -> int | None:
    session = _make_ort_session(model_path, use_gpu=False)
    shape = session.get_inputs()[0].shape
    if shape and isinstance(shape[0], int) and shape[0] > 0:
        return shape[0]
    return None


def _resolve_iriz_device(use_gpu: bool, eval_device: str | None) -> torch.device:
    """Resolve and validate the PyTorch device used by Iriz evaluation."""
    device = torch.device(eval_device or ("cuda:0" if use_gpu else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Iriz evaluation requested device '{device}', but PyTorch cannot access a CUDA/ROCm GPU.")
    backend = "ROCm/HIP" if device.type == "cuda" and torch.version.hip is not None else device.type.upper()
    logger.info(f"[EVAL] Using Iriz/PyTorch backend on {device} ({backend}).")
    return device


def _move_unregistered_module_tensors(module: torch.nn.Module, device: torch.device) -> int:
    """Move plain Tensor attributes that ``Module.to`` does not manage.

    Some pyvaisw quantization modules store ``scale`` and ``zero_point`` as
    ordinary Tensor attributes instead of parameters or buffers. Moving the
    runner therefore leaves those tensors on CPU unless they are handled
    explicitly.

    Returns:
        The number of Tensor attributes moved.
    """
    moved = 0
    for submodule in module.modules():
        for attribute_name, value in tuple(vars(submodule).items()):
            if isinstance(value, torch.Tensor) and value.device != device:
                setattr(submodule, attribute_name, value.to(device))
                moved += 1
    return moved


def _make_iriz_runner(model_path: str, device: torch.device) -> tuple[torch.nn.Module, torch.dtype]:
    """Convert an ONNX model to Iriz and create a runner on ``device``."""
    from pyvaisw.iriz import Runner, update_shape

    from quark.contrib.embedded_quant.utils import onnx_to_iriz

    graph = onnx_to_iriz(onnx.load(model_path))
    update_shape(graph)
    if len(graph.inputs) != 1:
        raise ValueError(f"Iriz evaluation currently supports one model input, got {len(graph.inputs)}.")

    runner = Runner(graph)
    runner.set_device(device)
    moved_tensor_count = _move_unregistered_module_tensors(runner, device)
    if moved_tensor_count:
        logger.debug(f"[EVAL] Moved {moved_tensor_count} unregistered Iriz module tensors to {device}.")
    runner.set_grad(False)
    runner.eval()
    return runner, graph.inputs[0].data_type.to_torch()


def _run_iriz_batch(
    runner: torch.nn.Module,
    images: torch.Tensor,
    device: torch.device,
    input_dtype: torch.dtype,
) -> np.ndarray:
    """Run one evaluation batch through an Iriz runner."""
    input_tensor = images.to(
        device=device,
        dtype=input_dtype,
        non_blocking=device.type == "cuda",
    )
    with torch.inference_mode():
        outputs = runner(input_tensor)
    if not isinstance(outputs, list | tuple) or not outputs:
        raise RuntimeError("Iriz runner returned no output tensors.")
    return outputs[0].detach().float().cpu().numpy()


def _run_metrics(
    onnx_model_path: str,
    data_loader: torch.utils.data.DataLoader,
    use_gpu: bool = False,
    print_freq: int = 10,
    remap_labels: bool = False,
    hf_cache_dir: str | None = None,
    eval_backend: str = "ort",
    eval_device: str | None = None,
) -> tuple[AverageMeter, AverageMeter]:
    """Run inference and accumulate top-1 / top-5 accuracy.

    Args:
        onnx_model_path: Path to the ONNX model.
        data_loader:     DataLoader yielding ``(images, labels)`` tuples.
        use_gpu:         Use GPU execution provider.
        print_freq:      Log every ``print_freq`` batches.
        remap_labels:    If ``True``, remap Tiny-ImageNet labels (0-199) to
                         ImageNet-1k indices (0-999) before computing accuracy.
                         Must be ``True`` when using Tiny-ImageNet with a model
                         trained on full ImageNet-1k.
        hf_cache_dir:      Optional HuggingFace cache used for label remapping.
        eval_backend:     ``"ort"`` or ``"iriz"``.
        eval_device:      Explicit PyTorch device for the Iriz backend.

    Returns:
        ``(top1_meter, top5_meter)`` AverageMeters.
    """
    from examples.contrib.embedded_quant.imagenet import (
        AverageMeter,
        accuracy_np,
        remap_tiny_imagenet_labels,
    )

    if eval_backend == "ort":
        session = _make_ort_session(onnx_model_path, use_gpu=use_gpu)
        input_name = session.get_inputs()[0].name
        model_batch_size = _get_model_expected_batch_size(onnx_model_path)
        iriz_runner = None
        iriz_device = None
        iriz_input_dtype = None
    elif eval_backend == "iriz":
        iriz_device = _resolve_iriz_device(use_gpu, eval_device)
        iriz_runner, iriz_input_dtype = _make_iriz_runner(onnx_model_path, iriz_device)
        session = None
        input_name = None
        # Iriz/PyTorch operators support a dynamic leading batch dimension for
        # the timm CNNs used here, so preserve the requested evaluation batch.
        model_batch_size = None
    else:
        raise ValueError(f"Unsupported evaluation backend: {eval_backend!r}")

    top1 = AverageMeter()
    top5 = AverageMeter()
    batch_time = AverageMeter()
    end = time.perf_counter()

    for batch_idx, (images, labels) in enumerate(data_loader):
        labels_np = labels.numpy()
        if remap_labels:
            labels_np = remap_tiny_imagenet_labels(labels_np, hf_cache_dir=hf_cache_dir)

        # ── Handle static batch size ──────────────────────────────────────────
        if model_batch_size is not None and images.shape[0] != model_batch_size:
            outputs_list = []
            n = images.shape[0]
            for start in range(0, n, model_batch_size):
                end_idx = min(start + model_batch_size, n)
                sub = images[start:end_idx]
                if sub.shape[0] < model_batch_size:
                    pad = torch.zeros(
                        model_batch_size - sub.shape[0],
                        *sub.shape[1:],
                        dtype=sub.dtype,
                    )
                    sub = torch.cat([sub, pad], dim=0)
                assert session is not None and input_name is not None
                out = session.run([], {input_name: sub.numpy()})[0]
                outputs_list.append(out[: end_idx - start])
            output = np.concatenate(outputs_list, axis=0)
        elif eval_backend == "iriz":
            assert iriz_runner is not None and iriz_device is not None and iriz_input_dtype is not None
            output = _run_iriz_batch(iriz_runner, images, iriz_device, iriz_input_dtype)
        else:
            assert session is not None and input_name is not None
            output = session.run([], {input_name: images.numpy()})[0]

        prec1, prec5 = accuracy_np(output, labels_np)
        top1.update(prec1, images.shape[0])
        top5.update(prec5, images.shape[0])

        batch_time.update(time.perf_counter() - end)
        end = time.perf_counter()

        if batch_idx % print_freq == 0:
            logger.info(
                f"[EVAL] [{batch_idx}/{len(data_loader)}]  "
                f"Time {batch_time.val:.3f}s ({batch_time.avg:.3f}s avg)  "
                f"Prec@1 {top1.val:.3f} ({top1.avg:.3f})  "
                f"Prec@5 {top5.val:.3f} ({top5.avg:.3f})"
            )

    return top1, top5


def evaluate_models(
    eval_configs: list[dict],
    data_loader: torch.utils.data.DataLoader,
    use_gpu: bool = False,
    print_freq: int = 10,
    remap_labels: bool = False,
    hf_cache_dir: str | None = None,
    eval_backend: str = "ort",
    eval_device: str | None = None,
) -> list[dict]:
    """Evaluate a list of ONNX models.

    Args:
        eval_configs:  List of dicts with ``"label"`` and ``"path"``.
        data_loader:   Reference DataLoader.
        use_gpu:       Use GPU provider.
        print_freq:    Log every N batches.
        remap_labels:  Remap Tiny-ImageNet labels to ImageNet-1k indices.
                       Set to ``True`` automatically when Tiny-ImageNet is used.
        hf_cache_dir:   Optional HuggingFace cache used for label remapping.
        eval_backend:  ``"ort"`` or ``"iriz"``.
        eval_device:   Explicit PyTorch device for the Iriz backend.

    Returns:
        List of result dicts.
    """
    results = []

    for cfg in eval_configs:
        label = cfg["label"]
        path = cfg["path"]

        if not Path(path).is_file():
            logger.warning(f"[EVAL] Model not found, skipping: {path}")
            continue

        model_batch_size = _get_model_expected_batch_size(path) if eval_backend == "ort" else None
        if model_batch_size is not None:
            logger.info(
                f"[EVAL] '{label}' has static batch_size={model_batch_size}. "
                f"Rebuilding DataLoader with batch_size={model_batch_size}."
            )
            model_loader = torch.utils.data.DataLoader(
                data_loader.dataset,
                batch_size=model_batch_size,
                shuffle=False,
                num_workers=data_loader.num_workers,
                pin_memory=data_loader.pin_memory,
            )
        else:
            model_loader = data_loader

        logger.info(f"[EVAL] Evaluating '{label}': {path}")
        top1_meter, top5_meter = _run_metrics(
            onnx_model_path=path,
            data_loader=model_loader,
            use_gpu=use_gpu,
            print_freq=print_freq,
            remap_labels=remap_labels,
            hf_cache_dir=hf_cache_dir,
            eval_backend=eval_backend,
            eval_device=eval_device,
        )
        size_mb = Path(path).stat().st_size / (1024 * 1024)

        logger.info(
            f"[EVAL] {label}  Prec@1: {top1_meter.avg:.3f}%  Prec@5: {top5_meter.avg:.3f}%  Size: {size_mb:.1f} MB"
        )
        results.append(
            {
                "label": label,
                "path": path,
                "top1": round(top1_meter.avg, 3),
                "top5": round(top5_meter.avg, 3),
                "size_mb": round(size_mb, 2),
            }
        )

    # ── Comparison table ──────────────────────────────────────────────────────
    if len(results) > 1:
        col_w = 25
        header = f"{'Model':<{col_w}} {'Size (MB)':>10} {'Prec@1 (%)':>12} {'Prec@5 (%)':>12}"
        sep = "-" * len(header)
        logger.info(f"\n{sep}\n{header}\n{sep}")
        for r in results:
            logger.info(f"{r['label']:<{col_w}} {r['size_mb']:>10.2f} {r['top1']:>12.3f} {r['top5']:>12.3f}")
        baseline = results[0]
        logger.info(f"\n  Delta vs '{baseline['label']}' (baseline):")
        for r in results[1:]:
            d1 = r["top1"] - baseline["top1"]
            d5 = r["top5"] - baseline["top5"]
            logger.info(f"  {r['label']:<{col_w - 2}} Prec@1: {d1:+.3f}%  Prec@5: {d5:+.3f}%")
        logger.info(sep)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Calibration data readers
# ─────────────────────────────────────────────────────────────────────────────


class LimitedImageDataReader(CalibrationDataReader):
    """Wrap an ImageDataReader and limit it to a fixed number of items.

    Each call to ``get_next()`` returns a single-image dict with the batch
    dimension squeezed so that the deep quantizer receives tensors of shape
    ``(C, H, W)`` rather than ``(1, C, H, W)``.

    Args:
        calibration_image_folder: Path to the folder of calibration images.
        input_name:               ONNX model input tensor name.
        model_name:               Optional timm model name for preprocessing.
        image_dim:                Spatial dimension H=W for resizing.
        batch_size:               Batch size passed to the underlying reader.
        max_items:                Maximum number of items to yield.
    """

    def __init__(
        self,
        calibration_image_folder: str,
        input_name: str,
        model_name: str | None = None,
        image_dim: int | None = None,
        batch_size: int | None = None,
        max_items: int | None = None,
    ) -> None:
        """Initialize the LimitedImageDataReader.

        Args:
            calibration_image_folder: Path to the folder of calibration images.
            input_name:               ONNX model input tensor name.
            model_name:               Optional timm model name for preprocessing.
            image_dim:                Spatial dimension H=W for resizing.
            batch_size:               Batch size passed to the underlying reader.
            max_items:                Maximum number of items to yield.
                                      Must be strictly greater than 0.

        Raises:
            ValueError: If ``max_items`` is less than or equal to 0.
        """
        if max_items <= 0:
            raise ValueError("max_items must be greater than 0")

        self.calibration_image_folder = calibration_image_folder
        self.input_name = input_name
        self.model_name = model_name
        self.image_dim = image_dim
        self.batch_size = batch_size
        self.max_items = max_items
        self.count = 0

        self.data_reader = ImageDataReader(
            calibration_image_folder=self.calibration_image_folder,
            input_name=self.input_name,
            model_name=self.model_name,
            image_dim=self.image_dim,
            batch_size=self.batch_size,
        )

    def get_next(self) -> dict | None:
        """Return the next item or None when the limit is reached."""
        if self.count >= self.max_items:
            return None

        item = self.data_reader.get_next()
        if item is None:
            return None

        # Squeeze the batch dimension so each tensor is (C, H, W).
        for key, value in item.items():
            value = value[0]
            item[key] = value
            arr = np.array(value)
            logger.debug(f"[DEBUG] Input '{key}' shape: {arr.shape}, dtype: {arr.dtype} for count={self.count}")

        self.count += 1
        return item

    def reset_iter(self) -> None:
        """Recreate the underlying reader so it can iterate again."""
        self.data_reader = ImageDataReader(
            calibration_image_folder=self.calibration_image_folder,
            input_name=self.input_name,
            model_name=self.model_name,
            image_dim=self.image_dim,
            batch_size=self.batch_size,
        )
        self.count = 0


# ─────────────────────────────────────────────────────────────────────────────
# Config builders
# ─────────────────────────────────────────────────────────────────────────────


def build_calibration_reader(
    args: argparse.Namespace,
    input_name: str,
) -> CalibrationDataReader:
    """Build a calibration data reader from parsed CLI arguments.

    Data source priority:
    1. ``--calib_data_path`` CLI argument.
    2. ``TIMM_CALIB_DATA`` environment variable.
    3. ``LOCAL_DATA_CACHE/Imagenet/val`` convention (via networks.py).
    4. HuggingFace imagenet-1k (requires auth).
    5. Tiny-ImageNet (public fallback).

    Args:
        args:       Parsed CLI arguments.
        input_name: ONNX model input tensor name.

    Returns:
        A :class:`CalibrationDataReader` instance.
    """
    import os

    if args.model_name is not None:
        # ── Resolve calibration data path ─────────────────────────────────────
        # Priority: --calib_data_path > TIMM_CALIB_DATA env var > auto
        calib_data_path = args.calib_data_path

        if calib_data_path is None:
            env_calib = os.environ.get("TIMM_CALIB_DATA")
            if env_calib and Path(env_calib).is_dir():
                calib_data_path = env_calib
                logger.info(f"[TIMM] Using TIMM_CALIB_DATA env var: {calib_data_path}")

        # ── Resolve Tiny-ImageNet cache dir ───────────────────────────────────
        tiny_cache = None
        scratch = os.environ.get("SCRATCH_DIR")
        if scratch:
            tiny_cache = str(Path(scratch) / "tiny_imagenet_cache")

        logger.info(
            f"[TIMM] Using TimmCalibrationDataReader for model '{args.model_name}' "
            f"(source: {'local folder' if calib_data_path else 'auto'})."
        )

        return TimmCalibrationDataReader(
            model_name=args.model_name,
            input_name=input_name,
            image_dim=args.image_dim if args.image_dim != 224 else None,
            calibration_image_folder=calib_data_path,
            max_items=args.nb_images,
            use_real_images=True,
            tiny_imagenet_cache_dir=tiny_cache,
            hf_cache_dir=os.environ.get("HF_HOME"),
        )

    if args.calib_data_path is None:
        raise ValueError("Either --calib_data_path or --model_name must be provided to supply calibration data.")

    return LimitedImageDataReader(
        calibration_image_folder=args.calib_data_path,
        input_name=input_name,
        model_name=None,
        image_dim=args.image_dim,
        batch_size=args.training_batch_size,
        max_items=args.nb_images,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Quantizer builders
# ─────────────────────────────────────────────────────────────────────────────


def build_deep_q_quantizer(quark_config: QConfig | None = None) -> DeepQModelQuantizer:
    """Return a :class:`DeepQModelQuantizer`.

    Args:
        quark_config: Quark config used to determine the quantization mode
            (e.g. to skip the equivalence check for MX6). Pass ``None`` when
            the input model is already quantized and the mode is unknown.
    """
    return DeepQModelQuantizer(quant_config=quark_config)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the deep quantization script."""
    parser = argparse.ArgumentParser(description="Apply Quark quantization + Iriz Deep Quantization to an ONNX model.")

    parser.add_argument(
        "--input_model_path",
        "--model",
        required=False,
        default=None,
        type=str,
        help=(
            "Path to the input ONNX model. "
            "Optional if --model_name is provided "
            "(the timm model will be exported automatically)."
        ),
    )
    parser.add_argument(
        "--output_model_path",
        "--output",
        required=True,
        type=str,
        help="Path where the deep-quantized ONNX model will be saved.",
    )
    parser.add_argument(
        "--calib_data_path",
        "--calibration_image_folder",
        required=False,
        default=None,
        type=str,
        help=("Folder containing calibration images. Optional if --model_name is provided (synthetic data generated)."),
    )
    parser.add_argument(
        "--nb_images",
        type=int,
        default=100,
        help="Number of calibration images to consume.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Optional timm model name used for preprocessing and/or model export.",
    )
    parser.add_argument(
        "--image_dim",
        type=int,
        default=224,
        help="Square image size used for preprocessing.",
    )
    parser.add_argument(
        "--vint8_quant",
        action="store_true",
        help="Activate VINT8 quantization of the model.",
    )
    parser.add_argument(
        "--mx6_quant",
        action="store_true",
        help=(
            "Activate MX6 (Block Floating Point, 13-bit) quantization. "
            "Mutually exclusive with --vint8_quant and --mx6_bf16_quant."
        ),
    )
    parser.add_argument(
        "--mx6_bf16_quant",
        action="store_true",
        help="Activate MX6 + BF16 mixed quantization.",
    )

    # ── Deep quantization hyperparameters ─────────────────────────────────────
    parser.add_argument(
        "--training_batch_size",
        type=int,
        default=1,
        help="Batch size used during deep quantization training.",
    )
    parser.add_argument(
        "--validation_batch_size",
        type=int,
        default=1,
        help="Batch size used during deep quantization validation.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="Learning rate for the deep quantization training loop.",
    )
    parser.add_argument(
        "--nb_epochs",
        type=int,
        default=100,
        help="Number of training epochs for deep quantization.",
    )
    parser.add_argument(
        "--deep_quant_alpha",
        type=float,
        default=1.0,
        help="Deep quantization alpha hyperparameter.",
    )
    parser.add_argument(
        "--deep_quant_loss",
        type=str,
        default="mse",
        help="Loss function used by the deep quantization training loop.",
    )
    parser.add_argument(
        "--iriz_workspace",
        type=str,
        default=None,
        help="Directory used to store temporary Iriz artifacts.",
    )
    parser.add_argument(
        "--data_splitting_ratio",
        type=float,
        default=0.8,
        help="Fraction of images used for training (remainder for validation).",
    )
    parser.add_argument(
        "--keep_intermediate_iriz_model",
        action="store_true",
        help="Keep intermediate Iriz files for debugging purposes.",
    )
    parser.add_argument(
        "--iriz_export_opset",
        type=int,
        default=18,
        help="ONNX opset version used when exporting from Iriz.",
    )
    parser.add_argument(
        "--save_as_external_data",
        action="store_true",
        help="Save large ONNX tensors using the external data format.",
    )

    # ── Evaluation arguments ──────────────────────────────────────────────────
    parser.add_argument(
        "--eval",
        action="store_true",
        help=(
            "Evaluate float, quantized, and deep-quantized models on ImageNet "
            "and report top-1 / top-5 accuracy. "
            "Requires --eval_data_path and --model_name."
        ),
    )
    parser.add_argument(
        "--eval_data_path",
        type=str,
        default=None,
        help=(
            "Path to a local ImageNet validation folder (ImageFolder layout). "
            "When omitted, ImageNet is downloaded automatically from "
            "HuggingFace Hub (requires 'datasets' package and "
            "'huggingface-cli login')."
        ),
    )
    parser.add_argument(
        "--eval_hf_cache_dir",
        type=str,
        default=None,
        help=(
            "Local cache directory for HuggingFace datasets. "
            "Only used when --eval_data_path is not provided. "
            "Defaults to ~/.cache/huggingface/datasets."
        ),
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=32,
        help="Batch size used during evaluation inference. Defaults to 32.",
    )
    parser.add_argument(
        "--eval_max_samples",
        type=int,
        default=None,
        help=("Maximum number of validation images to evaluate. If not set, the full validation set is used."),
    )
    parser.add_argument(
        "--eval_print_freq",
        type=int,
        default=10,
        help="Log evaluation progress every N batches. Defaults to 10.",
    )
    parser.add_argument(
        "--eval_use_gpu",
        action="store_true",
        help="Use GPU (CUDA or ROCm) for evaluation inference.",
    )
    parser.add_argument(
        "--eval_backend",
        choices=("ort", "iriz"),
        default="ort",
        help=(
            "Evaluation backend. 'ort' runs the ONNX model with ONNX Runtime; "
            "'iriz' converts it to an Iriz Runner and executes it with PyTorch."
        ),
    )
    parser.add_argument(
        "--eval_device",
        type=str,
        default=None,
        help=(
            "PyTorch device used by the Iriz evaluation backend, for example "
            "'cuda:0' on CUDA or ROCm. Defaults to cuda:0 with --eval_use_gpu, otherwise cpu."
        ),
    )
    parser.add_argument(
        "--eval_float_model",
        action="store_true",
        help=(
            "Also evaluate the float (unquantized) model for comparison. "
            "Only meaningful when --model_name is provided so the float ONNX "
            "path is known."
        ),
    )
    parser.add_argument(
        "--training_device",
        type=str,
        default=None,
        help=(
            "Device used for Deep Quantization training. "
            "Examples: 'cuda:0', 'cuda', 'cpu'. "
            "When None, Iriz selects automatically."
        ),
    )

    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────


def main() -> None:
    """Run Quark quantization followed by Iriz Deep Quantization.

    Pipeline
    --------
    1. Resolve the input model (from ``--input_model_path`` or timm export).
    2. Build the calibration data reader.
    3. **Quark quantization** via :class:`EmbeddedModelQuantizer`
       (VINT8, MX6, or skipped if neither flag is set).
    4. **Deep Quantization** via :class:`DeepQModelQuantizer`.
    5. Save the final model to ``--output_model_path``.
    6. *(Optional)* Evaluate float / quantized / deep-quantized models on
       ImageNet and report top-1 / top-5 accuracy (``--eval``).

    Supported quantization modes (mutually exclusive):

    * ``--vint8_quant``    — standard Quark VINT8 quantization.
    * ``--mx6_quant``      — MX6 Block Floating Point (BFP, 13-bit).
    * ``--mx6_bf16_quant`` — MX6 + BF16 mixed.
    * *(neither)*          — skip Quark quantization; the input model must
      already be quantized.

    If ``--model_name`` is provided, the corresponding timm model is loaded,
    exported to ONNX, and used as the input model. This takes priority over
    ``--input_model_path``.
    """
    args = parse_args()
    validate_paths(args)

    if sum((args.vint8_quant, args.mx6_quant, args.mx6_bf16_quant)) > 1:
        raise ValueError(
            "--vint8_quant, --mx6_quant, and --mx6_bf16_quant are mutually exclusive. Please specify at most one quantization mode."
        )

    # ── Step 1: Resolve input model ───────────────────────────────────────────
    float_onnx_path: str | None = None

    if args.model_name is not None and args.input_model_path is None:
        timm_onnx_path = Path(args.output_model_path).parent / f"{args.model_name}.onnx"
        timm_onnx_path = timm_onnx_path.with_name(timm_onnx_path.stem.replace("/", "_") + timm_onnx_path.suffix)
        input_name, _ = export_timm_model_to_onnx(
            model_name=args.model_name,
            output_path=timm_onnx_path,
            image_dim=args.image_dim,
            opset_version=args.iriz_export_opset,
        )
        input_model_path = str(timm_onnx_path)
        float_onnx_path = input_model_path
        logger.info(f"[TIMM] Using exported ONNX model: {input_model_path}")
    elif args.input_model_path is not None:
        input_model_path = args.input_model_path
        float_onnx_path = input_model_path
        input_name = get_model_input_name(input_model_path)
    else:
        raise ValueError("Either --model_name or --input_model_path must be provided.")

    logger.info(f"[QUANT] Input model  : {input_model_path}")
    if args.calib_data_path:
        logger.info(f"[QUANT] Calib images : {args.calib_data_path}")
    else:
        logger.info("[QUANT] Calib data   : synthetic (timm model config)")

    # ── Step 2: Build calibration reader ──────────────────────────────────────
    calibration_reader = build_calibration_reader(args, input_name)

    # ── Step 3: Quark quantization ─────────────────────────────────────────────
    quant_type: str | None = None
    quark_config = None
    quant_onnx_path: str | None = None

    if args.vint8_quant:
        logger.info("[QUANT] Mode: VINT8")
        quant_type = "Vint8"
    elif args.mx6_quant:
        logger.info("[QUANT] Mode: MX6 (BFP 13-bit)")
        quant_type = "MX6"
    elif args.mx6_bf16_quant:
        logger.info("[QUANT] Mode: MX6_BF16 (BFP 13-bit)")
        quant_type = "MX6_BF16"
    else:
        logger.info("[QUANT] Mode: skip (input model assumed to be pre-quantized)")
        quantized_model = onnx.load(str(input_model_path))

    if quant_type is not None:
        _output_stem = Path(args.output_model_path).stem

        # The config names the nodes of the preprocessed model and turns Quark's own
        # preprocessing off, so the quantizer must receive that same model. It receives
        # it as a file: Quark maps the op-type rules of the MX6 types from a model path.
        preprocessed_model = preprocess_model(input_model_path)
        preprocessed_onnx_path = str(Path(args.output_model_path).parent / f"{_output_stem}_preprocessed.onnx")
        save_onnx_model_with_external_data(
            preprocessed_model,
            preprocessed_onnx_path,
            save_as_external_data=args.save_as_external_data,
        )
        quark_config = generate_qconfig(preprocessed_model, quant_type)
        quark_quantizer = EmbeddedModelQuantizer(quark_config)

        # Derive a path for the intermediate quantized model so it can be
        # evaluated later when --eval is set.
        quant_onnx_path = str(Path(args.output_model_path).parent / f"{_output_stem}_quark_{quant_type.lower()}.onnx")

        quantized_model = quark_quantizer.quantize_model(
            model_input=preprocessed_onnx_path,
            model_output=quant_onnx_path,
            calibration_data_reader=calibration_reader,
        )
        calibration_reader.reset_iter()

    # ── Step 4: Deep Quantization ─────────────────────────────────────────────
    deepq_algo_config = deepq_algo_config_build(args)
    deep_q_quantizer = build_deep_q_quantizer(quark_config=quark_config)

    # Configure training device
    training_device = getattr(args, "training_device", None)
    if training_device is not None and training_device != "cpu":
        try:
            device = torch.device(training_device)
            # Move a small tensor to verify the device is accessible
            torch.zeros(1).to(device)
            backend = "ROCm/HIP" if torch.version.hip is not None else "CUDA"
            logger.info(f"[DEEP-Q] PyTorch training device: {training_device} ({backend})")
        except Exception as exc:
            logger.warning(
                f"[DEEP-Q] --training_device='{training_device}' is not accessible ({exc}). Iriz will use CPU."
            )
    elif training_device == "cpu":
        logger.info("[DEEP-Q] Training device: CPU (forced via --training_device)")

    output_model = deep_q_quantizer.quantize_model(
        model_input=quantized_model,
        calibration_data_reader=calibration_reader,
        cfg=deepq_algo_config,
    )
    assert output_model is not None, "Deep Quantization returned None — unexpected error."

    # ── Step 5: Write output ───────────────────────────────────────────────────
    save_onnx_model_with_external_data(
        output_model,
        args.output_model_path,
        save_as_external_data=args.save_as_external_data,
    )
    logger.info(f"[DEEP-Q] Output model written to: {args.output_model_path}")

    # ── Step 6: Evaluation (optional) ─────────────────────────────────────────
    if not args.eval:
        return

    from examples.contrib.embedded_quant.imagenet import load_loader

    eval_loader, using_tiny_imagenet = load_loader(
        model_name=args.model_name,
        data_dir=args.eval_data_path,
        batch_size=args.eval_batch_size,
        workers=1,
        max_samples=args.eval_max_samples,
        model_path=args.output_model_path,
        hf_cache_dir=getattr(args, "eval_hf_cache_dir", None),
    )

    eval_configs = []
    if args.eval_float_model and float_onnx_path is not None:
        eval_configs.append({"label": "Float", "path": float_onnx_path})

    if quant_onnx_path is not None:
        eval_configs.append({"label": f"Quark {quant_type}", "path": quant_onnx_path})

    eval_configs.append({"label": "Deep-Quantized", "path": args.output_model_path})

    evaluate_models(
        eval_configs=eval_configs,
        data_loader=eval_loader,
        use_gpu=args.eval_use_gpu,
        print_freq=args.eval_print_freq,
        remap_labels=using_tiny_imagenet,
        hf_cache_dir=args.eval_hf_cache_dir,
        eval_backend=args.eval_backend,
        eval_device=args.eval_device,
    )


if __name__ == "__main__":
    main()
