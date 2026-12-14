# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ImageNet dataset utilities for the embedded_quant contrib examples.

This module mirrors the pattern used in the BFP AdaQuant tutorial
(``tutorials/onnx/accuracy_improvement/bfp/onnx_bfp_tutorial.ipynb``).

The public API is :func:`load_loader`, which builds a
:class:`torch.utils.data.DataLoader` for ImageNet evaluation using the
timm model preprocessing pipeline.

Data source priority
--------------------
1. **Local ImageFolder** — if ``data_dir`` points to an existing directory.
2. **HuggingFace imagenet-1k** — downloaded automatically when
   ``data_dir`` is ``None`` and a HuggingFace token is available
   (``HF_TOKEN`` env var or ``huggingface-cli login``).
3. **Tiny-ImageNet** (``zh-plus/tiny-imagenet``) — public fallback,
   no authentication required. Images are 64×64 upsampled to the model
   input size. Only relative comparisons between models are meaningful.

.. note::

    To use ImageNet-1k directly, either:

    * Set ``LOCAL_DATA_CACHE`` to the parent directory of
      ``Imagenet/val`` and ``Imagenet/calib_<N>`` (same convention as
      the BFP tutorial).
    * Pass ``--eval_data_path /path/to/imagenet/val`` explicitly.
    * Run ``huggingface-cli login`` and accept the dataset terms at
      https://huggingface.co/datasets/imagenet-1k.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

try:
    import torchvision
    import torchvision.transforms as transforms

    HAS_TORCHVISION = True
except (ImportError, RuntimeError):
    HAS_TORCHVISION = False
from timm.data import resolve_data_config
from timm.models import create_model
from torchvision import transforms

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

_DEFAULT_TINY_IMAGENET_CACHE = Path("/tmp/tiny_imagenet_cache")
_TINY_IMAGENET_HF_REPO = "zh-plus/tiny-imagenet"
_TINY_IMAGENET_SPLIT = "valid"
_IMAGENET1K_HF_REPO = "imagenet-1k"

# ─────────────────────────────────────────────────────────────────────────────
# Accuracy helpers  (identical to the BFP AdaQuant tutorial)
# ─────────────────────────────────────────────────────────────────────────────


class AverageMeter:
    """Computes and stores the running average and current value.

    Identical to the helper used in the BFP AdaQuant tutorial.
    """

    def __init__(self) -> None:
        """Initialize and reset all accumulators."""
        self.reset()

    def reset(self) -> None:
        """Reset all accumulators to zero."""
        self.val: float = 0.0
        self.avg: float = 0.0
        self.sum: float = 0.0
        self.count: int = 0

    def update(self, val: float, n: int = 1) -> None:
        """Update the meter with a new value.

        Args:
            val: New value to incorporate.
            n:   Number of samples this value represents.
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy_np(output: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Compute top-1 and top-5 accuracy from numpy arrays.

    Identical to ``accuracy_np`` in the BFP AdaQuant tutorial.

    Args:
        output: Model logits of shape ``(B, num_classes)``.
        target: Ground-truth class indices of shape ``(B,)``.

    Returns:
        A tuple ``(top1, top5)`` where each value is a percentage in
        ``[0, 100]``.
    """
    max_indices = np.argsort(output, axis=1)[:, ::-1]
    top5 = 100 * np.equal(max_indices[:, :5], target[:, np.newaxis]).sum(axis=1).mean()
    top1 = 100 * np.equal(max_indices[:, 0], target).mean()
    return float(top1), float(top5)


# ─────────────────────────────────────────────────────────────────────────────
# Transform builder  (mirrors load_loader from the BFP tutorial)
# ─────────────────────────────────────────────────────────────────────────────


def _build_timm_transform(
    model_name: str,
    target_size: int | None = None,
) -> transforms.Compose:
    """Build the timm preprocessing transform for a model.

    Mirrors the transform pipeline used in ``load_loader`` from the BFP
    tutorial, using ``crop_pct``, ``CenterCrop``, and ImageNet
    normalization.

    When ``target_size`` is provided, it overrides the model's default
    input size (useful when evaluating against an ONNX model exported at
    a fixed resolution).

    Args:
        model_name:  timm model name.
        target_size: Output spatial size H=W. When ``None``, resolved
                     from the timm model configuration.

    Returns:
        A :class:`torchvision.transforms.Compose` pipeline.
    """
    timm_model = create_model(model_name, pretrained=False)
    data_config = resolve_data_config(model=timm_model, use_test_size=True)
    crop_pct = data_config["crop_pct"]
    input_size = data_config["input_size"]
    width = target_size if target_size is not None else input_size[-1]

    return transforms.Compose(
        [
            transforms.Resize(int(width / crop_pct)),
            transforms.CenterCrop(width),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def _get_onnx_input_size(model_path: str) -> int:
    """Read the expected spatial input size directly from an ONNX model.

    Args:
        model_path: Path to the ONNX model.

    Returns:
        The expected spatial size H=W as an integer.
        Falls back to ``224`` if the shape is dynamic or unreadable.
    """
    import onnxruntime as ort

    from quark.onnx.operators.custom_ops import get_library_path

    sess_options = ort.SessionOptions()

    # Register Quark custom ops (required for BFP/MX6 models).
    # For float or VINT8 models this is a no-op.
    try:
        sess_options.register_custom_ops_library(get_library_path("CPU"))
    except Exception as e:
        logger.warning(f"[IMAGENET] Could not register custom ops library: {e}")

    session = ort.InferenceSession(
        model_path,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    shape = session.get_inputs()[0].shape  # e.g. [1, 3, 224, 224]
    if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0:
        return int(shape[2])

    logger.warning(
        f"[IMAGENET] Could not read static input size from '{model_path}' (shape={shape}). Falling back to 224."
    )
    return 224


# ─────────────────────────────────────────────────────────────────────────────
# Backend 1 — Local ImageFolder
# ─────────────────────────────────────────────────────────────────────────────


def _build_local_loader(
    data_dir: str,
    transform: transforms.Compose,
    batch_size: int,
    workers: int,
    max_samples: int | None,
) -> torch.utils.data.DataLoader:
    """Build a DataLoader from a local ImageFolder directory.

    Mirrors the ``load_loader`` function from the BFP tutorial.

    The expected layout is::

        data_dir/
          n01440764/
            ILSVRC2012_val_00000293.JPEG
            ...
          n01443537/
            ...

    Args:
        data_dir:    Path to the ImageNet validation folder.
        transform:   Preprocessing transform.
        batch_size:  Number of images per batch.
        workers:     Number of DataLoader worker processes.
        max_samples: Maximum number of images. ``None`` means all.

    Returns:
        A configured :class:`torch.utils.data.DataLoader`.

    Raises:
        NotADirectoryError: If ``data_dir`` does not exist.
    """
    data_path = Path(data_dir)
    if not data_path.is_dir():
        raise NotADirectoryError(
            f"ImageNet local folder not found: {data_path}\nProvide a valid --eval_data_path or set LOCAL_DATA_CACHE."
        )

    dataset = torchvision.datasets.ImageFolder(str(data_path), transform)
    if max_samples is not None and max_samples < len(dataset):
        dataset = torch.utils.data.Subset(dataset, range(max_samples))

    logger.info(f"[IMAGENET] Local backend: {data_path} — {len(dataset)} samples, batch_size={batch_size}")
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Backend 2 — HuggingFace imagenet-1k  (requires auth)
# ─────────────────────────────────────────────────────────────────────────────


class _HFImageNetDataset(torch.utils.data.Dataset):
    """Wrap a HuggingFace ``imagenet-1k`` split as a PyTorch Dataset."""

    def __init__(self, hf_dataset, transform: transforms.Compose) -> None:
        self._dataset = hf_dataset
        self._transform = transform

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        sample = self._dataset[idx]
        image = sample["image"].convert("RGB")
        label: int = sample["label"]
        return self._transform(image), label


def _try_build_hf_imagenet1k_loader(
    transform: transforms.Compose,
    batch_size: int,
    workers: int,
    max_samples: int | None,
    hf_cache_dir: str | None,
    split: str,
) -> torch.utils.data.DataLoader | None:
    """Try to build a DataLoader from HuggingFace ``imagenet-1k``.

    Returns ``None`` if the dataset is not accessible (gated, no auth,
    network error) instead of raising.

    Args:
        transform:    Preprocessing transform.
        batch_size:   Images per batch.
        workers:      DataLoader worker processes.
        max_samples:  Maximum number of images. ``None`` means all.
        hf_cache_dir: HuggingFace dataset cache directory.
        split:        Dataset split (e.g. ``"validation"``).

    Returns:
        A configured DataLoader or ``None``.
    """
    try:
        import datasets as hf_datasets
    except ImportError:
        return None

    for repo in (_IMAGENET1K_HF_REPO, "ILSVRC/imagenet-1k"):
        try:
            logger.info(f"[IMAGENET] Trying HuggingFace dataset '{repo}' split='{split}'...")
            hf_split = hf_datasets.load_dataset(
                repo,
                split=split,
                cache_dir=hf_cache_dir,
                trust_remote_code=False,
            )
            if max_samples is not None and max_samples < len(hf_split):
                hf_split = hf_split.select(range(max_samples))

            dataset = _HFImageNetDataset(hf_split, transform)
            logger.info(f"[IMAGENET] HuggingFace backend '{repo}': {len(dataset)} samples, batch_size={batch_size}")
            return torch.utils.data.DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=workers,
                pin_memory=True,
            )
        except Exception as exc:
            logger.warning(f"[IMAGENET] Could not load '{repo}': {exc}")

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Backend 3 — Tiny-ImageNet  (public fallback, no auth)
# ─────────────────────────────────────────────────────────────────────────────


def _download_tiny_imagenet(
    cache_dir: Path,
    max_images: int,
    hf_cache_dir: str | None,
) -> Path:
    """Download Tiny-ImageNet and save it in ImageFolder layout.

    Images are sampled uniformly across all 200 classes so every class
    is represented even when ``max_images`` << 10 000.

    Args:
        cache_dir:    Local directory for downloaded images.
        max_images:   Maximum number of images (spread uniformly).
        hf_cache_dir: HuggingFace dataset cache directory.

    Returns:
        Path to ``cache_dir`` (the ImageFolder root).
    """
    try:
        import datasets as hf_datasets
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' package is required to download Tiny-ImageNet.\nInstall it with:  pip install datasets"
        ) from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / ".download_complete"

    existing = sorted(cache_dir.rglob("*.jpg"))
    if marker.exists() and len(existing) >= max_images:
        logger.info(
            f"[TINY-IMAGENET] Using cached images in {cache_dir} ({len(existing)} available, {max_images} requested)."
        )
        return cache_dir

    # ── Invalidate stale cache ────────────────────────────────────────────────
    if cache_dir.exists():
        subdirs = [d for d in cache_dir.iterdir() if d.is_dir()]
        needs_rebuild = any(d.name.isdigit() and not d.name.startswith("0") and int(d.name) > 9 for d in subdirs)
        if needs_rebuild:
            import shutil

            logger.warning("[TINY-IMAGENET] Stale cache detected. Rebuilding.")
            shutil.rmtree(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        f"[TINY-IMAGENET] Downloading up to {max_images} images "
        f"from '{_TINY_IMAGENET_HF_REPO}' with uniform class sampling..."
    )

    hf_split = hf_datasets.load_dataset(
        _TINY_IMAGENET_HF_REPO,
        split=_TINY_IMAGENET_SPLIT,
        cache_dir=hf_cache_dir,
        trust_remote_code=False,
    )

    n_classes = len(hf_split.features["label"].names)
    pad_width = len(str(n_classes - 1))

    logger.info("[TINY-IMAGENET] Building per-class index lists...")
    class_indices: dict[int, list[int]] = {i: [] for i in range(n_classes)}
    for idx in range(len(hf_split)):
        class_indices[hf_split[idx]["label"]].append(idx)

    images_per_class = max(1, max_images // n_classes)
    remainder = max_images - images_per_class * n_classes
    logger.info(
        f"[TINY-IMAGENET] Sampling {images_per_class} img/class "
        f"(+1 for {remainder} classes) across {n_classes} classes."
    )

    total_saved = 0
    for class_idx in range(n_classes):
        n_this = images_per_class + (1 if class_idx < remainder else 0)
        label_dir = cache_dir / str(class_idx).zfill(pad_width)
        label_dir.mkdir(parents=True, exist_ok=True)
        for rank, ds_idx in enumerate(class_indices[class_idx][:n_this]):
            img_path = label_dir / f"{rank:06d}.jpg"
            if not img_path.exists():
                hf_split[ds_idx]["image"].convert("RGB").save(img_path, format="JPEG", quality=95)
            total_saved += 1
        if (class_idx + 1) % 50 == 0 or class_idx == n_classes - 1:
            logger.info(f"[TINY-IMAGENET] Processed {class_idx + 1}/{n_classes} classes ({total_saved} images).")

    marker.touch()
    logger.info(f"[TINY-IMAGENET] Download complete → {cache_dir} ({total_saved} images, {n_classes} classes).")
    return cache_dir


def _build_tiny_imagenet_loader(
    transform: transforms.Compose,
    batch_size: int,
    workers: int,
    max_samples: int | None,
    hf_cache_dir: str | None,
    tiny_imagenet_cache_dir: Path,
) -> torch.utils.data.DataLoader:
    """Build a DataLoader from the Tiny-ImageNet public fallback.

    Args:
        transform:               Preprocessing transform.
        batch_size:              Images per batch.
        workers:                 DataLoader worker processes.
        max_samples:             Maximum number of images.
        hf_cache_dir:            HuggingFace dataset cache directory.
        tiny_imagenet_cache_dir: Local cache directory for Tiny-ImageNet.

    Returns:
        A configured :class:`torch.utils.data.DataLoader`.
    """
    logger.warning(
        "[IMAGENET] Falling back to Tiny-ImageNet "
        "(200 classes, 64×64 images). "
        "Accuracy values are valid for relative model comparisons only.\n"
        "To use real ImageNet-1k, either:\n"
        "  - Set LOCAL_DATA_CACHE=/path/to/data (must contain Imagenet/val/)\n"
        "  - Pass --eval_data_path /path/to/imagenet/val\n"
        "  - Run 'huggingface-cli login' and accept imagenet-1k terms at\n"
        "    https://huggingface.co/datasets/imagenet-1k"
    )
    n_needed = max_samples or 10_000
    data_path = _download_tiny_imagenet(
        cache_dir=tiny_imagenet_cache_dir,
        max_images=n_needed,
        hf_cache_dir=hf_cache_dir,
    )
    dataset = torchvision.datasets.ImageFolder(str(data_path), transform)
    if max_samples is not None and max_samples < len(dataset):
        dataset = torch.utils.data.Subset(dataset, range(max_samples))

    logger.info(f"[IMAGENET] Tiny-ImageNet backend: {data_path} — {len(dataset)} samples, batch_size={batch_size}")
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tiny-ImageNet → ImageNet-1k label remapping
# ─────────────────────────────────────────────────────────────────────────────

_TINY_TO_IMAGENET1K_CACHE: dict[int, int] | None = None


def get_tiny_imagenet_mapping(
    hf_cache_dir: str | None = None,
) -> dict[int, int]:
    """Return the cached Tiny-ImageNet → ImageNet-1k label mapping.

    Built lazily on first call.

    Args:
        hf_cache_dir: HuggingFace dataset cache directory.

    Returns:
        Dict mapping Tiny-ImageNet indices (0-199) to ImageNet-1k
        indices (0-999).
    """
    global _TINY_TO_IMAGENET1K_CACHE
    if _TINY_TO_IMAGENET1K_CACHE is None:
        _TINY_TO_IMAGENET1K_CACHE = _build_tiny_imagenet_to_imagenet1k_mapping(hf_cache_dir=hf_cache_dir)
    return _TINY_TO_IMAGENET1K_CACHE


def remap_tiny_imagenet_labels(
    labels: np.ndarray,
    hf_cache_dir: str | None = None,
) -> np.ndarray:
    """Remap Tiny-ImageNet labels (0-199) to ImageNet-1k indices (0-999).

    Args:
        labels:       Array of Tiny-ImageNet class indices, shape ``(B,)``.
        hf_cache_dir: HuggingFace cache dir.

    Returns:
        Array of ImageNet-1k class indices, shape ``(B,)``.
    """
    mapping = get_tiny_imagenet_mapping(hf_cache_dir=hf_cache_dir)
    if not mapping:
        return labels
    return np.array(
        [mapping.get(int(lbl), int(lbl)) for lbl in labels],
        dtype=np.int64,
    )


def _build_tiny_imagenet_to_imagenet1k_mapping(
    hf_cache_dir: str | None = None,
) -> dict[int, int]:
    """Build the Tiny-ImageNet → ImageNet-1k mapping from wnids.

    Args:
        hf_cache_dir: HuggingFace dataset cache directory.

    Returns:
        Mapping dict or empty dict on failure.
    """
    try:
        import datasets as hf_datasets
    except ImportError:
        logger.warning("[IMAGENET] 'datasets' not available. Cannot build Tiny-ImageNet label mapping.")
        return {}

    try:
        hf_dataset = hf_datasets.load_dataset(
            _TINY_IMAGENET_HF_REPO,
            split=_TINY_IMAGENET_SPLIT,
            cache_dir=hf_cache_dir,
            trust_remote_code=False,
        )
        tiny_classes: list[str] = hf_dataset.features["label"].names
        logger.info(f"[IMAGENET] Tiny-ImageNet class names: {len(tiny_classes)} classes.")
    except Exception as exc:
        logger.warning(f"[IMAGENET] Could not load Tiny-ImageNet features: {exc}. Label mapping will not be applied.")
        return {}

    wnid_to_idx = _load_imagenet1k_wnid_mapping()
    if not wnid_to_idx:
        logger.warning("[IMAGENET] Could not load ImageNet-1k class index. Label mapping will not be applied.")
        return {}

    mapping: dict[int, int] = {}
    missing: list[str] = []
    for tiny_idx, wnid in enumerate(tiny_classes):
        if wnid in wnid_to_idx:
            mapping[tiny_idx] = wnid_to_idx[wnid]
        else:
            missing.append(wnid)
            mapping[tiny_idx] = tiny_idx

    if missing:
        logger.warning(
            f"[IMAGENET] {len(missing)} wnids not found in ImageNet-1k: "
            f"{missing[:5]}{'...' if len(missing) > 5 else ''}"
        )
    logger.info(
        f"[IMAGENET] Mapping built: {len(mapping)} classes "
        f"({len(mapping) - len(missing)} mapped, {len(missing)} unmapped)."
    )
    return mapping


def _load_imagenet1k_wnid_mapping() -> dict[str, int]:
    """Load the ImageNet-1k wnid → class index mapping.

    Tries timm first, then TensorFlow GCS JSON as fallback.

    Returns:
        Dict mapping wnid strings to ImageNet-1k indices.
    """
    try:
        import timm.data

        imagenet_info = timm.data.ImageNetInfo()
        wnid_to_idx = {wnid: idx for idx, wnid in imagenet_info.index_to_synset().items()}
        if wnid_to_idx:
            return wnid_to_idx
    except Exception as exc:
        logger.debug(f"[IMAGENET] timm ImageNetInfo not available: {exc}")

    try:
        import json
        import urllib.request

        url = "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json"
        logger.info("[IMAGENET] Fetching ImageNet-1k class index from GCS...")
        with urllib.request.urlopen(url, timeout=15) as resp:
            class_index: dict[str, list[str]] = json.load(resp)
        return {v[0]: int(k) for k, v in class_index.items()}
    except Exception as exc:
        logger.warning(f"[IMAGENET] Could not fetch GCS class index: {exc}")

    return {}


# ─────────────────────────────────────────────────────────────────────────────
# Public factory  (mirrors load_loader from the BFP tutorial)
# ─────────────────────────────────────────────────────────────────────────────


def load_loader(
    model_name: str,
    data_dir: str | None,
    batch_size: int,
    workers: int,
    max_samples: int | None = None,
    model_path: str | None = None,
    hf_cache_dir: str | None = None,
    hf_split: str = "validation",
    tiny_imagenet_cache_dir: str | Path | None = None,
) -> tuple[torch.utils.data.DataLoader, bool]:
    """Build an ImageNet DataLoader — mirrors ``load_loader`` from the BFP tutorial.

    Data source priority:

    1. **Local folder** — ``data_dir`` if provided and existing, or
       ``$LOCAL_DATA_CACHE/Imagenet/val`` if the env var is set
       (same convention as the BFP tutorial).
    2. **HuggingFace imagenet-1k** — automatic when authenticated
       (``HF_TOKEN`` env var or ``huggingface-cli login``).
    3. **Tiny-ImageNet** — public fallback, no auth required.

    Args:
        model_name:              timm model name for the preprocessing pipeline.
        data_dir:                Explicit path to an ImageFolder-layout directory.
                                 When ``None``, ``LOCAL_DATA_CACHE`` and
                                 HuggingFace backends are tried automatically.
        batch_size:              Number of images per batch.
        workers:                 DataLoader worker processes.
        max_samples:             Maximum number of images. ``None`` = all.
        model_path:              Optional path to the ONNX model used to read
                                 the exact input spatial size. When ``None``,
                                 the size is inferred from the timm config.
        hf_cache_dir:            HuggingFace dataset cache directory.
        hf_split:                HuggingFace dataset split
                                 (default: ``"validation"``).
        tiny_imagenet_cache_dir: Local cache for Tiny-ImageNet images.

    Returns:
        A tuple ``(loader, using_tiny_imagenet)`` where
        ``using_tiny_imagenet`` is ``True`` when the Tiny-ImageNet
        fallback is active (labels must be remapped before accuracy
        computation).

    Examples:
        Mirrors the BFP tutorial pattern — use ``LOCAL_DATA_CACHE``::

            # export LOCAL_DATA_CACHE=/data
            # → expects /data/Imagenet/val/
            loader, tiny = load_loader("resnet34", data_dir=None,
                                       batch_size=32, workers=4)

        Explicit local path::

            loader, tiny = load_loader("resnet34",
                                       data_dir="/data/imagenet/val",
                                       batch_size=32, workers=4)

        Fully automatic (HuggingFace → Tiny-ImageNet)::

            loader, tiny = load_loader("resnet34", data_dir=None,
                                       batch_size=32, workers=4,
                                       max_samples=500)
    """
    # ── Resolve spatial size ──────────────────────────────────────────────────
    target_size: int | None = None
    if model_path is not None:
        target_size = _get_onnx_input_size(model_path)
        logger.info(f"[IMAGENET] ONNX input size: {target_size}×{target_size} (from '{Path(model_path).name}')")

    transform = _build_timm_transform(model_name, target_size)

    # ── Backend 1a: explicit data_dir ─────────────────────────────────────────
    if data_dir is not None:
        return (
            _build_local_loader(data_dir, transform, batch_size, workers, max_samples),
            False,
        )

    # ── Backend 1b: LOCAL_DATA_CACHE convention (matches BFP tutorial) ────────
    # Supports both:
    #   $LOCAL_DATA_CACHE/Imagenet/val   (BFP tutorial convention)
    #   $LOCAL_DATA_CACHE/imagenet/val   (lowercase)
    #   $LOCAL_DATA_CACHE/val            (direct, when pointing to imagenet root)
    local_cache = os.environ.get("LOCAL_DATA_CACHE")
    if local_cache:
        candidates = [
            Path(local_cache) / "Imagenet" / "val",
            Path(local_cache) / "imagenet" / "val",
            Path(local_cache) / "val",
            Path(local_cache),  # data_dir IS the val folder directly
        ]
        for candidate in candidates:
            if candidate.is_dir() and any(candidate.iterdir()):
                logger.info(f"[IMAGENET] Using LOCAL_DATA_CACHE: {candidate}")
                return (
                    _build_local_loader(str(candidate), transform, batch_size, workers, max_samples),
                    False,
                )
        logger.warning(
            f"[IMAGENET] LOCAL_DATA_CACHE='{local_cache}' set but no "
            f"valid ImageNet folder found. Trying other backends."
        )

    # ── Backend 2: HuggingFace imagenet-1k (requires auth) ────────────────────
    hf_loader = _try_build_hf_imagenet1k_loader(
        transform=transform,
        batch_size=batch_size,
        workers=workers,
        max_samples=max_samples,
        hf_cache_dir=hf_cache_dir,
        split=hf_split,
    )
    if hf_loader is not None:
        return hf_loader, False

    # ── Backend 3: Tiny-ImageNet (public fallback, no auth required) ──────────
    tiny_cache = Path(tiny_imagenet_cache_dir or _DEFAULT_TINY_IMAGENET_CACHE)
    tiny_loader = _build_tiny_imagenet_loader(
        transform=transform,
        batch_size=batch_size,
        workers=workers,
        max_samples=max_samples,
        hf_cache_dir=hf_cache_dir,
        tiny_imagenet_cache_dir=tiny_cache,
    )
    return tiny_loader, True
