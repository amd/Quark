# Copyright(C) 2023-2026 Advanced Micro Devices Inc. All Rights Reserved.

"""Network export and calibration utilities for the embedded_quant contrib.

This module mirrors the pattern used in the BFP AdaQuant tutorial:

* :func:`export_timm_model_to_onnx` — export a timm model to ONNX.
* :class:`TimmCalibrationDataReader` — calibration data reader that
  sources images from a local folder, HuggingFace imagenet-1k, or
  Tiny-ImageNet (public fallback), in that priority order.

Data source priority for calibration
-------------------------------------
1. **Local folder** — ``calibration_image_folder`` if provided, or
   ``$LOCAL_DATA_CACHE/Imagenet/calib_<N>`` if the env var is set
   (same convention as the BFP tutorial).
2. **HuggingFace imagenet-1k train split** — when authenticated.
3. **Tiny-ImageNet** — public fallback, no auth required.
"""

from pathlib import Path

import numpy as np
import timm
import torch
from onnxruntime.quantization import CalibrationDataReader
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# ONNX export
# ─────────────────────────────────────────────────────────────────────────────


def export_timm_model_to_onnx(
    model_name: str,
    output_path: Path,
    image_dim: int = 224,
    batch_size: int = 1,
    opset_version: int = 18,
) -> tuple[str, tuple[int, ...]]:
    """Export a timm model to ONNX format.

    Args:
        model_name:     Name of the timm model to load and export.
        output_path:    Destination path for the exported ONNX file.
        image_dim:      Spatial dimension (H=W) of the input image.
        batch_size:     Batch size for the dummy input used during export.
        opset_version:  ONNX opset version.

    Returns:
        A tuple ``(input_name, input_shape)`` describing the model's
        ONNX input.
    """
    logger.info(f"[TIMM] Loading model '{model_name}' from timm.")
    model = timm.create_model(model_name, pretrained=True)
    model.eval()

    data_config = resolve_data_config({}, model=model)
    input_size = data_config.get("input_size", (3, image_dim, image_dim))
    input_shape = (batch_size, *input_size)

    dummy_input = torch.zeros(*input_shape)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"[TIMM] Exporting '{model_name}' to ONNX: {output_path}")
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=opset_version,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        dynamo=False,
    )

    logger.info(f"[TIMM] Export complete. Input shape: {input_shape}")
    return "input", input_shape


# ─────────────────────────────────────────────────────────────────────────────
# Calibration image sources
# ─────────────────────────────────────────────────────────────────────────────


def _get_local_calib_dir(max_items: int) -> Path | None:
    """Resolve a local calibration directory.

    Checks the following locations in order:
    1. ``$TIMM_CALIB_DATA`` env var (direct path, highest priority).
    2. ``$LOCAL_DATA_CACHE/Imagenet/calib_<N>`` (BFP tutorial convention).
    3. ``$LOCAL_DATA_CACHE/imagenet/val`` (use val as calib fallback).

    Args:
        max_items: Number of calibration images needed.

    Returns:
        Path to the calibration directory if it exists, else ``None``.
    """
    import os

    # ── Priority 1: TIMM_CALIB_DATA direct path ───────────────────────────────
    timm_calib = os.environ.get("TIMM_CALIB_DATA")
    if timm_calib:
        candidate = Path(timm_calib)
        if candidate.is_dir():
            logger.info(f"[TIMM] Using TIMM_CALIB_DATA: {candidate}")
            return candidate
        else:
            logger.warning(f"[TIMM] TIMM_CALIB_DATA='{timm_calib}' does not exist. Trying other sources.")

    # ── Priority 2: LOCAL_DATA_CACHE convention (BFP tutorial) ───────────────
    local_cache = os.environ.get("LOCAL_DATA_CACHE")
    if not local_cache:
        return None

    # Try standard calib sizes first
    for n in (max_items, 100, 500, 1000):
        for prefix in ("Imagenet", "imagenet"):
            candidate = Path(local_cache) / prefix / f"calib_{n}"
            if candidate.is_dir():
                logger.info(f"[TIMM] Using LOCAL_DATA_CACHE calib folder: {candidate}")
                return candidate

    # Fallback: use val folder as calibration source
    for prefix in ("Imagenet", "imagenet"):
        candidate = Path(local_cache) / prefix / "val"
        if candidate.is_dir():
            logger.info(f"[TIMM] Using val folder as calibration source: {candidate}")
            return candidate

    logger.warning(
        f"[TIMM] LOCAL_DATA_CACHE='{local_cache}' set but no "
        "calibration folder found. Trying HuggingFace and Tiny-ImageNet."
    )
    return None


def _get_hf_imagenet1k_calib_paths(
    max_items: int,
    hf_cache_dir: str | None = None,
) -> list[Path] | None:
    """Download calibration images from HuggingFace imagenet-1k train split.

    Requires HuggingFace authentication (``HF_TOKEN`` env var or
    ``huggingface-cli login``).

    Images are cached locally under ``/tmp/imagenet1k_calib_cache/``.

    Args:
        max_items:    Number of calibration images to download.
        hf_cache_dir: HuggingFace dataset cache directory.

    Returns:
        List of image paths or ``None`` if not accessible.
    """
    try:
        import datasets as hf_datasets
    except ImportError:
        return None

    cache_dir = Path("/tmp/imagenet1k_calib_cache")
    marker = cache_dir / f".download_complete_{max_items}"

    existing = sorted(cache_dir.rglob("*.jpg"))
    if marker.exists() and len(existing) >= max_items:
        logger.info(f"[TIMM] Using cached imagenet-1k calibration images: {len(existing)} available.")
        return existing[:max_items]

    for repo in ("imagenet-1k", "ILSVRC/imagenet-1k"):
        try:
            logger.info(f"[TIMM] Downloading {max_items} calibration images from HuggingFace '{repo}' train split...")
            hf_split = hf_datasets.load_dataset(
                repo,
                split="train",
                cache_dir=hf_cache_dir,
                trust_remote_code=False,
                streaming=True,
            )
            cache_dir.mkdir(parents=True, exist_ok=True)
            saved: list[Path] = []
            for idx, sample in enumerate(hf_split):
                if idx >= max_items:
                    break
                img = sample["image"].convert("RGB")
                label: int = sample["label"]
                label_dir = cache_dir / str(label)
                label_dir.mkdir(parents=True, exist_ok=True)
                img_path = label_dir / f"{idx:06d}.jpg"
                if not img_path.exists():
                    img.save(img_path, format="JPEG", quality=95)
                saved.append(img_path)
                if (idx + 1) % 100 == 0:
                    logger.info(f"[TIMM] Downloaded {idx + 1}/{max_items} calibration images...")

            marker.touch()
            logger.info(f"[TIMM] imagenet-1k calibration images ready: {len(saved)} images in {cache_dir}")
            return sorted(saved)

        except Exception as exc:
            logger.warning(f"[TIMM] Could not download calibration images from '{repo}': {exc}")

    return None


def _get_tiny_imagenet_calib_paths(
    max_items: int,
    cache_dir: Path | None = None,
    hf_cache_dir: str | None = None,
) -> list[Path]:
    """Download Tiny-ImageNet calibration images (public, no auth).

    Args:
        max_items:    Number of calibration images needed.
        cache_dir:    Local cache directory.
        hf_cache_dir: HuggingFace dataset cache directory.

    Returns:
        Sorted list of image paths. Empty list on failure.
    """
    try:
        import datasets as hf_datasets
    except ImportError:
        logger.warning(
            "[TIMM] 'datasets' not installed. Cannot download Tiny-ImageNet. Install with: pip install datasets"
        )
        return []

    cache_dir = cache_dir or Path("/tmp/tiny_imagenet_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / ".download_complete"

    existing = sorted(cache_dir.rglob("*.jpg"))
    if marker.exists() and len(existing) >= max_items:
        logger.info(f"[TIMM] Using cached Tiny-ImageNet images: {len(existing)} available, {max_items} requested.")
        return existing[:max_items]

    try:
        logger.info(f"[TIMM] Downloading up to {max_items} Tiny-ImageNet calibration images (public, no auth)...")
        hf_split = hf_datasets.load_dataset(
            "zh-plus/tiny-imagenet",
            split="valid",
            cache_dir=hf_cache_dir,
            trust_remote_code=False,
        )

        n_classes = len(hf_split.features["label"].names)
        pad_width = len(str(n_classes - 1))

        # Build per-class index lists for uniform sampling
        class_indices: dict[int, list[int]] = {i: [] for i in range(n_classes)}
        for idx in range(len(hf_split)):
            class_indices[hf_split[idx]["label"]].append(idx)

        images_per_class = max(1, max_items // n_classes)
        remainder = max_items - images_per_class * n_classes

        saved: list[Path] = []
        for class_idx in range(n_classes):
            n_this = images_per_class + (1 if class_idx < remainder else 0)
            label_dir = cache_dir / str(class_idx).zfill(pad_width)
            label_dir.mkdir(parents=True, exist_ok=True)
            for rank, ds_idx in enumerate(class_indices[class_idx][:n_this]):
                img_path = label_dir / f"{rank:06d}.jpg"
                if not img_path.exists():
                    hf_split[ds_idx]["image"].convert("RGB").save(img_path, format="JPEG", quality=95)
                saved.append(img_path)

        marker.touch()
        logger.info(f"[TIMM] Tiny-ImageNet calibration images ready: {len(saved)} images in {cache_dir}")
        return sorted(saved)

    except Exception as exc:
        logger.warning(f"[TIMM] Could not download Tiny-ImageNet: {exc}. Falling back to synthetic data.")
        return []


# ─────────────────────────────────────────────────────────────────────────────
# Calibration data reader
# ─────────────────────────────────────────────────────────────────────────────


class TimmCalibrationDataReader(CalibrationDataReader):
    """Calibration data reader for timm models.

    Mirrors the ``CalibrationDataReader`` pattern from the BFP tutorial,
    extended with automatic image sourcing.

    Image source priority:

    1. **Local folder** — ``calibration_image_folder`` if provided.
    2. **LOCAL_DATA_CACHE** — ``$LOCAL_DATA_CACHE/Imagenet/calib_<N>``
       if the environment variable is set (BFP tutorial convention).
    3. **HuggingFace imagenet-1k** — train split, requires auth.
    4. **Tiny-ImageNet** — public fallback, no auth required.
    5. **Synthetic** — random tensors (last resort).

    Args:
        model_name:               timm model name.
        input_name:               ONNX input tensor name.
        image_dim:                Spatial size override (H=W). ``None``
                                  resolves from timm config.
        calibration_image_folder: Explicit local image folder.
        max_items:                Number of calibration samples.
        use_real_images:          Download real images automatically when
                                  no local folder is found. Default: ``True``.
        tiny_imagenet_cache_dir:  Cache directory for Tiny-ImageNet.
        hf_cache_dir:             HuggingFace dataset cache directory.
    """

    _SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

    def __init__(
        self,
        model_name: str,
        input_name: str,
        image_dim: int | None = None,
        calibration_image_folder: str | None = None,
        max_items: int = 100,
        use_real_images: bool = True,
        tiny_imagenet_cache_dir: str | Path | None = None,
        hf_cache_dir: str | None = None,
    ) -> None:
        """Initialize a TimmCalibrationDataReader.

        Args:
            model_name: timm model name (e.g. ``"resnet34"``).
            input_name: ONNX input tensor name.
            image_dim:  Spatial resolution (H=W). ``None`` = from timm.
            calibration_image_folder: Local image folder. When ``None``,
                automatic sourcing is attempted in priority order.
            max_items:  Calibration samples to expose. Must be > 0.
            use_real_images: Try real images before synthetic fallback.
            tiny_imagenet_cache_dir: Cache for Tiny-ImageNet images.
            hf_cache_dir: HuggingFace cache directory.

        Raises:
            ValueError: If ``max_items <= 0``.
        """
        if max_items <= 0:
            raise ValueError("max_items must be greater than 0")

        self.input_name = input_name
        self.data_reader = self  # for callers accessing .data_reader.input_name
        self.max_items = max_items
        self.count = 0
        self._image_index = 0
        self._image_paths: list[Path] = []

        # ── Resolve timm transform ─────────────────────────────────────────────
        model = timm.create_model(model_name, pretrained=False)
        data_config = resolve_data_config({}, model=model)
        if image_dim is not None:
            data_config["input_size"] = (data_config["input_size"][0], image_dim, image_dim)
        self._transform = create_transform(**data_config)
        self._input_size: tuple[int, int, int] = data_config["input_size"]

        # ── Image source selection ─────────────────────────────────────────────
        source = "synthetic"

        if calibration_image_folder is not None:
            # Option 1: explicit local folder
            self._image_paths = self._load_local_images(calibration_image_folder, model_name)
            source = f"local folder ({calibration_image_folder})"

        elif use_real_images:
            # Option 2: LOCAL_DATA_CACHE (BFP tutorial convention)
            local_calib = _get_local_calib_dir(max_items)
            if local_calib is not None:
                self._image_paths = self._load_local_images(str(local_calib), model_name)
                source = f"LOCAL_DATA_CACHE ({local_calib})"

            if not self._image_paths:
                # Option 3: HuggingFace imagenet-1k
                hf_paths = _get_hf_imagenet1k_calib_paths(
                    max_items=max_items,
                    hf_cache_dir=hf_cache_dir,
                )
                if hf_paths:
                    self._image_paths = hf_paths
                    source = "HuggingFace imagenet-1k"

            if not self._image_paths:
                # Option 4: Tiny-ImageNet public fallback
                self._image_paths = _get_tiny_imagenet_calib_paths(
                    max_items=max_items,
                    cache_dir=Path(tiny_imagenet_cache_dir) if tiny_imagenet_cache_dir else None,
                    hf_cache_dir=hf_cache_dir,
                )
                if self._image_paths:
                    source = "Tiny-ImageNet (public fallback)"

        logger.info(
            f"[TIMM] TimmCalibrationDataReader: model='{model_name}', "
            f"input_size={self._input_size}, "
            f"source={source}, "
            f"images={len(self._image_paths)}, max_items={max_items}"
        )

    def _load_local_images(
        self,
        folder: str,
        model_name: str,
    ) -> list[Path]:
        """Load image paths from a local folder recursively.

        Args:
            folder:     Path to the image folder.
            model_name: timm model name (for logging).

        Returns:
            Sorted list of image paths. Empty list if none found.
        """
        paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in self._SUPPORTED_EXTENSIONS)
        if not paths:
            logger.warning(f"[TIMM] No images found in '{folder}'. Supported: {self._SUPPORTED_EXTENSIONS}")
        return paths

    def _load_image(self, path: Path) -> np.ndarray:
        """Load and preprocess a single image.

        Args:
            path: Image file path.

        Returns:
            Numpy array of shape ``(C, H, W)``.
        """
        from PIL import Image

        img = Image.open(path).convert("RGB")
        tensor = self._transform(img)
        return tensor.cpu().numpy()

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return the next calibration sample or ``None`` when exhausted.

        Returns:
            Dict ``{input_name: array}`` with shape ``(1, C, H, W)``,
            or ``None``.
        """
        if self.count >= self.max_items:
            return None

        if self._image_paths:
            path = self._image_paths[self._image_index % len(self._image_paths)]
            self._image_index += 1
            array = self._load_image(path)
        else:
            c, h, w = self._input_size
            array = np.random.randn(c, h, w).astype(np.float32)

        array = np.expand_dims(array, axis=0)  # (C,H,W) → (1,C,H,W)

        logger.debug(f"[TIMM] get_next() {self.count + 1}/{self.max_items}: shape={array.shape}, dtype={array.dtype}")
        self.count += 1
        return {self.input_name: array}

    def reset_iter(self) -> None:
        """Reset the reader to iterate again from the beginning."""
        self.count = 0
        self._image_index = 0
