"""Image and mask persistence under {DATA_DIR}/images and {DATA_DIR}/masks.

File layout (contract sections 4.1 / 4.2):
- images/{image_id}.png   RGB PNG
- images/{image_id}.json  {"width": W, "height": H}
- masks/{mask_id}.png     single-channel, 255 = object
- masks/{mask_id}.npy     256x256 float32 low-res logits (optional)
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import get_settings
from .errors import ApiError
from .ids import new_id

MAX_IMAGE_SIDE_PX = 8192
_ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


def _images_dir() -> Path:
    return get_settings().data_dir / "images"


def _masks_dir() -> Path:
    return get_settings().data_dir / "masks"


def save_image(file_bytes: bytes) -> dict:
    """Decode an upload (jpeg/png/webp), convert to RGB, persist PNG + sidecar.

    Returns ``{"image_id": ..., "width": ..., "height": ...}``.
    """
    try:
        image = Image.open(io.BytesIO(file_bytes))
        image.load()
    except Image.DecompressionBombError as exc:
        raise ApiError(413, "too_large", "image has too many pixels") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ApiError(400, "invalid_input", "could not decode image file") from exc

    if image.format not in _ALLOWED_FORMATS:
        raise ApiError(
            400,
            "invalid_input",
            f"unsupported image format {image.format or 'unknown'};"
            " expected jpeg, png or webp",
        )

    width, height = image.size
    if max(width, height) > MAX_IMAGE_SIDE_PX:
        raise ApiError(
            413,
            "too_large",
            f"image max side {max(width, height)} px exceeds {MAX_IMAGE_SIDE_PX} px",
        )

    rgb = image.convert("RGB")
    image_id = new_id("img")
    directory = _images_dir()
    directory.mkdir(parents=True, exist_ok=True)
    rgb.save(directory / f"{image_id}.png", format="PNG")
    (directory / f"{image_id}.json").write_text(
        json.dumps({"width": width, "height": height}), encoding="utf-8"
    )
    return {"image_id": image_id, "width": width, "height": height}


def load_image_rgb(image_id: str) -> np.ndarray:
    """Return the stored image as an HxWx3 uint8 array; 404 ApiError if missing."""
    path = _images_dir() / f"{image_id}.png"
    if not path.is_file():
        raise ApiError(404, "not_found", f"image {image_id} not found")
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def image_meta(image_id: str) -> dict:
    """Return the sidecar metadata ``{"width": W, "height": H}``; 404 if missing."""
    path = _images_dir() / f"{image_id}.json"
    if not path.is_file():
        raise ApiError(404, "not_found", f"image {image_id} not found")
    return json.loads(path.read_text(encoding="utf-8"))


def save_mask(mask_bool: np.ndarray, logits: np.ndarray | None) -> str:
    """Persist an HxW boolean mask (PNG, 255=object) + optional low-res logits."""
    mask_id = new_id("mask")
    directory = _masks_dir()
    directory.mkdir(parents=True, exist_ok=True)
    mask_u8 = (np.asarray(mask_bool).astype(bool).astype(np.uint8)) * 255
    Image.fromarray(mask_u8, mode="L").save(directory / f"{mask_id}.png", format="PNG")
    if logits is not None:
        np.save(directory / f"{mask_id}.npy", np.asarray(logits, dtype=np.float32))
    return mask_id


def load_mask_bool(mask_id: str) -> np.ndarray:
    """Return the stored mask as an HxW bool array; 404 ApiError if missing."""
    path = _masks_dir() / f"{mask_id}.png"
    if not path.is_file():
        raise ApiError(404, "not_found", f"mask {mask_id} not found")
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim == 3:
        array = array[..., -1]
    return array > 0


def load_mask_logits(mask_id: str) -> np.ndarray | None:
    """Return the stored 256x256 float32 logits, or None when not stored."""
    path = _masks_dir() / f"{mask_id}.npy"
    if not path.is_file():
        return None
    return np.load(path)


def decode_mask_png_base64(b64: str) -> np.ndarray:
    """Decode a base64 PNG into an HxW bool mask (nonzero = foreground).

    Multi-channel images use the last channel (alpha for RGBA), matching the
    upstream sam-3d-objects ``load_mask`` convention.
    """
    data = b64.strip()
    if data.startswith("data:"):
        _, _, data = data.partition(",")
    try:
        raw = base64.b64decode(data)
        with Image.open(io.BytesIO(raw)) as image:
            array = np.asarray(image)
    except Exception as exc:
        raise ApiError(
            400, "invalid_input", "mask_png_base64 is not a valid base64-encoded PNG"
        ) from exc
    if array.ndim == 3:
        array = array[..., -1]
    return array > 0
