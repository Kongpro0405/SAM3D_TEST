"""SAM 2 click-to-mask segmentation service (synchronous, cached embeddings).

Wraps ``SAM2ImagePredictor`` exactly as the official notebook does:
``build_sam2`` with the hydra RESOURCE config name (not a file path), bf16
autocast on CUDA, TF32 on Ampere+, score-descending sort via
``np.argsort(scores)[::-1]``, and iterative refinement by feeding a previous
mask's 256x256 low-res logits back as ``mask_input``.

``set_image`` (the image encoder) is the expensive step, so computed
embeddings are kept in an OrderedDict LRU keyed by ``image_id`` and sized by
``SEGMENT_CACHE_SIZE``. The predictor holds mutable per-image state and
FastAPI runs sync endpoints in a threadpool, so all predictor access is
serialized with a ``threading.Lock``.
"""
from __future__ import annotations

import base64
import io
import os
import threading
from collections import OrderedDict
from typing import Any

import numpy as np

from sam3d_common import imagestore
from sam3d_common.config import get_settings
from sam3d_common.errors import ApiError
from sam3d_common.gpu_lock import gpu_lock

_DEFAULT_CHECKPOINT = "/models/sam2/sam2.1_hiera_large.pt"
# Hydra resource name inside the installed sam2 package — NOT a filesystem path.
_SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"

_service_lock = threading.Lock()
_service: "Sam2Service | None" = None


def _mask_bbox(mask: np.ndarray) -> list[int]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _mask_png_base64(mask: np.ndarray) -> str:
    from PIL import Image

    img = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Sam2Service:
    def __init__(
        self,
        checkpoint_path: str | None = None,
        cache_size: int | None = None,
    ) -> None:
        settings = get_settings()
        self._checkpoint = checkpoint_path or os.environ.get(
            "SAM2_CHECKPOINT", _DEFAULT_CHECKPOINT
        )
        self._cache_size = max(
            1, cache_size if cache_size is not None else settings.segment_cache_size
        )
        self._lock = threading.Lock()
        self._predictor: Any = None
        # image_id -> (predictor._features, predictor._orig_hw)
        self._cache: OrderedDict[str, tuple[Any, list[Any]]] = OrderedDict()

    @property
    def loaded(self) -> bool:
        return self._predictor is not None

    def load(self) -> None:
        """Eagerly build the predictor (used by MODEL_PRELOAD)."""
        with self._lock:
            self._ensure_predictor()

    def _ensure_predictor(self) -> Any:
        if self._predictor is not None:
            return self._predictor

        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        model = build_sam2(_SAM2_CONFIG, self._checkpoint, device=device)
        self._predictor = SAM2ImagePredictor(model)
        return self._predictor

    def _set_image_cached(
        self, predictor: Any, image_id: str, image_rgb: np.ndarray
    ) -> None:
        cached = self._cache.get(image_id)
        if cached is not None:
            self._cache.move_to_end(image_id)
            features, orig_hw = cached
            # Restore the per-image predictor state captured after set_image.
            predictor._features = features
            predictor._orig_hw = list(orig_hw)
            predictor._is_image_set = True
            predictor._is_batch = False
            return
        predictor.set_image(image_rgb)
        self._cache[image_id] = (predictor._features, list(predictor._orig_hw))
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    @staticmethod
    def _parse_points(
        points: list[dict[str, Any]] | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not points:
            return None, None
        coords: list[list[float]] = []
        labels: list[int] = []
        for point in points:
            try:
                coords.append([float(point["x"]), float(point["y"])])
                label = int(point["label"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ApiError(
                    400, "invalid_input", "points must be objects with x, y, label"
                ) from exc
            if label not in (0, 1):
                raise ApiError(
                    400,
                    "invalid_input",
                    "point label must be 1 (foreground) or 0 (background)",
                )
            labels.append(label)
        return (
            np.asarray(coords, dtype=np.float32),
            np.asarray(labels, dtype=np.int32),
        )

    @staticmethod
    def _parse_box(box: Any) -> np.ndarray | None:
        if box is None:
            return None
        try:
            box_arr = np.asarray([float(v) for v in box], dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ApiError(400, "invalid_input", "box must be [x1, y1, x2, y2]") from exc
        if box_arr.shape != (4,):
            raise ApiError(400, "invalid_input", "box must be [x1, y1, x2, y2]")
        return box_arr

    @staticmethod
    def _load_prev_mask_logits(prev_mask_id: str) -> np.ndarray:
        logits = imagestore.load_mask_logits(prev_mask_id)
        if logits is None:
            raise ApiError(
                404, "not_found", f"no stored logits for mask: {prev_mask_id}"
            )
        logits = np.asarray(logits, dtype=np.float32)
        if logits.ndim == 3:  # tolerate (1, 256, 256) storage
            logits = logits[0]
        return logits[None, :, :]  # predict() wants 1xHxW

    def segment(
        self,
        image_id: str,
        *,
        points: list[dict[str, Any]] | None,
        box: Any,
        multimask: bool,
        prev_mask_id: str | None,
    ) -> dict[str, Any]:
        import torch

        image_rgb = imagestore.load_image_rgb(image_id)  # ApiError 404 if missing

        point_coords, point_labels = self._parse_points(points)
        box_arr = self._parse_box(box)
        if point_coords is None and box_arr is None:
            raise ApiError(
                400, "invalid_input", "at least one of points or box is required"
            )
        mask_input = (
            self._load_prev_mask_logits(prev_mask_id) if prev_mask_id else None
        )

        with self._lock:
            predictor = self._ensure_predictor()
            with gpu_lock():
                if torch.cuda.is_available():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        masks, scores, low_res = self._set_and_predict(
                            predictor,
                            image_id,
                            image_rgb,
                            point_coords,
                            point_labels,
                            box_arr,
                            mask_input,
                            multimask,
                        )
                else:
                    masks, scores, low_res = self._set_and_predict(
                        predictor,
                        image_id,
                        image_rgb,
                        point_coords,
                        point_labels,
                        box_arr,
                        mask_input,
                        multimask,
                    )

        # predict() does NOT sort by quality — argsort scores descending.
        order = np.argsort(scores)[::-1]
        results: list[dict[str, Any]] = []
        for idx in order:
            mask_bool = masks[idx].astype(bool)
            logits = np.ascontiguousarray(low_res[idx], dtype=np.float32)
            mask_id = imagestore.save_mask(mask_bool, logits)
            results.append(
                {
                    "mask_id": mask_id,
                    "score": float(scores[idx]),
                    "area_px": int(mask_bool.sum()),
                    "bbox": _mask_bbox(mask_bool),
                    "png_base64": _mask_png_base64(mask_bool),
                }
            )
        return {"image_id": image_id, "masks": results}

    def _set_and_predict(
        self,
        predictor: Any,
        image_id: str,
        image_rgb: np.ndarray,
        point_coords: np.ndarray | None,
        point_labels: np.ndarray | None,
        box_arr: np.ndarray | None,
        mask_input: np.ndarray | None,
        multimask: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._set_image_cached(predictor, image_id, image_rgb)
        masks, scores, low_res = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=box_arr,
            mask_input=mask_input,
            multimask_output=multimask,
        )
        return np.asarray(masks), np.asarray(scores), np.asarray(low_res)


def get_service() -> Sam2Service:
    global _service
    with _service_lock:
        if _service is None:
            _service = Sam2Service()
        return _service


def is_loaded() -> bool:
    return _service is not None and _service.loaded
