"""SAM 3D Body wrapper: lazy estimator singleton, job execution, GLB export.

Upstream imports are limited to ``sam_3d_body`` and ``tools.*`` (the cloned
repo root is on PYTHONPATH). ``notebook.utils`` / ``tools.vis_utils`` /
``pyrender`` must never be imported here — they require EGL, which is not
available in the container.
"""
from __future__ import annotations

import math
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
import trimesh

from sam3d_common import imagestore
from sam3d_common.config import get_settings
from sam3d_common.errors import ApiError
from sam3d_common.gpu_lock import gpu_lock
from sam3d_common.storage import ResultStorage

_build_lock = threading.Lock()
_estimator: Any | None = None


def _checkpoint_dir() -> Path:
    return Path(os.environ.get("BODY_CHECKPOINT_DIR", "/models/body/sam-3d-body-dinov3"))


def _build_estimator() -> Any:
    # Heavy imports are deferred so that importing this module (e.g. for
    # /healthz) never pulls torch/detectron2 into the request path.
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
    from tools.build_detector import HumanDetector
    from tools.build_fov_estimator import FOVEstimator

    ckpt_dir = _checkpoint_dir()
    model, model_cfg = load_sam_3d_body(
        str(ckpt_dir / "model.ckpt"),
        device="cuda",
        mhr_path=str(ckpt_dir / "assets" / "mhr_model.pt"),
    )
    detector = HumanDetector(name=os.environ.get("BODY_DETECTOR", "vitdet"), device="cuda")
    fov_estimator = FOVEstimator(name="moge2", device="cuda")
    # No segmentor: mask-conditioned inference is not used by this service.
    return SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=detector,
        fov_estimator=fov_estimator,
    )


def get_estimator() -> Any:
    """Build the estimator once (thread-safe) and return the singleton."""
    global _estimator
    if _estimator is None:
        with _build_lock:
            if _estimator is None:
                _estimator = _build_estimator()
    return _estimator


def is_loaded() -> bool:
    return _estimator is not None


def _detect_people_scored(
    estimator: Any, image: np.ndarray, max_people: int
) -> np.ndarray | None:
    """Run the detectron2 person detector directly, keeping scores.

    Upstream ``tools.build_detector.run_detectron2_vitdet`` lexsorts the
    filtered boxes by coordinates and discards ``det_instances.scores``, so
    truncating estimator outputs would keep the LEFTMOST people. To honor
    §4.4 ("up to max_people, by detector score") this replicates that
    detection with the same model, threshold, and person class, but sorts by
    score descending and caps at ``max_people`` BEFORE the batched person
    forward (which also bounds VRAM on crowd scenes). Returns (N, 4) xyxy
    boxes, or ``None`` when the configured detector is not the detectron2
    vitdet one (caller then falls back to the estimator's internal detector).
    Raises the §4.4 not-found error when no person clears the threshold.
    """
    det_model = getattr(getattr(estimator, "human_detector", None), "detector", None)
    if det_model is None or os.environ.get("BODY_DETECTOR", "vitdet") != "vitdet":
        return None

    import detectron2.data.transforms as T
    import torch

    height, width = int(image.shape[0]), int(image.shape[1])
    # Preprocessing identical to upstream run_detectron2_vitdet (IMAGE_SIZE=1024).
    aug = T.ResizeShortestEdge(short_edge_length=1024, max_size=1024)
    tensor = torch.as_tensor(
        aug(T.AugInput(image)).apply_image(image).astype("float32").transpose(2, 0, 1)
    )
    with torch.no_grad():
        det_out = det_model([{"image": tensor, "height": height, "width": width}])
    instances = det_out[0]["instances"]
    # det_cat_id=0 (person) and bbox_thr=0.5, matching the process_one_image call.
    valid = (instances.pred_classes == 0) & (instances.scores > 0.5)
    boxes = instances.pred_boxes.tensor[valid].cpu().numpy()
    scores = instances.scores[valid].cpu().numpy()
    if boxes.shape[0] == 0:
        raise ApiError(404, "not_found", "no person detected in the image")
    order = np.argsort(scores)[::-1][:max_people]
    return boxes[order].astype(np.float32)


def _select_people(
    outputs: list[dict],
    *,
    point: dict | None,
    bbox_given: bool,
    max_people: int,
) -> list[dict]:
    """Apply the §4.4 selection semantics to the estimator outputs."""
    if not outputs:
        raise ApiError(404, "not_found", "no person detected in the image")
    if bbox_given:
        # Detector was skipped; outputs correspond to the caller's bbox as-is.
        return list(outputs)
    if point is not None:
        px, py = float(point["x"]), float(point["y"])
        best: dict | None = None
        best_area = math.inf
        for out in outputs:
            x1, y1, x2, y2 = (
                float(v) for v in np.asarray(out["bbox"], dtype=np.float64).reshape(-1)[:4]
            )
            if x1 <= px <= x2 and y1 <= py <= y2:
                area = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
                if area < best_area:
                    best, best_area = out, area
        if best is None:
            raise ApiError(404, "not_found", "no person at point")
        return [best]
    # Upstream's detector wrapper orders outputs by box coordinates (left to
    # right), NOT by score — run_human_job therefore pre-detects with scores
    # kept and caps the boxes before inference (§4.4 "by detector score").
    # This slice only guards the non-vitdet fallback, where the estimator's
    # internal detector ran uncapped.
    return list(outputs[:max_people])


def _person_meshes(people: list[dict], faces: np.ndarray) -> list[trimesh.Trimesh]:
    """Camera-frame vertices -> y-up meshes (GLB / three.js convention)."""
    faces_arr = np.asarray(faces)
    rot = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
    meshes: list[trimesh.Trimesh] = []
    for person in people:
        vertices = np.asarray(person["pred_vertices"], dtype=np.float64) + np.asarray(
            person["pred_cam_t"], dtype=np.float64
        ).reshape(1, 3)
        # process=False keeps the constant MHR topology untouched.
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces_arr, process=False)
        mesh.apply_transform(rot)
        meshes.append(mesh)
    return meshes


def run_human_job(job_id: str, request: dict, set_stage: Callable[[str], None]) -> dict:
    """Execute one human3d job; returns the §4.5 ``result`` dict."""
    options = request.get("options") or {}
    point = options.get("point")
    bbox = options.get("bbox")
    inference_type = options.get("inference_type") or "full"
    max_people = int(options.get("max_people") or 4)

    image = imagestore.load_image_rgb(request["image_id"])  # ndarray input MUST be RGB
    height, width = int(image.shape[0]), int(image.shape[1])

    set_stage("loading_model")
    estimator = get_estimator()

    bboxes: np.ndarray | None = None
    if bbox is not None:
        bboxes = np.asarray([bbox], dtype=np.float32)

    set_stage("reconstructing")
    with gpu_lock():
        if bboxes is None and point is None:
            # §4.4 "neither point nor bbox": detect with scores retained so
            # the max_people cap keeps the highest-scoring people (upstream's
            # wrapper would return coordinate-ordered boxes without scores).
            bboxes = _detect_people_scored(estimator, image, max_people)
        outputs = estimator.process_one_image(
            image, bboxes=bboxes, bbox_thr=0.5, inference_type=inference_type
        )

    people = _select_people(
        list(outputs), point=point, bbox_given=bbox is not None, max_people=max_people
    )

    set_stage("exporting")
    settings = get_settings()
    storage = ResultStorage(settings)
    people_json: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="humjob-") as tmp:
        tmp_dir = Path(tmp)
        meshes = _person_meshes(people, estimator.faces)
        for index, (person, mesh) in enumerate(zip(people, meshes)):
            glb_path = tmp_dir / f"person_{index}.glb"
            mesh.export(str(glb_path))
            url, nbytes = storage.put_file(glb_path, f"{job_id}/person_{index}.glb")
            people_json.append(
                {
                    "index": index,
                    "bbox": [
                        float(v)
                        for v in np.asarray(person["bbox"], dtype=np.float64).reshape(-1)[:4]
                    ],
                    "focal_length_px": float(
                        np.asarray(person["focal_length"], dtype=np.float64).reshape(-1)[0]
                    ),
                    "cam_t": [
                        float(v)
                        for v in np.asarray(person["pred_cam_t"], dtype=np.float64).reshape(-1)[:3]
                    ],
                    "assets": [{"kind": "glb", "url": url, "bytes": nbytes}],
                }
            )
        scene_path = tmp_dir / "scene.glb"
        trimesh.Scene(meshes).export(str(scene_path))
        set_stage("uploading")
        scene_url, scene_bytes = storage.put_file(scene_path, f"{job_id}/scene.glb")

    return {
        "assets": [{"kind": "scene_glb", "url": scene_url, "bytes": scene_bytes}],
        "people": people_json,
        "image": {"width": width, "height": height},
    }
