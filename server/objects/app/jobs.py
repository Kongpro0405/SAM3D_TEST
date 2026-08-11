"""object3d job handler wiring for the shared JobWorker thread."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Callable

from sam3d_common import imagestore
from sam3d_common.errors import ApiError
from sam3d_common.gpu_lock import gpu_lock
from sam3d_common.jobstore import Job, JobStore
from sam3d_common.storage import ResultStorage
from sam3d_common.worker import JobWorker

from . import objects_pipeline

JOB_KIND = "object3d"
JOB_PREFIX = "objjob"

# Defaults per contract §4.3 (submit-time code stores resolved options, but
# the handler re-applies defaults so stored jobs are self-sufficient).
DEFAULT_OPTIONS: dict[str, Any] = {
    "seed": 42,
    "texture": True,
    "texture_size": 1024,
    "simplify": 0.95,
    "with_splat": False,
}


def resolve_options(options: dict[str, Any] | None) -> dict[str, Any]:
    options = options or {}
    resolved = dict(DEFAULT_OPTIONS)
    for key in resolved:
        value = options.get(key)
        if value is not None:
            resolved[key] = value
    resolved["seed"] = int(resolved["seed"])
    resolved["texture"] = bool(resolved["texture"])
    resolved["texture_size"] = int(resolved["texture_size"])
    resolved["simplify"] = float(resolved["simplify"])
    resolved["with_splat"] = bool(resolved["with_splat"])
    return resolved


def make_handler(
    storage: ResultStorage,
    on_claimed: Callable[[], None] | None = None,
) -> Callable[[Job, Callable[[str], None]], dict[str, Any]]:
    """Build the JobWorker handler: (job, set_stage) -> result dict."""

    def handle(job: Job, set_stage: Callable[[str], None]) -> dict[str, Any]:
        if on_claimed is not None:
            on_claimed()

        request = job.request or {}
        options = resolve_options(request.get("options"))

        set_stage("loading_inputs")
        image_rgb = imagestore.load_image_rgb(request["image_id"])
        mask_bool = imagestore.load_mask_bool(request["mask_id"])
        if tuple(mask_bool.shape[:2]) != tuple(image_rgb.shape[:2]):
            raise ApiError(400, "invalid_input", "mask size does not match image size")

        set_stage("loading_model")
        pipeline = objects_pipeline.get_pipeline()

        with tempfile.TemporaryDirectory(prefix="objjob-") as tmp:
            tmpdir = Path(tmp)
            glb_path = tmpdir / "model.glb"
            ply_path = tmpdir / "splat.ply"

            # GPU-heavy section: reconstruction AND export stay under the
            # cross-container lock (contract §6).
            with gpu_lock():
                set_stage("reconstructing")
                outputs = pipeline.run(
                    image_rgb,
                    mask_bool,
                    seed=options["seed"],
                    texture=options["texture"],
                    texture_size=options["texture_size"],
                    simplify=options["simplify"],
                )
                glb = outputs.get("glb")
                if glb is None:
                    raise ApiError(500, "job_failed", "pipeline did not produce a mesh")

                set_stage("exporting")
                glb.export(str(glb_path))
                if options["with_splat"]:
                    gs = outputs.get("gs")
                    if gs is None:
                        raise ApiError(
                            500, "job_failed", "pipeline did not produce a gaussian splat"
                        )
                    gs.save_ply(str(ply_path))
                pose = objects_pipeline.extract_pose(outputs)

            set_stage("uploading")
            url, size = storage.put_file(glb_path, f"{job.job_id}/model.glb")
            assets: list[dict[str, Any]] = [{"kind": "glb", "url": url, "bytes": size}]
            if options["with_splat"]:
                url, size = storage.put_file(ply_path, f"{job.job_id}/splat.ply")
                assets.append({"kind": "splat_ply", "url": url, "bytes": size})

        return {"assets": assets, "pose": pose, "seed": options["seed"]}

    return handle


def start_worker(
    store: JobStore,
    storage: ResultStorage,
    on_claimed: Callable[[], None] | None = None,
) -> JobWorker:
    worker = JobWorker(store, JOB_KIND, make_handler(storage, on_claimed))
    worker.start()
    return worker
