"""objects-api FastAPI app: /v1/images*, /v1/objects/*, /healthz (port 8001)."""
from __future__ import annotations

import io
import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from sam3d_common import imagestore
from sam3d_common.auth import api_key_dependency
from sam3d_common.config import get_settings
from sam3d_common.errors import ApiError, install_error_handlers
from sam3d_common.jobstore import Job, JobStore
from sam3d_common.schemas import ObjectJobRequest, SegmentRequest
from sam3d_common.storage import ResultStorage

from . import jobs, objects_pipeline, sam2_service

logger = logging.getLogger("objects-api")

SERVICE_NAME = "objects"
MAX_IMAGE_SIDE = 8192
ALLOWED_UPLOAD_FORMATS = {"JPEG", "PNG", "WEBP"}


settings = get_settings()

_db_path = settings.data_dir / "jobs" / "jobs.sqlite3"
_db_path.parent.mkdir(parents=True, exist_ok=True)
store = JobStore(_db_path)
storage = ResultStorage(settings)


def _preload_models() -> None:
    try:
        logger.info("preloading SAM 2 predictor ...")
        sam2_service.get_service().load()
        logger.info("preloading SAM 3D Objects pipeline ...")
        objects_pipeline.get_pipeline()
        logger.info("model preload complete")
    except Exception:  # noqa: BLE001 - keep serving; jobs retry lazily
        logger.exception("model preload failed (will retry lazily on first use)")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    failed = store.fail_running(
        jobs.JOB_KIND, {"code": "internal", "message": "server restarted"}
    )
    if failed:
        logger.warning("marked %d stale running job(s) as failed", failed)
    app.state.worker = jobs.start_worker(store, storage)
    if settings.model_preload:
        threading.Thread(target=_preload_models, name="model-preload", daemon=True).start()
    yield


app = FastAPI(title="sam3d objects-api", lifespan=lifespan)
install_error_handlers(app)

_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.post("/v1/images", status_code=201, dependencies=[Depends(api_key_dependency)])
async def upload_image(file: UploadFile = File(...)) -> dict[str, Any]:
    from PIL import Image

    raw = await file.read()
    if not raw:
        raise ApiError(400, "invalid_input", "empty upload")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            fmt = (im.format or "").upper()
            width, height = im.size
    except ApiError:
        raise
    except Image.DecompressionBombError as exc:
        raise ApiError(
            413, "too_large", f"image exceeds the {MAX_IMAGE_SIDE}px max-side limit"
        ) from exc
    except Exception as exc:
        raise ApiError(400, "invalid_input", "could not decode image file") from exc
    if fmt not in ALLOWED_UPLOAD_FORMATS:
        raise ApiError(
            400,
            "invalid_input",
            f"unsupported image format: {fmt or 'unknown'} (expected jpeg/png/webp)",
        )
    if max(width, height) > MAX_IMAGE_SIDE:
        raise ApiError(
            413,
            "too_large",
            f"image max side {max(width, height)}px exceeds limit of {MAX_IMAGE_SIDE}px",
        )
    return imagestore.save_image(raw)


# Sync def on purpose: FastAPI runs it in a threadpool; the SAM 2 service
# serializes predictor access internally and holds gpu_lock only briefly.
@app.post(
    "/v1/images/{image_id}/segment", dependencies=[Depends(api_key_dependency)]
)
def segment_image(image_id: str, req: SegmentRequest) -> dict[str, Any]:
    body = req.model_dump()
    multimask = body.get("multimask")
    return sam2_service.get_service().segment(
        image_id,
        points=body.get("points") or [],
        box=body.get("box"),
        multimask=True if multimask is None else bool(multimask),
        prev_mask_id=body.get("prev_mask_id"),
    )


def _resolve_job_options(options: dict[str, Any]) -> dict[str, Any]:
    resolved = jobs.resolve_options(options)
    if not 64 <= resolved["texture_size"] <= 4096:
        raise ApiError(400, "invalid_input", "texture_size must be between 64 and 4096")
    if not 0.0 <= resolved["simplify"] < 1.0:
        raise ApiError(400, "invalid_input", "simplify must be in [0, 1)")
    return resolved


@app.post(
    "/v1/objects/jobs", status_code=202, dependencies=[Depends(api_key_dependency)]
)
def create_object_job(req: ObjectJobRequest) -> dict[str, Any]:
    body = req.model_dump()
    image_id = body.get("image_id")
    if not image_id:
        raise ApiError(400, "invalid_input", "image_id is required")
    meta = imagestore.image_meta(image_id)  # may itself raise 404
    if not meta:
        raise ApiError(404, "not_found", f"image not found: {image_id}")
    width, height = int(meta["width"]), int(meta["height"])

    mask_id = body.get("mask_id")
    mask_b64 = body.get("mask_png_base64")
    if bool(mask_id) == bool(mask_b64):
        raise ApiError(
            400, "invalid_input", "provide exactly one of mask_id or mask_png_base64"
        )
    if mask_b64:
        try:
            mask_bool = imagestore.decode_mask_png_base64(mask_b64)
        except ApiError:
            raise
        except Exception as exc:
            raise ApiError(
                400, "invalid_input", "mask_png_base64 is not a valid base64-encoded PNG"
            ) from exc
        mask_id = imagestore.save_mask(mask_bool, None)
    else:
        mask_bool = imagestore.load_mask_bool(mask_id)  # ApiError 404 if missing
    if tuple(mask_bool.shape[:2]) != (height, width):
        raise ApiError(
            400,
            "invalid_input",
            f"mask size {mask_bool.shape[1]}x{mask_bool.shape[0]} does not match "
            f"image size {width}x{height}",
        )

    try:
        options = _resolve_job_options(body.get("options") or {})
    except ApiError:
        raise
    except (TypeError, ValueError) as exc:
        raise ApiError(400, "invalid_input", f"invalid options: {exc}") from exc

    job = store.create(
        jobs.JOB_KIND,
        {"image_id": image_id, "mask_id": mask_id, "options": options},
        jobs.JOB_PREFIX,
    )
    return {"job_id": job.job_id, "status": job.status}


def _iso_utc(value: Any) -> Any:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(value)


def _job_response(job: Job) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "job_id": job.job_id,
        "kind": job.kind,
        "status": job.status,
        "created_at": _iso_utc(job.created_at),
    }
    if job.started_at is not None:
        resp["started_at"] = _iso_utc(job.started_at)
    if job.finished_at is not None:
        resp["finished_at"] = _iso_utc(job.finished_at)
    if job.status == "queued":
        position = store.queue_position(job.job_id)
        if position is not None:
            resp["queue_position"] = position
    if job.status == "running" and job.progress:
        resp["progress"] = job.progress
    if job.status == "failed" and job.error:
        resp["error"] = job.error
    if job.status == "succeeded" and job.result is not None:
        resp["result"] = job.result
    return resp


@app.get("/v1/objects/jobs/{job_id}", dependencies=[Depends(api_key_dependency)])
def get_object_job(job_id: str) -> dict[str, Any]:
    job = store.get(job_id)
    if job is None or job.kind != jobs.JOB_KIND:
        raise ApiError(404, "not_found", f"job not found: {job_id}")
    return _job_response(job)


def _gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"name": None, "vram_total_mb": None, "vram_used_mb": None}
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["name"] = torch.cuda.get_device_name(0)
            info["vram_total_mb"] = int(total_b / (1024 * 1024))
            info["vram_used_mb"] = int((total_b - free_b) / (1024 * 1024))
    except Exception:  # noqa: BLE001 - health must never fail on GPU probing
        pass
    return info


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    try:
        queue_depth = store.queue_depth(jobs.JOB_KIND)
    except Exception:  # noqa: BLE001 - health must never fail on a DB hiccup
        queue_depth = 0
    return {
        "status": "ok",
        "service": SERVICE_NAME,
        "model_loaded": sam2_service.is_loaded() and objects_pipeline.is_loaded(),
        "queue_depth": queue_depth,
        "gpu": _gpu_info(),
    }
