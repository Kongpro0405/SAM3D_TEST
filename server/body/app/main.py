"""FastAPI app for the SAM 3D Body service (body-api, port 8002).

Routes (contract §4.4-4.6):
  POST /v1/humans/jobs           -> 202 {"job_id", "status": "queued"}
  GET  /v1/humans/jobs/{job_id}  -> job snapshot
  GET  /healthz                  -> unauthenticated liveness/status
  GET  /v1/humans/healthz        -> same handler (path used by the TS client via nginx)
"""
from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from sam3d_common import imagestore
from sam3d_common.auth import api_key_dependency
from sam3d_common.config import get_settings
from sam3d_common.errors import ApiError, install_error_handlers
from sam3d_common.jobstore import JobStore
from sam3d_common.worker import JobWorker

from . import body_pipeline
from .jobs import JOB_KIND, JOB_PREFIX, handle_human_job

logger = logging.getLogger("body.main")

settings = get_settings()
_db_path = settings.data_dir / "jobs" / "jobs.sqlite3"
_db_path.parent.mkdir(parents=True, exist_ok=True)
store = JobStore(_db_path)


def _preload_models() -> None:
    try:
        body_pipeline.get_estimator()
        logger.info("model preload complete")
    except Exception:
        logger.exception("model preload failed; will retry lazily on first job")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    failed = store.fail_running(JOB_KIND, {"code": "internal", "message": "server restarted"})
    if failed:
        logger.warning("marked %d stale running job(s) as failed", failed)
    worker = JobWorker(store=store, kind=JOB_KIND, handler=handle_human_job)
    worker.start()
    app.state.worker = worker
    if settings.model_preload:
        # Load in a thread so /healthz responds during the multi-minute load.
        threading.Thread(target=_preload_models, name="model-preload", daemon=True).start()
    yield


app = FastAPI(title="sam3d-body", lifespan=lifespan)
install_error_handlers(app)

_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


class PointOption(BaseModel):
    x: float
    y: float


class HumanJobOptions(BaseModel):
    point: PointOption | None = None
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    inference_type: Literal["full", "body"] = "full"
    max_people: int = Field(default=4, ge=1)


class HumanJobRequest(BaseModel):
    image_id: str
    options: HumanJobOptions = Field(default_factory=HumanJobOptions)


def _ensure_image_exists(image_id: str) -> None:
    try:
        imagestore.image_meta(image_id)
    except ApiError:
        raise
    except Exception as exc:
        raise ApiError(404, "not_found", f"image {image_id} not found") from exc


def _iso(value: object) -> str | None:
    """Normalize a stored timestamp to ISO8601 UTC ('...Z')."""
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    return str(value)


def _queue_depth() -> int:
    try:
        return store.queue_depth(JOB_KIND)
    except Exception:  # /healthz must never fail on a DB hiccup
        return 0


def _gpu_info() -> dict:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            return {
                "name": props.name,
                "vram_total_mb": int(total_b // (1024 * 1024)),
                "vram_used_mb": int((total_b - free_b) // (1024 * 1024)),
            }
    except Exception:
        pass
    return {"name": None, "vram_total_mb": None, "vram_used_mb": None}


@app.post(
    "/v1/humans/jobs",
    status_code=202,
    dependencies=[Depends(api_key_dependency)],
)
def create_human_job(req: HumanJobRequest) -> dict:
    _ensure_image_exists(req.image_id)
    job = store.create(kind=JOB_KIND, request=req.model_dump(mode="json"), prefix=JOB_PREFIX)
    return {"job_id": job.job_id, "status": "queued"}


@app.get(
    "/v1/humans/jobs/{job_id}",
    dependencies=[Depends(api_key_dependency)],
)
def get_human_job(job_id: str) -> dict:
    job = store.get(job_id)
    if job is None or job.kind != JOB_KIND:
        raise ApiError(404, "not_found", f"job {job_id} not found")
    body: dict = {
        "job_id": job.job_id,
        "kind": job.kind,
        "status": job.status,
        "created_at": _iso(job.created_at),
    }
    started_at = _iso(job.started_at)
    if started_at:
        body["started_at"] = started_at
    finished_at = _iso(job.finished_at)
    if finished_at:
        body["finished_at"] = finished_at
    if job.status == "queued":
        position = store.queue_position(job_id)
        body["queue_position"] = position if position is not None else 0
    if job.status == "running" and job.progress:
        body["progress"] = job.progress
    if job.status == "failed" and job.error:
        body["error"] = job.error
    if job.status == "succeeded" and job.result is not None:
        body["result"] = job.result
    return body


# /v1/humans/healthz is the path the TS client uses for health("humans")
# (contract §9): nginx forwards /v1/humans/* to this service with the URI
# unchanged, so the same handler is registered at both paths. Both stay
# unauthenticated and off the GPU path (§4.6).
@app.get("/healthz")
@app.get("/v1/humans/healthz")
def healthz() -> dict:
    return {
        "status": "ok",
        "service": "body",
        "model_loaded": body_pipeline.is_loaded(),
        "queue_depth": _queue_depth(),
        "gpu": _gpu_info(),
    }
