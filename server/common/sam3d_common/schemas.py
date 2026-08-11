"""Pydantic models mirroring every request/response in contract section 4.

Field names are the exact snake_case JSON keys from the contract. Optional
response fields default to None; services serialize with
``model_dump(exclude_none=True)`` so "only when ..." fields are omitted.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Constraints attached via Annotated so they survive `X | None` unions.
Box2D = Annotated[list[float], Field(min_length=4, max_length=4)]  # [x1,y1,x2,y2] px
IntBox2D = Annotated[list[int], Field(min_length=4, max_length=4)]
Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]
Quat4 = Annotated[list[float], Field(min_length=4, max_length=4)]  # xyzw

__all__ = [
    "ErrorDetail",
    "ErrorResponse",
    "ImageUploadResponse",
    "SegmentPoint",
    "SegmentRequest",
    "SegmentMask",
    "SegmentResponse",
    "ObjectJobOptions",
    "ObjectJobRequest",
    "PointXY",
    "HumanJobOptions",
    "HumanJobRequest",
    "JobCreatedResponse",
    "JobProgress",
    "AssetInfo",
    "ObjectPose",
    "Object3dResult",
    "PersonResult",
    "ImageInfo",
    "Human3dResult",
    "JobStatusResponse",
    "GpuInfo",
    "HealthResponse",
]


# ---------------------------------------------------------------- errors (§3)


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


# ------------------------------------------------------- POST /v1/images (§4.1)


class ImageUploadResponse(BaseModel):
    image_id: str
    width: int
    height: int


# ------------------------------- POST /v1/images/{image_id}/segment (§4.2)


class SegmentPoint(BaseModel):
    x: float
    y: float
    label: Literal[0, 1] = 1  # 1 = foreground, 0 = background


class SegmentRequest(BaseModel):
    points: list[SegmentPoint] | None = None
    box: Box2D | None = None
    multimask: bool = True
    prev_mask_id: str | None = None

    @model_validator(mode="after")
    def _require_points_or_box(self) -> "SegmentRequest":
        if not self.points and self.box is None:
            raise ValueError("at least one of 'points' or 'box' is required")
        return self


class SegmentMask(BaseModel):
    mask_id: str
    score: float
    area_px: int
    bbox: IntBox2D  # [x1, y1, x2, y2] pixels
    png_base64: str


class SegmentResponse(BaseModel):
    image_id: str
    masks: list[SegmentMask]


# ------------------------------------------------ POST /v1/objects/jobs (§4.3)


class ObjectJobOptions(BaseModel):
    seed: int | None = None
    texture: bool = True
    texture_size: int = 1024
    simplify: float = 0.95
    with_splat: bool = False


class ObjectJobRequest(BaseModel):
    image_id: str
    mask_id: str | None = None
    mask_png_base64: str | None = None
    options: ObjectJobOptions = Field(default_factory=ObjectJobOptions)

    @model_validator(mode="after")
    def _require_exactly_one_mask(self) -> "ObjectJobRequest":
        if (self.mask_id is None) == (self.mask_png_base64 is None):
            raise ValueError(
                "exactly one of 'mask_id' or 'mask_png_base64' is required"
            )
        return self


# ------------------------------------------------- POST /v1/humans/jobs (§4.4)


class PointXY(BaseModel):
    x: float
    y: float


class HumanJobOptions(BaseModel):
    point: PointXY | None = None
    bbox: Box2D | None = None
    inference_type: Literal["full", "body"] = "full"
    max_people: int = Field(default=4, ge=1)


class HumanJobRequest(BaseModel):
    image_id: str
    options: HumanJobOptions = Field(default_factory=HumanJobOptions)


# ----------------------------------------------------- job responses (§4.3–4.5)


class JobCreatedResponse(BaseModel):
    job_id: str
    status: str = "queued"


class JobProgress(BaseModel):
    stage: str


class AssetInfo(BaseModel):
    kind: str  # "glb" | "splat_ply" | "scene_glb"
    url: str
    bytes: int


class ObjectPose(BaseModel):
    rotation_quat_xyzw: Quat4
    translation: Vec3
    scale: float


class Object3dResult(BaseModel):
    assets: list[AssetInfo]
    pose: ObjectPose
    seed: int


class PersonResult(BaseModel):
    index: int
    bbox: Box2D
    focal_length_px: float
    cam_t: Vec3
    assets: list[AssetInfo]


class ImageInfo(BaseModel):
    width: int
    height: int


class Human3dResult(BaseModel):
    assets: list[AssetInfo]
    people: list[PersonResult]
    image: ImageInfo


class JobStatusResponse(BaseModel):
    job_id: str
    kind: Literal["object3d", "human3d"]
    status: Literal["queued", "running", "succeeded", "failed"]
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    queue_position: int | None = None  # only while queued
    progress: JobProgress | None = None  # only while running
    error: ErrorDetail | None = None  # only when failed
    result: Object3dResult | Human3dResult | None = None  # only when succeeded


# ----------------------------------------------------------- GET /healthz (§4.6)


class GpuInfo(BaseModel):
    name: str | None = None
    vram_total_mb: int | None = None
    vram_used_mb: int | None = None


class HealthResponse(BaseModel):
    # protected_namespaces cleared: `model_loaded` intentionally starts with "model_".
    model_config = ConfigDict(protected_namespaces=())

    status: str = "ok"
    service: Literal["objects", "body"]
    model_loaded: bool
    queue_depth: int
    gpu: GpuInfo | None = None


# Convenience alias for handlers that pass stored job dicts straight through.
JsonDict = dict[str, Any]
