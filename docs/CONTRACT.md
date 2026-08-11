# SAM 3D API — Implementation Contract (v1)

This document is the single source of truth for the whole codebase. Every service,
script, and the TypeScript client MUST match the endpoint paths, JSON shapes, env
var names, ports, and file layout defined here. Facts about the upstream Meta
repos come from `docs/RESEARCH.md` (verified 2026-08-11) — when in doubt, that
file wins over memory.

## 1. System overview

Goal: a GCP Compute Engine GPU VM runs Dockerized inference services that turn a
single RGB image into 3D assets, called over HTTP from a "Virtual Studio" web app
(React 19 + TypeScript + Vite + Three.js + React Three Fiber + Zustand).

```
[Virtual Studio (browser)]
   │  X-API-Key, JSON/multipart over HTTP
   ▼
[nginx :80]  ──  /v1/images*, /v1/objects/*  ─▶  [objects-api :8001]  (SAM 2 click→mask + SAM 3D Objects)
             ──  /v1/humans/*                ─▶  [body-api    :8002]  (SAM 3D Body, built-in person detector)
             ──  /files/* (STORAGE_MODE=local only) ─▶ shared volume /data/results
   Both services share volume /data (images, masks, jobs, results, locks, caches)
   Results are uploaded to GCS and returned as V4 signed URLs (or /files/* URLs in local mode).
```

- One GPU (A100 40GB recommended; L4 24GB OK for body-only profile). GPU-heavy
  sections are serialized ACROSS containers via a file lock (`/data/locks/gpu.lock`).
- 3D reconstruction is slow (SAM 3D Objects ≈ 60–90 s/object) → async job API.
  Segmentation is fast (< 1 s) → synchronous endpoint.

## 2. Repository layout (final)

```
sam3d/
  README.md                    # Korean: overview, quickstart pointers
  docs/
    CONTRACT.md                # this file
    RESEARCH.md                # verified upstream-repo facts
    GCP-DEPLOY.md              # Korean step-by-step GCP guide
  server/
    common/                    # shared python package, installed in BOTH images
      pyproject.toml           # name = sam3d-common
      sam3d_common/
        __init__.py
        config.py  auth.py  errors.py  ids.py
        jobstore.py  worker.py  gpu_lock.py
        storage.py  imagestore.py  schemas.py
    objects/
      Dockerfile
      requirements.api.txt     # fastapi/uvicorn/google-cloud-storage/... (api-layer only)
      app/
        __init__.py  main.py   # FastAPI: /v1/images*, /v1/objects/*
        sam2_service.py        # click→mask (SAM2ImagePredictor + embedding LRU)
        objects_pipeline.py    # SAM 3D Objects wrapper (lazy singleton)
        jobs.py                # job handler wiring (worker thread)
        prefetch.py            # downloads aux weights (MoGe) into mounted caches
      vendor/
        hydra_utils_patched.py # vendored copy of the gleize/hydra patched hydra/core/utils.py
    body/
      Dockerfile
      requirements.api.txt
      app/
        __init__.py  main.py   # FastAPI: /v1/humans/*
        body_pipeline.py       # SAM3DBodyEstimator wrapper + GLB export
        jobs.py
        prefetch.py            # ViTDet weights, dinov3 hub code, MoGe2 into caches
    docker-compose.yml         # services: nginx, objects, body; profiles: full/objects/body
    nginx.conf
    .env.example
  deploy/
    01-create-vm.sh            # gcloud: create GPU VM (A100 default, L4 option)
    02-setup-vm.sh             # on VM: docker + nvidia-container-toolkit + build
    03-download-models.sh      # HF_TOKEN: gated checkpoints + SAM2 + prefetch aux
    04-gcs-setup.sh            # bucket + IAM (objectAdmin, serviceAccountTokenCreator)
    05-smoke-test.sh           # curl end-to-end test
  client/
    package.json  tsconfig.json  README.md
    src/
      core/  (client.ts types.ts mask.ts poll.ts index.ts)
      react/ (useSam3dJob.ts store.ts index.ts)
      r3f/   (Sam3dGlb.tsx index.ts)
  examples/
    test-viewer.html           # standalone browser test page (three.js via CDN importmap)
```

## 3. Networking, auth, errors

- nginx listens on container port 80 (host port 80). `client_max_body_size 64m`,
  `proxy_read_timeout 300s`.
- Routing: `/v1/images` and `/v1/images/*` and `/v1/objects/*` → `objects:8001`;
  `/v1/humans/*` → `body:8002`; `/healthz` → `objects:8001/healthz`;
  `/files/` → `alias /data/results/` (only meaningful when STORAGE_MODE=local).
- Every `/v1/*` request requires header `X-API-Key: $API_KEY` (constant-time
  compare). `/healthz` endpoints are unauthenticated. 401 on bad/missing key.
- CORS: allow origins from `CORS_ORIGINS` (comma-separated; `*` allowed for dev),
  methods GET/POST/DELETE/OPTIONS, headers Content-Type + X-API-Key.
- Error body (all non-2xx): `{"error": {"code": "<snake_case>", "message": "<human>"}}`.
  Codes used: `unauthorized`, `not_found`, `invalid_input`, `too_large`,
  `job_failed`, `internal`. FastAPI exception handlers in `sam3d_common.errors`
  produce this shape (including for HTTPException and validation errors).
- IDs (`sam3d_common.ids.new_id(prefix)`): `img_`, `mask_`, `objjob_`, `humjob_`
  + 12 lowercase hex chars.

## 4. HTTP API

### 4.1 POST /v1/images  (objects-api)

Upload once, reference by id afterwards. `multipart/form-data`, field `file`
(jpeg/png/webp). Server converts to RGB, rejects images whose max side > 8192 px
(`too_large`). Saves PNG to `/data/images/{image_id}.png` plus a JSON sidecar
`{image_id}.json` with `{"width": W, "height": H}`.

Response `201`: `{"image_id": "img_ab12cd34ef56", "width": 1920, "height": 1080}`

### 4.2 POST /v1/images/{image_id}/segment  (objects-api, synchronous)

```jsonc
// request
{
  "points": [{"x": 512, "y": 300, "label": 1}],   // label: 1 fg, 0 bg; pixel coords
  "box": [x1, y1, x2, y2],                          // optional, XYXY pixels
  "multimask": true,                                 // default true
  "prev_mask_id": "mask_..."                         // optional, iterative refinement
}
```
At least one of `points`/`box` required. Behavior (see RESEARCH sam2): run
`SAM2ImagePredictor.set_image` (cached per image_id, LRU size
`SEGMENT_CACHE_SIZE`), `predict(point_coords, point_labels, box, mask_input,
multimask_output)` under bf16 autocast. `mask_input` = stored low-res logits of
`prev_mask_id`. Sort masks by score desc. For each returned mask store
`/data/masks/{mask_id}.png` (single-channel, 255=object) and
`/data/masks/{mask_id}.npy` (256×256 float32 logits).

Response `200`:
```jsonc
{
  "image_id": "img_...",
  "masks": [
    {"mask_id": "mask_...", "score": 0.97, "area_px": 182333,
     "bbox": [x1, y1, x2, y2], "png_base64": "<grayscale PNG>"}
  ]
}
```

### 4.3 POST /v1/objects/jobs  (objects-api)

```jsonc
{
  "image_id": "img_...",
  "mask_id": "mask_...",              // OR
  "mask_png_base64": "<PNG>",         // any PNG where nonzero = foreground
  "options": {                          // all optional
    "seed": 42,
    "texture": true,                    // true → textured GLB path; false → vertex-color GLB (faster)
    "texture_size": 1024,
    "simplify": 0.95,
    "with_splat": false                 // also produce 3DGS PLY via gs.save_ply
  }
}
```
Response `202`: `{"job_id": "objjob_...", "status": "queued"}`.
Validation errors → 400/404 immediately (image/mask must exist; mask size must
match image size).

### 4.4 POST /v1/humans/jobs  (body-api)

```jsonc
{
  "image_id": "img_...",
  "options": {
    "point": {"x": 512, "y": 300},   // optional: pick the detected person whose bbox contains it
    "bbox": [x1, y1, x2, y2],         // optional: skip detector, use this person box
    "inference_type": "full",         // "full" | "body" (body ≈ 2× faster, worse hands)
    "max_people": 4
  }
}
```
Semantics: `bbox` → pass as `bboxes` to `process_one_image` (detector skipped).
`point` → run detector, keep the smallest-area detection whose bbox contains the
point; none ⇒ job fails with `error.code = "not_found"` (message: no person at
point). Neither → keep all detections up to `max_people` (by detector score).
Response `202`: `{"job_id": "humjob_...", "status": "queued"}`.

### 4.5 GET /v1/objects/jobs/{job_id}  ·  GET /v1/humans/jobs/{job_id}

Response `200`:
```jsonc
{
  "job_id": "objjob_...",
  "kind": "object3d",                  // or "human3d"
  "status": "queued" | "running" | "succeeded" | "failed",
  "created_at": "2026-08-11T09:00:00Z",  // ISO8601 UTC, also started_at/finished_at when known
  "queue_position": 0,                  // only while queued
  "progress": {"stage": "reconstructing"}, // free-form stage string while running
  "error": {"code": "...", "message": "..."},   // only when failed
  "result": { ... }                      // only when succeeded, see below
}
```
Job records live in `/data/jobs/jobs.sqlite3` (shared DB, WAL mode; each service
polls only its own `kind`). On service startup, any `running` job of its kind is
marked `failed` (`error.code="internal"`, message "server restarted").

`result` for **object3d**:
```jsonc
{
  "assets": [
    {"kind": "glb", "url": "https://storage.googleapis.com/...signed...", "bytes": 1234567},
    {"kind": "splat_ply", "url": "...", "bytes": 4567890}   // only if with_splat
  ],
  "pose": {"rotation_quat_xyzw": [x,y,z,w], "translation": [x,y,z], "scale": 1.23},
  "seed": 42
}
```
(`pose` = object placement in camera frame from pipeline outputs `rotation`,
`translation`, `scale`; convert quaternion to xyzw float list, scale to a single
float (mean if per-channel).)

`result` for **human3d**:
```jsonc
{
  "assets": [ {"kind": "scene_glb", "url": "...", "bytes": 123} ],   // all people in one y-up GLB scene
  "people": [
    {"index": 0, "bbox": [x1,y1,x2,y2], "focal_length_px": 1234.5,
     "cam_t": [x,y,z],
     "assets": [{"kind": "glb", "url": "...", "bytes": 123}]}        // per-person y-up GLB
  ],
  "image": {"width": 1920, "height": 1080}
}
```

### 4.6 GET /healthz  (each service, unauthenticated)

`{"status": "ok", "service": "objects" | "body", "model_loaded": true,
"queue_depth": 0, "gpu": {"name": "...", "vram_total_mb": 0, "vram_used_mb": 0}}`
(gpu via torch.cuda if available; nulls when unavailable. Must respond even
while a job is running — keep it off the GPU path.)

## 5. Job execution & storage (sam3d_common)

Exact module API — service code imports ONLY these names:

```python
# config.py
class Settings(BaseSettings):  # pydantic-settings, env-driven, .env support
    api_key: str = "change-me"            # API_KEY
    data_dir: Path = Path("/data")        # DATA_DIR
    storage_mode: Literal["gcs", "local"] = "local"   # STORAGE_MODE
    gcs_bucket: str = ""                  # GCS_BUCKET
    gcs_prefix: str = "sam3d"             # GCS_PREFIX
    signed_url_ttl_seconds: int = 86400   # SIGNED_URL_TTL_SECONDS
    files_base_url: str = ""              # FILES_BASE_URL, e.g. http://VM_IP/files (local mode)
    cors_origins: str = "*"               # CORS_ORIGINS
    segment_cache_size: int = 4           # SEGMENT_CACHE_SIZE
    model_preload: bool = True            # MODEL_PRELOAD: load models at startup vs first use
def get_settings() -> Settings  # lru_cache'd

# ids.py
def new_id(prefix: str) -> str            # f"{prefix}_{12 hex}"

# auth.py
def api_key_dependency(request) -> None    # FastAPI dependency; raises 401 ApiError

# errors.py
class ApiError(Exception): def __init__(self, status: int, code: str, message: str)
def install_error_handlers(app: FastAPI) -> None   # ApiError/HTTPException/RequestValidationError/Exception → contract error shape

# jobstore.py  (sqlite3, WAL, thread-safe via per-call connections)
@dataclass class Job: job_id, kind, status, created_at, started_at, finished_at,
                      request (dict), progress (dict|None), error (dict|None), result (dict|None)
class JobStore:
    def __init__(self, db_path: Path)
    def create(self, kind: str, request: dict, prefix: str) -> Job
    def get(self, job_id: str) -> Job | None
    def claim_next(self, kind: str) -> Job | None        # oldest queued → running (atomic)
    def update(self, job_id: str, **fields) -> None       # progress/status/error/result/...
    def queue_position(self, job_id: str) -> int | None
    def fail_running(self, kind: str, error: dict) -> int # startup recovery

# worker.py
class JobWorker(threading.Thread):        # daemon; poll claim_next(kind) every 0.5 s
    def __init__(self, store: JobStore, kind: str,
                 handler: Callable[[Job, Callable[[str], None]], dict])
    # handler(job, set_stage) returns the result dict → status succeeded;
    # ApiError → failed with its code/message; Exception → failed/internal (log traceback)

# gpu_lock.py
@contextmanager def gpu_lock(lock_path: Path | None = None)  # default {DATA_DIR}/locks/gpu.lock
    # blocking flock (fcntl) — serializes GPU work across containers

# storage.py
class ResultStorage:
    def __init__(self, settings: Settings)
    def put_file(self, local_path: Path, dest_rel: str) -> tuple[str, int]  # → (url, bytes)
    # gcs mode: upload to gs://{bucket}/{prefix}/{dest_rel}, V4 signed URL.
    #   Signing on a GCE VM (no key file): google.auth.default() → refresh →
    #   generate_signed_url(version="v4", expiration=..., service_account_email=creds.service_account_email,
    #   access_token=creds.token)  [requires roles/iam.serviceAccountTokenCreator on the SA itself].
    #   If GOOGLE_APPLICATION_CREDENTIALS is set, plain key-based signing.
    # local mode: copy to {DATA_DIR}/results/{dest_rel}, url = f"{files_base_url}/{dest_rel}".
    #   dest_rel convention: "{job_id}/{filename}" e.g. "objjob_ab/model.glb"

# imagestore.py
def save_image(file_bytes: bytes) -> dict            # convert RGB, save PNG+sidecar → {"image_id","width","height"}
def load_image_rgb(image_id: str) -> np.ndarray       # HxWx3 uint8; ApiError 404 if missing
def image_meta(image_id: str) -> dict
def save_mask(mask_bool: np.ndarray, logits: np.ndarray | None) -> str  # → mask_id (png + optional npy)
def load_mask_bool(mask_id: str) -> np.ndarray        # HxW bool
def load_mask_logits(mask_id: str) -> np.ndarray | None
def decode_mask_png_base64(b64: str) -> np.ndarray    # HxW bool (nonzero = fg, last channel if RGB)

# schemas.py — pydantic models for every request/response in section 4
```

## 6. Model integration requirements (bind to docs/RESEARCH.md)

### objects-api (SAM 2 + SAM 3D Objects; python 3.11, torch 2.5.1+cu121)

- Image: micromamba/conda env recreated from the repo's `environments/default.yml`
  (python 3.11, cuda-toolkit 12.1 inside env, gcc); clone
  `facebookresearch/sam-3d-objects` at build; pip install per `doc/setup.md`
  order with `PIP_EXTRA_INDEX_URL="https://pypi.ngc.nvidia.com https://download.pytorch.org/whl/cu121"`
  and `PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"`.
  `TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9"` (A100/RTX/L4) for pytorch3d/gsplat/flash-attn/nvdiffrast
  source builds; try prebuilt flash-attn wheel from Dao-AILab GitHub releases first, fall back to
  source (`MAX_JOBS=4`). Install `nvdiffrast` from git (for correct texture colors) and SAM 2 from
  `git+https://github.com/facebookresearch/sam2.git` (NEVER `pip install sam2` — PyPI is a
  third-party republish). Apply the hydra patch by copying the vendored
  `vendor/hydra_utils_patched.py` over `hydra/core/utils.py` in site-packages
  (equivalent of `./patching/hydra`, no network fetch; assert hydra 1.3.2).
- Runtime env: `CONDA_PREFIX` must be set (micromamba run) because
  `notebook/inference.py` does `os.environ["CUDA_HOME"] = os.environ["CONDA_PREFIX"]`
  at import. Also set `LIDRA_SKIP_INIT=true`. Repo lives at `/opt/sam-3d-objects`;
  wrapper does `sys.path.append("/opt/sam-3d-objects/notebook")` (+ repo root).
- Checkpoints mounted at `/models/objects/hf/` (pipeline.yaml + 9 model files);
  config path passed to `Inference` = `/models/objects/hf/pipeline.yaml`
  (env `OBJECTS_CHECKPOINT_DIR=/models/objects/hf`).
- Reconstruction call: build `Inference(config_path, compile=False)` once
  (lazy singleton), then per job call the INNER pipeline (NOT `__call__`, whose
  kwargs are frozen to the low-quality demo path):
  `inference._pipeline.run(image_rgb, mask_bool, seed, with_mesh_postprocess=texture,
  with_texture_baking=texture, use_vertex_color=not texture)`
  → dict with `"glb"` (trimesh.Trimesh, already y-up) → `glb.export(path.glb)`;
  `"gs"` → `.save_ply(path.ply)` when `with_splat`; pose from `"rotation"`,
  `"translation"`, `"scale"`.
- Texture path config: before running, patch/ensure gaussian multiview render
  backend = `"gsplat"` (installed; the default "inria" diff_gaussian_rasterization
  is NOT installed — maintainer-endorsed switch) and set
  `rendering_engine = "nvdiffrast"` when env `OBJECTS_RENDERING_ENGINE=nvdiffrast`
  (default; fallback value `pytorch3d` must also work, with washed-out textures).
  Implement by overriding the OmegaConf config after load / before instantiate
  (subclass or reimplement the ~40-line `Inference` wrapper rather than sed).
- SAM 2: `build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", "/models/sam2/sam2.1_hiera_large.pt")`
  (config string is a hydra RESOURCE NAME inside the sam2 package, not a file path);
  `SAM2ImagePredictor`; predict under `torch.autocast("cuda", dtype=torch.bfloat16)`;
  sort masks by `np.argsort(scores)[::-1]`. Embedding cache: OrderedDict LRU
  image_id → (predictor state) of size `SEGMENT_CACHE_SIZE`; guard predictor with a
  threading.Lock (FastAPI runs the sync endpoint in a threadpool).
- Hold `gpu_lock()` during: segment predict (brief) and the whole
  `_pipeline.run` + GLB export of a job.
- MoGe depth weights auto-download from HF hub on first run → `HF_HOME=/data/caches/hf`
  (mounted volume); `prefetch.py` downloads them ahead of time.

### body-api (SAM 3D Body; python 3.11, torch 2.4.0+cu121)

- Image: plain `nvidia/cuda:12.1.1-devel-ubuntu22.04` + python3.11 venv;
  `torch==2.4.0+cu121 torchvision==0.19.0+cu121` (index url cu121) — the
  user-confirmed working combo; then INSTALL.md pip list (networkx==3.2.1 pin);
  then `pip install 'git+https://github.com/facebookresearch/detectron2.git@a1ce2f9' --no-build-isolation --no-deps`
  AFTER torch, with `TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9"`; plus `trimesh` (explicit)
  and MoGe (`git+https://github.com/microsoft/MoGe.git`) for FOV. Do NOT install
  the `mhr` package (TorchScript fallback `mhr_model.pt` is the intended path);
  do NOT import `notebook.utils`/`tools.vis_utils`/pyrender (no EGL in container).
- Repo is NOT pip-installable: clone `facebookresearch/sam-3d-body` to
  `/opt/sam-3d-body`, set `PYTHONPATH=/opt/sam-3d-body` (imports `sam_3d_body`,
  `tools.build_detector`, `tools.build_fov_estimator` work from root).
- Checkpoints mounted at `/models/body/sam-3d-body-dinov3/`
  (`model.ckpt`, `model_config.yaml`, `assets/mhr_model.pt`);
  env `BODY_CHECKPOINT_DIR`.
- Build once (lazy singleton):
  `model, model_cfg = load_sam_3d_body(f"{dir}/model.ckpt", device="cuda", mhr_path=f"{dir}/assets/mhr_model.pt")`;
  `HumanDetector(name="vitdet", device="cuda")` (weights auto-download → prefetch
  bakes them into `/data/caches` via FVCORE_CACHE/TORCH_HOME); `FOVEstimator(name="moge2", device="cuda")`;
  `SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg,
  human_detector=..., fov_estimator=...)` (no segmentor).
- Per job (under `gpu_lock()`): `outputs = estimator.process_one_image(image_rgb_ndarray, bboxes=..., bbox_thr=0.5, inference_type=...)`
  — ndarray MUST be RGB. Empty list ⇒ ApiError 404-equivalent per §4.4. Apply
  `max_people` cap and the `point` selection rule (need per-detection bboxes:
  when `point` is given, run `process_one_image` with `bboxes=None` and filter
  the RETURNED people by `out["bbox"]` containment — no need to call the
  detector separately).
- GLB export per person (`estimator.faces`, constant topology):
  `m = trimesh.Trimesh(out["pred_vertices"] + out["pred_cam_t"], faces)`;
  `m.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))`
  (→ y-up); `m.export("person_{i}.glb")`; scene GLB = `trimesh.Scene([all meshes]).export`.
  `cam_t` in the response = `out["pred_cam_t"].tolist()`.
- dinov3 `torch.hub.load("facebookresearch/dinov3", ...)` fetches CODE from
  GitHub at model build → `TORCH_HOME=/data/caches/torch` volume; prefetch.py
  performs targeted downloads of every runtime fetch (ViTDet weights →
  FVCORE_CACHE, dinov3 hub code → TORCH_HOME, MoGe2 weights → HF_HOME) and,
  when the gated checkpoint is already present, additionally does a best-effort
  model build to exercise the real cache-resolution paths.

## 7. docker-compose (server/docker-compose.yml)

- Services: `nginx` (nginx:1.27-alpine, port 80, mounts nginx.conf + /data ro),
  `objects` (build server/objects, expose 8001, gpu), `body` (build server/body,
  expose 8002, gpu). GPU access: `deploy.resources.reservations.devices` with
  `driver: nvidia, count: all, capabilities: [gpu]` (works with compose v2 +
  nvidia-container-toolkit).
- Volumes (host bind under `/var/sam3d/`): `/var/sam3d/data:/data` (both),
  `/var/sam3d/models:/models:ro` (both). env_file: `.env`.
- Build context: `server/` for both images (so `common/` can be COPY'd);
  dockerfile paths `objects/Dockerfile`, `body/Dockerfile`.
- Profiles: `objects` and `body` services get `profiles: ["full", "objects"]` /
  `["full", "body"]`; nginx in all. Run with `docker compose --profile full up -d`.
- Healthchecks: curl localhost:800x/healthz, start_period 300s (model load).
- `restart: unless-stopped`.

## 8. Env vars (.env.example documents every one)

`API_KEY`, `STORAGE_MODE`, `GCS_BUCKET`, `GCS_PREFIX`, `SIGNED_URL_TTL_SECONDS`,
`FILES_BASE_URL`, `CORS_ORIGINS`, `SEGMENT_CACHE_SIZE`, `MODEL_PRELOAD`,
`DATA_DIR=/data`,
`OBJECTS_CHECKPOINT_DIR=/models/objects/hf`, `SAM2_CHECKPOINT=/models/sam2/sam2.1_hiera_large.pt`,
`OBJECTS_RENDERING_ENGINE=nvdiffrast`, `BODY_CHECKPOINT_DIR=/models/body/sam-3d-body-dinov3`,
`BODY_DETECTOR=vitdet`, `HF_HOME=/data/caches/hf`, `TORCH_HOME=/data/caches/torch`,
`FVCORE_CACHE=/data/caches/fvcore`.

## 9. TypeScript client (client/)

Package `sam3d-client`, ESM only, `engines.node >= 18`, zero runtime deps in
core; peerDependencies (all optional): `react >=18`, `three`, `@react-three/fiber >=8`,
`@react-three/drei >=9`, `zustand >=4`. Build: `tsc` → `dist/` with `.d.ts`.
`exports`: `"."` → core, `"./react"`, `"./r3f"`.

```ts
// core — client.ts
export interface Sam3dClientOptions { baseUrl: string; apiKey: string; fetchImpl?: typeof fetch }
export class Sam3dClient {
  constructor(opts: Sam3dClientOptions)
  uploadImage(source: Blob | File | ArrayBuffer): Promise<UploadedImage>
  segment(imageId: string, req: SegmentRequest): Promise<SegmentResult>
  createObjectJob(req: ObjectJobRequest): Promise<JobRef>          // POST /v1/objects/jobs
  createHumanJob(req: HumanJobRequest): Promise<JobRef>            // POST /v1/humans/jobs
  getJob(ref: JobRef): Promise<JobSnapshot>                        // routes by ref.kind
  waitForJob(ref: JobRef, opts?: { intervalMs?: number; timeoutMs?: number;
             signal?: AbortSignal; onUpdate?: (s: JobSnapshot) => void }): Promise<JobSnapshot>
             // resolves on succeeded; throws Sam3dJobError on failed, Sam3dTimeoutError on timeout
  health(kind: "objects" | "humans"): Promise<Health>
}
export class Sam3dApiError extends Error { status: number; code: string }
export class Sam3dJobError extends Error { job: JobSnapshot }
export class Sam3dTimeoutError extends Error {}
// types.ts mirrors §4 JSON exactly (snake_case fields kept as-is)
export type JobKind = "object3d" | "human3d"
export interface JobRef { kind: JobKind; jobId: string }
// mask.ts
export function maskPngToImageData(pngBase64: string): Promise<ImageData>            // via createImageBitmap
export function maskOverlayCanvas(pngBase64: string, color?: string, alpha?: number): Promise<HTMLCanvasElement>
```

```ts
// react — useSam3dJob.ts
export function useSam3dJob(client: Sam3dClient | null): {
  job: JobSnapshot | null; running: boolean; error: Error | null;
  start: (create: () => Promise<JobRef>) => Promise<JobSnapshot | null>; reset: () => void }
// react — store.ts  (zustand slice factory for integration into the studio's store)
export interface Sam3dSlice { sam3dJobs: Record<string, JobSnapshot>;
  sam3dRequestObject3d(client, req): Promise<JobSnapshot>;
  sam3dRequestHuman3d(client, req): Promise<JobSnapshot> }
export const createSam3dSlice: StateCreator<Sam3dSlice, [], [], Sam3dSlice>-compatible factory
```

```tsx
// r3f — Sam3dGlb.tsx
export function Sam3dGlb({ url, ...groupProps }): JSX.Element
// drei useGLTF + scene.clone(true) in useMemo + <primitive>; also exports
// preloadSam3dGlb(url) → useGLTF.preload. NOTE: vertex-colored GLBs load via
// COLOR_0 automatically; no special handling needed.
```

client/README.md (Korean): install via `file:` or copy, wiring into a Vite +
R3F app, full click→mask→3D flow example component, CORS note.

## 10. examples/test-viewer.html

Single self-contained HTML page (importmap: three + GLTFLoader + OrbitControls
from unpkg CDN): inputs for base URL + API key, file picker, click-to-segment on
a canvas showing the image + mask overlay (top-3 masks selectable), buttons
"Object 3D" / "Human 3D", job progress display, resulting GLB rendered in a
three.js viewport. Plain JS (no build step) — this is the API smoke-test UI
until the real studio is wired up. All labels Korean.

## 11. deploy/ scripts

Bash, `set -euo pipefail`, configurable via env vars at top (PROJECT_ID, ZONE,
VM_NAME, MACHINE_TYPE, GPU flavor A100|L4, DISK_GB=300, BUCKET, SPOT=true|false).
01: gcloud compute instance with Deep Learning VM image
(`--image-family=common-cu121-debian-11 --image-project=deeplearning-platform-release`,
metadata `install-nvidia-driver=True`), `--machine-type=a2-highgpu-1g` default
(L4 alt: g2-standard-8 + `--accelerator=type=nvidia-l4,count=1`), scopes
cloud-platform, tag sam3d-server + firewall rule for :80 (restrictable
SOURCE_RANGES var). Prints follow-up commands.
02 (on VM): verify nvidia-smi + docker + nvidia-container-toolkit (install if
missing), create /var/sam3d/{data,models}, `docker compose build`.
03 (on VM): requires HF_TOKEN; `pip install -U "huggingface_hub[cli]"`;
download gated `facebook/sam-3d-objects` (with the `checkpoints/` subfolder move
from RESEARCH → /var/sam3d/models/objects/hf), gated `facebook/sam-3d-body-dinov3`
→ /var/sam3d/models/body/sam-3d-body-dinov3, `wget` SAM 2.1 large checkpoint →
/var/sam3d/models/sam2/; then `docker compose run --rm objects python -m app.prefetch`
and same for body (populate /data/caches). Idempotent (skip existing).
04: `gcloud storage buckets create`, grant VM SA `roles/storage.objectAdmin` on
bucket and `roles/iam.serviceAccountTokenCreator` on itself (for V4 signing).
05: curl smoke test against $BASE_URL with $API_KEY and $IMAGE path: healthz →
upload → segment center point → object job → poll to completion → print signed
URL; `--human` variant for body. jq required.

## 12. File-ownership map (for implementation agents — do not write outside your area)

| Agent | Writes |
|---|---|
| common-infra | server/common/**, server/docker-compose.yml, server/nginx.conf, server/.env.example |
| objects-service | server/objects/** |
| body-service | server/body/** |
| client-sdk | client/**, examples/test-viewer.html |
| deploy-scripts | deploy/** |
| docs (phase 2) | docs/GCP-DEPLOY.md, README.md |
