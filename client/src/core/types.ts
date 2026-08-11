/**
 * Types mirroring the SAM 3D HTTP API JSON shapes (docs/CONTRACT.md §4).
 * Wire field names are kept verbatim in snake_case.
 */

/** XYXY pixel box. */
export type BBox = [number, number, number, number];

// ---------------------------------------------------------------------------
// §4.1 POST /v1/images

export interface UploadedImage {
  image_id: string;
  width: number;
  height: number;
}

// ---------------------------------------------------------------------------
// §4.2 POST /v1/images/{image_id}/segment

export interface SegmentPoint {
  x: number;
  y: number;
  /** 1 = foreground, 0 = background. */
  label: 0 | 1;
}

export interface SegmentRequest {
  points?: SegmentPoint[];
  box?: BBox;
  /** Default true on the server. */
  multimask?: boolean;
  /** Iterative refinement from a previously returned mask. */
  prev_mask_id?: string;
}

export interface SegmentMask {
  mask_id: string;
  score: number;
  area_px: number;
  bbox: BBox;
  /** Single-channel grayscale PNG, 255 = object. */
  png_base64: string;
}

export interface SegmentResult {
  image_id: string;
  /** Sorted by score, descending. */
  masks: SegmentMask[];
}

// ---------------------------------------------------------------------------
// §4.3 POST /v1/objects/jobs

export interface ObjectJobOptions {
  seed?: number;
  /** true → textured GLB path; false → vertex-color GLB (faster). */
  texture?: boolean;
  texture_size?: number;
  simplify?: number;
  /** Also produce a 3DGS PLY. */
  with_splat?: boolean;
}

export interface ObjectJobRequest {
  image_id: string;
  mask_id?: string;
  /** Alternative to mask_id: any PNG where nonzero = foreground. */
  mask_png_base64?: string;
  options?: ObjectJobOptions;
}

// ---------------------------------------------------------------------------
// §4.4 POST /v1/humans/jobs

export interface HumanJobPoint {
  x: number;
  y: number;
}

export interface HumanJobOptions {
  /** Pick the detected person whose bbox contains this point. */
  point?: HumanJobPoint;
  /** Skip the detector and use this person box. */
  bbox?: BBox;
  /** "body" is ~2x faster with worse hands. */
  inference_type?: "full" | "body";
  max_people?: number;
}

export interface HumanJobRequest {
  image_id: string;
  options?: HumanJobOptions;
}

// ---------------------------------------------------------------------------
// Jobs (§4.3/§4.4 creation response, §4.5 snapshot)

export type JobKind = "object3d" | "human3d";
export type JobStatus = "queued" | "running" | "succeeded" | "failed";

/** 202 response of POST /v1/objects/jobs and /v1/humans/jobs. */
export interface JobCreated {
  job_id: string;
  status: JobStatus;
}

/** Client-side handle used to route job polling by kind. */
export interface JobRef {
  kind: JobKind;
  jobId: string;
}

/** Error body shape for every non-2xx response. */
export interface ApiErrorShape {
  error: {
    code: string;
    message: string;
  };
}

export interface JobErrorInfo {
  code: string;
  message: string;
}

export interface JobProgress {
  /** Free-form stage string while running. */
  stage?: string;
  [key: string]: unknown;
}

export interface Asset {
  kind: string;
  url: string;
  bytes: number;
}

export interface ObjectPose {
  rotation_quat_xyzw: [number, number, number, number];
  translation: [number, number, number];
  scale: number;
}

export interface Object3dResult {
  /** kinds: "glb", and "splat_ply" when with_splat. */
  assets: Asset[];
  pose: ObjectPose;
  seed: number;
}

export interface HumanPerson {
  index: number;
  bbox: BBox;
  focal_length_px: number;
  cam_t: [number, number, number];
  /** kind: "glb" (per-person y-up GLB). */
  assets: Asset[];
}

export interface Human3dResult {
  /** kind: "scene_glb" (all people in one y-up GLB scene). */
  assets: Asset[];
  people: HumanPerson[];
  image: {
    width: number;
    height: number;
  };
}

export interface JobSnapshotBase {
  job_id: string;
  status: JobStatus;
  /** ISO8601 UTC. */
  created_at: string;
  started_at?: string;
  finished_at?: string;
  /** Only while queued. */
  queue_position?: number;
  progress?: JobProgress | null;
  /** Only when failed. */
  error?: JobErrorInfo | null;
}

export interface ObjectJobSnapshot extends JobSnapshotBase {
  kind: "object3d";
  /** Only when succeeded. */
  result?: Object3dResult | null;
}

export interface HumanJobSnapshot extends JobSnapshotBase {
  kind: "human3d";
  /** Only when succeeded. */
  result?: Human3dResult | null;
}

export type JobSnapshot = ObjectJobSnapshot | HumanJobSnapshot;

// ---------------------------------------------------------------------------
// §4.6 GET /healthz

export interface GpuInfo {
  name: string | null;
  vram_total_mb: number | null;
  vram_used_mb: number | null;
}

export interface Health {
  status: string;
  service: "objects" | "body";
  model_loaded: boolean;
  queue_depth: number;
  gpu: GpuInfo | null;
}
