import { pollUntil } from "./poll.js";
import type {
  ApiErrorShape,
  Health,
  HumanJobRequest,
  JobCreated,
  JobRef,
  JobSnapshot,
  ObjectJobRequest,
  SegmentRequest,
  SegmentResult,
  UploadedImage,
} from "./types.js";

export interface Sam3dClientOptions {
  /** e.g. "http://VM_IP" — no trailing slash needed. */
  baseUrl: string;
  /** Sent as the X-API-Key header on every request. */
  apiKey: string;
  /** Override for tests / non-browser runtimes. Defaults to the global fetch. */
  fetchImpl?: typeof fetch;
}

export interface WaitForJobOptions {
  /** Polling interval. Default 1500 ms. */
  intervalMs?: number;
  /** Total budget before Sam3dTimeoutError. Default 600 000 ms. */
  timeoutMs?: number;
  signal?: AbortSignal;
  /** Called with every polled snapshot, including the final one. */
  onUpdate?: (snapshot: JobSnapshot) => void;
}

/** Non-2xx HTTP response carrying the contract error body. */
export class Sam3dApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "Sam3dApiError";
    this.status = status;
    this.code = code;
  }
}

/** A job finished with status "failed". */
export class Sam3dJobError extends Error {
  readonly job: JobSnapshot;

  constructor(job: JobSnapshot) {
    super(
      job.error
        ? `${job.error.code}: ${job.error.message}`
        : `job ${job.job_id} failed`,
    );
    this.name = "Sam3dJobError";
    this.job = job;
  }
}

/** waitForJob exceeded its timeout budget. */
export class Sam3dTimeoutError extends Error {
  constructor(message = "timed out waiting for job") {
    super(message);
    this.name = "Sam3dTimeoutError";
  }
}

async function toApiError(response: Response): Promise<Sam3dApiError> {
  let code = "internal";
  let message = `HTTP ${response.status}`;
  try {
    const body = (await response.json()) as Partial<ApiErrorShape> | null;
    const error = body?.error;
    if (error && typeof error === "object") {
      if (typeof error.code === "string") code = error.code;
      if (typeof error.message === "string") message = error.message;
    }
  } catch {
    // non-JSON error body (e.g. raw nginx page) — keep the HTTP status message
  }
  return new Sam3dApiError(response.status, code, message);
}

export class Sam3dClient {
  private readonly baseUrl: string;
  private readonly apiKey: string;
  private readonly fetchImpl: typeof fetch;

  constructor(opts: Sam3dClientOptions) {
    this.baseUrl = opts.baseUrl.replace(/\/+$/, "");
    this.apiKey = opts.apiKey;
    const impl = opts.fetchImpl;
    // wrap the global fetch to avoid "Illegal invocation" from an unbound reference
    this.fetchImpl = impl ?? ((input, init) => fetch(input, init));
  }

  /** POST /v1/images — multipart upload; reference the returned image_id afterwards. */
  async uploadImage(source: Blob | File | ArrayBuffer): Promise<UploadedImage> {
    const blob = source instanceof Blob ? source : new Blob([source]);
    const filename =
      typeof File !== "undefined" && source instanceof File && source.name
        ? source.name
        : "image";
    const form = new FormData();
    form.append("file", blob, filename);
    return this.request<UploadedImage>("/v1/images", {
      method: "POST",
      body: form,
    });
  }

  /** POST /v1/images/{image_id}/segment — synchronous click-to-mask. */
  async segment(imageId: string, req: SegmentRequest): Promise<SegmentResult> {
    return this.requestJson<SegmentResult>(
      `/v1/images/${encodeURIComponent(imageId)}/segment`,
      req,
    );
  }

  /** POST /v1/objects/jobs — async SAM 3D Objects reconstruction. */
  async createObjectJob(req: ObjectJobRequest): Promise<JobRef> {
    const created = await this.requestJson<JobCreated>("/v1/objects/jobs", req);
    return { kind: "object3d", jobId: created.job_id };
  }

  /** POST /v1/humans/jobs — async SAM 3D Body reconstruction. */
  async createHumanJob(req: HumanJobRequest): Promise<JobRef> {
    const created = await this.requestJson<JobCreated>("/v1/humans/jobs", req);
    return { kind: "human3d", jobId: created.job_id };
  }

  /** GET /v1/objects/jobs/{id} or /v1/humans/jobs/{id}, routed by ref.kind. */
  async getJob(ref: JobRef): Promise<JobSnapshot> {
    return this.fetchJob(ref);
  }

  /**
   * Polls the job until it settles. Resolves with the succeeded snapshot;
   * throws Sam3dJobError on failure, Sam3dTimeoutError on timeout, and the
   * abort reason if opts.signal fires.
   */
  async waitForJob(ref: JobRef, opts: WaitForJobOptions = {}): Promise<JobSnapshot> {
    const timeoutMs = opts.timeoutMs ?? 600_000;
    const snapshot = await pollUntil<JobSnapshot>(
      (signal) => this.fetchJob(ref, signal),
      (snap) => snap.status === "succeeded" || snap.status === "failed",
      {
        intervalMs: opts.intervalMs,
        timeoutMs,
        signal: opts.signal,
        onUpdate: opts.onUpdate,
        timeoutError: () =>
          new Sam3dTimeoutError(
            `job ${ref.jobId} did not finish within ${timeoutMs} ms`,
          ),
      },
    );
    if (snapshot.status === "failed") throw new Sam3dJobError(snapshot);
    return snapshot;
  }

  /**
   * GET health. "objects" hits /healthz (nginx routes it to the objects
   * service); "humans" hits /v1/humans/healthz so nginx forwards it to the
   * body service.
   */
  async health(kind: "objects" | "humans"): Promise<Health> {
    const path = kind === "objects" ? "/healthz" : "/v1/humans/healthz";
    return this.request<Health>(path, { method: "GET" });
  }

  private jobPath(ref: JobRef): string {
    const id = encodeURIComponent(ref.jobId);
    return ref.kind === "object3d"
      ? `/v1/objects/jobs/${id}`
      : `/v1/humans/jobs/${id}`;
  }

  private fetchJob(ref: JobRef, signal?: AbortSignal): Promise<JobSnapshot> {
    return this.request<JobSnapshot>(this.jobPath(ref), {
      method: "GET",
      signal: signal ?? null,
    });
  }

  private requestJson<T>(path: string, body: unknown): Promise<T> {
    return this.request<T>(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  private async request<T>(path: string, init: RequestInit): Promise<T> {
    const headers = new Headers(init.headers);
    headers.set("X-API-Key", this.apiKey);
    const response = await this.fetchImpl(`${this.baseUrl}${path}`, {
      ...init,
      headers,
    });
    if (!response.ok) throw await toApiError(response);
    return (await response.json()) as T;
  }
}
