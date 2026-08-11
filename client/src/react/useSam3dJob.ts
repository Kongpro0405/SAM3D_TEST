import { useCallback, useEffect, useRef, useState } from "react";
import { Sam3dClient, Sam3dJobError } from "../core/client.js";
import type { JobRef, JobSnapshot } from "../core/types.js";

export interface UseSam3dJobResult {
  /** Latest snapshot of the tracked job (also set on failure). */
  job: JobSnapshot | null;
  running: boolean;
  error: Error | null;
  /**
   * Creates a job via `create` and polls it to completion. Resolves with the
   * succeeded snapshot, or null on failure/abort (inspect `error` / `job`).
   */
  start: (create: () => Promise<JobRef>) => Promise<JobSnapshot | null>;
  /** Aborts any in-flight polling and clears all state. */
  reset: () => void;
}

/**
 * Tracks a single SAM 3D job: create → poll → final snapshot. Starting a new
 * job aborts the previous one; unmounting aborts polling.
 */
export function useSam3dJob(client: Sam3dClient | null): UseSam3dJobResult {
  const [job, setJob] = useState<JobSnapshot | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const start = useCallback(
    async (create: () => Promise<JobRef>): Promise<JobSnapshot | null> => {
      if (!client) return null;
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      setRunning(true);
      setError(null);
      setJob(null);
      try {
        const ref = await create();
        const snapshot = await client.waitForJob(ref, {
          signal: controller.signal,
          onUpdate: (snap) => {
            if (!controller.signal.aborted) setJob(snap);
          },
        });
        if (!controller.signal.aborted) setJob(snapshot);
        return snapshot;
      } catch (err) {
        if (controller.signal.aborted) return null;
        if (err instanceof Sam3dJobError) setJob(err.job);
        setError(err instanceof Error ? err : new Error(String(err)));
        return null;
      } finally {
        // only the run that still owns the controller may flip running off
        if (abortRef.current === controller) setRunning(false);
      }
    },
    [client],
  );

  const reset = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setJob(null);
    setError(null);
    setRunning(false);
  }, []);

  return { job, running, error, start, reset };
}
