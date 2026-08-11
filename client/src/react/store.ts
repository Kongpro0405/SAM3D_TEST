import type { StateCreator } from "zustand";
import { Sam3dClient, Sam3dJobError } from "../core/client.js";
import type {
  HumanJobRequest,
  JobRef,
  JobSnapshot,
  ObjectJobRequest,
} from "../core/types.js";

/**
 * Zustand slice for tracking SAM 3D jobs inside the studio's combined store.
 * Every polled snapshot (including the failed one) lands in `sam3dJobs`,
 * keyed by job_id, so components can render job state reactively.
 */
export interface Sam3dSlice {
  sam3dJobs: Record<string, JobSnapshot>;
  /** Resolves with the succeeded snapshot; throws Sam3dJobError on failure. */
  sam3dRequestObject3d(
    client: Sam3dClient,
    req: ObjectJobRequest,
  ): Promise<JobSnapshot>;
  /** Resolves with the succeeded snapshot; throws Sam3dJobError on failure. */
  sam3dRequestHuman3d(
    client: Sam3dClient,
    req: HumanJobRequest,
  ): Promise<JobSnapshot>;
}

export const createSam3dSlice: StateCreator<Sam3dSlice, [], [], Sam3dSlice> = (
  set,
) => {
  const track = (snapshot: JobSnapshot): void => {
    set((state) => ({
      sam3dJobs: { ...state.sam3dJobs, [snapshot.job_id]: snapshot },
    }));
  };

  const run = async (client: Sam3dClient, ref: JobRef): Promise<JobSnapshot> => {
    try {
      return await client.waitForJob(ref, { onUpdate: track });
    } catch (err) {
      if (err instanceof Sam3dJobError) track(err.job);
      throw err;
    }
  };

  return {
    sam3dJobs: {},
    async sam3dRequestObject3d(client, req) {
      const ref = await client.createObjectJob(req);
      return run(client, ref);
    },
    async sam3dRequestHuman3d(client, req) {
      const ref = await client.createHumanJob(req);
      return run(client, ref);
    },
  };
};
