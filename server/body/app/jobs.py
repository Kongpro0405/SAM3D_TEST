"""Job handler wiring for the human3d worker thread."""
from __future__ import annotations

from typing import Callable

from sam3d_common.jobstore import Job

from .body_pipeline import run_human_job

JOB_KIND = "human3d"
JOB_PREFIX = "humjob"


def handle_human_job(job: Job, set_stage: Callable[[str], None]) -> dict:
    """JobWorker handler: returns the result dict on success.

    ApiError raised below (e.g. not_found for zero detections) propagates to
    the worker, which records the job as failed with that code/message.
    """
    return run_human_job(job.job_id, job.request, set_stage)
