"""Background job worker thread (contract section 5)."""

from __future__ import annotations

import logging
import threading
from typing import Callable

from .errors import ApiError
from .jobstore import Job, JobStore, utc_now_iso

logger = logging.getLogger("sam3d.worker")

_POLL_INTERVAL_SECONDS = 0.5


class JobWorker(threading.Thread):
    """Daemon thread polling ``store.claim_next(kind)`` every 0.5 s.

    ``handler(job, set_stage)`` returns the result dict -> job succeeds;
    ``ApiError`` -> job fails with that code/message;
    any other ``Exception`` -> job fails with code ``internal`` (traceback logged).
    """

    def __init__(
        self,
        store: JobStore,
        kind: str,
        handler: Callable[[Job, Callable[[str], None]], dict],
    ) -> None:
        super().__init__(name=f"jobworker-{kind}", daemon=True)
        self._store = store
        self._kind = kind
        self._handler = handler
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        logger.info("job worker started (kind=%s)", self._kind)
        while not self._stop_event.is_set():
            try:
                job = self._store.claim_next(self._kind)
            except Exception:
                logger.exception("claim_next failed (kind=%s)", self._kind)
                self._stop_event.wait(_POLL_INTERVAL_SECONDS)
                continue
            if job is None:
                self._stop_event.wait(_POLL_INTERVAL_SECONDS)
                continue
            self._execute(job)

    def _execute(self, job: Job) -> None:
        job_id = job.job_id

        def set_stage(stage: str) -> None:
            self._store.update(job_id, progress={"stage": stage})

        logger.info("job %s started (kind=%s)", job_id, self._kind)
        try:
            result = self._handler(job, set_stage)
        except ApiError as exc:
            logger.warning("job %s failed: %s: %s", job_id, exc.code, exc.message)
            self._store.update(
                job_id,
                status="failed",
                error={"code": exc.code, "message": exc.message},
                finished_at=utc_now_iso(),
                progress=None,
            )
        except Exception as exc:
            logger.exception("job %s crashed", job_id)
            message = str(exc) or exc.__class__.__name__
            self._store.update(
                job_id,
                status="failed",
                error={"code": "internal", "message": message},
                finished_at=utc_now_iso(),
                progress=None,
            )
        else:
            self._store.update(
                job_id,
                status="succeeded",
                result=result,
                finished_at=utc_now_iso(),
                progress=None,
            )
            logger.info("job %s succeeded", job_id)
