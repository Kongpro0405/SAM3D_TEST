"""Cross-container GPU serialization via a blocking file lock (contract section 5).

Linux-only (fcntl); the services always run in Linux containers. Both containers
bind-mount the same /data volume, so flock on {DATA_DIR}/locks/gpu.lock
serializes GPU-heavy sections across processes and containers.
"""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .config import get_settings


@contextmanager
def gpu_lock(lock_path: Path | None = None) -> Iterator[None]:
    if lock_path is None:
        lock_path = get_settings().data_dir / "locks" / "gpu.lock"
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)  # blocks until the GPU is free
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
