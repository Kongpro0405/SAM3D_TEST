"""Shared infrastructure package for the SAM 3D API services.

Submodules are imported explicitly (e.g. ``from sam3d_common.jobstore import
JobStore``) so that lightweight modules never drag in heavy optional
dependencies at package-import time.
"""

__version__ = "0.1.0"

__all__ = [
    "auth",
    "config",
    "errors",
    "gpu_lock",
    "ids",
    "imagestore",
    "jobstore",
    "schemas",
    "storage",
    "worker",
]
