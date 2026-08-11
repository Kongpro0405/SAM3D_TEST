"""SAM 3D Objects inference wrapper (lazy singleton).

Reimplements the small ``Inference`` class from the upstream
``notebook/inference.py`` (facebookresearch/sam-3d-objects) instead of
importing it: the notebook module pulls in gradio/seaborn/matplotlib/kaolin
at import time purely for visualization helpers, and it hard-codes
``rendering_engine = "pytorch3d"`` which bakes washed-out textures
(upstream issue #75).

Server-grade differences from the notebook wrapper:
- ``rendering_engine`` comes from env ``OBJECTS_RENDERING_ENGINE``
  (default ``nvdiffrast``; ``pytorch3d`` also works, lower quality).
- The gaussian multiview render backend is switched from ``inria``
  (diff_gaussian_rasterization, not installed) to ``gsplat`` — the
  maintainer-endorsed fix from upstream issue #29.
- ``simplify`` / ``texture_size`` are honored per job even though
  ``InferencePipeline.postprocess_slat_output`` hard-codes 0.95 / 1024.
"""
from __future__ import annotations

import os
import sys
import threading
from typing import Any

import numpy as np

SAM3D_OBJECTS_REPO = "/opt/sam-3d-objects"

# Mirrors WHITELIST_FILTERS in upstream notebook/inference.py: only these
# module roots may appear as hydra _target_ in pipeline.yaml.
_ALLOWED_TARGET_ROOTS = {"sam3d_objects", "torch", "torchvision", "moge"}

_singleton_lock = threading.Lock()
_instance: "ObjectsPipeline | None" = None

# Per-job to_glb keyword overrides. Written only while gpu_lock is held by the
# single job-worker thread, so plain module state is safe.
_to_glb_overrides: dict[str, Any] = {}


def _setup_environment() -> None:
    """Env vars + sys.path required BEFORE any ``sam3d_objects`` import.

    Upstream notebook/inference.py does ``os.environ["CUDA_HOME"] =
    os.environ["CONDA_PREFIX"]`` unconditionally at import (KeyError outside
    conda); we guard it. ``micromamba run`` sets CONDA_PREFIX in the image.
    """
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        os.environ["CUDA_HOME"] = conda_prefix
    os.environ["LIDRA_SKIP_INIT"] = "true"
    for path in (SAM3D_OBJECTS_REPO, os.path.join(SAM3D_OBJECTS_REPO, "notebook")):
        if os.path.isdir(path) and path not in sys.path:
            sys.path.append(path)


def _check_hydra_safety(config: Any) -> None:
    """Reject non-whitelisted hydra ``_target_`` entries (as upstream does)."""
    from omegaconf import DictConfig, ListConfig

    to_check = [config]
    while to_check:
        node = to_check.pop()
        if isinstance(node, DictConfig):
            to_check.extend(list(node.values()))
            if "_target_" in node:
                target = str(node["_target_"])
                if target.split(".", 1)[0] not in _ALLOWED_TARGET_ROOTS:
                    raise RuntimeError(
                        f"hydra target {target!r} is not allowed to be instantiated"
                    )
        elif isinstance(node, ListConfig):
            to_check.extend(list(node))


def _patch_gaussian_multiview_backend() -> None:
    """Force the gaussian multiview renderer onto the ``gsplat`` backend.

    ``postprocessing_utils.to_glb`` bakes textures via
    ``render_multiview`` -> ``render_frames``, which defaults
    ``options["backend"]`` to ``"inria"`` (diff_gaussian_rasterization —
    not in the upstream requirements, and its import already warns it is
    unavailable). gsplat IS installed via the ``[inference]`` extra and is
    imported unconditionally by ``renderers/gaussian_render.py``; switching
    the backend to gsplat is the maintainer-endorsed approach (issue #29).

    ``render_multiview`` resolves ``render_frames`` through the
    ``render_utils`` module globals at call time, so replacing the module
    attribute covers every caller regardless of how it was imported.
    """
    from sam3d_objects.model.backbone.tdfy_dit.utils import render_utils

    if getattr(render_utils.render_frames, "_sam3d_gsplat_patched", False):
        return
    original = render_utils.render_frames

    def render_frames_gsplat(sample, extrinsics, intrinsics, options=None, **kwargs):
        opts = dict(options) if options else {}
        opts.setdefault("backend", "gsplat")
        return original(sample, extrinsics, intrinsics, opts, **kwargs)

    render_frames_gsplat._sam3d_gsplat_patched = True  # type: ignore[attr-defined]
    render_frames_gsplat._sam3d_original = original  # type: ignore[attr-defined]
    render_utils.render_frames = render_frames_gsplat


def _patch_to_glb_overrides() -> None:
    """Let jobs override ``simplify``/``texture_size`` passed to ``to_glb``.

    ``InferencePipeline.postprocess_slat_output`` hard-codes
    ``simplify=0.95, texture_size=1024``; the wrapper below merges in the
    values staged in ``_to_glb_overrides`` for the current job.
    """
    from sam3d_objects.model.backbone.tdfy_dit.utils import postprocessing_utils

    if getattr(postprocessing_utils.to_glb, "_sam3d_override_patched", False):
        return
    original = postprocessing_utils.to_glb

    def to_glb_with_overrides(*args, **kwargs):
        kwargs.update(_to_glb_overrides)
        return original(*args, **kwargs)

    to_glb_with_overrides._sam3d_override_patched = True  # type: ignore[attr-defined]
    to_glb_with_overrides._sam3d_original = original  # type: ignore[attr-defined]
    postprocessing_utils.to_glb = to_glb_with_overrides


class ObjectsPipeline:
    """Thin server wrapper around ``InferencePipelinePointMap``."""

    def __init__(self, config_path: str) -> None:
        _setup_environment()

        # Heavy imports only after the environment is prepared.
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        import sam3d_objects  # noqa: F401  # package side effects (upstream keeps this import too)
        from sam3d_objects.pipeline.inference_pipeline_pointmap import (
            InferencePipelinePointMap,
        )

        _patch_gaussian_multiview_backend()
        _patch_to_glb_overrides()

        config = OmegaConf.load(config_path)
        config.rendering_engine = os.environ.get(
            "OBJECTS_RENDERING_ENGINE", "nvdiffrast"
        )
        config.compile_model = False
        # All checkpoint paths inside pipeline.yaml are relative to workspace_dir.
        config.workspace_dir = os.path.dirname(os.path.abspath(config_path))
        _check_hydra_safety(config)
        self.config_path = config_path
        self._pipeline: InferencePipelinePointMap = instantiate(config)

    def run(
        self,
        image_rgb: np.ndarray,
        mask_bool: np.ndarray,
        *,
        seed: int,
        texture: bool,
        texture_size: int,
        simplify: float,
    ) -> dict[str, Any]:
        """Run reconstruction. Caller must hold the cross-container gpu_lock.

        Returns the raw pipeline output dict: ``glb`` (trimesh.Trimesh,
        already y-up), ``gs`` (Gaussian, ``.save_ply``), pose tensors
        ``rotation``/``translation``/``scale``, etc.
        """
        if tuple(mask_bool.shape[:2]) != tuple(image_rgb.shape[:2]):
            raise ValueError("mask size does not match image size")

        global _to_glb_overrides
        _to_glb_overrides = {
            "simplify": float(simplify),
            "texture_size": int(texture_size),
        }
        try:
            # Bypass Inference.__call__: its kwargs are frozen to the
            # low-quality demo path (no mesh postprocess, no texture baking).
            return self._pipeline.run(
                image_rgb,
                mask_bool,
                seed,
                with_mesh_postprocess=texture,
                with_texture_baking=texture,
                use_vertex_color=not texture,
            )
        finally:
            _to_glb_overrides = {}


def _flatten_floats(value: Any) -> list[float] | None:
    if value is None:
        return None
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return [float(v) for v in value.detach().float().cpu().reshape(-1).tolist()]
    except ImportError:  # pragma: no cover - torch is always present in the image
        pass
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    return [float(v) for v in arr]


def extract_pose(outputs: dict[str, Any]) -> dict[str, Any]:
    """Contract pose from pipeline outputs.

    The pipeline emits quaternions in pytorch3d convention (w, x, y, z) —
    the notebook feeds ``outputs["rotation"]`` straight into pytorch3d's
    ``quaternion_multiply``/``quaternion_invert`` and uses ``[1, 0, 0, 0]``
    as identity. The API contract wants xyzw.
    """
    rotation = _flatten_floats(outputs.get("rotation"))
    translation = _flatten_floats(outputs.get("translation"))
    scale = _flatten_floats(outputs.get("scale"))
    if rotation is None or translation is None or scale is None:
        raise RuntimeError(
            "pipeline output is missing pose fields (rotation/translation/scale)"
        )
    if len(rotation) != 4 or len(translation) != 3 or len(scale) == 0:
        raise RuntimeError(
            "unexpected pose shapes: "
            f"rotation={len(rotation)}, translation={len(translation)}, scale={len(scale)}"
        )
    w, x, y, z = rotation
    return {
        "rotation_quat_xyzw": [x, y, z, w],
        "translation": translation,
        "scale": float(sum(scale) / len(scale)),
    }


def get_pipeline() -> ObjectsPipeline:
    """Lazy process-wide singleton (model load takes minutes on first call)."""
    global _instance
    with _singleton_lock:
        if _instance is None:
            checkpoint_dir = os.environ.get(
                "OBJECTS_CHECKPOINT_DIR", "/models/objects/hf"
            )
            _instance = ObjectsPipeline(os.path.join(checkpoint_dir, "pipeline.yaml"))
        return _instance


def is_loaded() -> bool:
    return _instance is not None
