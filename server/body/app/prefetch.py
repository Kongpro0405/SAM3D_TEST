"""Populate shared caches ahead of the first real inference.

Run inside the container (deploy/03-download-models.sh):

    docker compose run --rm body python -m app.prefetch

Cache locations come from the compose env (HF_HOME, TORCH_HOME, FVCORE_CACHE
under /data/caches) — nothing is hardcoded here. What this script downloads:

  * ViTDet-H detector weights (~2.5 GB) into $FVCORE_CACHE, via detectron2's
    own PathManager so the on-disk layout is exactly what
    DetectionCheckpointer resolves at runtime inside HumanDetector.
  * dinov3 torch.hub CODE into $TORCH_HOME/hub, and marks the GitHub repo as
    trusted so the runtime torch.hub.load never prompts or re-downloads.
  * MoGe2 FOV-estimator weights (Ruicheng/moge-2-vitl-normal, public) into
    $HF_HOME via the same from_pretrained path FOVEstimator uses.

None of the above needs the gated SAM 3D Body checkpoint. If the gated
checkpoint is already mounted under $BODY_CHECKPOINT_DIR, a best-effort CPU
build of the model runs as an extra sanity check. Still left for the first
real run (no network needed once the caches above are populated and /models
is mounted): loading model.ckpt + assets/mhr_model.pt from the mounted volume
and moving the weights to the GPU.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

VITDET_WEIGHTS_URL = (
    "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/"
    "cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
)
DINOV3_HUB_REPO = "facebookresearch/dinov3"
MOGE2_HF_REPO = "Ruicheng/moge-2-vitl-normal"


def prefetch_vitdet_weights() -> None:
    from detectron2.utils.file_io import PathManager

    local = PathManager.get_local_path(VITDET_WEIGHTS_URL)
    print(f"[prefetch] ViTDet weights cached at {local}", flush=True)


def prefetch_dinov3_hub_code() -> None:
    import torch

    # skip_validation avoids GitHub API rate limits; trust_repo records the
    # repo in $TORCH_HOME/hub/trusted_list for the runtime torch.hub.load.
    entrypoints = torch.hub.list(
        DINOV3_HUB_REPO, source="github", trust_repo=True, skip_validation=True
    )
    print(
        f"[prefetch] dinov3 hub code cached ({len(entrypoints)} entrypoints)",
        flush=True,
    )


def prefetch_moge2_weights() -> None:
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(MOGE2_HF_REPO)
    del model
    print("[prefetch] MoGe2 weights cached", flush=True)


def try_build_model_cpu() -> None:
    """Best-effort full model build on CPU when the gated checkpoint exists."""
    ckpt_dir = Path(os.environ.get("BODY_CHECKPOINT_DIR", "/models/body/sam-3d-body-dinov3"))
    ckpt = ckpt_dir / "model.ckpt"
    mhr = ckpt_dir / "assets" / "mhr_model.pt"
    if not ckpt.is_file() or not mhr.is_file():
        print(
            f"[prefetch] gated checkpoint not found under {ckpt_dir}; skipping CPU "
            "model build (first job reads mounted /models files only, no downloads)",
            flush=True,
        )
        return
    try:
        from sam_3d_body import load_sam_3d_body

        load_sam_3d_body(str(ckpt), device="cpu", mhr_path=str(mhr))
        print("[prefetch] SAM 3D Body model built on CPU (hub cache verified)", flush=True)
    except Exception as exc:
        # Upstream assumes CUDA in places; a CPU build failure is non-fatal
        # because every cache this script is responsible for is already warm.
        print(f"[prefetch] CPU model build skipped: {exc}", flush=True)


def main() -> int:
    steps = [
        ("vitdet-weights", prefetch_vitdet_weights),
        ("dinov3-hub-code", prefetch_dinov3_hub_code),
        ("moge2-weights", prefetch_moge2_weights),
    ]
    failures: list[str] = []
    for name, step in steps:
        try:
            step()
        except Exception as exc:
            failures.append(name)
            print(f"[prefetch] {name} FAILED: {exc}", flush=True)
    try_build_model_cpu()
    if failures:
        print(f"[prefetch] finished with failures: {', '.join(failures)}", flush=True)
        return 1
    print("[prefetch] all caches populated", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
