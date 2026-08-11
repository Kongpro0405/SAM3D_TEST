"""Pre-download auxiliary model weights into the mounted HF cache.

Run inside the container (deploy/03-download-models.sh):

    docker compose run --rm objects python -m app.prefetch

The SAM 3D Objects pipeline's MoGe depth model pulls its weights from the
public HF hub on first inference; downloading them ahead of time keeps the
first job fast and lets the service run without outbound internet. Uses the
standard HF cache resolution (HF_HOME=/data/caches/hf per .env), and does
NOT need the gated facebook/sam-3d-objects checkpoints: when the mounted
pipeline.yaml is present the exact repo id(s) are read from it, otherwise
the known default is used.
"""
from __future__ import annotations

import os
import re
import sys
from typing import Any

# MoGe v1 weights used by the pipeline's depth model (public HF repo;
# matches upstream usage, see facebookresearch/sam-3d-objects issue #162).
DEFAULT_MOGE_REPOS = ["Ruicheng/moge-vitl"]

_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_NON_REPO_SUFFIXES = (".yaml", ".yml", ".ckpt", ".pt", ".safetensors", ".json", ".py")


def _looks_like_repo_id(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    if "${" in value:  # unresolved OmegaConf interpolation
        return False
    if value.lower().endswith(_NON_REPO_SUFFIXES):
        return False
    return bool(_HF_REPO_ID_RE.match(value))


def _repos_from_pipeline_yaml(config_path: str) -> list[str]:
    """Extract HF repo ids from the moge depth-model node of pipeline.yaml."""
    try:
        from omegaconf import OmegaConf

        config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=False)
    except Exception as exc:  # noqa: BLE001 - fall back to defaults
        print(f"[prefetch] could not parse {config_path}: {exc}", file=sys.stderr)
        return []

    repos: list[str] = []

    def visit(node: Any, in_moge_subtree: bool) -> None:
        if isinstance(node, dict):
            target = str(node.get("_target_", ""))
            is_moge = in_moge_subtree or target.split(".", 1)[0] == "moge"
            for value in node.values():
                if is_moge and _looks_like_repo_id(value):
                    if value not in repos:
                        repos.append(value)
                visit(value, is_moge)
        elif isinstance(node, list):
            for item in node:
                visit(item, in_moge_subtree)

    visit(config, False)
    return repos


def main() -> int:
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        os.makedirs(hf_home, exist_ok=True)

    checkpoint_dir = os.environ.get("OBJECTS_CHECKPOINT_DIR", "/models/objects/hf")
    config_path = os.path.join(checkpoint_dir, "pipeline.yaml")
    repos: list[str] = []
    if os.path.isfile(config_path):
        repos = _repos_from_pipeline_yaml(config_path)
        if repos:
            print(f"[prefetch] repo ids from {config_path}: {repos}", flush=True)
    if not repos:
        repos = list(DEFAULT_MOGE_REPOS)
        print(f"[prefetch] using default repo ids: {repos}", flush=True)

    from huggingface_hub import snapshot_download

    ok = True
    for repo_id in repos:
        print(f"[prefetch] downloading {repo_id} ...", flush=True)
        try:
            local_path = snapshot_download(repo_id=repo_id)
            print(f"[prefetch] {repo_id} -> {local_path}", flush=True)
        except Exception as exc:  # noqa: BLE001 - report every repo before failing
            ok = False
            print(f"[prefetch] FAILED {repo_id}: {exc}", file=sys.stderr, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
