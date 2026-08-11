# SAM 3D Body service (body-api, :8002)
# Build context: server/ (so common/ can be copied). Devel base: nvcc is
# required to compile detectron2's CUDA ops.
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common gnupg ca-certificates curl wget git \
        build-essential libgl1 libglib2.0-0 \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3.11 -m venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"

RUN pip install --upgrade pip setuptools wheel

# User-confirmed working combo for sam-3d-body (issues #85/#86). numpy<2 keeps
# ABI compat with the prebuilt cp311 wheels below and the detectron2 build.
RUN pip install --index-url https://download.pytorch.org/whl/cu121 \
        --extra-index-url https://pypi.org/simple \
        torch==2.4.0+cu121 torchvision==0.19.0+cu121 "numpy<2"

# INSTALL.md pip list, verbatim (only explicit upstream pin: networkx==3.2.1).
RUN pip install \
        pytorch-lightning pyrender opencv-python yacs scikit-image einops timm dill \
        pandas rich hydra-core hydra-submitit-launcher hydra-colorlog pyrootutils \
        webdataset chump networkx==3.2.1 roma joblib seaborn wandb appdirs appnope \
        ffmpeg cython jsonlines pytest xtcocotools loguru optree fvcore black \
        pycocotools tensorboard huggingface_hub

# detectron2 MUST be installed after torch, at the pinned commit, with exactly
# --no-build-isolation --no-deps (a torch-mismatched build segfaults at
# inference). ninja speeds up the CUDA build; cloudpickle is a detectron2
# runtime dep that --no-deps skips.
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9"
RUN pip install ninja cloudpickle \
    && pip install --no-build-isolation --no-deps \
        "git+https://github.com/facebookresearch/detectron2.git@a1ce2f9"

# trimesh: GLB export (transitive-only upstream, pinned explicitly here);
# MoGe: FOVEstimator name="moge2".
RUN pip install trimesh "git+https://github.com/microsoft/MoGe.git"

# The repo is not pip-installable: run from a clone on PYTHONPATH
# (imports sam_3d_body, tools.build_detector, tools.build_fov_estimator).
RUN git clone --depth 1 https://github.com/facebookresearch/sam-3d-body.git /opt/sam-3d-body
ENV PYTHONPATH=/opt/sam-3d-body

# Cache locations (HF_HOME, TORCH_HOME, FVCORE_CACHE) come from compose env.

WORKDIR /app
COPY common /app/common
RUN pip install /app/common

COPY body/requirements.api.txt /app/requirements.api.txt
RUN pip install -r /app/requirements.api.txt

COPY body/app /app/app

EXPOSE 8002
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002"]
