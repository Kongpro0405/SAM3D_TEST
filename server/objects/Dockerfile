# objects-api image: SAM 2 (click->mask) + SAM 3D Objects (image+mask -> 3D).
#
# Build context is server/ (see docker-compose.yml):
#   docker compose build objects
# The upstream repo ships no Dockerfile; this image recreates the official
# mamba env (python 3.11.0, in-env cuda-toolkit 12.1, gcc 12.4) with
# micromamba on a cu121 devel base, then follows doc/setup.md pip steps in
# their exact order. torch resolves to 2.5.1+cu121 via the pinned
# torchaudio/xformers and the cu121 extra index.

FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

# curl: compose healthcheck; X/GL libs: opencv/open3d/bpy runtime imports.
RUN apt-get update && apt-get install -y --no-install-recommends \
        bzip2 ca-certificates curl git \
        libegl1 libgl1 libglib2.0-0 libgomp1 libice6 libsm6 libusb-1.0-0 \
        libxext6 libxfixes3 libxi6 libxkbcommon0 libxrender1 libxxf86vm1 \
    && rm -rf /var/lib/apt/lists/*

ENV MAMBA_ROOT_PREFIX=/opt/micromamba
RUN curl -L https://micro.mamba.pm/api/micromamba/linux-64/latest \
        | tar -xj -C /usr/local bin/micromamba

RUN git clone --depth 1 https://github.com/facebookresearch/sam-3d-objects.git /opt/sam-3d-objects

RUN micromamba create -y -f /opt/sam-3d-objects/environments/default.yml \
    && micromamba clean -a -y

# Wheel sources per doc/setup.md + contract. CUDA_HOME points at the env's
# cuda-toolkit; FORCE_CUDA + TORCH_CUDA_ARCH_LIST make pytorch3d/gsplat
# compile CUDA kernels for A100(8.0)/RTX30-40(8.6)/L4-RTX40(8.9) on a
# GPU-less build machine.
ENV PIP_EXTRA_INDEX_URL="https://pypi.ngc.nvidia.com https://download.pytorch.org/whl/cu121" \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9" \
    CUDA_HOME=/opt/micromamba/envs/sam3d-objects \
    FORCE_CUDA=1

WORKDIR /opt/sam-3d-objects

# doc/setup.md step 1: core + dev deps (drags torch 2.5.1+cu121).
RUN micromamba run -n sam3d-objects pip install --no-cache-dir -e '.[dev]'

# flash-attn (required by the p3d extra): try the prebuilt Dao-AILab wheel
# first (cu12 / torch2.5 / cp311 / pre-cxx11 ABI matches torch 2.5.1+cu121
# official wheels), fall back to a bounded source build.
RUN micromamba run -n sam3d-objects pip install --no-cache-dir \
        "flash-attn @ https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl" \
    || ( micromamba run -n sam3d-objects pip install --no-cache-dir ninja packaging psutil \
         && MAX_JOBS=4 micromamba run -n sam3d-objects pip install --no-cache-dir --no-build-isolation flash-attn==2.8.3 )

# doc/setup.md step 2: pytorch3d (+ flash_attn pin, already satisfied above).
RUN micromamba run -n sam3d-objects pip install --no-cache-dir -e '.[p3d]'

# doc/setup.md step 3: inference extras (kaolin wheel via find-links, gsplat).
ENV PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
RUN micromamba run -n sam3d-objects pip install --no-cache-dir -e '.[inference]'

# nvdiffrast from git for correct texture-bake colors (upstream issue #75);
# it JIT-compiles its CUDA kernels at first use with the in-env nvcc/gcc.
RUN micromamba run -n sam3d-objects pip install --no-cache-dir \
        "git+https://github.com/NVlabs/nvdiffrast.git"

# SAM 2 from Meta's git — NEVER `pip install sam2` (PyPI is a third-party
# republish). The optional CUDA extension is skipped: it only affects mask
# hole/sprinkle post-processing.
RUN SAM2_BUILD_CUDA=0 micromamba run -n sam3d-objects pip install --no-cache-dir --no-build-isolation \
        "git+https://github.com/facebookresearch/sam2.git"

# API layer + shared sam3d_common package (build context is server/).
COPY objects/requirements.api.txt /app/requirements.api.txt
RUN micromamba run -n sam3d-objects pip install --no-cache-dir -r /app/requirements.api.txt
COPY common /app/common
RUN micromamba run -n sam3d-objects pip install --no-cache-dir /app/common

# Hydra patch, LAST so no later pip step can clobber it: overwrite
# site-packages hydra/core/utils.py with the vendored copy of the gleize
# fork file (equivalent of upstream ./patching/hydra, no network fetch).
COPY objects/vendor/hydra_utils_patched.py /opt/patches/hydra_utils_patched.py
RUN micromamba run -n sam3d-objects python -c "import hydra, os, shutil; v = hydra.__version__; assert v == '1.3.2', f'expected hydra 1.3.2, got {v}'; dst = os.path.join(os.path.dirname(hydra.__file__), 'core', 'utils.py'); shutil.copyfile('/opt/patches/hydra_utils_patched.py', dst); print('hydra patched:', dst)"

COPY objects/app /app/app
WORKDIR /app

# CONDA_PREFIX (needed for CUDA_HOME at import) is provided by
# `micromamba run` in the ENTRYPOINT. Cache paths land on the /data volume.
ENV LIDRA_SKIP_INIT=true \
    HF_HOME=/data/caches/hf \
    TORCH_HOME=/data/caches/torch \
    TORCH_EXTENSIONS_DIR=/data/caches/torch_extensions \
    PYTHONUNBUFFERED=1

EXPOSE 8001
# ENTRYPOINT provides only the env wrapper; the server command lives in CMD so
# `docker compose run --rm objects python -m app.prefetch` (deploy step 03)
# replaces uvicorn while still running inside the micromamba env.
ENTRYPOINT ["micromamba", "run", "-n", "sam3d-objects"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
