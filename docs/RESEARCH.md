# Upstream repo research (verified 2026-08-11)

Machine-verified facts gathered from the actual GitHub/HuggingFace sources by
parallel research agents. Items marked `UNVERIFIED:` could not be confirmed
from fetched content. This file backs docs/CONTRACT.md §6.

---

## SAM 3D Objects (facebookresearch/sam-3d-objects)

### Repo / checkpoints

https://github.com/facebookresearch/sam-3d-objects (paper: arXiv 2511.16624; HF checkpoints: https://huggingface.co/facebook/sam-3d-objects). Current default branch state verified 2026-08-11. Repo layout: demo.py, pyproject.toml, requirements{,.dev,.inference,.p3d}.txt, environments/default.yml, doc/setup.md, patching/hydra, notebook/{inference.py, demo_single_object.ipynb, demo_multi_object.ipynb, demo_3db_mesh_alignment.ipynb, demo_ss_encoder.ipynb}, sam3d_objects/ package. NO Dockerfile anywhere in the repo (verified via recursive git tree).

### Install

Verbatim from doc/setup.md (verified): Prereqs: "A linux 64-bits architecture" + "A NVIDIA GPU with at least 32 Gb of VRAM".
```bash
mamba env create -f environments/default.yml   # conda-forge env: python=3.11.0, full cuda-toolkit 12.1.1, gcc 12.4 (in-env compilers)
mamba activate sam3d-objects
export PIP_EXTRA_INDEX_URL="https://pypi.ngc.nvidia.com https://download.pytorch.org/whl/cu121"
pip install -e '.[dev]'
pip install -e '.[p3d]'   # "pytorch3d dependency on pytorch is broken, this 2-step approach solves it"
export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
pip install -e '.[inference]'
./patching/hydra   # downloads patched hydra/core/utils.py from https://raw.githubusercontent.com/gleize/hydra/78f00766.../hydra/core/utils.py (hydra PR #2863); asserts hydra.__version__ == "1.3.2"
```
Version pins (verified from requirements files): torch 2.5.1+cu121 (implied by torchaudio==2.5.1+cu121 and xformers==0.0.28.post3; torch itself is NOT listed explicitly), hydra-core==1.3.2, spconv-cu121==2.3.8, open3d==0.18.0, xatlas==0.0.9, pymeshfix==0.17.0, bpy==4.3.0 (Blender-as-pip, forces python 3.11), lightning==2.3.3, timm==0.9.16, "MoGe @ git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b" (last line of requirements.txt). requirements.p3d.txt: "pytorch3d @ git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47" + "flash_attn==2.8.3". requirements.inference.txt: "kaolin==0.17.0", "gsplat @ git+https://github.com/nerfstudio-project/gsplat.git@2323de5905d5e90e035f792fe65bad0fedd413e7", "seaborn==0.13.2", "gradio==5.49.0". Prebuilt wheel paths: kaolin from NVIDIA's find-links for torch-2.5.1_cu121; pytorch3d and gsplat are git commits that compile CUDA extensions at pip time (setup.md warns: build on a GPU node or you get "RuntimeError: Not compiled with GPU support" from PyTorch3D). No official Dockerfile; for Docker replicate the conda env or use a cu121 base image + set CUDA_HOME manually (see gotchas).

### Checkpoint access

HF repo id: facebook/sam-3d-objects. GATED = yes, manual approval ("Please be sure to provide your full legal name, date of birth, and full organization name with all corporate identifiers"); license tag "other" (SAM License); rejected in sanctioned jurisdictions; HF token required after approval (hf auth login). Exact commands from doc/setup.md:
```bash
pip install 'huggingface-hub[cli]<1.0'
TAG=hf
hf download --repo-type model --local-dir checkpoints/${TAG}-download --max-workers 1 facebook/sam-3d-objects
mv checkpoints/${TAG}-download/checkpoints checkpoints/${TAG}
rm -rf checkpoints/${TAG}-download
```
Resulting layout the code expects (workspace_dir = dirname of pipeline.yaml; all paths inside pipeline.yaml are relative to it): checkpoints/hf/pipeline.yaml plus (verified full HF file list) ss_generator.{ckpt,yaml}, ss_decoder.{ckpt,yaml}, ss_encoder.{ckpt,safetensors,yaml}, slat_generator.{ckpt,yaml}, slat_encoder.{ckpt,yaml}, slat_decoder_gs.{ckpt,yaml}, slat_decoder_gs_4.{ckpt,yaml}, slat_decoder_mesh.{ckpt,pt,yaml}. UNVERIFIED: the MoGe depth model weights are not in the HF repo listing — the pipeline's depth_model (MoGe) presumably pulls its own weights from HF hub on first run, so bake that into your Docker image cache.

### Inference API

Entry point is the `Inference` class in notebook/inference.py (not inside the pip package — demo.py does sys.path.append("notebook")). Verbatim from README.md/demo.py:
```python
import sys
sys.path.append("notebook")
from inference import Inference, load_image, load_single_mask
tag = "hf"
config_path = f"checkpoints/{tag}/pipeline.yaml"
inference = Inference(config_path, compile=False)
image = load_image("notebook/images/.../image.png")
mask = load_single_mask("notebook/images/...", index=14)
output = inference(image, mask, seed=42)
output["gs"].save_ply(f"splat.ply")
```
Verbatim internals of notebook/inference.py (class Inference): `config = OmegaConf.load(config_file); config.rendering_engine = "pytorch3d"  # overwrite to disable nvdiffrast; config.compile_model = compile; config.workspace_dir = os.path.dirname(config_file); check_hydra_safety(config, WHITELIST_FILTERS, BLACKLIST_FILTERS); self._pipeline: InferencePipelinePointMap = instantiate(config)` — i.e. pipeline.yaml is a hydra config instantiated via `hydra.utils.instantiate` into `sam3d_objects.pipeline.inference_pipeline_pointmap.InferencePipelinePointMap`. NOTE: notebook/inference.py module-level side effects: `os.environ["CUDA_HOME"] = os.environ["CONDA_PREFIX"]` (KeyError if no conda!) and `os.environ["LIDRA_SKIP_INIT"] = "true"`. `Inference.__call__(image, mask, seed=None, pointmap=None)` merges mask into alpha (`mask.astype(np.uint8)*255` -> 4th channel) then calls `self._pipeline.run(image, None, seed, stage1_only=False, with_mesh_postprocess=False, with_texture_baking=False, with_layout_postprocess=False, use_vertex_color=True, stage1_inference_steps=None, pointmap=pointmap)`. The full signature of `InferencePipelinePointMap.run` (sam3d_objects/pipeline/inference_pipeline_pointmap.py) is: `run(self, image, mask=None, seed=None, stage1_only=False, with_mesh_postprocess=True, with_texture_baking=True, with_layout_postprocess=False, use_vertex_color=False, stage1_inference_steps=None, stage2_inference_steps=None, use_stage1_distillation=False, use_stage2_distillation=False, pointmap=None, decode_formats=None, estimate_plane=False) -> dict`. For a SERVER wanting a textured GLB, bypass the wrapper's frozen kwargs and call `inference._pipeline.run(rgba_or_rgb, mask, seed, with_mesh_postprocess=True, with_texture_baking=True, use_vertex_color=False)` (this is exactly what the luffy-yu gist did). GLB assembly happens in `InferencePipeline.postprocess_slat_output` (sam3d_objects/pipeline/inference_pipeline.py), verbatim: `glb = postprocessing_utils.to_glb(outputs["gaussian"][0], outputs["mesh"][0], simplify=0.95, texture_size=1024, verbose=False, with_mesh_postprocess=..., with_texture_baking=..., use_vertex_color=..., rendering_engine=self.rendering_engine)` then `outputs["glb"] = glb; outputs["gs"] = outputs["gaussian"][0]`.

### Inputs / outputs

INPUT: RGB image as HxWx3 uint8 numpy (PIL accepted) + binary mask HxW bool/0-1 numpy of the SAME resolution (assert mask.shape[:2]==image.shape[:2]); mask is embedded as the alpha channel (mask*255) to form HxWx4 RGBA uint8 — an RGBA image alone also works (mask=None). `load_mask` does `mask = load_image(path) > 0`, taking the last channel if 3-dim, so any nonzero-=foreground PNG works. Masks on disk are named "{index}.png" in a folder for load_single_mask/load_masks. Pointmap is computed internally by the MoGe depth model (can be overridden via `pointmap=` arg). OUTPUT (in-memory dict, nothing auto-written to disk): "gs" / "gaussian"[0] -> Gaussian object (sam3d_objects/model/backbone/tdfy_dit/representations/gaussian/gaussian_model.py, sh_degree=0, methods save_ply(path)/load_ply(path)) = 3D Gaussian splat, standard 3DGS PLY on save; "mesh"[0] -> MeshExtractResult (torch tensors .vertices, .faces, .vertex_attrs[:, :3]=vertex colors); "glb" -> trimesh.Trimesh, ALREADY rotated z-up->y-up for GLB convention (with the demo wrapper defaults it is vertex-colored, no texture; with with_texture_baking=True it has UV + baked 1024px PBR texture); "gs_4"/"gaussian_4" -> optional lower-res gaussian; pose of object in camera frame: "rotation" (quaternion), "translation", "scale" (uniform, refine_scale averages channels), plus "coords", "downsample_factor", "pointmap" (HxWx3 cpu tensor), "pointmap_colors". stage1_only=True returns just voxel/pose. estimate_plane=True returns a ground-plane mesh in "glb". Multi-object: run per mask, then notebook's make_scene(*outputs) merges gaussians into camera-frame scene using rotation/translation/scale.

### Mesh / GLB export

GLB is FIRST-CLASS: `output["glb"]` is a `trimesh.Trimesh`; save with `output["glb"].export("model.glb")` (a commented-out `glb.export("sample.glb")` sits in inference_pipeline.py; the luffy-yu gist confirms this exact call works). `to_glb` (sam3d_objects/model/backbone/tdfy_dit/utils/postprocessing_utils.py, returns trimesh.Trimesh) has two modes: (a) demo-default (with_mesh_postprocess=False, with_texture_baking=False, use_vertex_color=True): raw decoder mesh + `mesh.visual.vertex_colors = vert_colors` — loads in Three.js via COLOR_0 (set material.vertexColors=true); (b) full quality (with_mesh_postprocess=True, with_texture_baking=True, use_vertex_color=False): pymeshfix hole-fill + simplify (0.95 ratio), xatlas UV parametrization, bakes a 1024x1024 texture by rendering the gaussian from 100 views (render_multiview) and optimizing, wraps in `trimesh.visual.material.PBRMaterial(roughnessFactor=1.0, baseColorTexture=texture, baseColorFactor=[255,255,255,255])` + TextureVisuals(uv=uvs) -> standard textured GLB, ideal for Three.js. OBJ/PLY also possible via trimesh's export. Gaussian splat: `output["gs"].save_ply("splat.ply")` (standard 3DGS PLY, sh_degree 0). Not a human model — no rig/skeleton (that's sam-3d-body). CAVEATS for textured path: (1) render_multiview defaults to gaussian backend "inria" = diff_gaussian_rasterization which is NOT in requirements (warning at import: "'diff_gaussian_rasterization' module cannot be imported, backend 'inria' won't be available") — either install the mip-splatting fork (mip-splatting/submodules/diff-gaussian-rasterization; needed because renderer sets use_mip_gaussian=True/kernel_size) or patch the backend to "gsplat" (maintainer weiyaowang endorsed this in issue #29); (2) bake_texture with rendering_engine="pytorch3d" (the wrapper's forced default) gives washed-out/gamma-incorrect texture (issue #75) — install nvdiffrast (also not in requirements) and pass rendering_engine="nvdiffrast" for correct colors.

### Hardware

Official (doc/setup.md): "A NVIDIA GPU with at least 32 Gb of VRAM". Field reports (issues #6/#30): 20GB GPU OOM'd; RTX 4080 16GB "ran fine" for one user (slow sparse-latent decode) but OOM'd for another; RTX 5080Ti 12GB took ~1 hour for demo.py (thrashing). Verified timing (luffy-yu gist, RTX 5090 32GB, torch 2.8/cu128): ~72 s per object end-to-end with mesh postprocess + texture baking ("~60s for generating mesh, and ~12s for baking texture"); splat-only path is faster. Meta's marketing claims "full textured reconstructions within seconds" (Roboflow blog) — no official per-GPU benchmark published. flash_attn backend auto-enabled only when GPU name contains A100/H100/H200 (set_attention_backend() at import of inference_pipeline.py). Verdict for your build: L4 24GB is BELOW the official 32GB floor and has an OOM report at 20GB — risky/UNVERIFIED (expect OOM or heavy tuning); A100 40GB is the sensible minimum for a production FastAPI server, and it also gets the flash_attn fast path. Peak memory is during forward; concurrent inferences on one GPU will OOM — serialize requests.

### License

Code AND weights: "SAM License" (repo LICENSE file, dated 2025-11-19; HF license tag "other"). Commercial use: permitted — grants a "non-exclusive, worldwide, non-transferable and royalty-free limited license" to "use, reproduce, distribute, copy, create derivative works of, and make modifications to the SAM Materials" with no non-commercial restriction and no MAU cap (unlike Llama licenses). Obligations: redistribute only under the same Agreement with a copy attached; acknowledge use in publications; comply with Trade Controls (no military/weapons/nuclear/espionage end uses, no sanctioned jurisdictions); no reverse engineering of the materials; patent-retaliation and litigation-termination clauses; you own your derivatives; AS-IS warranty disclaimer; California law. HF access requires per-user approval (name/DOB/org) — plan for the checkpoint download to happen with an approved account's token at image-build or volume-provision time; redistribution of weights inside your own infra is allowed under the license terms above.

### Gotchas

- No Dockerfile in the repo; official env is mamba/conda-forge with the full CUDA 12.1 toolkit installed IN the env (environments/default.yml) and in-env gcc 12.4. notebook/inference.py does os.environ["CUDA_HOME"] = os.environ["CONDA_PREFIX"] at import — in a non-conda Docker image this raises KeyError; set CONDA_PREFIX or patch, and always set LIDRA_SKIP_INIT=true (the module does it, but only if you import notebook/inference.py rather than the package directly).
- The public API lives in notebook/inference.py, NOT in the installed sam3d_objects package — your server must vendor that file (or reimplement its ~40 lines around InferencePipelinePointMap + hydra instantiate). It also imports gradio, seaborn, matplotlib, kaolin at module level just for visualization helpers — heavy imports you may want to strip for a server.
- torch is not pinned directly anywhere; it is dragged in as torch==2.5.1+cu121 via torchaudio==2.5.1+cu121/xformers==0.0.28.post3 with PIP_EXTRA_INDEX_URL=cu121. flash_attn==2.8.3 must match this torch/CUDA ABI (build or fetch matching wheel).
- ./patching/hydra is REQUIRED (hydra-core 1.3.2 + downloads a patched hydra/core/utils.py from a personal fork gleize/hydra at build time over the network) — vendor that file for reproducible Docker builds; it hard-fails if hydra != 1.3.2.
- Demo defaults do NOT produce a textured mesh: Inference.__call__ hardcodes with_mesh_postprocess=False, with_texture_baking=False, use_vertex_color=True, and Inference.__init__ hardcodes config.rendering_engine="pytorch3d". Call inference._pipeline.run(..., with_mesh_postprocess=True, with_texture_baking=True, use_vertex_color=False) for a production GLB.
- Texture baking dependencies are missing from requirements: (a) diff_gaussian_rasterization ("inria" backend, default of render_multiview; must be the mip-splatting fork because use_mip_gaussian=True) — or patch backend to "gsplat" which IS installed (maintainer-endorsed, issue #29); (b) nvdiffrast for correct texture colors — the pytorch3d rendering path bakes washed-out/gamma-wrong textures (issue #75).
- Build pytorch3d/gsplat/kaolin on a machine WITH a GPU (setup.md warns of 'RuntimeError: Not compiled with GPU support'); in Docker use a devel CUDA image and matching TORCH_CUDA_ARCH_LIST.
- Blackwell GPUs (RTX 5090) do not work with the official cu121 pins (issues #15, #62: CUBLAS_STATUS_INVALID_VALUE / crashes); the working recipe (luffy-yu gist) rebuilt everything on torch 2.8.0+cu128, pytorch3d 0.7.8, kaolin 0.18.0.
- VRAM: official minimum 32GB; 20GB card OOM'd (issue #6); 16GB reports conflict (issue #30); L4 24GB is unproven — prefer A100 40GB (also enables the flash_attn attention path which is keyed on GPU name A100/H100/H200).
- Checkpoints are gated on HF (manual approval, personal data required, sanctioned-jurisdiction rejections, some users report rejections — issue #82); the download is ~several GB across 9 model files; code expects them at checkpoints/<tag>/ next to pipeline.yaml, all paths in pipeline.yaml relative to workspace_dir.
- bpy==4.3.0 (Blender) pins python to exactly 3.11 and adds ~300MB — it is in core requirements.txt.
- Do not run concurrent inferences on one GPU (OOM); compile=True only pays off for batch serving (adds minutes of torch.compile warmup at startup; _warmup runs 3 dummy iterations).
- UNVERIFIED: MoGe depth-model weights are not in the facebook/sam-3d-objects HF listing — expect a runtime HF-hub download on first inference (pre-warm in Docker image).
- hydra instantiate of pipeline.yaml is guarded by a _target_ whitelist (only sam3d_objects/torch/torchvision/moge roots allowed) — if you relocate code, update WHITELIST_FILTERS in notebook/inference.py.

---

## SAM 3D Body (facebookresearch/sam-3d-body)

### Repo / checkpoints

https://github.com/facebookresearch/sam-3d-body (default branch: main; verified 2026-08-11). Companion model repo: https://github.com/facebookresearch/MHR (Momentum Human Rig). HF checkpoints: https://huggingface.co/facebook/sam-3d-body-dinov3 and https://huggingface.co/facebook/sam-3d-body-vith. Paper: arXiv 2602.15989. NOTE: repo has NO pyproject.toml/setup.py — it is not pip-installable; code is run from the repo root (demo.py uses pyrootutils to put the root on sys.path). Top-level layout: demo.py, INSTALL.md, sam_3d_body/ (package: build_models.py, sam_3d_body_estimator.py, models/, data/, visualization/, metadata/), tools/ (build_detector.py, build_sam.py, build_fov_estimator.py, vis_utils.py, cascade_mask_rcnn_vitdet_h_75ep.py), notebook/ (demo_human.ipynb, utils.py, images/), data/ (dataset scripts). No Dockerfile anywhere in the repo.

### Install

Verbatim from INSTALL.md (current main):
1) `conda create -n sam_3d_body python=3.11 -y && conda activate sam_3d_body`  (Python 3.11 is the documented version)
2) Install PyTorch "following the official instructions" — no pin in INSTALL.md, BUT per issue #85 torch 2.2.0 FAILS with `ImportError: cannot import name 'custom_fwd' from 'torch.amp'` (DINOv3 hub code uses the torch>=2.4 amp API); torch 2.4.0+cu121 is confirmed working by users in issues #85/#86. So: torch >= 2.4 with CUDA.
3) `pip install pytorch-lightning pyrender opencv-python yacs scikit-image einops timm dill pandas rich hydra-core hydra-submitit-launcher hydra-colorlog pyrootutils webdataset chump networkx==3.2.1 roma joblib seaborn wandb appdirs appnope ffmpeg cython jsonlines pytest xtcocotools loguru optree fvcore black pycocotools tensorboard huggingface_hub`  (only explicit pin: networkx==3.2.1)
4) Detector (default): `pip install 'git+https://github.com/facebookresearch/detectron2.git@a1ce2f9' --no-build-isolation --no-deps`  (pinned commit; MUST be installed after torch with these flags — see gotchas)
5) Optional FOV estimator: `pip install git+https://github.com/microsoft/MoGe.git`  (default fov_name="moge2" uses `from moge.model.v2 import MoGeModel; MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal")` — public HF repo, auto-downloaded)
6) Optional SAM3 detector/segmentor: `git clone https://github.com/facebookresearch/sam3.git && cd sam3 && pip install -e . && pip install decord psutil`
7) Optional SAM2 segmentor (only needed for --use_mask): NOT in INSTALL.md; tools/build_sam.py `load_sam2` does `sys.path.append(path)` and expects `{path}/checkpoints/sam2.1_hiera_large.pt` + config "configs/sam2.1/sam2.1_hiera_l.yaml", i.e. a cloned facebookresearch/sam2 repo with its checkpoint downloaded; pass it as --segmentor_path.
NOT required: pymomentum/mhr package (the MHR body model ships as a TorchScript file `mhr_model.pt` in the HF checkpoint repo; sam_3d_body/models/heads/mhr_head.py falls back to `torch.jit.load(mhr_model_path)` when `from mhr.mhr import MHR` is unavailable). No mmcv. detectron2 is required only for the default ViTDet detector — you can skip it entirely if you pass your own bboxes. pyrender/pyrender-EGL only needed for their visualization modules (sam_3d_body.visualization.renderer sets PYOPENGL_PLATFORM=egl), not for core inference: `from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator` imports no pyrender.

### Checkpoint access

HF repos (verified via HF API): `facebook/sam-3d-body-dinov3` and `facebook/sam-3d-body-vith`. Both are GATED with `"gated": "manual"` — you must click "request access" on the HF repo page (license acceptance; approval is manual and users report multi-day waits, issues #63/#104/#128; requests from sanctioned jurisdictions rejected per INSTALL.md). After approval, authenticate (`hf auth login` or HF_TOKEN env) and download exactly as README says: `hf download facebook/sam-3d-body-dinov3 --local-dir checkpoints/sam-3d-body-dinov3`. Resulting layout (exact file list+sizes from HF API): checkpoints/sam-3d-body-dinov3/{LICENSE (8.2KB), README.md, model.ckpt (2,109,129,346 B ~2.1GB), model_config.yaml (1.5KB), assets/mhr_model.pt (696,110,248 B ~0.7GB)}. `load_sam_3d_body` looks for model_config.yaml next to (or one dir above) model.ckpt. The programmatic path `load_sam_3d_body_hf(repo_id)` uses `huggingface_hub.snapshot_download(repo_id)` then joins `model.ckpt` and `assets/mhr_model.pt` — same token requirement. Extra assets fetched separately at runtime: (a) ViTDet-H detector weights auto-downloaded by detectron2 DetectionCheckpointer from `https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl` (hardcoded in tools/build_detector.py; ~2.5GB, no auth); (b) DINOv3 backbone CODE via `torch.hub.load("facebookresearch/dinov3", name, source="github", pretrained=False, ...)` at model construction (sam_3d_body/models/backbones/dinov3.py — code only, weights come from model.ckpt; needs internet or pre-baked TORCH_HOME hub cache in Docker); (c) MoGe2 `Ruicheng/moge-2-vitl-normal` from HF (public); (d) optional SAM2 checkpoint sam2.1_hiera_large.pt (manual); (e) optional SAM3 weights via sam3 lib (facebook/sam3 on HF is also gated). UNVERIFIED: third-party ungated mirror `jetjodh/sam-3d-body-dinov3` exists on HF — using it likely violates the gate terms; not recommended.

### Inference API

Entry point is `SAM3DBodyEstimator.process_one_image` (sam_3d_body/sam_3d_body_estimator.py). Package exports (sam_3d_body/__init__.py, verbatim): `from .sam_3d_body_estimator import SAM3DBodyEstimator; from .build_models import load_sam_3d_body, load_sam_3d_body_hf`.
README quickstart (verbatim):
```python
import cv2
import numpy as np
from notebook.utils import setup_sam_3d_body
from tools.vis_utils import visualize_sample_together
estimator = setup_sam_3d_body(hf_repo_id="facebook/sam-3d-body-dinov3")
img_bgr = cv2.imread("path/to/image.jpg")
outputs = estimator.process_one_image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
rend_img = visualize_sample_together(img_bgr, outputs, estimator.faces)
cv2.imwrite("output.jpg", rend_img.astype(np.uint8))
```
demo.py wiring (verbatim, lines 39-68): `model, model_cfg = load_sam_3d_body(args.checkpoint_path, device=device, mhr_path=mhr_path)`; then optional `HumanDetector(name=args.detector_name, device=device, path=detector_path)` (tools/build_detector.py), `HumanSegmentor(name=args.segmentor_name, ...)` (tools/build_sam.py), `FOVEstimator(name=args.fov_name, ...)` (tools/build_fov_estimator.py); then `estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg, human_detector=human_detector, human_segmentor=human_segmentor, fov_estimator=fov_estimator)`; loop: `outputs = estimator.process_one_image(image_path, bbox_thr=args.bbox_thresh, use_mask=args.use_mask)`.
Signature (verbatim): `def process_one_image(self, img: Union[str, np.ndarray], bboxes: Optional[np.ndarray] = None, masks: Optional[np.ndarray] = None, cam_int: Optional[np.ndarray] = None, det_cat_id: int = 0, bbox_thr: float = 0.5, nms_thr: float = 0.3, use_mask: bool = False, inference_type: str = "full")` — "full"=body+hand decoders, "body"=body decoder only (~2x faster), "hand"=hands only.
DETECTOR: the pipeline INCLUDES a person detector — default `vitdet` = detectron2 ViTDet-H cascade_mask_rcnn (config tools/cascade_mask_rcnn_vitdet_h_75ep.py, weights auto-downloaded); alternative `sam3` (text prompt "person", boxes enlarged 1.2x). A bbox per person is NOT required: if `bboxes` is passed, detector is skipped; if neither, the FULL IMAGE becomes one bbox (`boxes = np.array([0, 0, width, height]).reshape(1, 4)`). MULTIPLE PEOPLE: detector returns N boxes; `prepare_batch` (sam_3d_body/data/utils/prepare_batch.py) crops each box and stacks them into one batch with a person dimension (`batch["img"]` shape [1, N, 3, H, W]); a single model forward handles all N people; return value is a list of N per-person dicts (`for idx in range(batch["img"].shape[1]): all_out.append({...})`). If no humans detected it returns `[]`. cam_int: optional 3x3 intrinsics; else MoGe2 estimates FOV; else default `f = sqrt(h^2+w^2)`. FastAPI note: build the estimator directly with `load_sam_3d_body(...)` + `SAM3DBodyEstimator(...)` (as demo.py does) instead of `notebook.utils.setup_sam_3d_body`, to avoid importing pyrender/matplotlib.

### Inputs / outputs

INPUT: one RGB image — either a file path (loaded BGR internally via cv2) or an np.ndarray which MUST be RGB (code prints "####### Please make sure the input image is in RGB format"). Optional: `bboxes` np.ndarray (N,4) xyxy pixels; `masks` np.ndarray reshaped to (N,H,W,1) uint8 binary — external masks REQUIRE bboxes too (`assert bboxes is not None, "Mask-conditioned inference requires bboxes input!"`); `cam_int` (1,3,3). Supported demo extensions: jpg/jpeg/png/gif/bmp/tiff/webp. OUTPUT (in memory; nothing written to disk by the estimator): list of per-person dicts with keys (verbatim from sam_3d_body_estimator.py): `bbox` (4,), `focal_length` (scalar, px), `pred_keypoints_3d` (70,3 — MHR70 keypoint subset, meters), `pred_keypoints_2d` (70,2 px), `pred_vertices` (18439,3 float, meters, person-centric camera frame), `pred_cam_t` (3,) camera-frame translation (add to vertices to place the person: vis code does `pred_vertices + pred_cam_t`), `pred_pose_raw` (266 = 6D global rot + 260 continuous body pose), `global_rot` (euler), `body_pose_params` (133/136 MHR euler params), `hand_pose_params` (108 = 2x54 PCA), `scale_params` (28), `shape_params` (45), `expr_params` (72, always zeroed at inference), `mask`, `pred_joint_coords` (127,3 — full MHR skeleton joint positions, meters), `pred_global_rots` (127,3,3 global joint rotation matrices), `mhr_model_params` (full Momentum model params [trans*10, global rot, body pose, scales]); in "full" mode also `lhand_bbox`,`rhand_bbox`. Mesh topology: `estimator.faces` = (36874,3) int triangle indices (from `model.head_pose.faces`), constant MHR LOD-1 topology, 18439 vertices. Coordinate note: mhr_head flips y,z (`verts[..., [1, 2]] *= -1`) → OpenCV-style camera coords (x right, y down, z forward); their exporter applies a 180° rotation about X before saving (see export field) which yields y-up suitable for GLB/three.js. No texture/UVs, no color — untextured body mesh. Skeleton IS in the output (127 joints, positions + global rotations + the parametric MHR params), but no skinning weights are returned (open issue #105).

### Mesh / GLB export

No GLB/OBJ export helper in the repo; the only built-in export is PLY via trimesh in notebook/utils.py `save_mesh_results` (verbatim): `tmesh = renderer.vertices_to_trimesh(person_output["pred_vertices"], person_output["pred_cam_t"], LIGHT_BLUE); mesh_path = os.path.join(save_dir, f"{image_name}_mesh_{pid:03d}.ply"); tmesh.export(mesh_path)`. `Renderer.vertices_to_trimesh` (sam_3d_body/visualization/renderer.py, verbatim core): `mesh = trimesh.Trimesh(vertices.copy() + camera_translation, self.faces.copy(), vertex_colors=vertex_colors)` then `rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0]); mesh.apply_transform(rot)`. Since it is already a trimesh.Trimesh, GLB is one line: `tmesh.export("person.glb")` (trimesh writes valid glTF binary; `pip install trimesh` — trimesh is pulled in transitively but not listed in INSTALL.md, so add it explicitly). For your server, skip Renderer entirely: `m = trimesh.Trimesh(out["pred_vertices"] + out["pred_cam_t"], faces); m.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1,0,0])); m.export("p.glb")`; multi-person: put each person mesh in a `trimesh.Scene` and `scene.export("scene.glb")`. RIGGED OUTPUT: the raw export is a static (unrigged) mesh. The underlying MHR is a fully rigged parametric character (127-joint skeleton; output includes joint positions/rotations and full `mhr_model_params`), but this repo exposes no skinning weights and no rigged exporter. Options for rigged assets: (1) facebookresearch/MHR package (`pip install mhr`, or Pixi install + `pixi run download-assets`, pymomentum>=0.1.90) gives the full Character incl. LBS — drive it with the predicted shape/model params (issue #97 discusses initializing MHR from these outputs); MHR assets include an FBX (lod0.fbx, issue #53); (2) community fork segfaultExpress/sam-3d-body-fbxify exports armature-only FBX retargetable to MHR/Mixamo/Unity rigs (has its own Docker setup); (3) MHR repo ships MHR<->SMPL/SMPL-X conversion tools (tools/mhr_smpl_conversion) if you need SMPL-family rigs. For plain Three.js viewing of per-image reconstructions, static GLB from pred_vertices+faces is the straightforward path.

### Hardware

GPU: CUDA assumed throughout (estimator hardcodes `recursive_to(batch, "cuda")` — CPU runs need patching, see open PR/issue #81; CPU-offload PR #130 and MPS PR #125 unmerged). VRAM: no official number; maintainer-adjacent answer in issue #136 (closed): SAM 3D Body uses less VRAM than SAM 3D Objects' 32GB figure; "For most images, 24 GB might be sufficient" but "certain inputs push memory usage above 24 GB" (many detected people enlarge the person batch). Model sizes: DINOv3-H+ 840M params (ckpt 2.1GB) or ViT-H 631M; plus pipeline extras: ViTDet-H detector ~2.5GB weights, mhr_model.pt 0.7GB, MoGe2-ViT-L ~1.3GB, optional SAM2-large ~0.9GB. An L4 24GB should run the full single-image pipeline fine for typical photos (weights total well under 10GB); guard against OOM on crowd scenes by capping the number of detections/batching people in chunks, or swap ViTDet for a lighter detector. Speed (from issue #46 user reports): RTX 3090 ~2s first call then ~0.72s/image steady-state with cam_int provided; RTX 3060 ~4s full pipeline (~2s with inference_type="body", no detector/FOV); RTX 2080Ti ~9s/frame. The ViTDet detector and MoGe2 FOV calls dominate; a modified demo (dschoerk/sam3dbody-demo, linked from issue #46) reports near-10fps on a 4080 Super after replacing the detector. UNVERIFIED for L4 specifically: expect roughly 1.5-3s/image for the full default pipeline (L4 is compute-comparable to 3090 but lower bandwidth).

### License

Code AND weights: "SAM License" (custom Meta license, dated Nov 19 2025; LICENSE file in repo and in HF checkpoint repos; HF tag license:other/sam-license). Commercial use: PERMITTED — grants a "non-exclusive, worldwide, non-transferable and royalty-free limited license... to use, reproduce, distribute, copy, create derivative works of, and make modifications to the SAM Materials", plus a patent grant. Not OSI open source. Key conditions: redistribution (including derivatives) must be under the same Agreement with a copy attached; must acknowledge use in published research; no reverse engineering; compliance with Trade Controls — prohibited for military/warfare, nuclear, espionage, guns/illegal weapons, ITAR-subject activities; patent/IP litigation against Meta terminates the license; you indemnify Meta for third-party claims from your use; governed by California law; Meta may modify terms. HF access additionally geo-blocked in comprehensively sanctioned jurisdictions. Third-party components have their own licenses: detectron2/SAM2/SAM3 (Apache-2.0), MoGe (MIT), DINOv3 code (DINOv3 License), MHR package (check its repo).

### Gotchas

- torch pin: torch 2.2 breaks with ImportError 'custom_fwd' from torch.amp (issue #85) because the DINOv3 torch.hub code uses the torch>=2.4 amp API; use torch>=2.4 (2.4.0+cu121 user-confirmed).
- detectron2 must be installed AFTER torch with exactly `--no-build-isolation --no-deps` at pinned commit a1ce2f9; a torch-version-mismatched detectron2 build causes 'Segmentation fault (core dumped)' at inference (issue #86). In Docker, build detectron2 in the final image with the runtime torch, and set TORCH_CUDA_ARCH_LIST for the target GPU (8.9 for L4) since the build machine may lack a GPU.
- Repo is not a pip package (no pyproject.toml/setup.py; issues #43/#88 open): vendor the repo into your image and add its root to PYTHONPATH (demo.py relies on pyrootutils); imports `tools.*` and `notebook.utils` only work from the repo root.
- First model construction calls torch.hub.load('facebookresearch/dinov3', source='github', pretrained=False) — needs outbound internet at runtime or a pre-populated TORCH_HOME hub cache baked into the Docker image; the ViTDet weights (~2.5GB) are also auto-downloaded on first HumanDetector init from dl.fbaipublicfiles.com — pre-download both in the image build.
- 'The model and loaded state dict do not match exactly / missing keys in source state_dict' warning at load is EXPECTED (load_state_dict strict=False, issues #86/#114) — not an error.
- MHR loading quirk (sam_3d_body/models/heads/mhr_head.py): if the pip package `mhr` is importable it uses MHR.from_files (requires pymomentum + separately downloaded MHR assets) INSTEAD of the provided mhr_model.pt; the env var logic is inverted — setting MOMENTUM_ENABLED to ANY value disables momentum. For serving, simply don't install `mhr` (TorchScript fallback torch.jit.load(mhr_path) is used) — this is the intended demo path.
- process_one_image returns [] when the detector finds nobody; demo's visualize_sample_together then crashes with 'need at least one array to stack' (issue #89) — handle empty outputs in the server.
- np.ndarray input must be RGB; file-path input is handled internally as BGR. Passing BGR arrays silently degrades results.
- 'Mask-condition inference is not supported...' log just means no segmentor was configured (sam2 needs --segmentor_path pointing at a cloned sam2 repo with sam2.1_hiera_large.pt); harmless unless you pass use_mask=True (issue #89).
- External masks require matching bboxes (assert in estimator); notebook/utils.process_image_with_mask shows deriving the bbox from the mask via cv2.boundingRect.
- HF gate approval is manual and can take days (issues #63/#104/#128) — request access early; automate downloads with HF_TOKEN.
- Estimator hardcodes cuda (recursive_to(batch, 'cuda')) — CUDA-only out of the box (issue #81).
- pyrender/EGL is only needed for their visualization (renderer sets PYOPENGL_PLATFORM=egl); for a mesh-only FastAPI server import from sam_3d_body directly and skip tools.vis_utils/notebook.utils to avoid needing libEGL/OSMesa in the container — trimesh alone suffices for GLB export.
- Crowded images can push VRAM above 24GB since all detected people go through one batched forward (issue #136); cap detections or chunk the person batch on an L4.
- Output mesh coordinate frame is camera-relative with y/z flipped (OpenCV-style); apply the repo's own 180-degree X rotation (vertices_to_trimesh) to get y-up meshes for GLB/Three.js; open issue #132 asks about exactly this.
- expr_params are always zero (face expression disabled at inference; issue #98).
- inference_type='body' roughly halves latency vs 'full' (skips the two hand-decoder passes) at the cost of hand pose quality; passing cam_int (skipping MoGe2) saves ~0.5s/image (issue #46).

---

## SAM 2 — click-to-mask segmentation (facebookresearch/sam2)

### Repo / checkpoints

https://github.com/facebookresearch/sam2

### Install

Verified from README.md, INSTALL.md, setup.py (main branch, 2026-08-11).

Requirements (setup.py REQUIRED_PACKAGES, verbatim intent): python_requires=">=3.10.0"; torch>=2.5.1, torchvision>=0.20.1, numpy>=1.24.4, tqdm>=4.66.1, hydra-core>=1.3.2, iopath>=0.1.10, pillow>=9.4.0. INSTALL.md: "Linux with Python >= 3.10, PyTorch >= 2.5.1 and torchvision that matches the PyTorch installation"; CUDA toolkit matching the PyTorch CUDA version (typically 12.1) only needed if building the optional CUDA extension.

Official install (from README):
```bash
git clone https://github.com/facebookresearch/sam2.git && cd sam2
pip install -e .
# or with notebook deps:
pip install -e ".[notebooks]"
```
Also works without cloning (used in the official notebook): `pip install 'git+https://github.com/facebookresearch/sam2.git'`

CUDA extension (optional, only for mask post-processing — removing small holes/sprinkles; "You can still use SAM 2 for both image and video applications" without it):
- Skip it: `SAM2_BUILD_CUDA=0 pip install -e ".[notebooks]"`
- Force-build with errors raised: `SAM2_BUILD_ALLOW_ERRORS=0 pip install -v -e ".[notebooks]"`
By default it tries to build and silently falls back if compilation fails.

For the SAM 3D Objects pipeline, install SAM 2 in a separate step/venv or the same env — its only heavy dep is torch, and torch 2.5.1+cu121 (which sam-3d-objects pins via torchaudio==2.5.1+cu121 / spconv-cu121) satisfies torch>=2.5.1.

DO NOT `pip install sam2` from PyPI — see gotchas (third-party republish, not Meta).

### Checkpoint access

Fully open, NO gating, NO HF token, NO license click-through.

Path A — direct URLs (verbatim from checkpoints/download_ckpts.sh, main branch):
SAM2p1_BASE_URL="https://dl.fbaipublicfiles.com/segment_anything_2/092824"
- https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
- https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
- https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt
- https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
Commands: `cd checkpoints && ./download_ckpts.sh && cd ..` (uses wget or `curl -L -O`), or just `wget <url>` for the one you need.

Path B — Hugging Face (verified via https://huggingface.co/api/models/facebook/sam2.1-hiera-large: "gated": not gated, license tag apache-2.0). Repos: facebook/sam2.1-hiera-tiny / -small / -base-plus / -large. Each repo contains the original .pt (e.g. sam2.1_hiera_large.pt), the yaml config, plus transformers-format model.safetensors + config.json. `SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")` calls build_sam2_hf -> hf_hub_download of the .pt automatically (needs `pip install huggingface_hub`).

Config names the loader expects (verbatim HF_MODEL_ID_TO_FILENAMES in sam2/build_sam.py):
"facebook/sam2.1-hiera-tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt")
"facebook/sam2.1-hiera-small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt")
"facebook/sam2.1-hiera-base-plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt")
"facebook/sam2.1-hiera-large": ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt")
The config string is a Hydra resource name inside the installed sam2 package, NOT a filesystem path. Older SAM 2.0 ckpts also exist (base URL .../072824, configs/sam2/sam2_hiera_*.yaml) but use 2.1.

Resulting layout after download_ckpts.sh: ./checkpoints/sam2.1_hiera_{tiny,small,base_plus,large}.pt

### Inference API

All code below is quoted verbatim from the repo (main branch).

Build + predict (README "Image prediction" + notebooks/image_predictor_example.ipynb cell 18):
```python
import torch
import numpy as np
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

sam2_checkpoint = "../checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=device)
predictor = SAM2ImagePredictor(sam2_model)
```
Or one-liner from HF: `predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")` (from_pretrained is: `sam_model = build_sam2_hf(model_id, **kwargs); return cls(sam_model, **kwargs)`).

build_sam2 signature (sam2/build_sam.py): `def build_sam2(config_file, ckpt_path=None, device="cuda", mode="eval", hydra_overrides_extra=[], apply_postprocessing=True, **kwargs)` — hydra compose + instantiate, `torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]`, model.eval().

Single click -> mask (notebook cells 11/20/22/26, verbatim):
```python
if device.type == "cuda":
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

predictor.set_image(image)          # image: np.ndarray (HWC RGB) or PIL.Image

input_point = np.array([[500, 375]])   # (X, Y) pixels
input_label = np.array([1])            # 1 = foreground

masks, scores, logits = predictor.predict(
    point_coords=input_point,
    point_labels=input_label,
    multimask_output=True,
)
sorted_ind = np.argsort(scores)[::-1]
masks = masks[sorted_ind]; scores = scores[sorted_ind]; logits = logits[sorted_ind]
best_mask = masks[0]                   # HxW bool-ish array at original image size
```

Refinement with added clicks incl. background point (cells 37-38, verbatim):
```python
input_point = np.array([[500, 375], [1125, 625]])
input_label = np.array([1, 0])         # second click is background
mask_input = logits[np.argmax(scores), :, :]  # Choose the model's best mask
masks, scores, _ = predictor.predict(
    point_coords=input_point,
    point_labels=input_label,
    mask_input=mask_input[None, :, :],
    multimask_output=False,
)
```

predict signature (sam2/sam2_image_predictor.py, verbatim): `def predict(self, point_coords: Optional[np.ndarray] = None, point_labels: Optional[np.ndarray] = None, box: Optional[np.ndarray] = None, mask_input: Optional[np.ndarray] = None, multimask_output: bool = True, return_logits: bool = False, normalize_coords=True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]`. Box prompt: `box=input_box` with `input_box = np.array([425, 600, 700, 875])` (XYXY). Batched variants exist: `predictor.set_image_batch(img_batch)` / `predictor.predict_batch(pts_batch, labels_batch, box_batch=..., multimask_output=...)`.

multimask_output docstring (verbatim): "If true, the model will return three masks. For ambiguous input prompts (such as a single click), this will often produce better masks than a single prediction. If only a single mask is needed, the model's predicted quality score can be used to select the best mask." Note: returned masks are NOT score-sorted; you must argsort scores yourself. Internally masks binarized via `masks = masks > self.mask_threshold` (mask_threshold=0.0) unless return_logits=True, then `masks_np = masks.squeeze(0).float().detach().cpu().numpy()`.

### Inputs / outputs

Inputs (from sam2/sam2_image_predictor.py docstrings, verbatim where quoted):
- set_image: `image: Union[np.ndarray, Image]` — RGB image as HWC uint8 numpy array or PIL Image. Computes embeddings once; expensive step.
- point_coords: "A Nx2 array of point prompts to the model. Each point is in (X,Y) in pixels." (original-image pixel coordinates; normalize_coords=True handles scaling internally)
- point_labels: "A length N array of labels for the point prompts. 1 indicates a foreground point and 0 indicates a background point."
- box: "A length 4 array given a box prompt to the model, in XYXY format."
- mask_input: "A low resolution mask input to the model, typically coming from a previous prediction iteration. Has form 1xHxW, where for SAM, H=W=256." (feed logits[best][None] from previous predict for iterative clicking)

Outputs of predict (in-memory only, nothing written to disk), a tuple of 3 numpy arrays:
1. masks: "The output masks in CxHxW format, where C is the number of masks, and (H, W) is the original image size." C=3 when multimask_output=True, C=1 when False. Binary (thresholded at 0.0) unless return_logits=True.
2. iou_predictions/scores: length-C array of predicted mask quality; use np.argmax/argsort to pick the best.
3. low_res_masks: Cx256x256 logits, for mask_input on the next iteration.

Handoff to SAM 3D Objects (verified in sam-3d-objects notebook/inference.py): its `load_mask` does `mask = load_image(path); mask = mask > 0; if mask.ndim == 3: mask = mask[..., -1]` — i.e. it wants an HxW boolean array, loaded from a PNG where nonzero = foreground. Its pipeline then embeds the mask into the alpha channel: `merge_mask_to_rgba` does `mask.astype(np.uint8) * 255` and concatenates as the 4th channel. So from SAM 2: `binary = masks[np.argmax(scores)].astype(np.uint8) * 255; Image.fromarray(binary).save("0.png")` — or pass the boolean HxW array directly to sam-3d-objects' `inference(image, mask, seed=...)` in-process, skipping PNG entirely.

### Mesh / GLB export

Not applicable in the 3D sense — SAM 2 outputs 2D binary masks, not meshes, and has no rigging/skeleton. There is no built-in mask file exporter; you save the numpy mask yourself. For the SAM 3D Objects pipeline: pick `masks[np.argmax(scores)]` (HxW, values True/False), convert with `(mask.astype(np.uint8) * 255)` and write as a single-channel PNG via PIL/cv2, matching what sam-3d-objects' `load_mask` expects (any PNG where nonzero pixels = object). Mesh/GLB export happens downstream in sam-3d-objects, not here.

### Hardware

Any CUDA GPU; largest checkpoint (sam2.1_hiera_large) is 224.4M params (~900MB .pt file). UNVERIFIED exact VRAM figures (repo does not publish them), but with bfloat16 autocast the large model runs comfortably within ~6GB and tiny/small within ~2-3GB — trivial next to a SAM 3D Objects deployment GPU. Official speed table (README, verbatim numbers; "Speed measured on an A100 with `torch 2.5.1, cuda 12.4`" — these are end-to-end VIDEO frames/sec with compilation): sam2.1_hiera_tiny 38.9M / 91.2 FPS; sam2.1_hiera_small 46M / 84.8 FPS; sam2.1_hiera_base_plus 80.8M / 64.1 FPS; sam2.1_hiera_large 224.4M / 39.5 FPS.

Interactive-clicking cost model: set_image (image encoder) runs ONCE per image — roughly the inverse of the FPS above (~11ms tiny to ~25ms large on A100; a few hundred ms worst-case on a modest GPU without compile). Each subsequent click calls predict(), which runs only the prompt encoder + mask decoder — UNVERIFIED exact number but on the order of a few milliseconds per click on any server GPU. Recommendation: use sam2.1_hiera_large on a server GPU — per-click latency is decoder-bound and essentially identical across sizes, and the one-time set_image cost difference (~tens of ms) is imperceptible; drop to base_plus or small only if the GPU is heavily shared with the SAM 3D Objects model and VRAM is tight. Mask quality of the input mask directly affects SAM 3D reconstruction, favoring large.

### License

SAM 2 code and model weights: Apache License 2.0 (README: "The SAM 2 model checkpoints, SAM 2 demo code (front-end and back-end), and SAM 2 training code are licensed under Apache 2.0"; HF repos tagged apache-2.0; fonts in the demo under SIL OFL 1.1). Note the contrast: sam-3d-objects code+checkpoints are under the more restrictive "SAM License", but that does not affect SAM 2 usage.

### Gotchas

- PyPI 'sam2' package (v1.1.0) is a THIRD-PARTY republish by Jorge Insua (homepage github.com/JinsuaFeito-dev/segment-anything-2), not Meta, and predates/omits repo fixes — always install from git (facebookresearch/sam2), never `pip install sam2`.
- Never run Python from the PARENT directory of the cloned repo: sam2/build_sam.py raises RuntimeError('You're likely running Python from the parent directory of the sam2 repository...') because the repo dir shadows the installed `sam2` package.
- model_cfg strings like 'configs/sam2.1/sam2.1_hiera_l.yaml' are Hydra resource names resolved inside the installed sam2 package — passing a filesystem path to a yaml you downloaded fails with 'config not found'. Match config to checkpoint exactly (2.1 ckpt with 2.1 config); _load_checkpoint hard-fails (RuntimeError) on any missing/unexpected state-dict keys. Note the base-plus config filename contains a '+': sam2.1_hiera_b+.yaml.
- The custom CUDA extension is OPTIONAL — a warning about missing `_C` / 'Skipping the post-processing step' is benign (only skips hole/sprinkle removal in masks, 'typically doesn't affect results' per INSTALL.md). Install with SAM2_BUILD_CUDA=0 to skip nvcc entirely; if you do want it, CUDA_HOME must be set and nvcc must match the PyTorch CUDA version.
- predict(multimask_output=True) returns 3 masks NOT sorted by quality — you must `np.argsort(scores)[::-1]` (official notebook does exactly this) or take np.argmax(scores).
- Run inference under `torch.autocast('cuda', dtype=torch.bfloat16)` (README/notebook pattern); also enable TF32 on Ampere+ (torch.backends.cuda.matmul.allow_tf32 = True). Without bf16 autocast, latency and memory roughly double.
- torch>=2.5.1 required (setup.py); checkpoint loading uses torch.load(..., weights_only=True) with key ['model'], so very old torch versions fail.
- build_sam2(apply_postprocessing=True) silently appends hydra overrides enabling dynamic_multimask_via_stability (falls back to multimask when the single mask is unstable) — relevant if you see different masks than expected with multimask_output=False.
- The README FPS table is A100 VIDEO throughput with torch.compile — do not read it as per-click latency; per-click predict() cost is decoder-only and near-identical across model sizes once set_image is done.
- SAM 3D Objects handoff (verified from facebookresearch/sam-3d-objects main): the repo does NOT bundle or recommend any segmentation helper — no sam2/sam3 anywhere in requirements.txt or requirements.inference.txt, README never mentions how to produce masks, demo masks are precomputed PNGs under notebook/images/*/ loaded via load_single_mask/load_mask (mask = load_image(path) > 0, last channel if RGB). Its hosted demo (aidemos.meta.com Segment Anything playground) handles segmentation server-side only. So you DO need your own SAM 2 (or similar) service for click-to-mask; feed the resulting HxW bool array (or a 0/255 PNG) into inference(image, mask, seed=...).
- Alternative API: the HF repos also ship transformers-format weights (config.json + model.safetensors) usable via transformers Sam2Processor/Sam2Model — fine as a fallback, but the native SAM2ImagePredictor path above is what Meta documents and what matches the notebook prompts/refinement semantics.
