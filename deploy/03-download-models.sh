#!/usr/bin/env bash
#
# 03-download-models.sh — (VM 안에서 실행) 모델 체크포인트 다운로드 + 보조 가중치 프리페치
#
# 하는 일:
#   1) huggingface_hub CLI 설치
#   2) facebook/sam-3d-objects      → /var/sam3d/models/objects/hf   (게이트: 사전 승인 필요)
#   3) facebook/sam-3d-body-dinov3  → /var/sam3d/models/body/sam-3d-body-dinov3 (게이트: 사전 승인 필요)
#   4) SAM 2.1 hiera_large .pt      → /var/sam3d/models/sam2/        (공개, wget)
#   5) docker compose run 으로 각 서비스의 prefetch 실행 (MoGe/ViTDet/dinov3 캐시 채우기)
#
# 사용 예:
#   HF_TOKEN=hf_xxxxxxxx ./deploy/03-download-models.sh
set -euo pipefail

# ---------------- 설정 (환경변수로 덮어쓰기 가능) ----------------
MODELS_DIR="${MODELS_DIR:-/var/sam3d/models}"
COMPOSE_PROFILES="${COMPOSE_PROFILES:-full}"    # full | objects | body — 프리페치 대상 결정
SAM2_URL="${SAM2_URL:-https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="${SERVER_DIR:-$(dirname "$SCRIPT_DIR")/server}"

SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then
  SUDO="sudo"
fi

echo "=============================================================="
echo " SAM 3D 모델 다운로드"
echo "   대상 디렉터리 : ${MODELS_DIR}"
echo ""
echo " [중요] 아래 두 Hugging Face 저장소는 게이트(수동 승인) 저장소입니다."
echo "        HF 웹사이트에 로그인한 계정으로 각 페이지에서 'Request access' 를"
echo "        미리 신청하고 승인받아야 합니다 (승인까지 수일 걸릴 수 있음):"
echo "          - https://huggingface.co/facebook/sam-3d-objects"
echo "          - https://huggingface.co/facebook/sam-3d-body-dinov3"
echo "        승인된 계정의 액세스 토큰을 HF_TOKEN 환경변수로 넘겨 실행하세요."
echo "=============================================================="

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "[오류] HF_TOKEN 이 설정되어 있지 않습니다." >&2
  echo "       HF_TOKEN=hf_xxxx ./deploy/03-download-models.sh 형태로 실행하세요." >&2
  exit 1
fi
export HF_TOKEN

if [[ ! -d "$MODELS_DIR" ]] || [[ ! -w "$MODELS_DIR" ]]; then
  echo "[오류] ${MODELS_DIR} 에 쓸 수 없습니다. 먼저 ./deploy/02-setup-vm.sh 를 실행하세요." >&2
  exit 1
fi

# ---------------- 1) huggingface_hub CLI ----------------
echo "[설치] huggingface_hub CLI..."
python3 -m pip install -U "huggingface_hub[cli]" >/dev/null 2>&1 \
  || python3 -m pip install --user -U "huggingface_hub[cli]" >/dev/null
export PATH="$HOME/.local/bin:$PATH"

if command -v hf >/dev/null 2>&1; then
  HF_CMD=(hf)
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_CMD=(huggingface-cli)
else
  echo "[오류] hf / huggingface-cli 명령을 찾을 수 없습니다 (PATH 확인)." >&2
  exit 1
fi

hf_download() {
  if ! "${HF_CMD[@]}" download "$@"; then
    echo "[오류] Hugging Face 다운로드 실패." >&2
    echo "       - 해당 저장소 접근 승인이 아직 안 났거나(게이트)," >&2
    echo "       - HF_TOKEN 이 잘못되었을 수 있습니다. 위 안내의 URL에서 승인 상태를 확인하세요." >&2
    return 1
  fi
}

# ---------------- 2) SAM 3D Objects ----------------
OBJECTS_DIR="$MODELS_DIR/objects/hf"
if [[ -f "$OBJECTS_DIR/pipeline.yaml" ]]; then
  echo "[건너뜀] SAM 3D Objects 체크포인트가 이미 있습니다: ${OBJECTS_DIR}"
else
  echo "[다운로드] facebook/sam-3d-objects → ${OBJECTS_DIR} (수 GB, 시간이 걸립니다)"
  TMP_DIR="$MODELS_DIR/objects/hf-download"
  mkdir -p "$MODELS_DIR/objects"
  hf_download --repo-type model --local-dir "$TMP_DIR" --max-workers 1 facebook/sam-3d-objects
  # upstream doc/setup.md 그대로: 레포 안의 checkpoints/ 하위 폴더를 한 단계 끌어올린다.
  # 결과: ${OBJECTS_DIR}/pipeline.yaml + 9개 모델 파일 (pipeline.yaml 내 경로가 이 기준)
  if [[ ! -d "$TMP_DIR/checkpoints" ]]; then
    echo "[오류] 다운로드 결과에 checkpoints/ 폴더가 없습니다: ${TMP_DIR}" >&2
    exit 1
  fi
  rm -rf "$OBJECTS_DIR"
  mv "$TMP_DIR/checkpoints" "$OBJECTS_DIR"
  rm -rf "$TMP_DIR"
  echo "[완료] SAM 3D Objects → ${OBJECTS_DIR}"
fi

# ---------------- 3) SAM 3D Body ----------------
BODY_DIR="$MODELS_DIR/body/sam-3d-body-dinov3"
if [[ -f "$BODY_DIR/model.ckpt" && -f "$BODY_DIR/assets/mhr_model.pt" ]]; then
  echo "[건너뜀] SAM 3D Body 체크포인트가 이미 있습니다: ${BODY_DIR}"
else
  echo "[다운로드] facebook/sam-3d-body-dinov3 → ${BODY_DIR} (~2.8GB)"
  mkdir -p "$MODELS_DIR/body"
  hf_download facebook/sam-3d-body-dinov3 --local-dir "$BODY_DIR"
  echo "[완료] SAM 3D Body → ${BODY_DIR}"
fi

# ---------------- 4) SAM 2.1 checkpoint ----------------
SAM2_PT="$MODELS_DIR/sam2/sam2.1_hiera_large.pt"
if [[ -f "$SAM2_PT" ]]; then
  echo "[건너뜀] SAM 2.1 체크포인트가 이미 있습니다: ${SAM2_PT}"
else
  echo "[다운로드] SAM 2.1 hiera_large → ${SAM2_PT} (~900MB, 공개 저장소)"
  mkdir -p "$MODELS_DIR/sam2"
  wget -O "${SAM2_PT}.tmp" "$SAM2_URL"
  mv "${SAM2_PT}.tmp" "$SAM2_PT"
  echo "[완료] SAM 2.1 → ${SAM2_PT}"
fi

# ---------------- 5) 보조 가중치 프리페치 (컨테이너 안에서) ----------------
# MoGe(HF), ViTDet(dl.fbaipublicfiles), dinov3 허브 코드 등을 /data/caches 볼륨에 미리 받는다.
if [[ ! -f "$SERVER_DIR/docker-compose.yml" ]]; then
  echo "[오류] ${SERVER_DIR}/docker-compose.yml 을 찾을 수 없습니다." >&2
  exit 1
fi
if [[ ! -f "$SERVER_DIR/.env" ]]; then
  cp "$SERVER_DIR/.env.example" "$SERVER_DIR/.env"
  echo "[생성] ${SERVER_DIR}/.env (.env.example 복사본) — API_KEY 를 꼭 바꾸세요!"
fi

DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then
  if $SUDO docker info >/dev/null 2>&1; then
    DOCKER=($SUDO docker)
  else
    echo "[오류] docker 데몬에 접근할 수 없습니다. ./deploy/02-setup-vm.sh 를 먼저 실행하세요." >&2
    exit 1
  fi
fi

PREFETCH_SERVICES=()
if [[ ",$COMPOSE_PROFILES," == *,full,* || ",$COMPOSE_PROFILES," == *,objects,* ]]; then
  PREFETCH_SERVICES+=(objects)
fi
if [[ ",$COMPOSE_PROFILES," == *,full,* || ",$COMPOSE_PROFILES," == *,body,* ]]; then
  PREFETCH_SERVICES+=(body)
fi

for svc in ${PREFETCH_SERVICES[@]+"${PREFETCH_SERVICES[@]}"}; do
  echo "[프리페치] ${svc} 서비스 보조 가중치 다운로드 (docker compose run)..."
  (cd "$SERVER_DIR" && "${DOCKER[@]}" compose run --rm "$svc" python -m app.prefetch)
done

echo ""
echo "=============================================================="
echo " 모델 준비 완료!"
echo ""
echo " 다음 단계:"
echo "   1) (선택) GCS 사용 시 로컬에서 ./deploy/04-gcs-setup.sh 실행 후 .env 수정"
echo "   2) 서비스 기동:"
echo "        cd ${SERVER_DIR} && ${DOCKER[*]} compose --profile ${COMPOSE_PROFILES%%,*} up -d"
echo "   3) 스모크 테스트:"
echo "        BASE_URL=http://<VM_IP> API_KEY=<키> IMAGE=<이미지경로> ./deploy/05-smoke-test.sh"
echo "=============================================================="
