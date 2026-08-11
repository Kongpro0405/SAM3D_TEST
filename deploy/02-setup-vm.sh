#!/usr/bin/env bash
#
# 02-setup-vm.sh — (VM 안에서 실행) Docker + NVIDIA 컨테이너 런타임 준비 및 이미지 빌드
#
# 하는 일:
#   1) nvidia-smi 로 GPU 드라이버 확인 (없으면 DLVM 설치 스크립트 시도)
#   2) docker / docker compose 플러그인 / nvidia-container-toolkit 설치 (없을 때만)
#   3) /var/sam3d/{data,models} 디렉터리 생성
#   4) server/ 에서 docker compose 이미지 빌드 (기본 프로파일: full)
#
# 사용 예:
#   ./deploy/02-setup-vm.sh
#   COMPOSE_PROFILES=body ./deploy/02-setup-vm.sh    # body 전용 (L4 등)
set -euo pipefail

# ---------------- 설정 (환경변수로 덮어쓰기 가능) ----------------
COMPOSE_PROFILES="${COMPOSE_PROFILES:-full}"     # full | objects | body (쉼표 구분 가능)
SAM3D_ROOT="${SAM3D_ROOT:-/var/sam3d}"
COMPOSE_PLUGIN_VERSION="${COMPOSE_PLUGIN_VERSION:-v2.29.7}"  # apt 설치 실패 시 수동 설치용

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="${SERVER_DIR:-$(dirname "$SCRIPT_DIR")/server}"

SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then
  SUDO="sudo"
fi

echo "=============================================================="
echo " SAM 3D VM 셋업"
echo "   서버 디렉터리 : ${SERVER_DIR}"
echo "   데이터 루트   : ${SAM3D_ROOT}"
echo "   빌드 프로파일 : ${COMPOSE_PROFILES}"
echo "=============================================================="

if [[ ! -f "$SERVER_DIR/docker-compose.yml" ]]; then
  echo "[오류] ${SERVER_DIR}/docker-compose.yml 을 찾을 수 없습니다." >&2
  echo "       저장소 루트에서 ./deploy/02-setup-vm.sh 로 실행했는지 확인하세요." >&2
  exit 1
fi

# ---------------- 1) GPU 드라이버 확인 ----------------
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  # DLVM은 install-nvidia-driver=True 메타데이터로 첫 부팅 때 자동 설치하지만,
  # 아직 안 끝났거나 실패했다면 이미지에 포함된 설치 스크립트를 직접 실행해 본다.
  if [[ -x /opt/deeplearning/install-driver.sh ]]; then
    echo "[설치] NVIDIA 드라이버 (/opt/deeplearning/install-driver.sh)..."
    $SUDO /opt/deeplearning/install-driver.sh
  fi
fi
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  echo "[오류] nvidia-smi 실행에 실패했습니다. GPU 드라이버가 아직 설치 중일 수 있습니다." >&2
  echo "       몇 분 뒤 다시 실행해 보고, 계속 실패하면 VM을 재부팅한 뒤 재시도하세요." >&2
  exit 1
fi
echo "[확인] GPU:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# ---------------- 2) docker / compose / nvidia-container-toolkit ----------------
if ! command -v docker >/dev/null 2>&1; then
  echo "[설치] Docker Engine (get.docker.com)..."
  curl -fsSL https://get.docker.com | $SUDO sh
fi
$SUDO systemctl enable --now docker >/dev/null 2>&1 || true

# 현재 사용자가 docker 그룹이 아니면 sudo 로 docker 실행
DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then
  if $SUDO docker info >/dev/null 2>&1; then
    DOCKER=($SUDO docker)
    echo "[참고] 현재 사용자가 docker 그룹에 없어 sudo 로 docker 를 실행합니다."
    echo "       원하면: sudo usermod -aG docker \$USER && 재로그인"
  else
    echo "[오류] docker 데몬에 접근할 수 없습니다. 'sudo systemctl status docker' 를 확인하세요." >&2
    exit 1
  fi
fi

if ! "${DOCKER[@]}" compose version >/dev/null 2>&1; then
  echo "[설치] docker compose 플러그인..."
  if ! { $SUDO apt-get update -qq && $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker-compose-plugin; }; then
    # apt 저장소에 플러그인이 없는 경우: 공식 바이너리를 직접 설치
    $SUDO mkdir -p /usr/local/lib/docker/cli-plugins
    $SUDO curl -fsSL \
      "https://github.com/docker/compose/releases/download/${COMPOSE_PLUGIN_VERSION}/docker-compose-linux-x86_64" \
      -o /usr/local/lib/docker/cli-plugins/docker-compose
    $SUDO chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
  fi
  "${DOCKER[@]}" compose version >/dev/null
fi
echo "[확인] $("${DOCKER[@]}" compose version)"

if ! command -v nvidia-ctk >/dev/null 2>&1; then
  echo "[설치] NVIDIA Container Toolkit..."
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | $SUDO gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | $SUDO tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  $SUDO apt-get update -qq
  $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nvidia-container-toolkit
fi

# docker 데몬에 nvidia 런타임이 등록되어 있지 않으면 등록 후 재시작
if ! "${DOCKER[@]}" info 2>/dev/null | grep -qi 'nvidia'; then
  echo "[설정] docker 에 nvidia 런타임 등록..."
  $SUDO nvidia-ctk runtime configure --runtime=docker
  $SUDO systemctl restart docker
fi
echo "[확인] nvidia-container-toolkit 준비 완료"

# ---------------- 3) 데이터/모델 디렉터리 ----------------
$SUDO mkdir -p "$SAM3D_ROOT/data" "$SAM3D_ROOT/models"
$SUDO chown -R "$(id -un):$(id -gn)" "$SAM3D_ROOT"
echo "[확인] ${SAM3D_ROOT}/data, ${SAM3D_ROOT}/models 준비 완료"

# ---------------- 4) .env 준비 + 이미지 빌드 ----------------
if [[ ! -f "$SERVER_DIR/.env" ]]; then
  cp "$SERVER_DIR/.env.example" "$SERVER_DIR/.env"
  echo "[생성] ${SERVER_DIR}/.env (.env.example 복사본)"
  echo "[경고] .env 의 API_KEY 를 반드시 무작위 값으로 바꾸세요!"
fi

PROFILE_ARGS=()
IFS=',' read -ra _profiles <<< "$COMPOSE_PROFILES"
for p in "${_profiles[@]}"; do
  PROFILE_ARGS+=(--profile "$p")
done

echo "[빌드] docker compose 이미지 빌드를 시작합니다 (프로파일: ${COMPOSE_PROFILES})."
echo "       objects 이미지는 CUDA 확장(flash-attn/pytorch3d/gsplat) 소스 빌드 때문에"
echo "       1시간 이상 걸릴 수 있습니다."
(cd "$SERVER_DIR" && "${DOCKER[@]}" compose "${PROFILE_ARGS[@]}" build)

echo ""
echo "=============================================================="
echo " 셋업 완료!"
echo ""
echo " 다음 단계:"
echo "   1) 모델 체크포인트 다운로드 (HF 승인 필요, 게이트 안내는 스크립트가 출력):"
echo "        HF_TOKEN=hf_xxx ./deploy/03-download-models.sh"
echo "   2) (선택) GCS 사용 시 로컬에서 ./deploy/04-gcs-setup.sh 실행 후 .env 수정"
echo "   3) 서비스 기동:"
echo "        cd ${SERVER_DIR} && ${DOCKER[*]} compose --profile ${COMPOSE_PROFILES%%,*} up -d"
echo "=============================================================="
