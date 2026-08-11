#!/usr/bin/env bash
#
# 01-create-vm.sh — SAM 3D 추론 서버용 GCP GPU VM 생성 (로컬 워크스테이션에서 실행)
#
# Deep Learning VM 이미지(common-cu121-debian-11)로 GPU VM을 만들고,
# HTTP(:80) 방화벽 규칙을 추가합니다. 이미 존재하는 리소스는 건너뜁니다(멱등).
#
# 사용 예:
#   PROJECT_ID=my-project ./01-create-vm.sh
#   GPU=l4 SPOT=true SOURCE_RANGES=203.0.113.0/24 ./01-create-vm.sh
set -euo pipefail

# ---------------- 설정 (환경변수로 덮어쓰기 가능) ----------------
PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
# A100(a2-highgpu-1g) 가용 존 예시: asia-northeast3-a/b(서울), asia-northeast1-a/c(도쿄),
#   us-central1-a/b/c/f, us-east1-b, us-west1-b, europe-west4-a/b
# L4(g2-standard-8)   가용 존 예시: asia-northeast3-a/b, us-central1-a/b, europe-west4-a/b/c
ZONE="${ZONE:-asia-northeast3-a}"
VM_NAME="${VM_NAME:-sam3d-vm}"
GPU="${GPU:-a100}"                            # a100 | l4
DISK_GB="${DISK_GB:-300}"
SPOT="${SPOT:-false}"                         # true → 스팟(선점형) VM: 저렴하지만 언제든 중지될 수 있음
SOURCE_RANGES="${SOURCE_RANGES:-0.0.0.0/0}"   # :80 접근 허용 CIDR (쉼표 구분)
FIREWALL_RULE="${FIREWALL_RULE:-allow-sam3d-http}"
NETWORK_TAG="sam3d-server"
IMAGE_FAMILY="${IMAGE_FAMILY:-common-cu121-debian-11}"
IMAGE_PROJECT="${IMAGE_PROJECT:-deeplearning-platform-release}"

case "$GPU" in
  a100)
    # a2-highgpu-1g 은 A100 40GB 1장이 기본 포함 — --accelerator 불필요
    MACHINE_TYPE="${MACHINE_TYPE:-a2-highgpu-1g}"
    ACCELERATOR_ARGS=()
    ;;
  l4)
    MACHINE_TYPE="${MACHINE_TYPE:-g2-standard-8}"
    ACCELERATOR_ARGS=(--accelerator=type=nvidia-l4,count=1)
    ;;
  *)
    echo "[오류] GPU 값은 a100 또는 l4 여야 합니다. (현재: ${GPU})" >&2
    exit 1
    ;;
esac

if [[ -z "$PROJECT_ID" ]]; then
  echo "[오류] PROJECT_ID 가 비어 있습니다. PROJECT_ID=<프로젝트ID> 로 지정하거나" >&2
  echo "       gcloud config set project <프로젝트ID> 를 먼저 실행하세요." >&2
  exit 1
fi

if [[ "$SPOT" == "true" ]]; then
  PROVISION_ARGS=(--provisioning-model=SPOT --instance-termination-action=STOP)
else
  # GPU VM은 라이브 마이그레이션이 불가하므로 TERMINATE 필수
  PROVISION_ARGS=(--maintenance-policy=TERMINATE)
fi

echo "=============================================================="
echo " SAM 3D GPU VM 생성"
echo "   프로젝트     : ${PROJECT_ID}"
echo "   존           : ${ZONE}"
echo "   VM 이름      : ${VM_NAME}"
echo "   머신 타입    : ${MACHINE_TYPE} (GPU=${GPU})"
echo "   부팅 디스크  : ${DISK_GB}GB pd-ssd"
echo "   이미지       : ${IMAGE_FAMILY} (${IMAGE_PROJECT}) + NVIDIA 드라이버 자동 설치"
echo "   스팟 VM      : ${SPOT}"
echo "   방화벽(:80)  : ${SOURCE_RANGES} → 태그 ${NETWORK_TAG}"
echo "=============================================================="
if [[ "$SOURCE_RANGES" == "0.0.0.0/0" ]]; then
  echo "[경고] :80 포트가 전 세계에 열립니다. 운영 환경에서는 반드시"
  echo "       SOURCE_RANGES=<사무실/클라이언트 IP CIDR> 로 제한하세요."
fi
if [[ "$GPU" == "l4" ]]; then
  echo "[참고] L4 24GB는 body 전용 프로파일에는 충분하지만, SAM 3D Objects의"
  echo "       공식 최소 사양(VRAM 32GB)에는 못 미칩니다(OOM 가능). full 프로파일은 A100 권장."
fi

# ---------------- 방화벽 규칙 (멱등) ----------------
if gcloud compute firewall-rules describe "$FIREWALL_RULE" --project "$PROJECT_ID" >/dev/null 2>&1; then
  echo "[건너뜀] 방화벽 규칙 ${FIREWALL_RULE} 이(가) 이미 존재합니다."
else
  echo "[생성] 방화벽 규칙 ${FIREWALL_RULE} (tcp:80, source=${SOURCE_RANGES})"
  gcloud compute firewall-rules create "$FIREWALL_RULE" \
    --project "$PROJECT_ID" \
    --direction=INGRESS \
    --action=ALLOW \
    --rules=tcp:80 \
    --target-tags="$NETWORK_TAG" \
    --source-ranges="$SOURCE_RANGES"
fi

# ---------------- VM 생성 (멱등) ----------------
if gcloud compute instances describe "$VM_NAME" --project "$PROJECT_ID" --zone "$ZONE" >/dev/null 2>&1; then
  echo "[건너뜀] VM ${VM_NAME} 이(가) 이미 존재합니다 (${ZONE})."
else
  echo "[생성] VM ${VM_NAME} ... (GPU 쿼터 부족 시 IAM > 할당량에서 NVIDIA A100/L4 GPU 쿼터를 먼저 요청하세요)"
  gcloud compute instances create "$VM_NAME" \
    --project "$PROJECT_ID" \
    --zone "$ZONE" \
    --machine-type "$MACHINE_TYPE" \
    ${ACCELERATOR_ARGS[@]+"${ACCELERATOR_ARGS[@]}"} \
    --image-family "$IMAGE_FAMILY" \
    --image-project "$IMAGE_PROJECT" \
    --boot-disk-size "${DISK_GB}GB" \
    --boot-disk-type pd-ssd \
    --metadata install-nvidia-driver=True \
    --scopes cloud-platform \
    --tags "$NETWORK_TAG" \
    ${PROVISION_ARGS[@]+"${PROVISION_ARGS[@]}"}
fi

EXTERNAL_IP="$(gcloud compute instances describe "$VM_NAME" \
  --project "$PROJECT_ID" --zone "$ZONE" \
  --format='get(networkInterfaces[0].accessConfigs[0].natIP)' 2>/dev/null || true)"

echo ""
echo "=============================================================="
echo " 완료! 외부 IP: ${EXTERNAL_IP:-<아직 없음>}"
echo ""
echo " 다음 단계:"
echo "   1) 첫 부팅 시 NVIDIA 드라이버가 자동 설치됩니다(수 분 소요). 잠시 기다린 뒤 접속:"
echo "        gcloud compute ssh ${VM_NAME} --project ${PROJECT_ID} --zone ${ZONE}"
echo "   2) VM 안에서 이 저장소를 복제(또는 복사)한 뒤:"
echo "        git clone <이 저장소 URL> sam3d && cd sam3d"
echo "        ./deploy/02-setup-vm.sh          # Docker/NVIDIA 런타임 + 이미지 빌드"
echo "        HF_TOKEN=hf_xxx ./deploy/03-download-models.sh   # 모델 체크포인트 다운로드"
echo "   3) 로컬에서 GCS 버킷/권한 설정:"
echo "        PROJECT_ID=${PROJECT_ID} ZONE=${ZONE} VM_NAME=${VM_NAME} ./deploy/04-gcs-setup.sh"
echo "   4) VM 안에서 서비스 기동 후 스모크 테스트:"
echo "        cd server && docker compose --profile full up -d"
echo "        BASE_URL=http://${EXTERNAL_IP:-<VM_IP>} API_KEY=<키> IMAGE=<이미지경로> ./deploy/05-smoke-test.sh"
echo "=============================================================="
