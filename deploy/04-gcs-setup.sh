#!/usr/bin/env bash
#
# 04-gcs-setup.sh — GCS 버킷 생성 + VM 서비스 계정 권한 부여 (로컬 워크스테이션에서 실행)
#
# 하는 일:
#   1) 결과물 업로드용 GCS 버킷 생성 (uniform bucket-level access)
#   2) VM에 연결된 서비스 계정(SA)에 버킷 roles/storage.objectAdmin 부여
#   3) 같은 SA에 자기 자신에 대한 roles/iam.serviceAccountTokenCreator 부여
#      (키 파일 없이 V4 서명 URL을 만들려면 SA가 자기 토큰으로 서명할 수 있어야 함)
#
# 사용 예:
#   PROJECT_ID=my-project ./deploy/04-gcs-setup.sh
#   BUCKET=my-sam3d-results LOCATION=asia-northeast3 ./deploy/04-gcs-setup.sh
set -euo pipefail

# ---------------- 설정 (환경변수로 덮어쓰기 가능) ----------------
PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
ZONE="${ZONE:-asia-northeast3-a}"
VM_NAME="${VM_NAME:-sam3d-vm}"
BUCKET="${BUCKET:-${PROJECT_ID}-sam3d}"
LOCATION="${LOCATION:-${ZONE%-*}}"           # 기본값: VM 존의 리전 (예: asia-northeast3)
GCS_PREFIX="${GCS_PREFIX:-sam3d}"            # 안내 출력용 (.env 의 GCS_PREFIX)

if [[ -z "$PROJECT_ID" ]]; then
  echo "[오류] PROJECT_ID 가 비어 있습니다. PROJECT_ID=<프로젝트ID> 로 지정하세요." >&2
  exit 1
fi

echo "=============================================================="
echo " SAM 3D GCS 셋업"
echo "   프로젝트 : ${PROJECT_ID}"
echo "   버킷     : gs://${BUCKET} (location=${LOCATION}, uniform access)"
echo "   VM       : ${VM_NAME} (${ZONE}) — 이 VM의 서비스 계정에 권한을 부여합니다"
echo "=============================================================="

# ---------------- 1) 버킷 생성 (멱등) ----------------
if gcloud storage buckets describe "gs://${BUCKET}" --project "$PROJECT_ID" >/dev/null 2>&1; then
  echo "[건너뜀] 버킷 gs://${BUCKET} 이(가) 이미 존재합니다."
else
  echo "[생성] 버킷 gs://${BUCKET} ..."
  gcloud storage buckets create "gs://${BUCKET}" \
    --project "$PROJECT_ID" \
    --location "$LOCATION" \
    --uniform-bucket-level-access
fi

# ---------------- 2) VM 서비스 계정 확인 ----------------
SA_EMAIL="$(gcloud compute instances describe "$VM_NAME" \
  --project "$PROJECT_ID" --zone "$ZONE" \
  --format='value(serviceAccounts[0].email)')"
if [[ -z "$SA_EMAIL" ]]; then
  echo "[오류] VM ${VM_NAME} 에 연결된 서비스 계정이 없습니다." >&2
  echo "       VM 생성 시 서비스 계정을 연결했는지 확인하세요 (01-create-vm.sh 기본값은 연결됨)." >&2
  exit 1
fi
echo "[확인] VM 서비스 계정: ${SA_EMAIL}"

# ---------------- 3) 버킷 objectAdmin 부여 (재실행해도 안전) ----------------
echo "[권한] gs://${BUCKET} 에 roles/storage.objectAdmin 부여..."
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" \
  --project "$PROJECT_ID" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.objectAdmin" >/dev/null

# ---------------- 4) SA 자기 자신에 tokenCreator 부여 (V4 서명용) ----------------
echo "[권한] ${SA_EMAIL} 자신에게 roles/iam.serviceAccountTokenCreator 부여..."
gcloud iam service-accounts add-iam-policy-binding "$SA_EMAIL" \
  --project "$PROJECT_ID" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/iam.serviceAccountTokenCreator" >/dev/null

echo ""
echo "=============================================================="
echo " GCS 셋업 완료!"
echo ""
echo " VM의 server/.env 에 아래 값을 설정하세요:"
echo "   STORAGE_MODE=gcs"
echo "   GCS_BUCKET=${BUCKET}"
echo "   GCS_PREFIX=${GCS_PREFIX}"
echo "   SIGNED_URL_TTL_SECONDS=86400"
echo ""
echo " 이후 VM에서 서비스 재시작:"
echo "   cd server && docker compose --profile full up -d"
echo ""
echo " [참고] IAM 권한 전파에 1~2분 걸릴 수 있습니다. 서명 URL 발급이 403으로"
echo "        실패하면 잠시 기다렸다가 다시 시도하세요."
echo "=============================================================="
