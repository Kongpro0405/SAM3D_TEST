#!/usr/bin/env bash
#
# 05-smoke-test.sh — 배포된 SAM 3D API 종단(end-to-end) 스모크 테스트
#
# 흐름 (기본, 오브젝트):
#   GET /healthz → POST /v1/images → POST /v1/images/{id}/segment (이미지 중앙 클릭)
#   → POST /v1/objects/jobs → 5초 간격 폴링 → 성공 시 서명 URL 출력
# --human 플래그: 세그먼트 없이 POST /v1/humans/jobs 로 사람 3D 테스트
#
# 사용 예:
#   BASE_URL=http://34.64.x.x API_KEY=secret IMAGE=./photo.jpg ./deploy/05-smoke-test.sh
#   BASE_URL=http://34.64.x.x API_KEY=secret ./deploy/05-smoke-test.sh --human ./person.jpg
set -euo pipefail

# ---------------- 설정 (환경변수로 덮어쓰기 가능) ----------------
BASE_URL="${BASE_URL:-http://localhost}"
API_KEY="${API_KEY:-}"
IMAGE="${IMAGE:-}"
POLL_INTERVAL_SECONDS="${POLL_INTERVAL_SECONDS:-5}"
POLL_TIMEOUT_SECONDS="${POLL_TIMEOUT_SECONDS:-900}"

HUMAN=false
for arg in "$@"; do
  case "$arg" in
    --human) HUMAN=true ;;
    -h|--help)
      echo "사용법: BASE_URL=... API_KEY=... IMAGE=... $0 [--human] [이미지경로]"
      exit 0
      ;;
    *) IMAGE="$arg" ;;
  esac
done

BASE_URL="${BASE_URL%/}"

for cmd in curl jq; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "[오류] '${cmd}' 명령이 필요합니다. 설치 후 다시 실행하세요." >&2
    exit 1
  fi
done
if [[ -z "$API_KEY" ]]; then
  echo "[오류] API_KEY 가 설정되어 있지 않습니다." >&2
  exit 1
fi
if [[ -z "$IMAGE" || ! -f "$IMAGE" ]]; then
  echo "[오류] 테스트 이미지가 없습니다. IMAGE=<파일경로> 로 지정하세요. (현재: '${IMAGE}')" >&2
  exit 1
fi

if [[ "$HUMAN" == "true" ]]; then
  MODE_LABEL="사람 3D (/v1/humans/jobs)"
else
  MODE_LABEL="오브젝트 3D (/v1/objects/jobs)"
fi
echo "=============================================================="
echo " SAM 3D 스모크 테스트"
echo "   서버   : ${BASE_URL}"
echo "   이미지 : ${IMAGE}"
echo "   모드   : ${MODE_LABEL}"
echo "=============================================================="

TMP_BODY="$(mktemp)"
trap 'rm -f "$TMP_BODY"' EXIT

# api METHOD PATH [curl 추가 인자...] — 2xx면 본문을 stdout으로, 아니면 오류 JSON 출력 후 실패
api() {
  local method="$1" path="$2"
  shift 2
  local status
  if ! status="$(curl -sS -o "$TMP_BODY" -w '%{http_code}' \
      -X "$method" -H "X-API-Key: ${API_KEY}" "$@" "${BASE_URL}${path}")"; then
    echo "[오류] ${BASE_URL}${path} 에 연결하지 못했습니다." >&2
    return 1
  fi
  if [[ "$status" != 2* ]]; then
    echo "[오류] ${method} ${path} → HTTP ${status}" >&2
    { jq . "$TMP_BODY" 2>/dev/null || cat "$TMP_BODY"; } >&2
    return 1
  fi
  cat "$TMP_BODY"
}

# ---------------- 1) 헬스체크 ----------------
echo ""
echo "== 1) GET /healthz"
if ! HEALTH="$(curl -sS "${BASE_URL}/healthz")"; then
  echo "[오류] ${BASE_URL}/healthz 에 연결하지 못했습니다. 서버가 떠 있는지 확인하세요." >&2
  exit 1
fi
jq . <<<"$HEALTH"
if [[ "$(jq -r '.status // empty' <<<"$HEALTH")" != "ok" ]]; then
  echo "[오류] 헬스체크 실패." >&2
  exit 1
fi

# ---------------- 2) 이미지 업로드 ----------------
echo ""
echo "== 2) POST /v1/images (업로드)"
UPLOAD_JSON="$(api POST /v1/images -F "file=@${IMAGE}")"
jq . <<<"$UPLOAD_JSON"
IMAGE_ID="$(jq -r .image_id <<<"$UPLOAD_JSON")"
WIDTH="$(jq -r .width <<<"$UPLOAD_JSON")"
HEIGHT="$(jq -r .height <<<"$UPLOAD_JSON")"
CX=$((WIDTH / 2))
CY=$((HEIGHT / 2))

# ---------------- 3) 잡 생성 ----------------
if [[ "$HUMAN" == "true" ]]; then
  echo ""
  echo "== 3) POST /v1/humans/jobs (마스크 불필요)"
  JOB_REQ="$(jq -n --arg image_id "$IMAGE_ID" '{image_id: $image_id}')"
  JOB_JSON="$(api POST /v1/humans/jobs -H 'Content-Type: application/json' -d "$JOB_REQ")"
  JOB_ID="$(jq -r .job_id <<<"$JOB_JSON")"
  JOB_PATH="/v1/humans/jobs/${JOB_ID}"
else
  echo ""
  echo "== 3) POST /v1/images/${IMAGE_ID}/segment (중앙점 x=${CX}, y=${CY})"
  SEG_REQ="$(jq -n --argjson x "$CX" --argjson y "$CY" '{points: [{x: $x, y: $y, label: 1}]}')"
  SEG_JSON="$(api POST "/v1/images/${IMAGE_ID}/segment" -H 'Content-Type: application/json' -d "$SEG_REQ")"
  MASK_ID="$(jq -r '.masks[0].mask_id // empty' <<<"$SEG_JSON")"
  if [[ -z "$MASK_ID" ]]; then
    echo "[오류] 세그먼트 결과에 마스크가 없습니다:" >&2
    jq . <<<"$SEG_JSON" >&2
    exit 1
  fi
  jq '{image_id, best: .masks[0] | {mask_id, score, area_px, bbox}}' <<<"$SEG_JSON"

  echo ""
  echo "== 4) POST /v1/objects/jobs (mask_id=${MASK_ID})"
  JOB_REQ="$(jq -n --arg image_id "$IMAGE_ID" --arg mask_id "$MASK_ID" '{image_id: $image_id, mask_id: $mask_id}')"
  JOB_JSON="$(api POST /v1/objects/jobs -H 'Content-Type: application/json' -d "$JOB_REQ")"
  JOB_ID="$(jq -r .job_id <<<"$JOB_JSON")"
  JOB_PATH="/v1/objects/jobs/${JOB_ID}"
fi
echo "잡 생성됨: ${JOB_ID}"

# ---------------- 4) 폴링 ----------------
echo ""
echo "== 폴링: GET ${JOB_PATH} (${POLL_INTERVAL_SECONDS}초 간격, 최대 ${POLL_TIMEOUT_SECONDS}초)"
DEADLINE=$(( $(date +%s) + POLL_TIMEOUT_SECONDS ))
SNAP=""
while :; do
  SNAP="$(api GET "$JOB_PATH")"
  STATUS="$(jq -r .status <<<"$SNAP")"
  STAGE="$(jq -r '.progress.stage // "-"' <<<"$SNAP")"
  QPOS="$(jq -r '.queue_position // "-"' <<<"$SNAP")"
  printf '   [%s] status=%s  stage=%s  queue_position=%s\n' "$(date +%H:%M:%S)" "$STATUS" "$STAGE" "$QPOS"
  if [[ "$STATUS" == "succeeded" ]]; then
    break
  fi
  if [[ "$STATUS" == "failed" ]]; then
    echo "[오류] 작업이 실패했습니다:" >&2
    jq '.error' <<<"$SNAP" >&2
    exit 1
  fi
  if [[ "$(date +%s)" -ge "$DEADLINE" ]]; then
    echo "[오류] ${POLL_TIMEOUT_SECONDS}초 안에 작업이 끝나지 않았습니다 (마지막 status=${STATUS})." >&2
    exit 1
  fi
  sleep "$POLL_INTERVAL_SECONDS"
done

# ---------------- 5) 결과 출력 ----------------
echo ""
echo "=============================================================="
echo " 성공! 결과 에셋 URL:"
if [[ "$HUMAN" == "true" ]]; then
  jq -r '.result.assets[] | "   [scene] \(.kind): \(.url)  (\(.bytes) bytes)"' <<<"$SNAP"
  jq -r '.result.people[] | . as $p | .assets[] | "   [person \($p.index)] \(.kind): \(.url)  (\(.bytes) bytes)"' <<<"$SNAP"
  echo ""
  echo " 감지된 사람 수: $(jq '.result.people | length' <<<"$SNAP")"
else
  jq -r '.result.assets[] | "   \(.kind): \(.url)  (\(.bytes) bytes)"' <<<"$SNAP"
  echo ""
  echo " pose: $(jq -c '.result.pose' <<<"$SNAP")"
  echo " seed: $(jq -r '.result.seed' <<<"$SNAP")"
fi
echo ""
echo " 위 URL을 브라우저나 three.js 뷰어(examples/test-viewer.html)에 넣어 확인하세요."
echo " (STORAGE_MODE=gcs 인 경우 서명 URL은 SIGNED_URL_TTL_SECONDS 후 만료됩니다.)"
echo "=============================================================="
