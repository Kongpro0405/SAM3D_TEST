# SAM 3D — GCP 배포 가이드

한 장의 RGB 이미지에서 3D 에셋(GLB / 3DGS PLY)을 뽑아 주는 SAM 3D 추론 서버를
GCP Compute Engine GPU VM에 배포하는 단계별 가이드입니다. 모든 명령은 이
저장소의 `deploy/` 스크립트를 그대로 사용합니다.

전체 흐름 요약:

| 단계 | 어디서 | 무엇을 | 대략 소요 |
|---|---|---|---|
| 0 | 브라우저/로컬 | HF 게이트 신청(**가장 먼저!**), GCP 프로젝트·쿼터 준비 | 승인까지 수일 |
| 1 | 로컬 → VM | 코드 준비 및 VM으로 올리기 | 수 분 |
| 2 | 로컬/VM | `deploy/01`~`04` 순서대로 실행 | 빌드 1시간+ 포함 |
| 3 | VM | `.env` 설정 → `docker compose --profile full up -d` | 수 분(모델 로드) |
| 4 | 어디서든 | `deploy/05-smoke-test.sh` 종단 테스트 | 2~5분 |
| 5 | 로컬 | Virtual Studio(React 앱) 연동 | — |

---

## 0. 사전 준비

### 0.1 Hugging Face — **가장 먼저 하세요 (승인에 며칠 걸릴 수 있음)**

SAM 3D의 체크포인트 두 개는 모두 **게이트(수동 승인) 저장소**입니다. 승인이
나기 전에는 아무것도 다운로드할 수 없으므로, 다른 준비보다 먼저 신청해 두세요.

1. https://huggingface.co 계정을 만들고 로그인합니다.
2. 아래 두 저장소 페이지에서 각각 **"Request access"** 를 신청합니다:
   - https://huggingface.co/facebook/sam-3d-objects
   - https://huggingface.co/facebook/sam-3d-body-dinov3
3. 신청 양식 주의사항:
   - `sam-3d-objects`는 **실명 전체(full legal name), 생년월일, 소속 조직의
     정식 명칭**(법인 식별자 포함)을 요구합니다. 부실하게 적으면 거절 사례가
     있으니 정확히 기재하세요.
   - 승인은 **수동**이며 **며칠 걸릴 수 있습니다**. 제재 대상 지역에서의
     신청은 거절됩니다.
4. 승인 대기 중에 액세스 토큰을 만들어 둡니다:
   https://huggingface.co/settings/tokens → "New token" → **Read** 권한 →
   `hf_...` 로 시작하는 토큰을 복사. 이 값이 3단계 스크립트의 `HF_TOKEN`이
   됩니다.

참고: 클릭-세그먼트에 쓰는 **SAM 2.1 체크포인트는 공개(Apache 2.0)** 라서
토큰·승인 없이 받아집니다.

### 0.2 GCP 프로젝트 / 결제 / gcloud CLI

1. https://console.cloud.google.com 에서 프로젝트를 만들고 **결제 계정을
   연결**합니다 (GPU VM은 결제 연결 없이는 생성 불가).
2. 로컬 워크스테이션에 gcloud CLI를 설치합니다:
   https://cloud.google.com/sdk/docs/install
3. 초기 설정:

   ```bash
   gcloud auth login
   gcloud config set project <프로젝트ID>
   gcloud services enable compute.googleapis.com
   ```

### 0.3 GPU 쿼터 신청

새 프로젝트의 GPU 쿼터는 기본 0이라 **쿼터를 먼저 올려야 VM이 만들어집니다**.

1. 콘솔 → **IAM 및 관리자 → 할당량 및 시스템 한도(Quotas)**.
2. 필터에서 사용할 GPU에 맞는 항목을 찾아 원하는 리전(예: `asia-northeast3`,
   서울)에 대해 **한도 1 이상으로 상향 요청**:
   - A100 온디맨드: **"NVIDIA A100 GPUs"**
   - A100 스팟(선점형): **"Preemptible NVIDIA A100 GPUs"** (온디맨드와 별도 쿼터)
   - L4: **"NVIDIA L4 GPUs"** (스팟은 "Preemptible NVIDIA L4 GPUs")
   - 추가로 전역 쿼터 **"GPUs (all regions)"** 도 1 이상이어야 합니다.
3. 승인은 빠르면 몇 분, 늦으면 며칠 걸립니다. 사유에 "single GPU VM for ML
   inference" 정도를 적으면 충분합니다.

어떤 GPU를 신청할까:

| GPU | 머신 타입 | 용도 |
|---|---|---|
| **A100 40GB** (권장) | `a2-highgpu-1g` | `full` 프로파일(오브젝트+휴먼). SAM 3D Objects의 공식 최소 사양이 VRAM 32GB라서 사실상 필수 |
| L4 24GB | `g2-standard-8` | `body` 전용 프로파일(휴먼 3D만). Objects는 OOM 위험(공식 최소 사양 미달) — §6.2 참고 |

---

## 1. 코드 준비 및 VM으로 올리기

먼저 로컬 워크스테이션에 이 저장소를 받아 둡니다 (VM 생성 스크립트를 로컬에서
실행하기 때문). VM이 아직 없다면 §2.1의 `01-create-vm.sh`를 먼저 실행한 뒤
돌아오세요.

VM에 코드를 올리는 방법은 두 가지입니다.

**방법 A — git (저장소가 원격에 있을 때, 권장):** VM에 SSH로 접속해 클론합니다.

```bash
gcloud compute ssh sam3d-vm --project <프로젝트ID> --zone asia-northeast3-a
# --- VM 안에서 ---
git clone <이 저장소 URL> sam3d && cd sam3d
```

**방법 B — gcloud compute scp (로컬 사본을 그대로 복사):**

```bash
# 로컬에서, 저장소의 부모 디렉터리 기준
gcloud compute scp --recurse ./sam3d sam3d-vm:~ \
  --project <프로젝트ID> --zone asia-northeast3-a
```

`client/node_modules` 같은 대용량 디렉터리는 복사할 필요가 없으니 방법 B를
쓸 때는 제외하거나(예: 새로 클론한 깨끗한 사본을 복사) git을 권장합니다.

---

## 2. 배포 스크립트 실행 (deploy/01 ~ 04)

네 개 스크립트 모두 `bash`, `set -euo pipefail`, **멱등**(이미 있는 리소스는
건너뜀)이며, 상단의 환경변수로 동작을 바꿉니다.

### 2.1 `01-create-vm.sh` — GPU VM 생성 (로컬에서 실행)

```bash
PROJECT_ID=my-project ./deploy/01-create-vm.sh
# L4 + 스팟 + 접근 IP 제한 예:
GPU=l4 SPOT=true SOURCE_RANGES=203.0.113.0/24 ./deploy/01-create-vm.sh
```

하는 일:

- `:80` 인바운드 방화벽 규칙 `allow-sam3d-http` 생성 (대상 태그 `sam3d-server`)
- Deep Learning VM 이미지(`common-cu121-debian-11`)로 GPU VM 생성.
  `install-nvidia-driver=True` 메타데이터로 **첫 부팅 시 NVIDIA 드라이버 자동
  설치**(수 분 소요), 부팅 디스크 `pd-ssd`, 스코프 `cloud-platform`
- 완료 후 외부 IP와 다음 단계 명령을 출력

주요 환경변수:

| 변수 | 기본값 | 설명 |
|---|---|---|
| `PROJECT_ID` | gcloud 기본 프로젝트 | GCP 프로젝트 ID |
| `ZONE` | `asia-northeast3-a` | 존 (스크립트 주석에 A100/L4 가용 존 예시 있음) |
| `VM_NAME` | `sam3d-vm` | VM 이름 |
| `GPU` | `a100` | `a100`(a2-highgpu-1g) 또는 `l4`(g2-standard-8) |
| `DISK_GB` | `300` | 부팅 디스크 크기. 모델+캐시+Docker 이미지에 300GB 권장 |
| `SPOT` | `false` | `true` → 스팟(선점형) VM |
| `SOURCE_RANGES` | `0.0.0.0/0` | `:80` 접근 허용 CIDR. **운영에서는 반드시 제한하세요** |

비용 감각 (2026년 기준 대략치 — 리전·시점에 따라 다르므로
https://cloud.google.com/products/calculator 로 확인):

- `a2-highgpu-1g`(A100 40GB): 온디맨드 약 **US$4/시간 내외**, **스팟은 약
  US$1~1.5/시간** 수준으로 크게 저렴합니다.
- `g2-standard-8`(L4 24GB): 온디맨드 약 US$1/시간 내외, 스팟은 그 1/3 수준.
- 300GB pd-ssd 부팅 디스크: 월 US$50~60 (VM 정지 중에도 부과).
- **VM을 정지(stop)하면 vCPU/GPU 과금은 즉시 멈춥니다** — 안 쓸 때는 꺼 두세요
  (§6.1). 디스크 요금만 계속 나갑니다.
- 스팟 VM은 언제든 GCP가 회수(정지)할 수 있습니다. 스크립트가
  `--instance-termination-action=STOP`으로 만들기 때문에 회수 시 삭제가 아니라
  **정지**되며, 다시 시작하면 데이터·모델이 그대로 남아 있고 서비스는
  `restart: unless-stopped`로 자동 복구됩니다. 장시간 배치가 아니라면 스팟이
  가성비가 좋습니다.

### 2.2 `02-setup-vm.sh` — Docker/NVIDIA 런타임 준비 + 이미지 빌드 (VM 안에서 실행)

```bash
./deploy/02-setup-vm.sh
# L4 등에서 body 전용으로만 쓸 때:
COMPOSE_PROFILES=body ./deploy/02-setup-vm.sh
```

하는 일:

1. `nvidia-smi`로 GPU 드라이버 확인 (아직이면 DLVM의
   `/opt/deeplearning/install-driver.sh` 시도)
2. Docker Engine / `docker compose` 플러그인 / NVIDIA Container Toolkit 설치
   (없을 때만) 및 docker 데몬에 nvidia 런타임 등록
3. `/var/sam3d/{data,models}` 디렉터리 생성 (컨테이너에 바인드 마운트됨)
4. `server/.env`가 없으면 `.env.example`을 복사해 생성
5. `server/`에서 `docker compose build` (프로파일: `COMPOSE_PROFILES`, 기본 `full`)

예상 소요: **objects 이미지는 CUDA 확장(flash-attn/pytorch3d/gsplat 등) 소스
빌드 때문에 1시간 이상** 걸릴 수 있습니다. body 이미지는 수십 분 수준입니다.
빌드는 VM 요금이 나가는 시간이므로, 자리 비울 거면 `tmux` 등으로 돌려 두세요.

드라이버가 아직 설치 중이면 스크립트가 오류로 멈춥니다 — 몇 분 뒤 다시
실행하면 됩니다.

### 2.3 `03-download-models.sh` — 모델 체크포인트 다운로드 + 프리페치 (VM 안에서 실행)

```bash
HF_TOKEN=hf_xxxxxxxx ./deploy/03-download-models.sh
```

**`HF_TOKEN`(0.1에서 발급, 게이트 승인된 계정의 토큰)이 필수**입니다. 하는 일:

1. `huggingface_hub[cli]` 설치
2. `facebook/sam-3d-objects` → `/var/sam3d/models/objects/hf`
   (업스트림 `doc/setup.md` 그대로 저장소 안의 `checkpoints/` 하위 폴더를 한
   단계 끌어올려, `pipeline.yaml` + 9개 모델 파일이 이 위치에 오도록 함. 수 GB)
3. `facebook/sam-3d-body-dinov3` → `/var/sam3d/models/body/sam-3d-body-dinov3`
   (`model.ckpt` + `assets/mhr_model.pt`, 약 2.8GB)
4. SAM 2.1 hiera_large 체크포인트(공개, 약 900MB) →
   `/var/sam3d/models/sam2/sam2.1_hiera_large.pt` (wget)
5. `docker compose run --rm objects python -m app.prefetch` 및 body 동일 —
   런타임에 자동 다운로드되는 보조 가중치(MoGe 깊이 모델, ViTDet 사람 검출기
   약 2.5GB, dinov3 허브 코드)를 `/data/caches` 볼륨에 **미리** 받아 둡니다.
   이걸 건너뛰면 첫 요청이 매우 느려집니다.

예상 소요: 네트워크에 따라 수십 분. 재실행하면 이미 받은 것은 건너뜁니다.

다운로드가 401/403으로 실패하면 게이트 승인이 아직 안 났거나 토큰이 잘못된
것입니다 — §6.3 트러블슈팅 표 참고.

### 2.4 `04-gcs-setup.sh` — GCS 버킷 + IAM 권한 (로컬에서 실행)

결과물(GLB/PLY)을 GCS 서명 URL로 서빙하려면 실행합니다.
(`STORAGE_MODE=local`로만 쓸 거면 생략 가능.)

```bash
PROJECT_ID=my-project ./deploy/04-gcs-setup.sh
# 버킷 이름/리전 지정 예:
BUCKET=my-sam3d-results LOCATION=asia-northeast3 ./deploy/04-gcs-setup.sh
```

하는 일:

1. 결과 업로드용 버킷 생성 (`gs://<PROJECT_ID>-sam3d` 기본, uniform
   bucket-level access)
2. VM에 연결된 서비스 계정(SA)에 버킷 `roles/storage.objectAdmin` 부여
3. 같은 SA에 **자기 자신에 대한 `roles/iam.serviceAccountTokenCreator`** 부여
   — 키 파일 없이 V4 서명 URL을 만들기 위한 필수 권한입니다
4. `.env`에 넣을 값(`STORAGE_MODE=gcs`, `GCS_BUCKET=...` 등)을 출력

IAM 권한 전파에 1~2분 걸릴 수 있습니다. 서명 URL 발급이 403이면 잠시 뒤 재시도.

---

## 3. `.env` 설정과 서비스 기동

### 3.1 `.env` 항목

`server/.env.example`을 `server/.env`로 복사한 뒤(02 스크립트가 이미 복사해
둡니다) 값을 채웁니다:

```bash
cd server && cp .env.example .env   # 이미 있으면 생략
```

| 변수 | 기본값 | 설명 |
|---|---|---|
| `API_KEY` | `change-me` | 모든 `/v1/*` 요청의 `X-API-Key` 헤더 값. **반드시 무작위 값으로 교체** (예: `openssl rand -hex 24`) |
| `STORAGE_MODE` | `local` | `gcs` = GCS 업로드 + V4 서명 URL 반환 / `local` = `/data/results`에 복사 후 `FILES_BASE_URL/...` URL 반환 |
| `GCS_BUCKET` | (빈 값) | gcs 모드의 버킷 이름 (`gs://` 없이). 04 스크립트 출력값 |
| `GCS_PREFIX` | `sam3d` | 버킷 안 객체 키 접두사 |
| `SIGNED_URL_TTL_SECONDS` | `86400` | 서명 URL 유효기간(초). 최대 604800(7일) |
| `FILES_BASE_URL` | `http://localhost/files` | local 모드 결과 URL의 베이스. `http://<VM외부IP>/files`로 설정 |
| `CORS_ORIGINS` | `*` | 허용 CORS 오리진(쉼표 구분). 운영에서는 스튜디오 오리진만 (§5.1) |
| `DATA_DIR` | `/data` | 컨테이너 안 공유 데이터 볼륨 경로 (변경 불필요) |
| `SEGMENT_CACHE_SIZE` | `4` | SAM 2 이미지 임베딩 LRU 캐시 크기 (동시 편집 이미지 수) |
| `MODEL_PRELOAD` | `true` | `true` = 컨테이너 시작 시 모델 로드(시작 느림, 첫 요청 빠름) / `false` = 첫 사용 시 로드 |
| `OBJECTS_CHECKPOINT_DIR` | `/models/objects/hf` | SAM 3D Objects 체크포인트 경로 (03 스크립트 결과와 일치, 변경 불필요) |
| `SAM2_CHECKPOINT` | `/models/sam2/sam2.1_hiera_large.pt` | SAM 2.1 체크포인트 파일 |
| `OBJECTS_RENDERING_ENGINE` | `nvdiffrast` | 텍스처 베이크 렌더러. `nvdiffrast` = 올바른 색 / `pytorch3d` = 폴백(색 바램) |
| `BODY_CHECKPOINT_DIR` | `/models/body/sam-3d-body-dinov3` | SAM 3D Body 체크포인트 경로 |
| `BODY_DETECTOR` | `vitdet` | 사람 검출기 |
| `HF_HOME` / `TORCH_HOME` / `FVCORE_CACHE` | `/data/caches/...` | 보조 가중치 캐시 경로 — 공유 볼륨에 두어 컨테이너 재빌드에도 유지 |

### 3.2 기동

```bash
cd server
docker compose --profile full up -d      # objects + body + nginx
# 또는 한쪽만:
docker compose --profile objects up -d
docker compose --profile body up -d
```

로그와 상태 확인:

```bash
docker compose ps
docker compose logs -f objects
docker compose logs -f body
```

모델 로드에 수 분이 걸립니다 (compose 헬스체크의 `start_period`가 300초).
준비 여부는 헬스 엔드포인트로 확인합니다 (무인증):

```bash
curl http://localhost/healthz            # objects-api 경유 (nginx가 라우팅)
curl http://localhost/v1/humans/healthz  # body-api
```

`{"status":"ok", ..., "model_loaded":true, ...}` 가 나오면 준비 완료입니다.

`.env`를 바꿨다면 `docker compose --profile full up -d` 를 다시 실행하면
컨테이너가 새 값으로 재생성됩니다.

---

## 4. 스모크 테스트 — `05-smoke-test.sh`

`curl`과 `jq`가 설치된 곳 어디서든(로컬 권장) 실행합니다.

```bash
# 오브젝트 3D: healthz → 업로드 → 이미지 중앙 클릭 세그먼트 → 잡 생성 → 폴링 → URL 출력
BASE_URL=http://34.64.x.x API_KEY=secret IMAGE=./photo.jpg ./deploy/05-smoke-test.sh

# 휴먼 3D (세그먼트 없이 /v1/humans/jobs):
BASE_URL=http://34.64.x.x API_KEY=secret ./deploy/05-smoke-test.sh --human ./person.jpg
```

- 오브젝트 플로우: `GET /healthz` → `POST /v1/images` →
  `POST /v1/images/{id}/segment`(중앙점 1클릭) → `POST /v1/objects/jobs` →
  5초 간격 폴링 → 성공 시 GLB 서명 URL 출력. 재구성은 **오브젝트당 약
  60~90초**입니다.
- `POLL_INTERVAL_SECONDS`(기본 5), `POLL_TIMEOUT_SECONDS`(기본 900)로 폴링을
  조정할 수 있습니다.
- 출력된 URL은 브라우저에서 바로 받거나 `examples/test-viewer.html`(§5.3)에
  넣어 확인하세요. `STORAGE_MODE=gcs`면 URL이 `SIGNED_URL_TTL_SECONDS`(기본
  24시간) 후 만료됩니다.

---

## 5. Virtual Studio (React 앱) 연동

### 5.1 CORS

브라우저에서 API를 직접 호출하려면 서버 `.env`의 `CORS_ORIGINS`에 앱 오리진을
등록해야 합니다:

```
CORS_ORIGINS=http://localhost:5173,https://studio.example.com
```

개발 중엔 `*`도 되지만 운영에서는 정확한 오리진만 허용하세요. 또한
`STORAGE_MODE=gcs`일 때 결과 GLB를 브라우저 GLTFLoader로 로드하려면 **GCS
버킷 자체에도 CORS 설정**이 필요합니다:

```bash
gcloud storage buckets update gs://<버킷> --cors-file=cors.json
```

### 5.2 API 키

모든 `/v1/*` 요청에 `X-API-Key` 헤더가 필요합니다. Vite 앱에서는
`VITE_SAM3D_BASE_URL` / `VITE_SAM3D_API_KEY` 같은 env로 주입하세요. 브라우저에서
직접 호출하는 구조라 키가 네트워크 탭에 노출됩니다 — 데모/내부용으로만 쓰고,
외부 공개 서비스라면 자체 백엔드 프록시 뒤에 키를 숨기세요. 방화벽
`SOURCE_RANGES`로 접근 IP를 제한하는 것도 병행하면 좋습니다.

### 5.3 클라이언트 SDK와 테스트 뷰어

- **TypeScript SDK `sam3d-client`** (`client/`): 업로드 → 클릭 세그먼트 →
  잡 생성/폴링 → R3F `<Sam3dGlb>` 배치까지 전부 담긴 SDK입니다. 설치(`file:`
  의존성), React 훅(`useSam3dJob`), Zustand 슬라이스, 전체 예제 컴포넌트는
  **`client/README.md`** 를 보세요.
- **`examples/test-viewer.html`**: 빌드 없이 브라우저에서 바로 여는 단독 테스트
  페이지입니다. 서버 주소와 API 키를 입력하고 이미지를 올린 뒤 클릭해서
  마스크를 만들고 "오브젝트 3D" / "휴먼 3D" 버튼으로 결과 GLB를 three.js
  뷰포트에서 확인할 수 있습니다. 스튜디오 연동 전 API 동작 확인용으로
  사용하세요.

---

## 6. 운영 팁

### 6.1 VM 정지/시작

GPU VM은 켜 둔 시간만큼 과금됩니다. 안 쓸 때는 정지하세요 — **정지 중에는
vCPU/GPU 요금이 부과되지 않고** 디스크 요금만 나갑니다:

```bash
gcloud compute instances stop  sam3d-vm --project <프로젝트ID> --zone asia-northeast3-a
gcloud compute instances start sam3d-vm --project <프로젝트ID> --zone asia-northeast3-a
```

시작하면 `restart: unless-stopped` 정책으로 컨테이너가 자동으로 다시 뜹니다
(모델 로드에 다시 수 분 소요). 외부 IP는 임시(ephemeral)라 재시작 시 바뀔 수
있습니다 — 바뀌면 `.env`의 `FILES_BASE_URL`(local 모드)과 클라이언트의
`BASE_URL`을 갱신하거나, 고정 IP를 예약하세요. 실행 중이던 잡은 재시작 시
`failed`("server restarted")로 처리되므로 다시 요청하면 됩니다.

### 6.2 L4로 body 전용 운영

휴먼 3D만 필요하면 L4 24GB로 비용을 크게 줄일 수 있습니다 (SAM 3D Objects는
공식 최소 VRAM 32GB라 L4에서 OOM 위험이 커서 띄우지 않습니다):

```bash
# 로컬: L4 VM 생성
GPU=l4 PROJECT_ID=my-project ./deploy/01-create-vm.sh
# VM: body 프로파일만 빌드/프리페치/기동
COMPOSE_PROFILES=body ./deploy/02-setup-vm.sh
COMPOSE_PROFILES=body HF_TOKEN=hf_xxx ./deploy/03-download-models.sh
cd server && docker compose --profile body up -d
```

주의: nginx는 `/healthz`를 objects 서비스로 라우팅하므로 body 전용 배포에서는
`/healthz`가 502가 됩니다 — 상태 확인은 `curl http://<VM_IP>/v1/humans/healthz`
를 사용하세요. 같은 이유로 `05-smoke-test.sh`는 첫 단계(`GET /healthz`)에서
실패하니, body 전용 환경에서는 위 curl로 확인 후 `/v1/humans/jobs`를 직접
호출해 테스트합니다.

### 6.3 트러블슈팅

| 증상 | 원인 | 해결 |
|---|---|---|
| 오브젝트 잡이 `CUDA out of memory`로 실패 | GPU VRAM 부족 — SAM 3D Objects 공식 최소 32GB (20GB 카드 OOM 사례 있음). L4/소형 GPU에서 objects 실행 | A100 40GB 사용. L4는 body 전용 프로파일로만(§6.2). 서버가 GPU 락으로 잡을 직렬화하므로 동시 요청 자체는 안전 — 큐가 길어질 뿐 |
| 결과 GLB 텍스처가 뿌옇게 색이 바램 | 텍스처 베이크가 `pytorch3d` 폴백 경로로 동작 (업스트림 issue #75의 감마 문제) | `.env`에서 `OBJECTS_RENDERING_ENGINE=nvdiffrast` 확인 후 `docker compose --profile full up -d`로 재기동 |
| body-api가 잡 처리 중 `Segmentation fault`로 죽음 | detectron2가 런타임 torch와 다른 버전으로 빌드됨 (업스트림 issue #86) | `cd server && docker compose build --no-cache body` 후 재기동 |
| `03-download-models.sh`가 401/403으로 실패 | HF 게이트 승인이 아직 안 남/거절됨, 또는 `HF_TOKEN` 오류 | 두 저장소 페이지에서 승인 상태 확인. 거절됐다면 실명·생년월일·조직 정식 명칭을 정확히 적어 재신청. 승인된 계정의 토큰으로 재실행 |
| 첫 요청이 수 분씩 걸림 / `model_loaded:false`가 계속됨 | 모델 로드 중(정상, 수 분), 프리페치 생략으로 보조 가중치(MoGe·ViTDet 약 2.5GB·dinov3)를 런타임에 다운로드 중, 또는 `MODEL_PRELOAD=false` | `03-download-models.sh`의 프리페치 단계까지 완료했는지 확인. `MODEL_PRELOAD=true` 유지. 기동 후 5분(start_period)까지는 대기 |
| 휴먼 잡이 `error.code = "not_found"`로 실패 | `options.point` 위치에 감지된 인물이 없음 / 이미지에 사람 없음 | 인물 위 좌표로 다시 요청하거나 `point` 없이 요청(감지된 전원 처리) |
| 잡이 `queued`에서 안 움직임 | 해당 kind의 서비스가 프로파일에 빠져 미기동, 또는 앞 잡이 GPU 사용 중(오브젝트당 60~90초) | `docker compose ps`로 objects/body 기동 확인, 필요 시 `--profile full`로 재기동. 대기열은 `queue_position`으로 확인 |
| 서명 URL 접근이 403 | IAM 전파 지연(1~2분) 또는 SA에 `serviceAccountTokenCreator` 미부여, 또는 TTL 만료 | `./deploy/04-gcs-setup.sh` 재실행 후 1~2분 대기. 만료된 URL은 잡 재조회로 갱신되지 않으므로 잡을 새로 생성해야 함 |
| 브라우저에서 GLB 로드 실패 (CORS 오류) | GCS 버킷에 CORS 미설정 / 서버 `CORS_ORIGINS`에 오리진 누락 | §5.1의 버킷 CORS 설정 + `.env` `CORS_ORIGINS` 등록 |
| 로그에 "The model and loaded state dict do not match exactly / missing keys" | SAM 3D Body의 정상 동작 (strict=False 로드) | 무시해도 됩니다 |
| `nvidia-smi` 실패로 02 스크립트 중단 | 첫 부팅의 드라이버 자동 설치가 아직 진행 중 | 몇 분 뒤 `./deploy/02-setup-vm.sh` 재실행, 계속 실패하면 VM 재부팅 후 재시도 |
