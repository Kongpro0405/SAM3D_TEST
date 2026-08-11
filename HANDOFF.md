# HANDOFF — 다른 PC에서 이어서 개발하기

> 이 문서는 이 저장소를 clone한 새 환경(GCP 배포를 실행할 PC)에서 개발을 이어가기 위한
> 인수인계 문서입니다. 마지막 갱신: 2026-08-11

## 1. 현재 상태 요약

**완료된 것**
- 서버 코드 전체: objects-api(SAM 2 클릭→마스크 + SAM 3D Objects, :8001),
  body-api(SAM 3D Body, :8002), 공용 모듈([server/common](server/common)),
  nginx 리버스 프록시, docker-compose(프로필 full/objects/body)
- GCP 배포 스크립트 5종([deploy/](deploy)) — VM 생성 → 환경 구축 → 모델 다운로드 → GCS 설정 → 스모크 테스트
- TypeScript 클라이언트 SDK([client/](client)) — Virtual Studio(React 19 + R3F + Zustand)에 드롭인용, 타입체크 통과
- 브라우저 테스트 페이지([examples/test-viewer.html](examples/test-viewer.html)) — 스튜디오 연동 전 API 검증용
- 문서: API 계약서, 업스트림 리서치, 한국어 배포 가이드
- 검증: 파이썬 전 파일 문법 체크, TS 타입체크, 셸 스크립트 LF 확인, 3중 교차 코드리뷰(결함 9건 수정 완료)

**아직 안 된 것 (이 환경에서 불가능했던 것)**
- Docker 이미지 빌드 (Windows에 Docker 없음)
- GPU 추론 실행 테스트 (CUDA GPU 없음)
- 즉, **GCP VM에 올리는 순간이 최초의 통합 테스트**입니다. 특히 objects 이미지는
  CUDA 확장 소스 빌드(pytorch3d, flash-attn 폴백, nvdiffrast, gsplat)가 많아
  첫 빌드에서 손질이 필요할 수 있습니다.

## 2. 문서 지도 (무엇이 기준인가)

| 문서 | 역할 |
|---|---|
| [docs/CONTRACT.md](docs/CONTRACT.md) | **단일 기준 문서.** 엔드포인트/JSON/env/포트/모듈 시그니처/파일 구조 전부. 코드를 바꾸면 이 문서도 같이 갱신할 것 |
| [docs/RESEARCH.md](docs/RESEARCH.md) | 업스트림 3개 레포(sam-3d-objects, sam-3d-body, sam2)의 검증된 사실. 버전 핀·설치 순서·API 시그니처의 근거 |
| [docs/GCP-DEPLOY.md](docs/GCP-DEPLOY.md) | 배포 실행 가이드(한국어). 트러블슈팅 표 포함 |
| [client/README.md](client/README.md) | 스튜디오 앱 연동 방법 + 전체 플로우 예제 |
| [README.md](README.md) | 개요/아키텍처/API 한눈에 보기 |

## 3. 새 PC 준비물 체크리스트

### 지금 즉시 (승인 대기가 병목)
- [ ] HuggingFace 계정으로 게이트 접근 신청 — **수동 승인, 며칠 걸릴 수 있음**
  - https://huggingface.co/facebook/sam-3d-objects
  - https://huggingface.co/facebook/sam-3d-body-dinov3
- [ ] HF 액세스 토큰 발급 (read 권한이면 충분) → 배포 시 `HF_TOKEN`으로 사용

### GCP 준비
- [ ] GCP 프로젝트 + 결제 활성화
- [ ] `gcloud` CLI 설치 + `gcloud auth login` + `gcloud config set project <프로젝트ID>`
- [ ] GPU 쿼터 신청: `NVIDIA_A100_GPUS` (권장) 또는 `NVIDIA_L4_GPUS` (body 전용이면 충분)
  - A100 40GB 권장 이유: SAM 3D Objects 공식 요구 VRAM 32GB. L4 24GB로 objects를 돌리면 OOM 가능성 높음

### 코드
- [ ] `git clone <이 저장소>` (VM에서 직접 clone하거나, 로컬 clone 후 `gcloud compute scp`)
- [ ] 스튜디오 쪽 PC: [client/](client)를 스튜디오 리포에 복사하거나 `file:` 의존성으로 설치

## 4. 배포 순서 (요약 — 상세는 docs/GCP-DEPLOY.md)

```bash
# 로컬(gcloud 있는 곳)에서
bash deploy/01-create-vm.sh        # VM + 방화벽 생성
bash deploy/04-gcs-setup.sh        # GCS 버킷 + 서명 URL 권한

# VM에 SSH 접속 후 (저장소 clone 되어 있는 상태)
bash deploy/02-setup-vm.sh         # docker/nvidia toolkit 확인 + 이미지 빌드 (오래 걸림)
export HF_TOKEN=hf_...
bash deploy/03-download-models.sh  # 게이트 체크포인트 + SAM2 + 캐시 프리페치
cd server && cp .env.example .env  # API_KEY, STORAGE_MODE=gcs, GCS_BUCKET 등 수정
docker compose --profile full up -d

# 검증 (아무 곳에서나)
BASE_URL=http://<VM_IP> API_KEY=<키> IMAGE=photo.jpg bash deploy/05-smoke-test.sh
BASE_URL=http://<VM_IP> API_KEY=<키> IMAGE=photo.jpg bash deploy/05-smoke-test.sh --human
```

브라우저 검증: `examples/test-viewer.html`을 열고 서버 주소/API 키 입력 → 업로드 → 클릭 → 3D.

## 5. 알려진 리스크와 대응 포인트

| 리스크 | 내용 / 대응 |
|---|---|
| objects 이미지 첫 빌드 실패 | flash-attn 프리빌트 휠 URL이 안 맞으면 소스 빌드 폴백(느림). pytorch3d/nvdiffrast는 `TORCH_CUDA_ARCH_LIST=8.0;8.6;8.9`로 GPU 없는 빌드머신에서도 컴파일되게 해둠. 실패 시 해당 RUN 스텝 로그부터 확인 |
| objects OOM | 공식 최소 VRAM 32GB. L4(24GB)에서 OOM이면 A100으로. body만 쓸 거면 `--profile body`로 L4 운영 가능 |
| 텍스처 색 바램 | `OBJECTS_RENDERING_ENGINE=nvdiffrast`(기본)가 정상. `pytorch3d`로 폴백하면 색이 바랜다(업스트림 issue #75) |
| 업스트림 레포 변경 | Dockerfile이 `main`을 clone함. 빌드가 갑자기 깨지면 업스트림 커밋 변경 의심 → 특정 커밋으로 핀 고정 고려 |
| detectron2 segfault | torch 설치 후 `--no-build-isolation --no-deps`로 빌드해야 함(이미 그렇게 되어 있음). 순서 바꾸지 말 것 |
| 첫 요청이 매우 느림 | 모델 로드 수 분 소요. `MODEL_PRELOAD=true`(기본)면 컨테이너 시작 직후 백그라운드 로드됨. `/healthz`의 `model_loaded`로 확인 |
| HF 게이트 거절/지연 | 실명/소속을 정확히 적어 신청. 거절 사례 있음(업스트림 issue 참고) |
| 비용 | A100은 시간당 과금이 큼. **안 쓸 때 VM 정지** 필수. `SPOT=true`로 스팟 인스턴스 생성 가능(선점 시 자동 정지) |

## 6. 다음 개발 과제 (우선순위 제안)

1. **GCP 실배포 + 스모크 테스트 통과** — 여기서 나오는 문제 수정이 최우선
2. 스튜디오 앱에 `client/` SDK 연동 (클릭 UI → segment → 잡 → `Sam3dGlb`로 뷰포트 배치)
3. (선택) 잡 완료 웹훅/콜백 — 현재는 폴링 방식만 있음. 서버 간 연동이 필요해지면 `callback_url` 추가
4. (선택) HTTPS — 현재 nginx는 :80 평문. 외부 공개 운영 전에 도메인 + TLS(certbot 또는 GCP LB) 필요
5. (선택) 사물 여러 개 일괄 처리 API, 결과물 IndexedDB 캐싱(스튜디오 쪽)

## 7. 개발 규칙

- 서버/클라이언트에 걸치는 변경은 **CONTRACT.md 먼저 수정 → 양쪽 코드 반영** 순서로
- 업스트림 관련 "왜 이 버전/이 순서인가"가 궁금하면 RESEARCH.md의 해당 섹션과 gotchas를 먼저 볼 것
- `.env`는 절대 커밋하지 않음(.gitignore에 있음). API_KEY는 배포마다 새로 생성 권장
