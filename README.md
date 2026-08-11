# sam3d — SAM 3D GCP 추론 서버 + 클라이언트 SDK

한 장의 RGB 이미지에서 3D 에셋을 만드는 API 서버입니다. Meta의
**SAM 2**(클릭→마스크 세그먼트), **SAM 3D Objects**(사물 → 텍스처 GLB/3DGS
PLY), **SAM 3D Body**(사람 → 휴먼 메시 GLB)를 GCP GPU VM 위에 Docker로
서빙하고, React 기반 "Virtual Studio" 웹 앱(React 19 + TypeScript + Vite +
Three.js + React Three Fiber + Zustand)에서 HTTP로 호출해 사용합니다.

- 세그먼트(클릭→마스크)는 **동기 API** (1초 미만)
- 3D 재구성은 느리므로(오브젝트당 약 60~90초) **비동기 잡 API** (생성 → 폴링)
- 결과물은 GCS **V4 서명 URL**(또는 로컬 모드의 `/files/*` URL)로 반환

> **다른 PC에서 이어서 개발하려면 [HANDOFF.md](HANDOFF.md)부터 읽으세요** —
> 현재 상태, 준비물 체크리스트(HF 게이트 승인 필수!), 배포 순서, 알려진 리스크 정리.

## 아키텍처

```mermaid
flowchart LR
  subgraph BROWSER["Virtual Studio (브라우저)"]
    VS["React 19 + R3F<br/>sam3d-client SDK"]
  end
  subgraph VM["GCP GPU VM — Docker Compose (A100 40GB 권장)"]
    NG["nginx :80"]
    OBJ["objects-api :8001<br/>SAM 2 클릭→마스크<br/>+ SAM 3D Objects"]
    BODY["body-api :8002<br/>SAM 3D Body<br/>(사람 검출기 내장)"]
    DATA[("/data 공유 볼륨<br/>이미지·마스크·잡 DB·캐시·GPU 락")]
  end
  GCS[("GCS 버킷<br/>결과 GLB / PLY")]
  VS -- "X-API-Key<br/>JSON / multipart" --> NG
  NG -- "/v1/images*<br/>/v1/objects/*" --> OBJ
  NG -- "/v1/humans/*" --> BODY
  OBJ --- DATA
  BODY --- DATA
  OBJ -- "결과 업로드" --> GCS
  BODY -- "결과 업로드" --> GCS
  VS -. "서명 URL로 GLB 로드" .-> GCS
```

GPU는 한 장을 두 서비스가 공유하며, GPU 구간은 컨테이너를 가로지르는 파일
락(`/data/locks/gpu.lock`)으로 직렬화됩니다.

## 리포 구조

| 경로 | 내용 |
|---|---|
| `docs/GCP-DEPLOY.md` | **GCP 배포 단계별 가이드 (여기부터 시작)** |
| `docs/CONTRACT.md` | API/모듈 구현 계약 (전체 코드베이스의 단일 기준) |
| `docs/RESEARCH.md` | 업스트림 Meta 저장소 검증 조사 자료 |
| `server/common/` | 공용 파이썬 패키지 `sam3d-common` (설정·인증·잡 저장소·GPU 락·스토리지) |
| `server/objects/` | objects-api 이미지 — SAM 2 세그먼트 + SAM 3D Objects 재구성 |
| `server/body/` | body-api 이미지 — SAM 3D Body 휴먼 메시 |
| `server/docker-compose.yml` | nginx + objects + body (프로파일: `full` / `objects` / `body`) |
| `server/.env.example` | 전체 환경변수 문서 겸 템플릿 |
| `deploy/01-create-vm.sh` … `05-smoke-test.sh` | GCP VM 생성 → 셋업 → 모델 다운로드 → GCS 설정 → 스모크 테스트 |
| `client/` | TypeScript 클라이언트 SDK `sam3d-client` (core / react / r3f 엔트리) |
| `examples/test-viewer.html` | 빌드 없이 여는 브라우저 테스트 뷰어 (three.js CDN) |

## 빠른 시작

1. **배포**: [`docs/GCP-DEPLOY.md`](docs/GCP-DEPLOY.md)를 따라 진행합니다.
   Hugging Face 게이트 승인(수동, 며칠 소요 가능)이 선행 조건이므로 **문서의
   0단계부터** 시작하세요.
2. **동작 확인**: 배포 후 종단 테스트:

   ```bash
   BASE_URL=http://<VM_IP> API_KEY=<키> IMAGE=./photo.jpg ./deploy/05-smoke-test.sh
   BASE_URL=http://<VM_IP> API_KEY=<키> ./deploy/05-smoke-test.sh --human ./person.jpg
   ```

3. **브라우저 테스트**: `examples/test-viewer.html`을 열어 서버 주소와 API
   키를 입력하면 업로드 → 클릭 세그먼트 → 3D 생성 → GLB 뷰어까지 바로
   확인할 수 있습니다.
4. **스튜디오 연동**: [`client/README.md`](client/README.md) — `sam3d-client`
   SDK 설치와 Vite + R3F 앱 연동 예제(클릭→마스크→3D→뷰포트 배치 전체 플로우).

## API 한눈에 보기

인증: 모든 `/v1/*` 요청에 `X-API-Key: <API_KEY>` 헤더 필수 (401 반환).
오류 응답은 항상 `{"error": {"code": "<snake_case>", "message": "<설명>"}}`
형태입니다 (`unauthorized` / `not_found` / `invalid_input` / `too_large` /
`job_failed` / `internal`).

| 메서드 · 경로 | 서비스 | 방식 | 설명 |
|---|---|---|---|
| `POST /v1/images` | objects-api | 동기 | 이미지 업로드(multipart `file`, jpeg/png/webp, 최대 변 8192px) → `image_id` |
| `POST /v1/images/{image_id}/segment` | objects-api | 동기 (<1초) | 클릭 점/박스 → SAM 2 마스크 목록 (점수 내림차순, `mask_id` + `png_base64`; `prev_mask_id`로 반복 정제) |
| `POST /v1/objects/jobs` | objects-api | 비동기 (202) | `image_id`+마스크로 SAM 3D Objects 잡 생성. `options`: `seed`·`texture`·`texture_size`·`simplify`·`with_splat` |
| `GET /v1/objects/jobs/{job_id}` | objects-api | 폴링 | 잡 상태(`queued`/`running`/`succeeded`/`failed`) → 성공 시 GLB(+PLY) URL과 `pose` |
| `POST /v1/humans/jobs` | body-api | 비동기 (202) | SAM 3D Body 잡 생성. `options`: `point`·`bbox`·`inference_type`(`full`/`body`)·`max_people` |
| `GET /v1/humans/jobs/{job_id}` | body-api | 폴링 | 성공 시 전체 씬 `scene_glb` + 인물별 `glb`, bbox·초점거리·`cam_t` |
| `GET /healthz` | objects-api | 동기 | 헬스체크 (무인증, 모델 로드/큐 깊이/GPU 상태) |
| `GET /v1/humans/healthz` | body-api | 동기 | body-api 헬스체크 (무인증) |
| `GET /files/*` | nginx | 동기 | `STORAGE_MODE=local`일 때 결과 파일 서빙 |

요청/응답 JSON의 정확한 스키마는 [`docs/CONTRACT.md`](docs/CONTRACT.md) §4를
참고하세요.

## 로컬(Windows)에서는 추론이 불가합니다

추론 스택은 **Linux + NVIDIA CUDA GPU 전용**입니다 — CUDA 소스 빌드
확장(flash-attn, pytorch3d, gsplat, nvdiffrast, detectron2), `fcntl` 파일 락,
그리고 SAM 3D Objects의 공식 최소 사양(VRAM 32GB) 때문에 Windows
워크스테이션에서는 서버를 실행하거나 테스트할 수 없습니다. 이 저장소에서
코드를 수정한 뒤에는 **GCP VM에 배포하고** `deploy/05-smoke-test.sh`와
`examples/test-viewer.html`로 테스트하는 것이 기본 워크플로입니다.
(클라이언트 SDK(`client/`)의 타입체크·빌드는 로컬에서 가능합니다:
`npm run typecheck` / `npm run build`.)

## 라이선스 고지

이 저장소는 모델 가중치를 포함하지 않습니다. 사용하는 업스트림 모델의
라이선스는 다음과 같습니다:

- **SAM 3D Objects / SAM 3D Body** — 코드와 가중치 모두 Meta의 **SAM
  License**(자체 라이선스, OSI 오픈소스 아님):
  - **상업적 사용 허용** — 로열티 없는 사용·복제·배포·파생물 제작 라이선스와
    특허 라이선스가 부여되며, 비상업 제한이나 MAU 상한이 없습니다.
  - 다만 의무가 있습니다: **재배포(파생물 포함) 시 동일한 계약 조건으로,
    라이선스 사본을 동봉**해야 하고, 연구 발표 시 사용 사실을 명시해야 하며,
    리버스 엔지니어링 금지, Trade Controls(군사·무기·핵·스파이 용도 금지,
    제재 지역 사용 불가) 준수가 요구됩니다. Meta 상대 특허/IP 소송 시
    라이선스가 종료됩니다.
  - 체크포인트는 Hugging Face **게이트(수동 승인)** 저장소로만 배포됩니다 —
    승인받은 계정의 토큰으로 직접 다운로드해야 합니다.
- **SAM 2** — 코드와 체크포인트 모두 **Apache 2.0** (게이트 없음).
- 기타 구성요소: detectron2(Apache-2.0), MoGe(MIT), DINOv3 코드(DINOv3
  License) 등 각자의 라이선스를 따릅니다.

서비스/제품에 이 서버를 포함해 배포할 경우 SAM License 사본 동봉 등 위 의무
사항을 반드시 확인하세요. 원문은 각 업스트림 저장소의 `LICENSE` 파일을
참고하세요 (요약 근거: [`docs/RESEARCH.md`](docs/RESEARCH.md)).
