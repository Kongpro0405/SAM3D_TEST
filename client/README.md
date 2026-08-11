# sam3d-client

SAM 3D GCP 추론 서버(API v1)를 위한 TypeScript 클라이언트 SDK입니다.
React 19 + TypeScript + Vite + Three.js + React Three Fiber(R3F) + Zustand
기반의 Virtual Studio 앱에 바로 연동할 수 있도록 3개의 엔트리 포인트를
제공합니다.

| 엔트리 | import 경로 | 내용 |
|---|---|---|
| core | `sam3d-client` | 순수 API 클라이언트 (브라우저 fetch만 사용, 런타임 의존성 0) |
| react | `sam3d-client/react` | `useSam3dJob` 훅 + Zustand 슬라이스 팩토리 |
| r3f | `sam3d-client/r3f` | 결과 GLB를 씬에 배치하는 `<Sam3dGlb>` 컴포넌트 |

요구 사항: Node.js >= 18(빌드용), 브라우저 환경(fetch/FormData/Canvas).
peer 의존성은 전부 선택 사항입니다 — core만 쓰면 아무것도 필요 없고,
react/r3f 엔트리를 쓸 때만 각각 `react >=18`, `three` +
`@react-three/fiber >=8` + `@react-three/drei >=9`, `zustand >=4`가
필요합니다.

## 설치

이 패키지는 npm 레지스트리에 배포되지 않습니다. 두 가지 방법 중 하나로
설치하세요.

### 방법 1 — `file:` 의존성 (권장)

이 저장소를 앱 옆에 두고(예: 모노레포 또는 형제 디렉터리) 빌드 후 참조:

```bash
# 1) SDK 빌드 (dist/ 생성)
cd sam3d/client
npm install
npm run build

# 2) 앱에서 file: 의존성으로 추가
cd ../../my-studio-app
npm install ../sam3d/client
```

`package.json`에는 `"sam3d-client": "file:../sam3d/client"` 형태로
기록됩니다. SDK를 수정했다면 `client/`에서 다시 `npm run build` 하세요.

### 방법 2 — 소스 복사

빌드 단계를 원치 않으면 `client/src/` 디렉터리를 통째로 앱의
`src/lib/sam3d/` 등으로 복사해서 직접 import 해도 됩니다. 소스는 부수효과
없는 평범한 TS/TSX이므로 Vite가 그대로 컴파일합니다. (복사 시 import 경로의
`.js` 확장자는 Vite/TS `moduleResolution: "bundler"` 설정에서 그대로
동작합니다.)

## 빠른 시작 (core)

```ts
import { Sam3dClient, Sam3dJobError, Sam3dTimeoutError } from "sam3d-client";

const client = new Sam3dClient({
  baseUrl: import.meta.env.VITE_SAM3D_BASE_URL, // 예: "http://VM_IP"
  apiKey: import.meta.env.VITE_SAM3D_API_KEY,
});

// 1) 이미지 업로드 (한 번 올리고 image_id로 재사용)
const image = await client.uploadImage(file); // { image_id, width, height }

// 2) 클릭 → 마스크 (동기, < 1초)
const seg = await client.segment(image.image_id, {
  points: [{ x: 512, y: 300, label: 1 }], // label: 1 전경, 0 배경 (픽셀 좌표)
  multimask: true,
});
const best = seg.masks[0]; // 점수 내림차순 정렬됨

// 3) 3D 재구성 잡 생성 + 완료 대기 (오브젝트당 약 60–90초)
const ref = await client.createObjectJob({
  image_id: image.image_id,
  mask_id: best.mask_id,
  options: { texture: true, seed: 42 },
});
try {
  const done = await client.waitForJob(ref, {
    intervalMs: 2000,
    timeoutMs: 10 * 60 * 1000,
    onUpdate: (snap) => console.log(snap.status, snap.progress?.stage),
  });
  if (done.kind === "object3d" && done.result) {
    const glb = done.result.assets.find((a) => a.kind === "glb");
    console.log("GLB URL:", glb?.url);
  }
} catch (err) {
  if (err instanceof Sam3dJobError) console.error("잡 실패:", err.job.error);
  else if (err instanceof Sam3dTimeoutError) console.error("시간 초과");
  else throw err;
}
```

휴먼 3D는 `createHumanJob`을 사용합니다:

```ts
const ref = await client.createHumanJob({
  image_id: image.image_id,
  options: {
    point: { x: 512, y: 300 },   // 이 점이 포함된 인물만 (선택)
    inference_type: "full",      // "body"는 약 2배 빠름 (손 품질 저하)
    max_people: 4,
  },
});
```

마스크 오버레이 헬퍼(브라우저 전용):

```ts
import { maskOverlayCanvas } from "sam3d-client";

// 마스크 부분만 색으로 칠해진 투명 캔버스 → 원본 이미지 위에 drawImage
const overlay = await maskOverlayCanvas(best.png_base64, "#4f8ff7", 0.5);
ctx.drawImage(overlay, 0, 0);
```

## Vite + R3F 앱 연동 예제 (클릭 → 세그먼트 → 3D → 뷰포트 배치)

`.env.local`:

```
VITE_SAM3D_BASE_URL=http://VM_IP
VITE_SAM3D_API_KEY=서버-.env의-API_KEY와-동일한-값
```

전체 플로우를 담은 예제 컴포넌트:

```tsx
// src/components/Sam3dPanel.tsx
import { useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls, Grid } from "@react-three/drei";
import {
  Sam3dClient,
  type SegmentMask,
  type SegmentPoint,
} from "sam3d-client";
import { useSam3dJob } from "sam3d-client/react";
import { Sam3dGlb, preloadSam3dGlb } from "sam3d-client/r3f";

const client = new Sam3dClient({
  baseUrl: import.meta.env.VITE_SAM3D_BASE_URL,
  apiKey: import.meta.env.VITE_SAM3D_API_KEY,
});

export function Sam3dPanel() {
  const [imageId, setImageId] = useState<string | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [points, setPoints] = useState<SegmentPoint[]>([]);
  const [masks, setMasks] = useState<SegmentMask[]>([]);
  const [selected, setSelected] = useState(0);
  const [glbUrl, setGlbUrl] = useState<string | null>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const { job, running, error, start, reset } = useSam3dJob(client);

  // 1) 업로드
  async function onFile(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const uploaded = await client.uploadImage(file);
    setImageId(uploaded.image_id);
    setImageUrl(URL.createObjectURL(file));
    setPoints([]);
    setMasks([]);
    setGlbUrl(null);
    reset();
  }

  // 2) 클릭 → 세그먼트 (좌클릭 전경, 우클릭 배경 / 화면 좌표 → 이미지 픽셀 변환)
  async function onImageClick(
    e: React.MouseEvent<HTMLImageElement>,
    label: 0 | 1,
  ) {
    e.preventDefault();
    const img = imgRef.current;
    if (!imageId || !img) return;
    const rect = img.getBoundingClientRect();
    const x = Math.round((e.clientX - rect.left) * (img.naturalWidth / rect.width));
    const y = Math.round((e.clientY - rect.top) * (img.naturalHeight / rect.height));
    const next: SegmentPoint[] = [...points, { x, y, label }];
    setPoints(next);
    const res = await client.segment(imageId, {
      points: next,
      multimask: true,
      prev_mask_id: masks[selected]?.mask_id, // 반복 정제
    });
    setMasks(res.masks.slice(0, 3));
    setSelected(0);
  }

  // 3) 3D 재구성 요청 → 완료 시 GLB URL 획득
  async function requestObject3d() {
    const mask = masks[selected];
    if (!imageId || !mask) return;
    const snapshot = await start(() =>
      client.createObjectJob({
        image_id: imageId,
        mask_id: mask.mask_id,
        options: { texture: true },
      }),
    );
    if (snapshot?.kind === "object3d" && snapshot.result) {
      const glb = snapshot.result.assets.find((a) => a.kind === "glb");
      if (glb) {
        preloadSam3dGlb(glb.url);
        setGlbUrl(glb.url);
      }
    }
  }

  return (
    <div style={{ display: "flex", gap: 16 }}>
      <div style={{ width: 480 }}>
        <input type="file" accept="image/*" onChange={onFile} />
        {imageUrl && (
          <div style={{ position: "relative" }}>
            <img
              ref={imgRef}
              src={imageUrl}
              style={{ width: "100%", cursor: "crosshair" }}
              onClick={(e) => onImageClick(e, 1)}
              onContextMenu={(e) => onImageClick(e, 0)}
            />
            {masks[selected] && (
              // 간단한 흰색 하이라이트. 색 틴트가 필요하면 maskOverlayCanvas 사용.
              <img
                src={`data:image/png;base64,${masks[selected].png_base64}`}
                style={{
                  position: "absolute",
                  inset: 0,
                  width: "100%",
                  opacity: 0.45,
                  mixBlendMode: "screen",
                  pointerEvents: "none",
                }}
              />
            )}
          </div>
        )}
        {masks.map((m, i) => (
          <button key={m.mask_id} onClick={() => setSelected(i)}>
            마스크 {i + 1} (점수 {m.score.toFixed(3)}){i === selected && " ✓"}
          </button>
        ))}
        <button onClick={requestObject3d} disabled={running || !masks.length}>
          {running ? `생성 중… ${job?.progress?.stage ?? job?.status ?? ""}` : "3D 생성"}
        </button>
        {error && <p style={{ color: "red" }}>{error.message}</p>}
      </div>

      {/* 4) 뷰포트 배치 */}
      <Canvas style={{ flex: 1, minHeight: 480 }} camera={{ position: [1.5, 1.2, 2.2], fov: 50 }}>
        <hemisphereLight intensity={1.1} />
        <directionalLight position={[3, 5, 2]} intensity={1.8} />
        <Grid args={[10, 10]} />
        {glbUrl && <Sam3dGlb url={glbUrl} position={[0, 0.5, 0]} />}
        <OrbitControls makeDefault />
      </Canvas>
    </div>
  );
}
```

포인트:

- `<Sam3dGlb>`는 drei의 `useGLTF`로 GLB를 로드하고 씬을 deep-clone 하므로
  같은 URL을 여러 번 배치해도 서로 독립적입니다. group props(`position`,
  `rotation`, `scale` 등)를 그대로 전달할 수 있습니다.
- `options.texture: false`로 만든 정점 색상(GLB `COLOR_0`) 모델도 별도 처리
  없이 로드됩니다.
- 오브젝트 결과의 `result.pose`(카메라 기준 회전/이동/스케일)를 사용하면
  원본 사진 구도에 맞춰 배치할 수 있습니다.
- 휴먼 결과는 `result.assets`의 `scene_glb`(전체 인물 씬) 또는
  `result.people[i].assets`의 인물별 `glb`를 사용하세요.

## Zustand 슬라이스 통합

스튜디오의 기존 스토어에 잡 상태를 합치고 싶을 때:

```ts
import { create } from "zustand";
import { createSam3dSlice, type Sam3dSlice } from "sam3d-client/react";

interface StudioState extends Sam3dSlice {
  // ...스튜디오의 다른 상태
}

export const useStudioStore = create<StudioState>()((...a) => ({
  ...createSam3dSlice(...(a as Parameters<typeof createSam3dSlice>)),
  // ...다른 슬라이스
}));

// 사용: 진행 상황은 sam3dJobs[job_id]로 반응형 구독
const snapshot = await useStudioStore
  .getState()
  .sam3dRequestObject3d(client, { image_id, mask_id });
```

`sam3dRequestObject3d` / `sam3dRequestHuman3d`는 잡 생성부터 완료까지
폴링하며 모든 중간 스냅샷을 `sam3dJobs`에 기록합니다. 실패 시
`Sam3dJobError`를 던지고 실패 스냅샷도 맵에 남습니다.

## CORS / API 키 주의사항

- **CORS**: 서버 `.env`의 `CORS_ORIGINS`에 개발/배포 오리진을 등록해야
  브라우저에서 호출할 수 있습니다. 예:
  `CORS_ORIGINS=http://localhost:5173,https://studio.example.com`
  (개발 편의용 `*`도 허용되지만 운영에서는 정확한 오리진을 권장).
- **GLB 다운로드 CORS**: `STORAGE_MODE=gcs`일 때 결과 GLB는 GCS 서명
  URL(`storage.googleapis.com`)로 제공됩니다. 브라우저에서 GLTFLoader로
  로드하려면 **GCS 버킷 자체에도 CORS 설정**이 필요합니다
  (`gcloud storage buckets update gs://버킷 --cors-file=cors.json`).
  서명 URL은 `SIGNED_URL_TTL_SECONDS`(기본 24시간) 후 만료되므로 영구
  보관하려면 받아서 재업로드하세요.
- **API 키**: 모든 `/v1/*` 요청에 `X-API-Key` 헤더가 필요합니다(키가
  없거나 틀리면 401). 이 SDK는 브라우저에서 직접 호출하는 구조라서 키가
  번들/네트워크 탭에 노출됩니다 — 데모/내부용으로만 쓰고, 외부 공개
  서비스라면 자체 백엔드 프록시를 두고 키를 서버 측에 보관하세요. 키를
  소스에 하드코딩하지 말고 `VITE_SAM3D_API_KEY` 같은 env 주입을 쓰세요.
- **헬스체크**: `client.health("objects")`는 `/healthz`(nginx가 objects
  서비스로 라우팅), `client.health("humans")`는 `/v1/humans/healthz`를
  호출합니다. 첫 요청 전에 `model_loaded: true`인지 확인하면 모델 웜업
  대기를 피할 수 있습니다.
- **타임아웃**: 3D 재구성은 오브젝트당 약 60–90초 + 대기열 시간이
  걸립니다. `waitForJob`의 기본 타임아웃은 10분이며 `timeoutMs`로 조정할
  수 있습니다. 업로드 이미지는 최대 변 8192px 제한(`too_large`)이
  있습니다.

## 스크립트

```bash
npm run typecheck  # tsc --noEmit
npm run build      # tsc → dist/ (.js + .d.ts)
```
