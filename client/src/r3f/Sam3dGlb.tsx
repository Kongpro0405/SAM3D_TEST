import { useMemo } from "react";
import type { JSX } from "react";
import { useGLTF } from "@react-three/drei";
import type { ThreeElements } from "@react-three/fiber";

export type Sam3dGlbProps = Omit<ThreeElements["group"], "children"> & {
  /** GLB asset URL from a job result (signed GCS URL or /files/ URL). */
  url: string;
};

/**
 * Renders a SAM 3D result GLB inside an R3F scene. The drei-cached scene is
 * cloned (deep) so the same URL can be mounted multiple times independently.
 * Vertex-colored GLBs (texture: false) load via COLOR_0 automatically.
 */
export function Sam3dGlb({ url, ...groupProps }: Sam3dGlbProps): JSX.Element {
  const gltf = useGLTF(url);
  const scene = useMemo(() => gltf.scene.clone(true), [gltf.scene]);
  return (
    <group {...groupProps}>
      <primitive object={scene} />
    </group>
  );
}

/** Warms the drei GLTF cache so <Sam3dGlb> mounts without a load flash. */
export function preloadSam3dGlb(url: string): void {
  useGLTF.preload(url);
}
