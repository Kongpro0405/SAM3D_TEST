/**
 * Browser helpers for the grayscale mask PNGs returned by the segment
 * endpoint (255 = object). Require DOM canvas APIs.
 */

function base64ToBytes(pngBase64: string): Uint8Array<ArrayBuffer> {
  const clean = pngBase64
    .replace(/^data:image\/[a-z0-9.+-]+;base64,/i, "")
    .replace(/\s+/g, "");
  const binary = atob(clean);
  const bytes = new Uint8Array(new ArrayBuffer(binary.length));
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

function get2dContext(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context is not available");
  return ctx;
}

/** Decodes a mask PNG (base64) into raw RGBA ImageData via createImageBitmap. */
export async function maskPngToImageData(pngBase64: string): Promise<ImageData> {
  const blob = new Blob([base64ToBytes(pngBase64)], { type: "image/png" });
  const bitmap = await createImageBitmap(blob);
  try {
    const canvas = document.createElement("canvas");
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = get2dContext(canvas);
    ctx.drawImage(bitmap, 0, 0);
    return ctx.getImageData(0, 0, bitmap.width, bitmap.height);
  } finally {
    bitmap.close();
  }
}

function parseCssColor(color: string): [number, number, number] {
  const canvas = document.createElement("canvas");
  canvas.width = 1;
  canvas.height = 1;
  const ctx = get2dContext(canvas);
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, 1, 1);
  const d = ctx.getImageData(0, 0, 1, 1).data;
  return [d[0], d[1], d[2]];
}

/**
 * Builds a mask-sized canvas tinted with `color` where the mask is set and
 * fully transparent elsewhere — draw it over the source image to highlight
 * the segmented object.
 */
export async function maskOverlayCanvas(
  pngBase64: string,
  color = "#4f8ff7",
  alpha = 0.5,
): Promise<HTMLCanvasElement> {
  const imageData = await maskPngToImageData(pngBase64);
  const [r, g, b] = parseCssColor(color);
  const out = document.createElement("canvas");
  out.width = imageData.width;
  out.height = imageData.height;
  const ctx = get2dContext(out);
  const overlay = ctx.createImageData(imageData.width, imageData.height);
  const src = imageData.data;
  const dst = overlay.data;
  for (let i = 0; i < src.length; i += 4) {
    const coverage = src[i]; // grayscale PNG: red channel carries the mask
    if (coverage > 0) {
      dst[i] = r;
      dst[i + 1] = g;
      dst[i + 2] = b;
      dst[i + 3] = Math.round((coverage / 255) * alpha * 255);
    }
  }
  ctx.putImageData(overlay, 0, 0);
  return out;
}
