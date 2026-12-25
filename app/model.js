// Runs the matching model on this device. Photos are never uploaded.
import * as ort from "./vendor/ort.wasm.min.mjs";

const SIDE = 224;
const url = (p) => new URL(p, import.meta.url).href;
ort.env.wasm.wasmPaths = url("./vendor/");
ort.env.wasm.numThreads = globalThis.crossOriginIsolated
  ? Math.min(4, navigator.hardwareConcurrency || 1)
  : 1;

let session;
export function loadModel() {
  session ??= ort.InferenceSession.create(url("./model/pawid.onnx"), {
    executionProviders: ["wasm"],
  }).catch((e) => {
    session = undefined; // allow a retry after a dropped connection
    throw e;
  });
  return session;
}

/** Fingerprint of a square canvas: 384 numbers, unit length. */
export async function fingerprint(canvas) {
  const s = await loadModel();
  // Halve repeatedly first: one big canvas downscale skips pixels.
  let src = canvas;
  while (src.width > SIDE * 2) src = scaled(src, src.width / 2);
  const { data } = scaled(src, SIDE).getContext("2d").getImageData(0, 0, SIDE, SIDE);
  const n = SIDE * SIDE;
  const x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++)
    for (let c = 0; c < 3; c++) x[c * n + i] = data[4 * i + c] / 255;
  const out = await s.run({ image: new ort.Tensor("float32", x, [1, 3, SIDE, SIDE]) });
  return Array.from(out.embedding.data, (v) => Math.round(v * 1e5) / 1e5);
}

export function scaled(src, side) {
  const c = document.createElement("canvas");
  c.width = c.height = Math.round(side);
  const g = c.getContext("2d", { willReadFrequently: true });
  g.imageSmoothingQuality = "high";
  g.drawImage(src, 0, 0, c.width, c.height);
  return c;
}
