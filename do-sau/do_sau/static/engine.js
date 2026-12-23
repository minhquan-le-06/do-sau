// The whole app without a server: a background worker that runs the model on this computer's CPU and draws the pictures.
import { beyond, cut, drawMap, fitToPhoto, greyPng16, modelInput, normalise, refocus, relief, settle, spread } from "./imaging.js";

// The 27 MB version of the same model. In a browser it is as fast as the 99 MB one the local app uses, and almost as exact.
const MODEL = {
  url: "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model_quantized.onnx",
  sha256: "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d",
  size: 27258801,
};
const DETAILS = { nhanh: 252, vua: 518, ky: 770 };
const MAX_SIDE = 2048; // smaller than in the local app: a browser has less memory, above all on a phone
const PREVIEW = 1024;
const KEEP = 2;

const status = { state: "loading", progress: 0, error: "", megabytes: Math.round(MODEL.size / 1e6), threads: 1 };
const scenes = new Map();
let ort, session;

class Problem extends Error {}

async function fetchModel() {
  const store = await caches.open("do-sau").catch(() => null); // not available in some private windows
  const kept = await store?.match(MODEL.url);
  if (kept) return kept.arrayBuffer();
  const reply = await fetch(MODEL.url);
  if (!reply.ok) throw new Error(`máy chủ trả lời ${reply.status}`);
  const bytes = new Uint8Array(MODEL.size);
  let done = 0;
  for (const reader = reply.body.getReader(); ; ) {
    const { value, done: ended } = await reader.read();
    if (ended) break;
    if (done + value.length > MODEL.size) throw new Error("tệp tải về không đúng");
    bytes.set(value, done);
    done += value.length;
    status.progress = done / MODEL.size;
  }
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  if ([...digest].map((b) => b.toString(16).padStart(2, "0")).join("") !== MODEL.sha256) throw new Error("tệp tải về bị hỏng");
  await store?.put(MODEL.url, new Response(bytes)).catch(() => {}); // a full disk only means downloading again next time
  return bytes.buffer;
}

async function load() {
  Object.assign(status, { state: "loading", progress: 0, error: "" });
  let bytes;
  try {
    bytes = await fetchModel();
  } catch (error) {
    return Object.assign(status, { state: "error", error: `Chưa tải được mô hình (${error.message}). Kiểm tra mạng rồi bấm Thử lại.` });
  }
  try {
    ort ??= await import("./ort/ort.wasm.min.mjs");
    ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;
    // Several threads need a page isolated by the headers in vercel.json. Without them it still works, only slower.
    status.threads = ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 1, 8) : 1;
    session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }); // "wasm" is the CPU
    status.state = "ready";
  } catch (error) {
    Object.assign(status, { state: "error", error: `Trình duyệt này không mở được mô hình (${error.message}). Hãy thử Chrome hoặc Edge bản mới.` });
  }
}

async function openPhoto({ file, detail }) {
  const head = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  if (!head.length) throw new Problem("Tệp này trống. Hãy chọn một ảnh khác.");
  let bitmap;
  try {
    bitmap = await createImageBitmap(file); // also turns sideways photos upright
  } catch {
    const kind = String.fromCharCode(...head.slice(4, 12));
    if (/^ftyp(hei|hev|mif1|msf1)/.test(kind)) throw new Problem("Trình duyệt này chưa đọc được ảnh HEIC của iPhone. Hãy đổi sang JPG rồi mở lại.");
    throw new Problem("Tệp này không phải ảnh, hoặc ảnh bị hỏng. Hãy dùng tệp JPG, PNG hoặc WebP gốc.");
  }
  if (Math.min(bitmap.width, bitmap.height) < 16) throw new Problem("Ảnh quá nhỏ. Mỗi cạnh cần ít nhất 16 pixel.");
  const photo = pixelsOf(bitmap, MAX_SIDE);
  return measure({ photo, preview: pixelsOf(bitmap, PREVIEW) }, detail);
}

function pixelsOf(bitmap, side) {
  const scale = Math.min(1, side / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * scale)), height = Math.max(1, Math.round(bitmap.height * scale));
  const pen = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  pen.fillStyle = "#fff"; // behind see-through parts
  pen.fillRect(0, 0, width, height);
  pen.imageSmoothingQuality = "high";
  pen.drawImage(bitmap, 0, 0, width, height);
  return pen.getImageData(0, 0, width, height);
}

async function run(photo, short) {
  const input = modelInput(photo, short);
  const feed = { [session.inputNames[0]]: new ort.Tensor("float32", input.values, [1, 3, input.height, input.width]) };
  const output = (await session.run(feed))[session.outputNames[0]];
  const [height, width] = output.dims.slice(-2);
  return { data: output.data, width, height };
}

async function measure({ photo, preview }, detail) {
  if (status.state !== "ready") throw new Problem("Mô hình đang được chuẩn bị. Đợi một chút rồi thử lại.");
  const started = performance.now();
  let depth = await run(photo, DETAILS[detail]);
  if (detail === "ky") depth = settle(depth, await run(photo, DETAILS.vua));
  const seconds = (performance.now() - started) / 1000;
  const { width, height } = depth;
  const id = crypto.randomUUID();
  const measured = normalise(depth.data);
  scenes.set(id, { photo, preview, width, height, measured, shown: spread(measured) });
  while (scenes.size > KEEP) scenes.delete(scenes.keys().next().value);
  return { id, width: photo.width, height: photo.height, detail, seconds, beyond: beyond(depth.data) };
}

function sceneOf(id) {
  const scene = scenes.get(id);
  if (!scene) throw new Problem("Ảnh này không còn trong bộ nhớ. Hãy mở lại ảnh.");
  return scene;
}

async function picture({ id, view, full, options }) {
  const scene = sceneOf(id);
  let { data, width, height } = full ? scene.photo : scene.preview;
  if (view === "photo") return pack(data, width, height, "image/jpeg");
  if (view === "map" || view === "deep") {
    // For a small photo these get more points than the photo has, or lines and edges would be a few coarse blocks.
    const times = Math.max(1, PREVIEW / Math.max(width, height));
    [width, height] = [width, height].map((side) => Math.max(1, Math.round(side * times)));
  }
  // The 16-bit file is for other programs, so it holds the model's own spacing.
  const small = view === "depth16" ? scene.measured : scene.shown;
  const depth = fitToPhoto({ data: small, width: scene.width, height: scene.height }, width, height);
  if (view === "map") return pack(drawMap(depth, width, height, options.palette, options.contours), width, height, "image/png");
  if (view === "focus") return pack(refocus(data, depth, width, height, options.focus, options.strength), width, height, "image/jpeg");
  if (view === "depth16") return greyPng16(depth, width, height);
  if (view === "deep") {
    const pixels = new Uint8ClampedArray(width * height * 4);
    cut(depth, width, height).forEach((value, i) => {
      const steps = Math.round(value * 65535);
      pixels.set([steps >> 8, steps & 255, 0, 255], i * 4);
    });
    return pack(pixels, width, height, "image/png");
  }
  const grey = view === "relief" ? relief(depth, width, height) : depth;
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < grey.length; i++) {
    pixels[i * 4] = pixels[i * 4 + 1] = pixels[i * 4 + 2] = Math.round(grey[i] * 255);
    pixels[i * 4 + 3] = 255;
  }
  return pack(pixels, width, height, "image/png");
}

function pack(pixels, width, height, type) {
  const canvas = new OffscreenCanvas(width, height);
  canvas.getContext("2d").putImageData(new ImageData(pixels, width, height), 0, 0);
  return canvas.convertToBlob({ type, quality: 0.92 });
}

const jobs = {
  status: () => status,
  retry: () => void load(),
  open: openPhoto,
  again: ({ id, detail }) => measure(sceneOf(id), detail),
  picture,
};

// One job at a time, except asking for the status, which must answer while the model is loading.
let line = Promise.resolve();
self.onmessage = ({ data: { ticket, job, input } }) => {
  const work = async () => {
    try {
      self.postMessage({ ticket, result: await jobs[job](input) });
    } catch (error) {
      if (!(error instanceof Problem)) console.error(error);
      self.postMessage({ ticket, problem: error instanceof Problem ? error.message : "App gặp lỗi ngoài dự kiến. Hãy thử lại." });
    }
  };
  if (job === "status" || job === "retry") work();
  else line = line.then(work);
};
load();
