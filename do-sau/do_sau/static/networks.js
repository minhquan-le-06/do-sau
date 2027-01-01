// The two networks, run in the browser on this computer's CPU: one measures depth, a small one finds the edges of things.
// The Android app has its own version of this file, with the same names, that runs them outside the browser: do-sau-android.

// The 27 MB version of the same model. In a browser it is as fast as the 99 MB one the local app uses, and almost as exact.
const MODEL = {
  url: "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model_quantized.onnx",
  sha256: "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d",
  size: 27258801,
};

export const status = { state: "loading", progress: 0, error: "", megabytes: Math.round(MODEL.size / 1e6), threads: 1 };
let ort, session, edgeFile, edgeSession;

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
  if (done !== MODEL.size) throw new Error("kết nối bị ngắt giữa chừng");
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  if ([...digest].map((b) => b.toString(16).padStart(2, "0")).join("") !== MODEL.sha256) throw new Error("tệp tải về bị hỏng");
  await store?.put(MODEL.url, new Response(bytes)).catch(() => {}); // a full disk only means downloading again next time
  return bytes.buffer;
}

/** The small network that finds edges, or null. It comes along with the model, so nothing has to be fetched later, and again after a failure.
 * The time limit is there because everything else waits for the job that asks for it. */
const fetchEdges = () =>
  (edgeFile ??= fetch(new URL("./mep.onnx", import.meta.url), { signal: AbortSignal.timeout(20_000) })
    .then((reply) => (reply.ok ? reply.arrayBuffer() : Promise.reject(new Error(`máy chủ trả lời ${reply.status}`))))
    .catch((error) => (console.warn("mep.onnx:", error), (edgeFile = null))));

export async function load() {
  Object.assign(status, { state: "loading", progress: 0, error: "" });
  fetchEdges();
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

/** Relative depth, larger is nearer, from what modelInput() in imaging.js makes. All three are { data or values, width, height }. */
export async function depthOf({ values, width, height }) {
  const feed = { [session.inputNames[0]]: new ort.Tensor("float32", values, [1, 3, height, width]) };
  const output = (await session.run(feed))[session.outputNames[0]];
  const [down, across] = output.dims.slice(-2);
  return { data: output.data, width: across, height: down };
}

/** Get the small network ready. Only needed before sharesOf(), and quick once it is there. */
export async function loadEdges() {
  try {
    edgeSession ??= await ort.InferenceSession.create(await fetchEdges(), { executionProviders: ["wasm"] });
  } catch (error) {
    edgeFile = null;
    throw error;
  }
}

/** How much of every point belongs to the nearer side of the edge it lies at. `colours` holds three layers of 0..1, `depths` one. */
export async function sharesOf(colours, depths, width, height) {
  const { share } = await edgeSession.run({
    photo: new ort.Tensor("float32", colours, [1, 3, height, width]),
    depth: new ort.Tensor("float32", depths, [1, 1, height, width]),
  });
  return share.data;
}
