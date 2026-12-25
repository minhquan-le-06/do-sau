// Takes the place of projects/do-sau/do_sau/static/networks.js in the Android app: the same names, but the networks run
// outside the browser, in Networks.kt, which is several times faster. A worker can't talk to the app, so android.js passes everything on.

export const status = { state: "loading", progress: 0, error: "", megabytes: 0, threads: 1 };

const GET_READY = 0, DEPTH = 1, SHARES = 2; // as in Wire.kt
const HEAD = 16; // bytes: four whole numbers come before the values
const phone = new BroadcastChannel("networks");
const waiting = new Map();
let tickets = 0;

phone.onmessage = ({ data }) => {
  const [ticket, fine, width, height] = new Int32Array(data, 0, 4);
  const asked = waiting.get(ticket);
  if (!asked) return;
  waiting.delete(ticket);
  if (fine) asked.done({ data: new Float32Array(data, HEAD), width, height });
  else asked.fail(new Error(new TextDecoder().decode(new Uint8Array(data, HEAD))));
};

function ask(job, width = 0, height = 0, ...layers) {
  const message = new ArrayBuffer(HEAD + layers.reduce((size, layer) => size + layer.byteLength, 0));
  const ticket = ++tickets;
  new Int32Array(message, 0, 4).set([ticket, job, width, height]);
  let from = HEAD;
  for (const layer of layers) {
    new Float32Array(message, from, layer.length).set(layer);
    from += layer.byteLength;
  }
  return new Promise((done, fail) => {
    waiting.set(ticket, { done, fail });
    phone.postMessage(message);
  });
}

export async function load() {
  Object.assign(status, { state: "loading", error: "" });
  try {
    const { width } = await ask(GET_READY);
    Object.assign(status, { state: "ready", threads: width });
  } catch (error) {
    Object.assign(status, { state: "error", error: `Không mở được mô hình (${error.message}). Đóng bớt app khác rồi bấm Thử lại.` });
  }
}

export const depthOf = ({ values, width, height }) => ask(DEPTH, width, height, values);

export async function loadEdges() {} // the app opens it when it is first needed

export const sharesOf = async (colours, depths, width, height) => (await ask(SHARES, width, height, colours, depths)).data;
