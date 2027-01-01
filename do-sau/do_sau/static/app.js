import { Problem, connect } from "./backend.js";
import { PALETTES, subjectDepth, subjectSpot } from "./imaging.js";
import { Measure } from "./measure.js";
import { backOf, withoutStraight } from "./pick.js";
import { groundPlane } from "./places.js";
import { Solid } from "./solid.js";
import { Pace, Toys, film } from "./toys.js";

const $ = (id) => document.getElementById(id);
const seconds = (value) => value.toLocaleString("vi-VN", { maximumFractionDigits: value < 10 ? 2 : 1 });
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

const state = {
  view: "map",
  photo: null, // the last photo that was measured
  waiting: false, // a newer photo is on screen, but its depth isn't known yet
  depth: null, // { width, height, data } with one byte per point
  focus: 0.8,
};

/** The photo that the controls act on, or null while there is none or it is still being measured. */
const current = () => (state.waiting ? null : state.photo);

let noticeTimer;
function tell(error) {
  if (!(error instanceof Problem)) console.error(error);
  $("notice").textContent = error instanceof Problem ? error.message : "App gặp lỗi ngoài dự kiến. Hãy thử lại.";
  $("notice").hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => ($("notice").hidden = true), 8000);
}

/** Say on the photo that work is under way, unless it is over within `after` milliseconds. Call what this returns when it is. */
const jobs = [];
function working(text, after = 300) {
  const job = { text, due: false };
  const update = () => {
    const last = jobs.findLast(({ due }) => due);
    $("busy").hidden = !last;
    if (last) $("busy").textContent = last.text;
  };
  jobs.push(job);
  const timer = setTimeout(() => ((job.due = true), update()), after);
  if (!after) (job.due = true), update();
  return () => {
    clearTimeout(timer);
    if (jobs.includes(job)) jobs.splice(jobs.indexOf(job), 1);
    update();
  };
}

const pause = (time) => new Promise((go) => setTimeout(go, time));
/** The screen has shown what was changed until now. Long work waits for it, so that a pressed button answers first. */
const painted = () => Promise.race([new Promise((go) => requestAnimationFrame(() => setTimeout(go))), pause(100)]);

// Getting the model ready

let backend;
let ready = false;

async function watchModel() {
  let status;
  try {
    status = await backend.status();
  } catch (error) {
    status = { state: "error", error: error.message };
  }
  ready = status.state === "ready";
  $("machine").textContent = ready ? `${status.model}, ${status.where}` : "";
  for (const id of ["choose", "sample"]) $(id).disabled = !ready;
  $("loading").hidden = ready;
  $("loading").classList.toggle("failed", status.state === "error");
  $("retry").hidden = status.state !== "error";
  const share = status.progress || 0;
  const downloading = status.state === "loading" && share > 0 && share < 1;
  $("loading-bar").hidden = !downloading;
  $("loading-bar").value = share;
  $("loading-text").textContent =
    status.state === "error" ? status.error
    : downloading ? `Đang tải mô hình ${status.megabytes} MB, chỉ lần đầu: ${Math.round(share * 100)}%`
    : "Đang mở mô hình…";
  if (!ready && status.state !== "error") setTimeout(watchModel, 400);
}

$("retry").onclick = async () => {
  await backend.retry().catch(() => {});
  watchModel();
};

// Opening a photo

const detail = () => document.querySelector("[name=detail]:checked").value;

let measuring = false;
let files = []; // waiting to be measured, oldest first; the newest gets its turn first, the others only if it can't be opened
let latestFile = null;

function openFile(file) {
  if (!file) return;
  if (!ready) return tell(new Problem("Mô hình chưa sẵn sàng. Đợi một chút rồi thử lại."));
  latestFile = { file, name: cleanName(file.name) };
  showPreview(latestFile);
  measure(latestFile);
}

/** Show the photo itself straight away; the map is drawn over it when the depth is known. */
let previewUrl = null;
async function showPreview(job) {
  const url = URL.createObjectURL(job.file);
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
  } catch {
    URL.revokeObjectURL(url);
    return; // The browser can't show this file; the app may still be able to read it, or will say why not.
  }
  if (job !== latestFile || job.finished) {
    URL.revokeObjectURL(url);
    return;
  }
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = url;
  state.waiting = true;
  enterWork(image.naturalWidth, image.naturalHeight);
  $("aim").hidden = true;
  reveal("picture");
  $("picture").src = url;
}

/** Measure the newest file, or with none the open photo again at the chosen detail. One at a time, so the open photo is never lost. */
async function measure(newest) {
  if (newest) files.push(newest);
  if (measuring) return;
  measuring = true;
  $("opening").hidden = false; // the page shows either this or what working() says
  const done = working("Đang đo độ sâu…", 0);
  do {
    const job = files.pop() ?? {}, older = files;
    files = []; // from here on: what comes in while this one is being measured
    try {
      const result = await (job.file ? backend.open(job.file, detail()) : backend.again(state.photo, detail()));
      const { name, file } = job.file ? job : state.photo;
      const photo = { ...result, name, file };
      const depth = await readDepth(photo);
      Object.assign(state, { photo, depth });
      if (job.file) state.focus = subjectDepth(depth);
    } catch (error) {
      tell(error);
      files = [...older, ...files];
      if (!job.file) document.querySelector(`[name=detail][value=${state.photo.detail}]`).checked = true;
    }
    job.finished = true;
  } while (files.length || (state.photo && state.photo.detail !== detail())); // the detail may have been changed in the meantime
  measuring = false;
  state.waiting = false;
  done();
  $("opening").hidden = true;
  const { photo } = state;
  if (!photo) return leaveWork();
  $("timing").textContent = `Mô hình chạy ${seconds(photo.seconds)} giây trên CPU này, ảnh ${photo.width} × ${photo.height}.`;
  $("frame").dataset.detail = photo.detail;
  $("frame").classList.add("arriving");
  enterWork(photo.width, photo.height);
  await show();
  warm(photo);
}

/** A plain ASCII base for the names of saved files, whatever the photo was called. */
function cleanName(name) {
  const plain = name.replace(/\.[^.]*$/, "").replace(/đ/g, "d").replace(/Đ/g, "D").normalize("NFD").replace(/[^\x00-\x7f]/g, "");
  return plain.replace(/[^A-Za-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60) || "anh";
}

async function readDepth(photo) {
  const bitmap = await createImageBitmap(await backend.picture(photo, "depth"));
  try {
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const pen = canvas.getContext("2d", { willReadFrequently: true });
    pen.drawImage(bitmap, 0, 0);
    const rgba = pen.getImageData(0, 0, bitmap.width, bitmap.height).data;
    const data = new Uint8Array(bitmap.width * bitmap.height);
    for (let i = 0; i < data.length; i++) data[i] = rgba[i * 4];
    return { width: bitmap.width, height: bitmap.height, data };
  } finally {
    bitmap.close();
  }
}

function enterWork(width, height) {
  document.body.dataset.stage = "work";
  $("start").hidden = true;
  $("figure").hidden = $("panel").hidden = $("open").hidden = false;
  $("frame").dataset.shape = width / height;
  layout();
}

function leaveWork() {
  if (previewUrl) (URL.revokeObjectURL(previewUrl), (previewUrl = null));
  document.body.dataset.stage = "start";
  $("start").hidden = false;
  $("figure").hidden = $("panel").hidden = $("open").hidden = true;
}

function layout() {
  const shape = Number($("frame").dataset.shape);
  if (!shape || $("figure").hidden) return;
  const style = getComputedStyle($("stage"));
  const room = $("stage").clientWidth - 2 * parseFloat(style.paddingLeft) - (flat() ? 88 : 0);
  const tall = $("stage").clientHeight - 2 * parseFloat(style.paddingTop);
  const width = Math.max(1, Math.min(room, tall * shape));
  Object.assign($("frame").style, { width: `${Math.round(width)}px`, height: `${Math.round(width / shape)}px` });
  drawRuler();
  placeFocus();
}
new ResizeObserver(layout).observe($("stage"));

// Showing the current view

let drawing = false;
let wanted = null;
let interrupt = () => {}; // tells the drawing that is under way that something else is wanted now
let shownUrl = null;
const KEEP = 24; // finished pictures of one photo, so that going back to one takes no time
const drawnFor = new WeakMap(); // photo: what is asked for, and the promise of its picture

/** A picture of the photo at its usual size. The same one is drawn only once. */
function picture(photo, view, options = {}) {
  if (!drawnFor.has(photo)) drawnFor.set(photo, new Map());
  const pictures = drawnFor.get(photo), key = view + JSON.stringify(options);
  let made = pictures.get(key);
  if (!made) {
    made = backend.picture(photo, view, options);
    made.then(() => (made.ready = true), () => pictures.delete(key));
  }
  pictures.delete(key); // and at the end again: the first in the map is the one that wasn't used for longest
  pictures.set(key, made);
  if (pictures.size > KEEP) pictures.delete(pictures.keys().next().value);
  return made;
}

/** With nothing else to do, draw what the other tabs begin with. One after the other, and never while the person waits for something. */
async function warm(photo) {
  const steps = [() => preparePlay()];
  if (backend.eager) steps.push(
    () => picture(photo, "photo"),
    () => picture(photo, "focus", optionsOf("focus")),
    () => picture(photo, "deep"),
    () => picture(photo, "relief"),
  );
  for (const step of steps) {
    do await pause(150);
    while (jobs.length || drawing);
    if (photo !== current()) return;
    await Promise.resolve(step()).catch(() => {}); // whoever opens that tab is told
  }
}

const options = () => optionsOf(state.view);
function optionsOf(view) {
  if (view === "cutout") {
    const { spot, back, ground, marks } = thing(), high = 1 - $("before").value / 100;
    return { low: round(back), high: round(high), ...($("alone").checked && { spot: spot.map(round) }), ...(ground && $("no-ground").checked && { ground: ground.map(round) }), ...(marks.length && { marks: marks.join(";") }) };
  }
  return view === "map"
    ? { palette: document.querySelector("[name=palette]:checked").value, contours: Number($("contours").value) }
    : { focus: Number(state.focus.toFixed(3)), strength: $("strength").value / 100 };
}

/** The views the page draws by itself, all the time, instead of asking for a picture. */
const live = () => state.view === "solid" || state.view === "play";
/** The views where the ruler beside the photo says something. */
const flat = () => ["map", "focus", "cutout"].includes(state.view);

/** Show the picture that matches the controls: first a small one, which is quick, and the full one once the controls rest. */
async function show() {
  updateOutputs();
  interrupt();
  if (!current()) return;
  $("original").hidden = !flat();
  if (state.view === "room") return measurer.show();
  // Until this photo's relief is ready, the last flat picture stays, never another photo's relief.
  const ready = { solid: solidLoaded, play: playLoaded }[state.view]?.file === current().file;
  reveal(live() && ready ? state.view : "picture");
  if (state.view === "solid") return showSolid();
  if (state.view === "play") return showPlay();
  wanted = { photo: state.photo, view: state.view, options: options() };
  if (drawing) return;
  drawing = true;
  while (wanted) {
    const { photo, view, options } = wanted;
    wanted = null;
    const other = new Promise((go) => (interrupt = go));
    const put = (blob, draft) => {
      if (!blob || photo !== current() || view !== state.view) return;
      const old = shownUrl;
      shownUrl = URL.createObjectURL(blob);
      $("frame").dataset.draft = draft;
      if (!holding) $("picture").src = shownUrl;
      $("picture").alt = { map: "Bản đồ độ sâu của ảnh", focus: "Ảnh đã xóa phông", cutout: "Ảnh đã tách nền" }[view];
      if (view === "cutout") (marksDrawn = options.marks?.split(";").length ?? 0), drawStrokes();
      if (old) setTimeout(() => URL.revokeObjectURL(old), 1000);
      if (previewUrl) {
        const oldPreview = previewUrl;
        previewUrl = null;
        setTimeout(() => URL.revokeObjectURL(oldPreview), 1000);
      }
    };
    const done = working({ map: "Đang vẽ bản đồ…", focus: "Đang xóa phông…", cutout: "Đang tách nền…" }[view]);
    try {
      if (!drawnFor.get(photo)?.get(view + JSON.stringify(options))?.ready) {
        put(await backend.picture(photo, view, { ...options, draft: 1 }), true);
        await Promise.race([other, pause(120)]); // while a slider moves, one small picture follows the other
        if (wanted) continue;
      }
      put(await Promise.race([other, picture(photo, view, options)]), false);
    } catch (error) {
      if (!wanted) tell(error);
    } finally {
      done();
    }
  }
  drawing = false;
  if (state.view === "cutout" && current()) layPhoto(current()); // so that it is there when the brush is chosen
}

function reveal(wanted) {
  for (const id of ["picture", "solid", "play", "space"]) $(id).hidden = id !== wanted;
  $("lines").toggleAttribute("hidden", state.view !== "room" || !backend?.room);
}

function updateOutputs() {
  const lines = Number($("contours").value);
  $("contours-value").textContent = lines ? `${lines} đường` : "tắt";
  $("strength-value").textContent = `${$("strength").value}%`;
  $("relief-value").textContent = `${$("relief").value}%`;
  $("before-value").textContent = Number($("before").value) ? `${$("before").value}%` : "không";
  $("eyes-hint").textContent = {
    "": "Di chuột hoặc kéo trên ảnh để nghiêng. Viền vật thể bị kéo giãn là bình thường, vì app chỉ có một góc chụp.",
    glasses: "Đeo kính giấy đỏ lam, mắt trái nhìn qua miếng đỏ. Thấy mỏi mắt thì giảm Độ nổi.",
    pair: "Mỗi mắt một ảnh, đặt cạnh nhau. Lưu lại rồi mở toàn màn hình trên điện thoại trong kính VR loại giấy.",
  }[eyes()];
  placeFocus();
  placeBrush();
}

function choose(view) {
  state.view = document.body.dataset.view = view;
  for (const tab of document.querySelectorAll("[role=tab]")) {
    const on = tab.dataset.view === view;
    tab.setAttribute("aria-selected", on);
    tab.tabIndex = on ? 0 : -1;
    $(tab.getAttribute("aria-controls")).hidden = !on;
  }
  $("reading").hidden = true;
  $("frame").classList.remove("arriving");
  if (view !== "play") toys?.stop();
  dress();
  layout();
  show();
}

for (const tab of document.querySelectorAll("[role=tab]")) {
  let opened = false; // by the press that the next click belongs to
  tab.onpointerdown = (event) => {
    opened = event.pointerType === "mouse" && event.button === 0 && tab.dataset.view !== state.view; // a mouse needn't be let go first
    if (opened) choose(tab.dataset.view);
  };
  // Also for the tab that is open: after a failure that tries again. A click by keyboard has no press before it (detail 0).
  tab.onclick = (event) => (!opened || !event.detail) && choose(tab.dataset.view);
  tab.onkeydown = (event) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    const tabs = [...document.querySelectorAll("[role=tab]")];
    const next = tabs[(tabs.indexOf(tab) + step + tabs.length) % tabs.length];
    next.focus();
    choose(next.dataset.view);
  };
}
for (const input of document.querySelectorAll("[name=palette]")) {
  input.onchange = () => (drawRuler(), show());
  // Whoever points at a palette will probably press it.
  input.parentElement.onpointerenter = () =>
    backend?.eager && current() && state.view === "map" && picture(current(), "map", { ...options(), palette: input.value }).catch(() => {});
}
for (const id of ["contours", "strength", "relief", "before", "alone", "no-ground"]) $(id).oninput = show;
for (const input of document.querySelectorAll("[name=eyes]")) input.onchange = show;
for (const input of document.querySelectorAll("[name=detail]"))
  input.onchange = () => {
    if (state.photo && !measuring) measure(); // while measuring, measure() itself notices the change
  };

// Hold to compare with the original

let holding = false;
let original = null; // { photo, url }
async function compare(on) {
  const photo = current();
  if (holding === on || (on && !photo)) return;
  holding = on;
  if (on && !(await originalOf(photo).catch(tell))) return (holding = false);
  if (photo && photo === current()) $("picture").src = holding ? original.url : shownUrl;
}

/** The address of the photo itself, without anything drawn over it. */
async function originalOf(photo) {
  if (original?.photo !== photo) {
    const blob = await picture(photo, "photo");
    if (original?.photo === photo) return original.url; // somebody else asked at the same time
    if (original) URL.revokeObjectURL(original.url);
    original = { photo, url: URL.createObjectURL(blob) };
  }
  return original.url;
}
$("original").onpointerdown = (event) => ($("original").setPointerCapture(event.pointerId), compare(true));
for (const end of ["pointerup", "pointercancel", "blur"]) $("original").addEventListener(end, () => compare(false));
$("original").onkeydown = (event) => [" ", "Enter"].includes(event.key) && (event.preventDefault(), compare(true));
$("original").onkeyup = () => compare(false);

// The ruler: how much of the photo lies at each depth, the depth under the pointer, and the plane in focus

function drawRuler() {
  if (!state.depth || $("figure").hidden || !flat()) return;
  const canvas = $("scale");
  const scale = devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  canvas.width = width * scale;
  canvas.height = height * scale;
  const pen = canvas.getContext("2d");
  pen.scale(scale, scale);

  const bins = new Float32Array(64);
  for (const value of state.depth.data) bins[value >> 2]++;
  const most = Math.max(...bins);
  pen.fillStyle = "#7f9dac";
  bins.forEach((amount, index) => {
    const length = Math.sqrt(amount / most) * 28;
    pen.fillRect(28 - length, height - ((index + 1) * height) / 64, length, height / 64 + 0.5);
  });

  const colours = PALETTES[state.view === "map" ? document.querySelector("[name=palette]:checked").value : "haido"];
  const ramp = pen.createLinearGradient(0, height, 0, 0);
  colours.forEach((colour, index) => ramp.addColorStop(index / (colours.length - 1), colour));
  pen.fillStyle = ramp;
  pen.fillRect(30, 0, 12, height);
  for (let i = 0; i < 10; i++) {
    pen.fillStyle = i % 2 ? "#14232e" : "#f8fafa";
    pen.fillRect(43, height - ((i + 1) * height) / 10, 4, height / 10);
  }
  pen.strokeStyle = "#14232e";
  pen.lineWidth = 1;
  pen.strokeRect(29.5, 0.5, 18, height - 1);
  pen.fillStyle = "#14232e";
  pen.font = '500 14px "Barlow Semi Condensed", "Segoe UI", sans-serif';
  for (const value of height > 260 ? [0, 20, 40, 60, 80, 100] : [0, 50, 100]) {
    pen.textBaseline = value === 0 ? "alphabetic" : value === 100 ? "top" : "middle";
    pen.fillText(value, 52, height * (1 - value / 100) + (value === 100 ? 1 : value === 0 ? -1 : 0));
  }
}
document.fonts.ready.then(drawRuler);

function depthAt(event) {
  const box = $("frame").getBoundingClientRect();
  const { width, height, data } = state.depth;
  const x = clamp(Math.floor(((event.clientX - box.left) / box.width) * width), 0, width - 1);
  const y = clamp(Math.floor(((event.clientY - box.top) / box.height) * height), 0, height - 1);
  return data[y * width + x] / 255;
}

$("frame").addEventListener("pointermove", (event) => {
  if (!current() || !flat()) return;
  const depth = depthAt(event);
  $("reading").hidden = false;
  $("reading").style.top = `${(1 - depth) * 100}%`;
  $("reading").dataset.value = Math.round(depth * 100);
});
$("frame").addEventListener("pointerleave", () => ($("reading").hidden = true));

// Choosing the plane in focus

function placeFocus() {
  const cutting = state.view === "cutout" && current(), at = cutting ? thing().back : state.focus;
  $("handle").style.top = `${(1 - at) * 100}%`;
  $("handle").dataset.value = Math.round(at * 100);
  $("handle").setAttribute("aria-valuenow", Math.round(at * 100));
  $("handle").setAttribute("aria-label", cutting ? "Chỗ cắt phía sau vật" : "Mặt phẳng nét");
  if (!hasHandle()) $("aim").hidden = true;
}

/** The views where the ruler has a line to drag. */
const hasHandle = () => state.view === "focus" || state.view === "cutout";

function setFocus(depth) {
  if (state.view === "cutout") thing().back = clamp(depth, 0, 1);
  else state.focus = clamp(depth, 0, 1);
  show();
}

$("picture").addEventListener("click", (event) => {
  if (!hasHandle() || !current() || brushing()) return;
  const box = $("frame").getBoundingClientRect();
  $("aim").hidden = true;
  void $("aim").offsetWidth; // so that the mark starts anew
  $("aim").hidden = false;
  Object.assign($("aim").style, {
    left: `${((event.clientX - box.left) / box.width) * 100}%`,
    top: `${((event.clientY - box.top) / box.height) * 100}%`,
  });
  if (state.view === "focus") return setFocus(depthAt(event));
  const spot = [(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height].map((at) => clamp(at, 0, 1));
  pick(spot);
  show();
});

function focusFromRuler(event) {
  const box = $("ruler").getBoundingClientRect();
  $("aim").hidden = true;
  setFocus(1 - (event.clientY - box.top) / box.height);
}
$("ruler").onpointerdown = (event) => {
  if (!hasHandle() || !current()) return;
  $("ruler").setPointerCapture(event.pointerId);
  $("handle").focus();
  event.preventDefault();
  focusFromRuler(event);
};
$("ruler").onpointermove = (event) => $("ruler").hasPointerCapture(event.pointerId) && focusFromRuler(event);
$("handle").onkeydown = (event) => {
  const step = { ArrowUp: 0.02, ArrowRight: 0.02, ArrowDown: -0.02, ArrowLeft: -0.02, PageUp: 0.1, PageDown: -0.1 }[event.key];
  if (!step) return;
  event.preventDefault();
  $("aim").hidden = true;
  if (current()) setFocus((state.view === "cutout" ? thing().back : state.focus) + step);
};

// Cutting things out

const round = (value) => Number(value.toFixed(4));
let picked = null; // { photo, spot: x and y from 0 to 1, back: the depth behind which to cut, ground: see places.js, marks: strokes of the brush, see strokes() in server.py }

/** What is cut out of the open photo. To begin with, what the photo seems to be of. The same photo at another detail keeps its spot. */
function thing() {
  if (picked?.photo === state.photo) return picked;
  const { width, height, data } = state.depth;
  const ground = groundPlane({ width, height, data: Float32Array.from(data, (value) => value / 255), beyond: state.photo.beyond });
  const old = picked?.photo.file === state.photo.file ? picked : null;
  picked = { photo: state.photo, ground: ground && [...ground], spot: old?.spot ?? subjectSpot(state.depth), back: old?.back, marks: old?.marks ?? [] };
  if (!old) {
    document.querySelector("[name=hand][value=pick]").checked = true;
    pick(picked.spot);
  }
  $("no-ground").disabled = !ground;
  $("no-ground-why").textContent = ground ? "" : "(không thấy trong ảnh này)";
  return picked;
}

function pick(spot) {
  Object.assign(thing(), { spot, back: backOf(state.depth, ...spot, $("no-ground").checked ? thing().ground : null), marks: [] });
}

// The brush: what the depth got wrong is put right by hand

const MOST_MARKS = 5000; // numbers in all strokes together; as in server.py
let stroke = null; // the one being drawn: { pointer, photo, numbers: keep or not, size, x, y, x, y, ... }
let marksDrawn = 0; // how many of the strokes the picture on the page already shows
const hand = () => document.querySelector("[name=hand]:checked").value;
const brushing = () => state.view === "cutout" && !!current() && hand() !== "pick";
const brushSize = () => $("brush-size").value / 100;

function placeBrush() {
  const on = brushing(), photo = current(), marks = on ? thing().marks : [];
  document.body.toggleAttribute("data-brushing", on);
  $("brush-options").hidden = hand() === "pick";
  $("brush-value").textContent = `${$("brush-size").value.replace(".", ",")}%`;
  $("undo-mark").disabled = $("clear-marks").disabled = !marks.length;
  marksDrawn = Math.min(marksDrawn, marks.length);
  for (const id of ["beneath", "strokes"]) $(id).hidden = !on;
  if (!on) return ($("brush").hidden = true), (stroke = null);
  layPhoto(photo);
  drawStrokes();
}

/** The photo under the cut-out, faint, for whoever paints. Without it the brush works all the same. */
function layPhoto(photo) {
  originalOf(photo).then((url) => photo === current() && ($("beneath").src = url), () => {});
}

/** The strokes that the picture doesn't show yet, as the person draws them. */
function drawStrokes() {
  const canvas = $("strokes"), { width, height } = $("frame").getBoundingClientRect(), pen = canvas.getContext("2d");
  if (canvas.hidden || !width) return;
  Object.assign(canvas, { width: Math.round(width * devicePixelRatio), height: Math.round(height * devicePixelRatio) }); // which also clears it
  for (const [keep, size, ...points] of [...thing().marks.slice(marksDrawn), ...(stroke ? [stroke.numbers] : [])]) {
    pen.beginPath();
    for (let i = 0; i < points.length; i += 2) pen.lineTo(points[i] * canvas.width, points[i + 1] * canvas.height);
    if (points.length === 2) pen.lineTo(points[0] * canvas.width, points[1] * canvas.height);
    Object.assign(pen, { lineWidth: 2 * size * Math.max(canvas.width, canvas.height), lineCap: "round", lineJoin: "round", strokeStyle: keep ? "rgb(20 130 90 / 0.5)" : "rgb(190 20 60 / 0.5)" });
    pen.stroke();
  }
}

/** Where the pointer is on the photo, x and y from 0 to 1, and the circle that shows the size of the brush. */
function brushAt(event) {
  const box = $("frame").getBoundingClientRect(), at = [(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height];
  const wide = 2 * brushSize() * Math.max(box.width, box.height);
  Object.assign($("brush").style, { left: `${at[0] * 100}%`, top: `${at[1] * 100}%`, width: `${wide}px`, height: `${wide}px` });
  $("brush").hidden = false;
  return at.map((value) => round(clamp(value, 0, 1)));
}
$("picture").addEventListener("dragstart", (event) => brushing() && event.preventDefault());
$("picture").addEventListener("pointerdown", (event) => {
  if (!brushing() || stroke || event.button || holding) return;
  $("picture").setPointerCapture(event.pointerId);
  stroke = { pointer: event.pointerId, photo: current(), numbers: [hand() === "keep" ? 1 : 0, round(brushSize()), ...brushAt(event)] };
  drawStrokes();
});
$("picture").addEventListener("pointermove", (event) => {
  if (!brushing()) return;
  if (stroke?.pointer !== event.pointerId) return stroke || brushAt(event);
  const { width, height } = $("frame").getBoundingClientRect(), long = Math.max(width, height);
  for (const step of event.getCoalescedEvents?.() ?? []) follow(step);
  follow(event);
  drawStrokes();
  function follow(step) {
    const [x, y] = brushAt(step), [lastX, lastY] = stroke.numbers.slice(-2);
    if (Math.hypot((x - lastX) * width, (y - lastY) * height) > Math.max(stroke.numbers[1] / 4, 0.002) * long) stroke.numbers.push(x, y);
  }
});
$("picture").addEventListener("pointerup", (event) => {
  if (stroke?.pointer !== event.pointerId) return;
  const photo = stroke.photo, box = $("frame").getBoundingClientRect(), numbers = [...stroke.numbers.slice(0, 2), ...withoutStraight(stroke.numbers.slice(2), box.width, box.height, (stroke.numbers[1] / 10) * Math.max(box.width, box.height))];
  stroke = null;
  if (event.pointerType !== "mouse") $("brush").hidden = true;
  if (photo !== current()) return;
  if (thing().marks.flat().length + numbers.length > MOST_MARKS) return drawStrokes(), tell(new Problem("Ảnh này đã có quá nhiều nét. Hãy bỏ nét cuối, hoặc dùng cọ to hơn."));
  thing().marks = [...thing().marks, numbers];
  show();
});
$("picture").addEventListener("pointercancel", () => ((stroke = null), drawStrokes()));
$("picture").addEventListener("pointerleave", () => stroke || ($("brush").hidden = true));
function undoMark() {
  thing().marks = thing().marks.slice(0, -1);
  show();
}
$("undo-mark").onclick = undoMark;
$("clear-marks").onclick = () => ((thing().marks = []), show());
addEventListener("keydown", (event) => {
  if (!(event.ctrlKey || event.metaKey) || event.shiftKey || event.key.toLowerCase() !== "z" || !brushing() || stroke || !thing().marks.length) return;
  event.preventDefault();
  undoMark();
});
for (const input of [...document.querySelectorAll("[name=hand]"), $("brush-size")]) input.addEventListener("input", placeBrush);
addEventListener("resize", () => brushing() && drawStrokes());

const backdrop = { kind: "none", image: null, url: "" };
function dress() {
  const { kind, url } = backdrop, on = state.view === "cutout";
  $("frame").style.background = !on || kind === "none" ? "" : kind === "colour" ? $("backdrop-colour").value : `center / cover url("${url}")`;
  $("backdrop-colour-row").hidden = kind !== "colour";
  $("backdrop-choose").hidden = kind !== "photo";
  document.querySelector(`[name=backdrop][value=${kind}]`).checked = true;
  document.querySelector("[data-save=cutout]").textContent = kind === "none" ? "Lưu ảnh tách nền (PNG)" : "Lưu ảnh nền mới (JPG)";
}
for (const input of document.querySelectorAll("[name=backdrop]"))
  input.onchange = () => {
    if (input.value === "photo" && !backdrop.image) $("backdrop-file").click(); // the choice holds once there is a photo
    else backdrop.kind = input.value;
    dress();
  };
$("backdrop-colour").oninput = dress;
$("backdrop-choose").onclick = () => $("backdrop-file").click();
$("backdrop-file").onchange = async () => {
  const [file] = $("backdrop-file").files;
  $("backdrop-file").value = "";
  if (!file) return;
  const url = URL.createObjectURL(file), image = new Image();
  image.src = url;
  try {
    await image.decode();
  } catch {
    URL.revokeObjectURL(url);
    return tell(new Problem("Trình duyệt không mở được ảnh nền này. Hãy dùng JPG, PNG hoặc WebP."));
  }
  if (backdrop.url) URL.revokeObjectURL(backdrop.url);
  Object.assign(backdrop, { kind: "photo", image, url });
  dress();
};

/** The thing that was cut out on its new background, which fills the picture as it does on the page. */
async function onBackdrop(blob, { kind, colour, image }) {
  const cut = await createImageBitmap(blob);
  try {
    const { width, height } = cut, canvas = new OffscreenCanvas(width, height), pen = canvas.getContext("2d");
    if (kind === "colour") {
      pen.fillStyle = colour;
      pen.fillRect(0, 0, width, height);
    } else {
      const scale = Math.max(width / image.naturalWidth, height / image.naturalHeight);
      const size = [image.naturalWidth * scale, image.naturalHeight * scale];
      pen.imageSmoothingQuality = "high";
      pen.fillStyle = "#fff"; // behind a photo that is see-through itself
      pen.fillRect(0, 0, width, height);
      pen.drawImage(image, (width - size[0]) / 2, (height - size[1]) / 2, ...size);
    }
    pen.drawImage(cut, 0, 0);
    return await canvas.convertToBlob({ type: "image/jpeg", quality: 0.92 });
  } finally {
    cut.close();
  }
}

// 3D

const FILM = 6; // seconds of a saved video
let solid = null;
let solidLoaded = null; // the photo whose relief is on the canvas
let running = false;
const tilt = { x: 0, y: 0, toX: 0, toY: 0, held: 0 };
const around = (share) => ({ x: Math.sin(2 * Math.PI * share) * 0.8, y: Math.cos(2 * Math.PI * share) * 0.5 }); // once around ends where it begins
$("sway").checked = !matchMedia("(prefers-reduced-motion: reduce)").matches;

async function showSolid() {
  const photo = current();
  const done = working("Đang dựng ảnh 3D…");
  try {
    if (solidLoaded !== photo) await painted();
    solid ??= new Solid($("solid"));
    if (solidLoaded !== photo) {
      const [colour, relief] = await Promise.all(
        ["photo", "relief"].map(async (view) => createImageBitmap(await picture(photo, view))),
      );
      try {
        if (current() !== photo || state.view !== "solid") return;
        solid.load(colour, relief);
        solidLoaded = photo;
        drawn = "";
      } finally {
        colour.close();
        relief.close();
      }
    }
    reveal("solid");
  } catch (error) {
    return tell(error instanceof Problem ? error : new Problem("Trình duyệt này không mở được ảnh 3D (cần WebGL 2). Hai kiểu xem kia vẫn dùng được."));
  } finally {
    done();
  }
  if (!running) {
    running = true;
    setTimeout(() => requestAnimationFrame(turn), 60); // the pressed tab shows first, also without a graphics card
  }
}

let drawn = ""; // what the relief on the canvas was drawn from

let solidPace = new Pace();
let solidSize = 1; // of the picture on the canvas; less than 1 while things move on a slow computer
let solidLast = 0; // when it last moved
let solidTurn = 0; // the turn of the screen before this one
for (const type of ["pointerdown", "click"]) $("panel").addEventListener(type, () => (Pace.pressed = performance.now()), true);

/** How the relief is looked at, see draw() in solid.js. */
function eyes() {
  return document.querySelector("[name=eyes]:checked").value;
}

const whatSolidShows = () => [solidLoaded.id, eyes(), tilt.x.toFixed(4), tilt.y.toFixed(4), $("relief").value, $("solid").clientWidth, $("solid").clientHeight, devicePixelRatio, tilt.size].join();

/** `share`: draw at this part of the full size. */
function drawSolid(share = 1) {
  const wanted = whatSolidShows();
  if (wanted === drawn && share === solidSize) return; // nothing moves: leave the graphics chip alone
  solid.draw(tilt.x, tilt.y, ($("relief").value / 100) * 1.6, tilt.size, share, eyes());
  drawn = wanted;
  solidSize = share;
}

function turn(now) {
  if (state.view !== "solid" || !current() || solidLoaded !== current()) {
    solidPace.row = 0;
    return (running = false);
  }
  requestAnimationFrame(turn);
  const passed = clamp(now - solidTurn, 0, 100);
  solidTurn = now;
  const first = !drawn, yields = !tilt.filming && solidPace.yields(now, first);
  if (yields) return solidPace.turn(now, false);
  if (tilt.filming) Object.assign(tilt, around(Math.min(1, (performance.now() - tilt.filming) / 1000 / FILM)));
  else {
    if ($("sway").checked && now - tilt.held > 1500) {
      tilt.toX = Math.sin(now / 1100) * 0.8;
      tilt.toY = Math.cos(now / 1700) * 0.5;
    }
    const share = 1 - 0.88 ** (passed / 16.7); // equally fast on every computer
    for (const [at, to] of [["x", "toX"], ["y", "toY"]]) tilt[at] = Math.abs(tilt[to] - tilt[at]) < 0.002 ? tilt[to] : tilt[at] + (tilt[to] - tilt[at]) * share;
  }
  if (tilt.filming) {
    solidPace.row = 0;
    return drawSolid();
  }
  const moving = whatSolidShows() !== drawn;
  solidPace.turn(now, moving);
  if (moving) {
    solidLast = now;
    drawSolid(solidPace.size);
  } else if (solidSize < 1 && now - solidLast > 250) drawSolid(); // at rest once more, at the full size
}

/** The size in which the relief is saved: as on screen, and with a picture for each eye twice as wide. Even, because videos need that. */
function solidFull(most) {
  const { clientWidth, clientHeight } = $("solid"), wide = clientWidth * (eyes() === "pair" ? 2 : 1);
  const scale = Math.min(devicePixelRatio, 2, most / Math.max(wide, clientHeight));
  return [wide, clientHeight].map((side) => 2 * Math.round((side * scale) / 2));
}

/** A video that can be played in a loop. Afterwards the eye is back where the person had left it. */
async function filmSolid(progress) {
  const { x, y, toX, toY } = tilt;
  const size = solidFull(1920); // not too large for a video
  try {
    Object.assign(tilt, around(0), { size, filming: performance.now() });
    drawSolid(); // so that the video begins with this picture
    return await film($("solid"), FILM, progress);
  } finally {
    Object.assign(tilt, { x, y, toX, toY, size: undefined, filming: 0 });
  }
}

$("solid").addEventListener("webglcontextlost", (event) => event.preventDefault());
$("solid").addEventListener("webglcontextrestored", () => {
  solid = solidLoaded = null;
  if (state.view === "solid") show();
});

$("solid").addEventListener("pointermove", (event) => {
  const box = $("solid").getBoundingClientRect();
  tilt.toX = clamp(((event.clientX - box.left) / box.width) * 2 - 1, -1, 1);
  tilt.toY = clamp(1 - ((event.clientY - box.top) / box.height) * 2, -1, 1);
  tilt.held = performance.now();
});

// Toys

let toys = null;
let playLoaded = null; // the photo whose depth the toys use

/** Building the drawing programs takes some graphics drivers seconds. It goes on beside the page, so it can start early. */
async function preparePlay() {
  toys ??= new Toys();
  await toys.prepare();
}

async function showPlay() {
  const photo = current();
  const done = working("Đang dựng cảnh…");
  try {
    if (playLoaded !== photo) {
      await painted();
      await preparePlay();
      const [colour, deep] = await Promise.all(["photo", "deep"].map(async (view) => createImageBitmap(await picture(photo, view))));
      try {
        if (current() !== photo || state.view !== "play" || playLoaded === photo) {
          colour.close();
          return;
        }
        toys.load(colour, { ...unpack(deep), beyond: photo.beyond }, playLoaded?.file === photo.file);
        playLoaded = photo;
      } finally {
        deep.close();
      }
    }
    if (state.view !== "play") return;
    reveal("play");
    toys.start();
  } catch (error) {
    if (!(error instanceof Problem)) console.warn(error);
    tell(error instanceof Problem ? error : new Problem("Trình duyệt này không mở được phần Nghịch (cần WebGL 2). Bản đồ và Xóa phông vẫn dùng được."));
  } finally {
    done();
  }
}

/** What for_toys() in imaging.py packs into one picture: depth, back to numbers from 0 to 1, and the share of the nearer side. */
function unpack(bitmap) {
  const { width, height } = bitmap;
  const pen = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  pen.drawImage(bitmap, 0, 0);
  const rgba = pen.getImageData(0, 0, width, height).data;
  const data = Float32Array.from({ length: width * height }, (_, i) => (rgba[i * 4] * 256 + rgba[i * 4 + 1]) / 65535);
  return { width, height, data, shares: Uint8Array.from({ length: width * height }, (_, i) => rgba[i * 4 + 2]) };
}

// Rooms

const measurer = new Measure({
  current,
  tell,
  working,
  picture,
  reveal,
  backend: () => backend,
  view: () => state.view,
  /** Show the photo itself. */
  async bare(photo) {
    const url = photo && (await originalOf(photo).catch(tell));
    if (!url || photo !== current() || state.view !== "room") return;
    $("picture").src = url;
    $("picture").alt = "Ảnh gốc";
    if ($("space").hidden) reveal("picture");
  },
});

// Saving

const ENDINGS = { "room-photo": "so-do.png", "room-glb": "phong.glb", map: "ban-do.png", depth16: "do-sau-16bit.png", focus: "xoa-phong.jpg", cutout: "tach-nen.png", solid: "3d", "solid-video": "3d", play: "nghich.png", "play-video": "nghich" };

function save(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

for (const button of document.querySelectorAll("[data-save]"))
  button.onclick = async () => {
    const photo = current();
    if (!photo) return;
    const kind = button.dataset.save;
    const label = button.textContent, behind = { ...backdrop, colour: $("backdrop-colour").value }; // as they are now, also if they change meanwhile
    const busy = live() ? button.parentElement.querySelectorAll("[data-save]") : [button]; // a canvas makes one picture or video at a time
    for (const one of busy) one.disabled = true;
    button.textContent = "Đang lưu…";
    try {
      let blob, ending = "", name = ENDINGS[kind] + (kind.startsWith("solid") ? { "": "", glasses: "-kinh-do-lam", pair: "-kinh-vr" }[eyes()] : "");
      if (live() && $(state.view).getContext("webgl2")?.isContextLost()) throw new Problem("Card đồ họa vừa bị ngắt. Đợi một chút rồi lưu lại.");
      if (kind.startsWith("room-")) blob = await measurer.save(kind);
      else if (kind === "play") {
        if (playLoaded !== photo) throw new Problem("Ảnh đang được dựng. Đợi một chút rồi lưu lại.");
        const full = await createImageBitmap(await backend.picture(photo, "photo", {}, true));
        try {
          if (playLoaded?.file !== photo.file) throw new Problem("Chưa lưu được vì bạn đã mở ảnh khác.");
          blob = await toys.picture(full);
        } finally {
          full.close();
        }
      } else if (kind.endsWith("-video")) {
        if ((kind === "play-video" ? playLoaded : solidLoaded) !== photo) throw new Problem("Ảnh đang được dựng. Đợi một chút rồi lưu lại.");
        const { view } = state;
        const progress = (passed) => {
          if (current() !== photo || state.view !== view) throw new Problem("Đã dừng quay video vì ảnh hoặc tab đã đổi.");
          button.textContent = `Đang quay… ${Math.ceil(FILM - passed)}`;
        };
        const made = await (kind === "play-video" ? toys.video(FILM, progress) : filmSolid(progress)).catch((error) => {
          if (error instanceof Problem) throw error;
          console.warn(error); // for example a photo so narrow that no video format takes it
          throw new Problem("Trình duyệt không quay được video ở cỡ ảnh này. Bạn vẫn lưu được thành ảnh.");
        });
        if (!made) throw new Problem("Trình duyệt này không quay được video. Hãy thử Chrome hoặc Edge bản mới.");
        ({ blob } = made);
        ending = `.${made.ending}`;
      } else if (kind === "solid") {
        if (solidLoaded !== photo) throw new Problem("Ảnh 3D đang được dựng. Đợi một chút rồi lưu lại.");
        drawn = ""; // the canvas may no longer hold a picture that was drawn a while ago
        if (eyes() === "pair") tilt.size = solidFull(4096);
        try {
          drawSolid();
          blob = await new Promise((done) => $("solid").toBlob(done));
        } finally {
          tilt.size = undefined;
        }
        if (!blob) throw new Problem("Không lưu được ảnh này. Hãy thử lại.");
        ending = ".png";
      } else {
        blob = await backend.picture(photo, kind, kind === "depth16" ? {} : options(), true);
        if (kind === "cutout" && behind.kind !== "none") (blob = await onBackdrop(blob, behind)), (name = "doi-nen.jpg");
      }
      save(blob, `${photo.name}-${name}${ending}`);
    } catch (error) {
      tell(error);
    } finally {
      for (const one of busy) one.disabled = false;
      button.textContent = label;
      if (kind === "cutout") dress();
    }
  };

// Ways to bring in a photo

$("choose").onclick = $("open").onclick = () => $("file").click();
$("file").onchange = () => {
  openFile($("file").files[0]);
  $("file").value = "";
};
$("sample").onclick = async () => {
  const reply = await fetch("mau.jpg").catch(() => null);
  if (!reply?.ok) return tell(new Problem("Không mở được ảnh mẫu. Hãy tải lại trang."));
  openFile(new File([await reply.blob()], "tach-ca-phe.jpg"));
};
addEventListener("paste", (event) => openFile([...event.clipboardData.files][0]));

let dragDepth = 0;
const hasFile = (event) => event.dataTransfer?.types.includes("Files");
addEventListener("dragenter", (event) => hasFile(event) && (dragDepth++, ($("drop").hidden = false)));
addEventListener("dragleave", (event) => hasFile(event) && --dragDepth <= 0 && ($("drop").hidden = true));
addEventListener("dragover", (event) => event.preventDefault());
addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  $("drop").hidden = true;
  openFile(event.dataTransfer.files[0]);
});

choose("map");
backend = await connect();
watchModel();
