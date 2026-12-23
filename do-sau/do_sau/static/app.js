import { Problem, connect } from "./backend.js";
import { PALETTES, subjectDepth } from "./imaging.js";
import { Solid } from "./solid.js";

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
async function showPreview(job) {
  const image = new Image();
  image.src = URL.createObjectURL(job.file);
  try {
    await image.decode();
  } catch {
    return; // The browser can't show this file; the app may still be able to read it, or will say why not.
  }
  if (job !== latestFile || job.finished) return;
  state.waiting = true;
  enterWork(image.naturalWidth, image.naturalHeight);
  $("solid").hidden = $("aim").hidden = true;
  $("picture").hidden = false;
  $("picture").src = image.src;
}

/** Measure the newest file, or with none the open photo again at the chosen detail. One at a time, so the open photo is never lost. */
async function measure(newest) {
  if (newest) files.push(newest);
  if (measuring) return;
  measuring = true;
  $("busy").hidden = $("opening").hidden = false; // only one of them is on screen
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
  $("busy").hidden = $("opening").hidden = true;
  const { photo } = state;
  if (!photo) return leaveWork();
  $("timing").textContent = `Mô hình chạy ${seconds(photo.seconds)} giây trên CPU này, ảnh ${photo.width} × ${photo.height}.`;
  $("frame").dataset.detail = photo.detail;
  $("frame").classList.add("arriving");
  enterWork(photo.width, photo.height);
  await show();
}

/** A plain ASCII base for the names of saved files, whatever the photo was called. */
function cleanName(name) {
  const plain = name.replace(/\.[^.]*$/, "").replace(/đ/g, "d").replace(/Đ/g, "D").normalize("NFD").replace(/[^\x00-\x7f]/g, "");
  return plain.replace(/[^A-Za-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60) || "anh";
}

async function readDepth(photo) {
  const bitmap = await createImageBitmap(await backend.picture(photo, "depth"));
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const pen = canvas.getContext("2d", { willReadFrequently: true });
  pen.drawImage(bitmap, 0, 0);
  const rgba = pen.getImageData(0, 0, bitmap.width, bitmap.height).data;
  const data = new Uint8Array(bitmap.width * bitmap.height);
  for (let i = 0; i < data.length; i++) data[i] = rgba[i * 4];
  return { width: bitmap.width, height: bitmap.height, data };
}

function enterWork(width, height) {
  document.body.dataset.stage = "work";
  $("start").hidden = true;
  $("figure").hidden = $("panel").hidden = $("open").hidden = false;
  $("frame").dataset.shape = width / height;
  layout();
}

function leaveWork() {
  document.body.dataset.stage = "start";
  $("start").hidden = false;
  $("figure").hidden = $("panel").hidden = $("open").hidden = true;
}

function layout() {
  const shape = Number($("frame").dataset.shape);
  if (!shape || $("figure").hidden) return;
  const style = getComputedStyle($("stage"));
  const room = $("stage").clientWidth - 2 * parseFloat(style.paddingLeft) - (state.view === "solid" ? 0 : 88);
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
let shownUrl = null;

function options() {
  return state.view === "map"
    ? { palette: document.querySelector("[name=palette]:checked").value, contours: Number($("contours").value) }
    : { focus: Number(state.focus.toFixed(3)), strength: $("strength").value / 100 };
}

/** Ask for the picture that matches the controls. While one is on its way, only the latest wish is remembered. */
async function show() {
  updateOutputs();
  if (!current()) return;
  $("original").hidden = state.view === "solid";
  // Until this photo's relief is ready, the last flat picture stays, never another photo's relief.
  reveal(state.view === "solid" && solidLoaded?.file === current().file);
  if (state.view === "solid") return showSolid();
  wanted = { photo: state.photo, view: state.view, options: options() };
  if (drawing) return;
  drawing = true;
  while (wanted) {
    const { photo, view, options } = wanted;
    wanted = null;
    try {
      const blob = await backend.picture(photo, view, options);
      if (photo !== current() || view !== state.view) continue;
      const old = shownUrl;
      shownUrl = URL.createObjectURL(blob);
      if (!holding) $("picture").src = shownUrl;
      $("picture").alt = state.view === "map" ? "Bản đồ độ sâu của ảnh" : "Ảnh đã xóa phông";
      if (old) setTimeout(() => URL.revokeObjectURL(old), 1000);
    } catch (error) {
      if (!wanted) tell(error);
    }
  }
  drawing = false;
}

function reveal(relief) {
  $("solid").hidden = !relief;
  $("picture").hidden = relief;
}

function updateOutputs() {
  const lines = Number($("contours").value);
  $("contours-value").textContent = lines ? `${lines} đường` : "tắt";
  $("strength-value").textContent = `${$("strength").value}%`;
  $("relief-value").textContent = `${$("relief").value}%`;
  placeFocus();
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
  layout();
  show();
}

for (const tab of document.querySelectorAll("[role=tab]")) {
  tab.onclick = () => choose(tab.dataset.view);
  tab.onkeydown = (event) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    const tabs = [...document.querySelectorAll("[role=tab]")];
    const next = tabs[(tabs.indexOf(tab) + step + tabs.length) % tabs.length];
    next.focus();
    choose(next.dataset.view);
  };
}
for (const input of document.querySelectorAll("[name=palette]")) input.onchange = () => (drawRuler(), show());
for (const id of ["contours", "strength", "relief"]) $(id).oninput = show;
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
  if (on && original?.photo !== photo) {
    const blob = await backend.picture(photo, "photo").catch(tell);
    if (!blob) return (holding = false);
    if (original) URL.revokeObjectURL(original.url);
    original = { photo, url: URL.createObjectURL(blob) };
  }
  if (photo && photo === current()) $("picture").src = holding ? original.url : shownUrl;
}
$("original").onpointerdown = (event) => ($("original").setPointerCapture(event.pointerId), compare(true));
for (const end of ["pointerup", "pointercancel", "blur"]) $("original").addEventListener(end, () => compare(false));
$("original").onkeydown = (event) => [" ", "Enter"].includes(event.key) && (event.preventDefault(), compare(true));
$("original").onkeyup = () => compare(false);

// The ruler: how much of the photo lies at each depth, the depth under the pointer, and the plane in focus

function drawRuler() {
  if (!state.depth || $("figure").hidden || state.view === "solid") return;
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
  if (!current() || state.view === "solid") return;
  const depth = depthAt(event);
  $("reading").hidden = false;
  $("reading").style.top = `${(1 - depth) * 100}%`;
  $("reading").dataset.value = Math.round(depth * 100);
});
$("frame").addEventListener("pointerleave", () => ($("reading").hidden = true));

// Choosing the plane in focus

function placeFocus() {
  $("handle").style.top = `${(1 - state.focus) * 100}%`;
  $("handle").dataset.value = Math.round(state.focus * 100);
  $("handle").setAttribute("aria-valuenow", Math.round(state.focus * 100));
  if (state.view !== "focus") $("aim").hidden = true;
}

function setFocus(depth) {
  state.focus = clamp(depth, 0, 1);
  show();
}

$("picture").addEventListener("click", (event) => {
  if (state.view !== "focus" || !current()) return;
  const box = $("frame").getBoundingClientRect();
  $("aim").hidden = false;
  Object.assign($("aim").style, {
    left: `${((event.clientX - box.left) / box.width) * 100}%`,
    top: `${((event.clientY - box.top) / box.height) * 100}%`,
  });
  setFocus(depthAt(event));
});

function focusFromRuler(event) {
  const box = $("ruler").getBoundingClientRect();
  $("aim").hidden = true;
  setFocus(1 - (event.clientY - box.top) / box.height);
}
$("ruler").onpointerdown = (event) => {
  if (state.view !== "focus") return;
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
  setFocus(state.focus + step);
};

// 3D

let solid = null;
let solidLoaded = null; // the photo whose relief is on the canvas
let running = false;
const tilt = { x: 0, y: 0, toX: 0, toY: 0, held: 0 };
$("sway").checked = !matchMedia("(prefers-reduced-motion: reduce)").matches;

async function showSolid() {
  const photo = current();
  try {
    solid ??= new Solid($("solid"));
    if (solidLoaded !== photo) {
      const [colour, relief] = await Promise.all(
        ["photo", "relief"].map(async (view) => createImageBitmap(await backend.picture(photo, view))),
      );
      if (current() !== photo || state.view !== "solid") return;
      solid.load(colour, relief);
      solidLoaded = photo;
      drawn = "";
    }
    reveal(true);
  } catch (error) {
    return tell(error instanceof Problem ? error : new Problem("Trình duyệt này không mở được ảnh 3D (cần WebGL 2). Hai kiểu xem kia vẫn dùng được."));
  }
  if (!running) {
    running = true;
    requestAnimationFrame(turn);
  }
}

let drawn = ""; // what the relief on the canvas was drawn from

function drawSolid() {
  const { clientWidth, clientHeight } = $("solid");
  const wanted = [solidLoaded.id, tilt.x.toFixed(4), tilt.y.toFixed(4), $("relief").value, clientWidth, clientHeight, devicePixelRatio].join();
  if (wanted === drawn) return; // nothing moves: leave the graphics chip alone
  solid.draw(tilt.x, tilt.y, ($("relief").value / 100) * 1.6);
  drawn = wanted;
}

function turn(now) {
  if (state.view !== "solid" || !current() || solidLoaded !== current()) return (running = false);
  if ($("sway").checked && now - tilt.held > 1500) {
    tilt.toX = Math.sin(now / 1100) * 0.8;
    tilt.toY = Math.cos(now / 1700) * 0.5;
  }
  tilt.x += (tilt.toX - tilt.x) * 0.12;
  tilt.y += (tilt.toY - tilt.y) * 0.12;
  drawSolid();
  requestAnimationFrame(turn);
}

$("solid").addEventListener("pointermove", (event) => {
  const box = $("solid").getBoundingClientRect();
  tilt.toX = clamp(((event.clientX - box.left) / box.width) * 2 - 1, -1, 1);
  tilt.toY = clamp(1 - ((event.clientY - box.top) / box.height) * 2, -1, 1);
  tilt.held = performance.now();
});

// Saving

const ENDINGS = { map: "ban-do.png", depth16: "do-sau-16bit.png", focus: "xoa-phong.jpg", solid: "3d.png" };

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
    const label = button.textContent;
    button.disabled = true;
    button.textContent = "Đang lưu…";
    try {
      let blob;
      if (kind === "solid") {
        if (solidLoaded !== photo) throw new Problem("Ảnh 3D đang được dựng. Đợi một chút rồi lưu lại.");
        drawn = ""; // the canvas may no longer hold a picture that was drawn a while ago
        drawSolid();
        blob = await new Promise((done) => $("solid").toBlob(done));
      } else {
        blob = await backend.picture(photo, kind, kind === "depth16" ? {} : options(), true);
      }
      save(blob, `${photo.name}-${ENDINGS[kind]}`);
    } catch (error) {
      tell(error);
    } finally {
      button.disabled = false;
      button.textContent = label;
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
