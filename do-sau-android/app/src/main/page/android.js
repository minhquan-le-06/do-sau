// What the Android app adds to the page of do-sau. It runs before app.js. `phone` and `phoneNetworks` come from MainActivity.kt.
// It only uses what app.js uses too: the elements of index.html and their events, and for the wallpaper the class Solid.
import { Solid } from "./solid.js";

const $ = (id) => document.getElementById(id);
const order = (what, more) => phone.postMessage(JSON.stringify({ do: what, ...more }));

// The networks: between the worker, see networks.js, and the app

const worker = new BroadcastChannel("networks");
worker.onmessage = ({ data }) => phoneNetworks.postMessage(data);
phoneNetworks.onmessage = ({ data }) => worker.postMessage(data);

// Words for fingers instead of a mouse

const say = (selector, text) => {
  const place = document.querySelector(selector);
  if (place) place.textContent = text;
};
say(".invite h2", "Mở một bức ảnh");
say("#map-options > p", "Chạm hoặc kéo trên ảnh để đọc độ sâu: 100 là gần nhất, 0 là xa nhất trong ảnh này. Đây là độ sâu tương đối, không phải mét.");
say("#focus-options > p", "Chạm vào chỗ bạn muốn rõ nét, hoặc kéo vạch hồng trên thước. Phần gần hơn và xa hơn sẽ mờ dần như chụp bằng ống kính khẩu lớn.");
say("#cutout-options > p", "Chạm vào vật bạn muốn giữ. App tự tìm chỗ cắt phía sau nó; kéo vạch hồng trên thước để cắt gần hơn hay xa hơn.");
if ($("alone")) $("alone").nextSibling.textContent = "Chỉ giữ vật được chạm";
/** For words that app.js writes again and again. */
function reword(place, from, to) {
  const change = () => place.textContent.includes(from) && (place.textContent = place.textContent.replace(from, to));
  new MutationObserver(change).observe(place, { childList: true });
  change();
}
reword($("eyes-hint"), "Di chuột hoặc kéo", "Kéo");
$("play")?.setAttribute("aria-label", "Ảnh để nghịch");
document.querySelector(".hint")?.remove();
$("room-none")?.replaceChildren(); // the tab is hidden, see android.css, and this speaks of run.bat

/** A button beside this one. */
function button(id, text, beside, kind = "quiet") {
  const made = Object.assign(document.createElement("button"), { id, type: "button", textContent: text, className: kind });
  beside.after(made);
  return made;
}

// Photos from the gallery, the camera and other apps

// app.js clicks one of these when a photo is wanted: to open, or as a backdrop
for (const input of document.querySelectorAll('input[type="file"]')) input.addEventListener("click", (event) => (event.preventDefault(), order("pick", { for: input.id })));
const shoot = button("shoot", "Chụp ảnh", $("choose"));
const shootAgain = button("shoot-again", "Chụp ảnh", $("open"));
shoot.onclick = shootAgain.onclick = () => order("camera");
/** Keep a property of one element the same as another's. */
function follow(one, other, what) {
  const copy = () => (one[what] = other[what]);
  new MutationObserver(copy).observe(other, { attributeFilter: [what] });
  copy();
}
follow(shoot, $("choose"), "disabled");
follow(shootAgain, $("open"), "hidden");

/** The model is there, so app.js takes photos. */
const ready = () =>
  new Promise((go) => {
    if (!$("choose").disabled) return go();
    const watch = new MutationObserver(() => !$("choose").disabled && (watch.disconnect(), go()));
    watch.observe($("choose"), { attributeFilter: ["disabled"] });
  });

const newest = {}; // for each of those inputs, where its newest photo is
let handed = null; // the file of the newest photo to open
/** Put a photo from the app into the input it is for. */
async function openPhoto({ url, name, for: place }) {
  newest[place] = url;
  await ready();
  if (url !== newest[place]) return; // another photo came in the meantime
  const reply = await fetch(url);
  if (url !== newest[place]) return;
  if (!reply.ok) return tell("Không đọc được ảnh này. Hãy thử một ảnh khác.");
  const file = new File([await reply.blob()], name), files = new DataTransfer();
  if (place === "file") handed = file;
  files.items.add(file);
  $(place).files = files.files;
  $(place).dispatchEvent(new Event("change"));
}

// Android may end this page at any time and make it anew. The app keeps the photo, and where the page was.

const place = { view: "map", relief: $("relief").value, sample: false };
const moved = (what) => order("place", { place: Object.assign(place, what) });
new MutationObserver(() => document.body.dataset.view !== place.view && moved({ view: document.body.dataset.view })).observe(document.body, { attributeFilter: ["data-view"] });
$("relief").addEventListener("change", () => moved({ relief: $("relief").value }));
$("sample").addEventListener("click", () => moved({ sample: true }));
$("file").addEventListener("change", () => place.sample && moved({ sample: false }));
async function comeBack({ view, relief, sample }) {
  Object.assign(place, { view, relief, sample });
  await ready();
  $("relief").value = relief;
  document.querySelector(`[role=tab][data-view="${view}"]`)?.click();
  if (sample && !newest.file) $("sample").click(); // not over a photo that came in the meantime
}

let quiet;
function tell(text) {
  $("saved").hidden = true; // it lies in the same place
  $("notice").textContent = text;
  $("notice").hidden = false;
  clearTimeout(quiet);
  quiet = setTimeout(() => ($("notice").hidden = true), 8000);
}

// Saving: app.js clicks a link to the finished file, which means nothing here, so the file goes to the app

const press = HTMLAnchorElement.prototype.click;
HTMLAnchorElement.prototype.click = function () {
  if (!this.download) return press.call(this);
  save(this.href, this.download).catch((error) => (console.warn(error), tell("Không lưu được. Hãy thử lại.")));
};
async function save(address, called) {
  await send({ name: called }, await (await fetch(address)).blob());
}
/** A parcel for the app: see Wire.kt. */
async function send(head, ...files) {
  const text = new TextEncoder().encode(JSON.stringify(head));
  const size = new DataView(new ArrayBuffer(4));
  size.setUint32(0, text.length, true);
  phone.postMessage(await new Blob([size, text, ...files]).arrayBuffer());
}

document.body.insertAdjacentHTML("beforeend", `<div id="saved" role="status" hidden>
  <span>Đã lưu vào album Độ Sâu</span><button type="button" data-do="look">Xem</button><button type="button" data-do="share">Chia sẻ</button>
</div>`);
let saved = "";
let away;
for (const one of $("saved").querySelectorAll("button")) one.onclick = () => order(one.dataset.do, { uri: saved });
function showSaved(uri) {
  saved = uri;
  $("saved").hidden = false;
  clearTimeout(away);
  away = setTimeout(() => ($("saved").hidden = true), 6000);
}

phone.onmessage = ({ data }) => {
  const { photo, place, saved, problem } = JSON.parse(data);
  if (photo) openPhoto(photo);
  if (place) comeBack(place);
  if (saved) showSaved(saved);
  if (problem) tell(problem);
};

// Reading the depth under a finger: also for a tap that doesn't move, and the number stays when the finger is gone

$("frame").addEventListener("pointerdown", (event) => $("frame").dispatchEvent(new PointerEvent("pointermove", event)));
addEventListener("pointerleave", (event) => event.target === $("frame") && event.pointerType === "touch" && event.stopPropagation(), true);

// The 3D photo follows the phone in the hand

const label = document.createElement("label");
label.className = "check";
label.innerHTML = '<input type="checkbox" id="lean">Nghiêng theo điện thoại';
const REACH = 0.35; // radians from the middle to the far side
const lean = { x: 0, y: 0 };
let before = 0;

/** Adds up how fast the phone turns, and slowly comes back to the middle, so that every way to hold it is a good one. */
function onTurn({ rotationRate, timeStamp }) {
  const passed = Math.min((timeStamp - before) / 1000, 0.1);
  before = timeStamp;
  if (!rotationRate || rotationRate.alpha === null || document.body.dataset.view !== "solid" || $("solid").hidden) return;
  const degree = Math.PI / 180, turned = screen.orientation.angle * degree;
  const about = { x: rotationRate.alpha * degree, y: rotationRate.beta * degree }; // the axes of the phone held upright
  const across = -(about.y * Math.cos(turned) + about.x * Math.sin(turned)), up = about.x * Math.cos(turned) - about.y * Math.sin(turned); // see Lean.kt
  const stay = Math.exp(-passed / 4);
  lean.x = Math.max(-1, Math.min(1, lean.x * stay + (across * passed) / REACH));
  lean.y = Math.max(-1, Math.min(1, lean.y * stay + (up * passed) / REACH));
  const box = $("solid").getBoundingClientRect();
  $("solid").dispatchEvent(new PointerEvent("pointermove", { clientX: box.left + ((lean.x + 1) / 2) * box.width, clientY: box.top + ((1 - lean.y) / 2) * box.height }));
}

const sway = $("sway");
if (sway) {
  sway.closest("label").after(label);
  const follows = () => {
    if ($("lean").checked) sway.checked = false;
    Object.assign(lean, { x: 0, y: 0 });
    removeEventListener("devicemotion", onTurn);
    if ($("lean").checked) addEventListener("devicemotion", onTurn);
  };
  $("lean").onchange = follows;
  sway.addEventListener("change", () => sway.checked && (($("lean").checked = false), follows()));
}

// The 3D photo as the phone's wallpaper: the same four pictures that Solid draws from, see Wallpaper.kt

const layers = {}; // of the photo in the tab: front and back, each its colours and its depth
const put = Solid.prototype.keep;
Solid.prototype.keep = function (layer, images) {
  const side = layer === this.front ? "front" : layer === this.back && "back";
  if (side) layers[side] = images.map((image) => drawn(image, image.width, image.height));
  return put.call(this, layer, images);
};
function drawn(image, width, height, { x, y, w, h } = { x: 0, y: 0, w: 1, h: 1 }) {
  const canvas = new OffscreenCanvas(Math.round(width * w), Math.round(height * h)), pen = canvas.getContext("2d");
  pen.fillStyle = "#fff"; // behind see-through parts, as in engine.js
  pen.fillRect(0, 0, canvas.width, canvas.height);
  pen.imageSmoothingQuality = "high";
  const put = (what) => pen.drawImage(what, -width * x, -height * y, width, height);
  if (image instanceof ImageData) {
    const between = new OffscreenCanvas(image.width, image.height);
    between.getContext("2d").putImageData(image, 0, 0);
    put(between);
  } else put(image);
  return canvas;
}

const SHARP = 2048, WIDEST = 2.2; // a wallpaper shows a cut from the middle, so a panorama only costs memory
/** The newest photo with more points than the tab shows, or null when it isn't the one in the tab. */
async function sharper(shown) {
  const photo = handed && (await createImageBitmap(handed).catch(() => null));
  if (!photo) return null;
  try {
    const scale = Math.min(1, SHARP / Math.max(photo.width, photo.height));
    const [width, height] = [photo.width, photo.height].map((side) => Math.round(side * scale));
    if (width <= shown.width || Math.abs(width / height / (shown.width / shown.height) - 1) > 0.01) return null;
    const [one, other] = [photo, shown].map((image) => drawn(image, 32, 32).getContext("2d").getImageData(0, 0, 32, 32).data);
    if (one.reduce((sum, value, i) => sum + Math.abs(value - other[i]), 0) / one.length > 6) return null;
    return drawn(photo, width, height);
  } finally {
    photo.close();
  }
}
async function hang() {
  const { front: [colours, depth], back } = layers;
  const aspect = colours.width / colours.height;
  const w = Math.min(1, WIDEST / aspect), h = Math.min(1, WIDEST * aspect), cut = { w, h, x: (1 - w) / 2, y: (1 - h) / 2 };
  const pictures = [(await sharper(colours)) ?? colours, depth, ...back].map((image) => drawn(image, image.width, image.height, cut));
  const files = await Promise.all(pictures.map((canvas, i) => canvas.convertToBlob(i % 2 ? { type: "image/png" } : { type: "image/jpeg", quality: 0.92 })));
  await send({ wallpaper: 1, relief: ($("relief").value / 100) * 1.6, sizes: files.map((file) => file.size) }, ...files); // 1.6: as in app.js
}
const last = document.querySelector('[data-save="solid-video"]');
if (last) {
  const wall = button("wallpaper", "Đặt làm hình nền 3D", last);
  wall.onclick = async () => {
    if (!layers.front || !layers.back || $("solid").hidden) return tell("Ảnh đang được dựng. Đợi một chút rồi thử lại.");
    wall.disabled = true;
    try {
      await hang();
    } catch (error) {
      console.warn(error);
      tell("Không đặt được hình nền. Hãy thử lại.");
    } finally {
      wall.disabled = false;
    }
  };
}

order("listen");
