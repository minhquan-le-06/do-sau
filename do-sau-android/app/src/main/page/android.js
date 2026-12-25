// What the Android app adds to the page of projects/do-sau. It runs before app.js. `phone` and `phoneNetworks` come from MainActivity.kt.
// It only uses what app.js uses too: the elements of index.html and their events.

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
say("#solid-options > p", "Kéo trên ảnh để nghiêng. Viền vật thể bị kéo giãn là bình thường, vì app chỉ có một góc chụp.");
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

$("file").addEventListener("click", (event) => (event.preventDefault(), order("pick"))); // app.js clicks it when a photo is wanted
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

let newest = "";
async function openPhoto({ url, name }) {
  newest = url;
  await ready();
  if (url !== newest) return; // another photo came in the meantime
  const reply = await fetch(url);
  if (url !== newest) return;
  if (!reply.ok) return tell("Không đọc được ảnh này. Hãy thử một ảnh khác.");
  const files = new DataTransfer();
  files.items.add(new File([await reply.blob()], name));
  $("file").files = files.files;
  $("file").dispatchEvent(new Event("change"));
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
  const name = new TextEncoder().encode(JSON.stringify({ name: called }));
  const file = new Uint8Array(await (await fetch(address)).arrayBuffer());
  const message = new Uint8Array(4 + name.length + file.length);
  new DataView(message.buffer).setUint32(0, name.length, true);
  message.set(name, 4);
  message.set(file, 4 + name.length);
  phone.postMessage(message.buffer);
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
  const { photo, saved, problem } = JSON.parse(data);
  if (photo) openPhoto(photo);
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
  const across = about.y * Math.cos(turned) - about.x * Math.sin(turned), up = about.x * Math.cos(turned) + about.y * Math.sin(turned);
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

order("listen");
