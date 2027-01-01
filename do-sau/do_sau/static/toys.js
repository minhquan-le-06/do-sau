// The "Nghịch" tab: what each toy does with the mouse, and its controls. play.js does the drawing.
import { fogBegins, groundPlane, hidingPlace, upright } from "./places.js";
import { LAMPS, Play } from "./play.js";

const $ = (id) => document.getElementById(id);
const all = (selector) => [...document.querySelectorAll(selector)];
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

const COLOURS = { vang: [1, 0.55, 0.19], trang: [1, 0.92, 0.8], hong: [1, 0.14, 0.4], lam: [0.14, 0.4, 1], la: [0.14, 1, 0.4] };
const HINTS = {
  lamp: "Đưa chuột trên ảnh để rọi, bấm để treo thêm đèn. Lăn chuột đẩy đèn ra sau hoặc lên trước vật.",
  water: "Bấm vào chỗ nào, nước dâng tới chỗ đó. Lăn chuột cũng được.",
  noGround: "Bấm vào chỗ nào, nước dâng tới chỗ đó. Ảnh này không thấy rõ mặt đất nên nước chỉ ngập được ống kính.",
  fog: "Bấm vào chỗ bạn muốn sương bắt đầu. Những gì xa hơn sẽ chìm dần.",
  sky: "Kéo trên ảnh sang trái hoặc phải để đổi gió. Vật gần che hạt rơi phía sau.",
  words: "Kéo chữ trên ảnh. Lăn chuột để giấu chữ sau vật hoặc đưa lên trước.",
  sonar: "Bấm vào ảnh để phát một vòng sóng chạy theo hình khối.",
};
// For fingers. A finger can't point without touching, so it moves the lamp, and only a tap hangs one; two fingers do what the wheel does.
const BY_FINGER = {
  lamp: "Kéo trên ảnh để rọi, chạm để treo thêm đèn. Chụm hai ngón đẩy đèn ra sau vật, xòe hai ngón đưa đèn lên trước.",
  water: "Chạm hoặc kéo tới chỗ nào, nước dâng tới chỗ đó.",
  noGround: "Chạm hoặc kéo tới chỗ nào, nước dâng tới chỗ đó. Ảnh này không thấy rõ mặt đất nên nước chỉ ngập được ống kính.",
  fog: "Chạm vào chỗ bạn muốn sương bắt đầu. Những gì xa hơn sẽ chìm dần.",
  words: "Kéo chữ trên ảnh. Chụm hai ngón để giấu chữ sau vật, xòe hai ngón để đưa lên trước.",
  sonar: "Chạm vào ảnh để phát một vòng sóng chạy theo hình khối.",
};
if (globalThis.matchMedia?.("(pointer: coarse)").matches) Object.assign(HINTS, BY_FINGER);
const TAP = { time: 400, reach: 10 }; // a touch that is shorter, in milliseconds, and moves less, in pixels, is a tap
const PINCH = 60; // how far a slider goes when two fingers move apart by the width of the picture

const SAYINGS = ["Xin chào", "Đi trốn", "Mưa rồi", "Lạc trôi", "Ai đó?", "Về nhà", "Ở đây nè"];
const WHEEL = { lamp: "lampDepth", water: "level", fog: "fogStart", sky: "amount", words: "wordsDepth" };
const HIGHEST = 0.92; // of the way from the ground to the eye: more water than this would only be a wall
const SLOW = 36; // milliseconds: with drawings that take longer than this, the buttons feel slow too
const LONGEST = 1280; // of the picture while it moves; a saved picture has the photo's full size
const STEPS = { ArrowLeft: [-0.03, 0], ArrowRight: [0.03, 0], ArrowUp: [0, -0.03], ArrowDown: [0, 0.03] };

const any = (list) => list[Math.floor(Math.random() * list.length)];
const wait = (time) => new Promise((go) => setTimeout(go, time));
const between = (low, high) => low + Math.random() * (high - low);

/** How large to draw while things move, from 0.4 to 1: smaller when a drawing takes too long, larger again when there is time to spare. */
export class Pace {
  static pressed = -1000; // when a button was last pressed
  size = 1;
  usual = 16; // milliseconds a drawing takes, a running average
  quick = 0; // for so many milliseconds drawings have been quick
  patience = 1000; // so long they must be before a larger size is tried; longer after every time that was too much
  row = 0; // drawings in a row, one at every turn of the screen

  /** At every turn of the screen. `drawing`: a moving picture is drawn this time. */
  turn(now, drawing) {
    // Only drawings that follow each other tell how long one takes. Between single ones it is the person who takes the time.
    if (this.row > 1) this.took(Math.min(now - this.before, 100)); // a longer gap, as when the window was hidden, says nothing more
    this.before = now;
    this.row = drawing ? this.row + 1 : 0;
  }

  /** On a slow computer a drawing makes way for a moment after a press, so that the button can show it first. So does the `first` one. */
  yields(now, first) {
    return now - Pace.pressed < 60 && (first || this.usual > 22);
  }

  took(passed) {
    this.usual = 0.9 * this.usual + 0.1 * passed;
    const crawling = passed > 90 && this.crawled; // twice in a row: far too large, so don't go down in small steps
    this.crawled = passed > 90;
    this.quick = this.usual < 22 ? this.quick + passed : 0;
    if ((crawling || this.usual > SLOW) && this.size > 0.4) {
      this.patience = Math.min(4 * this.patience, 30000);
      this.change(crawling ? 0.55 : 0.8);
    } else if (this.size < 1 && this.quick > this.patience) {
      this.patience /= 2;
      this.change(1.25);
    }
  }

  change(by) {
    Object.assign(this, { size: clamp(this.size * by, 0.4, 1), usual: 25, quick: 0, crawled: false });
  }
}

export class Toys {
  constructor() {
    this.canvas = $("play");
    this.on = new Set(["lamp"]);
    this.chosen = "lamp";
    this.hung = []; // lamps that stay
    this.waves = [];
    this.hand = { x: 0.5, y: 0.4, still: true }; // where the lamp is; until the person moves it, it wanders by itself
    this.aim = { x: 0.5, y: 0.6 }; // where Enter clicks
    this.wordsAt = { x: 0.5, y: 0.4 };
    this.drift = 0;
    this.rolled = 0; // what the mouse wheel or two fingers have turned and no slider shows yet
    this.fingers = new Map(); // that are on the picture, and where
    this.pinching = false; // from the second finger on, until all are gone
    this.apart = 0; // how far apart two fingers were last, 0 if there weren't two
    this.pace = new Pace();
    this.listen();
    this.refresh();
  }

  get(name) {
    return Number(document.querySelector(`[data-set="${name}"]`).value);
  }

  set(name, value) {
    const input = document.querySelector(`[data-set="${name}"]`);
    input.value = Math.round(value);
    this.refresh();
  }

  /** Get the drawing programs ready. The page goes on meanwhile. */
  async prepare() {
    this.play ??= new Play(this.canvas);
    await this.play.ready();
  }

  /** Put a photo on the table: its picture and { width, height, data, beyond } of its depth. `same`: only measured again, so everything stays. */
  load(photo, depth, same) {
    const oldPhoto = this.photo;
    this.play ??= new Play(this.canvas);
    this.photo = photo;
    this.depth = depth;
    this.ground = groundPlane(depth);
    this.play.load(photo, depth, this.ground);
    if (oldPhoto && oldPhoto !== photo) oldPhoto.close?.();
    document.querySelector("[name=water][value=ground]").disabled = !this.ground;
    // Seen from high above, water on the ground has little to mirror, so then the other kind comes first.
    const level = this.ground && upright(this.ground, photo.width / photo.height, depth.beyond) > 0.95;
    if (!same || !this.ground) this.fill(level ? "ground" : "lens");
    this.refresh();
    if (same) return;
    this.hung = [];
    this.waves = [];
    this.pinged = null;
    this.pace = new Pace();
    this.hideWords();
    this.set("fogStart", 100 * fogBegins(depth));
  }

  /** Which water: "ground" rises from the ground of the scene, "lens" stands before the camera. */
  fill(kind) {
    document.querySelector(`[name=water][value=${kind}]`).checked = true;
  }

  get diving() {
    return document.querySelector("[name=water]:checked").value === "lens";
  }

  hideWords() {
    const { y, depth } = hidingPlace(this.depth);
    this.wordsAt = { x: 0.5, y };
    this.set("wordsDepth", depth * 100);
    this.write();
  }

  start() {
    if (this.coming) return;
    this.last = 0;
    this.sharp = false;
    this.pace.row = 0;
    this.coming = requestAnimationFrame((now) => this.turn(now));
  }

  stop() {
    cancelAnimationFrame(this.coming);
    this.coming = 0;
  }

  turn(now) {
    this.coming = requestAnimationFrame((next) => this.turn(next));
    const moving = ["water", "fog", "sky", "sonar"].some((toy) => this.on.has(toy)) || (this.on.has("lamp") && this.hand.still) || this.filming;
    const resting = !moving && !this.changed;
    const yields = !this.filming && this.pace.yields(now, !this.last);
    this.pace.turn(now, !resting && !yields && !this.filming);
    if (yields) return;
    if (resting && (this.sharp || now - this.last < 250)) return;
    const passed = this.sharp || !this.last ? 16 : now - this.last; // after a rest the time since the last drawing says nothing
    this.last = now;
    this.changed = false;
    this.sharp = resting; // a picture at rest is drawn once more, at its full size
    this.step(Math.min(passed, 100) / 1000);
    this.fit();
    this.play.draw(this.time, this.things());
  }

  step(seconds) {
    this.time = ((this.time ?? 0) + seconds) % 3600;
    this.drift += (this.get("wind") / 100) * 0.35 * seconds;
    if (this.hand.still) Object.assign(this.hand, { x: 0.5 + 0.32 * Math.sin(this.time * 0.9), y: 0.42 + 0.16 * Math.sin(this.time * 1.7) });
    this.waves = this.waves.map((wave) => ({ ...wave, age: wave.age + seconds })).filter((wave) => wave.age < 2.6);
    if (this.on.has("sonar") && $("echo").checked && (this.quiet = (this.quiet ?? 0) + seconds) > 2.8) this.ping(this.pinged ?? { x: 0.5, y: 0.9 });
  }

  /** Give the canvas the size it is shown at, less if the computer can't keep up. */
  fit() {
    if (this.filming) return;
    const shown = Math.max(this.canvas.clientWidth, this.canvas.clientHeight, 1) * Math.min(devicePixelRatio, 2);
    this.resize(Math.min(shown, LONGEST) * (this.sharp ? 1 : this.pace.size));
  }

  /** Give the canvas the photo's shape with this long side, in steps of 2, because videos need even sizes. */
  resize(long, step = 2) {
    const scale = long / Math.max(this.photo.width, this.photo.height);
    const [width, height] = [this.photo.width, this.photo.height].map((side) => Math.max(step, step * Math.round((side * scale) / step)));
    if (this.canvas.width !== width || this.canvas.height !== height) Object.assign(this.canvas, { width, height });
  }

  things() {
    const on = (toy) => this.on.has(toy);
    const amount = 0.02 + 0.75 * (this.get("amount") / 100) ** 1.5;
    const kind = document.querySelector("[name=sky]:checked").value;
    const lamps = on("lamp") ? [{ ...this.sway(), depth: this.get("lampDepth") / 100, colour: this.colour() }, ...this.hung] : [];
    return {
      lamps,
      waves: on("sonar") ? this.waves : [],
      night: on("lamp") ? this.get("night") / 100 : 0,
      level: on("water") ? (this.get("level") / 100) * (this.diving ? 1 : HIGHEST) : 0,
      lens: this.diving ? 1 : 0,
      fog: on("fog") ? this.get("fog") / 100 : 0,
      fogStart: this.get("fogStart") / 100,
      snow: on("sky") && kind === "snow" ? amount : 0,
      rain: on("sky") && kind === "rain" ? amount : 0,
      settled: on("sky") ? this.get("settled") / 100 : 0,
      drift: this.drift,
      wind: this.get("wind") / 100,
      writingDepth: on("words") && $("words").value.trim() ? this.get("wordsDepth") / 100 : -1,
      writingColour: [1, 3, 5].map((i) => (parseInt($("words-colour").value.slice(i, i + 2), 16) / 255) ** 2.2),
    };
  }

  /** In a video the lamp keeps moving, although the mouse has gone to the button. */
  sway() {
    if (!this.filming) return { x: this.hand.x, y: this.hand.y };
    const turn = 2 * Math.PI * this.filming();
    return { x: clamp(this.hand.x + 0.14 * Math.sin(turn), 0, 1), y: clamp(this.hand.y + 0.06 * Math.sin(2 * turn), 0, 1) };
  }

  colour() {
    return COLOURS[document.querySelector("[name=lamp]:checked").value];
  }

  depthAt({ x, y }) {
    const { width, height, data } = this.depth;
    return data[clamp(Math.floor(y * height), 0, height - 1) * width + clamp(Math.floor(x * width), 0, width - 1)];
  }

  write(long = LONGEST) {
    if (!this.photo) return;
    const scale = long / Math.max(this.photo.width, this.photo.height);
    const paper = new OffscreenCanvas(...[this.photo.width, this.photo.height].map((side) => Math.max(1, Math.round(side * scale))));
    const pen = paper.getContext("2d");
    const words = $("words").value.trim(), font = (size) => (pen.font = `600 ${size}px Barlow, "Segoe UI", sans-serif`);
    const height = Math.min(paper.width, paper.height) * (0.06 + 0.5 * (this.get("size") / 100) ** 1.4);
    font(height);
    font(height * Math.min(1, (0.94 * paper.width) / Math.max(pen.measureText(words).width, 1))); // never wider than the photo
    pen.textAlign = "center";
    pen.textBaseline = "middle";
    pen.fillStyle = "#fff";
    pen.fillText(words, this.wordsAt.x * paper.width, this.wordsAt.y * paper.height);
    this.play.write(paper);
    this.changed = true;
  }

  ping({ x, y }) {
    this.pinged = { x, y };
    this.quiet = 0;
    this.waves.push({ x, y, depth: this.depthAt({ x, y }), age: 0 });
  }

  // Controls

  listen() {
    for (const button of all("[data-toy]")) button.onclick = () => this.pick(button.dataset.toy);
    for (const input of all("#play-options input")) input.addEventListener("input", () => this.refresh());
    for (const id of ["words", "words-colour"]) $(id).addEventListener("input", () => this.write());
    document.querySelector("[data-set=size]").addEventListener("input", () => this.write());
    addEventListener("resize", () => (this.changed = true));
    $("lamps-off").onclick = () => ((this.hung = []), this.refresh());
    $("toys-off").onclick = () => (this.on.clear(), (this.hung = []), this.refresh());
    $("lucky").onclick = () => this.lucky();
    document.fonts.load('600 40px Barlow', "ĐƯỜNG ấy").then(() => this.play && this.write());

    const canvas = this.canvas;
    canvas.onpointerdown = (event) => {
      canvas.setPointerCapture(event.pointerId);
      const touch = event.pointerType === "touch";
      if (touch && this.touched(event)) return;
      const at = this.pointAt(event);
      this.held = { x: at.x - this.wordsAt.x, y: at.y - this.wordsAt.y };
      this.move(at);
      if (touch && this.chosen === "lamp") this.tap = { at, x: event.clientX, y: event.clientY, time: event.timeStamp };
      else this.press(at);
    };
    canvas.onpointermove = (event) => {
      if (this.fingers.has(event.pointerId) && this.touched(event)) return;
      if (this.tap && Math.hypot(event.clientX - this.tap.x, event.clientY - this.tap.y) > TAP.reach) this.tap = null;
      this.move(this.pointAt(event));
    };
    canvas.onpointerup = canvas.onpointercancel = (event) => {
      if (this.tap && event.type === "pointerup" && event.timeStamp - this.tap.time < TAP.time) this.press(this.tap.at);
      this.held = this.tap = null;
      this.fingers.delete(event.pointerId);
      this.apart = 0;
      this.pinching &&= this.fingers.size > 0;
    };
    canvas.onblur = () => ($("toy-aim").hidden = true);
    canvas.addEventListener("wheel", (event) => {
      if (!WHEEL[this.chosen] || !this.on.has(this.chosen)) return;
      event.preventDefault();
      // One notch of a mouse wheel is 100, which browsers divide by the scale of the screen. It moves a slider by 4.
      // A touchpad sends many small steps.
      this.roll(-clamp(event.deltaY * [devicePixelRatio, 33, 400][event.deltaMode], -200, 200) / 25);
    }, { passive: false });
    canvas.onkeydown = (event) => {
      if (STEPS[event.key]) this.steer(...STEPS[event.key]);
      else if (event.key === "Enter" || event.key === " ") this.press(this.chosen === "lamp" ? this.hand : this.aim);
      else if (event.key === "PageUp" || event.key === "PageDown") this.nudge(event.key === "PageUp" ? 4 : -4);
      else return;
      event.preventDefault();
    };
    canvas.addEventListener("webglcontextlost", (event) => (event.preventDefault(), this.stop()));
    canvas.addEventListener("webglcontextrestored", () => {
      this.play = new Play(canvas);
      this.play.load(this.photo, this.depth, this.ground);
      this.write();
      this.start();
    });
  }

  pointAt(event) {
    const box = this.canvas.getBoundingClientRect();
    return { x: clamp((event.clientX - box.left) / box.width, 0, 1), y: clamp((event.clientY - box.top) / box.height, 0, 1) };
  }

  /** A finger was put down or moved. True while pinching: then it is the distance of two fingers that counts, as the mouse wheel does. */
  touched(event) {
    this.fingers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    const [one, two] = this.fingers.values();
    if (!two) return this.pinching;
    const apart = Math.max(1, Math.hypot(one.x - two.x, one.y - two.y));
    if (this.apart) this.roll(((apart - this.apart) / this.canvas.clientWidth) * PINCH);
    Object.assign(this, { apart, pinching: true, held: null, tap: null });
    return true;
  }

  /** Move the slider that the wheel belongs to, by whole steps; what is left over counts next time. */
  roll(by) {
    this.rolled += by;
    const whole = Math.trunc(this.rolled);
    this.rolled -= whole;
    if (whole) this.nudge(whole);
  }

  /** The mouse is at this point of the picture. */
  move(at) {
    $("toy-aim").hidden = true;
    this.aim = at;
    if (!this.on.has(this.chosen)) return;
    if (this.chosen === "lamp") this.hand = { ...at, still: false };
    if (this.chosen === "words" && this.held) {
      this.wordsAt = { x: at.x - this.held.x, y: at.y - this.held.y };
      this.write();
    }
    if (this.chosen === "sky" && this.held) this.set("wind", (at.x - 0.5) * 200);
    if (this.chosen === "water" && this.held) this.flood(at);
    this.changed = true;
  }

  /** An arrow key: moves the lamp or the words, turns the wind, or moves a mark to the place where Enter clicks. */
  steer(x, y) {
    if (!this.on.has(this.chosen)) return;
    const from = { lamp: this.hand, words: this.wordsAt }[this.chosen] ?? this.aim;
    const to = { x: clamp(from.x + x, 0, 1), y: clamp(from.y + y, 0, 1) };
    if (this.chosen === "lamp") this.hand = { ...to, still: false };
    else if (this.chosen === "words") {
      this.wordsAt = to;
      this.write();
    } else if (this.chosen === "sky") x ? this.set("wind", this.get("wind") + x * 200) : this.set("amount", this.get("amount") - y * 133);
    else {
      this.aim = to;
      $("toy-aim").hidden = false;
      Object.assign($("toy-aim").style, { left: `${to.x * 100}%`, top: `${to.y * 100}%` });
    }
    this.changed = true;
  }

  /** A click at this point. */
  press(at) {
    if (!this.on.has(this.chosen)) return;
    if (this.chosen === "lamp") {
      this.hung.push({ x: at.x, y: at.y, depth: this.get("lampDepth") / 100, colour: this.colour() });
      if (this.hung.length > LAMPS - 1) this.hung.shift();
    }
    if (this.chosen === "water") this.flood(at);
    if (this.chosen === "fog") this.set("fogStart", this.depthAt(at) * 100);
    if (this.chosen === "sonar") this.ping(at);
    this.refresh();
  }

  /** Raise or lower the water until it touches the point. */
  flood(at) {
    if (this.diving) return this.set("level", clamp(1 - at.y, 0.01, 1) * 100);
    const [across, down, start] = this.ground, { beyond } = this.depth;
    const level = 1 - (across * at.x + down * at.y + start + beyond) / (this.depthAt(at) + beyond);
    this.set("level", (clamp(level, 0.01, HIGHEST) / HIGHEST) * 100);
  }

  nudge(by) {
    const name = WHEEL[this.chosen];
    if (name && this.on.has(this.chosen)) this.set(name, this.get(name) + by);
  }

  /** The first press switches a toy on and brings up its controls, the next one switches it off. */
  pick(toy) {
    if (this.on.has(toy) && this.chosen === toy) this.on.delete(toy);
    else this.on.add(toy);
    this.chosen = toy;
    if (toy === "sonar" && this.on.has(toy) && this.depth) this.ping(this.pinged ?? { x: 0.5, y: 0.8 });
    this.refresh();
  }

  /** A surprise: two or three toys with their controls anywhere. */
  lucky() {
    const mixes = [["lamp", "fog"], ["lamp", "sky"], ["lamp", "water"], ["lamp", "words"], ["water", "sky"], ["fog", "words"], ["lamp", "water", "sky"], ["lamp", "fog", "words"], ["water", "fog"], ["lamp", "sonar"]];
    let mix;
    do mix = any(mixes);
    while (mix.join() === this.mixed);
    this.mixed = mix.join();
    this.on = new Set(mix);
    this.chosen = any(mix);
    this.hung = [];
    if (mix.includes("lamp"))
      for (const colour of [any(["vang", "hong"]), any(["lam", "la", "trang"])]) {
        const at = { x: between(0.1, 0.9), y: between(0.15, 0.75) };
        this.hung.push({ ...at, depth: clamp(this.depthAt(at) + between(0.05, 0.3), 0, 1.2), colour: COLOURS[colour] });
      }
    const ranges = { night: [70, 100], level: [20, 70], fog: [25, 75], fogStart: [45, 95], amount: [25, 80], settled: [20, 90], wind: [-70, 70], size: [40, 80] };
    for (const [name, [low, high]] of Object.entries(ranges)) document.querySelector(`[data-set="${name}"]`).value = Math.round(between(low, high));
    document.querySelector(`[name=sky][value=${any(["snow", "rain"])}]`).checked = true;
    this.fill(this.ground && Math.random() < 0.7 ? "ground" : "lens");
    if (mix.includes("words")) {
      if (["", "Xin chào", ...SAYINGS].includes($("words").value.trim())) $("words").value = any(SAYINGS);
      this.hideWords();
    }
    if (mix.includes("sonar")) this.ping({ x: between(0.2, 0.8), y: between(0.5, 0.9) });
    this.refresh();
  }

  refresh() {
    for (const button of all("[data-toy]")) {
      button.setAttribute("aria-pressed", this.on.has(button.dataset.toy));
      button.classList.toggle("chosen", button.dataset.toy === this.chosen);
    }
    for (const part of all("[data-options]")) part.hidden = part.dataset.options !== this.chosen || !this.on.has(this.chosen);
    const hint = this.chosen === "water" && this.depth && !this.ground ? "noGround" : this.chosen;
    $("toy-hint").textContent = this.on.has(this.chosen) ? HINTS[hint] : "Bật một hay nhiều trò. Chúng trộn được với nhau, và vật gần luôn che thứ ở phía sau.";
    this.canvas.dataset.playing = this.on.has(this.chosen) ? this.chosen : "";
    $("lamps-off").hidden = !this.hung.length;
    if (!["water", "fog", "sonar"].includes(this.canvas.dataset.playing)) $("toy-aim").hidden = true;
    for (const input of all("[data-set]")) input.parentElement.querySelector("output").textContent = input.dataset.set === "wind" ? Math.abs(input.value) : input.value;
    this.changed = true;
  }

  // Saving

  /** The picture at the photo's full size, as a promise of a file. `photo` is the full-size photo. */
  async picture(photo) {
    const { play, photo: usual } = this;
    const long = Math.min(Math.max(photo.width, photo.height), play.gl.getParameter(play.gl.MAX_TEXTURE_SIZE));
    try {
      this.photo = photo;
      play.show(photo);
      this.write(long);
      this.resize(long, 1);
      play.draw(this.time ?? 0, this.things());
      const blob = await new Promise((done) => this.canvas.toBlob(done));
      if (!blob) throw new Error("toBlob failed");
      return blob;
    } finally {
      this.photo = usual;
      play.show(usual);
      this.write();
      this.fit();
    }
  }

  async video(seconds, progress) {
    const began = performance.now();
    this.filming = () => Math.min(1, (performance.now() - began) / 1000 / seconds); // how much of the video is done
    try {
      this.resize(Math.min(LONGEST, Math.max(this.photo.width, this.photo.height)));
      this.play.draw(this.time ?? 0, this.things()); // so that the video doesn't begin with an empty picture
      return await film(this.canvas, seconds, progress);
    } finally {
      this.filming = null;
      this.changed = true;
    }
  }
}

/** Record what a canvas shows. Returns { blob, ending }: MP4 where the browser can make it, or else WebM. `progress` may throw to stop. */
export async function film(canvas, seconds, progress) {
  const kind = ["video/mp4;codecs=avc1.640028", "video/mp4;codecs=avc1.42E01F", "video/webm;codecs=vp9", "video/webm"].find((type) => window.MediaRecorder?.isTypeSupported(type));
  if (!kind) return null;
  const recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: kind, videoBitsPerSecond: 12e6 });
  const parts = [];
  let fault = null;
  recorder.ondataavailable = ({ data }) => parts.push(data);
  recorder.onerror = ({ error }) => (fault = error ?? new Error("recorder"));
  const ended = new Promise((done) => (recorder.onstop = done));
  recorder.start();
  const began = performance.now();
  try {
    for (let passed = 0; passed < seconds; passed = (performance.now() - began) / 1000) {
      if (fault) throw fault;
      progress(passed);
      await wait(50);
    }
    // Let the last picture be drawn and recorded, unless nothing is drawn because the window is hidden.
    await Promise.race([wait(1000), new Promise((go) => requestAnimationFrame(() => requestAnimationFrame(go)))]);
    await wait(50);
  } finally {
    if (recorder.state !== "inactive") recorder.stop();
    for (const track of recorder.stream.getTracks()) track.stop();
  }
  await ended;
  if (fault) throw fault;
  const type = kind.split(";")[0];
  return { blob: new Blob(parts, { type }), ending: type.split("/")[1] };
}
