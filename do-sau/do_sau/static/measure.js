// The tab for photos of rooms: lengths in metres between two places in the photo, and the room itself to turn around.
import { Problem } from "./backend.js";
import { Room, readMetres } from "./room.js";
import { Space, toGlb } from "./space.js";

const $ = (id) => document.getElementById(id);
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const SVG = "http://www.w3.org/2000/svg";
const draw = (kind, where, attributes = {}) => {
  const made = document.createElementNS(SVG, kind);
  for (const [name, value] of Object.entries(attributes)) made.setAttribute(name, value);
  return where.appendChild(made);
};
const CLICK = 5; // pixels that a hand moves while it only means to press
const LOUPE = 3; // times larger
const STRANGE = 0.15; // a length that a person typed and that is this far off all the same probably has an end in the wrong place

export const inWords = (metres) =>
  metres < 0.995 ? `${Math.round(metres * 100)} cm` : `${metres.toLocaleString("vi-VN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} m`;
const size = (megabytes) => (megabytes < 1000 ? `${megabytes} MB` : `${(megabytes / 1000).toLocaleString("vi-VN", { maximumFractionDigits: 2 })} GB`);

export class Measure {
  /** `app`: what this tab needs from the page, see app.js. */
  constructor(app) {
    this.app = app;
    this.kind = ["nho", "vua", "lon"].find((kind) => kind === localStorage.getItem("do-sau-room")) ?? "vua";
    this.notes = new WeakMap(); // by file: its lines, its lens if the person changed it, whether to put panes of glass back, and the rooms made so far
    this.models = null; // what the app says about them
    this.space = null;
    this.eye = null;
    this.listen();
  }

  get inRoom() {
    return document.querySelector("[name=room-way]:checked").value === "space";
  }

  noteOf(photo) {
    if (!this.notes.has(photo.file)) this.notes.set(photo.file, { lines: [], mm: null, glass: false, rooms: new Map() });
    return this.notes.get(photo.file);
  }

  open() {
    return this.app.view() === "room";
  }

  // The model

  /** Show what is there to show: where the model stands, then the room of the open photo. */
  async show() {
    const { app } = this, photo = app.current();
    $("room-none").hidden = Boolean(app.backend().room);
    if (!app.backend().room) {
      $("room-get").hidden = $("room-work").hidden = true;
      return app.bare(photo);
    }
    this.restore(photo);
    await app.bare(photo);
    try {
      this.models = await app.backend().room.status();
    } catch (error) {
      return app.tell(error);
    }
    if (!this.open()) return;
    const { state, here } = this.models[this.kind];
    if (state === "idle" && here) return this.start(this.kind); // it was fetched some other day
    this.sayModels();
    if (state === "ready") await this.build();
    else if (state === "loading") this.wait();
  }

  async start(kind) {
    this.kind = kind;
    localStorage.setItem("do-sau-room", kind);
    try {
      await this.app.backend().room.start(kind);
      this.models = await this.app.backend().room.status();
    } catch (error) {
      return this.app.tell(error);
    }
    this.sayModels();
    this.wait();
  }

  wait() {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.open() && this.show(), 400);
  }

  sayModels() {
    const { state, here, progress, error } = this.models[this.kind];
    const ready = state === "ready", loading = state === "loading";
    for (const input of document.querySelectorAll("[name=room-model]")) {
      input.checked = input.value === this.kind;
      const other = this.models[input.value];
      input.nextElementSibling.textContent = other.here ? "" : `tải ${size(other.megabytes)}`;
    }
    $("room-work").hidden = !ready;
    $("room-get").hidden = ready;
    for (const button of document.querySelectorAll("[data-get]")) {
      const other = this.models[button.dataset.get];
      button.querySelector("small").textContent = other.here ? "đã tải" : `tải ${size(other.megabytes)}`;
    }
    $("room-get").classList.toggle("under-way", loading);
    $("room-loading").hidden = !loading && state !== "error";
    $("room-loading").classList.toggle("failed", state === "error");
    $("room-bar").hidden = !loading || here;
    $("room-bar").value = progress;
    $("room-loading-text").textContent =
      state === "error" ? `${error} Bấm nút tải để thử lại, phần đã tải được giữ nguyên.`
      : loading && !here ? `Đang tải mô hình, chỉ lần đầu: ${Math.round(progress * 100)}%. Bạn cứ dùng các kiểu xem khác.`
      : "Đang mở mô hình đo phòng…";
  }

  // The room of the open photo

  async build() {
    const { app, kind } = this, photo = app.current();
    if (!photo) return;
    const note = this.noteOf(photo), which = () => `${this.kind} ${note.mm ?? photo.lens.mm} ${note.glass}`, key = which();
    if (!note.rooms.has(key)) {
      const done = app.working("Đang đo căn phòng…");
      try {
        const made = await app.backend().room.of(photo, kind, note.mm, note.glass);
        note.rooms.set(key, Object.assign(new Room(made), { seconds: made.seconds }));
      } catch (error) {
        return app.tell(error);
      } finally {
        done();
      }
      if (photo.file !== app.current()?.file || !this.open()) return;
      if (which() !== key) return this.build(); // changed in the meantime
    }
    this.room = note.rooms.get(key);
    $("room-time").textContent = `Mô hình chạy ${this.room.seconds.toLocaleString("vi-VN", { maximumFractionDigits: 1 })} giây cho ảnh này.`;
    this.learn();
  }

  /** Bring back the lines of this photo. */
  restore(photo) {
    if (this.file === photo?.file) return;
    this.file = photo?.file;
    this.room = null;
    this.pending = null;
    this.lines = photo ? this.noteOf(photo).lines : [];
    $("lengths").replaceChildren();
    $("lines").querySelectorAll("g").forEach((group) => group.remove());
    for (const line of this.lines) this.dress(line);
    this.sayLens(photo);
    $("glass").checked = Boolean(photo && this.noteOf(photo).glass);
    this.refresh();
  }

  sayLens(photo) {
    if (!photo) return;
    const { mm } = this.noteOf(photo);
    $("lens").value = String(mm ?? photo.lens.mm).replace(".", ",");
    $("lens-from").textContent =
      mm ? "Do bạn nhập, tính theo máy phim 35 mm. Xóa số này để app tự tìm lại."
      : photo.lens.read ? "Đọc được từ ảnh, tính theo máy phim 35 mm."
      : "Ảnh này không ghi ống kính, nên app đang đoán. Hãy mở tệp gốc từ điện thoại: ảnh gửi qua Zalo, Messenger hay ảnh chụp màn hình đã mất thông tin này.";
  }

  /** Take in the lengths that the person knows, then say all others again. */
  learn() {
    if (!this.room) return;
    this.room.learn(this.lines.filter((line) => line.true));
    this.spaceOf = null;
    this.refresh();
    if (this.inRoom) this.showSpace();
    else this.app.reveal("picture");
  }

  // Lines

  /** Give a line its parts on the photo and in the list. */
  dress(line) {
    const group = draw("g", $("lines"));
    line.group = group;
    line.halo = draw("line", group, { class: "halo" });
    line.stroke = draw("line", group);
    line.name = draw("text", group);
    line.dots = [0, 1].map((end) => {
      const dot = draw("circle", group, { r: 8, tabindex: 0, role: "button" });
      dot.onpointerdown = (event) => this.grab(event, line, end);
      dot.onkeydown = (event) => this.nudge(event, line, end);
      return dot;
    });
    const row = (line.row = $("length-row").content.firstElementChild.cloneNode(true));
    [line.number, line.output, line.input, line.remove] = ["b", "output", "input", "button"].map((what) => row.querySelector(what));
    line.input.value = line.typed ?? "";
    line.input.onchange = () => this.typed(line);
    line.remove.onclick = () => this.drop(line);
    row.onpointerenter = () => group.classList.add("shown");
    row.onpointerleave = () => group.classList.remove("shown");
    $("lengths").append(row);
  }

  typed(line) {
    const { value } = line.input, metres = value.trim() ? readMetres(value) : undefined;
    line.input.setAttribute("aria-invalid", metres === null);
    if (metres === null) return this.app.tell(new Problem("Chưa hiểu số này. Hãy nhập ví dụ 2,4 hoặc 240 cm."));
    Object.assign(line, { typed: value, true: metres });
    this.learn();
  }

  drop(line) {
    this.lines.splice(this.lines.indexOf(line), 1);
    line.group.remove();
    line.row.remove();
    if (this.pending?.line === line) this.pending = null;
    line.true ? this.learn() : this.refresh();
  }

  begin(place) {
    const line = { ends: [place, [...place]] };
    this.lines.push(line);
    this.dress(line);
    return line;
  }

  /** Write every length and put every line where it belongs, on the photo or in the room. */
  refresh() {
    if (!this.lines) return;
    const { room, lines } = this, box = $("frame"), wide = box.clientWidth, tall = box.clientHeight;
    const matrix = this.inRoom && this.space && this.eye ? this.space.matrix(this.eye) : null;
    const known = lines.filter((line) => line.true).length;
    const off = this.models?.[this.kind].off?.[this.knowsLens() ? "read" : "guessed"]?.[Math.min(known, 3)];
    lines.forEach((line, index) => {
      const measured = room && line.ends[0].join() !== line.ends[1].join() ? room.length(line.ends) : null;
      const length = line.true ?? measured, words = length ? inWords(length) : "…";
      const strange = line.true && measured && Math.abs(Math.log(measured / line.true)) > STRANGE;
      line.number.textContent = index + 1;
      line.output.textContent = line.true ? (strange ? `app đo ${inWords(measured)}` : "đã biết") : words;
      line.output.title = strange ? "Lệch nhiều so với các số khác. Xem lại hai đầu đường này, hoặc số bạn nhập." : "";
      line.row.classList.toggle("known", Boolean(line.true));
      line.row.classList.toggle("strange", Boolean(strange));
      line.group.classList.toggle("known", Boolean(line.true));
      line.input.setAttribute("aria-label", `Độ dài thật của đường ${index + 1}, nếu bạn biết`);
      line.remove.setAttribute("aria-label", `Xóa đường ${index + 1}`);
      const ends = matrix ? line.ends.map((end) => this.space.seen(room.point(end), matrix)) : line.ends;
      const [a, b] = ends.map((end) => end && [end[0] * wide, end[1] * tall]);
      line.group.style.display = a && b ? "" : "none";
      if (!a || !b) return;
      for (const stroke of [line.halo, line.stroke]) Object.entries({ x1: a[0], y1: a[1], x2: b[0], y2: b[1] }).forEach(([name, value]) => stroke.setAttribute(name, value.toFixed(1)));
      [a, b].forEach((end, i) => {
        line.dots[i].setAttribute("cx", end[0].toFixed(1));
        line.dots[i].setAttribute("cy", end[1].toFixed(1));
        line.dots[i].setAttribute("aria-label", `Đầu ${i + 1} của đường ${index + 1}, ${words}. Phím mũi tên để dời, Delete để xóa.`);
      });
      const flip = Math.abs(b[1] - a[1]) > Math.abs(b[0] - a[0]) * 1.5; // beside a standing line, above a lying one
      line.name.textContent = words;
      line.name.setAttribute("x", clamp((a[0] + b[0]) / 2 + (flip ? 12 : 0), 34, Math.max(34, wide - 34)).toFixed(1));
      line.name.setAttribute("y", clamp((a[1] + b[1]) / 2 + (flip ? 5 : -12), 18, Math.max(18, tall - 6)).toFixed(1));
      line.name.setAttribute("text-anchor", flip ? "start" : "middle");
    });
    $("lengths").hidden = !lines.length;
    $("lines").classList.toggle("still", this.inRoom);
    $("room-hint").textContent =
      this.inRoom ? "Kéo để xoay, lăn chuột để lại gần. Mỗi ô trên sàn rộng 1 m."
      : this.pending ? "Bấm vào đầu bên kia, hoặc Esc để bỏ."
      : lines.length ? "Kéo hai đầu chấm tròn để chỉnh lại."
      : "Kéo từ điểm này sang điểm kia trên ảnh, ví dụ từ chân tủ lên nóc tủ.";
    $("room-off").textContent = !room || !lines.length ? "" :
      `${off ? `Mức lệch hay gặp: khoảng ${off.toLocaleString("vi-VN")}%. ` : ""}${known ? (known < 3 ? "Nhập thêm số đo thật thì các số khác càng sát." : "") : "Biết độ dài thật của một đường thì nhập vào, các số khác sẽ sát hơn nhiều."}`;
    for (const button of $("room-work").querySelectorAll("[data-save]")) button.disabled = !room;
  }

  knowsLens() {
    const photo = this.app.current();
    return Boolean(photo && (photo.lens.read || this.noteOf(photo).mm));
  }

  // Drawing lines on the photo

  placeOf(event) {
    const box = $("frame").getBoundingClientRect();
    return [clamp((event.clientX - box.left) / box.width, 0, 0.9999), clamp((event.clientY - box.top) / box.height, 0, 0.9999)];
  }

  grab(event, line, end) {
    if (event.button || this.inRoom || this.pending) return; // with a line begun, press() sets its other end here
    event.stopPropagation();
    event.preventDefault();
    line.dots[end].focus({ preventScroll: true });
    this.held = { line, end, from: [event.clientX, event.clientY], old: line.ends[end], moved: false };
    $("lines").setPointerCapture(event.pointerId);
  }

  press(event) {
    if (event.button || this.inRoom || !this.app.current() || $("room-work").hidden) return;
    event.preventDefault();
    const place = this.placeOf(event);
    if (this.pending) {
      this.held = { ...this.pending, from: [event.clientX, event.clientY], moved: true };
      this.pending = null;
      this.held.line.ends[1] = place;
    } else this.held = { line: this.begin(place), end: 1, from: [event.clientX, event.clientY], fresh: true, moved: false };
    $("lines").setPointerCapture(event.pointerId);
    this.magnify(event);
    this.refresh();
  }

  move(event) {
    const { held, pending } = this, one = held ?? pending;
    if (!one || this.inRoom) return;
    if (held && !held.moved && Math.hypot(event.clientX - held.from[0], event.clientY - held.from[1]) < CLICK) return;
    if (held) held.moved = true;
    one.line.ends[one.end] = this.placeOf(event);
    this.magnify(event);
    if (one.line.true) this.room?.learn(this.lines.filter((line) => line.true));
    this.refresh();
  }

  release() {
    const { held } = this;
    this.held = null;
    if (!held) return;
    $("loupe").hidden = true;
    if (held.fresh && !held.moved) this.pending = { line: held.line, end: 1 }; // a click: the other end follows with the next one
    else if (held.line.ends[0].join() === held.line.ends[1].join()) return this.drop(held.line);
    held.line.true ? this.learn() : this.refresh();
  }

  cancel() {
    const line = this.held?.fresh ? this.held.line : this.pending?.line;
    if (this.held && !this.held.fresh && this.held.old) this.held.line.ends[this.held.end] = this.held.old;
    this.held = this.pending = null;
    $("loupe").hidden = true;
    line ? this.drop(line) : this.refresh();
  }

  nudge(event, line, end) {
    const [x, y] = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key] ?? [];
    if (event.key === "Delete" || event.key === "Backspace") {
      event.preventDefault();
      event.stopPropagation();
      this.drop(line);
      return $("lines").focus();
    }
    if (x === undefined || this.inRoom) return;
    event.preventDefault();
    const step = event.shiftKey ? 10 : 1, [across, down] = line.ends[end];
    line.ends[end] = [clamp(across + (x * step) / $("frame").clientWidth, 0, 0.9999), clamp(down + (y * step) / $("frame").clientHeight, 0, 0.9999)];
    line.true ? this.learn() : this.refresh();
  }

  /** The photo around the pointer, larger, beside the hand that covers it. */
  magnify(event) {
    const loupe = $("loupe"), picture = $("picture"), box = $("frame").getBoundingClientRect(), scale = devicePixelRatio || 1, across = 132;
    if (!picture.naturalWidth) return;
    const [x, y] = [clamp(event.clientX - box.left, 0, box.width), clamp(event.clientY - box.top, 0, box.height)];
    loupe.hidden = false;
    loupe.width = loupe.height = across * scale;
    const away = 24 + across / 2, up = y > across + 34;
    loupe.style.left = `${clamp(x + (x > box.width / 2 ? -away : away), across / 2, Math.max(across / 2, box.width - across / 2))}px`;
    loupe.style.top = `${clamp(y + (up ? -away : away), across / 2, Math.max(across / 2, box.height - across / 2))}px`;
    const pen = loupe.getContext("2d"), points = picture.naturalWidth / box.width, part = (across / LOUPE) * points;
    pen.fillStyle = "#0a1f3c";
    pen.fillRect(0, 0, loupe.width, loupe.height);
    pen.drawImage(picture, x * points - part / 2, y * points - part / 2, part, part, 0, 0, loupe.width, loupe.height);
    const middle = loupe.width / 2;
    for (const [colour, width] of [["#fff", 3], ["#ad1267", 1.25]]) {
      pen.strokeStyle = colour;
      pen.lineWidth = width * scale;
      pen.beginPath();
      for (const [a, b] of [[4, 22], [-4, -22]]) {
        pen.moveTo(middle + a * scale, middle), pen.lineTo(middle + b * scale, middle);
        pen.moveTo(middle, middle + a * scale), pen.lineTo(middle, middle + b * scale);
      }
      pen.stroke();
    }
  }

  // Turning the room

  async showSpace(where) {
    const { app, room } = this, photo = app.current();
    if (!photo || !room) return;
    const done = app.working("Đang dựng căn phòng…");
    try {
      this.space ??= new Space($("space"));
      if (this.spaceOf !== room) {
        const newPhoto = this.spacePhoto !== photo.file;
        const bitmap = newPhoto ? await createImageBitmap(await app.picture(photo, "photo")) : null;
        if (room !== this.room || !this.open() || !this.inRoom) return;
        this.space.load(bitmap, room);
        this.spaceOf = room;
        this.spacePhoto = photo.file;
        if (newPhoto || !this.eye) this.eye = { ...this.space.views().photo };
        this.goal = newPhoto || !this.goalName ? this.space.views().middle : (this.space.views()[this.goalName] ?? this.goal);
        if (newPhoto || !this.goalName) this.goalName = "middle";
      }
      app.reveal("space");
      this.look(where);
    } catch (error) {
      if (!(error instanceof Problem)) console.warn(error);
      app.tell(error instanceof Problem ? error : new Problem("Trình duyệt này không mở được Phòng 3D (cần WebGL 2). Bạn vẫn đo trên ảnh được."));
      document.querySelector("[name=room-way][value=photo]").checked = true;
      this.refresh();
    } finally {
      done();
    }
  }

  /** Go to a view by its name, or on to where the person turned the room. */
  look(name) {
    if (name) (this.goal = { ...this.space.views()[name] }), (this.goalName = name);
    // The shorter way round.
    const round = 2 * Math.PI;
    this.eye.turn += Math.round((this.goal.turn - this.eye.turn) / round) * round;
    if (this.turning) return;
    this.turning = true;
    this.last = performance.now();
    requestAnimationFrame((now) => this.step(now));
  }

  step(now) {
    if (!this.open() || !this.inRoom || this.spaceOf !== this.room || !this.room) return (this.turning = false);
    const share = this.dragging || matchMedia("(prefers-reduced-motion: reduce)").matches ? 1 : 1 - 0.86 ** (Math.min(100, now - this.last) / 16.7);
    this.last = now;
    let left = 0;
    const go = (at, to, scale = 1) => {
      const gap = to - at;
      left = Math.max(left, Math.abs(gap) / scale);
      return Math.abs(gap) / scale < 0.001 ? to : at + gap * share;
    };
    const { eye, goal } = this;
    this.eye = {
      target: eye.target.map((value, i) => go(value, goal.target[i], goal.distance)),
      distance: go(eye.distance, goal.distance, goal.distance),
      ...Object.fromEntries(["turn", "rise", "roll", "long"].map((name) => [name, go(eye[name], goal[name])])),
    };
    this.space.draw(this.space.matrix(this.eye));
    this.refresh();
    if (left >= 0.001) requestAnimationFrame((next) => this.step(next));
    else this.turning = false;
  }

  orbit(turn, rise, closer = 1) {
    if (!this.goal) return;
    const { distance } = this.space.views().photo;
    this.goalName = "own";
    this.goal = {
      ...this.goal,
      roll: 0,
      long: 1,
      turn: this.goal.turn + turn,
      rise: clamp(this.goal.rise + rise, -0.6, Math.PI / 2 - 0.001),
      distance: clamp(this.goal.distance * closer, distance * 0.2, distance * 8),
    };
    this.look();
  }

  // Saving

  async save(kind) {
    const { app, room } = this, photo = app.current();
    if (!room || !photo) throw new Problem("Căn phòng đang được đo. Đợi một chút rồi lưu lại.");
    const full = await createImageBitmap(await app.backend().picture(photo, "photo", {}, true));
    if (kind === "room-glb") {
      const share = Math.min(1, 4096 / Math.max(full.width, full.height));
      const canvas = new OffscreenCanvas(Math.round(full.width * share), Math.round(full.height * share));
      canvas.getContext("2d").drawImage(full, 0, 0, canvas.width, canvas.height);
      const colours = new Uint8Array(await (await canvas.convertToBlob({ type: "image/jpeg", quality: 0.9 })).arrayBuffer());
      return new Blob([toGlb(room, colours)], { type: "model/gltf-binary" });
    }
    const canvas = new OffscreenCanvas(full.width, full.height), pen = canvas.getContext("2d");
    pen.drawImage(full, 0, 0);
    const scale = Math.max(full.width, full.height) / 1000;
    pen.lineCap = "round";
    pen.textAlign = "center";
    pen.font = `600 ${22 * scale}px Barlow, "Segoe UI", sans-serif`;
    for (const line of this.lines) {
      const [a, b] = line.ends.map(([x, y]) => [x * full.width, y * full.height]), words = inWords(line.true ?? room.length(line.ends));
      for (const [colour, width] of [["#fff", 7], [line.true ? "#ad1267" : "#123f6b", 3.5]]) {
        Object.assign(pen, { strokeStyle: colour, fillStyle: colour, lineWidth: width * scale });
        pen.beginPath(), pen.moveTo(...a), pen.lineTo(...b), pen.stroke();
        for (const end of [a, b]) pen.beginPath(), pen.arc(...end, (width === 7 ? 7 : 5) * scale, 0, 2 * Math.PI), pen.fill();
      }
      const x = (a[0] + b[0]) / 2, y = (a[1] + b[1]) / 2 - 14 * scale, half = pen.measureText(words).width / 2 + 8 * scale;
      const inside = clamp(x, half, full.width - half), lower = Math.max(y, 28 * scale);
      pen.fillStyle = "#f8fafa";
      pen.fillRect(inside - half, lower - 23 * scale, 2 * half, 31 * scale);
      pen.fillStyle = line.true ? "#ad1267" : "#14232e";
      pen.fillText(words, inside, lower);
    }
    return canvas.convertToBlob({ type: "image/png" });
  }

  listen() {
    for (const button of document.querySelectorAll("[data-get]")) button.onclick = () => this.start(button.dataset.get);
    for (const input of document.querySelectorAll("[name=room-model]"))
      input.onchange = () => {
        this.kind = input.value;
        // A switch never starts a large download: it leads to the page that says how large it is.
        this.models[input.value].here ? this.start(input.value) : this.sayModels();
      };
    for (const input of document.querySelectorAll("[name=room-way]"))
      input.onchange = () => {
        if (this.pending) this.cancel();
        $("room-views").hidden = !this.inRoom;
        if (this.inRoom) return this.showSpace();
        this.app.reveal("picture");
        this.refresh();
      };
    for (const button of $("room-views").querySelectorAll("button")) button.onclick = () => this.goal && this.look(button.dataset.look);
    // Not `onchange`: that says nothing when a person types the very number that was guessed.
    let typed = null; // the photo for which the box was changed
    const told = () => {
      const meant = typed?.file === this.app.current()?.file;
      typed = null;
      if (!meant) return;
      const photo = this.app.current(), mm = Number($("lens").value.replace(",", "."));
      if (!photo) return;
      if ($("lens").value.trim() && !(mm >= 8 && mm <= 400)) {
        this.sayLens(photo);
        return this.app.tell(new Problem("Tiêu cự phải từ 8 đến 400 mm."));
      }
      this.noteOf(photo).mm = mm && !(photo.lens.read && mm === photo.lens.mm) ? mm : null; // the usual lens, typed in, isn't a guess any more
      this.sayLens(photo);
      this.build();
    };
    $("lens").oninput = () => {
      typed = this.app.current();
    };
    $("lens").onblur = told;
    $("lens").onkeydown = (event) => {
      if (event.key === "Enter") told(); // a handler that returns false would swallow every other key
    };
    $("glass").onchange = () => {
      const photo = this.app.current();
      if (!photo) return;
      this.noteOf(photo).glass = $("glass").checked;
      this.build();
    };
    addEventListener("keydown", (event) => event.key === "Escape" && this.open() && (this.held || this.pending) && this.cancel());
    const lines = $("lines");
    lines.onpointerdown = (event) => this.press(event);
    lines.onpointermove = (event) => this.move(event);
    lines.onpointerup = () => this.release();
    lines.onpointercancel = () => this.cancel();
    lines.onpointerleave = () => !this.held && ($("loupe").hidden = true);
    lines.onkeydown = (event) => {
      if (event.key !== "Enter" || event.target !== lines || this.inRoom || $("room-work").hidden) return;
      const line = this.begin([0.4, 0.5]);
      line.ends[1] = [0.6, 0.5];
      this.refresh();
      line.dots[0].focus();
    };
    const space = $("space");
    let from = null;
    space.onpointerdown = (event) => {
      space.setPointerCapture(event.pointerId);
      from = [event.clientX, event.clientY];
      this.dragging = true;
    };
    space.onpointermove = (event) => {
      if (!from) return;
      const [x, y] = [event.clientX - from[0], event.clientY - from[1]];
      from = [event.clientX, event.clientY];
      this.orbit((x / space.clientWidth) * 3, (y / space.clientHeight) * 2);
    };
    space.onpointerup = space.onpointercancel = () => ((from = null), (this.dragging = false));
    space.addEventListener("wheel", (event) => (event.preventDefault(), this.orbit(0, 0, Math.exp(clamp(event.deltaY, -200, 200) / 700))), { passive: false });
    space.onkeydown = (event) => {
      const step = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1], PageUp: [0, 0, 0.85], PageDown: [0, 0, 1.18] }[event.key];
      if (step) event.preventDefault(), this.orbit(...step);
    };
    space.addEventListener("webglcontextlost", (event) => event.preventDefault());
    space.addEventListener("webglcontextrestored", () => {
      this.space = this.spaceOf = this.spacePhoto = null;
      if (this.open() && this.inRoom) this.showSpace();
    });
    new ResizeObserver(() => {
      if (!this.open()) return;
      if (this.inRoom && this.spaceOf && !this.turning) this.look();
      this.refresh();
    }).observe($("frame"));
  }
}
