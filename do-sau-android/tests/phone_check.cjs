// Uses the app by touch, as a person would, and fails loudly if anything is off.
//   node tests/phone_check.cjs <folder for screenshots>            the packed page in Chromium, with a stand-in for the Kotlin side
//   node tests/phone_check.cjs <folder for screenshots> --phone    the real app (a debug build) on the phone or emulator that adb sees
// Before it: ./gradlew packPage, and npm ci in ../do-sau; or ./gradlew installDebug
const { chromium, _android } = require("playwright");
const { createHash } = require("node:crypto");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");

const folder = process.argv[2], onPhone = process.argv.includes("--phone");
const slow = onPhone ? 15 : 0.5; // an emulator without hardware help takes that much longer
const PACKED = path.join(__dirname, "../app/build/generated/assets/packPage");
const ORT = path.join(__dirname, "../../do-sau/node_modules/onnxruntime-web/dist");
const KINDS = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".wasm": "application/wasm" };

// The stand-in for Networks.kt: the same questions and answers, run by the browser version's library.
const NETWORKS = `
import * as ort from "/ort/ort.wasm.min.mjs";
ort.env.wasm.wasmPaths = "/ort/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? 4 : 1;
const open = (name) => fetch(name).then((r) => r.arrayBuffer()).then((bytes) => ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }));
const depth = open("/depth.onnx"), edges = open("/mep.onnx");
let line = Promise.resolve();
onmessage = ({ data }) => (line = line.then(async () => {
  const [ticket, job, width, height] = new Int32Array(data, 0, 4), values = new Float32Array(data, 16);
  const answer = (floats, w, h) => {
    const bytes = new ArrayBuffer(16 + 4 * floats.length);
    new Int32Array(bytes, 0, 4).set([ticket, 1, w, h]);
    new Float32Array(bytes, 16).set(floats);
    postMessage(bytes);
  };
  if (job === 0) return await depth, answer([], 4, 0);
  const tensor = (from, layers) => new ort.Tensor("float32", values.slice(from * width * height, (from + layers) * width * height), [1, layers, height, width]);
  const session = await (job === 1 ? depth : edges);
  const feed = job === 1 ? { [session.inputNames[0]]: tensor(0, 3) } : { photo: tensor(0, 3), depth: tensor(3, 1) };
  const out = (await session.run(feed))[session.outputNames[0]];
  answer(out.data, out.dims.at(-1), out.dims.at(-2));
}));`;

async function standIn() {
  const server = http.createServer((request, reply) => {
    const name = new URL(request.url, "http://x").pathname;
    const packed = { "/": "page/index.html", "/photo/1": "page/mau.jpg", "/depth.onnx": "depth.onnx" }[name] ?? `page${name}`;
    const file = name.startsWith("/ort/") ? path.join(ORT, name.slice(5)) : path.join(PACKED, packed);
    if (name !== "/networks-stand-in.js" && !fs.existsSync(file)) return reply.writeHead(404).end();
    reply.setHeader("Cross-Origin-Opener-Policy", "same-origin"); // several threads need these two
    reply.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
    reply.setHeader("Content-Type", KINDS[path.extname(name === "/" ? file : name)] ?? "application/octet-stream");
    reply.end(name === "/networks-stand-in.js" ? NETWORKS : fs.readFileSync(file));
  });
  await new Promise((go) => server.listen(0, "127.0.0.1", go));
  const browser = await chromium.launch();
  const context = await browser.newContext({ viewport: { width: 412, height: 870 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true });
  const page = await context.newPage();
  await page.addInitScript(() => {
    if (window !== top) return;
    window.kept = []; // what the page saved
    window.orders = [];
    window.phone = {
      postMessage(message) {
        if (typeof message === "string") return void orders.push(JSON.parse(message));
        const size = new DataView(message).getUint32(0, true);
        const head = JSON.parse(new TextDecoder().decode(new Uint8Array(message, 4, size)));
        if (head.wallpaper) window.wall = { ...head, files: message.slice(4 + size) };
        else kept.push({ ...head, bytes: message.byteLength - 4 - size });
        if (!head.wallpaper) this.onmessage({ data: JSON.stringify({ saved: "content://media/1" }) }); // after a wallpaper Android shows its preview
      },
    };
    window.phoneNetworks = {
      postMessage(message) {
        this.worker ??= Object.assign(new Worker("/networks-stand-in.js", { type: "module" }), { onmessage: (event) => this.onmessage(event) });
        this.worker.postMessage(message);
      },
    };
  });
  return { page, address: `http://127.0.0.1:${server.address().port}/`, close: () => (server.close(), browser.close()) };
}

async function realPhone() {
  const [device] = await _android.devices();
  assert(device, "adb sees no phone");
  await device.shell("am start -W -n app.dosau/.MainActivity");
  const view = await device.webView({ pkg: "app.dosau" }, { timeout: 600000 });
  return { page: await view.page(), device, close: () => device.close() };
}

(async () => {
  fs.mkdirSync(folder, { recursive: true });
  const { page, address, device, close } = await (onPhone ? realPhone() : standIn());
  page.setDefaultTimeout(60000 * slow);
  const complaints = [];
  page.on("pageerror", (error) => complaints.push(String(error)));
  page.on("console", (message) => message.type() === "error" && !/api\/status/.test(message.location().url) && complaints.push(message.text()));
  process.on("exit", (code) => code && console.error("the page said:", complaints));
  let started = Date.now();
  const note = (...words) => (console.log(`${((Date.now() - started) / 1000).toFixed(1)} s`, ...words), (started = Date.now()));
  let shots = 0;
  const shot = async (name) => {
    const target = path.join(folder, `${String(++shots).padStart(2, "0")}-${name}.png`);
    if (device) fs.writeFileSync(target, await device.screenshot());
    else await page.screenshot({ path: target });
  };
  const wait = (time) => page.waitForTimeout(time * (onPhone ? 4 : 1));

  // Fingers
  const session = await page.context().newCDPSession(page);
  const touch = (type, ...points) => session.send("Input.dispatchTouchEvent", { type, touchPoints: points.map(([x, y], id) => ({ x, y, id })) });
  const at = async (selector, x = 0.5, y = 0.5) => {
    const box = await page.locator(selector).boundingBox();
    return [box.x + box.width * x, box.y + box.height * y];
  };
  const tapAt = async (spot) => {
    await touch("touchStart", spot);
    await page.waitForTimeout(60); // as short as fingers are
    await touch("touchEnd");
  };
  const tap = async (selector, x, y) => tapAt(await at(selector, x, y));
  const press = async (selector) => { // a button or a control, wherever the panel is scrolled
    await page.locator(selector).first().evaluate((one) => (one.closest("label") ?? one).scrollIntoView({ block: "center" }));
    await page.evaluate(() => new Promise((go) => requestAnimationFrame(() => requestAnimationFrame(go)))); // until the scrolled page is on screen
    const label = page.locator("label").filter({ has: page.locator(selector) });
    const target = (await label.count()) ? label.first() : page.locator(selector).first();
    const box = await target.boundingBox();
    await tapAt([box.x + box.width / 2, box.y + box.height / 2]);
  };
  const drag = async (selector, ...stops) => {
    const spots = [];
    for (const [x, y] of stops) spots.push(await at(selector, x, y));
    await touch("touchStart", spots[0]);
    for (let i = 1; i < spots.length; i++)
      for (let step = 1; step <= 4; step++) await touch("touchMove", [0, 1].map((side) => spots[i - 1][side] + ((spots[i][side] - spots[i - 1][side]) * step) / 4));
    await page.waitForTimeout(100); // resting at the end, or it would be a fling
    await touch("touchEnd");
  };
  const pinch = async (selector, from, to) => {
    const [x, y] = await at(selector), wide = (await page.locator(selector).boundingBox()).width;
    const pair = (share) => [[x - (share * wide) / 2, y], [x + (share * wide) / 2, y]];
    await touch("touchStart", pair(from)[0]);
    await touch("touchStart", ...pair(from));
    for (let step = 1; step <= 5; step++) await touch("touchMove", ...pair(from + ((to - from) * step) / 5));
    await touch("touchEnd");
  };

  const settled = async () => {
    await page.waitForFunction(() => document.getElementById("busy").hidden && !document.getElementById("figure").hidden);
    await wait(500);
  };
  const full = () => page.waitForSelector('#frame[data-draft="false"]');
  const value = (selector) => page.inputValue(selector).then(Number);
  const words = async (where) => {
    const text = await page.evaluate(() => document.body.innerText);
    const found = text.match(/chuột|Ctrl|run\.bat|Rê |Bấm vào|trình duyệt/i);
    assert(!found, `${where} speaks of "${found?.[0]}"`);
  };
  /** What is on screen at this element, as a short text that differs when the picture does. */
  const look = async (selector) => createHash("sha256").update(await page.screenshot({ clip: await page.locator(selector).boundingBox() })).digest("hex");

  if (!onPhone) await page.goto(address);
  await page.waitForSelector("#choose:not([disabled])");
  note("ready");
  await wait(500);
  await words("the start");
  await shot("mo-dau");

  await tap("#sample");
  await page.waitForFunction(() => document.getElementById("timing").textContent);
  await full();
  await settled();
  note("sample measured:", await page.textContent("#timing"));
  await words("Bản đồ");
  assert(!(await page.locator("#tab-room").isVisible()), "rooms work only on a computer");
  await shot("ban-do");

  // The depth under a finger, by a tap and while it moves; the number stays when the finger is gone
  const reading = async () => ((await page.locator("#reading").isVisible()) ? Number(await page.getAttribute("#reading", "data-value")) : null);
  await tap("#frame", 0.5, 0.9);
  const near = await reading();
  await drag("#frame", [0.5, 0.9], [0.95, 0.05]);
  const far = await reading();
  assert(near !== null && far !== null && near > far + 20, `near ${near}, far ${far}`);

  // The photo stays where it is while the controls scroll
  const top = (await page.locator("#frame").boundingBox()).y;
  await page.locator("#panel").evaluate((panel) => panel.scrollTo(0, panel.scrollHeight));
  await wait(200);
  assert.equal((await page.locator("#frame").boundingBox()).y, top);
  assert(await page.evaluate(() => document.scrollingElement.scrollHeight <= innerHeight + 1), "the page itself doesn't scroll");
  await shot("ban-do-cuon");

  const saves = {};
  const save = async (kind) => {
    const before = onPhone ? "" : await page.evaluate(() => kept.length);
    await page.evaluate(() => (document.getElementById("saved").hidden = true));
    await press(`[data-save="${kind}"]`);
    await page.waitForSelector("#saved:not([hidden])");
    if (!onPhone) {
      const { name, bytes } = await page.evaluate((i) => kept[i], before);
      assert(bytes > 10000, `${name} is too small`);
      saves[kind] = name;
    }
    note("saved", kind, saves[kind] ?? "");
  };
  await save("map");
  await shot("da-luu");
  await save("depth16");

  await press("#tab-focus");
  await page.waitForFunction(() => /xóa phông/.test(document.getElementById("picture").alt));
  await full();
  await settled();
  await words("Xóa phông");
  const sharp = await look("#picture");
  await tap("#picture", 0.9, 0.15);
  await wait(300);
  await settled();
  await full();
  assert(await page.locator("#aim").isVisible());
  assert.notEqual(await look("#picture"), sharp, "another place is in focus");
  note("refocused");
  await shot("xoa-phong");
  await save("focus");

  // Cutting out: what is under the finger stays, and the mark on the ruler says how far back
  await press("#tab-cutout");
  await page.waitForFunction(() => /tách nền/.test(document.getElementById("picture").alt));
  await full();
  await settled();
  await words("Tách nền");
  const cup = await look("#picture");
  await tap("#picture", 0.06, 0.9);
  await wait(300);
  await settled();
  await full();
  assert.notEqual(await look("#picture"), cup, "another thing is cut out");
  await tap("#picture", 0.45, 0.5);
  await wait(300);
  await settled();
  await full();
  await shot("tach-nen");
  await save("cutout");
  // A finger wipes a part away, and takes that back
  const whole = await look("#picture");
  await press('[name=hand][value="drop"]');
  await drag("#picture", [0.35, 0.4], [0.6, 0.6]);
  await wait(300);
  await settled();
  await full();
  await shot("co-ve");
  await press("#undo-mark");
  await settled();
  await full();
  assert(await page.isDisabled("#undo-mark"), "there was one stroke");
  await press('[name=hand][value="keep"]');
  await drag("#picture", [0.05, 0.1], [0.3, 0.1]);
  await wait(300);
  await settled();
  await full();
  await press('[name=hand][value="pick"]');
  await wait(300);
  assert.notEqual(await look("#picture"), whole, "what was painted stays when the brush is put away");
  await save("cutout");
  await tap("#picture", 0.45, 0.5);
  await wait(300);
  await settled();
  await press('[name=backdrop][value="colour"]');
  await wait(300);
  await shot("tach-nen-mau");
  await save("cutout");
  if (!onPhone) assert.equal(saves.cutout, "tach-ca-phe-doi-nen.jpg");
  note("cut out");

  await press("#tab-solid");
  await page.waitForSelector("#solid:not([hidden])");
  await settled();
  await words("Ảnh 3D");
  if (await page.isChecked("#sway")) await press("#sway");
  await drag("#solid", [0.5, 0.5], [0.05, 0.5]);
  await wait(1200);
  const left = await look("#solid");
  await shot("3d-trai");
  await drag("#solid", [0.5, 0.5], [0.95, 0.5]);
  await wait(1200);
  assert.notEqual(await look("#solid"), left, "a finger tilts the photo");
  await shot("3d-phai");
  await press("#lean");
  assert(!(await page.isChecked("#sway")) && (await page.isChecked("#lean")));
  if (!onPhone) { // on the emulator the sensor is moved by hand, see the README
    const middle = await look("#solid");
    await page.evaluate(async () => {
      for (let i = 1; i <= 12; i++) {
        dispatchEvent(Object.assign(new Event("devicemotion"), { rotationRate: { alpha: 0, beta: 40, gamma: 0 } }));
        await new Promise((go) => setTimeout(go, 30));
      }
    });
    await wait(1200);
    assert.notEqual(await look("#solid"), middle, "the photo follows the phone");
    // Where the face is, as the screen sees it, once the phone has turned about its own x or y axis: the face itself stays where it was.
    // `angle`: 90 is a phone lying on its left side, so the x axis points up and the y axis to the left.
    for (const [angle, alpha, beta, x, y] of [[0, 0, 40, -1, 0], [0, 40, 0, 0, 1], [90, 40, 0, -1, 0], [90, 0, 40, 0, -1], [180, 0, 40, 1, 0], [180, 40, 0, 0, -1], [270, 40, 0, 1, 0], [270, 0, 40, 0, 1]]) {
      await press("#sway");
      await press("#lean");
      const eye = await page.evaluate(async ([angle, alpha, beta]) => {
        Object.defineProperty(screen.orientation, "angle", { value: angle, configurable: true });
        let eye;
        const box = document.getElementById("solid").getBoundingClientRect();
        const see = ({ clientX, clientY }) => (eye = [(clientX - box.left) / box.width - 0.5, 0.5 - (clientY - box.top) / box.height]);
        document.getElementById("solid").addEventListener("pointermove", see);
        for (let i = 0; i < 5; i++) {
          dispatchEvent(Object.assign(new Event("devicemotion"), { rotationRate: { alpha, beta, gamma: 0 } }));
          await new Promise((go) => setTimeout(go, 20));
        }
        document.getElementById("solid").removeEventListener("pointermove", see);
        delete screen.orientation.angle;
        return eye;
      }, [angle, alpha, beta]);
      assert.deepEqual(eye.map((at) => (Math.abs(at) < 0.01 ? 0 : Math.sign(at))), [x, y], `turned ${angle}, about x ${alpha}, about y ${beta}: ${eye}`);
    }
  }
  await press("#sway");
  assert(!(await page.isChecked("#lean")));
  note("tilted");
  for (const kind of ["glasses", "pair"]) {
    await press(`[name=eyes][value=${kind}]`);
    await wait(600);
    await words(kind);
    await shot(`3d-${kind}`);
    await save("solid");
  }
  await press('[name=eyes][value=""]');
  await save("solid");
  await save("solid-video");
  /** The four pictures that the wallpaper draws from, as [width, height]. */
  const hang = async (name) => {
    await page.evaluate(() => (window.wall = null));
    await press("#wallpaper");
    await page.waitForFunction(() => window.wall);
    const { files, head } = await page.evaluate(async () => {
      const { files, ...head } = window.wall;
      return { head, files: [...new Uint8Array(files)] };
    });
    assert.equal(files.length, head.sizes.reduce((sum, size) => sum + size));
    fs.writeFileSync(path.join(folder, `${name}.json`), JSON.stringify(head));
    let from = 0;
    head.sizes.forEach((size, i) => fs.writeFileSync(path.join(folder, `${name}-${i}.${i % 2 ? "png" : "jpg"}`), Buffer.from(files.slice(from, (from += size)))));
    note("wallpaper", name);
    return page.evaluate(async () => {
      let at = 0;
      const pictures = window.wall.sizes.map((size) => new Blob([window.wall.files.slice(at, (at += size))]));
      return Promise.all(pictures.map((one) => createImageBitmap(one).then(({ width, height }) => [width, height])));
    });
  };
  if (!onPhone) {
    const [colours, depth, behind, farther] = await hang("hinh-nen");
    assert.deepEqual(colours, [600, 400]); // all that the sample has
    assert(Math.abs(depth[0] / depth[1] - 1.5) < 0.01 && Math.abs(behind[0] / behind[1] - 1.5) < 0.01, "all four show the same part");
    assert.deepEqual(behind, farther);
    await shot("hinh-nen");
  }

  await press("#tab-play");
  await page.waitForSelector("#play:not([hidden])");
  await settled();
  note("toys ready");
  // Moving the lamp hangs none; a tap does; two fingers push it back and hang none either
  await drag("#play", [0.3, 0.3], [0.7, 0.5], [0.4, 0.4]);
  assert(await page.locator("#lamps-off").isHidden(), "dragging hangs no lamp");
  const lamp = await value("[data-set=lampDepth]");
  await pinch("#play", 0.7, 0.2);
  const back = await value("[data-set=lampDepth]");
  assert(back < lamp - 15, `pinching pushes the lamp back (${lamp} to ${back})`);
  await pinch("#play", 0.2, 0.7);
  assert((await value("[data-set=lampDepth]")) > back + 15, "spreading brings it forward");
  assert(await page.locator("#lamps-off").isHidden(), "two fingers hang no lamp");
  await tap("#play", 0.25, 0.3);
  assert(await page.locator("#lamps-off").isVisible(), "a tap hangs a lamp");
  await words("Đèn");
  await drag("#play", [0.5, 0.5], [0.75, 0.35]);
  await wait(300);
  await shot("nghich-den");
  for (const [toy, use] of Object.entries({
    water: async () => {
      const before = await value("[data-set=level]");
      await drag("#play", [0.5, 0.9], [0.5, 0.6]);
      assert.notEqual(await value("[data-set=level]"), before, "the water follows the finger");
    },
    fog: () => tap("#play", 0.5, 0.75),
    sky: async () => {
      await drag("#play", [0.5, 0.5], [0.1, 0.5]);
      assert((await value("[data-set=wind]")) < -50, "a finger turns the wind");
    },
    words: async () => {
      const before = await value("[data-set=wordsDepth]");
      await drag("#play", [0.5, 0.4], [0.5, 0.3]);
      await pinch("#play", 0.3, 0.6);
      assert((await value("[data-set=wordsDepth]")) > Math.min(before + 5, 99), "spreading brings the words forward");
    },
    sonar: () => tap("#play", 0.3, 0.8),
  })) {
    await press("#toys-off");
    const empty = await look("#play");
    await press(`[data-toy=${toy}]`);
    await wait(200);
    await use();
    await wait(500);
    await words(toy);
    assert.notEqual(await look("#play"), empty, `${toy} shows`);
    await shot(`nghich-${toy}`);
    note("toy", toy);
  }
  await press("#lucky");
  await wait(500);
  await save("play");
  await save("play-video");

  // A photo from another app, or from the camera
  if (!onPhone) {
    await page.evaluate(() => phone.onmessage({ data: JSON.stringify({ photo: { url: "photo/1", name: "Ảnh chụp.heic", for: "file" } }) }));
    await page.waitForFunction(() => !document.getElementById("busy").hidden);
    await settled();
    await press("#tab-map");
    await settled();
    await save("map");
    assert.equal(saves.map, "Anh-chup-ban-do.png");
    await page.evaluate(() => (orders.length = 0));
    await tap("#open");
    await tap("#shoot-again");
    await press('[data-do="share"]');
    assert.deepEqual(await page.evaluate(() => orders), [{ do: "pick", for: "file" }, { do: "camera" }, { do: "share", uri: "content://media/1" }]);
    // A photo for the backdrop goes there, and the open photo stays
    await press("#tab-cutout");
    await settled();
    await page.evaluate(() => (orders.length = 0));
    await press('[name=backdrop][value="photo"]');
    assert.deepEqual(await page.evaluate(() => orders), [{ do: "pick", for: "backdrop-file" }]);
    await page.evaluate(() => phone.onmessage({ data: JSON.stringify({ photo: { url: "photo/1", name: "nen.jpg", for: "backdrop-file" } }) }));
    await page.waitForFunction(() => /url/.test(document.getElementById("frame").style.background));
    await shot("tach-nen-anh");
    await save("cutout");
    assert.equal(saves.cutout, "Anh-chup-doi-nen.jpg");
    await page.evaluate(() => phone.onmessage({ data: JSON.stringify({ problem: "Không đọc được" }) }));
    assert.equal(await page.textContent("#notice"), "Không đọc được");
    // On its side, and a small phone
    for (const [name, width, height] of [["ngang", 870, 390], ["nho", 360, 640], ["may-tinh-bang", 1280, 800]]) {
      await page.setViewportSize({ width, height });
      await wait(400);
      await shot(name);
      const frame = await page.locator("#frame").boundingBox(), panel = await page.locator("#panel").boundingBox();
      assert(frame.x >= 0 && frame.y >= 0 && frame.x + frame.width <= width && frame.y + frame.height <= height, `${name}: the photo is in view`);
      assert(panel.height > 150 && panel.x + panel.width <= width + 1 && panel.y + panel.height <= height + 1, `${name}: so are the controls`);
      assert(frame.width * frame.height > (width * height) / 9, `${name}: the photo is large enough`);
    }
    // A large photo becomes a wallpaper with more points than the tab shows, and a panorama is cut
    for (const [name, width, height, wanted] of [["lon", 3000, 2000, [2048, 1365]], ["rong", 4000, 800, [902, 410]]]) {
      await page.evaluate(async ({ width, height }) => {
        const photo = await createImageBitmap(await (await fetch("mau.jpg")).blob());
        const canvas = new OffscreenCanvas(width, height), pen = canvas.getContext("2d");
        pen.drawImage(photo, 0, 0, width, height);
        const url = URL.createObjectURL(await canvas.convertToBlob({ type: "image/jpeg" }));
        phone.onmessage({ data: JSON.stringify({ photo: { url, name: "Lớn.jpg", for: "file" } }) });
      }, { width, height });
      await page.waitForFunction(() => !document.getElementById("busy").hidden);
      await settled();
      await press("#tab-solid");
      await page.waitForSelector("#solid:not([hidden])");
      await settled();
      assert.deepEqual((await hang(`hinh-nen-${name}`))[0], wanted);
    }
    // Android ended the page and the app made it anew: the same photo, tab and depth come back, also for the sample
    await page.locator("#relief").evaluate((range) => ((range.value = 80), range.dispatchEvent(new Event("input")), range.dispatchEvent(new Event("change"))));
    for (const sample of [false, true]) {
      const place = { ...(await page.evaluate(() => orders.filter((one) => one.do === "place").at(-1).place)), sample };
      assert.deepEqual(place, { view: "solid", relief: "80", sample });
      await page.goto(address);
      await page.evaluate(([place, photo]) => {
        if (photo) phone.onmessage({ data: JSON.stringify({ photo }) });
        phone.onmessage({ data: JSON.stringify({ place }) });
      }, [place, !sample && { url: "photo/1", name: "Ảnh chụp.jpg", for: "file" }]);
      await page.waitForSelector("#solid:not([hidden])");
      await settled();
      assert.deepEqual(await page.evaluate(() => [document.body.dataset.view, document.getElementById("relief").value, document.getElementById("relief-value").textContent]), ["solid", "80", "80%"]);
      await page.locator("#relief").evaluate((range) => range.dispatchEvent(new Event("change")));
    }
    // The camera was open over the sample when Android ended the page: its photo stays, not the sample
    await page.goto(address);
    await page.evaluate(() => {
      phone.onmessage({ data: JSON.stringify({ place: { view: "map", relief: "50", sample: true } }) });
      phone.onmessage({ data: JSON.stringify({ photo: { url: "photo/1", name: "Ảnh chụp.jpg", for: "file" } }) });
      document.getElementById("sample").addEventListener("click", () => (window.sampled = true));
    });
    await page.waitForSelector("#picture:not([hidden])");
    await settled();
    assert(!(await page.evaluate(() => window.sampled)), "the sample doesn't cover a newer photo");
    note("came back");
  }
  assert.deepEqual(complaints, []);
  note("all fine");
  await close();
})().catch((error) => (console.error(error), process.exit(1)));
