// Uses the running app as a person would, in a real browser, and fails loudly if anything is off.
// node tests/browser_check.cjs <app address> <a photo> <folder for screenshots and saved files>
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const [address, photo, folder] = process.argv.slice(2);

(async () => {
  fs.mkdirSync(folder, { recursive: true });
  const browser = await chromium.launch();
  const context = await browser.newContext({ viewport: { width: 1366, height: 700 }, deviceScaleFactor: 2, acceptDownloads: true });
  context.setDefaultTimeout(90000);
  const page = await context.newPage();
  const complaints = [];
  page.on("pageerror", (error) => complaints.push(String(error)));
  // Refused files answer 400 in the local app, and the site without a server answers 404 to the page's question whether there is one.
  let forgotten = false; // while true, the app may answer 404 for a photo it no longer holds
  const expected = (message) => /status of (400|404)/.test(message.text()) && (forgotten || /\/api\/(photos\?|status$)/.test(message.location().url));
  page.on("console", (message) => message.type() === "error" && !expected(message) && complaints.push(message.text()));
  const shot = (name) => page.screenshot({ path: path.join(folder, `${name}.png`) });
  const underway = new Set(); // requests the page still waits for; its own blob: pictures don't always report their end
  page.on("request", (request) => request.url().startsWith("http") && underway.add(request));
  for (const end of ["requestfinished", "requestfailed"]) page.on(end, (request) => underway.delete(request));
  const settled = async () => {
    await page.waitForFunction(() => document.getElementById("busy").hidden && !document.getElementById("figure").hidden);
    while (underway.size) await page.waitForTimeout(100);
    await page.waitForTimeout(900);
  };
  /** The address of the picture on screen, once it is the full one and not the small one that comes first. */
  const source = async () => {
    await page.waitForSelector('#frame[data-draft="false"]');
    return page.getAttribute("#picture", "src");
  };
  /** Click the button that saves this. Returns where the file is. */
  const save = async (kind) => {
    const [file] = await Promise.all([page.waitForEvent("download"), page.click(`[data-save="${kind}"]`)]);
    const target = path.join(folder, file.suggestedFilename());
    await file.saveAs(target);
    assert(fs.statSync(target).size > 10000, `${target} is too small`);
    console.log("saved", file.suggestedFilename(), fs.statSync(target).size, "bytes");
    return target;
  };

  const local = (await fetch(new URL("api/status", address))).ok; // the app, not the site without a server
  await page.goto(address);
  await page.waitForSelector("#choose:not([disabled])", { timeout: 300000 });
  await page.waitForTimeout(300);
  await shot("1-mo-dau");

  await page.click("#sample");
  await settled();
  await shot("2-anh-mau");

  await page.setInputFiles("#file", photo);
  await settled();
  const box = await page.locator("#frame").boundingBox();
  const natural = await page.evaluate(() => [document.getElementById("picture").naturalWidth, document.getElementById("picture").naturalHeight]);
  assert(Math.abs(box.width / box.height - natural[0] / natural[1]) < 0.02, "the picture is stretched");
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.8);
  const near = Number(await page.getAttribute("#reading", "data-value"));
  assert(near >= 0 && near <= 100);
  await shot("3-ban-do");
  console.log("timing:", await page.textContent("#timing"));
  console.log("machine:", await page.textContent("#machine"));

  let before = await source();
  await page.click("text=Nhiệt");
  await page.waitForFunction((old) => document.getElementById("picture").src !== old, before);
  await save("map");
  await save("depth16");

  before = await source();
  await page.focus("#original");
  await page.keyboard.down("Enter");
  await page.waitForFunction((old) => document.getElementById("picture").src !== old, before);
  await page.waitForTimeout(300);
  await shot("3b-anh-goc");
  await page.keyboard.up("Enter");
  await page.waitForFunction((old) => document.getElementById("picture").src === old, before);

  // Every control shows at once that it is being pressed, and that the mouse is over it.
  const look = (target) => target.evaluate((one) => ["backgroundColor", "transform"].map((what) => getComputedStyle(one)[what]).join());
  const changed = async (target, from) => { // the computer may be busy with a picture
    for (let i = 0; i < 40 && from.includes(await look(target)); i++) await page.waitForTimeout(50);
    const now = await look(target);
    return !from.includes(now) && now;
  };
  for (const [view, controls] of Object.entries({
    map: ["#open", "#tab-map", "label:has([value=xam])", '[data-save="map"]', '[data-save="depth16"]', "#original", "label:has([value=ky])"],
    focus: ["#tab-focus", '[data-save="focus"]'],
    solid: ['[data-save="solid"]', '[data-save="solid-video"]'],
    play: ['[data-toy="lamp"]', '[data-toy="fog"]', "label:has([value=hong])", "#lucky", "#toys-off", '[data-save="play"]', '[data-save="play-video"]'],
  })) {
    await page.click(`#tab-${view}`);
    for (const name of controls) {
      const target = page.locator(name).first(), spot = await target.evaluate((one) => (one.scrollIntoView({ block: "nearest" }), one.getBoundingClientRect().toJSON()));
      const middle = [spot.x + spot.width / 2, spot.y + spot.height / 2];
      await page.mouse.move(3, 300);
      await page.waitForTimeout(200);
      const usual = await look(target);
      await page.mouse.move(...middle);
      assert(await changed(target, [usual]), `${name} shows that the mouse is over it`);
      await page.waitForTimeout(200); // the change is a soft one
      const pointed = await look(target);
      await page.mouse.down();
      assert(await changed(target, [usual, pointed]), `${name} shows that it is pressed`);
      await page.mouse.move(3, 300); // let go beside it: that is no click, except on a tab, which opens when it is pressed
      await page.mouse.up();
    }
  }
  assert.equal(await page.getAttribute('[data-toy="fog"]', "aria-pressed"), "false");
  console.log("pressed controls show it: OK");

  // A small picture comes first and then the full one. What was already drawn is back at once, without asking for it again.
  await page.click("#tab-map");
  before = await source();
  const sizes = [];
  const measured = () => page.evaluate(() => document.getElementById("picture").decode().then(() => document.getElementById("picture").naturalWidth, () => 0));
  await page.fill("#contours", "35");
  await page.waitForSelector('#frame[data-draft="true"]');
  sizes.push(await measured());
  await source();
  sizes.push(await measured());
  assert(sizes[0] && sizes[0] < sizes[1], `the small picture comes first (${sizes})`);
  await settled();
  let asked = 0;
  const count = (request) => /\/api\//.test(request.url()) && asked++;
  page.on("request", count);
  await page.fill("#contours", "20");
  await page.waitForTimeout(100);
  assert.equal(await page.getAttribute("#frame", "data-draft"), "false");
  assert(asked === 0 && (await measured()) === sizes[1], "a picture that was drawn before is kept");
  page.off("request", count);
  // Work that takes long says so on the photo.
  if (local) {
    await page.route("**/focus?**", async (route) => (await page.waitForTimeout(800), route.continue()));
    await page.click("#tab-focus");
    await page.fill("#strength", "40");
    await page.waitForSelector("#busy:not([hidden])");
    assert.equal(await page.textContent("#busy"), "Đang xóa phông…");
    await source();
    await page.waitForSelector("#busy", { state: "hidden" });
    await page.unroute("**/focus?**");
    await page.fill("#strength", "50");
    await page.click("#tab-map");
  }
  before = await source();
  console.log("small picture first, kept pictures, long work: OK");

  await page.click("#tab-focus");
  await page.waitForFunction((old) => document.getElementById("picture").src !== old, before);
  before = await source();
  await page.mouse.click(box.x + box.width * 0.35, box.y + box.height * 0.45);
  await page.waitForFunction((old) => document.getElementById("picture").src !== old, before);
  await page.waitForTimeout(300);
  await shot("4-xoa-phong");
  before = await source();
  await page.focus("#handle");
  await page.keyboard.press("PageDown");
  await page.waitForFunction((old) => document.getElementById("picture").src !== old, before);
  await save("focus");

  await page.click("#tab-solid");
  await page.waitForTimeout(1500);
  await page.uncheck("#sway");
  const solid = await page.locator("#solid").boundingBox();
  await page.mouse.move(solid.x + 5, solid.y + solid.height / 2);
  await page.waitForTimeout(1500);
  await shot("5-3d-trai");
  await save("solid");
  await page.mouse.move(solid.x + solid.width - 5, solid.y + solid.height / 2);
  await page.waitForTimeout(1500);
  await shot("6-3d-phai");

  const film = await save("solid-video");
  // It ends where it begins, wherever the eye was before; and then the eye is back there.
  const frames = await page.evaluate(async (address) => {
    const video = Object.assign(document.createElement("video"), { src: address, muted: true });
    await new Promise((done, fail) => ((video.onloadeddata = done), (video.onerror = () => fail(new Error("the video doesn't open")))));
    const go = (time) => new Promise((done) => ((video.onseeked = done), (video.currentTime = time)));
    await go(1e6); // to the end, which also shows how long it is
    const length = video.currentTime, pen = new OffscreenCanvas(96, 64).getContext("2d");
    const pictures = [];
    for (const time of [0, length / 2, length - 0.01]) {
      await go(time);
      pen.drawImage(video, 0, 0, 96, 64);
      pictures.push(pen.getImageData(0, 0, 96, 64).data);
    }
    const apart = (a, b) => a.reduce((sum, value, i) => sum + Math.abs(value - b[i]), 0) / a.length;
    return { length, halfway: apart(pictures[0], pictures[1]), end: apart(pictures[0], pictures[2]) };
  }, `data:video/${path.extname(film).slice(1)};base64,${fs.readFileSync(film).toString("base64")}`);
  assert(frames.length > 3 && frames.end < frames.halfway / 2, `the 3D video can be played in a loop ${JSON.stringify(frames)}`);
  await page.waitForTimeout(1500);
  await shot("6a-3d-sau-video");

  // Toys. With all of them off the photo shows unchanged; each one changes it, and so does moving it.
  /** How much the canvas differs from `other`, another shot of it or the address of a picture, per colour value of 0 to 255. */
  const shown = async () => `data:image/png;base64,${(await page.locator("#play").screenshot()).toString("base64")}`;
  const change = (one, other) =>
    page.evaluate(async (addresses) => {
      const [a, b] = await Promise.all(addresses.map(async (address) => {
        const image = new Image();
        image.src = address;
        await image.decode();
        const pen = Object.assign(document.createElement("canvas"), { width: 96, height: 96 }).getContext("2d");
        pen.drawImage(image, 0, 0, 96, 96);
        return pen.getImageData(0, 0, 96, 96).data;
      }));
      return a.reduce((sum, value, i) => sum + Math.abs(value - b[i]), 0) / a.length;
    }, [one, other]);
  await page.click("#tab-play");
  await page.waitForSelector("#play:not([hidden])");
  await page.waitForTimeout(1500);
  await shot("6b-nghich");
  await page.click("#toys-off");
  await page.waitForTimeout(800);
  const plain = await shown();
  const original = `data:image/jpeg;base64,${fs.readFileSync(photo).toString("base64")}`;
  assert((await change(plain, original)) < 8, "without toys it is the photo");
  const toy = await page.locator("#play").boundingBox();
  const at = (x, y) => [toy.x + toy.width * x, toy.y + toy.height * y];
  for (const name of ["lamp", "water", "fog", "sky", "words", "sonar"]) {
    await page.click(`[data-toy="${name}"]`);
    assert(await page.isVisible(`[data-options="${name}"]`));
    await page.mouse.move(...at(0.3, 0.6));
    await page.waitForTimeout(700);
    const before = await shown();
    const changed = await change(before, plain);
    assert(changed > 0.8, `${name} shows (${changed})`);
    await page.mouse.move(...at(0.35, 0.65));
    await page.mouse.down();
    await page.mouse.move(...at(0.7, 0.4), { steps: 4 });
    await page.mouse.up();
    await page.mouse.wheel(0, -400);
    await page.focus("#play");
    for (const key of ["ArrowLeft", "ArrowUp", "PageDown", "Enter"]) await page.keyboard.press(key);
    await page.waitForTimeout(700);
    const moved = await change(await shown(), before);
    assert(moved > 0.3, `${name} answers to the mouse and the keys (${moved})`);
    console.log(`${name}: ${changed.toFixed(1)} when switched on, ${moved.toFixed(1)} when moved`);
    await page.click(`[data-toy="${name}"]`);
    assert.equal(await page.getAttribute(`[data-toy="${name}"]`, "aria-pressed"), "false");
  }
  // What the mouse, the wheel and the keys do to each toy's own numbers, with the lamp on as well, as it is when the tab opens.
  const number = (name) => page.$eval(`[data-set="${name}"]`, (input) => Number(input.value));
  const answers = async (name, what, act) => {
    const before = await number(name);
    await act();
    await page.waitForTimeout(100);
    const after = await number(name);
    assert.notEqual(after, before, `${name} answers to ${what}`);
    return after - before;
  };
  const press = async (key, times = 1) => {
    await page.focus("#play");
    for (let i = 0; i < times; i++) await page.keyboard.press(key);
  };
  const still = () => page.waitForTimeout(1200); // a picture at rest is drawn once more, at its full size
  await page.click("#toys-off"); // also takes down the lamps that hang
  await page.click('[data-toy="lamp"]');
  await page.mouse.move(...at(0.3, 0.3));
  await still();
  let earlier = await shown();
  await press("ArrowRight", 10);
  await still();
  assert((await change(await shown(), earlier)) > 0.5, "the arrow keys move the lamp");
  assert(await page.isHidden("#lamps-off"));
  await press("Enter");
  assert(await page.isVisible("#lamps-off"), "Enter hangs a lamp");
  assert((await answers("lampDepth", "Page Down", () => press("PageDown"))) < 0);
  for (const [name, spot, amount] of [["water", "level", "level"], ["fog", "fogStart", "fogStart"]]) {
    await page.click(`[data-toy="${name}"]`);
    await page.mouse.click(...at(0.5, 0.95));
    await answers(spot, "a click", () => page.mouse.click(...at(0.5, 0.1)));
    await press("ArrowDown", 26);
    assert(await page.isVisible("#toy-aim"), "a mark shows where Enter clicks");
    await answers(spot, "Enter", () => press("Enter"));
    await page.mouse.move(...at(0.5, 0.5));
    assert(await page.isHidden("#toy-aim"));
    await page.fill(`[data-set="${amount}"]`, "50"); // away from the ends
    assert.equal(await answers(amount, "the wheel", () => page.mouse.wheel(0, 100)), -4);
    assert.equal(await answers(amount, "Page Up", () => press("PageUp")), 4);
  }
  // The two kinds of water look different; before the lens it reaches exactly where the click was, whatever the photo shows.
  await page.click("#toys-off");
  await page.click('[data-toy="water"]');
  await page.check("[name=water][value=lens]");
  await page.mouse.click(...at(0.5, 0.4));
  assert(Math.abs((await number("level")) - 60) <= 1, "water before the lens rises to the click");
  await page.waitForTimeout(700);
  const lens = await shown();
  // It is right before the camera, so with the whole picture under water there is no fog, snow or rain to see.
  await page.fill("[data-set=level]", "100");
  await page.waitForTimeout(700);
  const under = await shown();
  await page.waitForTimeout(700);
  const swell = await change(await shown(), under); // the water itself moves too
  for (const [toy, amount, kind] of [["fog", "fog"], ["sky", "amount", "snow"], ["sky", "amount", "rain"]]) {
    await page.click(`[data-toy="${toy}"]`);
    if (kind) await page.check(`[name=sky][value=${kind}]`);
    const usual = await number(amount);
    await page.fill(`[data-set=${amount}]`, "100");
    await page.waitForTimeout(700);
    const seen = await change(await shown(), under);
    console.log(`${kind ?? toy} behind the water: ${seen.toFixed(1)}, the water alone: ${swell.toFixed(1)}`);
    assert(seen < 2 * swell + 2, `${kind ?? toy} is not drawn over the water (${seen})`);
    await page.fill(`[data-set=${amount}]`, String(usual));
    await page.click(`[data-toy="${toy}"]`);
  }
  // Snow lies right down to the wavy edge of that water and not under it. Drawn here on a bare field, where it lies everywhere.
  const [bare, sunk] = await page.evaluate(async () => {
    const { Play } = await import(new URL("play.js", document.baseURI));
    const width = 320, height = 240, field = new OffscreenCanvas(width, height), pen = field.getContext("2d", { willReadFrequently: true });
    pen.fillStyle = "#555";
    pen.fillRect(0, 0, width, height);
    const canvas = Object.assign(document.createElement("canvas"), { width, height }), play = new Play(canvas);
    const data = Float32Array.from({ length: width * height }, (_, i) => (0.9 * (Math.floor(i / width) + 0.5)) / height);
    play.load(field, { width, height, data, beyond: 0.05 }, [0, 0.9, 0]);
    const draw = (time, things) => {
      play.draw(time, { snow: 1e-4, ...things });
      pen.drawImage(canvas, 0, 0);
      return pen.getImageData(0, 0, width, height).data;
    };
    const water = { lens: 1, level: 0.5 }, off = (a, b, i) => Math.abs(a[i * 4] - b[i * 4]);
    let bare = 0, sunk = 0;
    for (const time of [0, 1.1, 2.3, 3.7, 5.2, 6.4, 8.1, 9.5]) {
      const dry = draw(time, {}), wet = draw(time, water), snowy = draw(time, { settled: 1 }), both = draw(time, { ...water, settled: 1 });
      for (let x = 0; x < width; x++) {
        let edge = 0; // the first row with water in it
        while (off(dry, wet, edge * width + x) < 3) edge++;
        for (let y = 0; y < edge - 2; y++) bare += off(snowy, both, y * width + x) > 10;
        for (let y = edge + 6; y < height; y++) sunk += both[(y * width + x) * 4] > 120; // no water is that light
      }
    }
    return [bare, sunk];
  });
  assert.equal(bare, 0, "snow reaches the edge of the water before the lens");
  assert.equal(sunk, 0, "no snow lies under that water");
  await page.click('[data-toy="water"]'); // still on: this only brings its controls back
  if (await page.isEnabled("[name=water][value=ground]")) {
    await page.check("[name=water][value=ground]");
    await page.mouse.click(...at(0.5, 0.9));
    await page.waitForTimeout(700);
    assert((await change(await shown(), lens)) > 1, "water from the ground looks different");
  } else assert((await page.textContent("#toy-hint")).includes("không thấy rõ mặt đất"));
  await page.click('[data-toy="water"]');
  // What has fallen stays where it is level.
  await page.click('[data-toy="sky"]');
  for (const kind of ["snow", "rain"]) {
    await page.check(`[name=sky][value=${kind}]`);
    await page.fill("[data-set=settled]", "0");
    await page.waitForTimeout(700);
    const bare = await shown();
    await page.fill("[data-set=settled]", "100");
    await page.waitForTimeout(700);
    const covered = await change(await shown(), bare);
    assert(covered > 1.5, `${kind} settles (${covered})`);
    console.log(`${kind} settled: ${covered.toFixed(1)}`);
  }
  await page.click("#toys-off");
  await page.click('[data-toy="sky"]');
  await page.mouse.move(...at(0.5, 0.5));
  await page.mouse.down();
  await answers("wind", "a drag", () => page.mouse.move(...at(0.9, 0.5), { steps: 3 }));
  await page.mouse.up();
  assert((await answers("wind", "the arrow keys", () => press("ArrowLeft", 3))) < 0);
  assert((await answers("amount", "the arrow keys", () => press("ArrowUp"))) > 0);
  // A touchpad sends many small steps: together they count as much as one notch of a mouse wheel.
  const before10 = await number("amount");
  for (let i = 0; i < 10; i++) await page.mouse.wheel(0, 10);
  await page.waitForTimeout(300);
  assert.equal(await number("amount"), before10 - 4);
  await page.click("#toys-off");
  await page.click('[data-toy="words"]');
  await still();
  earlier = await shown();
  await press("ArrowDown", 5);
  await still();
  assert((await change(await shown(), earlier)) > 0.3, "the arrow keys move the words");
  await page.mouse.move(...at(0.5, 0.5));
  assert((await answers("wordsDepth", "the wheel", () => page.mouse.wheel(0, -100))) > 0);
  await page.click("#toys-off");
  await page.click('[data-toy="sonar"]');
  await page.uncheck("#echo");
  await page.waitForTimeout(3500); // the last wave has gone
  await press("ArrowUp", 2);
  await still();
  earlier = await shown();
  await press("Enter");
  await page.waitForTimeout(500);
  assert((await change(await shown(), earlier)) > 0.3, "Enter sends a wave");
  await page.check("#echo");
  await page.click("#toys-off");
  // With everything off, nothing on the picture turns a control the person can't see.
  const all = () => page.$$eval("[data-set]", (inputs) => inputs.map((input) => input.value).join());
  const numbers = await all();
  await page.mouse.click(...at(0.2, 0.2));
  await press("PageUp");
  await press("Enter");
  assert.equal(await all(), numbers);
  console.log("mouse, wheel and keys: OK");

  // The same photo measured at another detail: the scene stays. Another photo: it is cleared.
  await page.click('[data-toy="lamp"]');
  await page.mouse.click(...at(0.3, 0.3));
  await page.click('[data-toy="fog"]');
  await page.mouse.click(...at(0.6, 0.6));
  const scene = await all();
  await page.click(".details >> text=Nhanh");
  await settled();
  await page.waitForFunction(() => document.getElementById("frame").dataset.detail === "nhanh");
  await page.waitForTimeout(1500);
  assert.equal(await all(), scene);
  assert(await page.isVisible('[data-toy="lamp"][aria-pressed="true"]'));
  await page.click('[data-toy="lamp"]');
  assert(await page.isVisible("#lamps-off"), "the lamp still hangs");
  await page.click(".details >> text=Vừa");
  await settled();
  // A photo of an odd size is saved at exactly that size, and one too narrow for a video says so.
  const drawn = async (width, height) => {
    const picture = await page.evaluate(([width, height]) => {
      const canvas = Object.assign(document.createElement("canvas"), { width, height }), pen = canvas.getContext("2d");
      for (let i = 0; i < 300; i++) {
        pen.fillStyle = `hsl(${i * 37} 60% ${20 + (i % 6) * 12}%)`;
        pen.fillRect((i * 61) % width, (i * 97) % height, width / 5, height / 5);
      }
      return canvas.toDataURL("image/png");
    }, [width, height]);
    await page.setInputFiles("#file", { name: "ve.png", mimeType: "image/png", buffer: Buffer.from(picture.split(",")[1], "base64") });
    await settled();
    await page.waitForSelector("#play:not([hidden])");
    await page.waitForTimeout(1000);
  };
  await drawn(303, 201);
  assert(await page.isHidden("#lamps-off"), "another photo starts without the lamps");
  const png = fs.readFileSync(await save("play"));
  assert.deepEqual([png.readUInt32BE(16), png.readUInt32BE(20)], [303, 201]);
  // Someone who turns the wheel notch by notch is not a slow computer: the picture stays as fine as it is at rest.
  await page.click("#toys-off");
  await page.click('[data-toy="words"]');
  await drawn(240, 160);
  await page.mouse.move(...at(0.5, 0.5));
  const wide = () => page.$eval("#play", (canvas) => canvas.width);
  const fine = await wide();
  for (let i = 0; i < 15; i++) {
    await page.mouse.wheel(0, i % 2 ? 100 : -100);
    await page.waitForTimeout(150);
    assert.equal(await wide(), fine, `notch ${i + 1}`);
  }
  // The graphics chip can go away, as after sleep: nothing empty is saved, and everything comes back.
  for (const tab of ["play", "solid"]) {
    await page.click(`#tab-${tab}`);
    await page.waitForSelector(`#${tab}:not([hidden])`);
    await page.waitForTimeout(1000);
    await page.evaluate((id) => (window.chip = document.getElementById(id).getContext("webgl2").getExtension("WEBGL_lose_context")).loseContext(), tab);
    await page.waitForTimeout(300);
    await page.click(`[data-save="${tab}"]`);
    await page.waitForSelector("#notice:not([hidden])");
    await page.evaluate(() => ((document.getElementById("notice").hidden = true), window.chip.restoreContext()));
    await page.waitForTimeout(2000);
    await save(tab);
  }
  console.log("scene, odd size, lost graphics: OK");
  await page.click("#tab-play");
  await page.setInputFiles("#file", photo);
  await settled();
  await page.waitForSelector("#play:not([hidden])");
  await page.waitForTimeout(1000);

  await page.click("#lucky");
  assert((await page.locator('[data-toy][aria-pressed="true"]').count()) >= 2);
  await page.waitForTimeout(700);
  await shot("6c-boc-tham");
  await save("play");
  await save("play-video");
  assert((await change(await shown(), plain)) > 0.8, "the toys stay after saving");
  // Going elsewhere while a video is made stops it, says so, and leaves the buttons working.
  for (const [tab, kind] of [["play", "play-video"], ["solid", "solid-video"]]) {
    await page.click(`#tab-${tab}`);
    await page.waitForSelector(`#${tab}:not([hidden])`);
    // Leave the moment it starts: on a slow computer a click sent from here may come after the end of the video.
    const locked = await page.evaluate(([tab, kind]) => new Promise((done) => {
      const button = document.querySelector(`[data-save="${kind}"]`);
      new MutationObserver((_, watch) => {
        if (!button.textContent.startsWith("Đang quay")) return;
        watch.disconnect();
        done(document.querySelector(`[data-save="${tab}"]`).disabled);
        document.getElementById("tab-map").click();
      }).observe(button, { childList: true, characterData: true, subtree: true });
      button.click();
    }), [tab, kind]);
    assert(locked, "no picture is saved from a canvas that is being filmed");
    await page.waitForSelector("#notice:not([hidden])");
    assert((await page.textContent("#notice")).includes("dừng quay"));
    assert(await page.isEnabled(`[data-save="${kind}"]`));
    await page.evaluate(() => (document.getElementById("notice").hidden = true));
  }
  // Quickly to other tabs, another photo and back: the toys are in the photo that is open.
  for (const tab of ["map", "play", "solid", "play", "focus"]) await page.click(`#tab-${tab}`);
  await page.setInputFiles("#file", path.join(__dirname, "../do_sau/static/mau.jpg"));
  await page.click("#tab-play");
  await settled();
  await page.waitForSelector("#play:not([hidden])");
  await page.click("#toys-off");
  await page.waitForTimeout(1500);
  const sample = `data:image/jpeg;base64,${fs.readFileSync(path.join(__dirname, "../do_sau/static/mau.jpg")).toString("base64")}`;
  assert((await change(await shown(), sample)) < 8, "the toys are in the new photo");
  await page.setInputFiles("#file", photo);
  await settled();

  await page.click("#tab-map");
  await page.click("text=Kỹ");
  await settled();
  console.log("timing, most detail:", await page.textContent("#timing"));

  // Impatient use: several details in a row, a change while a photo is being measured, a bad file on top of a good one.
  const chosen = async (value) => {
    await settled();
    assert.equal(await page.getAttribute("#frame", "data-detail"), value, "the picture matches the chosen detail");
    assert(await page.isChecked(`[name=detail][value=${value}]`));
    assert(await page.isHidden("#notice"), await page.textContent("#notice"));
  };
  for (const label of ["Vừa", "Nhanh", "Kỹ", "Nhanh"]) {
    await page.click(`.details >> text=${label}`);
    await page.waitForTimeout(150);
  }
  await chosen("nhanh");
  await page.setInputFiles("#file", photo);
  await page.waitForSelector("#busy:not([hidden])");
  await page.click(".details >> text=Vừa");
  await chosen("vua");
  before = await source();
  await page.click("text=Xám");
  await page.waitForFunction((old) => document.getElementById("picture").src !== old, before);
  await page.setInputFiles("#file", photo);
  await page.waitForTimeout(100);
  await page.setInputFiles("#file", { name: "ghi-chu.txt", mimeType: "image/jpeg", buffer: Buffer.from("xin chào") });
  await page.waitForSelector("#notice:not([hidden])");
  await page.evaluate(() => (document.getElementById("notice").hidden = true));
  await chosen("vua");
  await save("map");
  // Two photos and a bad file in one go: the last good one is what stays.
  await page.setInputFiles("#file", photo);
  await page.setInputFiles("#file", path.join(__dirname, "../do_sau/static/mau.jpg"));
  await page.setInputFiles("#file", { name: "ghi-chu.txt", mimeType: "image/jpeg", buffer: Buffer.from("xin chào") });
  await page.waitForSelector("#notice:not([hidden])");
  await page.evaluate(() => (document.getElementById("notice").hidden = true));
  await chosen("vua");
  const [last] = await Promise.all([page.waitForEvent("download"), page.click('[data-save="map"]')]);
  assert.equal(last.suggestedFilename(), "mau-ban-do.png");
  await page.setInputFiles("#file", photo);
  await chosen("vua");
  // Straight to 3D while a large save is still being drawn: the save finishes, and the relief is this photo's.
  await page.click("#tab-focus");
  await page.waitForTimeout(100);
  const blurred = page.waitForEvent("download");
  await page.click('[data-save="focus"]'); // one after the other: two clicks at once share one mouse, and one gets lost
  await page.click("#tab-solid");
  assert((await blurred).suggestedFilename().endsWith("xoa-phong.jpg"));
  await page.waitForSelector("#solid:not([hidden])");
  await save("solid");
  await page.click("#tab-map");
  await settled();
  console.log("impatient use: OK");

  for (const [name, bytes] of [["trong.jpg", Buffer.alloc(0)], ["ghi-chu.txt", Buffer.from("xin chào")], ["cut.jpg", fs.readFileSync(photo).subarray(0, 20000)]]) {
    await page.setInputFiles("#file", { name, mimeType: "image/jpeg", buffer: bytes });
    await page.waitForSelector("#notice:not([hidden])");
    console.log(`${name}:`, await page.textContent("#notice"));
    await page.waitForTimeout(400);
    if (name === "cut.jpg") await shot("7-anh-hong");
    await page.evaluate(() => (document.getElementById("notice").hidden = true));
  }
  if (local) {
    await page.setInputFiles("#file", path.join(__dirname, "iphone.heic"));
    await settled();
    const [wide, tall] = await page.evaluate(() => [document.getElementById("picture").naturalWidth, document.getElementById("picture").naturalHeight]);
    assert(Math.abs(wide / tall - 1.5) < 0.02 && (await page.isHidden("#notice")), "an iPhone photo opens");
    // The app holds a few photos only. When others have pushed this one out, the page hands it over again by itself.
    for (let i = 0; i < 5; i++) assert.equal((await fetch(new URL("api/photos?detail=nhanh", address), { method: "POST", body: fs.readFileSync(photo) })).status, 200);
    before = await source();
    forgotten = true;
    await page.click("text=Hải đồ");
    await page.waitForFunction((old) => document.getElementById("picture").src !== old, before);
    assert(await page.isHidden("#notice"));
    await settled();
    forgotten = false;
    console.log("HEIC and a forgotten photo: OK");
    // A photo is being measured, a good one and a broken one wait, and more broken ones arrive while that one is being refused.
    const held = [];
    let hold = true;
    const broken = (name) => ({ name, mimeType: "image/jpeg", buffer: Buffer.from("xin chào") });
    const waiting = async (count) => {
      for (let i = 0; held.length < count; i++, await page.waitForTimeout(100)) assert(i < 600, `the page sent ${held.length} files, not ${count}`);
    };
    await page.route("**/api/photos?**", async (route) => {
      if (hold) await new Promise((go) => held.push(go));
      await route.continue();
    });
    await page.setInputFiles("#file", photo);
    await waiting(1);
    await page.setInputFiles("#file", path.join(__dirname, "../do_sau/static/mau.jpg"));
    await page.setInputFiles("#file", broken("mot.jpg"));
    held[0]();
    await waiting(2);
    for (const name of ["hai.jpg", "ba.jpg"]) await page.setInputFiles("#file", broken(name));
    hold = false;
    held[1]();
    await settled();
    await page.unroute("**/api/photos?**");
    const [kept] = await Promise.all([page.waitForEvent("download"), page.click('[data-save="map"]')]);
    assert.equal(kept.suggestedFilename(), "mau-ban-do.png", "the good photo gets its turn after three broken ones");
    await page.evaluate(() => (document.getElementById("notice").hidden = true));
    console.log("a good photo behind three broken ones: OK");
  }
  await page.setInputFiles("#file", photo);
  await settled();
  assert(await page.isVisible("#picture"), "a good photo still opens after bad ones");

  if (local) {
    // A tab that couldn't be loaded says so, and pressing it again tries again.
    const other = await context.newPage();
    await other.goto(address);
    await other.waitForSelector("#choose:not([disabled])");
    let refuse = true;
    await other.route(/\/api\/photos\/[^/]+\/(relief|deep|focus)\?/, (route) => (refuse ? route.fulfill({ status: 500, body: "{}" }) : route.continue()));
    await other.click("#sample");
    await other.waitForSelector('#frame[data-draft="false"]');
    const shows = { focus: () => document.getElementById("picture").alt === "Ảnh đã xóa phông", solid: () => !document.getElementById("solid").hidden, play: () => !document.getElementById("play").hidden };
    for (const [view, shown] of Object.entries(shows)) {
      refuse = true;
      await other.click(`#tab-${view}`);
      await other.waitForSelector("#notice:not([hidden])");
      await other.evaluate(() => (document.getElementById("notice").hidden = true));
      refuse = false;
      await other.click(`#tab-${view}`);
      await other.waitForFunction(shown, null, { timeout: 10000 });
    }
    // The relief is drawn at its full size soon after it has come to rest, also on a slow computer.
    await other.click("#tab-solid");
    await other.waitForTimeout(2000);
    await other.uncheck("#sway");
    await other.waitForTimeout(3000);
    assert(await other.evaluate(() => { const { width, clientWidth } = document.getElementById("solid"); return width === clientWidth * devicePixelRatio; }), "the relief at rest has its full size");
    await other.close();
    // A graphics driver that refuses a drawing program: that is said, and the picture stays.
    const third = await context.newPage();
    await third.route("**/play.js", async (route) => {
      const reply = await route.fetch();
      await route.fulfill({ response: reply, body: (await reply.text()).replace("vec3 colour = seen(", "vec3 colour = unknown + seen(") });
    });
    await third.goto(address);
    await third.waitForSelector("#choose:not([disabled])");
    await third.click("#sample");
    await third.waitForSelector('#frame[data-draft="false"]');
    await third.click("#tab-play");
    await third.waitForSelector("#notice:not([hidden])");
    assert((await third.textContent("#notice")).includes("không mở được phần Nghịch"));
    assert(await third.isVisible("#picture"));
    await third.close();
    console.log("a tab that failed, relief at rest, refused graphics: OK");
  }

  if (!local) {
    // The site fetches the edge network by itself. When the answer never comes, that has to be said, and the rest must go on.
    const other = await context.newPage();
    let answer = false;
    await other.route("**/mep.onnx", (route) => answer && route.continue());
    await other.goto(address);
    await other.waitForSelector("#choose:not([disabled])", { timeout: 300000 });
    const shown = (view) => other.waitForFunction((name) => document.body.dataset.view === name && document.getElementById("busy").hidden && !document.getElementById("figure").hidden, view);
    await other.click("#sample");
    await shown("map");
    await other.click("#tab-focus");
    await other.waitForSelector("#notice:not([hidden])");
    const said = await other.textContent("#notice");
    assert(said.includes("phần tìm mép"), said);
    await other.click("#tab-map");
    await shown("map");
    const before = await other.getAttribute("#picture", "src");
    await other.click('label:has([name="palette"][value="xam"])');
    await other.waitForFunction((src) => document.getElementById("picture").src !== src, before);
    answer = true;
    await other.click("#tab-focus");
    await shown("focus");
    await other.waitForFunction(() => document.getElementById("notice").hidden);
    await other.close();
    console.log("the edge network doesn't answer: OK");
  }

  await page.setViewportSize({ width: 420, height: 900 });
  await page.waitForTimeout(500);
  await shot("8-cua-so-hep");
  await page.click("#tab-play");
  await page.waitForSelector("#play:not([hidden])");
  await page.waitForTimeout(800);
  await shot("9-nghich-hep");
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  assert(overflow <= 0, `the page is ${overflow}px too wide in a narrow window`);
  assert.deepEqual(complaints, []);
  await browser.close();
  console.log("OK");
})().catch((error) => {
  console.error("FAILED:", error);
  process.exit(1);
});
