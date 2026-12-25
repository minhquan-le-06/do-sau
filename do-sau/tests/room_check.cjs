// Uses the tab for rooms as a person would, in a real browser, and fails loudly if anything is off. The first time it lets the app fetch 151 MB.
// node tests/room_check.cjs <app address> <a photo of a room with the lens written into it> <folder for screenshots and saved files> [vua]
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const [address, photo, folder, kind = "nho"] = process.argv.slice(2);

(async () => {
  fs.mkdirSync(folder, { recursive: true });
  const browser = await chromium.launch();
  const context = await browser.newContext({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 2, acceptDownloads: true });
  context.setDefaultTimeout(120000);
  const page = await context.newPage();
  await page.addInitScript((kind) => localStorage.setItem("do-sau-room", kind), kind); // as if chosen some other day
  const complaints = [];
  page.on("pageerror", (error) => complaints.push(String(error)));
  page.on("console", (message) => message.type() === "error" && !/status of 404/.test(message.text()) && complaints.push(message.text()));
  const shot = (name) => page.screenshot({ path: path.join(folder, `${name}.png`) });
  const text = (selector) => page.locator(selector).innerText();
  const idle = () => page.waitForFunction(() => document.getElementById("busy").hidden);
  const metres = (words) => (words.endsWith("cm") ? 0.01 : 1) * Number(words.replace(/ (c?m)$/, "").replace(",", "."));
  const lengths = async () => (await page.locator("#lengths output").allInnerTexts()).map(metres);
  const close = (a, b, share, what) => assert(Math.abs(a / b - 1) < share, `${what}: ${a} is not ${b}`);
  let box;
  const at = ([x, y]) => [box.x + x * box.width, box.y + y * box.height];
  const drag = async (from, to, midway) => {
    await page.mouse.move(...at(from));
    await page.mouse.down();
    await page.mouse.move(...at(to), { steps: 6 });
    if (midway) await midway();
    await page.mouse.up();
  };

  const status = await fetch(new URL("api/room", address));
  const local = status.ok && status.headers.get("content-type").includes("json");
  await page.goto(address);
  await page.waitForSelector("#choose:not([disabled])", { timeout: 300000 });
  await page.setInputFiles("#file", photo);
  await page.waitForFunction(() => document.getElementById("timing").textContent);
  await idle();
  await page.click("#tab-room");
  if (!local) {
    // The version without a server says plainly that it can't, and the photo stays on screen.
    assert.match(await text("#room-options"), /chỉ có khi mở app trên máy tính/);
    assert(!(await page.isVisible("#room-get")) && !(await page.isVisible("#room-work")) && (await page.isVisible("#picture")));
    await drag([0.3, 0.3], [0.6, 0.6]).catch(() => {});
    await shot("phong-khong-co");
    await page.click("#tab-map");
    await page.waitForSelector('#frame[data-draft="false"]');
    assert.deepEqual(complaints, []);
    console.log("ok, without a server");
    return browser.close();
  }

  const before = (await status.json())[kind];
  if (!before.here) {
    // Nothing is fetched before the person agrees, the size is said, and the other tabs go on meanwhile.
    await page.waitForTimeout(1500);
    assert.equal((await (await fetch(new URL("api/room", address))).json())[kind].state, "idle");
    for (const [one, { here, megabytes }] of Object.entries(await (await fetch(new URL("api/room", address))).json())) {
      const size = megabytes < 1000 ? `${megabytes} MB` : `${(megabytes / 1000).toFixed(2).replace(".", ",")} GB`;
      assert((await text(`[data-get=${one}]`)).includes(here ? "đã tải" : size), one);
    }
    await shot("phong-1-tai");
    await page.click(`[data-get=${kind}]`);
    await page.click("#tab-map");
    await page.waitForSelector('#frame[data-draft="false"]');
    await page.click("#tab-room");
  }
  await page.waitForSelector("#room-work:not([hidden])", { timeout: 600000 });
  await page.waitForSelector("[data-save=room-photo]:not([disabled])");
  await idle();
  box = await page.locator("#frame").boundingBox();
  assert.match(await text("#lens-from"), /Đọc được từ ảnh/);

  // Lines: drawn in one go, or with two clicks, and given up with Escape.
  await drag([0.3, 0.75], [0.7, 0.75], async () => assert(await page.isVisible("#loupe")));
  assert(!(await page.isVisible("#loupe")));
  await page.mouse.click(...at([0.5, 0.25]));
  await page.mouse.move(...at([0.5, 0.5]));
  await page.mouse.click(...at([0.5, 0.6]));
  assert.equal((await lengths()).length, 2);
  await page.mouse.click(...at([0.2, 0.2]));
  await page.mouse.move(...at([0.3, 0.3]));
  await page.keyboard.press("Escape");
  const first = await lengths();
  assert(first.length === 2 && first.every((length) => length > 0.05 && length < 30), String(first));
  assert.deepEqual((await page.locator("#lines text").allTextContents()).map(metres), first);
  await shot("phong-2-do");

  // An end can be moved by hand and by key, and a line can be made and thrown away by key alone.
  await drag([0.7, 0.75], [0.5, 0.75]);
  close((await lengths())[0], first[0] / 2, 0.35, "half as long a line");
  await drag([0.5, 0.75], [0.7, 0.75]);
  close((await lengths())[0], first[0], 0.03, "the end put back");
  await page.focus("#lines");
  await page.keyboard.press("Enter");
  const third = (await lengths())[2];
  for (let i = 0; i < 5; i++) await page.keyboard.press("Shift+ArrowLeft");
  assert((await lengths())[2] > third * 1.05, "the arrow keys move an end");
  await page.keyboard.press("Delete");
  assert.equal((await lengths()).length, 2);

  // A length that the person knows sets the size of all others.
  await page.fill("#lengths li:nth-child(1) input", "không biết");
  await page.keyboard.press("Tab");
  assert(await page.isVisible("#notice"));
  await page.fill("#lengths li:nth-child(1) input", String(first[0] * 200)); // twice as long, in cm
  await page.keyboard.press("Tab");
  assert.equal(await text("#lengths li:nth-child(1) output"), "đã biết");
  close(metres(await text("#lengths li:nth-child(2) output")), first[1] * 2, 0.02, "the other length");
  await page.fill("#lengths li:nth-child(1) input", "");
  await page.keyboard.press("Tab");
  assert.deepEqual(await lengths(), first);

  // Another lens is another room, and without a number of one's own the one from the photo is back.
  // Lengths across the view stay as they are then, those that lead away from the camera grow with the lens.
  const lens = await page.inputValue("#lens");
  await drag([0.35, 0.95], [0.5, 0.45]);
  const words = await text("#lengths li:nth-child(3) output"), away = metres(words);
  await page.fill("#lens", String(Number(lens.replace(",", ".")) * 2));
  await page.keyboard.press("Tab");
  await page.waitForFunction(() => /Do bạn nhập/.test(document.querySelector("#lens-from").innerText));
  await page.waitForFunction((old) => document.querySelector("#lengths li:nth-child(3) output").innerText !== old, words);
  await idle();
  assert((await lengths())[2] > away * 1.3, "it leads farther away");
  await page.fill("#lens", "");
  await page.keyboard.press("Tab");
  await page.waitForFunction((old) => document.querySelector("#lens").value === old, lens);
  await page.waitForFunction((old) => document.querySelector("#lengths li:nth-child(3) output").innerText === old, words);
  await idle();
  assert.deepEqual(await lengths(), [...first, away]);
  await page.click("#lengths li:nth-child(3) button");

  // Glass can be put back and taken out again. It is asked for once, and nothing is left of it afterwards.
  const asked = [];
  page.on("request", (request) => /\/room\?/.test(request.url()) && asked.push(request.url()));
  for (const now of [true, false]) {
    await page.setChecked("#glass", now);
    await page.waitForTimeout(200);
    await idle();
  }
  assert(asked.length === 1 && asked[0].includes("glass=1"));
  assert.deepEqual(await lengths(), first);

  // The room in space. From where the camera stood it looks like the photo.
  const colours = (selector) =>
    page.evaluate((selector) => {
      const canvas = new OffscreenCanvas(60, 40), pen = canvas.getContext("2d");
      pen.drawImage(document.querySelector(selector), 0, 0, 60, 40);
      return [...pen.getImageData(0, 0, 60, 40).data];
    }, selector);
  const apart = (a, b) => a.reduce((sum, value, i) => sum + Math.abs(value - b[i]), 0) / a.length;
  /** What the canvas shows; it must be read in the same turn in which it was drawn. */
  const space = () =>
    page.evaluate(
      () =>
        new Promise((done) => {
          const canvas = document.getElementById("space");
          canvas.dispatchEvent(new KeyboardEvent("keydown", { key: "PageUp" })), canvas.dispatchEvent(new KeyboardEvent("keydown", { key: "PageDown" }));
          requestAnimationFrame(() => {
            const small = new OffscreenCanvas(60, 40), pen = small.getContext("2d");
            pen.drawImage(canvas, 0, 0, 60, 40);
            done([...pen.getImageData(0, 0, 60, 40).data]);
          });
        }),
    );
  const original = await colours("#picture");
  await page.click("label:has([name=room-way][value=space])");
  await page.waitForSelector("#space:not([hidden])");
  await page.click("[data-look=photo]");
  await page.waitForTimeout(3000);
  await shot("phong-3-goc-chup");
  const same = apart(await space(), original);
  assert(same < 14, `from the camera the room looks like the photo, but for ${same}`);
  await page.click("[data-look=middle]");
  await page.waitForTimeout(3000);
  await shot("phong-4-nhin-cheo");
  const beside = await space();
  assert(apart(beside, original) > same * 1.5, "from elsewhere it doesn't");
  await page.click("[data-look=above]");
  await page.waitForTimeout(3000);
  await shot("phong-5-tu-tren");
  const above = await space();
  assert(apart(above, beside) > 8, "nor from above");
  await drag([0.4, 0.4], [0.6, 0.3]);
  await page.waitForTimeout(1500);
  assert(apart(await space(), above) > 3, "it turns with the mouse");
  assert.equal(await page.locator("#lines g:visible").count(), 2);

  // Files
  for (const [kind, ending] of [["room-photo", "so-do.png"], ["room-glb", "phong.glb"]]) {
    const [file] = await Promise.all([page.waitForEvent("download"), page.click(`[data-save="${kind}"]`)]);
    assert(file.suggestedFilename().endsWith(ending));
    const target = path.join(folder, file.suggestedFilename());
    await file.saveAs(target);
    assert(fs.statSync(target).size > 100000, target);
    console.log("saved", file.suggestedFilename(), fs.statSync(target).size, "bytes");
  }

  // The lines belong to their photo: gone with another one, and there again after the same photo was measured in more detail.
  await page.click("label:has([name=room-way][value=photo])");
  await page.click("#tab-map");
  await page.click("label:has([name=detail][value=nhanh])");
  await page.waitForSelector("#frame[data-detail=nhanh]");
  await idle();
  await page.click("#tab-room");
  await page.waitForSelector("[data-save=room-photo]:not([disabled])");
  await idle();
  assert.deepEqual(await lengths(), first);
  await page.setInputFiles("#file", path.join(__dirname, "../do_sau/static/mau.jpg"));
  await page.waitForFunction(() => !document.querySelector("#lengths li") && /đang đoán/.test(document.querySelector("#lens-from").innerText));
  await page.waitForSelector("[data-save=room-photo]:not([disabled])");
  await idle();
  await shot("phong-6-anh-khac");
  // The usual lens, typed in over the same number, is no guess any more.
  const usual = await page.inputValue("#lens");
  await page.click("#lens");
  await page.keyboard.press("ControlOrMeta+a");
  await page.keyboard.type(usual);
  await page.keyboard.press("Enter");
  assert.match(await text("#lens-from"), /Do bạn nhập/);
  await page.keyboard.press("Tab");
  assert.notEqual(await page.evaluate(() => document.activeElement.id), "lens");
  // What was typed for one photo is not taken for the next one.
  await page.fill("#lens", "50");
  await page.setInputFiles("#file", photo);
  await page.waitForFunction(() => /Đọc được từ ảnh/.test(document.querySelector("#lens-from").innerText));
  await page.evaluate(() => document.activeElement.blur());
  await page.waitForTimeout(300);
  assert.match(await text("#lens-from"), /Đọc được từ ảnh/);
  await page.waitForSelector("[data-save=room-photo]:not([disabled])");
  await idle();

  // On a narrow screen everything is still there.
  await page.setViewportSize({ width: 390, height: 800 });
  await page.waitForTimeout(500);
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "nothing sticks out sideways");
  await shot("phong-7-hep");
  assert.deepEqual(complaints, []);
  console.log("ok");
  await browser.close();
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
