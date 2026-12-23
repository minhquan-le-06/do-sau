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
  const page = await browser.newPage({ viewport: { width: 1366, height: 700 }, deviceScaleFactor: 2, acceptDownloads: true });
  const complaints = [];
  page.on("pageerror", (error) => complaints.push(String(error)));
  // Refused files answer 400 in the local app, and the site without a server answers 404 to the page's question whether there is one.
  let forgotten = false; // while true, the app may answer 404 for a photo it no longer holds
  const expected = (message) => /status of (400|404)/.test(message.text()) && (forgotten || /\/api\/(photos\?|status$)/.test(message.location().url));
  page.on("console", (message) => message.type() === "error" && !expected(message) && complaints.push(message.text()));
  page.setDefaultTimeout(90000);
  const shot = (name) => page.screenshot({ path: path.join(folder, `${name}.png`) });
  const underway = new Set(); // requests the page still waits for; its own blob: pictures don't always report their end
  page.on("request", (request) => request.url().startsWith("http") && underway.add(request));
  for (const end of ["requestfinished", "requestfailed"]) page.on(end, (request) => underway.delete(request));
  const settled = async () => {
    await page.waitForFunction(() => document.getElementById("busy").hidden && !document.getElementById("figure").hidden);
    while (underway.size) await page.waitForTimeout(100);
    await page.waitForTimeout(900);
  };
  const source = () => page.getAttribute("#picture", "src");
  const save = async (kind) => {
    const [file] = await Promise.all([page.waitForEvent("download"), page.click(`[data-save="${kind}"]`)]);
    const target = path.join(folder, file.suggestedFilename());
    await file.saveAs(target);
    assert(fs.statSync(target).size > 10000, `${target} is too small`);
    console.log("saved", file.suggestedFilename(), fs.statSync(target).size, "bytes");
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

  await page.setViewportSize({ width: 420, height: 900 });
  await page.waitForTimeout(500);
  await shot("8-cua-so-hep");
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  assert(overflow <= 0, `the page is ${overflow}px too wide in a narrow window`);
  assert.deepEqual(complaints, []);
  await browser.close();
  console.log("OK");
})().catch((error) => {
  console.error("FAILED:", error);
  process.exit(1);
});
