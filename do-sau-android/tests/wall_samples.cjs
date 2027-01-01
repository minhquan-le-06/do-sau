// Makes what WallpaperOnPhoneTest.kt compares with: a parcel as the page hands it over, and what the tab Ảnh 3D draws from the same pictures.
//   node tests/wall_samples.cjs <folder of phone_check.cjs>       needed again only after a change to solid.js, behind.js or the parcel
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");

const from = process.argv[2], to = path.join(__dirname, "../app/src/androidTest/assets");
const STATIC = path.join(__dirname, "../../do-sau/do_sau/static");

(async () => {
  const head = fs.readFileSync(path.join(from, "hinh-nen.json"));
  const files = [0, 1, 2, 3].map((i) => fs.readFileSync(path.join(from, `hinh-nen-${i}.${i % 2 ? "png" : "jpg"}`)));
  const { sizes, relief } = JSON.parse(head);
  assert.deepEqual(sizes, files.map((file) => file.length));
  const size = Buffer.alloc(4);
  size.writeUInt32LE(head.length);
  fs.writeFileSync(path.join(to, "parcel"), Buffer.concat([size, head, ...files]));

  const server = http.createServer((request, reply) => {
    const name = request.url.slice(1);
    reply.setHeader("Content-Type", name ? (name.endsWith(".js") ? "text/javascript" : "application/octet-stream") : "text/html");
    reply.end(!name ? "<!doctype html>" : /^\d$/.test(name) ? files[name] : fs.readFileSync(path.join(STATIC, path.basename(name))));
  });
  await new Promise((go) => server.listen(0, "127.0.0.1", go));
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  for (const [name, x, y] of [["middle", 0, 0], ["aside", 0.8, -0.6]]) { // the eyes of WallpaperOnPhoneTest.kt
    const bytes = await page.evaluate(async ({ x, y, relief }) => {
      const { Solid } = await import("/solid.js");
      const [photo, depth] = await Promise.all([0, 1].map(async (i) => createImageBitmap(await (await fetch(`/${i}`)).blob())));
      const solid = new Solid(new OffscreenCanvas(8, 8));
      solid.load(photo, depth);
      solid.draw(x, y, relief, [photo.width, photo.height]);
      return [...new Uint8Array(await (await solid.canvas.convertToBlob({ type: "image/jpeg", quality: 0.95 })).arrayBuffer())];
    }, { x, y, relief });
    fs.writeFileSync(path.join(to, `${name}.jpg`), Buffer.from(bytes));
  }
  await browser.close();
  server.close();
})().catch((error) => (console.error(error), process.exit(1)));
