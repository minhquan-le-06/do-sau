// The drawing half of score_edges.py: how the "Nghịch" view splits each photo at its edges.
// node tests/score_edges.cjs <folder>   For every <n>.json there: reads <n>.jpg and <n>.toys, writes <n>.layers.
const { chromium } = require("playwright");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");

const folder = process.argv[2], code = path.join(__dirname, "../do_sau/static");
const waiting = fs.readdirSync(folder).filter((name) => name.endsWith(".json")).map((name) => name.slice(0, -5));

const server = http.createServer(async (request, reply) => {
  const name = path.basename(request.url);
  if (request.method === "POST") {
    const parts = [];
    for await (const part of request) parts.push(part);
    fs.writeFileSync(path.join(folder, name), Buffer.concat(parts));
    return reply.end();
  }
  if (request.url === "/") return reply.setHeader("content-type", "text/html").end("<canvas></canvas>");
  if (name.endsWith(".js")) reply.setHeader("content-type", "text/javascript");
  reply.end(fs.readFileSync(path.join(request.url.startsWith("/code/") ? code : folder, name)));
});

/** In the page: draw one photo with nothing switched on and send back share, near depth and far depth of every point. */
async function measure(name) {
  const get = async (ending) => (await fetch(`/${name}.${ending}`)).blob();
  const { width, height } = JSON.parse(await (await get("json")).text()), count = width * height;
  const toys = new Uint16Array(await (await get("toys")).arrayBuffer()); // depth in 65,536 steps, then the shares in 256
  const data = Float32Array.from(toys.subarray(0, count), (value) => value / 65535), shares = Uint8Array.from(toys.subarray(count));
  window.play ??= new (await import("/code/play.js")).Play(document.querySelector("canvas"));
  Object.assign(play.canvas, { width, height });
  play.load(await createImageBitmap(await get("jpg")), { width, height, data, shares, beyond: 0.05 }, null);
  play.draw(0, {});
  const { gl } = play;
  gl.bindFramebuffer(gl.FRAMEBUFFER, play.sheets.buffer);
  const [nearer, places] = [0, 2].map((sheet) => {
    const pixels = new Uint8Array(count * 4);
    gl.readBuffer(gl.COLOR_ATTACHMENT0 + sheet);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    return pixels;
  });
  const both = (i) => places[i] * 256 + places[i + 1];
  const layers = new Uint16Array(count * 3);
  for (let i = 0; i < count; i++) layers.set([nearer[i * 4 + 3], both(i * 4), both(i * 4 + 2)], i * 3);
  await fetch(`/${name}.layers`, { method: "POST", body: layers });
}

server.listen(0, async () => {
  const work = async () => {
    const browser = await chromium.launch(), page = await browser.newPage();
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    for (let name; (name = waiting.pop()); ) await page.evaluate(measure, name);
    await browser.close();
  };
  await Promise.all([work(), work(), work(), work()]);
  server.close();
});
