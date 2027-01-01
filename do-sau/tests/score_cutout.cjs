// The browser half of score_cutout.py: opens every photo in the page, goes to "Tách nền" and keeps what is saved there.
// node tests/score_cutout.cjs <folder> <app address>   For every <n>.json there: reads <n>.jpg, writes <n>-opened.png and <n>-clicked.png.
const { chromium } = require("playwright");
const fs = require("node:fs");
const path = require("node:path");

const [folder, address] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch();
  const waiting = fs.readdirSync(folder).filter((name) => name.endsWith(".json")).map((name) => name.slice(0, -5)).filter((name) => !fs.existsSync(path.join(folder, `${name}-clicked.png`)));
  const work = async () => {
    const page = await browser.newPage({ viewport: { width: 1366, height: 700 }, acceptDownloads: true });
    page.setDefaultTimeout(60000);
    await page.goto(address);
    await page.waitForSelector("#choose:not([disabled])");
    for (let name; (name = waiting.pop()); ) {
      const keep = async (way) => {
        await page.waitForFunction(() => document.body.dataset.view === "cutout" && document.getElementById("busy").hidden);
        await page.waitForSelector('#frame[data-draft="false"]');
        const [file] = await Promise.all([page.waitForEvent("download"), page.click("[data-save=cutout]")]);
        if (!file.suggestedFilename().startsWith(`${name}-`)) throw new Error(`${file.suggestedFilename()} instead of ${name}`);
        await file.saveAs(path.join(folder, `${name}-${way}.png`));
      };
      if (await page.isVisible("#tab-map")) await page.click("#tab-map");
      await page.setInputFiles("#file", path.join(folder, `${name}.jpg`));
      await page.waitForTimeout(300);
      await page.waitForFunction(() => document.getElementById("busy").hidden && !document.getElementById("figure").hidden);
      await page.waitForSelector('#frame[data-draft="false"]');
      await page.click("#tab-cutout");
      await keep("opened");
      const box = await page.locator("#frame").boundingBox(), [x, y] = JSON.parse(fs.readFileSync(path.join(folder, `${name}.json`)));
      await page.mouse.click(box.x + box.width * x, box.y + box.height * y);
      await page.waitForTimeout(200);
      await keep("clicked");
      process.stderr.write(`\r${waiting.length} left `);
    }
  };
  await Promise.all([work(), work(), work()]);
  await browser.close();
})().catch((error) => {
  console.error("FAILED:", error);
  process.exit(1);
});
