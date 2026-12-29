import sharp from "sharp";
import { mkdir } from "node:fs/promises";
import { withBrowser, presets } from "./preview.mjs";
const dir = "reports";
await mkdir(dir, { recursive: true });
await withBrowser(
  async (origin, browser) => {
    const sites = [
      ["Nepali sentiment", origin],
      ["Dress", "https://dress.prashansa.com.np"],
      ["Cats and dogs", "https://cnn-cats-dogs.prashansa.com.np"],
    ];
    const tiles = [];
    for (const [row, [preset, viewport]] of Object.entries(presets).entries()) {
      for (const [col, [label, url]] of sites.entries()) {
        const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
        try {
          if (col)
            await page.route(url + "/**", async (route) => {
              const res = await fetch(route.request().url());
              await route.fulfill({
                status: res.status,
                contentType: res.headers.get("content-type") || undefined,
                body: Buffer.from(await res.arrayBuffer()),
              });
            });
          const response = await page.goto(url + "/?film=0", {
            waitUntil: "domcontentloaded",
            timeout: 45000,
          });
          if (!response?.ok()) throw Error(label + " unavailable");
          await page.evaluate(() => document.fonts.ready);
          if (col === 0) {
            await page.waitForFunction(() => window.__film);
            await page.evaluate(() => window.__film.seek(10.8));
          } else await page.waitForTimeout(2200);
          const shot = await page.screenshot();
          const thumb = await sharp(shot)
            .resize(450, 400, { fit: "contain", background: "#e4dece" })
            .png()
            .toBuffer();
          tiles.push({ input: thumb, left: col * 450, top: row * 430 });
          tiles.push({
            input: Buffer.from(
              '<svg width="450" height="30"><rect width="450" height="30" fill="#fbf2da"/><text x="10" y="21" font-family="sans-serif" font-size="15">' +
                label +
                " · " +
                preset +
                "</text></svg>",
            ),
            left: col * 450,
            top: row * 430 + 400,
          });
        } finally {
          await page.close();
        }
      }
    }
    await sharp({
      create: { width: 1350, height: 860, channels: 3, background: "#fbf2da" },
    })
      .composite(tiles)
      .png()
      .toFile(dir + "/family-openings.png");
  },
  ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
);
