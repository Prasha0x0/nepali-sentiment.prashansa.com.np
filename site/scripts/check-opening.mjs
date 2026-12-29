import assert from "node:assert/strict";
import { mkdir, writeFile } from "node:fs/promises";
import { presets, withBrowser } from "./preview.mjs";
const findings = [];
await withBrowser(
  async (origin, browser) => {
    for (const [preset, viewport] of Object.entries(presets)) {
      for (const mode of ["scene", "stills"]) {
        const page = await browser.newPage({ viewport });
        await page.goto(
          origin + "/?film=" + (mode === "scene" ? "0" : "stills"),
        );
        await page.waitForFunction(() => window.__film);
        await page.evaluate(() => window.__film.seek(0));
        assert.equal(
          await page.locator("#film").getAttribute("data-tier"),
          mode,
        );
        const measurement = await page.evaluate(() => {
          const box = (s) => document.querySelector(s).getBoundingClientRect();
          const resources = [
            ...performance.getEntriesByType("navigation"),
            ...performance.getEntriesByType("resource"),
          ];
          return {
            bytes: resources.reduce((n, r) => n + r.transferSize, 0),
            viewport: innerHeight,
            artTop: box(".film-art").top,
            artWidth: box(".film-art").width,
            controlBottom: box(".transport").bottom,
            titleTop: box("#film-title").top,
            headerBottom: box(".mast").bottom,
          };
        });
        assert.equal(measurement.artWidth, viewport.width);
        assert.ok(
          Math.abs(measurement.artTop) < 1 &&
            Math.abs(measurement.controlBottom - viewport.height) < 1,
        );
        assert.ok(measurement.titleTop >= measurement.headerBottom);
        findings.push({ preset, mode, ...measurement });
        await page.close();
      }
    }
  },
  ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
);
await mkdir("reports", { recursive: true });
await writeFile(
  "reports/opening.json",
  JSON.stringify(findings, null, 2) + "\n",
);
for (const f of findings) {
  console.log(f.preset, f.mode, f.bytes + " bytes");
  assert.ok(f.bytes < 400000, "Opening transfer budget");
}
