import assert from "node:assert/strict";
import { withBrowser } from "./preview.mjs";
import verification from "../../sentiment/verification.json" with { type: "json" };
import parity from "../../results/browser.json" with { type: "json" };
import score from "../dist/score.json" with { type: "json" };
await withBrowser(
  async (origin, browser) => {
    const page = await browser.newPage({
      viewport: { width: 960, height: 540 },
    });
    await page.addInitScript(() => {
      window.__THREE_DEVTOOLS__ = new EventTarget();
      window.__THREE_DEVTOOLS__.addEventListener("observe", ({ detail }) => {
        if (!detail.isScene) return;
        detail.onAfterRender = () => {
          window.unknownWordFrames = 0;
          detail.traverseVisible((object) => {
            if (object.name === "Unknown word frame") window.unknownWordFrames++;
          });
        };
      });
    });
    await page.goto(origin + "/?film=0");
    await page.waitForFunction(() => window.__film);
    const frame = async (t) => {
      await page.evaluate((t) => window.__film.seek(t), t);
      assert.equal(
        await page.locator("#film").getAttribute("data-tier"),
        "scene",
      );
      return page.locator(".film-art canvas").screenshot();
    };
    const a = await frame(12);
    assert.ok(!a.equals(await frame(3)));
    assert.ok(
      a.equals(await frame(12)),
      "Repeated seek should produce identical pixels",
    );
    await page.setViewportSize({ width: 320, height: 568 });
    for (const [i, t] of [2, 21].entries()) {
      await frame(t);
      assert.equal(await page.evaluate(() => window.unknownWordFrames),
        score.samples[i].ids.filter((id) => id === 1).length);
      const notes = await page.locator(".press-notes").boundingBox();
      const transport = await page.locator(".transport").boundingBox();
      assert.ok(transport.y - notes.y - notes.height >= 8, "Leave room below the phone caption");
    }
    const calls = [];
    page.on("request", (r) => calls.push({ url: r.url(), method: r.method() }));
    await page.goto(origin + "/lab/");
    await page.locator("#load-models").click();
    await page.getByText("Computed locally.", { exact: true }).waitFor();
    assert.equal(await page.locator("#tokens span").last().textContent(), "पर्\u200dयो");
    for (const m of score.models) {
      assert.equal(await page.locator('[data-model="' + m + '"] .decision').textContent(),
        score.samples[0].decisions[m].labels);
    }
    await page.getByRole("button", { name: "Meeting", exact: true }).click();
    for (const m of score.models) {
      const panel = page.locator('[data-model="' + m + '"]');
      assert.equal(
        await panel.locator(".decision").textContent(),
        score.samples[1].decisions[m].labels,
      );
      const values = await panel.locator(".prob").allTextContents();
      const expected = score.samples[1].decisions[m].probs;
      assert.equal(values.length, expected.length);
      values.forEach((text, i) => {
        assert.match(text, /^[01]\.\d{3}$/);
        // The lab uses float16 weights and displays three decimal places.
        const displayAndQuantization = 0.0005 + parity.maxProbabilityError.float16;
        assert.ok(
          Math.abs(Number(text) - expected[i]) <= displayAndQuantization + verification.absoluteTolerance,
        );
      });
    }
    assert.equal(
      await page.locator("#tokens span").filter({ hasText: "unknown" }).count(),
      score.samples[1].ids.filter(id=>id===1).length,
    );
    await page.locator("#step").focus();
    await page.keyboard.press("Home");
    assert.match(await page.locator("#position").textContent(), /^1 \/ /);
    await page.getByRole("button", {name:"Next word"}).focus();
    await page.keyboard.press("Enter");
    assert.equal(await page.locator("#step").inputValue(),"2");
    assert.equal(await page.locator("#word-proof").textContent(),
      await page.locator("#tokens .current").evaluate(el=>el.textContent.split(" · ")[0]));
    await page.getByRole("button", {name:"Previous word"}).focus();
    await page.keyboard.press("Space");
    assert.equal(await page.locator("#step").inputValue(),"1");
    await page.locator("#sentence").fill("");
    await page.waitForFunction(
      () => document.querySelector("#step").max === "1",
    );
    assert.equal(await page.locator("#tokens span").count(), 1);
    assert.ok(
      calls.every((r) => r.url.startsWith(origin + "/") && r.method === "GET"),
    );
    await page.close();
    console.log(
      "Verified repeated WebGL seek and local inference, thresholds, unknown tokens and keyboard stepping.",
    );
  },
  ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
);
