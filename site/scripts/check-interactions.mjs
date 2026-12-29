import assert from "node:assert/strict";
import { withBrowser } from "./preview.mjs";
import verification from "../../sentiment/verification.json" with { type: "json" };
import overlap from "../../results/text-overlap.json" with { type: "json" };
import score from "../dist/score.json" with { type: "json" };
await withBrowser(
  async (origin, browser) => {
    const page = await browser.newPage({
      viewport: { width: 960, height: 540 },
    });
    if (!process.argv.includes("--lab-only")) {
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
    }
    await page.setViewportSize({ width: 320, height: 568 });
    const calls = [];
    page.on("request", (r) => calls.push({ url: r.url(), method: r.method() }));
    await page.goto(origin + "/lab/");
    await page.locator(".lab[data-ready]").waitFor();
    const field = page.locator("#sentence");
    const context = page.locator("#score-context");
    const decisions = page.locator(".decision");
    const rawScores = () => page.locator(".prob").allTextContents();
    assert.match(await context.textContent(), /Saved food example.*words known/);
    const savedScores = await rawScores();
    const savedDecisions = await decisions.allTextContents();
    await field.fill("zzzzunknown");
    await context.getByText(/previous food example.*Load models and read/).waitFor();
    assert.deepEqual(await rawScores(), savedScores);
    assert.deepEqual(await decisions.allTextContents(), savedDecisions);
    assert.ok(calls.every((r) => !r.url.includes("/data/")));
    await page.locator("#load-models").click();
    await context.getByText(/0 of 1 word known/).waitFor();
    assert.equal(await page.locator(".decision:visible").count(), 0);
    await page.getByRole("button", { name: "Food", exact: true }).click();
    assert.equal(await page.locator("#tokens span").last().textContent(), "पर्\u200dयो");
    for (const m of score.models) {
      assert.equal(await page.locator('[data-model="' + m + '"] .decision').textContent(),
        score.samples[0].decisions[m].labels);
    }
    await page.getByRole("button", { name: "Meeting", exact: true }).click();
    const meetingIds = score.samples[1].ids;
    assert.equal(await context.textContent(),
      meetingIds.filter((id) => id !== 1).length + " of " + meetingIds.length + " words known.");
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
        // The lab displays full-precision scores rounded to three decimal places.
        const displayRounding = 0.0005;
        assert.ok(
          Math.abs(Number(text) - expected[i]) <= displayRounding + verification.absoluteTolerance,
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
    const readUnknown = async (input, coverage) => {
      await field.fill(input);
      await context.getByText(coverage).waitFor();
      assert.match(await context.textContent(), /raw scores tell you nothing about the sentiment/);
      assert.match(await context.textContent(), /same sequence of unknown IDs give identical scores/);
      assert.equal(await page.locator(".decision:visible, .selected:visible, .label-mark:visible").count(), 0);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      const values = await rawScores();
      assert.equal(values.length, 3 * score.models.length);
      for (const value of values) assert.match(value, /^[01]\.\d{3}$/);
      return values;
    };
    const empty = await readUnknown("", /0 words known.*one unknown token/);
    assert.equal(await page.locator("#tokens span").count(), 1);
    assert.deepEqual(await readUnknown("१२३।", /0 words known.*one unknown token/), empty);
    assert.deepEqual(await readUnknown("zzzzunknown", /0 of 1 word known/), empty);
    const five = await readUnknown(
      "zzzzunknown qqqqunknown xxxxunknown vvvvunknown wwwwunknown",
      /0 of 5 words known/,
    );
    assert.deepEqual(
      await readUnknown("zzzzunknown ".repeat(5), /0 of 5 words known/),
      five,
    );
    await readUnknown("zzzzunknown ".repeat(40) + "यो", /0 of 40 words known.*first 40/);
    await page.getByRole("button", { name: "Food", exact: true }).click();
    await context.getByText(/words known/).waitFor();
    assert.equal(await page.locator(".decision:visible").count(), score.models.length);
    assert.deepEqual(await decisions.allTextContents(), savedDecisions);
    assert.ok(
      calls.every((r) => r.url.startsWith(origin + "/") && r.method === "GET"),
    );
    await page.goto(origin + "/evidence/");
    const evidence = page.locator("p").filter({ has: page.getByRole("link", { name: "overlap counts" }) });
    assert.ok((await evidence.textContent()).includes(
      `Among the ${overlap.test_rows} public test comments, ${overlap.exact_matches_with_visible_text} has visible text and exactly matches a training comment, and ${overlap.exact_matches_with_only_masking_markers} other test comments match training text made entirely of masking markers`,
    ));
    await page.close();
    console.log(
      "Verified saved scores, local inference, thresholds, token coverage, keyboard stepping and evidence.",
    );
  },
  ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
);
