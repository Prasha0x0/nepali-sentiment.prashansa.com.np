import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createServer } from "node:http";
import { readFile, writeFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { resolve, join } from "node:path";
import { chromium } from "playwright";
import { assertClose, compareBrowserReport } from "./comparison.mjs";

const dir = await mkdtemp(join(tmpdir(), "nepali-parity-"));
const compile = spawnSync(
  "tools/browser/node_modules/.bin/tsc",
  [
    "--strict",
    "--target",
    "es2022",
    "--module",
    "es2022",
    "--outDir",
    dir,
    "site/src/model/recurrent.ts",
  ],
  { stdio: "inherit" },
);
assert.equal(compile.status, 0);
const sampleFile = join(dir, "samples.json");
const prepare = spawnSync(
  "uv",
  ["run", "--locked", "python", "-m", "sentiment.browser_inputs", sampleFile],
  { stdio: "inherit" },
);
assert.equal(prepare.status, 0);
const serve = createServer(async (req, res) => {
  const route = new URL(req.url, "http://localhost").pathname;
  if (route === "/samples.json") {
    res.end(await readFile(sampleFile));
    return;
  }
  if (route === "/") {
    res.setHeader("Content-Type", "text/html");
    res.end("<title>CPU parity</title>");
    return;
  }
  const allowed =
    /^\/(site\/(public\/data|src\/data)|tests\/fixtures|results|tools\/browser)\/[\w.-]+$/;
  if (route !== "/recurrent.js" && !allowed.test(route)) {
    res.writeHead(404).end();
    return;
  }
  try {
    res.setHeader(
      "Content-Type",
      route.endsWith("js") ? "text/javascript" : "application/octet-stream",
    );
    res.end(
      await readFile(
        route === "/recurrent.js"
          ? join(dir, "recurrent.js")
          : resolve("." + route),
      ),
    );
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise((ok) => serve.listen(0, "127.0.0.1", ok));
let browser;
try {
  browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    args: ["--disable-gpu"],
  });
  const page = await browser.newPage();
  await page.goto("http://127.0.0.1:" + serve.address().port);
  const measured = await page.evaluate(async () =>
    (await import("/tools/browser/verify.mjs")).measure(),
  );
  measured.chromiumVersion = browser.version();
  console.log(JSON.stringify(measured));
  assertClose(measured.maxProbabilityError.float32, 0, "float32 probabilities");
  assertClose(measured.maxMetricError, 0, "study metrics");
  assertClose(measured.maxStateError, 0, "demonstration states");
  // These errors include the deliberate change from float32 to float16.
  assert.ok(measured.maxProbabilityError.float16 < 0.002, "float16 probability budget");
  assert.ok(measured.maxQuantizationChange < 0.002, "float16 quantization budget");
  assert.equal(measured.labelMismatches, 0);
  assert.equal(measured.float32TestLabelMismatches, 0);
  const path = "results/browser.json";
  if (process.argv.includes("--write"))
    await writeFile(path, JSON.stringify(measured, null, 2) + "\n");
  else
    compareBrowserReport(measured, JSON.parse(await readFile(path, "utf8")));
} finally {
  await browser?.close();
  serve.close();
  await rm(dir, { recursive: true, force: true });
}
