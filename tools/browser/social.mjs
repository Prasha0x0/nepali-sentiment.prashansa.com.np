import { chromium } from "playwright";
import { readFile } from "node:fs/promises";

const svg = await readFile("figures/labels.svg", "utf8");
const study = JSON.parse(await readFile("results/study.json", "utf8"));
const browser = await chromium.launch({ args: ["--disable-gpu"] });
try {
  const page = await browser.newPage({
    viewport: { width: 1200, height: 630 },
    deviceScaleFactor: 1,
  });
  await page.setContent(`<html lang="en"><meta charset="utf-8"><style>
  *{box-sizing:border-box}body{margin:0;background:#fbf2da;color:#201c19;font-family:serif}
  header{padding:34px 58px 0;font-size:48px}main{margin:auto;width:1050px}
  footer{padding:10px 70px;font:20px sans-serif}svg{width:100%;display:block}
  </style><header>Nepali sentiment, word by word</header><main>${svg}</main>
  <footer>${study.dataset.split[2]} held-out comments · Overlapping labels from one course dataset</footer></html>`);
  if (
    !(await page.evaluate(
      () =>
        document.documentElement.scrollHeight <= 630 &&
        document.documentElement.scrollWidth <= 1200,
    ))
  )
    throw Error("Poster overflow");
  const bounds = await page.evaluate(() => {
    const labels = [...document.querySelectorAll("svg text")];
    return { labels: labels.length, outside: labels.filter(label => {
      const b = label.getBBox();
      return b.x < 0 || b.y < 0 || b.x+b.width > 840 || b.y+b.height > 352;
    }).length };
  });
  if (!bounds.labels || bounds.outside) throw Error("Chart labels out of bounds");
  console.log(JSON.stringify({width:1200,height:630,...bounds}));
  await page.screenshot({ path: "figures/social.png" });
} finally {
  await browser.close();
}
