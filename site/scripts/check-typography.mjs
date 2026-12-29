import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import * as hb from 'harfbuzzjs';
import fontverter from 'fontverter';
import sharp from 'sharp';
import config, { routes } from '../site.config.mjs';
import { presets, themes, withBrowser } from './preview.mjs';

const proof = process.env.TYPOGRAPHY_PROOF;
const stills = process.argv.includes('--stills');
const eyelash = '\u092a\u0930\u094d\u200d\u092f\u094b';
const explicitHalant = eyelash.replace('\u200d', '\u200c');
const captionTime = 11.25;
const nepaliWords = /[\u0900-\u0963\u0970-\u097f][\u0900-\u0963\u0970-\u097f\u200c\u200d]*/gu;
const published = new Set(Object.keys(JSON.parse(await readFile('dist/sorts.json')).words)
  .flatMap(word => word.match(nepaliWords) ?? []));

async function font(path) {
  const bytes = await readFile(path);
  const sfnt = path.endsWith('.ttf') ? bytes : await fontverter.convert(bytes, 'sfnt');
  return new hb.Font(new hb.Face(new hb.Blob(Uint8Array.from(sfnt).buffer)));
}

function shape(typeface, word) {
  const buffer = new hb.Buffer();
  buffer.addText(word);
  buffer.setLanguage('ne');
  buffer.guessSegmentProperties();
  hb.shape(typeface, buffer);
  return buffer.getGlyphInfosAndPositions();
}

const subset = await font('dist/fonts/devanagari.woff2');
const full = await font('dist/fonts/tiro-input.woff2');
for (const typeface of [subset, full]) {
  for (const joiner of [0x200c, 0x200d])
    assert.ok(typeface.nominalGlyph(joiner), 'Font must cover both joiners');
  const halant = typeface.nominalGlyph(0x094d);
  assert.ok(shape(typeface, explicitHalant).some(glyph => glyph.codepoint === halant),
    'ZWNJ control must leave a separate halant');
}

const luminance = (rgb) => rgb.reduce((sum, byte, channel) => {
  const s = byte / 255;
  return sum + [0.2126, 0.7152, 0.0722][channel] *
    (s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4);
}, 0);
const pixels = image => sharp(image).removeAlpha().raw().toBuffer({ resolveWithObject: true });

if (proof) await mkdir(proof, { recursive: true });
const report = [];
await withBrowser(async (origin, browser) => {
  const selectors = '.film-copy h1, .film-copy h2, .plate-number, .press-notes p, .mast a, .mast button, .mobile-menu summary';
  for (const [size, viewport] of Object.entries(presets)) {
    for (const colorScheme of themes) {
      const page = await browser.newPage({ viewport, colorScheme, deviceScaleFactor: 1 });
      await page.goto(origin + (stills ? '/?film=stills' : '/?film=0'));
      await page.waitForFunction(() => window.__film);
      const seek = async time => {
        await page.evaluate(t => window.__film.seek(t), time);
        await page.evaluate(() => document.fonts.ready);
        assert.equal(await page.locator('#film').getAttribute('data-tier'), stills ? 'stills' : 'scene');
      };
      const tiles = [];
      for (const [index, chapter] of config.film.chapters.entries()) {
        const times = [config.film.stills[chapter.id]];
        if (chapter.id === 'memory') times.push(captionTime);
        for (const time of times) {
          await seek(time);
          const rects = await page.evaluate(selector => {
            const canvas = document.createElement('canvas');
            const ctx = canvas.getContext('2d');
            return Array.from(document.querySelectorAll(selector)).flatMap(element => {
              if (!element.getClientRects().length ||
                  (element.closest('details:not([open])') && !element.closest('summary'))) return [];
              const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
              const runs = [];
              while (walker.nextNode()) {
                const text = walker.currentNode;
                if (!text.textContent.trim()) continue;
                const range = document.createRange();
                range.selectNodeContents(text);
                ctx.clearRect(0, 0, 1, 1);
                ctx.fillStyle = getComputedStyle(text.parentElement).color;
                ctx.fillRect(0, 0, 1, 1);
                const ink = Array.from(ctx.getImageData(0, 0, 1, 1).data).slice(0, 3);
                for (const { x, y, width, height } of range.getClientRects())
                  if (width > 0 && height > 0)
                    runs.push({ x, y, width, height, ink, name: element.className || element.tagName });
              }
              return runs;
            });
          }, selectors);
          assert.ok(rects.length > 5);
          await page.evaluate(selector => {
            const sheet = new CSSStyleSheet();
            sheet.replaceSync(':is(' + selector + '), :is(' + selector + ') * {' +
              '-webkit-text-fill-color: transparent !important; text-shadow: none !important; }');
            document.adoptedStyleSheets = [...document.adoptedStyleSheets, sheet];
          }, selectors);
          const { data, info } = await pixels(await page.screenshot());
          await page.evaluate(() => { document.adoptedStyleSheets = document.adoptedStyleSheets.slice(0, -1); });
          const minimum = {};
          for (const { x, y, width, height, ink, name } of rects) {
            const foreground = luminance(ink);
            let ratio = Infinity;
            for (let row = Math.max(0, Math.ceil(y)); row < Math.min(info.height, y + height); row++) {
              for (let col = Math.max(0, Math.ceil(x)); col < Math.min(info.width, x + width); col++) {
                const at = (row * info.width + col) * info.channels;
                const back = luminance(data.subarray(at, at + 3));
                ratio = Math.min(ratio, (Math.max(back, foreground) + 0.05) /
                  (Math.min(back, foreground) + 0.05));
              }
            }
            assert.ok(Number.isFinite(ratio) && ratio >= 4.5,
              [size, colorScheme, chapter.id, time, name, ratio.toFixed(2)].join(' '));
            minimum[name] = Math.min(minimum[name] ?? Infinity, ratio);
          }
          report.push({ size, colorScheme, chapter: chapter.id, time, minimum });
          if (proof && time === times.at(-1)) {
            const width = size === 'desktop' ? 480 : 195;
            const height = Math.round(width * viewport.height / viewport.width);
            tiles.push({
              input: await sharp(await page.screenshot()).resize(width, height).webp().toBuffer(),
              left: (index % 3) * width, top: Math.floor(index / 3) * height,
            });
          }
        }
      }
      await seek(captionTime);
      const caption = page.locator('[data-current-word]');
      assert.equal(await caption.textContent(), eyelash + '।');
      const box = await caption.boundingBox();
      const clip = { x: Math.floor(box.x), y: Math.floor(box.y) - 8, width: 190, height: 84 };
      const captureWord = () => page.screenshot({ clip });
      const actual = await captureWord();
      await caption.evaluate(async element => {
        const face = new FontFace('FullTiroControl', 'url(/fonts/tiro-input.woff2)');
        document.fonts.add(await face.load());
        element.style.fontFamily = 'FullTiroControl, serif';
      });
      assert.equal((await caption.boundingBox()).width, box.width,
        'Chromium must render the caption at the same advance as full Tiro');
      const fullControl = proof ? await captureWord() : null;
      await caption.evaluate((element, word) => {
        element.style.removeProperty('font-family');
        element.textContent = word;
      }, explicitHalant + '।');
      assert.ok((await caption.boundingBox()).width > box.width,
        'Chromium must render the separate-halant control wider than the eyelash form');
      if (proof) {
        const width = size === 'desktop' ? 480 : 195;
        const height = Math.round(width * viewport.height / viewport.width);
        await sharp({ create: { width: width * 3, height: height * 2, channels: 3, background: '#231b17' } })
          .composite(tiles).webp({ quality: 85 }).toFile(join(proof, size + '-' + colorScheme + '.webp'));
        if (size === 'desktop' && colorScheme === 'light') {
          const control = await captureWord();
          await sharp({ create: { width: 590, height: 84, channels: 3, background: '#251e1a' } })
            .composite([actual, fullControl, control].map((input, index) => ({ input, left: index * 200, top: 0 })))
            .webp({ lossless: true }).toFile(join(proof, '11s-actual-full-tiro-visible-halant.webp'));
        }
      }
      if (size === 'desktop' && colorScheme === 'light') {
        for (const route of routes) {
          await page.goto(origin + route);
          const text = await page.evaluate(() => {
            const copy = document.body.cloneNode(true);
            copy.querySelectorAll('script, style').forEach(el => el.remove());
            const walker = document.createTreeWalker(copy, NodeFilter.SHOW_TEXT);
            const parts = [];
            while (walker.nextNode()) parts.push(walker.currentNode.textContent);
            return parts.join(' ');
          });
          for (const word of text.match(nepaliWords) ?? []) published.add(word);
        }
      }
      await page.close();
    }
  }
}, ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']);

const words = [...published].sort();
function outlines(typeface, word) {
  let pen = 0;
  return shape(typeface, word).flatMap(glyph => {
    const result = [pen + glyph.xOffset, glyph.yOffset, typeface.glyphToJson(glyph.codepoint)];
    pen += glyph.xAdvance;
    return result[2].length ? [result] : [];
  });
}
for (const word of [...words, eyelash + '।'])
  assert.deepEqual(outlines(subset, word), outlines(full, word), 'Subset changed the outlines of ' + word);
for (const typeface of [subset, full]) {
  const halant = typeface.nominalGlyph(0x094d);
  for (const word of words) {
    const glyphs = shape(typeface, word);
    assert.ok(glyphs.every(glyph => glyph.codepoint && glyph.codepoint !== halant),
      'Missing glyph or separate halant in ' + word);
  }
}
if (proof) {
  await writeFile(join(proof, 'contrast.json'), JSON.stringify(report, null, 2) + '\n');
  await writeFile(join(proof, 'words.json'), JSON.stringify(words, null, 2) + '\n');
}
console.log('Checked ' + words.length + ' Nepali words and ' + report.length +
  (stills ? ' still frames.' : ' WebGL frames.') + ' Minimum contrast ' +
  Math.min(...report.flatMap(frame => Object.values(frame.minimum))).toFixed(2) + ':1.');
