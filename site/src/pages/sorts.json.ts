import * as hb from 'harfbuzzjs';
import { createRequire } from 'node:module';
const fontverter = createRequire(import.meta.url)('fontverter') as { convert(bytes: Buffer, format: string): Promise<Buffer> };
import { readFile } from 'node:fs/promises';
import { meals } from '../lib/study';

// Shape each complete word before extracting outlines so that marks and
// conjuncts occupy the same positions as they do in the printed sentence.
export async function GET() {
  const sfnt = await fontverter.convert(await readFile('public/fonts/tiro-input.woff2'), 'sfnt');
  const face = new hb.Face(new hb.Blob(Uint8Array.from(sfnt).buffer));
  const font = new hb.Font(face);
  const outlines: Record<number, (string | number)[][]> = {};
  const words: Record<string, { width: number; glyphs: number[][] }> = {};
  for (const word of new Set(meals.flatMap(line => line.split(' ')))) {
    const buffer = new hb.Buffer();
    buffer.addText(word);
    buffer.setLanguage('ne');
    buffer.guessSegmentProperties();
    hb.shape(font, buffer);
    let advance = 0;
    const glyphs = buffer.getGlyphInfosAndPositions().map(g => {
      if (!g.codepoint) throw Error('Missing sort in the opening');
      outlines[g.codepoint] ??= font.glyphToJson(g.codepoint).map(c => [c.type, ...c.values]);
      const placement = [g.codepoint, advance + (g.xOffset ?? 0), g.yOffset ?? 0];
      advance += g.xAdvance ?? 0;
      return placement;
    });
    words[word] = { width: advance, glyphs };
  }
  return Response.json({ em: face.upem, words, outlines });
}
