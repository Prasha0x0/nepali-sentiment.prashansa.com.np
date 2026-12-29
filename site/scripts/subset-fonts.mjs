import { mkdir, readFile, readdir, writeFile, copyFile } from 'node:fs/promises';
import { join } from 'node:path';
import { parse } from 'parse5';
import subsetFont from 'subset-font';
function words(node) {
  if (['style', 'script'].includes(node.tagName)) return '';
  return (
    (node.value ?? '') +
    (node.attrs ?? [])
      .filter((a) => ['alt', 'aria-label', 'title', 'data-words', 'data-example', 'data-key'].includes(a.name))
      .map((a) => a.value)
      .join(' ') +
    (node.childNodes ?? []).map(words).join(' ')
  );
}
async function text(dir) {
  let all = '';
  for (const e of await readdir(dir, { withFileTypes: true })) {
    const path = join(dir, e.name);
    if (e.isDirectory()) all += await text(path);
    else if (e.name.endsWith('.html')) all += words(parse(await readFile(path, 'utf8')));
  }
  return all;
}
const used = [...new Set((await text('dist')) + '0123456789 Play Pause seconds,')].join('');
const jobs = [
  [
    'Newsreader',
    'newsreader',
    '@fontsource-variable/newsreader/files/newsreader-latin-opsz-normal.woff2',
  ],
  ['Manrope', 'manrope', '@fontsource-variable/manrope/files/manrope-latin-wght-normal.woff2'],
];
if (/[\u0900-\u097f]/.test(used))
  jobs.push([
    'Tiro',
    'devanagari',
    '@fontsource/tiro-devanagari-hindi/files/tiro-devanagari-hindi-devanagari-400-normal.woff2',
  ]);
let css = '';
for (const dir of ['public/fonts', 'dist/fonts']) await mkdir(dir, { recursive: true });
for (const [family, name, from] of jobs) {
  const devanagari = name === 'devanagari';
  // subset-font keeps all OpenType layout features and their glyph closure by default.
  const characters = devanagari ? used + '\u200c\u200d\u25cc' : used;
  const bytes = await subsetFont(await readFile(join('node_modules', from)), characters, {
    targetFormat: 'woff2',
    ...(name==='newsreader' ? {variationAxes:{wght:450,opsz:48}} : {}),
  });
  await writeFile('public/fonts/' + name + '.woff2', bytes);
  await copyFile('public/fonts/' + name + '.woff2', 'dist/fonts/' + name + '.woff2');
  for (const alias of name === 'devanagari' ? ['Tiro','Newsreader', 'Manrope'] : [family])
    css +=
      '@font-face{font-family:' +
      alias +
      ';font-style:normal;font-weight:100 900;font-display:swap;src:url(/fonts/' +
      name +
      '.woff2) format("woff2");' +
      (devanagari ? 'unicode-range:U+0900-097F,U+200C-200D,U+25CC;' : '') +
      '}\n';
}
for (const dir of ['public/fonts', 'dist/fonts']) await writeFile(join(dir, 'fonts.css'), css);
console.log(jobs.length + ' subsets from ' + [...used].length + ' characters');

// The lab accepts characters beyond the examples in the publication.
for (const dir of ['public/fonts', 'dist/fonts']) await copyFile('node_modules/@fontsource/tiro-devanagari-hindi/files/tiro-devanagari-hindi-devanagari-400-normal.woff2',dir+'/tiro-input.woff2');
