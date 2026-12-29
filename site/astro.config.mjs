import config from './site.config.mjs';
import { defineConfig } from 'astro/config';
import { existsSync, readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
const stateFile = new URL('./public/data/states.bin', import.meta.url);
const manifest = JSON.parse(readFileSync(new URL('./public/data/manifest.json', import.meta.url), 'utf8'));
if (!existsSync(stateFile) || createHash('sha256').update(readFileSync(stateFile)).digest('hex') !== manifest.files['states.bin'].sha256) {
  throw new Error("Tracked demonstration states must match the published manifest.");
}
export default defineConfig({
  site: 'https://' + config.domain,
  output: 'static',
  image: { service: { entrypoint: 'astro/assets/services/sharp', config: { webp: { lossless: true } } } },
  trailingSlash: 'always',
  outDir: './dist',
  build: { format: 'directory', inlineStylesheets: 'never' },
  devToolbar: { enabled: false },
  vite: { build: { assetsInlineLimit: 0 } }
});
