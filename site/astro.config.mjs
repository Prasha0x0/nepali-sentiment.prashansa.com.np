import config from './site.config.mjs';
import { defineConfig } from 'astro/config';
import { existsSync, readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
const stateFile = new URL('./public/data/states.bin', import.meta.url);
const manifest = JSON.parse(readFileSync(new URL('./public/data/manifest.json', import.meta.url), 'utf8'));
if (!existsSync(stateFile) || createHash('sha256').update(readFileSync(stateFile)).digest('hex') !== manifest.files['states.bin'].sha256) {
  execFileSync('uv', ['run', '--locked', 'python', '-m', 'sentiment.export', '--states-only'], {
    cwd: fileURLToPath(new URL('../', import.meta.url)),
    stdio: 'inherit',
  });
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
