import { mkdir, writeFile } from 'node:fs/promises';
import { PDFDocument } from 'pdf-lib';
import { withBrowser } from './preview.mjs';
import config from '../site.config.mjs';
if (config.pages.paper)
  await withBrowser(async (origin, browser) => {
    const page = await browser.newPage({ javaScriptEnabled: false, colorScheme: 'light' });
    await page.goto(origin + '/paper/');
    await page.emulateMedia({ media: 'print' });
    await page.evaluate(async (domain) => {
      for (const a of document.links)
        if (a.origin === location.origin)
          a.href = 'https://' + domain + a.pathname + a.search + a.hash;
      await document.fonts.ready;
    }, config.domain);
    const pdf = await PDFDocument.load(
      await page.pdf({
        preferCSSPageSize: true,
        printBackground: true,
        tagged: true,
        outline: true,
      }),
    );
    pdf.setTitle(config.name + ' | Paper');
    pdf.setAuthor(config.author);
    pdf.setSubject(config.description);
    const bytes = await pdf.save();
    await writeFile('dist/paper/' + config.slug + '.pdf', bytes);
    if (!process.argv.includes('--dist-only')) {
      await mkdir('public/paper', { recursive: true });
      await writeFile('public/paper/' + config.slug + '.pdf', bytes);
    }
    console.log(pdf.getPageCount() + ' paper pages');
  });
