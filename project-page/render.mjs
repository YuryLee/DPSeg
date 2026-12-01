import fs from 'node:fs';
import vm from 'node:vm';
import {renderGallery} from './templates/gallery.mjs';
import {fileURLToPath} from 'node:url';
import path from 'node:path';

const root = path.dirname(fileURLToPath(import.meta.url));
const template = fs.readFileSync(path.join(root, 'templates/page.html'), 'utf8');
const context = {window: {}};
vm.runInNewContext(fs.readFileSync(path.join(root, 'dist/i18n.js'), 'utf8'), context);
vm.runInNewContext(fs.readFileSync(path.join(root, 'dist/gallery-data.js'), 'utf8'), context);
function escapeHTML(text) {
  return text.replaceAll('&', '&amp;').replaceAll('"', '&quot;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}
for (const [locale, translations] of Object.entries(context.window.DPSEG_I18N)) {
  const english = locale === 'en';
  const values = {...translations, LANG: english ? 'en' : 'zh-CN',
    FLOW: english ? 'assets/flow-night-en.svg' : 'assets/flow-night-zh.svg', EN_DEFAULT: english ? 'default' : ''};
  const html = template.replace(/@([A-Za-z_]+)/g, (_, key) => {
    if (key === 'GALLERY') return renderGallery(context.window.DPSEG_GALLERY, context.window.DPSEG_I18N, locale);
    if (!Object.hasOwn(values, key)) throw new Error('Missing translation: ' + key);
    return escapeHTML(values[key]);
  }).replace('data-lang="' + locale + '"', 'aria-current="page" data-lang="' + locale + '"');
  fs.writeFileSync(path.join(root, 'dist', english ? 'en.html' : 'index.html'), html);
}
