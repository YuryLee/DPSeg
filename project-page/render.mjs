import fs from 'node:fs';
import {createHash} from 'node:crypto';
import {renderResults, exportCSV} from './templates/results.mjs';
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
const dist = path.join(root, 'dist');
const check = process.argv.includes('--check');
function emit(name, contents) {
  const file = path.join(dist, name);
  if (!check) fs.writeFileSync(file, contents);
  else if (!fs.existsSync(file) || fs.readFileSync(file, 'utf8') !== contents) {
    throw new Error(name + ' is stale. Run node project-page/render.mjs');
  }
}
function checkLinks(html) {
  const ids = [...html.matchAll(/\sid="([^"]+)"/g)].map(m => m[1]);
  const found = new Set(ids);
  if (ids.length !== found.size) throw new Error('Duplicate element IDs');
  for (const [, target] of html.matchAll(/\s(?:href|src|poster)="([^"]+)"/g)) {
    if (target.startsWith('https://')) continue;
    if (target.startsWith('#')) {
      if (!found.has(target.slice(1))) throw new Error('Missing anchor ' + target);
    } else if (!fs.existsSync(path.join(dist, target.split('?')[0]))) {
      throw new Error('Missing page file ' + target);
    }
  }
}
emit('results.csv', exportCSV());
function revision(link) {
  return createHash('sha256').update(fs.readFileSync(path.join(dist, link))).digest('hex').slice(0, 10);
}
for (const [locale, translations] of Object.entries(context.window.DPSEG_I18N)) {
  const english = locale === 'en';
  const values = {...translations, CANONICAL: 'https://yurylee.github.io/DPSeg/' + (english ? 'en.html' : ''), LANG: english ? 'en' : 'zh-CN',
    FLOW: english ? 'assets/flow-night-en.svg' : 'assets/flow-night-zh.svg', EN_DEFAULT: english ? 'default' : ''};
  const html = template.replace(/@([A-Za-z_]+)/g, (_, key) => {
    if (key === 'RESULTS') return renderResults(translations);
    if (key === 'GALLERY') return renderGallery(context.window.DPSEG_GALLERY, context.window.DPSEG_I18N, locale);
    if (!Object.hasOwn(values, key)) throw new Error('Missing translation: ' + key);
    return escapeHTML(values[key]);
  }).replace(/(src|href)="([\w.-]+\.(?:js|css))"/g, (_, attr, url) => attr + '="' + url + '?v=' + revision(url) + '"')
    .replace('data-lang="' + locale + '"', 'aria-current="page" data-lang="' + locale + '"');
  for (const [, key] of html.matchAll(/data-i18n(?:-aria|-alt)?="([^"]+)"/g)) {
    if (!translations[key]) throw new Error('Missing translation for ' + key);
  }
  emit(english ? 'en.html' : 'index.html', html);
  if (check) checkLinks(html);
}
if (check) console.log('Both pages, translations, links, assets and result tables match their sources.');
