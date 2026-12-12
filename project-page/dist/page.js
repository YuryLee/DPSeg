const doc = document;
const get = id => doc.getElementById(id);
const translations = window.DPSEG_I18N;
const languageLinks = [...doc.querySelectorAll('[data-lang]')];
const chapters = [...doc.querySelectorAll('[data-seek]')];
const movie = get('movie'), cover = get('play-cover'), wipe = get('wipe');
let locale;

function urlLocale() {
  return /\/en(?:\.html)?\/?$/.test(location.pathname) ? 'en' : 'zh';
}
function updateWipe() {
  get('viewer').style.setProperty('--position', wipe.value + '%');
  wipe.setAttribute('aria-valuetext', translations[locale].wipeValue.replace('{value}', wipe.value));
}
function setLanguage(language) {
  locale = language;
  const en = language === 'en', words = translations[language];
  doc.documentElement.lang = en ? 'en' : 'zh-CN';
  doc.title = words.siteTitle;
  const canonical = new URL(en ? 'en.html' : './', 'https://yurylee.github.io/DPSeg/').href;
  doc.querySelector('link[rel="canonical"]').href = canonical;
  for (const [name, value] of Object.entries({title:words.siteTitle, description:words.siteDescription, url:canonical, 'image:alt':words.posterAlt})) {
    doc.querySelector('meta[property="og:' + name + '"]').content = value;
  }
  const status = get('film-status');
  if (status.dataset.message) status.textContent = words[status.dataset.message];
  doc.querySelector('meta[name="description"]').content = words.siteDescription;
  for (const el of doc.querySelectorAll('[data-i18n]')) el.textContent = words[el.dataset.i18n];
  for (const el of doc.querySelectorAll('[data-i18n-alt]')) el.alt = words[el.dataset.i18nAlt];
  for (const el of doc.querySelectorAll('[data-i18n-aria]')) el.setAttribute('aria-label', words[el.dataset.i18nAria]);
  for (const link of languageLinks) {
    if (link.dataset.lang === language) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  const flow = en ? 'assets/flow-night-en.svg' : 'assets/flow-night-zh.svg';
  get('flow-image').src = flow;
  get('flow-link').href = flow;
  get('flow-zoom').href = flow;
  for (const track of movie.textTracks) track.mode = en && track.language === 'en' ? 'showing' : 'disabled';
  window.DPSegGallery.setLanguage(language);
  updateWipe();
}
for (const link of languageLinks) {
  link.addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
    if (location.protocol === 'file:') return;
    event.preventDefault();
    const language = link.dataset.lang;
    if (language === locale) return;
    const target = new URL(link.href);
    target.search = location.search;
    target.hash = location.hash;
    history.pushState(null, '', target);
    setLanguage(language);
  });
}
window.addEventListener('popstate', () => {
  if (urlLocale() !== locale) setLanguage(urlLocale());
});
wipe.addEventListener('input', updateWipe);
setLanguage(urlLocale());

// Use the same element for the keyboard and the entire poster hit area.
const statusLine = get('film-status');
const source = movie.querySelector('source');
const filmStatus = (message = '') => {
  statusLine.dataset.message = message;
  statusLine.hidden = !message;
  statusLine.textContent = translations[locale][message] || '';
};
let request = 0;
let blobURL;
let fallback;
function loadSeekableCopy() {
  // Only non-range hosts need a blob. A late load must never resume a paused film.
  if (!fallback) {
    fallback = fetch(source.src).then(response => {
      if (!response.ok) throw new Error('MP4 unavailable');
      return response.blob();
    }).then(blob => {
      blobURL = URL.createObjectURL(blob);
      return blobURL;
    }).catch(error => { fallback = null; throw error; });
  }
  return fallback;
}
function metadata() {
  if (movie.readyState >= HTMLMediaElement.HAVE_METADATA) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const done = event => {
      movie.removeEventListener('loadedmetadata', done);
      movie.removeEventListener('error', done);
      source.removeEventListener('error', done);
      if (event.type === 'loadedmetadata') resolve();
      else reject(new Error('Video unavailable'));
    };
    movie.addEventListener('loadedmetadata', done);
    movie.addEventListener('error', done);
    source.addEventListener('error', done);
    movie.preload = 'auto';
  });
}
function revealControls() {
  movie.controls = true;
  cover.hidden = true;
}
function filmFailed() {
  ++request;
  revealControls();
  filmStatus('filmError');
}
async function playFilm(time) {
  const id = ++request;
  revealControls();
  filmStatus();
  try {
    if (time !== undefined) {
      filmStatus('filmWait');
      if (movie.readyState < HTMLMediaElement.HAVE_METADATA) await metadata();
      if (id !== request) return;
      const ranges = movie.seekable;
      if (!movie.src.startsWith('blob:') && /^https?:$/.test(location.protocol) &&
          (!ranges.length || ranges.end(ranges.length - 1) < time)) {
        const url = await loadSeekableCopy();
        if (id !== request) return;
        if (movie.src !== url) {
          movie.src = url;
          await metadata();
          if (id !== request) return;
        }
      }
      movie.currentTime = time;
      filmStatus();
    }
    await movie.play();
  } catch (error) {
    if (id !== request || error.name === 'AbortError') return;
    filmStatus(error.name === 'NotAllowedError' ? 'filmRetry' : 'filmError');
  }
}
cover.hidden = false;
movie.controls = false;
cover.addEventListener('click', () => playFilm());
movie.addEventListener('play', () => { revealControls(); filmStatus(); });
movie.addEventListener('pause', () => { ++request; filmStatus(); });
movie.addEventListener('error', filmFailed);
source.addEventListener('error', filmFailed);
if (movie.error || movie.networkState === HTMLMediaElement.NETWORK_NO_SOURCE) filmFailed();
for (const button of chapters) button.addEventListener('click', () => playFilm(Number(button.dataset.seek)));

function markChapter() {
  for (let i = 0; i < chapters.length; i++) {
    const end = i + 1 < chapters.length ? Number(chapters[i+1].dataset.seek) : 43.35;
    const current = movie.currentTime >= Number(chapters[i].dataset.seek) && movie.currentTime < end;
    if (current) chapters[i].setAttribute('aria-current', 'true');
    else chapters[i].removeAttribute('aria-current');
  }
}
movie.addEventListener('timeupdate', markChapter);
movie.addEventListener('seeked', markChapter);
movie.addEventListener('ended', markChapter);
window.addEventListener('pagehide', event => {
  if (!event.persisted && blobURL) URL.revokeObjectURL(blobURL);
});

const table = get('metrics');
const metrics = [...table.querySelectorAll('[data-metric]')];
const tabs = [...doc.querySelectorAll('button[data-table]')];
function useMetric(index) {
  table.dataset.active = String(index);
  table.dataset.table = index < 3 ? 'accuracy' : 'time';
  tabs.forEach(btn => btn.setAttribute('aria-pressed', String(btn.dataset.table === table.dataset.table)));
  metrics.forEach((btn, i) => btn.setAttribute('aria-pressed', String(index === i)));
  for (const row of table.tBodies[0].rows) {
    row.cells[0].style.setProperty('--bar', row.cells[index + 1].style.getPropertyValue('--value'));
  }
}
metrics.forEach((button, i) => button.addEventListener('click', () => useMetric(i)));
tabs.forEach(button => button.addEventListener('click', () => useMetric(button.dataset.table === 'accuracy' ? 0 : 4)));
useMetric(0);
doc.documentElement.classList.add('enhanced');
