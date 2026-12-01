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

cover.hidden = false;
movie.controls = false;
let seekRequest = 0;
let seekableCopy;
function seekableSource() {
  if (!seekableCopy) {
    const source = movie.querySelector('source').src;
    seekableCopy = fetch(source).then(response => {
      if (!response.ok) throw new Error('Video could not be loaded');
      return response.blob();
    }).then(blob => {
      const url = URL.createObjectURL(blob);
      return new Promise((resolve, reject) => {
        const ready = () => { movie.removeEventListener('error', failed); resolve(); };
        const failed = () => {
          movie.removeEventListener('loadedmetadata', ready);
          URL.revokeObjectURL(url);
          movie.removeAttribute('src');
          movie.load();
          reject(new Error('Video metadata unavailable'));
        };
        movie.addEventListener('loadedmetadata', ready, {once:true});
        movie.addEventListener('error', failed, {once:true});
        movie.src = url;
        movie.load();
      });
    }).catch(error => {
      seekableCopy = undefined;
      throw error;
    });
  }
  return seekableCopy;
}
async function playFilm(time) {
  const request = ++seekRequest;
  movie.controls = true;
  cover.hidden = true;
  const play = () => movie.play().catch(() => { movie.controls = true; });
  play();
  if (typeof time !== 'number') return;
  // Some static hosts return MP4s without byte-range support.
  if (/^https?:$/.test(location.protocol) &&
      (!movie.seekable.length || movie.seekable.end(movie.seekable.length - 1) < time)) {
    try { await seekableSource(); }
    catch { /* The original stream may still support seeking as it buffers. */ }
  }
  if (request !== seekRequest) return;
  movie.currentTime = time;
  play();
}
cover.addEventListener('click', () => playFilm());
movie.addEventListener('play', () => {
  movie.controls = true;
  cover.hidden = true;
});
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
movie.addEventListener('ended', () => {
  movie.controls = true;
  markChapter();
});
