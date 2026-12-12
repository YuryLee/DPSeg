window.DPSegGallery = (() => {
  const get = id => document.getElementById(id);
  const gallery = get('cases');
  const scenes = [...gallery.querySelectorAll('.gallery-scene')];
  const sceneLinks = [...gallery.querySelectorAll('[data-scene-choice]')];
  const share = get('share-target'), note = get('share-note');
  const dialog = get('gallery-lightbox'), frame = get('lightbox-view');
  const image = get('lightbox-image'), title = get('lightbox-title');
  const zoomTools = get('zoom-tools');
  const remembered = new Map();
  let group = [], current = 0, zoom = 1;
  let words = window.DPSEG_I18N[document.documentElement.lang.startsWith('en') ? 'en' : 'zh'];

  function highlight(links, active) {
    for (const link of links) {
      if (link.hash === '#' + active.id) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    }
  }

  function select(scene, target = scene.querySelector('.gallery-target')) {
    for (const item of scenes) item.hidden = item !== scene;
    for (const item of scene.querySelectorAll('.gallery-target')) item.hidden = item !== target;
    highlight(sceneLinks, scene);
    highlight(scene.querySelectorAll('[data-target-choice]'), target);
    remembered.set(scene, target);
    share.href = '#' + target.id;
    note.textContent = '';
    const [x0, y0, x1, y1] = target.dataset.bounds.split(',').map(Number);
    const locator = scene.querySelector('.roi');
    for (const [property, value] of Object.entries({left:x0,top:y0,width:x1-x0,height:y1-y0})) {
      locator.style[property] = (value / 1024 * 100) + '%';
    }
  }
  function followHash() {
    const dest = get(location.hash.slice(1));
    if (dest?.classList.contains('gallery-target')) select(dest.closest('.gallery-scene'), dest);
    else if (dest?.classList.contains('gallery-scene')) select(dest);
  }
  function setHash(hash) {
    if (location.protocol === 'file:') location.hash = hash;
    else history.replaceState(history.state, '', hash);
    syncLinks();
  }
  function syncLinks() {
    for (const link of document.querySelectorAll('[data-lang]')) link.hash = location.hash;
  }

  function scale(value) {
    const cx = (frame.scrollLeft + frame.clientWidth / 2) / (frame.scrollWidth || 1);
    const cy = (frame.scrollTop + frame.clientHeight / 2) / (frame.scrollHeight || 1);
    zoom = Math.min(6, Math.max(1, value));
    image.style.setProperty('--zoom', zoom);
    get('zoom-out').disabled = zoom === 1;
    get('zoom-in').disabled = zoom === 6;
    frame.scrollLeft = frame.scrollWidth * cx - frame.clientWidth / 2;
    frame.scrollTop = frame.scrollHeight * cy - frame.clientHeight / 2;
  }
  function showLarge(index) {
    current = (index + group.length) % group.length;
    const anchor = group[current], thumb = anchor.querySelector('img');
    const diagram = anchor.id === 'flow-link';
    dialog.classList.toggle('diagram', diagram);
    image.classList.toggle('native-crop', !!anchor.closest('.crop-row'));
    image.src = anchor.href;
    image.alt = thumb.alt;
    const score = anchor.parentElement.querySelector('.panel-score')?.textContent;
    const unmatched = anchor.querySelector('.no-match')?.textContent;
    title.textContent = [diagram ? words.flowCaption : thumb.alt, unmatched, score].filter(Boolean).join(' · ');
    get('original-image').href = anchor.href;
    get('prev-image').hidden = get('next-image').hidden = diagram;
    zoomTools.hidden = !diagram;
    frame.tabIndex = diagram ? 0 : -1;
    scale(1);
  }
  function openGroup(anchors, index) {
    group = anchors;
    showLarge(index);
    dialog.showModal();
    get('close-gallery').focus({preventScroll:true});
  }
  function plainClick(e) {
    return e.button === 0 && !e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey;
  }
  gallery.addEventListener('click', async event => {
    if (!plainClick(event)) return;
    const link = event.target.closest('a');
    if (!link) return;
    if (link.hasAttribute('data-scene-choice')) {
      event.preventDefault();
      const scene = get(link.hash.slice(1));
      const previous = remembered.get(scene);
      select(scene, previous);
      // A remembered second crop must be recoverable from the shared URL.
      setHash(previous && previous !== scene.querySelector('.gallery-target') ? '#' + previous.id : link.hash);
    } else if (link.hasAttribute('data-target-choice')) {
      event.preventDefault();
      const target = get(link.hash.slice(1));
      select(target.closest('.gallery-scene'), target);
      setHash(link.hash);
    } else if (link === share) {
      event.preventDefault();
      setHash(share.hash);
      try {
        await navigator.clipboard.writeText(share.href);
        note.textContent = words.shareDone;
      } catch { note.textContent = words.shareManual; }
    } else if (link.hasAttribute('data-gallery-image') && typeof dialog.showModal === 'function') {
      event.preventDefault();
      const anchors = [...link.closest('.panel-row').querySelectorAll('[data-gallery-image]')];
      openGroup(anchors, anchors.indexOf(link));
    }
  });
  get('crop-only').addEventListener('click', event => {
    event.currentTarget.setAttribute('aria-pressed', String(gallery.classList.toggle('crop-only')));
  });
  for (const link of [get('flow-link'), get('flow-zoom')]) {
    link.addEventListener('click', event => {
      if (!plainClick(event) || typeof dialog.showModal !== 'function') return;
      event.preventDefault();
      openGroup([get('flow-link')], 0);
    });
  }
  get('zoom-out').addEventListener('click', () => scale(zoom - 1));
  get('zoom-in').addEventListener('click', () => scale(zoom + 1));
  get('zoom-reset').addEventListener('click', () => scale(1));
  image.addEventListener('click', () => {
    if (!zoomTools.hidden) scale(zoom > 1 ? 1 : (frame.clientWidth < 650 ? 4 : 2));
  });
  get('prev-image').addEventListener('click', () => showLarge(current - 1));
  get('next-image').addEventListener('click', () => showLarge(current + 1));
  get('close-gallery').addEventListener('click', () => dialog.close());
  dialog.addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (!zoomTools.hidden) {
      if (!['+', '=', '-', '0'].includes(e.key)) return;
      e.preventDefault();
      scale(e.key === '0' ? 1 : zoom + (e.key === '-' ? -1 : 1));
      frame.focus({preventScroll:true});
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault();
      showLarge(current + (e.key === 'ArrowRight' ? 1 : -1));
    }
  });
  dialog.addEventListener('click', event => {
    if (event.target !== dialog) return;
    const b = dialog.getBoundingClientRect();
    if (event.clientX < b.left || event.clientX > b.right || event.clientY < b.top || event.clientY > b.bottom) dialog.close();
  });
  window.addEventListener('hashchange', () => { followHash(); syncLinks(); });
  gallery.classList.add('interactive-gallery');
  gallery.querySelector('.gallery-tools').hidden = false;
  select(scenes[0]);
  followHash();
  syncLinks();

  return {
    setLanguage(locale) {
      words = window.DPSEG_I18N[locale];
      note.textContent = '';
      const english = locale === 'en';
      for (const el of gallery.querySelectorAll('[data-copy-en]')) el.textContent = english ? el.dataset.copyEn : el.dataset.copyZh;
      for (const el of gallery.querySelectorAll('[data-alt-en]')) el.alt = english ? el.dataset.altEn : el.dataset.altZh;
      if (dialog.open) showLarge(current);
    }
  };
})();
