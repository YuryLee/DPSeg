window.DPSegGallery = (() => {
  const gallery = document.getElementById('cases');
  const scenes = [...gallery.querySelectorAll('.gallery-scene')];
  const sceneLinks = [...gallery.querySelectorAll('[data-scene-choice]')];
  const dialog = document.getElementById('gallery-lightbox');
  const largeImage = document.getElementById('lightbox-image');
  const largeTitle = document.getElementById('lightbox-title');
  const originalLink = document.getElementById('original-image');
  let lightboxGroup = [], lightboxIndex = 0;

  function selectTarget(scene, target) {
    for (const element of scene.querySelectorAll('.gallery-target')) element.hidden = element !== target;
    for (const link of scene.querySelectorAll('[data-target-choice]')) {
      if (link.hash === '#' + target.id) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    }
    const [x0, y0, x1, y1] = target.dataset.bounds.split(',').map(Number);
    const locator = scene.querySelector('.roi');
    for (const [property, value] of Object.entries({left:x0,top:y0,width:x1-x0,height:y1-y0})) {
      locator.style[property] = (value / 1024 * 100) + '%';
    }
  }

  function selectScene(scene) {
    for (const element of scenes) element.hidden = element !== scene;
    for (const link of sceneLinks) {
      if (link.hash === '#' + scene.id) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    }
    const target = scene.querySelector('.gallery-target:not([hidden])') || scene.querySelector('.gallery-target');
    selectTarget(scene, target);
  }
  function followHash() {
    const destination = document.getElementById(location.hash.slice(1));
    if (destination?.classList.contains('gallery-target')) {
      const scene = destination.closest('.gallery-scene');
      selectScene(scene);
      selectTarget(scene, destination);
    } else if (destination?.classList.contains('gallery-scene')) {
      selectScene(destination);
    }
  }
  function setHash(hash) {
    if (location.protocol !== 'file:') history.replaceState(history.state, '', hash);
  }

  function showLarge(index) {
    lightboxIndex = (index + lightboxGroup.length) % lightboxGroup.length;
    const anchor = lightboxGroup[lightboxIndex];
    const thumbnail = anchor.querySelector('img');
    largeImage.src = anchor.href;
    largeImage.alt = thumbnail.alt;
    largeImage.classList.toggle('native-crop', !!anchor.closest('.crop-row'));
    const score = anchor.parentElement.querySelector('.panel-score')?.textContent;
    largeTitle.textContent = [thumbnail.alt, score].filter(Boolean).join(' · ');
    originalLink.href = anchor.href;
  }
  gallery.addEventListener('click', event => {
    if (event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const element = event.target.closest('a');
    if (!element) return;
    if (element.hasAttribute('data-scene-choice')) {
      event.preventDefault();
      selectScene(document.getElementById(element.hash.slice(1)));
      setHash(element.hash);
    } else if (element.hasAttribute('data-target-choice')) {
      event.preventDefault();
      const target = document.getElementById(element.hash.slice(1));
      selectTarget(target.closest('.gallery-scene'), target);
      setHash(element.hash);
    } else if (element.hasAttribute('data-gallery-image') && typeof dialog.showModal === 'function') {
      event.preventDefault();
      lightboxGroup = [...element.closest('.panel-row').querySelectorAll('[data-gallery-image]')];
      showLarge(lightboxGroup.indexOf(element));
      dialog.showModal();
    }
  });
  document.getElementById('prev-image').addEventListener('click', () => showLarge(lightboxIndex - 1));
  document.getElementById('next-image').addEventListener('click', () => showLarge(lightboxIndex + 1));
  document.getElementById('close-gallery').addEventListener('click', () => dialog.close());
  dialog.addEventListener('keydown', event => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    showLarge(lightboxIndex + (event.key === 'ArrowRight' ? 1 : -1));
  });
  dialog.addEventListener('click', event => {
    if (event.target === dialog) {
      const b = dialog.getBoundingClientRect();
      if (event.clientX < b.left || event.clientX > b.right || event.clientY < b.top || event.clientY > b.bottom) dialog.close();
    }
  });
  window.addEventListener('hashchange', followHash);
  gallery.classList.add('interactive-gallery');
  selectScene(scenes[0]);
  followHash();

  return {
    setLanguage(locale) {
      const english = locale === 'en';
      for (const el of gallery.querySelectorAll('[data-copy-en]')) el.textContent = english ? el.dataset.copyEn : el.dataset.copyZh;
      for (const el of gallery.querySelectorAll('[data-alt-en]')) el.alt = english ? el.dataset.altEn : el.dataset.altZh;
      if (dialog.open) showLarge(lightboxIndex);
    }
  };
})();
