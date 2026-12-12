const channels = ['rgb', 'gt', 'base', 'fusion', 'dpseg'];
const channelLabels = {rgb:'galleryRGB', gt:'galleryGT', base:'Mask2Former', fusion:'DA-Fusion', dpseg:'DPSeg'};

function escape(value) {
  return String(value).replaceAll('&', '&amp;').replaceAll('"', '&quot;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

export function renderGallery(scenes, locales, locale) {
  const ui = locales[locale];
  const label = key => '<span data-i18n="' + key + '">' + escape(ui[key]) + '</span>';
  const localText = v => '<span data-copy-zh="' + escape(v.zh) + '" data-copy-en="' + escape(v.en) + '">' + escape(v[locale]) + '</span>';
  const assetAlt = v => 'alt="' + escape(v[locale]) + '" data-alt-zh="' + escape(v.zh) + '" data-alt-en="' + escape(v.en) + '"';

  function panels(scene, target) {
    const sample = target || scene;
    return channels.map(channel => {
      const name = channelLabels[channel];
      const path = escape(sample.images[channel]);
      const alt = {};
      for (const lang of ['zh','en']) {
        const method = locales[lang][name] ?? name;
        alt[lang] = [scene.title[lang], target ? target.title[lang] : locales[lang].galleryScene, method].join(' · ');
      }
      const score = target?.iou[channel];
      const scoreLabel = score === undefined ? '' : '<span class="panel-score">IoU ' + score.toFixed(4) + '</span>';
      const noMatch = score < 0.5 ? '<span class="no-match">' + label('unmatched') + '</span>' : '';
      const text = Object.hasOwn(ui,name) ? label(name) : name;
      const locator = !target && channel === 'rgb' ? '<span class="roi" aria-hidden="true"></span>' : '';
      return '<figure><a class="panel-photo" href="' + path + '" data-gallery-image><img loading="lazy" decoding="async" src="' + path + '" ' + assetAlt(alt) + '>' + locator + noMatch + '</a><figcaption>' + text + scoreLabel + '</figcaption></figure>';
    }).join('\n');
  }

  function detail(scene) {
    const selectors = scene.targets.map(target => '<a class="target-choice" data-target-choice="' + target.id + '" href="#target-' + target.id + '">' + localText(target.title) + '</a>').join('');
    const targets = scene.targets.map(target => {
      const meta = '<span class="image-meta">GT ' + Number(target.gtArea).toLocaleString('en-US') + ' px²</span>';
      return '<section class="gallery-target" id="target-' + target.id + '" data-bounds="' + target.bounds.join(',') + '"><div class="detail-head"><h4>' + localText(target.title) + '</h4>' + meta + '</div><div class="panel-row crop-row">' + panels(scene,target) + '</div><p class="detail-note">' + localText(target.description) + '</p></section>';
    }).join('\n');
    return '<article class="gallery-scene" id="scene-' + scene.id + '"><div class="detail-head"><h3>' + localText(scene.title) + '</h3><span class="image-meta">ID ' + scene.id + ' · 1024 × 1024</span></div><p class="detail-note">' + localText(scene.description) + '</p><div class="panel-row full-row">' + panels(scene,null) + '</div><div class="crop-head"><h3>' + label('galleryCrop') + '</h3>' + (scene.targets.length > 1 ? '<div class="target-choices">' + selectors + '</div>' : '') + '</div>' + targets + '</article>';
  }

  const thumbs = scenes.map(scene => '<a class="scene-choice" data-scene-choice="' + scene.id + '" href="#scene-' + scene.id + '"><img loading="lazy" src="' + escape(scene.thumbnail) + '" alt=""><span>' + localText(scene.title) + '</span></a>').join('\n');
  return '<div class="scene-choices">' + thumbs + '</div>' + scenes.map(detail).join('\n');
}
