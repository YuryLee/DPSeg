"""Run local browser checks for the static GitHub Pages site, including subpath URLs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import threading

from playwright.sync_api import sync_playwright

DIST = Path(__file__).resolve().parent / 'dist'


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if not self.path.startswith('/DPSeg/'):
            self.send_error(404)
            return
        self.path = self.path[len('/DPSeg'):]
        super().do_GET()

    def log_message(self, *args):
        pass


@contextmanager
def serve():
    with ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, directory=str(DIST))) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}/DPSeg/'
        finally:
            server.shutdown()
            worker.join()


def check_layout(page):
    for w, h in [(1440, 900), (1366, 768), (1280, 720), (1024, 768), (811, 900),
                 (768, 1024), (600, 900), (390, 844), (360, 740), (320, 640)]:
        page.set_viewport_size({'width': w, 'height': h})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), ('overflow', w)
        assert page.locator('.table-scroll').evaluate('el => el.scrollWidth <= el.clientWidth + 1'), w
        if w >= 1024:
            assert page.locator('.play-pill').bounding_box()['y'] + page.locator('.play-pill').bounding_box()['height'] <= h
        if w <= 768:
            for mode in ('time', 'accuracy'):
                page.locator('button[data-table=' + mode + ']').evaluate('el => el.click()')
                assert page.locator('.table-scroll').evaluate('el => el.scrollWidth <= el.clientWidth + 1'), (w, mode)
                assert page.locator('#metrics .best td:visible').count() == 3
    page.set_viewport_size({'width': 390, 'height': 844})


def check_video(page):
    movie = page.locator('#movie')
    page.locator('#play-cover').click()
    page.wait_for_function('!document.querySelector("video").paused && document.querySelector("video").currentTime > 0')
    # Rapid changes must finish on the most recent chapter, even without range requests.
    page.evaluate("document.querySelectorAll('[data-seek]').forEach(el => el.click())")
    page.wait_for_function("""() => {
      const v = document.querySelector('video');
      return v.currentTime >= 29.4 && v.currentTime < 36 && !v.paused && !v.seeking;
    }""")
    movie.evaluate('v => v.pause()')
    assert movie.evaluate('v => v.paused && v.controls')
    assert page.locator('[data-seek][aria-current=true]').get_attribute('data-seek') == '29.4'


def check_gallery(page, other):
    assert page.locator('.scene-choice').count() == 6
    assert page.locator('.gallery-target').count() == 10
    assert page.locator('.panel-score').count() == 30
    for scene in page.locator('.scene-choice').all():
        scene.click()
        assert page.locator('.gallery-scene:visible').count() == 1
        for link in page.locator('.gallery-scene:visible .target-choice').all():
            link.click()
            assert page.locator('.gallery-target:visible').count() == 1
            assert page.url.endswith(link.get_attribute('href'))
    for score in page.locator('.panel-score').all():
        iou = float(score.text_content().split()[-1])
        assert score.locator('xpath=../..').locator('.no-match').count() == (iou < .5)

    first = page.locator('.scene-choice').first
    first.click()
    page.locator('.gallery-scene:visible .target-choice').last.click()
    chosen = page.locator('.gallery-target:visible').get_attribute('id')
    page.locator('.scene-choice').nth(1).click()
    first.click()
    assert page.url.endswith('#' + chosen)
    assert page.locator('#share-target').get_attribute('href') == '#' + chosen
    page.reload(wait_until='domcontentloaded')
    assert page.locator('.gallery-target:visible').get_attribute('id') == chosen
    page.locator('[data-lang=' + other + ']').click()
    assert page.url.endswith('#' + chosen)
    assert page.locator('html').get_attribute('lang').startswith(other)
    assert page.locator('.gallery-target:visible').get_attribute('id') == chosen
    page.go_back()
    page.wait_for_function("lang => !document.documentElement.lang.startsWith(lang)", arg=other)
    page.locator('#crop-only').click()
    assert page.locator('.full-row:visible').count() == 0
    page.locator('.crop-row:visible .panel-photo').first.click()
    page.wait_for_function('document.getElementById("lightbox-image").naturalWidth > 0')
    gap = page.locator('dialog').evaluate("""d => d.clientHeight -
        [...d.children].reduce((sum, el) => sum + el.offsetHeight, 0)""")
    assert 0 <= gap < 85, ('lightbox vertical gap', gap)
    before = page.locator('#lightbox-title').text_content()
    page.keyboard.press('ArrowRight')
    assert page.locator('#lightbox-title').text_content() != before
    page.keyboard.press('Escape')
    assert not page.locator('dialog').is_visible()
    page.locator('#flow-link').click()
    page.locator('#zoom-in').click()
    page.wait_for_function("""() => {
      const image = document.getElementById('lightbox-image');
      return image.currentSrc === image.src && image.naturalWidth > 0;
    }""")
    assert page.locator('#lightbox-view').evaluate('el => el.scrollWidth > el.clientWidth')
    page.keyboard.press('0')
    assert page.locator('#lightbox-view').evaluate('el => el.scrollWidth === el.clientWidth')
    page.keyboard.press('Escape')
    page.locator('[data-table=time]').first.click()
    assert page.locator('#metrics .best td:visible').nth(1).text_content() == '4691.1'
    page.locator('[data-metric="5"]').click()
    assert page.locator('#metrics').get_attribute('data-active') == '5'


def check_slow_diagram(browser, url):
    # Hold the SVG until after the tap. Zoom should stay centered when it arrives.
    page = browser.new_page(viewport={'width': 390, 'height': 844}, reduced_motion='reduce')
    pending = []
    page.route('**/flow-night-*.svg', lambda route: pending.append(route))
    try:
        page.goto(url, wait_until='domcontentloaded')
        page.wait_for_selector('.enhanced')
        page.locator('#flow-link').click()
        page.locator('#zoom-in').click()
        frame = page.locator('#lightbox-view')
        size = 'el => [el.scrollWidth, el.clientWidth, el.clientHeight, el.scrollLeft]'
        before = frame.evaluate(size)
        width, viewport, height, offset = before
        assert pending and height > 0 and width > viewport
        assert abs(2 * offset + viewport - width) <= 2, before
        for route in pending:
            route.continue_()
        page.wait_for_function('document.getElementById("lightbox-image").naturalWidth > 0')
        assert frame.evaluate(size) == before
    finally:
        page.close()


def check(browser, home):
    for locale, url in [('zh', home), ('en', home + 'en.html')]:
        errors = []
        page = browser.new_page(reduced_motion='reduce')
        page.set_default_timeout(15000)
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('response', lambda response: errors.append((response.status, response.url))
                if response.status >= 400 else None)
        page.goto(url, wait_until='domcontentloaded')
        check_layout(page)
        check_video(page)
        check_gallery(page, 'en' if locale == 'zh' else 'zh')
        assert not errors, errors
        page.close()
        static = browser.new_page(java_script_enabled=False)
        static.goto(url, wait_until='domcontentloaded')
        assert static.locator('video[controls]').is_visible()
        assert static.locator('.gallery-scene:visible').count() == 6
        assert static.locator('#metrics tbody tr:visible').count() == 5
        static.close()
        check_slow_diagram(browser, url)
        print(locale, 'layout, video, gallery, deep links, zoom, results and no-JS checks passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser', help='Chrome/Chromium executable (otherwise use system Chrome or Playwright)')
    args = parser.parse_args()
    executable = args.browser or shutil.which('google-chrome') or shutil.which('chromium')
    with serve() as home, sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=executable, args=['--no-proxy-server'])
        try:
            check(browser, home)
        finally:
            browser.close()


if __name__ == '__main__':
    main()
