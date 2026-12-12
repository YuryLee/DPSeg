# DPSeg 项目主页

[中文](https://yurylee.github.io/DPSeg/) · [English](https://yurylee.github.io/DPSeg/en.html) · [报告 PDF](dist/assets/dpseg-report.pdf) · [精度与耗时 CSV](dist/results.csv)

这是基于预计算结果的双语静态网站。浏览现有内容无需 GPU、模型文件或课程归档。六个场景包含十个局部目标，支持整图和局部对照、精确到实例的分享链接、方法图缩放、章节跳转和交互式消融表。用自己的图像预测请看[推理入口](../docs/reproduction.md#单张输入)。

## 本地预览

在仓库根目录运行，打开 [中文首页](http://127.0.0.1:8000/) 或 [English](http://127.0.0.1:8000/en.html)。

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory project-page/dist
```

## 内容来源

| 要修改的内容 | 入口 |
|---|---|
| 版式、局部对比、结果表 | [页面模板](templates/page.html) · [图库模板](templates/gallery.mjs) · [实验表模板](templates/results.mjs) |
| 中文与英文文案 | [i18n.js](dist/i18n.js) |
| 案例、IoU、目标坐标 | [gallery-data.js](dist/gallery-data.js) · [案例来源](templates/gallery-sources.md) |
| 播放与交互 | [page.js](dist/page.js) · [gallery.js](dist/gallery.js) |
| 页面与图库样式 | [style.css](dist/style.css) · [gallery.css](dist/gallery.css) |
| 封面与预测对照 | [取景和掩码说明](templates/film-cover.md) · [原图、预测与 GT](dist/assets/film-mask-check.webp) |
| 结果数据 | [精度](../docs/results/course_ablation_swinl_current.csv) · [效率](../docs/results/course_efficiency_swinl_current.csv) |

修改后使用 Node.js 20 重新生成 `dist/index.html`、`dist/en.html` 和 `dist/results.csv`。无需 npm 依赖。两份 HTML 包含静态文案和完整表格，脚本与样式链接包含内容摘要。

```bash
node project-page/render.mjs
node project-page/render.mjs --check
python -m unittest tests.test_public_results
```

`--check` 仅检查生成结果、译文、资源引用与锚点。浏览器检查使用 [requirements-dev.txt](../requirements-dev.txt) 中的 Playwright 与本机 Chrome 或 Chromium，临时服务只绑定本机地址。可用 `--browser /path/to/chrome` 指定浏览器。

```bash
python project-page/check_page.py
```

## 发布

在包含模板和生成结果的干净 `main` 提交上运行。GitHub Pages 使用 `gh-pages` 分支根目录。以下命令同时推送主分支和静态网页，任一分支无法快进时整次推送失败。

```bash
node project-page/render.mjs --check
pages_commit=$(git subtree split --prefix=project-page/dist)
git push --atomic origin main "${pages_commit}:refs/heads/gh-pages"
```

## English quick start

The site presents saved predictions. Serve `project-page/dist` with the local preview command above and open `en.html`. After editing the template, translations, gallery or source CSV tables, run the renderer and its read-only check from the repository root. The optional browser test covers both languages, video seeking, mobile layouts, deep links, diagram zoom and the static fallback. Commit the source and generated pages together.
