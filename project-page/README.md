# DPSeg 项目主页

[中文](https://yurylee.github.io/DPSeg/) · [English](https://yurylee.github.io/DPSeg/en.html)

从仓库根目录运行以下命令即可预览双语主页。打开浏览器访问 `http://localhost:8000/` 或 `http://localhost:8000/en.html`。

```bash
node project-page/render.mjs
python -m http.server 8000 --directory project-page/dist
```

两种语言共用 `templates/page.html` 和 `templates/gallery.mjs`。译文、案例数据和静态媒体在 `dist/` 中。更新后重新运行渲染命令，把源文件和生成结果一起提交到 `main`。

发布时，在已提交并同步的 `main` 上运行以下命令。GitHub Pages 会从 `gh-pages` 分支根目录发布 `dist/` 的内容。

```bash
git subtree push --prefix=project-page/dist origin gh-pages
```
