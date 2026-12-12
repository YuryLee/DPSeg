# 项目目录与交付文件

[项目首页](../README.md) · [文档导航](README.md) · [脚本入口](../tools/README.md)

## 日常入口

| 需要查看的内容 | 位置 |
|---|---|
| 当前方法、两张主表和运行命令 | [README](../README.md) |
| 深度表示、融合、点细化、切片与概率图细化 | [技术路线](technical_route.md) |
| 当前模型与来源校验 | [configs/dpseg_current.json](../configs/dpseg_current.json) |
| 当前累计消融、CSV 和来源记录 | [主表](results/course_ablation_swinl_current.md) |
| 当前规模与推理耗时 | [效率表](results/course_efficiency_swinl_current.md) |
| 五组补充消融 | [消融汇总](results/course_ablation_groups_current.md) |
| 旧合并、切片和骨干结果 | [补充实验与历史配置](experiment_details.md) |

## 本机交付入口

以下实验机目录不随 Git 发布。远程读者可直接打开[报告 PDF](../project-page/dist/assets/dpseg-report.pdf)、[演示页面](https://yurylee.github.io/DPSeg/)和[消融表 Word](images/ablation_groups_current.docx)。

项目根目录的 `deliverables/` 包含论文 v9 的 Word 文件，其他材料通过相对符号链接集中展示。分发带有符号链接的材料时，请复制链接指向的实际文件。

| 文件 | 原始位置 |
|---|---|
| 当前论文 v9（Word） | `deliverables/01_论文_v9.docx` |
| v8 修订 Word 与修改说明 | `reports/paper_v8_revision_20261109/` |
| v31 八页论文图稿，PPT / PDF / 图注 | `outputs/report_styles_v31/` |
| 五组消融 Word 表 | `docs/images/ablation_groups_current.docx` |
| v36 风格试稿 | `outputs/report_styles_v36/` |

v36 保留为试稿，未替换 v31 论文图稿。v30 和 v35 是上述图稿的直接来源，继续保留；v30 还包含论文案例核验记录。v8 Word、当前图稿和实验文件的原路径保持有效。

## 目录职责

| 目录 | 内容与处理方式 |
|---|---|
| `rgbd_seg/` | 模型与推理模块，保留现有导入路径 |
| `tools/` | 训练、推理、评测、图稿及检查脚本，按脚本导航查找 |
| `configs/`、`artifacts/protocols/` | 固定配置、原始训练协议，保留原始字节 |
| `tests/`、`third_party/`、`web/` | 测试、第三方代码和界面 |
| `project-page/` | 中英文网页模板、已生成页面及方法图，见[预览和发布](../project-page/README.md) |
| `docs/` | 说明文档、经核验的结果和报告用表格 |
| `data/`、`pretrained/` | 数据集与预训练权重，保留 |
| `reports/` | 训练权重、协议、逐图预测、CSV、日志与当前论文，保留实验证据 |
| `outputs/` | 当前图稿、案例展台、Demo 和其他生成结果 |
| `deliverables/` | 当前论文材料的本机快捷入口 |
| `_archive/20261114/` | 旧论文与图稿归档、逐文件校验清单、整理前文档备份 |

数据、权重、运行产物、交付入口和归档不上传 Git。部分训练脚本虽然名称较早，仍是当前模型的依赖；移走它们会影响导入或源码校验。历史实验协议按当时的版本追溯，当前推理只依赖公开配置和对应张量。

## 旧文件恢复

旧论文草稿、v6/v7 审阅工作目录和早期图稿统一保存为：

```text
_archive/20261114/old_paper_figures.tar.gz
_archive/20261114/archive_manifest.json
_archive/20261114/cleanup_receipt.json
```

清单记录每个文件的原路径、大小与 SHA-256。归档通过逐文件校验后才移除原件；清理的 Python 字节码缓存可自动重建。原始用户附件位于项目外，未参与整理。

在项目根目录恢复某个旧版本，例如：

```bash
sha256sum -c _archive/20261114/archive.sha256
tar -xzf _archive/20261114/old_paper_figures.tar.gz \
  --keep-old-files outputs/report_styles_v29
```

省略末尾的目录名可恢复整份归档。`--keep-old-files` 会跳过并报告已存在的文件，防止覆盖后续修改。归档也包含整理前的 README 和文档备份，便于查看原说明。

旧图稿脚本可能依赖多个更早版本；若需完整重建历史图稿，可先恢复整份归档。当前推理、训练和评测无需恢复这些旧图稿。
