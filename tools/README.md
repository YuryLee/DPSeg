# 脚本入口

[项目首页](../README.md) · [目录与文件说明](../docs/project_layout.md)

## 当前 Large＋无内参方案

| 工作 | 脚本 |
|---|---|
| 模型校验、自有 RGB-D 单图、S0–S4 与完整评测 | [predict_dpseg.py](predict_dpseg.py) |
| Large 无内参训练流程 | [run_course_swinl_depth_no_k.py](run_course_swinl_depth_no_k.py) |
| RGB-D 基座训练 | [run_course_depth_backbone.py](run_course_depth_backbone.py) |
| 点头训练与旧分数优先合并评测 | [run_course_depth_backbone_system.py](run_course_depth_backbone_system.py) |
| RGB Mask2Former 基线训练 | [run_course_swinl_rgb.py](run_course_swinl_rgb.py) |
| 当前独立模块消融评测 | [evaluate_course_current_removal.py](evaluate_course_current_removal.py) / [汇总](summarize_course_current_removal.py) |
| 固定四切片重叠率实验汇总 | [summarize_course_overlap.py](summarize_course_overlap.py) |
| 当前模型规模与耗时实测 | [benchmark_course_cumulative_current.py](benchmark_course_cumulative_current.py) |
| 核验、发布累计消融与效率主表 | [publish_course_cumulative_tables.py](publish_course_cumulative_tables.py) |

优先从 `predict_dpseg.py --help` 查看当前推理参数。训练控制脚本保留原始协议、实验路径和恢复规则；运行前请核对输出目录与权重，不要直接覆盖既有实验。

[旧测速汇总](summarize_course_swinl_efficiency.py)只更新历史报告。当前主表的发布入口同步更新两份 README 与双语网页，使用前需准备原始测量文件与 Node.js。

## 跨数据集评测

[固定 UOAIS 权重重测](retest_dpseg_uoais_weights.py)对应[公开汇总表](../docs/results/uoais_fixed_weights_retest.csv)。该流程使用独立的 UOAIS-Sim Swin-Tiny 权重，在 OSD 和 OCID 上评测。实验机需具备原数据清单、权重、验证选择记录及两张可用 GPU。依次运行 `--mode prepare` 与 `--mode run`，使用同一新 `--output` 目录。准备时通过 `--gpus 0 1` 指定设备。课程 Large 权重与该重测无关。

## 原 Tiny 方案与课程 Demo

| 工作 | 脚本 |
|---|---|
| 公开 Tiny 权重下载 | [fetch_released_weights.py](fetch_released_weights.py) |
| Tiny 模型推理与离线演示生成 | [course_predict.py](course_predict.py) |
| Tiny 点头训练 | [course_train_points.py](course_train_points.py) |
| 精选案例展台生成 / 检查 / 打包 | [build_course_showcase.py](build_course_showcase.py) / [check_course_showcase.py](check_course_showcase.py) / [package_course_showcase.py](package_course_showcase.py) |

具体文件准备和使用方法见[复现说明](../docs/reproduction.md)与[Demo 说明](../docs/demo_usage.md)。

## 历史实验与图稿

其余脚本包含 GraspNet、UOIS/UOAIS、COCO 对照、历史候选合并、论文图稿和审计流程。部分历史名称的模块仍被当前模型导入，冻结协议也记录了源码校验值，因此保持原文件名与路径。

旧图稿的生成输入和预览已归档，当前 v31 图稿及其直接来源 v30、v36 风格试稿及其直接来源 v35 保留。重建更早版本前，按[归档说明](../docs/project_layout.md#旧文件恢复)恢复对应输入。
