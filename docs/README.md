# 文档导航

[项目首页](../README.md) · [目录与交付文件](project_layout.md) · [脚本入口](../tools/README.md)

[在线 Demo](https://yurylee.github.io/DPSeg/#cases) · [报告 PDF](../project-page/dist/assets/dpseg-report.pdf) · [项目网页源码](../project-page/README.md)

## 当前方案与运行

- [完整技术路线](technical_route.md)：无内参深度表示、RGB-D 融合、两种掩码细化与切片合并。
- [指标与提交格式](course_metric.md) · [数据和权重](artifacts.md) · [模型权重说明](model_weights.md)。
- [单图推理、课程评测与训练入口](reproduction.md) · [Demo 使用](demo_usage.md) · [早期软件验收记录](results/software_checks.json)。

## 当前实验与论文表格

- [主表、累计模块消融与五份提交记录](results/course_ablation_swinl_current.md)。
- [模型规模与推理开销](results/course_efficiency_swinl_current.md)。
- [五组消融汇总与可编辑 Word 表](results/course_ablation_groups_current.md)。
- [独立去除模块](results/course_baselines_removal_current.md) · [点头类型](results/course_point_heads_swinl_current.md) · [相机内参与深度表示](results/course_intrinsics_swinl_current.md)。
- [候选合并策略](results/course_guarded_merge640.md) · [四切片重叠率](results/course_overlap_swinl.md)。
- [来源校验与结果摘要](results/course_baselines_removal_current.json)。

## 历史实验与背景

- [补充实验与历史配置](experiment_details.md)：保留旧切片、SAHI 后处理和骨干对比。
- [OSD 与 OCID 固定 UOAIS-Sim 权重复测](../README.md#osd-与-ocid-跨数据集重测) · [原始精度 CSV](results/uoais_fixed_weights_retest.csv)。
- [旧合并策略的 Large＋无内参结果](results/swinl_depth_no_k.md) · [对应 Kaggle 回执](results/kaggle_swinl_depth_no_k_rgb_d_333.json)。
- [Tiny/Large 与 XYZ/无内参四组对比](results/depth_backbone_comparison.md)。
- [原 Tiny 点头结果](results/point_e15.md) · [早期基线与点头消融](results/ablation_background.md) · [历史实验记录](historical_results.md)。
- [方法结构与区别](methods.md) · [原项目启动会与十人分工](project_kickoff_plan.md)。

历史文档保留实验当时的参数与本机路径；当前完整配置以项目首页和模型清单为准。旧论文与图稿的恢复方法见[目录说明](project_layout.md#旧文件恢复)。
