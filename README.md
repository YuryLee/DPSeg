# DPSeg

[English](README.en.md) | **简体中文**

[项目主页](https://yurylee.github.io/DPSeg/) · [观看短片](https://yurylee.github.io/DPSeg/#video) · [浏览分割对比](https://yurylee.github.io/DPSeg/#cases)

**Depth-Guided Point Rendering for Small Object Instance Segmentation** · 面向小目标实例分割的深度引导点渲染框架

DPSeg 用于分割密集堆叠的电子元器件。双分支 **Swin-Large** 融合 RGB 与深度特征，**无需相机内参**。整图与重叠切片共同补充小目标候选，深度感知点细化和概率图细化进一步修正实例轮廓。[技术路线](docs/technical_route.md)

## 项目视频

53 秒开场片展示了同一枚元器件从粗掩码到轮廓细化的过程（00:15.65–00:27.05）。[观看视频](docs/media/dpseg-mask-refinement.mp4) · [下载 MP4（1080p，60 fps）](https://raw.githubusercontent.com/YuryLee/DPSeg/main/docs/media/dpseg-mask-refinement.mp4)

## 快速入口

| 想做什么 | 从哪里开始 | 对应内容 |
|---|---|---|
| 查看论文结果 | [主表与累计消融](#基线对比与累计模块消融结果) · [推理开销](#模型规模与推理开销对比) | 论文配置在 2,112 张本地测试图上的精度，以及单张 A100 的推理耗时。 |
| 复现论文模型 | [安装](#安装) · [推理命令](#当前完整版推理) · [权重清单](docs/model_weights.md) | Swin-Large＋无内参深度。需要实验机上保存的基座、点头和课程数据。 |
| 体验 Demo | [离线演示指南](docs/demo_usage.md) · [12 个精选案例](docs/results/showcase_cases.md) | 对照 RGB、深度、真实掩码和预测。演示使用早期 Swin-Tiny＋XYZ，[配套权重已公开](https://huggingface.co/Lemma456/DPSeg)。 |
| 获取汇报材料 | [消融表（Word）](docs/images/ablation_groups_current.docx) · [材料目录](docs/project_layout.md) | 消融表和上方视频可直接下载。论文 v9 与可编辑 PPT 图稿保存在项目机上。 |

## 当前配置与结果

**Swin-Large＋无内参 RGB-D 融合＋深度感知点细化＋深度感知概率图细化＋切片增强推理**。基座训练 15 轮，冻结基座后再训练点头 6 轮。推理使用整图与四个 640×640 切片、40% 重叠，采用整图优先、截断处理和跨视图一致性合并。

在 **2,112 张合成元器件本地测试图像**上，相较于共用 RGB-D 基座权重的 DA-Fusion 课程适配基线，DPSeg 的 **Mask APₛ 从 0.4088 提高至 0.5287（相对提升 29.3%）**，整体 Mask AP 从 0.8456 提高至 0.8875（相对提升 4.95%）。 [当前本地评测与五组提交文件](docs/results/course_ablation_swinl_current.md)

[完整技术路线](docs/technical_route.md) · [当前模型清单](configs/dpseg_current.json) · [文档导航](docs/README.md) · [目录与交付文件](docs/project_layout.md)

## 任务与评价

合成电子元器件 RGB-D 单类（`component`）实例分割，输入和输出掩码均为 1024×1024。训练、验证、本地测试集分别有 **14,432 / 2,584 / 2,112** 张图像。

主指标为 **COCO Mask APₛ@[0.50:0.95]**，同时报告 ARₛ 和整体 AP，数值范围 0–1。small 按原图标注掩码面积 `[0, 32²]` 像素统计，每图最多 100 个实例。提交 CSV 包含 `image_id` 和 `PredictionString`，掩码使用 COCO 压缩 RLE。详见[指标与提交格式](docs/course_metric.md)。

## 安装

已验证环境为 Linux、Python 3.13.5、PyTorch 2.7.1、Transformers 4.53.2。原 Tiny 单卡推理与四卡点头入口、当前 Large 无内参双卡训练与完整评测均已在真实数据上运行。

```bash
git clone https://github.com/YuryLee/DPSeg.git
cd DPSeg

python3.13 -m venv .venv
source .venv/bin/activate

env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    python -m pip install -r requirements.txt \
    -i https://pypi.tuna.tsinghua.edu.cn/simple
```

安装使用[TUNA PyPI镜像](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)，命令取消当前代理环境变量。下载公开初始化权重的可选依赖在 `requirements-download.txt`，浏览器验收依赖在 `requirements-dev.txt`。补充 UOIS/UOAIS 评测与相关检查需要 `requirements-benchmark.txt` 中的图像处理依赖，可在上述安装命令中替换依赖文件名。

## 模型权重

消融实验权重见 [Hugging Face](https://huggingface.co/Lemma456/DPSeg)。原 Tiny＋XYZ 主消融 S0–S4 共用三份权重，合计约518 MiB：第15轮RGB基线、第15轮RGB-D基座、配套第6轮普通／深度点头。切片和概率图细化不增加权重。

Hugging Face 上现有的 `weights-v1` 对应原 Tiny＋XYZ 五步消融。当前 Large＋无内参基座与点头保存在本机实验目录，尚未发布到该权重版本；文件位置与校验值见[模型权重说明](docs/model_weights.md)。

```bash
python tools/fetch_released_weights.py # 早期 Tiny＋XYZ 的三份消融权重
```

## 当前完整版推理

本机已保存当前 Large＋无内参模型、点头和课程归档，默认路径见 `configs/dpseg_current.json`。先核对文件，再生成少量样例：

```bash
python tools/predict_dpseg.py check-manifest --verify-weights
CUDA_VISIBLE_DEVICES=0 python tools/predict_dpseg.py dataset \
  --split val --indices 0,644 --output outputs/dpseg_current_examples
```

生成完整测试集提交和本地指标：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/predict_dpseg.py dataset \
  --split test --all --evaluate --output outputs/dpseg_current_test
```

按实际空闲设备设置 `CUDA_VISIBLE_DEVICES`，输出目录须尚不存在。入口输出 `predictions.jsonl`、`submission.csv`、RLE 校验及运行记录；只有完整 test CSV 可作为整组提交。默认采用 40% 重叠、四个 640×640 切片和当前合并策略。可用 `--overlap 0`、`0.2`、`0.4`、`0.6` 或 `0.8` 做固定四片对照；每档都覆盖原图，改变重叠率也会改变切片尺寸。

这是使用本机 Large 实验产物的入口。迁移数据可使用 `--archive`；`--base-weights` 和 `--head-weights` 只接受相同校验值的权重。原训练协议及公开初始化目录也须保留；当前 Large 权重尚未发布到 Hugging Face 的 Tiny 权重版本。

用同一配置评测完整验证集时，运行下面的命令。评测完成后，输出目录的 `evaluation.json` 中 `metrics.mask_ap_small` 和 `metrics.mask_ap` 分别对应验证 APₛ 和整体 AP。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/predict_dpseg.py dataset \
  --split val --all --evaluate --output outputs/dpseg_current_val
```

## Demo 与论文材料

课程离线案例展台（`outputs/course_showcase_test_v1/index.html`）及分发包（`outputs/DPSeg_case_demo_v1.zip`）展示 RGB、深度、GT 和固定预测掩码。离线案例和课程网页 Demo 使用**早期 Swin-Tiny＋XYZ** 配置。论文主表的 **Swin-Large＋无内参深度**配置通过上方命令行入口复现。[Demo 说明](docs/demo_usage.md)

论文 v9 的本机文件为 `deliverables/01_论文_v9.docx`。同一目录收录了 v8 及其修改说明、v31 论文图稿和五组消融表。这些本机交付材料由 Git 忽略。[材料目录与历史版本](docs/project_layout.md)

## 实验结果

<!-- cumulative-main:start -->
### 基线对比与累计模块消融结果

五组均使用 Swin-Large，在 2,112 张本地测试图像上评测。S0 是单独微调的 RGB Mask2Former。S1–S4 共用 DA-Fusion 课程适配基座，由 S1 起依次启用点细化、概率图细化和切片增强推理。S4 采用整图优先、截断处理与跨视图一致性合并。

| 方法 | APₛ ↑ | ARₛ ↑ | AP ↑ |
|---|---:|---:|---:|
| S0：Mask2Former | 0.205838 | 0.293236 | 0.734611 |
| S1：+ RGB-D 融合（DA-Fusion） | 0.408797 | 0.481296 | 0.845626 |
| S2：+ 深度感知点细化 | 0.403831 | 0.481031 | 0.862922 |
| S3：+ 深度感知概率图细化 | 0.476384 | 0.569641 | 0.886068 |
| **S4：+ 切片增强推理（DPSeg）** | **0.528710** | **0.674606** | **0.887453** |

S1→S2的小目标APₛ下降0.004966，整体AP提高0.017296；本表反映各模块在既定组合下的累计变化。完整版相对DA-Fusion的APₛ、ARₛ、AP分别提高0.119913、0.193310、0.041826。

RGB和RGB-D基座均使用最终第15轮权重；S2–S4共用验证集选定的第6轮深度点头。 表中添加顺序用于实验对比；完整推理仍先合并候选，再做来源视图点细化及原图概率图细化。当前合并由用户根据已查看的本地测试对比指定，Kaggle与验证集成绩另行列报。

[累计结果与五份CSV](docs/results/course_ablation_swinl_current.md) · [指标CSV](docs/results/course_ablation_swinl_current.csv) · [来源JSON](docs/results/course_ablation_swinl_current.json)。已完成的[七组独立去除模块实验](docs/results/course_baselines_removal_current.md)作为补充结果保留。
<!-- cumulative-main:end -->

<!-- inference-efficiency:start -->
### 模型规模与推理开销对比

统一使用 **NVIDIA A100-PCIE-40GB 单卡、FP32、batch=1、1024×1024模型输入**。从验证集固定选取32张等间隔图像，预热5张后重复3轮，每组共96次计时。五组按相同图片与顺序独立执行，完整版使用整图＋4个640×640切片、40%重叠，采用整图优先＋截断处理＋跨视图一致性合并。

| 配置 | 参数量（M） | 推理权重（MiB） | 平均耗时（ms/图）↓ | FPS ↑ |
|---|---:|---:|---:|---:|
| S0：Mask2Former | 215.502 | 826.23 | 418.5 | 2.39 |
| S1：+ RGB-D 融合（DA-Fusion） | 460.955 | 1766.71 | 850.9 | 1.18 |
| S2：+ 深度感知点细化 | 461.205 | 1767.67 | 998.4 | 1.00 |
| S3：+ 深度感知概率图细化 | 461.205 | 1767.67 | 1185.7 | 0.84 |
| **S4：+ 切片增强推理（DPSeg）** | 461.205 | 1767.67 | 4691.1 | 0.21 |

RGB和RGB-D基座均使用最终第15轮权重；S2–S4共用验证集选定的第6轮深度点头。

参数量包含冻结骨干；推理权重统计基座文件及实际使用的深度点头独立文件，不计优化器和未使用的普通点头。点头增加249,858个参数，概率图细化与切片不增加参数。计时包含预处理、GPU前向、适用的细化/切片/合并、结果传回CPU和COCO RLE编码；排除图片读取与解码、模型加载、文件写入、一致性核对及AP评分。不统计GPU峰值显存。FPS按每张完整原图计算，为1000除以平均毫秒数。

本轮五组统一实测，旧合并的4794.0 ms/图保留在历史报告中。测速样本与重复用于衡量运行时间，不构成新增完整验证集精度结果。

[当前效率报告](docs/results/course_efficiency_swinl_current.md) · [CSV](docs/results/course_efficiency_swinl_current.csv) · [JSON](docs/results/course_efficiency_swinl_current.json) · [历史效率记录](docs/results/course_efficiency_swinl.md)。
<!-- inference-efficiency:end -->

与仅做整图细化的 S3 相比，加入四切片推理后，APₛ 从 0.4764 升至 0.5287，ARₛ 从 0.5696 升至 0.6746，整体 AP 增加约 0.0014。单张 A100 上的平均耗时从 1.19 秒/图增至 4.69 秒/图。

### 补充实验

在课程完整本地测试集（2,112 张）上，固定 Swin-Large、四个 640×640 切片、候选合并和概率图细化，得到以下结果。普通点头与深度点头共用冻结的 RGB-D 特征，深度点头额外读取 9 维局部深度信息。

| 点细化配置 | APₛ ↑ | ARₛ ↑ | AP ↑ |
|---|---:|---:|---:|
| 无点头 | 0.519366 | 0.663216 | 0.873441 |
| 普通点头（第 6 轮） | 0.520640 | 0.664380 | 0.876872 |
| 深度点头（第 6 轮） | **0.528710** | **0.674606** | **0.887453** |

同一完整推理流程还比较了两种深度表示。使用相机内参反投影为 XYZ 时，APₛ 为 **0.501000**，整体 AP 为 **0.875379**。使用归一化深度 Z 时，APₛ 为 **0.528710**，整体 AP 为 **0.887453**。两组各自训练了配套权重，比较涵盖深度表示和预处理的共同影响。

[五组消融汇总与 Word 表](docs/results/course_ablation_groups_current.md) · [独立去除模块](docs/results/course_baselines_removal_current.md) · [点头类型](docs/results/course_point_heads_swinl_current.md) · [相机内参与深度表示](docs/results/course_intrinsics_swinl_current.md)

<!-- tile-overlap:start -->

- [固定四切片的重叠率与尺寸对照](docs/results/course_overlap_swinl.md)：0%、20%、40%、60%、80%，默认保持 40%。

<!-- tile-overlap:end -->
<!-- tile-size:start -->

- [历史切片尺寸对照](docs/results/course_tile_size_swinl.md)：旧分数优先合并的 512、640、768 切片结果。

<!-- tile-size:end -->
<!-- sahi-merge:start -->

- [历史官方 SAHI 后处理对照](docs/results/course_sahi_merge.md)：保留原始比较条件与结果。

<!-- sahi-merge:end -->

历史骨干、深度表示和合并方式的详细比较移至[补充实验与历史配置](docs/experiment_details.md)，早期基线见[背景实验](docs/results/ablation_background.md)。

### OSD 与 OCID 跨数据集重测

此实验使用在 UOAIS-Sim 上训练的 **Swin-Tiny＋XYZ**。重测固定第 17 轮基座和第 4 轮深度点头，采用 640×640 切片、整图优先合并、来源视图点细化和概率图细化。OSD 共 111 张，OCID 共 2,390 张，包含空场景。

| 数据集 | 配置 | 区域 F ↑ | 边界 F ↑ | 匹配 F > 0.75 的对象比例 ↑ |
|---|---|---:|---:|---:|
| OSD | DA-Fusion 基线 | 69.40% | 57.49% | 82.07% |
| OSD | 原深度点头配置 | 58.30% | 47.85% | 76.26% |
| OSD | 固定权重＋新版推理 | 55.52% | 44.96% | 76.56% |
| OCID | DA-Fusion 基线 | 77.49% | 75.59% | 83.53% |
| OCID | 原深度点头配置 | 59.63% | 66.15% | 72.63% |
| OCID | 固定权重＋新版推理 | 59.69% | 65.90% | 73.36% |

按 UOIS 协议，预测置信度须大于 0.5，并按原图尺寸评测。新版推理在两个数据集上的边界 F 均低于原深度点头配置，三项指标均以 DA-Fusion 基线最高。[完整精度 CSV（0–1）](docs/results/uoais_fixed_weights_retest.csv) · [评分定义](docs/metric_protocol.md)

### 验证集与 Kaggle 提交记录

两种配置使用相同的 Swin-Large 权重。完整验证集（2,584 张）和 Kaggle 的已有成绩均来自按原始分数合并的版本。当前 S4 更换了合并策略，仅在一张验证图上完成了推理检查。

| Swin-Large 完整推理配置 | 本地测试 APₛ / AP | 完整验证 APₛ / AP | Kaggle `rgb-d-333` 公榜 / 私榜 APₛ |
|---|---|---|---|
| 整图优先＋截断处理＋跨视图一致性（当前 S4） | **0.528710 / 0.887453** | 暂无完整评测记录 | 本队成功提交记录中无此配置 |
| 按原始分数优先合并（此前提交版） | 0.525286 / 0.880289 | 0.702910 / 0.885717 | **0.56785 / 0.50782**（提交 57967712） |

[旧合并策略评测](docs/results/swinl_depth_no_k.md) · [Kaggle 提交回执](docs/results/kaggle_swinl_depth_no_k_rgb_d_333.json)

## 训练、评测与代码入口

| 用途 | 入口 |
|---|---|
| 当前 Large 完整版推理与评测 | [tools/predict_dpseg.py](tools/predict_dpseg.py) |
| Large 无内参训练流程 | [tools/run_course_swinl_depth_no_k.py](tools/run_course_swinl_depth_no_k.py) |
| 基座训练 / 点头训练与系统评测 | [基座](tools/run_course_depth_backbone.py) / [点头](tools/run_course_depth_backbone_system.py) |
| RGB Mask2Former 基线 | [tools/run_course_swinl_rgb.py](tools/run_course_swinl_rgb.py) |
| 核验并生成当前两张主表 | [tools/publish_course_cumulative_tables.py](tools/publish_course_cumulative_tables.py) |
| 模块、脚本和历史流程导航 | [项目目录](docs/project_layout.md) / [脚本目录](tools/README.md) |

Large 训练入口沿用已冻结的本机实验协议，重新运行须准备数据、初始化权重与配置。原 Tiny 权重迁移、四卡点头训练和完整验证流程见[复现说明](docs/reproduction.md)。原始训练协议保存在 [artifacts/protocols](artifacts/protocols)。

软件验收、跨目录复现与 Demo 浏览器检查见[验收记录](docs/results/software_checks.json)。可运行：

```bash
python -m unittest tests.test_course_portable -v
```

## 结论范围

这是一次单种子、固定训练预算的课程实验。第6轮在本轮候选中最好，不据此宣称已收敛或达到统计显著。当前主表采用S0–S4累计式消融，五组完整本地测试与统一推理测速均已完成；七组独立去除实验保留作补充。当前合并尚无新的完整验证集精度结果。当前合并由用户根据探索性测试结果指定，不能声称所有配置均通过验证集选优。Kaggle公榜成绩须单独通过竞赛提交获得。

公开实现的课程适配与原论文设置存在差异，见[方法约定](docs/dafusion_method_contract.md)。第三方代码保留各自许可证；课程数据按课程渠道取得，已训练权重见[权重说明](docs/model_weights.md)。
