# DPSeg

[English](README.en.md) | **简体中文**

[项目主页](https://yurylee.github.io/DPSeg/) · [观看短片](https://yurylee.github.io/DPSeg/#video) · [浏览分割对比](https://yurylee.github.io/DPSeg/#cases)

**Depth-Guided Point Rendering for Small Object Instance Segmentation** · 面向小目标实例分割的深度引导点渲染框架

DPSeg 用于分割密集堆叠的电子元器件。双分支 **Swin-Large** 融合 RGB 与深度特征，**无需相机内参**。整图与重叠切片共同补充小目标候选，深度感知点细化和概率图细化进一步修正实例轮廓。[技术路线](docs/technical_route.md)

[技术报告 PDF](https://yurylee.github.io/DPSeg/assets/dpseg-report.pdf) · [Swin-Large 权重](https://huggingface.co/Lemma456/DPSeg/tree/weights-v2/swin-large) · [精度与耗时 CSV](project-page/dist/results.csv)

[![DPSeg 53 秒短片，青色轮廓为真实模型预测](project-page/dist/assets/dpseg-film-cover.jpg)](https://yurylee.github.io/DPSeg/#video)

[播放 53 秒短片](https://yurylee.github.io/DPSeg/#video) · [封面原图、预测与标注](project-page/dist/assets/film-mask-check.webp) · [下载视频](https://yurylee.github.io/DPSeg/assets/project.mp4)

## 快速入口

| 想做什么 | 从哪里开始 | 对应内容 |
|---|---|---|
| 查看论文结果 | [主表与累计消融](#基线对比与累计模块消融结果) · [推理开销](#模型规模与推理开销对比) | 论文配置在 2,112 张本地测试图上的精度，以及单张 A100 的推理耗时。 |
| 复现论文模型 | [安装](#安装) · [推理](#当前完整版推理) · [权重清单](docs/model_weights.md) | 用自己的 RGB-D 图像运行 S0–S4。完整评测另需课程归档。 |
| 体验 Demo | [在线对比](https://yurylee.github.io/DPSeg/#cases) · [离线说明](docs/demo_usage.md) | 6 个场景、10 个局部目标，比较 GT 与三种 Swin-Large 模型的预测。 |
| 获取汇报材料 | [论文 PDF](project-page/dist/assets/dpseg-report.pdf) · [消融表 Word](docs/images/ablation_groups_current.docx) · [材料目录](docs/project_layout.md) | 网页、论文与可编辑的消融表均在仓库内。 |

## 当前配置与结果

**Swin-Large＋无内参 RGB-D 融合＋深度感知点细化＋深度感知概率图细化＋切片增强推理**。基座训练 15 轮，冻结基座后再训练点头 6 轮。推理使用整图与四个 640×640 切片、40% 重叠，采用整图优先、截断处理和跨视图一致性合并。

在 **2,112 张合成元器件本地测试图像**上，相较于共用 RGB-D 基座权重的 DA-Fusion 课程适配基线，DPSeg 的 **Mask APₛ 从 0.4088 提高至 0.5287（相对提升 29.3%）**，整体 Mask AP 从 0.8456 提高至 0.8875（相对提升 4.95%）。 [五组本地评测记录](docs/results/course_ablation_swinl_current.md)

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

**先验证安装**。以下检查只用 CPU，在新克隆的仓库中即可核验推理代码、模型配置和依赖版本。

```bash
python tools/predict_dpseg.py check-manifest
```

从 [Hugging Face · weights-v2](https://huggingface.co/Lemma456/DPSeg/tree/weights-v2/swin-large) 或[镜像和校验清单](docs/model_weights.md)下载权重，放入 `pretrained/dpseg_weights/swin-large/`。

| 文件 | 用于 |
|---|---|
| `dpseg_rgbd_swin_l_depth_e15.safetensors` | RGB-D 基座，S1–S4 |
| `dpseg_points_swin_l_e06.safetensors` | 匹配的点头，S2–S4 |
| `dpseg_rgb_swin_l_e15.safetensors` | 独立 RGB 基线，仅 S0 |

**完整 DPSeg 只需要前两份。** 推理配置已随仓库提供，无需原训练协议或 COCO 初始化文件。早期 [Swin-Tiny＋XYZ](https://huggingface.co/Lemma456/DPSeg/tree/weights-v1) 采用单独的权重与接口。

## 当前完整版推理

准备已配准的 1024 × 1024 RGB 图和单通道 uint16 深度 PNG。深度应表示相机光轴方向的距离。下例每个单位为 0.0001 米，按你的深度图实际换算系数填写 `--depth-scale-m`，无效值默认为 0。

```bash
python tools/predict_dpseg.py check-manifest --verify-weights
CUDA_VISIBLE_DEVICES=0 python tools/predict_dpseg.py pair \
  --rgb rgb.png --depth depth.png --depth-scale-m 0.0001 \
  --output outputs/pair
```

默认运行 S4。用 `--stage S0` 至 `--stage S4` 切换到下表的配置，S0 仅需 RGB。每次指定一个新目录，结果包括 `predictions.jsonl`、`submission.csv`、`csv_validation.json` 和 `run.json`。请勿将单图或子集 CSV 作为完整比赛提交。

**已有课程归档时**，可以抽查两张验证图，或评测完整的带标注本地测试集。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/predict_dpseg.py dataset \
  --archive /path/to/blender.zip --split val --indices 0,644 --output outputs/examples

CUDA_VISIBLE_DEVICES=0 python tools/predict_dpseg.py dataset \
  --archive /path/to/blender.zip --split test --all --evaluate --output outputs/test
```

完整验证集评测将 `--split test` 改为 `--split val` 并更换输出目录。仅生成预测时去掉 `--evaluate`。课程归档和 Kaggle 无标注测试集的文件结构不同。[训练、评测、重叠率与历史协议](docs/reproduction.md)

## Demo 与论文材料

[在线 Demo](https://yurylee.github.io/DPSeg/#cases) 展示同一场景的原图、标注、Mask2Former、DA-Fusion 和 DPSeg 预测。可复制单个目标链接、切换中英文、放大方法图和切换精度与效率指标。网页展示预先计算的结果，在浏览器中即可查看。[本地预览](project-page/README.md) · [早期 Tiny 展台和课程服务](docs/demo_usage.md) · [报告与图稿](docs/project_layout.md)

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

RGB和RGB-D基座均使用最终第15轮权重；S2–S4共用验证集选定的第6轮深度点头。 表中添加顺序用于实验对比；完整推理仍先合并候选，再做来源视图点细化及原图概率图细化。合并策略的选择参考了本地测试结果。Kaggle 与验证集成绩另行列报。

[累计结果与五份提交文件记录](docs/results/course_ablation_swinl_current.md) · [指标CSV](docs/results/course_ablation_swinl_current.csv) · [来源JSON](docs/results/course_ablation_swinl_current.json)。已完成的[七组独立去除模块实验](docs/results/course_baselines_removal_current.md)作为补充结果保留。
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

旧合并的 4,794.0 ms/图保留在历史报告中。测速样本与重复用于衡量运行时间，不构成新增完整验证集精度结果。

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
| 基座训练 / 点头训练与旧合并评测 | [基座](tools/run_course_depth_backbone.py) / [点头](tools/run_course_depth_backbone_system.py) |
| RGB Mask2Former 基线 | [tools/run_course_swinl_rgb.py](tools/run_course_swinl_rgb.py) |
| 核验并生成当前两张主表 | [tools/publish_course_cumulative_tables.py](tools/publish_course_cumulative_tables.py) |
| 固定 UOAIS 权重跨数据集重测 | [tools/retest_dpseg_uoais_weights.py](tools/retest_dpseg_uoais_weights.py) |
| 模块、脚本和历史流程导航 | [项目目录](docs/project_layout.md) / [脚本目录](tools/README.md) |

Large 训练入口沿用已冻结的本机实验协议，重新运行须准备数据、初始化权重与配置。原 Tiny 权重迁移、四卡点头训练和完整验证流程见[复现说明](docs/reproduction.md)。[随仓库提供的配置](artifacts/protocols)包括当前推理配置与部分历史训练协议。

### 检查仓库

[Large 推理一致性记录](docs/results/dpseg_large_inference_check.json)覆盖 S0–S4 各两张测试图，共 683 个预测实例。类别、掩码、分数和顺序与原始结果一致。该检查仅用于验证模型迁移。

```bash
python -m unittest discover -s tests
node project-page/render.mjs --check
```

测试无需训练。依赖可选初始化权重、课程 ZIP 或历史实验文件的集成测试在这些文件缺失时会注明跳过原因，使用 `-v` 可查看详情。[网页验收](project-page/README.md) · [早期软件检查](docs/results/software_checks.json)

## 结论范围

实验使用单个随机种子和固定训练预算。第 6 轮点头在参与比较的候选中表现最好。当前合并策略的选择参考了本地测试结果，仍缺少独立的完整验证集和 Kaggle 分数。累计消融说明各模块在给定组合下的变化，无法据此确认收敛或统计显著性。

公开实现的课程适配与原论文设置存在差异，见[方法约定](docs/dafusion_method_contract.md)。第三方代码保留各自许可证；课程数据按课程渠道取得，已训练权重见[权重说明](docs/model_weights.md)。
