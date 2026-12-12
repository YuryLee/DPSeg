# 模型权重与消融配置

[当前 Large 文件](https://huggingface.co/Lemma456/DPSeg/tree/weights-v2/swin-large) · [原 Tiny 文件](https://huggingface.co/Lemma456/DPSeg/tree/weights-v1) · [如何运行](reproduction.md) · [原始评测表](results/course_ablation_swinl_current.md)

## 当前 Swin-Large 无内参配置

[迁移核验记录](results/dpseg_large_inference_check.json)包括五种配置的逐实例比对，以及单图和原始检查点的兼容性检查。

**完整 DPSeg 只需要前两份文件。** 在 [Hugging Face](https://huggingface.co/Lemma456/DPSeg/tree/weights-v2/swin-large) 或下表镜像中选择文件，保存到仓库的 `pretrained/dpseg_weights/swin-large/`。若镜像重定向时出现证书错误，请检查下载域名的 DNS 解析，保留 HTTPS 证书校验。三个文件只含模型张量，完整的模型结构、预处理参数和文件 SHA-256 见[推理配置](../artifacts/protocols/dpseg_large.json)，远端核验见[发布记录](results/model_weights_large_upload.json)。

| 文件（镜像直链） | 大小 MiB | 用途 |
|---|---:|---|
| [dpseg_rgbd_swin_l_depth_e15.safetensors](https://hf-mirror.com/Lemma456/DPSeg/resolve/weights-v2/swin-large/dpseg_rgbd_swin_l_depth_e15.safetensors) | 1766.23 | S1–S4 共用的 RGB-D 第 15 轮基座 |
| [dpseg_points_swin_l_e06.safetensors](https://hf-mirror.com/Lemma456/DPSeg/resolve/weights-v2/swin-large/dpseg_points_swin_l_e06.safetensors) | 1.90 | S2–S4 使用的第 6 轮点头 |
| [dpseg_rgb_swin_l_e15.safetensors](https://hf-mirror.com/Lemma456/DPSeg/resolve/weights-v2/swin-large/dpseg_rgb_swin_l_e15.safetensors) | 825.98 | 仅 S0 使用的 RGB 第 15 轮基线 |

| 配置 | 模型和推理操作 | 输入 |
|---|---|---|
| S0 | RGB Mask2Former | RGB |
| S1 | 多尺度 RGB-D 融合，整图预测 | RGB 和深度 |
| S2 | 在 S1 上增加深度感知点细化 | 同 S1 |
| S3 | 在 S2 上增加深度感知概率图细化 | 同 S1 |
| S4 | 整图和四片共享模型，先合并候选，再做两步细化 | 同 S1 |

点头文件同时保留普通和深度感知两个分支。S2–S4 使用深度感知分支，对应 448 维细粒度特征。历史效率表按实际使用的分支计量，其权重大小与发布的双分支文件略有不同。切片和概率图细化不增加参数。

下载完成后运行校验。第一行验证完整方法所需的两份文件，第二行仅在需要 RGB 基线时运行。

```bash
python tools/predict_dpseg.py check-manifest --verify-weights
python tools/predict_dpseg.py check-manifest --stage S0 --verify-weights
```

使用其他目录时，可在校验和推理时传 `--base-weights` 与 `--head-weights`。S0 的 `--base-weights` 指向 RGB 文件。S1–S4 也兼容哈希匹配的原始 RGB-D 训练检查点。默认优先使用发布文件，同名文件损坏时会停止。

`weights-v2` 的当前合并策略在 2,112 张本地测试图上得到 APₛ **0.528710**、整体 AP **0.887453**。历史 Kaggle 成绩对应[先按分数合并的旧配置](results/swinl_depth_no_k.md)。

## 已发布的原 Tiny＋XYZ 消融 S0–S4

以下均为早期 `weights-v1` 版本，三份文件合计约 518 MiB。[上传核验记录](results/model_weights_upload.json)。早期 S3 和 S4 的添加顺序与当前 Large 版本不同。

| 实验 | 所需权重 | 推理设置 |
|---|---|---|
| S0：Mask2Former fine-tune | RGB第15轮 | 整图，RGB输入 |
| S1：+ RGB-D融合 | RGB-D第15轮 | 整图，无点头 |
| S2：+ 深度点细化 | RGB-D第15轮 + 配套第6轮点头 | 整图，选择 `depth` 点头 |
| S3：+ 切片推理 | 与S2相同 | 整图加四个640切片，关闭概率细化 |
| S4：+ 概率图深度细化 | 与S2相同 | 切片和概率图深度细化均开启 |

切片、概率图／二值深度后处理及小掩码保护均不增加权重。每份点头文件同时包含普通点头与深度点头，因此也支持整图六组消融。**点头必须与清单指定的基座配对**，第5轮基座的点头不能替换第15轮基座的点头。

| 文件 | 大小 | 对应实验 |
|---|---:|---|
| [dpseg_rgb_swin_t_1024_e15.pt](https://huggingface.co/Lemma456/DPSeg/resolve/weights-v1/dpseg_rgb_swin_t_1024_e15.pt) | 181.30 MiB | Mask2Former RGB，1024，15轮；S0 |
| [dpseg_rgbd_swin_t_1024_e15.pt](https://huggingface.co/Lemma456/DPSeg/resolve/weights-v1/dpseg_rgbd_swin_t_1024_e15.pt) | 334.80 MiB | DA-Fusion RGB-D，1024，15轮；S1–S4 |
| [dpseg_points_base15_e06.pt](https://huggingface.co/Lemma456/DPSeg/resolve/weights-v1/dpseg_points_base15_e06.pt) | 1.72 MiB | 第15轮基座的普通／深度点头，第6轮；S2–S4及整图六组对照 |

原 Tiny＋XYZ 主消融结果见[五步消融报告](results/progressive_ablation.md)。该组完整系统的本地测试 APₛ 为 0.488299，旧比赛 `rgb-d` 公榜为 0.52886；两个评分范围不同。

### Tiny 下载与校验

在仓库根目录运行，默认通过 `hf-mirror.com` 镜像直连下载主消融三份权重，自动核对文件大小和SHA-256：

```bash
python tools/fetch_released_weights.py
# 离线检查已下载文件
python tools/fetch_released_weights.py --verify-only
```

默认位置为 `pretrained/dpseg_weights/`，可用 `--directory` 指定其他目录。新仓库的镜像同步可能延迟，需要官方入口时可传 `--endpoint https://huggingface.co`；两种方式均禁用代理。已有同名文件校验失败时脚本会停止，避免覆盖文件。也可以从上方链接手动下载。

- [机器可读清单](../configs/released_weights.json)：记录每份文件的SHA-256、轮次、模型张量摘要、协议摘要及点头基座配对。
- [Hugging Face清单](https://huggingface.co/Lemma456/DPSeg/resolve/weights-v1/released_weights.json)。
- [SHA256SUMS.txt](https://huggingface.co/Lemma456/DPSeg/resolve/weights-v1/SHA256SUMS.txt)。

所有权重保留原始checkpoint字节，只更换发布文件名；未量化、未裁剪、未重新序列化。可用 `torch.load(path, map_location="cpu", weights_only=True)` 读取，基座参数在 `model`，配对点头参数在 `heads`。它们是推理checkpoint，不含优化器和完整随机状态，不用于精确恢复中断训练。

### Tiny 离线演示

还需课程数据与公开COCO初始化目录，准备方式见[文件说明](artifacts.md)。以下入口展示第15轮基座的六组整图方法：

```bash
python tools/course_predict.py \
  --archive /path/to/blender.zip \
  --base-weights pretrained/dpseg_weights/dpseg_rgbd_swin_t_1024_e15.pt \
  --head-weights pretrained/dpseg_weights/dpseg_points_base15_e06.pt \
  --coco-checkpoint pretrained/mask2former_swin_tiny_coco_instance \
  --device cuda:0 --indices 0,644,1292,2580 \
  --output outputs/course_demo
```

原 Tiny＋XYZ S0–S4的推理实现见 `rgbd_seg/course_progressive_ablation.py` 和 `tools/run_course_progressive_ablation.py`；历史入口可能包含本机绝对路径，需要按各自协议调整位置。`weights-v1` 权重发布范围仅为原 Tiny 五步主消融；不包含 Large 权重、中间轮次、课程图像、标注、预测CSV和优化器状态。
