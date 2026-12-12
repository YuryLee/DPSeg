# 数据与模型文件

代码使用显式文件路径，数据和训练权重可以放在项目目录外。加载时会核对文件、源码、模型结构和张量摘要。

## 当前 Swin-Large 无内参配置

| 任务 | 需要准备的文件 |
|---|---|
| 源码校验 | 安装 [requirements.txt](../requirements.txt) 后运行 `python tools/predict_dpseg.py check-manifest` |
| 自有图像推理 | [Swin-Large 权重](model_weights.md)、已对齐的 1024 × 1024 RGB 和 uint16 深度 PNG、深度换算系数 |
| 复评某个划分 | 上述权重和原版课程 `blender.zip`，评分还需有对应 COCO 标注 |
| 原实验完整审计或重训 | 另需原始训练协议、评测记录和 COCO Swin-Large 初始化目录 |

公开推理使用[内置配置](../artifacts/protocols/dpseg_large.json)构造模型。深度值按每张图的 `depth_scale_m` 换算为米。无效深度编码由 `depth_invalid_code` 指定。训练和推理都无需相机内参。[命令与输入格式](reproduction.md)

原实验机的基座、点头和证据文件路径仅用于追溯，可查阅[实验清单](../configs/dpseg_current.json)。

## 原 Tiny＋XYZ 消融与 Demo 所需文件

| 文件 | 用途 | 准备方式 |
|---|---|---|
| 课程 `blender.zip` | RGB、uint16 深度、内参及 COCO 标注 | 使用课程提供的完整归档 |
| COCO Mask2Former Swin-Tiny 初始化目录 | 重建原始模型结构并核对初始化来源 | 使用本机缓存，或运行下方镜像脚本 |
| `dpseg_rgbd_swin_t_1024_e15.pt` | 本轮冻结的 DA-Fusion 基座 | [Hugging Face权重](model_weights.md) |
| `dpseg_points_base15_e06.pt` | 本轮选出的普通/深度两个点头 | [Hugging Face权重](model_weights.md) |

主消融的RGB基线、上述RGB-D基座和点头可通过 `python tools/fetch_released_weights.py` 下载。该 Tiny 版本发布了五组消融所需的三份权重。发布时只改文件名，原始字节和下列模型清单的SHA-256保持一致；五组主消融的对应关系见[模型权重说明](model_weights.md)。

模型清单位于 [configs/course_e15_point.json](../configs/course_e15_point.json)，包含基座、点头、协议和张量的 SHA-256。协议原始字节保存在 [artifacts/protocols](../artifacts/protocols)，其中历史路径是实验记录；运行位置由命令行参数提供。

课程归档为 20,554,250,971 字节，SHA-256：

```text
931708a0bbfbdc0908c3118098897fccf9a05e4f6d768758ba7328136898c94e
```

数据包含 train 14,432 张、val 2,584 张、test 2,112 张，原图和掩码为 1024×1024，前景类别为 `component`。深度使用原始 uint16 文件及逐图 `depth_scale_m`；原 XYZ 配置还需保留内参，无内参配置只读取 RGB、深度及有效性。伪彩色深度图只用于展示。

## 公开初始化权重

已有初始化目录时可直接传给 `--coco-checkpoint`。需要下载时：

```bash
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
  python -m pip install -r requirements-download.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python tools/fetch_course_mask2former.py
```

脚本固定 COCO 模型版本，通过 `hf-mirror.com` 入口下载并禁用代理，生成 `pretrained/mask2former_swin_tiny_coco_instance/`。它下载的是公开初始化权重；课程训练后的基座与点头从上述Hugging Face模型仓库下载。

`data/`、`pretrained/`、`outputs/`、`reports/` 和权重文件由 Git 忽略。仓库保留用于复现的源码、冻结协议、模型清单和经过核验的指标。

## 库源码核对

本次训练所用的Mask2Former实现文件已与[Transformers v4.53.2官方源码](https://github.com/huggingface/transformers/blob/v4.53.2/src/transformers/models/mask2former/modeling_mask2former.py)逐字节核对一致。加载器从当前安装目录找到该文件并校验摘要，保留模型原有的源码一致性检查。

## RGB消融对照的训练协议

Mask2Former RGB基线采用与RGB-D基座相同的1024输入、15轮和总batch33，分两阶段执行：

- [前5轮配置](../artifacts/protocols/progressive_rgb_initial5.json)：GPU 2、3、7，每卡batch为4、4、3，梯度累积3次。
- [后10轮六卡配置](../artifacts/protocols/progressive_rgb_continuation10_six_gpu.json)：GPU 2–7，每卡batch为2、2、2、2、2、1，仍累积3次；保留前5轮权重和AdamW状态。

两份配置均保留运行时原始字节与源码摘要，用于核对本轮训练设置。历史绝对路径属于运行记录。完成状态及统一评价结果见[五步消融报告](results/progressive_ablation.md)。
