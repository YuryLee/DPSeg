# DPSeg

**English** | [简体中文](README.md)

[Project page](https://yurylee.github.io/DPSeg/en.html) · [Watch the film](https://yurylee.github.io/DPSeg/en.html#video) · [Explore segmentation results](https://yurylee.github.io/DPSeg/en.html#cases)

**Depth-Guided Point Rendering for Small Object Instance Segmentation**

DPSeg segments individual electronic components in densely packed scenes. Two **Swin-Large** encoders fuse RGB and depth features **without camera intrinsics**. The full image and overlapping tiles supply candidates for small objects. Depth-aware point refinement and probability-map refinement then sharpen their contours. [Method details](docs/technical_route.md)

[Technical report (Chinese PDF)](https://yurylee.github.io/DPSeg/assets/dpseg-report.pdf) · [Swin-Large weights](https://huggingface.co/Lemma456/DPSeg/tree/weights-v2/swin-large) · [Accuracy and speed CSV](project-page/dist/results.csv)

[![DPSeg film cover with a predicted connector outline in cyan](project-page/dist/assets/dpseg-film-cover.jpg)](https://yurylee.github.io/DPSeg/en.html#video)

[Watch the 53-second film](https://yurylee.github.io/DPSeg/en.html#video) · [Cover, prediction and ground truth](project-page/dist/assets/film-mask-check.webp) · [Download MP4](https://yurylee.github.io/DPSeg/assets/project.mp4)

## Quick links

| Goal | Start here | What you get |
|---|---|---|
| View paper results | [Main results and ablations](#baselines-and-cumulative-ablations) · [Inference cost](#model-size-and-inference-cost) | Accuracy on 2,112 local test images and inference time on one A100. |
| Reproduce the paper model | [Installation](#installation) · [Inference](#inference-with-the-full-swin-large-model) · [Checksums](artifacts/protocols/dpseg_large.json) | Run S0–S4 on your own images. Full split evaluation requires the course archive. |
| Explore the demo | [Interactive gallery](https://yurylee.github.io/DPSeg/en.html#cases) · [Local preview](project-page/README.md) | Compare ground truth and three Swin-Large models across six scenes and ten close-ups. |
| Get presentation materials | [Report (PDF)](project-page/dist/assets/dpseg-report.pdf) · [Editable ablation table (Word)](docs/images/ablation_groups_current.docx) | The report, ablation table and project page are included in this repository. |

## Current configuration and results

The RGB-D base model was trained for 15 epochs and then frozen. The point head was trained for six epochs. At inference, the model processes the full image and four 640 × 640 corner tiles with 40% overlap. The merge strategy prioritizes reliable full-image candidates, handles potentially truncated tile masks, and uses agreement across views to choose among duplicates.

On the **2,112-image local test set** of synthetic electronic components, DPSeg improved **small-object mask AP (APₛ) from 0.4088 to 0.5287**, a **29.3% relative gain** over the course adaptation of DA-Fusion using the same RGB-D base weights. Overall mask AP rose from 0.8456 to 0.8875, a 4.95% relative gain. [Current local evaluation and five submission files](docs/results/course_ablation_swinl_current.md)

[Method details](docs/technical_route.md) · [Current model manifest](configs/dpseg_current.json) · [Documentation index](docs/README.md) · [Repository layout and deliverables](docs/project_layout.md)

## Task and evaluation

The task is single-class RGB-D instance segmentation of synthetic electronic components (`component`). Both the input images and output masks are 1024 × 1024 pixels. The training, validation, and local test splits contain **14,432**, **2,584**, and **2,112** images, respectively.

The primary metric is **COCO mask APₛ@[0.50:0.95]**. We also report small-object average recall (ARₛ) and overall mask AP. All three range from 0 to 1. An instance counts as small when its annotated mask covers 0 to 32² pixels in the original image, inclusive. Evaluation allows up to 100 predictions per image. The submission CSV has two columns, `image_id` and `PredictionString`, and encodes masks using COCO compressed run-length encoding (RLE). [Evaluation and submission format](docs/course_metric.md)

## Installation

The project was tested on Linux with Python 3.13.5, PyTorch 2.7.1, and Transformers 4.53.2. The earlier Swin-Tiny model was run on the project data with single-GPU inference and four-GPU point-head training. The current Swin-Large model was trained on two GPUs and evaluated on the full local test set.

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

The install command uses the TUNA PyPI mirror and unsets proxy variables for that command. Optional dependencies for downloading public initialization weights are in `requirements-download.txt`. Browser checks use `requirements-dev.txt`. For the supplementary UOIS/UOAIS evaluations and related checks, use `requirements-benchmark.txt` in the install command above to include the image-processing dependencies. [TUNA PyPI mirror](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)

## Model weights

Check the inference sources, architecture and pinned dependencies on CPU in a fresh checkout.

```bash
python tools/predict_dpseg.py check-manifest
```

Download the selected files from [Hugging Face · weights-v2](https://huggingface.co/Lemma456/DPSeg/tree/weights-v2/swin-large) into `pretrained/dpseg_weights/swin-large/`.

| Checkpoint | Used by |
|---|---|
| `dpseg_rgbd_swin_l_depth_e15.safetensors` | RGB-D base, S1–S4 |
| `dpseg_points_swin_l_e06.safetensors` | Matched point heads, S2–S4 |
| `dpseg_rgb_swin_l_e15.safetensors` | Independent RGB baseline, S0 only |

**Full DPSeg needs only the first two files.** The bundled configuration lets you run inference without the original training protocols or COCO initialization. The [Swin-Tiny + XYZ release](https://huggingface.co/Lemma456/DPSeg/tree/weights-v1) uses different weights and a separate CLI.

## Inference with the full Swin-Large model

Supply registered 1024 × 1024 RGB and single-channel uint16 camera-axis depth images. Use the actual metres per stored unit for `--depth-scale-m`. The example uses 0.0001. The invalid depth code defaults to zero.

```bash
python tools/predict_dpseg.py check-manifest --verify-weights
CUDA_VISIBLE_DEVICES=0 python tools/predict_dpseg.py pair \
  --rgb rgb.png --depth depth.png --depth-scale-m 0.0001 \
  --output outputs/pair
```

S4 is the default. Pass `--stage S0` through `--stage S4` to select a row of the table below. S0 reads RGB only. Choose a new output folder for each run. It contains `predictions.jsonl`, `submission.csv`, `csv_validation.json` and `run.json`. Only a complete test CSV is suitable for submission.

**With the course archive**, you can inspect two validation images or evaluate the complete labeled local test split.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/predict_dpseg.py dataset \
  --archive /path/to/blender.zip --split val --indices 0,644 --output outputs/examples

CUDA_VISIBLE_DEVICES=0 python tools/predict_dpseg.py dataset \
  --archive /path/to/blender.zip --split test --all --evaluate --output outputs/test
```

For the validation split, use `--split val` with a new output directory. Omit `--evaluate` to skip scoring. The course ZIP differs from Kaggle’s unlabeled test package. The optional `--overlap` settings (0, 0.2, 0.4, 0.6, 0.8) also change crop size at a fixed count of four tiles.

## Demo and paper materials

The [interactive gallery](https://yurylee.github.io/DPSeg/en.html#cases) presents precomputed RGB images, ground truth and three models. Select a crop, copy an instance link or zoom into the method diagram. [Local preview](project-page/README.md) · [Earlier Tiny demo](docs/demo_usage.md) · [Report and figures](docs/project_layout.md)

## Experimental results

### Baselines and cumulative ablations

All five configurations use Swin-Large and were evaluated on the 2,112 local test images. S0 is a separately fine-tuned RGB Mask2Former. S1–S4 share the same DA-Fusion base model adapted to the course dataset. Starting from S1, S2 adds point refinement, S3 adds probability-map refinement, and S4 also processes overlapping tiles. S4 merges candidates across views by prioritizing reliable full-image predictions, handling potentially truncated masks, and checking agreement across views.

| Method | APₛ ↑ | ARₛ ↑ | AP ↑ |
|---|---:|---:|---:|
| S0 · Mask2Former | 0.205838 | 0.293236 | 0.734611 |
| S1 · + RGB-D fusion (DA-Fusion) | 0.408797 | 0.481296 | 0.845626 |
| S2 · + Depth-aware point refinement | 0.403831 | 0.481031 | 0.862922 |
| S3 · + Depth-aware probability-map refinement | 0.476384 | 0.569641 | 0.886068 |
| **S4 · + Tiled inference (DPSeg)** | **0.528710** | **0.674606** | **0.887453** |

Adding point refinement to S1 reduced APₛ by 0.004966 and increased overall AP by 0.017296. Each difference measures the effect of enabling a module in that specific configuration. Compared with the adapted DA-Fusion baseline, full DPSeg gained 0.119913 in APₛ, 0.193310 in ARₛ, and 0.041826 in overall AP on the 0–1 scale.

Both base models use their final epoch-15 weights. S2–S4 share the epoch-6 depth-aware point head selected on the validation set. During full inference, candidate merging runs first, followed by point refinement in each candidate's source view and probability-map refinement in the original image. The final merging strategy was chosen after reviewing exploratory comparisons on the local test set. Scores for each merge strategy are listed in the [validation and Kaggle records](#validation-and-kaggle-submission-records).

[All five configurations and submission files](docs/results/course_ablation_swinl_current.md) · [Metrics CSV](docs/results/course_ablation_swinl_current.csv) · [Source JSON](docs/results/course_ablation_swinl_current.json) · [Seven supplementary baseline and module-removal configurations](docs/results/course_baselines_removal_current.md)

### Model size and inference cost

All five configurations ran independently on **one NVIDIA A100-PCIE-40GB GPU, in FP32, at batch size 1 and 1024×1024 input resolution**. After a five-image warm-up, each configuration processed the same 32 evenly spaced validation images in the same order for three runs, giving 96 timings per configuration. Full DPSeg processes the full image and four 640×640 tiles with 40% overlap. Its merging strategy includes full-image priority, truncation handling, and cross-view agreement.

| Configuration | Parameters (M) | Inference weights (MiB) | Mean time (ms/image) ↓ | FPS ↑ |
|---|---:|---:|---:|---:|
| S0 · Mask2Former | 215.502 | 826.23 | 418.5 | 2.39 |
| S1 · + RGB-D fusion (DA-Fusion) | 460.955 | 1766.71 | 850.9 | 1.18 |
| S2 · + Depth-aware point refinement | 461.205 | 1767.67 | 998.4 | 1.00 |
| S3 · + Depth-aware probability-map refinement | 461.205 | 1767.67 | 1185.7 | 0.84 |
| **S4 · + Tiled inference (DPSeg)** | 461.205 | 1767.67 | 4691.1 | 0.21 |

These timings use the same epoch-15 base weights and, for S2–S4, the same validation-selected epoch-6 depth-aware point head as the accuracy table. Parameter counts include frozen backbone parameters. Weight size covers the base checkpoint and, where used, the separate depth-aware point-head checkpoint. The optimizer state and unused standard point head are excluded. The depth-aware point head adds 249,858 parameters. Probability-map refinement and tiling add no trainable parameters.

Timing covers preprocessing, GPU forward passes, any tiling, merging and refinement, transfer of predictions to the CPU, and COCO RLE encoding. It excludes image reading and decoding, model loading, file writing, consistency checks, and AP evaluation. Peak GPU memory was not measured. FPS is measured per complete input image and equals 1,000 divided by the mean time in milliseconds. The timing runs used a validation subset and produced no new full-validation AP scores. The earlier merging strategy took 4794.0 ms/image under the conditions documented in the historical report. [Timing report](docs/results/course_efficiency_swinl_current.md) · [CSV](docs/results/course_efficiency_swinl_current.csv) · [JSON](docs/results/course_efficiency_swinl_current.json) · [Historical timing results](docs/results/course_efficiency_swinl.md)

Compared with full-image refinement alone (S3), adding four tiles increased APₛ from 0.4764 to 0.5287 and ARₛ from 0.5696 to 0.6746. Overall AP rose by about 0.0014. Mean time per image on one A100 increased from 1.19 to 4.69 seconds.

### Supplementary experiments

The following point-head comparison uses all 2,112 local test images. The Swin-Large base, four 640×640 tiles, merging strategy, and probability-map refinement are fixed. Both point heads use the same frozen RGB-D features. The depth-aware head additionally receives nine local depth features.

| Point-head configuration | APₛ ↑ | ARₛ ↑ | AP ↑ |
|---|---:|---:|---:|
| No point head | 0.519366 | 0.663216 | 0.873441 |
| Standard point head (epoch 6) | 0.520640 | 0.664380 | 0.876872 |
| Depth-aware point head (epoch 6) | **0.528710** | **0.674606** | **0.887453** |

With the same full inference pipeline, back-projecting depth to XYZ using camera intrinsics yielded **0.501000 APₛ** and **0.875379 overall AP**. Normalized axial depth Z yielded **0.528710 APₛ** and **0.887453 overall AP**. Each depth representation used its own trained weights, so the comparison captures the combined effects of the representation, preprocessing, and associated weights. [Five ablation groups and Word table](docs/results/course_ablation_groups_current.md) · [Module removal](docs/results/course_baselines_removal_current.md) · [Point-head types](docs/results/course_point_heads_swinl_current.md) · [Camera intrinsics and depth representation](docs/results/course_intrinsics_swinl_current.md)

- Four-tile experiments varied the tile size and overlap together, testing 0%, 20%, 40%, 60%, and 80% overlap. The default is 40%. [Four-tile overlap and size comparison](docs/results/course_overlap_swinl.md)
- Earlier experiments with score-first merging compared tile side lengths of 512, 640, and 768 pixels. [Historical tile-size comparison](docs/results/course_tile_size_swinl.md)
- The earlier comparison with official SAHI postprocessing includes the original settings and results. [SAHI postprocessing comparison](docs/results/course_sahi_merge.md)

Earlier experiments also compared backbones, depth representations, and merging strategies. [Supplementary experiments and historical configurations](docs/experiment_details.md) · [Early baselines](docs/results/ablation_background.md)

### Cross-dataset evaluation on OSD and OCID

This experiment uses **Swin-Tiny with XYZ inputs**, trained on UOAIS-Sim. The evaluation fixes the epoch-17 base model and epoch-4 depth-aware point head and uses 640×640 tiles, full-image priority during merging, source-view point refinement, and probability-map refinement. Evaluation covers 111 OSD images and 2,390 OCID images, including empty scenes.

| Dataset | Configuration | Region F ↑ | Boundary F ↑ | Fraction of objects with matched F > 0.75 ↑ |
|---|---|---:|---:|---:|
| OSD | DA-Fusion baseline | 69.40% | 57.49% | 82.07% |
| OSD | Original depth-aware point-head configuration | 58.30% | 47.85% | 76.26% |
| OSD | Same weights with updated inference | 55.52% | 44.96% | 76.56% |
| OCID | DA-Fusion baseline | 77.49% | 75.59% | 83.53% |
| OCID | Original depth-aware point-head configuration | 59.63% | 66.15% | 72.63% |
| OCID | Same weights with updated inference | 59.69% | 65.90% | 73.36% |

The UOIS evaluation protocol scores predictions at the original image size and requires confidence strictly greater than 0.5. Updated inference yielded lower boundary F than the original depth-aware point-head configuration on both datasets. DA-Fusion scored highest on all three metrics for both datasets. [Full-precision CSV on the 0–1 scale](docs/results/uoais_fixed_weights_retest.csv) · [Metric definitions](docs/metric_protocol.md)

### Validation and Kaggle submission records

Both configurations use the same Swin-Large weights. The full validation scores (2,584 images) and the Kaggle scores come from the earlier strategy that merged candidates by their original prediction scores. The current S4 strategy has been checked on one validation image.

| Swin-Large inference configuration | Local test APₛ / AP | Full validation APₛ / AP | Kaggle `rgb-d-333` public / private APₛ |
|---|---|---|---|
| Full-image priority, truncation handling, and cross-view agreement (current S4) | **0.528710 / 0.887453** | No full evaluation recorded | No successful team submission recorded for this configuration |
| Merge by original prediction score (previously submitted) | 0.525286 / 0.880289 | 0.702910 / 0.885717 | **0.56785 / 0.50782** (submission 57967712) |

[Previous merge strategy](docs/results/swinl_depth_no_k.md) · [Kaggle submission record](docs/results/kaggle_swinl_depth_no_k_rgb_d_333.json)

## Training, evaluation, and code

| Task | Entry point |
|---|---|
| Run inference or evaluation with the full Swin-Large model | [tools/predict_dpseg.py](tools/predict_dpseg.py) |
| Train Swin-Large with intrinsics-free depth | [tools/run_course_swinl_depth_no_k.py](tools/run_course_swinl_depth_no_k.py) |
| Train the base model or point head and evaluate the full system | [Base model](tools/run_course_depth_backbone.py) / [Point head and evaluation](tools/run_course_depth_backbone_system.py) |
| Train the RGB Mask2Former baseline | [tools/run_course_swinl_rgb.py](tools/run_course_swinl_rgb.py) |
| Verify and generate the main accuracy and efficiency tables | [tools/publish_course_cumulative_tables.py](tools/publish_course_cumulative_tables.py) |
| Retest fixed UOAIS weights | [tools/retest_dpseg_uoais_weights.py](tools/retest_dpseg_uoais_weights.py) |
| Browse modules, scripts, and earlier workflows | [Project layout](docs/project_layout.md) / [Script index](tools/README.md) |

The Swin-Large training scripts use the original experiment protocols and require the dataset, initialization weights, and configurations. The reproduction guide covers relocating the earlier Swin-Tiny weights, training the point head on four GPUs, and evaluating the full validation set. [Reproduction guide](docs/reproduction.md) · [Training protocols](artifacts/protocols)

### Repository checks

The [inference parity check](docs/results/dpseg_large_inference_check.json) compares two images per stage across S0–S4. All 683 predicted instances match the archived categories, masks, scores and ordering. This checks the weight conversion and inference path.

```bash
python -m unittest discover -s tests
node project-page/render.mjs --check
```

Integration tests requiring optional training assets, the course ZIP or previous experiment records report skips when those files are absent. Add `-v` for individual reasons. [Project page checks](project-page/README.md) · [Earlier verification record](docs/results/software_checks.json)

## Scope of the results

The course experiments used a fixed training budget and one random seed. The epoch-6 point head performed best among the checkpoints compared. Establishing convergence or statistical significance would require additional evidence. The main table reports cumulative ablations (S0–S4). All five configurations were evaluated on the full local test set and timed under the same protocol. Seven supplementary configurations examine the effects of removing individual modules.

The current merging strategy was selected after exploratory comparisons on the local test set. No full validation score for this strategy is available. Kaggle public leaderboard scores come from separate competition submissions.

The course adaptation differs from the original DA-Fusion configuration. Third-party code retains its respective licenses. The dataset is distributed through the course. [Method and implementation details](docs/dafusion_method_contract.md) · [Trained weights](docs/model_weights.md)
