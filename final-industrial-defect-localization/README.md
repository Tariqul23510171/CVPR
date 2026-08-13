# Grad-CAM versus Patch-Based Heatmaps for Lightweight Models in Industrial Defect Localization on MVTec AD

## Overview

This group-authored final project compares two practical approaches to industrial defect localization:

1. A full-image binary CNN classifier followed by Grad-CAM
2. A supervised patch classifier whose overlapping defect probabilities are reconstructed into a pixel-level heatmap

The purpose is a controlled comparison of global classifier explanations and local patch scoring—not a claim of a state-of-the-art anomaly-detection or segmentation system.

**Academic context:** Computer Vision and Pattern Recognition — Final Project, American International University-Bangladesh (AIUB)

## Authors

1. **Md. Tariqul Islam Sesir** — First Author; contributed leadership to learning-rate design and implementation
2. Md. Asif Uddin
3. Md. Samiul Alim Safayet
4. Md Rahidul Islam
5. S M Abdullah Shafi

This was group-authored work. The First Author designation does not imply sole authorship.

## Research Question

Can supervised local patch scoring produce more precise industrial defect localization than Grad-CAM explanations from a full-image classifier under a shared backbone and dataset setting?

Grad-CAM is used as an explanation/localization baseline rather than a segmentation network. The patch branch directly classifies local regions and averages overlapping patch scores into a heatmap.

## Dataset — MVTec AD

The main experiment uses seven categories:

`bottle`, `carpet`, `hazelnut`, `metal_nut`, `pill`, `toothbrush`, and `wood`

After file validation, the stored notebook reports **2,387 images**. The dataset itself is not included; see [data/README.md](./data/README.md) for the official links and expected setup.

## Experimental Protocol

This is a **supervised prototype protocol**, not the standard unsupervised MVTec AD protocol. Normal training images are retained for training, while approximately half of each defective test subtype is used to create a supervised defective-training subset. Remaining defects and normal test images form the evaluation set.

| Group | Stored images |
|---|---:|
| Normal training | 1,674 |
| Defective training | 270 |
| Evaluation | 443 |

Ground-truth masks are used for patch-label construction during training and for pixel-level evaluation. They are not used to generate test-time heatmaps.

## Method A — Full-Image CNN and Grad-CAM

- ImageNet-pretrained binary normal/defective classifier
- MobileNetV3-Large, EfficientNet-B0, and ShuffleNetV2 x1.0
- 224×224 input, batch size 32, five epochs
- AdamW, learning rate `1e-4`, weight decay `1e-4`
- Class-weighted cross-entropy with label smoothing when supported
- Cosine-annealing scheduler and mixed precision when CUDA is available
- Grad-CAM uses the defective-class score and the appropriate final convolutional block
- Activation maps are resized, normalized, smoothed, thresholded, and post-processed into binary masks

## Method B — Supervised Patch-Based CNN Heatmaps

- Images resized to 256×256
- 64×64 supervised patches
- 16,000 patch samples per epoch, 50% positive sampling ratio
- Batch size 64 and five epochs in the main notebook
- Mask-overlap threshold of 0.02 for positive patch labeling
- Positive-center, boundary, hard-negative, and edge-enriched normal sampling
- Horizontal and vertical flips, rotation, color jitter, Gaussian blur, and ImageNet normalization
- Overlapping sliding-window inference with strides 16 and 32
- Defect-probability accumulation and averaging in overlapping regions
- Heatmap normalization, Gaussian smoothing, quantile thresholding, morphological opening/closing, small-object removal, and largest-component filtering

## Thresholding and Scoring

Thresholds are calibrated from normal-reference heatmaps on a per-category basis. The stored ablations include Grad-CAM quantiles `0.990`, `0.995`, and `0.997`, plus patch quantiles `0.990`, `0.995`, `0.997`, and `0.999`. Patch image-level scoring also considers top-k ratios of 0.01, 0.05, and 0.10.

Lower thresholds can improve defect coverage while producing more false-positive pixels. Higher thresholds can create cleaner masks but miss parts of subtle defects; no single threshold is presented as universally optimal.

## Evaluation Metrics

- **Image level:** accuracy, macro-F1, image AUROC
- **Localization:** pixel AUROC, Dice, IoU, defect recall, false-positive pixel rate, area ratio
- **Efficiency:** parameters, trainable parameters, model size, MACs, runtime, FPS, and recorded GPU-memory usage

## Main Lightweight Experiment — Paper-Reported / Stored Results

These are historical notebook and paper results, not a fresh local reproduction.

| Method | Backbone | Image AUROC | Pixel AUROC | Dice | IoU | Defect recall | FP pixel rate |
|---|---|---:|---:|---:|---:|---:|---:|
| Grad-CAM | MobileNetV3-Large | 0.9057 | 0.7531 | 0.0781 | 0.0461 | 0.2486 | 0.1770 |
| Grad-CAM | EfficientNet-B0 | 0.9579 | 0.8587 | 0.1545 | 0.0970 | 0.4127 | 0.2479 |
| Grad-CAM | ShuffleNetV2 x1.0 | 0.9152 | 0.8417 | 0.2046 | 0.1371 | 0.3528 | 0.0405 |
| Patch-based | MobileNetV3-Large | 0.8297 | **0.9673** | 0.4298 | 0.3009 | 0.5736 | 0.0394 |
| **Patch-based** | **EfficientNet-B0** | **0.8608** | **0.9596** | **0.4406** | **0.3094** | **0.6268** | **0.0441** |
| Patch-based | ShuffleNetV2 x1.0 | 0.7839 | 0.9537 | 0.4093 | 0.2835 | 0.4772 | 0.0197 |

Patch-Based EfficientNet-B0 produced the strongest overall main lightweight localization result. Patch inference required approximately 137–152 ms/image in the stored environment, compared with approximately 20–29 ms/image for Grad-CAM, illustrating a localization-versus-runtime trade-off.

## Selected Stored Visualizations

The following PNGs were losslessly extracted from the main notebook's stored outputs without rerunning the experiment.

### Localization comparison — Bottle

![Bottle Grad-CAM and patch localization comparison](./results/figures/bottle_gradcam_vs_patch_localization.png)

### Localization comparison — Hazelnut

![Hazelnut Grad-CAM and patch localization comparison](./results/figures/hazelnut_gradcam_vs_patch_localization.png)

### Threshold and localization trade-offs

![MobileNetV3-Large patch threshold ablation](./results/figures/mobilenet_patch_threshold_ablation.png)

![Dice and false-positive localization trade-off](./results/figures/localization_dice_vs_false_positive_tradeoff.png)

## Supplementary Strong-Backbone Diagnostic Experiment

[`strong_backbone_diagnostic.ipynb`](./notebooks/strong_backbone_diagnostic.ipynb) separately evaluates DenseNet121 and ConvNeXt-Tiny on `toothbrush`, `wood`, `pill`, and `carpet`.

The stored diagnostic reports 1,259 validated images: 854 normal training, 158 defective training, and 247 evaluation images. It uses seed 42, 224×224 full-image inputs, five full-image epochs, 256×256 patch images, patch size 64, stride 16, 16,000 patch samples, and five patch epochs.

**Supplementary stored diagnostic result:** Patch-Based ConvNeXt-Tiny records Pixel AUROC `0.9817`, mean Dice `0.4452`, mean IoU `0.3188`, and defect recall approximately `0.6914`. These values are not replacements for the paper's main lightweight result.

The stored supplementary run encountered an implementation-level Grad-CAM backward-hook/in-place-operation error for DenseNet121, so the corresponding Grad-CAM result was not included in the final stored comparison. This is a recorded implementation limitation, not evidence of a scientific failure of DenseNet121.

## Repository Structure

```text
final-industrial-defect-localization/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── gradcam_vs_patch_lightweight.ipynb
│   └── strong_backbone_diagnostic.ipynb
├── paper/
│   └── gradcam_vs_patch_mvtec_ad.pdf
├── data/
│   └── README.md
└── results/
    └── figures/
```

## Installation

```bash
python -m venv .venv
python -m pip install -r final-industrial-defect-localization/requirements.txt
```

The main stored environment reported PyTorch 2.10.0 and Torchvision 0.25.0. Requirements are intentionally unpinned because complete historical package versions were not recorded.

## Dataset Setup and Running

Follow [data/README.md](./data/README.md), then open the selected notebook in Google Colab. The notebooks are preserved byte-for-byte and retain their historical Google Drive paths, saved checkpoints, and output-directory assumptions. Adjusting those paths for a new environment is the user's responsibility; the authoritative stored notebooks were not rewritten during repository preparation.

## Paper

The original group-authored paper is available at [paper/gradcam_vs_patch_mvtec_ad.pdf](./paper/gradcam_vs_patch_mvtec_ad.pdf).

## Limitations

- The supervised prototype split differs from standard unsupervised MVTec AD evaluation.
- Only seven of fifteen categories are used in the main experiment.
- Patch inference is slower than Grad-CAM and still produces excess predicted area in some categories.
- Results depend on patch size, stride, threshold quantile, scoring ratio, and post-processing.
- Stored results were preserved but not rerun during repository preparation.
