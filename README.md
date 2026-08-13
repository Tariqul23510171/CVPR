# Computer Vision and Pattern Recognition Projects

Selected coursework from the **Computer Vision and Pattern Recognition** course at **American International University-Bangladesh (AIUB)**. The repository presents two PyTorch projects covering custom CNN design, transfer learning, visual explanation, and pixel-level defect localization.

## Projects

| Project | Focus | Models and methods | Stored result |
|---|---|---|---|
| [Midterm — TrashNet Waste Classification](./midterm-trashnet-cnn/) | Six-class image classification | SimpleCNN, RegularizedCNN, augmentation, class-weighted loss | SimpleCNN: 73.61% best validation accuracy and 66.32% test accuracy |
| [Final — Industrial Defect Localization](./final-industrial-defect-localization/) | Grad-CAM versus supervised patch heatmaps on MVTec AD | MobileNetV3-Large, EfficientNet-B0, ShuffleNetV2; supplementary DenseNet121 and ConvNeXt-Tiny | Patch EfficientNet-B0: 0.4406 Dice and 0.9596 Pixel AUROC |

## Midterm — TrashNet Waste Classification with Custom CNNs

An end-to-end PyTorch classification experiment for cardboard, glass, metal, paper, plastic, and trash. It compares a baseline custom CNN with a Batch Normalization and Dropout variant using a 70/15/15 train, validation, and test protocol.

The stored experiment reports **73.61% best validation accuracy** and **66.32% test accuracy** for SimpleCNN.

[View Midterm Project](./midterm-trashnet-cnn/)

## Final — Grad-CAM vs Patch-Based Industrial Defect Localization

A controlled comparison of full-image classification with Grad-CAM and supervised patch-based heatmaps on seven MVTec AD categories. The work evaluates classification, localization, false positives, and computational efficiency. A separate supplementary notebook studies DenseNet121 and ConvNeXt-Tiny on four difficult categories.

The paper-reported main result is **0.4406 Dice** and **0.9596 Pixel AUROC** for Patch-Based EfficientNet-B0.

[View Final Project](./final-industrial-defect-localization/)

## Technical Areas Demonstrated

- Image classification and custom CNN design
- Transfer learning with ImageNet-pretrained backbones
- Data augmentation and class-imbalance handling
- Grad-CAM explainability
- Supervised patch sampling and sliding-window inference
- Pixel-level localization and threshold calibration
- Model-efficiency and runtime analysis

## Technologies

Python · PyTorch · Torchvision · NumPy · Pandas · OpenCV · Pillow · Matplotlib · Scikit-learn · Scikit-image · Google Colab · CUDA

> Results in this repository are historical stored notebook or paper-reported results. The experiments were not rerun during repository preparation.
