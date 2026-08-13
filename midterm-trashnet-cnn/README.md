# TrashNet Waste Classification with Custom CNNs

## Overview

This midterm project develops and compares two custom convolutional neural networks for classifying waste images into six TrashNet categories. It covers dataset preparation, augmentation, class-imbalance handling, model training, held-out evaluation, and checkpoint preservation using PyTorch.

**Academic context:** Computer Vision and Pattern Recognition — Midterm Project, American International University-Bangladesh (AIUB)

## Dataset

The stored notebook uses **2,527 images** across six categories:

| Class | Images |
|---|---:|
| cardboard | 403 |
| glass | 501 |
| metal | 410 |
| paper | 594 |
| plastic | 482 |
| trash | 137 |

The dataset itself is not redistributed. See [data/README.md](./data/README.md) for the expected structure and historical Colab configuration.

## Dataset Split

The notebook creates a reproducible per-class split with `random_state=42`.

| Split | Ratio | Stored images |
|---|---:|---:|
| Training | 70% | 1,765 |
| Validation | 15% | 379 |
| Test | 15% | 383 |

## Preprocessing and Augmentation

- Resize images to 128×128
- Load split folders with PyTorch `ImageFolder`
- Use `DataLoader` with batch size 32
- Normalize with mean and standard deviation `[0.5, 0.5, 0.5]`
- Training augmentation: random horizontal flip, rotation up to 15°, and color jitter with brightness, contrast, and saturation set to 0.2
- Validation and test images are resized, converted to tensors, and normalized without random augmentation

## CNN Architectures

### SimpleCNN

The baseline contains three convolutional stages:

```text
Conv 3→32 → ReLU → MaxPool
Conv 32→64 → ReLU → MaxPool
Conv 64→128 → ReLU → MaxPool
Flatten → Linear 32768→256 → ReLU → Linear 256→6
```

Trainable parameters: **8,483,654**

### RegularizedCNN

The comparison model retains the three-stage structure, adds Batch Normalization after each convolution, and applies Dropout (`p=0.5`) before the six-class output layer.

Trainable parameters: **8,484,102**

## Class-Imbalance Handling

Inverse-frequency class weights are calculated from the training split and supplied to `CrossEntropyLoss`. The underrepresented `trash` class consequently receives the largest weight. The project does not use oversampling or SMOTE.

## Training Configuration

| Setting | Value |
|---|---|
| Epochs | 15 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Class-weighted cross-entropy |
| Scheduler | StepLR |
| Scheduler step size | 5 |
| Scheduler gamma | 0.5 |
| Device | CUDA when available, otherwise CPU |

## Evaluation

The notebook records training and validation loss and accuracy, test loss and accuracy, class-wise precision/recall/F1, classification reports, confusion matrices, and training-history plots.

## Stored Notebook Results

These values are historical outputs preserved in the notebook; they were not rerun during repository preparation.

| Model | Best validation accuracy | Test accuracy |
|---|---:|---:|
| SimpleCNN | 73.61% | 66.32% |
| RegularizedCNN | 55.67% | 51.44% |

For SimpleCNN:

- Macro F1: `0.6580`
- Weighted F1: `0.6626`
- Paper: precision `0.8140`, recall `0.7778`, F1 `0.7955`
- Cardboard: F1 `0.7869`
- Plastic: precision `0.5932`, recall `0.4795`, F1 `0.5303`

Under this configuration, the baseline SimpleCNN generalized better than the more strongly regularized model.

## Trained Model

[`checkpoints/best_trashnet_cnn.pth`](./checkpoints/best_trashnet_cnn.pth) is the notebook's saved **SimpleCNN state dictionary**. Load it into the exact `SimpleCNN` definition in the notebook with six output classes:

```python
model = SimpleCNN(num_classes=6)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model.eval()
```

The checkpoint structure was statically verified against the model definition. Live local inference was not performed because PyTorch and the TrashNet dataset were unavailable during repository preparation.

## Repository Structure

```text
midterm-trashnet-cnn/
├── README.md
├── requirements.txt
├── notebooks/
│   └── trashnet_cnn_classification.ipynb
├── checkpoints/
│   └── best_trashnet_cnn.pth
└── data/
    └── README.md
```

## Installation and Usage

```bash
python -m venv .venv
python -m pip install -r midterm-trashnet-cnn/requirements.txt
```

Prepare `dataset-resized.zip` as described in [data/README.md](./data/README.md), then open the notebook in Google Colab or adapt its documented dataset configuration for a local environment. The notebook is retained as the authoritative historical experiment and still contains its original Colab paths and stored outputs.

## Limitations

- The dataset is relatively small and imbalanced.
- Material categories can have substantial visual overlap and within-class variation.
- The saved checkpoint depends on the notebook's exact SimpleCNN architecture.
- Results represent one stored experimental run rather than a broad benchmark.
