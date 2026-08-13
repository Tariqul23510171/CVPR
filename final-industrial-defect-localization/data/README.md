# MVTec AD Dataset Setup

This project uses the **MVTec Anomaly Detection Dataset (MVTec AD)**. The dataset and its multi-gigabyte archives are not redistributed in this repository.

- [Official MVTec AD page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
- [Official download page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads)

Review the official terms and citation guidance before downloading or using the dataset.

## Main Lightweight Experiment

The historical notebook searches Google Drive for either:

```text
/content/drive/MyDrive/mvtec_anomaly_detection.tar.xz
```

or individual category archives such as `bottle.tar.xz`. It extracts data under `/content/mvtec_ad` and uses:

```text
bottle
carpet
hazelnut
metal_nut
pill
toothbrush
wood
```

Each category must retain the official MVTec structure:

```text
category/
├── train/
│   └── good/
├── test/
│   ├── good/
│   └── defect_type/
└── ground_truth/
    └── defect_type/
```

## Supplementary Diagnostic

The strong-backbone notebook expects separate archives for:

```text
toothbrush.tar.xz
wood.tar.xz
pill.tar.xz
carpet.tar.xz
```

The notebooks preserve their historical Google Colab and Drive configuration. Dataset archives, extracted images, generated checkpoints, and result tables should remain outside Git and are covered by the root `.gitignore`.

## Protocol Note

The project uses a supervised prototype protocol. Approximately half of the defective test images within each defect subtype are used for supervised defect training; the remaining defective images and official normal test images form the evaluation set. This differs from the standard unsupervised MVTec AD protocol and should be retained when interpreting or reproducing the stored results.
