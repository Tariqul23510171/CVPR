# TrashNet Dataset Setup

The image dataset is not redistributed in this repository. The historical notebook expects a Google Drive archive named:

```text
/content/drive/MyDrive/dataset-resized.zip
```

After extraction, it detects a directory named `dataset-resized` containing one folder per class:

```text
dataset-resized/
├── cardboard/  # 403 images
├── glass/      # 501 images
├── metal/      # 410 images
├── paper/      # 594 images
├── plastic/    # 482 images
└── trash/      # 137 images
```

The stored total is **2,527 images**. Supported image extensions are JPG, JPEG, and PNG.

The notebook extracts the archive into `/content/trashnet_raw`, detects the class root, and creates a local `dataset_split/` directory with a reproducible 70/15/15 split using random state 42.

No authoritative download URL is recorded in the original notebook or supplied course material, so this repository intentionally does not provide an unverified source link. Users must obtain an appropriately licensed copy independently and confirm that its structure and counts match the historical experiment.
