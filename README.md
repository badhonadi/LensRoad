# LensRoad

LensRoad is a multi-label image classification project for identifying road
damage. Each image can have more than one of the following labels:

- Cracks
- Damaged_Asphalt
- Potholes
- Water_Filled_Potholes
- Open_Manhole

## Current implementation

MobileNetV2 is the model currently implemented. It uses a pretrained
MobileNetV2 backbone with frozen feature layers and a five-output classifier.
Training uses `BCEWithLogitsLoss`; the current model configuration runs on the
CPU.

ResNet50, EfficientNetB0, and DenseNet121 are planned future model
implementations and are not currently available in the training code.

## Dataset workflow

The dataset is expected in COCO annotation format. Place the training images
and `_annotations.coco.json` under `dataset/train/`. If the known duplicate
image is present, `clean_duplicate.py` can write a cleaned annotation file
without changing the original. The splitting script expects that cleaned file
at `dataset/train/_annotations.coco.cleaned.json`.

Run `split_dataset.py` to create `dataset_split/train/`, `dataset_split/val/`,
and `dataset_split/test/`. It uses iterative multi-label stratification to
create a 70% training, 15% validation, and 15% test split, and writes a COCO
annotation file for each split. The script checks that image IDs do not overlap
and that all images are included.

## Installation

Use Python 3 and install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

## Training and evaluation

If the configured duplicate image is present in the source dataset, clean its
annotation record first:

```bash
python clean_duplicate.py
```

Then, from the project root, split the dataset, train the model, tune class
thresholds, and evaluate:

```bash
python split_dataset.py
python train.py
python tune_thresholds.py
python evaluate.py
```

Training selects the best validation-loss checkpoint and saves it to
`checkpoints/best_mobilenetv2.pth`. `tune_thresholds.py` uses the validation
split to find a separate F1-based threshold for each class and saves the
thresholds to `checkpoints/best_thresholds.npy`. `evaluate.py` loads both files
and reports per-class precision, recall, and F1, along with micro/macro
averages, exact-match accuracy, and test loss.

The dataset and trained model checkpoints are not included in the repository.
Provide the dataset locally; training creates the checkpoint and threshold
files under `checkpoints/`.