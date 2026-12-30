# LensRoad
### AI-Powered Road Damage Assessment and Smart Civic Complaint Routing System

LensRoad's goal is to support road-damage assessment and smart civic complaint routing. The currently implemented repository is the image-classification and research pipeline; backend/frontend complaint routing is planned and is not yet implemented.

The classifier identifies different types of road damage from images. A single image may contain multiple damage categories, allowing more than one type of road damage to be detected simultaneously.

## Supported Damage Categories

The model identifies five road damage categories:

- Cracks
- Damaged_Asphalt
- Potholes
- Water_Filled_Potholes
- Open_Manhole

## Current Implementation

MobileNetV2 is the currently implemented deep learning model. It uses an ImageNet-pretrained MobileNetV2 backbone with frozen feature extraction layers and a trainable five-output classification head.

The project uses:

- **Framework:** PyTorch
- **Model:** MobileNetV2
- **Learning approach:** Transfer Learning
- **Classification type:** Multi-label classification
- **Loss function:** `BCEWithLogitsLoss`
- **Optimizer:** Adam
- **Input image size:** 224 × 224
- **Training device:** CPU
- **Training duration:** 5 epochs

Since this is a multi-label classification task, the model uses independent sigmoid outputs rather than softmax.

ResNet50, EfficientNetB0, and DenseNet121 are planned future model implementations. They are not currently available in the training code.

## Project Status

### Completed

- COCO-format dataset preparation, class reporting, and a script for removing the configured duplicate image annotation while preserving the original annotation file.
- Iterative multi-label stratified train/validation/test split (target ratio 70:15:15); the current local split contains 2,212 train, 470 validation, and 471 test images.
- MobileNetV2 transfer learning with a frozen pretrained feature backbone, a five-output classifier, sigmoid probabilities, and `BCEWithLogitsLoss`.
- Five-epoch training with the best checkpoint selected by validation loss.
- Validation-based per-class F1 threshold tuning and test-set evaluation.
- One-vs-rest confusion-matrix analysis and its current visualization.

### Ongoing

- The 522 training-set crack candidates have been reviewed in rank batches. The consolidated first-pass decisions are **41 YES, 238 NO, and 243 UNCERTAIN**. These are reviewer decisions about possible missing Crack labels, not model test-set metrics.
- The 41 first-pass YES candidates received a separate follow-up review. The current follow-up CSV records **19 YES, 10 NO, and 12 UNCERTAIN**. The 19 YES cases are marked for annotation addition or boundary refinement, but the COCO annotation JSON has not yet been modified.

### Planned

- Verify and, where appropriate, correct the COCO polygon/bounding-box annotations for confirmed cases.
- Retrain and reevaluate the classifier only after any annotation corrections are completed and validated.
- Implement segmentation-based damage-area estimation.
- Build backend/frontend integration for civic complaint routing and complete system testing.
- Compare MobileNetV2 with planned ResNet50, EfficientNetB0, and DenseNet121 implementations.

## Dataset Workflow

The dataset is expected in COCO annotation format.

Place the training images and `_annotations.coco.json` inside:

```text
dataset/
└── train/
    ├── images...
    └── _annotations.coco.json
```

### 1. Dataset Cleaning

The `clean_duplicate.py` script identifies the configured duplicate image and creates a cleaned annotation file without modifying the original annotation file.

```bash
python clean_duplicate.py
```

The cleaned annotation file is saved as:

```text
dataset/train/_annotations.coco.cleaned.json
```

### 2. Dataset Splitting

Run `split_dataset.py` to divide the cleaned dataset into training, validation, and testing sets.

The script uses iterative multi-label stratification to preserve class distributions across the splits.

**Split ratio:**

| Split | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

The script creates the following structure:

```text
dataset_split/
├── train/
├── val/
└── test/
```

Each split contains its corresponding images and COCO annotation file.

The splitting process also checks image ID overlap and verifies that all images are accounted for.

The current local split summary is recorded in [results/dataset_preparation/dataset_split_summary.csv](results/dataset_preparation/dataset_split_summary.csv). The raw dataset and split image folders are not tracked in Git.

## Installation

Make sure Python 3 is installed.

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## Training and Evaluation

Run the following commands from the project root directory.

### Step 1: Clean the Dataset

If the configured duplicate image is present:

```bash
python clean_duplicate.py
```

### Step 2: Split the Dataset

```bash
python split_dataset.py
```

### Step 3: Train the Model

```bash
python train.py
```

The training script selects the best checkpoint based on validation loss and saves it to:

```text
checkpoints/best_mobilenetv2.pth
```

### Step 4: Tune Classification Thresholds

```bash
python tune_thresholds.py
```

This script finds a separate F1-based classification threshold for each class using the validation set.

The thresholds are saved to:

```text
checkpoints/best_thresholds.npy
```

### Step 5: Evaluate the Model

```bash
python evaluate.py
```

The evaluation script loads the trained checkpoint and tuned thresholds and reports:

- Per-class Precision, Recall, and F1-score
- Micro-average Precision, Recall, and F1-score
- Macro-average Precision, Recall, and F1-score
- Exact-match accuracy
- Test loss

## Single-Image Prediction and Visual Report

After training, threshold tuning, and evaluation, the saved MobileNetV2 checkpoint can be used to classify a new road image.

### Terminal prediction

Place an image in the project folder (or provide its full/relative path), then run:

```bash
python predict.py my_roads_image.jpg
```

The script reports the probability and tuned threshold for each of the five damage classes, and lists the classes that cross their thresholds.

### HTML visual report

To generate a visual report containing the input image, class probabilities, probability bars, thresholds, and detected classes, run:

```bash
python predict_report.py my_roads_image.jpg
```

The report is saved under:

```text
results/prediction_reports/my_roads_image_prediction_report.html
```

Open the HTML file in a web browser. The report embeds the input image, so it can be viewed independently.

**Important:** The displayed probabilities are image-level classification scores, not percentages of road area damaged. The current classifier does not draw damage boundaries or calculate damaged-road area. Images outside the dataset can be used for demonstrations, but their predictions are not formal test-set accuracy measurements.

## Current Model Performance

The following results were produced by running the current `evaluate.py` against the local 471-image test split and the saved MobileNetV2 checkpoint. Thresholds were selected on the validation split. The captured report is available at [results/evaluation/test_evaluation.md](results/evaluation/test_evaluation.md).

| Class | Threshold | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|---:|
| Cracks | 0.14 | 31.03% | 77.78% | 44.37% | 81 |
| Damaged_Asphalt | 0.33 | 53.23% | 85.94% | 65.74% | 192 |
| Potholes | 0.32 | 44.16% | 67.55% | 53.40% | 151 |
| Water_Filled_Potholes | 0.26 | 65.69% | 77.59% | 71.15% | 116 |
| Open_Manhole | 0.11 | 82.35% | 73.68% | 77.78% | 19 |

| Aggregate metric | Test result |
|---|---:|
| Macro Precision | 55.29% |
| Macro Recall | 76.51% |
| Macro F1-score | 62.49% |
| Micro Precision | 48.33% |
| Micro Recall | 77.64% |
| Micro F1-score | 59.57% |
| Exact-match Accuracy | 23.99% |
| Test Loss | 0.3861 |

These results describe the current experiment and may change after annotation correction, retraining, or dataset updates.

## Confusion Matrix Analysis

The project includes a `confusion_matrix.py` script to evaluate class-wise prediction behavior using one-vs-rest confusion matrices.

Run:

```bash
python confusion_matrix.py
```

The generated confusion matrix visualization is saved under:

```text
results/confusion_matrices.png
```

The checked-in [confusion matrix image](results/confusion_matrices.png) was generated after the current checkpoint and tuned thresholds were saved.

## Annotation Audit

A training annotation audit workflow identifies candidate images where the model predicts Cracks but the existing image-level COCO labels do not include Cracks. This creates candidates for human review; it does not prove that the model is correct or that an annotation is missing.

The first-pass audit covers all **522 candidates**. The consolidated decisions are **41 YES, 238 NO, and 243 UNCERTAIN** for `Missing_Crack_Annotation`.

The 41 first-pass YES candidates were then reviewed separately. The current follow-up CSV records **19 YES, 10 NO, and 12 UNCERTAIN**. For the 19 follow-up YES cases, the CSV records 6 `ADD_CRACK_ANNOTATION` and 13 `REFINE_BOUNDARY` actions. These are review outcomes/recommendations only: no COCO JSON polygon edits or annotation-correction retraining have been completed yet.

The reviewed training batches and follow-up review evidence are maintained under:

```text
results/training_annotation_audit/
```

The full 522-row candidate file is not included as completed review evidence because 252 rows are unreviewed. A separate 30-row manual audit is retained at `results/manual_audit/manual_audit.csv`; it is not part of the 270/522 training-candidate count.

## Project Structure

```text
LensRoad/
├── dataset/
├── dataset_split/
├── checkpoints/
├── data_loader.py
├── clean_duplicate.py
├── split_dataset.py
├── model.py
├── train.py
├── tune_thresholds.py
├── evaluate.py
├── confusion_matrix.py
├── predict.py
├── predict_report.py
├── training_annotation_audit.py
├── training_annotation_audit_rank31_60.py
├── training_annotation_audit_rank61_90.py
├── training_annotation_audit_rank91_120.py
├── training_annotation_audit_rank121_150.py
├── training_annotation_audit_rank151_180.py
├── training_annotation_audit_rank181_210.py
├── training_annotation_audit_rank211_240.py
├── training_annotation_audit_rank241_270.py
├── class_report.csv
├── duplicate_report.csv
├── results/
│   ├── confusion_matrices.png
│   ├── dataset_preparation/dataset_split_summary.csv
│   ├── evaluation/test_evaluation.md
│   ├── prediction_reports/
│   │   └── *_prediction_report.html
│   └── training_annotation_audit/
│       ├── audit_summary.csv
│       └── training_audit_rank*_*.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Current Limitations and Future Work

- The current implementation uses MobileNetV2 only.
- ResNet50, EfficientNetB0, and DenseNet121 are planned for future comparison.
- The current model performs image-level multi-label classification; it does not generate pixel-level damage segmentation masks.
- The manual audit has identified follow-up cases, but confirmed COCO polygon edits and retraining have not yet been completed.
- The current classifier performs image-level multi-label classification only; segmentation-based damage-area estimation is not implemented.
- Backend/frontend civic complaint routing and end-to-end system testing are not yet implemented.

## Repository Notes

The raw dataset, `dataset_split/` image folders, virtual environment, and trained model checkpoints are not included in the repository. Generated contact sheets and temporary visualizations are excluded; selected final evaluation and annotation-audit evidence may be retained. Prediction HTML reports are generated locally under `results/prediction_reports/`.

Users must provide the dataset locally and run the training workflow to generate the checkpoint and threshold files.

For reproducibility, use the same dataset structure and follow the commands described above.
