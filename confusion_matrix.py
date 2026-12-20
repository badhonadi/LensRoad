
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import models
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report

from data_loader import test_loader, CLASSES

# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = torch.device("cpu")

MODEL_PATH = Path("checkpoints/best_mobilenetv2.pth")
THRESHOLD_PATH = Path("checkpoints/best_thresholds.npy")

NUM_CLASSES = len(CLASSES)

# ==========================================
# 2. LOAD MODEL
# ==========================================

model = models.mobilenet_v2(weights=None)

input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    input_features,
    NUM_CLASSES
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])

model.to(DEVICE)
model.eval()

# ==========================================
# 3. LOAD TUNED THRESHOLDS
# ==========================================

thresholds = torch.tensor(
    np.load(THRESHOLD_PATH),
    dtype=torch.float32,
    device=DEVICE
)

print("\n========== CONFUSION MATRIX ANALYSIS ==========")

print("\nUsing Thresholds:")
for name, threshold in zip(CLASSES, thresholds):
    print(f"{name}: {threshold.item():.2f}")

# ==========================================
# 4. GET PREDICTIONS
# ==========================================

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        probabilities = torch.sigmoid(outputs)

        predictions = (
            probabilities >= thresholds.unsqueeze(0)
        ).int()

        all_predictions.append(predictions.cpu())
        all_labels.append(labels.int())

y_pred = torch.cat(all_predictions, dim=0).numpy()
y_true = torch.cat(all_labels, dim=0).numpy()

# ==========================================
# 5. PER-CLASS CONFUSION MATRIX
# ==========================================

print("\n========== PER-CLASS CONFUSION MATRIX ==========")

for i, class_name in enumerate(CLASSES):

    cm = confusion_matrix(
        y_true[:, i],
        y_pred[:, i],
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print(f"\n{class_name}")

    print(f"True Negative  (TN): {tn}")
    print(f"False Positive (FP): {fp}")
    print(f"False Negative (FN): {fn}")
    print(f"True Positive  (TP): {tp}")

# ==========================================
# 6. PLOT CONFUSION MATRICES
# ==========================================

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

axes = axes.flatten()

for i, class_name in enumerate(CLASSES):

    cm = confusion_matrix(
        y_true[:, i],
        y_pred[:, i],
        labels=[0, 1]
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted No", "Predicted Yes"],
        yticklabels=["Actual No", "Actual Yes"],
        ax=axes[i]
    )

    axes[i].set_title(class_name)
    axes[i].set_xlabel("Prediction")
    axes[i].set_ylabel("Actual")

# Remove unused sixth plot
fig.delaxes(axes[5])

plt.tight_layout()

Path("results").mkdir(exist_ok=True)

plt.savefig(
    "results/confusion_matrices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nConfusion matrix saved:")
print("results/confusion_matrices.png")

# ==========================================
# 7. FALSE POSITIVE / FALSE NEGATIVE SUMMARY
# ==========================================

print("\n========== ERROR ANALYSIS ==========")

for i, class_name in enumerate(CLASSES):

    cm = confusion_matrix(
        y_true[:, i],
        y_pred[:, i],
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print(f"\n{class_name}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")

    if fp > fn:
        print("Main issue: More False Positives")
    elif fn > fp:
        print("Main issue: More False Negatives")
    else:
        print("False Positives and False Negatives are equal")

# ==========================================
# 8. CLASSIFICATION REPORT
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=CLASSES,
        zero_division=0
    )
)

print("\nAnalysis completed successfully!")
