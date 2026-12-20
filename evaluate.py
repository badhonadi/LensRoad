
import torch
import torch.nn as nn
import numpy as np
from torchvision import models
from pathlib import Path

from data_loader import test_loader, CLASSES

# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = torch.device("cpu")

MODEL_PATH = Path("checkpoints/best_mobilenetv2.pth")
THRESHOLD_PATH = Path("checkpoints/best_thresholds.npy")

NUM_CLASSES = len(CLASSES)

# ==========================================
# 2. LOAD MODEL ARCHITECTURE
# ==========================================

model = models.mobilenet_v2(weights=None)

input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    input_features,
    NUM_CLASSES
)

# Load trained checkpoint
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

thresholds = np.load(THRESHOLD_PATH)

thresholds = torch.tensor(
    thresholds,
    dtype=torch.float32,
    device=DEVICE
)

print("\n========== TUNED THRESHOLDS ==========")

for name, threshold in zip(CLASSES, thresholds):
    print(f"{name}: {threshold.item():.2f}")

# ==========================================
# 4. EVALUATION
# ==========================================

criterion = nn.BCEWithLogitsLoss()

all_predictions = []
all_labels = []

total_loss = 0.0

print("\n========== LENROAD TEST EVALUATION ==========")

print("Model: MobileNetV2")
print("Test images:", len(test_loader.dataset))
print("Thresholds: Class-wise tuned")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)

        probabilities = torch.sigmoid(outputs)

        # Apply separate threshold for each class
        predictions = (
            probabilities >= thresholds.unsqueeze(0)
        ).int()

        all_predictions.append(predictions.cpu())
        all_labels.append(labels.int().cpu())

# Combine all batches
y_pred = torch.cat(all_predictions, dim=0)
y_true = torch.cat(all_labels, dim=0)

test_loss = total_loss / len(test_loader.dataset)

# ==========================================
# 5. CALCULATE PER-CLASS METRICS
# ==========================================

print("\n========== PER-CLASS RESULTS ==========")

all_precision = []
all_recall = []
all_f1 = []

total_tp = 0
total_fp = 0
total_fn = 0

for i, class_name in enumerate(CLASSES):

    tp = ((y_pred[:, i] == 1) & (y_true[:, i] == 1)).sum().item()

    fp = ((y_pred[:, i] == 1) & (y_true[:, i] == 0)).sum().item()

    fn = ((y_pred[:, i] == 0) & (y_true[:, i] == 1)).sum().item()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    all_precision.append(precision)
    all_recall.append(recall)
    all_f1.append(f1)

    total_tp += tp
    total_fp += fp
    total_fn += fn

    support = y_true[:, i].sum().item()

    print(f"\n{class_name}")
    print(f"  Threshold: {thresholds[i].item():.2f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-score:  {f1:.4f}")
    print(f"  Support:   {support}")

# ==========================================
# 6. OVERALL METRICS
# ==========================================

micro_precision = (
    total_tp / (total_tp + total_fp)
    if (total_tp + total_fp) > 0 else 0.0
)

micro_recall = (
    total_tp / (total_tp + total_fn)
    if (total_tp + total_fn) > 0 else 0.0
)

micro_f1 = (
    2 * micro_precision * micro_recall /
    (micro_precision + micro_recall)
    if (micro_precision + micro_recall) > 0 else 0.0
)

macro_precision = sum(all_precision) / NUM_CLASSES
macro_recall = sum(all_recall) / NUM_CLASSES
macro_f1 = sum(all_f1) / NUM_CLASSES

exact_match = (
    (y_pred == y_true).all(dim=1).float().mean().item()
)

# ==========================================
# 7. FINAL REPORT
# ==========================================

print("\n========== OVERALL TEST RESULTS ==========")

print(f"Test Loss:       {test_loss:.4f}")

print("\nMicro Average:")
print(f"Precision:       {micro_precision:.4f}")
print(f"Recall:          {micro_recall:.4f}")
print(f"F1-score:        {micro_f1:.4f}")

print("\nMacro Average:")
print(f"Precision:       {macro_precision:.4f}")
print(f"Recall:          {macro_recall:.4f}")
print(f"F1-score:        {macro_f1:.4f}")

print(f"\nExact Match Accuracy: {exact_match:.4f}")

print("\nEvaluation completed successfully!")
