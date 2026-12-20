
import torch
import numpy as np
from sklearn.metrics import f1_score
from model import model, DEVICE
from data_loader import val_loader, CLASSES

# Load best trained model
checkpoint = torch.load(
    "checkpoints/best_mobilenetv2.pth",
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])

model.to(DEVICE)
model.eval()

all_probs = []
all_labels = []

# Collect validation predictions
with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(DEVICE)

        outputs = model(images)
        probabilities = torch.sigmoid(outputs)

        all_probs.append(probabilities.cpu().numpy())
        all_labels.append(labels.numpy())

all_probs = np.vstack(all_probs)
all_labels = np.vstack(all_labels)

print("\n========== LENROAD THRESHOLD TUNING ==========")

best_thresholds = []

for i, class_name in enumerate(CLASSES):
    best_f1 = 0
    best_threshold = 0.5

    for threshold in np.arange(0.10, 0.91, 0.01):
        predictions = (all_probs[:, i] >= threshold).astype(int)

        score = f1_score(
            all_labels[:, i],
            predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    best_thresholds.append(best_threshold)

    print(f"\n{class_name}")
    print(f"Best Threshold: {best_threshold:.2f}")
    print(f"Validation F1:  {best_f1:.4f}")

print("\n========== FINAL THRESHOLDS ==========")
for name, threshold in zip(CLASSES, best_thresholds):
    print(f"{name}: {threshold:.2f}")

np.save("checkpoints/best_thresholds.npy",
        np.array(best_thresholds))

print("\nThreshold tuning completed!")
