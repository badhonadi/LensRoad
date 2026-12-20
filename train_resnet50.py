
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = torch.device("cpu")

IMAGE_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 0.001

CLASSES = [
    "Cracks",
    "Damaged_Asphalt",
    "Open_Manhole",
    "Potholes",
    "Water_Filled_Potholes"
]

os.makedirs("models/resnet50", exist_ok=True)
os.makedirs("outputs/results", exist_ok=True)

print("=" * 55)
print("       LENSROAD - RESNET50 TRAINING")
print("=" * 55)

print("Device:", DEVICE)
print("Image Size:", IMAGE_SIZE)
print("Batch Size:", BATCH_SIZE)
print("Epochs:", EPOCHS)

# ==========================================
# 2. IMAGE TRANSFORMATION
# ==========================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==========================================
# 3. CUSTOM DATASET
# ==========================================

class RoadDataset(Dataset):

    def __init__(self, csv_file):

        self.data = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = row["image_path"]

        image = Image.open(image_path).convert("RGB")

        image = transform(image)

        labels = row[CLASSES].values.astype(np.float32)

        labels = torch.tensor(labels, dtype=torch.float32)

        return image, labels


# ==========================================
# 4. LOAD DATASETS
# ==========================================

train_dataset = RoadDataset(
    "dataset/processed/train.csv"
)

val_dataset = RoadDataset(
    "dataset/processed/validation.csv"
)

test_dataset = RoadDataset(
    "dataset/processed/test.csv"
)

print("\nDataset Loaded")

print("Training:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Testing:", len(test_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ==========================================
# 5. LOAD PRETRAINED RESNET50
# ==========================================

print("\nLoading pretrained ResNet50...")

weights = models.ResNet50_Weights.DEFAULT

model = models.resnet50(weights=weights)

# Freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False

# Replace final classification layer
input_features = model.fc.in_features

model.fc = nn.Linear(
    input_features,
    len(CLASSES)
)

model = model.to(DEVICE)

print("ResNet50 loaded successfully!")

# ==========================================
# 6. HANDLE CLASS IMBALANCE
# ==========================================

train_labels = train_dataset.data[CLASSES].values

positive = train_labels.sum(axis=0)
negative = len(train_labels) - positive

pos_weight = negative / np.maximum(positive, 1)

# Limit extreme weights for a stable baseline
pos_weight = np.clip(pos_weight, 1.0, 10.0)

pos_weight = torch.tensor(
    pos_weight,
    dtype=torch.float32
).to(DEVICE)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.Adam(
    model.fc.parameters(),
    lr=LEARNING_RATE
)

print("\nClass weights:", pos_weight.tolist())

# ==========================================
# 7. VALIDATION FUNCTION
# ==========================================

def evaluate(loader):

    model.eval()

    total_loss = 0

    all_targets = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            probabilities = torch.sigmoid(outputs)

            predictions = (
                probabilities >= 0.5
            ).int()

            all_targets.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

    y_true = np.array(all_targets)
    y_pred = np.array(all_predictions)

    avg_loss = total_loss / len(loader)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    exact_match = np.mean(
        np.all(y_true == y_pred, axis=1)
    )

    return (
        avg_loss,
        macro_f1,
        macro_precision,
        macro_recall,
        exact_match
    )


# ==========================================
# 8. TRAINING LOOP
# ==========================================

best_f1 = -1

history = []

for epoch in range(EPOCHS):

    model.train()

    # Keep frozen backbone BatchNorm layers in evaluation mode
    for module in [
        model.conv1,
        model.bn1,
        model.layer1,
        model.layer2,
        model.layer3,
        model.layer4
    ]:
        module.eval()

    running_loss = 0

    print("\n" + "=" * 45)
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print("=" * 45)

    for batch_index, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        if (batch_index + 1) % 50 == 0:
            print(
                f"Batch {batch_index + 1}/{len(train_loader)} "
                f"| Loss: {loss.item():.4f}"
            )

    train_loss = running_loss / len(train_loader)

    # Validation
    (
        val_loss,
        val_f1,
        val_precision,
        val_recall,
        val_exact_match
    ) = evaluate(val_loader)

    print("\nTraining Loss:", round(train_loss, 4))
    print("Validation Loss:", round(val_loss, 4))
    print("Validation Macro F1:", round(val_f1, 4))
    print("Validation Precision:", round(val_precision, 4))
    print("Validation Recall:", round(val_recall, 4))
    print("Validation Exact Match:", round(val_exact_match, 4))

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_macro_f1": val_f1,
        "val_precision": val_precision,
        "val_recall": val_recall
    })

    # Save best model
    if val_f1 > best_f1:

        best_f1 = val_f1

        torch.save({
            "model_state_dict": model.state_dict(),
            "classes": CLASSES,
            "image_size": IMAGE_SIZE,
            "epoch": epoch + 1,
            "val_macro_f1": val_f1
        }, "models/resnet50/best_resnet50.pth")

        print("\nBest model saved!")

    # Save history after each epoch
    pd.DataFrame(history).to_csv(
        "outputs/results/resnet50_training_history.csv",
        index=False
    )

# ==========================================
# 9. FINAL TEST EVALUATION
# ==========================================

print("\nLoading best ResNet50 model...")

checkpoint = torch.load(
    "models/resnet50/best_resnet50.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

(
    test_loss,
    test_f1,
    test_precision,
    test_recall,
    test_exact_match
) = evaluate(test_loader)

print("\n" + "=" * 55)
print("       RESNET50 FINAL TEST RESULTS")
print("=" * 55)

print("Test Loss:", round(test_loss, 4))
print("Macro F1:", round(test_f1, 4))
print("Macro Precision:", round(test_precision, 4))
print("Macro Recall:", round(test_recall, 4))
print("Exact Match Accuracy:", round(test_exact_match, 4))

print("\nBest Epoch:", checkpoint["epoch"])

# Save test results
test_results = pd.DataFrame([{
    "model": "ResNet50",
    "test_loss": test_loss,
    "macro_f1": test_f1,
    "macro_precision": test_precision,
    "macro_recall": test_recall,
    "exact_match_accuracy": test_exact_match
}])

test_results.to_csv(
    "outputs/results/resnet50_test_results.csv",
    index=False
)

print("\nTraining and evaluation completed!")
