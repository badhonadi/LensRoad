
import torch
import torch.nn as nn
from torchvision import models

from data_loader import CLASSES, train_loader


# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

NUM_CLASSES = len(CLASSES)

DEVICE = torch.device("cpu")


# ==========================================
# 2. LOAD PRETRAINED MOBILENETV2
# ==========================================

weights = models.MobileNet_V2_Weights.DEFAULT

model = models.mobilenet_v2(weights=weights)


# ==========================================
# 3. FREEZE BACKBONE
# ==========================================

for param in model.features.parameters():
    param.requires_grad = False


# ==========================================
# 4. REPLACE CLASSIFIER
# ==========================================

input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    input_features,
    NUM_CLASSES
)


# ==========================================
# 5. MOVE MODEL TO DEVICE
# ==========================================

model = model.to(DEVICE)


# ==========================================
# 6. LOSS FUNCTION
# ==========================================

criterion = nn.BCEWithLogitsLoss()


# ==========================================
# 7. OPTIMIZER
# ==========================================

optimizer = torch.optim.Adam(
    model.classifier.parameters(),
    lr=0.001
)


# ==========================================
# 8. TEST MODEL
# ==========================================

if __name__ == "__main__":

    print("\n========== LENROAD MODEL TEST ==========\n")

    print("Model: MobileNetV2")
    print("Device:", DEVICE)
    print("Number of classes:", NUM_CLASSES)

    print("\nClasses:")

    for class_name in CLASSES:
        print("-", class_name)

    images, labels = next(iter(train_loader))

    images = images.to(DEVICE)

    model.eval()

    with torch.no_grad():
        outputs = model(images)

    print("\n========== OUTPUT CHECK ==========")

    print("Input shape:", images.shape)
    print("Output shape:", outputs.shape)

    probabilities = torch.sigmoid(outputs)

    print("\nFirst image prediction probabilities:")

    for i, class_name in enumerate(CLASSES):
        print(
            f"{class_name}: "
            f"{probabilities[0][i].item():.4f}"
        )

    print("\nModel created successfully!")
