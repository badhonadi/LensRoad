import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torchvision import models
from data_loader import test_loader, CLASSES
from model import DEVICE

# Load trained model
model = models.mobilenet_v2(weights=None)
model.classifier[1] = torch.nn.Linear(
    model.last_channel, len(CLASSES)
)

checkpoint = torch.load(
    "checkpoints/best_mobilenetv2.pth",
    map_location=DEVICE
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

# Load tuned thresholds
thresholds = torch.tensor(
    np.load("checkpoints/best_thresholds.npy"),
    dtype=torch.float32,
    device=DEVICE
)

# Output folder
output_dir = Path("results/false_positives")
output_dir.mkdir(parents=True, exist_ok=True)

fp_images = {name: [] for name in CLASSES}

with torch.no_grad():
    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        probabilities = torch.sigmoid(model(images))
        predictions = (
            probabilities >= thresholds.unsqueeze(0)
        ).int()

        for i in range(len(images)):
            for j, class_name in enumerate(CLASSES):

                if predictions[i, j] == 1 and labels[i, j] == 0:
                    fp_images[class_name].append(
                        (
                            images[i].cpu(),
                            probabilities[i, j].item()
                        )
                    )

# Visualize up to 10 false positives per class
for class_name, samples in fp_images.items():

    print(f"\n{class_name}: {len(samples)} False Positives")

    selected = samples[:10]

    if not selected:
        continue

    fig, axes = plt.subplots(
        2, 5, figsize=(15, 7)
    )
    axes = axes.flatten()

    for ax, (image, probability) in zip(axes, selected):

        # Reverse ImageNet normalization
        mean = torch.tensor(
            [0.485, 0.456, 0.406]
        ).view(3, 1, 1)

        std = torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(3, 1, 1)

        image = image * std + mean
        image = image.clamp(0, 1).permute(1, 2, 0)

        ax.imshow(image)
        ax.set_title(f"Probability: {probability:.2f}")
        ax.axis("off")

    for ax in axes[len(selected):]:
        ax.axis("off")

    plt.suptitle(f"False Positives - {class_name}")
    plt.tight_layout()

    filename = class_name.lower() + "_fp.png"
    plt.savefig(output_dir / filename, dpi=200)
    plt.close()

print("\nFalse Positive visualization completed!")
print("Check results/false_positives/")
