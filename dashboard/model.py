"""
LensRoad Model Architecture Module
Defines the MobileNetV2 multi-label road damage classification architecture
matching the trained LensRoad checkpoint.
"""

import torch.nn as nn
from torchvision import models

CLASSES = [
    "Cracks",
    "Damaged_Asphalt",
    "Potholes",
    "Water_Filled_Potholes",
    "Open_Manhole",
]

NUM_CLASSES = len(CLASSES)
IMAGE_SIZE = 224

# Validation-tuned per-class thresholds (fallback reference; runtime loads checkpoints/best_thresholds.npy)
DEFAULT_THRESHOLDS = {
    "Cracks": 0.14,
    "Damaged_Asphalt": 0.33,
    "Potholes": 0.32,
    "Water_Filled_Potholes": 0.26,
    "Open_Manhole": 0.11,
}


def build_mobilenetv2(num_classes: int = NUM_CLASSES) -> nn.Module:
    """
    Re-create the exact MobileNetV2 architecture used during LensRoad training.
    Replaces the final linear classifier layer to output logits for 5 classes.
    """
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model
