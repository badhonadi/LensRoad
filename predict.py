from pathlib import Path
import argparse
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# LensRoad configuration
CLASSES = [
    "Cracks",
    "Damaged_Asphalt",
    "Potholes",
    "Water_Filled_Potholes",
    "Open_Manhole",
]

IMAGE_SIZE = 224
DEVICE = torch.device("cpu")

PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_DIR / "checkpoints" / "best_mobilenetv2.pth"
THRESHOLDS_PATH = PROJECT_DIR / "checkpoints" / "best_thresholds.npy"

# Same ImageNet normalization used during training
preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def build_model():
    """Re-create the MobileNetV2 architecture used by LensRoad."""
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(CLASSES))
    return model


def load_checkpoint(model):
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Make sure checkpoints/best_mobilenetv2.pth exists."
        )

    # This project checkpoint stores weights under model_state_dict.
    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH, map_location=DEVICE, weights_only=False
        )
    except TypeError:
        # Compatibility with older PyTorch versions
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # Handle checkpoints saved from DataParallel, if present.
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {key.replace("module.", "", 1): value
                      for key, value in state_dict.items()}

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def load_thresholds():
    if not THRESHOLDS_PATH.exists():
        raise FileNotFoundError(
            f"Threshold file not found: {THRESHOLDS_PATH}\n"
            "Make sure checkpoints/best_thresholds.npy exists."
        )

    thresholds = np.load(THRESHOLDS_PATH)
    thresholds = np.asarray(thresholds, dtype=np.float32).reshape(-1)

    if len(thresholds) != len(CLASSES):
        raise ValueError(
            f"Expected {len(CLASSES)} thresholds, but found {len(thresholds)}."
        )
    return thresholds


def predict(image_path, model, thresholds):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Could not open image: {image_path}\n{exc}") from exc

    input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.sigmoid(logits).squeeze(0).cpu().numpy()

    predictions = probabilities >= thresholds
    return probabilities, predictions


def main():
    parser = argparse.ArgumentParser(
        description="Predict road-damage classes in a LensRoad image."
    )
    parser.add_argument(
        "image",
        help="Path to a road image, e.g. test_road.jpg",
    )
    args = parser.parse_args()

    try:
        model = build_model()
        model = load_checkpoint(model)
        thresholds = load_thresholds()
        probabilities, predictions = predict(args.image, model, thresholds)

        print("\n========== LENSROAD PREDICTION ==========")
        print(f"Image: {Path(args.image).resolve()}")
        print(f"Model: MobileNetV2")
        print(f"Device: {DEVICE}")
        print("\nClass probabilities and tuned thresholds:")

        for class_name, probability, threshold, predicted in zip(
            CLASSES, probabilities, thresholds, predictions
        ):
            status = "DETECTED" if predicted else "Not detected"
            print(
                f"{class_name:24s} "
                f"Probability: {probability * 100:6.2f}% | "
                f"Threshold: {threshold:.2f} | {status}"
            )

        detected_classes = [
            name for name, detected in zip(CLASSES, predictions) if detected
        ]

        print("\n---------- RESULT ----------")
        if detected_classes:
            print("Detected road damage:")
            for class_name, probability, detected in zip(
                CLASSES, probabilities, predictions
            ):
                if detected:
                    print(f"- {class_name}: {probability * 100:.2f}%")
        else:
            print("No damage class crossed its tuned threshold.")

        print(
            "\nNote: These are image-level classification predictions. "
            "This model does not draw damage boundaries or calculate "
            "the percentage of damaged road surface."
        )
        print("=========================================\n")

    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
