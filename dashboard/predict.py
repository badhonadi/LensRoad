"""
LensRoad Inference Module
Loads the trained MobileNetV2 checkpoint and validation-tuned per-class thresholds
to perform multi-label road damage classification.
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from model import CLASSES, IMAGE_SIZE, build_mobilenetv2

DEVICE = torch.device("cpu")

PROJECT_DIR = Path(__file__).resolve().parent


def _resolve_asset_path(relative_path: str) -> Path:
    """
    Resolve checkpoint/threshold path from the dashboard directory first,
    falling back to the sibling ../LensRoad directory if present.
    """
    local_path = PROJECT_DIR / relative_path
    if local_path.exists():
        return local_path

    sibling_path = PROJECT_DIR.parent / "LensRoad" / relative_path
    if sibling_path.exists():
        return sibling_path

    return local_path


CHECKPOINT_PATH = _resolve_asset_path("checkpoints/best_mobilenetv2.pth")
THRESHOLDS_PATH = _resolve_asset_path("checkpoints/best_thresholds.npy")

# Exact ImageNet normalization used during LensRoad training
preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def load_checkpoint(checkpoint_path: Path = CHECKPOINT_PATH) -> torch.nn.Module:
    """Load trained MobileNetV2 weights from disk into eval mode."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Place best_mobilenetv2.pth inside checkpoints/."
        )

    model = build_mobilenetv2(num_classes=len(CLASSES))

    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=DEVICE, weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # Handle checkpoints saved from DataParallel, if present
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {
            key.replace("module.", "", 1): value
            for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def load_thresholds(thresholds_path: Path = THRESHOLDS_PATH) -> np.ndarray:
    """Load validation-tuned per-class sigmoid thresholds from .npy file."""
    thresholds_path = Path(thresholds_path)
    if not thresholds_path.is_file():
        raise FileNotFoundError(
            f"Threshold file not found: {thresholds_path}. "
            "Place best_thresholds.npy inside checkpoints/."
        )

    thresholds = np.load(thresholds_path)
    thresholds = np.asarray(thresholds, dtype=np.float32).reshape(-1)

    if len(thresholds) != len(CLASSES):
        raise ValueError(
            f"Expected {len(CLASSES)} thresholds, but found {len(thresholds)}."
        )

    return thresholds


def load_inference_bundle():
    """Load and return (model, thresholds) ready for inference."""
    model = load_checkpoint(CHECKPOINT_PATH)
    thresholds = load_thresholds(THRESHOLDS_PATH)
    return model, thresholds


def predict_pil_image(
    image: Image.Image,
    model: torch.nn.Module,
    thresholds: np.ndarray,
):
    """
    Run MobileNetV2 multi-label inference on a PIL Image.
    Returns (probabilities: np.ndarray, predictions: np.ndarray[bool]).
    """
    # Respect EXIF orientation (important for mobile camera photos) and convert to RGB
    rgb_image = ImageOps.exif_transpose(image).convert("RGB")
    input_tensor = preprocess(rgb_image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.sigmoid(logits).squeeze(0).cpu().numpy()

    predictions = probabilities >= thresholds
    return probabilities, predictions


def predict(image_path, model, thresholds):
    """Run MobileNetV2 inference on an image file path."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        with Image.open(image_path) as img:
            return predict_pil_image(img, model, thresholds)
    except Exception as exc:
        raise ValueError(f"Could not open image: {image_path}\n{exc}") from exc


def main():
    parser = argparse.ArgumentParser(
        description="Predict road-damage classes in a LensRoad image."
    )
    parser.add_argument("image", help="Path to a road image, e.g. my_road.jpg")
    args = parser.parse_args()

    try:
        model, thresholds = load_inference_bundle()
        probabilities, predictions = predict(args.image, model, thresholds)

        print("\n========== LENSROAD PREDICTION ==========")
        print(f"Image: {Path(args.image).resolve()}")
        print("Model: MobileNetV2")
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
        print("=========================================\n")
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
