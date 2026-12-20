
import json
import cv2
import numpy as np
import random
from pathlib import Path

# Dataset paths
DATASET_DIR = Path("dataset/train")
ANNOTATION_FILE = DATASET_DIR / "_annotations.coco.json"

# Load COCO annotations
with open(ANNOTATION_FILE, "r") as file:
    coco = json.load(file)

# Damage classes and their colors (BGR format)
CLASS_COLORS = {
    "Cracks": (0, 0, 255),                 # Red
    "Damaged_Asphalt": (0, 165, 255),      # Orange
    "Potholes": (0, 255, 0),               # Green
    "Water_Filled_Potholes": (255, 0, 0),  # Blue
    "Open_Manhole": (255, 0, 255)          # Purple
}

# Category ID to category name
categories = {
    category["id"]: category["name"]
    for category in coco["categories"]
}

# Select images containing damage annotations
images_with_annotations = {
    annotation["image_id"]
    for annotation in coco["annotations"]
    if categories.get(annotation["category_id"]) in CLASS_COLORS
}

# Randomly select one image
if not images_with_annotations:
    raise ValueError("No damage annotations found!")

selected_image_id = random.choice(list(images_with_annotations))

# Find image information
image_info = next(
    image for image in coco["images"]
    if image["id"] == selected_image_id
)

image_path = DATASET_DIR / image_info["file_name"]

# Read image
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

overlay = image.copy()

# Draw polygons
for annotation in coco["annotations"]:

    if annotation["image_id"] != selected_image_id:
        continue

    category_name = categories.get(annotation["category_id"])

    if category_name not in CLASS_COLORS:
        continue

    color = CLASS_COLORS[category_name]
    segmentation = annotation.get("segmentation", [])

    for polygon in segmentation:

        if len(polygon) < 6:
            continue

        points = np.array(
            polygon, dtype=np.float32
        ).reshape(-1, 2).astype(np.int32)

        cv2.polylines(
            overlay,
            [points],
            isClosed=True,
            color=color,
            thickness=3
        )

        # Write class name near polygon
        x, y = points[0]

        cv2.putText(
            overlay,
            category_name,
            (int(x), max(20, int(y) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

# Blend original image and polygon overlay
result = cv2.addWeighted(image, 0.65, overlay, 0.85, 0)

# Display image
cv2.imshow("LensRoad - Class-wise Annotation", result)

print("Image:", image_info["file_name"])
print("Damage classes in this image:")

for annotation in coco["annotations"]:
    if annotation["image_id"] == selected_image_id:
        name = categories.get(annotation["category_id"])
        if name in CLASS_COLORS:
            print("-", name)

print("\nPress any key to close the image.")

cv2.waitKey(0)
cv2.destroyAllWindows()
