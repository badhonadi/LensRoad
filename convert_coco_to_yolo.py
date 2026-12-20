
import json
import random
import shutil
from pathlib import Path
from collections import Counter

# Dataset paths
SOURCE_DIR = Path("road_dataset/train")
OUTPUT_DIR = Path("road_yolo")

JSON_FILE = SOURCE_DIR / "_annotations.coco.json"

# Class order for YOLO
CLASS_NAMES = [
    "Cracks",
    "Damaged_Asphalt",
    "Open_Manhole",
    "Potholes",
    "Water_Filled_Potholes"
]

# Load COCO annotation
with open(JSON_FILE, "r") as f:
    coco = json.load(f)

# Map COCO category IDs to YOLO IDs
category_map = {}

for category in coco["categories"]:
    if category["name"] in CLASS_NAMES:
        category_map[category["id"]] = CLASS_NAMES.index(
            category["name"]
        )

# Image ID to image information
image_info = {
    img["id"]: img for img in coco["images"]
}

# Group annotations by image
annotations_by_image = {}

for ann in coco["annotations"]:
    annotations_by_image.setdefault(
        ann["image_id"], []
    ).append(ann)

# Prepare image list
images = list(coco["images"])
random.Random(42).shuffle(images)

split_index = int(len(images) * 0.8)

splits = {
    "train": images[:split_index],
    "val": images[split_index:]
}

# Create output folders
for split in ["train", "val"]:
    (OUTPUT_DIR / "images" / split).mkdir(
        parents=True, exist_ok=True
    )
    (OUTPUT_DIR / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )

class_counts = Counter()
missing_images = 0
invalid_polygons = 0

# Convert annotations
for split, split_images in splits.items():

    for img in split_images:

        image_name = Path(img["file_name"]).name
        source_image = SOURCE_DIR / image_name

        if not source_image.exists():
            missing_images += 1
            continue

        width = img["width"]
        height = img["height"]

        # Copy image
        destination = OUTPUT_DIR / "images" / split / image_name
        shutil.copy2(source_image, destination)

        label_file = (
            OUTPUT_DIR / "labels" / split /
            (Path(image_name).stem + ".txt")
        )

        rows = []

        for ann in annotations_by_image.get(img["id"], []):

            category_id = ann["category_id"]

            if category_id not in category_map:
                continue

            class_id = category_map[category_id]
            segmentation = ann.get("segmentation", [])

            # COCO polygon segmentation
            if not isinstance(segmentation, list):
                continue

            for polygon in segmentation:

                if len(polygon) < 6 or len(polygon) % 2 != 0:
                    invalid_polygons += 1
                    continue

                normalized = []

                for i in range(0, len(polygon), 2):
                    x = max(0, min(polygon[i] / width, 1))
                    y = max(0, min(polygon[i + 1] / height, 1))

                    normalized.extend([x, y])

                row = str(class_id) + " " + " ".join(
                    f"{value:.6f}" for value in normalized
                )

                rows.append(row)
                class_counts[CLASS_NAMES[class_id]] += 1

        # Empty label file is allowed for images without defects
        label_file.write_text("\n".join(rows))

# Create dataset YAML
yaml_content = """path: road_yolo
train: images/train
val: images/val

nc: 5
names:
  0: Cracks
  1: Damaged_Asphalt
  2: Open_Manhole
  3: Potholes
  4: Water_Filled_Potholes
"""

(OUTPUT_DIR / "data.yaml").write_text(yaml_content)

print("\nConversion completed!")
print("Training images:", len(splits["train"]))
print("Validation images:", len(splits["val"]))
print("Missing images:", missing_images)
print("Invalid polygons:", invalid_polygons)
print("\nConverted polygon counts:")

for name, count in class_counts.items():
    print(name, ":", count)

print("\nOutput folder:", OUTPUT_DIR)
