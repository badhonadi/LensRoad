
import json
from pathlib import Path
from collections import Counter, defaultdict

# Dataset location
DATASET_PATH = Path("dataset/train")

JSON_PATH = DATASET_PATH / "_annotations.coco.json"

# Check JSON file
if not JSON_PATH.exists():
    raise FileNotFoundError(
        f"Annotation file not found: {JSON_PATH}"
    )

# Load COCO annotations
with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

categories = {
    item["id"]: item["name"]
    for item in data["categories"]
}

# Count images and annotations
images = data["images"]
annotations = data["annotations"]

print("=" * 45)
print("LEN SROAD DATASET INSPECTION")
print("=" * 45)

print("Total images:", len(images))
print("Total annotations:", len(annotations))

print("\nDamage Categories:")

for category in data["categories"]:
    print("-", category["name"])

# Count annotations per category
category_counts = Counter()

for ann in annotations:
    category_name = categories[ann["category_id"]]
    category_counts[category_name] += 1

print("\nAnnotation Distribution:")

for name, count in category_counts.items():
    print(f"{name}: {count}")

# Find images with multiple damage classes
image_labels = defaultdict(set)

for ann in annotations:
    image_labels[ann["image_id"]].add(
        categories[ann["category_id"]]
    )

multi_label_count = sum(
    len(labels) > 1
    for labels in image_labels.values()
)

print("\nImages with multiple damage classes:",
      multi_label_count)

# Check missing image files
missing = []

for img in images:
    image_path = DATASET_PATH / img["file_name"]

    if not image_path.exists():
        missing.append(img["file_name"])

print("Missing image files:", len(missing))

# Check image dimensions
if images:
    print("\nFirst image information:")
    print("Filename:", images[0]["file_name"])
    print("Width:", images[0]["width"])
    print("Height:", images[0]["height"])

print("\nDataset inspection completed!")
