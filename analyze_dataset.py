
import zipfile
import json
from collections import Counter, defaultdict

# ZIP file path
zip_path = "dataset/original/Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation.zip"

# COCO annotation file path inside ZIP
json_path = "train/_annotations.coco.json"

print("=" * 50)
print("       LENSROAD DATASET ANALYSIS")
print("=" * 50)

with zipfile.ZipFile(zip_path, "r") as z:

    # Read COCO JSON
    with z.open(json_path) as f:
        data = json.load(f)

# Extract information
images = data["images"]
annotations = data["annotations"]
categories = data["categories"]

print("\n1. GENERAL INFORMATION")
print("-" * 40)

print("Total Images:", len(images))
print("Total Annotations:", len(annotations))
print("Total Categories:", len(categories))

# Category ID and name mapping
category_map = {
    cat["id"]: cat["name"]
    for cat in categories
}

print("\n2. DAMAGE CATEGORIES")
print("-" * 40)

for cat in categories:
    print(cat["id"], ":", cat["name"])

# Count annotations per class
annotation_count = Counter()
image_count = defaultdict(set)

for ann in annotations:

    cat_id = ann["category_id"]
    img_id = ann["image_id"]

    annotation_count[cat_id] += 1
    image_count[cat_id].add(img_id)

print("\n3. CLASS DISTRIBUTION")
print("-" * 40)

for cat_id, name in category_map.items():

    print(
        name,
        "| Annotations:", annotation_count[cat_id],
        "| Images:", len(image_count[cat_id])
    )

# Multiple damage categories in images
image_labels = defaultdict(set)

for ann in annotations:
    image_labels[ann["image_id"]].add(
        ann["category_id"]
    )

multi_label_images = sum(
    1 for labels in image_labels.values()
    if len(labels) > 1
)

images_without_annotations = (
    len(images) - len(image_labels)
)

print("\n4. IMAGE LABEL ANALYSIS")
print("-" * 40)

print("Images with multiple damage classes:", multi_label_images)
print("Images without annotations:", images_without_annotations)

# Annotation format checks
bbox_count = sum(
    1 for ann in annotations
    if ann.get("bbox")
)

segmentation_count = sum(
    1 for ann in annotations
    if ann.get("segmentation")
)

print("\n5. ANNOTATION FORMAT")
print("-" * 40)

print("Bounding Box annotations:", bbox_count)
print("Segmentation annotations:", segmentation_count)

# Image dimensions
print("\n6. IMAGE DIMENSIONS")
print("-" * 40)

dimensions = Counter(
    (img["width"], img["height"])
    for img in images
)

for size, count in dimensions.most_common():
    print(f"{size[0]} x {size[1]} : {count} images")

print("\n" + "=" * 50)
print("       DATASET ANALYSIS COMPLETED")
print("=" * 50)
