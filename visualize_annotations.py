
import json
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from matplotlib.patches import Polygon

DATASET_PATH = Path("dataset/train")
JSON_PATH = DATASET_PATH / "_annotations.coco.json"

with open(JSON_PATH, "r") as f:
    data = json.load(f)

categories = {
    c["id"]: c["name"]
    for c in data["categories"]
}

# Only actual damage categories
damage_classes = {
    "Cracks",
    "Damaged_Asphalt",
    "Open_Manhole",
    "Potholes",
    "Water_Filled_Potholes"
}

# Find images with multiple damage classes
image_annotations = {}

for ann in data["annotations"]:
    image_id = ann["image_id"]
    image_annotations.setdefault(image_id, []).append(ann)

# Select one multi-class image
selected = None

for image_id, anns in image_annotations.items():
    labels = {
        categories[a["category_id"]]
        for a in anns
        if categories[a["category_id"]] in damage_classes
    }

    if len(labels) >= 2:
        selected = (image_id, anns, labels)
        break

if selected is None:
    print("No multi-class image found.")
else:
    image_id, anns, labels = selected

    image_info = next(
        img for img in data["images"]
        if img["id"] == image_id
    )

    image_path = DATASET_PATH / image_info["file_name"]

    image = Image.open(image_path).convert("RGB")

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(image)

    for ann in anns:
        class_name = categories[ann["category_id"]]

        if class_name not in damage_classes:
            continue

        for polygon in ann.get("segmentation", []):
            if len(polygon) >= 6:
                points = [
                    (polygon[i], polygon[i+1])
                    for i in range(0, len(polygon), 2)
                ]

                patch = Polygon(
                    points,
                    closed=True,
                    fill=False,
                    edgecolor="red",
                    linewidth=2
                )

                ax.add_patch(patch)

    ax.set_title(
        "Detected Damage: " + ", ".join(sorted(labels))
    )

    ax.axis("off")
    plt.tight_layout()
    plt.show()

    print("Image:", image_info["file_name"])
    print("Damage classes:", labels)
