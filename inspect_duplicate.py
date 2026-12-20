
import json
from pathlib import Path
from collections import defaultdict

DATASET_DIR = Path("dataset/train")
ANNOTATION_FILE = DATASET_DIR / "_annotations.coco.json"

DUPLICATE_FILES = [
    "183_jpg.rf.252b1c3d8f7042876ba1439ef4049218.jpg",
    "183_jpg.rf.188516a97ae0e566326cb1af0f5612bd.jpg"
]

with open(ANNOTATION_FILE, "r") as file:
    coco = json.load(file)

categories = {
    category["id"]: category["name"]
    for category in coco["categories"]
}

# Find image records
selected_images = {}

for image in coco["images"]:
    if image["file_name"] in DUPLICATE_FILES:
        selected_images[image["file_name"]] = image

print("\n========== DUPLICATE INSPECTION ==========\n")

for filename in DUPLICATE_FILES:

    print("\nImage:", filename)

    if filename not in selected_images:
        print("ERROR: Image not found in COCO JSON!")
        continue

    image_info = selected_images[filename]
    image_id = image_info["id"]

    print("Image ID:", image_id)
    print("Width:", image_info["width"])
    print("Height:", image_info["height"])

    image_annotations = [
        annotation
        for annotation in coco["annotations"]
        if annotation["image_id"] == image_id
    ]

    print("Total annotations:", len(image_annotations))

    for annotation in image_annotations:

        class_name = categories.get(
            annotation["category_id"],
            "Unknown"
        )

        print("\n  Class:", class_name)
        print("  Annotation ID:", annotation["id"])
        print("  Bounding Box:", annotation.get("bbox"))
        print(
            "  Polygon count:",
            len(annotation.get("segmentation", []))
        )

        print(
            "  Segmentation:",
            annotation.get("segmentation")
        )

print("\n========== COMPARISON ==========\n")

if len(selected_images) == 2:

    first_id = selected_images[DUPLICATE_FILES[0]]["id"]
    second_id = selected_images[DUPLICATE_FILES[1]]["id"]

    first_annotations = [
        annotation for annotation in coco["annotations"]
        if annotation["image_id"] == first_id
    ]

    second_annotations = [
        annotation for annotation in coco["annotations"]
        if annotation["image_id"] == second_id
    ]

    first_labels = sorted(
        (
            categories.get(a["category_id"]),
            a.get("bbox"),
            a.get("segmentation")
        )
        for a in first_annotations
    )

    second_labels = sorted(
        (
            categories.get(a["category_id"]),
            a.get("bbox"),
            a.get("segmentation")
        )
        for a in second_annotations
    )

    if first_labels == second_labels:
        print("RESULT: Both images have identical annotations.")
    else:
        print("RESULT: Annotations are DIFFERENT.")

print("\n=========================================\n")
