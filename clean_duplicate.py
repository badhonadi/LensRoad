
import json
from pathlib import Path

DATASET_DIR = Path("dataset/train")

INPUT_FILE = DATASET_DIR / "_annotations.coco.json"
OUTPUT_FILE = DATASET_DIR / "_annotations.coco.cleaned.json"

# Keep the first image, remove the second duplicate
REMOVE_FILENAME = (
    "183_jpg.rf.188516a97ae0e566326cb1af0f5612bd.jpg"
)

with open(INPUT_FILE, "r") as file:
    coco = json.load(file)

# Find the duplicate image record
remove_images = [
    image for image in coco["images"]
    if image["file_name"] == REMOVE_FILENAME
]

if len(remove_images) != 1:
    raise ValueError(
        f"Expected exactly 1 image, found {len(remove_images)}"
    )

remove_image_id = remove_images[0]["id"]

# Remove duplicate image record
original_image_count = len(coco["images"])

coco["images"] = [
    image for image in coco["images"]
    if image["id"] != remove_image_id
]

# Remove annotations belonging to duplicate image
original_annotation_count = len(coco["annotations"])

coco["annotations"] = [
    annotation for annotation in coco["annotations"]
    if annotation["image_id"] != remove_image_id
]

# Save cleaned JSON separately
with open(OUTPUT_FILE, "w") as file:
    json.dump(coco, file, indent=2)

print("\n========== DUPLICATE CLEANING ==========")

print("Removed image:", REMOVE_FILENAME)
print("Removed image ID:", remove_image_id)

print("Images before:", original_image_count)
print("Images after:", len(coco["images"]))

print("Annotations before:", original_annotation_count)
print("Annotations after:", len(coco["annotations"]))

print("\nCleaned JSON saved at:")
print(OUTPUT_FILE)

print("\nOriginal dataset remains unchanged.")
print("========================================")
