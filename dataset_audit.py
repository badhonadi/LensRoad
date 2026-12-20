
import json
import hashlib
import csv
from pathlib import Path
from collections import Counter, defaultdict

# ==========================================
# 1. Dataset paths
# ==========================================

DATASET_DIR = Path("dataset/train")
ANNOTATION_FILE = DATASET_DIR / "_annotations.coco.cleaned.json"

DAMAGE_CLASSES = [
    "Cracks",
    "Damaged_Asphalt",
    "Potholes",
    "Water_Filled_Potholes",
    "Open_Manhole"
]

# ==========================================
# 2. Load COCO JSON
# ==========================================

print("\n========== LENROAD DATASET AUDIT ==========\n")

if not ANNOTATION_FILE.exists():
    raise FileNotFoundError(
        f"Annotation file not found: {ANNOTATION_FILE}"
    )

with open(ANNOTATION_FILE, "r") as file:
    coco = json.load(file)

images = coco.get("images", [])
annotations = coco.get("annotations", [])
categories = coco.get("categories", [])

category_id_to_name = {
    category["id"]: category["name"]
    for category in categories
}

damage_category_ids = {
    category_id
    for category_id, name in category_id_to_name.items()
    if name in DAMAGE_CLASSES
}

image_ids = {
    image["id"] for image in images
}

# ==========================================
# 3. Count annotations and images per class
# ==========================================

class_annotation_count = Counter()
class_image_ids = defaultdict(set)
image_damage_classes = defaultdict(set)

invalid_category_count = 0
invalid_image_reference_count = 0
empty_segmentation_count = 0

for annotation in annotations:

    category_id = annotation.get("category_id")
    image_id = annotation.get("image_id")

    if category_id not in category_id_to_name:
        invalid_category_count += 1
        continue

    if image_id not in image_ids:
        invalid_image_reference_count += 1
        continue

    class_name = category_id_to_name[category_id]

    # Ignore non-damage categories such as "objects"
    if class_name not in DAMAGE_CLASSES:
        continue

    class_annotation_count[class_name] += 1
    class_image_ids[class_name].add(image_id)
    image_damage_classes[image_id].add(class_name)

    if not annotation.get("segmentation"):
        empty_segmentation_count += 1

# ==========================================
# 4. Class-wise report
# ==========================================

print("----- CLASS-WISE REPORT -----\n")

for class_name in DAMAGE_CLASSES:

    print(f"Class: {class_name}")
    print(
        "  Images:",
        len(class_image_ids[class_name])
    )
    print(
        "  Annotations:",
        class_annotation_count[class_name]
    )
    print()

# ==========================================
# 5. Multi-label and no-damage images
# ==========================================

multi_label_images = {
    image_id: classes
    for image_id, classes in image_damage_classes.items()
    if len(classes) > 1
}

single_label_images = {
    image_id
    for image_id, classes in image_damage_classes.items()
    if len(classes) == 1
}

no_damage_images = image_ids - set(image_damage_classes.keys())

print("----- IMAGE LABEL REPORT -----\n")

print("Total images:", len(images))
print("Images with at least one damage class:",
      len(image_damage_classes))
print("Single-label images:", len(single_label_images))
print("Multi-label images:", len(multi_label_images))
print("Images with no damage class:", len(no_damage_images))

# ==========================================
# 6. Show multi-label examples
# ==========================================

print("\n----- MULTI-LABEL EXAMPLES -----\n")

for image_id, classes in list(multi_label_images.items())[:10]:

    print(
        "Image ID:", image_id,
        "| Classes:", ", ".join(sorted(classes))
    )

# ==========================================
# 7. Check missing image files
# ==========================================

print("\n----- FILE CHECK -----\n")

missing_files = []

for image in images:

    image_path = DATASET_DIR / image["file_name"]

    if not image_path.exists():
        missing_files.append(image["file_name"])

print("Missing image files:", len(missing_files))

if missing_files:
    for filename in missing_files[:10]:
        print("  Missing:", filename)

# ==========================================
# 8. Check exact duplicate images
# ==========================================

print("\n----- DUPLICATE IMAGE CHECK -----\n")

hash_to_files = defaultdict(list)
unreadable_files = []

for image in images:

    image_path = DATASET_DIR / image["file_name"]

    if not image_path.exists():
        continue

    try:
        sha256 = hashlib.sha256()

        with open(image_path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                sha256.update(chunk)

        hash_to_files[sha256.hexdigest()].append(
            image["file_name"]
        )

    except Exception as error:
        unreadable_files.append(
            (image["file_name"], str(error))
        )

duplicate_groups = [
    files for files in hash_to_files.values()
    if len(files) > 1
]

duplicate_image_count = sum(
    len(files) - 1 for files in duplicate_groups
)

print("Exact duplicate groups:", len(duplicate_groups))
print("Extra duplicate files:", duplicate_image_count)
print("Unreadable files:", len(unreadable_files))

# ==========================================
# 9. Annotation integrity
# ==========================================

print("\n----- ANNOTATION INTEGRITY -----\n")

print("Total annotations:", len(annotations))
print("Invalid category references:", invalid_category_count)
print("Invalid image references:", invalid_image_reference_count)
print("Empty damage segmentations:", empty_segmentation_count)

# ==========================================
# 10. Save class-wise CSV report
# ==========================================

with open("class_report.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Class",
        "Number_of_Images",
        "Number_of_Annotations"
    ])

    for class_name in DAMAGE_CLASSES:

        writer.writerow([
            class_name,
            len(class_image_ids[class_name]),
            class_annotation_count[class_name]
        ])

# ==========================================
# 11. Save duplicate report
# ==========================================

with open("duplicate_report.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["Duplicate_Group", "File_Name"])

    for group_number, files in enumerate(
        duplicate_groups, start=1
    ):

        for filename in files:

            writer.writerow([
                group_number,
                filename
            ])

# ==========================================
# 12. Final summary
# ==========================================

print("\n========== AUDIT COMPLETED ==========")
print("Generated: class_report.csv")
print("Generated: duplicate_report.csv")
print("=====================================\n")
