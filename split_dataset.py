
import json
import shutil
import numpy as np

from pathlib import Path
from collections import Counter, defaultdict
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

# ==========================================
# 1. Paths and settings
# ==========================================

SOURCE_DIR = Path("dataset/train")
ANNOTATION_FILE = SOURCE_DIR / "_annotations.coco.cleaned.json"

OUTPUT_DIR = Path("dataset_split")

DAMAGE_CLASSES = [
    "Cracks",
    "Damaged_Asphalt",
    "Potholes",
    "Water_Filled_Potholes",
    "Open_Manhole"
]

RANDOM_SEED = 42

# ==========================================
# 2. Load dataset
# ==========================================

print("\n========== LENROAD DATASET SPLITTING ==========\n")

if not ANNOTATION_FILE.exists():
    raise FileNotFoundError(ANNOTATION_FILE)

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"{OUTPUT_DIR} already exists. "
        "Rename or move it before running this script again."
    )

with open(ANNOTATION_FILE, "r") as file:
    coco = json.load(file)

images = coco["images"]
annotations = coco["annotations"]

categories = {
    category["id"]: category["name"]
    for category in coco["categories"]
}

damage_category_ids = {
    category_id: name
    for category_id, name in categories.items()
    if name in DAMAGE_CLASSES
}

# ==========================================
# 3. Create multi-label matrix
# ==========================================

image_id_to_classes = defaultdict(set)

for annotation in annotations:
    category_id = annotation["category_id"]
    image_id = annotation["image_id"]

    class_name = categories.get(category_id)

    if class_name in DAMAGE_CLASSES:
        image_id_to_classes[image_id].add(class_name)

X = np.arange(len(images)).reshape(-1, 1)

Y = np.zeros((len(images), len(DAMAGE_CLASSES)), dtype=int)

for index, image in enumerate(images):

    labels = image_id_to_classes.get(image["id"], set())

    for class_index, class_name in enumerate(DAMAGE_CLASSES):

        if class_name in labels:
            Y[index, class_index] = 1

print("Total images:", len(images))
print("Label matrix shape:", Y.shape)

# First split: 70% Train, 30% Remaining

splitter1 = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=42
)

train_idx, remaining_idx = next(
    splitter1.split(X, Y)
)

X_train = X[train_idx]
X_remaining = X[remaining_idx]

Y_train = Y[train_idx]
Y_remaining = Y[remaining_idx]

# Second split: 15% Validation, 15% Test

splitter2 = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_idx, test_idx = next(
    splitter2.split(X_remaining, Y_remaining)
)

X_val = X_remaining[val_idx]
X_test = X_remaining[test_idx]

Y_val = Y_remaining[val_idx]
Y_test = Y_remaining[test_idx]

# Convert indices into image lists
splits = {
    "train": [images[i] for i in X_train.flatten()],
    "val": [images[i] for i in X_val.flatten()],
    "test": [images[i] for i in X_test.flatten()]
}

# ==========================================
# 6. Create output folders and COCO JSON
# ==========================================

for split_name, split_images in splits.items():

    split_dir = OUTPUT_DIR / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    split_image_ids = {
        image["id"] for image in split_images
    }

    split_annotations = [
        annotation
        for annotation in annotations
        if annotation["image_id"] in split_image_ids
    ]

    # Copy image files
    for image in split_images:

        source_path = SOURCE_DIR / image["file_name"]
        destination_path = split_dir / image["file_name"]

        if not source_path.exists():
            raise FileNotFoundError(source_path)

        destination_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        shutil.copy2(source_path, destination_path)

    # Create separate COCO JSON
    split_coco = {
        key: value
        for key, value in coco.items()
        if key not in ["images", "annotations"]
    }

    split_coco["images"] = split_images
    split_coco["annotations"] = split_annotations

    json_path = split_dir / "_annotations.coco.json"

    with open(json_path, "w") as file:
        json.dump(split_coco, file, indent=2)

    print(f"\n{split_name.upper()} split created")
    print("Images:", len(split_images))
    print("Annotations:", len(split_annotations))

# ==========================================
# 7. Verify no image ID overlap
# ==========================================

train_ids = {image["id"] for image in splits["train"]}
val_ids = {image["id"] for image in splits["val"]}
test_ids = {image["id"] for image in splits["test"]}

assert not (train_ids & val_ids)
assert not (train_ids & test_ids)
assert not (val_ids & test_ids)

assert len(train_ids | val_ids | test_ids) == len(images)

# ==========================================
# 8. Print class distribution
# ==========================================

print("\n========== CLASS DISTRIBUTION ==========\n")

for class_name in DAMAGE_CLASSES:

    print(class_name)

    for split_name, split_images in splits.items():

        count = sum(
            1
            for image in split_images
            if class_name in image_id_to_classes.get(
                image["id"], set()
            )
        )

        print(f"  {split_name}: {count}")

# ==========================================
# 9. Final report
# ==========================================

print("\n========== FINAL SUMMARY ==========\n")

for split_name, split_images in splits.items():

    percentage = len(split_images) / len(images) * 100

    print(
        f"{split_name}: {len(split_images)} "
        f"({percentage:.2f}%)"
    )

print("\nImage ID overlap: NONE")
print("All images accounted for:", len(images))
print("Output folder:", OUTPUT_DIR)
print("\nDATASET SPLITTING COMPLETED!")
print("===================================\n")
