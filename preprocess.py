
import zipfile
import json
import os
import pandas as pd

from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split

# ==========================================
# 1. PATH SETTINGS
# ==========================================

ZIP_PATH = (
    "dataset/original/"
    "Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation.zip"
)

OUTPUT_DIR = Path("dataset/processed")
IMAGE_DIR = OUTPUT_DIR / "images"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("       LENSROAD DATA PREPROCESSING")
print("=" * 55)

# ==========================================
# 2. READ COCO DATASET
# ==========================================

with zipfile.ZipFile(ZIP_PATH, "r") as z:

    with z.open("train/_annotations.coco.json") as f:
        data = json.load(f)

    images = data["images"]
    annotations = data["annotations"]

    categories = {
        cat["id"]: cat["name"]
        for cat in data["categories"]
        if cat["name"] != "objects"
    }

    class_names = list(categories.values())

    print("\nTotal images:", len(images))
    print("Classes:", class_names)

    # ======================================
    # 3. CREATE IMAGE-LEVEL LABELS
    # ======================================

    image_labels = defaultdict(set)

    for ann in annotations:

        cat_id = ann["category_id"]

        if cat_id in categories:
            image_labels[ann["image_id"]].add(cat_id)

    # ======================================
    # 4. FIND IMAGE FILES
    # ======================================

    zip_image_lookup = {}

    for name in z.namelist():

        if name.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            basename = os.path.basename(name).lower()

            zip_image_lookup.setdefault(basename, name)

    rows = []
    missing_images = []

    # ======================================
    # 5. EXTRACT IMAGES AND CREATE LABELS
    # ======================================

    print("\nExtracting images...")

    for index, img in enumerate(images):

        image_id = img["id"]

        original_name = os.path.basename(
            img["file_name"]
        )

        lookup_name = original_name.lower()

        if lookup_name not in zip_image_lookup:
            missing_images.append(original_name)
            continue

        zip_image_path = zip_image_lookup[lookup_name]

        output_name = f"{image_id}_{original_name}"

        output_path = IMAGE_DIR / output_name

        # Extract image if not already available
        if not output_path.exists():

            with z.open(zip_image_path) as source:
                image_bytes = source.read()

            output_path.write_bytes(image_bytes)

        # Create binary labels
        labels = image_labels.get(image_id, set())

        row = {
            "image_id": image_id,
            "image_path": str(output_path).replace("\\", "/")
        }

        for cat_id, class_name in categories.items():

            row[class_name] = int(cat_id in labels)

        rows.append(row)

        if (index + 1) % 500 == 0:
            print(f"Processed {index + 1}/{len(images)} images")

# ==========================================
# 6. CREATE DATAFRAME
# ==========================================

df = pd.DataFrame(rows)

print("\nSuccessfully processed images:", len(df))
print("Missing images:", len(missing_images))

if len(df) == 0:
    raise ValueError("No images were processed!")

if missing_images:
    print("Missing image examples:", missing_images[:10])

# ==========================================
# 7. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

print("\nCreating dataset splits...")

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    shuffle=True
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    shuffle=True
)

# Save CSV files
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

# ==========================================
# 8. SHOW CLASS DISTRIBUTION
# ==========================================

print("\nCLASS DISTRIBUTION")
print("-" * 55)

for split_name, split_df in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:

    print(f"\n{split_name}: {len(split_df)} images")

    for class_name in class_names:

        count = int(split_df[class_name].sum())

        print(f"{class_name}: {count}")

# ==========================================
# 9. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("       PREPROCESSING COMPLETED")
print("=" * 55)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

print("\nOutput folder:", OUTPUT_DIR)

print("\nGenerated files:")
print("1. train.csv")
print("2. validation.csv")
print("3. test.csv")
print("4. images/")

print("\nLensRoad dataset is ready for model preparation!")
