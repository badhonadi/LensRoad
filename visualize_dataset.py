
import zipfile
import json
import os
import matplotlib.pyplot as plt
from PIL import Image
from collections import defaultdict, Counter
from io import BytesIO

# ==========================================
# 1. DATASET ZIP PATH
# ==========================================

zip_path = (
    "dataset/original/"
    "Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation.zip"
)

print("=" * 50)
print("       LENSROAD DATASET VISUALIZATION")
print("=" * 50)

# ==========================================
# 2. READ COCO ANNOTATIONS
# ==========================================

with zipfile.ZipFile(zip_path, "r") as z:

    data = json.loads(
        z.read("train/_annotations.coco.json")
    )

    images = data["images"]
    annotations = data["annotations"]

    categories = {
        cat["id"]: cat["name"]
        for cat in data["categories"]
        if cat["name"] != "objects"
    }

    print("\nTotal Images:", len(images))
    print("Total Annotations:", len(annotations))
    print("Total Classes:", len(categories))

    # ======================================
    # 3. CLASS DISTRIBUTION
    # ======================================

    class_images = defaultdict(set)

    for ann in annotations:

        cat_id = ann["category_id"]

        if cat_id in categories:
            class_images[cat_id].add(ann["image_id"])

    names = []
    counts = []

    for cat_id, name in categories.items():

        names.append(name)
        counts.append(len(class_images[cat_id]))

    plt.figure(figsize=(9, 5))

    bars = plt.bar(names, counts)

    plt.title("LensRoad - Class Distribution")
    plt.xlabel("Damage Classes")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=20, ha="right")

    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(count),
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig("class_distribution.png", dpi=150)
    plt.close()

    print("\nClass distribution graph saved!")

    # ======================================
    # 4. IMAGE LABEL MAPPING
    # ======================================

    image_labels = defaultdict(set)

    for ann in annotations:

        img_id = ann["image_id"]
        cat_id = ann["category_id"]

        if cat_id in categories:
            image_labels[img_id].add(categories[cat_id])

    # ======================================
    # 5. FIND IMAGE FILES IN ZIP
    # ======================================

    zip_files = z.namelist()

    image_lookup = {
        os.path.basename(path).lower(): path
        for path in zip_files
        if path.lower().endswith((".jpg", ".jpeg", ".png"))
    }

    sample_images = []

    for img in images:

        if img["id"] not in image_labels:
            continue

        filename = os.path.basename(img["file_name"]).lower()

        if filename in image_lookup:
            sample_images.append(img)

        if len(sample_images) == 6:
            break

    print("\nSample images found:", len(sample_images))

    # ======================================
    # 6. DISPLAY SAMPLE IMAGES
    # ======================================

    fig, axes = plt.subplots(
        2, 3,
        figsize=(10, 6)
    )

    axes = axes.flatten()

    for i, (ax, img) in enumerate(zip(axes, sample_images)):

        filename = os.path.basename(img["file_name"]).lower()
        actual_path = image_lookup[filename]

        with z.open(actual_path) as f:

            image = Image.open(
                BytesIO(f.read())
            ).convert("RGB")

        labels = sorted(image_labels[img["id"]])

        ax.imshow(image)

        ax.set_title(
            "\n".join(labels),
            fontsize=8
        )

        ax.axis("off")

    # Hide unused axes
    for ax in axes[len(sample_images):]:
        ax.axis("off")

    fig.suptitle(
        "LensRoad - Sample Road Images",
        fontsize=14
    )

    plt.tight_layout()

    plt.savefig(
        "sample_images.png",
        dpi=120,
        bbox_inches="tight"
    )

    print("\nSample images saved!")

    plt.show()

# ==========================================
# 7. COMPLETION
# ==========================================

print("\n" + "=" * 50)
print("       VISUALIZATION COMPLETED")
print("=" * 50)

print("Saved: class_distribution.png")
print("Saved: sample_images.png")

