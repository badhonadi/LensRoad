
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Polygon, Rectangle
from pathlib import Path
from PIL import Image
from torchvision import models
from collections import Counter
import csv

from data_loader import train_dataset, CLASSES


# =====================================
# CONFIGURATION
# =====================================

DEVICE = torch.device("cpu")

CRACK_INDEX = CLASSES.index("Cracks")

RANK_START = 181
RANK_END = 210
TOP_N = RANK_END - RANK_START + 1

OUTPUT_DIR = Path("results/training_annotation_audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# 1. LOAD TRAINED MODEL
# =====================================

print("\nLoading trained model...")

model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.last_channel,
    len(CLASSES)
)

checkpoint = torch.load(
    "checkpoints/best_mobilenetv2.pth",
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(DEVICE)
model.eval()

thresholds = np.load(
    "checkpoints/best_thresholds.npy"
)

CRACK_THRESHOLD = float(
    thresholds[CRACK_INDEX]
)

print("Model loaded successfully!")
print("Crack threshold:", CRACK_THRESHOLD)


# =====================================
# 2. PREPARE COCO ANNOTATIONS
# =====================================

category_map = {
    cat["id"]: cat["name"]
    for cat in train_dataset.categories
}

annotations_by_image = {}

for ann in train_dataset.annotations:

    image_id = ann["image_id"]

    annotations_by_image.setdefault(
        image_id, []
    ).append(ann)


# =====================================
# 3. FIND TRAINING CRACK CANDIDATES
# =====================================

candidates = []

print("\nScanning training images...")

with torch.no_grad():

    for index in range(len(train_dataset)):

        image_tensor, label = train_dataset[index]

        probabilities = torch.sigmoid(
            model(
                image_tensor.unsqueeze(0).to(DEVICE)
            )
        )[0]

        crack_probability = probabilities[
            CRACK_INDEX
        ].item()

        # Model predicts Crack,
        # but training label says no Crack

        if (
            crack_probability >= CRACK_THRESHOLD
            and label[CRACK_INDEX].item() == 0
        ):

            image_info = train_dataset.images[index]

            image_id = image_info["id"]

            image_path = (
                train_dataset.split_dir
                / image_info["file_name"]
            )

            image_annotations = (
                annotations_by_image.get(image_id, [])
            )

            annotation_names = sorted(
                set(
                    category_map.get(
                        ann["category_id"],
                        "Unknown"
                    )
                    for ann in image_annotations
                )
            )

            candidates.append({

                "image_id": image_id,

                "filename": image_info["file_name"],

                "path": image_path,

                "probability": crack_probability,

                "annotations": image_annotations,

                "annotation_names": annotation_names

            })


# =====================================
# 4. SORT CANDIDATES
# =====================================

candidates.sort(
    key=lambda x: x["probability"],
    reverse=True
)

selected = candidates[RANK_START - 1:RANK_END]

print("\n========== TRAINING AUDIT SUMMARY ==========")

print("Total training images:", len(train_dataset))

print(
    "Crack candidates without Crack label:",
    len(candidates)
)

print(
    "Crack threshold:",
    CRACK_THRESHOLD
)


# =====================================
# 5. ANNOTATION DISTRIBUTION
# =====================================

class_distribution = Counter()
combination_distribution = Counter()

for sample in candidates:

    names = sample["annotation_names"]

    for name in names:
        class_distribution[name] += 1

    combination = " + ".join(names) if names else "No annotation"

    combination_distribution[combination] += 1


print("\n========== ANNOTATION DISTRIBUTION ==========")

for name, count in class_distribution.most_common():

    print(
        f"{name}: {count} images "
        f"({count / max(len(candidates), 1) * 100:.2f}%)"
    )


print("\n========== ANNOTATION COMBINATIONS ==========")

for name, count in combination_distribution.most_common():

    print(f"{name}: {count} images")


# =====================================
# 6. SAVE ALL CANDIDATES TO CSV
# =====================================

csv_path = OUTPUT_DIR / f"training_audit_rank{RANK_START}_{RANK_END}.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([

        "Rank",
        "Image_ID",
        "Filename",
        "Crack_Probability",
        "Existing_Annotations",
        "Crack_Actually_Present",
        "Missing_Crack_Annotation",
        "Reviewer_Notes"

    ])

    for rank, sample in enumerate(selected, start=RANK_START):

        writer.writerow([

            rank,

            sample["image_id"],

            sample["filename"],

            round(sample["probability"], 4),

            ", ".join(sample["annotation_names"]),

            "",

            "",

            ""

        ])


print("\nCSV saved:", csv_path)


# =====================================
# 7. DISPLAY SELECTED CANDIDATES
# =====================================

print("\n========== TOP CANDIDATES ==========")

for sample in selected:

    names = ", ".join(
        sample["annotation_names"]
    )

    print(
        f"\nImage ID: {sample['image_id']}"
        f"\nFilename: {sample['filename']}"
        f"\nCrack Probability: {sample['probability']:.4f}"
        f"\nExisting annotations: {names or 'None'}"
    )


# =====================================
# 8. GENERATE CONTACT SHEET
# =====================================

if selected:

    cols = 5

    rows = int(np.ceil(len(selected) / cols))

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(20, rows * 4)
    )

    axes = np.array(axes).reshape(-1)

    for ax, sample in zip(axes, selected):

        image = Image.open(
            sample["path"]
        ).convert("RGB")

        ax.imshow(image)

        # Draw original COCO annotations

        for ann in sample["annotations"]:

            segmentation = ann.get(
                "segmentation", []
            )

            if isinstance(segmentation, list):

                for polygon in segmentation:

                    if len(polygon) >= 6:

                        points = np.array(
                            polygon
                        ).reshape(-1, 2)

                        patch = Polygon(
                            points,
                            closed=True,
                            fill=False,
                            edgecolor="yellow",
                            linewidth=2
                        )

                        ax.add_patch(patch)

            bbox = ann.get("bbox")

            if bbox:

                x, y, w, h = bbox

                rect = Rectangle(
                    (x, y),
                    w,
                    h,
                    fill=False,
                    edgecolor="lime",
                    linewidth=1.5
                )

                ax.add_patch(rect)

        names = ", ".join(
            sample["annotation_names"]
        )

        ax.set_title(
            f"ID: {sample['image_id']}\n"
            f"Crack: {sample['probability']:.2f}\n"
            f"Annotations: {names or 'None'}",
            fontsize=8
        )

        ax.axis("off")

    for ax in axes[len(selected):]:

        ax.axis("off")

    plt.suptitle(
        f"Training Set - Crack Annotation Audit Candidates (Rank {RANK_START}-{RANK_END})",
        fontsize=15
    )

    plt.tight_layout()

    image_path = (
        OUTPUT_DIR / f"training_audit_contact_sheet_rank{RANK_START}_{RANK_END}.png"
    )

    plt.savefig(
        image_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()

    print("\nContact sheet saved:", image_path)

else:

    print("\nNo candidates found.")


# =====================================
# 9. FINAL SUMMARY
# =====================================

print("\n========== FINAL SUMMARY ==========")

print("Training images:", len(train_dataset))

print("Total candidates:", len(candidates))

print(f"Ranks visualized: {RANK_START}-{RANK_END}")
print("Images visualized:", len(selected))

print("\nOutput folder:", OUTPUT_DIR)

print("\nGenerated files:")

print(f"1. training_audit_rank{RANK_START}_{RANK_END}.csv")

print(f"2. training_audit_contact_sheet_rank{RANK_START}_{RANK_END}.png")

print("\nTraining annotation audit completed!")
