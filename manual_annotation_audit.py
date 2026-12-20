
import torch
import numpy as np
import matplotlib.pyplot as plt
import csv
import random

from pathlib import Path
from PIL import Image
from torchvision import models
from matplotlib.patches import Polygon, Rectangle

from data_loader import test_dataset, CLASSES


# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = torch.device("cpu")
SAMPLES_PER_GROUP = 10
RANDOM_SEED = 42

OUTPUT_DIR = Path("results/manual_audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(RANDOM_SEED)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

print("\nLoading trained model...")

model = models.mobilenet_v2(weights=None)

model.classifier[1] = torch.nn.Linear(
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

thresholds = torch.tensor(
    np.load("checkpoints/best_thresholds.npy"),
    dtype=torch.float32
)

print("Model loaded successfully!")


# ==========================================
# 3. PREPARE COCO ANNOTATIONS
# ==========================================

category_map = {
    cat["id"]: cat["name"]
    for cat in test_dataset.categories
}

annotations_by_image = {}

for ann in test_dataset.annotations:

    image_id = ann["image_id"]

    annotations_by_image.setdefault(
        image_id, []
    ).append(ann)


# ==========================================
# 4. FIND ALL CRACK FALSE POSITIVES
# ==========================================

print("\nFinding Crack False Positives...")

fp_samples = []

with torch.no_grad():

    for index in range(len(test_dataset)):

        image_tensor, label = test_dataset[index]

        probabilities = torch.sigmoid(
            model(
                image_tensor.unsqueeze(0).to(DEVICE)
            )
        )[0]

        predictions = (
            probabilities >= thresholds
        ).int()

        # Predicted Crack but actual label is 0
        if (
            predictions[0].item() == 1
            and label[0].item() == 0
        ):

            image_info = test_dataset.images[index]
            image_id = image_info["id"]

            image_annotations = (
                annotations_by_image.get(image_id, [])
            )

            annotation_names = sorted(set(
                category_map.get(
                    ann["category_id"], "Unknown"
                )
                for ann in image_annotations
            ))

            fp_samples.append({

                "image_id": image_id,

                "filename": image_info["file_name"],

                "path": (
                    test_dataset.split_dir
                    / image_info["file_name"]
                ),

                "probability": probabilities[0].item(),

                "annotations": image_annotations,

                "annotation_names": annotation_names

            })


print("Total Crack False Positives:", len(fp_samples))


# ==========================================
# 5. CREATE THREE NON-OVERLAPPING GROUPS
# ==========================================

groups = {

    "Group_A_Damaged_Asphalt": [],

    "Group_B_Potholes": [],

    "Group_C_Water_Filled_Only": []

}


for sample in fp_samples:

    labels = set(sample["annotation_names"])

    # Group A: Damaged Asphalt present
    if "Damaged_Asphalt" in labels:

        groups["Group_A_Damaged_Asphalt"].append(
            sample
        )

    # Group B: Potholes present, but no Damaged Asphalt
    elif "Potholes" in labels:

        groups["Group_B_Potholes"].append(
            sample
        )

    # Group C: Only Water-Filled Potholes
    elif labels == {"Water_Filled_Potholes"}:

        groups["Group_C_Water_Filled_Only"].append(
            sample
        )


# ==========================================
# 6. RANDOM SAMPLING
# ==========================================

selected_samples = []

print("\n========== GROUP SELECTION ==========")

for group_name, samples in groups.items():

    random.shuffle(samples)

    selected = samples[:SAMPLES_PER_GROUP]

    print(f"\n{group_name}")
    print("Available images:", len(samples))
    print("Selected images:", len(selected))

    for sample in selected:

        sample["audit_group"] = group_name

    selected_samples.extend(selected)


print("\nTotal selected unique images:", len(selected_samples))


# ==========================================
# 7. SAVE MANUAL AUDIT CSV
# ==========================================

csv_path = OUTPUT_DIR / "manual_audit.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([

        "Image_ID",
        "Filename",
        "Audit_Group",
        "Crack_Probability",
        "Existing_Annotations",
        "Crack_Actually_Present",
        "Missing_Crack_Annotation",
        "Reviewer_Notes"

    ])

    for sample in selected_samples:

        writer.writerow([

            sample["image_id"],

            sample["filename"],

            sample["audit_group"],

            round(sample["probability"], 4),

            ", ".join(sample["annotation_names"]),

            "PENDING",

            "PENDING",

            ""

        ])


print("\nCSV saved:", csv_path)


# ==========================================
# 8. CREATE ANNOTATION CONTACT SHEETS
# ==========================================

print("\nGenerating contact sheets...")


def create_contact_sheet(group_name, samples):

    if not samples:
        print(f"No samples available for {group_name}")
        return

    fig, axes = plt.subplots(
        2, 5,
        figsize=(22, 12)
    )

    axes = axes.flatten()

    for ax, sample in zip(axes, samples):

        image = Image.open(
            sample["path"]
        ).convert("RGB")

        ax.imshow(image)

        # Draw original COCO annotations
        for ann in sample["annotations"]:

            # Segmentation polygons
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

            # Bounding boxes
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

        ax.set_title(
            f"ID: {sample['image_id']}\n"
            f"Crack Prob: {sample['probability']:.2f}\n"
            f"{', '.join(sample['annotation_names'])}",
            fontsize=8
        )

        ax.axis("off")

    # Hide empty axes
    for ax in axes[len(samples):]:

        ax.axis("off")

    plt.suptitle(
        f"Manual Annotation Audit - {group_name}",
        fontsize=15
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR / f"{group_name}.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


# Generate all three contact sheets
for group_name, samples in groups.items():

    selected = [
        sample for sample in selected_samples
        if sample["audit_group"] == group_name
    ]

    create_contact_sheet(
        group_name,
        selected
    )


# ==========================================
# 9. FINAL REPORT
# ==========================================

print("\n========== MANUAL AUDIT SUMMARY ==========")

for group_name in groups:

    count = sum(
        1 for sample in selected_samples
        if sample["audit_group"] == group_name
    )

    print(f"{group_name}: {count} images")

print("\nTotal selected:", len(selected_samples))

print("\nOutput folder:", OUTPUT_DIR)

print("\nGenerated files:")
print("1. manual_audit.csv")
print("2. Group_A_Damaged_Asphalt.png")
print("3. Group_B_Potholes.png")
print("4. Group_C_Water_Filled_Only.png")

print("\nManual annotation audit preparation completed!")
