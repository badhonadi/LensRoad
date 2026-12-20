
import torch
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Polygon, Rectangle
from pathlib import Path
from PIL import Image
from torchvision import models
from collections import Counter

from data_loader import test_dataset, CLASSES


DEVICE = torch.device("cpu")


# =====================================
# 1. LOAD TRAINED MODEL
# =====================================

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


# Load tuned thresholds
thresholds = torch.tensor(
    np.load("checkpoints/best_thresholds.npy"),
    dtype=torch.float32
)


# =====================================
# 2. PREPARE ANNOTATIONS
# =====================================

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


# =====================================
# 3. FIND CRACK FALSE POSITIVES
# =====================================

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

        # Crack predicted, but dataset says no Crack
        if (
            predictions[0].item() == 1
            and label[0].item() == 0
        ):

            image_info = test_dataset.images[index]
            image_id = image_info["id"]

            image_path = (
                test_dataset.split_dir
                / image_info["file_name"]
            )

            image_annotations = (
                annotations_by_image.get(image_id, [])
            )

            annotation_names = [
                category_map.get(
                    a["category_id"], "Unknown"
                )
                for a in image_annotations
            ]

            fp_samples.append({

                "path": image_path,

                "filename": image_info["file_name"],

                "probability": probabilities[0].item(),

                "annotations": image_annotations,

                "annotation_names": annotation_names

            })


# =====================================
# 4. FALSE POSITIVE SUMMARY
# =====================================

print("\n========== CRACK ANNOTATION CHECK ==========")

total_fp = len(fp_samples)

print("Total Crack False Positives:", total_fp)


# =====================================
# 5. ALL FP ANNOTATION DISTRIBUTION
# =====================================

print(
    "\n========== ALL FP ANNOTATION DISTRIBUTION =========="
)

annotation_counter = Counter()

no_annotation_count = 0

for sample in fp_samples:

    # Count each class only once per image
    unique_classes = set(
        sample["annotation_names"]
    )

    if not unique_classes:
        no_annotation_count += 1

    for class_name in unique_classes:

        annotation_counter[class_name] += 1


if total_fp > 0:

    print("\nClass-wise distribution:\n")

    for class_name, count in annotation_counter.most_common():

        percentage = (
            count / total_fp
        ) * 100

        print(
            f"{class_name}: {count} images "
            f"({percentage:.2f}%)"
        )

    print(
        f"\nImages without annotations: "
        f"{no_annotation_count} "
        f"({no_annotation_count / total_fp * 100:.2f}%)"
    )

    print(
        "\nNote: Percentages may exceed 100% "
        "because one image can contain multiple damage classes."
    )


# =====================================
# 6. ANNOTATION COMBINATION ANALYSIS
# =====================================

print(
    "\n========== ANNOTATION COMBINATIONS =========="
)

combination_counter = Counter()

for sample in fp_samples:

    classes = tuple(
        sorted(set(sample["annotation_names"]))
    )

    if not classes:
        classes = ("No Annotation",)

    combination_counter[classes] += 1


for combination, count in combination_counter.most_common():

    percentage = (
        count / total_fp
    ) * 100 if total_fp else 0

    print(
        f"{' + '.join(combination)}: "
        f"{count} images ({percentage:.2f}%)"
    )


# =====================================
# 7. SORT BY CRACK PROBABILITY
# =====================================

fp_samples.sort(
    key=lambda x: x["probability"],
    reverse=True
)


# =====================================
# 8. DISPLAY TOP 10 FALSE POSITIVES
# =====================================

print(
    "\n========== TOP 10 CRACK FALSE POSITIVES =========="
)

selected = fp_samples[:10]


if not selected:

    print("No False Positive images found.")

else:

    fig, axes = plt.subplots(
        2, 5,
        figsize=(20, 10)
    )

    axes = axes.flatten()

    for ax, sample in zip(axes, selected):

        image = Image.open(
            sample["path"]
        ).convert("RGB")

        ax.imshow(image)

        # Draw existing COCO annotations
        for ann in sample["annotations"]:

            # Draw segmentation polygons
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

            # Draw bounding boxes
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
            sorted(set(sample["annotation_names"]))
        )

        ax.set_title(
            f"FP: {sample['probability']:.2f}\n"
            f"Annotations: {names or 'None'}",
            fontsize=8
        )

        ax.axis("off")

        print(
            f"\nFile: {sample['filename']}"
            f"\nCrack probability: "
            f"{sample['probability']:.3f}"
            f"\nExisting annotations: "
            f"{names or 'None'}"
        )

    # Hide unused axes
    for ax in axes[len(selected):]:

        ax.axis("off")


    plt.suptitle(
        "Top 10 Crack False Positives "
        "- Original COCO Annotations",
        fontsize=15
    )

    plt.tight_layout()


    # Save visualization
    output_dir = Path(
        "results/annotation_check"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(
        output_dir / "cracks_annotation_check.png",
        dpi=200
    )

    plt.show()
    plt.close()


# =====================================
# 9. FINAL SUMMARY
# =====================================

print(
    "\n========== ANALYSIS SUMMARY =========="
)

print("Total Crack False Positives:", total_fp)

print(
    "Top images visualized:",
    len(selected)
)

print(
    "\nVisualization location:"
    "\nresults/annotation_check/"
)

print(
    "\nAnalysis completed successfully!"
)
