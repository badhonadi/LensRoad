
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATASET_DIR = Path("dataset_split")

CLASSES = [
    "Cracks",
    "Damaged_Asphalt",
    "Potholes",
    "Water_Filled_Potholes",
    "Open_Manhole"
]

IMAGE_SIZE = 224
BATCH_SIZE = 8


# ==========================================
# 2. IMAGE TRANSFORMATION
# ==========================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 3. CUSTOM DATASET
# ==========================================

class RoadDamageDataset(Dataset):

    def __init__(self, split_dir, transform=None):

        self.split_dir = Path(split_dir)
        self.transform = transform

        annotation_file = self.split_dir / "_annotations.coco.json"

        with open(annotation_file, "r") as f:
            self.coco = json.load(f)

        self.images = self.coco["images"]
        self.annotations = self.coco["annotations"]
        self.categories = self.coco["categories"]

        # Category ID to class name mapping
        category_map = {
            category["id"]: category["name"]
            for category in self.categories
        }

        self.class_to_index = {
            class_name: index
            for index, class_name in enumerate(CLASSES)
        }

        # Image ID to multi-label mapping
        self.image_labels = {
            image["id"]: torch.zeros(len(CLASSES), dtype=torch.float32)
            for image in self.images
        }

        for annotation in self.annotations:

            image_id = annotation["image_id"]
            category_id = annotation["category_id"]

            class_name = category_map.get(category_id)

            if class_name in self.class_to_index:

                class_index = self.class_to_index[class_name]

                self.image_labels[image_id][class_index] = 1.0

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_info = self.images[index]

        image_path = self.split_dir / image_info["file_name"]

        image = Image.open(image_path).convert("RGB")

        image_id = image_info["id"]

        label = self.image_labels[image_id]

        if self.transform:
            image = self.transform(image)

        return image, label


# ==========================================
# 4. CREATE DATASETS
# ==========================================

train_dataset = RoadDamageDataset(
    DATASET_DIR / "train",
    transform=transform
)

val_dataset = RoadDamageDataset(
    DATASET_DIR / "val",
    transform=transform
)

test_dataset = RoadDamageDataset(
    DATASET_DIR / "test",
    transform=transform
)


# ==========================================
# 5. CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# 6. TEST DATALOADER
# ==========================================

if __name__ == "__main__":

    print("\n========== DATALOADER TEST ==========\n")

    print("Train images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Test images:", len(test_dataset))

    images, labels = next(iter(train_loader))

    print("\n========== FIRST BATCH ==========")

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)

    print("\nFirst image labels:")

    for i, class_name in enumerate(CLASSES):
        print(f"{class_name}: {labels[0][i].item()}")

    print("\nDataLoader is working successfully!")
