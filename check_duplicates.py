
import pandas as pd
import hashlib
from collections import defaultdict

# Load dataset splits
train = pd.read_csv("dataset/processed/train.csv")
val = pd.read_csv("dataset/processed/validation.csv")
test = pd.read_csv("dataset/processed/test.csv")

splits = {
    "Train": train,
    "Validation": val,
    "Test": test
}

# Calculate image hash
def get_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

print("=" * 50)
print("       LENSROAD DUPLICATE CHECK")
print("=" * 50)

hash_groups = defaultdict(set)

for split_name, df in splits.items():

    print(f"\nChecking {split_name} images...")

    for path in df["image_path"]:

        try:
            image_hash = get_hash(path)
            hash_groups[image_hash].add(split_name)

        except FileNotFoundError:
            print("Missing image:", path)

# Check cross-split duplicates
cross_duplicates = {
    h: names
    for h, names in hash_groups.items()
    if len(names) > 1
}

# Check total unique images
total_images = sum(len(df) for df in splits.values())
unique_images = len(hash_groups)

print("\n" + "=" * 50)
print("DUPLICATE CHECK RESULTS")
print("=" * 50)

print("Total images:", total_images)
print("Unique image hashes:", unique_images)
print("Exact duplicate copies:", total_images - unique_images)
print("Cross-split duplicate groups:", len(cross_duplicates))

if cross_duplicates:
    print("\nWARNING: Duplicate images found across splits!")

    for i, (h, names) in enumerate(cross_duplicates.items()):
        if i == 10:
            break
        print("Duplicate appears in:", sorted(names))

else:
    print("\nNo exact cross-split duplicates found.")

print("\nDuplicate checking completed!")
