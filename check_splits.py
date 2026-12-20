
import pandas as pd

# Load dataset splits
train = pd.read_csv("dataset/processed/train.csv")
val = pd.read_csv("dataset/processed/validation.csv")
test = pd.read_csv("dataset/processed/test.csv")

classes = [
    "Cracks",
    "Damaged_Asphalt",
    "Open_Manhole",
    "Potholes",
    "Water_Filled_Potholes"
]

print("=" * 50)
print("       LENSROAD SPLIT VERIFICATION")
print("=" * 50)

# Dataset sizes
print("\n1. DATASET SIZES")

print("Training:", len(train))
print("Validation:", len(val))
print("Testing:", len(test))
print("Total:", len(train) + len(val) + len(test))

# Check image ID overlap
train_ids = set(train["image_id"])
val_ids = set(val["image_id"])
test_ids = set(test["image_id"])

print("\n2. DATA LEAKAGE CHECK")

print("Train-Val overlap:", len(train_ids & val_ids))
print("Train-Test overlap:", len(train_ids & test_ids))
print("Val-Test overlap:", len(val_ids & test_ids))

# Class distribution
print("\n3. CLASS DISTRIBUTION")

for name, df in [
    ("Training", train),
    ("Validation", val),
    ("Testing", test)
]:
    print(f"\n{name}:")

    for cls in classes:
        print(f"{cls}: {int(df[cls].sum())}")

print("\nVerification completed!")
