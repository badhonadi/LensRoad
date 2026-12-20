
import zipfile
import os

# Dataset ZIP location
zip_path = "dataset/original/Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation.zip"

print("Checking dataset ZIP...")

if not os.path.exists(zip_path):
    print("ZIP file not found! Check the file location.")
else:
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:

        files = zip_ref.namelist()

        print("\nTotal files:", len(files))

        print("\nFirst 30 files:")

        for file in files[:30]:
            print(file)

        json_files = [
            file for file in files
            if file.endswith(".json")
        ]

        print("\nCOCO JSON files:")
        for file in json_files:
            print(file)

print("\nDataset exploration completed!")
