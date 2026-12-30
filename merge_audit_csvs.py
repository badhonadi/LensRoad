
from pathlib import Path
import pandas as pd

# Folder containing all reviewed batch CSV files
CSV_FOLDER = Path("results/training_annotation_audit/audit csvs")

OUTPUT_FILE = Path(
    "results/training_annotation_audit/combined_training_audit.csv"
)

csv_files = sorted(CSV_FOLDER.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in {CSV_FOLDER}"
    )

dataframes = []

for file in csv_files:
    df = pd.read_csv(file)
    df["Source_File"] = file.name
    dataframes.append(df)

combined = pd.concat(dataframes, ignore_index=True)

combined.to_csv(OUTPUT_FILE, index=False)

print("========== MERGE COMPLETE ==========")
print("CSV files merged:", len(csv_files))
print("Total rows:", len(combined))
print("Columns:", list(combined.columns))
print("Saved to:", OUTPUT_FILE)
