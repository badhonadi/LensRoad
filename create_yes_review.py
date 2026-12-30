from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from PIL import Image

from data_loader import train_dataset

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
AUDIT_DIR = Path('results/training_annotation_audit')
COMBINED_CSV = AUDIT_DIR / 'combined_training_audit.csv'
OUTPUT_CSV = AUDIT_DIR / 'yes_candidates_for_full_review.csv'
OUTPUT_IMAGE = AUDIT_DIR / 'yes_candidates_contact_sheet.png'

# --------------------------------------------------
# LOAD REVIEWED AUDIT
# --------------------------------------------------
if not COMBINED_CSV.exists():
    raise FileNotFoundError(f'Combined CSV not found: {COMBINED_CSV}')

df = pd.read_csv(COMBINED_CSV)
required = ['Rank', 'Image_ID', 'Filename', 'Crack_Probability',
            'Existing_Annotations', 'Crack_Actually_Present',
            'Missing_Crack_Annotation', 'Reviewer_Notes']
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f'Missing required CSV columns: {missing}')

# YES means reviewer marked a crack as actually present.
yes_df = df[
    df['Crack_Actually_Present'].astype(str).str.strip().str.upper().eq('YES')
].copy()
yes_df = yes_df.sort_values('Rank').reset_index(drop=True)

if yes_df.empty:
    raise ValueError('No YES rows found in Crack_Actually_Present column.')

print('Total rows in combined audit:', len(df))
print('YES candidates selected:', len(yes_df))

# --------------------------------------------------
# MAP IMAGE IDS TO COCO IMAGE INFO / ANNOTATIONS
# --------------------------------------------------
images_by_id = {int(img['id']): img for img in train_dataset.images}
category_map = {cat['id']: cat['name'] for cat in train_dataset.categories}
annotations_by_image = {}
for ann in train_dataset.annotations:
    annotations_by_image.setdefault(int(ann['image_id']), []).append(ann)

records = []
missing_images = []
for _, row in yes_df.iterrows():
    image_id = int(row['Image_ID'])
    image_info = images_by_id.get(image_id)
    if image_info is None:
        missing_images.append((image_id, row['Filename']))
        continue

    # Use the actual path convention from the project's COCO dataset loader.
    image_path = Path(train_dataset.split_dir) / image_info['file_name']
    if not image_path.exists():
        missing_images.append((image_id, str(image_path)))
        continue

    anns = annotations_by_image.get(image_id, [])
    records.append({
        'rank': int(row['Rank']),
        'image_id': image_id,
        'filename': image_info['file_name'],
        'probability': row['Crack_Probability'],
        'existing_annotations': row['Existing_Annotations'],
        'reviewer_note': row['Reviewer_Notes'],
        'path': image_path,
        'annotations': anns,
    })

if missing_images:
    print('\nWARNING: Could not locate these image IDs/files:')
    for item in missing_images:
        print(item)

if not records:
    raise RuntimeError('None of the YES images could be matched to files in the training dataset.')

# Save a focused review CSV, retaining the original reviewer decisions/notes.
export_rows = []
for rec in records:
    original = yes_df[yes_df['Image_ID'].astype(int).eq(rec['image_id'])].iloc[0].to_dict()
    original['Full_Resolution_Image_Path'] = str(rec['path'])
    export_rows.append(original)
pd.DataFrame(export_rows).to_csv(OUTPUT_CSV, index=False)

# --------------------------------------------------
# CONTACT SHEET: ORIGINAL COCO ANNOTATIONS OVERLAID
# --------------------------------------------------
cols = 4
rows = int(np.ceil(len(records) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(20, rows * 5))
axes = np.array(axes).reshape(-1)

for ax, rec in zip(axes, records):
    with Image.open(rec['path']) as im:
        image = im.convert('RGB')
    ax.imshow(image)

    for ann in rec['annotations']:
        segmentation = ann.get('segmentation', [])
        if isinstance(segmentation, list):
            for polygon in segmentation:
                if isinstance(polygon, list) and len(polygon) >= 6:
                    pts = np.asarray(polygon, dtype=float).reshape(-1, 2)
                    ax.add_patch(Polygon(pts, closed=True, fill=False,
                                         edgecolor='yellow', linewidth=2))
        bbox = ann.get('bbox')
        if isinstance(bbox, list) and len(bbox) == 4:
            x, y, w, h = bbox
            ax.add_patch(Rectangle((x, y), w, h, fill=False,
                                   edgecolor='lime', linewidth=1.5))

    ax.set_title(
        f"Rank {rec['rank']} | ID {rec['image_id']}\n"
        f"Model crack prob: {float(rec['probability']):.3f}\n"
        f"Existing: {rec['existing_annotations']}",
        fontsize=8
    )
    ax.axis('off')

for ax in axes[len(records):]:
    ax.axis('off')

fig.suptitle(
    'YES candidates: full-resolution verification needed\n'
    'Yellow = COCO polygon; Green = COCO bounding box',
    fontsize=15
)
plt.tight_layout()
fig.savefig(OUTPUT_IMAGE, dpi=180, bbox_inches='tight')
plt.close(fig)

print('\n========== YES CANDIDATE EXPORT COMPLETE ==========')
print('YES rows in combined CSV:', len(yes_df))
print('Images successfully matched:', len(records))
print('Missing images:', len(missing_images))
print('Review CSV:', OUTPUT_CSV)
print('Contact sheet:', OUTPUT_IMAGE)
print('\nImportant: YES is a preliminary human review decision, not yet a confirmed COCO annotation correction.')
