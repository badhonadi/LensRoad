import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

image_name = "21_jpg.rf.bcce70df9f5647ccfeff41d6adadd1e7.jpg"

image_path = Path("road_yolo/images/val") / image_name
label_path = Path("road_yolo/labels/val") / (Path(image_name).stem + ".txt")
model_path = "runs/segment/LensRoad_Results/road_seg_improved/weights/best.pt"

if not image_path.exists():
    raise FileNotFoundError(f"Original image not found: {image_path}")
if not label_path.exists():
    raise FileNotFoundError(f"Ground-truth label not found: {label_path}")
if not Path(model_path).exists():
    raise FileNotFoundError(f"Model weights not found: {model_path}")

image = cv2.imread(str(image_path))
height, width = image.shape[:2]

# Draw ground-truth polygons in green.
with open(label_path, "r") as file:
    for line in file:
        values = list(map(float, line.split()))
        points = np.array(
            [
                [int(values[i] * width), int(values[i + 1] * height)]
                for i in range(1, len(values), 2)
            ],
            dtype=np.int32,
        )
        if len(points) >= 3:
            cv2.polylines(image, [points], True, (0, 255, 0), 2)

# Draw model-predicted polygons in red.
model = YOLO(model_path)
results = model.predict(
    source=str(image_path),
    imgsz=320,
    conf=0.25,
    verbose=False,
)

for result in results:
    if result.masks is not None:
        for polygon in result.masks.xy:
            points = polygon.astype(np.int32)
            if len(points) >= 3:
                cv2.polylines(image, [points], True, (0, 0, 255), 2)

cv2.putText(
    image, "Ground Truth: GREEN", (10, 25),
    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
)
cv2.putText(
    image, "Prediction: RED", (10, 50),
    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
)

output_dir = Path("LensRoad_Results")
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "gt_vs_prediction.jpg"
cv2.imwrite(str(output_path), image)

print(f"Comparison saved: {output_path}")
