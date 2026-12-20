
from ultralytics import YOLO

# Continue training from the previous model
model = YOLO(
    "runs/segment/LensRoad_Results/road_seg_fast/weights/last.pt"
)

model.train(
    data="road_yolo/data.yaml",
    epochs=10,
    imgsz=320,
    batch=2,
    workers=0,
    device="cpu",
    fraction=0.20,
    project="LensRoad_Results",
    name="road_seg_improved"
)
