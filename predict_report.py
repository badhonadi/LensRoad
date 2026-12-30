from pathlib import Path
import argparse
import base64
import html
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CLASSES = ["Cracks", "Damaged_Asphalt", "Potholes",
           "Water_Filled_Potholes", "Open_Manhole"]
DEVICE = torch.device("cpu")
ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "best_mobilenetv2.pth"
THRESHOLDS = ROOT / "checkpoints" / "best_thresholds.npy"
OUT_DIR = ROOT / "results" / "prediction_reports"

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def load_model():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")
    try:
        ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    except TypeError:
        ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    if state and all(k.startswith("module.") for k in state):
        state = {k[7:]: v for k, v in state.items()}
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Create a visual HTML report for a LensRoad prediction."
    )
    parser.add_argument("image", help="Road image path, e.g. my_roads_image.jpg")
    args = parser.parse_args()
    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = (Path.cwd() / image_path).resolve()
    if not image_path.is_file():
        parser.error(f"Image not found: {image_path}")
    if not THRESHOLDS.is_file():
        raise FileNotFoundError(f"Threshold file not found: {THRESHOLDS}")

    image = Image.open(image_path).convert("RGB")
    tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    model = load_model()
    thresholds = np.asarray(np.load(THRESHOLDS), dtype=np.float32).reshape(-1)
    if len(thresholds) != len(CLASSES):
        raise ValueError(f"Expected {len(CLASSES)} thresholds; found {len(thresholds)}")

    with torch.no_grad():
        probs = torch.sigmoid(model(tensor)).squeeze(0).cpu().numpy()
    detected = probs >= thresholds

    mime = "image/png" if image_path.suffix.lower() == ".png" else (
        "image/webp" if image_path.suffix.lower() == ".webp" else "image/jpeg"
    )
    img_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    bars = []
    tags = []
    for name, p, t, hit in zip(CLASSES, probs, thresholds, detected):
        pct = float(p) * 100
        status = "DETECTED" if hit else "Not detected"
        status_class = "hit" if hit else "miss"
        bars.append(f"""
        <div class="item">
          <div class="heading"><span>{html.escape(name.replace('_', ' '))}</span>
          <b>{pct:.2f}%</b></div>
          <div class="track"><div class="bar" style="width:{pct:.2f}%"></div></div>
          <div class="meta"><span>Threshold: {float(t):.2f}</span>
          <strong class="{status_class}">{status}</strong></div>
        </div>""")
        if hit:
            tags.append(f'<span class="tag">{html.escape(name.replace("_", " "))} · {pct:.2f}%</span>')

    detected_html = " ".join(tags) if tags else '<span class="tag muted">No class crossed its threshold</span>'
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LensRoad Prediction Report</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;padding:28px;background:#f2f4f7;color:#172033;font-family:Arial,sans-serif}}
main{{max-width:1000px;margin:auto}} h1{{margin:0 0 6px}} .sub,.filename,footer{{color:#667085;font-size:13px}}
.grid{{display:grid;grid-template-columns:1.05fr 1fr;gap:18px;margin-top:20px}}
.card{{background:white;border:1px solid #e3e7ee;border-radius:15px;padding:20px}}
h2{{font-size:18px;margin:0 0 16px}} img{{width:100%;max-height:520px;object-fit:contain;background:#eef1f5;border-radius:9px}}
.filename{{margin-top:10px;overflow-wrap:anywhere}} .item{{margin:0 0 19px}}
.heading,.meta{{display:flex;justify-content:space-between;gap:12px}} .heading{{font-size:14px;margin-bottom:7px}}
.track{{height:10px;background:#edf0f4;border-radius:20px;overflow:hidden}} .bar{{height:100%;background:#4778d8;border-radius:20px}}
.meta{{font-size:12px;color:#7b8494;margin-top:6px}} .hit{{color:#15803d}} .miss{{color:#7b8494}}
.summary{{border-top:1px solid #edf0f4;padding-top:15px}} .tag{{display:inline-block;background:#e8f6ed;color:#166534;padding:8px 10px;border-radius:20px;font-size:13px;font-weight:bold;margin:5px 5px 0 0}}
.tag.muted{{background:#eef1f5;color:#596273}} .note{{margin-top:18px;padding:14px;background:#fff7e5;border:1px solid #f1dfad;border-radius:10px;font-size:13px;line-height:1.5;color:#72551a}}
footer{{text-align:center;margin-top:18px}} @media(max-width:720px){{body{{padding:14px}}.grid{{grid-template-columns:1fr}}}}
@media print{{body{{background:white;padding:0}}.card{{box-shadow:none}}}}
</style></head><body><main>
<h1>LensRoad Prediction Report</h1><div class="sub">Multi-label road damage classification · MobileNetV2 · CPU</div>
<div class="grid">
<section class="card"><h2>Input road image</h2>
<img src="data:{mime};base64,{img_data}" alt="Input road image">
<div class="filename">{html.escape(image_path.name)}</div></section>
<section class="card"><h2>Class probabilities</h2>
{''.join(bars)}<div class="summary"><b>Detected classes</b><div>{detected_html}</div></div></section>
</div>
<div class="note"><b>Important:</b> Probabilities are image-level classification scores.
A class is marked detected when its score meets or exceeds its tuned threshold.
These scores are not the percentage of road area damaged. This classifier does
not draw damage boundaries or calculate damaged-road area.</div>
<footer>LensRoad · Prediction demonstration report</footer>
</main></body></html>"""

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = OUT_DIR / f"{image_path.stem}_prediction_report.html"
    report.write_text(page, encoding="utf-8")
    print("\n========== LENSROAD VISUAL REPORT ==========")
    print(f"Image: {image_path}")
    print("Detected classes:")
    hits = [(n, float(p) * 100) for n, p, yes in zip(CLASSES, probs, detected) if yes]
    if hits:
        for name, pct in hits:
            print(f"- {name}: {pct:.2f}% probability")
    else:
        print("- No class crossed its tuned threshold.")
    print(f"\nHTML report saved to:\n{report}")
    print("Open the HTML file in a browser to view or print it.")
    print("============================================")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
