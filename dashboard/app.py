"""
LensRoad – AI-Powered Road Damage Assessment and Smart Civic Complaint Routing System
Flask Backend Application
"""

from datetime import datetime, timezone
import io
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from model import CLASSES
from predict import (
    CHECKPOINT_PATH,
    THRESHOLDS_PATH,
    load_inference_bundle,
    predict_pil_image,
)

# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

MODEL_REGISTRY = {
    "MobileNetV2": {"status": "ACTIVE", "enabled": True},
    "ResNet50": {"status": "COMING SOON", "enabled": False},
    "EfficientNetB0": {"status": "COMING SOON", "enabled": False},
    "DenseNet121": {"status": "COMING SOON", "enabled": False},
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES
app.config["JSON_SORT_KEYS"] = False


# ==========================================
# 2. LOAD TRAINED MODEL & THRESHOLDS
# ==========================================

MODEL = None
THRESHOLDS = None
LOAD_ERROR = None

try:
    MODEL, THRESHOLDS = load_inference_bundle()
    print(f"[LensRoad] Loaded MobileNetV2 checkpoint: {CHECKPOINT_PATH}")
    print(f"[LensRoad] Loaded tuned thresholds: {THRESHOLDS_PATH}")
except Exception as exc:
    LOAD_ERROR = str(exc)
    print(f"[LensRoad] WARNING: Could not load model bundle: {LOAD_ERROR}")


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def is_allowed_file(filename: str) -> bool:
    """Check whether filename has an allowed image extension."""
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def format_display_name(class_name: str) -> str:
    """Convert underscore-separated class name to readable display label."""
    return class_name.replace("_", " ")


# ==========================================
# 4. ERROR HANDLERS
# ==========================================

@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err):
    return jsonify({
        "success": False,
        "error": f"Image file exceeds the maximum allowed size of {MAX_FILE_SIZE_MB} MB.",
    }), 413


# ==========================================
# 5. ROUTES
# ==========================================

@app.route("/", methods=["GET"])
def index():
    """Serve the LensRoad AI Dashboard."""
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    """Return backend readiness, loaded model status, and class thresholds."""
    model_ready = MODEL is not None and THRESHOLDS is not None
    thresholds_map = {}
    if THRESHOLDS is not None:
        thresholds_map = {
            cls: round(float(t), 4) for cls, t in zip(CLASSES, THRESHOLDS)
        }

    return jsonify({
        "status": "online" if model_ready else "degraded",
        "model_loaded": model_ready,
        "active_model": "MobileNetV2" if model_ready else None,
        "models": MODEL_REGISTRY,
        "classes": CLASSES,
        "thresholds": thresholds_map,
        "error": LOAD_ERROR,
    }), 200 if model_ready else 503


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Run real MobileNetV2 multi-label road damage inference on an uploaded image."""
    if MODEL is None or THRESHOLDS is None:
        return jsonify({
            "success": False,
            "error": (
                "MobileNetV2 model or threshold file is not loaded on the server. "
                f"Details: {LOAD_ERROR or 'Unknown initialization error.'}"
            ),
        }), 503

    selected_model = (request.form.get("model") or "MobileNetV2").strip()
    if selected_model not in MODEL_REGISTRY:
        return jsonify({
            "success": False,
            "error": f"Unknown model '{selected_model}'.",
        }), 400

    if not MODEL_REGISTRY[selected_model]["enabled"]:
        return jsonify({
            "success": False,
            "error": (
                f"{selected_model} is marked as Coming Soon and is not yet "
                "trained or integrated. Please select MobileNetV2."
            ),
        }), 400

    if "image" not in request.files:
        return jsonify({
            "success": False,
            "error": "No image file was provided in the request.",
        }), 400

    file = request.files["image"]
    if not file or not file.filename:
        return jsonify({
            "success": False,
            "error": "Empty file upload. Please select or capture a valid road image.",
        }), 400

    safe_name = secure_filename(file.filename) or "captured_road.jpg"
    if not is_allowed_file(safe_name):
        return jsonify({
            "success": False,
            "error": "Unsupported file format. Please upload a JPG, JPEG, or PNG image.",
        }), 400

    image_bytes = file.read()
    if not image_bytes:
        return jsonify({
            "success": False,
            "error": "Uploaded image file is empty.",
        }), 400

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        return jsonify({
            "success": False,
            "error": f"Image size exceeds the {MAX_FILE_SIZE_MB} MB limit.",
        }), 413

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(image_bytes)) as img:
            probabilities, detected_flags = predict_pil_image(img, MODEL, THRESHOLDS)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return jsonify({
            "success": False,
            "error": f"Invalid or corrupted image file: {exc}",
        }), 400
    except Exception as exc:
        return jsonify({
            "success": False,
            "error": f"Inference failed: {exc}",
        }), 500

    results = []
    detected_classes = []

    for class_name, prob, thresh, is_detected in zip(
        CLASSES, probabilities, THRESHOLDS, detected_flags
    ):
        prob_float = float(prob)
        thresh_float = float(thresh)
        detected_bool = bool(is_detected)

        if detected_bool:
            detected_classes.append(class_name)

        results.append({
            "class_name": class_name,
            "display_name": format_display_name(class_name),
            "probability": round(prob_float, 6),
            "probability_percent": round(prob_float * 100.0, 2),
            "threshold": round(thresh_float, 2),
            "detected": detected_bool,
        })

    timestamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    return jsonify({
        "success": True,
        "model": selected_model,
        "timestamp": timestamp,
        "filename": safe_name,
        "detected_classes": detected_classes,
        "any_detected": len(detected_classes) > 0,
        "predictions": results,
        "note": (
            "These percentages represent model classification probabilities, "
            "NOT the percentage of road surface damaged. This classifier does "
            "not perform segmentation or damaged-road area estimation."
        ),
    }), 200


if __name__ == "__main__":
    host = os.environ.get("LENSROAD_HOST", "0.0.0.0")
    port = int(os.environ.get("LENSROAD_PORT", "5000"))
    debug = os.environ.get("LENSROAD_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
