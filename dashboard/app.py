
"""
LensRoad - AI-Powered Road Damage Assessment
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
    "MobileNetV2": {
        "status": "LOADING",
        "enabled": False,
        "description": "MobileNetV2 road damage classifier",
    },
    "ResNet50": {
        "status": "COMING SOON",
        "enabled": False,
        "description": "Awaiting trained checkpoint and integration",
    },
    "EfficientNetB0": {
        "status": "COMING SOON",
        "enabled": False,
        "description": "Awaiting trained checkpoint and integration",
    },
    "DenseNet121": {
        "status": "COMING SOON",
        "enabled": False,
        "description": "Awaiting trained checkpoint and integration",
    },
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES
app.config["JSON_SORT_KEYS"] = False


# ==========================================
# 2. MODEL BUNDLE STORAGE
# ==========================================

MODEL_BUNDLES = {}
MODEL_ERRORS = {}


def load_available_models():
    """
    Load all models that have been integrated.

    Each model gets its own model and threshold bundle.
    New models can be registered here later.
    """

    try:
        model, thresholds = load_inference_bundle()

        MODEL_BUNDLES["MobileNetV2"] = {
            "model": model,
            "thresholds": thresholds,
            "predictor": predict_pil_image,
        }

        MODEL_REGISTRY["MobileNetV2"]["status"] = "ACTIVE"
        MODEL_REGISTRY["MobileNetV2"]["enabled"] = True

        print(f"[LensRoad] Loaded MobileNetV2: {CHECKPOINT_PATH}")
        print(f"[LensRoad] Loaded thresholds: {THRESHOLDS_PATH}")

    except Exception as exc:
        MODEL_ERRORS["MobileNetV2"] = str(exc)
        MODEL_REGISTRY["MobileNetV2"]["status"] = "UNAVAILABLE"

        print(f"[LensRoad] MobileNetV2 loading failed: {exc}")


load_available_models()


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def is_allowed_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def format_display_name(class_name):
    return class_name.replace("_", " ")


def current_timestamp():
    return datetime.now(timezone.utc).astimezone().isoformat(
        timespec="seconds"
    )


def read_uploaded_image():
    """
    Validate and read an uploaded image.
    Returns: image, filename, error, status_code
    """

    if "image" not in request.files:
        return None, None, "No image file was provided.", 400

    file = request.files["image"]

    if not file or not file.filename:
        return None, None, "Please select a valid image.", 400

    safe_name = secure_filename(file.filename) or "road_image.jpg"

    if not is_allowed_file(safe_name):
        return (
            None,
            None,
            "Only JPG, JPEG, and PNG images are supported.",
            400,
        )

    image_bytes = file.read()

    if not image_bytes:
        return None, None, "Uploaded image is empty.", 400

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        return (
            None,
            None,
            f"Image exceeds {MAX_FILE_SIZE_MB} MB.",
            413,
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()

        with Image.open(io.BytesIO(image_bytes)) as img:
            image = img.convert("RGB")

        return image, safe_name, None, 200

    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return (
            None,
            None,
            f"Invalid or corrupted image: {exc}",
            400,
        )


def run_model_prediction(model_name, image):
    """Run prediction using one registered model."""

    bundle = MODEL_BUNDLES[model_name]

    probabilities, detected_flags = bundle["predictor"](
        image,
        bundle["model"],
        bundle["thresholds"],
    )

    thresholds = bundle["thresholds"]

    results = []
    detected_classes = []

    for class_name, probability, threshold, detected in zip(
        CLASSES,
        probabilities,
        thresholds,
        detected_flags,
    ):
        probability = float(probability)
        threshold = float(threshold)
        detected = bool(detected)

        if detected:
            detected_classes.append(class_name)

        results.append({
            "class_name": class_name,
            "display_name": format_display_name(class_name),
            "probability": round(probability, 6),
            "probability_percent": round(probability * 100, 2),
            "threshold": round(threshold, 2),
            "detected": detected,
        })

    return {
        "model": model_name,
        "status": "success",
        "detected_classes": detected_classes,
        "any_detected": bool(detected_classes),
        "predictions": results,
    }


def unavailable_model_result(model_name):
    """Return an honest status for models not yet integrated."""

    return {
        "model": model_name,
        "status": "unavailable",
        "message": (
            MODEL_ERRORS.get(model_name)
            or "This model has not been trained and integrated yet."
        ),
        "predictions": [],
    }


def prediction_note():
    return (
        "Percentages represent image-level classification probabilities, "
        "NOT the percentage of road surface damaged. "
        "This classifier does not perform segmentation or "
        "damaged-road area estimation."
    )


# ==========================================
# 4. ERROR HANDLERS
# ==========================================

@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err):
    return jsonify({
        "success": False,
        "error": f"Image exceeds the {MAX_FILE_SIZE_MB} MB limit.",
    }), 413


# ==========================================
# 5. MAIN DASHBOARD
# ==========================================

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


# ==========================================
# 6. HEALTH API
# ==========================================

@app.route("/api/health", methods=["GET"])
def health():

    active_models = [
        name
        for name, bundle in MODEL_BUNDLES.items()
        if bundle is not None
    ]

    mobile_bundle = MODEL_BUNDLES.get("MobileNetV2")

    thresholds_map = {}

    if mobile_bundle:
        thresholds_map = {
            cls: round(float(threshold), 4)
            for cls, threshold in zip(
                CLASSES,
                mobile_bundle["thresholds"],
            )
        }

    return jsonify({
        "status": "online" if active_models else "degraded",
        "model_loaded": bool(active_models),
        "active_model": "MobileNetV2" if mobile_bundle else None,
        "available_models": active_models,
        "models": MODEL_REGISTRY,
        "classes": CLASSES,
        "thresholds": thresholds_map,
        "errors": MODEL_ERRORS,
    }), 200 if active_models else 503


# ==========================================
# 7. SINGLE MODEL PREDICTION API
# ==========================================

@app.route("/api/predict", methods=["POST"])
def api_predict():

    selected_model = (
        request.form.get("model") or "MobileNetV2"
    ).strip()

    if selected_model not in MODEL_REGISTRY:
        return jsonify({
            "success": False,
            "error": f"Unknown model: {selected_model}",
        }), 400

    if selected_model not in MODEL_BUNDLES:
        return jsonify({
            "success": False,
            "error": (
                f"{selected_model} is not available yet. "
                "Please select an integrated model."
            ),
        }), 503

    image, filename, error, status_code = read_uploaded_image()

    if error:
        return jsonify({
            "success": False,
            "error": error,
        }), status_code

    try:
        result = run_model_prediction(selected_model, image)

        return jsonify({
            "success": True,
            "model": selected_model,
            "timestamp": current_timestamp(),
            "filename": filename,
            "detected_classes": result["detected_classes"],
            "any_detected": result["any_detected"],
            "predictions": result["predictions"],
            "note": prediction_note(),
        }), 200

    except Exception as exc:
        return jsonify({
            "success": False,
            "error": f"Inference failed: {exc}",
        }), 500


# ==========================================
# 8. COMPARE ALL MODELS API
# ==========================================

@app.route("/api/compare", methods=["POST"])
def api_compare():

    image, filename, error, status_code = read_uploaded_image()

    if error:
        return jsonify({
            "success": False,
            "error": error,
        }), status_code

    comparison_results = []

    for model_name in MODEL_REGISTRY:

        if model_name not in MODEL_BUNDLES:
            comparison_results.append(
                unavailable_model_result(model_name)
            )
            continue

        try:
            result = run_model_prediction(model_name, image)
            comparison_results.append(result)

        except Exception as exc:
            comparison_results.append({
                "model": model_name,
                "status": "error",
                "message": str(exc),
                "predictions": [],
            })

    successful_count = sum(
        1
        for result in comparison_results
        if result["status"] == "success"
    )

    return jsonify({
        "success": successful_count > 0,
        "mode": "compare_all",
        "timestamp": current_timestamp(),
        "filename": filename,
        "available_model_count": successful_count,
        "total_model_count": len(MODEL_REGISTRY),
        "results": comparison_results,
        "note": prediction_note(),
    }), 200 if successful_count > 0 else 503


# ==========================================
# 9. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    host = os.environ.get("LENSROAD_HOST", "0.0.0.0")
    port = int(os.environ.get("LENSROAD_PORT", "5000"))
    debug = os.environ.get(
        "LENSROAD_DEBUG", "false"
    ).lower() == "true"

    app.run(
        host=host,
        port=port,
        debug=debug,
    )
