from ultralytics import YOLO
from pathlib import Path
import cv2
import shutil

from app.preprocessing import (
    apply_clahe,
    apply_bilateral,
    apply_gamma,
    apply_all
)

# =====================================================
# Project Root
# =====================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "outputs" / "fracture_detector" / "weights" / "best.pt"

print("Loading model:", MODEL_PATH)

model = YOLO(MODEL_PATH)

print("******** NEW PREDICT.PY LOADED ********")

# =====================================================
# Output Folders
# =====================================================

PROCESSED_DIR = ROOT / "outputs" / "processed"
DETECTION_DIR = ROOT / "outputs" / "detections"

# =====================================================
# Clean Previous Outputs
# =====================================================

def clean_output():

    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)

    if DETECTION_DIR.exists():
        shutil.rmtree(DETECTION_DIR)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DETECTION_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================
# Save Image
# =====================================================

def save_image(image, filename):

    filepath = PROCESSED_DIR / filename

    cv2.imwrite(str(filepath), image)

    return filepath

# =====================================================
# Run YOLO
# =====================================================

def run_yolo(image_path, save_name):

    results = model.predict(
    source=str(image_path),
    conf=0.25,
    imgsz=640,
    save=True,
    show_labels=True,
    show_conf=True,
    project=ROOT / "outputs",
    name="temp_prediction",
    exist_ok=True
)
    result = results[0]

    latest = max(
        Path(result.save_dir).glob("*"),
        key=lambda x: x.stat().st_mtime
    )

    final_path = DETECTION_DIR / f"{save_name}_detect.png"

    shutil.copy(latest, final_path)

    detected = []

    for box in result.boxes:

        cls = int(box.cls[0])
        conf = float(box.conf[0])
        name = model.names[cls]

    # Ignore text detections
        if name.lower() == "text":
           continue

        detected.append(
        {
            "name": name,
            "confidence": round(conf * 100, 1)
        }
    )

    print("\nDetected Objects:")
    for obj in detected:
     print(obj)

    return str(final_path), detected

# =====================================================
# Main Prediction
# =====================================================

def predict_image(image_path):

    clean_output()

    original = cv2.imread(image_path)

    if original is None:
        raise FileNotFoundError(image_path)

    # Generate all preprocessing variants
# Step 1 : CLAHE
    clahe = apply_clahe(original.copy())

# Step 2 : CLAHE + Bilateral
    bilateral = apply_bilateral(clahe.copy())

# Step 3 : CLAHE + Bilateral + Gamma
    gamma = apply_gamma(bilateral.copy())

# Final Enhanced Image
    enhanced = gamma.copy()
    # Save processed images

    original_path = save_image(original, "original.png")

    clahe_path = save_image(clahe, "clahe.png")

    bilateral_path = save_image(bilateral, "bilateral.png")

    gamma_path = save_image(gamma, "gamma.png")

    enhanced_path = save_image(enhanced, "enhanced.png")

        # ==========================================
    # Run YOLO on all images
    # ==========================================

    original_detect, original_results = run_yolo(
    original_path,
    "original"
)

    clahe_detect, clahe_results = run_yolo(
    clahe_path,
    "clahe"
)

    bilateral_detect, bilateral_results = run_yolo(
    bilateral_path,
    "bilateral"
)

    gamma_detect, gamma_results = run_yolo(
    gamma_path,
    "gamma"
)

    enhanced_detect, enhanced_results = run_yolo(
    enhanced_path,
    "enhanced"
)
    all_results = enhanced_results
        # ==========================================
    # Return everything
    # ==========================================

    return {
        "processed": {
            "original": str(original_path),
            "clahe": str(clahe_path),
            "bilateral": str(bilateral_path),
            "gamma": str(gamma_path),
            "enhanced": str(enhanced_path)
        },

        "detections": {
    "original": original_detect,
    "enhanced": enhanced_detect
},

        "results": all_results
    }