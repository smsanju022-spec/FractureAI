from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np

# Project root
ROOT = Path(__file__).resolve().parent.parent

# Load trained model
MODEL_PATH = ROOT / "outputs" / "fracture_detector" / "weights" / "best.pt"

print("Loading model:", MODEL_PATH)

model = YOLO(MODEL_PATH)


def predict_image(image_path):
    """
    Runs YOLO prediction and returns:
    - detected image path
    - detected classes
    """

    # =====================================================
    # Image Preprocessing - Bilateral Denoising
    # =====================================================

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    image = cv2.bilateralFilter(
        image,
        d=9,
        sigmaColor=75,
        sigmaSpace=75
    )

# Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

# Split channels
    l, a, b = cv2.split(lab)

# Apply CLAHE to the L (lightness) channel
    clahe = cv2.createCLAHE(
       clipLimit=2.0,
       tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

# Merge channels back
    lab = cv2.merge((l, a, b))

# Convert back to BGR
    image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Gamma Correction
    gamma = 1.2

    invGamma = 1.0 / gamma

    table = np.array([
      ((i / 255.0) ** invGamma) * 255
      for i in np.arange(0, 256)
    ]).astype("uint8")

    image = cv2.LUT(image, table)

    print("✓ Gamma Correction Applied")

    # Save temporary preprocessed image
    temp_image = ROOT / "outputs" / "temp_preprocessed.png"
    cv2.imwrite(str(temp_image), image)

    # =====================================================
    # YOLO Prediction
    # =====================================================

    results = model.predict(
        source=image_path,
        conf=0.25,
        imgsz=640,
        save=True,
        project=ROOT / "outputs",
        name="prediction",
        exist_ok=True
    )

    result = results[0]

    print("Save directory:", result.save_dir)
    print("Files inside:")

    for f in Path(result.save_dir).iterdir():
        print(f.name)

    detected = []

    for box in result.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        name = model.names[cls]

        detected.append({
            "name": name,
            "confidence": round(conf * 100, 1)
        })

    # Get latest prediction image
    saved_files = list(Path(result.save_dir).glob("*"))

    output_image = max(saved_files, key=lambda f: f.stat().st_mtime)

    return str(output_image), detected