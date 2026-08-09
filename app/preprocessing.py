import cv2
import numpy as np


# ===========================================
# CLAHE
# ===========================================

def apply_clahe(image):

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))

    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ===========================================
# Bilateral Denoising
# ===========================================

def apply_bilateral(image):

    return cv2.bilateralFilter(
        image,
        d=9,
        sigmaColor=75,
        sigmaSpace=75
    )


# ===========================================
# Gamma Correction
# ===========================================

def apply_gamma(image, gamma=1.2):

    inv_gamma = 1.0 / gamma

    table = np.array(
        [
            ((i / 255.0) ** inv_gamma) * 255
            for i in np.arange(256)
        ]
    ).astype("uint8")

    return cv2.LUT(image, table)


# ===========================================
# Combined Enhancement
# ===========================================

def apply_all(image):

    image = apply_clahe(image)

    image = apply_bilateral(image)

    image = apply_gamma(image)

    return image