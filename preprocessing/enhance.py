import cv2
import numpy as np


def apply_clahe(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    return enhanced


def gamma_correction(image, gamma=1.2):

    invGamma = 1.0 / gamma

    table = np.array([
        ((i / 255.0) ** invGamma) * 255
        for i in np.arange(256)
    ]).astype("uint8")

    return cv2.LUT(image, table)


def denoise(image):

    return cv2.bilateralFilter(
        image,
        9,
        75,
        75
    )


def preprocess(image_path):

    image = cv2.imread(image_path)

    image = apply_clahe(image)

    image = gamma_correction(image)

    image = denoise(image)

    return image