import cv2
import numpy as np
import pytest


@pytest.fixture
def synthetic_eye():
    """Close-up of a blue eye under warm light: (image RGB, centre, iris radius, warm tint)."""
    tint = np.array([1.15, 1.0, 0.8])  # warm lighting: more red, less blue
    h, w, r = 240, 320, 40
    c = (w // 2, h // 2)
    img = np.zeros((h, w, 3), np.float32)
    img[:] = (190, 150, 130)                                          # skin
    cv2.ellipse(img, c, (120, 60), 0, 0, 360, (210, 210, 210), -1)    # sclera (neutral before tint, unclipped after)
    cv2.circle(img, c, r, (70, 110, 170), -1)                         # blue iris
    cv2.circle(img, c, 12, (10, 10, 10), -1)                          # pupil
    cv2.circle(img, (c[0] + 15, c[1] - 15), 4, (255, 255, 255), -1)   # specular highlight (after tint)
    img = img * tint
    cv2.circle(img, (c[0] + 15, c[1] - 15), 4, (255, 255, 255), -1)
    return np.clip(img, 0, 255).astype(np.uint8), c, r, tint
