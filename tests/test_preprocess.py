import numpy as np

from eyecolor.preprocess import (
    CROP_SCALE, NEUTRAL, EyeLocation, estimate_gains, locate_closeup, make_crop, plausible_landmarks,
)


def test_closeup_finds_iris(synthetic_eye):
    img, (cx, cy), r, _ = synthetic_eye
    eye = locate_closeup(img)
    assert eye.method == "hough"
    assert abs(eye.center[0] - cx) < 5 and abs(eye.center[1] - cy) < 5
    assert abs(eye.radius - r) < 0.2 * r


def test_white_balance_undoes_warm_tint(synthetic_eye):
    img, c, r, tint = synthetic_eye
    gains, method = estimate_gains(img, EyeLocation("unknown", c, r, "hough"))
    assert method == "sclera"
    corrected = tint * gains
    # After correction the three channels respond (nearly) equally.
    assert corrected.max() / corrected.min() < 1.05
    # Blue was suppressed by the warm light, so it gets boosted the most.
    assert gains[2] > gains[1] > gains[0]


def test_crop_masks_pupil_and_glare(synthetic_eye):
    img, c, r, _ = synthetic_eye
    crop = make_crop(img, EyeLocation("unknown", c, r, "hough"), out_size=112)
    s = 112
    assert crop.image.shape == (s, s, 3) and crop.image.dtype == np.uint8
    assert (crop.image[s // 2, s // 2] == NEUTRAL).all()   # pupil masked
    assert (crop.image[0, 0] == NEUTRAL).all()             # corner outside the ring masked
    # A pixel in the middle of the iris ring keeps a blue colour after white balance.
    px = crop.image[s // 2, s // 2 - int(0.6 * s / (2 * CROP_SCALE))].astype(int)
    assert px[2] > px[0] + 40
    assert 0.85 < crop.coverage <= 1.0       # only the glare dot is lost
    assert crop.usable


def test_eyelid_contour_reduces_coverage(synthetic_eye):
    img, (cx, cy), r, _ = synthetic_eye
    # Upper lid sits across the iris: contour only covers the lower half.
    contour = np.array([[cx - 100, cy], [cx + 100, cy], [cx + 100, cy + 60], [cx - 100, cy + 60]], np.float32)
    eye = EyeLocation("left", (cx, cy), r, "landmarks", contour, openness=0.12)
    crop = make_crop(img, eye, out_size=112)
    assert 0.3 < crop.coverage < 0.6
    assert "eye_closed" in crop.flags


def test_tiny_iris_is_unusable(synthetic_eye):
    img, c, _, _ = synthetic_eye
    crop = make_crop(img, EyeLocation("unknown", c, 4.0, "center"), out_size=64)
    assert "tiny_iris" in crop.flags and not crop.usable


def test_landmark_plausibility():
    def eye(r, width):
        return EyeLocation("left", (0, 0), r, "landmarks", eye_width=width)
    assert plausible_landmarks(eye(12, 50))        # iris ~half the eye width
    assert not plausible_landmarks(eye(40, 50))    # iris wider than the eye
    assert not plausible_landmarks(eye(2, 50))     # iris a speck inside a big eye
    assert plausible_landmarks(EyeLocation("unknown", (0, 0), 10, "hough"))  # no width: not judged
