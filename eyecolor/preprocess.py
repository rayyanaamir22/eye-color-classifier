"""Shared iris preprocessing: find each iris, crop it, correct white balance, mask it.

This is the single definition of "what the model sees". Dataset building,
training, Python inference and the browser demo (``web/src/preprocess.ts``)
must all follow it step for step:

1. Locate each eye.
   * Full-face images: MediaPipe Face Landmarker. Iris centre = landmark 468
     (right) / 473 (left), radius = mean distance to the 4 iris boundary points.
   * Partial faces / close-ups (dataset building only, no plausible face):
     Haar eye boxes, then the most iris-like circle inside each; else the
     most iris-like circle in the whole image; else a centre crop.
     ``method`` records which one was used (landmarks/haar/hough/center).
2. Estimate the colour of "white" from sclera pixels (the brightest, least
   saturated pixels inside the eye contour but outside the iris). Fallback: brightest
   unsaturated pixels of the whole image. Per-channel gains map that white to
   neutral grey; gains are clamped so a bad estimate can't wreck the image.
3. Crop a square of side ``2 * r * CROP_SCALE`` around the iris centre and
   resize to ``out_size`` (bilinear, edge pixels replicated).
4. Apply the gains.
5. Mask: keep the ring between ``PUPIL_FRAC * r`` and ``IRIS_OUTER_FRAC * r``,
   inside the eyelid contour (when known), minus specular highlights. Masked
   pixels are set to neutral grey (128).
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# --- Constants shared with web/src/preprocess.ts. Change both together. ---
CROP_SCALE = 1.15        # crop half-side = r * CROP_SCALE
PUPIL_FRAC = 0.30        # inner radius of the kept ring, as a fraction of r
IRIS_OUTER_FRAC = 0.95   # outer radius of the kept ring
SCLERA_INNER_FRAC = 1.15  # sclera samples start this far out from the iris centre
NEUTRAL = 128            # value for masked-out pixels
GAIN_MIN, GAIN_MAX = 0.67, 1.5
SPECULAR_V, SPECULAR_S = 235, 40   # HSV (OpenCV 0-255 scale) glare threshold
WHITE_MAX_S = 100         # max saturation (0-255) for a "white" candidate; tinted sclera under warm light is ~75
WHITE_TOP_FRAC = 0.30     # keep the best-scoring fraction of candidates (score = V - S)
MIN_WHITE_PIXELS = 20
DEFAULT_OUT_SIZE = 224

# MediaPipe face-mesh indices.
RIGHT_IRIS_CENTER, RIGHT_IRIS = 468, (469, 470, 471, 472)
LEFT_IRIS_CENTER, LEFT_IRIS = 473, (474, 475, 476, 477)
# Eye contours in polygon order.
RIGHT_EYE_CONTOUR = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
LEFT_EYE_CONTOUR = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)
# (upper lid, lower lid, corner, corner) for the openness ratio.
RIGHT_EYE_OPEN = (159, 145, 33, 133)
LEFT_EYE_OPEN = (386, 374, 362, 263)

LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Close-up (no face) fallback.
CLOSEUP_MIN_CONTRAST = 10.0   # outer ring must be this much brighter than the inside (0-255 gray)
CLOSEUP_MAX_CANDIDATES = 8
CLOSEUP_MIN_RADIUS_FRAC = 0.12   # a close-up's iris radius is at least this fraction of the short side
CLOSEUP_VS_LANDMARK_RATIO = 3.0  # ...and this many times the landmark iris radius
HAAR_MIN_EYE_FRAC = 0.10      # smallest eye box, as a fraction of the image's short side
IRIS_TO_EYE_WIDTH = (0.25, 0.85)  # plausible iris diameter / eye width for landmark results

# Quality thresholds.
MIN_IRIS_RADIUS_PX = 6       # hard reject below this
SMALL_IRIS_RADIUS_PX = 10    # warn below this
CLOSED_EYE_RATIO = 0.18      # lid gap / eye width
MIN_MASK_COVERAGE = 0.30     # hard reject: too much of the ring hidden by lids/glare


@dataclass
class EyeLocation:
    side: str                       # "left" / "right" (the person's), or "unknown"
    center: tuple[float, float]     # (x, y) in image pixels
    radius: float                   # iris radius in pixels
    method: str                     # "landmarks" | "haar" | "hough" | "center"
    contour: np.ndarray | None = None  # (N, 2) eyelid polygon, pixels
    openness: float | None = None   # lid gap / eye width
    eye_width: float | None = None  # corner-to-corner distance, pixels (landmarks only)


@dataclass
class IrisCrop:
    image: np.ndarray               # (S, S, 3) uint8 RGB, white-balanced and masked
    mask: np.ndarray                # (S, S) bool, True = iris pixel used
    eye: EyeLocation
    gains: tuple[float, float, float]
    wb_method: str                  # "sclera" | "image" | "none"
    coverage: float                 # fraction of the ideal iris ring that survived masking
    flags: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return not any(f in self.flags for f in ("tiny_iris", "low_coverage"))


# ----------------------------------------------------------------------------
# Eye localisation
# ----------------------------------------------------------------------------

def default_model_path() -> Path:
    cache = Path(os.environ.get("EYECOLOR_CACHE", Path.home() / ".cache" / "eyecolor"))
    return cache / "face_landmarker.task"


def ensure_landmarker_model(path: Path | None = None) -> Path:
    """Download the MediaPipe Face Landmarker model once and cache it."""
    path = path or default_model_path()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(LANDMARKER_URL, tmp)
        tmp.rename(path)
    return path


def eyes_from_landmarks(landmarks, width: int, height: int) -> list[EyeLocation]:
    """Build EyeLocations from one face's normalised MediaPipe landmarks."""
    pts = np.array([(lm.x * width, lm.y * height) for lm in landmarks], dtype=np.float32)
    eyes = []
    for side, c_idx, ring, contour, opn in (
        ("right", RIGHT_IRIS_CENTER, RIGHT_IRIS, RIGHT_EYE_CONTOUR, RIGHT_EYE_OPEN),
        ("left", LEFT_IRIS_CENTER, LEFT_IRIS, LEFT_EYE_CONTOUR, LEFT_EYE_OPEN),
    ):
        center = pts[c_idx]
        radius = float(np.mean(np.linalg.norm(pts[list(ring)] - center, axis=1)))
        up, low, c1, c2 = (pts[i] for i in opn)
        width_px = float(np.linalg.norm(c2 - c1)) or 1.0
        openness = float(np.linalg.norm(up - low)) / width_px
        eyes.append(EyeLocation(side, (float(center[0]), float(center[1])), radius,
                                "landmarks", pts[list(contour)].copy(), openness, width_px))
    return eyes


def _best_iris_circle(gray: np.ndarray, box: tuple[int, int, int, int], r_min: float, r_max: float):
    """Best iris-like circle inside ``box`` (x0, y0, x1, y1), as (x, y, r) in image pixels, or None.

    Candidates come from a Hough transform. An iris is darker than the sclera
    and skin around it, so each candidate is scored by
    (mean of a thin ring just outside) - (mean inside), minus a mild penalty
    for distance from the box centre.
    """
    x0, y0, x1, y1 = box
    sub = cv2.medianBlur(gray[y0:y1, x0:x1], 5)
    bw, bh = x1 - x0, y1 - y0
    circles = cv2.HoughCircles(sub, cv2.HOUGH_GRADIENT, dp=1.5, minDist=max(4, r_min),
                               param1=100, param2=25, minRadius=max(3, int(r_min)), maxRadius=int(r_max))
    if circles is None:
        return None
    h, w = gray.shape
    best, best_score = None, CLOSEUP_MIN_CONTRAST
    for cx, cy, r in circles[0][:CLOSEUP_MAX_CANDIDATES]:
        x, y = cx + x0, cy + y0
        inside = np.zeros((h, w), np.uint8)
        cv2.circle(inside, (round(x), round(y)), round(r * 0.9), 1, -1)
        ring = np.zeros((h, w), np.uint8)
        cv2.circle(ring, (round(x), round(y)), round(r * 1.3), 1, -1)
        cv2.circle(ring, (round(x), round(y)), round(r * 1.05), 0, -1)
        if not ring.any() or not inside.any():
            continue
        contrast = float(gray[ring.astype(bool)].mean() - gray[inside.astype(bool)].mean())
        score = contrast - 20.0 * np.hypot(cx - bw / 2, cy - bh / 2) / min(bw, bh)
        if score > best_score:
            best, best_score = (float(x), float(y), float(r)), score
    return best


def locate_closeup(image: np.ndarray) -> EyeLocation:
    """Whole-image fallback for a photo that is mostly one eye."""
    h, w = image.shape[:2]
    m = min(h, w)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    best = _best_iris_circle(gray, (0, 0, w, h), m * 0.08, m * 0.5)
    if best is not None:
        return EyeLocation("unknown", (best[0], best[1]), best[2], "hough")
    return EyeLocation("unknown", (w / 2, h / 2), m * 0.3, "center")


_EYE_CASCADE = None


def locate_eyes_haar(image: np.ndarray) -> list[EyeLocation]:
    """For partial faces (masks, crops, hands): find eye boxes, then the iris inside each."""
    global _EYE_CASCADE
    if _EYE_CASCADE is None:
        _EYE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
    h, w = image.shape[:2]
    m = min(h, w)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    boxes = _EYE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=8,
                                          minSize=(int(m * HAAR_MIN_EYE_FRAC),) * 2)
    eyes = []
    for bx, by, bw, bh in sorted(boxes, key=lambda b: -b[2] * b[3])[:2]:
        best = _best_iris_circle(gray, (bx, by, bx + bw, by + bh), bw * 0.12, bw * 0.35)
        if best is not None:
            eyes.append(EyeLocation("unknown", (best[0], best[1]), best[2], "haar"))
    if len(eyes) == 2:
        # Unmirrored photo: the person's right eye is on the image's left.
        eyes.sort(key=lambda e: e.center[0])
        eyes[0].side, eyes[1].side = "right", "left"
        if abs(eyes[0].center[0] - eyes[1].center[0]) < eyes[0].radius:  # same eye found twice
            eyes = eyes[:1]
            eyes[0].side = "unknown"
    return eyes


def locate_without_face(image: np.ndarray) -> list[EyeLocation]:
    """Dataset-only fallback when Face Landmarker finds no (plausible) face.

    Webcam and browser inference always see full faces and never use this,
    so it has no counterpart in web/src/preprocess.ts.
    """
    return locate_eyes_haar(image) or [locate_closeup(image)]


def _looks_like_closeup(image: np.ndarray, eyes: list[EyeLocation]) -> bool:
    """True if the image holds a big iris-like circle far larger than the landmark irises."""
    h, w = image.shape[:2]
    m = min(h, w)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    big = _best_iris_circle(gray, (0, 0, w, h), m * CLOSEUP_MIN_RADIUS_FRAC, m * 0.5)
    return big is not None and big[2] > CLOSEUP_VS_LANDMARK_RATIO * max(e.radius for e in eyes)


def plausible_landmarks(eye: EyeLocation) -> bool:
    """Iris diameter should be a sensible fraction of the eye's width."""
    if eye.eye_width is None or eye.eye_width <= 0:
        return True
    return IRIS_TO_EYE_WIDTH[0] <= 2 * eye.radius / eye.eye_width <= IRIS_TO_EYE_WIDTH[1]


# ----------------------------------------------------------------------------
# White balance
# ----------------------------------------------------------------------------

def _white_from_pixels(pixels_rgb: np.ndarray) -> np.ndarray | None:
    """Median colour of the brightest, least saturated pixels, or None.

    Candidates must have saturation <= WHITE_MAX_S; they are ranked by
    V - S (bright and unsaturated) and the top WHITE_TOP_FRAC are kept.
    """
    if len(pixels_rgb) < MIN_WHITE_PIXELS:
        return None
    hsv = cv2.cvtColor(pixels_rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.int32)
    ok = hsv[:, 1] <= WHITE_MAX_S
    cand = pixels_rgb[ok]
    if len(cand) < MIN_WHITE_PIXELS:
        return None
    score = hsv[ok, 2] - hsv[ok, 1]
    keep = max(MIN_WHITE_PIXELS, int(len(cand) * WHITE_TOP_FRAC))
    top = cand[np.argsort(score, kind="stable")[-keep:]]
    white = np.median(top.astype(np.float32), axis=0)
    return white if white.min() > 1 else None


def sclera_mask(shape: tuple[int, int], eye: EyeLocation) -> np.ndarray:
    """Where to look for the white of the eye."""
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    cx, cy = eye.center
    if eye.contour is not None:
        cv2.fillPoly(mask, [np.round(eye.contour).astype(np.int32)], 1)
    else:  # close-up: a ring around the iris
        cv2.circle(mask, (round(cx), round(cy)), round(eye.radius * 2.2), 1, -1)
    cv2.circle(mask, (round(cx), round(cy)), round(eye.radius * SCLERA_INNER_FRAC), 0, -1)
    return mask.astype(bool)


def estimate_gains(image: np.ndarray, eye: EyeLocation) -> tuple[np.ndarray, str]:
    """Per-channel RGB gains that make the sclera neutral grey."""
    white = _white_from_pixels(image[sclera_mask(image.shape[:2], eye)])
    method = "sclera"
    if white is None:
        white = _white_from_pixels(image.reshape(-1, 3))
        method = "image"
    if white is None:
        return np.ones(3, np.float32), "none"
    gains = np.clip(white.mean() / white, GAIN_MIN, GAIN_MAX).astype(np.float32)
    return gains, method


# ----------------------------------------------------------------------------
# Crop + mask
# ----------------------------------------------------------------------------

def crop_transform(eye: EyeLocation, out_size: int) -> np.ndarray:
    """2x3 affine matrix mapping image pixels to crop pixels."""
    half = eye.radius * CROP_SCALE
    s = out_size / (2 * half)
    cx, cy = eye.center
    return np.array([[s, 0, out_size / 2 - s * cx], [0, s, out_size / 2 - s * cy]], np.float32)


def iris_ring_mask(out_size: int) -> np.ndarray:
    """The ideal ring (no eyelids, no glare) in crop coordinates."""
    r = out_size / (2 * CROP_SCALE)
    yy, xx = np.mgrid[:out_size, :out_size].astype(np.float32) + 0.5
    d = np.hypot(xx - out_size / 2, yy - out_size / 2)
    return (d >= PUPIL_FRAC * r) & (d <= IRIS_OUTER_FRAC * r)


def make_crop(image: np.ndarray, eye: EyeLocation, out_size: int = DEFAULT_OUT_SIZE) -> IrisCrop:
    """Steps 2-5 of the pipeline for one located eye. ``image`` is RGB uint8."""
    gains, wb_method = estimate_gains(image, eye)
    M = crop_transform(eye, out_size)
    crop = cv2.warpAffine(image, M, (out_size, out_size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    crop = np.clip(crop.astype(np.float32) * gains, 0, 255).astype(np.uint8)

    ring = iris_ring_mask(out_size)
    mask = ring.copy()
    if eye.contour is not None:
        lid = np.zeros((out_size, out_size), np.uint8)
        pts = eye.contour @ M[:, :2].T + M[:, 2]
        cv2.fillPoly(lid, [np.round(pts).astype(np.int32)], 1)
        mask &= lid.astype(bool)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    mask &= ~((hsv[..., 2] >= SPECULAR_V) & (hsv[..., 1] <= SPECULAR_S))

    out = crop.copy()
    out[~mask] = NEUTRAL
    coverage = float(mask.sum()) / max(1, int(ring.sum()))

    flags = []
    if eye.radius < MIN_IRIS_RADIUS_PX:
        flags.append("tiny_iris")
    elif eye.radius < SMALL_IRIS_RADIUS_PX:
        flags.append("small_iris")
    if eye.openness is not None and eye.openness < CLOSED_EYE_RATIO:
        flags.append("eye_closed")
    if coverage < MIN_MASK_COVERAGE:
        flags.append("low_coverage")
    if wb_method != "sclera":
        flags.append(f"wb_{wb_method}")
    if eye.method != "landmarks":
        flags.append(f"loc_{eye.method}")
    return IrisCrop(out, mask, eye, tuple(float(g) for g in gains), wb_method, coverage, flags)


# ----------------------------------------------------------------------------
# High-level extractor
# ----------------------------------------------------------------------------

class IrisExtractor:
    """Find and preprocess every iris in an RGB image.

    ``video=True`` uses MediaPipe's tracking mode (pass increasing timestamps).
    ``closeup_fallback`` handles eye-only photos with no detectable face.
    """

    def __init__(self, out_size: int = DEFAULT_OUT_SIZE, model_path: Path | None = None,
                 video: bool = False, closeup_fallback: bool = True):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self.out_size = out_size
        self.video = video
        self.closeup_fallback = closeup_fallback
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_landmarker_model(model_path))),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(opts)

    def locate(self, image: np.ndarray, timestamp_ms: int | None = None,
               use_face: bool = True) -> list[EyeLocation]:
        """``use_face=False`` skips Face Landmarker, for images known to be eye crops."""
        if not use_face and not self.video:
            return locate_without_face(image)
        h, w = image.shape[:2]
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                  data=np.ascontiguousarray(image))
        if self.video:
            result = self._landmarker.detect_for_video(mp_image, int(timestamp_ms or 0))
        else:
            result = self._landmarker.detect(mp_image)
        if result.face_landmarks:
            eyes = eyes_from_landmarks(result.face_landmarks[0], w, h)
            # On close-ups MediaPipe sometimes "finds" a whole tiny face inside one eye.
            if self.video or not self.closeup_fallback:
                return eyes
            if all(plausible_landmarks(e) for e in eyes) and not _looks_like_closeup(image, eyes):
                return eyes
        if self.closeup_fallback and not self.video:
            return locate_without_face(image)
        return []

    def extract(self, image: np.ndarray, timestamp_ms: int | None = None,
                use_face: bool = True) -> list[IrisCrop]:
        return [make_crop(image, eye, self.out_size) for eye in self.locate(image, timestamp_ms, use_face)]

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_rgb(path: str | Path) -> np.ndarray | None:
    """Read an image file as RGB uint8 (None if unreadable)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
