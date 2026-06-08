"""
cv_core.py — pure, testable computer-vision functions for AutoRace.

Design rule: EVERYTHING in this file is a plain function that takes numpy
arrays / numbers and returns numpy arrays / numbers. No GUI, no file dialogs,
no ROS. That means:
  * it runs headless on the MacBook (no Gazebo, no display),
  * it can be unit-tested on synthetic frames (see tests/test_cv_core.py),
  * the friend can import the EXACT same functions inside the ROS node on WSL,
    so what you tune offline behaves identically live.

The two ideas you are learning here:
  1. Bird's-eye-view (BEV / "warp"): the camera sees the lane in perspective
     (lines converge). We warp the image so the lane looks top-down, where the
     two lane lines become roughly parallel and "how far off-center am I" is
     just a horizontal pixel distance.
  2. HSV color masking: RGB is bad for "is this pixel yellow?" because
     brightness and color are mixed. HSV separates Hue (the color) from
     Value (brightness), so a Hue range robustly isolates yellow / white / the
     red-yellow-green traffic light regardless of lighting.
"""
from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np
import yaml


# --------------------------------------------------------------------------- #
# YAML helpers — params you tune offline get written here, then copied into the
# ROS node's parameter file on WSL.
# --------------------------------------------------------------------------- #
def save_yaml(path: str, data: dict) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


# --------------------------------------------------------------------------- #
# Bird's-eye-view (perspective warp)
# --------------------------------------------------------------------------- #
def bev_homography(src_pts: Sequence[Sequence[float]], dst_size: Sequence[int]) -> np.ndarray:
    """Compute the 3x3 homography that maps the 4 source points (a trapezoid on
    the road, in image pixels) onto the 4 corners of a top-down rectangle.

    src_pts order MUST be: top-left, top-right, bottom-right, bottom-left
    (i.e. clockwise from the far-left of the lane).
    dst_size = (width, height) of the output bird's-eye image in pixels.
    """
    if len(src_pts) != 4:
        raise ValueError("src_pts must contain exactly 4 (x, y) points")
    w, h = int(dst_size[0]), int(dst_size[1])
    src = np.asarray(src_pts, dtype=np.float32)
    dst = np.asarray([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def warp_bev(img: np.ndarray, H: np.ndarray, dst_size: Sequence[int]) -> np.ndarray:
    """Apply the homography to get the top-down image."""
    w, h = int(dst_size[0]), int(dst_size[1])
    return cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- #
# HSV color masking
# --------------------------------------------------------------------------- #
def hsv_mask(img_bgr: np.ndarray, ranges: Sequence[Sequence[int]]) -> np.ndarray:
    """Return a binary mask (0/255) of pixels whose HSV falls in ANY of the
    given [h_lo, s_lo, v_lo, h_hi, s_hi, v_hi] ranges.

    Why a LIST of ranges? Red wraps around the hue circle (it sits at both
    ~0 and ~179), so red needs two ranges. Yellow/white/green need only one.
    OpenCV HSV is H:0-179, S:0-255, V:0-255.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for r in ranges:
        lo = np.asarray(r[0:3], dtype=np.uint8)
        hi = np.asarray(r[3:6], dtype=np.uint8)
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
    return mask


def clean_mask(mask: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Morphological open+close to drop salt-and-pepper noise and fill holes.
    A small but important robustness step before measuring the lane."""
    if ksize <= 1:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m


# --------------------------------------------------------------------------- #
# Lane geometry — the number the PID controller actually steers on
# --------------------------------------------------------------------------- #
def _centroid_x(mask_roi: np.ndarray) -> Optional[float]:
    """Mean x (column) of the white pixels in a mask region, or None if empty."""
    xs = np.where(mask_roi > 0)[1]
    if xs.size == 0:
        return None
    return float(xs.mean())


def lane_offset(
    yellow_mask: np.ndarray,
    white_mask: np.ndarray,
    roi_frac: float = 0.5,
    lane_width_px: Optional[float] = None,
) -> Optional[dict]:
    """Estimate how far the robot is from the lane center, in the BEV image.

    Convention for AutoRace: yellow line on the LEFT, white line on the RIGHT.
    We look only at the bottom `roi_frac` of the warped image (nearest the
    robot, most reliable). We take each line's centroid x. The lane center is
    halfway between them.

    SINGLE-LINE FALLBACK (this is what saves you at the T-intersection and on
    sharp curves, where one line leaves the frame): if only one line is visible
    we assume the lane center is half a lane-width to the inside of it.

    Returns a dict with pixel positions and a NORMALIZED error in [-1, 1]
    (negative = robot is left of center, must steer right), or None if the lane
    is completely lost (-> trigger a recovery behavior).
    """
    assert yellow_mask.shape == white_mask.shape, "masks must be same size"
    h, w = yellow_mask.shape
    y0 = int(h * (1.0 - roi_frac))
    img_center = (w - 1) / 2.0
    if lane_width_px is None:
        lane_width_px = w * 0.5  # sane default; tune per your BEV width

    yc = _centroid_x(yellow_mask[y0:])
    wc = _centroid_x(white_mask[y0:])

    if yc is not None and wc is not None:
        lane_center = 0.5 * (yc + wc)
        mode = "both"
    elif yc is not None:
        lane_center = yc + lane_width_px / 2.0  # right line missing -> go right of yellow
        mode = "yellow_only"
    elif wc is not None:
        lane_center = wc - lane_width_px / 2.0  # left line missing -> go left of white
        mode = "white_only"
    else:
        return None  # lane lost

    error_px = lane_center - img_center
    error_norm = float(np.clip(error_px / (w / 2.0), -1.0, 1.0))
    return {
        "lane_center_px": float(lane_center),
        "yellow_x": yc,
        "white_x": wc,
        "error_px": float(error_px),
        "error_norm": error_norm,  # feed this to the steering PID
        "mode": mode,
    }


# --------------------------------------------------------------------------- #
# Traffic light classification (Mission 1)
# --------------------------------------------------------------------------- #
def classify_traffic_light(
    img_bgr: np.ndarray,
    color_ranges: dict,
    roi: Optional[Sequence[int]] = None,
    min_pixels: int = 40,
) -> dict:
    """Return which traffic-light color dominates.

    color_ranges = {"red": [[...],[...]], "yellow": [[...]], "green": [[...]]}
    where each value is a list-of-ranges accepted by hsv_mask().
    roi = optional [x, y, w, h] to look only where the light is (more robust).
    Returns {"color": "red"|"yellow"|"green"|"none", "counts": {...}}.
    """
    img = img_bgr
    if roi is not None:
        x, y, w, h = roi
        img = img_bgr[y : y + h, x : x + w]

    counts = {c: int(np.count_nonzero(hsv_mask(img, rng))) for c, rng in color_ranges.items()}
    best = max(counts, key=counts.get) if counts else "none"
    if not counts or counts[best] < min_pixels:
        return {"color": "none", "counts": counts}
    return {"color": best, "counts": counts}


# --------------------------------------------------------------------------- #
# Sensible starting parameters (tune these with hsv_tuner.py on real frames)
# --------------------------------------------------------------------------- #
DEFAULT_PARAMS = {
    "bev": {
        # Fill src_points with bev_calibrate.py. These are placeholders.
        "src_points": [[0, 0], [100, 0], [100, 100], [0, 100]],
        "dst_size": [300, 300],
        "lane_width_px": 150,
    },
    "lane_hsv": {
        # H:0-179, S:0-255, V:0-255  (OpenCV convention)
        "yellow": [[20, 80, 80, 35, 255, 255]],
        "white": [[0, 0, 200, 179, 40, 255]],
    },
    "traffic_light_hsv": {
        "red": [[0, 120, 120, 10, 255, 255], [160, 120, 120, 179, 255, 255]],
        "yellow": [[20, 120, 120, 35, 255, 255]],
        "green": [[40, 80, 80, 90, 255, 255]],
    },
}
