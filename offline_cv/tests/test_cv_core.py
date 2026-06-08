"""
Synthetic-frame smoke tests for cv_core.

These build fake images in numpy so they run with NO real camera frames and NO
display — perfect for the MacBook. They prove the math is correct before you
ever touch the sim. Run with:  python -m pytest -q   (or)   python tests/test_cv_core.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv_core as cc  # noqa: E402


def _blank(h=300, w=300):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_hsv_mask_picks_yellow():
    img = _blank()
    img[:, 50:60] = (0, 255, 255)  # BGR yellow stripe
    mask = cc.hsv_mask(img, cc.DEFAULT_PARAMS["lane_hsv"]["yellow"])
    assert mask[150, 55] == 255          # yellow pixel is selected
    assert mask[150, 200] == 0           # background is not


def test_hsv_mask_red_wraparound():
    img = _blank()
    img[:, 10:20] = (0, 0, 255)          # BGR pure red
    mask = cc.hsv_mask(img, cc.DEFAULT_PARAMS["traffic_light_hsv"]["red"])
    assert np.count_nonzero(mask) > 0    # red is caught despite hue wraparound


def test_lane_offset_centered():
    """Yellow left + white right symmetric -> error ~0."""
    h, w = 300, 300
    y = np.zeros((h, w), np.uint8)
    wm = np.zeros((h, w), np.uint8)
    y[:, 95:105] = 255    # left line
    wm[:, 195:205] = 255  # right line -> center at 150 == image center
    out = cc.lane_offset(y, wm)
    assert out is not None
    assert out["mode"] == "both"
    assert abs(out["error_norm"]) < 0.02


def test_lane_offset_robot_left_of_center():
    """Both lines shifted right in the image => robot sits left => negative error."""
    h, w = 300, 300
    y = np.zeros((h, w), np.uint8)
    wm = np.zeros((h, w), np.uint8)
    y[:, 145:155] = 255
    wm[:, 245:255] = 255  # center at 200, image center 149.5 => positive (lane right of center)
    out = cc.lane_offset(y, wm)
    assert out["error_norm"] > 0.1


def test_lane_offset_single_line_fallback():
    """Only the yellow (left) line visible -> still returns a usable estimate."""
    h, w = 300, 300
    y = np.zeros((h, w), np.uint8)
    wm = np.zeros((h, w), np.uint8)
    y[:, 95:105] = 255
    out = cc.lane_offset(y, wm, lane_width_px=150)
    assert out is not None
    assert out["mode"] == "yellow_only"
    # lane center should be ~ yellow(100) + 75 = 175
    assert 165 < out["lane_center_px"] < 185


def test_lane_offset_lost():
    h, w = 300, 300
    blank = np.zeros((h, w), np.uint8)
    assert cc.lane_offset(blank, blank) is None


def test_bev_homography_roundtrip():
    """A point at a known src corner should land at the matching dst corner."""
    src = [[10, 10], [110, 10], [110, 110], [10, 110]]
    H = cc.bev_homography(src, (200, 200))
    pt = np.array([[[10.0, 10.0]]], dtype=np.float32)  # top-left src
    dst = cv2_perspective(pt, H)
    assert abs(dst[0]) < 1 and abs(dst[1]) < 1          # -> (0,0)


def test_classify_traffic_light_green():
    img = _blank()
    img[:, :] = (0, 255, 0)  # BGR green
    res = cc.classify_traffic_light(img, cc.DEFAULT_PARAMS["traffic_light_hsv"])
    assert res["color"] == "green"


def cv2_perspective(pt, H):
    import cv2
    out = cv2.perspectiveTransform(pt, H)
    return out[0, 0, 0], out[0, 0, 1]


if __name__ == "__main__":
    # Allow running without pytest installed.
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
