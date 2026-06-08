"""
bev_calibrate.py — find the bird's-eye-view homography by clicking 4 points.

WHAT IT DOES
  Shows one saved camera frame. You click the 4 corners of a lane region on the
  road, in this order:
        1) top-left   2) top-right   3) bottom-right   4) bottom-left
  (Think of a trapezoid lying on the road; click far-left, far-right, then the
  two near corners.) It computes the perspective warp that turns that trapezoid
  into a top-down rectangle, shows you the warped result, and saves the 4 points
  to params.yaml so lane_detect_offline.py and the ROS node can reuse them.

WHY
  The camera sees the lane in perspective (lines converge toward the horizon).
  After this warp, the two lane lines become roughly vertical & parallel, so
  "am I centered?" becomes a simple horizontal pixel measurement.

RUN  (on your Mac, needs a display)
  python bev_calibrate.py --frame frames/straight.png
  python bev_calibrate.py --frame frames/straight.png --width 300 --height 300

KEYS
  left-click : add a point (max 4)      r : reset points
  s : save to params.yaml               q / ESC : quit without saving
"""
import argparse
import os

import cv2
import numpy as np

import cv_core as cc

POINT_LABELS = ["1 top-left", "2 top-right", "3 bottom-right", "4 bottom-left"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True, help="path to a saved camera frame (straight road is best)")
    ap.add_argument("--params", default="params/params.yaml", help="YAML to read/update")
    ap.add_argument("--width", type=int, default=300, help="BEV output width px")
    ap.add_argument("--height", type=int, default=300, help="BEV output height px")
    args = ap.parse_args()

    img = cv2.imread(args.frame)
    if img is None:
        raise SystemExit(f"Could not read frame: {args.frame}")

    points = []

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    win = "bev_calibrate  (click 4: TL, TR, BR, BL | r reset | s save | q quit)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        disp = img.copy()
        for i, p in enumerate(points):
            cv2.circle(disp, p, 5, (0, 0, 255), -1)
            cv2.putText(disp, POINT_LABELS[i], (p[0] + 8, p[1]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 255), 1, cv2.LINE_AA)
        if len(points) >= 2:
            cv2.polylines(disp, [np.array(points, np.int32)], len(points) == 4, (0, 255, 0), 1)
        # next-point hint
        if len(points) < 4:
            cv2.putText(disp, f"click: {POINT_LABELS[len(points)]}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, disp)

        # live BEV preview once we have all 4
        if len(points) == 4:
            H = cc.bev_homography(points, (args.width, args.height))
            cv2.imshow("BEV preview", cc.warp_bev(img, H, (args.width, args.height)))

        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            points = []
            cv2.destroyWindow("BEV preview") if cv2.getWindowProperty("BEV preview", 0) >= 0 else None
        if key == ord("s"):
            if len(points) != 4:
                print("Need exactly 4 points before saving.")
                continue
            os.makedirs(os.path.dirname(args.params) or ".", exist_ok=True)
            params = cc.load_yaml(args.params) if os.path.exists(args.params) else dict(cc.DEFAULT_PARAMS)
            params.setdefault("bev", {})
            params["bev"]["src_points"] = [[int(x), int(y)] for x, y in points]
            params["bev"]["dst_size"] = [args.width, args.height]
            params["bev"].setdefault("lane_width_px", int(args.width * 0.5))
            cc.save_yaml(args.params, params)
            print(f"Saved BEV src_points to {args.params}:")
            print("  ", params["bev"]["src_points"])
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
