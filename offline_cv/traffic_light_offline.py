"""
traffic_light_offline.py — classify the traffic light (red/yellow/green) on
saved frames, headless.

WHAT IT DOES
  For each frame, counts how many pixels match each color's HSV range (inside an
  optional ROI box where the light sits) and reports the dominant color. Saves a
  small annotated PNG and prints the decision + pixel counts so you can sanity
  check your traffic_light_hsv ranges and the ROI.

Mission 1 logic on the robot: only cross the start line when this says "green".
Tip: require N consecutive "green" frames before moving, to reject flicker.

RUN
  python traffic_light_offline.py --frame frames/light_red.png
  python traffic_light_offline.py --frames-dir frames --roi 220 40 80 160
  (--roi is x y w h; omit to scan the whole frame)
"""
import argparse
import glob
import os

import cv2

import cv_core as cc

DRAW = {"red": (0, 0, 255), "yellow": (0, 255, 255), "green": (0, 255, 0), "none": (200, 200, 200)}


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--frame")
    g.add_argument("--frames-dir")
    ap.add_argument("--params", default="params/params.yaml")
    ap.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"), default=None)
    ap.add_argument("--min-pixels", type=int, default=40)
    ap.add_argument("--out", default="out")
    args = ap.parse_args()

    params = cc.load_yaml(args.params) if os.path.exists(args.params) else dict(cc.DEFAULT_PARAMS)
    ranges = params.get("traffic_light_hsv", cc.DEFAULT_PARAMS["traffic_light_hsv"])

    frames = [args.frame] if args.frame else sorted(
        glob.glob(os.path.join(args.frames_dir, "*.png")) + glob.glob(os.path.join(args.frames_dir, "*.jpg"))
    )
    if not frames:
        raise SystemExit("No frames found.")
    os.makedirs(args.out, exist_ok=True)

    for fp in frames:
        img = cv2.imread(fp)
        if img is None:
            print(f"skip (unreadable): {fp}")
            continue
        res = cc.classify_traffic_light(img, ranges, roi=args.roi, min_pixels=args.min_pixels)
        disp = img.copy()
        if args.roi:
            x, y, w, h = args.roi
            cv2.rectangle(disp, (x, y), (x + w, y + h), DRAW[res["color"]], 2)
        cv2.putText(disp, f"{res['color'].upper()}  {res['counts']}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, DRAW[res["color"]], 2, cv2.LINE_AA)
        name = os.path.splitext(os.path.basename(fp))[0]
        outp = os.path.join(args.out, f"light_{name}.png")
        cv2.imwrite(outp, disp)
        print(f"{os.path.basename(fp):28s} -> {res['color']:7s} counts={res['counts']}  ({outp})")


if __name__ == "__main__":
    main()
