"""
lane_detect_offline.py — run the FULL lane pipeline on saved frames, headless.

WHAT IT DOES (no display needed — writes annotated PNGs to disk)
  For each input frame it:
    1) warps to bird's-eye view using params.bev,
    2) builds yellow + white masks using params.lane_hsv,
    3) computes the lane center and the normalized cross-track error,
    4) saves a side-by-side debug image (original | BEV | masks+center) and
       prints the error so you can eyeball whether your calibration is good.

This is how you VALIDATE the params you tuned with bev_calibrate.py / hsv_tuner.py
BEFORE handing them to your friend's ROS node — all on the Mac, no Gazebo.

The printed `error_norm` in [-1, 1] is exactly what the steering PID consumes:
  negative -> lane center is left of image center  -> steer LEFT
  positive -> lane center is right of image center -> steer RIGHT

RUN
  python lane_detect_offline.py --frame frames/curve.png
  python lane_detect_offline.py --frames-dir frames --out out
  python lane_detect_offline.py --frames-dir frames --params params/params.yaml
"""
import argparse
import glob
import os

import cv2
import numpy as np

import cv_core as cc


def process(img, params):
    bev = params["bev"]
    H = cc.bev_homography(bev["src_points"], bev["dst_size"])
    warped = cc.warp_bev(img, H, bev["dst_size"])

    ymask = cc.clean_mask(cc.hsv_mask(warped, params["lane_hsv"]["yellow"]))
    wmask = cc.clean_mask(cc.hsv_mask(warped, params["lane_hsv"]["white"]))
    res = cc.lane_offset(ymask, wmask, lane_width_px=bev.get("lane_width_px"))

    # build a masks+center visualization
    vis = np.zeros_like(warped)
    vis[ymask > 0] = (0, 255, 255)  # yellow line
    vis[wmask > 0] = (255, 255, 255)  # white line
    h, w = vis.shape[:2]
    cv2.line(vis, (w // 2, 0), (w // 2, h), (0, 0, 255), 1)  # image center (red)
    if res is not None:
        cx = int(round(res["lane_center_px"]))
        cv2.line(vis, (cx, 0), (cx, h), (0, 255, 0), 2)  # lane center (green)
        label = f"err={res['error_norm']:+.3f}  mode={res['mode']}"
    else:
        label = "LANE LOST -> recovery"
    cv2.putText(vis, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

    combo = cv2.hconcat([cv2.resize(img, (w, h)), warped, vis])
    return combo, res


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--frame", help="single frame")
    g.add_argument("--frames-dir", help="folder of frames")
    ap.add_argument("--params", default="params/params.yaml")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()

    if os.path.exists(args.params):
        params = cc.load_yaml(args.params)
    else:
        print(f"NOTE: {args.params} not found -> using DEFAULT_PARAMS placeholders "
              f"(calibrate with bev_calibrate.py / hsv_tuner.py for real results).")
        params = dict(cc.DEFAULT_PARAMS)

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
        combo, res = process(img, params)
        name = os.path.splitext(os.path.basename(fp))[0]
        outp = os.path.join(args.out, f"lane_{name}.png")
        cv2.imwrite(outp, combo)
        err = f"{res['error_norm']:+.3f} ({res['mode']})" if res else "LOST"
        print(f"{os.path.basename(fp):28s} error_norm={err:20s} -> {outp}")


if __name__ == "__main__":
    main()
