"""
hsv_tuner.py — drag sliders to find the HSV range that isolates one color.

WHAT IT DOES
  Loads a saved frame, shows live trackbars for H/S/V low & high, and shows the
  resulting binary mask in real time. When the mask cleanly highlights ONLY your
  target (yellow lane / white lane / a traffic-light color), press 's' to save
  that range into params.yaml under the name you chose.

WHY HSV (not RGB)
  HSV separates color (Hue) from brightness (Value). A hue band robustly catches
  "yellow" across shadows/highlights, which RGB thresholds cannot.

RUN  (on your Mac, needs a display)
  # tune the YELLOW lane line ON the bird's-eye image (what the lane node sees):
  python hsv_tuner.py --frame frames/straight.png --name yellow --target lane --warp
  # tune the WHITE lane line:
  python hsv_tuner.py --frame frames/straight.png --name white  --target lane --warp
  # tune a traffic-light color on the RAW image:
  python hsv_tuner.py --frame frames/light_red.png --name red --target traffic_light

KEYS
  s : save current range     q / ESC : quit
NOTE on red: red wraps the hue circle. Tune the high end (~160-179) here, then
  also add the low band [0..10] by hand in params.yaml (DEFAULT_PARAMS shows how).
"""
import argparse
import os

import cv2

import cv_core as cc

TARGET_KEY = {"lane": "lane_hsv", "traffic_light": "traffic_light_hsv"}


def _noop(_):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True)
    ap.add_argument("--name", required=True, help="color name, e.g. yellow / white / red / green")
    ap.add_argument("--target", choices=list(TARGET_KEY), default="lane")
    ap.add_argument("--params", default="params/params.yaml")
    ap.add_argument("--warp", action="store_true", help="apply saved BEV first (use for lane colors)")
    args = ap.parse_args()

    img = cv2.imread(args.frame)
    if img is None:
        raise SystemExit(f"Could not read frame: {args.frame}")

    params = cc.load_yaml(args.params) if os.path.exists(args.params) else dict(cc.DEFAULT_PARAMS)

    if args.warp:
        bev = params.get("bev", cc.DEFAULT_PARAMS["bev"])
        H = cc.bev_homography(bev["src_points"], bev["dst_size"])
        img = cc.warp_bev(img, H, bev["dst_size"])
        if bev["src_points"] == cc.DEFAULT_PARAMS["bev"]["src_points"]:
            print("WARNING: BEV not calibrated yet (using placeholder). Run bev_calibrate.py first.")

    win = "hsv_tuner"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    # seed sliders from existing range if present
    existing = params.get(TARGET_KEY[args.target], {}).get(args.name, [[0, 0, 0, 179, 255, 255]])[0]
    names = ["H lo", "S lo", "V lo", "H hi", "S hi", "V hi"]
    maxes = [179, 255, 255, 179, 255, 255]
    for n, v, m in zip(names, existing, maxes):
        cv2.createTrackbar(n, win, int(v), m, _noop)

    while True:
        vals = [cv2.getTrackbarPos(n, win) for n in names]
        mask = cc.hsv_mask(img, [vals])
        overlay = cv2.bitwise_and(img, img, mask=mask)
        combo = cv2.hconcat([img, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), overlay])
        cv2.putText(combo, f"{args.target}:{args.name}  [orig | mask | result]  s=save q=quit",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow(win, combo)

        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            os.makedirs(os.path.dirname(args.params) or ".", exist_ok=True)
            tkey = TARGET_KEY[args.target]
            params.setdefault(tkey, {})
            params[tkey][args.name] = [[int(v) for v in vals]]
            cc.save_yaml(args.params, params)
            print(f"Saved {tkey}.{args.name} = {vals} -> {args.params}")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
