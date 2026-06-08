# offline_cv — tune AutoRace vision on your Mac (no ROS, no Gazebo)

Your MacBook can't run the sim, but **detection is just image-in → numbers-out**,
so you can perfect it on **saved frames** here and hand the tuned numbers to your
friend's ROS node on WSL. This is the "Mac = offline-vision dev box" half of the
[sprint plan](../../../../.claude/plans/you-are-a-senior-cozy-fiddle.md).

## The handoff loop (Mac ⇄ WSL, via git — not Discord)

```
friend (WSL)  --record ~20 sim frames-->  frames/  --git push-->
you (Mac)     --tune with the tools-->    params/params.yaml  --git push-->
friend (WSL)  --load params in ROS node-->  live robot
```

The friend can `import cv_core` in the ROS node and call the **same functions**
you tuned against, so offline == live.

## Setup (once, on the Mac)

```bash
cd offline_cv
python3 -m pip install -r requirements.txt   # cv2 + numpy may already be present
python3 tests/test_cv_core.py                # expect: 8/8 passed
cp params/params.example.yaml params/params.yaml
```

## The four tools

| Tool | Needs display? | What you get |
|---|---|---|
| `bev_calibrate.py` | yes (GUI) | click 4 road points → bird's-eye homography → `params.yaml` |
| `hsv_tuner.py` | yes (GUI) | drag sliders → HSV range for a color → `params.yaml` |
| `lane_detect_offline.py` | no (writes PNGs) | full lane pipeline on frames + the `error_norm` the PID uses |
| `traffic_light_offline.py` | no (writes PNGs) | red/yellow/green decision + pixel counts |

### 1. Calibrate the bird's-eye view (use a straight-road frame)
```bash
python3 bev_calibrate.py --frame frames/straight.png
# click TL, TR, BR, BL on the lane; press s to save
```

### 2. Tune the lane colors (ON the warped image)
```bash
python3 hsv_tuner.py --frame frames/straight.png --name yellow --target lane --warp
python3 hsv_tuner.py --frame frames/straight.png --name white  --target lane --warp
```

### 3. Validate the lane pipeline on every frame (headless)
```bash
python3 lane_detect_offline.py --frames-dir frames
# look at out/lane_*.png — green line (lane center) should sit on the lane;
# error_norm should be ~0 when the robot is centered, signed correctly on curves
```

### 4. Tune + check the traffic light (raw image, optional ROI)
```bash
python3 hsv_tuner.py --frame frames/light_red.png --name red --target traffic_light
python3 traffic_light_offline.py --frames-dir frames --roi 220 40 80 160
```

## How this maps to the ROS node on WSL

- `params.yaml` → load it as the detect node's parameters (or `ros2 param load`).
- `cv_core.lane_offset(...)["error_norm"]` → the steering error.
- `lane_controller.LaneController` → the steering brain (PID + adaptive speed +
  recovery). In the control node:

  ```python
  from cv_core import bev_homography, warp_bev, hsv_mask, clean_mask, lane_offset
  from lane_controller import LaneController, LaneControllerConfig

  ctrl = LaneController(LaneControllerConfig(kp=1.2, kd=0.15, base_speed=0.18))
  # in each camera callback:
  res = lane_offset(ymask, wmask, lane_width_px=...)
  v, w = ctrl.update(res["error_norm"] if res else None, dt=now - last)
  twist.linear.x, twist.angular.z = v, w        # publish to /cmd_vel
  ```

  Sign convention is baked in (error>0 → steer right → angular.z<0). Tune **Kp
  first, then Kd**, live on WSL. It is frame-rate independent and clamps to
  TurtleBot3 limits.
- `cv_core.classify_traffic_light(...)` → Mission 1: move only on `green`
  (require N consecutive green frames to reject flicker).

## What's here

```
cv_core.py                  pure CV functions (imported by tools AND the ROS node)
lane_controller.py          steering brain: PID + adaptive speed + recovery (imported by the ROS node)
bev_calibrate.py            GUI: 4-point bird's-eye homography
hsv_tuner.py                GUI: HSV range finder
lane_detect_offline.py      headless lane pipeline -> out/lane_*.png
traffic_light_offline.py    headless light classifier -> out/light_*.png
params/params.example.yaml  documented template (copy to params.yaml)
frames/                     friend drops saved sim frames here (shared via git)
tests/test_cv_core.py       synthetic-frame smoke tests (8/8)
tests/test_lane_controller.py  controller math/sign/recovery tests (9/9)
```

## Scope (don't over-build)

This covers the **classic CV** path (lane + traffic light, and HSV/templates for
signs). No YOLO here — that's an optional Day-2, signs-only add-on **only if** the
tutorial sign detection proves unreliable (see plan Part E.1). LiDAR missions
(obstacle, parking, stop bar) and the tunnel (Nav2) live in the ROS workspace on
WSL, not in this offline toolkit.
