# Testing `best.pt` in the AutoRace sim — runbook for Bryan (WSL/Gazebo)

## What this node does

[`object_detection.py`](../webcam_publisher/webcam_publisher/object_detection.py):

- **Subscribes:** a camera image topic (param `input_topic`, default `/camera/image_rect`)
- **Loads:** a YOLO model (param `model_path`, default `yolov8n.pt` ← **must override to our `best.pt`**)
- **Publishes:** `/yolo/annotated_image`, `/yolo/annotated_image/compressed`, `/yolo/detections` (`vision_msgs/Detection2DArray`)

## 0. One-time setup

```bash
# Pull the branch with the model + node
cd ~/turtlebot3_autorace_ws
git fetch origin && git checkout add-yolo-and-offline-cv && git pull

# Python deps in the SAME env ROS uses (heavy: pulls torch)
pip install ultralytics

# ROS deps (if missing)
sudo apt install ros-$ROS_DISTRO-vision-msgs ros-$ROS_DISTRO-cv-bridge

# Build just our package
colcon build --packages-select webcam_publisher
source install/setup.bash
```

## 1. Launch the sim (his existing official autorace packages)

```bash
export TURTLEBOT3_MODEL=burger
ros2 launch turtlebot3_gazebo turtlebot3_autorace_2020.launch.py   # or his usual world launch
```

## 2. Find the camera topic the sim actually publishes

```bash
ros2 topic list | grep -iE 'image'
# commonly /camera/image_raw  (sometimes /camera/image_rect after image_proc)
```

## 3. Run the detector on the sim camera with our model

```bash
source install/setup.bash
ros2 run webcam_publisher object_detection --ros-args \
  -p model_path:=$HOME/turtlebot3_autorace_ws/YOLO_Autorace/models/best.pt \
  -p input_topic:=/camera/image_raw \
  -p confidence:=0.5
```

Log should print `Model loaded successfully! Classes: 10`.

## 4. See it working

```bash
ros2 run rqt_image_view rqt_image_view        # pick /yolo/annotated_image
ros2 topic echo /yolo/detections              # boxes + class ids stream as signs appear
```

Class map (from [`YOLO_Autorace/data.yaml`](../YOLO_Autorace/data.yaml)):
`0 construction · 1 free_roam · 2 green_traffic · 3 left_turn · 4 parking · 5 red_traffic · 6 right_turn · 7 stop · 8 t_junction · 9 yellow_traffic`.

---

## "Free-move POC" — get the robot driving + reacting

Two stages:

**Stage 1 — robot moves (proves drive + perception together).** Pick one:

- **Manual:** `ros2 run turtlebot3_teleop teleop_keyboard` — drive past signs, watch detections fire.
- **Autonomous:** run his existing autorace **lane-follow** (`detect_lane` + `control_lane`) so it laps the track while YOLO runs alongside.

**Stage 2 — close the loop (the actual POC).** A small node maps `/yolo/detections` → `/cmd_vel`: drive forward on `free_roam`/`green_traffic`, **stop** on `stop`/`red_traffic`. (Class `1 = free_roam` makes a clean "go when you see free_roam" demo.) This node doesn't exist yet — it can be written (~40 lines) and committed to the branch so Bryan just `ros2 run`s it.

---

## ⚠️ Two gotchas to tell him up front

1. **Distro mismatch.** This node was written for **ROS2 Jazzy** — it uses `det.bbox.center.position.x`, which is the newer `vision_msgs` API. The sprint plan locked **Humble** (where it's `det.bbox.center.x`, no `.position`). If Bryan is on **Humble**, the `/yolo/detections` build will throw on the first detection — one-line fix per box. If he's on Jazzy, it runs as-is. **Worth confirming his distro.**
2. **Model path, not default.** Without `-p model_path:=.../best.pt` it loads COCO `yolov8n.pt` (people/cars, 80 classes) — not our signs.
