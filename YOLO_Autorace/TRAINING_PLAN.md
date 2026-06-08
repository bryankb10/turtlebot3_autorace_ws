# YOLO Sign + Traffic-Light Detector for TurtleBot3 AutoRace — Training Plan

## Context

The project is a **TurtleBot3 AutoRace 2025** autonomous robot. The existing
`../AutoRace/offline_cv` toolkit already handles **lanes and the traffic light via
classic CV**. The job of YOLO here is the **traffic signs** (and, per the user,
**traffic-light states** too). Lanes stay on the CV pipeline; obstacles are LiDAR,
not camera — so they are **out of scope** for YOLO.

Target machine: **MacBook Air M2, 8 GB RAM, Python 3.11**. Training runs locally on
Apple GPU (`device='mps'`), with a Google Colab fallback. Model: **YOLOv8 nano**
(`yolov8n`) — right size for a real-time robot and the safest choice for a small
dataset.

The working dir `YOLO_Autorace/` currently has only an empty `yolo_detection.py`.
`ultralytics` is **not installed yet**.

### How we work (learning-focused)
- **Claude writes the boilerplate**, every file **heavily commented** to explain the
  *why* (training params, dataset pulling, eval metrics).
- **The user runs the commands themselves** (venv, install, train, val, predict) and
  reads the output — that's where the learning happens.
- This plan is copied to `YOLO_Autorace/TRAINING_PLAN.md` (in-repo, easy to reopen).
  The canonical copy also lives at
  `~/.claude/plans/you-are-my-teacher-helper-splendid-sifakis.md`.

### Dataset size: adequate ✅
**~100–120 images per class × 8–11 classes ≈ 800–1300+ total images.** That is a
solid dataset (~100–120 instances/class, near the ~150–200/class ideal). Good enough
to train now. Two things still matter: **class balance** (no class far below the
others) and **variety** (distance/angle/lighting/frame-position must match the live
Gazebo camera). Step 0 just verifies these — no urgent data-collection needed.

---

## Step 0 — Sanity-check the dataset (quick, not a blocker)
- Run Roboflow **Dataset → Health Check** for class balance + annotation heatmaps.
- Enable Roboflow **Augmentation** (flip, rotation ±10°, brightness, blur) to add
  robustness on export — useful even with enough data.
- If any one class is much smaller than the rest, add a few frames for it.

## Step 1 — Environment (Mac / MPS)
Create an isolated venv inside `YOLO_Autorace/`:
```bash
cd "YOLO_Autorace"
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install ultralytics            # pulls torch (with MPS) + everything
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```
Add a `requirements.txt` (mirrors `offline_cv` style): `ultralytics>=8.3`.

## Step 2 — Get the dataset from Roboflow (download, don't train-on-Roboflow)
- Roboflow → **Export → format: YOLOv8 → "download zip / show code snippet"**.
- Unzip into `YOLO_Autorace/datasets/autorace/` so you get:
  ```
  datasets/autorace/{train,valid,test}/{images,labels}/   +   data.yaml
  ```
- Open `data.yaml`; confirm `nc` and `names` match the real classes. This `data.yaml`
  is the single source of truth passed to training.

## Step 3 — Audit the dataset ("check it together")
New helper `audit_dataset.py` that, given `data.yaml`:
- counts images + label files per split, flags **empty/missing** label files,
- counts **instances per class** (reads YOLO `.txt`), prints a balance table,
- renders ~6 random images with boxes drawn to `audit_out/` for a visual sanity check.
Reuses `opencv-python` + `PyYAML` (already used in `offline_cv`).
Run it and review counts vs the ≥50–100/class target before committing to training.

## Step 4 — Training script: `yolo_detection.py`
One script with subcommands (`train` / `val` / `predict` / `export`) wrapping the
Ultralytics Python API. Key training config tuned for **~1000 imgs / nano on M2**
(expect roughly 1–3 h locally; Colab T4 cuts this to minutes — use the fallback if
local is too slow):
- `model='yolov8n.pt'` (pretrained COCO → transfer learning),
- `data='datasets/autorace/data.yaml'`,
- `device='mps'`, `batch=8`, `imgsz=640` (drop to `imgsz=416, batch=4` if RAM-tight),
- `epochs=150`, `patience=30` (early stop on val plateau),
- built-in augmentation (mosaic, hsv, fliplr, scale) on for robustness,
- `project='runs', name='autorace_n'`.
Include, as a commented block, the **Colab fallback** (`device=0`, larger batch).
Predict subcommand runs on `test/images` or a webcam; export subcommand emits
**ONNX** for robot deployment.

## Step 5 — Evaluate honestly
- Run `val` → read **mAP50**, **mAP50-95**, and the **per-class** numbers +
  `confusion_matrix.png` in `runs/autorace_n/`.
- Interpretation guide in the script's README notes: big train-vs-val gap ⇒ overfit
  (need more data); one class with low mAP ⇒ too few examples of it.

## Step 6 — Hand off to the robot
- Best weights land at `runs/autorace_n/weights/best.pt`.
- ROS node (WSL) loads it: `from ultralytics import YOLO; model = YOLO('best.pt')`,
  then `model(frame)` in the camera callback — mirrors how `offline_cv`'s `cv_core`
  is imported by the ROS node. Or use the exported `best.onnx`.

---

## Files
- `YOLO_Autorace/yolo_detection.py` — train/val/predict/export CLI (currently empty).
- `YOLO_Autorace/audit_dataset.py` — **new**, dataset sanity checker.
- `YOLO_Autorace/requirements.txt` — **new**, `ultralytics>=8.3`.
- `YOLO_Autorace/datasets/autorace/` — **new**, Roboflow export (git-ignored; large).
- `YOLO_Autorace/.gitignore` — **new**, ignore `.venv/`, `datasets/`, `runs/`.
- `YOLO_Autorace/TRAINING_PLAN.md` — **new**, in-repo copy of this plan.

## Verification (end-to-end)
1. `python -c "import torch; print(torch.backends.mps.is_available())"` → `True`.
2. `python audit_dataset.py` → prints per-class counts; `audit_out/` boxes look correct.
3. `python yolo_detection.py train` → completes, writes `runs/autorace_n/weights/best.pt`.
4. `python yolo_detection.py val` → mAP50 prints; check it's not ~0 and val≈train.
5. `python yolo_detection.py predict --source datasets/autorace/test/images` →
   detections drawn on held-out images look right.
6. (optional) `python yolo_detection.py export` → `best.onnx` produced.
