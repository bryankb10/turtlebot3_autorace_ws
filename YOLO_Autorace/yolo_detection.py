"""
yolo_detection.py — train / evaluate / run the AutoRace sign + traffic-light detector.

This is a thin, COMMENTED wrapper around Ultralytics YOLO. Everything it does, you
could type as a `yolo ...` CLI command — but doing it in Python lets us explain each
knob, which is the point (you're learning, not just running).

WHAT THE MODEL DOES
-------------------
Input : a camera frame from the TurtleBot3.
Output: boxes + class labels for traffic signs (and traffic-light state).
Lanes stay on the classic-CV pipeline in ../AutoRace/offline_cv; obstacles are LiDAR.

THE FOUR SUBCOMMANDS
--------------------
    python yolo_detection.py train     # learn weights from your dataset
    python yolo_detection.py val       # measure accuracy (mAP) on the valid set
    python yolo_detection.py predict   # draw detections on images / webcam
    python yolo_detection.py export    # convert best.pt -> ONNX for the robot

Run any of them with -h to see options, e.g.  `python yolo_detection.py train -h`.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

# ---------------------------------------------------------------------------
# CONFIG — change these defaults here, or override per-run with CLI flags.
# ---------------------------------------------------------------------------
# Path to the Roboflow export's data.yaml. This single file tells YOLO where the
# train/valid/test images are AND the class names — it is the source of truth.
DEFAULT_DATA = "datasets/autorace.yolov8/data.yaml"

# WHICH MODEL: "yolov8n.pt" = YOLOv8 *nano*, pretrained on COCO.
#   - nano (n) is the smallest/fastest — correct for a real-time robot.
#   - the ".pt" is downloaded automatically the first time (transfer learning:
#     we start from COCO-learned features instead of random weights -> trains
#     faster and needs less data).
#   - want YOLO11 instead? just change this to "yolo11n.pt" — identical API.
DEFAULT_MODEL = "yolov8n.pt"

# Where runs are saved: runs/<NAME>/  (weights/, plots, metrics).
PROJECT = "runs"
NAME = "autorace_n"


def pick_device() -> str:
    """
    Choose the fastest available compute device.
      'mps'  = Apple GPU (your M2). 10x+ faster than CPU for training.
      'cpu'  = fallback if MPS isn't available.
    On Colab/NVIDIA you'd return '0' (first CUDA GPU) — see the comment block
    at the bottom of this file for the Colab path.
    """
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
def cmd_train(args):
    """
    TRAIN. Every keyword below is a real Ultralytics arg — here's what each does
    and WHY these values suit ~1000 images of simple sim signs on an 8 GB M2.
    """
    model = YOLO(args.model)          # load pretrained nano weights (transfer learning)

    model.train(
        data=args.data,              # the data.yaml (paths + class names)
        epochs=args.epochs,          # how many full passes over the dataset.
                                     #   150 + early-stopping is plenty for this size;
                                     #   too many epochs on small data => overfitting.
        patience=args.patience,      # EARLY STOP: if val mAP doesn't improve for this
                                     #   many epochs, stop. Saves time, prevents overfit.
        imgsz=args.imgsz,            # images are resized to imgsz x imgsz for training.
                                     #   640 is the YOLO default; drop to 416 if you hit
                                     #   memory limits (smaller = less RAM, less detail).
        batch=args.batch,            # images processed at once. Bigger = faster but more
                                     #   RAM. 8 is safe for 8 GB; lower to 4 if it OOMs.
        device=args.device,          # 'mps' on your Mac (auto-picked).
        project=PROJECT, name=NAME,  # output goes to runs/autorace_n/
        # ---- DATA AUGMENTATION (on by default; listed so you know it's happening) --
        # YOLO randomly alters training images each epoch so the model generalizes
        # instead of memorizing. These matter for a robot seeing signs from many angles:
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,   # random color/brightness jitter
        mosaic=1.0,                          # stitch 4 images -> varied scale/context
        # ---- FLIPS ARE DISABLED ON PURPOSE -------------------------------------
        # fliplr (horizontal flip) would mirror a LEFT_TURN sign into a RIGHT_TURN
        # sign while KEEPING the 'left_turn' label -> teaching the model wrong
        # answers on our two direction-critical classes. YOLO has no per-class flip,
        # so we must turn it off for the whole dataset.
        fliplr=0.0,                          # no horizontal flip (would swap L/R turns)
        flipud=0.0,                          # no vertical flip (upside-down signs never occur)
    )
    print(f"\nDone. Best weights -> {PROJECT}/{NAME}/weights/best.pt")
    print("Next: `python yolo_detection.py val` to measure accuracy.")


def cmd_val(args):
    """
    VALIDATE. Measures accuracy on the *valid* split (images the model never trained
    on). Prints the metrics that actually matter:
      mAP50      — mean Average Precision at IoU 0.50. The headline number. >0.8 good.
      mAP50-95   — stricter (averaged over IoU 0.50..0.95). Always lower than mAP50.
    It also writes a confusion_matrix.png + per-class table in the run folder — open
    those: a single low-scoring class usually means that class needs more/better data.
    """
    model = YOLO(args.weights)
    metrics = model.val(data=args.data, imgsz=args.imgsz, device=args.device,
                        project=PROJECT, name=f"{NAME}_val")
    print(f"\nmAP50    = {metrics.box.map50:.3f}")
    print(f"mAP50-95 = {metrics.box.map:.3f}")
    print("Per-class plots + confusion matrix in the run folder above.")


def cmd_predict(args):
    """
    PREDICT. Runs the trained model on new images/video/webcam and saves annotated
    copies. Use it to eyeball real behavior on the held-out TEST set.
      --source datasets/autorace/test/images   -> a folder of images
      --source 0                                -> your Mac webcam (live)
      --conf 0.25                               -> min confidence to show a box
    """
    model = YOLO(args.weights)
    model.predict(
        source=args.source,
        conf=args.conf,          # confidence threshold: lower = more (riskier) boxes
        imgsz=args.imgsz,
        device=args.device,
        save=True,               # write annotated images to runs/.../predict/
        project=PROJECT, name=f"{NAME}_predict",
    )
    print(f"\nAnnotated results -> {PROJECT}/{NAME}_predict/")


def cmd_export(args):
    """
    EXPORT. Converts best.pt to a portable format for deployment on the robot.
    ONNX runs without the full PyTorch/Ultralytics stack and is a common ROS choice.
    (You can also just `YOLO('best.pt')` directly in the ROS node if it has python.)
    """
    model = YOLO(args.weights)
    out = model.export(format=args.format, imgsz=args.imgsz)
    print(f"\nExported -> {out}")


# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    dev = pick_device()
    best = f"{PROJECT}/{NAME}/weights/best.pt"   # default weights for val/predict/export

    # train
    t = sub.add_parser("train", help="train the detector")
    t.add_argument("--data", default=DEFAULT_DATA)
    t.add_argument("--model", default=DEFAULT_MODEL)
    t.add_argument("--epochs", type=int, default=150)
    t.add_argument("--patience", type=int, default=30)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--device", default=dev)
    t.set_defaults(func=cmd_train)

    # val
    v = sub.add_parser("val", help="measure accuracy (mAP)")
    v.add_argument("--data", default=DEFAULT_DATA)
    v.add_argument("--weights", default=best)
    v.add_argument("--imgsz", type=int, default=640)
    v.add_argument("--device", default=dev)
    v.set_defaults(func=cmd_val)

    # predict
    pr = sub.add_parser("predict", help="run detection on images/webcam")
    pr.add_argument("--source", default="datasets/autorace/test/images")
    pr.add_argument("--weights", default=best)
    pr.add_argument("--conf", type=float, default=0.25)
    pr.add_argument("--imgsz", type=int, default=640)
    pr.add_argument("--device", default=dev)
    pr.set_defaults(func=cmd_predict)

    # export
    e = sub.add_parser("export", help="export best.pt to ONNX")
    e.add_argument("--weights", default=best)
    e.add_argument("--format", default="onnx")
    e.add_argument("--imgsz", type=int, default=640)
    e.set_defaults(func=cmd_export)

    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    print(f"device = {getattr(args, 'device', 'n/a')}")
    args.func(args)


# ===========================================================================
# COLAB FALLBACK (if local M2 training is too slow)
# ---------------------------------------------------------------------------
# 1. Zip & upload your `datasets/autorace/` folder to Colab (or pull via the
#    Roboflow pip snippet directly in the notebook).
# 2. Runtime -> Change runtime type -> T4 GPU.
# 3. In a cell:
#
#       !pip install ultralytics
#       from ultralytics import YOLO
#       model = YOLO("yolov8n.pt")
#       model.train(data="datasets/autorace/data.yaml",
#                   epochs=150, imgsz=640,
#                   batch=32,        # NVIDIA T4 has more VRAM -> bigger batch is fine
#                   device=0)        # 0 = first CUDA GPU (NOT 'mps' on Colab)
#
# 4. Download runs/autorace_n/weights/best.pt back to your Mac and use it with the
#    `val` / `predict` / `export` subcommands above. Training is identical; only
#    `device` and `batch` change.
# ===========================================================================
