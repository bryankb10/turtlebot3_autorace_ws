"""
audit_dataset.py — sanity-check a YOLO dataset BEFORE you waste an hour training on it.

WHY THIS EXISTS
---------------
"Garbage in, garbage out" is the #1 reason a YOLO model disappoints. Roboflow's
Health Check covers a lot, but this script lets you verify the *exported files on
your disk* — the exact bytes the trainer will read — and answers three questions:

  1. COUNTS  — how many images/labels are in train / valid / test?
  2. BALANCE — how many boxes per class? (a class with very few boxes trains badly)
  3. CORRECTNESS — do the boxes actually sit on the objects? (renders a few samples)

HOW YOLO STORES LABELS (good to internalize)
--------------------------------------------
Every image  foo.jpg  has a sibling  foo.txt  in a parallel `labels/` folder.
Each line in that .txt is ONE bounding box:

    <class_id> <x_center> <y_center> <width> <height>

…and crucially x/y/w/h are NORMALIZED to 0..1 (fraction of image size), so the
label is resolution-independent. An EMPTY .txt means "this image has no objects"
(a valid negative/background sample). A MISSING .txt means the image is unlabeled
(usually a bug). This script flags both.

USAGE
-----
    python audit_dataset.py                                   # auto-finds data.yaml
    python audit_dataset.py --data datasets/autorace/data.yaml
    python audit_dataset.py --samples 8                       # render 8 preview images
"""

import argparse
import random
from collections import Counter
from pathlib import Path

import cv2          # only used to draw the preview images
import yaml         # to read class names out of data.yaml

# Image extensions Roboflow/YOLO might export.
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_data_yaml(explicit: str | None) -> Path:
    """Locate data.yaml. If the user didn't pass one, search common spots."""
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise SystemExit(f"--data path does not exist: {p}")
        return p
    # Typical layout after a Roboflow export.
    for candidate in ["datasets/autorace/data.yaml", "data.yaml"]:
        if Path(candidate).exists():
            return Path(candidate)
    # Last resort: glob for any data.yaml under datasets/.
    hits = list(Path("datasets").rglob("data.yaml")) if Path("datasets").exists() else []
    if hits:
        return hits[0]
    raise SystemExit(
        "Could not find data.yaml. Pass it explicitly:  --data path/to/data.yaml"
    )


def load_class_names(data_yaml: Path) -> list[str]:
    """Read the ordered list of class names. The list INDEX is the class_id."""
    cfg = yaml.safe_load(data_yaml.read_text())
    names = cfg.get("names")
    # Roboflow writes `names` as a list; older formats use a dict {0: 'a', 1: 'b'}.
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    if not names:
        raise SystemExit(f"No `names:` found in {data_yaml}")
    return list(names)


def split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path]:
    """Return (images_dir, labels_dir) for a split, relative to data.yaml's folder."""
    root = data_yaml.parent
    images = root / split / "images"
    labels = root / split / "labels"
    return images, labels


def audit_split(images_dir: Path, labels_dir: Path, n_classes: int):
    """Walk one split; return (#images, #empty_labels, #missing_labels, per-class Counter)."""
    per_class = Counter()
    n_images = n_empty = n_missing = 0

    if not images_dir.exists():
        return None  # split not present (e.g. some datasets have no test/)

    for img in sorted(images_dir.iterdir()):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        n_images += 1
        label = labels_dir / (img.stem + ".txt")
        if not label.exists():
            n_missing += 1            # image with NO label file -> probably a mistake
            continue
        lines = [ln for ln in label.read_text().splitlines() if ln.strip()]
        if not lines:
            n_empty += 1              # empty file = intentional "background" image
            continue
        for ln in lines:
            cls_id = int(float(ln.split()[0]))   # first token is the class index
            if 0 <= cls_id < n_classes:
                per_class[cls_id] += 1
            else:
                # A class_id outside data.yaml's range means data.yaml and labels
                # are out of sync — a real, training-breaking bug.
                per_class[f"BAD_ID:{cls_id}"] += 1

    return n_images, n_empty, n_missing, per_class


def draw_samples(images_dir: Path, labels_dir: Path, names: list[str],
                 out_dir: Path, k: int):
    """Render k random labeled images with their boxes, so you can EYEBALL quality."""
    if not images_dir.exists():
        return
    imgs = [p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
    if not imgs:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for img_path in random.sample(imgs, min(k, len(imgs))):
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]
        label = labels_dir / (img_path.stem + ".txt")
        if label.exists():
            for ln in label.read_text().splitlines():
                if not ln.strip():
                    continue
                cls_id, cx, cy, bw, bh = (float(x) for x in ln.split()[:5])
                # Un-normalize: fraction -> pixels, center+size -> corner coords.
                x1 = int((cx - bw / 2) * w); y1 = int((cy - bh / 2) * h)
                x2 = int((cx + bw / 2) * w); y2 = int((cy + bh / 2) * h)
                cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 2)
                name = names[int(cls_id)] if int(cls_id) < len(names) else f"?{int(cls_id)}"
                cv2.putText(im, name, (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(str(out_dir / f"sample_{img_path.stem}.jpg"), im)


def main():
    ap = argparse.ArgumentParser(description="Audit a YOLO dataset.")
    ap.add_argument("--data", default=None, help="path to data.yaml")
    ap.add_argument("--samples", type=int, default=6, help="preview images per split")
    args = ap.parse_args()

    data_yaml = find_data_yaml(args.data)
    names = load_class_names(data_yaml)
    print(f"\ndata.yaml : {data_yaml}")
    print(f"classes   : {len(names)}  ->  {names}\n")

    # Accumulate per-class counts across all splits for a final balance verdict.
    grand_total = Counter()

    for split in ["train", "valid", "test"]:
        images_dir, labels_dir = split_dirs(data_yaml, split)
        result = audit_split(images_dir, labels_dir, len(names))
        if result is None:
            print(f"[{split:5}] (not present)")
            continue
        n_images, n_empty, n_missing, per_class = result
        grand_total.update(per_class)
        print(f"[{split:5}] images={n_images:4d}  "
              f"empty_labels={n_empty:3d}  MISSING_labels={n_missing:3d}")
        # Draw previews for the train split only (that's the one to inspect closest).
        if split == "train":
            draw_samples(images_dir, labels_dir, names, Path("audit_out"), args.samples)

    # ---- Per-class balance table (the part you really came for) -------------
    print("\nPER-CLASS BOX COUNTS (all splits):")
    print(f"  {'id':>3}  {'class':<22} {'boxes':>6}")
    for i, name in enumerate(names):
        count = grand_total.get(i, 0)
        flag = "  <-- LOW, add more" if count < 80 else ""
        print(f"  {i:>3}  {name:<22} {count:>6}{flag}")
    # Surface any out-of-range ids (data.yaml vs labels mismatch).
    for k, v in grand_total.items():
        if isinstance(k, str) and k.startswith("BAD_ID"):
            print(f"  !!! {k}: {v} boxes reference a class id not in data.yaml")

    print(f"\nPreview images (train) -> ./audit_out/  "
          f"(open them; boxes must hug the objects)\n")


if __name__ == "__main__":
    main()
