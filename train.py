"""
SmartPark - YOLOv8 vehicle detector: TRAINING script
=====================================================

Fine-tunes a COCO-pretrained YOLOv8 model (any variant: n / s / m / l / x) on the
SmartPark vehicle dataset (4 classes: car, motorcycle, truck, bus), then evaluates
the best checkpoint on the held-out TEST split and saves the metrics as JSON.

Pipeline
--------
1. Check the dataset  -> data.yaml is valid and every split has images + labels.
2. Train              -> transfer learning from pretrained weights (fixed seed).
3. Evaluate           -> precision, recall, F1, mAP@50, mAP@50-95 (overall and
                         per class) + speed on the test split.
4. Save a summary     -> runs/<name>/training_summary.json (settings, hardware,
                         training time, test metrics) so the run can be reproduced.

Why YOLOv8n (nano) for SmartPark?
---------------------------------
* The parking app has to run in real time on an ordinary laptop CPU. YOLOv8n has
  about 3.2 M parameters / 8.7 GFLOPs, the smallest of the YOLOv8 family.
* We trained on a 4-core CPU with no GPU; YOLOv8s is roughly 3x slower per epoch.
* Swap in a larger variant with --model yolov8s.pt (or m/l/x) if you have a GPU.

Exact command for our final model (25 epochs, imgsz 416, seed 126, about 2.4 h on CPU):

    python train.py --data configs/data.yaml --model yolov8n.pt \
                    --epochs 25 --imgsz 416 --batch 16 --name final_v2_yolov8n

Quick smoke test (1 epoch, tiny image size) to check that everything is wired up:

    python train.py --data configs/data.yaml --epochs 1 --imgsz 160 --fraction 0.1 --name smoke_test
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO, __version__ as ULTRALYTICS_VERSION

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
YOLOV8_VARIANTS = ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt")


# --------------------------------------------------------------------------------------
# 1. Dataset checks
# --------------------------------------------------------------------------------------
def resolve_data_yaml(data_yaml: Path) -> Path:
    """Return a data.yaml whose `path` is absolute.

    Ultralytics resolves a *relative* `path` against its global datasets folder, not
    against the yaml file. We resolve it against the yaml file instead, so the repo
    works from any working directory, and write the result to a temporary file.
    """
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or ".")
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    cfg["path"] = str(root)

    tmp = Path(tempfile.gettempdir()) / f"smartpark_{data_yaml.stem}_resolved.yaml"
    tmp.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return tmp


def check_dataset(data_yaml: Path) -> dict:
    """Verify the YOLO folder structure and count images / labels / boxes per split.

    Expected layout (YOLOv8 format):
        <path>/train/images/*.jpg   <path>/train/labels/*.txt
        <path>/val/images/...       <path>/val/labels/...
        <path>/test/images/...      <path>/test/labels/...
    Each label line: `class_id x_center y_center width height` (normalised 0-1).
    """
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    names = cfg["names"]
    nc = len(names)
    report = {}

    for split in ("train", "val", "test"):
        if split not in cfg:
            continue
        img_dir = root / cfg[split]
        lbl_dir = img_dir.parent / "labels"
        if not img_dir.is_dir():
            raise FileNotFoundError(f"[{split}] image folder not found: {img_dir}")

        images = [p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        missing_labels, boxes, bad_lines = 0, 0, 0
        for img in images:
            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.exists():
                missing_labels += 1  # allowed by YOLO (= background image), but reported
                continue
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if not parts:
                    continue
                ok = (len(parts) == 5 and parts[0].isdigit() and int(parts[0]) < nc
                      and all(0.0 <= float(v) <= 1.0 for v in parts[1:]))
                boxes += ok
                bad_lines += not ok

        if not images:
            raise RuntimeError(f"[{split}] no images in {img_dir}")
        if bad_lines:
            raise ValueError(f"[{split}] {bad_lines} malformed label line(s) in {lbl_dir}")
        report[split] = {"images": len(images), "boxes": boxes, "images_without_labels": missing_labels}
        print(f"  {split:5s}: {len(images):5d} images, {boxes:6d} boxes, {missing_labels} without labels")

    return report


# --------------------------------------------------------------------------------------
# 2. Environment info (for reproducibility)
# --------------------------------------------------------------------------------------
def environment_info() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "ultralytics": ULTRALYTICS_VERSION,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_count": os.cpu_count(),
    }


# --------------------------------------------------------------------------------------
# 3. Evaluation on the held-out test split
# --------------------------------------------------------------------------------------
def evaluate(weights: Path, data_yaml: Path, imgsz: int, device: str, out_dir: Path) -> dict:
    """Run YOLOv8 validation on the TEST split and return overall + per-class metrics."""
    model = YOLO(str(weights))
    m = model.val(data=str(data_yaml), split="test", imgsz=imgsz, batch=1, device=device,
                  project=str(out_dir.parent), name=out_dir.name, exist_ok=True, plots=True,
                  verbose=False)

    p, r = float(m.box.mp), float(m.box.mr)
    metrics = {
        "overall": {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "F1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "mAP50": round(float(m.box.map50), 4),
            "mAP50-95": round(float(m.box.map), 4),
        },
        "per_class": {},
        "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
    }
    for i, cls_id in enumerate(m.box.ap_class_index):
        cp, cr, ap50, ap = m.box.class_result(i)
        metrics["per_class"][model.names[int(cls_id)]] = {
            "precision": round(float(cp), 4),
            "recall": round(float(cr), 4),
            "mAP50": round(float(ap50), 4),
            "mAP50-95": round(float(ap), 4),
        }
    return metrics


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="configs/data.yaml", help="dataset yaml (YOLOv8 format)")
    ap.add_argument("--model", default="yolov8n.pt",
                    help=f"pretrained weights to start from, e.g. {', '.join(YOLOV8_VARIANTS)}")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=416, help="training image size (pixels)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2, help="dataloader workers")
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu",
                    help="'cpu', '0' (first GPU), '0,1', ...")
    ap.add_argument("--seed", type=int, default=126, help="random seed (reproducible runs)")
    ap.add_argument("--patience", type=int, default=50, help="early-stopping patience (epochs)")
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of the train set to use")
    ap.add_argument("--project", default="runs", help="output root folder")
    ap.add_argument("--name", default="final_v2_yolov8n", help="run name (sub-folder of --project)")
    ap.add_argument("--skip-test", action="store_true", help="do not evaluate on the test split")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    project = Path(args.project).resolve()
    run_dir = project / args.name

    print("== SmartPark YOLOv8 training ==")
    print(json.dumps(environment_info(), indent=2))

    # 1. Dataset
    data_yaml = resolve_data_yaml(Path(args.data).resolve())
    print(f"\n[1/3] Checking dataset ({data_yaml})")
    dataset_report = check_dataset(data_yaml)

    # 2. Training (transfer learning from COCO-pretrained YOLOv8 weights)
    print(f"\n[2/3] Training {args.model} for {args.epochs} epochs at imgsz={args.imgsz} on {args.device}")
    model = YOLO(args.model)
    t0 = time.time()
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        deterministic=True,   # same seed + same data -> same result
        pretrained=True,      # keep the COCO features, fine-tune on our 4 classes
        optimizer="auto",     # Ultralytics picks SGD/AdamW from the run length
        patience=args.patience,
        fraction=args.fraction,
        project=str(project),
        name=args.name,
        exist_ok=True,
        plots=True,           # loss curves, PR curve, confusion matrix, label stats
        verbose=True,
    )
    train_seconds = time.time() - t0
    best = run_dir / "weights" / "best.pt"
    print(f"Training finished in {train_seconds / 3600:.2f} h. Best weights: {best}")

    # 3. Evaluation on unseen test images
    test_metrics = None
    if not args.skip_test and "test" in dataset_report:
        print("\n[3/3] Evaluating best.pt on the held-out TEST split")
        test_metrics = evaluate(best, data_yaml, args.imgsz, args.device, run_dir / "test_eval")
        print(json.dumps(test_metrics["overall"], indent=2))

    summary = {
        "settings": vars(args),
        "environment": environment_info(),
        "dataset": dataset_report,
        "training_time_seconds": round(train_seconds, 1),
        "best_weights": str(best),
        "test_metrics": test_metrics,
    }
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {run_dir / 'training_summary.json'}")


if __name__ == "__main__":
    main()
