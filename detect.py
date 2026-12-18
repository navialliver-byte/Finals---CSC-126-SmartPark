"""
SmartPark - YOLOv8 vehicle detector: INFERENCE / APPLICATION script
===================================================================

Runs the trained SmartPark model on UNSEEN media: a single image, a folder of
images, a video file, or a live webcam. For every frame it

  * detects vehicles (car, motorcycle, truck, bus) with bounding boxes,
    class names and confidence scores,
  * counts the vehicles per class, and
  * (optional, --slots) decides which parking slots are OCCUPIED or FREE and
    shows "Free X / Y" on screen - the core idea of SmartPark.

Outputs (in --out, default runs/detect/<timestamp>/):
    <name>_pred.jpg / <name>_pred.mp4   annotated image / video
    detections.csv                      one row per detection (file, frame, class, conf, box)
    summary.json                        per-file counts, mean confidence, speed, occupancy

Examples
--------
    # one photo / a folder of photos
    python detect.py --weights weights/best.pt --source samples/lot.jpg
    python detect.py --weights weights/best.pt --source my_test_photos/

    # a video, with parking-slot occupancy, shown live while processing
    python detect.py --weights weights/best.pt --source lot.mp4 \
                     --slots examples/parking_slots_example.json --show

    # live webcam (index 0); press q to stop
    python detect.py --weights weights/best.pt --source 0 --show

Defaults match our app: conf 0.25, IoU 0.7, imgsz 416 (the training size).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv"}

# BGR colours used for drawing
CLASS_COLORS = {"car": (255, 140, 0), "motorcycle": (0, 200, 255), "truck": (200, 0, 200), "bus": (0, 120, 255)}
FREE_COLOR, OCCUPIED_COLOR = (60, 200, 60), (40, 40, 230)


# --------------------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------------------
@dataclass
class Detection:
    cls: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass
class ParkingSlot:
    """One parking space, drawn by the user as a polygon on the camera view."""
    id: str
    polygon: np.ndarray                                  # (N, 2) int32 pixel coordinates
    history: deque = field(default_factory=lambda: deque(maxlen=5))

    def contains(self, x: float, y: float) -> bool:
        return cv2.pointPolygonTest(self.polygon, (float(x), float(y)), False) >= 0

    @property
    def occupied(self) -> bool:
        """Majority vote over the last few frames, so one missed detection
        does not make a slot flicker between FREE and OCCUPIED."""
        return sum(self.history) * 2 > len(self.history) if self.history else False


# --------------------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------------------
def detect(model: YOLO, frame: np.ndarray, conf: float, iou: float, imgsz: int) -> tuple[list[Detection], float]:
    """Run YOLOv8 on one BGR frame. Returns the detections and the inference time (ms)."""
    result = model.predict(frame, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
    dets = [
        Detection(cls=result.names[int(c)], conf=float(s), box=tuple(float(v) for v in b))
        for b, c, s in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist())
    ]
    return dets, result.speed["inference"]


# --------------------------------------------------------------------------------------
# Parking-slot occupancy
# --------------------------------------------------------------------------------------
def load_slots(path: str | None) -> list[ParkingSlot]:
    if not path:
        return []
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    return [ParkingSlot(s["id"], np.array(s["polygon"], dtype=np.int32)) for s in cfg["slots"]]


def update_occupancy(slots: list[ParkingSlot], dets: list[Detection]) -> None:
    """A slot is occupied when a vehicle's 'ground point' lies inside its polygon.

    The ground point is the horizontal centre of the box, 3/4 of the way down. For an
    angled camera this sits on the parked car's body, not on the car behind it, so it
    is more reliable than the plain box centre.
    """
    points = [((d.box[0] + d.box[2]) / 2, d.box[1] + 0.75 * (d.box[3] - d.box[1])) for d in dets]
    for slot in slots:
        slot.history.append(any(slot.contains(x, y) for x, y in points))


# --------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------
def draw(frame: np.ndarray, dets: list[Detection], slots: list[ParkingSlot]) -> np.ndarray:
    out = frame.copy()
    thick = max(2, round(min(out.shape[:2]) / 400))

    # parking slots (semi-transparent fill)
    if slots:
        overlay = out.copy()
        for s in slots:
            cv2.fillPoly(overlay, [s.polygon], OCCUPIED_COLOR if s.occupied else FREE_COLOR)
        out = cv2.addWeighted(overlay, 0.25, out, 0.75, 0)
        for s in slots:
            color = OCCUPIED_COLOR if s.occupied else FREE_COLOR
            cv2.polylines(out, [s.polygon], True, color, thick)
            x, y = s.polygon.min(axis=0)
            cv2.putText(out, s.id, (int(x) + 4, int(y) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # vehicle boxes with "class confidence" labels
    for d in dets:
        x1, y1, x2, y2 = map(int, d.box)
        color = CLASS_COLORS.get(d.cls, (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        label = f"{d.cls} {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # status banner
    counts = Counter(d.cls for d in dets)
    text = "Vehicles: " + (", ".join(f"{n} {c}" for c, n in counts.items()) or "none")
    if slots:
        free = sum(not s.occupied for s in slots)
        text += f"   |   Free slots: {free} / {len(slots)}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 36), (30, 30, 30), -1)
    cv2.putText(out, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


# --------------------------------------------------------------------------------------
# Processing images and videos
# --------------------------------------------------------------------------------------
def collect_sources(source: str) -> list[str]:
    if source.isdigit():
        return [source]  # webcam index
    p = Path(source)
    if p.is_dir():
        return sorted(str(f) for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS)
    if not p.exists():
        raise FileNotFoundError(source)
    return [str(p)]


def to_rows(name: str, frame_idx: int, dets: list[Detection]) -> list[dict]:
    return [{"file": name, "frame": frame_idx, "class": d.cls, "confidence": round(d.conf, 3),
             "x1": round(d.box[0], 1), "y1": round(d.box[1], 1),
             "x2": round(d.box[2], 1), "y2": round(d.box[3], 1)} for d in dets]


def process_image(path: str, model: YOLO, args, slots, out_dir: Path) -> tuple[dict, list[dict]]:
    frame = cv2.imread(path)
    if frame is None:
        raise ValueError(f"cannot read image {path}")
    dets, ms = detect(model, frame, args.conf, args.iou, args.imgsz)
    update_occupancy(slots, dets)
    annotated = draw(frame, dets, slots)
    cv2.imwrite(str(out_dir / f"{Path(path).stem}_pred.jpg"), annotated)
    if args.show:
        cv2.imshow("SmartPark", annotated)
        cv2.waitKey(0)

    name = Path(path).name
    summary = {"file": name, "type": "image", "frames": 1,
               "counts": dict(Counter(d.cls for d in dets)),
               "mean_confidence": round(float(np.mean([d.conf for d in dets])), 3) if dets else None,
               "inference_ms": round(ms, 1)}
    if slots:
        summary["occupied_slots"] = [s.id for s in slots if s.occupied]
        summary["free_slots"] = [s.id for s in slots if not s.occupied]
    return summary, to_rows(name, 0, dets)


def process_video(source: str, model: YOLO, args, slots, out_dir: Path) -> tuple[dict, list[dict]]:
    is_webcam = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_webcam else source)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video/webcam {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    name = f"webcam{source}" if is_webcam else Path(source).name
    writer, rows, per_frame_counts, times = None, [], [], []
    occupancy_log = defaultdict(int)  # slot id -> number of frames occupied
    idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.vid_stride == 0:
            dets, ms = detect(model, frame, args.conf, args.iou, args.imgsz)
            update_occupancy(slots, dets)
            times.append(ms)
            rows += to_rows(name, idx, dets)
            per_frame_counts.append(Counter(d.cls for d in dets))
            for s in slots:
                occupancy_log[s.id] += s.occupied
            annotated = draw(frame, dets, slots)

            if writer is None:
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(str(out_dir / f"{Path(name).stem}_pred.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps / args.vid_stride, (w, h))
            writer.write(annotated)
            if args.show:
                cv2.imshow("SmartPark (q to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        idx += 1

    cap.release()
    if writer:
        writer.release()

    n = max(len(per_frame_counts), 1)
    classes = sorted({c for fc in per_frame_counts for c in fc})
    summary = {"file": name, "type": "video", "frames": len(per_frame_counts),
               "avg_vehicles_per_frame": {c: round(sum(fc[c] for fc in per_frame_counts) / n, 2) for c in classes},
               "mean_confidence": round(float(np.mean([r["confidence"] for r in rows])), 3) if rows else None,
               "inference_ms": round(float(np.mean(times)), 1) if times else None}
    if slots:
        summary["slot_occupied_fraction"] = {s.id: round(occupancy_log[s.id] / n, 3) for s in slots}
        summary["final_free_slots"] = [s.id for s in slots if not s.occupied]
    return summary, rows


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="weights/best.pt", help="trained SmartPark weights")
    ap.add_argument("--source", required=True, help="image, video, folder, or webcam index (e.g. 0)")
    ap.add_argument("--slots", help="optional JSON file with parking-slot polygons (see examples/)")
    ap.add_argument("--conf", type=float, default=0.25, help="minimum confidence to keep a detection")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    ap.add_argument("--imgsz", type=int, default=416, help="inference size (use the training size)")
    ap.add_argument("--vid-stride", type=int, default=1, help="process every n-th video frame")
    ap.add_argument("--out", help="output folder (default runs/detect/<timestamp>)")
    ap.add_argument("--show", action="store_true", help="display results in a window")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out or f"runs/detect/{datetime.now():%Y%m%d_%H%M%S}")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    print(f"Loaded {args.weights}  classes={list(model.names.values())}")
    print(f"Settings: conf={args.conf} iou={args.iou} imgsz={args.imgsz}")

    summaries, all_rows = [], []
    for src in collect_sources(args.source):
        slots = load_slots(args.slots)  # fresh slot state for every file
        t0 = time.time()
        is_video = src.isdigit() or Path(src).suffix.lower() in VIDEO_EXTS
        summary, rows = (process_video if is_video else process_image)(src, model, args, slots, out_dir)
        summary["wall_time_s"] = round(time.time() - t0, 2)
        summaries.append(summary)
        all_rows += rows
        print(json.dumps(summary))

    with open(out_dir / "detections.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "frame", "class", "confidence", "x1", "y1", "x2", "y2"])
        writer.writeheader()
        writer.writerows(all_rows)
    (out_dir / "summary.json").write_text(json.dumps(
        {"weights": args.weights, "settings": vars(args), "results": summaries}, indent=2))
    cv2.destroyAllWindows()
    print(f"Saved annotated media, detections.csv and summary.json to {out_dir}")


if __name__ == "__main__":
    main()
