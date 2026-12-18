# SmartPark: YOLOv8 Vehicle Detection for Smart Parking

CSC 126 Final Project by **Ivan Jeff Revilla** and **Ken Sabas**.

SmartPark detects vehicles in parking-lot images and videos with a YOLOv8 model we
trained ourselves, and turns those detections into parking-slot occupancy
("Free 3 / 10"). This repository holds the two core Python scripts:

| Script | Purpose |
|---|---|
| [`train.py`](train.py) | **Model training**: checks the dataset, fine-tunes a YOLOv8 variant (n/s/m/l/x), evaluates on the held-out test split and saves a reproducible summary. |
| [`detect.py`](detect.py) | **Inference / application**: runs the trained model on unseen images, folders, videos or a webcam, draws boxes with class + confidence, counts vehicles, and (optionally) marks parking slots as free or occupied. |

![Sample detection on our own campus parking video](docs/sample_detection.jpg)
*Our trained model on a frame from our own campus parking video (conf 0.25, imgsz 416).*

---

## Project structure

```
smartpark-yolov8/
├── train.py                  # YOLOv8 training + test-split evaluation
├── detect.py                 # inference on images / videos / webcam + slot occupancy
├── requirements.txt
├── configs/
│   └── data.yaml             # dataset config (4 classes)
├── examples/
│   └── parking_slots_example.json   # slot polygons for --slots
├── results/
│   ├── final_v2_test_metrics.json   # test-split metrics of our final model
│   └── final_v2_training_curve.csv  # per-epoch losses and val metrics (25 epochs)
├── docs/sample_detection.jpg
├── datasets/README.md        # where to put the dataset (not in git)
└── weights/README.md         # where to put best.pt (not in git)
```

## Installation

```bash
git clone https://github.com/<your-username>/smartpark-yolov8.git
cd smartpark-yolov8
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Training

```bash
python train.py --data configs/data.yaml --model yolov8n.pt \
                --epochs 25 --imgsz 416 --batch 16 --name final_v2_yolov8n
```

What happens:

1. **Dataset check**: every split must have images and valid YOLO labels (`class x y w h`, values 0-1).
2. **Transfer learning**: starts from COCO-pretrained YOLOv8 weights, fixed seed (126) and deterministic mode.
3. **Test evaluation**: `best.pt` is evaluated on the test split (never used during training).
4. **Summary**: `runs/<name>/training_summary.json` records settings, environment, dataset counts, training time and test metrics.

Other YOLOv8 variants: `--model yolov8s.pt` (or `m`, `l`, `x`). For a quick check that
everything works, run `python train.py --epochs 1 --imgsz 160 --fraction 0.1 --name smoke_test`.

**Why YOLOv8n?** SmartPark has to run in real time on an ordinary laptop CPU, and we
trained without a GPU. The nano model (about 3.2 M parameters, 8.7 GFLOPs) is the
smallest YOLOv8 variant; YOLOv8s was roughly 3x slower per epoch on our hardware.

### Training setup of our final model

| Setting | Value |
|---|---|
| Base model | YOLOv8n (COCO-pretrained) |
| Dataset | SmartPark vehicles v2 (Open Images V7 subset): 1,748 train / 292 val / 147 test images |
| Classes | car, motorcycle, truck, bus |
| Epochs / image size / batch | 25 / 416 / 16 |
| Optimizer | auto (Ultralytics), lr0 0.01, 3 warm-up epochs |
| Seed | 126 |
| Hardware | 4-core Intel Xeon CPU, no GPU |
| Training time | 2.38 h |

### Results on the held-out test split (147 images)

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| **all** | **0.829** | **0.628** | **0.733** | **0.580** |
| car | 0.887 | 0.526 | 0.661 | 0.485 |
| motorcycle | 0.817 | 0.589 | 0.722 | 0.486 |
| truck | 0.740 | 0.691 | 0.717 | 0.629 |
| bus | 0.872 | 0.706 | 0.834 | 0.719 |

Speed: 25.5 ms per image on CPU (about 39 FPS for the model alone). Full numbers:
[`results/final_v2_test_metrics.json`](results/final_v2_test_metrics.json).

## 2. Inference on unseen images and videos

```bash
# a photo, or a whole folder of photos
python detect.py --weights weights/best.pt --source path/to/photo.jpg
python detect.py --weights weights/best.pt --source path/to/folder/

# a video, shown live while it is processed
python detect.py --weights weights/best.pt --source parking.mp4 --show

# parking-slot occupancy (draw your slot polygons in a JSON file first)
python detect.py --weights weights/best.pt --source parking.mp4 \
                 --slots examples/parking_slots_example.json --show

# live webcam, press q to stop
python detect.py --weights weights/best.pt --source 0 --show
```

Outputs (in `runs/detect/<timestamp>/`):

* `<name>_pred.jpg` / `<name>_pred.mp4`: annotated media with boxes, class names and confidence scores
* `detections.csv`: one row per detection (file, frame, class, confidence, box)
* `summary.json`: vehicle counts, mean confidence, inference time and slot occupancy per file

**How occupancy works.** Each slot is a polygon in the camera view. A slot is *occupied*
when a vehicle's ground point (the box's horizontal centre, 3/4 of the way down) falls
inside it. For videos, each slot takes a majority vote over the last 5 frames, so a
single missed detection does not make it flicker.

Defaults match the SmartPark app: confidence 0.25, NMS IoU 0.7, image size 416.

## Known limitations

* Recall for cars is the lowest (0.53 on the test split), so small or partly hidden cars are sometimes missed.
* Open Images labels SUVs and pickups inconsistently, so the model often calls SUVs "truck". For occupancy this does not matter, because any vehicle class fills a slot.
* The model was trained on ground-level photos. It does not work on straight-down drone views.
* Slot polygons must be drawn again whenever the camera moves.

## Tech stack

Python, [Ultralytics YOLOv8](https://docs.ultralytics.com/), PyTorch, OpenCV, NumPy.
