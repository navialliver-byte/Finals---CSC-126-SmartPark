# Model weights

Weights are not stored in git (`*.pt` is in `.gitignore`; best.pt is about 6.5 MB).

| File | What it is | Where to get it |
|---|---|---|
| `yolov8n.pt` | COCO-pretrained YOLOv8n, the starting point for training | Downloaded automatically by Ultralytics on first use |
| `best.pt` | Our trained SmartPark vehicle detector (final_v2_yolov8n) | Copy `runs/final_v2_yolov8n/weights/best.pt` here after training, or attach it to a GitHub Release |

`detect.py` looks for `weights/best.pt` by default.
