# Dataset

The images are not stored in git. Put the dataset here so that `configs/data.yaml` finds it:

```
datasets/smartpark_vehicles_v2_improved/
├── train/images/*.jpg   train/labels/*.txt
├── val/images/*.jpg     val/labels/*.txt
└── test/images/*.jpg    test/labels/*.txt
```

Label format (YOLOv8): one line per object, `class_id x_center y_center width height`,
normalised to 0-1. Classes: `0 car`, `1 motorcycle`, `2 truck`, `3 bus`.

| Split | Images |
|---|---|
| train | 1,748 (1,025 originals + 723 augmented copies) |
| val | 292 |
| test | 147 |

Source: Open Images V7 (validation and test splits), classes Car, Motorcycle, Truck and Bus.
v1 was 1,600 raw images; v2 removed "group-of" boxes, fixed EXIF rotation, converted to RGB,
resized to 640 px, removed duplicates, used a stratified split and added augmented training copies.
