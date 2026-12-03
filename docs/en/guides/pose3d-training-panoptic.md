---
comments: true
description: Staged fine-tuning for YOLO11 Pose3D on Panoptic—freeze backbone and heads, loss gains, and example commands.
keywords: Pose3D training, Panoptic, fine-tuning, freeze, YOLO11, Ultralytics
---

# Pose3D Training on Panoptic

This guide describes a **staged fine-tuning** workflow used with CMU Panoptic data in this repository. Stages progressively unfreeze parts of the network from detection through 2D pose to 3D bones.

## Prerequisites

1. Convert data: [Panoptic dataset guide](../datasets/pose3d/panoptic.md).
2. Base weights: `yolo11n-pose.pt` or released `yolo11n-pose3d.pt`.
3. Read [Pose3D augmentation](pose3d-augmentation.md) before enabling heavy mosaic or mixup.

## Head components

The Pose3D head exposes named branches for freezing:

| Name  | Role                 |
| ----- | -------------------- |
| `cv2` | Box regression       |
| `cv3` | Classification       |
| `cv4` | 2D keypoints         |
| `cv5` | 3D bone orientations |

Layers `0–10` are the YOLO11n backbone in the default YAML.

## Suggested stages

The table matches example runs under `runs/pose3d/`. Adjust epochs to your data size.

### Stage 1 — Detection alignment

Warm up box/class heads on Panoptic while keeping most of the backbone stable.

```bash
yolo pose3d train data=panoptic.yaml model=yolo11n-pose3d.pt \
  epochs=10 imgsz=960 batch=8 freeze=7 project=runs/pose3d name=pre-det-tune-all
```

Save best weights as `yolo11n-pose3d-from-det.pt` if continuing manually.

### Stage 2 — Bone head (cv5)

Initialize from pose-aligned weights; freeze backbone, detection, and keypoint heads; train **bone** directions.

```bash
yolo pose3d train data=panoptic.yaml model=weights/yolo11n-pose3d-from-pose.pt \
  epochs=20 imgsz=960 batch=8 \
  freeze=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,cv2,cv3,cv4] \
  project=runs/pose3d name=pre-pose-tune-bone
```

Register stable checkpoints in `weights/model_versions.json` (e.g. `yolo11n-pose3d-v1.pt`).

### Stage 3 — Full fine-tune

Unfreeze layers above the frozen backbone block; train all remaining parameters with moderate augmentation.

```bash
yolo pose3d train data=panoptic.yaml model=weights/yolo11n-pose3d-v1.pt \
  epochs=50 imgsz=960 batch=16 freeze=11 \
  mosaic=0.3 mixup=0.1 cutmix=0.1 \
  project=runs/pose3d name=train
```

Outputs: `runs/pose3d/train/weights/best.pt` and `last.pt`.

## Python API (stage 3)

```python
from ultralytics import YOLO

model = YOLO("weights/yolo11n-pose3d-v1.pt")
model.train(
    data="panoptic.yaml",
    task="pose3d",
    epochs=50,
    imgsz=960,
    batch=16,
    freeze=11,
    mosaic=0.3,
    mixup=0.1,
    cutmix=0.1,
)
```

## Mixing `freeze` types

```python
# Train only cv4 and cv5
model.train(..., freeze=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "cv2", "cv3"])
```

String component freezing rebuilds the optimizer so frozen weights are not updated by weight decay.

## Loss gains

Default `default.yaml` uses elevated pose and bone weights for Pose3D runs:

- `pose: 24.0`
- `bone: 6.0`

Reduce `bone` if bone loss dominates early epochs on small datasets.

## Versioned weights

Document checkpoints under `weights/`:

```bash
python weights/show_version.py yolo11n-pose3d v1
```

## Related

- [Pose3D task](../tasks/pose3d.md)
- [Panoptic data](../datasets/pose3d/panoptic.md)
- [Train mode](../modes/train.md)
