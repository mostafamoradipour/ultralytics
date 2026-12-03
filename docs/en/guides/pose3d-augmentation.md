---
comments: true
description: Safe and unsafe augmentations for YOLO Pose3D—camera-space bone vectors, flip_idx, and recommended training presets.
keywords: Pose3D, augmentation, bone vectors, camera coordinates, Ultralytics YOLO, fliplr, mosaic
---

# Pose3D Data Augmentation

Pose3D labels include **3D bone unit vectors in camera space**. Many image-space augmentations that change pixel layout **do not** change those vectors; others (rotation, perspective) would require explicit 3D transforms and are disabled by default.

## Camera coordinate system

- **X**: right
- **Y**: down
- **Z**: forward (into the scene)

## Safe augmentations

| Augmentation    | Bone impact                                        | Typical setting         |
| --------------- | -------------------------------------------------- | ----------------------- |
| Translation     | None (image-only)                                  | `translate: 0.1`        |
| Scale           | None (unit vectors)                                | `scale: 0.5`            |
| Mosaic          | None per view                                      | `mosaic: 0.3–1.0`       |
| MixUp / CutMix  | Linear blend; bones stay with instance             | `mixup` / `cutmix: 0.1` |
| HSV color       | None                                               | `hsv_h/s/v` defaults    |
| Horizontal flip | **Negates bone X**; swaps keypoints via `flip_idx` | `fliplr: 0.5`           |

Horizontal flip requires `flip_idx` in the dataset YAML (see [Pose3D datasets](../datasets/pose3d/index.md)).

## Unsafe or disabled augmentations

| Augmentation         | Status                  | Config             |
| -------------------- | ----------------------- | ------------------ |
| Rotation (`degrees`) | Not applied to bones    | `degrees: 0.0`     |
| Shear                | Invalidates calibration | `shear: 0.0`       |
| Perspective          | Changes intrinsics      | `perspective: 0.0` |
| Vertical flip        | Needs Y/Z sign rules    | `flipud: 0.0`      |

## Recommended presets

### Conservative

```yaml
degrees: 0.0
translate: 0.1
scale: 0.3
shear: 0.0
perspective: 0.0
flipud: 0.0
fliplr: 0.5
mosaic: 1.0
mixup: 0.0
cutmix: 0.0
```

### Moderate (balanced)

```yaml
degrees: 0.0
translate: 0.2
scale: 0.5
fliplr: 0.5
mosaic: 1.0
mixup: 0.1
cutmix: 0.1
```

### Production fine-tune (example from Panoptic runs)

```yaml
mosaic: 0.3
mixup: 0.1
cutmix: 0.1
degrees: 0.0
flipud: 0.0
fliplr: 0.5
```

## Validation metrics

When tuning augmentations, watch:

- `metrics/mAP50-95(P)` — 2D keypoints
- `metrics/angular_error(B)` — lower is better
- `metrics/cosine_sim(B)` — higher is better

Inspect `runs/pose3d/train/train_batch*.jpg` with `plots=True`.

## Related docs

- [Pose3D task](../tasks/pose3d.md)
- [Panoptic dataset](../datasets/pose3d/panoptic.md)
- [General YOLO augmentation](yolo-data-augmentation.md)
