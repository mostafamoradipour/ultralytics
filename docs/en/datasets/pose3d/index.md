---
comments: true
description: Ultralytics YOLO Pose3D dataset format—2D keypoints, 3D bone unit vectors in camera space, YAML configuration, and training usage.
keywords: Pose3D, YOLO format, bone orientations, keypoints, dataset YAML, flip_idx, Ultralytics
---

# Pose3D Datasets Overview

Pose3D models consume the same **detection + keypoint** label layout as [pose estimation](../pose/index.md), extended with **3D bone unit vectors** in the **camera coordinate system**.

## Ultralytics YOLO Pose3D label format

1. One `.txt` label file per image (same stem as the image).
2. One row per person instance.
3. Each row contains:
    - **Class index** (integer).
    - **Box**: `x_center y_center width height` (normalized 0–1).
    - **Keypoints**: for `kpt_shape: [17, 3]`, seventeen triplets `x y visibility` (COCO visibility 0/1/2).
    - **Bones**: for `bone_shape: [13, 3]`, thirteen triplets `dx dy dz` (unit vectors in camera space).

Example layout for one person (class 0, 17 keypoints, 13 bones):

```
<class> <cx> <cy> <w> <h> <kpt...> <bone...>
```

Full line structure:

```
0 cx cy w h px1 py1 v1 ... px17 py17 v17 bx1 by1 bz1 ... bx13 by13 bz13
```

Bone vectors should be **normalized** (\|v\| ≈ 1). They represent **direction only**, not bone length in pixels.

## Dataset YAML format

Pose3D requires **both** keypoint and bone shapes, and **`flip_idx`** if you use horizontal flip (`fliplr > 0`).

!!! example "ultralytics/cfg/datasets/pose3d-sample.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/pose3d-sample.yaml"
    ```

Required keys:

| Key             | Description                                                        |
| --------------- | ------------------------------------------------------------------ |
| `path`          | Dataset root directory                                             |
| `train` / `val` | Relative paths to image folders or image list files                |
| `nc`            | Number of classes                                                  |
| `names`         | Class id → name map                                                |
| `kpt_shape`     | `[num_keypoints, dims]` — use `3` for x, y, visibility             |
| `bone_shape`    | `[num_bones, 3]` — unit vector dimensions                          |
| `flip_idx`      | Keypoint index map after horizontal flip (COCO-17 symmetric pairs) |

Optional: project-specific YAML at `datasets/panoptic.yaml` with `path: datasets/Panoptic-YOLO` when training from this repository layout.

## Bone topology (default 13 bones)

The reference Panoptic converter uses **COCO-17** joints and **13** bones (limbs, torso, neck, head). Indices match `pose3d-sample.yaml` comments:

| Index | Bone (approximate) |
| ----- | ------------------ |
| 0     | Nose → neck        |
| 1–2   | Neck → shoulders   |
| 3–6   | Arm segments       |
| 7–8   | Neck → hips        |
| 9–12  | Leg segments       |

Custom datasets may define a different `bone_shape` if the model YAML and labels stay consistent.

## Usage

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo11n-pose3d.pt")
        results = model.train(data="panoptic.yaml", task="pose3d", epochs=100, imgsz=960)
        ```

    === "CLI"

        ```bash
        yolo pose3d train data=panoptic.yaml model=yolo11n-pose3d.pt epochs=100 imgsz=960
        ```

## Supported datasets

- [Panoptic (CMU)](panoptic.md): Multi-view studio captures converted to YOLO Pose3D.
- [pose3d-sample.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/pose3d-sample.yaml): Configuration template for custom data.

## Adding your own dataset

1. Annotate or export **boxes**, **2D keypoints**, and **camera-space bone unit vectors**.
2. Create `images/{train,val}` and `labels/{train,val}` with matching stems.
3. Write a dataset YAML with `kpt_shape`, `bone_shape`, and `flip_idx`.
4. Train with `yolo pose3d train data=your-data.yaml model=yolo11n-pose3d.pt`.

For Panoptic raw data, use the conversion pipeline in [Panoptic](panoptic.md).

## FAQ

### Do I need `flip_idx`?

Yes, whenever `fliplr > 0`. Without it, left-right keypoints and bone X-components will not swap correctly under horizontal flip.

### Are bone components in image space?

No. Bones are **3D directions in the camera frame**, independent of pixel shifts from translation or scale augmentations. See [Pose3D augmentation](../../guides/pose3d-augmentation.md).

### Where is the task documented?

See the [Pose3D task guide](../../tasks/pose3d.md) for train, val, predict, and export workflows.
