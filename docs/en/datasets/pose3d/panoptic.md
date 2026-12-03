---
comments: true
description: Prepare CMU Panoptic Studio data for YOLO Pose3D—conversion, train/val split, skeleton mapping, and training commands.
keywords: Panoptic, CMU Panoptic Studio, Pose3D, YOLO, dataset conversion, 3D pose, multi-camera
---

# Panoptic Studio (Pose3D)

The [CMU Panoptic Studio](http://domedb.perception.cs.cmu.edu/) provides multi-view RGB video with **3D body poses**. In this repository, raw Panoptic sequences are converted to **Ultralytics Pose3D** format for training YOLO11-pose3d models.

## Layout

| Path                                     | Role                                                   |
| ---------------------------------------- | ------------------------------------------------------ |
| `datasets/Panoptic/`                     | Raw sequences (`Events`, `Haggling`, `Ultimatum`, …)   |
| `datasets/Panoptic-YOLO/`                | Converted images and labels                            |
| `datasets/panoptic.yaml`                 | Project YAML (`path: datasets/Panoptic-YOLO`)          |
| `ultralytics/cfg/datasets/panoptic.yaml` | Package YAML (`path: Panoptic-YOLO` under `datasets/`) |
| `datasets/process.py`                    | Conversion script                                      |

## Dataset YAML

!!! example "ultralytics/cfg/datasets/panoptic.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/panoptic.yaml"
    ```

When working from the repository root with data under `datasets/Panoptic-YOLO`, you may use `data=datasets/panoptic.yaml` instead; both should share the same `kpt_shape`, `bone_shape`, and `flip_idx`.

## Conversion pipeline

The converter (`datasets/process.py`):

1. Reads **hd** camera frames and `hdPose3d_stage1_coco19` JSON per sequence.
2. Transforms global 3D joints to **camera space** using calibration `R`, `t`, and **distortion-aware** projection.
3. Maps **Panoptic 19 joints → COCO 17** keypoints.
4. Computes **13 bone unit vectors** from 3D joints in camera space.
5. Assigns COCO-style **visibility** with occlusion handling between people.
6. Optionally aligns boxes using a pose model (`yolo11s-pose.pt` by default in `main()`).
7. Writes YOLO `.txt` labels and copies images into `Panoptic-YOLO/images/{train,val}`.

### Run conversion

From the repository root:

```bash
python datasets/process.py
```

Ensure `datasets/Panoptic/<category>/<sequence>/` exists with `frames/` and calibration JSON. Output is written to `datasets/Panoptic-YOLO/`.

### Train / validation split

The converter splits by **camera view**, not by sequence:

- **Validation**: all frames from camera `hd_00_01` (`00_01`).
- **Training**: all other HD cameras in each sequence.

This gives multiple training views per scene and a held-out camera for validation (typical counts: ~2,500 train and ~440 val images depending on which sequences are installed).

## Skeleton and bones

- **Keypoints**: COCO-17 order (`kpt_shape: [17, 3]`).
- **Bones**: 13 direction vectors (`bone_shape: [13, 3]`) built from camera-space joints (arms, legs, torso, neck, head).

Joint mapping and bone graph are implemented in `datasets/process.py` (`coco17_indices`, `camera_joints_to_bones`).

## Training

After conversion, train with the [Pose3D task](../../tasks/pose3d.md):

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo11n-pose3d.pt")
        model.train(data="panoptic.yaml", task="pose3d", epochs=50, imgsz=960, batch=16)
        ```

    === "CLI"

        ```bash
        yolo pose3d train data=panoptic.yaml model=yolo11n-pose3d.pt epochs=50 imgsz=960 batch=16
        ```

For **staged fine-tuning** (detection heads → bone head → full model), see [Pose3D training on Panoptic](../../guides/pose3d-training-panoptic.md).

### Recommended hyperparameters

| Parameter                           | Typical value | Notes                                                         |
| ----------------------------------- | ------------- | ------------------------------------------------------------- |
| `imgsz`                             | `960`         | Matches HD Panoptic crops                                     |
| `pose`                              | `24.0`        | Pose loss gain                                                |
| `bone`                              | `6.0`         | Bone loss gain                                                |
| `degrees` / `shear` / `perspective` | `0.0`         | Keep disabled for camera-space bones                          |
| `mosaic` / `mixup` / `cutmix`       | Moderate      | See [augmentation guide](../../guides/pose3d-augmentation.md) |

Checkpoints are saved under `runs/pose3d/` by default. This project also keeps versioned weights under `weights/` (`yolo11n-pose3d-v1.pt`, etc.); see `weights/model_versions.json`.

## Citations

If you use Panoptic Studio data, cite the Panoptic dataset paper from the [official site](http://domedb.perception.cs.cmu.edu/).

## FAQ

### Why is validation only camera `00_01`?

Holding out one camera view measures generalization to a new viewpoint without splitting people or time independently from calibration.

### Can I add more Panoptic sequences?

Place new sequences under `datasets/Panoptic/<category>/<name>/` and re-run `datasets/process.py`. The script discovers all sequence folders with `frames/` and pose JSON.

### Where are 3D joint coordinates in labels?

Training targets use **2D keypoints in the image** and **3D bone directions in camera space**. Absolute 3D joint positions are not stored per line in YOLO labels; they are used during conversion to derive bones.
