---
comments: true
description: Use YOLO11 Pose3D for joint detection plus 3D bone orientations in camera space. Train, validate, predict, and export with Ultralytics.
keywords: Pose3D, 3D pose estimation, YOLO11, Ultralytics, keypoints, bone orientations, panoptic, model training, computer vision
model_name: yolo11n-pose3d
---

# 3D Pose Estimation (Pose3D)

Pose3D extends [pose estimation](pose.md) by predicting **2D COCO-17 keypoints** and **3D bone orientation unit vectors** in the **camera coordinate system**. Each detection includes a bounding box, normalized 2D keypoints (with visibility), and bone direction vectors used for 3D body understanding in multi-camera or calibrated setups.

!!! tip

    YOLO11 _pose3d_ models use the `-pose3d` suffix, e.g. `yolo11n-pose3d.pt`. Dataset YAML files must define both `kpt_shape` and `bone_shape`. See the [Pose3D datasets overview](../datasets/pose3d/index.md) for label format and the [Panoptic guide](../datasets/pose3d/panoptic.md) for preparing data from CMU Panoptic Studio.

## Output

For each detected person, the model predicts:

- **Box**: axis-aligned bounding box (same as detection).
- **Keypoints**: `kpt_shape` (typically `[17, 3]` → x, y, visibility in image space).
- **Bones**: `bone_shape` (typically `[13, 3]` → unit vector components in camera space).

Camera coordinates (default convention):

- **X**: right
- **Y**: down
- **Z**: forward (into the scene)

## [Models](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/models/11)

Pose3D model configs live alongside other YOLO11 tasks, for example [`yolo11-pose3d.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/11/yolo11-pose3d.yaml).

| Model                                                                                              | size | Notes                                        |
| -------------------------------------------------------------------------------------------------- | ---- | -------------------------------------------- |
| [YOLO11n-pose3d](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose3d.pt) | 640+ | 2D keypoints + 3D bone orientations (person) |

Pretrained weights download automatically on first use. For project-specific checkpoints, place weights under `weights/` and pass the path to `model=`.

## Train

Train on a Pose3D dataset such as [Panoptic (converted)](../datasets/pose3d/panoptic.md) or any custom data in [Ultralytics Pose3D format](../datasets/pose3d/index.md).

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Build from YAML or load pretrained weights (recommended)
        model = YOLO("yolo11n-pose3d.pt")

        # Train with default hyperparameters (bone loss gain in default.yaml)
        results = model.train(data="panoptic.yaml", task="pose3d", epochs=100, imgsz=960)

        # Fine-tune only keypoint and bone heads (freeze backbone + detection branches)
        model = YOLO("yolo11n-pose3d.pt")
        results = model.train(
            data="panoptic.yaml",
            task="pose3d",
            epochs=50,
            imgsz=960,
            freeze=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "cv2", "cv3"],
        )
        ```

    === "CLI"

        ```bash
        # Train from pretrained Pose3D weights
        yolo pose3d train data=panoptic.yaml model=yolo11n-pose3d.pt epochs=100 imgsz=960

        # Build architecture from YAML and transfer weights
        yolo pose3d train data=panoptic.yaml model=yolo11n-pose3d.yaml pretrained=yolo11n-pose.pt epochs=100 imgsz=960
        ```

### Freezing and fine-tuning

`Pose3dTrainer` supports flexible `freeze` options for staged training:

| `freeze` value    | Effect                               |
| ----------------- | ------------------------------------ |
| `int` (e.g. `11`) | Freeze backbone layers `0 … n-1`     |
| List of `int`     | Freeze specific layer indices        |
| `"cv2"`, `"cv3"`  | Freeze detection box and class heads |
| `"cv4"`           | Freeze 2D keypoint head              |
| `"cv5"`           | Freeze 3D bone head                  |
| Mixed list        | Combine indices and head names       |

Example progression (detection → pose → bone → full fine-tune) is described in [Pose3D training on Panoptic](../guides/pose3d-training-panoptic.md).

### Augmentation

Rotation, shear, perspective, and vertical flip are **disabled by default** because they break camera-space bone directions unless explicitly transformed. Safe augmentations and recommended settings are documented in the [Pose3D augmentation guide](../guides/pose3d-augmentation.md).

### Loss terms

Pose3D training optimizes box, class, DFL, 2D pose, keypoint objectness, and **bone** losses. The bone term uses gain `bone` in [configuration](../usage/cfg.md) (default `6.0` in `default.yaml`).

### Dataset format

Labels and YAML requirements are defined in [Pose3D datasets](../datasets/pose3d/index.md).

## Val

Validation reports standard box and pose mAP plus **bone angular error** (degrees, lower is better) and **bone cosine similarity** (higher is better).

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("path/to/best.pt")
        metrics = model.val(data="panoptic.yaml", task="pose3d")

        metrics.box.map  # mAP50-95(B)
        metrics.pose.map  # mAP50-95(P)
        print(metrics)  # includes metrics/angular_error(B), metrics/cosine_sim(B)
        ```

    === "CLI"

        ```bash
        yolo pose3d val model=path/to/best.pt data=panoptic.yaml
        ```

## Predict

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo11n-pose3d.pt")
        results = model.predict(source="image.jpg", task="pose3d")

        for result in results:
            kpts = result.keypoints.data  # (N, 17, 3) x, y, conf
            if result.bones is not None:
                bones = result.bones.data  # (N, 13, 3) unit vectors
                xyz = result.bones.xyz  # same vectors as tensor API
        ```

    === "CLI"

        ```bash
        yolo pose3d predict model=yolo11n-pose3d.pt source=image.jpg
        ```

See [Predict](../modes/predict.md) for video, stream, and batch options.

## Export

Pose3D models support the same export formats as other YOLO tasks where the head is supported by the exporter. After training, use `model.export(format="onnx")` or the CLI `yolo export` command. See [Export](../modes/export.md).

## FAQ

### How is Pose3D different from Pose?

[Pose](pose.md) predicts 2D keypoints only. Pose3D adds a **bone head** that regresses **3D direction unit vectors** per skeleton edge in **camera space**, enabling consistent 3D structure when trained with calibrated multi-view data.

### Which dataset YAML should I use?

- **`panoptic.yaml`**: [CMU Panoptic](../datasets/pose3d/panoptic.md) converted to YOLO format.
- **`pose3d-sample.yaml`**: Minimal template for custom datasets (paths and `flip_idx` for your skeleton).

Both require `kpt_shape` and `bone_shape` in the YAML file.

### What metrics should I watch for bones?

- **`metrics/mAP50-95(P)`** — 2D keypoint accuracy.
- **`metrics/angular_error(B)`** — mean angle between predicted and GT bone vectors (degrees).
- **`metrics/cosine_sim(B)`** — alignment of bone directions (−1 to 1, higher is better).

### Can I train without 3D labels?

No. Bone vectors in labels must be valid 3D unit vectors in camera space. Use the [Panoptic conversion script](https://github.com/ultralytics/ultralytics/blob/main/datasets/process.py) in this repository, or provide your own labels in the format in [Pose3D datasets](../datasets/pose3d/index.md).
