# Pose3D documentation integration

New Pose3D pages were added under `docs/en/` in Ultralytics-compatible style. Some repository files are owned by `root` and could not be updated automatically; apply the steps below once with write access.

## New pages

| Path                                                          | Purpose                                       |
| ------------------------------------------------------------- | --------------------------------------------- |
| `docs/en/tasks/pose3d.md`                                     | Task guide (train, val, predict, export, FAQ) |
| `docs/en/datasets/pose3d/index.md`                            | Label format, YAML, usage                     |
| `docs/en/datasets/pose3d/panoptic.md`                         | CMU Panoptic conversion and training          |
| `docs/en/guides/pose3d-augmentation.md`                       | Safe/unsafe augmentations                     |
| `docs/en/guides/pose3d-training-panoptic.md`                  | Staged fine-tuning workflow                   |
| `docs/en/reference/models/yolo/pose3d/{train,val,predict}.md` | API reference stubs                           |
| `ultralytics/cfg/datasets/panoptic.yaml`                      | Standard dataset YAML for `--8<--` includes   |

## `mkdocs.yml` navigation

After each `- Pose: tasks/pose.md` line under **Tasks**, add:

```yaml
- Pose3D: tasks/pose3d.md
```

After `      - Pose: tasks/pose.md` (top-level Tasks section), add:

```yaml
- Pose3D: tasks/pose3d.md
```

Under **Datasets → Pose**, add a **Pose3D** section:

```yaml
- Pose3D:
      - datasets/pose3d/index.md
      - Panoptic: datasets/pose3d/panoptic.md
```

Under **Guides**, after `YOLO Data Augmentation`:

```yaml
- Pose3D Augmentation: guides/pose3d-augmentation.md
- Pose3D Training (Panoptic): guides/pose3d-training-panoptic.md
```

Under **Reference → models → yolo**, after `pose`:

```yaml
- pose3d:
      - predict: reference/models/yolo/pose3d/predict.md
      - train: reference/models/yolo/pose3d/train.md
      - val: reference/models/yolo/pose3d/val.md
```

## `docs/en/tasks/index.md`

Add a **Pose3D** section after **Pose estimation** (mirror `pose.md` button style) linking to `pose3d.md`, and mention Pose3D in the introduction and conclusion paragraphs.

## `docs/en/datasets/index.md`

Add under **Pose Estimation**:

```markdown
## [Pose3D](pose3d/index.md)

- [Overview](pose3d/index.md): YOLO format with 2D keypoints and 3D bone unit vectors.
- [Panoptic](pose3d/panoptic.md): CMU Panoptic Studio conversion and training.
```

## `docs/en/guides/index.md`

Add to the guides list:

```markdown
- [Pose3D Augmentation](pose3d-augmentation.md): Augmentations safe for camera-space bone vectors.
- [Pose3D Training (Panoptic)](pose3d-training-panoptic.md): Staged fine-tuning on Panoptic data.
```

## `datasets/panoptic.yaml`

Add `flip_idx` and doc header (match `ultralytics/cfg/datasets/panoptic.yaml`).

## Build docs locally

```bash
pip install -r docs/requirements.txt # if needed
mkdocs serve -f mkdocs.yml
```

Open `http://127.0.0.1:8000/tasks/pose3d/` to verify.
