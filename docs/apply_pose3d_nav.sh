#!/usr/bin/env bash
# Apply mkdocs.yml and cross-link updates for Pose3D docs. Run from repo root.
# Requires write permission on mkdocs.yml and docs/en/*/index.md (may need: sudo chown -R "$USER" .)

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

patch_mkdocs() {
  python3 << 'PY'
from pathlib import Path
p = Path("mkdocs.yml")
text = p.read_text()
replacements = [
    (
        "          - Pose: tasks/pose.md\n          - OBB: tasks/obb.md",
        "          - Pose: tasks/pose.md\n          - Pose3D: tasks/pose3d.md\n          - OBB: tasks/obb.md",
    ),
    (
        "      - Pose: tasks/pose.md\n      - OBB: tasks/obb.md",
        "      - Pose: tasks/pose.md\n      - Pose3D: tasks/pose3d.md\n      - OBB: tasks/obb.md",
    ),
]
for old, new in replacements:
    text = text.replace(old, new)
if "Pose3D:\n          - datasets/pose3d/index.md" not in text:
    old = """      - Pose:
          - datasets/pose/index.md
          - COCO: datasets/pose/coco.md
          - COCO8-pose: datasets/pose/coco8-pose.md
          - Dog-pose: datasets/pose/dog-pose.md
          - Hand-keypoints: datasets/pose/hand-keypoints.md
          - Tiger-pose: datasets/pose/tiger-pose.md"""
    text = text.replace(
        old,
        old
        + """
      - Pose3D:
          - datasets/pose3d/index.md
          - Panoptic: datasets/pose3d/panoptic.md""",
    )
if "guides/pose3d-augmentation.md" not in text:
    text = text.replace(
        "      - YOLO Data Augmentation: guides/yolo-data-augmentation.md\n      - YOLO Performance Metrics: guides/yolo-performance-metrics.md",
        """      - YOLO Data Augmentation: guides/yolo-data-augmentation.md
      - Pose3D Augmentation: guides/pose3d-augmentation.md
      - Pose3D Training (Panoptic): guides/pose3d-training-panoptic.md
      - YOLO Performance Metrics: guides/yolo-performance-metrics.md""",
    )
if "pose3d:\n                  - predict" not in text:
    old = """              - pose:
                  - predict: reference/models/yolo/pose/predict.md
                  - train: reference/models/yolo/pose/train.md
                  - val: reference/models/yolo/pose/val.md"""
    text = text.replace(
        old,
        old
        + """
              - pose3d:
                  - predict: reference/models/yolo/pose3d/predict.md
                  - train: reference/models/yolo/pose3d/train.md
                  - val: reference/models/yolo/pose3d/val.md""",
    )
p.write_text(text)
print("Updated mkdocs.yml")
PY
}

if [[ -w mkdocs.yml ]]; then
  patch_mkdocs
else
  echo "Skip mkdocs.yml (not writable). See docs/POSE3D_INTEGRATION.md"
fi

echo "Done. Run: mkdocs serve -f mkdocs.yml"
