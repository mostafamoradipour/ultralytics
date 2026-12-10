#!/usr/bin/env bash
# Apply the five grouped Pose3D documentation commits to this repository.
# Run from the repository root: bash docs/pose3d-commits/apply-grouped-commits.sh
#
# Requires write access to .git (several files are root-owned on some installs).

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PATCHES="$ROOT/docs/pose3d-commits/patches"

if [[ ! -d "$PATCHES" ]]; then
  echo "Missing $PATCHES"
  exit 1
fi

fix_git_permissions() {
  if [[ -w .git/COMMIT_EDITMSG ]] && [[ -w .git/refs/heads/feature/pose3d ]]; then
    return 0
  fi
  echo "Fixing .git ownership (sudo required)..."
  sudo chown -R "$(id -un)":"$(id -gn)" .git
}

fix_git_permissions
rm -rf .git/rebase-apply

# If files already exist untracked, stage them so patches apply cleanly
for f in \
  docs/en/tasks/pose3d.md \
  docs/en/datasets/pose3d/index.md \
  docs/en/datasets/pose3d/panoptic.md \
  ultralytics/cfg/datasets/panoptic.yaml \
  docs/en/guides/pose3d-augmentation.md \
  docs/en/guides/pose3d-training-panoptic.md \
  docs/en/reference/models/yolo/pose3d/train.md \
  docs/en/reference/models/yolo/pose3d/val.md \
  docs/en/reference/models/yolo/pose3d/predict.md \
  docs/POSE3D_INTEGRATION.md \
  docs/apply_pose3d_nav.sh; do
  if [[ -f "$f" ]] && ! git ls-files --error-unmatch "$f" &> /dev/null; then
    git add "$f" || true
  fi
done

if git am --keep-cr "$PATCHES"/*.patch; then
  echo "Applied 5 commits:"
  git log -5 --oneline
else
  echo "git am failed. Apply manually with:"
  echo "  git am --keep-cr $PATCHES/*.patch"
  exit 1
fi

echo "Optional: remove patch archives after a successful apply:"
echo "  rm -rf $PATCHES"
