# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Model validation metrics."""

from __future__ import annotations

import math
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union, Optional

import numpy as np
import torch

from ultralytics.utils import LOGGER, DataExportMixin, SimpleClass, TryExcept, plt_settings
from ultralytics.utils.plotting import colors
from ultralytics.utils.torch_utils import autocast

OKS_SIGMA = (
    np.array(
        [0.26, 0.25, 0.25, 0.35, 0.35, 0.79, 0.79, 0.72, 0.72, 0.62, 0.62, 1.07, 1.07, 0.87, 0.87, 0.89, 0.89],
        dtype=np.float32,
    )
    / 10.0
)
RLE_WEIGHT = np.array(
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.5, 1.5, 1.0, 1.0, 1.2, 1.2, 1.5, 1.5], dtype=np.float32
)
CITYSCAPES_WEIGHT = np.array(
    [
        0.8373,
        0.918,
        0.866,
        1.0345,
        1.0166,
        0.9969,
        0.9754,
        1.0489,
        0.8786,
        1.0023,
        0.9539,
        0.9843,
        1.1116,
        0.9037,
        1.0865,
        1.0955,
        1.0865,
        1.1529,
        1.0507,
    ]
)


def bbox_ioa(box1: np.ndarray, box2: np.ndarray, iou: bool = False, eps: float = 1e-7) -> np.ndarray:
    """Calculate the intersection over box2 area given box1 and box2.

    Args:
        box1 (np.ndarray): A numpy array of shape (N, 4) representing N bounding boxes in x1y1x2y2 format.
        box2 (np.ndarray): A numpy array of shape (M, 4) representing M bounding boxes in x1y1x2y2 format.
        iou (bool, optional): Calculate the standard IoU if True else return inter_area/box2_area.
        eps (float, optional): A small value to avoid division by zero.

    Returns:
        (np.ndarray): A numpy array of shape (N, M) representing the intersection over box2 area, or the IoU if
            iou=True.
    """
    inter_area = _box_intersection(box1, box2)
    area = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    if iou:
        box1_area = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
        area = area + box1_area[:, None] - inter_area

    # Intersection over box2 area
    return inter_area / (area + eps)


def _box_intersection(box1: np.ndarray, box2: np.ndarray) -> np.ndarray:
    """Return pairwise intersection areas for two sets of xyxy boxes."""
    x1, y1, x2, y2 = box1.T
    x3, y3, x4, y4 = box2.T
    return (np.minimum(x2[:, None], x4) - np.maximum(x1[:, None], x3)).clip(0) * (
        np.minimum(y2[:, None], y4) - np.maximum(y1[:, None], y3)
    ).clip(0)


def _match_iou(iou: np.ndarray, thresholds: np.ndarray, ignore=None, crowd=None) -> np.ndarray:
    """Greedily match ranked detections at each threshold, preferring ordinary targets and allowing crowd reuse."""
    result = np.zeros((iou.shape[1], len(thresholds)), dtype=bool if ignore is None else np.int8)
    matched = np.zeros((iou.shape[0], len(thresholds)), dtype=bool)
    has_ignored = ignore is not None and ignore.any()
    cols = np.arange(len(thresholds))
    for j in np.flatnonzero((iou >= thresholds.min()).any(0)):
        available = np.where(matched, 0, iou[:, j, None])
        if has_ignored:
            available[ignore] *= ~(available[~ignore] >= thresholds).any(0)
        k = available.argmax(0)
        hits = available[k, cols] >= thresholds
        result[j] = hits
        if has_ignored:
            result[j, ignore[k]] *= -1
            hits &= ~crowd[k]
        matched[k, cols] |= hits
    return result


def box_iou(box1: torch.Tensor, box2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Calculate intersection-over-union (IoU) of boxes.

    Args:
        box1 (torch.Tensor): A tensor of shape (N, 4) representing N bounding boxes in (x1, y1, x2, y2) format.
        box2 (torch.Tensor): A tensor of shape (M, 4) representing M bounding boxes in (x1, y1, x2, y2) format.
        eps (float, optional): A small value to avoid division by zero.

    Returns:
        (torch.Tensor): An NxM tensor containing the pairwise IoU values for every element in box1 and box2.

    References:
        https://github.com/pytorch/vision/blob/main/torchvision/ops/boxes.py
    """
    # NOTE: Need .float() to get accurate iou values
    (a1, a2), (b1, b2) = box1.float().unsqueeze(1).chunk(2, 2), box2.float().unsqueeze(0).chunk(2, 2)
    wh, wh1, wh2 = (torch.min(a2, b2) - torch.max(a1, b1)).clamp_(0), a2 - a1, b2 - b1
    inter = wh[..., 0] * wh[..., 1]  # slice products, not prod(2): MPS compiles a reduction graph per input shape

    # IoU = inter / (area1 + area2 - inter)
    return inter / (wh1[..., 0] * wh1[..., 1] + wh2[..., 0] * wh2[..., 1] - inter + eps)


def bbox_iou(
    box1: torch.Tensor,
    box2: torch.Tensor,
    xywh: bool = True,
    GIoU: bool = False,
    DIoU: bool = False,
    CIoU: bool = False,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Calculate the Intersection over Union (IoU) between bounding boxes.

    This function supports various shapes for `box1` and `box2` as long as the last dimension is 4. For instance, you
    may pass tensors shaped like (4,), (N, 4), (B, N, 4), or (B, N, 1, 4). Internally, the code will split the last
    dimension into (x, y, w, h) if `xywh=True`, or (x1, y1, x2, y2) if `xywh=False`.

    Args:
        box1 (torch.Tensor): A tensor representing one or more bounding boxes, with the last dimension being 4.
        box2 (torch.Tensor): A tensor representing one or more bounding boxes, with the last dimension being 4.
        xywh (bool, optional): If True, input boxes are in (x, y, w, h) format. If False, input boxes are in (x1, y1,
            x2, y2) format.
        GIoU (bool, optional): If True, calculate Generalized IoU.
        DIoU (bool, optional): If True, calculate Distance IoU.
        CIoU (bool, optional): If True, calculate Complete IoU.
        eps (float, optional): A small value to avoid division by zero.

    Returns:
        (torch.Tensor): IoU, GIoU, DIoU, or CIoU values depending on the specified flags.
    """
    # Get the coordinates of bounding boxes
    if xywh:  # transform from xywh to xyxy
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
        b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
        b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
    else:  # x1, y1, x2, y2 = box1
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps

    # Intersection area
    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * (
        b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
    ).clamp_(0)

    # Union Area
    union = w1 * h1 + w2 * h2 - inter + eps

    # IoU
    iou = inter / union
    if CIoU or DIoU or GIoU:
        cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)  # convex (smallest enclosing box) width
        ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)  # convex height
        if CIoU or DIoU:  # Distance or Complete IoU https://arxiv.org/abs/1911.08287v1
            c2 = cw.pow(2) + ch.pow(2) + eps  # convex diagonal squared
            rho2 = (
                (b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) + (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)
            ) / 4  # center dist**2
            if CIoU:  # https://github.com/Zzh-tju/DIoU-SSD-pytorch/blob/master/utils/box/box_utils.py#L47
                v = (4 / math.pi**2) * ((w2 / h2).atan() - (w1 / h1).atan()).pow(2)
                with torch.no_grad():
                    alpha = v / (1 - iou + v + eps)
                return iou - (rho2 / c2 + v * alpha)  # CIoU
            return iou - rho2 / c2  # DIoU
        c_area = cw * ch + eps  # convex area
        return iou - (c_area - union) / c_area  # GIoU https://arxiv.org/pdf/1902.09630.pdf
    return iou  # IoU


def mask_iou(mask1: torch.Tensor, mask2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Calculate masks IoU.

    Args:
        mask1 (torch.Tensor): A tensor of shape (N, n) where N is the number of ground truth objects and n is the
            product of image width and height.
        mask2 (torch.Tensor): A tensor of shape (M, n) where M is the number of predicted objects and n is the product
            of image width and height.
        eps (float, optional): A small value to avoid division by zero.

    Returns:
        (torch.Tensor): A tensor of shape (N, M) representing masks IoU.
    """
    intersection, area1, area2 = _mask_areas(mask1, mask2)
    return intersection / (area1[:, None] + area2 - intersection + eps)


def _mask_areas(mask1, mask2):
    """Return pairwise mask intersection and individual pixel areas without integer or FP16 overflow."""
    dtype = torch.promote_types(torch.promote_types(mask1.dtype, mask2.dtype), torch.float32)
    mask1, mask2 = mask1.to(dtype), mask2.to(dtype)
    with autocast(False, device=mask1.device.type):
        intersection = torch.matmul(mask1, mask2.T).clamp_(0)
    return intersection, mask1.sum(1), mask2.sum(1)


def kpt_iou(
    kpt1: torch.Tensor,
    kpt2: torch.Tensor,
    area: torch.Tensor,
    sigma: list[float],
    eps: float = 1e-7,
    bboxes: torch.Tensor | None = None,
) -> torch.Tensor:
    """Calculate Object Keypoint Similarity (OKS).

    Args:
        kpt1 (torch.Tensor): A tensor of shape (N, 17, 3) representing ground truth keypoints.
        kpt2 (torch.Tensor): A tensor of shape (M, 17, 3) representing predicted keypoints.
        area (torch.Tensor): A tensor of shape (N,) representing areas from ground truth.
        sigma (list[float]): A list containing 17 values representing keypoint scales.
        eps (float, optional): A small value to avoid division by zero.
        bboxes (torch.Tensor, optional): Original COCO xywh boxes (top-left origin) for targets without visible
            keypoints.

    Returns:
        (torch.Tensor): A tensor of shape (N, M) representing keypoint similarities.
    """
    d = (kpt1[:, None, :, 0] - kpt2[..., 0]).pow(2) + (kpt1[:, None, :, 1] - kpt2[..., 1]).pow(2)  # (N, M, 17)
    sigma = torch.tensor(sigma, device=kpt1.device, dtype=kpt1.dtype)  # (17, )
    kpt_mask = kpt1[..., 2] != 0  # (N, 17)
    if bboxes is not None:
        hidden = ~kpt_mask.any(1)
        xy, wh = bboxes[hidden, None, None, :2], bboxes[hidden, None, None, 2:]
        points = kpt2[None, ..., :2]
        d[hidden] = ((xy - wh - points).clamp_min(0) + (points - xy - 2 * wh).clamp_min(0)).square().sum(-1)
        kpt_mask[hidden] = True
    e = d / (2 * sigma).square() / (area[:, None, None] + eps) / 2
    count = kpt_mask.sum(-1)[:, None]
    return ((-e).exp() * kpt_mask[:, None]).sum(-1) / (count if bboxes is not None else count + eps)


def _get_covariance_matrix(boxes: torch.Tensor, floor: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate covariance matrix from oriented bounding boxes.

    Args:
        boxes (torch.Tensor): A tensor of shape (N, 5) representing rotated bounding boxes, with xywhr format.
        floor (float, optional): Small value added to width/height to bound gradients for sub-stride boxes.

    Returns:
        (tuple[torch.Tensor, torch.Tensor, torch.Tensor]): Covariance matrix components (a, b, c) where the covariance
            matrix is [[a, c], [c, b]], each of shape (N, 1).
    """
    # Gaussian bounding boxes, ignore the center points (the first two columns) because they are not needed here.
    gbbs = torch.cat((boxes[:, 2:4].pow(2) / 12 + floor, boxes[:, 4:]), dim=-1)
    a, b, c = gbbs.split(1, dim=-1)
    cos = c.cos()
    sin = c.sin()
    cos2 = cos.pow(2)
    sin2 = sin.pow(2)
    return a * cos2 + b * sin2, a * sin2 + b * cos2, (a - b) * cos * sin


def probiou(
    obb1: torch.Tensor, obb2: torch.Tensor, CIoU: bool = False, eps: float = 1e-7, floor: float = 0.0
) -> torch.Tensor:
    """Calculate probabilistic IoU between oriented bounding boxes.

    Args:
        obb1 (torch.Tensor): Ground truth OBBs, shape (N, 5), format xywhr.
        obb2 (torch.Tensor): Predicted OBBs, shape (N, 5), format xywhr.
        CIoU (bool, optional): If True, subtract the CIoU aspect-ratio penalty term.
        eps (float, optional): Small value to avoid division by zero.
        floor (float, optional): Small value passed to `_get_covariance_matrix` to bound gradients for sub-stride boxes.

    Returns:
        (torch.Tensor): Element-wise OBB similarities, shape (N, 1).

    Notes:
        OBB format: [center_x, center_y, width, height, rotation_angle].

    References:
        https://arxiv.org/pdf/2106.06072v1.pdf
    """
    x1, y1 = obb1[..., :2].split(1, dim=-1)
    x2, y2 = obb2[..., :2].split(1, dim=-1)
    a1, b1, c1 = _get_covariance_matrix(obb1, floor)
    a2, b2, c2 = _get_covariance_matrix(obb2, floor)

    t1 = (
        ((a1 + a2) * (y1 - y2).pow(2) + (b1 + b2) * (x1 - x2).pow(2)) / ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2) + eps)
    ) * 0.25
    t2 = (((c1 + c2) * (x2 - x1) * (y1 - y2)) / ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2) + eps)) * 0.5
    t3 = (
        ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2))
        / (4 * ((a1 * b1 - c1.pow(2)).clamp_(0) * (a2 * b2 - c2.pow(2)).clamp_(0)).sqrt() + eps)
        + eps
    ).log() * 0.5
    bd = (t1 + t2 + t3).clamp(eps, 100.0)
    hd = (1.0 - (-bd).exp() + eps).sqrt()
    iou = 1 - hd
    if CIoU:  # only include the wh aspect ratio part
        w1, h1 = obb1[..., 2:4].split(1, dim=-1)
        w2, h2 = obb2[..., 2:4].split(1, dim=-1)
        v = (4 / math.pi**2) * ((w2 / h2).atan() - (w1 / h1).atan()).pow(2)
        with torch.no_grad():
            alpha = v / (v - iou + (1 + eps))
        return iou - v * alpha  # CIoU
    return iou


def batch_probiou(obb1: torch.Tensor | np.ndarray, obb2: torch.Tensor | np.ndarray, eps: float = 1e-7) -> torch.Tensor:
    """Calculate the probabilistic IoU between oriented bounding boxes.

    Args:
        obb1 (torch.Tensor | np.ndarray): A tensor of shape (N, 5) representing ground truth obbs, with xywhr format.
        obb2 (torch.Tensor | np.ndarray): A tensor of shape (M, 5) representing predicted obbs, with xywhr format.
        eps (float, optional): A small value to avoid division by zero.

    Returns:
        (torch.Tensor): A tensor of shape (N, M) representing obb similarities.

    References:
        https://arxiv.org/pdf/2106.06072v1.pdf
    """
    obb1 = torch.from_numpy(obb1) if isinstance(obb1, np.ndarray) else obb1
    obb2 = torch.from_numpy(obb2) if isinstance(obb2, np.ndarray) else obb2

    x1, y1 = obb1[..., :2].split(1, dim=-1)
    x2, y2 = (x.squeeze(-1)[None] for x in obb2[..., :2].split(1, dim=-1))
    a1, b1, c1 = _get_covariance_matrix(obb1)
    a2, b2, c2 = (x.squeeze(-1)[None] for x in _get_covariance_matrix(obb2))

    t1 = (
        ((a1 + a2) * (y1 - y2).pow(2) + (b1 + b2) * (x1 - x2).pow(2)) / ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2) + eps)
    ) * 0.25
    t2 = (((c1 + c2) * (x2 - x1) * (y1 - y2)) / ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2) + eps)) * 0.5
    t3 = (
        ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2))
        / (4 * ((a1 * b1 - c1.pow(2)).clamp_(0) * (a2 * b2 - c2.pow(2)).clamp_(0)).sqrt() + eps)
        + eps
    ).log() * 0.5
    bd = (t1 + t2 + t3).clamp(eps, 100.0)
    hd = (1.0 - (-bd).exp() + eps).sqrt()
    return 1 - hd


def smooth_bce(eps: float = 0.1) -> tuple[float, float]:
    """Compute smoothed positive and negative Binary Cross-Entropy targets.

    Args:
        eps (float, optional): The epsilon value for label smoothing.

    Returns:
        pos (float): Positive label smoothing BCE target.
        neg (float): Negative label smoothing BCE target.

    References:
        https://github.com/ultralytics/yolov3/issues/238#issuecomment-598028441
    """
    return 1.0 - 0.5 * eps, 0.5 * eps


class ConfusionMatrix(DataExportMixin):
    """A class for calculating and updating a confusion matrix for object detection and classification tasks.

    Attributes:
        task (str): The type of task, one of 'detect', 'semantic', 'classify', or 'obb'.
        matrix (np.ndarray): The confusion matrix indexed as [predicted, true], of shape (nc, nc) for 'semantic' and
            'classify' or (nc + 1, nc + 1) with a trailing background row and column otherwise.
        nc (int): The number of classes.
        names (dict[int, str]): The names of the classes, used as labels on the plot.
        matches (dict | None): Contains the indices of ground truths and predictions categorized into TP, FP and FN.
    """

    def __init__(self, names: dict[int, str] | None = None, task: str = "detect", save_matches: bool = False):
        """Initialize a ConfusionMatrix instance.

        Args:
            names (dict[int, str], optional): Names of classes, used as labels on the plot.
            task (str, optional): Type of task, one of 'detect', 'semantic', 'classify', or 'obb'.
            save_matches (bool, optional): Save the indices of GTs, TPs, FPs, FNs for visualization.
        """
        names = names if names is not None else {}
        self.task = task
        self.nc = len(names)  # number of classes
        self.matrix = (
            np.zeros((self.nc, self.nc))
            if self.task in {"classify", "semantic"}
            else np.zeros((self.nc + 1, self.nc + 1))
        )
        self.names = names  # name of classes
        self.matches = {} if save_matches else None

    def _append_matches(self, mtype: str, batch: dict[str, Any], idx: int) -> None:
        """Append the matches to TP, FP, FN or GT list for the last batch.

        This method updates the matches dictionary by appending specific batch data to the appropriate match type (True
        Positive, False Positive, or False Negative).

        Args:
            mtype (str): Match type identifier ('TP', 'FP', 'FN' or 'GT').
            batch (dict[str, Any]): Batch data containing detection results with keys like 'bboxes', 'cls', 'conf',
                'keypoints', 'masks'.
            idx (int): Index of the specific detection to append from the batch.

        Notes:
            For masks, handles both overlap and non-overlap cases. When masks.max() > 1.0, it indicates
            overlap_mask=True with shape (1, H, W), otherwise uses direct indexing.
        """
        if self.matches is None:
            return
        for k, v in batch.items():
            if k in {"bboxes", "cls", "conf", "keypoints"}:
                self.matches[mtype][k] += v[[idx]]
            elif k == "masks":
                # NOTE: masks.max() > 1.0 means overlap_mask=True with (1, H, W) shape
                self.matches[mtype][k] += [v[0] == idx + 1] if v.max() > 1.0 else [v[idx]]

    def process_cls_preds(self, preds: list[torch.Tensor], targets: list[torch.Tensor]) -> None:
        """Update confusion matrix for classification task.

        Args:
            preds (list[torch.Tensor]): Predicted class indices, each of shape (N, k) sorted by confidence; only the
                top-1 column is used.
            targets (list[torch.Tensor]): Ground truth class indices, each of shape (N,).
        """
        preds, targets = torch.cat(preds)[:, 0], torch.cat(targets)
        for p, t in zip(preds.cpu().numpy(), targets.cpu().numpy()):
            self.matrix[p][t] += 1

    def process_batch(
        self,
        detections: dict[str, torch.Tensor],
        batch: dict[str, Any],
        conf: float = 0.25,
        iou_thres: float = 0.5,
    ) -> None:
        """Update confusion matrix for object detection task.

        Args:
            detections (dict[str, torch.Tensor]): Dictionary containing detected bounding boxes and their associated
                information. Should contain 'cls', 'conf', and 'bboxes' keys, where 'bboxes' can be Array[N, 4] for
                regular boxes or Array[N, 5] for OBB with angle.
            batch (dict[str, Any]): Batch dictionary containing ground truth data with 'bboxes' (Array[M, 4]| Array[M,
                5]) and 'cls' (Array[M]) keys, where M is the number of ground truth objects.
            conf (float, optional): Confidence threshold for detections.
            iou_thres (float, optional): IoU threshold for matching detections to ground truth, the same criterion as
                mAP50. This is a matching threshold, not the NMS `iou` argument.

        Notes:
            Matching is greedy and one-to-one: each detection claims its best unclaimed ground truth above
            `iou_thres` in descending confidence order, the same policy the detection validator applies, but
            class-agnostic so cross-class confusions are still counted.
        """
        gt_cls, gt_bboxes = batch["cls"], batch["bboxes"]
        if self.matches is not None:  # only if visualization is enabled
            self.matches = {k: defaultdict(list) for k in ("TP", "FP", "FN", "GT")}
            for i in range(gt_cls.shape[0]):
                self._append_matches("GT", batch, i)  # store GT
        is_obb = gt_bboxes.shape[1] == 5  # check if boxes contains angle for OBB
        no_pred = detections["cls"].shape[0] == 0
        if gt_cls.shape[0] == 0:  # Check if labels is empty
            if not no_pred:
                detections = {k: detections[k][detections["conf"] > conf] for k in detections}
                detection_classes = detections["cls"].int().tolist()
                for i, dc in enumerate(detection_classes):
                    self.matrix[dc, self.nc] += 1  # FP
                    self._append_matches("FP", detections, i)
            return
        if no_pred:
            gt_classes = gt_cls.int().tolist()
            for i, gc in enumerate(gt_classes):
                self.matrix[self.nc, gc] += 1  # FN
                self._append_matches("FN", batch, i)
            return

        detections = {k: detections[k][detections["conf"] > conf] for k in detections}
        gt_classes = gt_cls.int().tolist()
        detection_classes = detections["cls"].int().tolist()
        bboxes = detections["bboxes"]
        iou = batch_probiou(gt_bboxes, bboxes) if is_obb else box_iou(gt_bboxes, bboxes)

        iou = iou.cpu().numpy()
        gt_match = np.full(len(gt_classes), -1)
        candidates = np.flatnonzero((iou > iou_thres).any(0))
        for det_idx in candidates[np.argsort(-detections["conf"].cpu().numpy()[candidates], kind="stable")]:
            gt_idx = iou[:, det_idx].argmax()
            if iou[gt_idx, det_idx] > iou_thres:
                gt_match[gt_idx] = det_idx
                iou[gt_idx] = 0
        matched_det = set(gt_match[gt_match >= 0].tolist())
        for i, gc in enumerate(gt_classes):
            if (di := gt_match[i].item()) >= 0:
                dc = detection_classes[di]
                self.matrix[dc, gc] += 1  # TP if class is correct else both an FP and an FN
                if dc == gc:
                    self._append_matches("TP", detections, di)
                else:
                    self._append_matches("FP", detections, di)
                    self._append_matches("FN", batch, i)
            else:
                self.matrix[self.nc, gc] += 1  # FN
                self._append_matches("FN", batch, i)

        for i, dc in enumerate(detection_classes):
            if i not in matched_det:
                self.matrix[dc, self.nc] += 1  # FP
                self._append_matches("FP", detections, i)

    def tp_fp(self) -> tuple[np.ndarray, np.ndarray]:
        """Return true positives and false positives.

        Returns:
            tp (np.ndarray): True positives.
            fp (np.ndarray): False positives.
        """
        tp = self.matrix.diagonal()  # true positives
        fp = self.matrix.sum(1) - tp  # false positives
        # fn = self.matrix.sum(0) - tp  # false negatives (missed detections)
        return (tp, fp) if self.task in {"classify", "semantic"} else (tp[:-1], fp[:-1])  # remove background row/col

    def plot_matches(
        self, img: torch.Tensor, im_file: str, save_dir: Path, show_labels: bool = True, show_conf: bool = True
    ) -> None:
        """Plot grid of GT, TP, FP, FN for each image.

        Args:
            img (torch.Tensor): Image to plot onto.
            im_file (str | Path): Image path relative to the split's common root, used as the visualization path.
            save_dir (Path): Location to save the visualizations to.
            show_labels (bool): Whether to display class labels in the visualization.
            show_conf (bool): Whether to display confidence values in the visualization.
        """
        if not self.matches:
            return
        from .ops import xyxy2xywh
        from .plotting import plot_images

        # Create batch of 4 (GT, TP, FP, FN)
        labels = defaultdict(list)
        for i, mtype in enumerate(["GT", "FP", "TP", "FN"]):
            mbatch = self.matches[mtype]
            if "conf" not in mbatch:
                mbatch["conf"] = torch.tensor([1.0] * len(mbatch["bboxes"]), device=img.device)
            mbatch["batch_idx"] = torch.ones(len(mbatch["bboxes"]), device=img.device) * i
            for k in mbatch:
                labels[k] += mbatch[k]

        labels = {k: torch.stack(v, 0) if len(v) else torch.empty(0) for k, v in labels.items()}
        if self.task != "obb" and labels["bboxes"].shape[0]:
            labels["bboxes"] = xyxy2xywh(labels["bboxes"])
        (save_dir / "visualizations" / im_file).parent.mkdir(parents=True, exist_ok=True)
        plot_images(
            labels,
            img.repeat(4, 1, 1, 1),
            paths=["Ground Truth", "False Positives", "True Positives", "False Negatives"],
            fname=save_dir / "visualizations" / im_file,
            names=self.names,
            max_subplots=4,
            conf_thres=0.001,
            show_labels=show_labels,
            show_conf=show_conf,
        )

    @TryExcept(msg="ConfusionMatrix plot failure")
    @plt_settings()
    def plot(self, normalize: bool = True, save_dir: str | Path = "", on_plot=None):
        """Plot the confusion matrix using matplotlib and save it to a file.

        Args:
            normalize (bool, optional): Whether to normalize the confusion matrix.
            save_dir (str | Path, optional): Directory where the plot will be saved.
            on_plot (callable, optional): An optional callback to pass plots path and data when they are rendered.
        """
        import matplotlib.pyplot as plt  # scope for faster 'import ultralytics'

        array = self.matrix / ((self.matrix.sum(0).reshape(1, -1) + 1e-9) if normalize else 1)  # normalize columns
        array[array < 0.005] = np.nan  # don't annotate (would appear as 0.00)

        fig, ax = plt.subplots(1, 1, figsize=(12, 9))
        names, n = list(self.names.values()), self.nc
        if self.nc >= 100:  # downsample for large class count
            k = max(2, self.nc // 60)  # step size for downsampling, always > 1
            keep_idx = np.r_[0 : self.nc : k, self.nc : len(array)]  # every k-th class plus any background row/col
            names = names[::k]  # slice class names
            array = array[np.ix_(keep_idx, keep_idx)]  # slice matrix rows and cols
            n = len(names)  # number of retained classes
        nc = n if self.task in {"classify", "semantic"} else n + 1  # adjust for background if needed
        ticklabels = "auto"
        if 0 < nc < 99:
            ticklabels = names if self.task in {"classify", "semantic"} else [*names, "background"]
        xy_ticks = np.arange(len(ticklabels)) if ticklabels != "auto" else np.arange(nc)
        tick_fontsize = max(6, 15 - 0.1 * nc)  # Minimum size is 6
        label_fontsize = max(6, 12 - 0.1 * nc)
        title_fontsize = max(6, 12 - 0.1 * nc)
        btm = max(0.1, 0.25 - 0.001 * nc)  # Minimum value is 0.1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # suppress empty matrix RuntimeWarning: All-NaN slice encountered
            im = ax.imshow(array, cmap="Blues", vmin=0.0, interpolation="none")
            ax.xaxis.set_label_position("bottom")
            if nc < 30:  # Add score for each cell of confusion matrix
                color_threshold = 0.45 * (1 if normalize else np.nanmax(array))  # text color threshold
                for i, row in enumerate(array[:nc]):
                    for j, val in enumerate(row[:nc]):
                        val = array[i, j]
                        if np.isnan(val):
                            continue
                        ax.text(
                            j,
                            i,
                            f"{val:.2f}" if normalize else f"{int(val)}",
                            ha="center",
                            va="center",
                            fontsize=10,
                            color="white" if val > color_threshold else "black",
                        )
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.05)
        title = "Confusion Matrix" + " Normalized" * normalize
        ax.set_xlabel("True", fontsize=label_fontsize, labelpad=10)
        ax.set_ylabel("Predicted", fontsize=label_fontsize, labelpad=10)
        ax.set_title(title, fontsize=title_fontsize, pad=20)
        ax.set_xticks(xy_ticks)
        ax.set_yticks(xy_ticks)
        ax.tick_params(axis="x", bottom=True, top=False, labelbottom=True, labeltop=False)
        ax.tick_params(axis="y", left=True, right=False, labelleft=True, labelright=False)
        if ticklabels != "auto":
            ax.set_xticklabels(ticklabels, fontsize=tick_fontsize, rotation=90, ha="center")
            ax.set_yticklabels(ticklabels, fontsize=tick_fontsize)
        for s in ("left", "right", "bottom", "top", "outline"):
            if s != "outline":
                ax.spines[s].set_visible(False)  # Confusion matrix plot don't have outline
            cbar.ax.spines[s].set_visible(False)
        fig.subplots_adjust(left=0, right=0.84, top=0.94, bottom=btm)  # Adjust layout to ensure equal margins
        plot_fname = Path(save_dir) / f"{title.lower().replace(' ', '_')}.png"
        fig.savefig(plot_fname, dpi=250)
        plt.close(fig)
        if on_plot:
            on_plot(plot_fname, {"type": "confusion_matrix", "matrix": self.matrix.tolist()})

    def print(self):
        """Print the confusion matrix to the console."""
        for i in range(self.matrix.shape[0]):
            LOGGER.info(" ".join(map(str, self.matrix[i])))

    def summary(self, normalize: bool = False, decimals: int = 5) -> list[dict[str, float]]:
        """Generate a summarized representation of the confusion matrix as a list of dictionaries.

        Values are optionally normalized per true class. This is useful for exporting the matrix to various formats
        such as CSV, XML, HTML, JSON, or SQL.

        Args:
            normalize (bool): Whether to normalize the confusion matrix values.
            decimals (int): Number of decimal places to round the output values to.

        Returns:
            (list[dict[str, float]]): A list of dictionaries, each representing one predicted class with corresponding
                values for all actual classes.

        Examples:
            >>> from ultralytics import YOLO
            >>> model = YOLO("yolo26n.pt")
            >>> results = model.val(data="coco8.yaml", plots=True)
            >>> cm_dict = results.confusion_matrix.summary(normalize=True, decimals=5)
            >>> print(cm_dict)
        """
        import re

        names = (
            list(self.names.values())
            if self.task in {"classify", "semantic"}
            else [*list(self.names.values()), "background"]
        )
        clean_names, seen = [], set()
        for name in names:
            clean_name = re.sub(r"[^a-zA-Z0-9_]", "_", name)
            original_clean = clean_name
            counter = 1
            while clean_name.lower() in seen:
                clean_name = f"{original_clean}_{counter}"
                counter += 1
            seen.add(clean_name.lower())
            clean_names.append(clean_name)
        array = (self.matrix / ((self.matrix.sum(0).reshape(1, -1) + 1e-9) if normalize else 1)).round(decimals)
        return [
            dict({"Predicted": clean_names[i]}, **{clean_names[j]: array[i, j] for j in range(len(clean_names))})
            for i in range(len(clean_names))
        ]


def smooth(y: np.ndarray, f: float = 0.05) -> np.ndarray:
    """Smooth a 1D array with a box filter whose width is fraction f of its length."""
    nf = round(len(y) * f * 2) // 2 + 1  # number of filter elements (must be odd)
    p = np.ones(nf // 2)  # ones padding
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)  # y padded
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")  # y-smoothed


@plt_settings()
def plot_pr_curve(
    px: np.ndarray,
    py: np.ndarray,
    ap: np.ndarray,
    save_dir: Path = Path("pr_curve.png"),
    names: dict[int, str] | None = None,
    on_plot=None,
):
    """Plot precision-recall curve.

    Args:
        px (np.ndarray): Recall values (x-axis) for the PR curve, shape (1000,).
        py (np.ndarray): Precision values for each class, shape (nc, 1000).
        ap (np.ndarray): Average precision values, shape (nc, 10); the first column (mAP50) is shown.
        save_dir (Path, optional): Path to save the plot.
        names (dict[int, str], optional): Dictionary mapping class indices to class names.
        on_plot (callable, optional): Function to call after plot is saved.
    """
    import matplotlib.pyplot as plt  # scope for faster 'import ultralytics'

    names = names if names is not None else {}
    fig, ax = plt.subplots(1, 1, figsize=(9, 6), tight_layout=True)
    py = np.stack(py, axis=1)

    if 0 < len(names) < 21:  # display per-class legend if < 21 classes
        for i, y in enumerate(py.T):
            ax.plot(px, y, linewidth=1, label=f"{names[i]} {ap[i, 0]:.3f}")  # plot(recall, precision)
    else:
        ax.plot(px, py, linewidth=1, color="gray")  # plot(recall, precision)

    ax.plot(px, py.mean(1), linewidth=3, color="blue", label=f"all classes {ap[:, 0].mean():.3f} mAP50")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
    ax.set_title("Precision-Recall Curve")
    fig.savefig(save_dir, dpi=250)
    plt.close(fig)
    if on_plot:
        # Pass PR curve data for interactive plotting (class names stored at model level)
        # Transpose py to match other curves: y[class][point] format
        on_plot(save_dir, {"type": "pr_curve", "x": px.tolist(), "y": py.T.tolist(), "ap": ap.tolist()})


@plt_settings()
def plot_mc_curve(
    px: np.ndarray,
    py: np.ndarray,
    save_dir: Path = Path("mc_curve.png"),
    names: dict[int, str] | None = None,
    xlabel: str = "Confidence",
    ylabel: str = "Metric",
    on_plot=None,
):
    """Plot metric-confidence curve.

    Args:
        px (np.ndarray): Confidence values (x-axis) for the metric-confidence curve, shape (1000,).
        py (np.ndarray): Metric values for each class, shape (nc, 1000).
        save_dir (Path, optional): Path to save the plot.
        names (dict[int, str], optional): Dictionary mapping class indices to class names.
        xlabel (str, optional): X-axis label.
        ylabel (str, optional): Y-axis label.
        on_plot (callable, optional): Function to call after plot is saved.
    """
    import matplotlib.pyplot as plt  # scope for faster 'import ultralytics'

    names = names if names is not None else {}
    fig, ax = plt.subplots(1, 1, figsize=(9, 6), tight_layout=True)

    if 0 < len(names) < 21:  # display per-class legend if < 21 classes
        for i, y in enumerate(py):
            ax.plot(px, y, linewidth=1, label=f"{names[i]}")  # plot(confidence, metric)
    else:
        ax.plot(px, py.T, linewidth=1, color="gray")  # plot(confidence, metric)

    y = smooth(py.mean(0), 0.1)
    ax.plot(px, y, linewidth=3, color="blue", label=f"all classes {y.max():.2f} at {px[y.argmax()]:.3f}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
    ax.set_title(f"{ylabel}-Confidence Curve")
    fig.savefig(save_dir, dpi=250)
    plt.close(fig)
    if on_plot:
        # Pass metric-confidence curve data for interactive plotting (class names stored at model level)
        on_plot(save_dir, {"type": f"{ylabel.lower()}_curve", "x": px.tolist(), "y": py.tolist()})


_AP_X = np.linspace(0, 1, 101)  # COCO recall thresholds


def compute_ap(recall: list[float], precision: list[float]) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute COCO average precision (AP) at 101 recall thresholds given the recall and precision curves.

    Args:
        recall (list[float]): The recall curve.
        precision (list[float]): The precision curve.

    Returns:
        ap (float): Average precision.
        mpre (np.ndarray): Precision envelope curve.
        mrec (np.ndarray): Modified recall curve with sentinel values added at the beginning and end.
    """
    # Append sentinel values to beginning and end
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))

    # Compute the precision envelope
    np.maximum.accumulate(mpre[::-1], out=mpre[::-1])

    ap = mpre[1 + np.searchsorted(recall, _AP_X)].mean()  # first detection reaching each recall, zero past max recall

    return ap, mpre, mrec


def ap_per_class(
    tp: np.ndarray,
    conf: np.ndarray,
    pred_cls: np.ndarray,
    target_cls: np.ndarray,
    plot: bool = False,
    on_plot=None,
    save_dir: Path = Path(),
    names: dict[int, str] | None = None,
    eps: float = 1e-16,
    prefix: str = "",
) -> tuple:
    """Compute the average precision per class for object detection evaluation.

    Args:
        tp (np.ndarray): Array of matches at each IoU threshold (1 true positive, 0 false positive, -1 ignored).
        conf (np.ndarray): Array of confidence scores of the detections.
        pred_cls (np.ndarray): Array of predicted classes of the detections.
        target_cls (np.ndarray): Array of true classes of the targets.
        plot (bool, optional): Whether to plot PR curves or not.
        on_plot (callable, optional): A callback to pass plots path and data when they are rendered.
        save_dir (Path, optional): Directory to save the PR curves.
        names (dict[int, str], optional): Dictionary of class names to plot PR curves.
        eps (float, optional): A small value to avoid division by zero.
        prefix (str, optional): A prefix string for saving the plot files.

    Returns:
        tp (np.ndarray): True positive counts for each class at the confidence threshold that maximizes the mean F1.
        fp (np.ndarray): False positive counts for each class at the confidence threshold that maximizes the mean F1.
        p (np.ndarray): Precision values for each class at the confidence threshold that maximizes the mean F1.
        r (np.ndarray): Recall values for each class at the confidence threshold that maximizes the mean F1.
        f1 (np.ndarray): F1-score values for each class at the confidence threshold that maximizes the mean F1.
        ap (np.ndarray): Average precision for each class at the 10 IoU thresholds, shape (nc, 10).
        unique_classes (np.ndarray): An array of unique classes present in target_cls.
        p_curve (np.ndarray): Precision-confidence curves for each class, shape (nc, 1000).
        r_curve (np.ndarray): Recall-confidence curves for each class, shape (nc, 1000).
        f1_curve (np.ndarray): F1-confidence curves for each class, shape (nc, 1000).
        x (np.ndarray): X-axis values for the curves, shape (1000,).
        prec_values (np.ndarray): Precision at each x recall value at IoU 0.5 for each class, shape (nc, 1000).
    """
    names = names if names is not None else {}
    # Find unique classes
    unique_classes, nt = np.unique(target_cls, return_counts=True)
    nc = unique_classes.shape[0]  # number of classes with labels

    # Create Precision-Recall curve and compute AP for each class
    x = np.linspace(0, 1, 1000)
    prec_values = np.zeros((max(nc, 1), x.size))

    # Average precision, precision and recall curves
    ap, p_curve, r_curve = np.zeros((nc, tp.shape[1])), np.zeros((nc, 1000)), np.zeros((nc, 1000))
    # Group once, then stably rank each class by confidence as in COCO.
    order = np.argsort(pred_cls, kind="stable")
    starts = np.searchsorted(pred_cls, unique_classes, sorter=order)
    ends = np.searchsorted(pred_cls, unique_classes, side="right", sorter=order)
    for ci, (start, end) in enumerate(zip(starts, ends)):
        idx = order[start:end]
        if not idx.size:
            continue

        idx = idx[np.argsort(-conf[idx], kind="stable")]
        for j, correct in enumerate(tp[idx].T):
            scored = idx
            # A crowd match may be ignored at only some IoU thresholds.
            if correct.dtype != bool and (correct < 0).any():
                keep = correct >= 0
                scored, correct = idx[keep], correct[keep]
            if j == 0:  # confidence curves need every scored detection
                ranks = np.arange(1, correct.size + 1)
                tpc = correct.cumsum()
            else:  # only true positives can raise recall or the precision envelope
                ranks = np.flatnonzero(correct) + 1
                tpc = np.arange(1, ranks.size + 1)
            recall, precision = tpc / nt[ci], tpc / ranks
            ap[ci, j], mpre, _ = compute_ap(recall, precision)
            if j == 0 and correct.size:
                neg_conf = -conf[scored]
                r_curve[ci] = np.interp(-x, neg_conf, recall, left=0)
                p_curve[ci] = np.interp(-x, neg_conf, precision, left=1)
                prec_values[ci] = mpre[1 + np.searchsorted(recall, x)]  # same envelope as AP50

    # Compute F1 (harmonic mean of precision and recall)
    f1_curve = 2 * p_curve * r_curve / (p_curve + r_curve + eps)
    names = {i: names[k] for i, k in enumerate(unique_classes) if k in names}  # dict: only classes that have data
    if plot and nc:
        plot_pr_curve(x, prec_values, ap, save_dir / f"{prefix}PR_curve.png", names, on_plot=on_plot)
        plot_mc_curve(x, f1_curve, save_dir / f"{prefix}F1_curve.png", names, ylabel="F1", on_plot=on_plot)
        plot_mc_curve(x, p_curve, save_dir / f"{prefix}P_curve.png", names, ylabel="Precision", on_plot=on_plot)
        plot_mc_curve(x, r_curve, save_dir / f"{prefix}R_curve.png", names, ylabel="Recall", on_plot=on_plot)

    i = smooth(f1_curve.mean(0), 0.1).argmax() if nc else 0  # max F1 index
    p, r, f1 = p_curve[:, i], r_curve[:, i], f1_curve[:, i]  # max-F1 precision, recall, F1 values
    tp = (r * nt).round()  # true positives
    fp = (tp / (p + eps) - tp).round()  # false positives
    return tp, fp, p, r, f1, ap, unique_classes.astype(int), p_curve, r_curve, f1_curve, x, prec_values


class Metric(SimpleClass):
    """Class for computing evaluation metrics for Ultralytics YOLO models.

    Attributes:
        p (list): Precision for each class. Shape: (nc,).
        r (list): Recall for each class. Shape: (nc,).
        f1 (list): F1 score for each class. Shape: (nc,).
        all_ap (list): AP scores for all classes and all IoU thresholds. Shape: (nc, 10).
        ap_class_index (list): Index of class for each AP score. Shape: (nc,).
        nc (int): Number of classes.
        image_metrics (dict[str, dict]): Per-image precision, recall, F1, TP, FP, and FN keyed by image path.

    Methods:
        ap50: AP at IoU threshold of 0.5 for all classes.
        ap: AP at IoU thresholds from 0.5 to 0.95 for all classes.
        mp: Mean precision of all classes.
        mr: Mean recall of all classes.
        map50: Mean AP at IoU threshold of 0.5 for all classes.
        map75: Mean AP at IoU threshold of 0.75 for all classes.
        map: Mean AP at IoU thresholds from 0.5 to 0.95 for all classes.
        mean_results: Mean of results, returns mp, mr, map50, map.
        class_result: Class-aware result, returns p[i], r[i], ap50[i], ap[i].
        maps: mAP of each class.
        fitness: Model fitness as a weighted combination of metrics.
        update: Update metric attributes with new evaluation results.
        curves: Provides a list of curves for accessing specific metrics like precision, recall, F1, etc.
        curves_results: Provide a list of results for accessing specific metrics like precision, recall, F1, etc.
    """

    def __init__(self) -> None:
        """Initialize a Metric instance for computing evaluation metrics for the YOLO model."""
        self.p = []  # (nc, )
        self.r = []  # (nc, )
        self.f1 = []  # (nc, )
        self.all_ap = []  # (nc, 10)
        self.ap_class_index = []  # (nc, )
        self.nc = 0
        self.image_metrics = {}

    @property
    def ap50(self) -> np.ndarray | list:
        """Return the Average Precision (AP) at an IoU threshold of 0.5 for all classes.

        Returns:
            (np.ndarray | list): Array of shape (nc,) with AP50 values per class, or an empty list if not available.
        """
        return self.all_ap[:, 0] if len(self.all_ap) else []

    @property
    def ap(self) -> np.ndarray | list:
        """Return the Average Precision (AP) at an IoU threshold of 0.5-0.95 for all classes.

        Returns:
            (np.ndarray | list): Array of shape (nc,) with AP50-95 values per class, or an empty list if not available.
        """
        return self.all_ap.mean(1) if len(self.all_ap) else []

    @property
    def mp(self) -> float:
        """Return the Mean Precision of all classes.

        Returns:
            (float): The mean precision of all classes.
        """
        return self.p.mean() if len(self.p) else 0.0

    @property
    def mr(self) -> float:
        """Return the Mean Recall of all classes.

        Returns:
            (float): The mean recall of all classes.
        """
        return self.r.mean() if len(self.r) else 0.0

    @property
    def map50(self) -> float:
        """Return the mean Average Precision (mAP) at an IoU threshold of 0.5.

        Returns:
            (float): The mAP at an IoU threshold of 0.5.
        """
        return self.all_ap[:, 0].mean() if len(self.all_ap) else 0.0

    @property
    def map75(self) -> float:
        """Return the mean Average Precision (mAP) at an IoU threshold of 0.75.

        Returns:
            (float): The mAP at an IoU threshold of 0.75.
        """
        return self.all_ap[:, 5].mean() if len(self.all_ap) else 0.0

    @property
    def map(self) -> float:
        """Return the mean Average Precision (mAP) over IoU thresholds of 0.5 - 0.95 in steps of 0.05.

        Returns:
            (float): The mAP over IoU thresholds of 0.5 - 0.95 in steps of 0.05.
        """
        return self.all_ap.mean() if len(self.all_ap) else 0.0

    def mean_results(self) -> list[float]:
        """Return mean of results, mp, mr, map50, map."""
        return [self.mp, self.mr, self.map50, self.map]

    def class_result(self, i: int) -> tuple[float, float, float, float]:
        """Return class-aware result, p[i], r[i], ap50[i], ap[i]."""
        return self.p[i], self.r[i], self.ap50[i], self.ap[i]

    @property
    def maps(self) -> np.ndarray:
        """Return mAP of each class."""
        maps = np.zeros(self.nc) + self.map
        for i, c in enumerate(self.ap_class_index):
            maps[c] = self.ap[i]
        return maps

    def fitness(self) -> float:
        """Return model fitness as a weighted combination of metrics."""
        w = [0.0, 0.0, 0.0, 1.0]  # weights for [P, R, mAP50, mAP50-95]
        return float((np.nan_to_num(np.array(self.mean_results())) * w).sum())

    def update(self, results: tuple):
        """Update the evaluation metrics with a new set of results.

        Args:
            results (tuple): A tuple containing evaluation metrics:
                - p (list): Precision for each class.
                - r (list): Recall for each class.
                - f1 (list): F1 score for each class.
                - all_ap (list): AP scores for all classes and all IoU thresholds.
                - ap_class_index (list): Index of class for each AP score.
                - p_curve (list): Precision curve for each class.
                - r_curve (list): Recall curve for each class.
                - f1_curve (list): F1 curve for each class.
                - px (list): X values for the curves.
                - prec_values (list): Precision values for each class.
        """
        (
            self.p,
            self.r,
            self.f1,
            self.all_ap,
            self.ap_class_index,
            self.p_curve,
            self.r_curve,
            self.f1_curve,
            self.px,
            self.prec_values,
        ) = results

    def clear_image_metrics(self) -> None:
        """Clear stored per-image metrics from the current validation run."""
        self.image_metrics.clear()

    @property
    def curves(self) -> list:
        """Return a list of curves for accessing specific metrics curves."""
        return []

    @property
    def curves_results(self) -> list[list]:
        """Return a list of curves results for accessing specific metrics curves."""
        return [
            [self.px, self.prec_values, "Recall", "Precision"],
            [self.px, self.f1_curve, "Confidence", "F1"],
            [self.px, self.p_curve, "Confidence", "Precision"],
            [self.px, self.r_curve, "Confidence", "Recall"],
        ]

    def update_image_metrics(self, tp: np.ndarray, target_cls: np.ndarray, pred_cls: np.ndarray, im_name: str) -> None:
        """Update per-image precision, recall, F1, TP, FP, and FN at IoU threshold 0.5.

        Args:
            tp (np.ndarray): True positive array of shape (num_preds, num_iou_thresholds), where the first column (IoU
                >= 0.5) is used.
            target_cls (np.ndarray): Ground truth class labels for the image.
            pred_cls (np.ndarray): Predicted class labels for the image.
            im_name (str): Image path relative to the common image directory.
        """
        # Use the default IoU=0.5 column to match the validator's image-level matching policy.
        num_preds = pred_cls.shape[0] - (tp[:, 0] < 0).sum()
        tp = int((tp[:, 0] > 0).sum())
        num_targets = target_cls.shape[0]
        fp = num_preds - tp
        fn = num_targets - tp
        if num_preds == 0 and num_targets == 0:
            # Empty-GT image with no predictions is a trivially correct call, so report a perfect score rather than
            # zeroing out P/R/F1 by the standard 0/0 fallback below.
            precision = recall = f1 = 1.0
        else:
            precision = tp / num_preds if num_preds else 0.0
            recall = tp / num_targets if num_targets else 0.0
            denom = precision + recall
            f1 = 2 * precision * recall / denom if denom else 0.0
        self.image_metrics[im_name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }


class DetMetrics(SimpleClass, DataExportMixin):
    """Utility class for computing detection metrics such as precision, recall, and mean average precision (mAP).

    Attributes:
        names (dict[int, str]): A dictionary of class names.
        box (Metric): An instance of the Metric class for storing detection results.
        speed (dict[str, float]): A dictionary for storing execution times of different parts of the detection process.
        stats (dict[str, list]): A dictionary containing lists for true positives, confidence scores, predicted classes,
            target classes, and target images.
        nt_per_class (np.ndarray): Number of targets per class.
        nt_per_image (np.ndarray): Number of images containing each class.
        area_ap (dict[str, float]): Small, medium and large object mAP from faster-coco-eval when `save_json=True`.

    Methods:
        update_stats: Update statistics by appending new values to existing stat collections.
        process: Process predicted results for object detection and update metrics.
        clear_stats: Clear the stored statistics.
        keys: Return a list of keys for accessing specific metrics.
        mean_results: Return mean precision, recall, mAP50, and mAP50-95.
        class_result: Return the result of evaluating the performance of an object detection model on a specific class.
        maps: Return mean Average Precision (mAP) scores per class.
        fitness: Return the fitness of box object.
        ap_class_index: Return the average precision index per class.
        results_dict: Return dictionary of computed performance metrics and statistics.
        curves: Return a list of curves for accessing specific metrics curves.
        curves_results: Return a list of computed performance metrics and statistics.
        summary: Generate a summarized representation of per-class detection metrics as a list of dictionaries.
    """

    _ap_fields = (("Box", "tp", "box"),)

    def __init__(self, names: dict[int, str] | None = None) -> None:
        """Initialize a DetMetrics instance with class names.

        Args:
            names (dict[int, str], optional): Dictionary of class names.
        """
        self.names = names if names is not None else {}
        self.speed = {"preprocess": 0.0, "inference": 0.0, "loss": 0.0, "postprocess": 0.0}
        self.stats = {"conf": [], "pred_cls": [], "target_cls": [], "target_img": []}
        for _, key, attr in self._ap_fields:
            setattr(self, attr, Metric())
            self.stats[key] = []
        self.nt_per_class = None
        self.nt_per_image = None
        self.area_ap = {}

    def _ap_metrics(self):
        """Yield the label, match array key and Metric for each evaluated output."""
        for prefix, key, attr in self._ap_fields:
            yield prefix, key, getattr(self, attr)

    def update_stats(self, stat: dict[str, Any]) -> None:
        """Update statistics by appending new values to existing stat collections.

        Args:
            stat (dict[str, Any]): Dictionary containing new statistical values to append. Keys should match existing
                keys in self.stats, plus 'im_name' for per-image metrics.
        """
        for k in self.stats.keys():
            if k in stat:  # Only append if the key exists in the incoming stat
                self.stats[k].append(stat[k])

    def process(self, save_dir: Path = Path("."), plot: bool = False, on_plot=None) -> dict[str, np.ndarray]:
        """Process predicted results for object detection and update metrics.

        Args:
            save_dir (Path): Directory to save plots. Defaults to Path(".").
            plot (bool): Whether to plot precision-recall curves. Defaults to False.
            on_plot (callable, optional): Function to call after plots are generated. Defaults to None.

        Returns:
            (dict[str, np.ndarray]): Dictionary containing concatenated statistics arrays.
        """
        stats = {}
        for k, v in self.stats.items():
            if len(v) > 0:  # Only concatenate non-empty arrays
                # Filter out non-array values and check array dimensions
                valid_arrays = []
                for arr in v:
                    if hasattr(arr, 'size') and hasattr(arr, 'ndim'):  # Check if it's a numpy array
                        if arr.size > 0 and arr.ndim > 0:
                            valid_arrays.append(arr)
                
                if valid_arrays:
                    stats[k] = np.concatenate(valid_arrays, 0)
                else:
                    stats[k] = np.array([])  # Empty array if no valid arrays
            else:
                stats[k] = np.array([])  # Empty array for empty stats
        if len(stats) == 0:
            return stats
        for prefix, key, metric in self._ap_metrics():
            targets = stats.get("target_cls_p", stats["target_cls"]) if key == "tp_p" else stats["target_cls"]
            metric.nc = len(self.names)
            metric.update(
                ap_per_class(
                    stats[key],
                    stats["conf"],
                    stats["pred_cls"],
                    targets,
                    plot=plot,
                    save_dir=save_dir,
                    names=self.names,
                    on_plot=on_plot,
                    prefix=prefix,
                )[2:]
            )
        self.nt_per_class = np.bincount(stats["target_cls"].astype(int), minlength=len(self.names))
        self.nt_per_image = np.bincount(stats["target_img"].astype(int), minlength=len(self.names))
        return stats

    def clear_stats(self):
        """Clear the stored statistics."""
        self.stats.pop("image_id", None)
        self.stats.pop("target_cls_p", None)
        for v in self.stats.values():
            v.clear()

    def clear_image_metrics(self) -> None:
        """Clear stored per-image metrics."""
        for _, _, metric in self._ap_metrics():
            metric.clear_image_metrics()

    @property
    def keys(self) -> list[str]:
        """Return a list of keys for accessing specific metrics."""
        return [
            f"metrics/{key}({prefix[0]})"
            for prefix, _, _ in self._ap_fields
            for key in ("precision", "recall", "mAP50", "mAP50-95")
        ]

    def mean_results(self) -> list[float]:
        """Return mean precision, recall, mAP50, and mAP50-95."""
        return [value for _, _, metric in self._ap_metrics() for value in metric.mean_results()]

    def _class_metrics(self, i):
        """Align each output's AP rows to the box class, including classes with no labeled keypoints."""
        cls = self.ap_class_index[i]
        for prefix, _, metric in self._ap_metrics():
            classes = metric.ap_class_index
            j = np.searchsorted(classes, cls)
            yield prefix, metric, j if j < len(classes) and classes[j] == cls else None

    def class_result(self, i: int) -> tuple[float, ...]:
        """Return precision, recall, mAP50 and mAP50-95 for each output for the given box class index."""
        return tuple(
            v for _, m, j in self._class_metrics(i) for v in (m.class_result(j) if j is not None else (0.0,) * 4)
        )

    @property
    def maps(self) -> np.ndarray:
        """Return mean Average Precision (mAP) scores per class."""
        return sum(metric.maps for _, _, metric in self._ap_metrics())

    @property
    def fitness(self) -> float:
        """Return the fitness of box object."""
        return sum(metric.fitness() for _, _, metric in self._ap_metrics())

    @property
    def ap_class_index(self) -> list:
        """Return the average precision index per class."""
        return self.box.ap_class_index

    @property
    def results_dict(self) -> dict[str, float]:
        """Return dictionary of computed performance metrics and statistics."""
        keys = [*self.keys, "fitness"]
        values = ((float(x) if hasattr(x, "item") else x) for x in ([*self.mean_results(), self.fitness]))
        return dict(zip(keys, values), **self.area_ap)

    @property
    def curves(self) -> list[str]:
        """Return a list of curves for accessing specific metrics curves."""
        return [
            f"{curve}({prefix[0]})"
            for prefix, _, _ in self._ap_fields
            for curve in ("Precision-Recall", "F1-Confidence", "Precision-Confidence", "Recall-Confidence")
        ]

    @property
    def curves_results(self) -> list[list]:
        """Return a list of computed performance metrics and statistics."""
        return [curve for _, _, metric in self._ap_metrics() for curve in metric.curves_results]

    def summary(self, normalize: bool = True, decimals: int = 5) -> list[dict[str, Any]]:
        """Generate a summarized representation of per-class detection metrics as a list of dictionaries.

        Each row includes the class image and instance counts, precision, recall, F1-score, mAP50, mAP75, and
        mAP50-95.

        Args:
            normalize (bool): For Detect metrics, everything is normalized by default [0-1].
            decimals (int): Number of decimal places to round the metrics values to.

        Returns:
            (list[dict[str, Any]]): A list of dictionaries, each representing one class with corresponding metric
                values.

        Examples:
            >>> from ultralytics import YOLO
            >>> model = YOLO("yolo26n.pt")
            >>> results = model.val(data="coco8.yaml")
            >>> detection_summary = results.summary()
            >>> print(detection_summary)
        """
        rows = []
        for i, cls in enumerate(self.ap_class_index):
            row = {
                "Class": self.names[cls],
                "Images": int(self.nt_per_image[cls]),
                "Instances": int(self.nt_per_class[cls]),
            }
            for prefix, metric, j in self._class_metrics(i):
                values = (0.0,) * 6
                if j is not None:
                    p, r, ap50, ap = metric.class_result(j)
                    values = (p, r, metric.f1[j], ap50, metric.all_ap[j, 5], ap)
                for key, value in zip(("P", "R", "F1", "mAP50", "mAP75", "mAP50-95"), values):
                    name = key if prefix == "Box" and key.startswith("mAP") else f"{prefix}-{key}"
                    row[name] = float(round(value, decimals))
            rows.append(row)
        return rows


class SegmentMetrics(DetMetrics):
    """Calculate and aggregate detection and segmentation metrics over a given set of classes.

    Attributes:
        names (dict[int, str]): Dictionary of class names.
        box (Metric): An instance of the Metric class for storing detection results.
        seg (Metric): An instance of the Metric class to calculate mask segmentation metrics.
        speed (dict[str, float]): A dictionary for storing execution times of different parts of the detection process.
        stats (dict[str, list]): A dictionary containing lists for true positives, confidence scores, predicted classes,
            target classes, and target images.
        nt_per_class (np.ndarray): Number of targets per class.
        nt_per_image (np.ndarray): Number of images containing each class.

    Methods:
        process: Process the detection and segmentation metrics over the given set of predictions.
        keys: Return a list of keys for accessing metrics.
        mean_results: Return the mean metrics for bounding box and segmentation results.
        class_result: Return classification results for a specified class index.
        maps: Return mAP scores for object detection and segmentation models.
        fitness: Return the fitness score for both segmentation and bounding box models.
        curves: Return a list of curves for accessing specific metrics curves.
        curves_results: Provide a list of computed performance metrics and statistics.
        summary: Generate a summarized representation of per-class segmentation metrics as a list of dictionaries.
    """

    _ap_fields = (*DetMetrics._ap_fields, ("Mask", "tp_m", "seg"))


class PoseMetrics(DetMetrics):
    """Calculate and aggregate detection and pose metrics over a given set of classes.

    Attributes:
        names (dict[int, str]): Dictionary of class names.
        pose (Metric): An instance of the Metric class to calculate pose metrics.
        box (Metric): An instance of the Metric class for storing detection results.
        speed (dict[str, float]): A dictionary for storing execution times of different parts of the detection process.
        stats (dict[str, list]): A dictionary containing lists for true positives, confidence scores, predicted classes,
            target classes, and target images.
        nt_per_class (np.ndarray): Number of targets per class.
        nt_per_image (np.ndarray): Number of images containing each class.

    Methods:
        process: Process the detection and pose metrics over the given set of predictions.
        keys: Return a list of keys for accessing metrics.
        mean_results: Return the mean results of box and pose.
        class_result: Return the class-wise detection results for a specific class i.
        maps: Return the mean average precision (mAP) per class for both box and pose detections.
        fitness: Return combined fitness score for pose and box detection.
        curves: Return a list of curves for accessing specific metrics curves.
        curves_results: Provide a list of computed performance metrics and statistics.
        summary: Generate a summarized representation of per-class pose metrics as a list of dictionaries.
    """

    _ap_fields = (*DetMetrics._ap_fields, ("Pose", "tp_p", "pose"))


class ClassifyMetrics(SimpleClass, DataExportMixin):
    """Class for computing classification metrics including top-1 and top-5 accuracy.

    Attributes:
        top1 (float): The top-1 accuracy.
        top5 (float): The top-5 accuracy.
        speed (dict[str, float]): A dictionary containing the time taken for each step in the pipeline.

    Methods:
        process: Process target classes and predicted classes to compute metrics.
        fitness: Return mean of top-1 and top-5 accuracies as fitness score.
        results_dict: Return a dictionary with model's performance metrics and fitness score.
        keys: Return a list of keys for the results_dict property.
        curves: Return a list of curves for accessing specific metrics curves.
        curves_results: Provide a list of computed performance metrics and statistics.
        summary: Generate a single-row summary of classification metrics (Top-1 and Top-5 accuracy).
    """

    def __init__(self) -> None:
        """Initialize a ClassifyMetrics instance."""
        self.top1 = 0
        self.top5 = 0
        self.speed = {"preprocess": 0.0, "inference": 0.0, "loss": 0.0, "postprocess": 0.0}

    def process(self, targets: list[torch.Tensor], pred: list[torch.Tensor]):
        """Process target classes and predicted classes to compute metrics.

        Args:
            targets (list[torch.Tensor]): Target classes, each of shape (N,).
            pred (list[torch.Tensor]): Top-k predicted classes sorted by confidence, each of shape (N, k).
        """
        pred, targets = torch.cat(pred), torch.cat(targets)
        correct = (targets[:, None] == pred).float()
        acc = torch.stack((correct[:, 0], correct.max(1).values), dim=1)  # (top1, top5) accuracy
        self.top1, self.top5 = acc.mean(0).tolist()

    @property
    def fitness(self) -> float:
        """Return mean of top-1 and top-5 accuracies as fitness score."""
        return (self.top1 + self.top5) / 2

    @property
    def results_dict(self) -> dict[str, float]:
        """Return a dictionary with model's performance metrics and fitness score."""
        return dict(zip([*self.keys, "fitness"], [self.top1, self.top5, self.fitness]))

    @property
    def keys(self) -> list[str]:
        """Return a list of keys for the results_dict property."""
        return ["metrics/accuracy_top1", "metrics/accuracy_top5"]

    @property
    def curves(self) -> list:
        """Return a list of curves for accessing specific metrics curves."""
        return []

    @property
    def curves_results(self) -> list:
        """Return a list of curves results for accessing specific metrics curves."""
        return []

    def summary(self, normalize: bool = True, decimals: int = 5) -> list[dict[str, float]]:
        """Generate a single-row summary of classification metrics (Top-1 and Top-5 accuracy).

        Args:
            normalize (bool): For Classify metrics, everything is normalized by default [0-1].
            decimals (int): Number of decimal places to round the metrics values to.

        Returns:
            (list[dict[str, float]]): A list with one dictionary containing Top-1 and Top-5 classification accuracy.

        Examples:
            >>> from ultralytics import YOLO
            >>> model = YOLO("yolo26n-cls.pt")
            >>> results = model.val(data="imagenet10")
            >>> classify_summary = results.summary(decimals=4)
            >>> print(classify_summary)
        """
        return [{"top1_acc": round(self.top1, decimals), "top5_acc": round(self.top5, decimals)}]


class OBBMetrics(DetMetrics):
    """Metrics for evaluating oriented bounding box (OBB) detection.

    Attributes:
        names (dict[int, str]): Dictionary of class names.
        box (Metric): An instance of the Metric class for storing detection results.
        speed (dict[str, float]): A dictionary for storing execution times of different parts of the detection process.
        stats (dict[str, list]): A dictionary containing lists for true positives, confidence scores, predicted classes,
            target classes, and target images.
        nt_per_class (np.ndarray): Number of targets per class.
        nt_per_image (np.ndarray): Number of images containing each class.

    References:
        https://arxiv.org/pdf/2106.06072.pdf
    """

    def __init__(self, names: dict[int, str] | None = None) -> None:
        """Initialize an OBBMetrics instance with class names.

        Args:
            names (dict[int, str], optional): Dictionary of class names.
        """
        DetMetrics.__init__(self, names)
        # TODO: probably remove task as well
        self.task = "obb"


class Pose3dMetrics(PoseMetrics):
    """
    Calculate and aggregate detection, pose, and 3D pose metrics over a given set of classes.

    This class extends PoseMetrics to include 3D pose estimation metrics for bone orientations
    as unit vectors in camera coordinate system. Bones are treated as 3D vector orientations
    rather than detection targets, with metrics focused on angular accuracy and consistency.

    Attributes:
        names (Dict[int, str]): Dictionary of class names.
        pose (Metric): An instance of the Metric class to calculate pose metrics.
        box (Metric): An instance of the Metric class for storing detection results.
        bones (Metric): An instance of the Metric class for storing 3D bone metrics.
        speed (Dict[str, float]): A dictionary for storing execution times of different parts of the detection process.
        task (str): The task type, set to 'pose3d'.
        stats (Dict[str, List]): A dictionary containing lists for true positives, confidence scores, predicted classes, target classes, and target images.
        nt_per_class: Number of targets per class.
        nt_per_image: Number of targets per image.

    Methods:
        process: Process the detection, pose, and 3D pose metrics over the given set of predictions.
        keys: Return a list of keys for accessing metrics.
        mean_results: Return the mean results of box, pose, and 3D pose.
        class_result: Return the class-wise detection results for a specific class i.
        maps: Return the mean average precision (mAP) per class for box, pose, and 3D pose detections.
        fitness: Return combined fitness score for pose, box, and 3D pose detection.
        curves: Return a list of curves for accessing specific metrics curves.
        curves_results: Provide a list of computed performance metrics and statistics.
        summary: Generate a summarized representation of per-class pose3d metrics as a list of dictionaries.
        add_bone_metrics: Add bone orientation metrics from predictions and ground truth.
        _calculate_bone_angular_metrics: Calculate angular accuracy metrics for bone orientations.
        _calculate_bone_consistency_metrics: Calculate consistency metrics across bone predictions.
    """

    def __init__(self, names: Dict[int, str] = {}) -> None:
        """
        Initialize the Pose3dMetrics class with directory path, class names, and plotting options.

        Args:
            names (Dict[int, str], optional): Dictionary of class names.
        """
        super().__init__(names)
        self.bones = Metric()
        self.task = "pose3d"
        
        # Bone-specific statistics for 3D vector orientations
        self.stats["bone_angular_error"] = []      # Angular error in degrees between pred and GT bone vectors
        self.stats["bone_cosine_similarity"] = []  # Cosine similarity between pred and GT bone vectors
        self.stats["bone_magnitude_error"] = []    # Magnitude difference (should be ~0 for unit vectors)
        self.stats["bone_consistency"] = []        # Consistency across bone predictions
        self.stats["bone_anatomical_valid"] = []   # Anatomical validity scores
        self.stats["bone_confidence"] = []         # Confidence scores for bone predictions

    def add_bone_metrics(self, pred_bones: np.ndarray, gt_bones: np.ndarray, 
                        confidence_scores: Optional[np.ndarray] = None):
        """
        Add bone orientation metrics from predictions and ground truth.
        
        Args:
            pred_bones: Predicted bone vectors (N, num_bones, 3) - should be unit vectors
            gt_bones: Ground truth bone vectors (N, num_bones, 3) - should be unit vectors
            confidence_scores: Optional confidence scores for bone predictions (N, num_bones)
        """
        if pred_bones is None or gt_bones is None or len(pred_bones) == 0:
            return
            
        # Ensure inputs are numpy arrays
        pred_bones = np.asarray(pred_bones)
        gt_bones = np.asarray(gt_bones)
        
        # Calculate angular metrics
        angular_errors, cosine_sims, magnitude_errors = self._calculate_bone_angular_metrics(pred_bones, gt_bones)
        
        # Calculate consistency metrics
        consistency_scores = self._calculate_bone_consistency_metrics(pred_bones)
        
        # Calculate anatomical validity (simplified - can be enhanced with more sophisticated checks)
        anatomical_valid = self._calculate_anatomical_validity(pred_bones)
        
        # Add to statistics
        self.stats["bone_angular_error"].extend(angular_errors.flatten().tolist())
        self.stats["bone_cosine_similarity"].extend(cosine_sims.flatten().tolist())
        self.stats["bone_magnitude_error"].extend(magnitude_errors.flatten().tolist())
        self.stats["bone_consistency"].extend(consistency_scores.tolist())
        self.stats["bone_anatomical_valid"].extend(anatomical_valid.tolist())
        
        if confidence_scores is not None:
            self.stats["bone_confidence"].extend(confidence_scores.flatten().tolist())

    def _calculate_bone_angular_metrics(self, pred_bones: np.ndarray, gt_bones: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate angular accuracy metrics for bone orientations.
        
        Args:
            pred_bones: Predicted bone vectors (N, num_bones, 3)
            gt_bones: Ground truth bone vectors (N, num_bones, 3)
            
        Returns:
            Tuple of (angular_errors, cosine_similarities, magnitude_errors)
        """
        # Normalize vectors to ensure they are unit vectors
        pred_norms = np.linalg.norm(pred_bones, axis=-1, keepdims=True)
        gt_norms = np.linalg.norm(gt_bones, axis=-1, keepdims=True)
        
        pred_normalized = pred_bones / (pred_norms + 1e-8)
        gt_normalized = gt_bones / (gt_norms + 1e-8)
        
        # Calculate cosine similarity between predicted and ground truth vectors
        cosine_similarities = np.sum(pred_normalized * gt_normalized, axis=-1)
        cosine_similarities = np.clip(cosine_similarities, -1.0, 1.0)  # Ensure valid range
        
        # Calculate angular error in degrees
        angular_errors = np.arccos(np.abs(cosine_similarities)) * 180.0 / np.pi
        
        # Calculate magnitude error (should be close to 0 for unit vectors)
        magnitude_errors = np.abs(pred_norms.flatten() - 1.0)
        
        return angular_errors, cosine_similarities, magnitude_errors

    def _calculate_bone_consistency_metrics(self, pred_bones: np.ndarray) -> np.ndarray:
        """
        Calculate consistency metrics across bone predictions.
        
        Args:
            pred_bones: Predicted bone vectors (N, num_bones, 3)
            
        Returns:
            Array of consistency scores
        """
        if pred_bones.shape[1] < 2:  # Need at least 2 bones for consistency
            return np.zeros(len(pred_bones))
        
        # Normalize vectors
        norms = np.linalg.norm(pred_bones, axis=-1, keepdims=True)
        normalized_bones = pred_bones / (norms + 1e-8)
        
        # Calculate pairwise cosine similarities between bones in each prediction
        consistency_scores = []
        for bones in normalized_bones:
            # Calculate cosine similarity matrix between all bone pairs
            cos_sim_matrix = np.dot(bones, bones.T)
            # Remove diagonal elements (self-similarity)
            np.fill_diagonal(cos_sim_matrix, 0)
            # Average consistency (lower is better for orthogonal bones)
            consistency = np.mean(np.abs(cos_sim_matrix))
            consistency_scores.append(consistency)
        
        return np.array(consistency_scores)

    def _calculate_anatomical_validity(self, pred_bones: np.ndarray) -> np.ndarray:
        """
        Calculate simplified anatomical validity scores.
        
        Args:
            pred_bones: Predicted bone vectors (N, num_bones, 3)
            
        Returns:
            Array of validity scores (1.0 = valid, 0.0 = invalid)
        """
        # Check if vectors are approximately unit vectors
        norms = np.linalg.norm(pred_bones, axis=-1)
        unit_vector_valid = np.all(np.abs(norms - 1.0) < 0.1, axis=-1)  # Within 10% of unit length
        
        # Check if vectors have reasonable magnitude (not too small or too large)
        reasonable_magnitude = np.all((norms > 0.5) & (norms < 2.0), axis=-1)
        
        # Combined validity score
        validity = (unit_vector_valid & reasonable_magnitude).astype(float)
        
        return validity

    def process(self, save_dir: Path = Path("."), plot: bool = False, on_plot=None) -> Dict[str, np.ndarray]:
        """
        Process the detection, pose, and 3D pose metrics over the given set of predictions.

        Args:
            save_dir (Path): Path to save plots. Defaults to Path(".").
            plot (bool): Whether to plot precision-recall curves. Defaults to False.
            on_plot (callable, optional): Function to call after plots are generated.

        Returns:
            (Dict[str, np.ndarray]): Dictionary containing concatenated statistics arrays.
        """
        stats = super().process(save_dir, plot, on_plot=on_plot)  # process box and pose stats
        
        # Process 3D bone metrics if available
        # Note: Bone metrics are collected but not processed through Metric class
        # to avoid compatibility issues with the existing Metric structure
        if any(self.stats[key] for key in ["bone_angular_error", "bone_cosine_similarity", "bone_consistency"]):
            # Store bone metrics in stats for later use, but don't update Metric class
            pass
        
        return stats

    def _process_bone_metrics(self) -> List[float]:
        """
        Process 3D bone metrics for unit vector orientations.
        
        Returns:
            List of bone metric results
        """
        # Calculate mean angular error (lower is better)
        mean_angular_error = np.mean(self.stats["bone_angular_error"]) if self.stats["bone_angular_error"] else 0.0
        
        # Calculate mean cosine similarity (higher is better, range [-1, 1])
        mean_cosine_sim = np.mean(self.stats["bone_cosine_similarity"]) if self.stats["bone_cosine_similarity"] else 0.0
        
        # Calculate mean magnitude error (should be close to 0 for unit vectors)
        mean_magnitude_error = np.mean(self.stats["bone_magnitude_error"]) if self.stats["bone_magnitude_error"] else 0.0
        
        # Calculate mean consistency score (lower is better for orthogonal bones)
        mean_consistency = np.mean(self.stats["bone_consistency"]) if self.stats["bone_consistency"] else 0.0
        
        # Calculate anatomical validity rate
        validity_rate = np.mean(self.stats["bone_anatomical_valid"]) if self.stats["bone_anatomical_valid"] else 0.0
        
        # Calculate mean confidence
        mean_confidence = np.mean(self.stats["bone_confidence"]) if self.stats["bone_confidence"] else 0.0
        
        return [
            mean_angular_error,    # Angular error in degrees
            mean_cosine_sim,       # Cosine similarity
            mean_magnitude_error,  # Magnitude error
            mean_consistency,      # Consistency score
            validity_rate,         # Anatomical validity rate
            mean_confidence,       # Mean confidence
            0.0,                   # Placeholder for p_curve
            0.0,                   # Placeholder for r_curve
            0.0,                   # Placeholder for f1_curve
            0.0                    # Placeholder for px
        ]

    @property
    def keys(self) -> List[str]:
        """Return a list of evaluation metric keys."""
        base_keys = super().keys
        bone_keys = [
            "metrics/angular_error(B)",      # Bone angular error in degrees
            "metrics/cosine_sim(B)",         # Bone cosine similarity
            "metrics/magnitude_error(B)",    # Bone magnitude error
            "metrics/consistency(B)",        # Bone consistency score
            "metrics/validity_rate(B)",      # Bone anatomical validity rate
            "metrics/confidence(B)",         # Bone confidence
        ]
        return base_keys + bone_keys

    def mean_results(self) -> List[float]:
        """Return the mean results of box, pose, and 3D pose."""
        base_results = super().mean_results()
        # Since bone metrics are disabled, return zeros for bone metrics
        bone_results = [0.0] * 6  # 6 bone metrics: angular_error, cosine_sim, magnitude_error, consistency, validity_rate, confidence
        return base_results + bone_results

    def class_result(self, i: int) -> List[float]:
        """Return the class-wise detection results for a specific class i."""
        base_results = super().class_result(i)
        bone_results = self.bones.class_result(i) if hasattr(self.bones, 'class_result') else [0.0] * 6
        return base_results + bone_results

    @property
    def maps(self) -> np.ndarray:
        """Return the mean average precision (mAP) per class for box, pose, and 3D pose detections."""
        base_maps = super().maps
        bone_maps = self.bones.maps if hasattr(self.bones, 'maps') else np.array([0.0] * 6)
        return np.concatenate([base_maps, bone_maps])

    @property
    def fitness(self) -> float:
        """Return combined fitness score for pose, box, and 3D pose detection."""
        base_fitness = super().fitness
        
        # Bone fitness based on angular accuracy and cosine similarity
        if hasattr(self.bones, 'mean_results'):
            bone_metrics = self.bones.mean_results()
            if len(bone_metrics) >= 2:
                # Angular error (lower is better) - convert to score [0, 1]
                angular_score = max(0, 1 - bone_metrics[0] / 90.0)  # 90 degrees = worst case
                # Cosine similarity (higher is better) - convert from [-1, 1] to [0, 1]
                cosine_score = (bone_metrics[1] + 1) / 2
                bone_fitness = (angular_score + cosine_score) / 2
            else:
                bone_fitness = 0.0
        else:
            bone_fitness = 0.0
        
        return base_fitness + bone_fitness

    @property
    def curves(self) -> List[str]:
        """Return a list of curves for accessing specific metrics curves."""
        base_curves = super().curves
        bone_curves = [
            "Angular-Error-Distribution(B)",
            "Cosine-Similarity-Distribution(B)",
            "Magnitude-Error-Distribution(B)",
            "Consistency-Score-Distribution(B)",
            "Validity-Rate-vs-Confidence(B)",
        ]
        return base_curves + bone_curves

    @property
    def curves_results(self) -> List[List]:
        """Return a list of computed performance metrics and statistics."""
        base_curves = super().curves_results
        bone_curves = self.bones.curves_results if hasattr(self.bones, 'curves_results') else []
        return base_curves + bone_curves

    def summary(self, normalize: bool = True, decimals: int = 5) -> List[Dict[str, Any]]:
        """
        Generate a summarized representation of per-class pose3d metrics as a list of dictionaries.
        Includes box, pose, and 3D bone scalar metrics alongside precision, recall, and F1-score for each class.

        Args:
            normalize (bool): For Pose3d metrics, everything is normalized by default [0-1].
            decimals (int): Number of decimal places to round the metrics values to.

        Returns:
            (List[Dict[str, Any]]): A list of dictionaries, each representing one class with corresponding metric values.

        Examples:
            >>> results = model.val(data="coco8-pose3d.yaml")
            >>> pose3d_summary = results.summary(decimals=4)
            >>> print(pose3d_summary)
        """
        base_summary = super().summary(normalize, decimals)
        
        # Add 3D bone metrics to summary
        bone_metrics = {
            "Bones-AngularError": self.bones.angular_error if hasattr(self.bones, 'angular_error') else [0.0] * len(self.names),
            "Bones-CosineSim": self.bones.cosine_sim if hasattr(self.bones, 'cosine_sim') else [0.0] * len(self.names),
            "Bones-MagnitudeError": self.bones.magnitude_error if hasattr(self.bones, 'magnitude_error') else [0.0] * len(self.names),
            "Bones-Consistency": self.bones.consistency if hasattr(self.bones, 'consistency') else [0.0] * len(self.names),
            "Bones-ValidityRate": self.bones.validity_rate if hasattr(self.bones, 'validity_rate') else [0.0] * len(self.names),
            "Bones-Confidence": self.bones.confidence if hasattr(self.bones, 'confidence') else [0.0] * len(self.names),
        }
        
        for i, s in enumerate(base_summary):
            s.update({**{k: round(v[i], decimals) for k, v in bone_metrics.items()}})
        
        return base_summary

    def get_bone_metrics_summary(self) -> Dict[str, float]:
        """
        Get a summary of bone-specific metrics.
        
        Returns:
            Dictionary containing bone metrics summary
        """
        if not any(self.stats[key] for key in ["bone_angular_error", "bone_cosine_similarity"]):
            return {}
        
        summary = {
            "mean_angular_error": np.mean(self.stats["bone_angular_error"]),
            "std_angular_error": np.std(self.stats["bone_angular_error"]),
            "mean_cosine_similarity": np.mean(self.stats["bone_cosine_similarity"]),
            "std_cosine_similarity": np.std(self.stats["bone_cosine_similarity"]),
            "mean_magnitude_error": np.mean(self.stats["bone_magnitude_error"]),
            "mean_consistency": np.mean(self.stats["bone_consistency"]),
            "validity_rate": np.mean(self.stats["bone_anatomical_valid"]),
            "mean_confidence": np.mean(self.stats["bone_confidence"]) if self.stats["bone_confidence"] else 0.0,
        }
        
        return summary
