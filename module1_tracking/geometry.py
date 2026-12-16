"""Bounding box geometry, IoU, distance, and class-aware NMS utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class Detection:
    """Single two-wheeler detection in original frame coordinates."""

    frame_index: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]

    @property
    def width(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    def to_dict(self) -> dict[str, object]:
        return {
            "frame_index": self.frame_index,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
        }


def xyxy_to_cxcywh(box_xyxy: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [cx, cy, w, h]."""
    x1, y1, x2, y2 = (float(box_xyxy[0]), float(box_xyxy[1]), float(box_xyxy[2]), float(box_xyxy[3]))
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return np.array([cx, cy, w, h], dtype=np.float64)


def cxcywh_to_xyxy(state_cxcywh: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert [cx, cy, w, h] to [x1, y1, x2, y2]."""
    cx, cy, w, h = (
        float(state_cxcywh[0]),
        float(state_cxcywh[1]),
        max(0.0, float(state_cxcywh[2])),
        max(0.0, float(state_cxcywh[3])),
    )
    half_w = 0.5 * w
    half_h = 0.5 * h
    return np.array([cx - half_w, cy - half_h, cx + half_w, cy + half_h], dtype=np.float64)


def box_diagonal(box_xyxy: Sequence[float] | np.ndarray) -> float:
    """Return Euclidean diagonal length of an [x1, y1, x2, y2] box."""
    w = max(0.0, float(box_xyxy[2]) - float(box_xyxy[0]))
    h = max(0.0, float(box_xyxy[3]) - float(box_xyxy[1]))
    return float(np.hypot(w, h))


def compute_iou(box_a: Sequence[float] | np.ndarray, box_b: Sequence[float] | np.ndarray) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return float(inter_area / union)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (N, M) for arrays of [x1, y1, x2, y2] boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, ix2 - ix1)
    inter_h = np.maximum(0.0, iy2 - iy1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter

    iou = np.zeros_like(inter)
    valid = union > 0.0
    iou[valid] = inter[valid] / union[valid]
    return iou


def center_distance(box_a: Sequence[float] | np.ndarray, box_b: Sequence[float] | np.ndarray) -> float:
    """Euclidean distance in pixels between two box centers."""
    ax = 0.5 * (float(box_a[0]) + float(box_a[2]))
    ay = 0.5 * (float(box_a[1]) + float(box_a[3]))
    bx = 0.5 * (float(box_b[0]) + float(box_b[2]))
    by = 0.5 * (float(box_b[1]) + float(box_b[3]))
    return float(np.hypot(ax - bx, ay - by))


def class_aware_nms(
    detections: Iterable[Detection],
    iou_threshold: float = 0.45,
) -> list[Detection]:
    """Merge duplicate detections within each class via IoU NMS."""
    return merge_tile_detections(
        detections=detections,
        iou_threshold=iou_threshold,
        class_agnostic=False,
        containment_threshold=None,
    )


def compute_ioa_min_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute intersection / min(area_a, area_b) matrix of shape (N, M)."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, ix2 - ix1)
    inter_h = np.maximum(0.0, iy2 - iy1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    min_area = np.minimum(area_a[:, None], area_b[None, :])

    ioa = np.zeros_like(inter)
    valid = min_area > 0.0
    ioa[valid] = inter[valid] / min_area[valid]
    return ioa


def merge_tile_detections(
    detections: Iterable[Detection],
    iou_threshold: float = 0.45,
    class_agnostic: bool = True,
    containment_threshold: float | None = 0.75,
) -> list[Detection]:
    """Merge duplicate detections across overlapping tiles via NMS and optional containment.

    When `class_agnostic` is True, bicycle and motorcycle detections overlapping on the
    same two-wheeler are merged (retaining the higher-confidence detection).
    """
    det_list = list(detections)
    if not det_list:
        return []

    groups: dict[int, list[Detection]] = {}
    if class_agnostic:
        groups[0] = det_list
    else:
        for det in det_list:
            groups.setdefault(det.class_id, []).append(det)

    kept: list[Detection] = []
    for group_dets in groups.values():
        sorted_dets = sorted(group_dets, key=lambda d: d.confidence, reverse=True)
        boxes = np.array([d.bbox_xyxy for d in sorted_dets], dtype=np.float64)
        suppressed = np.zeros(len(sorted_dets), dtype=bool)

        for i in range(len(sorted_dets)):
            if suppressed[i]:
                continue
            kept.append(sorted_dets[i])
            if i + 1 >= len(sorted_dets):
                continue
            ious = compute_iou_matrix(boxes[i : i + 1], boxes[i + 1 :])[0]
            suppress_mask = ious >= iou_threshold
            if containment_threshold is not None:
                ioa_min = compute_ioa_min_matrix(boxes[i : i + 1], boxes[i + 1 :])[0]
                suppress_mask |= ioa_min >= containment_threshold
            suppressed[i + 1 :] |= suppress_mask

    kept.sort(key=lambda d: d.confidence, reverse=True)
    return kept
