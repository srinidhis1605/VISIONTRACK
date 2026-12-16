"""Custom detection-to-track cost matrix, gating, and SciPy Hungarian assignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from module1_tracking.geometry import Detection, center_distance, compute_iou

INFEASIBLE_COST: float = 1e6
TWO_WHEELER_CLASSES: frozenset[str] = frozenset({"bicycle", "motorcycle"})


class TrackLike(Protocol):
    """Minimal track interface required by the association module."""

    track_id: int
    class_name: str
    hits: int
    time_since_update: int

    @property
    def bbox_xyxy(self) -> np.ndarray: ...

    @property
    def center(self) -> tuple[float, float]: ...

    @property
    def velocity(self) -> tuple[float, float]: ...


@dataclass(frozen=True)
class AssociationConfig:
    """Configurable weights and gates for detection-to-track matching."""

    alpha_iou: float = 0.55
    beta_dist: float = 0.35
    gamma_motion: float = 0.10
    max_center_distance_px: float = 120.0
    missed_distance_growth: float = 0.20
    max_cost_threshold: float = 0.85
    min_speed_for_motion_px_s: float = 15.0
    allow_two_wheeler_cross_class: bool = True


@dataclass(frozen=True)
class AssociationResult:
    """Matched index pairs and unmatched track/detection indices."""

    matches: list[tuple[int, int]]
    unmatched_tracks: list[int]
    unmatched_detections: list[int]
    cost_matrix: np.ndarray


def is_class_compatible(
    track_class: str,
    det_class: str,
    allow_two_wheeler_cross_class: bool = True,
) -> bool:
    """Check whether a track class and detection class are allowed to match."""
    t_cls = track_class.lower()
    d_cls = det_class.lower()
    if t_cls == d_cls:
        return True
    if allow_two_wheeler_cross_class and t_cls in TWO_WHEELER_CLASSES and d_cls in TWO_WHEELER_CLASSES:
        return True
    return False


def compute_motion_penalty(
    track: TrackLike,
    detection: Detection,
    min_speed_px_s: float = 15.0,
) -> float:
    """Return [0, 1] directional inconsistency penalty based on Kalman velocity."""
    if track.hits < 2:
        return 0.0
    vx, vy = track.velocity
    speed = float(np.hypot(vx, vy))
    if speed < min_speed_px_s:
        return 0.0

    det_cx, det_cy = detection.center
    trk_cx, trk_cy = track.center
    dx = det_cx - trk_cx
    dy = det_cy - trk_cy
    disp = float(np.hypot(dx, dy))
    if disp < 1e-3:
        return 0.0

    cos_sim = (vx * dx + vy * dy) / (speed * disp)
    cos_sim = float(np.clip(cos_sim, -1.0, 1.0))
    return 0.5 * (1.0 - cos_sim)


def build_cost_matrix(
    tracks: Sequence[TrackLike],
    detections: Sequence[Detection],
    config: AssociationConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (N, M) cost matrix and boolean feasibility mask after gating."""
    num_tracks = len(tracks)
    num_dets = len(detections)
    cost_matrix = np.full((num_tracks, num_dets), INFEASIBLE_COST, dtype=np.float64)
    valid_mask = np.zeros((num_tracks, num_dets), dtype=bool)

    for i, track in enumerate(tracks):
        trk_box = track.bbox_xyxy
        gate_dist = config.max_center_distance_px * (
            1.0 + config.missed_distance_growth * max(0, track.time_since_update)
        )
        for j, det in enumerate(detections):
            if not is_class_compatible(
                track.class_name,
                det.class_name,
                allow_two_wheeler_cross_class=config.allow_two_wheeler_cross_class,
            ):
                continue

            dist_px = center_distance(trk_box, det.bbox_xyxy)
            if dist_px > gate_dist:
                continue

            iou = compute_iou(trk_box, det.bbox_xyxy)
            norm_dist = min(1.0, dist_px / max(gate_dist, 1e-6))
            motion_pen = compute_motion_penalty(
                track, det, min_speed_px_s=config.min_speed_for_motion_px_s
            )

            cost = (
                config.alpha_iou * (1.0 - iou)
                + config.beta_dist * norm_dist
                + config.gamma_motion * motion_pen
            )
            cost_matrix[i, j] = float(cost)
            valid_mask[i, j] = True

    return cost_matrix, valid_mask


def associate_detections_to_tracks(
    tracks: Sequence[TrackLike],
    detections: Sequence[Detection],
    config: AssociationConfig | None = None,
) -> AssociationResult:
    """Match tracks and detections using gating + scipy.optimize.linear_sum_assignment."""
    cfg = config or AssociationConfig()
    num_tracks = len(tracks)
    num_dets = len(detections)

    if num_tracks == 0 or num_dets == 0:
        return AssociationResult(
            matches=[],
            unmatched_tracks=list(range(num_tracks)),
            unmatched_detections=list(range(num_dets)),
            cost_matrix=np.empty((num_tracks, num_dets), dtype=np.float64),
        )

    cost_matrix, valid_mask = build_cost_matrix(tracks, detections, cfg)
    row_indices, col_indices = linear_sum_assignment(cost_matrix)

    matches: list[tuple[int, int]] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()

    for r, c in zip(row_indices.tolist(), col_indices.tolist()):
        if not valid_mask[r, c]:
            continue
        if cost_matrix[r, c] > cfg.max_cost_threshold:
            continue
        matches.append((r, c))
        matched_tracks.add(r)
        matched_dets.add(c)

    unmatched_tracks = [i for i in range(num_tracks) if i not in matched_tracks]
    unmatched_dets = [j for j in range(num_dets) if j not in matched_dets]
    return AssociationResult(
        matches=matches,
        unmatched_tracks=unmatched_tracks,
        unmatched_detections=unmatched_dets,
        cost_matrix=cost_matrix,
    )
