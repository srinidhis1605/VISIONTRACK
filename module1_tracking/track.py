"""Custom track state, lifecycle management, and stationary-vs-moving filter."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np

from module1_tracking.association import AssociationConfig, associate_detections_to_tracks
from module1_tracking.geometry import Detection
from module1_tracking.kalman_filter import ConstantVelocityKalmanFilter


class TrackState(str, Enum):
    """Lifecycle states for a custom vehicle track."""

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    MISSING = "missing"
    DELETED = "deleted"


@dataclass(frozen=True)
class TrackObservation:
    """Snapshot of a matched detection for crop hand-off and inspection."""

    frame_index: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_name: str


@dataclass(frozen=True)
class TrackerConfig:
    """Configurable lifecycle and fixed-camera moving-only parameters.

    Units:
    - dt: seconds per processed frame (0.1 s at 10 FPS)
    - min_displacement_px: minimum net Euclidean center displacement (pixels)
      across the motion evaluation window to count as moving.
    - min_speed_px_s: minimum smoothed / Kalman speed (pixels/second).
    - motion_window_frames: number of recent matched frames used to measure
      net displacement (suppresses frame-to-frame detector jitter).
    - stop_grace_frames: frames a confirmed moving vehicle may remain stopped
      (e.g., at a traffic light) before ending the moving track.
    """

    dt: float = 0.1
    confirm_hits: int = 3
    confirm_window: int = 5
    max_tentative_missed: int = 2
    max_missed_frames: int = 6
    history_maxlen: int = 30
    require_movement: bool = True
    min_displacement_px: float = 16.0
    min_speed_px_s: float = 20.0
    motion_window_frames: int = 5
    stop_grace_frames: int = 15


class Track:
    """Single tracked vehicle with Kalman state, lifecycle, and moving-only filter."""

    def __init__(
        self,
        track_id: int,
        detection: Detection,
        config: TrackerConfig,
    ) -> None:
        self.track_id = int(track_id)
        self.config = config
        self.kalman = ConstantVelocityKalmanFilter(detection.bbox_xyxy, dt=config.dt)
        self.class_id = detection.class_id
        self.class_name = detection.class_name
        self.confidence = detection.confidence

        self.state = TrackState.TENTATIVE
        self.age = 1
        self.hits = 1
        self.time_since_update = 0
        self.last_seen_frame = detection.frame_index
        self.recent_hit_flags: deque[int] = deque([1], maxlen=max(1, config.confirm_window))
        self.center_history: deque[tuple[int, float, float]] = deque(
            [(detection.frame_index, *self.kalman.center)],
            maxlen=max(2, config.history_maxlen),
        )
        self.raw_center_history: deque[tuple[int, float, float]] = deque(
            [(detection.frame_index, *detection.center)],
            maxlen=max(2, config.history_maxlen),
        )
        self.observations: list[TrackObservation] = [
            TrackObservation(
                frame_index=detection.frame_index,
                bbox_xyxy=detection.bbox_xyxy,
                confidence=detection.confidence,
                class_name=detection.class_name,
            )
        ]

        self.is_moving = not config.require_movement
        self.stationary_frames = 0

    @property
    def bbox_xyxy(self) -> np.ndarray:
        return self.kalman.bbox_xyxy

    @property
    def center(self) -> tuple[float, float]:
        return self.kalman.center

    @property
    def velocity(self) -> tuple[float, float]:
        return self.kalman.velocity

    @property
    def speed(self) -> float:
        return self.kalman.speed

    @property
    def is_confirmed_active(self) -> bool:
        """Whether this track currently has a reliable confirmed ID (including brief missing grace)."""
        return self.state in (TrackState.CONFIRMED, TrackState.MISSING)

    def window_displacement_and_speed(self) -> tuple[float, float]:
        """Compute net smoothed center displacement (px) and average speed (px/s) over window."""
        if len(self.center_history) < 2:
            return (0.0, 0.0)

        win = max(2, self.config.motion_window_frames)
        recent = list(self.center_history)[-win:]
        f0, x0, y0 = recent[0]
        f1, x1, y1 = recent[-1]
        disp = float(np.hypot(x1 - x0, y1 - y0))
        dt_total = max(self.config.dt, abs(f1 - f0) * self.config.dt)
        avg_speed = disp / dt_total
        return (disp, avg_speed)

    def _has_movement_evidence(self) -> bool:
        """Evaluate whether recent smoothed trajectory and Kalman velocity indicate real motion."""
        if not self.config.require_movement:
            return True
        disp, avg_speed = self.window_displacement_and_speed()
        kalman_speed = self.kalman.speed
        # Require both meaningful net displacement across the window (rejects static jitter)
        # and consistent speed from either window average or Kalman velocity estimate.
        return disp >= self.config.min_displacement_px and (
            avg_speed >= self.config.min_speed_px_s
            or kalman_speed >= self.config.min_speed_px_s
        )

    def _is_currently_moving(self) -> bool:
        """Instantaneous movement check used after confirmation for stop-grace tracking."""
        if not self.config.require_movement:
            return True
        disp, avg_speed = self.window_displacement_and_speed()
        return (
            disp >= self.config.min_displacement_px * 0.5
            or avg_speed >= self.config.min_speed_px_s
            or self.kalman.speed >= self.config.min_speed_px_s
        )

    def predict(self) -> np.ndarray:
        """Advance Kalman state by one frame step."""
        self.age += 1
        return self.kalman.predict(dt=self.config.dt)

    def mark_matched(self, detection: Detection) -> None:
        """Update track state from an associated detection and evaluate moving-only rules."""
        self.kalman.update(detection.bbox_xyxy)
        self.class_id = detection.class_id
        self.class_name = detection.class_name
        self.confidence = detection.confidence
        self.hits += 1
        self.time_since_update = 0
        self.last_seen_frame = detection.frame_index
        self.recent_hit_flags.append(1)
        self.center_history.append((detection.frame_index, *self.kalman.center))
        self.raw_center_history.append((detection.frame_index, *detection.center))
        self.observations.append(
            TrackObservation(
                frame_index=detection.frame_index,
                bbox_xyxy=detection.bbox_xyxy,
                confidence=detection.confidence,
                class_name=detection.class_name,
            )
        )

        if self.state == TrackState.TENTATIVE:
            has_hits = sum(self.recent_hit_flags) >= self.config.confirm_hits
            if has_hits and self._has_movement_evidence():
                self.is_moving = True
                self.stationary_frames = 0
                self.state = TrackState.CONFIRMED
            else:
                self.is_moving = not self.config.require_movement
            return

        if self.state == TrackState.MISSING:
            self.state = TrackState.CONFIRMED

        if self.state == TrackState.CONFIRMED and self.config.require_movement:
            if self._is_currently_moving():
                self.stationary_frames = 0
                self.is_moving = True
            else:
                self.stationary_frames += 1
                if self.stationary_frames > self.config.stop_grace_frames:
                    # End the moving track after the stop grace period expires.
                    self.is_moving = False
                    self.state = TrackState.DELETED

    def mark_missed(self) -> None:
        """Update track state when no detection matched on the current frame."""
        self.time_since_update += 1
        self.recent_hit_flags.append(0)

        if self.state == TrackState.TENTATIVE:
            if self.time_since_update > self.config.max_tentative_missed:
                self.state = TrackState.DELETED
        elif self.state in (TrackState.CONFIRMED, TrackState.MISSING):
            if self.time_since_update > self.config.max_missed_frames:
                self.state = TrackState.DELETED
            else:
                self.state = TrackState.MISSING


class CustomMultiObjectTracker:
    """Custom Kalman + Hungarian multi-object tracker with non-recycled unique IDs."""

    def __init__(
        self,
        tracker_config: TrackerConfig | None = None,
        association_config: AssociationConfig | None = None,
    ) -> None:
        self.tracker_config = tracker_config or TrackerConfig()
        self.association_config = association_config or AssociationConfig()
        self._next_track_id = 1
        self.tracks: list[Track] = []
        self.deleted_tracks: list[Track] = []

    def step(self, detections: Sequence[Detection]) -> list[Track]:
        """Advance all active tracks, associate detections, and update lifecycle states.

        Returns the list of active (non-deleted) tracks after this frame.
        """
        for track in self.tracks:
            track.predict()

        assoc = associate_detections_to_tracks(
            self.tracks, detections, config=self.association_config
        )

        for trk_idx, det_idx in assoc.matches:
            self.tracks[trk_idx].mark_matched(detections[det_idx])

        for trk_idx in assoc.unmatched_tracks:
            self.tracks[trk_idx].mark_missed()

        for det_idx in assoc.unmatched_detections:
            new_track = Track(
                track_id=self._next_track_id,
                detection=detections[det_idx],
                config=self.tracker_config,
            )
            self._next_track_id += 1
            self.tracks.append(new_track)

        surviving: list[Track] = []
        for track in self.tracks:
            if track.state == TrackState.DELETED:
                self.deleted_tracks.append(track)
            else:
                surviving.append(track)
        self.tracks = surviving
        return list(self.tracks)

    def get_confirmed_tracks(self) -> list[Track]:
        """Return currently active confirmed moving tracks."""
        return [
            t
            for t in self.tracks
            if t.is_confirmed_active and (not self.tracker_config.require_movement or t.is_moving)
        ]
