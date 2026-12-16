"""Custom track state, lifecycle management, and multi-object tracker."""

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
    """Configurable lifecycle and motion-filter parameters."""

    dt: float = 0.1
    confirm_hits: int = 2
    confirm_window: int = 3
    max_tentative_missed: int = 2
    max_missed_frames: int = 6
    history_maxlen: int = 30
    require_movement: bool = False
    # Moving-only parameters (used when require_movement=True; implemented in Milestone 4)
    min_displacement_px: float = 18.0
    min_speed_px_s: float = 25.0
    motion_window_frames: int = 6
    stop_grace_frames: int = 12


class Track:
    """Single tracked vehicle with Kalman state, lifecycle state, and observation history."""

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
        self.observations: list[TrackObservation] = [
            TrackObservation(
                frame_index=detection.frame_index,
                bbox_xyxy=detection.bbox_xyxy,
                confidence=detection.confidence,
                class_name=detection.class_name,
            )
        ]

        # Moving-only tracking attributes (refined in Milestone 4)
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

    def predict(self) -> np.ndarray:
        """Advance Kalman state by one frame step."""
        self.age += 1
        return self.kalman.predict(dt=self.config.dt)

    def mark_matched(self, detection: Detection) -> None:
        """Update track state from an associated detection."""
        self.kalman.update(detection.bbox_xyxy)
        self.class_id = detection.class_id
        self.class_name = detection.class_name
        self.confidence = detection.confidence
        self.hits += 1
        self.time_since_update = 0
        self.last_seen_frame = detection.frame_index
        self.recent_hit_flags.append(1)
        self.center_history.append((detection.frame_index, *self.kalman.center))
        self.observations.append(
            TrackObservation(
                frame_index=detection.frame_index,
                bbox_xyxy=detection.bbox_xyxy,
                confidence=detection.confidence,
                class_name=detection.class_name,
            )
        )

        if self.state in (TrackState.TENTATIVE, TrackState.MISSING):
            if self.state == TrackState.MISSING:
                self.state = TrackState.CONFIRMED
            elif sum(self.recent_hit_flags) >= self.config.confirm_hits:
                if not self.config.require_movement or self.is_moving:
                    self.state = TrackState.CONFIRMED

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
        """Return currently active confirmed (and optionally moving) tracks."""
        return [
            t
            for t in self.tracks
            if t.is_confirmed_active and (not self.tracker_config.require_movement or t.is_moving)
        ]
