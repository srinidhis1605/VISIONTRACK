"""Unit tests for custom Kalman filter, Hungarian association, and track lifecycle."""

from __future__ import annotations

import numpy as np
import pytest

from module1_tracking.association import AssociationConfig, associate_detections_to_tracks
from module1_tracking.geometry import Detection
from module1_tracking.kalman_filter import ConstantVelocityKalmanFilter
from module1_tracking.track import CustomMultiObjectTracker, TrackState, TrackerConfig


def test_kalman_constant_velocity_prediction_and_update() -> None:
    kf = ConstantVelocityKalmanFilter([100.0, 100.0, 140.0, 140.0], dt=0.1)
    # Drive rightward at +10 px per 0.1s step (100 px/s) across several observations.
    for step in range(1, 8):
        kf.predict()
        x_shift = 10.0 * step
        kf.update([100.0 + x_shift, 100.0, 140.0 + x_shift, 140.0])

    cx_before, cy_before = kf.center
    vx, vy = kf.velocity
    assert vx > 60.0
    assert abs(vy) < 10.0

    kf.predict()
    cx_after, _ = kf.center
    assert cx_after > cx_before
    # Covariance matrix must stay symmetric and positive semi-definite.
    assert np.allclose(kf.P, kf.P.T, atol=1e-6)
    eigvals = np.linalg.eigvalsh(kf.P)
    assert np.all(eigvals >= -1e-6)


def test_association_gating_and_hungarian_assignment() -> None:
    tracker = CustomMultiObjectTracker(TrackerConfig(confirm_hits=2, confirm_window=3))
    d0_a = Detection(0, 3, "motorcycle", 0.9, (100.0, 100.0, 130.0, 140.0))
    d0_b = Detection(0, 1, "bicycle", 0.9, (500.0, 400.0, 530.0, 440.0))
    tracker.step([d0_a, d0_b])

    # Frame 1: close detections match despite slight motion; far detection fails distance gate.
    d1_b = Detection(1, 1, "bicycle", 0.85, (506.0, 402.0, 536.0, 442.0))
    d1_a = Detection(1, 3, "motorcycle", 0.88, (108.0, 101.0, 138.0, 141.0))
    d1_far = Detection(1, 3, "motorcycle", 0.70, (900.0, 600.0, 930.0, 640.0))

    res = associate_detections_to_tracks(
        tracker.tracks,
        [d1_b, d1_a, d1_far],
        AssociationConfig(max_center_distance_px=80.0),
    )
    assert set(res.matches) == {(0, 1), (1, 0)}
    assert res.unmatched_tracks == []
    assert res.unmatched_detections == [2]


def test_strict_class_gate_rejects_incompatible_class() -> None:
    tracker = CustomMultiObjectTracker()
    tracker.step([Detection(0, 3, "motorcycle", 0.9, (100.0, 100.0, 130.0, 140.0))])
    det_diff_class = Detection(1, 1, "bicycle", 0.9, (102.0, 100.0, 132.0, 140.0))

    strict_res = associate_detections_to_tracks(
        tracker.tracks,
        [det_diff_class],
        AssociationConfig(allow_two_wheeler_cross_class=False),
    )
    assert strict_res.matches == []

    permissive_res = associate_detections_to_tracks(
        tracker.tracks,
        [det_diff_class],
        AssociationConfig(allow_two_wheeler_cross_class=True),
    )
    assert permissive_res.matches == [(0, 0)]


def test_track_lifecycle_confirmation_occlusion_and_no_id_recycling() -> None:
    cfg = TrackerConfig(
        dt=0.1,
        confirm_hits=2,
        confirm_window=3,
        max_tentative_missed=1,
        max_missed_frames=3,
        require_movement=False,
    )
    tracker = CustomMultiObjectTracker(tracker_config=cfg)

    # Frame 0: birth as TENTATIVE (not confirmed yet).
    tracks = tracker.step([Detection(0, 3, "motorcycle", 0.8, (100.0, 200.0, 130.0, 240.0))])
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].state == TrackState.TENTATIVE
    assert tracker.get_confirmed_tracks() == []

    # Frame 1: second hit -> CONFIRMED.
    tracks = tracker.step([Detection(1, 3, "motorcycle", 0.85, (110.0, 200.0, 140.0, 240.0))])
    assert tracks[0].state == TrackState.CONFIRMED
    assert [t.track_id for t in tracker.get_confirmed_tracks()] == [1]

    # Frames 2-3: missed detections -> MISSING (coasting via Kalman prediction, retains ID 1).
    for f in (2, 3):
        tracks = tracker.step([])
        assert len(tracks) == 1
        assert tracks[0].track_id == 1
        assert tracks[0].state == TrackState.MISSING

    # Frame 4: re-detected near predicted position -> recovered as CONFIRMED with same ID 1.
    tracks = tracker.step([Detection(4, 3, "motorcycle", 0.82, (135.0, 200.0, 165.0, 240.0))])
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].state == TrackState.CONFIRMED

    # Frames 5-8: 4 consecutive misses (> max_missed_frames=3) -> DELETED.
    for _ in range(4):
        tracks = tracker.step([])
    assert tracks == []
    assert len(tracker.deleted_tracks) == 1
    assert tracker.deleted_tracks[0].track_id == 1

    # Frame 9: new detection must receive ID 2, never recycling ID 1.
    tracks = tracker.step([Detection(9, 1, "bicycle", 0.8, (300.0, 300.0, 330.0, 330.0))])
    assert len(tracks) == 1
    assert tracks[0].track_id == 2


def test_stationary_jittering_object_is_never_confirmed() -> None:
    cfg = TrackerConfig(
        dt=0.1,
        confirm_hits=2,
        confirm_window=3,
        require_movement=True,
        min_displacement_px=16.0,
        min_speed_px_s=20.0,
        motion_window_frames=5,
    )
    tracker = CustomMultiObjectTracker(tracker_config=cfg)

    # Simulate a parked bicycle with +/-2.5 px detector jitter over 20 frames.
    for frame_idx in range(20):
        jitter = 2.5 if frame_idx % 2 == 0 else -2.5
        det = Detection(
            frame_idx,
            1,
            "bicycle",
            0.75,
            (500.0 + jitter, 300.0 - jitter, 532.0 + jitter, 332.0 - jitter),
        )
        tracker.step([det])
        assert tracker.get_confirmed_tracks() == []


def test_stationary_then_moving_and_brief_stop_grace() -> None:
    cfg = TrackerConfig(
        dt=0.1,
        confirm_hits=2,
        confirm_window=3,
        max_missed_frames=4,
        require_movement=True,
        min_displacement_px=15.0,
        min_speed_px_s=20.0,
        motion_window_frames=5,
        stop_grace_frames=4,
    )
    tracker = CustomMultiObjectTracker(tracker_config=cfg)

    # Frames 0..5: stationary at stop line -> must NOT be confirmed moving yet.
    for f in range(6):
        tracker.step([Detection(f, 3, "motorcycle", 0.8, (200.0, 200.0, 236.0, 250.0))])
        assert tracker.get_confirmed_tracks() == []

    # Frames 6..11: accelerates at +10 px/frame -> confirmed as moving with ID 1.
    for step_idx, f in enumerate(range(6, 12), start=1):
        dx = 10.0 * step_idx
        tracker.step([Detection(f, 3, "motorcycle", 0.85, (200.0 + dx, 200.0, 236.0 + dx, 250.0))])
    confirmed = tracker.get_confirmed_tracks()
    assert len(confirmed) == 1
    assert confirmed[0].track_id == 1

    # Frames 12..14: brief 3-frame pause (<= stop_grace_frames=4) -> must retain ID 1.
    stop_x = 200.0 + 60.0
    for f in range(12, 15):
        tracker.step([Detection(f, 3, "motorcycle", 0.85, (stop_x, 200.0, stop_x + 36.0, 250.0))])
        assert [t.track_id for t in tracker.get_confirmed_tracks()] == [1]

    # Frames 15..19: resumes moving -> still ID 1.
    for step_idx, f in enumerate(range(15, 20), start=1):
        dx = stop_x + 12.0 * step_idx
        tracker.step([Detection(f, 3, "motorcycle", 0.85, (dx, 200.0, dx + 36.0, 250.0))])
    assert [t.track_id for t in tracker.get_confirmed_tracks()] == [1]

    # Frames 20..30: parks permanently (> stop_grace_frames=4) -> ends moving track.
    park_x = stop_x + 60.0
    for f in range(20, 31):
        tracker.step([Detection(f, 3, "motorcycle", 0.85, (park_x, 200.0, park_x + 36.0, 250.0))])
    assert tracker.get_confirmed_tracks() == []

