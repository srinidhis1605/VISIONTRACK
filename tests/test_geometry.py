"""Unit tests for bounding-box geometry, tiling restoration, and cross-tile NMS."""

from __future__ import annotations

import numpy as np
import pytest

from module1_tracking.geometry import (
    Detection,
    center_distance,
    class_aware_nms,
    compute_iou,
    compute_iou_matrix,
    cxcywh_to_xyxy,
    merge_tile_detections,
    xyxy_to_cxcywh,
)
from module1_tracking.tiling import generate_overlapping_tiles, restore_tile_box


def test_box_format_roundtrip() -> None:
    box = np.array([100.0, 200.0, 140.0, 260.0])
    cxcywh = xyxy_to_cxcywh(box)
    assert np.allclose(cxcywh, [120.0, 230.0, 40.0, 60.0])
    restored = cxcywh_to_xyxy(cxcywh)
    assert np.allclose(restored, box)


def test_iou_cases() -> None:
    a = [0.0, 0.0, 10.0, 10.0]
    assert compute_iou(a, a) == pytest.approx(1.0)
    assert compute_iou(a, [20.0, 20.0, 30.0, 30.0]) == pytest.approx(0.0)
    assert compute_iou(a, [5.0, 0.0, 15.0, 10.0]) == pytest.approx(50.0 / 150.0)
    assert compute_iou([0.0, 0.0, 0.0, 0.0], a) == pytest.approx(0.0)


def test_iou_matrix_and_center_distance() -> None:
    a = np.array([[0.0, 0.0, 10.0, 10.0], [100.0, 100.0, 120.0, 120.0]])
    b = np.array([[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]])
    mat = compute_iou_matrix(a, b)
    assert mat.shape == (2, 2)
    assert mat[0, 0] == pytest.approx(1.0)
    assert mat[0, 1] == pytest.approx(0.0)
    assert center_distance([0.0, 0.0, 10.0, 10.0], [3.0, 4.0, 13.0, 14.0]) == pytest.approx(5.0)


def test_overlapping_tiling_and_coordinate_restoration() -> None:
    tiles = generate_overlapping_tiles(
        frame_width=1280, frame_height=720, tile_width=768, tile_height=432, stride_x=512, stride_y=288
    )
    assert len(tiles) == 4
    assert (tiles[0].left, tiles[0].top, tiles[0].right, tiles[0].bottom) == (0, 0, 768, 432)
    assert (tiles[3].left, tiles[3].top, tiles[3].right, tiles[3].bottom) == (512, 288, 1280, 720)

    restored = restore_tile_box((10.0, 20.0, 50.0, 60.0), tiles[3], frame_width=1280, frame_height=720)
    assert restored == (522.0, 308.0, 562.0, 348.0)


def test_cross_tile_and_containment_nms() -> None:
    d1 = Detection(0, 3, "motorcycle", 0.85, (100.0, 100.0, 140.0, 180.0))
    d2 = Detection(0, 1, "bicycle", 0.42, (101.0, 102.0, 139.0, 178.0))  # cross-class duplicate
    d3 = Detection(0, 3, "motorcycle", 0.30, (105.0, 140.0, 125.0, 175.0))  # nested wheel sub-box
    d4 = Detection(0, 1, "bicycle", 0.65, (500.0, 300.0, 535.0, 335.0))  # distinct small bike

    merged = merge_tile_detections([d1, d2, d3, d4], iou_threshold=0.45, class_agnostic=True, containment_threshold=0.75)
    assert len(merged) == 2
    assert merged[0] == d1
    assert merged[1] == d4

    # Class-aware mode preserves different class IDs at same location.
    aware = class_aware_nms([d1, d2], iou_threshold=0.45)
    assert len(aware) == 2
