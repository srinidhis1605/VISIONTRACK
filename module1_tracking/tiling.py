"""Overlapping image tiling, coordinate restoration, and cross-tile NMS."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from module1_tracking.detector import TwoWheelerDetector
from module1_tracking.geometry import Detection, merge_tile_detections


@dataclass(frozen=True)
class TileSpec:
    """Pixel crop region in the original frame."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


def generate_overlapping_tiles(
    frame_width: int = 1280,
    frame_height: int = 720,
    tile_width: int = 768,
    tile_height: int = 432,
    stride_x: int = 512,
    stride_y: int = 288,
) -> list[TileSpec]:
    """Generate a 2x2 (or grid) overlapping tile layout covering the entire frame."""
    tile_w = min(tile_width, frame_width)
    tile_h = min(tile_height, frame_height)

    xs: list[int] = [0]
    while xs[-1] + tile_w < frame_width:
        next_x = min(xs[-1] + stride_x, frame_width - tile_w)
        if next_x == xs[-1]:
            break
        xs.append(next_x)

    ys: list[int] = [0]
    while ys[-1] + tile_h < frame_height:
        next_y = min(ys[-1] + stride_y, frame_height - tile_h)
        if next_y == ys[-1]:
            break
        ys.append(next_y)

    tiles: list[TileSpec] = []
    for top in ys:
        for left in xs:
            tiles.append(TileSpec(left=left, top=top, right=left + tile_w, bottom=top + tile_h))
    return tiles


def restore_tile_box(
    box_xyxy: tuple[float, float, float, float],
    tile: TileSpec,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    frame_width: int = 1280,
    frame_height: int = 720,
) -> tuple[float, float, float, float]:
    """Restore tile-local xyxy coordinates back to original frame coordinates."""
    x1_tile, y1_tile, x2_tile, y2_tile = box_xyxy
    x1 = float(np.clip(x1_tile / scale_x + tile.left, 0.0, float(frame_width)))
    y1 = float(np.clip(y1_tile / scale_y + tile.top, 0.0, float(frame_height)))
    x2 = float(np.clip(x2_tile / scale_x + tile.left, 0.0, float(frame_width)))
    y2 = float(np.clip(y2_tile / scale_y + tile.top, 0.0, float(frame_height)))
    return (x1, y1, x2, y2)


def detect_with_tiling(
    frame_bgr: np.ndarray,
    detector: TwoWheelerDetector,
    frame_index: int = 0,
    tile_width: int = 768,
    tile_height: int = 432,
    stride_x: int = 512,
    stride_y: int = 288,
    merge_iou_threshold: float = 0.45,
    include_full_frame: bool = True,
) -> list[Detection]:
    """Run detector on overlapping tiles (and optionally full frame) and merge with NMS."""
    frame_h, frame_w = frame_bgr.shape[:2]
    tiles = generate_overlapping_tiles(
        frame_width=frame_w,
        frame_height=frame_h,
        tile_width=tile_width,
        tile_height=tile_height,
        stride_x=stride_x,
        stride_y=stride_y,
    )

    all_detections: list[Detection] = []
    if include_full_frame:
        all_detections.extend(detector.predict_frame(frame_bgr, frame_index=frame_index))

    for tile in tiles:
        crop = frame_bgr[tile.top : tile.bottom, tile.left : tile.right]
        tile_dets = detector.predict_frame(crop, frame_index=frame_index)
        for det in tile_dets:
            restored_box = restore_tile_box(
                det.bbox_xyxy,
                tile=tile,
                scale_x=1.0,
                scale_y=1.0,
                frame_width=frame_w,
                frame_height=frame_h,
            )
            all_detections.append(
                Detection(
                    frame_index=frame_index,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    bbox_xyxy=restored_box,
                )
            )

    return merge_tile_detections(
        all_detections,
        iou_threshold=merge_iou_threshold,
        class_agnostic=True,
        containment_threshold=0.75,
    )


def draw_detections_debug(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    color: tuple[int, int, int] = (0, 255, 255),
) -> np.ndarray:
    """Draw detection bounding boxes, class names, confidence, and pixel dimensions."""
    vis = frame_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        w_px, h_px = int(round(det.width)), int(round(det.height))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} {det.confidence:.2f} {w_px}x{h_px}"
        cv2.putText(
            vis,
            label,
            (x1, max(14, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return vis
