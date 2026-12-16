"""Integration: Select clearest confirmed moving vehicle track crops and run Module 2 ViT."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2

from module1_tracking.video_pipeline import TrackSummary, TrackingRunResult, run_video_tracking
from module2_vit.classifier import DEFAULT_VIT_MODEL_ID, ViTClassifier
from module2_vit.visualize import run_vit_on_image_array


@dataclass(frozen=True)
class IntegratedCropResult:
    """Metadata linking a Module 1 confirmed track crop to Module 2 ViT outputs."""

    track_id: int
    frame_index: int
    tracker_class: str
    crop_path: Path
    crop_size_wh: tuple[int, int]
    vit_label: str
    vit_confidence: float
    prediction_path: Path
    heatmap_path: Path
    overlay_path: Path
    comparison_path: Path


def select_clearest_tracks(
    track_summaries: dict[int, TrackSummary],
    max_crops: int = 3,
    min_crop_dim_px: float = 24.0,
) -> list[TrackSummary]:
    """Select confirmed moving tracks with the largest/clearest observations."""
    eligible = [
        summary
        for summary in track_summaries.values()
        if summary.was_confirmed_moving
        and (summary.best_bbox_xyxy[2] - summary.best_bbox_xyxy[0]) >= min_crop_dim_px
        and (summary.best_bbox_xyxy[3] - summary.best_bbox_xyxy[1]) >= min_crop_dim_px
    ]
    if not eligible:
        eligible = [s for s in track_summaries.values() if s.was_confirmed_moving]

    eligible.sort(
        key=lambda s: (s.best_area * (0.5 + s.best_confidence), s.hits),
        reverse=True,
    )
    return eligible[: max(1, max_crops)]


def extract_crop_from_video(
    video_path: Path,
    frame_index: int,
    bbox_xyxy: tuple[float, float, float, float],
    padding_px: int = 12,
) -> cv2.typing.MatLike:
    """Read a specific frame from video_path and crop around bbox_xyxy with padding."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        if not ret or frame is None:
            raise RuntimeError(f"Failed to read frame {frame_index} from {video_path}")
        if frame.shape[1] != 1280 or frame.shape[0] != 720:
            frame = cv2.resize(frame, (1280, 720))

        h, w = frame.shape[:2]
        x1 = max(0, int(round(bbox_xyxy[0])) - padding_px)
        y1 = max(0, int(round(bbox_xyxy[1])) - padding_px)
        x2 = min(w, int(round(bbox_xyxy[2])) + padding_px)
        y2 = min(h, int(round(bbox_xyxy[3])) + padding_px)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid crop coordinates: {(x1, y1, x2, y2)}")
        return frame[y1:y2, x1:x2].copy()
    finally:
        cap.release()


def run_crop_handoff(
    video_path: Path,
    track_result: TrackingRunResult,
    output_dir: Path,
    max_crops: int = 3,
    padding_px: int = 12,
    vit_model_id: str = DEFAULT_VIT_MODEL_ID,
) -> list[IntegratedCropResult]:
    """Run Module 2 ViT + attention rollout on selected confirmed track crops."""
    crops_dir = output_dir / "vehicle_crops"
    vit_dir = output_dir / "vit_visualizations"
    crops_dir.mkdir(parents=True, exist_ok=True)
    vit_dir.mkdir(parents=True, exist_ok=True)

    selected = select_clearest_tracks(track_result.track_summaries, max_crops=max_crops)
    if not selected:
        return []

    classifier = ViTClassifier(model_id=vit_model_id)
    results: list[IntegratedCropResult] = []

    for summary in selected:
        crop_bgr = extract_crop_from_video(
            video_path=video_path,
            frame_index=summary.best_frame_index,
            bbox_xyxy=summary.best_bbox_xyxy,
            padding_px=padding_px,
        )
        stem = f"track_{summary.track_id}_frame_{summary.best_frame_index}"
        crop_path = crops_dir / f"{stem}.jpg"
        cv2.imwrite(str(crop_path), crop_bgr)

        vis_res, _ = run_vit_on_image_array(
            image_bgr=crop_bgr,
            output_dir=vit_dir,
            stem=stem,
            classifier=classifier,
            extra_metadata={
                "source_video": str(video_path),
                "track_id": summary.track_id,
                "frame_index": summary.best_frame_index,
                "tracker_class": summary.class_name,
                "crop_path": str(crop_path),
                "explanation_scope": (
                    "ViT attention rollout explains the ViT classifier's processing of this crop, "
                    "not the YOLO detector's original detection decision."
                ),
            },
        )
        ch, cw = crop_bgr.shape[:2]
        results.append(
            IntegratedCropResult(
                track_id=summary.track_id,
                frame_index=summary.best_frame_index,
                tracker_class=summary.class_name,
                crop_path=crop_path,
                crop_size_wh=(cw, ch),
                vit_label=vis_res.predicted_label,
                vit_confidence=vis_res.confidence,
                prediction_path=vis_res.prediction_path,
                heatmap_path=vis_res.heatmap_path,
                overlay_path=vis_res.overlay_path,
                comparison_path=vis_res.comparison_path,
            )
        )

    summary_payload = [
        {
            "track_id": r.track_id,
            "frame_index": r.frame_index,
            "tracker_class": r.tracker_class,
            "crop_path": str(r.crop_path),
            "crop_size_wh": list(r.crop_size_wh),
            "vit_label": r.vit_label,
            "vit_confidence": r.vit_confidence,
            "prediction_path": str(r.prediction_path),
            "heatmap_path": str(r.heatmap_path),
            "overlay_path": str(r.overlay_path),
        }
        for r in results
    ]
    (vit_dir / "integration_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    return results


def run_integrated_pipeline(
    video_path: Path,
    output_dir: Path,
    max_crops: int = 3,
    padding_px: int = 12,
    max_frames: int | None = None,
) -> tuple[TrackingRunResult, list[IntegratedCropResult]]:
    """Run Module 1 video tracking and hand off selected track crops to Module 2."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tracked_video = output_dir / "tracked_video.mp4"
    benchmark_path = output_dir / "benchmark.txt"

    def _on_progress(done: int, total: int) -> None:
        if done == total or done % 50 == 0:
            print(f"[integrate] tracked {done}/{total} frames", flush=True)

    track_res = run_video_tracking(
        video_path=video_path,
        output_path=tracked_video,
        benchmark_path=benchmark_path,
        max_frames=max_frames,
        progress_callback=_on_progress,
    )
    crop_results = run_crop_handoff(
        video_path=video_path,
        track_result=track_res,
        output_dir=output_dir,
        max_crops=max_crops,
        padding_px=padding_px,
    )
    return track_res, crop_results
