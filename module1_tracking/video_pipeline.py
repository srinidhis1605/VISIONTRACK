"""Module 1 end-to-end video detection, custom tracking, annotation, and benchmarking."""

from __future__ import annotations

import platform
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import psutil
import torch
import ultralytics

from module1_tracking.association import AssociationConfig
from module1_tracking.detector import TwoWheelerDetector
from module1_tracking.geometry import Detection
from module1_tracking.tiling import detect_with_tiling
from module1_tracking.track import CustomMultiObjectTracker, Track, TrackState, TrackerConfig


@dataclass
class TrackSummary:
    """Summary metadata for a completed or active track."""

    track_id: int
    class_name: str
    hits: int
    was_confirmed_moving: bool
    best_frame_index: int
    best_bbox_xyxy: tuple[float, float, float, float]
    best_confidence: float
    best_area: float
    min_width_px: float
    min_height_px: float


@dataclass
class TrackingRunResult:
    """Outputs and measured metrics from running Module 1 on a video."""

    input_video: Path
    output_video: Path
    benchmark_path: Path
    width: int
    height: int
    source_fps: float
    processed_frames: int
    elapsed_seconds: float
    throughput_fps: float
    confirmed_track_ids: list[int]
    suppressed_stationary_ids: list[int]
    small_detection_examples: list[dict[str, object]]
    track_summaries: dict[int, TrackSummary] = field(default_factory=dict)


def _track_color(track_id: int) -> tuple[int, int, int]:
    """Deterministic bright BGR color for a track ID."""
    palette = [
        (0, 220, 0),
        (255, 180, 0),
        (0, 165, 255),
        (255, 80, 180),
        (180, 255, 60),
        (60, 220, 255),
        (220, 120, 255),
        (100, 255, 180),
    ]
    return palette[(track_id - 1) % len(palette)]


def _draw_tracks(
    frame_bgr: np.ndarray,
    confirmed_tracks: list[Track],
    frame_index: int,
    total_frames: int,
) -> np.ndarray:
    """Draw bounding boxes, stable IDs, and short center trails for confirmed moving tracks."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    for track in confirmed_tracks:
        color = _track_color(track.track_id)
        x1, y1, x2, y2 = [int(round(v)) for v in track.bbox_xyxy]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        thickness = 2 if track.state == TrackState.CONFIRMED else 1
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

        # Draw short recent trajectory trail (up to 12 points).
        pts = [(int(round(cx)), int(round(cy))) for _, cx, cy in list(track.center_history)[-12:]]
        for k in range(1, len(pts)):
            cv2.line(vis, pts[k - 1], pts[k], color, 2, cv2.LINE_AA)

        status_suffix = " (pred)" if track.state == TrackState.MISSING else ""
        label = f"ID {track.track_id} {track.class_name}{status_suffix}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 6, y1 - 4)
        cv2.rectangle(vis, (x1, ty - th - 4), (min(w - 1, x1 + tw + 6), ty + 2), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 3, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    hud = f"Frame {frame_index}/{total_frames} | Moving Tracks: {len(confirmed_tracks)}"
    cv2.rectangle(vis, (8, 8), (390, 34), (20, 20, 20), -1)
    cv2.putText(vis, hud, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def _collect_hardware_info() -> dict[str, str]:
    """Collect verified runtime hardware and library metadata."""
    ram_gb = psutil.virtual_memory().total / (1024**3)
    cpu_name = platform.processor() or "Unknown CPU"
    gpu_info = (
        f"CUDA ({torch.cuda.get_device_name(0)})"
        if torch.cuda.is_available()
        else "None (CPU-only execution)"
    )
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": f"{cpu_name} ({psutil.cpu_count(logical=False)} cores / {psutil.cpu_count(logical=True)} threads)",
        "ram_gb": f"{ram_gb:.2f} GB",
        "gpu": gpu_info,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__,
    }


def _summarize_tracks(
    all_tracks: list[Track],
    confirmed_ids: set[int],
) -> tuple[dict[int, TrackSummary], list[int]]:
    """Build per-track summaries (selecting clearest/largest observation) and suppressed IDs."""
    summaries: dict[int, TrackSummary] = {}
    suppressed_stationary_ids: list[int] = []

    for track in all_tracks:
        was_confirmed = track.track_id in confirmed_ids
        if not was_confirmed and track.hits >= track.config.confirm_hits:
            suppressed_stationary_ids.append(track.track_id)

        best_obs = max(
            track.observations,
            key=lambda o: max(0.0, o.bbox_xyxy[2] - o.bbox_xyxy[0])
            * max(0.0, o.bbox_xyxy[3] - o.bbox_xyxy[1])
            * (0.5 + o.confidence),
        )
        min_w = min(max(0.0, o.bbox_xyxy[2] - o.bbox_xyxy[0]) for o in track.observations)
        min_h = min(max(0.0, o.bbox_xyxy[3] - o.bbox_xyxy[1]) for o in track.observations)
        best_area = max(0.0, best_obs.bbox_xyxy[2] - best_obs.bbox_xyxy[0]) * max(
            0.0, best_obs.bbox_xyxy[3] - best_obs.bbox_xyxy[1]
        )
        summaries[track.track_id] = TrackSummary(
            track_id=track.track_id,
            class_name=track.class_name,
            hits=track.hits,
            was_confirmed_moving=was_confirmed,
            best_frame_index=best_obs.frame_index,
            best_bbox_xyxy=best_obs.bbox_xyxy,
            best_confidence=best_obs.confidence,
            best_area=best_area,
            min_width_px=min_w,
            min_height_px=min_h,
        )

    return summaries, sorted(suppressed_stationary_ids)


def run_video_tracking(
    video_path: Path,
    output_path: Path,
    benchmark_path: Path | None = None,
    weights_path: str = "yolo26n.pt",
    conf_threshold: float = 0.18,
    imgsz: int = 960,
    include_full_frame: bool = True,
    tracker_config: TrackerConfig | None = None,
    association_config: AssociationConfig | None = None,
    max_frames: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> TrackingRunResult:
    """Run Module 1 end-to-end on a 720p 10 FPS video and write annotated MP4 + benchmark."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 10.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_w, target_h, target_fps = 1280, 720, 10.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if benchmark_path is None:
        benchmark_path = output_path.parent / "benchmark.txt"
    benchmark_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, target_fps, (target_w, target_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open VideoWriter for: {output_path}")

    detector = TwoWheelerDetector(
        weights_path=weights_path,
        conf_threshold=conf_threshold,
        imgsz=imgsz,
    )
    t_cfg = tracker_config or TrackerConfig(dt=1.0 / target_fps)
    a_cfg = association_config or AssociationConfig()
    tracker = CustomMultiObjectTracker(tracker_config=t_cfg, association_config=a_cfg)

    # One-frame model warm-up prior to timed loop (explicitly documented in benchmark.txt).
    dummy = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    _ = detector.predict_frame(dummy, frame_index=-1)

    confirmed_ids: set[int] = set()
    small_examples: list[dict[str, object]] = []

    processed_frames = 0
    start_time = time.perf_counter()

    try:
        while True:
            if max_frames is not None and processed_frames >= max_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break

            if frame.shape[1] != target_w or frame.shape[0] != target_h:
                frame = cv2.resize(frame, (target_w, target_h))

            detections: list[Detection] = detect_with_tiling(
                frame,
                detector=detector,
                frame_index=processed_frames,
                include_full_frame=include_full_frame,
            )

            for d in detections:
                if d.width <= 42.0 and d.height <= 42.0 and len(small_examples) < 30:
                    small_examples.append(d.to_dict())

            tracker.step(detections)
            confirmed = tracker.get_confirmed_tracks()
            for t in confirmed:
                confirmed_ids.add(t.track_id)

            annotated = _draw_tracks(frame, confirmed, processed_frames, total_frames)
            writer.write(annotated)
            processed_frames += 1

            if progress_callback is not None:
                progress_callback(processed_frames, total_frames)
    finally:
        cap.release()
        writer.release()

    elapsed = time.perf_counter() - start_time
    throughput_fps = processed_frames / elapsed if elapsed > 0 else 0.0

    # Ensure output MP4 uses H.264 (avc1) for native Windows/browser playback when ffmpeg is available.
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        tmp_h264 = output_path.with_name(f"{output_path.stem}_h264{output_path.suffix}")
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(output_path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-profile:v",
                "main",
                "-level",
                "3.1",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
                str(tmp_h264),
            ],
            check=True,
            capture_output=True,
        )
        tmp_h264.replace(output_path)
    except Exception:
        pass

    all_tracks = list(tracker.deleted_tracks) + list(tracker.tracks)
    track_summaries, suppressed_ids = _summarize_tracks(all_tracks, confirmed_ids)
    hw = _collect_hardware_info()

    benchmark_lines = [
        "VisionTrack Module 1 Benchmark Report",
        "====================================",
        f"Input video: {video_path}",
        f"Source dimensions/FPS: {src_w}x{src_h} @ {src_fps:.3f} FPS (reported total frames: {total_frames})",
        f"Output video: {output_path} ({target_w}x{target_h} @ {target_fps:.1f} FPS)",
        f"Detector: {weights_path} (conf={conf_threshold}, imgsz={imgsz}, full_frame+2x2_tiling={include_full_frame})",
        f"Processed frames: {processed_frames}",
        f"Elapsed wall-clock time: {elapsed:.2f} s",
        f"Measured throughput: {throughput_fps:.3f} FPS",
        (
            "Timing scope: includes video frame decode, full-frame + 2x2 overlapping tile "
            "YOLO26n predict() calls, cross-tile NMS, custom Kalman/Hungarian tracking + "
            "moving-only filtering, annotation drawing, and OpenCV mp4v encoding "
            "(post-loop H.264 transcode excluded). 1 dummy frame warm-up performed prior to timer start."
        ),
        f"Confirmed moving track IDs ({len(confirmed_ids)}): {sorted(confirmed_ids)}",
        f"Suppressed stationary candidate IDs ({len(suppressed_ids)}): {suppressed_ids}",
        "",
        "Hardware & Environment:",
        f"  OS: {hw['os']}",
        f"  CPU: {hw['cpu']}",
        f"  RAM: {hw['ram_gb']}",
        f"  GPU: {hw['gpu']}",
        f"  Python: {hw['python']} | PyTorch: {hw['torch']} | Ultralytics: {hw['ultralytics']} | OpenCV: {hw['opencv']}",
    ]
    benchmark_path.write_text("\n".join(benchmark_lines) + "\n", encoding="utf-8")

    return TrackingRunResult(
        input_video=video_path,
        output_video=output_path,
        benchmark_path=benchmark_path,
        width=target_w,
        height=target_h,
        source_fps=src_fps,
        processed_frames=processed_frames,
        elapsed_seconds=elapsed,
        throughput_fps=throughput_fps,
        confirmed_track_ids=sorted(confirmed_ids),
        suppressed_stationary_ids=suppressed_ids,
        small_detection_examples=small_examples,
        track_summaries=track_summaries,
    )
