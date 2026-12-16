"""VisionTrack CLI entrypoint.

Supports three modes defined in the VisionTrack implementation specification:
- track: Module 1 small-vehicle detection and custom multi-object tracking on video.
- vit: Module 2 standalone ViT image classification and custom attention rollout.
- integrate: End-to-end Module 1 tracking with selected track crop hand-off to Module 2.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for VisionTrack."""
    parser = argparse.ArgumentParser(
        prog="visiontrack",
        description="VisionTrack: Small Vehicle Detection & Tracking with ViT Attention Visualization.",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["track", "vit", "integrate"],
        help="Execution mode: 'track' (Module 1), 'vit' (Module 2), or 'integrate' (Module 1 + Module 2).",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Input 720p 10 FPS video path (used in 'track' and 'integrate' modes).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/tracked_video.mp4"),
        help="Output annotated video path (used in 'track' mode).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Input standalone image path (used in 'vit' mode).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for visualizations or integrated outputs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the selected VisionTrack mode."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == "track":
        if args.video is None:
            parser.error("--video is required when --mode track is selected.")
        from module1_tracking.video_pipeline import run_video_tracking

        def _on_progress(done: int, total: int) -> None:
            if done == total or done % 50 == 0:
                print(f"[track] processed {done}/{total} frames", flush=True)

        result = run_video_tracking(
            video_path=args.video,
            output_path=args.output,
            benchmark_path=args.output.parent / "benchmark.txt",
            progress_callback=_on_progress,
        )
        print(
            f"Processed {result.processed_frames} frames in {result.elapsed_seconds:.2f}s "
            f"({result.throughput_fps:.2f} FPS)"
        )
        print(f"Confirmed moving track IDs: {result.confirmed_track_ids}")
        print(f"Suppressed stationary IDs: {result.suppressed_stationary_ids}")
        print(f"Annotated video saved to: {result.output_video}")
        print(f"Benchmark saved to: {result.benchmark_path}")
        return 0

    if args.mode == "vit":
        if args.image is None:
            parser.error("--image is required when --mode vit is selected.")
        from module2_vit.visualize import run_vit_image_pipeline

        out_dir = args.output_dir if args.output_dir is not None else Path("outputs/vit_visualizations")
        vis_res, cls_out = run_vit_image_pipeline(image_path=args.image, output_dir=out_dir)
        print(
            f"ViT prediction: {vis_res.predicted_label} ({vis_res.confidence:.4f}) | "
            f"tokens={cls_out.num_tokens}, layers={cls_out.num_layers}, grid={vis_res.grid_shape}"
        )
        print(f"Saved prediction: {vis_res.prediction_path}")
        print(f"Saved heatmap:    {vis_res.heatmap_path}")
        print(f"Saved overlay:    {vis_res.overlay_path}")
        return 0

    if args.mode == "integrate":
        if args.video is None:
            parser.error("--video is required when --mode integrate is selected.")
        from integration.crop_to_vit import run_integrated_pipeline

        out_dir = args.output_dir if args.output_dir is not None else Path("outputs")
        track_res, crop_results = run_integrated_pipeline(
            video_path=args.video,
            output_dir=out_dir,
        )
        print(
            f"Processed {track_res.processed_frames} frames in {track_res.elapsed_seconds:.2f}s "
            f"({track_res.throughput_fps:.2f} FPS)"
        )
        print(f"Confirmed moving track IDs: {track_res.confirmed_track_ids}")
        for cr in crop_results:
            print(
                f"Crop track_{cr.track_id}_frame_{cr.frame_index} ({cr.crop_size_wh[0]}x{cr.crop_size_wh[1]}) "
                f"-> ViT: {cr.vit_label} ({cr.vit_confidence:.4f}) | overlay: {cr.overlay_path}"
            )
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
