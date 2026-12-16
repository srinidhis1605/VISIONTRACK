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
        raise NotImplementedError("Module 1 tracking pipeline is not implemented yet.")

    if args.mode == "vit":
        if args.image is None:
            parser.error("--image is required when --mode vit is selected.")
        raise NotImplementedError("Module 2 ViT attention rollout pipeline is not implemented yet.")

    if args.mode == "integrate":
        if args.video is None:
            parser.error("--video is required when --mode integrate is selected.")
        raise NotImplementedError("Integration pipeline is not implemented yet.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
