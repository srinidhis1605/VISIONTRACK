"""Unit and integration tests for Module 2 ViT classification and custom attention rollout."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from module2_vit.attention_rollout import (
    compute_attention_rollout,
    compute_last_layer_cls_attention,
)
from module2_vit.classifier import ViTClassifier
from module2_vit.visualize import (
    normalize_relevance_grid,
    render_heatmap_and_overlay,
    run_vit_image_pipeline,
)


def test_attention_rollout_math_and_shape() -> None:
    # 2 layers, batch=1, heads=3, tokens=197 (1 CLS + 14x14 patches)
    torch.manual_seed(42)
    attn_1 = torch.softmax(torch.randn(1, 3, 197, 197), dim=-1)
    attn_2 = torch.softmax(torch.randn(1, 3, 197, 197), dim=-1)

    grid = compute_attention_rollout([attn_1, attn_2], head_fusion="mean")
    assert grid.shape == (14, 14)
    assert np.all(np.isfinite(grid))
    assert np.all(grid >= 0.0)

    last_grid = compute_last_layer_cls_attention([attn_1, attn_2])
    assert last_grid.shape == (14, 14)


def test_constant_grid_normalization_and_overlay_dimensions() -> None:
    const_grid = np.full((14, 14), 0.25, dtype=np.float32)
    norm = normalize_relevance_grid(const_grid)
    assert np.all(norm == 0.0)

    img_bgr = np.full((313, 477, 3), 120, dtype=np.uint8)
    grid = np.arange(196, dtype=np.float32).reshape(14, 14)
    heat, overlay = render_heatmap_and_overlay(img_bgr, grid, alpha=0.45)
    assert heat.shape == img_bgr.shape
    assert overlay.shape == img_bgr.shape


def test_vit_real_model_shapes_and_two_distinct_images(tmp_path: Path) -> None:
    sample_path = Path("data/sample_image.jpg")
    if not sample_path.exists():
        pytest.skip("data/sample_image.jpg not found")

    # 1) Standalone real scooter image
    out_dir_1 = tmp_path / "run1"
    vis_1, cls_1 = run_vit_image_pipeline(sample_path, out_dir_1)
    assert cls_1.num_layers == 12
    assert cls_1.num_heads == 12
    assert cls_1.num_tokens == 197
    assert tuple(cls_1.attentions[0].shape) == (1, 12, 197, 197)
    assert vis_1.grid_shape == (14, 14)
    assert vis_1.prediction_path.exists()
    assert vis_1.heatmap_path.exists()
    assert vis_1.overlay_path.exists()

    orig = cv2.imread(str(sample_path))
    overlay_1 = cv2.imread(str(vis_1.overlay_path))
    assert orig is not None and overlay_1 is not None
    assert overlay_1.shape == orig.shape

    # 2) Contrasting synthetic image -> attention maps must differ from scooter image
    clf = ViTClassifier()
    alt_img = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.circle(alt_img, (240, 120), 45, (0, 200, 255), -1)
    cls_2 = clf.predict_bgr(alt_img)
    grid_1 = normalize_relevance_grid(compute_attention_rollout(cls_1.attentions))
    grid_2 = normalize_relevance_grid(compute_attention_rollout(cls_2.attentions))
    assert not np.allclose(grid_1, grid_2)


def test_integration_crop_selection_and_handoff(tmp_path: Path) -> None:
    from integration.crop_to_vit import extract_crop_from_video, select_clearest_tracks
    from module1_tracking.video_pipeline import TrackSummary

    summaries = {
        1: TrackSummary(
            track_id=1,
            class_name="bicycle",
            hits=4,
            was_confirmed_moving=False,  # stationary -> must be ignored
            best_frame_index=10,
            best_bbox_xyxy=(100.0, 100.0, 200.0, 200.0),
            best_confidence=0.9,
            best_area=10000.0,
            min_width_px=90.0,
            min_height_px=90.0,
        ),
        2: TrackSummary(
            track_id=2,
            class_name="motorcycle",
            hits=12,
            was_confirmed_moving=True,
            best_frame_index=250,
            best_bbox_xyxy=(856.0, 500.0, 906.0, 585.0),
            best_confidence=0.56,
            best_area=4250.0,
            min_width_px=35.0,
            min_height_px=70.0,
        ),
    }
    chosen = select_clearest_tracks(summaries, max_crops=2)
    assert [s.track_id for s in chosen] == [2]

    video_path = Path("data/traffic_720p_10fps.mp4")
    if video_path.exists():
        crop = extract_crop_from_video(video_path, 250, chosen[0].best_bbox_xyxy, padding_px=12)
        assert crop.shape[0] > 80 and crop.shape[1] > 45

