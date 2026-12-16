# VisionTrack — Small Vehicle Detection, Custom Tracking & ViT Attention Visualization

VisionTrack combines two independently runnable modules with an optional crop hand-off: **Module 1** detects and tracks moving two-wheelers (bicycles and motorcycles) in 720p 10 FPS traffic video using pretrained Ultralytics `yolo26n.pt` (`model.predict()` only) with 2x2 overlapping tiling and a custom NumPy Kalman + SciPy Hungarian tracker with fixed-camera moving-only filtering; **Module 2** runs pretrained `google/vit-base-patch16-224` in PyTorch (`attn_implementation="eager"`) with a custom PyTorch attention rollout implementation (no Grad-CAM/Captum/torchcam) to produce classification predictions and aligned attention overlays on standalone images or selected confirmed track crops.

## Environment & Setup

Tested with **Python 3.13.5** on Windows 10 (CPU-only). Install PyTorch for your hardware first, then the pinned dependencies in `requirements.txt`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Model weights (`yolo26n.pt` and Hugging Face `google/vit-base-patch16-224`) download automatically on first run.

### Verified Run Commands

```powershell
# Module 1: track moving two-wheelers and write annotated 720p 10 FPS video + benchmark
python main.py --mode track --video data/traffic_720p_10fps.mp4 --output outputs/tracked_video.mp4

# Module 2: standalone ViT classification + custom attention rollout on an image
python main.py --mode vit --image data/sample_image.jpg --output-dir outputs/vit_visualizations

# Integration: run Module 1 and pass clearest confirmed moving track crops to Module 2
python main.py --mode integrate --video data/traffic_720p_10fps.mp4 --output-dir outputs/

# Unit & integration tests
pytest -v tests/
```

## Module 1 — Video Data, Detection & Custom Tracker

- **Source & Preprocessing**: Urban Tracker `stmarc` fixed elevated intersection sequence ([Jodoin et al., WACV 2014](https://www.jpjodoin.com/urbantracker/dataset.html)), converted to `data/source_video.mp4` (`1280x720`, `29.97 FPS`, `2000` frames, `66.73 s`) and downsampled via `ffmpeg` (`-vf "fps=10,scale=1280:720"`) to `data/traffic_720p_10fps.mp4` (`1280x720`, `10.000 FPS`, `668` frames, `66.80 s`). Standalone sample image `data/sample_image.jpg` is a CC0 moped photograph (`File:2022 EMMO Hornet X electric moped.jpg`, Wikimedia Commons).
- **Non-trivial Conditions**: Tree-canopy occlusion, vehicles entering/exiting, crossing traffic, temporary red-light stops followed by acceleration, and stationary pedestrians/road clutter.
- **Definitions of "Small" and "Moving"**:
  - *Small*: Two-wheelers near or under `~40 px` width/side in 720p (observed examples: `27.2x42.4 px` at frame 280, `33.9x40.1 px` at frame 130, `33.3x69.8 px` at frame 210, `35.1x84.8 px` at frame 240).
  - *Moving*: Fixed-camera assumption (`dt = 0.1 s`). A candidate confirms only after `>= 3` hits within `5` frames **and** smoothed Kalman center net displacement `>= 16.0 px` with speed `>= 20.0 px/s` over a `5`-frame (`0.5 s`) window, suppressing detector jitter and parked objects. A stopped-then-moving vehicle stays tentative until moving; a confirmed vehicle pausing temporarily retains its ID for a `15`-frame (`1.5 s`) stop grace period before ending if it remains stationary.
- **Detector & Small-Object Tiling**: `yolo26n.pt` (`model.predict()` only; COCO `bicycle=1`, `motorcycle=3`; `conf=0.18`, `imgsz=960`). Each frame runs full-frame inference plus 4 overlapping `768x432` tiles (stride `512x288`, ~33% overlap), restores coordinates to `1280x720`, and merges cross-tile and cross-class (`bicycle`/`motorcycle`) duplicates plus nested sub-boxes (`IoA >= 0.75`, `IoU >= 0.45`) with custom NumPy NMS. On 13 sampled frames (`conf=0.15`), `full+2x2` increased detections from `9` (full-frame) to `14`.
- **Custom Tracker (`kalman_filter.py`, `association.py`, `track.py`)**: 8-state NumPy constant-velocity Kalman filter (`[cx, cy, w, h, vx, vy, vw, vh]`, Joseph covariance update); cost matrix `0.55*(1 - IoU) + 0.35*norm_center_dist + 0.10*motion_penalty` with distance gating (`120 px`, growing `20%` per missed frame) and two-wheeler cross-class compatibility; optimal assignment via `scipy.optimize.linear_sum_assignment` only; `Tentative`/`Confirmed`/`Missing`/`Deleted` lifecycle (`max_missed_frames=6`) with strictly monotonic non-recycled track IDs.

## Module 2 — Pretrained ViT & Custom Attention Rollout

- **Model & Tokens**: `google/vit-base-patch16-224` (`ViTForImageClassification` + `AutoImageProcessor`, `attn_implementation="eager"`). Verified tensor shapes: `12` layers, `12` heads, `197` tokens (`1` CLS + `14x14` patches of `16x16` px).
- **Custom Rollout (`attention_rollout.py`, `visualize.py`)**: Per layer, average across heads (`mean`), add identity residual (`+ I`), row-normalize, accumulate `R = A @ R`, extract `R[0, 1:]`, reshape to `14x14`, safe min-max normalize, bicubic resize to exact input dimensions, apply `COLORMAP_JET`, and blend (`alpha=0.45`). Rollout visualizes attention flow inside the ViT classifier—it is **not** causal feature proof and does not explain YOLO's detection decision.

## Results & Measured Throughput

- **Module 1 Outputs**: [outputs/tracked_video.mp4](outputs/tracked_video.mp4) (`1280x720`, `10.0 FPS`, `668` frames) and [outputs/benchmark.txt](outputs/benchmark.txt). Confirmed moving track IDs (`14`): `[2, 5, 12, 20, 21, 23, 32, 34, 39, 42, 43, 46, 50, 54]`. Suppressed stationary candidates (`7`): `[4, 6, 17, 24, 25, 26, 35]`.
- **Module 2 Standalone (`data/sample_image.jpg`, `960x432`)**: Predicted `motor scooter, scooter` (`0.6593`, #2 `moped` `0.3389`); saved [outputs/vit_visualizations/prediction.json](outputs/vit_visualizations/prediction.json), `attention_map.png`, `overlay.png` (`960x432`), and `comparison.png`.
- **Integrated Crop Hand-off (`outputs/vehicle_crops/`, `outputs/vit_visualizations/integration_summary.json`)**:
  - `track_34_frame_258.jpg` (`95x103`, scooter) -> `moped` (`0.4249`)
  - `track_50_frame_489.jpg` (`103x81`, cyclist) -> `bicycle-built-for-two, tandem bicycle, tandem` (`0.4033`)
  - `track_2_frame_4.jpg` (`110x87`, cyclist) -> `bicycle-built-for-two, tandem bicycle, tandem` (`0.4802`)
- **Measured Hardware & Throughput**:
  - Hardware: Intel Core i5-7200U @ 2.50 GHz (2 cores / 4 threads), 15.86 GB RAM, CPU-only (`cuda=False`), Windows 10 Pro.
  - `--mode track`: `668` frames in `705.54 s` = **`0.947 FPS`**.
  - `--mode integrate`: `668` frames in `637.70 s` = **`1.048 FPS`** (timing covers decode, full+2x2 tiled `yolo26n.pt` inference, NMS, tracking, drawing, and MP4 encode after 1 warm-up frame).

## Observed Failure Modes & Next Steps

1. **Pretrained COCO Misses on Tiny/Overhead Cyclists**: In frame 30 (`traffic_720p_10fps.mp4`), a trailing cyclist riding adjacent to `ID 2` is missed by `yolo26n.pt` because overhead foreshortening reduces the bike profile below COCO recall thresholds.
2. **Low-Confidence Static False Positives & Cross-Class Flicker**: At `conf=0.18`, `yolo26n.pt` occasionally triggers on sidewalk pedestrians/manholes (`38x31` `bicycle` at frame 230, suppressed by the motion filter) and flips overhead cyclists between `bicycle` and `motorcycle`.
3. **CPU Throughput Bottleneck & ImageNet Label Mismatch**: Running 5 `imgsz=960` YOLO passes/frame limits CPU speed to `~1.0 FPS`, and ViT ImageNet-1K lacks a generic city-bicycle class (predicting `tandem bicycle` on single-rider crops).

*With another week*: (1) build a small hand-labeled evaluation split on `stmarc` to tune confidence/tiling vs. recall; (2) test a lightweight fine-tuned two-wheeler detector or motion-gated ROI proposal to avoid running 5 full detector passes per frame on CPU; (3) extend occlusion recovery with simple appearance/histogram similarity gating.
