# VisionTrack — Small Vehicle Detection, Custom Tracking & ViT Visualization

VisionTrack comprises two independently runnable modules with an optional crop hand-off: **Module 1** detects and tracks moving two-wheelers (bicycles and motorcycles) in 720p 10 FPS video using pretrained `yolo26n.pt` and a custom NumPy/SciPy tracker; **Module 2** classifies vehicle images with a pretrained PyTorch Vision Transformer (ViT) and generates a custom attention-rollout overlay without interpretability libraries.

## Setup & Execution

Tested on **Python 3.13.5** (Windows 10, CPU-only). Create a virtual environment and install pinned packages (`requirements.txt` includes the PyTorch CPU index; for GPU, install CUDA PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Model weights (`yolo26n.pt` and `google/vit-base-patch16-224`) download automatically on first run.

```powershell
# Module 1: detect & track moving two-wheelers -> outputs/tracked_video.mp4 + outputs/benchmark.txt
python main.py --mode track --video data/traffic_720p_10fps.mp4 --output outputs/tracked_video.mp4

# Module 2: standalone ViT classification + custom attention rollout on an image
python main.py --mode vit --image data/sample_image.jpg --output-dir outputs/vit_visualizations

# Integrated mode: track video and run ViT on up to 3 clearest moving vehicle crops
python main.py --mode integrate --video data/traffic_720p_10fps.mp4 --output-dir outputs/

# Unit & integration tests (15 tests)
python -m pytest -v tests/
```

## Source Video & Assumptions

- **Source Video**: Urban Tracker `stmarc` sequence ([Jodoin et al., WACV 2014](https://www.jpjodoin.com/urbantracker/dataset.html), academic benchmark dataset; no separate license file is distributed on the dataset page). Normalized from `data/source_video.mp4` (`1280×720`, `29.970 FPS`, `2000` frames, `66.73 s`) via `ffmpeg` (`-vf "fps=10,scale=1280:720"`) to `data/traffic_720p_10fps.mp4` (`1280×720`, `10.000 FPS`, `668` frames, `66.80 s`). Standalone test image `data/sample_image.jpg` is `File:2022 EMMO Hornet X electric moped.jpg` (Wikimedia Commons, CC0).
- **Small Vehicle**: Two-wheelers with a bounding-box side near or below `~40 px` at 720p (observed: `27.2×42.4 px` at frame 280, `30.6×48.2 px` at frame 260, `39.2×73.0 px` at frame 140, `35.1×84.8 px` at frame 240).
- **Fixed Camera & Moving Vehicle**: Assumes a stationary camera (`dt = 0.1 s`). Tracks confirm only after `>= 3` hits in `5` frames **and** smoothed Kalman center displacement `>= 16.0 px` with speed `>= 20.0 px/s` over a `5`-frame (`0.5 s`) window. Parked/stationary objects never confirm (`7` suppressed: `[4, 6, 17, 24, 25, 26, 35]`). Stopped vehicles stay tentative until accelerating (`ID 34`), while confirmed moving vehicles keep their ID across a `15`-frame (`1.5 s`) stop grace period before ending if still parked.

## Detection & Custom Tracking (Module 1)

- **Detection (`detector.py`, `tiling.py`, `geometry.py`)**: Ultralytics `yolo26n.pt` (`model.predict()` only; never `model.track()`), chosen as a lightweight nano COCO detector covering `bicycle` (`1`) and `motorcycle` (`3`) at `conf=0.18`, `imgsz=960`. Each frame runs full-frame plus `2×2` overlapping `768×432` tiles (stride `512×288`, ~33% overlap), restores coordinates to `1280×720`, and merges duplicates via custom NumPy NMS (`iou >= 0.45`, cross-class merging across `{bicycle, motorcycle}`, containment `IoA_min >= 0.75`). Across 34 sampled frames, `full+2×2` increased detections from `11` (`6` with side `<= 40 px`) to `15` (`8` with side `<= 40 px`).
- **Custom Tracker (`kalman_filter.py`, `association.py`, `track.py`)**: Written from scratch in NumPy; SciPy is used **only** for `scipy.optimize.linear_sum_assignment` matching:
  - *Motion model*: 8-state constant-velocity Kalman filter `[cx, cy, w, h, vx, vy, vw, vh]` (`dt = 0.1 s`, Joseph covariance update).
  - *Association*: Cost `0.55*(1 - IoU) + 0.35*norm_center_dist + 0.10*motion_penalty`, gated by `max_center_distance_px = 120.0` (`+20%` per missed frame) and two-wheeler compatibility, rejecting matches with cost `> 0.85`.
  - *Lifecycle*: `TENTATIVE` → `CONFIRMED` (`3/5` hits + motion) → `MISSING` (up to `6` missed frames) → `DELETED` (non-recycled unique IDs).

## ViT Visualization (Module 2) & Integration

Loads `google/vit-base-patch16-224` (`ViTForImageClassification` + `AutoImageProcessor`, `attn_implementation="eager"`). `output_attentions=True` yields `12` layers × `12` heads × `197` tokens (`1` CLS + `14×14` patches). Custom PyTorch rollout averages heads, adds identity (`+ I`), row-normalizes, multiplies layers (`A @ R`), reshapes `R[0, 1:]` to `14×14`, min-max normalizes, bicubic-resizes to input dimensions, and blends a `COLORMAP_JET` overlay (`alpha=0.45`). Rollout shows ViT attention flow, not causal importance or YOLO's detection reason. `--mode vit` runs standalone on any image; `--mode integrate` (`crop_to_vit.py`) passes up to 3 largest confirmed moving crops (`outputs/vehicle_crops/`) through Module 2 (`integration_summary.json`).

## Measured Performance

- **Hardware**: Intel Core i5-7200U @ 2.50 GHz (2 cores / 4 threads), `15.86 GB` RAM, CPU-only (`cuda=False`), Windows 10 Pro.
- **Throughput** (`668` frames, `1280×720 @ 10.0 FPS`, H.264 output): `--mode track` = `758.34 s` (**`0.881 FPS`**); `--mode integrate` = `851.43 s` (**`0.785 FPS`**). Includes decode, 5 `yolo26n.pt` calls/frame, NMS, tracking, drawing, and OpenCV `mp4v` encoding after 1 warm-up frame (post-loop H.264 transcode excluded). Not real-time on CPU.
- **Outputs**: `15/15` pytest tests pass; `14` moving tracks in `outputs/tracked_video.mp4`. Standalone ViT on `sample_image.jpg` predicted `motor scooter, scooter` (`0.6593`). Integrated crops predicted `moped` (`0.4249`, `track_34_frame_258`) and `bicycle-built-for-two` (`0.4033`, `track_50_frame_489`; `0.4802`, `track_2_frame_4`).

## Limitations & Next Steps

1. **Missed overhead cyclists**: `yolo26n.pt` misses foreshortened/small cyclists (e.g., frame 30 behind `ID 2`, frame 530 top-left lane).
2. **Pedestrian false tracks**: At `conf=0.18`, walking pedestrians occasionally trigger `bicycle`/`motorcycle` tracks (`ID 21`, `ID 23` at frame 135; `ID 43` at frame 285).
3. **CPU speed & ImageNet labels**: 5 `imgsz=960` passes/frame runs `< 1 FPS` on CPU, and ImageNet-1K lacks a city-bicycle label (`tandem bicycle` on single-rider crops).

*Next week*: hand-label a `stmarc` subset to tune confidence/NMS, run tiling only on motion-gated ROIs for CPU speed, and add appearance histogram similarity to gating.
