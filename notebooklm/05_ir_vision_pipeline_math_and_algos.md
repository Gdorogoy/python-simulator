# Chapter 05: IR Vision Pipeline — Math, Algorithms & Cross-Project Intuition

_Project: `python-simulator` | Commit: `f76633b766bd` | Analyzed files: `190`_

## First-Principles IR Vision Pipeline: All 9 Algorithms, Math & Intuition

This chapter covers the complete multi-stage detection, tracking, and track-level identification architecture in `app/vision/` (using `VisionConfig` defaults from `app/vision/config.py`, plus the trained `runs/detect/runs/vision/ir_500_v1/weights/best.pt` and `identifier.json` models).

---

### Algorithm 1: Camera Motion Compensation (ORB + RANSAC Homography)
- **File**: `app/vision/motion.py` (`align_prev_frame`)
- **Problem**: If the camera pans/tilts (`v_cam != 0`), background clouds and trees move in image coordinates, causing naive frame-differencing to light up the entire sky.
- **Math**:
  1. Detect up to `nfeatures` ORB keypoints in `I_{t-1}` and `I_t`.
  2. Match binary descriptors with Hamming distance (`BFMatcher`, ratio/top matches).
  3. Fit a `3x3` projective homography `H` via **RANSAC** (`cv2.findHomography(..., cv2.RANSAC)`), which tolerates outlier moving foreground targets because `>90%` of pixels belong to the static background.
  4. Warp `I_{t-1}` into `I_t`'s coordinate frame: `I'_{t-1}(x) = I_{t-1}(H^{-1} x)`.
- **Intuition & Reuse**: Works whenever background occupies most of the frame and scene depth is large (aerial, maritime, security cameras).

### Algorithm 2: 3-Frame Temporal Difference (Ghost Cancellation)
- **File**: `app/vision/motion.py` (`IRMotionDetector`)
- **Problem**: A single 2-frame difference `|I_t - I_{t-1}|` lights up **two** blobs for one moving drone: where the drone **is now** (`t`) and the uncovered background where it **used to be** (`t-1`) — the classic "double-exposure ghost"!
- **Math**:
  Compute two aligned differences (using frames separated by `temporal_dt_s = 0.10 s`):
  ```text
  D_1 = |I_t - I'_{t-1}|
  D_2 = |I_t - I'_{t-2}|
  M_t = min(D_1, D_2)   (element-wise pixel minimum)
  ```
- **Worked Trace**:
  Suppose a bright drone (`240`) moves right on a dark sky (`35`):
  - At `x_old` (where it was at `t-1`): `I_t = 35`, `I'_{t-1} = 240`, `I'_{t-2} = 35` -> `D_1 = 205`, `D_2 = 0` -> `min(205, 0) = 0`! **Ghost cancelled!**
  - At `x_now` (where it is at `t`): `I_t = 240`, `I'_{t-1} = 35`, `I'_{t-2} = 35` -> `D_1 = 205`, `D_2 = 205` -> `min(205, 205) = 205`! **True current position survives!**
- **Failure Mode**: If the target moves slower than `1 px` per `temporal_dt_s`, `I_t` overlaps `I'_{t-1}` and `M_t` shrinks (compensated by YOLO). Threshold `M_t` + morphological open/close -> connected components -> normalized motion boxes.

### Algorithm 3: Sub-Sampled / Multi-Threshold YOLO11s Detector
- **File**: `app/vision/detector.py`, `app/vision/config.py`
- **Idea**: Run YOLO11s (`img_size=1024`) with a low candidate threshold `yolo_conf_low = 0.10` so distant `3-6 px` targets aren't discarded before temporal fusion, while high-confidence hits (`>= yolo_conf_high = 0.45`) can stand alone.
- **Training note**: On `yolo_fused_v1` (60 epochs), YOLO11s achieved `all P=0.944, R=0.818, mAP50=0.842`, `quad P=0.953, R=0.978, mAP50=0.972`, `bird P=0.935, R=0.659, mAP50=0.711`. Birds are harder per-frame (`R=0.659`) because small distant birds look like tiny gray blobs—which is why Stage 4 exists!

### Algorithm 4: Weighted Sensor Fusion & Wake Suppression
- **File**: `app/vision/fusion.py` (`fuse_detections`, `_claim_wake`)
- **Math**:
  Pair YOLO boxes `Y` and Motion boxes `M` via greedy/IoU + center-distance matching (`iou_thresh = 0.25`):
  ```text
  S_fused = (1 - fusion_alpha) * p_Y + fusion_alpha * p_M   (fusion_alpha = 0.40)
  ```
  Wait: why `0.60 * p_Y + 0.40 * p_M`? Because YOLO provides semantic class + tight box (`60%`), while Motion catches cold/tiny moving blobs (`40%`). A detection is kept if `S_fused >= confirm_thresh` (`0.50`) or single-sensor `p_Y >= yolo_conf_high`.
- **Wake Suppression (`_claim_wake`)**:
  Even with 3-frame min-diff, video compression (`mp4v`) ringing and slight motion blur can leave residual motion fragments behind a fast-moving box. `_claim_wake` suppresses unmatched motion boxes lying within `max(1.6 * max(w, h), 0.035)` normalized units of a matched YOLO/fused box so they don't spawn phantom `track_id=2` trailing tracks!

### Algorithm 5: Cascaded Hungarian Association + Alpha-Beta Kalman Tracker
- **File**: `app/vision/tracker.py` (`KalmanTrackManager`, `TrackState`)
- **Why Cascaded Matching?**
  If you match all detections to all tracks in one cost matrix, a noisy unconfirmed motion blip can steal a confirmed drone's track. Instead:
  1. **Predict** each track's state `(cx, cy)` forward by `dt * (vx, vy)`.
  2. **Stage A (Semantic / Confirmed)**: Solve linear assignment (`scipy.optimize.linear_sum_assignment` — Hungarian algorithm) between existing tracks and detections with class compatibility + distance gate (`track_match_dist_norm = 0.06`).
  3. **Stage B (Motion / Remaining)**: Match remaining unmatched detections to remaining tracks by pure spatial distance.
  4. **Alpha-Beta State Update**:
     ```text
     r = z_t - x_pred
     x_new = x_pred + alpha * r
     v_new = v_pred + (beta / dt) * r
     ```
  5. **Lifecycle (`tentative -> confirmed -> coasting -> deleted`)**:
     - Needs `hits >= track_min_hits` (`3` frames) to become `confirmed` (suppresses 1-frame noise).
     - Survives up to `coast_max_s = 2.0 s` without detections (`coasting`) before deletion, preserving `track_id` through brief clouds/occlusions.

### Algorithm 6: Hysteresis Class Stabilizer (EMA + Margin + Streak)
- **File**: `app/vision/tracker.py` (`ClassStabilizer`)
- **Problem**: Single-frame YOLO flips `quad -> bird -> quad -> bird` mid-flight whenever aspect ratio or background noise twitches.
- **Math**:
  Maintain a probability vector `P_t` over classes:
  ```text
  P_t = (1 - beta) * P_{t-1} + beta * p_obs     (beta = 0.20, so 80% memory, 20% new evidence)
  ```
  Suppose current locked label is `c_lock`. A switch to `c_new != c_lock` ONLY happens if **both**:
  1. **Margin gate**: `P_t[c_new] >= P_t[c_lock] + class_switch_margin` (`+0.20`), AND
  2. **Streak gate**: Condition (1) holds for `class_switch_streak = 5` consecutive frames!
- **Intuition**: Even if YOLO is 100% wrong for 2 frames (`0.20` weight each), `P_t` barely nudges and the `5`-frame streak resets to `0` as soon as YOLO recovers. Zero mid-flight flicker!

### Algorithm 7: Stage 4 Track-Level Feature Extractor (12 Kinematic & Radiometric Features)
- **File**: `app/vision/identifier.py` (`TrackFeatureExtractor`, `IDENTIFIER_FEATURE_NAMES`)
- **Core Idea**: Instead of classifying a single `8x8 px` frame, wait `2.0 - 5.0 s` (`id_min_window_s = 2.0`, `id_max_window_s = 5.0`) to accumulate a trajectory + thermal history, then extract **12 physics-grounded features**:
  1. `yolo_quad_vote`, `yolo_bird_vote`: Time-averaged YOLO confidence votes per track.
  2. `flock_neighbors_mean`: Mean number of peer tracks within `id_flock_radius_norm = 0.15` (birds often flock; solo intercept/recon quads rarely fly in tight 5-target flocks).
  3. `speed_median`, `speed_cv`: Median image-plane speed and coefficient of variation (`std / mean`). Birds flap/glide/gust (higher `speed_cv`); quads cruise smoothly.
  4. `turn_rate_rms`, `path_straightness`: RMS heading change rate and `net_displacement / total_path_length in [0, 1]`.
  5. `vert_bob_rms`: Vertical oscillation RMS around smoothed trajectory (flapping wingbeat / bobbing signature).
  6. `aspect_ratio_cv`: Variation of `w / h` over time (flapping wings oscillate bounding box aspect ratio).
  7. `box_size_px_median`: Median pixel scale.
  8. `thermal_contrast_abs`, `thermal_contrast_cv`: Radiometric SNR against local background ring:
     ```text
     contrast = max(|p95 - bg|, |p05 - bg|) / (bg_spread + 1.0)
     ```
     **Why `max(|p95 - bg|, |p05 - bg|)`?** Using both `p95` (95th percentile) and `p05` (5th percentile) handles **both White-Hot and Black-Hot IR polarities** automatically, while dividing by `bg_spread + 1.0` normalizes for sensor gain/contrast!

### Algorithm 8: Balanced L2 Logistic Regression TrackIdentifier
- **File**: `app/vision/identifier.py` (`TrackIdentifier`)
- **Math**:
  Standardize features `z = (x - mu) / sigma`, then predict `P(quad | z) = sigmoid(w^T z + b)` trained with L-BFGS / gradient descent minimizing class-balanced binary cross-entropy + L2 weight decay `0.5 * lambda * ||w||^2`.
- **Why Logistic Regression instead of a deep MLP?**
  - **Interpretable weights** (we can literally read the model's brain: on `yolo_fused_v1`, `train_acc=1.0` on 1,358 tracks, `val_acc=0.9685` on 222 tracks with `quad 106/106`, `bird 109/116`, weights `yolo_quad_vote=+3.262`, `yolo_bird_vote=-3.056`, `flock_neighbors_mean=-1.576`, `thermal_contrast_abs=+0.631`).
  - **Tiny & fast**: Sub-millisecond inference, immune to overfitting on ~1k tracks, zero GPU dependency.
- **Stage 4 Integration (`app/vision/pipeline.py`)**: Once a track has `>= id_min_window_s` (`2.0 s`), `TrackIdentifier` emits a calibrated class probability into a per-track Stage 4 `ClassStabilizer` (`source="stage4"`).

### Algorithm 9: Per-Clip `>= 75%` Pass-Gate Bucket Evaluator
- **File**: `app/vision/eval_buckets.py` (`evaluate_clip`, `evaluate_clips_by_bucket`)
- **Why Frame Accuracy Lies**: If a 30-frame clip has 10 background bird frames and 20 target frames, frame-level accuracy weights clips unevenly and hides mid-flight label flips.
- **Clip Pass-Gate Rule**: A clip passes only if `correct_frames / eval_frames >= clip_pass_frame_frac` (`0.75`), reported separately across all 4 range buckets (`300-800m`, `800-1200m`, `1200-2000m`, `2000-3500m`).


---

## Layer Catalog: Vision Pipeline (`layer:vision-pipeline`)

IR-only 1024x1024 object detection, ego-motion blob extraction, fusion, Kalman tracking, Stage 4 track identification, and evaluation services.

### Feature Containers

- **Detection & Motion Tracking**: `motion.py`, `detector.py`, `fusion.py`, `tracker.py`, `pipeline.py`
- **Track Identification & Evaluation**: `identifier.py`, `eval_buckets.py`, `bbox_drawer.py`, `clip_service.py`
- **Dataset & YOLO Training**: `__init__.py`, `config.py`, `dataset.py`, `train_yolo.py`

### Files in `layer:vision-pipeline` (13 files)

#### `app/vision/__init__.py`

- **Complexity**: `moderate` | **Tags**: entry-point, barrel, vision, ir-imaging
- **Summary**: Package entry point for the IR-only 1024x1024 YOLO, motion detection, tracking, and track identification system with lazy exports.
- **Outgoing Dependencies**: imports -> `config.py`
- **Lesson Overview**: Package entry point for the IR-only 1024x1024 YOLO, motion detection, tracking, and track identification system with lazy exports.

#### `app/vision/bbox_drawer.py`

- **Complexity**: `complex` | **Tags**: vision, bbox, evaluation, video-rendering, tested
- **Summary**: Bounding-box data structures, ground-truth/policy loaders, motion and YOLO policy runners, evaluation metrics, and annotated MP4 renderer.
- **Outgoing Dependencies**: exports -> `BBox` (app/vision/bbox_drawer.py); exports -> `EvalSummary` (app/vision/bbox_drawer.py); exports -> `box_iou` (app/vision/bbox_drawer.py); exports -> `load_truth_boxes` (app/vision/bbox_drawer.py); exports -> `load_saved_policy_boxes` (app/vision/bbox_drawer.py); exports -> `run_motion_policy` (app/vision/bbox_drawer.py); exports -> `run_yolo_policy` (app/vision/bbox_drawer.py); exports -> `evaluate_policy_vs_truth` (app/vision/bbox_drawer.py); exports -> `draw_boxes_on_frame` (app/vision/bbox_drawer.py); exports -> `render_annotated_video` (app/vision/bbox_drawer.py); exports -> `stratified_sample_clips` (app/vision/bbox_drawer.py); exports -> `main` (app/vision/bbox_drawer.py); imports -> `config.py`; tested_by -> `test_vision_viewer.py`
- **Used By**: `test_vision_identifier.py` (imports); `test_vision_pipeline.py` (imports); `test_vision_viewer.py` (imports); `clip_service.py` (imports); `dataset.py` (imports); `detector.py` (imports); `eval_buckets.py` (imports); `fusion.py` (imports); `identifier.py` (imports); `motion.py` (imports); `pipeline.py` (imports); `tracker.py` (imports)
- **Contained Symbols**:
  - `BBox` (`class` [L32-L77]): Normalized bounding-box dataclass with class metadata, pixel coordinate conversion, and JSON serialization.
  - `box_iou` (`function` [L80-L92]): Computes Intersection-over-Union between two normalized BBox instances.
  - `_parse_yolo_txt` (`function` [L100-L115]): Parses a per-frame YOLO label text file into BBox objects.
  - `_remap_ir_to_eo_vertical` (`function` [L118-L142]): Remaps IR bounding-box vertical coordinates to match EO sensor framing.
  - `load_truth_boxes` (`function` [L145-L228]): Loads per-frame ground-truth bounding boxes from a clip directory's NPZ or YOLO labels.
  - `load_saved_policy_boxes` (`function` [L231-L277]): Loads saved per-frame policy predictions from a JSON file.
  - `run_motion_policy` (`function` [L280-L349]): Runs frame-differencing motion detection policy on a clip video to produce BBox predictions.
  - `run_yolo_policy` (`function` [L352-L410]): Runs YOLO or full VisionPipeline inference on a clip video to produce BBox predictions.
  - `EvalSummary` (`class` [L414-L431]): Dataclass holding aggregate precision, recall, F1, mean IoU, and frame counts for policy evaluation.
  - `evaluate_policy_vs_truth` (`function` [L434-L504]): Scores predicted bounding boxes per frame against ground truth using IoU matching.
  - `draw_boxes_on_frame` (`function` [L507-L559]): Draws color-coded truth and policy bounding boxes onto an image frame.
  - `render_annotated_video` (`function` [L562-L632]): Renders an MP4 video overlaying truth and policy boxes, optionally side-by-side.
  - `stratified_sample_clips` (`function` [L635-L663]): Samples clips evenly across range buckets for balanced inspection.
  - `main` (`function` [L666-L704]): CLI entry point for rendering annotated videos and printing policy evaluation summaries.
- **Lesson Overview**: Core bounding-box geometry, truth/policy loader, baseline runner, IoU evaluator, and OpenCV/imageio MP4 overlay renderer used by both CLI audits and the Web UI.
- **Detailed Line-by-Line Lesson**:
  - **Normalised BBox Geometry & IoU (L31-L97)**: Defines the frozen `BBox` dataclass in normalized `[0, 1]` coordinates with pixel conversion, serialization, `box_iou()`, and `video_uses_crop()` to distinguish `*_full.mp4` from cropped `ir.mp4`.
  - **Ground-Truth & Saved Policy Loaders (L100-L277)**: `load_truth_boxes()` prioritizes exact per-frame `.txt` labels, remaps 5:4 IR boxes to 16:9 EO vertically when `labels_eo_full/` is missing, or crops `labels.npz` via `metadata.json` windows; `load_saved_policy_boxes()` reads `predictions*.json` or `pred_labels*`.
  - **Built-in Motion & YOLO Baseline Policies (L280-L410)**: `run_motion_policy()` provides a zero-weight frame-differencing connected-components detector, while `run_yolo_policy()` routes IR runs to `YoloIRDetector` or falls back to standard single-frame Ultralytics YOLO inference.
  - **Frame-Level IoU Evaluation Metrics (L413-L504)**: `evaluate_policy_vs_truth()` greedily matches policy boxes to truth boxes by IoU per frame, returning per-frame TP/FP/FN/IoU alongside clip-level recall, precision, mean IoU, and median target pixel dimensions.
  - **OpenCV Overlay Rendering, Stratified Sampling & CLI (L507-L708)**: Draws padded GT (green) and Policy (amber) boxes with a translucent HUD, exports H.264/mp4v videos (optionally side-by-side), provides `stratified_sample_clips()` across range buckets, and runs standalone audits via `main()`.

#### `app/vision/clip_service.py`

- **Complexity**: `complex` | **Tags**: service, vision, job-manager, clip-discovery, tested
- **Summary**: Service layer for clip discovery, stratified sampling, overlay/annotation export, and background datagen and bucket-evaluation job management.
- **Outgoing Dependencies**: exports -> `DatagenJob` (app/vision/clip_service.py); exports -> `DatagenJobManager` (app/vision/clip_service.py); exports -> `EvalBucketJob` (app/vision/clip_service.py); exports -> `EvalBucketJobManager` (app/vision/clip_service.py); exports -> `resolve_workspace_path` (app/vision/clip_service.py); exports -> `detect_isaac_python` (app/vision/clip_service.py); exports -> `discover_clips` (app/vision/clip_service.py); exports -> `sample_discovered_clips` (app/vision/clip_service.py); exports -> `list_vision_weights` (app/vision/clip_service.py); exports -> `list_identifier_models` (app/vision/clip_service.py); exports -> `probe_video_info` (app/vision/clip_service.py); exports -> `build_clip_overlay_payload` (app/vision/clip_service.py); exports -> `export_annotated_clip` (app/vision/clip_service.py); exports -> `buckets_for_tier` (app/vision/clip_service.py); imports -> `bbox_drawer.py`
- **Used By**: `serve_run.py` (imports); `test_vision_viewer.py` (imports)
- **Contained Symbols**:
  - `resolve_workspace_path` (`function` [L48-L62]): Safely resolves a relative path inside the workspace root, blocking traversal escapes.
  - `detect_isaac_python` (`function` [L69-L74]): Detects an available Isaac Sim Python executable in standard environment locations.
  - `_summarize_clip` (`function` [L83-L122]): Extracts clip metadata, available videos, range bucket, and label stats for a clip directory.
  - `discover_clips` (`function` [L125-L157]): Scans a root directory recursively for valid generated vision clips.
  - `sample_discovered_clips` (`function` [L160-L175]): Selects a stratified sample of discovered clips filtered by tier and seed.
  - `list_vision_weights` (`function` [L178-L189]): Lists available YOLO weight checkpoints across vision training output directories.
  - `list_identifier_models` (`function` [L192-L201]): Lists trained Stage 4 TrackIdentifier model files in the workspace.
  - `probe_video_info` (`function` [L204-L216]): Reads frame count, resolution, and FPS metadata from a clip video file.
  - `build_clip_overlay_payload` (`function` [L229-L358]): Runs or loads policy predictions on a clip and builds frame-by-frame overlay and metrics JSON.
  - `export_annotated_clip` (`function` [L361-L406]): Exports an annotated MP4 bounding-box video for a clip and returns its file path.
  - `DatagenJob` (`class` [L413-L442]): Dataclass tracking state, command arguments, progress, and logs for a background datagen job.
  - `buckets_for_tier` (`function` [L456-L463]): Returns configured range-bucket labels for a given datagen sensor tier.
  - `_dir_size_mb` (`function` [L466-L476]): Computes the total recursive disk usage in megabytes for a directory.
  - `DatagenJobManager` (`class` [L496-L615]): Manages asynchronous subprocess execution, log streaming, and cancellation of datagen clip generation jobs.
  - `EvalBucketJob` (`class` [L625-L685]): Dataclass tracking state, bucket metrics, and logs for a background vision bucket-evaluation run.
  - `EvalBucketJobManager` (`class` [L688-L1012]): Manages background bucketed evaluation jobs, disk-persisted run recovery, cancellation, and clip cleanup.
- **Lesson Overview**: Backend service layer supporting Web UI clip discovery, Truth-vs-Policy overlay generation, annotated MP4 export, and background datagen and bucket-eval jobs.
- **Detailed Line-by-Line Lesson**:
  - **Workspace Security, Clip Discovery & Model Listing (L48-L216)**: Enforces workspace-confined path resolution (`resolve_workspace_path()`), recursively discovers clip folders with metadata summaries, performs stratified sampling, and lists available YOLO `.pt` weights, Stage 4 `.json` models, and Isaac Lab Python executables.
  - **Truth-vs-Policy Overlay Payload & MP4 Export (L219-L406)**: `build_clip_overlay_payload()` runs `saved`, `motion`, `yolo`, or `pipeline` policies on demand, surfaces Stage 4 activation/status metadata alongside IoU and 75%-gate metrics, and `export_annotated_clip()` renders downloadable overlay MP4s.
  - **Background DatagenJobManager (L412-L615)**: Spawns `python -u -m app.datagen.generate` in daemon threads with bounded ring-buffer log capture (`deque(maxlen=250)`), status polling, and process termination for cancellation.
  - **EvalBucketJobManager: Generation & Scoring (L624-L912)**: Generates fresh per-bucket clips under `app/temp/eval_runs/<eval_id>` for `tier1`, `tier2`, or `both`, then runs `evaluate_clips_by_bucket()` with per-clip progress logs and persists `eval_report.json` and `eval_meta.json`.
  - **Persisted Run Loading, Cancellation & Clip Cleanup (L914-L1012)**: Merges in-memory jobs with historical runs loaded from disk, supports cancelling running evaluations, and safely deletes heavy clip directories while optionally preserving the evaluation scorecard.

#### `app/vision/config.py`

- **Complexity**: `moderate` | **Tags**: config, vision, ir-imaging, preprocessing, tested
- **Summary**: Central configuration dataclass and IR 1024x1024 3-channel temporal frame encoding and polarity-inversion utilities for the vision stack.
- **Outgoing Dependencies**: exports -> `VisionConfig` (app/vision/config.py); exports -> `to_ir_gray_1024` (app/vision/config.py); exports -> `build_ir_3ch_frame` (app/vision/config.py); exports -> `invert_ir_frame` (app/vision/config.py); imports -> `config.py`; tested_by -> `test_vision_dataset.py`; tested_by -> `test_vision_detector.py`
- **Used By**: `test_vision_dataset.py` (imports); `test_vision_detector.py` (imports); `test_vision_identifier.py` (imports); `test_vision_pipeline.py` (imports); `test_vision_viewer.py` (imports); `__init__.py` (imports); `dataset.py` (imports); `detector.py` (imports); `eval_buckets.py` (imports); `fusion.py` (imports); `identifier.py` (imports); `motion.py` (imports); `pipeline.py` (imports); `tracker.py` (imports); `train_yolo.py` (imports)
- **Contained Symbols**:
  - `VisionConfig` (`class` [L30-L118]): Configuration dataclass defining IR 1024x1024 input modes, temporal lags, detector thresholds, tracker, and identifier parameters.
  - `to_ir_gray_1024` (`function` [L121-L134]): Converts an IR frame to normalized 1024x1024 uint8 grayscale.
  - `build_ir_3ch_frame` (`function` [L137-L169]): Constructs a 3-channel temporal IR input tensor (current, short-lag diff, long-lag diff) from frame history.
  - `invert_ir_frame` (`function` [L172-L192]): Inverts raw IR polarity between white-hot and black-hot while preserving signed temporal difference channels.
- **Lesson Overview**: Centralizes shared hyperparameters and preprocessing utilities for the IR-only 1024x1024 YOLO, motion, tracking, and Stage 4 identification pipeline. Guarantees identical 3-channel temporal frame packing and polarity inversion between offline dataset export and live inference.
- **Detailed Line-by-Line Lesson**:
  - **Class Schema & VisionConfig Hyperparameters (L17-L119)**: Maps active and reserved `CLASS_IDS` into `VISION_CLASS_NAMES` (`nc=4`), defines `VisionConfig` thresholds for temporal encoding, YOLO/motion fusion, tracking hysteresis, and Stage 4 ID windows, and enforces invariants in `__post_init__()` alongside `lag_frames()` and `stride_frames()`.
  - **Grayscale Resizing & 3-Channel Temporal Packing (L121-L170)**: `to_ir_gray_1024()` normalizes frames to contiguous 1024x1024 `uint8` grayscale, and `build_ir_3ch_frame()` encodes `[I_{t-2dt}, I_{t-dt}, I_t]` (`ir_triplet`), raw+absdiff (`ir_diff`), or static (`ir_single`) 3-channel tensors.
  - **IR Polarity Inversion Augmentation (L172-L192)**: `invert_ir_frame()` flips White-Hot <-> Black-Hot polarity (`255 - img`) across all channels for `ir_triplet`/`ir_single`, or only channel 0 for `ir_diff` so absolute frame-difference channels remain unchanged.

#### `app/vision/dataset.py`

- **Complexity**: `complex` | **Tags**: vision, dataset, yolo, data-pipeline, tested
- **Summary**: Exports generated IR clips into YOLO-1024 train/val/test datasets with range-bucket filtering, sector splits, and optional black-hot inversion.
- **Outgoing Dependencies**: exports -> `DatasetExportSummary` (app/vision/dataset.py); exports -> `discover_ir_clips` (app/vision/dataset.py); exports -> `export_yolo_dataset` (app/vision/dataset.py); exports -> `invert_existing_dataset` (app/vision/dataset.py); exports -> `main` (app/vision/dataset.py); imports -> `bbox_drawer.py`; imports -> `config.py`; tested_by -> `test_vision_dataset.py`
- **Used By**: `test_vision_dataset.py` (imports); `eval_buckets.py` (imports); `identifier.py` (imports); `commands.txt` (commands.txt) (documents)
- **Contained Symbols**:
  - `DatasetExportSummary` (`class` [L39-L52]): Dataclass summarizing exported clip counts, split distribution, and dropped boxes.
  - `discover_ir_clips` (`function` [L55-L78]): Discovers valid IR clip directories under a dataset root.
  - `_assign_clip_splits` (`function` [L102-L141]): Assigns clips to train/val/test splits deterministically by sector or hash.
  - `_write_data_yaml` (`function` [L151-L165]): Writes Ultralytics data.yaml and vision_config.json files for an exported YOLO dataset.
  - `export_yolo_dataset` (`function` [L168-L335]): Exports IR clips into a YOLO-1024 dataset with range filtering, temporal stacking, and optional polarity inversion.
  - `_write_sample` (`function` [L338-L410]): Writes a single 3-channel IR PNG sample and its YOLO label file to disk.
  - `invert_existing_dataset` (`function` [L413-L478]): Creates a black-hot inverted copy of an existing exported YOLO IR dataset.
  - `main` (`function` [L481-L529]): CLI entry point for exporting YOLO-1024 IR datasets from generated clips.
- **Lesson Overview**: Exports `app/datagen` IR clips (`ir.mp4`, labels, and `metadata.json`) into a leakage-free 1024x1024 Ultralytics YOLO dataset grouped by terrain `sector_id`. Supports timestamp-normalized temporal channel stacking (`ir_triplet`, `ir_diff`, `ir_single`), range filtering, and White-Hot/Black-Hot polarity doubling.
- **Detailed Line-by-Line Lesson**:
  - **Clip Discovery & Sector-Grouped Split Assignment (L55-L142)**: `discover_ir_clips()` recursively locates clip folders containing `ir.mp4`, while `_assign_clip_splits()` groups clips by `sector_id` (falling back to deterministic MD5 hashing and ensuring a validation group on small datasets) to prevent terrain leakage.
  - **YOLO Dataset Export Pipeline (L168-L336)**: `export_yolo_dataset()` filters clips above `cfg.max_range_m`, maintains a `2*lag + 1` frame ring buffer per clip sampled at `stride_frames(fps)`, delegates sample writing, and outputs `data.yaml` and `dataset_manifest.json`.
  - **Sample Writing & In-Place Polarity Inversion (L338-L478)**: `_write_sample()` packs 3-channel temporal PNGs and active-class YOLO `.txt` labels (plus optional `_inv` copies), while `invert_existing_dataset()` idempotently doubles an already-exported dataset with polarity-inverted images and matching labels.
  - **Dataset Exporter CLI (L481-L530)**: `main()` parses `--clips`, `--out`, temporal mode/stride flags, `--invert`/`--invert-all`, and `--invert-only` to run exports or in-place polarity augmentation from the command line.

#### `app/vision/detector.py`

- **Complexity**: `moderate` | **Tags**: vision, detector, yolo, inference, tested
- **Summary**: Stateful Ultralytics YOLO IR-1024 detector wrapper managing temporal frame ring buffers and run_config loading.
- **Outgoing Dependencies**: exports -> `YoloIRDetector` (app/vision/detector.py); exports -> `load_run_config` (app/vision/detector.py); imports -> `bbox_drawer.py`; imports -> `config.py`; tested_by -> `test_vision_detector.py`
- **Used By**: `test_vision_detector.py` (imports); `test_vision_identifier.py` (imports); `test_vision_pipeline.py` (imports); `pipeline.py` (imports)
- **Contained Symbols**:
  - `load_run_config` (`function` [L22-L61]): Loads VisionConfig and model metadata from a trained YOLO run's run_config.json.
  - `YoloIRDetector` (`class` [L64-L204]): Stateful YOLO IR-1024 detector maintaining temporal frame history and running single-frame or full-video inference.
- **Lesson Overview**: Wraps Ultralytics YOLO for stateful IR-1024 inference with zero train/serve preprocessing skew. Loads `VisionConfig` from `run_config.json`, maintains a timestamp-normalized frame ring buffer, and outputs normalized active-class `BBox` predictions.
- **Detailed Line-by-Line Lesson**:
  - **Run Config Loader (L22-L62)**: `load_run_config()` searches `<run>/weights/run_config.json` and `<run>/run_config.json` to reconstruct the exact `VisionConfig` used during training, falling back to defaults if absent or malformed.
  - **YoloIRDetector Setup & Temporal Ring Buffer (L64-L123)**: `YoloIRDetector` lazily initializes the Ultralytics model via `_ensure_model()`, resets history via `reset()`, and uses `encode_step()` with a `2*lag + 1` deque to build 3-channel inputs via `build_ir_3ch_frame()`.
  - **Frame & Video Inference (L124-L204)**: `predict_frame()` encodes an incoming frame, runs `model.predict()`, filters to `active_class_ids`, and converts pixel boxes into normalized `BBox` objects; `predict_video()` iterates sequentially over an entire `ir.mp4` clip.

#### `app/vision/eval_buckets.py`

- **Complexity**: `complex` | **Tags**: vision, evaluation, metrics, benchmarking, tested
- **Summary**: Evaluates vision policies against ground-truth labels per clip with >=75% frame-hit pass gating, range-bucket aggregation, and confusion matrices.
- **Outgoing Dependencies**: exports -> `ClipEvalResult` (app/vision/eval_buckets.py); exports -> `BucketEvalSummary` (app/vision/eval_buckets.py); exports -> `score_predictions_vs_truth` (app/vision/eval_buckets.py); exports -> `evaluate_clip` (app/vision/eval_buckets.py); exports -> `evaluate_clip_yolo` (app/vision/eval_buckets.py); exports -> `aggregate_clip_results` (app/vision/eval_buckets.py); exports -> `format_eval_report` (app/vision/eval_buckets.py); exports -> `evaluate_clips_by_bucket` (app/vision/eval_buckets.py); exports -> `main` (app/vision/eval_buckets.py); imports -> `bbox_drawer.py`; imports -> `config.py`; imports -> `dataset.py`; tested_by -> `test_vision_identifier.py`; tested_by -> `test_vision_viewer.py`
- **Used By**: `test_vision_identifier.py` (imports); `test_vision_viewer.py` (imports)
- **Contained Symbols**:
  - `ClipEvalResult` (`class` [L28-L50]): Dataclass storing per-clip hit rate, pass/fail status, range bucket, tier, and class confusion counts.
  - `BucketEvalSummary` (`class` [L62-L74]): Dataclass aggregating clip pass rates and confusion counts for a range bucket or tier.
  - `_match_frame_predictions` (`function` [L77-L114]): Matches predicted boxes to ground-truth boxes in a single frame using greedy IoU assignment.
  - `score_predictions_vs_truth` (`function` [L117-L165]): Scores per-frame predictions against ground truth and evaluates the >=75% clip pass criterion.
  - `_build_clip_eval_result` (`function` [L168-L202]): Constructs a ClipEvalResult from scored predictions and clip metadata.
  - `evaluate_clip` (`function` [L205-L239]): Runs a VisionPipeline on a clip video and scores it against ground truth.
  - `evaluate_clip_yolo` (`function` [L242-L284]): Runs a standalone YoloIRDetector on a clip video and scores it against ground truth.
  - `_aggregate_group` (`function` [L287-L308]): Aggregates a list of ClipEvalResult objects into a BucketEvalSummary.
  - `aggregate_clip_results` (`function` [L311-L343]): Groups clip evaluation results by range bucket, tier, and overall totals.
  - `format_eval_report` (`function` [L346-L371]): Formats aggregated bucket evaluation summaries into a human-readable table report.
  - `evaluate_clips_by_bucket` (`function` [L374-L469]): Evaluates all discovered clips in a root directory and produces bucketed pass-rate summaries.
  - `main` (`function` [L472-L501]): CLI entry point for running bucketed clip evaluation and writing JSON reports.
- **Lesson Overview**: Benchmarks vision pipelines and raw YOLO models across range buckets and sensor tiers using a per-clip `>= 75%` active-frame classification pass gate.
- **Detailed Line-by-Line Lesson**:
  - **Evaluation Dataclasses & Per-Frame Greedy Matching (L27-L114)**: Defines `ClipEvalResult` and `BucketEvalSummary`, and implements `_match_frame_predictions()` to greedily pair predictions sorted by score against GT boxes using IoU and normalized center distance.
  - **Per-Clip Pass Gating (>= 75% Frame Accuracy) (L117-L202)**: `score_predictions_vs_truth()` counts active GT frames where at least half of targets are localized and correctly classified, computes false positives per minute, and sets `passed` when `frame_acc >= cfg.clip_pass_frame_frac`.
  - **Pipeline vs Raw-YOLO Clip Evaluators (L205-L284)**: `evaluate_clip()` scores full `VisionPipeline` runs and sums per-track `class_switches`, while `evaluate_clip_yolo()` evaluates raw `YoloIRDetector` outputs and counts frame-to-frame top-box class flips.
  - **Bucket, Tier & Confusion Aggregation (L287-L371)**: `aggregate_clip_results()` groups clip outcomes into overall, numerically sorted range-bucket, and sensor-tier summaries plus a `quad`/`bird`/`missed` confusion matrix, formatted by `format_eval_report()`.
  - **Batch Evaluation Runner & CLI (L374-L505)**: `evaluate_clips_by_bucket()` filters clips by `max_range_m` and split (`test`/`val`/`train`/`all`), runs inference with progress callbacks, writes JSON reports, logs MLflow metrics, and exposes the CLI.

#### `app/vision/fusion.py`

- **Complexity**: `moderate` | **Tags**: vision, fusion, detection, motion, tested
- **Summary**: Detection fusion gate combining low-threshold YOLO predictions with IR motion blobs while suppressing trailing motion wakes.
- **Outgoing Dependencies**: exports -> `fuse_detections` (app/vision/fusion.py); imports -> `bbox_drawer.py`; imports -> `config.py`; tested_by -> `test_vision_pipeline.py`
- **Used By**: `test_vision_pipeline.py` (imports); `pipeline.py` (imports)
- **Contained Symbols**:
  - `fuse_detections` (`function` [L25-L109]): Combines YOLO and IR motion detections, promoting moving targets and suppressing trailing motion wakes.
- **Lesson Overview**: Fuses low-threshold YOLO predictions with IR motion blobs using weighted confidence blending, wake suppression, and motion-only tentative fallback.
- **Detailed Line-by-Line Lesson**:
  - **Wake Suppression & Threshold Filtering (L21-L44)**: Sorts YOLO boxes descending by confidence, skips predictions below `cfg.yolo_conf_low`, and defines `_claim_wake()` to mark nearby motion blobs within `max(1.6 * max(w, h), 0.035)` or nonzero IoU so trailing diff wakes do not spawn duplicate tracks.
  - **Greedy IoU/Distance Association (L46-L63)**: Pairs each YOLO box with the best unused motion blob meeting `cfg.iou_thresh` or `cfg.track_match_dist_norm`, then computes the linear blend `(1 - fusion_alpha) * p_Y + fusion_alpha * p_M`.
  - **Confidence Blending & Motion Proposals (L65-L109)**: High-confidence YOLO detections (`>= yolo_conf_high`) pass immediately (preserving hovering drones with zero motion), mid-confidence detections pass only when the blended score clears `confirm_thresh`, and remaining strong motion blobs (`>= confirm_thresh`) emit as unlabeled `source="motion"` proposals.

#### `app/vision/identifier.py`

- **Complexity**: `complex` | **Tags**: vision, identifier, classification, tracking, tested
- **Summary**: Stage 4 Track Identifier extracting behavioral, thermal, and flock features over 2-5s tracks to classify quadcopters vs birds.
- **Outgoing Dependencies**: exports -> `TrackFeatureExtractor` (app/vision/identifier.py); exports -> `TrackIdentifier` (app/vision/identifier.py); exports -> `save_feature_cache` (app/vision/identifier.py); exports -> `load_feature_cache` (app/vision/identifier.py); exports -> `extract_labeled_tracks_from_clips` (app/vision/identifier.py); exports -> `format_identifier_summary` (app/vision/identifier.py); exports -> `train_identifier_from_clips` (app/vision/identifier.py); exports -> `main` (app/vision/identifier.py); imports -> `bbox_drawer.py`; imports -> `config.py`; imports -> `dataset.py`; imports -> `tracker.py`; tested_by -> `test_vision_identifier.py`; tested_by -> `test_vision_pipeline.py`
- **Used By**: `test_vision_identifier.py` (imports); `test_vision_pipeline.py` (imports); `pipeline.py` (imports)
- **Contained Symbols**:
  - `_compute_thermal_contrast` (`function` [L56-L95]): Computes polarity-invariant local thermal contrast around a bounding box in an IR frame.
  - `TrackFeatureExtractor` (`class` [L112-L279]): Accumulates per-track observations and computes kinematic, trajectory, thermal, and flock features.
  - `TrackIdentifier` (`class` [L282-L447]): Classifies tracked targets as quadcopter or bird using physics/flock heuristics and trained logistic weights.
  - `_match_track_to_gt_class` (`function` [L450-L469]): Matches a predicted track trajectory to its dominant ground-truth class label via IoU.
  - `save_feature_cache` (`function` [L481-L502]): Saves extracted labeled track feature matrices and metadata to an NPZ cache file.
  - `load_feature_cache` (`function` [L505-L522]): Loads cached track feature matrices and labels from an NPZ file.
  - `extract_labeled_tracks_from_clips` (`function` [L525-L607]): Runs detection and tracking across labeled clips to extract training feature vectors.
  - `format_identifier_summary` (`function` [L610-L628]): Formats TrackIdentifier training accuracy, confusion counts, and learned feature weights.
  - `train_identifier_from_clips` (`function` [L631-L776]): Trains and saves a TrackIdentifier classifier from labeled clips or cached track features.
  - `main` (`function` [L779-L807]): CLI entry point for training a Stage 4 TrackIdentifier model from clips or cache.
- **Lesson Overview**: Implements Stage 4 track-level `quad` vs `bird` classification over 2-5 s rolling windows using 12 polarity-safe kinematic, thermal, flock, and size-weighted YOLO features.
- **Detailed Line-by-Line Lesson**:
  - **Polarity-Safe Local Thermal Contrast (L56-L95)**: Computes `_compute_thermal_contrast()` by comparing the target ROI's 5th and 95th intensity percentiles against a surrounding ring's median and MAD/std spread, remaining invariant to white-hot vs black-hot IR polarity.
  - **Rolling Feature Buffer & 12 Behavioral Signals (L112-L279)**: `TrackFeatureExtractor` buffers per-track observations up to `id_max_window_s` (skipping coasting samples) and extracts `IDENTIFIER_FEATURE_NAMES`: speed median/CV, path straightness, detrended vertical bobbing, turn-rate RMS, aspect-ratio CV, thermal contrast median/CV, flock neighbor count, median pixel size, and size-weighted YOLO class votes.
  - **Logistic Classifier & Physics Fallback (L282-L447)**: `TrackIdentifier` trains a class-balanced L2-regularized logistic regression model with `L-BFGS-B` on standardized features, falls back to `_physics_proba_quad()` heuristics when unfitted, and serializes weights/metrics to JSON.
  - **Feature Caching & Clip Track Sampling (L481-L607)**: Saves and validates compressed `.npz` feature matrices for sub-second hyperparameter sweeps, and runs `VisionPipeline` with Stage 4 disabled across labeled clips to harvest GT-matched track vectors at target durations.
  - **Training Pipeline & CLI Entrypoint (L631-L811)**: Orchestrates sector-based train/val splitting, feature extraction or cache loading, model fitting, confusion matrix scoring, optional MLflow logging, and CLI execution via `python -m app.vision.identifier`.

#### `app/vision/motion.py`

- **Complexity**: `moderate` | **Tags**: vision, motion, detection, ir-imaging
- **Summary**: IR motion detector using optional homography ego-motion compensation and frame differencing to extract moving target blobs.
- **Outgoing Dependencies**: exports -> `IRMotionDetector` (app/vision/motion.py); exports -> `align_prev_frame` (app/vision/motion.py); imports -> `bbox_drawer.py`; imports -> `config.py`
- **Used By**: `pipeline.py` (imports)
- **Contained Symbols**:
  - `align_prev_frame` (`function` [L16-L37]): Aligns the previous IR frame to the current frame using sparse optical-flow homography compensation.
  - `IRMotionDetector` (`class` [L40-L115]): Stateful IR motion detector extracting moving-object bounding boxes via ego-compensated frame differencing.
- **Lesson Overview**: Extracts moving IR blob candidates using smoothed frame differencing with optional ORB + RANSAC homography ego-motion compensation. Supplies class-agnostic motion `BBox` proposals so weak YOLO detections can be rescued and distant moving targets can still initialize tentative tracks.
- **Detailed Line-by-Line Lesson**:
  - **Ego-Motion Homography Alignment (L16-L38)**: `align_prev_frame()` extracts ORB keypoints, matches top Hamming-distance pairs, estimates a RANSAC homography, and warps `prev_gray` into `cur_gray`'s frame when at least 8 inliers are found.
  - **IRMotionDetector State Initialization & Reset (L40-L53)**: `IRMotionDetector` stores `VisionConfig`, maintains `_prev_gray` and `_prev2_gray` history buffers, creates a `3x3` elliptical dilation kernel, and exposes `reset()` for clearing state between clips.
  - **Frame Differencing & Connected-Component Proposals (L54-L115)**: `update()` converts and blurs incoming IR frames, computes the minimum absolute difference against 1- and 2-step aligned frames, thresholds and dilates the mask, filters connected components by area, scores them by peak diff intensity, and returns the top `motion_max_boxes` `BBox` detections.

#### `app/vision/pipeline.py`

- **Complexity**: `moderate` | **Tags**: vision, pipeline, orchestration, inference, tested
- **Summary**: End-to-end stateful IR vision pipeline orchestrating motion detection, YOLO-1024, fusion, Kalman tracking, stabilization, and Stage 4 identification.
- **Outgoing Dependencies**: exports -> `VisionPipeline` (app/vision/pipeline.py); imports -> `bbox_drawer.py`; imports -> `config.py`; imports -> `detector.py`; imports -> `fusion.py`; imports -> `identifier.py`; imports -> `motion.py`; imports -> `tracker.py`; tested_by -> `test_vision_identifier.py`; tested_by -> `test_vision_pipeline.py`
- **Used By**: `test_vision_identifier.py` (imports); `test_vision_pipeline.py` (imports)
- **Contained Symbols**:
  - `_resolve_identifier` (`function` [L20-L37]): Resolves an optional TrackIdentifier instance or model path for VisionPipeline.
  - `VisionPipeline` (`class` [L40-L185]): Stateful multi-stage IR vision pipeline integrating motion, YOLO-1024, fusion, Kalman tracking, stabilization, and identification.
- **Lesson Overview**: Orchestrates the full multi-stage IR perception loop—motion extraction, YOLO-1024 inference, detection fusion, Kalman tracking, and Stage 4 track refinement.
- **Detailed Line-by-Line Lesson**:
  - **Pipeline Initialization & Stage 4 Model Resolution (L20-L80)**: `VisionPipeline.__init__` resolves the active `VisionConfig` (from explicit config, detector, or `run_config.json`), wires up all stage modules, auto-discovers a sibling `identifier.json` (falling back to physics mode), and provides `reset()` for clip boundaries.
  - **Per-Frame Execution & Stage 4 Refinement (L82-L135)**: `step()` runs `IRMotionDetector`, `YoloIRDetector`, `fuse_detections()`, `KalmanTrackManager`, and `TrackFeatureExtractor.observe()` sequentially, then applies `TrackIdentifier` plus per-track `ClassStabilizer` hysteresis once a track reaches `id_min_window_s`.
  - **Video Track & BBox Inference Wrappers (L137-L185)**: `predict_video_tracks()` and `predict_video()` reset state, stream frames from an MP4 file, filter tracks by confirmation status (`include_tentative`), and return per-frame `TrackState` or `BBox` dictionaries.

#### `app/vision/tracker.py`

- **Complexity**: `complex` | **Tags**: vision, tracker, kalman, stabilization, tested
- **Summary**: Constant-velocity Kalman/IoU multi-object tracker with EMA and hysteresis class stabilization across frames.
- **Outgoing Dependencies**: exports -> `ClassStabilizer` (app/vision/tracker.py); exports -> `TrackState` (app/vision/tracker.py); exports -> `KalmanTrackManager` (app/vision/tracker.py); imports -> `bbox_drawer.py`; imports -> `config.py`; tested_by -> `test_vision_pipeline.py`
- **Used By**: `test_vision_identifier.py` (imports); `test_vision_pipeline.py` (imports); `identifier.py` (imports); `pipeline.py` (imports)
- **Contained Symbols**:
  - `ClassStabilizer` (`class` [L21-L72]): Smooths per-track class probabilities using EMA and hysteresis to eliminate single-frame class flicker.
  - `TrackState` (`class` [L76-L105]): Dataclass representing an active tracked target's Kalman state, class probabilities, and bounding-box projection.
  - `KalmanTrackManager` (`class` [L127-L287]): Manages track birth, constant-velocity Kalman prediction/update, IoU matching, coasting, and class stabilization.
- **Lesson Overview**: Implements an alpha-beta constant-velocity Kalman/IoU tracker with cascaded Hungarian matching, occlusion coasting, and EMA-hysteresis class stabilization.
- **Detailed Line-by-Line Lesson**:
  - **ClassStabilizer EMA & Hysteresis Lock (L20-L72)**: Maintains exponential moving average scores per class ID and requires a challenger class to lead the locked class by `switch_margin` for `switch_streak_k` consecutive frames before flipping, eliminating 1-3 frame `quad`/`bird` flicker.
  - **TrackState & Internal Track Buffers (L75-L147)**: Defines the immutable `TrackState` snapshot (including `.to_bbox()` conversion) alongside mutable `_Track` records and `KalmanTrackManager` lifecycle/reset helpers.
  - **Constant-Velocity Prediction & Cascaded Hungarian Matching (L149-L193)**: Propagates track centers by `vx * dt`, builds IoU+distance cost matrices solved with `scipy.optimize.linear_sum_assignment`, and runs two-stage matching—semantic (`yolo`/`fused`) detections first, then unlabeled `motion` blobs—so wakes cannot hijack active tracks.
  - **Alpha-Beta State Update, Coasting & Track Spawning (L195-L287)**: Updates matched positions, velocities, sizes, and stabilized classes via fixed alpha-beta gains; coasts confirmed tracks up to `cfg.coast_max_s` (and tentative tracks up to `0.35 s`); and spawns new tracks from leftover detections.

#### `app/vision/train_yolo.py`

- **Complexity**: `complex` | **Tags**: vision, training, yolo, mlflow, tested
- **Summary**: YOLO IR-1024 training script enforcing IR-safe augmentations, MLflow metric logging, and run_config persistence.
- **Outgoing Dependencies**: exports -> `resolve_device` (app/vision/train_yolo.py); exports -> `load_dataset_vision_config` (app/vision/train_yolo.py); exports -> `build_train_kwargs` (app/vision/train_yolo.py); exports -> `save_run_config` (app/vision/train_yolo.py); exports -> `train_yolo_ir` (app/vision/train_yolo.py); exports -> `main` (app/vision/train_yolo.py); imports -> `config.py`; tested_by -> `test_vision_detector.py`
- **Used By**: `test_vision_detector.py` (imports); `commands.txt` (commands.txt) (documents); `pyproject.toml` (pyproject.toml) (configures)
- **Contained Symbols**:
  - `resolve_device` (`function` [L24-L28]): Resolves training compute device selection ('auto', CPU, or CUDA index).
  - `load_dataset_vision_config` (`function` [L31-L53]): Loads VisionConfig parameters from a dataset's vision_config.json or falls back to defaults.
  - `build_train_kwargs` (`function` [L56-L97]): Builds Ultralytics YOLO training arguments with IR-safe augmentation settings.
  - `save_run_config` (`function` [L100-L124]): Persists VisionConfig and training metadata into run_config.json alongside trained weights.
  - `_extract_metrics` (`function` [L127-L138]): Extracts scalar validation metrics from Ultralytics YOLO training results.
  - `_log_mlflow` (`function` [L141-L171]): Logs YOLO training parameters, metrics, and artifacts to MLflow when available.
  - `train_yolo_ir` (`function` [L174-L259]): Executes YOLO IR-1024 training, writes run_config.json, and logs metrics.
  - `main` (`function` [L262-L295]): CLI entry point for launching YOLO IR-1024 model training.
- **Lesson Overview**: Trains Ultralytics YOLO models on 1024x1024 temporal IR datasets exported by `app.vision.dataset`. Disables hue/saturation and mosaic augmentations to protect temporal channel order and tiny sub-10 px targets, then saves `run_config.json`, optional ONNX exports, and MLflow metrics.
- **Detailed Line-by-Line Lesson**:
  - **Manifest Config Loading & IR-Safe Train Kwargs (L31-L98)**: `load_dataset_vision_config()` reads the sibling `dataset_manifest.json` so training inherits export settings, and `build_train_kwargs()` locks `hsv_h=0.0`, `hsv_s=0.0`, and `mosaic=0.0` so neither temporal channel order nor tiny targets are corrupted.
  - **Run Config Persistence & MLflow Logging (L100-L172)**: `save_run_config()` writes `run_config.json` alongside weights so `YoloIRDetector` reproduces exact preprocessing at inference, while `_extract_metrics()` and `_log_mlflow()` record training parameters, metrics, and artifacts to MLflow.
  - **YOLO IR Training Routine & CLI (L174-L296)**: `train_yolo_ir()` runs `YOLO.train()`, resolves `best.pt`/`last.pt`, writes `run_config.json`, optionally exports ONNX, and logs to MLflow; `main()` exposes all training hyperparameters via CLI flags.