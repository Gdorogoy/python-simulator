"""Unit tests for Phase 3 `app/vision`: motion, fusion, Kalman tracker, ClassStabilizer, and pipeline."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import torch

from app.vision.bbox_drawer import BBox
from app.vision.config import VisionConfig
from app.vision.detector import YoloIRDetector
from app.vision.fusion import fuse_detections
from app.vision.identifier import (
    IDENTIFIER_FEATURE_NAMES,
    TrackFeatureExtractor,
    TrackIdentifier,
    load_feature_cache,
    save_feature_cache,
    train_identifier_from_clips,
)
from app.vision.pipeline import VisionPipeline
from app.vision.tracker import ClassStabilizer, KalmanTrackManager, TrackState


def test_class_stabilizer_kills_glitches_and_allows_sustained_override():
    stab = ClassStabilizer(beta=0.20, switch_margin=0.20, switch_streak_k=5)
    for _ in range(4):
        cid, _ = stab.update(0, 0.85)
        assert cid == 0

    # 2-frame noisy bird glitch must NOT flip the locked quad class
    for _ in range(2):
        cid, _ = stab.update(3, 0.60)
        assert cid == 0
    assert stab.switches == 0

    # Coasting / motion-only frame (class_id=None) preserves locked_class
    cid, _ = stab.update(None, 0.70)
    assert cid == 0

    # Sustained strong bird evidence eventually flips once and locks
    flipped = False
    for _ in range(15):
        cid, _ = stab.update(3, 0.92)
        if cid == 3:
            flipped = True
    assert flipped is True
    assert stab.switches == 1


def test_fuse_detections_promotes_weak_moving_and_keeps_hovering_yolo():
    cfg = VisionConfig(
        yolo_conf_low=0.15,
        yolo_conf_high=0.60,
        fusion_alpha=0.40,
        confirm_thresh=0.50,
    )
    weak_moving = BBox(cx=0.50, cy=0.50, w=0.02, h=0.02, class_id=0, score=0.28, source="policy")
    weak_static = BBox(cx=0.20, cy=0.20, w=0.02, h=0.02, class_id=0, score=0.28, source="policy")
    hover_strong = BBox(cx=0.80, cy=0.80, w=0.03, h=0.03, class_id=0, score=0.75, source="policy")
    motion_blob = BBox(cx=0.50, cy=0.50, w=0.02, h=0.02, class_id=None, score=0.85, source="motion")

    fused = fuse_detections([weak_moving, weak_static, hover_strong], [motion_blob], cfg)
    assert len(fused) == 2
    by_cx = {round(b.cx, 1): b for b in fused}
    assert by_cx[0.5].source == "fused"
    assert by_cx[0.5].score == pytest.approx(0.508, abs=1e-3)
    assert by_cx[0.8].source == "yolo"
    assert 0.2 not in by_cx


def test_kalman_tracker_links_fast_tiny_target_and_coasts_through_occlusion():
    cfg = VisionConfig(coast_max_s=0.50, track_match_dist_norm=0.06)
    tracker = KalmanTrackManager(cfg)
    dt = 0.10

    # Fast 5x5 px target moving 0.025/step (~25 px/step > 5 px width -> zero IoU between frames)
    tid = None
    for step in range(4):
        det = BBox(cx=0.20 + step * 0.025, cy=0.50, w=0.005, h=0.005, class_id=0, score=0.80, source="fused")
        states = tracker.update([det], dt_s=dt)
        assert len(states) == 1
        if tid is None:
            tid = states[0].track_id
        assert states[0].track_id == tid
        assert states[0].status == "confirmed"

    # 3 occluded frames -> track must coast while keeping track_id and class_id
    for _ in range(3):
        states = tracker.update([], dt_s=dt)
        assert len(states) == 1
        assert states[0].track_id == tid
        assert states[0].status == "coasting"
        assert states[0].class_id == 0

    # Re-acquired at predicted position
    det_back = BBox(cx=0.20 + 7 * 0.025, cy=0.50, w=0.005, h=0.005, class_id=0, score=0.85, source="fused")
    states = tracker.update([det_back], dt_s=dt)
    assert len(states) == 1
    assert states[0].track_id == tid
    assert states[0].status == "confirmed"

    # Expire after coast_max_s
    for _ in range(7):
        states = tracker.update([], dt_s=dt)
    assert states == []


class _GlitchFakeBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)
        self.cls = torch.tensor(cls, dtype=torch.int64)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


class _GlitchFakeResult:
    def __init__(self, boxes: _GlitchFakeBoxes) -> None:
        self.boxes = boxes


class _GlitchYoloModel:
    """Emits a steady moving quad, except frames 8 and 9 glitch to bird."""

    def __init__(self) -> None:
        self.call_idx = 0

    def predict(self, img: np.ndarray, **kwargs) -> list[_GlitchFakeResult]:
        _ = (img, kwargs)
        cx_1024 = 120.0 + self.call_idx * 20.0
        is_glitch = self.call_idx in (8, 9)
        cls_id = 3 if is_glitch else 0
        conf = 0.62 if is_glitch else 0.85
        self.call_idx += 1
        boxes = _GlitchFakeBoxes(
            xyxy=np.array([[cx_1024 - 12.0, 500.0, cx_1024 + 12.0, 524.0]]),
            conf=np.array([conf]),
            cls=np.array([cls_id]),
        )
        return [_GlitchFakeResult(boxes)]


def test_vision_pipeline_eliminates_midflight_class_flicker(tmp_path):
    video_path = tmp_path / "ir.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (512, 512))
    for fi in range(16):
        frame = np.full((512, 512, 3), 35, dtype=np.uint8)
        cx = int(60 + fi * 10)
        cv2.rectangle(frame, (cx - 6, 250), (cx + 6, 262), (240, 240, 240), -1)
        writer.write(frame)
    writer.release()

    cfg = VisionConfig(yolo_conf_low=0.10, yolo_conf_high=0.45, class_ema_beta=0.20, class_switch_streak=5)
    det = YoloIRDetector(cfg=cfg, model=_GlitchYoloModel())
    pipe = VisionPipeline(cfg=cfg, detector=det)

    preds = pipe.predict_video(video_path, fps=30.0)
    assert len(preds) == 16
    for fi in range(16):
        assert len(preds[fi]) == 1
        assert preds[fi][0].class_id == 0


def test_pipeline_stage4_stabilizer_suppresses_boundary_flicker(tmp_path):
    class _SteadyQuadModel:
        def __init__(self) -> None:
            self.call_idx = 0

        def predict(self, img: np.ndarray, **kwargs) -> list[_GlitchFakeResult]:
            _ = (img, kwargs)
            cx_1024 = 120.0 + self.call_idx * 10.0
            self.call_idx += 1
            boxes = _GlitchFakeBoxes(
                xyxy=np.array([[cx_1024 - 12.0, 500.0, cx_1024 + 12.0, 524.0]]),
                conf=np.array([0.85]),
                cls=np.array([0]),
            )
            return [_GlitchFakeResult(boxes)]

    class _FlickerIdentifier:
        def __init__(self) -> None:
            self.calls = 0

        def predict(self, features):
            _ = features
            self.calls += 1
            # First 10 calls past t=2s alternate quad <-> bird near 0.50; then sustain bird
            if self.calls <= 10:
                return (3 if self.calls % 2 == 1 else 0), 0.52
            return 3, 0.95

    cfg = VisionConfig(
        yolo_conf_low=0.10,
        yolo_conf_high=0.45,
        class_ema_beta=0.20,
        class_switch_margin=0.20,
        class_switch_streak=5,
        id_min_window_s=2.0,
        id_max_window_s=5.0,
    )
    det = YoloIRDetector(cfg=cfg, model=_SteadyQuadModel())
    pipe = VisionPipeline(cfg=cfg, detector=det, identifier=_FlickerIdentifier(), use_identifier=True)

    blank = np.full((256, 256, 3), 30, dtype=np.uint8)
    outputs = [pipe.step(blank, fps=10.0) for _ in range(50)]
    # During alternating Stage 4 predictions (t=2.0s..3.0s, indices 21..30), label must stay locked on 0
    for fi in range(20, 31):
        assert outputs[fi][0].class_id == 0
    # After sustained bird predictions, Stage 4 switches once and stays on 3
    assert outputs[-1][0].class_id == 3
    assert outputs[-1][0].class_switches == 1


def test_turn_rate_rms_uses_exact_elapsed_time_across_hover_gap():
    cfg = VisionConfig(id_min_window_s=1.0, id_max_window_s=5.0)
    ext = TrackFeatureExtractor(cfg)
    gray = np.full((128, 128), 40, dtype=np.uint8)

    def _tr(cx: float, cy: float) -> TrackState:
        return TrackState(
            track_id=1, cx=cx, cy=cy, w=0.02, h=0.02,
            vx_norm_s=0.0, vy_norm_s=0.0, class_id=0, score=0.9,
            status="confirmed", hits=5, missed_s=0.0, age=5, class_switches=0, source="fused",
        )

    # Move +x, hover still for 1.0s (10 steps of 0.1s), then turn +90 deg toward +y
    ext.observe([_tr(0.20, 0.50)], gray, dt_s=0.1)
    ext.observe([_tr(0.25, 0.50)], gray, dt_s=0.1)
    for _ in range(10):
        ext.observe([_tr(0.25, 0.50)], gray, dt_s=0.1)
    ext.observe([_tr(0.25, 0.55)], gray, dt_s=0.1)

    feats = ext.extract(1)
    assert feats is not None
    # True angular turn is pi/2 rad over 1.1 s (~1.428 rad/s), NOT pi/2 over 0.1 s (~15.7 rad/s)
    assert feats["turn_rate_rms"] == pytest.approx((np.pi / 2.0) / 1.1, rel=0.05)


def test_identifier_feature_cache_roundtrip_and_from_cache_training(tmp_path):
    rng = np.random.default_rng(7)
    n_feat = len(IDENTIFIER_FEATURE_NAMES)
    X_tr = np.vstack([
        rng.normal(loc=1.5, scale=0.4, size=(20, n_feat)),
        rng.normal(loc=-1.5, scale=0.4, size=(20, n_feat)),
    ])
    y_tr = np.array([0] * 20 + [3] * 20, dtype=np.int64)
    X_va = np.vstack([
        rng.normal(loc=1.5, scale=0.4, size=(8, n_feat)),
        rng.normal(loc=-1.5, scale=0.4, size=(8, n_feat)),
    ])
    y_va = np.array([0] * 8 + [3] * 8, dtype=np.int64)

    cache_path = tmp_path / "feat_cache.npz"
    save_feature_cache(cache_path, X_tr, y_tr, X_va, y_va, meta={"n_train_clips": 10, "n_val_clips": 4})
    xtr2, ytr2, xva2, yva2, meta2 = load_feature_cache(cache_path)
    assert xtr2.shape == X_tr.shape and np.allclose(xtr2, X_tr)
    assert meta2["n_train_clips"] == 10

    out_json = tmp_path / "identifier.json"
    res = train_identifier_from_clips(
        out_path=out_json,
        from_cache=cache_path,
        l2_reg=1.0,
        log_mlflow=False,
        verbose=False,
    )
    assert res["val_acc"] >= 0.90
    assert res["val_confusion"]["quad"]["quad"] >= 7
    assert res["feature_weights"][0][1] != 0.0
    loaded = TrackIdentifier.load(out_json)
    assert loaded.is_fitted is True
    assert loaded.train_metrics["val_acc"] == res["val_acc"]


def test_fuse_detections_suppresses_trailing_motion_wake():
    cfg = VisionConfig(yolo_conf_low=0.10, yolo_conf_high=0.45, confirm_thresh=0.50)
    yb = BBox(cx=0.50, cy=0.50, w=0.024, h=0.024, class_id=0, score=0.85, source="policy")
    leading_motion = BBox(cx=0.50, cy=0.50, w=0.024, h=0.024, class_id=None, score=0.80, source="motion")
    trailing_wake = BBox(cx=0.472, cy=0.50, w=0.012, h=0.024, class_id=None, score=0.65, source="motion")
    distant_target = BBox(cx=0.80, cy=0.50, w=0.02, h=0.02, class_id=None, score=0.80, source="motion")

    fused = fuse_detections([yb], [leading_motion, trailing_wake, distant_target], cfg)
    assert len(fused) == 2
    by_cx = {round(b.cx, 2): b for b in fused}
    assert by_cx[0.50].source == "fused"
    assert by_cx[0.80].source == "motion"
    assert 0.47 not in {round(b.cx, 2) for b in fused}
