"""Unit tests for Phase 4 `app/vision`: TrackFeatureExtractor, TrackIdentifier, pipeline ID, and bucket eval."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.vision.bbox_drawer import BBox
from app.vision.config import VisionConfig
from app.vision.detector import YoloIRDetector
from app.vision.eval_buckets import (
    aggregate_clip_results,
    evaluate_clip,
    format_eval_report,
    score_predictions_vs_truth,
)
from app.vision.identifier import (
    IDENTIFIER_FEATURE_NAMES,
    TrackFeatureExtractor,
    TrackIdentifier,
)
from app.vision.pipeline import VisionPipeline
from app.vision.tracker import TrackState


def _make_track(
    track_id: int,
    cx: float,
    cy: float,
    w: float = 0.01,
    h: float = 0.01,
    class_id: int | None = None,
    score: float = 0.5,
) -> TrackState:
    return TrackState(
        track_id=track_id,
        cx=cx,
        cy=cy,
        w=w,
        h=h,
        vx_norm_s=0.05,
        vy_norm_s=0.0,
        class_id=class_id,
        score=score,
        status="confirmed",
        hits=5,
        missed_s=0.0,
        age=5,
        class_switches=0,
        source="motion" if class_id is None else "fused",
    )


def test_thermal_contrast_is_polarity_invariant_between_white_hot_and_black_hot():
    cfg = VisionConfig(id_min_window_s=1.0)
    ext_wh = TrackFeatureExtractor(cfg)
    ext_bh = TrackFeatureExtractor(cfg)

    for step in range(15):
        img_wh = np.full((1024, 1024), 40, dtype=np.uint8)
        cx_px = 300 + step * 8
        cy_px = 512
        cv2.rectangle(img_wh, (cx_px - 6, cy_px - 6), (cx_px + 6, cy_px + 6), 220, -1)
        img_bh = 255 - img_wh

        tr = _make_track(1, cx=cx_px / 1024.0, cy=cy_px / 1024.0, w=12 / 1024.0, h=12 / 1024.0)
        ext_wh.observe([tr], img_wh, dt_s=0.10)
        ext_bh.observe([tr], img_bh, dt_s=0.10)

    f_wh = ext_wh.extract(1)
    f_bh = ext_bh.extract(1)
    assert f_wh is not None and f_bh is not None
    assert f_wh["thermal_contrast_abs"] > 5.0
    assert f_wh["thermal_contrast_abs"] == pytest.approx(f_bh["thermal_contrast_abs"], rel=1e-4)
    assert f_wh["thermal_contrast_cv"] == pytest.approx(f_bh["thermal_contrast_cv"], rel=1e-4)


def test_feature_extractor_ready_gate_and_kinematic_separation():
    cfg = VisionConfig(id_min_window_s=2.0, id_max_window_s=5.0)
    ext = TrackFeatureExtractor(cfg)
    bg = np.full((1024, 1024), 50, dtype=np.uint8)

    # Observe for 2.5 s at 10 Hz (26 frames)
    for fi in range(26):
        t = fi * 0.10
        # Track 1: straight, steady quad
        q_tr = _make_track(1, cx=0.10 + 0.02 * t, cy=0.30, w=0.008, h=0.008)
        # Track 2: bobbing, weaving bird with pulsing aspect ratio
        b_cy = 0.70 + 0.015 * math.sin(2.0 * math.pi * 1.2 * t)
        b_w = 0.008 * (1.0 + 0.35 * math.sin(2.0 * math.pi * 2.0 * t))
        b_tr = _make_track(2, cx=0.10 + 0.015 * t, cy=b_cy, w=b_w, h=0.008)

        ext.observe([q_tr, b_tr], bg, dt_s=0.10)
        if t < 1.95:
            assert ext.ready(1) is False
        elif t >= 2.05:
            assert ext.ready(1) is True
            assert ext.ready(2) is True

    fq = ext.extract(1)
    fb = ext.extract(2)
    assert fq is not None and fb is not None
    assert fq["path_straightness"] > fb["path_straightness"]
    assert fb["vert_bob_rms"] > fq["vert_bob_rms"] + 2.0
    assert fb["aspect_ratio_cv"] > fq["aspect_ratio_cv"] + 0.1


def test_track_identifier_physics_flock_soft_and_fit_save_load(tmp_path):
    ident = TrackIdentifier()
    # Quad swarm: 3 neighbors nearby, but straight path + zero bob + steady hot thermal
    quad_swarm_feats = {
        "speed_median": 0.05,
        "speed_cv": 0.05,
        "path_straightness": 0.98,
        "vert_bob_rms": 0.15,
        "turn_rate_rms": 0.05,
        "aspect_ratio_cv": 0.04,
        "thermal_contrast_abs": 7.0,
        "thermal_contrast_cv": 0.05,
        "flock_neighbors_mean": 3.0,
        "box_size_px_median": 6.0,
        "yolo_quad_vote": 0.0,
        "yolo_bird_vote": 0.0,
    }
    cls_q, conf_q = ident.predict(quad_swarm_feats)
    assert cls_q == 0
    assert conf_q > 0.5

    # Synthetic separable dataset for .fit() -> .save() -> .load()
    rng = np.random.default_rng(7)
    n = 80
    X = np.zeros((n, len(IDENTIFIER_FEATURE_NAMES)), dtype=np.float64)
    y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        is_quad = i < n // 2
        y[i] = 0 if is_quad else 3
        X[i] = [
            0.05 + rng.normal(0, 0.005),
            0.05 if is_quad else 0.35 + abs(rng.normal(0, 0.05)),
            0.97 if is_quad else 0.75 + rng.normal(0, 0.04),
            0.2 if is_quad else 4.5 + abs(rng.normal(0, 0.5)),
            0.05 if is_quad else 1.8 + abs(rng.normal(0, 0.2)),
            0.05 if is_quad else 0.30 + abs(rng.normal(0, 0.04)),
            8.0 if is_quad else 3.0 + abs(rng.normal(0, 0.5)),
            0.05 if is_quad else 0.30 + abs(rng.normal(0, 0.05)),
            0.2 if is_quad else 2.5 + abs(rng.normal(0, 0.4)),
            6.0,
            0.1 if is_quad else 0.0,
            0.0 if is_quad else 0.1,
        ]

    metrics = ident.fit(X, y, l2_reg=1.0)
    assert metrics["train_acc"] >= 0.95

    save_path = ident.save(tmp_path / "identifier.json")
    loaded = TrackIdentifier.load(save_path)
    assert loaded.is_fitted is True
    assert loaded.predict(X[0])[0] == 0
    assert loaded.predict(X[-1])[0] == 3


class _EmptyYoloModel:
    """Simulates ultra-distant regime where YOLO outputs zero boxes."""

    def predict(self, img: np.ndarray, **kwargs) -> list[object]:
        _ = (img, kwargs)

        class _Res:
            boxes = None

        return [_Res()]


def test_vision_pipeline_classifies_motion_only_track_after_min_window(tmp_path):
    video_path = tmp_path / "ir.mp4"
    fps = 10.0
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (512, 512))
    for fi in range(30):  # 3.0 s clip
        frame = np.full((512, 512, 3), 30, dtype=np.uint8)
        cx = int(80 + fi * 10)
        cv2.rectangle(frame, (cx - 4, 252), (cx + 4, 260), (245, 245, 245), -1)
        writer.write(frame)
    writer.release()

    cfg = VisionConfig(id_min_window_s=2.0, id_max_window_s=5.0, track_min_hits=3)
    det = YoloIRDetector(cfg=cfg, model=_EmptyYoloModel())
    pipe = VisionPipeline(cfg=cfg, detector=det, use_identifier=True)

    tracks_by_frame, eff_fps = pipe.predict_video_tracks(video_path, fps=fps)
    assert eff_fps == pytest.approx(10.0)
    # Early frame (< 2.0 s) has motion track with no YOLO class yet; late frame (> 2.2 s) gets Stage 4 ID
    early_classes = [t.class_id for t in tracks_by_frame[5]]
    late_classes = [t.class_id for t in tracks_by_frame[28]]
    assert early_classes == [None]
    assert late_classes == [0]


def test_evaluate_clip_75_percent_gate_and_bucket_summary(tmp_path):
    cfg = VisionConfig(clip_pass_frame_frac=0.75, iou_thresh=0.25)
    truth = {fi: [BBox(cx=0.5, cy=0.5, w=0.05, h=0.05, class_id=0)] for fi in range(100)}

    # 74/100 correct -> FAIL
    preds_74 = {
        fi: [BBox(cx=0.5, cy=0.5, w=0.05, h=0.05, class_id=(0 if fi < 74 else 3), score=0.9, source="policy")]
        for fi in range(100)
    }
    res_74 = score_predictions_vs_truth(truth, preds_74, cfg=cfg, fps=30.0)
    assert res_74["frame_acc"] == pytest.approx(0.74)
    assert res_74["passed"] is False

    # 75/100 correct -> PASS
    preds_75 = {
        fi: [BBox(cx=0.5, cy=0.5, w=0.05, h=0.05, class_id=(0 if fi < 75 else 3), score=0.9, source="policy")]
        for fi in range(100)
    }
    res_75 = score_predictions_vs_truth(truth, preds_75, cfg=cfg, fps=30.0)
    assert res_75["frame_acc"] == pytest.approx(0.75)
    assert res_75["passed"] is True

    # End-to-end evaluate_clip on a dummy clip dir + report aggregation
    clip_dir = tmp_path / "clip_00001_tier2_quad_sky_b1200_2000"
    (clip_dir / "labels").mkdir(parents=True)
    (clip_dir / "metadata.json").write_text(
        json.dumps({"sensor_tier": "tier2", "class_name": "quad", "bucket_m": [1200, 2000], "fps": 10.0}),
        encoding="utf-8",
    )
    writer = cv2.VideoWriter(str(clip_dir / "ir.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (512, 512))
    for fi in range(28):
        frame = np.full((512, 512, 3), 30, dtype=np.uint8)
        cx = int(80 + fi * 10)
        cv2.rectangle(frame, (cx - 5, 251), (cx + 5, 261), (245, 245, 245), -1)
        writer.write(frame)
        (clip_dir / "labels" / f"frame_{fi:04d}.txt").write_text(
            f"0 {cx / 512.0:.6f} 0.500000 0.025000 0.025000\n",
            encoding="utf-8",
        )
    writer.release()

    clip_cfg = VisionConfig(id_min_window_s=0.5, id_max_window_s=3.0, track_min_hits=2, clip_pass_frame_frac=0.75)
    pipe = VisionPipeline(cfg=clip_cfg, detector=YoloIRDetector(cfg=clip_cfg, model=_EmptyYoloModel()))
    clip_res = evaluate_clip(clip_dir, pipe, cfg=clip_cfg)
    assert clip_res.bucket_label == "1200-2000m"
    assert clip_res.passed is True

    report = aggregate_clip_results([clip_res], pass_frac=0.75)
    assert report["overall"]["pass_rate"] == 1.0
    assert report["confusion_matrix"]["quad"]["quad"] == 1
    assert "By Range Bucket:" in format_eval_report(report)
