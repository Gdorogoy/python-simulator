"""Unit tests for the Vision bounding-box drawer, Policy-vs-Truth evaluator, and clip service."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.vision.bbox_drawer import (
    BBox,
    box_iou,
    draw_boxes_on_frame,
    evaluate_policy_vs_truth,
    load_saved_policy_boxes,
    load_truth_boxes,
    render_annotated_video,
    run_motion_policy,
    stratified_sample_clips,
)
from app.vision.clip_service import EvalBucketJobManager, _resolve_identifier_arg, buckets_for_tier, resolve_workspace_path
from app.vision.config import VisionConfig
from app.vision.eval_buckets import evaluate_clip_yolo


def _make_fake_clip(
    clip_dir: Path,
    *,
    n_frames: int = 8,
    wh: tuple[int, int] = (160, 120),
    bucket_m: list[float] | None = None,
) -> Path:
    clip_dir.mkdir(parents=True, exist_ok=True)
    w, h = wh
    video_path = clip_dir / "regular_full.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    labels_full = clip_dir / "labels_full"
    labels_full.mkdir(parents=True, exist_ok=True)

    for fi in range(n_frames):
        frame = np.full((h, w, 3), 24, dtype=np.uint8)
        cx_px = 30 + fi * 12
        cy_px = 60
        cv2.rectangle(frame, (cx_px - 6, cy_px - 6), (cx_px + 6, cy_px + 6), (245, 245, 245), -1)
        writer.write(frame)
        (labels_full / f"frame_{fi:04d}.txt").write_text(
            f"0 {cx_px / w:.6f} {cy_px / h:.6f} {12 / w:.6f} {12 / h:.6f}\n",
            encoding="ascii",
        )
    writer.release()

    meta = {
        "sensor_tier": "tier2",
        "fps": 30,
        "n_frames": n_frames,
        "bucket_m": bucket_m or [300.0, 800.0],
        "class_name": "quad",
        "bg_mode": "mountains",
        "videos": ["regular_full.mp4"],
    }
    (clip_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return clip_dir


def test_box_iou_and_policy_vs_truth_metrics():
    gt = BBox(cx=0.5, cy=0.5, w=0.1, h=0.1, class_id=0, source="truth")
    pol_hit = BBox(cx=0.51, cy=0.5, w=0.1, h=0.1, class_id=0, score=0.85, source="policy")
    pol_fp = BBox(cx=0.1, cy=0.1, w=0.05, h=0.05, class_id=0, score=0.40, source="policy")

    assert box_iou(gt, gt) == pytest.approx(1.0)
    assert 0.7 < box_iou(gt, pol_hit) < 0.9

    summary, per_frame = evaluate_policy_vs_truth(
        {0: [gt], 1: [gt]},
        {0: [pol_hit, pol_fp], 1: []},
        video_wh=(1000, 1000),
        iou_thresh=0.5,
    )
    assert summary.tp == 1
    assert summary.fp == 1
    assert summary.fn == 1
    assert summary.recall == pytest.approx(0.5)
    assert summary.precision == pytest.approx(0.5)
    assert summary.median_truth_w_px == pytest.approx(100.0)
    assert per_frame[0]["tp"] == 1 and per_frame[1]["fn"] == 1


def test_load_truth_run_motion_policy_and_render_mp4(tmp_path):
    clip = _make_fake_clip(tmp_path / "clip_00000_tier2_quad_mountains_b300_800")
    truth = load_truth_boxes(clip, video_name="regular_full.mp4")
    assert len(truth) == 8
    assert truth[0][0].class_name == "quad"

    motion = run_motion_policy(clip / "regular_full.mp4", diff_thresh=20)
    assert len(motion) == 8
    assert any(len(motion[f]) >= 1 for f in range(1, 8))

    out_mp4 = render_annotated_video(
        clip,
        video_name="regular_full.mp4",
        out_path=tmp_path / "out_sbs.mp4",
        show_truth=True,
        policy_boxes=motion,
        side_by_side=True,
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 0

    drawn = draw_boxes_on_frame(
        np.zeros((120, 160, 3), dtype=np.uint8),
        truth_boxes=truth[0],
        policy_boxes=motion[2],
        hud_lines=["frame 2"],
    )
    assert drawn.shape == (120, 160, 3)
    assert drawn.sum() > 0


def test_load_saved_policy_predictions_json(tmp_path):
    clip = _make_fake_clip(tmp_path / "clip_saved")
    (clip / "predictions.json").write_text(
        json.dumps({"frames": {"0": [{"cx": 0.25, "cy": 0.5, "w": 0.08, "h": 0.08, "class_id": 0, "score": 0.77}]}}),
        encoding="utf-8",
    )
    pol = load_saved_policy_boxes(clip, video_name="regular_full.mp4")
    assert len(pol[0]) == 1
    assert pol[0][0].score == pytest.approx(0.77)


def test_stratified_sample_spreads_across_buckets(tmp_path):
    buckets = [[300.0, 800.0], [800.0, 1200.0], [1200.0, 2000.0]]
    dirs = []
    for i in range(9):
        b = buckets[i % 3]
        d = tmp_path / f"clip_{i:05d}"
        d.mkdir()
        (d / "metadata.json").write_text(json.dumps({"bucket_m": b}), encoding="utf-8")
        dirs.append(d)

    picked = stratified_sample_clips(dirs, k=6, seed=42)
    assert len(picked) == 6
    picked_buckets = [tuple(json.loads((p / "metadata.json").read_text())["bucket_m"]) for p in picked]
    for b in buckets:
        assert picked_buckets.count(tuple(b)) == 2


def test_resolve_workspace_path_blocks_escape():
    with pytest.raises(ValueError, match="inside the project workspace"):
        resolve_workspace_path("../../outside_folder", allow_missing=True)


def test_buckets_for_tier_counts():
    assert len(buckets_for_tier("tier1")) == 3
    assert len(buckets_for_tier("tier2")) == 4


def test_eval_bucket_job_manager_delete_clips_and_safety(tmp_path, monkeypatch):
    import app.vision.clip_service as cs

    monkeypatch.setattr(cs, "REPO_ROOT", tmp_path)
    run_dir = tmp_path / "app" / "temp" / "eval_runs" / "eval_test_1"
    clip_dir = run_dir / "tier2" / "clip_00000_tier2_quad_mountains_b300_800"
    clip_dir.mkdir(parents=True, exist_ok=True)
    (clip_dir / "ir.mp4").write_bytes(b"0" * 1024)
    (run_dir / "eval_meta.json").write_text(
        json.dumps({"eval_id": "eval_test_1", "sensor": "tier2", "clips_per_bucket": 5, "status": "done"}),
        encoding="utf-8",
    )
    (run_dir / "eval_report.json").write_text(
        json.dumps({"overall": {"passed_clips": 1, "clips": 1, "pass_rate": 1.0}}),
        encoding="utf-8",
    )

    mgr = EvalBucketJobManager()
    runs = mgr.list_runs()
    assert len(runs) == 1
    assert runs[0]["clips_exist"] is True

    with pytest.raises(ValueError):
        mgr.delete_eval_clips("../escape")

    res = mgr.delete_eval_clips("eval_test_1", delete_run=False)
    assert res["deleted_run"] is False
    assert res["clips_exist"] is False
    assert not (run_dir / "tier2").exists()
    assert (run_dir / "eval_report.json").is_file()

    res_full = mgr.delete_eval_clips("eval_test_1", delete_run=True)
    assert res_full["deleted_run"] is True
    assert not run_dir.exists()


def test_evaluate_clip_yolo_with_stub_detector(tmp_path):
    clip_dir = tmp_path / "clip_yolo_eval"
    clip_dir.mkdir(parents=True, exist_ok=True)
    w, h, n_frames = 128, 128, 8
    writer = cv2.VideoWriter(str(clip_dir / "ir.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    labels_dir = clip_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    for fi in range(n_frames):
        writer.write(np.zeros((h, w, 3), dtype=np.uint8))
        (labels_dir / f"frame_{fi:04d}.txt").write_text("0 0.500000 0.500000 0.100000 0.100000\n", encoding="ascii")
    writer.release()

    (clip_dir / "metadata.json").write_text(
        json.dumps({"sensor_tier": "tier2", "fps": 30, "n_frames": n_frames, "bucket_m": [300.0, 800.0], "class_name": "quad", "bg_mode": "mountains"}),
        encoding="utf-8",
    )

    class _StubDetector:
        cfg = VisionConfig(clip_pass_frame_frac=0.75)

        def predict_video(self, video_path, *, fps=None, conf=None):
            return {fi: [BBox(cx=0.5, cy=0.5, w=0.1, h=0.1, class_id=0, score=0.9, source="policy")] for fi in range(n_frames)}

    res = evaluate_clip_yolo(clip_dir, cfg=_StubDetector.cfg, detector=_StubDetector())
    assert res.passed is True
    assert res.frame_acc == pytest.approx(1.0)
    assert res.bg_mode == "mountains"


def test_resolve_identifier_arg_handles_off_and_auto():
    assert _resolve_identifier_arg("off") == (False, None)
    assert _resolve_identifier_arg("OFF") == (False, None)
    assert _resolve_identifier_arg("") == (True, None)
    assert _resolve_identifier_arg(None) == (True, None)
