"""Unit tests for Phase 2 `app/vision`: IR-safe YOLO training kwargs, run_config, and YoloIRDetector."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from app.vision.config import VisionConfig
from app.vision.detector import YoloIRDetector, load_run_config
from app.vision.train_yolo import build_train_kwargs, save_run_config


class _FakeBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)
        self.cls = torch.tensor(cls, dtype=torch.int64)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


class _FakeResult:
    def __init__(self, boxes: _FakeBoxes) -> None:
        self.boxes = boxes


class _FakeYoloModel:
    def __init__(self) -> None:
        self.seen_shapes: list[tuple[int, ...]] = []
        self.seen_imgs: list[np.ndarray] = []

    def predict(self, img: np.ndarray, **kwargs) -> list[_FakeResult]:
        _ = kwargs
        self.seen_shapes.append(tuple(img.shape))
        self.seen_imgs.append(img.copy())
        # Emit one active quad (cls=0) and one inactive decoy (cls=2)
        boxes = _FakeBoxes(
            xyxy=np.array([[100.0, 200.0, 140.0, 240.0], [300.0, 300.0, 320.0, 320.0]]),
            conf=np.array([0.82, 0.91]),
            cls=np.array([0, 2]),
        )
        return [_FakeResult(boxes)]


def test_build_train_kwargs_enforces_ir_safe_augmentations(tmp_path):
    cfg = VisionConfig(img_size=1024, input_mode="ir_triplet")
    kwargs = build_train_kwargs(tmp_path / "data.yaml", cfg, epochs=15, batch=4, device="cpu")
    assert kwargs["imgsz"] == 1024
    assert kwargs["hsv_h"] == 0.0
    assert kwargs["hsv_s"] == 0.0
    assert kwargs["mosaic"] == 0.0
    assert kwargs["mixup"] == 0.0
    assert kwargs["device"] == "cpu"


def test_save_and_load_run_config_round_trip(tmp_path):
    run_dir = tmp_path / "runs" / "vision" / "ir_smoke"
    weights = run_dir / "weights" / "best.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b"stub")

    cfg = VisionConfig(input_mode="ir_diff", temporal_dt_s=0.15, active_class_ids=(0, 3))
    save_run_config(
        run_dir,
        cfg,
        model_name="yolo11s.pt",
        data_yaml=tmp_path / "data.yaml",
        epochs=10,
        batch=4,
        best_weights=weights,
    )
    loaded = load_run_config(weights)
    assert loaded == cfg


def test_yolo_ir_detector_ring_buffer_and_video_prediction(tmp_path):
    video_path = tmp_path / "ir.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (512, 512))
    for fi in range(12):
        frame = np.full((512, 512, 3), 35, dtype=np.uint8)
        cx = 60 + fi * 10
        cv2.rectangle(frame, (cx - 4, 250), (cx + 4, 258), (235, 235, 235), -1)
        writer.write(frame)
    writer.release()

    fake_model = _FakeYoloModel()
    det = YoloIRDetector(cfg=VisionConfig(input_mode="ir_triplet", temporal_dt_s=0.10), model=fake_model)
    preds = det.predict_video(video_path, fps=30.0, conf=0.15)

    assert len(preds) == 12
    assert all(shape == (1024, 1024, 3) for shape in fake_model.seen_shapes)
    # After 2 * lag (= 6) frames, past and current channels differ at the moving target.
    assert not np.array_equal(fake_model.seen_imgs[-1][..., 0], fake_model.seen_imgs[-1][..., 2])

    # Inactive class 2 (decoy) is filtered out; active class 0 (quad) is normalized to [0, 1].
    assert len(preds[0]) == 1
    b = preds[0][0]
    assert b.class_id == 0
    assert b.source == "policy"
    assert abs(b.cx - (120.0 / 1024.0)) < 1e-4
    assert abs(b.cy - (220.0 / 1024.0)) < 1e-4
