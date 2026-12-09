"""Stateful IR-1024 YOLO detector wrapper.

Maintains a timestamp-normalized ring buffer (`cfg.lag_frames(fps)`) and encodes every frame
with the exact same `build_ir_3ch_frame()` helper used during offline dataset export, eliminating
train/serve skew.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.vision.bbox_drawer import BBox
from app.vision.config import VisionConfig, build_ir_3ch_frame


def load_run_config(weights_path: str | Path) -> VisionConfig:
    """Load `run_config.json` next to `<run>/weights/best.pt` (or `<run>/`), or return defaults."""
    wp = Path(weights_path)
    candidates = (wp.parent / "run_config.json", wp.parent.parent / "run_config.json")
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        vc = data.get("vision_config") if isinstance(data, dict) else None
        if not isinstance(vc, dict):
            continue
        active = vc.get("active_class_ids", (0, 3))
        return VisionConfig(
            img_size=int(vc.get("img_size", 1024)),
            modality=str(vc.get("modality", "ir")),
            input_mode=str(vc.get("input_mode", "ir_triplet")),
            temporal_dt_s=float(vc.get("temporal_dt_s", 0.10)),
            sample_stride_s=float(vc.get("sample_stride_s", 0.33)),
            active_class_ids=tuple(int(c) for c in active),
            max_range_m=float(vc.get("max_range_m", 3500.0)),
            yolo_conf_low=float(vc.get("yolo_conf_low", 0.15)),
            yolo_conf_high=float(vc.get("yolo_conf_high", 0.60)),
            fusion_alpha=float(vc.get("fusion_alpha", 0.40)),
            iou_thresh=float(vc.get("iou_thresh", 0.25)),
            confirm_thresh=float(vc.get("confirm_thresh", 0.50)),
            coast_max_s=float(vc.get("coast_max_s", 2.0)),
            motion_diff_thresh=int(vc.get("motion_diff_thresh", 18)),
            motion_min_area_px=int(vc.get("motion_min_area_px", 4)),
            motion_max_area_frac=float(vc.get("motion_max_area_frac", 0.08)),
            motion_max_boxes=int(vc.get("motion_max_boxes", 8)),
            class_ema_beta=float(vc.get("class_ema_beta", 0.20)),
            class_switch_margin=float(vc.get("class_switch_margin", 0.20)),
            class_switch_streak=int(vc.get("class_switch_streak", 5)),
            track_min_hits=int(vc.get("track_min_hits", 3)),
            track_match_dist_norm=float(vc.get("track_match_dist_norm", 0.06)),
        )
    return VisionConfig()


class YoloIRDetector:
    """Temporal IR YOLO-1024 detector matching `app/vision/dataset.py` encoding."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        cfg: VisionConfig | None = None,
        *,
        device: str = "auto",
        model: Any = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path is not None else None
        if cfg is not None:
            self.cfg = cfg
        elif self.weights_path is not None:
            self.cfg = load_run_config(self.weights_path)
        else:
            self.cfg = VisionConfig()
        self.device = device
        self._model = model
        self._ring: deque[np.ndarray] = deque()
        self._ring_lag: int | None = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        if self.weights_path is None:
            raise ValueError("weights_path is required when no preloaded model is provided")
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed in this Python env; run `uv sync` or install ultralytics."
            ) from exc
        self._model = YOLO(str(self.weights_path))
        return self._model

    def reset(self) -> None:
        """Clear temporal frame history between clips or camera jumps."""
        self._ring.clear()
        self._ring_lag = None

    def encode_step(self, ir_frame: np.ndarray, *, fps: float = 30.0) -> np.ndarray:
        """Push `ir_frame` into the timestamp-matched ring buffer and return `(img_size, img_size, 3)` uint8."""
        lag = self.cfg.lag_frames(fps)
        if self._ring_lag != lag:
            self._ring = deque(maxlen=2 * lag + 1)
            self._ring_lag = lag
        self._ring.append(ir_frame)
        cur = self._ring[-1]
        prev1 = self._ring[-1 - lag] if len(self._ring) > lag else self._ring[0]
        prev2 = self._ring[0] if len(self._ring) > 2 * lag else prev1
        return build_ir_3ch_frame(
            cur,
            prev1,
            prev2,
            mode=self.cfg.input_mode,
            img_size=self.cfg.img_size,
        )

    def predict_frame(
        self,
        ir_frame: np.ndarray,
        *,
        fps: float = 30.0,
        conf: float | None = None,
    ) -> list[BBox]:
        """Run temporal encoding + YOLO prediction on one incoming IR frame."""
        model = self._ensure_model()
        img_1024 = self.encode_step(ir_frame, fps=fps)
        eff_conf = self.cfg.yolo_conf_low if conf is None else float(conf)

        predict_kwargs: dict[str, Any] = {
            "conf": eff_conf,
            "imgsz": self.cfg.img_size,
            "verbose": False,
        }
        if self.device != "auto":
            predict_kwargs["device"] = self.device

        res = model.predict(img_1024, **predict_kwargs)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)

        active = set(self.cfg.active_class_ids)
        sz = float(self.cfg.img_size)
        boxes: list[BBox] = []
        for (x1, y1, x2, y2), sc, cid in zip(xyxy, confs, clss):
            cid_int = int(cid)
            if cid_int not in active:
                continue
            bw = max(float(x2 - x1) / sz, 0.0)
            bh = max(float(y2 - y1) / sz, 0.0)
            if bw <= 0.0 or bh <= 0.0:
                continue
            boxes.append(
                BBox(
                    cx=float(np.clip(0.5 * (x1 + x2) / sz, 0.0, 1.0)),
                    cy=float(np.clip(0.5 * (y1 + y2) / sz, 0.0, 1.0)),
                    w=float(np.clip(bw, 0.0, 1.0)),
                    h=float(np.clip(bh, 0.0, 1.0)),
                    class_id=cid_int,
                    score=float(sc),
                    source="policy",
                )
            )
        return boxes

    def predict_video(
        self,
        video_path: str | Path,
        *,
        fps: float | None = None,
        conf: float | None = None,
    ) -> dict[int, list[BBox]]:
        """Run sequential temporal prediction across every frame of an `ir.mp4` clip."""
        self.reset()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {video_path}")

        eff_fps = float(fps if fps is not None else (cap.get(cv2.CAP_PROP_FPS) or 30.0))
        if eff_fps <= 0.0:
            eff_fps = 30.0

        out: dict[int, list[BBox]] = {}
        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                out[frame_idx] = self.predict_frame(frame, fps=eff_fps, conf=conf)
                frame_idx += 1
        finally:
            cap.release()
        return out
