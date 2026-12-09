"""End-to-end IR vision pipeline: Motion + YOLO-1024 + Fusion + Kalman Tracker + Stage 4 Identifier."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from app.vision.bbox_drawer import BBox
from app.vision.config import VisionConfig, to_ir_gray_1024
from app.vision.detector import YoloIRDetector, load_run_config
from app.vision.fusion import fuse_detections
from app.vision.identifier import TrackFeatureExtractor, TrackIdentifier
from app.vision.motion import IRMotionDetector
from app.vision.tracker import ClassStabilizer, KalmanTrackManager, TrackState


def _resolve_identifier(
    weights_path: str | Path | None,
    identifier: TrackIdentifier | None,
    identifier_path: str | Path | None,
    use_identifier: bool,
) -> TrackIdentifier | None:
    if not use_identifier:
        return None
    if identifier is not None:
        return identifier
    if identifier_path is not None:
        return TrackIdentifier.load(identifier_path)
    if weights_path is not None:
        wp = Path(weights_path)
        for cand in (wp.parent.parent / "identifier.json", wp.parent / "identifier.json"):
            if cand.is_file():
                return TrackIdentifier.load(cand)
    return TrackIdentifier()


class VisionPipeline:
    """Stateful perception pipeline: Motion + YoloIRDetector + Fusion + KalmanTracker + Stage 4 ID."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        cfg: VisionConfig | None = None,
        *,
        device: str = "auto",
        detector: YoloIRDetector | None = None,
        motion: IRMotionDetector | None = None,
        tracker: KalmanTrackManager | None = None,
        identifier: TrackIdentifier | None = None,
        identifier_path: str | Path | None = None,
        use_identifier: bool = True,
    ) -> None:
        if cfg is not None:
            eff_cfg = cfg
        elif detector is not None:
            eff_cfg = detector.cfg
        elif weights_path is not None:
            eff_cfg = load_run_config(weights_path)
        else:
            eff_cfg = VisionConfig()

        self.cfg = eff_cfg
        self.detector = detector or YoloIRDetector(weights_path, cfg=eff_cfg, device=device)
        self.motion = motion or IRMotionDetector(eff_cfg)
        self.tracker = tracker or KalmanTrackManager(eff_cfg)
        self.use_identifier = bool(use_identifier)
        self.feature_extractor = TrackFeatureExtractor(eff_cfg)
        self.identifier = _resolve_identifier(weights_path, identifier, identifier_path, self.use_identifier)
        self._id_stabilizers: dict[int, ClassStabilizer] = {}

    def reset(self) -> None:
        """Reset detector ring buffer, motion history, active tracks, and feature buffers."""
        self.detector.reset()
        self.motion.reset()
        self.tracker.reset()
        self.feature_extractor.reset()
        self._id_stabilizers.clear()

    def step(
        self,
        ir_frame: np.ndarray,
        *,
        fps: float = 30.0,
        camera_moving: bool = False,
    ) -> list[TrackState]:
        """Process one incoming IR frame and return stabilized `TrackState` objects."""
        dt_s = 1.0 / max(float(fps), 1e-3)
        motion_boxes = self.motion.update(ir_frame, dt_s=dt_s, camera_moving=camera_moving)
        yolo_boxes = self.detector.predict_frame(ir_frame, fps=fps, conf=self.cfg.yolo_conf_low)
        fused = fuse_detections(yolo_boxes, motion_boxes, self.cfg)
        tracks = self.tracker.update(fused, dt_s=dt_s)

        ir_gray = to_ir_gray_1024(ir_frame, self.cfg.img_size)
        self.feature_extractor.observe(tracks, ir_gray, dt_s=dt_s)

        if not self.use_identifier or self.identifier is None:
            return tracks

        live_ids = set(self.feature_extractor._buffers.keys()) | {tr.track_id for tr in tracks}
        for tid in list(self._id_stabilizers.keys()):
            if tid not in live_ids:
                self._id_stabilizers.pop(tid, None)

        refined: list[TrackState] = []
        for tr in tracks:
            if self.feature_extractor.ready(tr.track_id):
                feats = self.feature_extractor.extract(tr.track_id)
                if feats is not None:
                    id_cls, id_conf = self.identifier.predict(feats)
                    stab = self._id_stabilizers.get(tr.track_id)
                    if stab is None:
                        stab = ClassStabilizer(
                            beta=self.cfg.class_ema_beta,
                            switch_margin=self.cfg.class_switch_margin,
                            switch_streak_k=self.cfg.class_switch_streak,
                        )
                        if tr.class_id is not None:
                            stab.update(tr.class_id, tr.score)
                        self._id_stabilizers[tr.track_id] = stab
                    stable_cls, stable_conf = stab.update(id_cls, id_conf)
                    refined.append(
                        replace(
                            tr,
                            class_id=stable_cls,
                            score=round(float(stable_conf), 4),
                            class_switches=tr.class_switches + stab.switches,
                            source="stage4",
                        )
                    )
                    continue
            refined.append(tr)
        return refined

    def predict_video_tracks(
        self,
        video_path: str | Path,
        *,
        fps: float | None = None,
        include_tentative: bool = False,
        camera_moving: bool = False,
    ) -> tuple[dict[int, list[TrackState]], float]:
        """Run full pipeline over every frame of an `ir.mp4` clip and return `(tracks_by_frame, eff_fps)`."""
        self.reset()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {video_path}")

        eff_fps = float(fps if fps is not None else (cap.get(cv2.CAP_PROP_FPS) or 30.0))
        if eff_fps <= 0.0:
            eff_fps = 30.0

        allowed_status = ("tentative", "confirmed", "coasting") if include_tentative else ("confirmed", "coasting")
        out: dict[int, list[TrackState]] = {}
        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                tracks = self.step(frame, fps=eff_fps, camera_moving=camera_moving)
                out[frame_idx] = [t for t in tracks if t.status in allowed_status]
                frame_idx += 1
        finally:
            cap.release()
        return out, eff_fps

    def predict_video(
        self,
        video_path: str | Path,
        *,
        fps: float | None = None,
        include_tentative: bool = False,
        camera_moving: bool = False,
    ) -> dict[int, list[BBox]]:
        """Run full stabilized pipeline over every frame of an `ir.mp4` clip."""
        tracks_by_frame, _ = self.predict_video_tracks(
            video_path,
            fps=fps,
            include_tentative=include_tentative,
            camera_moving=camera_moving,
        )
        return {fi: [t.to_bbox() for t in tracks] for fi, tracks in tracks_by_frame.items()}
