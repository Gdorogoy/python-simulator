"""IR-only 1024x1024 YOLO + Motion + Track Identifier package."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from app.vision.config import (
    VALID_INPUT_MODES,
    VISION_CLASS_NAMES,
    VisionConfig,
    build_ir_3ch_frame,
    invert_ir_frame,
    to_ir_gray_1024,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DatasetExportSummary": ("app.vision.dataset", "DatasetExportSummary"),
    "discover_ir_clips": ("app.vision.dataset", "discover_ir_clips"),
    "export_yolo_dataset": ("app.vision.dataset", "export_yolo_dataset"),
    "invert_existing_dataset": ("app.vision.dataset", "invert_existing_dataset"),
    "YoloIRDetector": ("app.vision.detector", "YoloIRDetector"),
    "load_run_config": ("app.vision.detector", "load_run_config"),
    "build_train_kwargs": ("app.vision.train_yolo", "build_train_kwargs"),
    "train_yolo_ir": ("app.vision.train_yolo", "train_yolo_ir"),
    "IRMotionDetector": ("app.vision.motion", "IRMotionDetector"),
    "fuse_detections": ("app.vision.fusion", "fuse_detections"),
    "ClassStabilizer": ("app.vision.tracker", "ClassStabilizer"),
    "TrackState": ("app.vision.tracker", "TrackState"),
    "KalmanTrackManager": ("app.vision.tracker", "KalmanTrackManager"),
    "VisionPipeline": ("app.vision.pipeline", "VisionPipeline"),
    "IDENTIFIER_FEATURE_NAMES": ("app.vision.identifier", "IDENTIFIER_FEATURE_NAMES"),
    "TrackFeatureExtractor": ("app.vision.identifier", "TrackFeatureExtractor"),
    "TrackIdentifier": ("app.vision.identifier", "TrackIdentifier"),
    "train_identifier_from_clips": ("app.vision.identifier", "train_identifier_from_clips"),
    "ClipEvalResult": ("app.vision.eval_buckets", "ClipEvalResult"),
    "evaluate_clip": ("app.vision.eval_buckets", "evaluate_clip"),
    "evaluate_clips_by_bucket": ("app.vision.eval_buckets", "evaluate_clips_by_bucket"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = import_module(mod_name)
    return getattr(mod, attr_name)


__all__ = [
    "ClassStabilizer",
    "ClipEvalResult",
    "DatasetExportSummary",
    "IDENTIFIER_FEATURE_NAMES",
    "IRMotionDetector",
    "KalmanTrackManager",
    "TrackFeatureExtractor",
    "TrackIdentifier",
    "TrackState",
    "VALID_INPUT_MODES",
    "VISION_CLASS_NAMES",
    "VisionConfig",
    "VisionPipeline",
    "YoloIRDetector",
    "build_ir_3ch_frame",
    "build_train_kwargs",
    "discover_ir_clips",
    "evaluate_clip",
    "evaluate_clips_by_bucket",
    "export_yolo_dataset",
    "fuse_detections",
    "invert_existing_dataset",
    "invert_ir_frame",
    "load_run_config",
    "to_ir_gray_1024",
    "train_identifier_from_clips",
    "train_yolo_ir",
]
