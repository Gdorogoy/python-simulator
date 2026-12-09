"""Phase 4 Track Identifier: 2-5 s behavioral, thermal, and flock classification (`quad` vs `bird`).

At 1200-3500 m, targets shrink to small IR dots where single-frame shape is ambiguous.
This module observes each tracked target over a rolling 2-5 s window, extracts 12
polarity-safe kinematic/thermal/flock/YOLO features, and classifies via either a trained
L2-regularized logistic regression model or a physics-weighted fallback.

Usage:
    uv run python -m app.vision.identifier --clips app/clips/tier1 app/clips/tier2 \\
        --weights runs/vision/ir_500_v1/weights/best.pt --out runs/vision/ir_500_v1/identifier.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
from scipy.optimize import minimize

from app.vision.bbox_drawer import BBox, box_iou, load_truth_boxes
from app.vision.config import VisionConfig
from app.vision.dataset import _assign_clip_splits, _read_metadata, discover_ir_clips
from app.vision.tracker import TrackState

IDENTIFIER_FEATURE_NAMES: tuple[str, ...] = (
    "speed_median",
    "speed_cv",
    "path_straightness",
    "vert_bob_rms",
    "turn_rate_rms",
    "aspect_ratio_cv",
    "thermal_contrast_abs",
    "thermal_contrast_cv",
    "flock_neighbors_mean",
    "box_size_px_median",
    "yolo_quad_vote",
    "yolo_bird_vote",
)


def _sigmoid(z: float) -> float:
    if z >= 30.0:
        return 1.0 - 1e-13
    if z <= -30.0:
        return 1e-13
    return float(1.0 / (1.0 + math.exp(-z)))


def _compute_thermal_contrast(ir_gray: np.ndarray, cx: float, cy: float, w: float, h: float) -> float:
    """Polarity-safe local contrast `max(|p95_in - bg_med|, |p05_in - bg_med|) / (bg_spread + 1)`."""
    img_h, img_w = ir_gray.shape[:2]
    bw = max(2, int(round(w * img_w)))
    bh = max(2, int(round(h * img_h)))
    px = int(round(cx * img_w))
    py = int(round(cy * img_h))

    x1 = max(0, px - bw // 2)
    x2 = min(img_w, max(x1 + 1, px + (bw + 1) // 2))
    y1 = max(0, py - bh // 2)
    y2 = min(img_h, max(y1 + 1, py + (bh + 1) // 2))
    roi = ir_gray[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0

    pad_x = max(6, bw)
    pad_y = max(6, bh)
    ox1 = max(0, x1 - pad_x)
    ox2 = min(img_w, x2 + pad_x)
    oy1 = max(0, y1 - pad_y)
    oy2 = min(img_h, y2 + pad_y)

    outer = ir_gray[oy1:oy2, ox1:ox2]
    ring_mask = np.ones(outer.shape, dtype=bool)
    ring_mask[(y1 - oy1) : (y2 - oy1), (x1 - ox1) : (x2 - ox1)] = False
    bg = outer[ring_mask]
    if bg.size < 4:
        bg = outer.ravel()

    bg_f = bg.astype(np.float64)
    bg_med = float(np.median(bg_f))
    mad = float(np.median(np.abs(bg_f - bg_med))) * 1.4826
    bg_spread = max(mad, float(np.std(bg_f)))

    roi_f = roi.astype(np.float64)
    p95 = float(np.percentile(roi_f, 95))
    p05 = float(np.percentile(roi_f, 5))
    peak_diff = max(abs(p95 - bg_med), abs(p05 - bg_med))
    return float(peak_diff / (bg_spread + 1.0))


@dataclass(frozen=True)
class _Obs:
    t_s: float
    cx: float
    cy: float
    w: float
    h: float
    contrast: float
    neighbors: int
    class_id: int | None
    score: float
    box_size_px: float


class TrackFeatureExtractor:
    """Rolling 2-5 s per-track feature buffer for behavioral and thermal identification."""

    def __init__(self, cfg: VisionConfig = VisionConfig()) -> None:
        self.cfg = cfg
        self._clock_s: float = 0.0
        self._buffers: dict[int, deque[_Obs]] = {}
        self._last_seen_s: dict[int, float] = {}

    def reset(self) -> None:
        """Clear all accumulated track histories."""
        self._clock_s = 0.0
        self._buffers.clear()
        self._last_seen_s.clear()

    def observe(
        self,
        tracks: Sequence[TrackState],
        ir_gray_1024: np.ndarray,
        *,
        dt_s: float,
    ) -> None:
        """Record one frame of `tracks` + `ir_gray_1024` and prune expired buffers."""
        dt = max(float(dt_s), 1e-4)
        self._clock_s += dt
        now = self._clock_s
        min_keep_t = now - self.cfg.id_max_window_s

        active_centers = [(tr.track_id, tr.cx, tr.cy) for tr in tracks]
        rad = self.cfg.id_flock_radius_norm

        for tr in tracks:
            if tr.status == "coasting":
                # Keep the buffer alive while coasting, without injecting predicted thermal/box samples
                self._last_seen_s[tr.track_id] = now
                continue

            neighbors = sum(
                1
                for oid, ocx, ocy in active_centers
                if oid != tr.track_id and math.hypot(tr.cx - ocx, tr.cy - ocy) <= rad
            )
            contrast = _compute_thermal_contrast(ir_gray_1024, tr.cx, tr.cy, tr.w, tr.h)
            box_px = max(tr.w, tr.h) * float(self.cfg.img_size)
            obs = _Obs(
                t_s=now,
                cx=float(tr.cx),
                cy=float(tr.cy),
                w=float(tr.w),
                h=float(tr.h),
                contrast=contrast,
                neighbors=int(neighbors),
                class_id=tr.class_id,
                score=float(tr.score),
                box_size_px=float(box_px),
            )
            buf = self._buffers.setdefault(tr.track_id, deque())
            buf.append(obs)
            self._last_seen_s[tr.track_id] = now
            while buf and buf[0].t_s < min_keep_t:
                buf.popleft()

        stale_cutoff = self.cfg.coast_max_s + 1.0
        for tid in list(self._buffers.keys()):
            if (now - self._last_seen_s.get(tid, now)) > stale_cutoff:
                self._buffers.pop(tid, None)
                self._last_seen_s.pop(tid, None)

    def track_duration_s(self, track_id: int) -> float:
        """Elapsed time spanned by buffered observations for `track_id`."""
        buf = self._buffers.get(track_id)
        if not buf or len(buf) < 2:
            return 0.0
        return float(buf[-1].t_s - buf[0].t_s)

    def ready(self, track_id: int) -> bool:
        """True once `track_id` has accumulated at least `cfg.id_min_window_s` and >= 5 samples."""
        buf = self._buffers.get(track_id)
        if buf is None or len(buf) < 5:
            return False
        return (buf[-1].t_s - buf[0].t_s) >= (self.cfg.id_min_window_s - 1e-6)

    def extract(self, track_id: int) -> dict[str, float] | None:
        """Compute the 12 polarity-safe feature values for `track_id`."""
        buf = self._buffers.get(track_id)
        if not buf or len(buf) < 2:
            return None

        ts = np.array([o.t_s for o in buf], dtype=np.float64)
        cxs = np.array([o.cx for o in buf], dtype=np.float64)
        cys = np.array([o.cy for o in buf], dtype=np.float64)
        ws = np.array([o.w for o in buf], dtype=np.float64)
        hs = np.array([o.h for o in buf], dtype=np.float64)
        contrasts = np.array([o.contrast for o in buf], dtype=np.float64)
        neighbors = np.array([o.neighbors for o in buf], dtype=np.float64)
        box_pxs = np.array([o.box_size_px for o in buf], dtype=np.float64)

        dts = np.maximum(np.diff(ts), 1e-4)
        dxs = np.diff(cxs)
        dys = np.diff(cys)
        step_dists = np.hypot(dxs, dys)
        speeds = step_dists / dts

        speed_median = float(np.median(speeds))
        speed_mean = float(np.mean(speeds))
        speed_cv = float(np.std(speeds) / (speed_mean + 1e-4))

        total_path = float(np.sum(step_dists))
        net_disp = float(math.hypot(cxs[-1] - cxs[0], cys[-1] - cys[0]))
        path_straightness = float(np.clip(net_disp / max(total_path, 1e-6), 0.0, 1.0)) if total_path > 1e-5 else 1.0

        t_rel = ts - ts[0]
        if float(np.ptp(t_rel)) > 1e-5 and len(t_rel) >= 3:
            slope, intercept = np.polyfit(t_rel, cys, 1)
            cy_resid = cys - (slope * t_rel + intercept)
        else:
            cy_resid = cys - float(np.mean(cys))
        vert_bob_rms = float(np.sqrt(np.mean(cy_resid**2)) * float(self.cfg.img_size))

        moving = step_dists > 1e-5
        if int(np.sum(moving)) >= 2:
            headings = np.arctan2(dys[moving], dxs[moving])
            t_mov = ts[1:][moving]
            dt_mov = np.maximum(np.diff(t_mov), 1e-4)
            d_ang = (np.diff(headings) + np.pi) % (2.0 * np.pi) - np.pi
            turn_rates = d_ang / dt_mov
            turn_rate_rms = float(np.sqrt(np.mean(turn_rates**2)))
        else:
            turn_rate_rms = 0.0

        ratios = ws / np.maximum(hs, 1e-4)
        aspect_ratio_cv = float(np.std(ratios) / (float(np.mean(ratios)) + 1e-4))

        thermal_contrast_abs = float(np.median(contrasts))
        thermal_contrast_cv = float(np.std(contrasts) / (float(np.mean(contrasts)) + 1e-4))

        small_px = max(float(self.cfg.id_small_box_px), 1.0)
        size_weights = np.minimum(1.0, box_pxs / small_px)
        quad_votes = np.array(
            [o.score if o.class_id == 0 else 0.0 for o in buf],
            dtype=np.float64,
        )
        bird_votes = np.array(
            [o.score if o.class_id == 3 else 0.0 for o in buf],
            dtype=np.float64,
        )

        return {
            "speed_median": speed_median,
            "speed_cv": speed_cv,
            "path_straightness": path_straightness,
            "vert_bob_rms": vert_bob_rms,
            "turn_rate_rms": turn_rate_rms,
            "aspect_ratio_cv": aspect_ratio_cv,
            "thermal_contrast_abs": thermal_contrast_abs,
            "thermal_contrast_cv": thermal_contrast_cv,
            "flock_neighbors_mean": float(np.mean(neighbors)),
            "box_size_px_median": float(np.median(box_pxs)),
            "yolo_quad_vote": float(np.mean(quad_votes * size_weights)),
            "yolo_bird_vote": float(np.mean(bird_votes * size_weights)),
        }

    def extract_vector(self, track_id: int) -> np.ndarray | None:
        """Return ordered feature vector matching `IDENTIFIER_FEATURE_NAMES`."""
        feats = self.extract(track_id)
        if feats is None:
            return None
        return np.array([feats[name] for name in IDENTIFIER_FEATURE_NAMES], dtype=np.float64)


class TrackIdentifier:
    """Classifier mapping 2-5 s track features to `(class_id, confidence)` (`0=quad`, `3=bird`)."""

    VERSION = 1

    def __init__(
        self,
        *,
        is_fitted: bool = False,
        mean: Sequence[float] | None = None,
        scale: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
        bias: float = 0.0,
        l2_reg: float = 1.0,
        train_metrics: dict[str, float] | None = None,
    ) -> None:
        n_feat = len(IDENTIFIER_FEATURE_NAMES)
        self.is_fitted = bool(is_fitted)
        self.mean = np.zeros(n_feat, dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64)
        self.scale = np.ones(n_feat, dtype=np.float64) if scale is None else np.maximum(np.asarray(scale, dtype=np.float64), 1e-6)
        self.weights = np.zeros(n_feat, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.l2_reg = float(l2_reg)
        self.train_metrics: dict[str, float] = dict(train_metrics or {})

    @staticmethod
    def _to_vector(features: Mapping[str, float] | Sequence[float] | np.ndarray) -> np.ndarray:
        if isinstance(features, Mapping):
            return np.array([float(features[name]) for name in IDENTIFIER_FEATURE_NAMES], dtype=np.float64)
        arr = np.asarray(features, dtype=np.float64).ravel()
        if arr.size != len(IDENTIFIER_FEATURE_NAMES):
            raise ValueError(f"expected {len(IDENTIFIER_FEATURE_NAMES)} features, got {arr.size}")
        return arr

    def _physics_proba_quad(self, vec: np.ndarray) -> float:
        f = dict(zip(IDENTIFIER_FEATURE_NAMES, vec.tolist()))
        straight_bonus = 2.4 * (f["path_straightness"] - 0.72)
        bob_penalty = -0.35 * min(f["vert_bob_rms"], 8.0)
        turn_penalty = -0.22 * min(f["turn_rate_rms"], 6.0)
        aspect_penalty = -1.2 * min(f["aspect_ratio_cv"], 1.5)
        thermal_bonus = 0.14 * min(f["thermal_contrast_abs"], 12.0) - 0.45 * min(f["thermal_contrast_cv"], 2.0)
        yolo_delta = 3.0 * (f["yolo_quad_vote"] - f["yolo_bird_vote"])
        # Soft flock nudge: keeps a drone swarm with strong quad kinematics/heat classified as quad
        flock_nudge = -0.25 * min(f["flock_neighbors_mean"], 4.0)
        logit = straight_bonus + bob_penalty + turn_penalty + aspect_penalty + thermal_bonus + yolo_delta + flock_nudge
        return _sigmoid(logit)

    def fit(
        self,
        X: np.ndarray,
        y: Sequence[int] | np.ndarray,
        *,
        l2_reg: float = 1.0,
    ) -> dict[str, float]:
        """Fit balanced L2-regularized logistic regression (`y` contains class IDs 0=quad, 3=bird)."""
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != len(IDENTIFIER_FEATURE_NAMES):
            raise ValueError(f"expected X of shape (N, {len(IDENTIFIER_FEATURE_NAMES)}), got {X_arr.shape}")
        y_raw = np.asarray(y, dtype=np.int64).ravel()
        if X_arr.shape[0] != y_raw.size or y_raw.size == 0:
            raise ValueError("X and y must be non-empty and match in sample count")

        y_bin = (y_raw == 0).astype(np.float64)
        self.mean = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0)
        self.scale = np.where(std < 1e-6, 1.0, std)
        Xn = (X_arr - self.mean) / self.scale
        self.l2_reg = float(max(l2_reg, 1e-4))

        n_pos = float(np.sum(y_bin == 1.0))
        n_neg = float(np.sum(y_bin == 0.0))
        if n_pos == 0.0 or n_neg == 0.0:
            # Degenerate single-class training set: keep bias constant without failing
            self.weights = np.zeros(len(IDENTIFIER_FEATURE_NAMES), dtype=np.float64)
            self.bias = 4.0 if n_pos > 0.0 else -4.0
            self.is_fitted = True
            self.train_metrics = {"train_acc": 1.0, "n_samples": float(y_raw.size), "single_class": 1.0}
            return dict(self.train_metrics)

        w_pos = y_raw.size / (2.0 * n_pos)
        w_neg = y_raw.size / (2.0 * n_neg)
        sample_w = np.where(y_bin == 1.0, w_pos, w_neg)

        def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:-1]
            b = params[-1]
            logits = np.clip(Xn @ w + b, -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            eps = 1e-12
            bce = -(y_bin * np.log(probs + eps) + (1.0 - y_bin) * np.log(1.0 - probs + eps))
            loss = float(np.mean(sample_w * bce)) + 0.5 * (self.l2_reg / y_raw.size) * float(np.sum(w * w))
            diff = sample_w * (probs - y_bin) / y_raw.size
            grad_w = Xn.T @ diff + (self.l2_reg / y_raw.size) * w
            grad_b = float(np.sum(diff))
            return loss, np.concatenate([grad_w, [grad_b]])

        init = np.zeros(len(IDENTIFIER_FEATURE_NAMES) + 1, dtype=np.float64)
        res = minimize(_loss_and_grad, init, jac=True, method="L-BFGS-B")
        self.weights = res.x[:-1].copy()
        self.bias = float(res.x[-1])
        self.is_fitted = True

        preds = np.array([self.predict(row)[0] for row in X_arr], dtype=np.int64)
        acc = float(np.mean(preds == y_raw))
        self.train_metrics = {
            "train_acc": round(acc, 4),
            "n_samples": float(y_raw.size),
            "n_quad": float(n_pos),
            "n_bird": float(n_neg),
        }
        return dict(self.train_metrics)

    def predict_proba_quad(self, features: Mapping[str, float] | Sequence[float] | np.ndarray) -> float:
        """Return calibrated probability that the track is a `quad` (`class_id = 0`)."""
        vec = self._to_vector(features)
        if not self.is_fitted:
            return self._physics_proba_quad(vec)
        xn = (vec - self.mean) / self.scale
        logit = float(np.dot(xn, self.weights) + self.bias)
        return _sigmoid(logit)

    def predict(self, features: Mapping[str, float] | Sequence[float] | np.ndarray) -> tuple[int, float]:
        """Return `(class_id, confidence)` where `class_id` is `0` (quad) or `3` (bird)."""
        p_quad = self.predict_proba_quad(features)
        if p_quad >= 0.5:
            return 0, float(p_quad)
        return 3, float(1.0 - p_quad)

    def feature_weights(self) -> list[tuple[str, float]]:
        """Return `(feature_name, standardized_weight)` sorted by `abs(weight)` descending."""
        pairs = [(name, float(w)) for name, w in zip(IDENTIFIER_FEATURE_NAMES, self.weights.tolist())]
        pairs.sort(key=lambda item: abs(item[1]), reverse=True)
        return pairs

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.VERSION,
            "feature_names": list(IDENTIFIER_FEATURE_NAMES),
            "is_fitted": self.is_fitted,
            "mean": [round(float(v), 8) for v in self.mean.tolist()],
            "scale": [round(float(v), 8) for v in self.scale.tolist()],
            "weights": [round(float(v), 8) for v in self.weights.tolist()],
            "bias": round(float(self.bias), 8),
            "l2_reg": round(float(self.l2_reg), 6),
            "train_metrics": self.train_metrics,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> TrackIdentifier:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        saved_names = tuple(data.get("feature_names") or ())
        if saved_names and saved_names != IDENTIFIER_FEATURE_NAMES:
            raise ValueError(f"feature_names mismatch in {path}: {saved_names} != {IDENTIFIER_FEATURE_NAMES}")
        return cls(
            is_fitted=bool(data.get("is_fitted", False)),
            mean=data.get("mean"),
            scale=data.get("scale"),
            weights=data.get("weights"),
            bias=float(data.get("bias", 0.0)),
            l2_reg=float(data.get("l2_reg", 1.0)),
            train_metrics=data.get("train_metrics"),
        )


def _match_track_to_gt_class(
    tr: TrackState,
    gt_boxes: Sequence[BBox],
    cfg: VisionConfig,
) -> int | None:
    tr_box = tr.to_bbox()
    best_cls: int | None = None
    best_score = -1.0
    for gb in gt_boxes:
        if gb.class_id not in (0, 3):
            continue
        iou = box_iou(tr_box, gb)
        dist = math.hypot(tr_box.cx - gb.cx, tr_box.cy - gb.cy)
        if iou < cfg.iou_thresh and dist > cfg.track_match_dist_norm:
            continue
        match_score = iou + max(0.0, 1.0 - dist / max(cfg.track_match_dist_norm, 1e-4))
        if match_score > best_score:
            best_score = match_score
            best_cls = int(gb.class_id)
    return best_cls


def _confusion_binary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, int]]:
    cm = {"quad": {"quad": 0, "bird": 0}, "bird": {"quad": 0, "bird": 0}}
    for yt, yp in zip(y_true.tolist(), y_pred.tolist()):
        t_lbl = "quad" if int(yt) == 0 else "bird"
        p_lbl = "quad" if int(yp) == 0 else "bird"
        cm[t_lbl][p_lbl] += 1
    return cm


def save_feature_cache(
    path: str | Path,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    meta: Mapping[str, Any] | None = None,
) -> Path:
    """Persist extracted Stage 4 feature matrices to compressed `.npz` so sweeps run in < 1 s."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        feature_names=np.asarray(IDENTIFIER_FEATURE_NAMES, dtype=str),
        X_train=np.asarray(X_train, dtype=np.float64),
        y_train=np.asarray(y_train, dtype=np.int64),
        X_val=np.asarray(X_val, dtype=np.float64),
        y_val=np.asarray(y_val, dtype=np.int64),
        meta_json=np.asarray(json.dumps(dict(meta or {})), dtype=str),
    )
    return out_path


def load_feature_cache(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load Stage 4 feature cache from `.npz` and verify schema compatibility."""
    with np.load(str(path), allow_pickle=False) as z:
        saved_names = tuple(str(x) for x in z["feature_names"].tolist())
        if saved_names != IDENTIFIER_FEATURE_NAMES:
            raise ValueError(f"feature cache mismatch: {saved_names} != {IDENTIFIER_FEATURE_NAMES}")
        X_train = np.asarray(z["X_train"], dtype=np.float64)
        y_train = np.asarray(z["y_train"], dtype=np.int64)
        X_val = np.asarray(z["X_val"], dtype=np.float64)
        y_val = np.asarray(z["y_val"], dtype=np.int64)
        meta_raw = str(z["meta_json"].tolist()) if "meta_json" in z else "{}"
    try:
        meta = json.loads(meta_raw)
    except ValueError:
        meta = {}
    return X_train, y_train, X_val, y_val, meta


def extract_labeled_tracks_from_clips(
    clip_dirs: Sequence[Path],
    pipeline: Any,
    *,
    sample_times_s: Sequence[float] = (2.5, 4.0),
    on_progress: Callable[[int, int, Path, int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run `pipeline` (with `use_identifier=False`) on clips and sample labeled 2-5 s track vectors."""
    cfg = pipeline.cfg
    min_dur = min(cfg.id_min_window_s, 1.5)
    rows: list[np.ndarray] = []
    labels: list[int] = []
    sorted_targets = sorted(float(t) for t in sample_times_s)
    total_clips = len(clip_dirs)

    for clip_i, clip_dir in enumerate(clip_dirs, start=1):
        ir_path = clip_dir / "ir.mp4"
        if not ir_path.is_file():
            if on_progress is not None:
                on_progress(clip_i, total_clips, clip_dir, len(rows))
            continue
        meta = _read_metadata(clip_dir)
        gt_map = load_truth_boxes(clip_dir, video_name="ir.mp4")

        was_using_id = pipeline.use_identifier
        pipeline.reset()
        pipeline.use_identifier = False
        cap = cv2.VideoCapture(str(ir_path))
        if not cap.isOpened():
            pipeline.use_identifier = was_using_id
            if on_progress is not None:
                on_progress(clip_i, total_clips, clip_dir, len(rows))
            continue
        actual_fps = float(meta.get("fps") or cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if actual_fps <= 0.0:
            actual_fps = 30.0

        track_gt_votes: dict[int, Counter[int]] = {}
        sampled_at: dict[int, set[int]] = {}
        last_vec: dict[int, np.ndarray] = {}
        fi = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                states = pipeline.step(frame, fps=actual_fps)
                gt_boxes = gt_map.get(fi, ())
                for tr in states:
                    gt_cls = _match_track_to_gt_class(tr, gt_boxes, cfg)
                    if gt_cls is not None:
                        track_gt_votes.setdefault(tr.track_id, Counter())[gt_cls] += 1
                    dur = pipeline.feature_extractor.track_duration_s(tr.track_id)
                    if dur >= min_dur:
                        vec = pipeline.feature_extractor.extract_vector(tr.track_id)
                        if vec is not None:
                            last_vec[tr.track_id] = vec
                            seen = sampled_at.setdefault(tr.track_id, set())
                            for ti, target_t in enumerate(sorted_targets):
                                if dur >= target_t and ti not in seen:
                                    if track_gt_votes.get(tr.track_id):
                                        seen.add(ti)
                                        rows.append(vec)
                                        labels.append(track_gt_votes[tr.track_id].most_common(1)[0][0])
                fi += 1
        finally:
            cap.release()
            pipeline.use_identifier = was_using_id

        for tid, vec in last_vec.items():
            votes = track_gt_votes.get(tid)
            if not votes:
                continue
            if tid not in sampled_at or not sampled_at[tid]:
                rows.append(vec)
                labels.append(votes.most_common(1)[0][0])

        if on_progress is not None:
            on_progress(clip_i, total_clips, clip_dir, len(rows))

    if not rows:
        return np.empty((0, len(IDENTIFIER_FEATURE_NAMES)), dtype=np.float64), np.empty((0,), dtype=np.int64)
    return np.vstack(rows), np.asarray(labels, dtype=np.int64)


def format_identifier_summary(res: Mapping[str, Any]) -> str:
    """Format training accuracy, validation confusion, and ranked feature weights."""
    tm = res.get("train_metrics") or {}
    lines = [
        f"[vision.identifier] saved={res['out_path']}",
        f"  train_acc={tm.get('train_acc')} (tracks={int(tm.get('n_samples', 0))}, "
        f"quad={int(tm.get('n_quad', 0))}, bird={int(tm.get('n_bird', 0))})  "
        f"val_acc={res.get('val_acc')} (val_tracks={res.get('n_val_tracks', 0)})",
    ]
    if res.get("cache_path"):
        lines.append(f"  feature_cache={res['cache_path']}")
    vc = res.get("val_confusion")
    if isinstance(vc, Mapping):
        lines.append(f"  val_confusion (GT->pred): quad={vc.get('quad')}  bird={vc.get('bird')}")
    weights = res.get("feature_weights") or []
    if weights:
        top = ", ".join(f"{name}={w:+.3f}" for name, w in weights)
        lines.append(f"  learned_weights (+quad / -bird): {top}")
    return "\n".join(lines)


def train_identifier_from_clips(
    clip_roots: Sequence[str | Path] = (),
    *,
    weights_path: str | Path | None = None,
    out_path: str | Path,
    cfg: VisionConfig | None = None,
    device: str = "auto",
    l2_reg: float = 1.0,
    log_mlflow: bool = True,
    cache_features: str | Path | None = None,
    from_cache: str | Path | None = None,
    max_clips: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train Phase 4 `TrackIdentifier` on sector-split clips (or `.npz` cache) and save JSON."""
    from app.vision.detector import load_run_config
    from app.vision.pipeline import VisionPipeline

    saved_cache_path: Path | None = None
    val_confusion: dict[str, dict[str, int]] | None = None
    n_train_clips = 0
    n_val_clips = 0

    if from_cache is not None:
        X_train, y_train, X_val, y_val, meta = load_feature_cache(from_cache)
        n_train_clips = int(meta.get("n_train_clips", 0))
        n_val_clips = int(meta.get("n_val_clips", 0))
        if verbose:
            print(
                f"[vision.identifier] loaded cache {from_cache}: "
                f"train_tracks={y_train.size}, val_tracks={y_val.size}",
                flush=True,
            )
    else:
        if not clip_roots or weights_path is None:
            raise ValueError("clip_roots and weights_path are required unless from_cache is provided")

        eff_cfg = cfg if cfg is not None else load_run_config(weights_path)
        all_clips = discover_ir_clips(clip_roots)
        if not all_clips:
            raise FileNotFoundError(f"no clip folders with ir.mp4 found under {list(clip_roots)}")
        if max_clips is not None and max_clips > 0:
            all_clips = all_clips[: int(max_clips)]

        clip_metas: list[tuple[Path, dict[str, Any]]] = []
        for c in all_clips:
            meta = _read_metadata(c)
            bm = meta.get("bucket_m")
            if isinstance(bm, list) and len(bm) == 2 and float(bm[1]) > eff_cfg.max_range_m + 1e-3:
                continue
            clip_metas.append((c, meta))

        splits = _assign_clip_splits(clip_metas, ensure_val=True)
        train_clips = [c for c, sp in splits.items() if sp == "train"]
        val_clips = [c for c, sp in splits.items() if sp == "val"]
        if not train_clips:
            train_clips = [c for c, _ in clip_metas]
        n_train_clips = len(train_clips)
        n_val_clips = len(val_clips)

        def _prog(tag: str):
            def _cb(done: int, total: int, _cdir: Path, n_rows: int) -> None:
                if verbose and (done == 1 or done % 10 == 0 or done == total):
                    print(f"[vision.identifier] {tag} {done}/{total} clips -> {n_rows} tracks", flush=True)
            return _cb

        pipeline = VisionPipeline(weights_path, cfg=eff_cfg, device=device, use_identifier=False)
        X_train, y_train = extract_labeled_tracks_from_clips(
            train_clips,
            pipeline,
            on_progress=_prog("train"),
        )
        if X_train.shape[0] == 0:
            raise RuntimeError("no labeled tracks >= 1.5 s found in training clips")

        if val_clips:
            X_val, y_val = extract_labeled_tracks_from_clips(
                val_clips,
                pipeline,
                on_progress=_prog("val"),
            )
        else:
            X_val = np.empty((0, len(IDENTIFIER_FEATURE_NAMES)), dtype=np.float64)
            y_val = np.empty((0,), dtype=np.int64)

        if cache_features is not None:
            saved_cache_path = save_feature_cache(
                cache_features,
                X_train,
                y_train,
                X_val,
                y_val,
                meta={
                    "weights": str(weights_path),
                    "n_train_clips": n_train_clips,
                    "n_val_clips": n_val_clips,
                },
            )

    if X_train.shape[0] == 0:
        raise RuntimeError("no training tracks available")

    identifier = TrackIdentifier()
    train_metrics = identifier.fit(X_train, y_train, l2_reg=l2_reg)

    val_acc: float | None = None
    n_val = int(y_val.size)
    if n_val > 0:
        preds = np.array([identifier.predict(row)[0] for row in X_val], dtype=np.int64)
        val_acc = round(float(np.mean(preds == y_val)), 4)
        val_confusion = _confusion_binary(y_val, preds)
        identifier.train_metrics["val_acc"] = val_acc
        identifier.train_metrics["n_val_tracks"] = float(n_val)

    feat_weights = [(name, round(w, 4)) for name, w in identifier.feature_weights()]
    saved_path = identifier.save(out_path)
    if log_mlflow:
        try:
            import mlflow

            mlflow.set_experiment("vision_track_identifier")
            with mlflow.start_run(run_name=Path(out_path).stem):
                mlflow.log_params(
                    {
                        "weights": str(weights_path or from_cache or ""),
                        "l2_reg": l2_reg,
                        "n_train_tracks": int(y_train.size),
                    }
                )
                log_m = {k: float(v) for k, v in identifier.train_metrics.items() if isinstance(v, (int, float))}
                mlflow.log_metrics(log_m)
                mlflow.log_artifact(str(saved_path))
        except Exception as exc:
            print(f"[vision.identifier] warning: MLflow logging skipped ({exc})")

    return {
        "out_path": saved_path,
        "cache_path": saved_cache_path,
        "train_metrics": identifier.train_metrics,
        "val_acc": val_acc,
        "val_confusion": val_confusion,
        "feature_weights": feat_weights,
        "n_val_tracks": n_val,
        "n_train_clips": n_train_clips,
        "n_val_clips": n_val_clips,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Phase 4 2-5 s IR Track Identifier.")
    parser.add_argument("--clips", nargs="*", default=(), help="Clip root directories")
    parser.add_argument("--weights", default=None, help="Trained YOLO .pt weights")
    parser.add_argument("--out", required=True, help="Output identifier.json path")
    parser.add_argument("--cache-features", default=None, help="Save extracted features to .npz cache")
    parser.add_argument("--from-cache", default=None, help="Train directly from saved .npz cache (< 1s)")
    parser.add_argument("--max-clips", type=int, default=None, help="Optional cap on clips (smoke test)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    if not args.from_cache and (not args.clips or not args.weights):
        parser.error("--clips and --weights are required unless --from-cache is provided")

    res = train_identifier_from_clips(
        args.clips,
        weights_path=args.weights,
        out_path=args.out,
        device=args.device,
        l2_reg=args.l2,
        log_mlflow=not args.no_mlflow,
        cache_features=args.cache_features,
        from_cache=args.from_cache,
        max_clips=args.max_clips,
    )
    print(format_identifier_summary(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
