"""Constant-velocity Kalman/IoU tracker with EMA + Hysteresis class stabilization.

Prevents mid-flight class flickering (`quad <-> bird`) by maintaining per-track EMA class
probabilities and requiring a sustained margin before flipping a locked class.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.vision.bbox_drawer import BBox, box_iou
from app.vision.config import VisionConfig


@dataclass
class ClassStabilizer:
    """Per-track EMA + hysteresis lock that kills 1-3 frame class glitches."""

    beta: float = 0.20
    switch_margin: float = 0.20
    switch_streak_k: int = 5
    ema: dict[int, float] = field(default_factory=dict)
    locked_class: int | None = None
    challenger: int | None = None
    streak: int = 0
    switches: int = 0

    def update(self, class_id: int | None, score: float) -> tuple[int | None, float]:
        """Update per-track EMA scores and return `(stable_class_id, stable_score)`."""
        if class_id is None:
            if self.locked_class is not None:
                return self.locked_class, float(self.ema.get(self.locked_class, score))
            return None, float(score)

        cid = int(class_id)
        sc = float(score)
        if not self.ema:
            self.ema[cid] = sc
        else:
            keep = 1.0 - self.beta
            for k in list(self.ema.keys()):
                if k != cid:
                    self.ema[k] *= keep
            self.ema[cid] = keep * self.ema.get(cid, 0.0) + self.beta * sc

        if self.locked_class is None:
            self.locked_class = cid
            self.challenger = None
            self.streak = 0
        elif cid == self.locked_class:
            self.challenger = None
            self.streak = 0
        else:
            locked_ema = self.ema.get(self.locked_class, 0.0)
            if self.ema[cid] >= locked_ema + self.switch_margin:
                self.streak = (self.streak + 1) if self.challenger == cid else 1
                self.challenger = cid
                if self.streak >= self.switch_streak_k:
                    self.locked_class = cid
                    self.switches += 1
                    self.challenger = None
                    self.streak = 0
            else:
                self.challenger = None
                self.streak = 0

        return self.locked_class, float(self.ema.get(self.locked_class, sc))


@dataclass(frozen=True)
class TrackState:
    """Public snapshot of one tracked target at the current frame."""

    track_id: int
    cx: float
    cy: float
    w: float
    h: float
    vx_norm_s: float
    vy_norm_s: float
    class_id: int | None
    score: float
    status: str  # "tentative" | "confirmed" | "coasting"
    hits: int
    missed_s: float
    age: int
    class_switches: int
    source: str

    def to_bbox(self) -> BBox:
        return BBox(
            cx=self.cx,
            cy=self.cy,
            w=self.w,
            h=self.h,
            class_id=self.class_id,
            score=self.score,
            track_id=self.track_id,
            source="policy",
        )


@dataclass
class _Track:
    track_id: int
    cx: float
    cy: float
    w: float
    h: float
    vx: float
    vy: float
    stabilizer: ClassStabilizer
    status: str
    hits: int
    missed_s: float
    age: int
    score: float
    source: str
    was_confirmed: bool


class KalmanTrackManager:
    """Alpha-beta constant-velocity tracker with global linear-sum assignment and coasting."""

    _INELIGIBLE_COST = 1e6

    def __init__(self, cfg: VisionConfig = VisionConfig()) -> None:
        self.cfg = cfg
        self._next_id = 1
        self._tracks: list[_Track] = []

    def reset(self) -> None:
        """Reset all active tracks and ID counter."""
        self._next_id = 1
        self._tracks.clear()

    def _new_stabilizer(self) -> ClassStabilizer:
        return ClassStabilizer(
            beta=self.cfg.class_ema_beta,
            switch_margin=self.cfg.class_switch_margin,
            switch_streak_k=self.cfg.class_switch_streak,
        )

    def update(self, dets: Sequence[BBox], dt_s: float) -> list[TrackState]:
        """Advance tracks by `dt_s`, associate with `dets`, coast/expire misses, and return states."""
        dt = max(float(dt_s), 1e-4)

        # 1. Predict step
        preds: list[tuple[float, float]] = []
        for tr in self._tracks:
            px = float(np.clip(tr.cx + tr.vx * dt, 0.0, 1.0))
            py = float(np.clip(tr.cy + tr.vy * dt, 0.0, 1.0))
            preds.append((px, py))

        # 2. Cascaded Hungarian matching: associate semantic detections (yolo/fused) before
        # unlabeled motion proposals so a trailing diff ghost can never hijack an active track.
        matched_pairs: list[tuple[int, int]] = []
        unmatched_tracks = set(range(len(self._tracks)))
        unmatched_dets = set(range(len(dets)))

        def _match_subset(track_idxs: Sequence[int], det_idxs: Sequence[int]) -> None:
            if not track_idxs or not det_idxs:
                return
            cost = np.full((len(track_idxs), len(det_idxs)), self._INELIGIBLE_COST, dtype=np.float64)
            for ri, ti in enumerate(track_idxs):
                tr = self._tracks[ti]
                px, py = preds[ti]
                pred_box = BBox(cx=px, cy=py, w=tr.w, h=tr.h)
                max_dist = max(self.cfg.track_match_dist_norm, 2.0 * max(tr.w, tr.h))
                for ci, di in enumerate(det_idxs):
                    det = dets[di]
                    iou = box_iou(pred_box, det)
                    dist = math.hypot(px - det.cx, py - det.cy)
                    if iou >= self.cfg.iou_thresh or dist <= max_dist:
                        cost[ri, ci] = 0.5 * (1.0 - iou) + 0.5 * (dist / max(max_dist, 1e-4))
            row_idx, col_idx = linear_sum_assignment(cost)
            for ri, ci in zip(row_idx, col_idx):
                if cost[ri, ci] < self._INELIGIBLE_COST * 0.5:
                    ti = track_idxs[int(ri)]
                    di = det_idxs[int(ci)]
                    matched_pairs.append((ti, di))
                    unmatched_tracks.discard(ti)
                    unmatched_dets.discard(di)

        semantic_dets = [i for i, d in enumerate(dets) if d.source != "motion"]
        motion_dets = [i for i, d in enumerate(dets) if d.source == "motion"]
        _match_subset(list(range(len(self._tracks))), semantic_dets)
        _match_subset(sorted(unmatched_tracks), motion_dets)

        # 3. Update matched tracks
        pos_alpha = 0.65
        vel_beta = 0.35
        size_alpha = 0.40
        for ti, di in matched_pairs:
            tr = self._tracks[ti]
            px, py = preds[ti]
            det = dets[di]
            res_x = det.cx - px
            res_y = det.cy - py
            tr.cx = float(np.clip(px + pos_alpha * res_x, 0.0, 1.0))
            tr.cy = float(np.clip(py + pos_alpha * res_y, 0.0, 1.0))
            tr.vx = tr.vx + (vel_beta / dt) * res_x
            tr.vy = tr.vy + (vel_beta / dt) * res_y
            tr.w = (1.0 - size_alpha) * tr.w + size_alpha * det.w
            tr.h = (1.0 - size_alpha) * tr.h + size_alpha * det.h
            _, stab_score = tr.stabilizer.update(det.class_id, det.score)
            tr.score = round(float(stab_score), 4)
            tr.missed_s = 0.0
            tr.hits += 1
            tr.age += 1
            tr.source = det.source
            if det.source in ("yolo", "fused") or tr.hits >= self.cfg.track_min_hits:
                tr.status = "confirmed"
                tr.was_confirmed = True

        # 4. Coast or expire unmatched tracks
        surviving: list[_Track] = []
        for ti, tr in enumerate(self._tracks):
            if ti not in unmatched_tracks:
                surviving.append(tr)
                continue
            px, py = preds[ti]
            tr.cx = px
            tr.cy = py
            tr.missed_s += dt
            tr.age += 1
            if tr.was_confirmed:
                tr.status = "coasting"
                if tr.missed_s <= self.cfg.coast_max_s + 1e-6:
                    surviving.append(tr)
            else:
                if tr.missed_s <= 0.35 + 1e-6:
                    surviving.append(tr)

        # 5. Spawn new tracks for unmatched detections
        for di in sorted(unmatched_dets):
            det = dets[di]
            stab = self._new_stabilizer()
            _, stab_score = stab.update(det.class_id, det.score)
            is_conf = det.source in ("yolo", "fused")
            surviving.append(
                _Track(
                    track_id=self._next_id,
                    cx=det.cx,
                    cy=det.cy,
                    w=det.w,
                    h=det.h,
                    vx=0.0,
                    vy=0.0,
                    stabilizer=stab,
                    status="confirmed" if is_conf else "tentative",
                    hits=1,
                    missed_s=0.0,
                    age=1,
                    score=round(float(stab_score), 4),
                    source=det.source,
                    was_confirmed=is_conf,
                )
            )
            self._next_id += 1

        self._tracks = surviving
        return [
            TrackState(
                track_id=tr.track_id,
                cx=round(tr.cx, 6),
                cy=round(tr.cy, 6),
                w=round(tr.w, 6),
                h=round(tr.h, 6),
                vx_norm_s=round(tr.vx, 5),
                vy_norm_s=round(tr.vy, 5),
                class_id=tr.stabilizer.locked_class,
                score=tr.score,
                status=tr.status,
                hits=tr.hits,
                missed_s=round(tr.missed_s, 4),
                age=tr.age,
                class_switches=tr.stabilizer.switches,
                source=tr.source,
            )
            for tr in self._tracks
        ]
