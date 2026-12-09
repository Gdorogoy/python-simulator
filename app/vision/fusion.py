"""Detection fusion gate: combines low-threshold YOLO boxes with IR motion blobs.

Rules:
  - `p_Y < yolo_conf_low`: ignore YOLO noise.
  - `p_Y >= yolo_conf_high`: confirm immediately even if `p_M = 0` (hovering drones pass).
  - `yolo_conf_low <= p_Y < yolo_conf_high`: blend `S = (1 - alpha) * p_Y + alpha * p_M`;
    promote if `S >= confirm_thresh`, otherwise drop static clutter.
  - Unmatched strong motion blobs (`p_M >= confirm_thresh`) pass as `source="motion"`
    for tentative tracking.
"""

from __future__ import annotations

import math
from typing import Sequence

from app.vision.bbox_drawer import BBox, box_iou
from app.vision.config import VisionConfig


def _center_dist(a: BBox, b: BBox) -> float:
    return math.hypot(a.cx - b.cx, a.cy - b.cy)


def fuse_detections(
    yolo_boxes: Sequence[BBox],
    motion_boxes: Sequence[BBox],
    cfg: VisionConfig,
) -> list[BBox]:
    """Fuse YOLO detections and motion blobs into confirmed + tentative detections."""
    sorted_yolo = sorted(yolo_boxes, key=lambda b: b.score, reverse=True)
    used_motion: set[int] = set()
    out: list[BBox] = []

    def _claim_wake(yb: BBox) -> None:
        """Mark trailing diff wakes near a confirmed YOLO box so they cannot spawn twin tracks."""
        wake_r = max(1.6 * max(yb.w, yb.h), 0.035)
        for mi, mb in enumerate(motion_boxes):
            if _center_dist(yb, mb) <= wake_r or box_iou(yb, mb) > 0.0:
                used_motion.add(mi)

    for yb in sorted_yolo:
        if yb.score < cfg.yolo_conf_low:
            continue

        best_idx = -1
        best_iou = 0.0
        best_dist = float("inf")
        for mi, mb in enumerate(motion_boxes):
            if mi in used_motion:
                continue
            iou = box_iou(yb, mb)
            dist = _center_dist(yb, mb)
            if iou < cfg.iou_thresh and dist > cfg.track_match_dist_norm:
                continue
            if (iou > best_iou + 1e-6) or (abs(iou - best_iou) <= 1e-6 and dist < best_dist):
                best_idx = mi
                best_iou = iou
                best_dist = dist

        matched = best_idx >= 0
        p_m = motion_boxes[best_idx].score if matched else 0.0
        fused_s = (1.0 - cfg.fusion_alpha) * yb.score + cfg.fusion_alpha * p_m

        if yb.score >= cfg.yolo_conf_high:
            out.append(
                BBox(
                    cx=yb.cx,
                    cy=yb.cy,
                    w=yb.w,
                    h=yb.h,
                    class_id=yb.class_id,
                    score=round(float(max(yb.score, fused_s)), 4),
                    track_id=yb.track_id,
                    source="fused" if matched else "yolo",
                )
            )
            _claim_wake(yb)
        elif fused_s >= cfg.confirm_thresh:
            out.append(
                BBox(
                    cx=yb.cx,
                    cy=yb.cy,
                    w=yb.w,
                    h=yb.h,
                    class_id=yb.class_id,
                    score=round(float(fused_s), 4),
                    track_id=yb.track_id,
                    source="fused",
                )
            )
            _claim_wake(yb)

    for mi, mb in enumerate(motion_boxes):
        if mi in used_motion or mb.score < cfg.confirm_thresh:
            continue
        out.append(
            BBox(
                cx=mb.cx,
                cy=mb.cy,
                w=mb.w,
                h=mb.h,
                class_id=None,
                score=mb.score,
                source="motion",
            )
        )

    return out
