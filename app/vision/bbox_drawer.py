"""Bounding-box loader, Truth-vs-Policy evaluator, and MP4 overlay renderer for `app/datagen` clips.

Works both as a Python library (imported by `app/guidance/serve_run.py` for the Web UI) and as a
standalone CLI for quick 10-clip eyeball audits:

    uv run python -m app.vision.bbox_drawer --clips-dir app/temp/datagen_tier1 --sample 10 --out app/temp/bbox_audit
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from app.datagen.config import CLASS_IDS

ID_TO_CLASS: dict[int, str] = {v: k for k, v in CLASS_IDS.items()}

# BGR colors for OpenCV rendering; matched in the Web UI canvas.
COLOR_TRUTH_BGR = (80, 230, 110)    # bright green
COLOR_POLICY_BGR = (40, 165, 255)   # bright amber/orange
COLOR_MATCH_BGR = (255, 210, 60)    # cyan-yellow highlight


@dataclass(frozen=True)
class BBox:
    """Single normalised bounding box in [0, 1] relative to the target video frame."""

    cx: float
    cy: float
    w: float
    h: float
    class_id: int | None = None
    score: float = 1.0
    track_id: int | None = None
    source: str = "truth"  # "truth" | "policy"

    @property
    def class_name(self) -> str:
        if self.class_id is None:
            return "motion"
        return ID_TO_CLASS.get(int(self.class_id), f"cls_{self.class_id}")

    def xyxy_norm(self) -> tuple[float, float, float, float]:
        x1 = max(0.0, self.cx - 0.5 * self.w)
        y1 = max(0.0, self.cy - 0.5 * self.h)
        x2 = min(1.0, self.cx + 0.5 * self.w)
        y2 = min(1.0, self.cy + 0.5 * self.h)
        return x1, y1, x2, y2

    def xyxy_px(self, width: int, height: int) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.xyxy_norm()
        return (
            int(round(x1 * width)),
            int(round(y1 * height)),
            int(round(x2 * width)),
            int(round(y2 * height)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cx": round(float(self.cx), 6),
            "cy": round(float(self.cy), 6),
            "w": round(float(self.w), 6),
            "h": round(float(self.h), 6),
            "class_id": self.class_id,
            "class_name": self.class_name,
            "score": round(float(self.score), 4),
            "track_id": self.track_id,
            "source": self.source,
        }


def box_iou(a: BBox, b: BBox) -> float:
    """IoU between two normalised boxes."""
    ax1, ay1, ax2, ay2 = a.xyxy_norm()
    bx1, by1, bx2, by2 = b.xyxy_norm()
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def video_uses_crop(video_name: str) -> bool:
    """Full wide videos (`*_full.mp4`) use native full-frame labels; cropped tiles (`ir.mp4`) use crop labels."""
    return not video_name.endswith("_full.mp4")


def _parse_yolo_txt(path: Path, *, source: str) -> list[BBox]:
    boxes: list[BBox] = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            score = float(parts[5]) if len(parts) >= 6 else 1.0
        except ValueError:
            continue
        boxes.append(BBox(cx=cx, cy=cy, w=w, h=h, class_id=cls_id, score=score, source=source))
    return boxes


def _remap_ir_to_eo_vertical(boxes: list[BBox]) -> list[BBox]:
    """Remap 5:4 IR full-frame boxes to 16:9 EO vertical coordinates when `labels_eo_full/` is absent.

    EO and IR share `fov_x_rad`, so EO's vertical FOV is narrower by `(16/9) / (5/4) = 64/45`.
    """
    scale_y = (16.0 / 9.0) / (5.0 / 4.0)
    remapped: list[BBox] = []
    for b in boxes:
        cy_eo = 0.5 + (b.cy - 0.5) * scale_y
        h_eo = b.h * scale_y
        if cy_eo < 0.0 or cy_eo > 1.0:
            continue
        remapped.append(
            BBox(
                cx=b.cx,
                cy=cy_eo,
                w=b.w,
                h=h_eo,
                class_id=b.class_id,
                score=b.score,
                track_id=b.track_id,
                source=b.source,
            )
        )
    return remapped


def load_truth_boxes(
    clip_dir: Path,
    *,
    video_name: str = "regular_full.mp4",
    n_frames: int | None = None,
) -> dict[int, list[BBox]]:
    """Load per-frame ground-truth boxes aligned to `video_name` (`regular_full.mp4`, `eo_full.mp4`, or `ir.mp4`)."""
    clip_dir = Path(clip_dir)
    is_crop = video_uses_crop(video_name)
    is_eo_full = not is_crop

    # 1. Exact 16:9 EO labels when present (new clips); else fall back to 5:4 IR labels remapped vertically.
    if is_eo_full and (clip_dir / "labels_eo_full").is_dir():
        labels_dir = clip_dir / "labels_eo_full"
        remap_ir_y = False
    else:
        labels_dir = clip_dir / ("labels" if is_crop else "labels_full")
        remap_ir_y = is_eo_full and (clip_dir / "labels").is_dir()

    by_frame: dict[int, list[BBox]] = {}
    if labels_dir.is_dir():
        txt_files = sorted(labels_dir.glob("frame_*.txt"))
        if txt_files:
            for p in txt_files:
                try:
                    idx = int(p.stem.split("_")[-1])
                except ValueError:
                    continue
                parsed = _parse_yolo_txt(p, source="truth")
                by_frame[idx] = _remap_ir_to_eo_vertical(parsed) if remap_ir_y else parsed
            if n_frames is not None:
                for i in range(n_frames):
                    by_frame.setdefault(i, [])
            return by_frame

    # Fallback: read labels_eo.npz (if EO) or labels.npz directly (and remap if cropped tile)
    npz_path = (clip_dir / "labels_eo.npz") if (is_eo_full and (clip_dir / "labels_eo.npz").exists()) else (clip_dir / "labels.npz")
    if not npz_path.exists():
        return {i: [] for i in range(n_frames or 0)}

    meta_path = clip_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    with np.load(npz_path) as npz:
        frames = np.asarray(npz["frame"], dtype=np.int32)
        class_ids = np.asarray(npz["class_id"], dtype=np.int32)
        cxs = np.asarray(npz["cx"], dtype=np.float32)
        cys = np.asarray(npz["cy"], dtype=np.float32)
        ws = np.asarray(npz["w"], dtype=np.float32)
        hs = np.asarray(npz["h"], dtype=np.float32)
        tracks = np.asarray(npz["track_id"], dtype=np.int32) if "track_id" in npz.files else None

    total = n_frames if n_frames is not None else (int(frames.max()) + 1 if frames.size else int(meta.get("n_frames", 0)))
    by_frame = {i: [] for i in range(total)}

    crop_win = None
    native_wh = None
    if is_crop:
        cw = (meta.get("crop_windows") or {}).get("ir")
        tier = meta.get("sensor_tier", "tier2")
        native_wh = (640, 512) if tier == "tier1" else (1280, 1024)
        if cw:
            crop_win = (int(cw["ox"]), int(cw["oy"]), int(cw["crop_px"]))

    for row in range(frames.size):
        f = int(frames[row])
        cx, cy, w, h = float(cxs[row]), float(cys[row]), float(ws[row]), float(hs[row])
        if crop_win is not None and native_wh is not None:
            ox, oy, cpx = crop_win
            nw, nh = native_wh
            x1 = max((cx - 0.5 * w) * nw, ox)
            x2 = min((cx + 0.5 * w) * nw, ox + cpx)
            y1 = max((cy - 0.5 * h) * nh, oy)
            y2 = min((cy + 0.5 * h) * nh, oy + cpx)
            if x2 <= x1 or y2 <= y1:
                continue
            cx = ((0.5 * (x1 + x2)) - ox) / cpx
            cy = ((0.5 * (y1 + y2)) - oy) / cpx
            w = (x2 - x1) / cpx
            h = (y2 - y1) / cpx
        tid = int(tracks[row]) if tracks is not None else None
        by_frame.setdefault(f, []).append(
            BBox(cx=cx, cy=cy, w=w, h=h, class_id=int(class_ids[row]), score=1.0, track_id=tid, source="truth")
        )
    return by_frame


def load_saved_policy_boxes(clip_dir: Path, *, video_name: str = "regular_full.mp4") -> dict[int, list[BBox]]:
    """Load saved policy predictions from `predictions.json` or `pred_labels/` inside `clip_dir`, if present."""
    clip_dir = Path(clip_dir)
    is_crop = video_uses_crop(video_name)

    json_candidates = [
        clip_dir / f"predictions_{Path(video_name).stem}.json",
        clip_dir / "predictions.json",
    ]
    for jp in json_candidates:
        if jp.exists():
            raw = json.loads(jp.read_text(encoding="utf-8"))
            frames_map = raw.get("frames", raw) if isinstance(raw, dict) else {}
            out: dict[int, list[BBox]] = {}
            for k, items in frames_map.items():
                try:
                    fi = int(k)
                except (TypeError, ValueError):
                    continue
                out[fi] = [
                    BBox(
                        cx=float(it["cx"]),
                        cy=float(it["cy"]),
                        w=float(it["w"]),
                        h=float(it["h"]),
                        class_id=it.get("class_id"),
                        score=float(it.get("score", 1.0)),
                        track_id=it.get("track_id"),
                        source="policy",
                    )
                    for it in (items or [])
                ]
            return out

    pred_dir = clip_dir / ("pred_labels" if is_crop else "pred_labels_full")
    if not pred_dir.is_dir():
        pred_dir = clip_dir / "pred_labels"
    if pred_dir.is_dir():
        out = {}
        for p in sorted(pred_dir.glob("frame_*.txt")):
            try:
                fi = int(p.stem.split("_")[-1])
            except ValueError:
                continue
            out[fi] = _parse_yolo_txt(p, source="policy")
        return out
    return {}


def run_motion_policy(
    video_path: Path,
    *,
    diff_thresh: int = 18,
    min_area_px: int = 4,
    max_area_frac: float = 0.08,
    max_boxes: int = 8,
) -> dict[int, list[BBox]]:
    """Lightweight frame-differencing motion baseline policy for steady-camera clips.

    Lets users inspect Policy vs Truth immediately before YOLO weights exist.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")

    out: dict[int, list[BBox]] = {}
    prev_gray: np.ndarray | None = None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h_img, w_img = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            boxes: list[BBox] = []
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                _, mask = cv2.threshold(diff, int(diff_thresh), 255, cv2.THRESH_BINARY)
                mask = cv2.dilate(mask, kernel, iterations=1)
                num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
                max_area_px = max_area_frac * float(w_img * h_img)
                cands: list[tuple[float, BBox]] = []
                for lbl in range(1, num_labels):
                    x, y, bw, bh, area = (
                        int(stats[lbl, cv2.CC_STAT_LEFT]),
                        int(stats[lbl, cv2.CC_STAT_TOP]),
                        int(stats[lbl, cv2.CC_STAT_WIDTH]),
                        int(stats[lbl, cv2.CC_STAT_HEIGHT]),
                        int(stats[lbl, cv2.CC_STAT_AREA]),
                    )
                    if area < min_area_px or area > max_area_px:
                        continue
                    roi_peak = float(diff[y : y + bh, x : x + bw].max())
                    score = float(np.clip(roi_peak / 100.0, 0.05, 0.99))
                    cands.append(
                        (
                            score,
                            BBox(
                                cx=(x + 0.5 * bw) / w_img,
                                cy=(y + 0.5 * bh) / h_img,
                                w=bw / w_img,
                                h=bh / h_img,
                                class_id=None,
                                score=score,
                                source="policy",
                            ),
                        )
                    )
                cands.sort(key=lambda item: item[0], reverse=True)
                boxes = [b for _, b in cands[:max_boxes]]
            out[frame_idx] = boxes
            prev_gray = gray
            frame_idx += 1
    finally:
        cap.release()
    return out


def run_yolo_policy(
    video_path: Path,
    weights_path: Path,
    *,
    conf: float = 0.15,
    imgsz: int = 1024,
) -> dict[int, list[BBox]]:
    """Run an Ultralytics YOLO `.pt` model over every frame of `video_path`."""
    wp = Path(weights_path)
    vp = Path(video_path)
    has_ir_cfg = (wp.parent / "run_config.json").is_file() or (wp.parent.parent / "run_config.json").is_file()
    if vp.name == "ir.mp4" or has_ir_cfg:
        from app.vision.detector import YoloIRDetector

        return YoloIRDetector(wp).predict_video(vp, conf=conf)

    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is not installed in this Python env; install it or use the built-in Motion policy."
        ) from exc

    model = YOLO(str(weights_path))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")

    out: dict[int, list[BBox]] = {}
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h_img, w_img = frame.shape[:2]
            res = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
            boxes: list[BBox] = []
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), sc, cid in zip(xyxy, confs, clss):
                    boxes.append(
                        BBox(
                            cx=float(0.5 * (x1 + x2) / w_img),
                            cy=float(0.5 * (y1 + y2) / h_img),
                            w=float((x2 - x1) / w_img),
                            h=float((y2 - y1) / h_img),
                            class_id=int(cid),
                            score=float(sc),
                            source="policy",
                        )
                    )
            out[frame_idx] = boxes
            frame_idx += 1
    finally:
        cap.release()
    return out


@dataclass(frozen=True)
class EvalSummary:
    """Clip-level Truth vs Policy comparison summary."""

    frames: int
    truth_boxes: int
    policy_boxes: int
    tp: int
    fp: int
    fn: int
    recall: float
    precision: float
    mean_iou: float
    median_truth_w_px: float
    median_truth_h_px: float
    iou_thresh: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_policy_vs_truth(
    truth_by_frame: Mapping[int, Sequence[BBox]],
    policy_by_frame: Mapping[int, Sequence[BBox]],
    *,
    video_wh: tuple[int, int],
    iou_thresh: float = 0.25,
) -> tuple[EvalSummary, dict[int, dict[str, float | int]]]:
    """Greedy IoU matching per frame between Truth and Policy boxes."""
    w_img, h_img = video_wh
    all_frames = sorted(set(truth_by_frame.keys()) | set(policy_by_frame.keys()))
    tp_total = fp_total = fn_total = 0
    matched_ious: list[float] = []
    truth_ws: list[float] = []
    truth_hs: list[float] = []
    per_frame: dict[int, dict[str, float | int]] = {}

    for fi in all_frames:
        t_boxes = list(truth_by_frame.get(fi, ()))
        p_boxes = sorted(policy_by_frame.get(fi, ()), key=lambda b: b.score, reverse=True)
        for tb in t_boxes:
            truth_ws.append(tb.w * w_img)
            truth_hs.append(tb.h * h_img)

        used_t: set[int] = set()
        f_tp = 0
        f_ious: list[float] = []
        for pb in p_boxes:
            best_i = -1
            best_iou = 0.0
            for ti, tb in enumerate(t_boxes):
                if ti in used_t:
                    continue
                iou = box_iou(pb, tb)
                if iou > best_iou:
                    best_iou = iou
                    best_i = ti
            if best_i >= 0 and best_iou >= iou_thresh:
                used_t.add(best_i)
                f_tp += 1
                f_ious.append(best_iou)
                matched_ious.append(best_iou)

        f_fp = len(p_boxes) - f_tp
        f_fn = len(t_boxes) - f_tp
        tp_total += f_tp
        fp_total += f_fp
        fn_total += f_fn
        per_frame[fi] = {
            "tp": f_tp,
            "fp": f_fp,
            "fn": f_fn,
            "iou": round(float(np.mean(f_ious)), 3) if f_ious else 0.0,
        }

    recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) else 0.0
    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
    summary = EvalSummary(
        frames=len(all_frames),
        truth_boxes=tp_total + fn_total,
        policy_boxes=tp_total + fp_total,
        tp=tp_total,
        fp=fp_total,
        fn=fn_total,
        recall=round(recall, 4),
        precision=round(precision, 4),
        mean_iou=round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
        median_truth_w_px=round(float(np.median(truth_ws)), 2) if truth_ws else 0.0,
        median_truth_h_px=round(float(np.median(truth_hs)), 2) if truth_hs else 0.0,
        iou_thresh=iou_thresh,
    )
    return summary, per_frame


def draw_boxes_on_frame(
    frame_bgr: np.ndarray,
    *,
    truth_boxes: Sequence[BBox] = (),
    policy_boxes: Sequence[BBox] = (),
    hud_lines: Sequence[str] = (),
    pad_small_px: int = 3,
) -> np.ndarray:
    """Draw Truth (green) and Policy (amber) bounding boxes + HUD onto a copy of `frame_bgr`."""
    canvas = frame_bgr.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    h_img, w_img = canvas.shape[:2]

    def _draw_one(b: BBox, color: tuple[int, int, int], tag_prefix: str) -> None:
        x1, y1, x2, y2 = b.xyxy_px(w_img, h_img)
        bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)
        # Pad tiny 2-5 px targets slightly so the box outline never covers the target itself.
        pad = pad_small_px if (bw < 12 or bh < 12) else 0
        dx1, dy1 = max(0, x1 - pad), max(0, y1 - pad)
        dx2, dy2 = min(w_img - 1, x2 + pad), min(h_img - 1, y2 + pad)
        cv2.rectangle(canvas, (dx1, dy1), (dx2, dy2), color, 1 if bw < 16 else 2, cv2.LINE_AA)
        label = f"{tag_prefix}:{b.class_name} {bw}x{bh}px"
        if b.source == "policy":
            label += f" {b.score:.2f}"
        ty = max(14, dy1 - 4)
        cv2.putText(canvas, label, (dx1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 18, 24), 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (dx1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    for tb in truth_boxes:
        _draw_one(tb, COLOR_TRUTH_BGR, "GT")
    for pb in policy_boxes:
        _draw_one(pb, COLOR_POLICY_BGR, "POL")

    if hud_lines:
        pad_x, pad_y, lh = 10, 18, 18
        box_h = pad_y + lh * len(hud_lines)
        box_w = min(w_img - 16, max(240, max(len(s) for s in hud_lines) * 8 + 20))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (13, 17, 27), -1)
        cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0.0, canvas)
        for i, line in enumerate(hud_lines):
            cv2.putText(
                canvas,
                line,
                (8 + pad_x, 8 + pad_y + i * lh),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (235, 238, 245),
                1,
                cv2.LINE_AA,
            )
    return canvas


def render_annotated_video(
    clip_dir: Path,
    *,
    video_name: str = "regular_full.mp4",
    out_path: Path,
    show_truth: bool = True,
    policy_boxes: Mapping[int, Sequence[BBox]] | None = None,
    side_by_side: bool = False,
) -> Path:
    """Render an MP4 with Truth/Policy boxes (and optional raw|overlay side-by-side layout)."""
    clip_dir = Path(clip_dir)
    src_video = clip_dir / video_name
    if not src_video.exists():
        raise FileNotFoundError(f"video not found: {src_video}")

    meta_path = clip_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    truth = load_truth_boxes(clip_dir, video_name=video_name) if show_truth else {}
    policy = policy_boxes or {}

    cap = cv2.VideoCapture(str(src_video))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or meta.get("fps") or 30.0)
    w_img = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_img = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    out_w = w_img * 2 if side_by_side else w_img
    # Prefer imageio-ffmpeg (H.264, browser-playable), fall back to OpenCV mp4v.
    writer = None
    cv_writer = None
    try:
        import imageio

        writer = imageio.get_writer(str(out_path), fps=fps, macro_block_size=1)
    except Exception:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        cv_writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, h_img))

    bucket = meta.get("bucket_m")
    bucket_txt = f"{int(bucket[0])}-{int(bucket[1])}m" if isinstance(bucket, list) and len(bucket) == 2 else "?"
    tier_txt = meta.get("sensor_tier", "?")
    bg_txt = meta.get("bg_mode", "?")

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_b = truth.get(frame_idx, ()) if show_truth else ()
            p_b = policy.get(frame_idx, ())
            hud = [
                f"{clip_dir.name} | {video_name}",
                f"frame={frame_idx} tier={tier_txt} bucket={bucket_txt} terrain={bg_txt}",
                f"GT={len(t_b)} (green)  POL={len(p_b)} (orange)",
            ]
            drawn = draw_boxes_on_frame(frame, truth_boxes=t_b, policy_boxes=p_b, hud_lines=hud)
            combined = np.concatenate([frame, drawn], axis=1) if side_by_side else drawn
            if writer is not None:
                writer.append_data(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
            elif cv_writer is not None:
                cv_writer.write(combined)
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.close()
        if cv_writer is not None:
            cv_writer.release()
    return out_path


def stratified_sample_clips(clip_dirs: Sequence[Path], k: int, *, seed: int = 0) -> list[Path]:
    """Randomly pick up to `k` clips spread evenly across range buckets (using metadata.json)."""
    rng = random.Random(seed)
    by_bucket: dict[str, list[Path]] = {}
    for d in clip_dirs:
        meta_path = d / "metadata.json"
        bkey = "unknown"
        if meta_path.exists():
            try:
                m = json.loads(meta_path.read_text(encoding="utf-8"))
                bm = m.get("bucket_m")
                if isinstance(bm, list) and len(bm) == 2:
                    bkey = f"{int(bm[0])}-{int(bm[1])}m"
            except (OSError, ValueError):
                pass
        by_bucket.setdefault(bkey, []).append(d)

    for bucket_list in by_bucket.values():
        rng.shuffle(bucket_list)

    picked: list[Path] = []
    keys = sorted(by_bucket.keys())
    while len(picked) < k and any(by_bucket[key] for key in keys):
        for key in keys:
            if len(picked) >= k:
                break
            if by_bucket[key]:
                picked.append(by_bucket[key].pop())
    return picked


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw Truth vs Policy bounding boxes on datagen clips.")
    parser.add_argument("--clips-dir", required=True, help="Directory containing clip_* folders")
    parser.add_argument("--video", default="regular_full.mp4", choices=("regular_full.mp4", "eo_full.mp4", "ir.mp4"))
    parser.add_argument("--sample", type=int, default=10, help="Stratified random clips to render (0 = all)")
    parser.add_argument("--policy", default="none", choices=("none", "motion", "saved"))
    parser.add_argument("--side-by-side", action="store_true", help="Put raw video left and bbox overlay right")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="app/temp/bbox_audit")
    args = parser.parse_args()

    clips_root = Path(args.clips_dir)
    all_clips = sorted(p for p in clips_root.glob("clip_*") if p.is_dir() and (p / args.video).exists())
    if not all_clips:
        print(f"No clips with {args.video} found under {clips_root}")
        return 1

    chosen = stratified_sample_clips(all_clips, args.sample, seed=args.seed) if args.sample > 0 else all_clips
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    for clip_dir in chosen:
        if args.policy == "motion":
            pol = run_motion_policy(clip_dir / args.video)
        elif args.policy == "saved":
            pol = load_saved_policy_boxes(clip_dir, video_name=args.video)
        else:
            pol = {}
        out_mp4 = out_root / f"{clip_dir.name}_{Path(args.video).stem}_bbox.mp4"
        render_annotated_video(
            clip_dir,
            video_name=args.video,
            out_path=out_mp4,
            show_truth=True,
            policy_boxes=pol,
            side_by_side=args.side_by_side,
        )
        print(f"wrote {out_mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
