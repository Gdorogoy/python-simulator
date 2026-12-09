"""Per-clip >= 75% pass-rate evaluator broken down by range bucket, tier, and class confusion.

Grades each clip as PASS iff at least `cfg.clip_pass_frame_frac` (default `0.75`) of active GT
frames are localized AND correctly classified, and aggregates results by range bucket
(`300-800m`, `800-1200m`, `1200-2000m`, `2000-3500m`) and sensor tier.

Usage:
    uv run python -m app.vision.eval_buckets --clips app/clips/tier1 app/clips/tier2 \\
        --weights runs/vision/ir_500_v1/weights/best.pt --split test
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from app.vision.bbox_drawer import BBox, box_iou, load_truth_boxes
from app.vision.config import VISION_CLASS_NAMES, VisionConfig
from app.vision.dataset import _assign_clip_splits, _bucket_label, _read_metadata, discover_ir_clips


@dataclass(frozen=True)
class ClipEvalResult:
    """Evaluation outcome for a single clip."""

    clip_name: str
    clip_path: str
    sensor_tier: str
    bucket_label: str
    gt_class_name: str
    gt_class_id: int | None
    pred_class_id: int | None
    active_gt_frames: int
    correct_gt_frames: int
    frame_acc: float
    passed: bool
    fp_boxes: int
    fp_per_min: float
    class_switches: int
    duration_s: float
    bg_mode: str = "unknown"
    rel_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_rel_path(path: Path) -> str:
    repo_root = Path(__file__).resolve().parents[2]
    try:
        return path.resolve().relative_to(repo_root).as_posix()
    except ValueError:
        return str(path)


@dataclass(frozen=True)
class BucketEvalSummary:
    """Aggregated evaluation summary for one group (overall, range bucket, or tier)."""

    group: str
    clips: int
    passed_clips: int
    pass_rate: float
    mean_frame_acc: float
    mean_fp_per_min: float
    mean_class_switches: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _match_frame_predictions(
    gt_boxes: Sequence[BBox],
    pred_boxes: Sequence[BBox],
    cfg: VisionConfig,
) -> tuple[int, int, list[int]]:
    """Greedily match `pred_boxes` to `gt_boxes`; return `(correct_cls, fp_count, matched_pred_classes)`."""
    used_gt: set[int] = set()
    correct_cls = 0
    matched_preds = 0
    pred_classes: list[int] = []

    ordered_preds = sorted(pred_boxes, key=lambda b: b.score, reverse=True)
    for pb in ordered_preds:
        best_gi = -1
        best_iou = -1.0
        best_dist = float("inf")
        for gi, gb in enumerate(gt_boxes):
            if gi in used_gt:
                continue
            iou = box_iou(pb, gb)
            dist = math.hypot(pb.cx - gb.cx, pb.cy - gb.cy)
            if iou < cfg.iou_thresh and dist > cfg.track_match_dist_norm:
                continue
            if (iou > best_iou + 1e-6) or (abs(iou - best_iou) <= 1e-6 and dist < best_dist):
                best_gi = gi
                best_iou = iou
                best_dist = dist

        if best_gi >= 0:
            used_gt.add(best_gi)
            matched_preds += 1
            if pb.class_id is not None:
                pred_classes.append(int(pb.class_id))
            if pb.class_id == gt_boxes[best_gi].class_id:
                correct_cls += 1

    fp_count = len(ordered_preds) - matched_preds
    return correct_cls, fp_count, pred_classes


def score_predictions_vs_truth(
    truth_map: Mapping[int, Sequence[BBox]],
    pred_map: Mapping[int, Sequence[BBox]],
    *,
    cfg: VisionConfig,
    fps: float = 30.0,
) -> dict[str, Any]:
    """Compute per-clip frame classification accuracy and `>= clip_pass_frame_frac` pass flag."""
    all_frames = sorted(set(truth_map.keys()) | set(pred_map.keys()))
    active_gt_frames = 0
    correct_gt_frames = 0
    fp_boxes = 0
    matched_classes: Counter[int] = Counter()
    gt_classes: Counter[int] = Counter()

    for fi in all_frames:
        gt_boxes = [b for b in truth_map.get(fi, ()) if b.class_id in cfg.active_class_ids]
        pred_boxes = list(pred_map.get(fi, ()))
        for gb in gt_boxes:
            if gb.class_id is not None:
                gt_classes[int(gb.class_id)] += 1

        correct_cls, fp_count, pred_cls_list = _match_frame_predictions(gt_boxes, pred_boxes, cfg)
        fp_boxes += fp_count
        for cid in pred_cls_list:
            matched_classes[cid] += 1

        if gt_boxes:
            active_gt_frames += 1
            if (correct_cls / len(gt_boxes)) >= 0.5:
                correct_gt_frames += 1

    frame_acc = float(correct_gt_frames / active_gt_frames) if active_gt_frames > 0 else 0.0
    n_frames = max(len(all_frames), 1)
    duration_s = float(n_frames / max(fps, 1e-3))
    fp_per_min = float(fp_boxes / max(duration_s / 60.0, 1e-6))
    passed = bool(active_gt_frames > 0 and frame_acc >= cfg.clip_pass_frame_frac)

    return {
        "active_gt_frames": active_gt_frames,
        "correct_gt_frames": correct_gt_frames,
        "frame_acc": round(frame_acc, 4),
        "passed": passed,
        "fp_boxes": fp_boxes,
        "fp_per_min": round(fp_per_min, 3),
        "duration_s": round(duration_s, 3),
        "gt_class_id": gt_classes.most_common(1)[0][0] if gt_classes else None,
        "pred_class_id": matched_classes.most_common(1)[0][0] if matched_classes else None,
    }


def _build_clip_eval_result(
    cdir: Path,
    meta: Mapping[str, Any],
    truth_map: Mapping[int, Sequence[BBox]],
    pred_map: Mapping[int, Sequence[BBox]],
    *,
    cfg: VisionConfig,
    fps: float,
    total_switches: int,
) -> ClipEvalResult:
    scored = score_predictions_vs_truth(truth_map, pred_map, cfg=cfg, fps=fps)
    gt_cid = scored["gt_class_id"]
    gt_name = str(
        meta.get("class_name")
        or (VISION_CLASS_NAMES.get(gt_cid, "unknown") if gt_cid is not None else "unknown")
    )
    return ClipEvalResult(
        clip_name=cdir.name,
        clip_path=str(cdir),
        sensor_tier=str(meta.get("sensor_tier", "unknown")),
        bucket_label=_bucket_label(meta),
        gt_class_name=gt_name,
        gt_class_id=gt_cid,
        pred_class_id=scored["pred_class_id"],
        active_gt_frames=int(scored["active_gt_frames"]),
        correct_gt_frames=int(scored["correct_gt_frames"]),
        frame_acc=float(scored["frame_acc"]),
        passed=bool(scored["passed"]),
        fp_boxes=int(scored["fp_boxes"]),
        fp_per_min=float(scored["fp_per_min"]),
        class_switches=total_switches,
        duration_s=float(scored["duration_s"]),
        bg_mode=str(meta.get("bg_mode", "unknown")),
        rel_path=_to_rel_path(cdir),
    )


def evaluate_clip(
    clip_dir: str | Path,
    pipeline: Any,
    *,
    cfg: VisionConfig | None = None,
    video_name: str = "ir.mp4",
) -> ClipEvalResult:
    """Run `pipeline` on a single clip and score it against `cfg.clip_pass_frame_frac` (`>= 0.75`)."""
    cdir = Path(clip_dir)
    eff_cfg = cfg if cfg is not None else pipeline.cfg
    meta = _read_metadata(cdir)
    meta_fps = float(meta.get("fps") or 30.0)
    video_path = cdir / video_name

    tracks_by_frame, eff_fps = pipeline.predict_video_tracks(video_path, fps=meta_fps)
    pred_map = {fi: [t.to_bbox() for t in tracks] for fi, tracks in tracks_by_frame.items()}
    truth_map = load_truth_boxes(cdir, video_name=video_name, n_frames=len(tracks_by_frame))

    switches_by_tid: dict[int, int] = {}
    for tracks in tracks_by_frame.values():
        for tr in tracks:
            prev = switches_by_tid.get(tr.track_id, 0)
            if tr.class_switches > prev:
                switches_by_tid[tr.track_id] = tr.class_switches
    total_switches = int(sum(switches_by_tid.values()))

    return _build_clip_eval_result(
        cdir,
        meta,
        truth_map,
        pred_map,
        cfg=eff_cfg,
        fps=eff_fps,
        total_switches=total_switches,
    )


def evaluate_clip_yolo(
    clip_dir: str | Path,
    weights_path: str | Path | None = None,
    *,
    cfg: VisionConfig | None = None,
    video_name: str = "ir.mp4",
    detector: Any = None,
) -> ClipEvalResult:
    """Run raw `YoloIRDetector` on a single clip and score it against `cfg.clip_pass_frame_frac`."""
    from app.vision.detector import YoloIRDetector, load_run_config

    cdir = Path(clip_dir)
    eff_cfg = cfg if cfg is not None else (detector.cfg if detector is not None else load_run_config(weights_path or ""))
    det = detector if detector is not None else YoloIRDetector(weights_path, cfg=eff_cfg)
    meta = _read_metadata(cdir)
    meta_fps = float(meta.get("fps") or 30.0)
    video_path = cdir / video_name

    pred_map = det.predict_video(video_path, fps=meta_fps, conf=float(eff_cfg.yolo_conf_low))
    n_frames = max(len(pred_map), int(meta.get("n_frames", 0)))
    truth_map = load_truth_boxes(cdir, video_name=video_name, n_frames=n_frames)

    total_switches = 0
    prev_cls: int | None = None
    for fi in sorted(pred_map.keys()):
        boxes = pred_map[fi]
        if not boxes:
            continue
        top = max(boxes, key=lambda b: b.score)
        if top.class_id is not None:
            if prev_cls is not None and int(top.class_id) != prev_cls:
                total_switches += 1
            prev_cls = int(top.class_id)

    return _build_clip_eval_result(
        cdir,
        meta,
        truth_map,
        pred_map,
        cfg=eff_cfg,
        fps=meta_fps,
        total_switches=total_switches,
    )


def _aggregate_group(group: str, items: Sequence[ClipEvalResult]) -> BucketEvalSummary:
    n = len(items)
    if n == 0:
        return BucketEvalSummary(
            group=group,
            clips=0,
            passed_clips=0,
            pass_rate=0.0,
            mean_frame_acc=0.0,
            mean_fp_per_min=0.0,
            mean_class_switches=0.0,
        )
    passed = sum(1 for r in items if r.passed)
    return BucketEvalSummary(
        group=group,
        clips=n,
        passed_clips=passed,
        pass_rate=round(passed / n, 4),
        mean_frame_acc=round(sum(r.frame_acc for r in items) / n, 4),
        mean_fp_per_min=round(sum(r.fp_per_min for r in items) / n, 3),
        mean_class_switches=round(sum(r.class_switches for r in items) / n, 3),
    )


def aggregate_clip_results(results: Sequence[ClipEvalResult], *, pass_frac: float = 0.75) -> dict[str, Any]:
    """Aggregate clip evaluations into overall, by_bucket, by_tier, and confusion matrix."""
    overall = _aggregate_group("overall", results)

    by_bucket_map: dict[str, list[ClipEvalResult]] = {}
    by_tier_map: dict[str, list[ClipEvalResult]] = {}
    confusion: dict[str, dict[str, int]] = {"quad": {"quad": 0, "bird": 0, "missed": 0}, "bird": {"quad": 0, "bird": 0, "missed": 0}}

    for r in results:
        by_bucket_map.setdefault(r.bucket_label, []).append(r)
        by_tier_map.setdefault(r.sensor_tier, []).append(r)
        gt_key = VISION_CLASS_NAMES.get(r.gt_class_id, r.gt_class_name) if r.gt_class_id is not None else r.gt_class_name
        pred_key = VISION_CLASS_NAMES.get(r.pred_class_id, "missed") if r.pred_class_id is not None else "missed"
        if gt_key in confusion:
            confusion[gt_key][pred_key if pred_key in confusion[gt_key] else "missed"] += 1

    def _bucket_sort_key(lbl: str) -> tuple[int, str]:
        try:
            return (int(lbl.split("-", 1)[0]), lbl)
        except ValueError:
            return (999999, lbl)

    by_bucket = {k: _aggregate_group(k, by_bucket_map[k]).to_dict() for k in sorted(by_bucket_map.keys(), key=_bucket_sort_key)}
    by_tier = {k: _aggregate_group(k, by_tier_map[k]).to_dict() for k in sorted(by_tier_map.keys())}

    return {
        "pass_frame_frac": float(pass_frac),
        "overall": overall.to_dict(),
        "by_bucket": by_bucket,
        "by_tier": by_tier,
        "confusion_matrix": confusion,
        "clips": [r.to_dict() for r in results],
    }


def format_eval_report(report: Mapping[str, Any]) -> str:
    """Format `evaluate_clips_by_bucket()` output as a concise plain-text table."""
    ov = report["overall"]
    lines = [
        f"Clip Pass Gate: >= {int(round(report['pass_frame_frac'] * 100))}% active GT frames right",
        f"Overall: {ov['passed_clips']}/{ov['clips']} passed ({ov['pass_rate'] * 100:.1f}%)  "
        f"frame_acc={ov['mean_frame_acc'] * 100:.1f}%  fp/min={ov['mean_fp_per_min']:.2f}  switches={ov['mean_class_switches']:.2f}",
        "",
        "By Range Bucket:",
    ]
    for bname, bs in report["by_bucket"].items():
        lines.append(
            f"  {bname:<12} pass={bs['passed_clips']}/{bs['clips']} ({bs['pass_rate'] * 100:5.1f}%)  "
            f"frame_acc={bs['mean_frame_acc'] * 100:5.1f}%  fp/min={bs['mean_fp_per_min']:5.2f}"
        )
    lines.append("")
    lines.append("By Tier:")
    for tname, ts in report["by_tier"].items():
        lines.append(
            f"  {tname:<12} pass={ts['passed_clips']}/{ts['clips']} ({ts['pass_rate'] * 100:5.1f}%)  "
            f"frame_acc={ts['mean_frame_acc'] * 100:5.1f}%"
        )
    cm = report["confusion_matrix"]
    lines.append("")
    lines.append(f"Confusion (GT -> pred): quad={cm['quad']}  bird={cm['bird']}")
    return "\n".join(lines)


def evaluate_clips_by_bucket(
    clip_roots: Sequence[str | Path],
    *,
    weights_path: str | Path,
    identifier_path: str | Path | None = None,
    split: str = "test",
    policy_mode: str = "pipeline",
    use_identifier: bool = True,
    cfg: VisionConfig | None = None,
    device: str = "auto",
    out_json: str | Path | None = None,
    log_mlflow: bool = True,
    on_progress: Callable[[int, int, ClipEvalResult], None] | None = None,
) -> dict[str, Any]:
    """Evaluate `VisionPipeline` or raw `YoloIRDetector` across clips and break down pass rate by bucket."""
    if policy_mode not in ("pipeline", "yolo"):
        raise ValueError(f"policy_mode must be 'pipeline' or 'yolo', got {policy_mode!r}")

    from app.vision.detector import YoloIRDetector, load_run_config
    from app.vision.pipeline import VisionPipeline

    eff_cfg = cfg if cfg is not None else load_run_config(weights_path)
    all_clips = discover_ir_clips(clip_roots)
    if not all_clips:
        raise FileNotFoundError(f"no clip folders with ir.mp4 found under {list(clip_roots)}")

    clip_metas: list[tuple[Path, dict[str, Any]]] = []
    for c in all_clips:
        meta = _read_metadata(c)
        bm = meta.get("bucket_m")
        if isinstance(bm, list) and len(bm) == 2 and float(bm[1]) > eff_cfg.max_range_m + 1e-3:
            continue
        clip_metas.append((c, meta))

    if split == "all":
        selected = [c for c, _ in clip_metas]
    else:
        splits = _assign_clip_splits(clip_metas, ensure_val=True)
        selected = [c for c, sp in splits.items() if sp == split]
        if not selected:
            selected = [c for c, _ in clip_metas]

    results: list[ClipEvalResult] = []
    total = len(selected)
    if policy_mode == "pipeline":
        pipeline = VisionPipeline(
            weights_path,
            cfg=eff_cfg,
            device=device,
            identifier_path=identifier_path,
            use_identifier=bool(use_identifier),
        )
        for idx, c in enumerate(selected, start=1):
            res = evaluate_clip(c, pipeline, cfg=eff_cfg)
            results.append(res)
            if on_progress is not None:
                on_progress(idx, total, res)
    else:
        detector = YoloIRDetector(weights_path, cfg=eff_cfg, device=device)
        for idx, c in enumerate(selected, start=1):
            res = evaluate_clip_yolo(c, weights_path, cfg=eff_cfg, detector=detector)
            results.append(res)
            if on_progress is not None:
                on_progress(idx, total, res)

    report = aggregate_clip_results(results, pass_frac=eff_cfg.clip_pass_frame_frac)
    report["split"] = split
    report["policy_mode"] = policy_mode
    report["use_identifier"] = bool(use_identifier)
    report["weights"] = str(weights_path)

    if out_json is not None:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if log_mlflow:
        try:
            import mlflow

            mlflow.set_experiment("vision_eval_buckets")
            with mlflow.start_run(run_name=f"eval_{split}"):
                ov = report["overall"]
                mlflow.log_params({"split": split, "weights": str(weights_path), "pass_frame_frac": eff_cfg.clip_pass_frame_frac})
                mlflow.log_metrics(
                    {
                        "pass_rate": float(ov["pass_rate"]),
                        "mean_frame_acc": float(ov["mean_frame_acc"]),
                        "mean_fp_per_min": float(ov["mean_fp_per_min"]),
                        "mean_class_switches": float(ov["mean_class_switches"]),
                    }
                )
        except Exception as exc:
            print(f"[vision.eval] warning: MLflow logging skipped ({exc})")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate IR vision pipeline with >= 75% per-clip bucket pass gate.")
    parser.add_argument("--clips", nargs="+", required=True, help="Clip root directories")
    parser.add_argument("--weights", required=True, help="Trained YOLO .pt weights")
    parser.add_argument("--identifier", default=None, help="Optional trained Stage 4 identifier.json")
    parser.add_argument("--split", choices=("test", "val", "train", "all"), default="test")
    parser.add_argument("--policy", choices=("pipeline", "yolo"), default="pipeline")
    parser.add_argument("--pass-frac", type=float, default=0.75)
    parser.add_argument("--out", default=None, help="Optional JSON report output path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    from dataclasses import replace
    from app.vision.detector import load_run_config

    cfg = replace(load_run_config(args.weights), clip_pass_frame_frac=float(args.pass_frac))
    report = evaluate_clips_by_bucket(
        args.clips,
        weights_path=args.weights,
        identifier_path=args.identifier,
        split=args.split,
        policy_mode=args.policy,
        cfg=cfg,
        device=args.device,
        out_json=args.out,
        log_mlflow=not args.no_mlflow,
    )
    print(format_eval_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
