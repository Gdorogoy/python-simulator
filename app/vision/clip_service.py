"""Clip discovery, Truth-vs-Policy overlay payloads, and background `app.datagen.generate` jobs.

Used by `app/guidance/serve_run.py` so the Web UI can browse clips across `app/temp` (or any
workspace subfolder), draw Truth vs Policy bounding boxes, export annotated MP4s, and launch custom
clip generation jobs without blocking the server.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2

from app.vision.bbox_drawer import (
    BBox,
    evaluate_policy_vs_truth,
    load_saved_policy_boxes,
    load_truth_boxes,
    render_annotated_video,
    run_motion_policy,
    run_yolo_policy,
    stratified_sample_clips,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLIPS_ROOT = "app/temp"
EVAL_RUNS_ROOT = "app/temp/eval_runs"
VIDEO_FILENAMES = ("regular_full.mp4", "eo_full.mp4", "ir.mp4")
ISAAC_PYTHON_CANDIDATES = (
    os.environ.get("ISAAC_PYTHON", ""),
    r"E:\Isaac\env_isaaclab\Scripts\python.exe",
    "/mnt/e/Isaac/env_isaaclab/Scripts/python.exe",
)


def resolve_workspace_path(raw: str, *, allow_missing: bool = False) -> Path:
    """Resolve `raw` (relative to repo root or absolute) and ensure it stays inside `REPO_ROOT`."""
    cleaned = (raw or "").strip()
    if not cleaned:
        raise ValueError("path must not be empty")
    p = Path(cleaned)
    full = (REPO_ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    root = REPO_ROOT.resolve()
    try:
        full.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path must stay inside the project workspace: {raw}") from exc
    if not allow_missing and not full.exists():
        raise FileNotFoundError(f"path not found: {raw}")
    return full


def to_rel_posix(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def detect_isaac_python() -> str | None:
    """Find an Isaac Lab Python interpreter on Windows/WSL if available."""
    for cand in ISAAC_PYTHON_CANDIDATES:
        if cand and Path(cand).exists():
            return cand
    return None


def _is_clip_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any((path / v).exists() for v in VIDEO_FILENAMES)


def _summarize_clip(clip_dir: Path) -> dict[str, Any]:
    meta_path = clip_dir / "metadata.json"
    meta: dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}

    videos = [v for v in VIDEO_FILENAMES if (clip_dir / v).exists()]
    bucket = meta.get("bucket_m")
    bucket_label = (
        f"{int(bucket[0])}-{int(bucket[1])}m"
        if isinstance(bucket, list) and len(bucket) == 2
        else "unknown"
    )
    rel = to_rel_posix(clip_dir)
    parent_rel = to_rel_posix(clip_dir.parent) if clip_dir.parent != REPO_ROOT else "."
    has_saved = (
        (clip_dir / "predictions.json").exists()
        or (clip_dir / "pred_labels").is_dir()
        or (clip_dir / "pred_labels_full").is_dir()
    )
    return {
        "rel_path": rel,
        "folder": parent_rel,
        "name": clip_dir.name,
        "sensor_tier": str(meta.get("sensor_tier", "unknown")),
        "class_name": str(meta.get("class_name", "unknown")),
        "bg_mode": str(meta.get("bg_mode", "unknown")),
        "bucket_m": bucket if isinstance(bucket, list) else None,
        "bucket_label": bucket_label,
        "fps": float(meta.get("fps", 30.0)),
        "n_frames": int(meta.get("n_frames", 0)),
        "in_crop_ratio": meta.get("in_crop_ratio"),
        "movement_name": meta.get("movement_name"),
        "videos": videos,
        "has_saved_policy": has_saved,
        "mtime": clip_dir.stat().st_mtime,
    }


def discover_clips(root_rel: str = DEFAULT_CLIPS_ROOT, *, max_depth: int = 3) -> list[dict[str, Any]]:
    """Find clip folders under `root_rel`, newest first."""
    try:
        root = resolve_workspace_path(root_rel, allow_missing=True)
    except ValueError:
        return []
    if not root.exists():
        return []

    found: list[Path] = []
    if _is_clip_dir(root):
        found.append(root)
    else:
        def _walk(cur: Path, depth: int) -> None:
            if depth > max_depth:
                return
            try:
                entries = sorted(cur.iterdir())
            except OSError:
                return
            for entry in entries:
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                if _is_clip_dir(entry):
                    found.append(entry)
                elif depth < max_depth:
                    _walk(entry, depth + 1)

        _walk(root, 1)

    summaries = [_summarize_clip(p) for p in found]
    summaries.sort(key=lambda item: (-item["mtime"], item["name"]))
    return summaries


def sample_discovered_clips(
    root_rel: str = DEFAULT_CLIPS_ROOT,
    *,
    k: int = 10,
    tier: str | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Stratified random sample of `k` clips across buckets (optionally filtered by tier)."""
    all_items = discover_clips(root_rel)
    if tier and tier != "all":
        all_items = [c for c in all_items if c["sensor_tier"] == tier]
    dirs = [REPO_ROOT / c["rel_path"] for c in all_items]
    chosen_dirs = stratified_sample_clips(dirs, k=max(1, k), seed=seed)
    chosen_rel = {to_rel_posix(d) for d in chosen_dirs}
    by_rel = {c["rel_path"]: c for c in all_items}
    return [by_rel[to_rel_posix(d)] for d in chosen_dirs if to_rel_posix(d) in chosen_rel]


def list_vision_weights() -> list[str]:
    """List candidate YOLO `.pt` files under `app/vision`, `runs`, and `stable_models`."""
    found: list[str] = []
    for base in ("app/vision", "runs", "stable_models"):
        root = REPO_ROOT / base
        if not root.exists():
            continue
        for p in root.rglob("*.pt"):
            if p.name == "latest_full.pt":
                continue
            found.append(to_rel_posix(p))
    return sorted(set(found))


def list_identifier_models() -> list[str]:
    """List candidate Stage 4 `*identifier*.json` files under `app/vision`, `runs`, and `stable_models`."""
    found: list[str] = []
    for base in ("app/vision", "runs", "stable_models"):
        root = REPO_ROOT / base
        if not root.exists():
            continue
        for p in root.rglob("*identifier*.json"):
            found.append(to_rel_posix(p))
    return sorted(set(found))


def probe_video_info(video_path: Path) -> tuple[int, int, float, int]:
    """Return `(width, height, fps, frame_count)` for an MP4."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return w, h, fps, n
    finally:
        cap.release()


def _resolve_identifier_arg(identifier_rel: str | None) -> tuple[bool, Path | None]:
    """Parse UI `identifier` setting: `'off'` disables Stage 4; empty auto-loads sibling JSON."""
    cleaned = (identifier_rel or "").strip()
    if cleaned.lower() == "off":
        return False, None
    if cleaned:
        return True, resolve_workspace_path(cleaned)
    return True, None


def build_clip_overlay_payload(
    clip_rel: str,
    *,
    video_name: str = "regular_full.mp4",
    policy_mode: str = "none",
    weights_rel: str | None = None,
    identifier_rel: str | None = None,
    diff_thresh: int = 18,
    conf_thresh: float = 0.15,
    iou_thresh: float = 0.25,
) -> dict[str, Any]:
    """Return per-frame Truth + Policy bounding boxes and evaluation metrics for the Web UI canvas."""
    if video_name not in VIDEO_FILENAMES:
        raise ValueError(f"video must be one of {VIDEO_FILENAMES}, got {video_name!r}")
    clip_dir = resolve_workspace_path(clip_rel)
    video_path = clip_dir / video_name
    if not video_path.exists():
        raise FileNotFoundError(f"{video_name} not found in {clip_rel}")

    w_img, h_img, fps, n_frames = probe_video_info(video_path)
    meta_path = clip_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    effective_n = max(n_frames, int(meta.get("n_frames", 0)))

    truth_map = load_truth_boxes(clip_dir, video_name=video_name, n_frames=effective_n)

    policy_map: dict[int, list[BBox]] = {}
    stage4_frames: dict[int, set[int]] = {}
    stage4_info: dict[str, Any] = {
        "enabled": False,
        "fitted": False,
        "mode": "off",
        "val_acc": None,
        "path": None,
    }
    if policy_mode == "saved":
        policy_map = load_saved_policy_boxes(clip_dir, video_name=video_name)
    elif policy_mode == "motion":
        policy_map = run_motion_policy(video_path, diff_thresh=diff_thresh)
    elif policy_mode == "yolo":
        if not weights_rel:
            raise ValueError("weights path is required when policy_mode='yolo'")
        weights_path = resolve_workspace_path(weights_rel)
        policy_map = run_yolo_policy(video_path, weights_path, conf=conf_thresh)
    elif policy_mode == "pipeline":
        if not weights_rel:
            raise ValueError("weights path is required when policy_mode='pipeline'")
        from app.vision.detector import load_run_config
        from app.vision.pipeline import VisionPipeline

        weights_path = resolve_workspace_path(weights_rel)
        use_id, id_path = _resolve_identifier_arg(identifier_rel)
        eff_cfg = replace(
            load_run_config(weights_path),
            yolo_conf_low=float(conf_thresh),
            motion_diff_thresh=int(diff_thresh),
            iou_thresh=float(iou_thresh),
        )
        pipe = VisionPipeline(weights_path, cfg=eff_cfg, identifier_path=id_path, use_identifier=use_id)
        tracks_by_frame, _ = pipe.predict_video_tracks(video_path)
        policy_map = {fi: [t.to_bbox() for t in trs] for fi, trs in tracks_by_frame.items()}
        stage4_frames = {fi: {t.track_id for t in trs if t.source == "stage4"} for fi, trs in tracks_by_frame.items()}
        if pipe.use_identifier and pipe.identifier is not None:
            resolved_path: str | None = to_rel_posix(id_path) if id_path is not None else None
            if resolved_path is None:
                for cand in (weights_path.parent.parent / "identifier.json", weights_path.parent / "identifier.json"):
                    if cand.is_file():
                        resolved_path = to_rel_posix(cand)
                        break
            fitted = bool(pipe.identifier.is_fitted)
            stage4_info = {
                "enabled": True,
                "fitted": fitted,
                "mode": "trained" if fitted else "physics",
                "val_acc": pipe.identifier.train_metrics.get("val_acc"),
                "path": resolved_path,
            }
    elif policy_mode != "none":
        raise ValueError(f"unknown policy_mode: {policy_mode!r}")

    summary, per_frame_metrics = evaluate_policy_vs_truth(
        truth_map,
        policy_map,
        video_wh=(max(w_img, 1), max(h_img, 1)),
        iou_thresh=iou_thresh,
    )
    from app.vision.config import VisionConfig
    from app.vision.eval_buckets import score_predictions_vs_truth

    clip_score = score_predictions_vs_truth(
        truth_map,
        policy_map,
        cfg=VisionConfig(iou_thresh=float(iou_thresh)),
        fps=fps,
    )
    summary_dict = summary.to_dict()
    summary_dict["frame_class_acc"] = clip_score["frame_acc"]
    summary_dict["clip_pass_75"] = clip_score["passed"]

    frame_count = max(effective_n, (max(truth_map.keys()) + 1) if truth_map else 0)
    frames_out: list[dict[str, Any]] = []
    for fi in range(frame_count):
        s4_ids = stage4_frames.get(fi, ())
        pol_dicts: list[dict[str, Any]] = []
        for b in policy_map.get(fi, ()):
            d = b.to_dict()
            d["stage4_active"] = bool(b.track_id is not None and b.track_id in s4_ids)
            pol_dicts.append(d)
        frames_out.append(
            {
                "frame": fi,
                "truth": [b.to_dict() for b in truth_map.get(fi, ())],
                "policy": pol_dicts,
                "metrics": per_frame_metrics.get(fi, {"tp": 0, "fp": 0, "fn": 0, "iou": 0.0}),
            }
        )

    return {
        "clip": _summarize_clip(clip_dir),
        "video": video_name,
        "width": w_img,
        "height": h_img,
        "fps": round(fps, 3),
        "n_frames": frame_count,
        "policy_mode": policy_mode,
        "stage4": stage4_info,
        "metadata": meta,
        "summary": summary_dict,
        "frames": frames_out,
    }


def export_annotated_clip(
    clip_rel: str,
    *,
    out_dir: Path,
    video_name: str = "regular_full.mp4",
    policy_mode: str = "none",
    weights_rel: str | None = None,
    identifier_rel: str | None = None,
    diff_thresh: int = 18,
    conf_thresh: float = 0.15,
    side_by_side: bool = False,
) -> Path:
    """Render a downloadable MP4 with Truth vs Policy boxes burned into pixels."""
    clip_dir = resolve_workspace_path(clip_rel)
    video_path = clip_dir / video_name
    policy_map: dict[int, list[BBox]] = {}
    if policy_mode == "saved":
        policy_map = load_saved_policy_boxes(clip_dir, video_name=video_name)
    elif policy_mode == "motion":
        policy_map = run_motion_policy(video_path, diff_thresh=diff_thresh)
    elif policy_mode == "yolo" and weights_rel:
        policy_map = run_yolo_policy(video_path, resolve_workspace_path(weights_rel), conf=conf_thresh)
    elif policy_mode == "pipeline" and weights_rel:
        from app.vision.detector import load_run_config
        from app.vision.pipeline import VisionPipeline

        weights_path = resolve_workspace_path(weights_rel)
        use_id, id_path = _resolve_identifier_arg(identifier_rel)
        eff_cfg = replace(
            load_run_config(weights_path),
            yolo_conf_low=float(conf_thresh),
            motion_diff_thresh=int(diff_thresh),
        )
        policy_map = VisionPipeline(
            weights_path, cfg=eff_cfg, identifier_path=id_path, use_identifier=use_id
        ).predict_video(video_path)

    fname = f"bbox_{uuid.uuid4().hex[:8]}_{clip_dir.name}_{Path(video_name).stem}.mp4"
    return render_annotated_video(
        clip_dir,
        video_name=video_name,
        out_path=out_dir / fname,
        show_truth=True,
        policy_boxes=policy_map,
        side_by_side=side_by_side,
    )


# ----------------------------------------------------------------------------------------------------------
# Background `app.datagen.generate` job manager
# ----------------------------------------------------------------------------------------------------------
@dataclass
class DatagenJob:
    job_id: str
    command: list[str]
    out_rel: str
    sensor: str
    clips: int
    duration: float
    backend: str
    status: str = "running"  # "running" | "done" | "error" | "cancelled"
    returncode: int | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=250))
    _proc: subprocess.Popen[str] | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        end = self.finished_at or time.time()
        return {
            "job_id": self.job_id,
            "command": " ".join(self.command),
            "out": self.out_rel,
            "sensor": self.sensor,
            "clips": self.clips,
            "duration": self.duration,
            "backend": self.backend,
            "status": self.status,
            "returncode": self.returncode,
            "elapsed_s": round(end - self.started_at, 1),
            "logs": list(self.logs),
        }


def _choose_python_exe(backend: str, python_exe: str | None) -> str:
    chosen = (python_exe or "").strip()
    if not chosen:
        if backend == "isaac":
            return detect_isaac_python() or sys.executable
        return sys.executable
    if not Path(chosen).exists() and shutil.which(chosen) is None:
        raise ValueError(f"Python executable not found: {chosen}")
    return chosen


def buckets_for_tier(sensor: str) -> list[tuple[float, float]]:
    """Return active `(lo, hi)` meter buckets for `'tier1'` or `'tier2'`."""
    from app.datagen.config import RANGE_BUCKETS_M, DatagenConfig

    cfg = DatagenConfig(sensor_tier=sensor)
    lo, hi = cfg.tier1_range_m if sensor == "tier1" else cfg.tier2_range_m
    matched = [b for b in RANGE_BUCKETS_M if b[0] >= lo - 1e-6 and b[1] <= hi + 1e-6]
    return matched if matched else list(RANGE_BUCKETS_M)


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return round(total / (1024.0 * 1024.0), 2)


def _eval_run_clip_dirs(run_dir: Path) -> list[Path]:
    if not run_dir.is_dir():
        return []
    return [
        p
        for p in sorted(run_dir.iterdir())
        if p.is_dir() and not p.name.startswith(".") and (p.name in ("tier1", "tier2") or p.name.startswith("clip_"))
    ]


def _has_eval_clips(run_dir: Path) -> bool:
    for sub in _eval_run_clip_dirs(run_dir):
        if any(sub.iterdir()):
            return True
    return False


class DatagenJobManager:
    """Runs `python -m app.datagen.generate ...` jobs asynchronously and keeps tail logs for polling."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, DatagenJob] = {}

    def start(
        self,
        *,
        sensor: str = "tier2",
        clips: int = 2,
        duration: float = 5.0,
        backend: str = "auto",
        out_rel: str = "app/temp",
        seed: int = 0,
        ir_filters: bool = False,
        track_ptz: bool = False,
        python_exe: str | None = None,
    ) -> DatagenJob:
        if sensor not in ("tier1", "tier2"):
            raise ValueError("sensor must be 'tier1' or 'tier2'")
        if backend not in ("auto", "isaac", "synthetic"):
            raise ValueError("backend must be 'auto', 'isaac', or 'synthetic'")
        if clips < 1 or clips > 5000:
            raise ValueError("clips must be between 1 and 5000")
        if duration <= 0.0 or duration > 60.0:
            raise ValueError("duration must be in (0, 60] seconds")

        out_path = resolve_workspace_path(out_rel, allow_missing=True)
        out_path.mkdir(parents=True, exist_ok=True)
        norm_out = to_rel_posix(out_path)

        chosen_py = _choose_python_exe(backend, python_exe)

        cmd = [
            chosen_py,
            "-u",
            "-m",
            "app.datagen.generate",
            "--sensor",
            sensor,
            "--clips",
            str(clips),
            "--duration",
            str(duration),
            "--backend",
            backend,
            "--out",
            norm_out,
            "--seed",
            str(seed),
            "--headless",
        ]
        if ir_filters:
            cmd.append("--ir-filters")
        if track_ptz:
            cmd.append("--track-ptz")

        job_id = uuid.uuid4().hex[:10]
        job = DatagenJob(
            job_id=job_id,
            command=cmd,
            out_rel=norm_out,
            sensor=sensor,
            clips=clips,
            duration=duration,
            backend=backend,
        )
        with self._lock:
            self._jobs[job_id] = job

        thread = threading.Thread(target=self._run_job, args=(job,), daemon=True)
        thread.start()
        return job

    def _run_job(self, job: DatagenJob) -> None:
        try:
            proc = subprocess.Popen(
                job.command,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            job._proc = proc
            assert proc.stdout is not None
            for line in proc.stdout:
                job.logs.append(line.rstrip("\r\n"))
            rc = proc.wait()
            job.returncode = rc
            if job.status != "cancelled":
                job.status = "done" if rc == 0 else "error"
        except Exception as exc:
            job.logs.append(f"[server] failed to run datagen: {exc}")
            job.status = "error"
            job.returncode = -1
        finally:
            job.finished_at = time.time()
            job._proc = None

    def get(self, job_id: str) -> DatagenJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: -j.started_at)
        return [j.to_dict() for j in jobs[:20]]

    def cancel(self, job_id: str) -> DatagenJob:
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job._proc is not None and job.status == "running":
            job.status = "cancelled"
            job.logs.append("[server] job cancelled by user")
            job._proc.terminate()
        return job


# ----------------------------------------------------------------------------------------------------------
# Eval-by-bucket manager: generate N fresh clips/bucket -> evaluate -> allow safe clip removal
# ----------------------------------------------------------------------------------------------------------
_EVAL_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass
class EvalBucketJob:
    eval_id: str
    out_rel: str
    sensor: str
    clips_per_bucket: int
    total_clips: int
    duration: float
    backend: str
    policy_mode: str
    weights_rel: str
    identifier_rel: str | None
    conf_thresh: float
    diff_thresh: int
    iou_thresh: float
    pass_frac: float
    seed: int
    status: str = "running"  # "running" | "done" | "error" | "cancelled"
    stage: str = "generating"  # "generating" | "evaluating" | "done" | "error" | "cancelled"
    eval_done: int = 0
    eval_total: int = 0
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    error: str | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=300))
    report: dict[str, Any] | None = None
    _proc: subprocess.Popen[str] | None = field(default=None, repr=False)
    _cancelled: bool = field(default=False, repr=False)

    def to_dict(self, *, include_report: bool = True) -> dict[str, Any]:
        run_dir = REPO_ROOT / self.out_rel
        end = self.finished_at or time.time()
        payload: dict[str, Any] = {
            "eval_id": self.eval_id,
            "out": self.out_rel,
            "sensor": self.sensor,
            "clips_per_bucket": self.clips_per_bucket,
            "total_clips": self.total_clips,
            "duration": self.duration,
            "backend": self.backend,
            "policy_mode": self.policy_mode,
            "weights": self.weights_rel,
            "identifier": self.identifier_rel,
            "conf_thresh": self.conf_thresh,
            "diff_thresh": self.diff_thresh,
            "iou_thresh": self.iou_thresh,
            "pass_frac": self.pass_frac,
            "seed": self.seed,
            "status": self.status,
            "stage": self.stage,
            "eval_done": self.eval_done,
            "eval_total": self.eval_total,
            "elapsed_s": round(end - self.started_at, 1),
            "error": self.error,
            "clips_exist": _has_eval_clips(run_dir),
            "disk_mb": _dir_size_mb(run_dir),
            "overall": self.report.get("overall") if isinstance(self.report, dict) else None,
            "logs": list(self.logs),
        }
        if include_report:
            payload["report"] = self.report
        return payload


class EvalBucketJobManager:
    """Generates fresh per-bucket clips, evaluates policy vs Truth, and lets the user remove clips."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, EvalBucketJob] = {}

    def _eval_root(self) -> Path:
        return (REPO_ROOT / EVAL_RUNS_ROOT).resolve()

    def _validated_run_dir(self, eval_id: str) -> Path:
        if not _EVAL_ID_RE.fullmatch(eval_id or ""):
            raise ValueError(f"invalid eval_id: {eval_id!r}")
        root = self._eval_root()
        run_dir = (root / eval_id).resolve()
        if run_dir.parent != root:
            raise ValueError(f"eval_id escapes eval root: {eval_id!r}")
        return run_dir

    def start(
        self,
        *,
        sensor: str = "tier2",
        clips_per_bucket: int = 5,
        duration: float = 5.0,
        backend: str = "isaac",
        policy_mode: str = "pipeline",
        weights_rel: str = "",
        identifier_rel: str | None = None,
        conf_thresh: float = 0.10,
        diff_thresh: int = 18,
        iou_thresh: float = 0.25,
        pass_frac: float = 0.75,
        seed: int | None = None,
        ir_filters: bool = False,
        track_ptz: bool = False,
        python_exe: str | None = None,
    ) -> EvalBucketJob:
        if sensor not in ("tier1", "tier2", "both"):
            raise ValueError("sensor must be 'tier1', 'tier2', or 'both'")
        if clips_per_bucket < 1 or clips_per_bucket > 50:
            raise ValueError("clips_per_bucket must be between 1 and 50")
        if duration <= 0.0 or duration > 60.0:
            raise ValueError("duration must be in (0, 60] seconds")
        if backend not in ("auto", "isaac", "synthetic"):
            raise ValueError("backend must be 'auto', 'isaac', or 'synthetic'")
        if policy_mode not in ("pipeline", "yolo"):
            raise ValueError("policy_mode must be 'pipeline' or 'yolo'")
        if not (0.0 < pass_frac <= 1.0):
            raise ValueError("pass_frac must be in (0, 1]")
        if not weights_rel:
            raise ValueError("weights (.pt) is required for evaluation")

        resolve_workspace_path(weights_rel)
        _resolve_identifier_arg(identifier_rel)
        chosen_py = _choose_python_exe(backend, python_exe)

        tiers = ["tier1", "tier2"] if sensor == "both" else [sensor]
        tier_counts = [(t, clips_per_bucket * len(buckets_for_tier(t))) for t in tiers]
        total_clips = sum(cnt for _, cnt in tier_counts)
        eff_seed = int(seed) if seed is not None else int(time.time() * 1000) % 1_000_000

        eval_id = f"eval_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        run_dir = self._validated_run_dir(eval_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        out_rel = to_rel_posix(run_dir)

        job = EvalBucketJob(
            eval_id=eval_id,
            out_rel=out_rel,
            sensor=sensor,
            clips_per_bucket=int(clips_per_bucket),
            total_clips=int(total_clips),
            duration=float(duration),
            backend=backend,
            policy_mode=policy_mode,
            weights_rel=weights_rel,
            identifier_rel=identifier_rel or None,
            conf_thresh=float(conf_thresh),
            diff_thresh=int(diff_thresh),
            iou_thresh=float(iou_thresh),
            pass_frac=float(pass_frac),
            seed=eff_seed,
            eval_total=int(total_clips),
        )
        with self._lock:
            self._jobs[eval_id] = job

        thread = threading.Thread(
            target=self._run_job,
            args=(job, tier_counts, chosen_py, bool(ir_filters), bool(track_ptz)),
            daemon=True,
        )
        thread.start()
        return job

    def _run_job(
        self,
        job: EvalBucketJob,
        tier_counts: list[tuple[str, int]],
        chosen_py: str,
        ir_filters: bool,
        track_ptz: bool,
    ) -> None:
        run_dir = REPO_ROOT / job.out_rel
        try:
            clip_roots: list[Path] = []
            for tier_idx, (tier, n_clips) in enumerate(tier_counts):
                if job._cancelled:
                    return
                tier_out_rel = f"{job.out_rel}/{tier}"
                tier_out_dir = run_dir / tier
                tier_out_dir.mkdir(parents=True, exist_ok=True)
                clip_roots.append(tier_out_dir)

                cmd = [
                    chosen_py,
                    "-u",
                    "-m",
                    "app.datagen.generate",
                    "--sensor",
                    tier,
                    "--clips",
                    str(n_clips),
                    "--duration",
                    str(job.duration),
                    "--backend",
                    job.backend,
                    "--out",
                    tier_out_rel,
                    "--seed",
                    str(job.seed + tier_idx * 1000),
                    "--headless",
                ]
                if ir_filters:
                    cmd.append("--ir-filters")
                if track_ptz:
                    cmd.append("--track-ptz")

                job.logs.append(f"[eval] generating {n_clips} {tier} clips ({job.clips_per_bucket}/bucket)...")
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                job._proc = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    job.logs.append(line.rstrip("\r\n"))
                rc = proc.wait()
                job._proc = None
                if job._cancelled:
                    job.status = "cancelled"
                    job.stage = "cancelled"
                    return
                if rc != 0:
                    job.status = "error"
                    job.stage = "error"
                    job.error = f"datagen exited with code {rc}"
                    return

            if job._cancelled:
                job.status = "cancelled"
                job.stage = "cancelled"
                return

            job.stage = "evaluating"
            job.logs.append(f"[eval] running {job.policy_mode} evaluation across {job.total_clips} clips...")

            from app.vision.detector import load_run_config
            from app.vision.eval_buckets import evaluate_clips_by_bucket

            weights_path = resolve_workspace_path(job.weights_rel)
            use_id, id_path = _resolve_identifier_arg(job.identifier_rel)
            eff_cfg = replace(
                load_run_config(weights_path),
                yolo_conf_low=float(job.conf_thresh),
                motion_diff_thresh=int(job.diff_thresh),
                iou_thresh=float(job.iou_thresh),
                clip_pass_frame_frac=float(job.pass_frac),
            )

            def _on_progress(done: int, total: int, res: Any) -> None:
                job.eval_done = done
                job.eval_total = total
                tag = "PASS" if res.passed else "FAIL"
                job.logs.append(
                    f"[eval {done}/{total}] {tag} {res.clip_name} ({res.bucket_label}) "
                    f"acc={res.frame_acc * 100:.1f}% fp/m={res.fp_per_min:.1f}"
                )

            report = evaluate_clips_by_bucket(
                clip_roots,
                weights_path=weights_path,
                identifier_path=id_path,
                split="all",
                policy_mode=job.policy_mode,
                use_identifier=use_id,
                cfg=eff_cfg,
                out_json=run_dir / "eval_report.json",
                log_mlflow=False,
                on_progress=_on_progress,
            )
            job.report = report
            job.stage = "done"
            job.status = "done"

            meta_payload = job.to_dict(include_report=False)
            meta_payload["finished_at"] = time.time()
            (run_dir / "eval_meta.json").write_text(
                json.dumps(meta_payload, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception as exc:
            job.logs.append(f"[eval] error: {exc}")
            job.error = str(exc)
            if not job._cancelled:
                job.status = "error"
                job.stage = "error"
        finally:
            job.finished_at = time.time()
            job._proc = None

    def _load_disk_run(self, run_dir: Path, *, include_report: bool = True) -> dict[str, Any] | None:
        meta_path = run_dir / "eval_meta.json"
        report_path = run_dir / "eval_report.json"
        if not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        meta["clips_exist"] = _has_eval_clips(run_dir)
        meta["disk_mb"] = _dir_size_mb(run_dir)
        if include_report and report_path.is_file():
            try:
                meta["report"] = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta["report"] = None
        return meta

    def get(self, eval_id: str) -> dict[str, Any] | None:
        run_dir = self._validated_run_dir(eval_id)
        with self._lock:
            job = self._jobs.get(eval_id)
        if job is not None:
            return job.to_dict(include_report=True)
        return self._load_disk_run(run_dir, include_report=True)

    def list_runs(self) -> list[dict[str, Any]]:
        by_id: dict[str, dict[str, Any]] = {}
        eval_root = self._eval_root()
        if eval_root.is_dir():
            for d in eval_root.iterdir():
                if not d.is_dir() or not _EVAL_ID_RE.fullmatch(d.name):
                    continue
                loaded = self._load_disk_run(d, include_report=False)
                if loaded is not None:
                    by_id[d.name] = loaded
        with self._lock:
            for eid, job in self._jobs.items():
                by_id[eid] = job.to_dict(include_report=False)
        runs = sorted(by_id.values(), key=lambda r: r.get("eval_id", ""), reverse=True)
        return runs[:30]

    def cancel(self, eval_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(eval_id)
        if job is None:
            raise KeyError(eval_id)
        job._cancelled = True
        job.status = "cancelled"
        job.stage = "cancelled"
        job.logs.append("[eval] cancelled by user")
        if job._proc is not None:
            job._proc.terminate()
        return job.to_dict(include_report=True)

    def delete_eval_clips(self, eval_id: str, *, delete_run: bool = False) -> dict[str, Any]:
        run_dir = self._validated_run_dir(eval_id)
        with self._lock:
            job = self._jobs.get(eval_id)
            if job is not None and job.status == "running":
                raise ValueError("cannot remove clips while evaluation is running")

        if not run_dir.exists() and job is None:
            raise FileNotFoundError(f"unknown eval run: {eval_id}")

        before_mb = _dir_size_mb(run_dir)
        if delete_run:
            if run_dir.exists():
                shutil.rmtree(run_dir)
            with self._lock:
                self._jobs.pop(eval_id, None)
            return {
                "eval_id": eval_id,
                "deleted_run": True,
                "clips_exist": False,
                "freed_mb": before_mb,
            }

        for clip_root in _eval_run_clip_dirs(run_dir):
            shutil.rmtree(clip_root, ignore_errors=False)

        meta_path = run_dir / "eval_meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta["clips_deleted"] = True
                meta["clips_exist"] = False
                meta["disk_mb"] = _dir_size_mb(run_dir)
                meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            except (OSError, ValueError):
                pass

        after_mb = _dir_size_mb(run_dir)
        return {
            "eval_id": eval_id,
            "deleted_run": False,
            "clips_exist": False,
            "freed_mb": round(max(before_mb - after_mb, 0.0), 2),
        }
