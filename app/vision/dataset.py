"""
Clip-to-YOLO-1024 IR dataset exporter with timestamp-normalized temporal stacking.

Reads `ir.mp4`, `labels/` (or `labels.npz`), and `metadata.json` from `app/datagen` clip
directories, packs `[I_{t-2dt}, I_{t-dt}, I_t]` (or `ir_diff`/`ir_single`) into 1024x1024 PNGs,
and splits strictly by `sector_id` so frames from the same terrain sector never leak across
`train`, `val`, and `test`.

Usage:
    uv run python -m app.vision.dataset --clips app/clips/tier2_1k_v1 --out app/temp/yolo_ir_ds
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from app.vision.bbox_drawer import load_truth_boxes
from app.vision.config import (
    VALID_INPUT_MODES,
    VISION_CLASS_NAMES,
    VisionConfig,
    build_ir_3ch_frame,
    invert_ir_frame,
)

SPLITS: tuple[str, ...] = ("train", "val", "test")


@dataclass(frozen=True)
class DatasetExportSummary:
    """Summary returned by `export_yolo_dataset()`."""

    out_dir: Path
    data_yaml: Path
    manifest_path: Path
    clips_found: int
    clips_exported: int
    clips_skipped_range: int
    clips_skipped_invalid: int
    images_by_split: dict[str, int]
    boxes_by_class: dict[str, int]
    clips_by_bucket: dict[str, int]
    clips_by_tier: dict[str, int]


def discover_ir_clips(clip_roots: Sequence[str | Path], *, max_depth: int = 3) -> list[Path]:
    """Recursively find clip directories containing `ir.mp4`, deduplicated and sorted."""
    found: dict[Path, None] = {}

    def _walk(cur: Path, depth: int) -> None:
        if (cur / "ir.mp4").is_file():
            found[cur.resolve()] = None
            return
        if depth >= max_depth:
            return
        try:
            entries = sorted(cur.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.is_dir() and not entry.name.startswith("."):
                _walk(entry, depth + 1)

    for root in clip_roots:
        p = Path(root)
        if p.is_dir():
            _walk(p, 0)

    return sorted(found.keys())


def _read_metadata(clip_dir: Path) -> dict[str, Any]:
    meta_path = clip_dir / "metadata.json"
    if not meta_path.exists():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _deterministic_split(group_key: str) -> str:
    digest = hashlib.md5(group_key.encode("utf-8")).digest()
    slot = int.from_bytes(digest[:4], "little") % 20
    if slot < 14:
        return "train"
    if slot < 17:
        return "val"
    return "test"


def _assign_clip_splits(
    clip_metas: list[tuple[Path, dict[str, Any]]],
    *,
    ensure_val: bool = True,
) -> dict[Path, str]:
    """Group clips by terrain `sector_id` (falling back to clip name) and assign `train`/`val`/`test`."""
    groups: dict[str, list[Path]] = {}
    group_split: dict[str, str] = {}

    for clip_dir, meta in clip_metas:
        if "sector_id" in meta and meta["sector_id"] is not None:
            gkey = f"sector:{meta['sector_id']}"
        else:
            gkey = f"clip:{clip_dir.name}"
        groups.setdefault(gkey, []).append(clip_dir)

        if gkey not in group_split:
            raw_split = meta.get("split")
            if raw_split in SPLITS:
                group_split[gkey] = str(raw_split)
            else:
                group_split[gkey] = _deterministic_split(gkey)

    # Ensure Ultralytics always has >= 1 validation clip on small pilot datasets when >= 2 groups exist.
    if ensure_val and len(groups) >= 2 and "val" not in group_split.values():
        train_groups = sorted(k for k, sp in group_split.items() if sp == "train")
        test_groups = sorted(k for k, sp in group_split.items() if sp == "test")
        if len(train_groups) > 1:
            group_split[train_groups[-1]] = "val"
        elif test_groups:
            group_split[test_groups[-1]] = "val"
        elif train_groups:
            group_split[train_groups[-1]] = "val"

    assignments: dict[Path, str] = {}
    for gkey, dirs in groups.items():
        sp = group_split[gkey]
        for d in dirs:
            assignments[d] = sp
    return assignments


def _bucket_label(meta: dict[str, Any]) -> str:
    bm = meta.get("bucket_m")
    if isinstance(bm, list) and len(bm) == 2:
        return f"{int(bm[0])}-{int(bm[1])}m"
    return "unknown"


def _write_data_yaml(out_dir: Path) -> Path:
    """Write Ultralytics `data.yaml` without requiring PyYAML."""
    yaml_path = out_dir / "data.yaml"
    lines = [
        f"path: {out_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(VISION_CLASS_NAMES)}",
        "names:",
    ]
    for cid in sorted(VISION_CLASS_NAMES):
        lines.append(f"  {cid}: {VISION_CLASS_NAMES[cid]}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def export_yolo_dataset(
    clip_roots: Sequence[str | Path],
    out_dir: str | Path,
    *,
    cfg: VisionConfig = VisionConfig(),
    ensure_val: bool = True,
    max_clips: int | None = None,
    invert_augment: bool = False,
    invert_splits: tuple[str, ...] = ("train",),
) -> DatasetExportSummary:
    """Export timestamp-stacked 1024x1024 IR PNGs + YOLO labels + `data.yaml` + `dataset_manifest.json`."""
    all_clips = discover_ir_clips(clip_roots)
    out_path = Path(out_dir)
    for sp in SPLITS:
        (out_path / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_path / "labels" / sp).mkdir(parents=True, exist_ok=True)

    kept_metas: list[tuple[Path, dict[str, Any]]] = []
    clips_skipped_range = 0
    clips_skipped_invalid = 0

    for clip_dir in all_clips:
        meta = _read_metadata(clip_dir)
        bm = meta.get("bucket_m")
        if isinstance(bm, list) and len(bm) == 2 and float(bm[1]) > cfg.max_range_m + 1e-6:
            clips_skipped_range += 1
            continue
        kept_metas.append((clip_dir, meta))
        if max_clips is not None and max_clips > 0 and len(kept_metas) >= max_clips:
            break

    split_map = _assign_clip_splits(kept_metas, ensure_val=ensure_val)

    images_by_split: Counter[str] = Counter({sp: 0 for sp in SPLITS})
    boxes_by_class: Counter[str] = Counter()
    clips_by_bucket: Counter[str] = Counter()
    clips_by_tier: Counter[str] = Counter()
    samples: list[dict[str, Any]] = []
    clips_exported = 0

    for clip_dir, meta in kept_metas:
        video_path = clip_dir / "ir.mp4"
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            clips_skipped_invalid += 1
            continue

        try:
            fps = float(meta.get("fps") or cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 0.0:
                fps = 30.0
            lag = cfg.lag_frames(fps)
            stride = cfg.stride_frames(fps)
            ring: deque[np.ndarray] = deque(maxlen=2 * lag + 1)

            truth_by_frame = load_truth_boxes(clip_dir, video_name="ir.mp4")
            split = split_map[clip_dir]
            bucket_str = _bucket_label(meta)
            tier_str = str(meta.get("sensor_tier", "unknown"))
            bg_mode = str(meta.get("bg_mode", "unknown"))
            sector_id = meta.get("sector_id")

            exported_this_clip = 0
            first_frame: np.ndarray | None = None
            frame_idx = 0

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx == 0:
                    first_frame = frame
                ring.append(frame)

                if frame_idx >= 2 * lag and (frame_idx - 2 * lag) % stride == 0:
                    cur_f = ring[-1]
                    prev1_f = ring[-1 - lag]
                    prev2_f = ring[0]
                    exported_this_clip += _write_sample(
                        out_path=out_path,
                        split=split,
                        clip_dir=clip_dir,
                        frame_idx=frame_idx,
                        fps=fps,
                        lag=lag,
                        cfg=cfg,
                        cur_f=cur_f,
                        prev1_f=prev1_f,
                        prev2_f=prev2_f,
                        truth_boxes=truth_by_frame.get(frame_idx, ()),
                        bucket_m=meta.get("bucket_m"),
                        tier=tier_str,
                        bg_mode=bg_mode,
                        sector_id=sector_id,
                        images_by_split=images_by_split,
                        boxes_by_class=boxes_by_class,
                        samples=samples,
                        invert_augment=invert_augment,
                        invert_splits=invert_splits,
                    )
                frame_idx += 1

            # Fallback for ultra-short clips (<= 2 * lag frames) so valid short fixtures still export.
            if exported_this_clip == 0 and first_frame is not None:
                exported_this_clip += _write_sample(
                    out_path=out_path,
                    split=split,
                    clip_dir=clip_dir,
                    frame_idx=0,
                    fps=fps,
                    lag=lag,
                    cfg=cfg,
                    cur_f=first_frame,
                    prev1_f=None,
                    prev2_f=None,
                    truth_boxes=truth_by_frame.get(0, ()),
                    bucket_m=meta.get("bucket_m"),
                    tier=tier_str,
                    bg_mode=bg_mode,
                    sector_id=sector_id,
                    images_by_split=images_by_split,
                    boxes_by_class=boxes_by_class,
                    samples=samples,
                    invert_augment=invert_augment,
                    invert_splits=invert_splits,
                )

            if exported_this_clip > 0:
                clips_exported += 1
                clips_by_bucket[bucket_str] += 1
                clips_by_tier[tier_str] += 1
            else:
                clips_skipped_invalid += 1
        finally:
            cap.release()

    data_yaml = _write_data_yaml(out_path)
    manifest_path = out_path / "dataset_manifest.json"
    summary = DatasetExportSummary(
        out_dir=out_path,
        data_yaml=data_yaml,
        manifest_path=manifest_path,
        clips_found=len(all_clips),
        clips_exported=clips_exported,
        clips_skipped_range=clips_skipped_range,
        clips_skipped_invalid=clips_skipped_invalid,
        images_by_split={sp: int(images_by_split[sp]) for sp in SPLITS},
        boxes_by_class=dict(sorted(boxes_by_class.items())),
        clips_by_bucket=dict(sorted(clips_by_bucket.items())),
        clips_by_tier=dict(sorted(clips_by_tier.items())),
    )

    manifest = {
        "config": asdict(cfg),
        "stats": {
            "clips_found": summary.clips_found,
            "clips_exported": summary.clips_exported,
            "clips_skipped_range": summary.clips_skipped_range,
            "clips_skipped_invalid": summary.clips_skipped_invalid,
            "images_by_split": summary.images_by_split,
            "boxes_by_class": summary.boxes_by_class,
            "clips_by_bucket": summary.clips_by_bucket,
            "clips_by_tier": summary.clips_by_tier,
        },
        "samples": samples,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return summary


def _write_sample(
    *,
    out_path: Path,
    split: str,
    clip_dir: Path,
    frame_idx: int,
    fps: float,
    lag: int,
    cfg: VisionConfig,
    cur_f: np.ndarray,
    prev1_f: np.ndarray | None,
    prev2_f: np.ndarray | None,
    truth_boxes: Sequence[Any],
    bucket_m: Any,
    tier: str,
    bg_mode: str,
    sector_id: Any,
    images_by_split: Counter[str],
    boxes_by_class: Counter[str],
    samples: list[dict[str, Any]],
    invert_augment: bool = False,
    invert_splits: tuple[str, ...] = ("train",),
) -> int:
    img_1024 = build_ir_3ch_frame(
        cur_f,
        prev1_f,
        prev2_f,
        mode=cfg.input_mode,
        img_size=cfg.img_size,
    )
    stem = f"{clip_dir.name}_f{frame_idx:04d}"

    active = set(cfg.active_class_ids)
    label_lines: list[str] = []
    class_counts_this_frame: list[str] = []
    for b in truth_boxes:
        if b.class_id is None or int(b.class_id) not in active:
            continue
        cid = int(b.class_id)
        label_lines.append(f"{cid} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}\n")
        class_counts_this_frame.append(VISION_CLASS_NAMES[cid])
    label_text = "".join(label_lines)

    variants: list[tuple[str, np.ndarray, bool]] = [(stem, img_1024, False)]
    if invert_augment and split in invert_splits:
        variants.append((f"{stem}_inv", invert_ir_frame(img_1024, mode=cfg.input_mode), True))

    for v_stem, v_img, is_inv in variants:
        img_path = out_path / "images" / split / f"{v_stem}.png"
        lbl_path = out_path / "labels" / split / f"{v_stem}.txt"
        cv2.imwrite(str(img_path), v_img)
        lbl_path.write_text(label_text, encoding="ascii", newline="\n")
        images_by_split[split] += 1
        for cname in class_counts_this_frame:
            boxes_by_class[cname] += 1
        samples.append(
            {
                "stem": v_stem,
                "split": split,
                "clip_name": clip_dir.name,
                "sensor_tier": tier,
                "bucket_m": bucket_m,
                "bg_mode": bg_mode,
                "sector_id": sector_id,
                "frame_idx": frame_idx,
                "timestamp_s": round(frame_idx / fps, 4),
                "fps": fps,
                "lag_frames": lag,
                "n_boxes": len(label_lines),
                "inverted": is_inv,
            }
        )
    return 1


def invert_existing_dataset(
    dataset_dir: str | Path,
    *,
    splits: Sequence[str] = ("train",),
    input_mode: str | None = None,
) -> dict[str, int]:
    """Double an already-exported YOLO dataset by creating White-Hot <-> Black-Hot `_inv` copies.

    Idempotent: skips images whose stem already ends with `_inv` or whose `_inv.png` already exists.
    """
    root = Path(dataset_dir)
    manifest_path = root / "dataset_manifest.json"
    manifest: dict[str, Any] | None = None
    eff_mode = input_mode

    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if eff_mode is None:
                eff_mode = (manifest.get("config") or {}).get("input_mode")
        except (OSError, ValueError):
            manifest = None

    if eff_mode is None:
        eff_mode = "ir_triplet"
    if eff_mode not in VALID_INPUT_MODES:
        raise ValueError(f"unknown input_mode {eff_mode!r}; expected one of {VALID_INPUT_MODES}")

    created: dict[str, int] = {}
    for sp in splits:
        img_dir = root / "images" / sp
        lbl_dir = root / "labels" / sp
        if not img_dir.is_dir():
            created[sp] = 0
            continue
        lbl_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for png in sorted(img_dir.glob("*.png")):
            if png.stem.endswith("_inv"):
                continue
            inv_png = img_dir / f"{png.stem}_inv.png"
            if inv_png.exists():
                continue
            arr = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
            if arr is None:
                continue
            cv2.imwrite(str(inv_png), invert_ir_frame(arr, mode=eff_mode))
            src_lbl = lbl_dir / f"{png.stem}.txt"
            inv_lbl = lbl_dir / f"{png.stem}_inv.txt"
            if src_lbl.exists():
                inv_lbl.write_text(src_lbl.read_text(encoding="ascii"), encoding="ascii", newline="\n")
            else:
                inv_lbl.write_text("", encoding="ascii", newline="\n")
            count += 1
        created[sp] = count

    if manifest is not None:
        stats = manifest.setdefault("stats", {})
        by_split = stats.setdefault("images_by_split", {})
        for sp in SPLITS:
            sp_dir = root / "images" / sp
            if sp_dir.is_dir():
                by_split[sp] = len(list(sp_dir.glob("*.png")))
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return created


def main() -> int:
    parser = argparse.ArgumentParser(description="Export datagen IR clips into a YOLO-1024 temporal dataset.")
    parser.add_argument("--clips", nargs="+", default=None, help="One or more clip root directories")
    parser.add_argument("--out", default=None, help="Output YOLO dataset directory")
    parser.add_argument("--mode", default="ir_triplet", choices=VALID_INPUT_MODES)
    parser.add_argument("--temporal-dt", type=float, default=0.10, help="Seconds between temporal channels")
    parser.add_argument("--stride-s", type=float, default=0.33, help="Seconds between exported training frames")
    parser.add_argument("--max-range", type=float, default=3500.0, help="Skip clips above this max range (m)")
    parser.add_argument("--max-clips", type=int, default=0, help="Optional cap on exported clips (0 = all)")
    parser.add_argument("--invert", action="store_true", help="Double train split with IR polarity-inverted copies")
    parser.add_argument("--invert-all", action="store_true", help="Double train, val, and test with inverted copies")
    parser.add_argument("--invert-only", default=None, help="Invert an already-exported dataset dir in place")
    args = parser.parse_args()

    if args.invert_only:
        splits = SPLITS if args.invert_all else ("train",)
        created = invert_existing_dataset(args.invert_only, splits=splits, input_mode=None)
        print(f"[vision.dataset] inverted existing dataset {args.invert_only}: created={created}")
        return 0

    if not args.clips or not args.out:
        parser.error("--clips and --out are required unless --invert-only is set")

    cfg = VisionConfig(
        input_mode=args.mode,
        temporal_dt_s=args.temporal_dt,
        sample_stride_s=args.stride_s,
        max_range_m=args.max_range,
    )
    invert_augment = bool(args.invert or args.invert_all)
    invert_splits = SPLITS if args.invert_all else ("train",)
    summary = export_yolo_dataset(
        args.clips,
        args.out,
        cfg=cfg,
        max_clips=args.max_clips if args.max_clips > 0 else None,
        invert_augment=invert_augment,
        invert_splits=invert_splits,
    )
    print(
        f"[vision.dataset] exported {summary.clips_exported}/{summary.clips_found} clips "
        f"(skipped_range={summary.clips_skipped_range}, skipped_invalid={summary.clips_skipped_invalid}, "
        f"invert={invert_augment})"
    )
    print(f"  splits : {summary.images_by_split}")
    print(f"  classes: {summary.boxes_by_class}")
    print(f"  buckets: {summary.clips_by_bucket}")
    print(f"  yaml   : {summary.data_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
