"""Unit tests for Phase 1 `app/vision`: VisionConfig, 3-ch IR temporal encoding, and dataset export."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.datagen.config import CLASS_IDS
from app.vision.config import VISION_CLASS_NAMES, VisionConfig, build_ir_3ch_frame, invert_ir_frame
from app.vision.dataset import export_yolo_dataset, invert_existing_dataset


def _make_ir_clip(
    clip_dir: Path,
    *,
    sensor_tier: str,
    fps: int,
    size_px: int,
    n_frames: int,
    bucket_m: list[float],
    sector_id: int,
    split: str,
    class_id: int = 0,
) -> Path:
    clip_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(clip_dir / "ir.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (size_px, size_px),
    )
    labels_dir = clip_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    for fi in range(n_frames):
        img = np.full((size_px, size_px, 3), 40, dtype=np.uint8)
        cx_px = min(size_px - 20, 40 + fi * 4)
        cy_px = size_px // 2
        cv2.rectangle(img, (cx_px - 5, cy_px - 5), (cx_px + 5, cy_px + 5), (240, 240, 240), -1)
        writer.write(img)
        (labels_dir / f"frame_{fi:04d}.txt").write_text(
            f"{class_id} {cx_px / size_px:.6f} {cy_px / size_px:.6f} {10 / size_px:.6f} {10 / size_px:.6f}\n",
            encoding="ascii",
        )
    writer.release()

    meta = {
        "sensor_tier": sensor_tier,
        "fps": fps,
        "n_frames": n_frames,
        "bucket_m": bucket_m,
        "class_name": VISION_CLASS_NAMES[class_id],
        "class_id": class_id,
        "bg_mode": "sky",
        "sector_id": sector_id,
        "split": split,
    }
    (clip_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return clip_dir


def test_vision_config_schema_and_temporal_lags():
    cfg = VisionConfig()
    assert cfg.img_size == 1024
    assert cfg.num_classes == 4
    assert set(VISION_CLASS_NAMES.keys()) == set(CLASS_IDS.values())
    assert VISION_CLASS_NAMES == {0: "quad", 1: "large_uav", 2: "decoy", 3: "bird"}
    assert cfg.lag_frames(60) == 6
    assert cfg.lag_frames(30) == 3
    assert cfg.stride_frames(60) == 20
    assert cfg.stride_frames(30) == 10

    with pytest.raises(ValueError, match="multiple of 32"):
        VisionConfig(img_size=1000)
    with pytest.raises(ValueError, match="IR-only"):
        VisionConfig(modality="eo")
    with pytest.raises(ValueError, match="input_mode"):
        VisionConfig(input_mode="rgb")


def test_build_ir_3ch_frame_modes_on_512_input():
    f0 = np.full((512, 512), 50, dtype=np.uint8)
    f1 = f0.copy()
    f2 = f0.copy()
    f0[100:110, 100:110] = 240
    f1[100:110, 140:150] = 240
    f2[100:110, 180:190] = 240

    trip = build_ir_3ch_frame(f2, f1, f0, mode="ir_triplet", img_size=1024)
    assert trip.shape == (1024, 1024, 3)
    assert trip.dtype == np.uint8
    # Static background is equal across all 3 channels; moving dot lights up distinct channels.
    assert np.array_equal(trip[20, 20], np.array([50, 50, 50], dtype=np.uint8))
    assert trip[210, 370, 2] > 200 and trip[210, 370, 0] < 80
    assert trip[210, 210, 0] > 200 and trip[210, 210, 2] < 80

    diff = build_ir_3ch_frame(f2, f1, f0, mode="ir_diff", img_size=1024)
    assert diff.shape == (1024, 1024, 3)
    assert np.all(diff[20, 20] == np.array([50, 0, 0], dtype=np.uint8))
    assert diff[210, 370, 1] > 150

    single = build_ir_3ch_frame(f2, f1, f0, mode="ir_single", img_size=1024)
    assert np.array_equal(single[..., 0], single[..., 1])
    assert np.array_equal(single[..., 1], single[..., 2])


def test_export_yolo_dataset_end_to_end_with_range_filter_and_sector_split(tmp_path):
    clips_root = tmp_path / "clips"
    _make_ir_clip(
        clips_root / "clip_00000_tier1_quad_sky_b300_800",
        sensor_tier="tier1",
        fps=60,
        size_px=512,
        n_frames=35,
        bucket_m=[300.0, 800.0],
        sector_id=1,
        split="train",
        class_id=0,
    )
    _make_ir_clip(
        clips_root / "clip_00001_tier2_bird_sky_b2000_3500",
        sensor_tier="tier2",
        fps=30,
        size_px=1024,
        n_frames=20,
        bucket_m=[2000.0, 3500.0],
        sector_id=2,
        split="train",
        class_id=3,
    )
    _make_ir_clip(
        clips_root / "clip_00002_tier2_quad_sky_b3500_5000",
        sensor_tier="tier2",
        fps=30,
        size_px=1024,
        n_frames=20,
        bucket_m=[3500.0, 5000.0],
        sector_id=3,
        split="val",
        class_id=0,
    )

    out_dir = tmp_path / "yolo_ir_ds"
    summary = export_yolo_dataset([clips_root], out_dir, cfg=VisionConfig(), ensure_val=True)

    assert summary.clips_found == 3
    assert summary.clips_skipped_range == 1
    assert summary.clips_exported == 2
    assert summary.images_by_split["train"] >= 1
    assert summary.images_by_split["val"] >= 1

    # Zero clip/sector overlap between train and val
    train_clips = {p.name.rsplit("_f", 1)[0] for p in (out_dir / "images" / "train").glob("*.png")}
    val_clips = {p.name.rsplit("_f", 1)[0] for p in (out_dir / "images" / "val").glob("*.png")}
    assert train_clips.isdisjoint(val_clips)

    # Every exported PNG is 1024x1024x3 uint8 and has a matching .txt label
    exported_pngs = list((out_dir / "images").rglob("*.png"))
    assert len(exported_pngs) == sum(summary.images_by_split.values())
    for png in exported_pngs:
        arr = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        assert arr is not None and arr.shape == (1024, 1024, 3) and arr.dtype == np.uint8
        lbl = out_dir / "labels" / png.parent.name / f"{png.stem}.txt"
        assert lbl.exists()

    yaml_text = (out_dir / "data.yaml").read_text(encoding="utf-8")
    assert "nc: 4" in yaml_text
    for name in ("quad", "large_uav", "decoy", "bird"):
        assert name in yaml_text

    manifest = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    lags_by_tier = {s["sensor_tier"]: s["lag_frames"] for s in manifest["samples"]}
    assert lags_by_tier["tier1"] == 6
    assert lags_by_tier["tier2"] == 3
    assert all("timestamp_s" in s for s in manifest["samples"])


def test_invert_ir_frame_preserves_diff_channels_and_flips_polarity():
    f0 = np.full((64, 64), 40, dtype=np.uint8)
    f1 = f0.copy()
    f1[10:20, 10:20] = 220

    trip = build_ir_3ch_frame(f1, f0, f0, mode="ir_triplet", img_size=64)
    inv_trip = invert_ir_frame(trip, mode="ir_triplet")
    assert np.array_equal(inv_trip, 255 - trip)

    diff = build_ir_3ch_frame(f1, f0, f0, mode="ir_diff", img_size=64)
    inv_diff = invert_ir_frame(diff, mode="ir_diff")
    assert np.array_equal(inv_diff[..., 0], 255 - diff[..., 0])
    assert np.array_equal(inv_diff[..., 1:], diff[..., 1:])


def test_export_with_invert_augment_and_invert_existing_idempotent(tmp_path):
    clips_root = tmp_path / "clips"
    _make_ir_clip(
        clips_root / "clip_00000_tier2_quad_sky_b300_800",
        sensor_tier="tier2",
        fps=30,
        size_px=256,
        n_frames=20,
        bucket_m=[300.0, 800.0],
        sector_id=1,
        split="train",
        class_id=0,
    )
    _make_ir_clip(
        clips_root / "clip_00001_tier2_bird_sky_b800_1200",
        sensor_tier="tier2",
        fps=30,
        size_px=256,
        n_frames=20,
        bucket_m=[800.0, 1200.0],
        sector_id=2,
        split="val",
        class_id=3,
    )

    ds_inline = tmp_path / "ds_inline"
    summary_inline = export_yolo_dataset(
        [clips_root], ds_inline, cfg=VisionConfig(), invert_augment=True, invert_splits=("train",)
    )
    train_pngs = sorted((ds_inline / "images" / "train").glob("*.png"))
    val_pngs = sorted((ds_inline / "images" / "val").glob("*.png"))
    assert len(train_pngs) == summary_inline.images_by_split["train"]
    assert any(p.stem.endswith("_inv") for p in train_pngs)
    assert not any(p.stem.endswith("_inv") for p in val_pngs)
    for p in train_pngs:
        assert (ds_inline / "labels" / "train" / f"{p.stem}.txt").exists()

    ds_post = tmp_path / "ds_post"
    s_base = export_yolo_dataset([clips_root], ds_post, cfg=VisionConfig(), invert_augment=False)
    base_train = s_base.images_by_split["train"]
    created = invert_existing_dataset(ds_post, splits=("train",))
    assert created["train"] == base_train
    assert len(list((ds_post / "images" / "train").glob("*.png"))) == 2 * base_train
    # Second call is idempotent (0 new files created)
    created_again = invert_existing_dataset(ds_post, splits=("train",))
    assert created_again["train"] == 0
