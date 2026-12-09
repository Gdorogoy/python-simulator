"""Tests for the fixed 5 km x 5 km x 1 km wide surveillance sector camera and dual full/cropped outputs."""

import json

import numpy as np
import pytest

from app.datagen.assets import load_catalog
from app.datagen.config import DatagenConfig
from app.datagen.generate import _plan_clip_trajectory, sample_clip_spec, stream_clip_to_disk
from app.datagen.rig import (
    SECTOR_DEPTH_M,
    SECTOR_HEIGHT_M,
    SECTOR_HFOV_DEG,
    SECTOR_WIDTH_M,
    SyntheticRigBackend,
    camera_optics,
    project_world_to_pixel,
    sector_focal_mm,
)
from app.datagen.terrain_builder import DEFAULT_NPY, GroundZ, build_ground


@pytest.fixture(scope="module")
def terrain():
    return GroundZ.load(DEFAULT_NPY) if DEFAULT_NPY.exists() else build_ground()[0]


def test_tier1_wide_sector_and_tier2_zoomed_optics():
    cfg1 = DatagenConfig(sensor_tier="tier1")
    cfg2 = DatagenConfig(sensor_tier="tier2")
    eo1 = camera_optics(cfg1, "eo", sector_focal_mm("eo", "tier1"))
    ir1 = camera_optics(cfg1, "ir", sector_focal_mm("ir", "tier1"))
    eo2 = camera_optics(cfg2, "eo", sector_focal_mm("eo", "tier2"))
    ir2 = camera_optics(cfg2, "ir", sector_focal_mm("ir", "tier2"))

    # Tier 1: wide 53.13 deg HFOV (exact 5 km wide at 5 km depth)
    assert np.degrees(eo1.fov_x_rad) == pytest.approx(SECTOR_HFOV_DEG, abs=1e-4)
    assert np.degrees(ir1.fov_x_rad) == pytest.approx(SECTOR_HFOV_DEG, abs=1e-4)
    assert 2.0 * SECTOR_DEPTH_M * np.tan(0.5 * eo1.fov_x_rad) == pytest.approx(SECTOR_WIDTH_M, rel=1e-4)

    # Tier 2: 25x more zoomed in than Tier 1 for 300-5000 m confirmation (narrow 2.29 deg HFOV)
    assert eo2.focal_mm == pytest.approx(25.0 * eo1.focal_mm, rel=1e-4)
    assert ir2.focal_mm == pytest.approx(25.0 * ir1.focal_mm, rel=1e-4)
    assert np.degrees(eo2.fov_x_rad) == pytest.approx(np.degrees(ir2.fov_x_rad), abs=1e-3)
    assert np.degrees(eo2.fov_x_rad) < 3.0


def test_fixed_sector_camera_spawns_off_center_and_respects_1000m_ceiling(terrain):
    cfg = DatagenConfig(sensor_tier="tier1")
    catalog = load_catalog()
    ir_opt = camera_optics(cfg, "ir", sector_focal_mm("ir", "tier1"))

    start_u_fracs: list[float] = []
    for i in range(15):
        spec = sample_clip_spec(i, cfg, catalog, seed=700 + i)
        ptz, xyz, _, _, _, _, _, _ = _plan_clip_trajectory(spec, cfg, terrain, ir_opt, n_frames=60)
        gnd = np.asarray(terrain.at(xyz[:, 0], xyz[:, 1]), dtype=np.float64)
        agl = xyz[:, 2] - gnd
        assert np.all(agl <= SECTOR_HEIGHT_M + 1e-3)
        proj = project_world_to_pixel(ptz, ir_opt, xyz[0])
        if proj is not None:
            start_u_fracs.append(proj[0] / ir_opt.width_px)

    # Fixed sector camera: drones appear across left/right of the wide frame, not pinned to u=0.5
    assert len(start_u_fracs) >= 12
    assert (max(start_u_fracs) - min(start_u_fracs)) > 0.35


def test_stream_clip_to_disk_writes_both_full_wide_and_cropped_outputs(terrain, tmp_path):
    cfg = DatagenConfig(sensor_tier="tier2")
    catalog = load_catalog()
    spec = sample_clip_spec(0, cfg, catalog, seed=888)
    backend = SyntheticRigBackend(terrain)

    clip_dir = tmp_path / "clip_sector"
    res = stream_clip_to_disk(clip_dir, spec=spec, cfg=cfg, ground=terrain, backend=backend, n_frames=10)

    # Only full wide RGB/EO + cropped IR tile + both YOLO label directories exist
    for fname in (
        "regular_full.mp4",
        "eo_full.mp4",
        "ir.mp4",
        "labels.npz",
        "metadata.json",
    ):
        assert (clip_dir / fname).exists(), f"missing {fname}"
    for dropped in ("regular.mp4", "eo.mp4", "ir_full.mp4"):
        assert not (clip_dir / dropped).exists(), f"should not write {dropped}"

    assert len(list((clip_dir / "labels").glob("frame_*.txt"))) == 10
    assert len(list((clip_dir / "labels_full").glob("frame_*.txt"))) == 10
    assert len(list((clip_dir / "labels_eo_full").glob("frame_*.txt"))) == 10
    assert (clip_dir / "labels_eo.npz").exists()
    assert res.in_crop_ratio >= 0.75

    meta = json.loads((clip_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["sector_box_m"] == [5000.0, 5000.0, 1000.0]
    assert meta["camera_hfov_deg"] == pytest.approx(2.29, abs=0.05)
    assert tuple(meta["bucket_m"]) == (300.0, 800.0)
    assert meta["videos"] == ["regular_full.mp4", "eo_full.mp4", "ir.mp4"]
