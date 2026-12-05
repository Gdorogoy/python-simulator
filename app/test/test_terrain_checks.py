"""Tests for Checks 2-5: 5x5 ray grid, per-frame LOS occlusion, elevation rule, and mountain ridge clearance."""

from __future__ import annotations

import numpy as np
import pytest

from app.datagen.assets import load_catalog
from app.datagen.config import DatagenConfig
from app.datagen.generate import _plan_clip_trajectory, sample_clip_spec, stream_clip_to_disk
from app.datagen.rig import (
    PTZState,
    SyntheticRigBackend,
    camera_optics,
    sample_mountain_layout,
    sector_focal_mm,
)
from app.datagen.terrain_builder import DEFAULT_NPY, GroundZ, build_ground
from app.datagen.terrain_checks import (
    export_marked_key_frames,
    verify_clip_terrain_visibility,
)


@pytest.fixture(scope="module")
def terrain() -> GroundZ:
    return GroundZ.load(DEFAULT_NPY) if DEFAULT_NPY.exists() else build_ground()[0]


def test_checks_2_to_4_reject_clip6_original_occluded_pose(terrain: GroundZ) -> None:
    """Reproduce exact original Clip 6 mountain-blocking pose and confirm Checks 2, 3, and 4 all FAIL."""
    cfg = DatagenConfig(sensor_tier="tier2")
    ir_opt = camera_optics(cfg, "ir", sector_focal_mm("ir", "tier2"))
    # Exact broken Clip 6 pose from diagnosis (peak at d=314 m rising +28.1 deg into frame)
    bad_ptz = PTZState(
        cam_xyz=(1959.1, 2327.9, 488.8),
        yaw_rad=float(np.radians(156.17)),
        pitch_rad=float(np.radians(-0.48)),
        jitter_rad=0.0,
    )
    track = np.tile(np.array([-60.1, 3295.9, 376.9], dtype=np.float64), (10, 1))
    rep = verify_clip_terrain_visibility(terrain, bad_ptz, ir_opt, track, is_mountain_mode=False)

    assert not rep.pass_all
    assert not rep.checks["ray_grid_5x5_terrain_lt_20pct"]
    assert rep.ray_grid_hit_before_target_frac > 0.20
    assert not rep.checks["target_los_unoccluded_all_frames"]
    assert rep.occluded_frames == 10
    assert not rep.checks["terrain_below_frame_bottom_edge"]
    assert rep.max_terrain_elev_deg > rep.frame_bottom_elev_deg


@pytest.mark.parametrize("clip_idx,seed", [(6, 786), (7, 917)])
def test_clip6_and_clip7_resampled_pass_all_terrain_checks(terrain: GroundZ, clip_idx: int, seed: int) -> None:
    cfg = DatagenConfig(sensor_tier="tier2")
    catalog = load_catalog()
    ir_opt = camera_optics(cfg, "ir", sector_focal_mm("ir", "tier2"))
    spec = sample_clip_spec(clip_idx, cfg, catalog, seed=seed)

    ptz, xyz, _, _, _, _, _, _ = _plan_clip_trajectory(spec, cfg, terrain, ir_opt, n_frames=150)
    rep = verify_clip_terrain_visibility(
        terrain, ptz, ir_opt, xyz, is_mountain_mode=(spec.bg_mode == "mountains")
    )
    assert rep.pass_all, f"Clip {clip_idx} failed checks: {rep}"
    assert rep.ray_grid_hit_before_target_frac <= 0.20
    assert rep.occluded_frames == 0
    if spec.bg_mode != "mountains":
        assert rep.max_terrain_elev_deg < rep.frame_bottom_elev_deg


def test_mountain_mode_keeps_target_above_ridge_and_peaks_outside_path(terrain: GroundZ) -> None:
    cfg = DatagenConfig(sensor_tier="tier2")
    catalog = load_catalog()
    ir_opt = camera_optics(cfg, "ir", sector_focal_mm("ir", "tier2"))
    quad = next(a for a in catalog.values() if a.class_name == "quad")

    spec = sample_clip_spec(2, cfg, catalog, seed=321)
    spec = type(spec)(
        **{
            **spec.__dict__,
            "class_name": "quad",
            "asset": quad,
            "bg_mode": "mountains",
            "forest_mode": "none",
            "forest_pattern": "none",
        }
    )
    ptz, xyz, _, _, _, _, rng, _ = _plan_clip_trajectory(spec, cfg, terrain, ir_opt, n_frames=90)
    m_layout = sample_mountain_layout(
        terrain, ptz, xyz[len(xyz) // 2], rng=rng, optics=ir_opt, avoid_track_xyz=xyz
    )
    rep = verify_clip_terrain_visibility(
        terrain, ptz, ir_opt, xyz, is_mountain_mode=True, mountain_layout=m_layout
    )
    assert rep.pass_all, f"Mountain clip failed Check 5: {rep}"
    assert rep.occluded_frames == 0
    assert rep.target_min_above_ridge_deg is not None and rep.target_min_above_ridge_deg > 0.15
    assert rep.mountain_peak_in_path is False


def test_stream_clip6_exports_terrain_checks_and_marked_frames(terrain: GroundZ, tmp_path) -> None:
    cfg = DatagenConfig(sensor_tier="tier2")
    catalog = load_catalog()
    spec = sample_clip_spec(6, cfg, catalog, seed=786)
    backend = SyntheticRigBackend(terrain)

    clip_dir = tmp_path / "clip_00006_fixed"
    stream_clip_to_disk(clip_dir, spec=spec, cfg=cfg, ground=terrain, backend=backend, n_frames=15)
    saved = export_marked_key_frames(
        clip_dir / "regular_full.mp4", clip_dir / "labels.npz", clip_dir / "marked_frames"
    )
    assert set(saved.keys()) == {"eo_marked_000", "eo_marked_050", "eo_marked_100"}
    for p in saved.values():
        assert p.exists() and p.stat().st_size > 0
