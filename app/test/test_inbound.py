"""Tests for close-range inbound drone-toward-camera generator, verifier, forest & IR texture."""

from __future__ import annotations

import json

import numpy as np
import pytest

from app.datagen.config import DatagenConfig
from app.datagen.generate import render_inbound_verified_clip
from app.datagen.inbound import (
    format_metrics_table,
    generate_inbound_approach_trajectory,
    verify_inbound_clip,
)
from app.datagen.ir_composite import (
    SEG_GROUND,
    SEG_QUAD_ROTOR,
    SEG_SKY,
    SEG_TREE,
    SEG_TREE_TRUNK,
    SunState,
    compose_ir,
    make_ground_thermal_field,
)
from app.datagen.rig import (
    PTZState,
    SyntheticRigBackend,
    camera_optics,
    sample_inbound_forest_layout,
    sector_focal_mm,
)
from app.datagen.terrain_builder import GroundZ


def _flat_ground() -> GroundZ:
    z = np.zeros((32, 32), dtype=np.float32)
    return GroundZ(z=z, half_extent_m=5000.0)


@pytest.mark.parametrize("seed", [1, 7, 19, 42, 99, 123])
def test_inbound_trajectory_passes_all_gates(seed: int) -> None:
    cfg = DatagenConfig(sensor_tier="tier1")
    opt = camera_optics(cfg, "eo", sector_focal_mm("eo", "tier1"))
    ground = _flat_ground()
    rng = np.random.default_rng(seed)

    traj = generate_inbound_approach_trajectory(
        ground, opt, n_frames=60, dt_s=1.0 / cfg.fps, span_m=0.65, rng=rng
    )
    rep = verify_inbound_clip(
        ptz=traj.ptz,
        optics=opt,
        xyz=traj.xyz,
        body_yaw_rad=traj.yaw_rad,
        body_pitch_rad=traj.pitch_rad,
        span_m=0.65,
        dt_s=1.0 / cfg.fps,
        cam_roll_deg=0.0,
    )
    assert rep.pass_all, f"Failed checks: {rep.checks}\n{format_metrics_table(rep)}"
    assert 80.0 <= traj.r0_m <= 155.0
    assert rep.summary["range_end_m"] < rep.summary["range_start_m"]
    assert rep.summary["px_size_end"] > rep.summary["px_size_start"]
    assert rep.summary["alpha_max_deg"] <= 30.0
    assert rep.summary["bearing_rate_max_deg_s"] < 3.0
    assert rep.summary["body_yaw_err_max_deg"] < 15.0


def test_verify_inbound_rejects_sideways_flyby() -> None:
    cfg = DatagenConfig(sensor_tier="tier1")
    opt = camera_optics(cfg, "eo", sector_focal_mm("eo", "tier1"))
    ptz = PTZState(cam_xyz=(0.0, 0.0, 3.0), yaw_rad=0.0, pitch_rad=np.radians(2.0))
    t = np.linspace(0.0, 2.0, 30)
    # Pure sideways flight (alpha ~ 90 deg, range constant/increasing)
    xyz = np.column_stack([np.full_like(t, 100.0), -10.0 + 10.0 * t, np.full_like(t, 12.0)])
    yaw = np.full_like(t, np.pi / 2.0)
    pitch = np.full_like(t, np.radians(10.0))

    rep = verify_inbound_clip(
        ptz=ptz, optics=opt, xyz=xyz, body_yaw_rad=yaw, body_pitch_rad=pitch, span_m=0.6, dt_s=t[1] - t[0]
    )
    assert not rep.pass_all
    assert not rep.checks["alpha_0_to_30_deg"]
    assert not rep.checks["range_strictly_decreasing"]


def test_verify_inbound_rejects_roll_and_yaw_misalignment() -> None:
    cfg = DatagenConfig(sensor_tier="tier1")
    opt = camera_optics(cfg, "eo", sector_focal_mm("eo", "tier1"))
    ptz = PTZState(cam_xyz=(0.0, 0.0, 3.0), yaw_rad=0.0, pitch_rad=np.radians(3.0))
    t = np.linspace(0.0, 3.0, 45)
    # Clean inbound straight along -X
    xyz = np.column_stack([120.0 - 6.0 * t, np.zeros_like(t), np.full_like(t, 10.0)])
    bad_yaw = np.full_like(t, np.pi + np.radians(35.0))  # 35 deg yaw error (> 15 deg)
    pitch = np.full_like(t, np.radians(10.0))

    rep = verify_inbound_clip(
        ptz=ptz,
        optics=opt,
        xyz=xyz,
        body_yaw_rad=bad_yaw,
        body_pitch_rad=pitch,
        span_m=0.6,
        dt_s=t[1] - t[0],
        cam_roll_deg=4.0,
    )
    assert not rep.pass_all
    assert not rep.checks["camera_roll_zero"]
    assert not rep.checks["body_yaw_err_lt_15_deg"]


def test_inbound_forest_layout_constraints() -> None:
    ground = _flat_ground()
    ptz = PTZState(cam_xyz=(0.0, 0.0, 3.0), yaw_rad=0.0, pitch_rad=np.radians(2.0))
    drone_xyz = np.array([120.0, 2.0, 14.0])
    rng = np.random.default_rng(11)

    layout = sample_inbound_forest_layout(ground, ptz, drone_xyz, rng=rng)
    n_trees = len(layout.positions_xyz)
    assert 20 <= n_trees <= 60

    heights = layout.scales_xyz[:, 2]
    assert float(heights.min()) >= 5.0
    assert float(heights.max()) <= 15.0

    # Trunks touch ground at exact terrain height (root origin = tree base) with uniform root scale only
    gnd_z = np.asarray(ground.at(layout.positions_xyz[:, 0], layout.positions_xyz[:, 1]))
    np.testing.assert_allclose(layout.positions_xyz[:, 2], gnd_z, atol=1e-4)
    np.testing.assert_allclose(layout.scales_xyz[:, 0], layout.scales_xyz[:, 2], atol=1e-5)
    np.testing.assert_allclose(layout.scales_xyz[:, 1], layout.scales_xyz[:, 2], atol=1e-5)

    # Depths along camera forward axis in [20, 200] m
    fwd = np.array([np.cos(ptz.yaw_rad), np.sin(ptz.yaw_rad)])
    dx = layout.positions_xyz[:, 0] - ptz.cam_xyz[0]
    dy = layout.positions_xyz[:, 1] - ptz.cam_xyz[1]
    depths = dx * fwd[0] + dy * fwd[1]
    assert float(depths.min()) >= 19.5
    assert float(depths.max()) <= 205.0


def test_ir_canopy_noise_trunk_warmth_and_ground_texture() -> None:
    h, w = 128, 128
    seg = np.full((h, w), SEG_SKY, dtype=np.int32)
    seg[64:, :] = SEG_GROUND
    seg[30:70, 20:55] = SEG_TREE
    seg[70:95, 34:42] = SEG_TREE_TRUNK
    seg[40:48, 80:88] = SEG_QUAD_ROTOR

    depth = np.full((h, w), 100.0, dtype=np.float32)
    depth[seg == SEG_SKY] = np.inf
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = 1.0
    sun = SunState(elevation_deg=45.0, azimuth_deg=140.0, t_amb_k=296.0)
    rng = np.random.default_rng(7)
    gnd_noise = make_ground_thermal_field((h, w), rng, amp_k=3.2)

    _, temp = compose_ir(
        seg,
        normals,
        depth,
        sun=sun,
        visibility_m=15_000.0,
        netd_k=0.0,
        enable_shimmer=False,
        ground_thermal_offset_k=gnd_noise,
        canopy_noise_sigma_k=2.0,
        debug=True,
        rng=rng,
    )
    assert temp is not None
    t_sky = float(temp[seg == SEG_SKY].mean())
    t_canopy = float(temp[seg == SEG_TREE].mean())
    t_trunk = float(temp[seg == SEG_TREE_TRUNK].mean())
    t_drone = float(temp[seg == SEG_QUAD_ROTOR].mean())

    assert t_sky < t_canopy < t_trunk < t_drone
    assert float(temp[seg == SEG_TREE].std()) > 0.5, "Canopy must have per-leaf IR noise"
    assert float(temp[seg == SEG_GROUND].std()) > 0.5, "Ground must have thermal texture, not flat"


def test_render_inbound_verified_clip_end_to_end(tmp_path) -> None:
    cfg = DatagenConfig(sensor_tier="tier1")
    ground = _flat_ground()
    backend = SyntheticRigBackend(ground)
    clip_dir = tmp_path / "inbound_test"

    report, frames = render_inbound_verified_clip(
        clip_dir, cfg=cfg, ground=ground, backend=backend, duration_s=2.0, seed=42
    )
    assert report.pass_all
    assert (clip_dir / "regular_full.mp4").exists()
    assert (clip_dir / "eo_full.mp4").exists()
    assert (clip_dir / "ir.mp4").exists()
    assert not (clip_dir / "regular.mp4").exists()
    assert not (clip_dir / "eo.mp4").exists()
    assert not (clip_dir / "ir_full.mp4").exists()
    assert (clip_dir / "inbound_metrics.json").exists()
    assert (clip_dir / "inbound_metrics.csv").exists()

    expected_keys = {"rgb_000", "rgb_050", "rgb_100", "ir_000", "ir_050", "ir_100"}
    assert set(frames.keys()) == expected_keys
    for p in frames.values():
        assert p.exists() and p.stat().st_size > 0

    saved_json = json.loads((clip_dir / "inbound_metrics.json").read_text(encoding="utf-8"))
    assert saved_json["pass_all"] is True


def test_tree_verification_passes_clean_layout_and_rejects_broken(tmp_path) -> None:
    from app.datagen.tree_verify import diagnose_forest_layout, run_tree_verification

    cfg = DatagenConfig(sensor_tier="tier1")
    ground = _flat_ground()
    backend = SyntheticRigBackend(ground)
    report, render_checks, views = run_tree_verification(
        tmp_path / "tree_ver", ground=ground, backend=backend, cfg=cfg, seed=42, tree_count=25
    )
    assert report.pass_all, f"Tree verification failed: {report.checks}"
    assert report.max_air_gap_m < 0.2
    assert report.max_ground_err_m < 0.2
    assert 5.0 <= report.min_height_m and report.max_height_m <= 15.0
    assert render_checks["no_sky_between_canopy_and_trunk"] is True
    assert render_checks["shadow_under_canopy"] is True
    for k in ("side_20m", "top_down", "real_camera"):
        assert views[k].exists() and views[k].stat().st_size > 0

    # Verify non-uniform scale or floating base fails hard
    ptz = PTZState(cam_xyz=(0.0, 0.0, 3.0), yaw_rad=0.0, pitch_rad=np.radians(2.0))
    bad_layout = sample_inbound_forest_layout(ground, ptz, np.array([120.0, 0.0, 12.0]), rng=np.random.default_rng(1))
    bad_layout.positions_xyz[0, 2] += 1.5  # floating 1.5 m above terrain
    bad_layout.scales_xyz[0, 0] *= 1.4     # non-uniform scale
    bad_rep = diagnose_forest_layout(bad_layout, ground)
    assert not bad_rep.pass_all
    assert not bad_rep.checks["min_z_within_0.2m_of_terrain"]
    assert not bad_rep.checks["uniform_root_scale_only"]
