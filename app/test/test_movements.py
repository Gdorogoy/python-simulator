"""Tests for bounded JSON drone movement profiles (`movements.json` + `movements.py`) at 30 fps."""

import numpy as np
import pytest

from app.datagen.config import RANGE_BUCKETS_M, DatagenConfig
from app.datagen.generate import MIN_CROP_CONTAINMENT, _plan_clip_trajectory, sample_clip_spec
from app.datagen.movements import (
    VALID_MOVEMENT_TYPES,
    MovementPlan,
    eval_bounded_basis,
    evaluate_trajectory,
    load_movement_profiles,
    sample_movement_plan,
)
from app.datagen.rig import camera_optics, project_world_to_pixel
from app.datagen.terrain_builder import DEFAULT_NPY, GroundZ, build_ground


@pytest.fixture(scope="module")
def terrain():
    return GroundZ.load(DEFAULT_NPY) if DEFAULT_NPY.exists() else build_ground()[0]


def test_all_movement_basis_curves_stay_bounded():
    u = np.linspace(0.0, 1.0, 101)
    for mtype in VALID_MOVEMENT_TYPES:
        vals = eval_bounded_basis(mtype, u, k=10.0, cycles=2.0, phase_rad=0.4)
        assert np.all(np.isfinite(vals))
        if mtype == "sin":
            assert vals.min() >= -2.01 and vals.max() <= 2.01
        else:
            assert vals[0] == pytest.approx(0.0, abs=1e-9)
            assert vals[-1] == pytest.approx(1.0, abs=1e-9)
            assert vals.min() >= -1e-9 and vals.max() <= 1.0 + 1e-9


def test_bumps_in_movements_json_are_softened():
    profiles = load_movement_profiles()
    assert len(profiles) >= 11
    for prof in profiles:
        for b in prof.get("bumps", []):
            assert max(abs(x) for x in b["dz_m"]) <= 4.0, f"bump dz_m too strong in {prof['name']}"
            assert max(abs(x) for x in b["d_lat_m"]) <= 3.5, f"bump d_lat_m too strong in {prof['name']}"


@pytest.mark.parametrize("profile_idx", range(len(load_movement_profiles())))
def test_every_json_profile_evaluates_cleanly_at_30fps(terrain, profile_idx):
    profiles = load_movement_profiles()
    prof = profiles[profile_idx]
    rng = np.random.default_rng(100 + profile_idx)
    plan = sample_movement_plan(rng, profiles=profiles, profile_name=prof["name"])

    start_z = float(terrain.at(0.0, 0.0)) + 80.0
    xyz, yaw, pitch, roll = evaluate_trajectory(
        plan, (0.0, 0.0, start_z), terrain, n_frames=180, dt_s=1.0 / 30.0
    )
    assert xyz.shape == (180, 3)
    assert np.all(np.isfinite(xyz))
    assert np.all(np.isfinite(yaw)) and np.all(np.isfinite(pitch)) and np.all(np.isfinite(roll))
    gnd = np.asarray(terrain.at(xyz[:, 0], xyz[:, 1]))
    assert np.all(xyz[:, 2] >= gnd + 15.0 - 1e-6)


@pytest.mark.parametrize(
    "lock_axes,locked_cols,free_cols",
    [
        (("x",), (0,), (1, 2)),
        (("y",), (1,), (0, 2)),
        (("z",), (2,), (0, 1)),
        (("x", "y"), (0, 1), (2,)),
        (("x", "z"), (0, 2), (1,)),
        (("y", "z"), (1, 2), (0,)),
    ],
)
def test_axis_locked_trajectories_keep_locked_axes_constant(terrain, lock_axes, locked_cols, free_cols):
    plan = MovementPlan(
        name="lock_test",
        movement_type="log",
        speed_band="cruise",
        base_speed_mps=0.0 if lock_axes == ("x", "y") else 15.0,
        heading_rad=0.6,
        dz_m=24.0,
        d_lat_m=12.0,
        k=5.0,
        cycles=1.0,
        phase_rad=0.0,
        bumps=(),
        non_linear_act={"type": "none"},
        lock_axes=lock_axes,
    )
    start_z = float(terrain.at(100.0, -50.0)) + 90.0
    xyz, yaw, pitch, roll = evaluate_trajectory(
        plan, (100.0, -50.0, start_z), terrain, n_frames=120, dt_s=1.0 / 30.0
    )
    for col in locked_cols:
        assert np.ptp(xyz[:, col]) == pytest.approx(0.0, abs=1e-9)
    for col in free_cols:
        assert np.ptp(xyz[:, col]) > 5.0
    if lock_axes == ("x", "y"):
        assert np.ptp(yaw) == pytest.approx(0.0, abs=1e-9)
        assert np.all(pitch == 0.0) and np.all(roll == 0.0)


def test_planar_log_climb_draws_log_curve_in_yz_plane(terrain):
    plan = MovementPlan(
        name="planar_log_yz",
        movement_type="log",
        speed_band="cruise",
        base_speed_mps=10.0,
        heading_rad=0.5 * np.pi,  # +Y
        dz_m=20.0,
        d_lat_m=0.0,
        k=6.0,
        cycles=1.0,
        phase_rad=0.0,
        bumps=(),
        non_linear_act={"type": "none"},
        lock_axes=("x",),
    )
    start_z = float(terrain.at(50.0, 0.0)) + 80.0
    xyz, _, _, _ = evaluate_trajectory(plan, (50.0, 0.0, start_z), terrain, n_frames=121, dt_s=1.0 / 30.0)
    assert np.ptp(xyz[:, 0]) == pytest.approx(0.0, abs=1e-9)
    early_dz = xyz[30, 2] - xyz[0, 2]
    late_dz = xyz[120, 2] - xyz[90, 2]
    assert early_dz > late_dz * 2.0
    assert xyz[-1, 2] == pytest.approx(start_z + 20.0, abs=1e-6)


def test_invalid_lock_axes_rejected():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        sample_movement_plan(rng, lock_axes=("x", "y", "z"))
    with pytest.raises(ValueError):
        sample_movement_plan(rng, lock_axes=("w",))


def test_30fps_tier2_crop_containment_across_all_buckets_and_terrain(terrain):
    from app.datagen.assets import load_catalog

    cfg = DatagenConfig(sensor_tier="tier2")
    catalog = load_catalog()
    profiles = load_movement_profiles()
    n_frames = 150  # 5s @ 30 fps

    for i, prof in enumerate(profiles):
        spec = sample_clip_spec(i % len(RANGE_BUCKETS_M), cfg, catalog, seed=300 + i)
        quad_asset = next(a for a in catalog.values() if a.class_name == "quad")
        spec = type(spec)(
            **{
                **spec.__dict__,
                "class_name": "quad",
                "asset": quad_asset,
                "movement_name": prof["name"],
                "movement_type": prof["movement_type"],
                "lock_axes": (),
                "bg_mode": ("sky", "horizon", "ground")[i % 3],
            }
        )
        ir_opt = camera_optics(cfg, "ir", spec.focal_mm)
        ptz, xyz, _, _, _, _, _, _ = _plan_clip_trajectory(
            spec, cfg, terrain, ir_opt, n_frames=n_frames, min_containment=MIN_CROP_CONTAINMENT
        )
        from app.datagen.generate import _target_tile_window

        ir_tile = _target_tile_window(ptz, ir_opt, xyz[n_frames // 2])
        in_count = 0
        for fi in range(n_frames):
            proj = project_world_to_pixel(ptz, ir_opt, xyz[fi])
            if proj is not None:
                u, v, _ = proj
                if (ir_tile.ox <= u < ir_tile.ox + ir_tile.crop_px) and (ir_tile.oy <= v < ir_tile.oy + ir_tile.crop_px):
                    in_count += 1
        assert (in_count / n_frames) >= MIN_CROP_CONTAINMENT, f"{prof['name']} fell below 75% crop"


def test_all_clips_fly_toward_camera_within_0_to_75_deg_los(terrain):
    from app.datagen.assets import load_catalog

    cfg = DatagenConfig(sensor_tier="tier2")
    catalog = load_catalog()
    specs = [sample_clip_spec(i, cfg, catalog, seed=500 + i) for i in range(60)]
    assert all(s.approach_mode == "toward_camera" for s in specs)
    assert all(0.0 <= s.approach_los_deg <= 75.0 for s in specs)
    assert min(s.approach_los_deg for s in specs) < 15.0
    assert max(s.approach_los_deg for s in specs) > 55.0

    quad_asset = next(a for a in catalog.values() if a.class_name == "quad")
    for los_deg in (5.0, 40.0, 70.0):
        spec = sample_clip_spec(1, cfg, catalog, seed=601)
        spec = type(spec)(
            **{
                **spec.__dict__,
                "class_name": "quad",
                "asset": quad_asset,
                "movement_name": "log_climb",
                "movement_type": "log",
                "lock_axes": (),
                "bg_mode": "sky",
                "approach_mode": "toward_camera",
                "approach_los_deg": los_deg,
            }
        )
        ir_opt = camera_optics(cfg, "ir", spec.focal_mm)
        ptz, xyz, _, _, _, _, _, _ = _plan_clip_trajectory(
            spec, cfg, terrain, ir_opt, n_frames=120, min_containment=MIN_CROP_CONTAINMENT
        )
        cam_xy = np.array(ptz.cam_xyz[:2])
        d_start = float(np.linalg.norm(xyz[0, :2] - cam_xy))
        d_end = float(np.linalg.norm(xyz[-1, :2] - cam_xy))
        assert d_end < d_start - 5.0, f"failed to close in at LOS={los_deg} deg"

