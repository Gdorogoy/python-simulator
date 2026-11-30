"""Tests for bounded JSON drone movement profiles (`movements.json` + `movements.py`) at 30 fps."""

import numpy as np
import pytest

from app.datagen.config import RANGE_BUCKETS_M, DatagenConfig
from app.datagen.generate import MIN_CROP_CONTAINMENT, _plan_clip_trajectory, sample_clip_spec
from app.datagen.movements import (
    VALID_MOVEMENT_TYPES,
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


@pytest.mark.parametrize("profile_idx", range(7))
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


def test_30fps_tier2_crop_containment_across_all_buckets_and_terrain(terrain):
    from app.datagen.assets import load_catalog

    cfg = DatagenConfig(sensor_tier="tier2")
    catalog = load_catalog()
    profiles = load_movement_profiles()
    n_frames = 150  # 5s @ 30 fps

    for i, prof in enumerate(profiles):
        spec = sample_clip_spec(i % len(RANGE_BUCKETS_M), cfg, catalog, seed=300 + i)
        # Force quad + specific movement profile
        quad_asset = next(a for a in catalog.values() if a.class_name == "quad")
        spec = type(spec)(
            **{
                **spec.__dict__,
                "class_name": "quad",
                "asset": quad_asset,
                "movement_name": prof["name"],
                "movement_type": prof["movement_type"],
                "bg_mode": ("sky", "horizon", "ground")[i % 3],
            }
        )
        ir_opt = camera_optics(cfg, "ir", spec.focal_mm)
        ptz, xyz, _, _, _, _, _, _ = _plan_clip_trajectory(
            spec, cfg, terrain, ir_opt, n_frames=n_frames, min_containment=MIN_CROP_CONTAINMENT
        )
        in_count = 0
        for fi in range(n_frames):
            proj = project_world_to_pixel(ptz, ir_opt, xyz[fi])
            if proj is not None:
                u, v, _ = proj
                if (ir_opt.ox <= u < ir_opt.ox + ir_opt.crop_px) and (ir_opt.oy <= v < ir_opt.oy + ir_opt.crop_px):
                    in_count += 1
        assert (in_count / n_frames) >= MIN_CROP_CONTAINMENT, f"{prof['name']} fell below 75% crop"
