"""Tests for 20% mountains background mode, valley-to-peak framing, and rocky crag instancing."""

import json

import numpy as np
import pytest

from app.datagen.assets import load_catalog
from app.datagen.config import DatagenConfig
from app.datagen.generate import (
    MIN_CROP_CONTAINMENT,
    _plan_clip_trajectory,
    has_terrain_los,
    sample_clip_spec,
    stream_clip_to_disk,
)
from app.datagen.ir_composite import SunState
from app.datagen.rig import (
    PTZState,
    RigActor,
    SyntheticRigBackend,
    camera_optics,
    look_angles,
    project_world_to_pixel,
    render_rig_frame,
    sample_mountain_layout,
)
from app.datagen.terrain_builder import DEFAULT_NPY, GroundZ, build_ground


@pytest.fixture(scope="module")
def terrain():
    return GroundZ.load(DEFAULT_NPY) if DEFAULT_NPY.exists() else build_ground()[0]


def test_background_mix_is_equal_20_percent_five_way():
    cfg = DatagenConfig()
    assert cfg.background_mix == {
        "sky": 0.20,
        "horizon": 0.20,
        "ground": 0.20,
        "forest": 0.20,
        "mountains": 0.20,
    }
    assert sum(cfg.background_mix.values()) == pytest.approx(1.0)


def test_mountain_crags_spawn_strictly_behind_drone(terrain):
    cam_xyz = (0.0, 0.0, float(terrain.at(0.0, 0.0)) + 22.0)
    target_xyz = (800.0, 0.0, float(terrain.at(800.0, 0.0)) + 40.0)
    aim_yaw, aim_pitch, _ = look_angles(cam_xyz, target_xyz)
    ptz = PTZState(cam_xyz=cam_xyz, yaw_rad=aim_yaw, pitch_rad=aim_pitch, jitter_rad=0.0)

    for seed in range(8):
        layout = sample_mountain_layout(terrain, ptz, target_xyz, rng=np.random.default_rng(seed), crag_count=48)
        assert layout.d_start_m >= 800.0 * 1.18 - 1e-3
        assert layout.d_end_m > layout.d_start_m
        # Every crag sits strictly behind the target along the forward (+X) axis
        along_x = layout.positions_xyz[:, 0] - cam_xyz[0]
        assert np.all(along_x >= layout.d_start_m - 1e-3)
        # Crags rise high enough to produce a positive elevation angle above the camera
        assert layout.peak_elev_deg > 2.0


def test_mountains_valley_to_peak_crop_containment_at_30fps(terrain):
    cfg = DatagenConfig(sensor_tier="tier2")
    catalog = load_catalog()
    quad_asset = next(a for a in catalog.values() if a.class_name == "quad")

    spec = sample_clip_spec(1, cfg, catalog, seed=77)
    spec = type(spec)(
        **{
            **spec.__dict__,
            "class_name": "quad",
            "asset": quad_asset,
            "bg_mode": "mountains",
            "forest_mode": "none",
            "movement_name": "log_climb",
            "movement_type": "log",
            "lock_axes": (),
        }
    )
    from app.datagen.generate import _target_tile_window
    from app.datagen.rig import sector_focal_mm

    ir_opt = camera_optics(cfg, "ir", sector_focal_mm("ir", cfg.sensor_tier))
    n_frames = 120
    ptz, xyz, _, _, _, _, _, _ = _plan_clip_trajectory(
        spec, cfg, terrain, ir_opt, n_frames=n_frames, min_containment=MIN_CROP_CONTAINMENT
    )

    ir_tile = _target_tile_window(ptz, ir_opt, xyz[n_frames // 2])
    in_count = 0
    for fi in range(n_frames):
        proj = project_world_to_pixel(ptz, ir_opt, xyz[fi])
        if proj is not None:
            u, v, _ = proj
            if (ir_tile.ox <= u < ir_tile.ox + ir_tile.crop_px) and (ir_tile.oy <= v < ir_tile.oy + ir_tile.crop_px):
                in_count += 1
    assert (in_count / n_frames) >= MIN_CROP_CONTAINMENT
    # Camera must have unobstructed terrain line-of-sight to the drone at start, mid, and end
    for fi in (0, n_frames // 2, n_frames - 1):
        assert has_terrain_los(terrain, ptz.cam_xyz, xyz[fi], clearance_m=2.0)


def test_synthetic_backend_renders_and_clears_mountains(terrain):
    cfg = DatagenConfig(sensor_tier="tier1")
    catalog = load_catalog()
    quad = next(a for a in catalog.values() if a.class_name == "quad")
    backend = SyntheticRigBackend(terrain)

    cam_xyz = (0.0, 0.0, float(terrain.at(0.0, 0.0)) + 22.0)
    target_xyz = (600.0, 0.0, float(terrain.at(600.0, 0.0)) + 30.0)
    aim_yaw, aim_pitch, _ = look_angles(cam_xyz, target_xyz)
    ptz = PTZState(cam_xyz=cam_xyz, yaw_rad=aim_yaw, pitch_rad=aim_pitch, jitter_rad=0.0)
    actor = RigActor(track_id=1, asset=quad, span_m=0.7, xyz=target_xyz)
    eo_opt = camera_optics(cfg, "eo", 300.0)
    ir_opt = camera_optics(cfg, "ir", 300.0)
    sun = SunState(elevation_deg=42.0, azimuth_deg=110.0, t_amb_k=294.0)

    base_frame = render_rig_frame(
        backend, ptz=ptz, eo_optics=eo_opt, ir_optics=ir_opt, actors=[actor], sun=sun, rng=np.random.default_rng(1)
    )
    layout = sample_mountain_layout(terrain, ptz, target_xyz, rng=np.random.default_rng(3), crag_count=48)
    backend.configure_mountains(layout)
    mtn_frame = render_rig_frame(
        backend, ptz=ptz, eo_optics=eo_opt, ir_optics=ir_opt, actors=[actor], sun=sun, rng=np.random.default_rng(1)
    )
    assert not np.array_equal(base_frame.eo_rgb, mtn_frame.eo_rgb)

    backend.configure_mountains(None)
    cleared_frame = render_rig_frame(
        backend, ptz=ptz, eo_optics=eo_opt, ir_optics=ir_opt, actors=[actor], sun=sun, rng=np.random.default_rng(1)
    )
    assert np.array_equal(base_frame.eo_rgb, cleared_frame.eo_rgb)


def test_stream_clip_to_disk_writes_mountain_metadata(terrain, tmp_path):
    cfg = DatagenConfig(sensor_tier="tier2")
    catalog = load_catalog()
    quad_asset = next(a for a in catalog.values() if a.class_name == "quad")
    spec = sample_clip_spec(1, cfg, catalog, seed=123)
    spec = type(spec)(
        **{
            **spec.__dict__,
            "class_name": "quad",
            "asset": quad_asset,
            "bg_mode": "mountains",
            "forest_mode": "none",
            "movement_name": "planar_log_climb",
            "movement_type": "log",
            "lock_axes": ("x",),
        }
    )
    backend = SyntheticRigBackend(terrain)
    res = stream_clip_to_disk(
        tmp_path / "clip_00001", spec=spec, cfg=cfg, ground=terrain, backend=backend, n_frames=12
    )
    meta = json.loads((res.clip_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["bg_mode"] == "mountains"
    assert meta["mountain_peak_elev_deg"] is not None
    assert (res.clip_dir / "regular_full.mp4").exists()
    assert (res.clip_dir / "eo_full.mp4").exists()
    assert (res.clip_dir / "ir.mp4").exists()
    assert not (res.clip_dir / "regular.mp4").exists()
    assert not (res.clip_dir / "eo.mp4").exists()
    assert not (res.clip_dir / "ir_full.mp4").exists()
