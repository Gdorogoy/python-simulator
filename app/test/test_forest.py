"""Tests for 25% forest background mode, 50%-75% distance treeline placement, and emerge/enter flights."""

import json

import numpy as np
import pytest

from app.datagen.assets import load_catalog
from app.datagen.config import DatagenConfig
from app.datagen.generate import (
    MIN_CROP_CONTAINMENT,
    _plan_clip_trajectory,
    sample_clip_spec,
    stream_clip_to_disk,
)
from app.datagen.rig import (
    PTZState,
    RigActor,
    SyntheticRigBackend,
    camera_optics,
    project_world_to_pixel,
    render_rig_frame,
    sample_forest_layout,
)
from app.datagen.terrain_builder import DEFAULT_NPY, GroundZ, build_ground


@pytest.fixture(scope="module")
def terrain():
    return GroundZ.load(DEFAULT_NPY) if DEFAULT_NPY.exists() else build_ground()[0]


def test_background_mix_includes_equal_forest_share():
    cfg = DatagenConfig()
    assert cfg.background_mix["forest"] == pytest.approx(0.20)
    assert set(cfg.background_mix) == {"sky", "horizon", "ground", "forest", "mountains"}
    assert sum(cfg.background_mix.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("placement", ["behind", "emerge"])
@pytest.mark.parametrize("pattern", ["row", "scattered"])
def test_forest_placement_and_patterns_behind_or_emerge(terrain, placement, pattern):
    cam_xyz = (0.0, 0.0, float(terrain.at(0.0, 0.0)) + 22.0)
    ptz = PTZState(cam_xyz=cam_xyz, yaw_rad=0.0, pitch_rad=0.0, jitter_rad=0.0)
    target_xyz = (800.0, 0.0, float(terrain.at(800.0, 0.0)) + 6.0)

    layout = sample_forest_layout(
        terrain, ptz, target_xyz, rng=np.random.default_rng(7), placement=placement, pattern=pattern
    )
    assert layout.placement == placement
    assert layout.pattern == pattern
    if pattern == "row":
        assert layout.n_rows in (2, 3)
    else:
        assert layout.n_rows == 0
    # Real local tree height strictly in 5.0 - 15.0 m
    assert np.all(layout.scales_xyz[:, 2] >= 5.0 - 1e-5)
    assert np.all(layout.scales_xyz[:, 2] <= 15.0 + 1e-5)
    along_x = layout.positions_xyz[:, 0] - cam_xyz[0]
    if placement == "behind":
        assert np.all(along_x >= 800.0 + 7.5)
    else:
        assert np.all(along_x >= 789.0)
        assert layout.d_end_m > 800.0
    # Every tree base sits directly on terrain height (|min.z - terrain_z| < 0.2 m) with uniform root scale
    gnd = np.asarray(terrain.at(layout.positions_xyz[:, 0], layout.positions_xyz[:, 1]), dtype=np.float32)
    assert np.allclose(layout.positions_xyz[:, 2], gnd, atol=1e-2)
    assert np.allclose(layout.scales_xyz[:, 0], layout.scales_xyz[:, 2], atol=1e-5)
    assert np.allclose(layout.scales_xyz[:, 1], layout.scales_xyz[:, 2], atol=1e-5)


def test_daytime_sky_equirect_is_always_blue():
    from imageio.v3 import imread

    from app.datagen.rig import IsaacReplicatorBackend

    sky_path = IsaacReplicatorBackend._ensure_daytime_sky_texture()
    assert sky_path.exists()
    img = imread(sky_path)
    # Every single row from zenith to nadir must be clearly sky blue (never grey/beige/white)
    assert np.all(img[..., 2].astype(np.int32) > img[..., 0].astype(np.int32) + 80)
    assert np.all(img[..., 2] >= 200)


@pytest.mark.parametrize("forest_mode", ["behind", "emerge"])
def test_forest_behind_and_emerge_trajectories_and_crop(terrain, forest_mode):
    cfg = DatagenConfig(sensor_tier="tier2")
    catalog = load_catalog()
    quad_asset = next(a for a in catalog.values() if a.class_name == "quad")

    spec = sample_clip_spec(0, cfg, catalog, seed=42)
    spec = type(spec)(
        **{
            **spec.__dict__,
            "class_name": "quad",
            "asset": quad_asset,
            "bg_mode": "forest",
            "forest_mode": forest_mode,
            "forest_pattern": "row",
            "movement_name": "planar_log_climb",
            "movement_type": "log",
            "lock_axes": (),
            "approach_los_deg": 25.0,
        }
    )
    from app.datagen.generate import _target_tile_window
    from app.datagen.rig import sector_focal_mm

    ir_opt = camera_optics(cfg, "ir", sector_focal_mm("ir", cfg.sensor_tier))
    n_frames = 120
    ptz, xyz, _, _, _, _, _, _ = _plan_clip_trajectory(
        spec, cfg, terrain, ir_opt, n_frames=n_frames, min_containment=MIN_CROP_CONTAINMENT
    )

    if forest_mode == "emerge":
        assert xyz[-1, 2] > xyz[0, 2] + 5.0

    ir_tile = _target_tile_window(ptz, ir_opt, xyz[n_frames // 2])
    in_count = 0
    for fi in range(n_frames):
        proj = project_world_to_pixel(ptz, ir_opt, xyz[fi])
        if proj is not None:
            u, v, _ = proj
            if (ir_tile.ox <= u < ir_tile.ox + ir_tile.crop_px) and (ir_tile.oy <= v < ir_tile.oy + ir_tile.crop_px):
                in_count += 1
    assert (in_count / n_frames) >= MIN_CROP_CONTAINMENT


def test_synthetic_backend_renders_and_clears_forest_trees(terrain):
    cfg = DatagenConfig(sensor_tier="tier1")
    catalog = load_catalog()
    quad = next(a for a in catalog.values() if a.class_name == "quad")
    backend = SyntheticRigBackend(terrain)

    from app.datagen.rig import look_angles

    cam_xyz = (0.0, 0.0, float(terrain.at(0.0, 0.0)) + 12.0)
    target_xyz = (500.0, 0.0, float(terrain.at(500.0, 0.0)) + 2.5)
    aim_yaw, aim_pitch, _ = look_angles(cam_xyz, target_xyz)
    ptz = PTZState(cam_xyz=cam_xyz, yaw_rad=aim_yaw, pitch_rad=aim_pitch, jitter_rad=0.0)
    actor = RigActor(track_id=1, asset=quad, span_m=0.7, xyz=target_xyz)
    eo_opt = camera_optics(cfg, "eo", 300.0)
    ir_opt = camera_optics(cfg, "ir", 300.0)

    from app.datagen.ir_composite import SunState

    sun = SunState(elevation_deg=45.0, azimuth_deg=120.0, t_amb_k=295.0)
    base_frame = render_rig_frame(
        backend, ptz=ptz, eo_optics=eo_opt, ir_optics=ir_opt, actors=[actor], sun=sun, rng=np.random.default_rng(1)
    )
    layout = sample_forest_layout(terrain, ptz, target_xyz, rng=np.random.default_rng(2), tree_count=260)
    backend.configure_forest(layout)
    forest_frame = render_rig_frame(
        backend, ptz=ptz, eo_optics=eo_opt, ir_optics=ir_opt, actors=[actor], sun=sun, rng=np.random.default_rng(1)
    )
    assert not np.array_equal(base_frame.eo_rgb, forest_frame.eo_rgb)

    backend.configure_forest(None)
    cleared_frame = render_rig_frame(
        backend, ptz=ptz, eo_optics=eo_opt, ir_optics=ir_opt, actors=[actor], sun=sun, rng=np.random.default_rng(1)
    )
    assert np.array_equal(base_frame.eo_rgb, cleared_frame.eo_rgb)


def test_stream_clip_to_disk_writes_forest_metadata(terrain, tmp_path):
    cfg = DatagenConfig(sensor_tier="tier2")
    catalog = load_catalog()
    quad_asset = next(a for a in catalog.values() if a.class_name == "quad")
    spec = sample_clip_spec(0, cfg, catalog, seed=99)
    spec = type(spec)(
        **{
            **spec.__dict__,
            "class_name": "quad",
            "asset": quad_asset,
            "bg_mode": "forest",
            "forest_mode": "emerge",
        }
    )
    backend = SyntheticRigBackend(terrain)
    res = stream_clip_to_disk(
        tmp_path / "clip_00000", spec=spec, cfg=cfg, ground=terrain, backend=backend, n_frames=12
    )
    meta = json.loads((res.clip_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["bg_mode"] == "forest"
    assert meta["forest_mode"] == "emerge"
    assert meta["forest_pattern"] in ("row", "scattered")
    assert meta["forest_start_frac"] >= 0.90
    assert (res.clip_dir / "regular_full.mp4").exists()
    assert (res.clip_dir / "eo_full.mp4").exists()
    assert (res.clip_dir / "ir.mp4").exists()
    assert not (res.clip_dir / "regular.mp4").exists()
    assert not (res.clip_dir / "eo.mp4").exists()
    assert not (res.clip_dir / "ir_full.mp4").exists()


def test_tree_thermal_signature_is_cooler_than_drone_and_sunlit_rock():
    from app.datagen.ir_composite import (
        DEFAULT_MATERIALS,
        SEG_GROUND,
        SEG_QUAD_FRAME,
        SEG_QUAD_ROTOR,
        SEG_SKY,
        SEG_TREE,
        SunState,
        ThermalMaterial,
        compose_ir,
    )

    h, w = 16, 40
    seg = np.full((h, w), SEG_SKY, dtype=np.int32)
    seg[:, 10:20] = SEG_TREE
    seg[:, 20:30] = SEG_GROUND
    seg[:, 30:35] = SEG_QUAD_FRAME
    seg[:, 35:40] = SEG_QUAD_ROTOR

    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = 1.0
    depth = np.full((h, w), 500.0, dtype=np.float32)
    depth[:, :10] = np.inf

    mats = dict(DEFAULT_MATERIALS)
    mats[SEG_QUAD_FRAME] = ThermalMaterial(epsilon=0.92, delta_t_k=14.0)
    sun = SunState(elevation_deg=60.0, azimuth_deg=180.0, t_amb_k=295.0)
    ir_u8, temp_k = compose_ir(
        seg,
        normals,
        depth,
        sun=sun,
        materials=mats,
        visibility_m=20_000.0,
        netd_k=0.0,
        enable_shimmer=False,
        debug=True,
    )
    t_sky = float(temp_k[:, :10].mean())
    t_tree = float(temp_k[:, 10:20].mean())
    t_rock = float(temp_k[:, 20:30].mean())
    t_drone_body = float(temp_k[:, 30:35].mean())
    t_drone_motor = float(temp_k[:, 35:40].mean())

    assert t_sky < t_tree < t_rock
    assert t_tree + 10.0 < t_drone_body < t_drone_motor
    assert float(ir_u8[:, 10:20].mean()) < float(ir_u8[:, 30:35].mean()) < float(ir_u8[:, 35:40].mean())

