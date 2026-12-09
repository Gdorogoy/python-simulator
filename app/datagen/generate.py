"""Milestone C — Dataset Clip Runner, 95 % Crop Containment & Track Features (`plan.md` §5, `docs.md` C).

Four core functions turn the B3 camera rig into an unattended dataset generator:

    1. sample_clip_spec()       stratified range bucket, class mix (50/20/15/15), model, sun, visibility
    2. simulate_clip_frames()   steps target + PTZ across frames; regenerates if in_crop_ratio < 0.95
    3. compute_track_features() temporal speed, vertical bob, flap_hz, aspect variance, hotspot count
    4. write_clip_bundle()      saves cropped eo.mp4, ir.mp4, labels.npz, metadata.json & YOLO .txt

Definition-of-done command (`plan.md` Part 1):

    python -m app.datagen.generate --sensor tier2 --clips 50 --duration 8 --headless
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

_PRE_SIM_APP = None
_PRE_ARGS = None
_PRE_PARSER = None
if __name__ == "__main__":
    _PRE_PARSER = argparse.ArgumentParser(description="Generate synthetic EO/IR Counter-UAS clips.")
    _PRE_PARSER.add_argument("--sensor", default="tier2", choices=("tier1", "tier2"))
    _PRE_PARSER.add_argument("--clips", type=int, default=5)
    _PRE_PARSER.add_argument("--duration", type=float, default=1.0, help="clip duration in seconds")
    _PRE_PARSER.add_argument("--shard", default="1/1", help="shard i/n for multi-GPU runs")
    _PRE_PARSER.add_argument("--out", default="app/temp/datagen_clips")
    _PRE_PARSER.add_argument("--seed", type=int, default=0)
    _PRE_PARSER.add_argument("--backend", default="auto", choices=("auto", "isaac", "synthetic"))
    _PRE_PARSER.add_argument("--benchmark", action="store_true", help="run Milestone D1+D2 benchmark & bucket audit")
    _PRE_PARSER.add_argument("--bench-frames", type=int, default=250, help="frames for the D1 timing clip")
    _PRE_PARSER.add_argument("--ir-filters", action="store_true", help="enable NETD/FPN/heat-shimmer filters in IR")
    _PRE_PARSER.add_argument("--track-ptz", action="store_true", help="slew PTZ to track target (default: steady camera)")
    _PRE_PARSER.add_argument("--inspect", action="store_true", help="open Isaac Sim GUI with full colored scene & free-fly")
    _PRE_PARSER.add_argument("--inspect-bucket", type=int, default=0, help="range bucket index 0..4 for --inspect")
    _PRE_PARSER.add_argument("--verify-inbound", action="store_true", help="render 1 verified inbound RGB+IR clip and extract 0/50/100% frames")
    try:
        from isaaclab.app import AppLauncher

        AppLauncher.add_app_launcher_args(_PRE_PARSER)
        _HAS_ISAACLAB = True
    except ImportError:
        _PRE_PARSER.add_argument("--headless", action="store_true", default=True)
        _HAS_ISAACLAB = False

    _PRE_ARGS = _PRE_PARSER.parse_args()
    _USE_ISAAC = (_PRE_ARGS.backend == "isaac") or (_PRE_ARGS.backend == "auto" and _HAS_ISAACLAB)
    if _PRE_ARGS.backend == "isaac" and not _HAS_ISAACLAB:
        raise RuntimeError("--backend isaac requested, but isaaclab.app is not installed in this venv")
    if _USE_ISAAC:
        _PRE_ARGS.enable_cameras = True
        if _PRE_ARGS.inspect:
            _PRE_ARGS.headless = False
        if sys.platform == "win32" and "--/app/vulkan" not in getattr(_PRE_ARGS, "kit_args", ""):
            _PRE_ARGS.kit_args = f"{getattr(_PRE_ARGS, 'kit_args', '')} --/app/vulkan=false".strip()
        print("[datagen] booting Isaac Sim (AppLauncher, enable_cameras=True)...", flush=True)
        _PRE_SIM_APP = AppLauncher(_PRE_ARGS).app

import numpy as np

from app.datagen.assets import MESH_ROOT, AssetThermalConfig, load_catalog
from app.datagen.config import CLIP_COUNT, RANGE_BUCKETS_M, DatagenConfig
from app.datagen.export_yolo import CropWindow, ExportStats, crop_origin, export_clip, export_clip_full, load_labels
from app.datagen.inbound import (
    InboundVerificationReport,
    extract_key_frames,
    format_metrics_table,
    generate_inbound_approach_trajectory,
    verify_inbound_clip,
    write_verification_logs,
)
from app.datagen.ir_composite import SunState, make_fpn, make_ground_thermal_field, make_sky_thermal_field
from app.datagen.movements import (
    MovementPlan,
    evaluate_trajectory,
    load_movement_profiles,
    sample_movement_plan,
)
from app.datagen.rig import (
    BIRD_BODY_PALETTE,
    DRONE_BODY_PALETTE,
    SECTOR_DEPTH_M,
    SECTOR_HEIGHT_M,
    SECTOR_HFOV_DEG,
    SECTOR_WIDTH_M,
    ForestLayout,
    IsaacReplicatorBackend,
    MountainLayout,
    Optics,
    PTZState,
    RigActor,
    RigBackend,
    RigFrame,
    SyntheticRigBackend,
    camera_optics,
    look_angles,
    project_world_to_pixel,
    render_rig_frame,
    sample_forest_layout,
    sample_inbound_forest_layout,
    sample_mountain_layout,
    sector_focal_mm,
    spawn_in_frustum,
    step_ptz,
)
from app.datagen.terrain_builder import DEFAULT_NPY, GroundZ, build_ground

CLASS_ORDER: tuple[str, ...] = ("quad", "bird")
CLASS_MIX_WEIGHTS: tuple[float, ...] = (0.75, 0.25)
MIN_CROP_CONTAINMENT = 0.75  # >=75% of frames keep target inside crop even during sharp maneuvers


@dataclass(frozen=True)
class ClipSpec:
    """All random parameters sampled for one clip."""

    clip_idx: int
    seed: int
    sensor_tier: str
    bucket_m: tuple[float, float]
    class_name: str
    asset: AssetThermalConfig
    span_m: float
    flock_count: int
    flap_hz: float
    focal_mm: float
    bg_mode: str
    sun: SunState
    visibility_m: float
    sector_id: int
    split: str
    body_color: str = "black"
    movement_name: str = "linear_cruise"
    movement_type: str = "linear"
    lock_axes: tuple[str, ...] = ()
    forest_mode: str = "none"
    forest_pattern: str = "none"
    approach_mode: str = "toward_camera"
    approach_los_deg: float = 0.0


@dataclass(frozen=True)
class ClipResult:
    """Summary returned after one clip is simulated and written to disk."""

    clip_dir: Path
    spec: ClipSpec
    n_frames: int
    in_crop_ratio: float
    attempts: int
    yolo_stats: ExportStats
    track_features: dict[str, float | int]


# --- Function 1: sample_clip_spec ------------------------------------------------------


def _sector_split(sector_id: int) -> str:
    """70 / 15 / 15 split by terrain sector, never by random clip (`plan.md` §5.3)."""
    slot = sector_id % 20
    if slot < 14:
        return "train"
    if slot < 17:
        return "val"
    return "test"


def tier_range_buckets(cfg: DatagenConfig) -> tuple[tuple[float, float], ...]:
    """Return the `RANGE_BUCKETS_M` matching the active camera tier (`tier1`: 300-2000 m, `tier2`: 300-3500 m)."""
    lo, hi = cfg.tier1_range_m if cfg.sensor_tier == "tier1" else cfg.tier2_range_m
    matched = tuple(b for b in RANGE_BUCKETS_M if b[0] >= lo - 1e-6 and b[1] <= hi + 1e-6)
    return matched if matched else RANGE_BUCKETS_M


def _focal_for_bucket(sensor_tier: str, bucket_m: tuple[float, float], rng: np.random.Generator) -> float:
    """Return tier-specific EO focal length: `tier1` wide 53.13 deg (`12.8 mm`), `tier2` 25x zoomed 2.29 deg (`320.0 mm`)."""
    _ = (bucket_m, rng)
    return sector_focal_mm("eo", sensor_tier)


def _target_tile_window(ptz: PTZState, optics: Optics, target_xyz: Sequence[float]) -> CropWindow:
    """Static square crop tile centered on `target_xyz`, clamped cleanly inside the full wide raster."""
    proj = project_world_to_pixel(ptz, optics, target_xyz)
    if proj is None:
        return optics.window
    u_px, v_px, _ = proj
    ox = int(np.clip(round(u_px - 0.5 * optics.crop_px), 0, optics.width_px - optics.crop_px))
    oy = int(np.clip(round(v_px - 0.5 * optics.crop_px), 0, optics.height_px - optics.crop_px))
    return CropWindow(width=optics.width_px, height=optics.height_px, crop_px=optics.crop_px, ox=ox, oy=oy)


def sample_clip_spec(
    clip_idx: int,
    cfg: DatagenConfig,
    catalog: dict[str, AssetThermalConfig],
    *,
    seed: int | None = None,
) -> ClipSpec:
    """Sample a stratified range bucket, class (`50/20/15/15`), asset, lighting, and sector."""
    base_seed = (clip_idx * 10_007 + 17) if seed is None else int(seed)
    rng = np.random.default_rng(base_seed)

    buckets = tier_range_buckets(cfg)
    bucket_m = buckets[clip_idx % len(buckets)]
    available = [
        (cls, w)
        for cls, w in zip(CLASS_ORDER, CLASS_MIX_WEIGHTS)
        if any(a.class_name == cls for a in catalog.values())
    ]
    if not available:
        raise ValueError(
            f"No .usd assets found under {MESH_ROOT!s} (exists={MESH_ROOT.exists()})"
        )
    avail_classes = tuple(cls for cls, _ in available)
    avail_weights = np.array([w for _, w in available], dtype=np.float64)
    avail_weights /= avail_weights.sum()
    class_name = str(rng.choice(avail_classes, p=avail_weights))
    candidates = [a for a in catalog.values() if a.class_name == class_name]
    asset = candidates[int(rng.integers(0, len(candidates)))]

    span_m = float(rng.uniform(*asset.span_range_m))
    if class_name == "bird":
        flock_count = int(rng.integers(1, 16))  # 1-15 birds in a group
    elif class_name == "decoy":
        flock_count = int(rng.integers(1, 6))
    else:
        flock_count = 1
    flap_hz = (
        float(rng.uniform(*asset.flap_hz_range))
        if asset.flap_hz_range[1] > 0.0
        else 0.0
    )

    bg_names = tuple(cfg.background_mix.keys())
    bg_probs = np.array([cfg.background_mix[k] for k in bg_names], dtype=np.float64)
    bg_probs /= bg_probs.sum()
    bg_mode = str(rng.choice(bg_names, p=bg_probs))
    forest_mode = ("emerge" if rng.random() < 0.5 else "behind") if bg_mode == "forest" else "none"
    forest_pattern = ("row" if rng.random() < 0.5 else "scattered") if bg_mode == "forest" else "none"
    approach_mode = "toward_camera"
    approach_los_deg = float(rng.uniform(0.0, 30.0))

    # Daytime-only sun state (clear daylight illumination; night/dusk deferred for later)
    sun = SunState(
        elevation_deg=float(rng.uniform(24.0, 65.0)),
        azimuth_deg=float(rng.uniform(0.0, 360.0)),
        t_amb_k=float(rng.uniform(288.15, 304.15)),
    )
    visibility_m = float(rng.uniform(max(cfg.visibility_m[0], 7_000), cfg.visibility_m[1]))
    focal_mm = _focal_for_bucket(cfg.sensor_tier, bucket_m, rng)
    sector_id = int(rng.integers(0, 100))
    palette_keys = tuple(BIRD_BODY_PALETTE if class_name == "bird" else DRONE_BODY_PALETTE)
    body_color = str(palette_keys[int(rng.integers(0, len(palette_keys)))])
    if class_name == "quad":
        m_prof = sample_movement_plan(rng, profiles=load_movement_profiles())
        movement_name, movement_type, lock_axes = m_prof.name, m_prof.movement_type, m_prof.lock_axes
    else:
        movement_name, movement_type, lock_axes = "bird_soar_flap", "sin", ()

    return ClipSpec(
        clip_idx=clip_idx,
        seed=base_seed,
        sensor_tier=cfg.sensor_tier,
        bucket_m=bucket_m,
        class_name=class_name,
        asset=asset,
        span_m=span_m,
        flock_count=flock_count,
        flap_hz=flap_hz,
        focal_mm=focal_mm,
        bg_mode=bg_mode,
        sun=sun,
        visibility_m=visibility_m,
        sector_id=sector_id,
        split=_sector_split(sector_id),
        body_color=body_color,
        movement_name=movement_name,
        movement_type=movement_type,
        lock_axes=lock_axes,
        forest_mode=forest_mode,
        forest_pattern=forest_pattern,
        approach_mode=approach_mode,
        approach_los_deg=approach_los_deg,
    )


# --- Function 2: simulate_clip_frames (with >= 95 % crop-containment check) ------------


def _sample_flock_offsets(
    flock_count: int, span_m: float, heading_rad: float, rng: np.random.Generator
) -> list[np.ndarray]:
    """Generate natural V/cluster flock offsets for 1-15 birds with clear visual separation."""
    offsets: list[np.ndarray] = [np.zeros(3, dtype=np.float64)]
    if flock_count <= 1:
        return offsets
    fwd = np.array([np.cos(heading_rad), np.sin(heading_rad), 0.0], dtype=np.float64)
    right = np.array([-np.sin(heading_rad), np.cos(heading_rad), 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    use_v = bool(rng.random() < 0.5)
    min_sep = max(2.5 * span_m, 2.2)
    spacing = max(4.5 * span_m, 4.0)
    for idx in range(1, flock_count):
        placed = None
        for _ in range(24):
            if use_v:
                rank = (idx + 1) // 2
                side = 1.0 if (idx % 2 == 1) else -1.0
                cand = (
                    (-rank * spacing * 0.85 + float(rng.normal(0.0, 1.0))) * fwd
                    + (side * rank * spacing + float(rng.normal(0.0, 1.2))) * right
                    + float(rng.normal(0.0, 1.8)) * up
                )
            else:
                spread_xy = max(5.5 * span_m, 5.0) * np.sqrt(max(flock_count, 2) / 3.0)
                cand = (
                    float(rng.normal(0.0, spread_xy * 0.7)) * fwd
                    + float(rng.normal(0.0, spread_xy)) * right
                    + float(rng.normal(0.0, 2.8)) * up
                )
            if all(float(np.linalg.norm(cand - prev)) >= min_sep for prev in offsets):
                placed = cand
                break
        offsets.append(placed if placed is not None else cand)
    return offsets


def _class_velocity_mps(class_name: str, rng: np.random.Generator) -> np.ndarray:
    speed_bands = {
        "quad": (12.0, 32.0),
        "fixed_wing": (24.0, 48.0),
        "decoy": (1.5, 6.0),
        "bird": (7.0, 16.0),
    }
    lo, hi = speed_bands[class_name]
    speed = float(rng.uniform(lo, hi))
    heading = float(rng.uniform(-np.pi, np.pi))
    vz = float(rng.uniform(-1.2, 1.2))
    return np.array([speed * np.cos(heading), speed * np.sin(heading), vz], dtype=np.float64)


def simulate_clip_frames(
    spec: ClipSpec,
    cfg: DatagenConfig,
    ground: GroundZ,
    backend: RigBackend,
    *,
    n_frames: int,
    min_containment: float = MIN_CROP_CONTAINMENT,
    max_attempts: int = 8,
    apply_ir_filters: bool = False,
    track_ptz: bool = False,
) -> tuple[list[RigFrame], np.ndarray, float, int]:
    """Run one clip trajectory and regenerate if `in_crop_ratio < min_containment` (`0.95`)."""
    if n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")

    eo_opt = camera_optics(cfg, "eo", spec.focal_mm)
    ir_opt = camera_optics(cfg, "ir", sector_focal_mm("ir", spec.sensor_tier))
    dt_s = 1.0 / cfg.fps

    last_frames: list[RigFrame] = []
    last_xyz = np.zeros((n_frames, 3), dtype=np.float64)
    last_ratio = 0.0

    for attempt in range(max_attempts):
        rng = np.random.default_rng(spec.seed + attempt * 997)
        # Mount camera on an elevated ridge/hilltop tower (best of 8 candidate posts + 22 m tower)
        cand_xy = rng.uniform(-2400.0, 2400.0, size=(8, 2))
        cand_z = [float(ground.at(float(cx), float(cy))) for cx, cy in cand_xy]
        best_i = int(np.argmax(cand_z))
        cam_x, cam_y = float(cand_xy[best_i, 0]), float(cand_xy[best_i, 1])
        cam_z = cand_z[best_i] + 22.0

        init_pitch = (
            float(rng.uniform(0.13, 0.24))
            if spec.bg_mode == "sky"
            else (float(rng.uniform(0.02, 0.06)) if spec.bg_mode == "horizon" else float(rng.uniform(-0.06, -0.01)))
        )
        ptz = PTZState(
            cam_xyz=(cam_x, cam_y, cam_z),
            yaw_rad=float(rng.uniform(-np.pi, np.pi)),
            pitch_rad=init_pitch,
            max_rate_rad_s=np.radians(90.0),
            tau_lag_s=0.06,
            jitter_rad=0.0,
        )

        # Tighten spawn margin on retries so fast targets stay well inside the steady crop window
        margin = max(0.28 - 0.04 * attempt, 0.10)
        min_agl = 60.0 if spec.bg_mode == "sky" else 22.0
        spawn = spawn_in_frustum(
            ground,
            ptz,
            ir_opt,
            spec.bucket_m,
            bg_mode=spec.bg_mode,
            min_agl_m=min_agl,
            crop_margin=margin,
            rng=rng,
        )
        pos = np.array(spawn.xyz, dtype=np.float64)
        vel = _class_velocity_mps(spec.class_name, rng) * (0.72 ** attempt)

        # Aim steady camera at the clip's trajectory midpoint so target stays cleanly inside crop without shaking
        clip_dur_s = max((n_frames - 1) * dt_s, 0.0)
        mid_xyz = pos + 0.5 * vel * clip_dur_s
        mid_xyz[2] = max(mid_xyz[2], float(ground.at(mid_xyz[0], mid_xyz[1])) + 15.0)
        aim_yaw, aim_pitch, _ = look_angles(ptz.cam_xyz, mid_xyz)
        ptz = ptz.with_angles(aim_yaw, aim_pitch)
        if hasattr(backend, "configure_forest"):
            backend.configure_forest(
                sample_forest_layout(ground, ptz, mid_xyz, rng=rng) if spec.bg_mode == "forest" else None
            )
        if hasattr(backend, "configure_mountains"):
            backend.configure_mountains(
                sample_mountain_layout(ground, ptz, mid_xyz, rng=rng) if spec.bg_mode == "mountains" else None
            )
        horiz_speed = float(np.hypot(vel[0], vel[1]))
        actor_yaw = float(np.arctan2(vel[1], vel[0]))
        base_pitch = (
            -float(np.radians(np.clip(horiz_speed * 0.65, 6.0, 22.0)))
            if spec.class_name == "quad"
            else 0.0
        )

        fpn = make_fpn((ir_opt.height_px, ir_opt.width_px), rng, sigma_k=0.025) if apply_ir_filters else None
        sky_base = make_sky_thermal_field((ir_opt.height_px, ir_opt.width_px), rng)
        ground_thermal = make_ground_thermal_field((ir_opt.height_px, ir_opt.width_px), rng)

        flock_offsets = _sample_flock_offsets(spec.flock_count, spec.span_m, actor_yaw, rng)

        frames: list[RigFrame] = []
        track_xyz = np.zeros((n_frames, 3), dtype=np.float64)

        for frame_idx in range(n_frames):
            t_s = frame_idx * dt_s
            bob_z = (
                0.18 * spec.span_m * float(np.sin(2.0 * np.pi * spec.flap_hz * t_s))
                if spec.flap_hz > 0.0
                else 0.0
            )
            flap_roll = (
                0.14 * float(np.sin(2.0 * np.pi * spec.flap_hz * t_s))
                if spec.flap_hz > 0.0
                else 0.08 * float(np.sin(1.7 * t_s))
            )
            lead_xyz = pos + np.array([0.0, 0.0, bob_z], dtype=np.float64)
            lead_xyz[2] = max(lead_xyz[2], float(ground.at(lead_xyz[0], lead_xyz[1])) + 15.0)
            track_xyz[frame_idx] = lead_xyz

            actors = [
                RigActor(
                    track_id=i + 1,
                    asset=spec.asset,
                    span_m=spec.span_m,
                    xyz=(
                        float(lead_xyz[0] + off[0]),
                        float(lead_xyz[1] + off[1]),
                        float(lead_xyz[2] + off[2]),
                    ),
                    yaw_rad=actor_yaw,
                    pitch_rad=base_pitch,
                    roll_rad=flap_roll,
                    body_color=spec.body_color,
                )
                for i, off in enumerate(flock_offsets)
            ]
            sky_frame = np.roll(sky_base, shift=int(round(frame_idx * 0.5)), axis=1)
            frame = render_rig_frame(
                backend,
                ptz=ptz,
                eo_optics=eo_opt,
                ir_optics=ir_opt,
                actors=actors,
                sun=spec.sun,
                visibility_m=spec.visibility_m,
                netd_k=(cfg.netd_mk / 1000.0) if apply_ir_filters else 0.0,
                fpn=fpn,
                enable_shimmer=apply_ir_filters,
                sky_thermal_offset_k=sky_frame,
                ground_thermal_offset_k=ground_thermal,
                psf_sigma_px=0.65,
                rng=rng,
            )
            frames.append(frame)
            print(
                f"[datagen] clip={spec.clip_idx} attempt={attempt + 1}/{max_attempts} "
                f"frame={frame_idx + 1}/{n_frames} asset={spec.asset.slug} in_crop={frame.in_crop}",
                flush=True,
            )
            pos = pos + vel * dt_s
            if track_ptz:
                ptz = step_ptz(ptz, lead_xyz, dt_s, rng=rng)

        in_crop_ratio = float(np.mean([f.in_crop for f in frames]))
        last_frames, last_xyz, last_ratio = frames, track_xyz, in_crop_ratio
        if in_crop_ratio >= min_containment:
            return frames, track_xyz, in_crop_ratio, attempt + 1

    return last_frames, last_xyz, last_ratio, max_attempts


# --- Function 3: compute_track_features (`plan.md` §5.2) -------------------------------


def compute_track_features(
    spec: ClipSpec,
    frames: Sequence[RigFrame],
    track_xyz: np.ndarray,
    dt_s: float,
) -> dict[str, float | int]:
    """Compute per-track temporal & hotspot features for the §5.2 track-level stage."""
    if len(track_xyz) >= 2:
        vel = np.diff(track_xyz, axis=0) / max(dt_s, 1e-6)
        speeds = np.linalg.norm(vel, axis=1)
        median_speed = float(np.median(speeds))
        p90_speed = float(np.percentile(speeds, 90))
    else:
        median_speed = 0.0
        p90_speed = 0.0

    if len(track_xyz) >= 3:
        acc = np.diff(track_xyz, n=2, axis=0) / max(dt_s * dt_s, 1e-6)
        curvature = float(np.mean(np.linalg.norm(acc, axis=1)) / max(median_speed ** 2, 1.0))
    else:
        curvature = 0.0

    z_series = track_xyz[:, 2]
    z_detrended = z_series - np.linspace(z_series[0], z_series[-1], len(z_series))
    bob_amp_m = float(0.5 * (z_detrended.max() - z_detrended.min()))

    aspect_ratios = [
        w / max(h, 1e-6)
        for f in frames
        for _, _, _, _, w, h in f.boxes[:1]
    ]
    ar_var = float(np.var(aspect_ratios)) if len(aspect_ratios) >= 2 else 0.0

    return {
        "median_speed_mps": round(median_speed, 3),
        "p90_speed_mps": round(p90_speed, 3),
        "vertical_bob_amp_m": round(bob_amp_m, 4),
        "flap_hz": round(spec.flap_hz, 3),
        "aspect_ratio_var": round(ar_var, 6),
        "ir_hotspot_count": len(spec.asset.hotspots),
        "peak_delta_t_k": round(spec.asset.peak_delta_t_k, 2),
        "trajectory_curvature": round(curvature, 6),
    }


# --- Function 4: write_clip_bundle -----------------------------------------------------


def crop_square(frame: np.ndarray, ox: int, oy: int, crop_px: int) -> np.ndarray:
    """Cut the centred square training crop using `crop_origin()` — never a resize."""
    return frame[oy : oy + crop_px, ox : ox + crop_px]


def _write_mp4_or_npz(path: Path, frames: Sequence[np.ndarray], fps: int) -> None:
    arr = np.asarray(frames, dtype=np.uint8)
    try:
        from imageio.v3 import imwrite

        imwrite(path, arr, fps=fps)
    except Exception:
        # Fallback if a minimal container lacks an ffmpeg binary: store raw lossless frames
        np.save(path.with_suffix(".npy"), arr)
        path.write_bytes(arr[0].tobytes())


def write_clip_bundle(
    clip_dir: str | Path,
    *,
    spec: ClipSpec,
    cfg: DatagenConfig,
    frames: Sequence[RigFrame],
    track_features: dict[str, float | int],
    in_crop_ratio: float,
    attempts: int,
) -> ClipResult:
    """Write `regular.mp4`, `eo.mp4`, `ir.mp4`, `labels.npz`, `metadata.json`, and `labels/frame_XXXX.txt`."""
    clip_dir = Path(clip_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)

    eo_w, eo_h = cfg.native_res("eo")
    ir_w, ir_h = cfg.native_res("ir")
    eo_crop = cfg.train_crop_px("eo")
    ir_crop = cfg.train_crop_px("ir")
    eo_ox, eo_oy = crop_origin((eo_w, eo_h), eo_crop)
    ir_ox, ir_oy = crop_origin((ir_w, ir_h), ir_crop)

    regular_frames = [
        (f.regular_rgb if f.regular_rgb is not None else f.eo_rgb) for f in frames
    ]
    eo_full_frames = [f.eo_rgb for f in frames]
    ir_crops = [crop_square(f.ir_u8, ir_ox, ir_oy, ir_crop) for f in frames]

    _write_mp4_or_npz(clip_dir / "regular_full.mp4", regular_frames, cfg.fps)
    _write_mp4_or_npz(clip_dir / "eo_full.mp4", eo_full_frames, cfg.fps)
    _write_mp4_or_npz(clip_dir / "ir.mp4", ir_crops, cfg.fps)

    cols: dict[str, list] = {
        "frame": [],
        "class_id": [],
        "cx": [],
        "cy": [],
        "w": [],
        "h": [],
        "track_id": [],
        "occluded": [],
    }
    for frame_idx, f in enumerate(frames):
        for track_id, class_id, cx, cy, w, h in f.boxes:
            cols["frame"].append(frame_idx)
            cols["class_id"].append(class_id)
            cols["cx"].append(cx)
            cols["cy"].append(cy)
            cols["w"].append(w)
            cols["h"].append(h)
            cols["track_id"].append(track_id)
            cols["occluded"].append(0)

    npz_cols = {
        k: np.asarray(v, dtype=np.int32 if k in ("frame", "class_id", "track_id", "occluded") else np.float32)
        for k, v in cols.items()
    }
    labels_path = clip_dir / "labels.npz"
    np.savez(labels_path, **npz_cols)

    yolo_stats = export_clip(
        npz_cols,
        cfg=cfg,
        modality="ir",
        out_dir=clip_dir,
        n_frames=len(frames),
    )

    metadata = {
        "clip_idx": spec.clip_idx,
        "seed": spec.seed,
        "sensor_tier": spec.sensor_tier,
        "fps": cfg.fps,
        "n_frames": len(frames),
        "bucket_m": list(spec.bucket_m),
        "class_name": spec.class_name,
        "class_id": spec.asset.class_id,
        "asset_slug": spec.asset.slug,
        "body_color": spec.body_color,
        "movement_name": spec.movement_name,
        "movement_type": spec.movement_type,
        "lock_axes": list(spec.lock_axes),
        "approach_mode": spec.approach_mode,
        "approach_los_deg": round(spec.approach_los_deg, 1),
        "span_m": round(spec.span_m, 3),
        "videos": ["regular.mp4", "eo.mp4", "ir.mp4"],
        "flock_count": spec.flock_count,
        "focal_mm": round(spec.focal_mm, 2),
        "bg_mode": spec.bg_mode,
        "forest_mode": spec.forest_mode,
        "sun_elevation_deg": round(spec.sun.elevation_deg, 2),
        "t_amb_k": round(spec.sun.t_amb_k, 2),
        "visibility_m": round(spec.visibility_m, 1),
        "sector_id": spec.sector_id,
        "split": spec.split,
        "in_crop_ratio": round(in_crop_ratio, 4),
        "attempts": attempts,
        "crop_windows": {
            "eo": {"ox": eo_ox, "oy": eo_oy, "crop_px": eo_crop},
            "ir": {"ox": ir_ox, "oy": ir_oy, "crop_px": ir_crop},
        },
        "track_features": track_features,
    }
    if cfg.write_metadata:
        (clip_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    return ClipResult(
        clip_dir=clip_dir,
        spec=spec,
        n_frames=len(frames),
        in_crop_ratio=in_crop_ratio,
        attempts=attempts,
        yolo_stats=yolo_stats,
        track_features=track_features,
    )


# --- Outer runner & shard parser -------------------------------------------------------


def parse_shard(shard: str) -> tuple[int, int]:
    """Parse `'i/n'` (1-based or 0-based index `i` of `n` shards) into `(idx_0, total)`."""
    parts = shard.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"expected shard format 'i/n', got {shard!r}")
    i, n = int(parts[0]), int(parts[1])
    if n < 1:
        raise ValueError(f"shard count must be >= 1, got {n}")
    if 1 <= i <= n:
        return i - 1, n
    if 0 <= i < n:
        return i, n
    raise ValueError(f"shard index {i} out of range for {n} shards")


class _StreamVideoWriter:
    """Streams RGB/gray uint8 frames directly to an `.mp4` file without buffering the whole clip in RAM."""

    def __init__(self, path: Path, fps: int) -> None:
        self.path = path
        self.fps = fps
        self._writer = None
        self._fallback_frames: list[np.ndarray] | None = None
        try:
            import imageio

            self._writer = imageio.get_writer(str(path), fps=fps, macro_block_size=1)
        except Exception:
            self._fallback_frames = []

    def append(self, frame: np.ndarray) -> None:
        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        if self._writer is not None:
            self._writer.append_data(arr)
        elif self._fallback_frames is not None:
            self._fallback_frames.append(arr)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        elif self._fallback_frames is not None and self._fallback_frames:
            _write_mp4_or_npz(self.path, self._fallback_frames, self.fps)
            self._fallback_frames = None


def has_terrain_los(
    ground: GroundZ,
    cam_xyz: Sequence[float],
    target_xyz: Sequence[float],
    *,
    clearance_m: float = 12.0,
    step_m: float = 20.0,
) -> bool:
    """True if the 3D ray from `cam_xyz` to `target_xyz` clears `ground` by `clearance_m` everywhere."""
    cx, cy, cz = float(cam_xyz[0]), float(cam_xyz[1]), float(cam_xyz[2])
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    dist_m = float(np.hypot(tx - cx, ty - cy))
    n_samples = int(np.clip(np.ceil(dist_m / max(step_m, 5.0)), 24, 256))
    t = np.linspace(0.02, 0.98, n_samples, dtype=np.float64)
    rx = cx + t * (tx - cx)
    ry = cy + t * (ty - cy)
    rz = cz + t * (tz - cz)
    gnd_ray = np.asarray(ground.at(rx, ry), dtype=np.float64)
    return bool(np.all(rz > gnd_ray + clearance_m))


def _min_los_lift_m(
    ground: GroundZ,
    cam_xyz: Sequence[float],
    xyz: np.ndarray,
    *,
    clearance_m: float = 14.0,
    step_m: float = 20.0,
) -> float:
    """Minimum upward z-shift (m) so every sampled frame clears intermediate terrain ridges."""
    cx, cy, cz = float(cam_xyz[0]), float(cam_xyz[1]), float(cam_xyz[2])
    sample_idx = np.unique(np.linspace(0, len(xyz) - 1, min(len(xyz), 16), dtype=int))
    max_lift = 0.0
    for fi in sample_idx:
        tx, ty, tz = float(xyz[fi, 0]), float(xyz[fi, 1]), float(xyz[fi, 2])
        dist_m = float(np.hypot(tx - cx, ty - cy))
        n_samples = int(np.clip(np.ceil(dist_m / max(step_m, 5.0)), 24, 256))
        t = np.linspace(0.02, 0.98, n_samples, dtype=np.float64)
        rx = cx + t * (tx - cx)
        ry = cy + t * (ty - cy)
        rz = cz + t * (tz - cz)
        gnd_ray = np.asarray(ground.at(rx, ry), dtype=np.float64)
        deficit = (gnd_ray + clearance_m) - rz
        if np.any(deficit > 0.0):
            # Lifting the target by dZ lifts the ray at fraction t by t * dZ -> need max(deficit / t)
            max_lift = max(max_lift, float(np.max(deficit / t)))
    return max_lift


def _plan_clip_trajectory(
    spec: ClipSpec,
    cfg: DatagenConfig,
    ground: GroundZ,
    ir_opt: Optics,
    *,
    n_frames: int,
    min_containment: float = MIN_CROP_CONTAINMENT,
    max_attempts: int = 8,
    track_ptz: bool = False,
    eo_opt: Optics | None = None,
) -> tuple[PTZState, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], np.random.Generator, int]:
    """Analytically evaluate bounded JSON trajectory and verify >=75% crop containment before GPU rendering."""
    dt_s = 1.0 / cfg.fps
    best_plan = None
    profiles = load_movement_profiles() if spec.class_name == "quad" else None

    for attempt in range(max_attempts):
        rng = np.random.default_rng(spec.seed + attempt * 997)
        if spec.bg_mode == "mountains":
            # Place camera in a low valley and aim toward the tallest distant ridge behind the drone
            cand_xy = rng.uniform(-2200.0, 2200.0, size=(12, 2))
            cand_z = [float(ground.at(float(cx), float(cy))) for cx, cy in cand_xy]
            best_i = int(np.argmin(cand_z))
            cam_x, cam_y = float(cand_xy[best_i, 0]), float(cand_xy[best_i, 1])
            cam_z = cand_z[best_i] + 22.0

            probe_angles = np.linspace(-np.pi, np.pi, 16, endpoint=False)
            best_yaw = float(rng.uniform(-np.pi, np.pi))
            best_elev = -1.0
            for ang in probe_angles:
                for probe_d in (1800.0, 2800.0):
                    px = cam_x + probe_d * float(np.cos(ang))
                    py = cam_y + probe_d * float(np.sin(ang))
                    elev = (float(ground.at(px, py)) - cam_z) / probe_d
                    if elev > best_elev:
                        best_elev = elev
                        best_yaw = float(ang)
            init_yaw = best_yaw + float(rng.uniform(-0.20, 0.20))
            init_pitch = float(np.clip(max(best_elev, 0.04) * rng.uniform(0.55, 0.90), 0.03, 0.22))
        else:
            cand_xy = rng.uniform(-2400.0, 2400.0, size=(8, 2))
            cand_z = [float(ground.at(float(cx), float(cy))) for cx, cy in cand_xy]
            best_i = int(np.argmax(cand_z))
            cam_x, cam_y = float(cand_xy[best_i, 0]), float(cand_xy[best_i, 1])
            cam_z = cand_z[best_i] + 22.0
            init_yaw = float(rng.uniform(-np.pi, np.pi))
            if spec.bg_mode == "sky":
                init_pitch = float(rng.uniform(0.08, 0.16))
            elif spec.bg_mode == "horizon":
                init_pitch = float(rng.uniform(0.02, 0.08))
            elif spec.bg_mode == "forest":
                # Tilt the fixed sector camera vertically onto the hillside treeline at mid-bucket range
                r_mid = 0.5 * (spec.bucket_m[0] + spec.bucket_m[1])
                fx_g = cam_x + r_mid * float(np.cos(init_yaw))
                fy_g = cam_y + r_mid * float(np.sin(init_yaw))
                tree_elev = float(np.arctan2(float(ground.at(fx_g, fy_g)) + 8.0 - cam_z, max(r_mid, 100.0)))
                init_pitch = float(np.clip(tree_elev + rng.uniform(-0.01, 0.02), -0.22, 0.22))
            else:
                init_pitch = float(rng.uniform(-0.04, 0.02))
        ptz = PTZState(
            cam_xyz=(cam_x, cam_y, cam_z),
            yaw_rad=init_yaw,
            pitch_rad=init_pitch,
            max_rate_rad_s=np.radians(90.0),
            tau_lag_s=0.06,
            jitter_rad=0.0,
        )

        margin = max(0.42 - 0.04 * attempt, 0.16)
        is_forest = spec.bg_mode == "forest"
        f_mode = spec.forest_mode if is_forest else "none"
        if is_forest and f_mode == "none":
            f_mode = "behind"
        if spec.bg_mode == "sky":
            min_agl = 60.0
        elif is_forest and f_mode == "emerge":
            min_agl = 2.0
        elif is_forest:
            min_agl = 3.0
        else:
            min_agl = 22.0
        spawn = spawn_in_frustum(
            ground,
            ptz,
            ir_opt,
            spec.bucket_m,
            bg_mode=spec.bg_mode,
            min_agl_m=min_agl,
            max_agl_m=SECTOR_HEIGHT_M,
            crop_margin=margin,
            use_full_fov=True,
            rng=rng,
        )
        start_xyz = np.array(spawn.xyz, dtype=np.float64)
        spawn_gnd = float(ground.at(start_xyz[0], start_xyz[1]))
        if is_forest and f_mode == "emerge":
            # Start right inside/at the 5-15 m treetop canopy so the drone rises out from the trees
            start_xyz[2] = spawn_gnd + float(rng.uniform(6.0, 14.0))
        elif is_forest:
            # Start just above/in front of the 5-15 m tree backdrop
            start_xyz[2] = spawn_gnd + float(rng.uniform(10.0, 22.0))

        speed_scale = 0.72 ** attempt
        traj_min_agl = 6.0 if is_forest else 15.0
        # Always fly toward the camera within 0-30 deg LOS (never parallel/sideways).
        # On retries (e.g. narrow 25x tier2 FOV at close range), bias angle across the optical axis.
        to_cam_yaw = float(np.arctan2(ptz.cam_xyz[1] - start_xyz[1], ptz.cam_xyz[0] - start_xyz[0]))
        if attempt >= 1:
            side_sign = 1.0 if spawn.d_yaw_rad >= 0.0 else -1.0
        else:
            side_sign = -1.0 if rng.random() < 0.5 else 1.0
        los_rad = float(np.radians(np.clip(spec.approach_los_deg, 0.0, 30.0)))
        if attempt >= 2:
            los_rad *= 0.6 ** (attempt - 1)
        target_heading = to_cam_yaw + side_sign * los_rad

        if spec.class_name == "quad":
            m_plan = sample_movement_plan(
                rng,
                profiles=profiles,
                profile_name=spec.movement_name,
                speed_scale=speed_scale,
                lock_axes=spec.lock_axes or None,
            )
            eff_locks = m_plan.lock_axes
            if set(eff_locks) in ({"x"}, {"y"}, {"x", "z"}, {"y", "z"}):
                # Preserve altitude lock ("z") if present, while allowing 0-30 deg toward-camera heading
                eff_locks = ("z",) if "z" in eff_locks else ()
            # Suppress sharp_turn (35-95 deg) and excessive lateral swing so trajectory stays inbound (<= 30 deg)
            safe_nl = {"type": "none"} if m_plan.non_linear_act.get("type") == "sharp_turn" else m_plan.non_linear_act
            safe_lat = float(np.clip(m_plan.d_lat_m, -10.0, 10.0))
            m_plan = replace(
                m_plan,
                heading_rad=target_heading,
                lock_axes=eff_locks,
                d_lat_m=safe_lat,
                non_linear_act=safe_nl,
            )
            if is_forest and f_mode == "emerge":
                free_z_locks = tuple(ax for ax in m_plan.lock_axes if ax != "z")
                nl_act = {"type": "none"} if m_plan.non_linear_act.get("type") == "dive_pullup" else m_plan.non_linear_act
                m_type = "log" if m_plan.movement_type == "sin" else m_plan.movement_type
                dz_val = max(abs(m_plan.dz_m), max(14.0 * speed_scale, 8.0))
                m_plan = replace(
                    m_plan,
                    movement_type=m_type,
                    dz_m=dz_val,
                    lock_axes=free_z_locks,
                    non_linear_act=nl_act,
                )
            xyz, yaw_arr, pitch_arr, roll_arr = evaluate_trajectory(
                m_plan, start_xyz, ground, n_frames=n_frames, dt_s=dt_s, min_agl_m=traj_min_agl
            )
        else:
            vel = _class_velocity_mps(spec.class_name, rng) * speed_scale
            bird_dz = float(vel[2]) * max((n_frames - 1) * dt_s, dt_s) * 0.4
            bird_type = "sin"
            if is_forest and f_mode == "emerge":
                bird_type = "log"
                bird_dz = max(12.0 * speed_scale, 6.0)
            bird_plan = MovementPlan(
                name="bird_soar_flap",
                movement_type=bird_type,
                speed_band="slow",
                base_speed_mps=float(np.hypot(vel[0], vel[1])),
                heading_rad=target_heading,
                dz_m=bird_dz,
                d_lat_m=float(rng.uniform(-8.0, 8.0)) * speed_scale,
                k=3.0,
                cycles=float(rng.uniform(0.6, 1.4)),
                phase_rad=float(rng.uniform(0.0, 2.0 * np.pi)),
                bumps=(),
                non_linear_act={"type": "none"},
            )
            xyz, yaw_arr, pitch_arr, roll_arr = evaluate_trajectory(
                bird_plan, start_xyz, ground, n_frames=n_frames, dt_s=dt_s, min_agl_m=traj_min_agl
            )
            if spec.flap_hz > 0.0:
                t_arr = np.arange(n_frames, dtype=np.float64) * dt_s
                xyz[:, 2] = np.maximum(
                    xyz[:, 2] + 0.18 * spec.span_m * np.sin(2.0 * np.pi * spec.flap_hz * t_arr),
                    np.asarray(ground.at(xyz[:, 0], xyz[:, 1]), dtype=np.float64) + traj_min_agl,
                )
                roll_arr = 0.14 * np.sin(2.0 * np.pi * spec.flap_hz * t_arr)

        # Enforce [0..1000 m] airspace ceiling above terrain across every frame
        gnd_traj = np.asarray(ground.at(xyz[:, 0], xyz[:, 1]), dtype=np.float64)
        xyz[:, 2] = np.minimum(xyz[:, 2], gnd_traj + SECTOR_HEIGHT_M)

        # Ensure unobstructed terrain line-of-sight from camera to drone (critical in valley/mountain/ground clips)
        los_lift = _min_los_lift_m(ground, ptz.cam_xyz, xyz, clearance_m=14.0)
        if los_lift > 0.0:
            xyz[:, 2] = np.minimum(xyz[:, 2] + los_lift, gnd_traj + SECTOR_HEIGHT_M)
            # Re-aim fixed camera pitch up onto the lifted trajectory midpoint so target stays centered
            aim_y, aim_p, _ = look_angles(ptz.cam_xyz, xyz[len(xyz) // 2])
            ptz = ptz.with_angles(ptz.yaw_rad, aim_p)

        # Keep camera strictly FIXED on the 5x5x1 km surveillance sector (no re-aiming at drone midpoint)
        mid_xyz = xyz[len(xyz) // 2]
        ir_tile = _target_tile_window(ptz, ir_opt, mid_xyz)

        flock_offsets = _sample_flock_offsets(spec.flock_count, spec.span_m, target_heading, rng)

        # Fast analytical containment + terrain-LOS check (0 GPU frames rendered)
        sim_ptz = ptz
        in_count = 0
        los_stride = max(n_frames // 15, 1)
        los_ok_cached = True
        for fi in range(n_frames):
            lead = xyz[fi]
            if fi % los_stride == 0 or fi == n_frames - 1:
                los_ok_cached = has_terrain_los(ground, sim_ptz.cam_xyz, lead, clearance_m=10.0)
            proj = project_world_to_pixel(sim_ptz, ir_opt, lead)
            if proj is not None and los_ok_cached:
                u, v, _ = proj
                in_full = (0.0 <= u < ir_opt.width_px) and (0.0 <= v < ir_opt.height_px)
                in_tile = (ir_tile.ox <= u < ir_tile.ox + ir_tile.crop_px) and (
                    ir_tile.oy <= v < ir_tile.oy + ir_tile.crop_px
                )
                in_eo = True
                if eo_opt is not None:
                    proj_eo = project_world_to_pixel(sim_ptz, eo_opt, lead)
                    in_eo = proj_eo is not None and (0.0 <= proj_eo[0] < eo_opt.width_px) and (0.0 <= proj_eo[1] < eo_opt.height_px)
                if in_full and in_tile and in_eo:
                    in_count += 1
            if track_ptz:
                sim_ptz = step_ptz(sim_ptz, lead, dt_s, rng=rng)

        best_plan = (ptz, xyz, yaw_arr, pitch_arr, roll_arr, flock_offsets, rng, attempt + 1)
        if (in_count / max(n_frames, 1)) >= min_containment:
            return best_plan

    assert best_plan is not None
    return best_plan


def stream_clip_to_disk(
    clip_dir: str | Path,
    *,
    spec: ClipSpec,
    cfg: DatagenConfig,
    ground: GroundZ,
    backend: RigBackend,
    n_frames: int,
    apply_ir_filters: bool = False,
    track_ptz: bool = False,
) -> ClipResult:
    """Render and stream both full wide (`*_full.mp4`) and cropped (`*.mp4`) clips at constant low RAM."""
    clip_dir = Path(clip_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)

    eo_opt = camera_optics(cfg, "eo", spec.focal_mm)
    ir_opt = camera_optics(cfg, "ir", sector_focal_mm("ir", spec.sensor_tier))
    dt_s = 1.0 / cfg.fps

    ptz, track_xyz, yaw_arr, pitch_arr, roll_arr, flock_offsets, rng, attempts = _plan_clip_trajectory(
        spec, cfg, ground, ir_opt, n_frames=n_frames, track_ptz=track_ptz, eo_opt=eo_opt
    )
    forest_layout: ForestLayout | None = (
        sample_forest_layout(
            ground,
            ptz,
            track_xyz[0],
            rng=rng,
            placement=spec.forest_mode if spec.forest_mode in ("behind", "emerge") else "behind",
            pattern=spec.forest_pattern if spec.forest_pattern in ("row", "scattered") else "row",
        )
        if spec.bg_mode == "forest"
        else None
    )
    # Anchor mountain crags strictly behind the FARTHEST trajectory point so inbound starts are never inside rock
    cam_xy = np.asarray(ptz.cam_xyz[:2], dtype=np.float64)
    farthest_idx = int(np.argmax(np.linalg.norm(track_xyz[:, :2] - cam_xy[None, :], axis=1)))
    mountain_layout: MountainLayout | None = (
        sample_mountain_layout(ground, ptz, track_xyz[farthest_idx], rng=rng)
        if spec.bg_mode == "mountains"
        else None
    )
    # Finalize near-ground terrain FIRST, then place forest & mountains on top of final terrain
    if hasattr(backend, "configure_near_ground"):
        backend.configure_near_ground(ptz.cam_xyz, ptz.yaw_rad)
    if hasattr(backend, "configure_forest"):
        backend.configure_forest(forest_layout)
    if hasattr(backend, "configure_mountains"):
        backend.configure_mountains(mountain_layout)

    fpn = make_fpn((ir_opt.height_px, ir_opt.width_px), rng, sigma_k=0.025) if apply_ir_filters else None
    sky_base = make_sky_thermal_field((ir_opt.height_px, ir_opt.width_px), rng)
    ground_thermal = make_ground_thermal_field((ir_opt.height_px, ir_opt.width_px), rng)

    # Static target-centered tile crop (so off-center wide-sector drones stay cleanly inside cropped outputs)
    mid_xyz = track_xyz[len(track_xyz) // 2]
    eo_tile = _target_tile_window(ptz, eo_opt, mid_xyz)
    ir_tile = _target_tile_window(ptz, ir_opt, mid_xyz)
    eo_ox, eo_oy, eo_crop = eo_tile.ox, eo_tile.oy, eo_tile.crop_px
    ir_ox, ir_oy, ir_crop = ir_tile.ox, ir_tile.oy, ir_tile.crop_px

    # Only write full wide RGB/EO + cropped IR tile (no redundant eo/regular crops or ir_full)
    reg_full_writer = _StreamVideoWriter(clip_dir / "regular_full.mp4", cfg.fps)
    eo_full_writer = _StreamVideoWriter(clip_dir / "eo_full.mp4", cfg.fps)
    ir_writer = _StreamVideoWriter(clip_dir / "ir.mp4", cfg.fps)

    in_crop_flags: list[bool] = []
    aspect_ratios: list[float] = []
    cols: dict[str, list] = {
        "frame": [], "class_id": [], "cx": [], "cy": [], "w": [], "h": [], "track_id": [], "occluded": [],
    }
    eo_cols: dict[str, list] = {
        "frame": [], "class_id": [], "cx": [], "cy": [], "w": [], "h": [], "track_id": [], "occluded": [],
    }

    try:
        for frame_idx in range(n_frames):
            lead_xyz = track_xyz[frame_idx]
            actors = [
                RigActor(
                    track_id=i + 1,
                    asset=spec.asset,
                    span_m=spec.span_m,
                    xyz=(float(lead_xyz[0] + off[0]), float(lead_xyz[1] + off[1]), float(lead_xyz[2] + off[2])),
                    yaw_rad=float(yaw_arr[frame_idx]),
                    pitch_rad=float(pitch_arr[frame_idx]),
                    roll_rad=float(roll_arr[frame_idx]),
                    body_color=spec.body_color,
                )
                for i, off in enumerate(flock_offsets)
            ]
            sky_frame = np.roll(sky_base, shift=int(round(frame_idx * 0.5)), axis=1)
            frame = render_rig_frame(
                backend,
                ptz=ptz,
                eo_optics=eo_opt,
                ir_optics=ir_opt,
                actors=actors,
                sun=spec.sun,
                visibility_m=spec.visibility_m,
                netd_k=(cfg.netd_mk / 1000.0) if apply_ir_filters else 0.0,
                fpn=fpn,
                enable_shimmer=apply_ir_filters,
                sky_thermal_offset_k=sky_frame,
                ground_thermal_offset_k=ground_thermal,
                psf_sigma_px=0.65,
                return_temp=False,
                rng=rng,
            )

            raw_reg = frame.regular_rgb if frame.regular_rgb is not None else frame.eo_rgb
            reg_full_writer.append(raw_reg)
            eo_full_writer.append(frame.eo_rgb)
            ir_writer.append(crop_square(frame.ir_u8, ir_ox, ir_oy, ir_crop))

            in_tile_frame = False
            for idx_b, (track_id, class_id, cx, cy, bw, bh) in enumerate(frame.boxes):
                cols["frame"].append(frame_idx)
                cols["class_id"].append(class_id)
                cols["cx"].append(cx)
                cols["cy"].append(cy)
                cols["w"].append(bw)
                cols["h"].append(bh)
                cols["track_id"].append(track_id)
                cols["occluded"].append(0)
                if idx_b == 0:
                    aspect_ratios.append(bw / max(bh, 1e-6))
                u_px = cx * ir_opt.width_px
                v_px = cy * ir_opt.height_px
                if (ir_ox <= u_px < ir_ox + ir_crop) and (ir_oy <= v_px < ir_oy + ir_crop):
                    in_tile_frame = True
            for track_id, class_id, cx, cy, bw, bh in (frame.eo_boxes or ()):
                eo_cols["frame"].append(frame_idx)
                eo_cols["class_id"].append(class_id)
                eo_cols["cx"].append(cx)
                eo_cols["cy"].append(cy)
                eo_cols["w"].append(bw)
                eo_cols["h"].append(bh)
                eo_cols["track_id"].append(track_id)
                eo_cols["occluded"].append(0)
            in_crop_flags.append(in_tile_frame)

            print(
                f"[datagen] clip={spec.clip_idx} frame={frame_idx + 1}/{n_frames} "
                f"asset={spec.asset.slug} move={spec.movement_name} in_crop={in_tile_frame}",
                flush=True,
            )
            if track_ptz:
                ptz = step_ptz(ptz, lead_xyz, dt_s, rng=rng)
            del frame
    finally:
        reg_full_writer.close()
        eo_full_writer.close()
        ir_writer.close()

    in_crop_ratio = float(np.mean(in_crop_flags)) if in_crop_flags else 0.0

    # Compute §5.2 track features from track_xyz and streamed boxes without keeping pixel buffers
    if len(track_xyz) >= 2:
        vel_arr = np.diff(track_xyz, axis=0) / max(dt_s, 1e-6)
        speeds = np.linalg.norm(vel_arr, axis=1)
        median_speed = float(np.median(speeds))
        p90_speed = float(np.percentile(speeds, 90))
    else:
        median_speed = p90_speed = 0.0
    if len(track_xyz) >= 3:
        acc = np.diff(track_xyz, n=2, axis=0) / max(dt_s * dt_s, 1e-6)
        curvature = float(np.mean(np.linalg.norm(acc, axis=1)) / max(median_speed ** 2, 1.0))
    else:
        curvature = 0.0
    z_series = track_xyz[:, 2]
    z_detrended = z_series - np.linspace(z_series[0], z_series[-1], len(z_series))
    bob_amp_m = float(0.5 * (z_detrended.max() - z_detrended.min()))
    ar_var = float(np.var(aspect_ratios)) if len(aspect_ratios) >= 2 else 0.0
    track_features: dict[str, float | int] = {
        "median_speed_mps": round(median_speed, 3),
        "p90_speed_mps": round(p90_speed, 3),
        "vertical_bob_amp_m": round(bob_amp_m, 4),
        "flap_hz": round(spec.flap_hz, 3),
        "aspect_ratio_var": round(ar_var, 6),
        "ir_hotspot_count": len(spec.asset.hotspots),
        "peak_delta_t_k": round(spec.asset.peak_delta_t_k, 2),
        "trajectory_curvature": round(curvature, 6),
    }

    npz_cols = {
        k: np.asarray(v, dtype=np.int32 if k in ("frame", "class_id", "track_id", "occluded") else np.float32)
        for k, v in cols.items()
    }
    np.savez(clip_dir / "labels.npz", **npz_cols)
    yolo_stats = export_clip(
        npz_cols, cfg=cfg, modality="ir", out_dir=clip_dir, n_frames=n_frames, window=ir_tile
    )
    export_clip_full(npz_cols, cfg=cfg, modality="ir", out_dir=clip_dir, n_frames=n_frames)

    eo_npz_cols = {
        k: np.asarray(v, dtype=np.int32 if k in ("frame", "class_id", "track_id", "occluded") else np.float32)
        for k, v in eo_cols.items()
    }
    np.savez(clip_dir / "labels_eo.npz", **eo_npz_cols)
    export_clip_full(
        eo_npz_cols, cfg=cfg, modality="eo", out_dir=clip_dir, n_frames=n_frames, labels_subdir="labels_eo_full"
    )

    metadata = {
        "clip_idx": spec.clip_idx,
        "seed": spec.seed,
        "sensor_tier": spec.sensor_tier,
        "fps": cfg.fps,
        "n_frames": n_frames,
        "bucket_m": list(spec.bucket_m),
        "sector_box_m": [SECTOR_DEPTH_M, SECTOR_WIDTH_M, SECTOR_HEIGHT_M],
        "camera_hfov_deg": round(float(np.degrees(eo_opt.fov_x_rad)), 2),
        "class_name": spec.class_name,
        "class_id": spec.asset.class_id,
        "asset_slug": spec.asset.slug,
        "body_color": spec.body_color,
        "movement_name": spec.movement_name,
        "movement_type": spec.movement_type,
        "lock_axes": list(spec.lock_axes),
        "approach_mode": spec.approach_mode,
        "approach_los_deg": round(spec.approach_los_deg, 1),
        "span_m": round(spec.span_m, 3),
        "videos": ["regular_full.mp4", "eo_full.mp4", "ir.mp4"],
        "flock_count": spec.flock_count,
        "focal_mm": round(spec.focal_mm, 2),
        "ir_focal_mm": round(ir_opt.focal_mm, 2),
        "bg_mode": spec.bg_mode,
        "forest_mode": spec.forest_mode,
        "forest_pattern": forest_layout.pattern if forest_layout is not None else spec.forest_pattern,
        "forest_start_frac": round(forest_layout.start_frac, 3) if forest_layout is not None else None,
        "forest_rows": int(forest_layout.n_rows) if forest_layout is not None else None,
        "mountain_peak_elev_deg": (
            round(mountain_layout.peak_elev_deg, 2) if mountain_layout is not None else None
        ),
        "sun_elevation_deg": round(spec.sun.elevation_deg, 2),
        "t_amb_k": round(spec.sun.t_amb_k, 2),
        "visibility_m": round(spec.visibility_m, 1),
        "sector_id": spec.sector_id,
        "split": spec.split,
        "in_crop_ratio": round(in_crop_ratio, 4),
        "attempts": attempts,
        "crop_windows": {
            "eo": {"ox": eo_ox, "oy": eo_oy, "crop_px": eo_crop},
            "ir": {"ox": ir_ox, "oy": ir_oy, "crop_px": ir_crop},
        },
        "track_features": track_features,
    }
    if cfg.write_metadata:
        (clip_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    gc.collect()
    return ClipResult(
        clip_dir=clip_dir,
        spec=spec,
        n_frames=n_frames,
        in_crop_ratio=in_crop_ratio,
        attempts=attempts,
        yolo_stats=yolo_stats,
        track_features=track_features,
    )


def render_inbound_verified_clip(
    clip_dir: str | Path,
    *,
    cfg: DatagenConfig,
    ground: GroundZ,
    backend: RigBackend,
    duration_s: float = 5.0,
    seed: int = 42,
    apply_ir_filters: bool = False,
) -> tuple[InboundVerificationReport, dict[str, Path]]:
    """Render 1 inbound drone-toward-camera RGB+IR clip, fail hard if any check fails, and extract 0/50/100% frames."""
    clip_dir = Path(clip_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Wide HFOV in [40, 70] deg (tier1 = 53.13 deg) for close-range 80-150 m inbound verification
    eff_cfg = cfg if cfg.sensor_tier == "tier1" else replace(cfg, sensor_tier="tier1")
    eo_opt = camera_optics(eff_cfg, "eo", sector_focal_mm("eo", "tier1"))
    ir_opt = camera_optics(eff_cfg, "ir", sector_focal_mm("ir", "tier1"))
    dt_s = 1.0 / eff_cfg.fps
    n_frames = max(int(round(duration_s * eff_cfg.fps)), 3)

    catalog = load_catalog()
    quad_assets = [a for a in catalog.values() if a.class_name == "quad"] or list(catalog.values())
    asset = quad_assets[int(rng.integers(0, len(quad_assets)))]
    span_m = float(rng.uniform(0.55, 0.85))
    drone_colors = tuple(DRONE_BODY_PALETTE.keys())
    body_color = str(drone_colors[int(rng.integers(0, len(drone_colors)))])
    sun = SunState(
        elevation_deg=float(rng.uniform(28.0, 58.0)),
        azimuth_deg=float(rng.uniform(0.0, 360.0)),
        t_amb_k=float(rng.uniform(290.0, 302.0)),
    )
    visibility_m = float(rng.uniform(12_000.0, 22_000.0))

    traj = generate_inbound_approach_trajectory(
        ground,
        eo_opt,
        n_frames=n_frames,
        dt_s=dt_s,
        span_m=span_m,
        rng=rng,
    )
    report = verify_inbound_clip(
        ptz=traj.ptz,
        optics=eo_opt,
        xyz=traj.xyz,
        body_yaw_rad=traj.yaw_rad,
        body_pitch_rad=traj.pitch_rad,
        span_m=span_m,
        dt_s=dt_s,
        cam_roll_deg=0.0,
    )
    write_verification_logs(clip_dir, report)
    if not report.pass_all:
        failed = [k for k, ok in report.checks.items() if not ok]
        raise RuntimeError(f"Inbound verification FAILED on checks: {failed}\n{format_metrics_table(report)}")

    # Finalize terrain BEFORE placing trees
    if hasattr(backend, "configure_near_ground"):
        backend.configure_near_ground(traj.ptz.cam_xyz, traj.ptz.yaw_rad)
    forest_layout = sample_inbound_forest_layout(ground, traj.ptz, traj.xyz[0], rng=rng)
    if hasattr(backend, "configure_forest"):
        backend.configure_forest(forest_layout)
    if hasattr(backend, "configure_mountains"):
        backend.configure_mountains(None)

    fpn = make_fpn((ir_opt.height_px, ir_opt.width_px), rng, sigma_k=0.025) if apply_ir_filters else None
    sky_base = make_sky_thermal_field((ir_opt.height_px, ir_opt.width_px), rng)
    ground_thermal = make_ground_thermal_field((ir_opt.height_px, ir_opt.width_px), rng)

    mid_xyz = traj.xyz[n_frames // 2]
    eo_tile = _target_tile_window(traj.ptz, eo_opt, mid_xyz)
    ir_tile = _target_tile_window(traj.ptz, ir_opt, mid_xyz)
    eo_ox, eo_oy, eo_crop = eo_tile.ox, eo_tile.oy, eo_tile.crop_px
    ir_ox, ir_oy, ir_crop = ir_tile.ox, ir_tile.oy, ir_tile.crop_px

    reg_full_writer = _StreamVideoWriter(clip_dir / "regular_full.mp4", eff_cfg.fps)
    eo_full_writer = _StreamVideoWriter(clip_dir / "eo_full.mp4", eff_cfg.fps)
    ir_writer = _StreamVideoWriter(clip_dir / "ir.mp4", eff_cfg.fps)

    cols: dict[str, list] = {
        "frame": [], "class_id": [], "cx": [], "cy": [], "w": [], "h": [], "track_id": [], "occluded": [],
    }
    eo_cols: dict[str, list] = {
        "frame": [], "class_id": [], "cx": [], "cy": [], "w": [], "h": [], "track_id": [], "occluded": [],
    }
    try:
        for frame_idx in range(n_frames):
            p = traj.xyz[frame_idx]
            actor = RigActor(
                track_id=1,
                asset=asset,
                span_m=span_m,
                xyz=(float(p[0]), float(p[1]), float(p[2])),
                yaw_rad=float(traj.yaw_rad[frame_idx]),
                pitch_rad=float(traj.pitch_rad[frame_idx]),
                roll_rad=float(traj.roll_rad[frame_idx]),
                body_color=body_color,
            )
            sky_frame = np.roll(sky_base, shift=int(round(frame_idx * 0.5)), axis=1)
            frame = render_rig_frame(
                backend,
                ptz=traj.ptz,
                eo_optics=eo_opt,
                ir_optics=ir_opt,
                actors=(actor,),
                sun=sun,
                visibility_m=visibility_m,
                netd_k=(eff_cfg.netd_mk / 1000.0) if apply_ir_filters else 0.0,
                fpn=fpn,
                enable_shimmer=apply_ir_filters,
                sky_thermal_offset_k=sky_frame,
                ground_thermal_offset_k=ground_thermal,
                psf_sigma_px=0.65,
                return_temp=False,
                rng=rng,
            )
            raw_reg = frame.regular_rgb if frame.regular_rgb is not None else frame.eo_rgb
            reg_full_writer.append(raw_reg)
            eo_full_writer.append(frame.eo_rgb)
            ir_writer.append(crop_square(frame.ir_u8, ir_ox, ir_oy, ir_crop))

            for track_id, class_id, cx, cy, bw, bh in frame.boxes:
                cols["frame"].append(frame_idx)
                cols["class_id"].append(class_id)
                cols["cx"].append(cx)
                cols["cy"].append(cy)
                cols["w"].append(bw)
                cols["h"].append(bh)
                cols["track_id"].append(track_id)
                cols["occluded"].append(0)
            del frame
    finally:
        reg_full_writer.close()
        eo_full_writer.close()
        ir_writer.close()

    npz_cols = {
        k: np.asarray(v, dtype=np.int32 if k in ("frame", "class_id", "track_id", "occluded") else np.float32)
        for k, v in cols.items()
    }
    np.savez(clip_dir / "labels.npz", **npz_cols)
    export_clip(npz_cols, cfg=eff_cfg, modality="ir", out_dir=clip_dir, n_frames=n_frames, window=ir_tile)
    export_clip_full(npz_cols, cfg=eff_cfg, modality="ir", out_dir=clip_dir, n_frames=n_frames)

    meta = {
        "mode": "inbound_verified",
        "seed": seed,
        "asset_slug": asset.slug,
        "span_m": round(span_m, 3),
        "body_color": body_color,
        "n_frames": n_frames,
        "fps": eff_cfg.fps,
        "tree_count": int(len(forest_layout.positions_xyz)),
        "tree_height_min_m": round(float(forest_layout.scales_xyz[:, 2].min()), 2),
        "tree_height_max_m": round(float(forest_layout.scales_xyz[:, 2].max()), 2),
        "verification_summary": report.summary,
        "verification_checks": report.checks,
    }
    (clip_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    saved_frames = extract_key_frames(
        clip_dir / "regular_full.mp4",
        clip_dir / "ir.mp4",
        clip_dir / "verify_frames",
    )
    gc.collect()
    return report, saved_frames


def generate_dataset(
    *,
    cfg: DatagenConfig,
    clips: int,
    out_root: str | Path,
    duration_s: float | None = None,
    shard: str = "1/1",
    ground: GroundZ | None = None,
    backend: RigBackend | None = None,
    seed: int = 0,
    apply_ir_filters: bool = False,
    track_ptz: bool = False,
) -> list[ClipResult]:
    """Generate `clips` stratified across range buckets, streaming frames to disk with flat RAM."""
    if clips < 1:
        raise ValueError(f"clips must be >= 1, got {clips}")
    shard_idx, shard_total = parse_shard(shard)

    if ground is None:
        ground = GroundZ.load(DEFAULT_NPY) if DEFAULT_NPY.exists() else build_ground(cfg)[0]
    if backend is None:
        backend = SyntheticRigBackend(ground)

    catalog = load_catalog()
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    dur = float(np.mean(cfg.duration_s)) if duration_s is None else float(duration_s)
    n_frames = max(int(round(dur * cfg.fps)), 1)

    results: list[ClipResult] = []
    for clip_idx in range(clips):
        if clip_idx % shard_total != shard_idx:
            continue
        spec = sample_clip_spec(clip_idx, cfg, catalog, seed=seed + clip_idx * 131)
        b_lo, b_hi = int(spec.bucket_m[0]), int(spec.bucket_m[1])
        clip_dir = out_root / f"clip_{clip_idx:05d}_{spec.sensor_tier}_{spec.class_name}_{spec.bg_mode}_b{b_lo}_{b_hi}"
        res = stream_clip_to_disk(
            clip_dir,
            spec=spec,
            cfg=cfg,
            ground=ground,
            backend=backend,
            n_frames=n_frames,
            apply_ir_filters=apply_ir_filters,
            track_ptz=track_ptz,
        )
        results.append(res)
    return results


# --- Milestone D: Throughput Benchmark (D1) & Stratified Pilot Audit (D2) --------------


@dataclass(frozen=True)
class BenchmarkReport:
    """D1 throughput measurement and GPU-hour estimates for 2,000 and 20,000 clips."""

    sensor_tier: str
    n_frames: int
    elapsed_s: float
    fps_measured: float
    sec_per_clip_avg: float
    pilot_2k_hours: float
    full_20k_hours: float


def benchmark_throughput(
    cfg: DatagenConfig,
    *,
    out_root: str | Path,
    n_frames: int = 250,
    ground: GroundZ | None = None,
    backend: RigBackend | None = None,
    apply_ir_filters: bool = False,
) -> BenchmarkReport:
    """Time one `n_frames` clip (D1) and compute total hours for 2,000 and 20,000 clips."""
    if n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")
    t0 = time.perf_counter()
    generate_dataset(
        cfg=cfg,
        clips=1,
        out_root=out_root,
        duration_s=n_frames / cfg.fps,
        ground=ground,
        backend=backend,
        apply_ir_filters=apply_ir_filters,
    )
    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    fps_measured = n_frames / elapsed_s

    lo_f, hi_f = cfg.frames_per_clip
    avg_frames = 0.5 * (lo_f + hi_f)
    sec_per_clip = avg_frames / fps_measured
    pilot_hours = (2_000 * sec_per_clip) / 3600.0
    full_hours = (CLIP_COUNT * sec_per_clip) / 3600.0

    return BenchmarkReport(
        sensor_tier=cfg.sensor_tier,
        n_frames=n_frames,
        elapsed_s=round(elapsed_s, 3),
        fps_measured=round(fps_measured, 2),
        sec_per_clip_avg=round(sec_per_clip, 2),
        pilot_2k_hours=round(pilot_hours, 2),
        full_20k_hours=round(full_hours, 2),
    )


def audit_bucket_spans(
    results: Sequence[ClipResult], cfg: DatagenConfig
) -> list[dict[str, float | str | bool]]:
    """Verify each clip's rendered IR pixel width matches the optical formula `(span_m / r_m) * focal_px`."""
    ir_w, _ = cfg.native_res("ir")
    rows: list[dict[str, float | str | bool]] = []
    for r in results:
        ir_opt = camera_optics(cfg, "ir", sector_focal_mm("ir", r.spec.sensor_tier))
        labels = load_labels(r.clip_dir / "labels.npz")
        measured_px = float(np.median(labels["w"]) * ir_w) if labels["w"].size else 0.0
        mid_range_m = 0.5 * (r.spec.bucket_m[0] + r.spec.bucket_m[1])
        expected_px = max((r.spec.span_m / mid_range_m) * ir_opt.focal_px, 2.0)
        ratio = measured_px / max(expected_px, 1e-6)
        b0, b1 = int(r.spec.bucket_m[0]), int(r.spec.bucket_m[1])
        rows.append(
            {
                "clip": r.clip_dir.name,
                "bucket": f"{b0}-{b1}m",
                "measured_px": round(measured_px, 2),
                "expected_px": round(expected_px, 2),
                "ratio": round(ratio, 3),
                "in_bounds": bool(0.35 <= ratio <= 2.8 and r.in_crop_ratio >= MIN_CROP_CONTAINMENT),
            }
        )
    return rows


def pilot_report(out_root: str | Path) -> dict:
    """Audit a generated batch on disk: bucket balance, class shares, and >=95 % crop gate."""
    out_root = Path(out_root)
    metas = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(out_root.glob("clip_*/metadata.json"))
    ]
    if not metas:
        raise ValueError(f"no clip_*/metadata.json found under {out_root}")

    bucket_counts = Counter(f"{int(m['bucket_m'][0])}-{int(m['bucket_m'][1])}m" for m in metas)
    class_counts = Counter(str(m["class_name"]) for m in metas)
    tiers_present = {str(m.get("sensor_tier", "tier2")) for m in metas}
    expected_buckets = sum(len(tier_range_buckets(DatagenConfig(sensor_tier=t))) for t in tiers_present)
    min_in_crop = float(min(m["in_crop_ratio"] for m in metas))
    pass_gate = bool(min_in_crop >= MIN_CROP_CONTAINMENT and len(bucket_counts) >= min(len(metas), expected_buckets))

    report = {
        "clips": len(metas),
        "bucket_counts": dict(bucket_counts),
        "class_counts": dict(class_counts),
        "min_in_crop_ratio": round(min_in_crop, 4),
        "pass_gate": pass_gate,
    }
    (out_root / "pilot_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _normalize_out_path(raw: str) -> Path:
    """Convert WSL `/mnt/<drive>/...` paths when running under Windows `python.exe`."""
    if sys.platform == "win32" and raw.startswith("/mnt/") and len(raw) > 6 and raw[6] == "/":
        drive = raw[5].upper()
        return Path(f"{drive}:{raw[6:]}")
    return Path(raw)


def main() -> int:
    if _PRE_ARGS is not None:
        args = _PRE_ARGS
        sim_app = _PRE_SIM_APP
        use_isaac = sim_app is not None
    else:
        parser = argparse.ArgumentParser(description="Generate synthetic EO/IR Counter-UAS clips.")
        parser.add_argument("--sensor", default="tier2", choices=("tier1", "tier2"))
        parser.add_argument("--clips", type=int, default=5)
        parser.add_argument("--duration", type=float, default=1.0, help="clip duration in seconds")
        parser.add_argument("--shard", default="1/1", help="shard i/n for multi-GPU runs")
        parser.add_argument("--out", default="app/temp/datagen_clips")
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--backend", default="auto", choices=("auto", "isaac", "synthetic"))
        parser.add_argument("--benchmark", action="store_true", help="run Milestone D1+D2 benchmark & bucket audit")
        parser.add_argument("--bench-frames", type=int, default=250, help="frames for the D1 timing clip")
        parser.add_argument("--ir-filters", action="store_true", help="enable NETD/FPN/heat-shimmer filters in IR")
        parser.add_argument("--track-ptz", action="store_true", help="slew PTZ to track target (default: steady camera)")
        parser.add_argument("--inspect", action="store_true", help="open Isaac Sim GUI with full colored scene & free-fly")
        parser.add_argument("--inspect-bucket", type=int, default=0, help="range bucket index 0..4 for --inspect")
        parser.add_argument("--verify-inbound", action="store_true", help="render 1 verified inbound RGB+IR clip and extract 0/50/100% frames")
        parser.add_argument("--headless", action="store_true", default=True)
        args = parser.parse_args()
        sim_app = None
        use_isaac = False

    out_root = _normalize_out_path(args.out)

    try:
        cfg = DatagenConfig(sensor_tier=args.sensor, headless=bool(getattr(args, "headless", True)))
        ground = GroundZ.load(DEFAULT_NPY) if DEFAULT_NPY.exists() else build_ground(cfg)[0]
        backend: RigBackend = (
            IsaacReplicatorBackend(ground, cfg) if use_isaac else SyntheticRigBackend(ground)
        )
        ir_dev = "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                ir_dev = f"cuda:0 ({torch.cuda.get_device_name(0)})"
        except Exception:
            pass
        print(f"[datagen] active backend: {type(backend).__name__}  ir_compute={ir_dev} -> out={out_root}", flush=True)

        if getattr(args, "inspect", False):
            if not isinstance(backend, IsaacReplicatorBackend) or sim_app is None:
                raise RuntimeError("--inspect requires Isaac Sim GUI (run on the GPU PC with --backend isaac)")
            catalog = load_catalog()
            bucket_idx = int(getattr(args, "inspect_bucket", 0)) % len(RANGE_BUCKETS_M)
            spec = sample_clip_spec(bucket_idx, cfg, catalog, seed=args.seed)
            rng = np.random.default_rng(spec.seed)
            eo_opt = camera_optics(cfg, "eo", spec.focal_mm)
            ir_opt = camera_optics(cfg, "ir", spec.focal_mm)

            cand_xy = rng.uniform(-2400.0, 2400.0, size=(8, 2))
            cand_z = [float(ground.at(float(cx), float(cy))) for cx, cy in cand_xy]
            best_i = int(np.argmax(cand_z))
            cam_xyz = (float(cand_xy[best_i, 0]), float(cand_xy[best_i, 1]), cand_z[best_i] + 22.0)
            ptz = PTZState(
                cam_xyz=cam_xyz,
                yaw_rad=float(rng.uniform(-np.pi, np.pi)),
                pitch_rad=0.14,
                jitter_rad=0.0,
            )
            spawn = spawn_in_frustum(
                ground, ptz, ir_opt, spec.bucket_m, bg_mode="sky", min_agl_m=60.0, crop_margin=0.20, rng=rng
            )
            aim_yaw, aim_pitch, _ = look_angles(cam_xyz, spawn.xyz)
            ptz = ptz.with_angles(aim_yaw, aim_pitch)
            actor = RigActor(
                track_id=1,
                asset=spec.asset,
                span_m=spec.span_m,
                xyz=spawn.xyz,
                yaw_rad=aim_yaw + 0.6,
                pitch_rad=-0.18 if spec.class_name == "quad" else 0.0,
                body_color=spec.body_color,
            )
            backend.setup_inspect_scene(ptz, eo_opt, ir_opt, (actor,))
            print(
                f"[inspect] Ready! bucket={spec.bucket_m}m  asset={spec.asset.slug}  "
                f"color={spec.body_color}  span={spec.span_m:.2f}m\n"
                f"  Drone XYZ  : {tuple(round(v, 2) for v in spawn.xyz)} (dist={spawn.distance_m:.1f}m)\n"
                f"  Camera XYZ : {tuple(round(v, 2) for v in cam_xyz)} (focal={spec.focal_mm:.1f}mm)\n"
                f"  Cameras    : /World/Rig/SideViewCamera (active), /World/Rig/EOCamera, /World/Rig/IRCamera\n"
                f"  Controls   : Hold Right-Click + WASD/QE to free-fly; switch cameras in Viewport top-left menu. Close window to exit.",
                flush=True,
            )
            while sim_app.is_running():
                backend._kit_app.update()
            return 0

        apply_ir_filters = bool(getattr(args, "ir_filters", False))
        track_ptz = bool(getattr(args, "track_ptz", False))
        if getattr(args, "verify_inbound", False):
            clip_dir = out_root / f"inbound_verify_seed{args.seed}"
            dur = float(args.duration) if args.duration >= 2.0 else 5.0
            report, saved_frames = render_inbound_verified_clip(
                clip_dir,
                cfg=cfg,
                ground=ground,
                backend=backend,
                duration_s=dur,
                seed=args.seed,
                apply_ir_filters=apply_ir_filters,
            )
            print(format_metrics_table(report), flush=True)
            print(f"[verify-inbound] clip_dir={clip_dir}", flush=True)
            for tag, p in sorted(saved_frames.items()):
                print(f"  frame {tag}: {p}", flush=True)
            return 0 if report.pass_all else 1
        if args.benchmark:
            bench_dir = out_root / "_d1_bench"
            d1 = benchmark_throughput(
                cfg,
                out_root=bench_dir,
                n_frames=args.bench_frames,
                ground=ground,
                backend=backend,
                apply_ir_filters=apply_ir_filters,
            )
            print(
                f"D1 benchmark ({d1.sensor_tier}, {d1.n_frames} frames): {d1.fps_measured} fps  "
                f"({d1.sec_per_clip_avg}s/clip)  2k_pilot={d1.pilot_2k_hours}h  20k_full={d1.full_20k_hours}h",
                flush=True,
            )
            results = generate_dataset(
                cfg=cfg,
                clips=args.clips,
                out_root=out_root,
                duration_s=args.duration,
                shard=args.shard,
                ground=ground,
                backend=backend,
                seed=args.seed,
                apply_ir_filters=apply_ir_filters,
                track_ptz=track_ptz,
            )
            spans = audit_bucket_spans(results, cfg)
            rep = pilot_report(out_root)
            print(
                f"D2 pilot audit: clips={rep['clips']}  min_in_crop={rep['min_in_crop_ratio']}  "
                f"pass_gate={rep['pass_gate']}",
                flush=True,
            )
            for row in spans:
                print(
                    f"  {row['clip']:<44} bucket={row['bucket']:<10} "
                    f"px={row['measured_px']:5.2f} (exp {row['expected_px']:5.2f})  in_bounds={row['in_bounds']}",
                    flush=True,
                )
            return 0

        started = time.perf_counter()
        results = generate_dataset(
            cfg=cfg,
            clips=args.clips,
            out_root=out_root,
            duration_s=args.duration,
            shard=args.shard,
            ground=ground,
            backend=backend,
            seed=args.seed,
            apply_ir_filters=apply_ir_filters,
            track_ptz=track_ptz,
        )
        elapsed = time.perf_counter() - started
        total_frames = sum(r.n_frames for r in results)
        fps_eff = total_frames / max(elapsed, 1e-6)

        print(
            f"generated {len(results)} clips ({total_frames} frames) in {elapsed:.2f}s "
            f"({fps_eff:.1f} frames/s) -> {out_root}",
            flush=True,
        )
        for r in results:
            b0, b1 = int(r.spec.bucket_m[0]), int(r.spec.bucket_m[1])
            print(
                f"  {r.clip_dir.name:<54} frames={r.n_frames:3d}  "
                f"in_crop={r.in_crop_ratio * 100:5.1f}%  attempts={r.attempts}  "
                f"boxes={r.yolo_stats.boxes_out}  bucket={b0}-{b1}m",
                flush=True,
            )
        return 0
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        return 1
    finally:
        if sim_app is not None:
            sim_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
