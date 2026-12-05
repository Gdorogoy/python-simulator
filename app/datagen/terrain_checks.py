"""Terrain vs camera visibility checks (5x5 ray grid, per-frame LOS occlusion, elevation rule, ridge clearance).

Prevents tall heightfield ridges (0-850 m in `ground_z.npy`) from filling the camera frame
or hiding the target when `bg_mode != "mountains"`.

Checks enforced on every clip:
  - Check 2 (5x5 ray grid): cast 5x5 rays across the real HFOV x VFOV; fail if terrain is
    hit before target range on > 20% of rays.
  - Check 3 (per-frame LOS occlusion): raycast camera -> target every frame; fail if any
    frame hits terrain before reaching the target.
  - Check 4 (elevation rule, non-mountain clips): max terrain elevation angle along the view
    direction must stay below the frame bottom edge (`pitch_deg - max(2.0, 0.5 * vfov_deg)`).
  - Check 5 (mountain clips): when `bg_mode == "mountains"`, target stays above the ridge
    line against the sky and mountain peaks stay outside the target's pixel path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from app.datagen.rig import MountainLayout, Optics, PTZState, look_angles, project_world_to_pixel
from app.datagen.terrain_builder import GroundZ


@dataclass(frozen=True)
class TerrainVisibilityReport:
    """Result of Checks 2-5 for one planned clip."""

    pass_all: bool
    checks: dict[str, bool]
    ray_grid_hit_before_target_frac: float
    ray_grid_distances_m: tuple[float, ...]
    occluded_frames: int
    min_los_clearance_m: float
    max_terrain_elev_deg: float
    frame_bottom_elev_deg: float
    cam_pitch_deg: float
    target_min_above_ridge_deg: float | None = None
    mountain_peak_in_path: bool = False


def raycast_terrain_distance(
    ground: GroundZ,
    origin_xyz: np.ndarray,
    dir_hat: np.ndarray,
    *,
    max_dist_m: float = 5500.0,
    step_m: float = 15.0,
    start_dist_m: float = 20.0,
) -> float:
    """March a ray from `origin_xyz` along unit `dir_hat` and return first terrain hit distance (or `inf`)."""
    if max_dist_m <= start_dist_m:
        return float("inf")
    n_steps = max(int(np.ceil((max_dist_m - start_dist_m) / step_m)) + 1, 2)
    ds = np.linspace(start_dist_m, max_dist_m, n_steps, dtype=np.float64)
    pts = origin_xyz[None, :] + ds[:, None] * dir_hat[None, :]
    gnd_z = np.asarray(ground.at(pts[:, 0], pts[:, 1]), dtype=np.float64)
    hits = np.flatnonzero(pts[:, 2] <= gnd_z)
    if hits.size == 0:
        return float("inf")
    return float(ds[int(hits[0])])


def raycast_frame_grid_5x5(
    ground: GroundZ,
    ptz: PTZState,
    optics: Optics,
    *,
    target_range_m: float,
    max_dist_m: float | None = None,
    step_m: float = 15.0,
) -> tuple[np.ndarray, float]:
    """Cast a 5x5 ray grid across the camera's real HFOV x VFOV and return (25 distances, frac < target_range_m)."""
    cam = np.asarray(ptz.cam_xyz, dtype=np.float64)
    # Build camera basis (forward, right, up) with roll == 0
    cy, sy = float(np.cos(ptz.yaw_rad)), float(np.sin(ptz.yaw_rad))
    cp, sp = float(np.cos(ptz.pitch_rad)), float(np.sin(ptz.pitch_rad))
    fwd = np.array([cp * cy, cp * sy, sp], dtype=np.float64)
    right = np.array([sy, -cy, 0.0], dtype=np.float64)
    up = np.cross(right, fwd)
    up /= max(float(np.linalg.norm(up)), 1e-9)

    half_tan_x = float(np.tan(0.5 * optics.fov_x_rad))
    half_tan_y = float(np.tan(0.5 * optics.fov_y_rad))
    # 5x5 evenly spaced across the full frame (-0.95..+0.95 to stay inside active pixels)
    grid_vals = np.linspace(-0.95, 0.95, 5, dtype=np.float64)
    march_max = float(max(target_range_m + 50.0, 500.0) if max_dist_m is None else max_dist_m)

    dists = np.empty(25, dtype=np.float64)
    idx = 0
    for gy in grid_vals:
        for gx in grid_vals:
            v = fwd + (gx * half_tan_x) * right + (gy * half_tan_y) * up
            v /= max(float(np.linalg.norm(v)), 1e-9)
            dists[idx] = raycast_terrain_distance(ground, cam, v, max_dist_m=march_max, step_m=step_m)
            idx += 1

    hit_before_frac = float(np.mean(dists < (target_range_m - 10.0)))
    return dists, hit_before_frac


def check_target_los_occlusion(
    ground: GroundZ,
    ptz: PTZState,
    track_xyz: np.ndarray,
    *,
    samples_per_ray: int = 80,
    clearance_m: float = 0.5,
) -> tuple[int, float]:
    """Raycast camera -> target for EVERY frame. Returns (n_occluded_frames, min_clearance_m)."""
    cam = np.asarray(ptz.cam_xyz, dtype=np.float64)
    xyz = np.asarray(track_xyz, dtype=np.float64)
    ts = np.linspace(0.015, 0.985, samples_per_ray, dtype=np.float64)

    occluded = 0
    min_clear = float("inf")
    for p in xyz:
        pts = cam[None, :] + ts[:, None] * (p - cam)[None, :]
        gnd = np.asarray(ground.at(pts[:, 0], pts[:, 1]), dtype=np.float64)
        clr = float((pts[:, 2] - gnd).min())
        if clr < min_clear:
            min_clear = clr
        if clr <= clearance_m:
            occluded += 1
    return occluded, min_clear


def max_terrain_elevation_along_view(
    ground: GroundZ,
    ptz: PTZState,
    optics: Optics,
    *,
    max_dist_m: float = 4800.0,
    min_dist_m: float = 40.0,
    n_dist: int = 160,
) -> float:
    """Max terrain elevation angle (deg) across the camera horizontal view wedge `[yaw - HFOV/2, yaw + HFOV/2]`."""
    cam = np.asarray(ptz.cam_xyz, dtype=np.float64)
    ds = np.linspace(min_dist_m, max_dist_m, n_dist, dtype=np.float64)
    yaw_offs = np.linspace(-0.5 * optics.fov_x_rad, 0.5 * optics.fov_x_rad, 5, dtype=np.float64)

    max_elev_deg = -90.0
    for dy in yaw_offs:
        ang = ptz.yaw_rad + float(dy)
        px = cam[0] + ds * np.cos(ang)
        py = cam[1] + ds * np.sin(ang)
        gz = np.asarray(ground.at(px, py), dtype=np.float64)
        elev = np.degrees(np.arctan2(gz - cam[2], ds))
        e_max = float(elev.max())
        if e_max > max_elev_deg:
            max_elev_deg = e_max
    return max_elev_deg


def verify_clip_terrain_visibility(
    ground: GroundZ,
    ptz: PTZState,
    optics: Optics,
    track_xyz: np.ndarray,
    *,
    is_mountain_mode: bool = False,
    mountain_layout: MountainLayout | None = None,
    max_ray_hit_frac: float = 0.20,
    bottom_margin_deg: float = 2.0,
) -> TerrainVisibilityReport:
    """Run Checks 2, 3, 4 (and Check 5 if `is_mountain_mode`) for a planned clip."""
    cam = np.asarray(ptz.cam_xyz, dtype=np.float64)
    xyz = np.asarray(track_xyz, dtype=np.float64)
    ranges = np.linalg.norm(xyz - cam[None, :], axis=1)
    min_tgt_range = float(ranges.min())
    max_tgt_range = float(ranges.max())

    # Check 2: 5x5 ray grid across real HFOV x VFOV
    dists, hit_frac = raycast_frame_grid_5x5(
        ground, ptz, optics, target_range_m=min_tgt_range, max_dist_m=max_tgt_range + 100.0
    )
    check_grid = bool(hit_frac <= max_ray_hit_frac)

    # Check 3: Per-frame camera -> target LOS occlusion
    occluded_frames, min_clear_m = check_target_los_occlusion(ground, ptz, xyz)
    check_los = bool(occluded_frames == 0)

    # Check 4: Elevation rule — terrain along view direction must stay below frame bottom edge
    cam_pitch_deg = float(np.degrees(ptz.pitch_rad))
    half_vfov_deg = 0.5 * float(np.degrees(optics.fov_y_rad))
    # Use the stricter of 2.0 deg or 0.5 * VFOV for frame bottom edge threshold
    edge_offset_deg = max(bottom_margin_deg, half_vfov_deg) if half_vfov_deg <= 2.5 else half_vfov_deg
    frame_bottom_deg = cam_pitch_deg - edge_offset_deg
    max_terr_elev_deg = max_terrain_elevation_along_view(
        ground, ptz, optics, max_dist_m=min(max_tgt_range + 400.0, 5000.0)
    )
    check_elev = True if is_mountain_mode else bool(max_terr_elev_deg < frame_bottom_deg)

    # Check 5: Mountain mode only — target must stay above ridge line (against sky) & peaks outside target pixel path
    target_min_above_ridge_deg: float | None = None
    peak_in_path = False
    check_mountain = True
    if is_mountain_mode:
        # Target elevation vs terrain ridge elevation along every target frame ray
        ds_probe = np.linspace(50.0, 4800.0, 120, dtype=np.float64)
        margins: list[float] = []
        for p in xyz[:: max(len(xyz) // 15, 1)]:
            tyaw, tpitch, _ = look_angles(cam, p)
            px = cam[0] + ds_probe * np.cos(tyaw)
            py = cam[1] + ds_probe * np.sin(tyaw)
            gz = np.asarray(ground.at(px, py), dtype=np.float64)
            ridge_deg = float(np.degrees(np.arctan2(gz - cam[2], ds_probe)).max())
            margins.append(float(np.degrees(tpitch)) - ridge_deg)
        target_min_above_ridge_deg = round(min(margins), 3) if margins else 0.0

        # Check mountain crag summits stay outside target's projected pixel path
        if mountain_layout is not None and len(mountain_layout.positions_xyz) > 0:
            tgt_uv = []
            for p in xyz[:: max(len(xyz) // 25, 1)]:
                pr = project_world_to_pixel(ptz, optics, p)
                if pr is not None:
                    tgt_uv.append((pr[0], pr[1]))
            if tgt_uv:
                tgt_arr = np.asarray(tgt_uv, dtype=np.float64)
                min_px_dist = max(0.05 * optics.width_px, 24.0)
                for i in range(len(mountain_layout.positions_xyz)):
                    base = mountain_layout.positions_xyz[i].astype(np.float64)
                    summit = base + np.array([0.0, 0.0, 100.0 * float(mountain_layout.scales_xyz[i, 2])])
                    pr_s = project_world_to_pixel(ptz, optics, summit)
                    if pr_s is not None:
                        d_px = np.hypot(tgt_arr[:, 0] - pr_s[0], tgt_arr[:, 1] - pr_s[1])
                        if float(d_px.min()) < min_px_dist:
                            peak_in_path = True
                            break
        check_mountain = bool((target_min_above_ridge_deg or 0.0) > 0.15 and not peak_in_path)

    checks = {
        "ray_grid_5x5_terrain_lt_20pct": check_grid,
        "target_los_unoccluded_all_frames": check_los,
        "terrain_below_frame_bottom_edge": check_elev,
        "mountain_ridge_and_path_clear": check_mountain,
    }
    return TerrainVisibilityReport(
        pass_all=all(checks.values()),
        checks=checks,
        ray_grid_hit_before_target_frac=round(hit_frac, 4),
        ray_grid_distances_m=tuple(round(float(d), 1) if np.isfinite(d) else -1.0 for d in dists),
        occluded_frames=occluded_frames,
        min_los_clearance_m=round(min_clear_m, 2),
        max_terrain_elev_deg=round(max_terr_elev_deg, 2),
        frame_bottom_elev_deg=round(frame_bottom_deg, 2),
        cam_pitch_deg=round(cam_pitch_deg, 2),
        target_min_above_ridge_deg=target_min_above_ridge_deg,
        mountain_peak_in_path=peak_in_path,
    )


def export_marked_key_frames(
    video_path: str | Path,
    labels_npz: str | Path,
    out_dir: str | Path,
    *,
    prefix: str = "eo_marked",
) -> dict[str, Path]:
    """Extract frames 0%, 50%, 100% from `video_path` and draw a bright target marker box + crosshair."""
    import imageio.v3 as iio

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames = list(iio.imiter(Path(video_path)))
    if not frames:
        raise RuntimeError(f"no frames decoded from {video_path}")
    labels = np.load(Path(labels_npz))
    f_arr = labels["frame"]
    cx_arr = labels["cx"]
    cy_arr = labels["cy"]
    w_arr = labels["w"]
    h_arr = labels["h"]

    n = len(frames)
    picks = (("000", 0), ("050", n // 2), ("100", n - 1))
    saved: dict[str, Path] = {}
    for tag, fi in picks:
        img = np.asarray(frames[fi], dtype=np.uint8).copy()
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        H, W = img.shape[:2]
        idxs = np.flatnonzero(f_arr == fi)
        for j in idxs:
            uc = int(round(float(cx_arr[j]) * W))
            vc = int(round(float(cy_arr[j]) * H))
            bw = max(int(round(float(w_arr[j]) * W)), 18)
            bh = max(int(round(float(h_arr[j]) * H)), 18)
            x1, x2 = max(uc - bw // 2, 0), min(uc + bw // 2, W - 1)
            y1, y2 = max(vc - bh // 2, 0), min(vc + bh // 2, H - 1)
            # Draw 2 px bright red bounding box + 10 px crosshair
            col = np.array([255, 40, 40], dtype=np.uint8)
            img[max(y1 - 1, 0) : min(y1 + 2, H), x1 : x2 + 1] = col
            img[max(y2 - 1, 0) : min(y2 + 2, H), x1 : x2 + 1] = col
            img[y1 : y2 + 1, max(x1 - 1, 0) : min(x1 + 2, W)] = col
            img[y1 : y2 + 1, max(x2 - 1, 0) : min(x2 + 2, W)] = col
            img[max(vc - 1, 0) : min(vc + 2, H), max(uc - 14, 0) : min(uc + 15, W)] = col
            img[max(vc - 14, 0) : min(vc + 15, H), max(uc - 1, 0) : min(uc + 2, W)] = col
        dst = out / f"{prefix}_{tag}.png"
        iio.imwrite(dst, img)
        saved[f"{prefix}_{tag}"] = dst
    return saved
