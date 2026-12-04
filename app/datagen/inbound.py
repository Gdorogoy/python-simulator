"""Close-range inbound drone-toward-camera generator & strict per-frame verifier.

Enforces real Counter-UAS inbound geometry:
  - Camera fixed (roll == 0, pitch in [0, 10] deg, HFOV in [40, 70] deg)
  - Drone spawns at R0 in [80, 150] m, lateral offset <= 15 deg off camera axis
  - Velocity aims at camera + 0..5 m offset: alpha in [0, 30] deg, closing speed in [3, 10] m/s
  - Range strictly decreasing, pixel size s = f*D/R growing, bearing rate < 3 deg/s
  - Drone body yaw follows velocity (< 15 deg error), forward nose-down pitch 5-15 deg
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from app.datagen.rig import Optics, PTZState, look_angles, project_world_to_pixel
from app.datagen.terrain_builder import GroundZ


@dataclass(frozen=True)
class InboundTrajectory:
    """Verified inbound drone trajectory + fixed camera pose."""

    ptz: PTZState
    xyz: np.ndarray          # (N, 3) float64 world positions
    yaw_rad: np.ndarray      # (N,) float64 body yaw (follows velocity toward camera)
    pitch_rad: np.ndarray    # (N,) float64 body forward pitch (5-15 deg nose-down)
    roll_rad: np.ndarray     # (N,) float64 body roll wobble
    r0_m: float
    aim_offset_m: float
    closing_speed_mps: float


@dataclass(frozen=True)
class InboundVerificationReport:
    """Per-frame metrics and hard pass/fail checks for an inbound clip."""

    pass_all: bool
    checks: dict[str, bool]
    summary: dict[str, float | int | bool]
    per_frame: list[dict[str, float | int]]


def _wrap_pi(a: np.ndarray | float) -> np.ndarray | float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def generate_inbound_approach_trajectory(
    ground: GroundZ,
    optics: Optics,
    *,
    n_frames: int,
    dt_s: float,
    span_m: float,
    rng: np.random.Generator,
    r0_range_m: tuple[float, float] = (80.0, 150.0),
    max_lat_deg: float = 15.0,
    aim_offset_range_m: tuple[float, float] = (0.0, 5.0),
    closing_speed_range_mps: tuple[float, float] = (3.5, 9.5),
    cam_pitch_range_deg: tuple[float, float] = (0.5, 5.0),
) -> InboundTrajectory:
    """Generate a physically verified drone-toward-camera trajectory with fixed level camera."""
    if n_frames < 2:
        raise ValueError(f"n_frames must be >= 2, got {n_frames}")

    dur_s = (n_frames - 1) * dt_s
    t = np.arange(n_frames, dtype=np.float64) * dt_s

    for _attempt in range(64):
        # Pick a gentle slope/plateau camera post + forward corridor so horizon stays in middle/upper third
        cam_x = float(rng.uniform(-1800.0, 1800.0))
        cam_y = float(rng.uniform(-1800.0, 1800.0))
        cam_gnd = float(ground.at(cam_x, cam_y))
        cam_z = cam_gnd + float(rng.uniform(2.2, 4.0))
        cam_xyz = np.array([cam_x, cam_y, cam_z], dtype=np.float64)

        # Probe 12 azimuths and pick one looking over gentle/slightly-downhill terrain (no steep cliff in front)
        probe_dists = np.array([25.0, 50.0, 90.0, 140.0, 190.0], dtype=np.float64)
        base_yaw = float(rng.uniform(-np.pi, np.pi))
        best_yaw = base_yaw
        best_rise = 1e9
        for k in range(12):
            cand_yaw = base_yaw + k * (2.0 * np.pi / 12.0)
            px = cam_x + probe_dists * np.cos(cand_yaw)
            py = cam_y + probe_dists * np.sin(cand_yaw)
            dz = np.asarray(ground.at(px, py), dtype=np.float64) - cam_gnd
            score = float(max(dz.max(), 0.0) + 0.35 * np.abs(dz).mean())
            if score < best_rise:
                best_rise = score
                best_yaw = cand_yaw
        if best_rise > 4.0 and _attempt < 48:
            continue
        cam_yaw = float(((best_yaw + np.pi) % (2.0 * np.pi)) - np.pi)
        cam_pitch_deg = float(rng.uniform(*cam_pitch_range_deg))
        cam_pitch = float(np.radians(cam_pitch_deg))
        ptz = PTZState(
            cam_xyz=(cam_x, cam_y, cam_z),
            yaw_rad=cam_yaw,
            pitch_rad=cam_pitch,
            max_rate_rad_s=np.radians(90.0),
            tau_lag_s=0.06,
            jitter_rad=0.0,
        )

        # Spawn drone at R0 in [80, 150] m, lateral offset <= 15 deg off camera axis
        r0_m = float(rng.uniform(*r0_range_m))
        lat_deg = float(rng.uniform(-max_lat_deg, max_lat_deg))
        elev_deg = float(rng.uniform(cam_pitch_deg + 1.5, min(cam_pitch_deg + 9.0, 14.0)))
        ray_yaw = cam_yaw + float(np.radians(lat_deg))
        ray_pitch = float(np.radians(elev_deg))
        horiz0 = r0_m * float(np.cos(ray_pitch))
        sx = cam_x + horiz0 * float(np.cos(ray_yaw))
        sy = cam_y + horiz0 * float(np.sin(ray_yaw))
        sgnd = float(ground.at(sx, sy))
        sz = max(cam_z + r0_m * float(np.sin(ray_pitch)), sgnd + 8.0)
        start_xyz = np.array([sx, sy, sz], dtype=np.float64)
        actual_r0 = float(np.linalg.norm(start_xyz - cam_xyz))
        if not (r0_range_m[0] <= actual_r0 <= r0_range_m[1] + 5.0):
            continue

        # Aim velocity toward camera + small offset (0-5 m), keeping end point safely > 20 m in front
        to_cam = cam_xyz - start_xyz
        to_cam_hat = to_cam / np.linalg.norm(to_cam)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right_hat = np.cross(to_cam_hat, world_up)
        rn = float(np.linalg.norm(right_hat))
        right_hat = right_hat / max(rn, 1e-6)
        up_hat = np.cross(right_hat, to_cam_hat)

        aim_off_mag = float(rng.uniform(*aim_offset_range_m))
        aim_ang = float(rng.uniform(0.0, 2.0 * np.pi))
        aim_offset_vec = aim_off_mag * (np.cos(aim_ang) * right_hat + np.sin(aim_ang) * up_hat)
        # Keep aim point slightly above camera ground so approach never dives into terrain
        aim_pt = cam_xyz + aim_offset_vec
        aim_pt[2] = max(aim_pt[2], cam_gnd + 3.5)

        dir_vec = aim_pt - start_xyz
        dir_hat = dir_vec / np.linalg.norm(dir_vec)

        # Cap closing speed so drone stays safely >= 22 m from camera by clip end
        max_safe_spd = min(closing_speed_range_mps[1], max((actual_r0 - 22.0) / max(dur_s, 1e-3), 3.5))
        if max_safe_spd < closing_speed_range_mps[0]:
            continue
        v_close_cmd = float(rng.uniform(closing_speed_range_mps[0], max_safe_spd))
        cos_base = max(float(np.dot(dir_hat, to_cam_hat)), 0.85)
        speed_base = v_close_cmd / cos_base

        # Subtle organic wobble (small enough to preserve alpha <= 30 deg & bearing rate < 3 deg/s)
        wob_lat_amp = float(rng.uniform(0.15, 0.45))
        wob_z_amp = float(rng.uniform(0.10, 0.30))
        wob_f1 = float(rng.uniform(0.25, 0.55))
        wob_f2 = float(rng.uniform(0.30, 0.65))
        ph1 = float(rng.uniform(0.0, 2.0 * np.pi))
        ph2 = float(rng.uniform(0.0, 2.0 * np.pi))

        lat_wob = wob_lat_amp * (np.sin(2.0 * np.pi * wob_f1 * t + ph1) - np.sin(ph1))
        z_wob = wob_z_amp * (np.sin(2.0 * np.pi * wob_f2 * t + ph2) - np.sin(ph2))

        xyz = (
            start_xyz[None, :]
            + (speed_base * t)[:, None] * dir_hat[None, :]
            + lat_wob[:, None] * right_hat[None, :]
            + z_wob[:, None] * up_hat[None, :]
        )
        gnd_path = np.asarray(ground.at(xyz[:, 0], xyz[:, 1]), dtype=np.float64)
        if np.any(xyz[:, 2] < gnd_path + 3.5):
            continue

        # Body attitude: yaw follows velocity (+ tiny 1.5 deg noise), nose-down pitch 5-15 deg, small roll wobble
        vel = np.gradient(xyz, dt_s, axis=0)
        vel_yaw = np.arctan2(vel[:, 1], vel[:, 0])
        yaw_wob = np.radians(float(rng.uniform(1.0, 2.5))) * np.sin(2.0 * np.pi * 0.9 * t + ph1)
        body_yaw = vel_yaw + yaw_wob

        base_pitch_deg = float(rng.uniform(7.5, 12.5))
        pitch_wob_deg = 1.5 * np.sin(2.0 * np.pi * 1.1 * t + ph2)
        body_pitch = np.radians(np.clip(base_pitch_deg + pitch_wob_deg, 5.5, 14.5))
        body_roll = np.radians(3.0 * np.sin(2.0 * np.pi * 0.8 * t + ph1))

        # Verify all 6 hard gates + full frame visibility before accepting
        rep = verify_inbound_clip(
            ptz=ptz,
            optics=optics,
            xyz=xyz,
            body_yaw_rad=body_yaw,
            body_pitch_rad=body_pitch,
            span_m=span_m,
            dt_s=dt_s,
            cam_roll_deg=0.0,
        )
        in_frame = sum(
            1
            for p in xyz
            if (proj := project_world_to_pixel(ptz, optics, p)) is not None
            and (0.0 <= proj[0] < optics.width_px)
            and (0.0 <= proj[1] < optics.height_px)
        )
        if rep.pass_all and in_frame == n_frames:
            return InboundTrajectory(
                ptz=ptz,
                xyz=xyz,
                yaw_rad=body_yaw,
                pitch_rad=body_pitch,
                roll_rad=body_roll,
                r0_m=actual_r0,
                aim_offset_m=aim_off_mag,
                closing_speed_mps=float(rep.summary["mean_closing_speed_mps"]),
            )

    raise RuntimeError("Failed to sample a valid inbound approach trajectory passing all 6 verification gates")


def verify_inbound_clip(
    *,
    ptz: PTZState,
    optics: Optics,
    xyz: np.ndarray,
    body_yaw_rad: np.ndarray,
    body_pitch_rad: np.ndarray,
    span_m: float,
    dt_s: float,
    cam_roll_deg: float = 0.0,
) -> InboundVerificationReport:
    """Compute per-frame inbound geometry metrics and enforce all 6 hard pass/fail checks."""
    xyz = np.asarray(xyz, dtype=np.float64)
    n = len(xyz)
    cam = np.asarray(ptz.cam_xyz, dtype=np.float64)

    rel_to_cam = cam[None, :] - xyz                      # vector from drone -> camera
    ranges = np.linalg.norm(rel_to_cam, axis=1)
    to_cam_hat = rel_to_cam / np.maximum(ranges[:, None], 1e-9)

    vel = np.gradient(xyz, dt_s, axis=0)
    spd = np.linalg.norm(vel, axis=1)
    vel_hat = vel / np.maximum(spd[:, None], 1e-9)

    cos_alpha = np.clip(np.sum(vel_hat * to_cam_hat, axis=1), -1.0, 1.0)
    alpha_deg = np.degrees(np.arccos(cos_alpha))
    closing_spd = spd * cos_alpha

    # Bearing rate: angular change of LOS vector (camera -> drone) per second
    los_hat = -to_cam_hat
    bearing_rate_deg_s = np.zeros(n, dtype=np.float64)
    if n >= 2:
        dots = np.clip(np.sum(los_hat[1:] * los_hat[:-1], axis=1), -1.0, 1.0)
        bearing_rate_deg_s[1:] = np.degrees(np.arccos(dots)) / max(dt_s, 1e-9)
        bearing_rate_deg_s[0] = bearing_rate_deg_s[1]

    # Theoretical pixel size s = f * D / R
    px_size_theo = (float(optics.focal_px) * float(span_m)) / np.maximum(ranges, 1e-6)

    # Body yaw alignment error vs velocity heading
    vel_yaw = np.arctan2(vel[:, 1], vel[:, 0])
    yaw_err_deg = np.abs(np.degrees(_wrap_pi(np.asarray(body_yaw_rad, dtype=np.float64) - vel_yaw)))
    pitch_deg = np.abs(np.degrees(np.asarray(body_pitch_rad, dtype=np.float64)))

    cam_pitch_deg = float(np.degrees(ptz.pitch_rad))
    hfov_deg = float(np.degrees(optics.fov_x_rad))

    per_frame: list[dict[str, float | int]] = []
    for i in range(n):
        per_frame.append(
            {
                "frame": i,
                "t_s": round(i * dt_s, 4),
                "range_m": round(float(ranges[i]), 3),
                "closing_speed_mps": round(float(closing_spd[i]), 3),
                "alpha_deg": round(float(alpha_deg[i]), 3),
                "px_size_theo": round(float(px_size_theo[i]), 3),
                "bearing_rate_deg_s": round(float(bearing_rate_deg_s[i]), 3),
                "cam_roll_deg": round(float(cam_roll_deg), 4),
                "body_yaw_err_deg": round(float(yaw_err_deg[i]), 3),
                "body_pitch_deg": round(float(pitch_deg[i]), 3),
            }
        )

    range_diffs = np.diff(ranges)
    checks = {
        "alpha_0_to_30_deg": bool(np.all((alpha_deg >= 0.0) & (alpha_deg <= 30.0))),
        "range_strictly_decreasing": bool(n >= 2 and np.all(range_diffs < 0.0)),
        "closing_speed_3_to_10_mps": bool(np.all((closing_spd >= 3.0) & (closing_spd <= 10.0))),
        "drone_px_size_grows": bool(px_size_theo[-1] > px_size_theo[0] and np.all(np.diff(px_size_theo) > 0.0)),
        "bearing_rate_lt_3_deg_s": bool(np.all(bearing_rate_deg_s < 3.0)),
        "camera_roll_zero": bool(abs(cam_roll_deg) < 1e-6),
        "camera_pitch_0_to_10_deg": bool(0.0 <= cam_pitch_deg <= 10.0),
        "camera_hfov_40_to_70_deg": bool(40.0 <= hfov_deg <= 70.0),
        "body_yaw_err_lt_15_deg": bool(np.all(yaw_err_deg < 15.0)),
        "body_pitch_5_to_15_deg": bool(np.all((pitch_deg >= 5.0) & (pitch_deg <= 15.0))),
    }
    pass_all = all(checks.values())

    summary: dict[str, float | int | bool] = {
        "n_frames": n,
        "range_start_m": round(float(ranges[0]), 2),
        "range_end_m": round(float(ranges[-1]), 2),
        "alpha_min_deg": round(float(alpha_deg.min()), 2),
        "alpha_max_deg": round(float(alpha_deg.max()), 2),
        "mean_closing_speed_mps": round(float(closing_spd.mean()), 2),
        "min_closing_speed_mps": round(float(closing_spd.min()), 2),
        "max_closing_speed_mps": round(float(closing_spd.max()), 2),
        "px_size_start": round(float(px_size_theo[0]), 2),
        "px_size_mid": round(float(px_size_theo[n // 2]), 2),
        "px_size_end": round(float(px_size_theo[-1]), 2),
        "bearing_rate_max_deg_s": round(float(bearing_rate_deg_s.max()), 3),
        "cam_roll_deg": round(float(cam_roll_deg), 3),
        "cam_pitch_deg": round(cam_pitch_deg, 2),
        "cam_hfov_deg": round(hfov_deg, 2),
        "body_yaw_err_max_deg": round(float(yaw_err_deg.max()), 2),
        "body_pitch_min_deg": round(float(pitch_deg.min()), 2),
        "body_pitch_max_deg": round(float(pitch_deg.max()), 2),
        "pass_all": pass_all,
    }
    return InboundVerificationReport(pass_all=pass_all, checks=checks, summary=summary, per_frame=per_frame)


def write_verification_logs(out_dir: str | Path, report: InboundVerificationReport) -> tuple[Path, Path]:
    """Write `inbound_metrics.json` and `inbound_metrics.csv` under `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "inbound_metrics.json"
    csv_path = out / "inbound_metrics.csv"

    json_path.write_text(
        json.dumps({"pass_all": report.pass_all, "checks": report.checks, "summary": report.summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    if report.per_frame:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(report.per_frame[0].keys()))
            writer.writeheader()
            writer.writerows(report.per_frame)
    return json_path, csv_path


def extract_key_frames(
    rgb_video: str | Path,
    ir_video: str | Path,
    out_dir: str | Path,
) -> dict[str, Path]:
    """Extract frames at 0%, 50%, and 100% from RGB and IR `.mp4` videos into PNGs."""
    import imageio.v3 as iio

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    for prefix, vpath in (("rgb", Path(rgb_video)), ("ir", Path(ir_video))):
        frames = list(iio.imiter(vpath))
        if not frames:
            raise RuntimeError(f"no frames decoded from {vpath}")
        n = len(frames)
        picks = (("000", 0), ("050", n // 2), ("100", n - 1))
        for tag, idx in picks:
            dst = out / f"{prefix}_{tag}.png"
            iio.imwrite(dst, frames[idx])
            saved[f"{prefix}_{tag}"] = dst
    return saved


def format_metrics_table(report: InboundVerificationReport) -> str:
    """Format a compact verification metrics table for terminal / markdown output."""
    s = report.summary
    c = report.checks
    rows = [
        ("alpha (deg)", f"{s['alpha_min_deg']} .. {s['alpha_max_deg']} deg", "[0, 30] deg", "PASS" if c["alpha_0_to_30_deg"] else "FAIL"),
        ("range R (m)", f"{s['range_start_m']} -> {s['range_end_m']} m", "strictly decreasing", "PASS" if c["range_strictly_decreasing"] else "FAIL"),
        ("closing speed", f"{s['min_closing_speed_mps']} .. {s['max_closing_speed_mps']} m/s", "[3, 10] m/s", "PASS" if c["closing_speed_3_to_10_mps"] else "FAIL"),
        ("px size f*D/R", f"{s['px_size_start']} -> {s['px_size_mid']} -> {s['px_size_end']} px", "strictly growing", "PASS" if c["drone_px_size_grows"] else "FAIL"),
        ("bearing rate", f"max {s['bearing_rate_max_deg_s']} deg/s", "< 3.0 deg/s", "PASS" if c["bearing_rate_lt_3_deg_s"] else "FAIL"),
        ("camera roll", f"{s['cam_roll_deg']} deg", "== 0 deg", "PASS" if c["camera_roll_zero"] else "FAIL"),
        ("camera pitch/HFOV", f"{s['cam_pitch_deg']} deg / {s['cam_hfov_deg']} deg", "[0,10] / [40,70] deg", "PASS" if (c["camera_pitch_0_to_10_deg"] and c["camera_hfov_40_to_70_deg"]) else "FAIL"),
        ("body yaw err", f"max {s['body_yaw_err_max_deg']} deg", "< 15.0 deg", "PASS" if c["body_yaw_err_lt_15_deg"] else "FAIL"),
        ("body pitch", f"{s['body_pitch_min_deg']} .. {s['body_pitch_max_deg']} deg", "[5, 15] deg", "PASS" if c["body_pitch_5_to_15_deg"] else "FAIL"),
    ]
    lines = [
        "| Metric | Measured | Requirement | Status |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for name, val, req, status in rows:
        lines.append(f"| {name} | {val} | {req} | {status} |")
    return "\n".join(lines)
