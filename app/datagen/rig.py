"""Milestone B3 — Camera Rig, Frustum Target Spawner & Rate-Limited PTZ (`plan.md` §3, `docs.md` B3).

Four core functions glue terrain (A3/B1), target assets (B2), the IR compositor (A1), and the
YOLO crop mapper (A2) into a working camera rig:

    1. camera_optics()      native FOV, pixel focal length (`focal_px`), `ifov_mrad`, and crop FOV
    2. spawn_in_frustum()   places a target at `300..5000 m` inside the central crop cone, >=15 m AGL
    3. step_ptz()           slews pan/tilt toward the target with gimbal speed limit, lag & jitter
    4. render_rig_frame()   reads split EO_AOVS / IR_AOVS, projects +K hotspots (B2), runs compose_ir (A1)

Demo:

    python -m app.datagen.rig --demo --out /tmp/rig_demo.png
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from app.datagen.assets import AssetThermalConfig, load_catalog, project_hotspots
from app.datagen.config import EO_AOVS, IR_AOVS, DatagenConfig
from app.datagen.export_yolo import CropWindow, crop_origin, remap_box
from app.datagen.ir_composite import (
    DEFAULT_MATERIALS,
    SEG_GROUND,
    SEG_SKY,
    Hotspot2D,
    SunState,
    ThermalMaterial,
    beam_extinction,
    compose_ir,
)
from app.datagen.terrain_builder import GroundZ

DEFAULT_SENSOR_WIDTH_MM: dict[str, float] = {"eo": 12.8, "ir": 10.88}

# Tactical daytime color palette (linear RGB 0..1) for EO / regular camera rendering.
DRONE_BODY_PALETTE: dict[str, tuple[float, float, float]] = {
    "black": (0.09, 0.10, 0.11),
    "grey": (0.36, 0.38, 0.41),
    "military_green": (0.21, 0.27, 0.16),
}
BOMB_SAND_RGB: tuple[float, float, float] = (0.76, 0.66, 0.46)
BIRD_BODY_PALETTE: dict[str, tuple[float, float, float]] = {
    "dark_plumage": (0.25, 0.21, 0.18),
    "gull_grey": (0.68, 0.70, 0.73),
}
BOMB_PART_KEYWORDS: tuple[str, ...] = (
    "mork",
    "rpg",
    "bomb",
    "warhead",
    "munition",
    "grenade",
    "ammo",
    "shell",
    "payload",
    "og7",
    "pg7",
    "detonator",
)


@dataclass(frozen=True)
class Optics:
    """Lens and raster geometry for one camera modality."""

    modality: str
    width_px: int
    height_px: int
    crop_px: int
    ox: int
    oy: int
    focal_mm: float
    sensor_width_mm: float
    fov_x_rad: float
    fov_y_rad: float
    crop_fov_rad: float
    focal_px: float
    ifov_mrad: float

    @property
    def window(self) -> CropWindow:
        return CropWindow(
            width=self.width_px,
            height=self.height_px,
            crop_px=self.crop_px,
            ox=self.ox,
            oy=self.oy,
        )


@dataclass(frozen=True)
class PTZState:
    """Camera position and gimbal pan/tilt angles in world coordinates (Z up)."""

    cam_xyz: tuple[float, float, float]
    yaw_rad: float
    pitch_rad: float
    max_rate_rad_s: float = np.radians(45.0)  # 45 deg/s gimbal slew limit
    tau_lag_s: float = 0.12                   # first-order servo time constant
    jitter_rad: float = 0.0                   # disabled by default (drone turbulence modeled separately)

    def with_angles(self, yaw_rad: float, pitch_rad: float) -> "PTZState":
        max_pitch = np.radians(85.0)
        return PTZState(
            cam_xyz=self.cam_xyz,
            yaw_rad=float(_wrap_pi(yaw_rad)),
            pitch_rad=float(np.clip(pitch_rad, -max_pitch, max_pitch)),
            max_rate_rad_s=self.max_rate_rad_s,
            tau_lag_s=self.tau_lag_s,
            jitter_rad=self.jitter_rad,
        )


@dataclass(frozen=True)
class SpawnPoint:
    """World spawn position inside the camera's training-crop frustum cone."""

    xyz: tuple[float, float, float]
    distance_m: float
    agl_m: float
    d_yaw_rad: float
    d_pitch_rad: float
    bg_mode: str


@dataclass(frozen=True)
class ForestLayout:
    """Scattered 3D forest band placed at 50%-75% camera distance out past the target."""

    positions_xyz: np.ndarray   # (N, 3) float32 world meters (tree base snapped to terrain)
    proto_indices: np.ndarray   # (N,) int32 in {0: pine, 1: cypress, 2: broadleaf}
    scales_xyz: np.ndarray      # (N, 3) float32 (sx, sy, sz) relative to canonical 12 m height
    yaw_rad: np.ndarray         # (N,) float32 rotation around +Z
    start_frac: float           # fraction of cam->target distance where forest begins [0.50, 0.75]
    d_start_m: float            # horizontal meters from camera to forest front edge
    d_end_m: float              # horizontal meters from camera to forest back edge


@dataclass(frozen=True)
class MountainLayout:
    """Jagged 3D rocky crag / mountain backdrop placed strictly behind the drone."""

    positions_xyz: np.ndarray   # (N, 3) float32 world meters (base sunk slightly into terrain)
    proto_indices: np.ndarray   # (N,) int32 in {0: spire, 1: ridge_wall, 2: cliff_massif}
    scales_xyz: np.ndarray      # (N, 3) float32 relative to canonical 100 m rock crag
    yaw_rad: np.ndarray         # (N,) float32 rotation around +Z
    d_start_m: float            # horizontal meters from camera to nearest mountain crag (> target)
    d_end_m: float              # horizontal meters from camera to farthest mountain crag
    peak_elev_deg: float        # max summit elevation angle above camera horizon (degrees)


@dataclass(frozen=True)
class RigActor:
    """One active target in the scene at the current frame."""

    track_id: int
    asset: AssetThermalConfig
    span_m: float
    xyz: tuple[float, float, float]
    yaw_rad: float = 0.0
    pitch_rad: float = 0.0
    roll_rad: float = 0.0
    body_color: str = "black"
    seg_id: int | None = None

    @property
    def effective_seg_id(self) -> int:
        return self.asset.base_seg_id if self.seg_id is None else self.seg_id


@dataclass(frozen=True)
class RigFrame:
    """Outputs of one tri-stream rig step (`regular_rgb` unfiltered + `eo_rgb` + `ir_u8`)."""

    eo_rgb: np.ndarray                                      # (H_eo, W_eo, 3) uint8
    ir_u8: np.ndarray                                       # (H_ir, W_ir) uint8
    ir_temp_k: np.ndarray                                   # (H_ir, W_ir) float32
    boxes: list[tuple[int, int, float, float, float, float]]  # (track_id, class_id, cx, cy, w, h)
    in_crop: bool                                           # primary target inside IR train crop
    regular_rgb: np.ndarray | None = None                   # (H_eo, W_eo, 3) uint8 raw camera view


class RigBackend(Protocol):
    """Interface implemented by Isaac Replicator on the GPU box or SyntheticRigBackend locally."""

    def read_eo(
        self, ptz: PTZState, optics: Optics, actors: Sequence[RigActor], aovs: tuple[str, ...]
    ) -> tuple[np.ndarray, list[tuple[int, int, float, float, float, float]]]: ...

    def read_ir(
        self, ptz: PTZState, optics: Optics, actors: Sequence[RigActor], aovs: tuple[str, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, float, float, float, float]]]: ...


# --- helpers ---------------------------------------------------------------------------


def _wrap_pi(angle_rad: float) -> float:
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


def look_angles(
    cam_xyz: Sequence[float], target_xyz: Sequence[float]
) -> tuple[float, float, float]:
    """Return `(yaw_rad, pitch_rad, slant_range_m)` from `cam_xyz` to `target_xyz`."""
    dx = float(target_xyz[0]) - float(cam_xyz[0])
    dy = float(target_xyz[1]) - float(cam_xyz[1])
    dz = float(target_xyz[2]) - float(cam_xyz[2])
    horiz = float(np.hypot(dx, dy))
    slant = float(np.hypot(horiz, dz))
    if slant < 1e-6:
        return 0.0, 0.0, 0.0
    yaw = float(np.arctan2(dy, dx))
    pitch = float(np.arctan2(dz, max(horiz, 1e-9)))
    return yaw, pitch, slant


def project_world_to_pixel(
    ptz: PTZState, optics: Optics, target_xyz: Sequence[float]
) -> tuple[float, float, float] | None:
    """Project a 3D world point to `(u_px, v_px, depth_m)` in `optics`, or `None` if behind camera.

    Uses the exact orthonormal Z-up camera basis matching USD's `-Z` forward, `+Y` up, `+X` right:
        forward = (cos(pitch)*cos(yaw), cos(pitch)*sin(yaw), sin(pitch))
        right   = (sin(yaw), -cos(yaw), 0)
        up      = (-sin(pitch)*cos(yaw), -sin(pitch)*sin(yaw), cos(pitch))
    """
    dx = float(target_xyz[0]) - float(ptz.cam_xyz[0])
    dy = float(target_xyz[1]) - float(ptz.cam_xyz[1])
    dz = float(target_xyz[2]) - float(ptz.cam_xyz[2])

    cy, sy = float(np.cos(ptz.yaw_rad)), float(np.sin(ptz.yaw_rad))
    cp, sp = float(np.cos(ptz.pitch_rad)), float(np.sin(ptz.pitch_rad))

    depth_m = dx * (cp * cy) + dy * (cp * sy) + dz * sp
    if depth_m <= 0.1:
        return None
    x_cam = dx * sy - dy * cy
    y_cam = -dx * (sp * cy) - dy * (sp * sy) + dz * cp

    u_px = optics.width_px / 2.0 + optics.focal_px * (x_cam / depth_m)
    v_px = optics.height_px / 2.0 - optics.focal_px * (y_cam / depth_m)
    return float(u_px), float(v_px), max(float(depth_m), 1.0)


# --- Function 1: camera_optics ---------------------------------------------------------


def camera_optics(
    cfg: DatagenConfig,
    modality: str,
    focal_mm: float,
    *,
    sensor_width_mm: float | None = None,
) -> Optics:
    """Compute lens FOV, pixel focal length (`focal_px`), `ifov_mrad`, and crop FOV."""
    if focal_mm <= 0.0:
        raise ValueError(f"focal_mm must be positive, got {focal_mm}")
    width_px, height_px = cfg.native_res(modality)
    crop_px = cfg.train_crop_px(modality)
    ox, oy = crop_origin((width_px, height_px), crop_px)

    sw_mm = DEFAULT_SENSOR_WIDTH_MM[modality] if sensor_width_mm is None else float(sensor_width_mm)
    if sw_mm <= 0.0:
        raise ValueError(f"sensor_width_mm must be positive, got {sw_mm}")

    fov_x_rad = float(2.0 * np.arctan(sw_mm / (2.0 * focal_mm)))
    focal_px = float((width_px / 2.0) / np.tan(fov_x_rad / 2.0))
    fov_y_rad = float(2.0 * np.arctan((height_px / 2.0) / focal_px))
    crop_fov_rad = float(2.0 * np.arctan((crop_px / 2.0) / focal_px))
    ifov_mrad = float(1000.0 * fov_x_rad / width_px)

    return Optics(
        modality=modality,
        width_px=width_px,
        height_px=height_px,
        crop_px=crop_px,
        ox=ox,
        oy=oy,
        focal_mm=float(focal_mm),
        sensor_width_mm=sw_mm,
        fov_x_rad=fov_x_rad,
        fov_y_rad=fov_y_rad,
        crop_fov_rad=crop_fov_rad,
        focal_px=focal_px,
        ifov_mrad=ifov_mrad,
    )


# --- Function 2: spawn_in_frustum ------------------------------------------------------


def spawn_in_frustum(
    ground: GroundZ,
    ptz: PTZState,
    optics: Optics,
    bucket_m: tuple[float, float],
    *,
    bg_mode: str = "sky",
    min_agl_m: float = 15.0,
    crop_margin: float = 0.35,
    rng: np.random.Generator | None = None,
) -> SpawnPoint:
    """Spawn a target at `bucket_m` inside the central training-crop cone and >= `min_agl_m` AGL."""
    lo_m, hi_m = float(bucket_m[0]), float(bucket_m[1])
    if lo_m <= 0.0 or hi_m < lo_m:
        raise ValueError(f"invalid bucket_m {bucket_m}")
    if bg_mode not in ("sky", "horizon", "ground", "forest", "mountains"):
        raise ValueError(
            f"unknown bg_mode {bg_mode!r}; expected 'sky', 'horizon', 'ground', 'forest', or 'mountains'"
        )
    if not (0.0 < crop_margin <= 0.49):
        raise ValueError(f"crop_margin must be in (0, 0.49], got {crop_margin}")

    rng = np.random.default_rng() if rng is None else rng
    r_m = float(rng.uniform(lo_m, hi_m))
    half_cone = crop_margin * optics.crop_fov_rad
    d_yaw = float(rng.uniform(-half_cone, half_cone))

    if bg_mode == "sky":
        d_pitch = float(rng.uniform(0.05 * half_cone, half_cone))
    elif bg_mode == "ground":
        d_pitch = float(rng.uniform(-half_cone, -0.05 * half_cone))
    elif bg_mode == "forest":
        d_pitch = float(rng.uniform(-0.35 * half_cone, 0.15 * half_cone))
    elif bg_mode == "mountains":
        d_pitch = float(rng.uniform(-0.25 * half_cone, 0.25 * half_cone))
    else:
        d_pitch = float(rng.uniform(-0.25 * half_cone, 0.25 * half_cone))

    ray_yaw = ptz.yaw_rad + d_yaw
    ray_pitch = ptz.pitch_rad + d_pitch
    horiz_m = r_m * float(np.cos(ray_pitch))

    x = float(ptz.cam_xyz[0]) + horiz_m * float(np.cos(ray_yaw))
    y = float(ptz.cam_xyz[1]) + horiz_m * float(np.sin(ray_yaw))
    z_ray = float(ptz.cam_xyz[2]) + r_m * float(np.sin(ray_pitch))
    z_gnd = float(ground.at(x, y))
    z = max(z_gnd + float(min_agl_m), z_ray)
    _, _, actual_dist_m = look_angles(ptz.cam_xyz, (x, y, z))

    return SpawnPoint(
        xyz=(x, y, z),
        distance_m=actual_dist_m,
        agl_m=z - z_gnd,
        d_yaw_rad=d_yaw,
        d_pitch_rad=d_pitch,
        bg_mode=bg_mode,
    )


def sample_forest_layout(
    ground: GroundZ,
    ptz: PTZState,
    target_xyz: Sequence[float],
    *,
    rng: np.random.Generator | None = None,
    start_frac_range: tuple[float, float] = (0.50, 0.75),
    tree_count: int = 340,
) -> ForestLayout:
    """Scatter a 3D forest band starting at 50%-75% of camera-to-target distance out past the target.

    The camera always stays outside the forest; trees surround and back the drone's emerge/enter corridor.
    """
    rng = np.random.default_rng() if rng is None else rng
    cam_x, cam_y = float(ptz.cam_xyz[0]), float(ptz.cam_xyz[1])
    dx = float(target_xyz[0]) - cam_x
    dy = float(target_xyz[1]) - cam_y
    r_horiz = float(np.hypot(dx, dy))
    if r_horiz < 1.0:
        fx, fy = float(np.cos(ptz.yaw_rad)), float(np.sin(ptz.yaw_rad))
        r_horiz = 300.0
    else:
        fx, fy = dx / r_horiz, dy / r_horiz
    rx, ry = -fy, fx

    lo_f, hi_f = float(start_frac_range[0]), float(start_frac_range[1])
    start_frac = float(rng.uniform(lo_f, hi_f))
    d_start = max(start_frac * r_horiz, 60.0)
    d_end = max(r_horiz * 1.28, r_horiz + 240.0)
    half_w = max(140.0, 0.36 * r_horiz)

    n = max(int(tree_count), 1)
    dist_along = rng.uniform(d_start, d_end, size=n)
    lat = rng.uniform(-half_w, half_w, size=n)

    tx = cam_x + dist_along * fx + lat * rx
    ty = cam_y + dist_along * fy + lat * ry
    tz = np.asarray(ground.at(tx, ty), dtype=np.float64)

    proto_indices = rng.choice(3, size=n, p=(0.45, 0.30, 0.25)).astype(np.int32)
    sx = rng.uniform(0.85, 1.40, size=n)
    sy = sx * rng.uniform(0.90, 1.10, size=n)
    sz = rng.uniform(0.90, 1.95, size=n)  # canonical 12 m prototype -> 11..23 m tall trees

    # Keep a narrow sightline notch in front of the target low (shrubs) so tall foreground trunks
    # do not completely blind YOLO ground-truth frames while surrounding trees stay full height.
    in_front_center = (dist_along < r_horiz) & (np.abs(lat) < 10.0)
    sz = np.where(in_front_center, np.minimum(sz, 0.50), sz)

    positions_xyz = np.stack([tx, ty, tz], axis=-1).astype(np.float32)
    scales_xyz = np.stack([sx, sy, sz], axis=-1).astype(np.float32)
    yaw_rad = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float32)

    return ForestLayout(
        positions_xyz=positions_xyz,
        proto_indices=proto_indices,
        scales_xyz=scales_xyz,
        yaw_rad=yaw_rad,
        start_frac=start_frac,
        d_start_m=d_start,
        d_end_m=d_end,
    )


def sample_mountain_layout(
    ground: GroundZ,
    ptz: PTZState,
    target_xyz: Sequence[float],
    *,
    rng: np.random.Generator | None = None,
    crag_count: int = 48,
) -> MountainLayout:
    """Scatter jagged 3D mountain peaks & rocky cliff massifs strictly behind the drone."""
    rng = np.random.default_rng() if rng is None else rng
    cam_x, cam_y, cam_z = float(ptz.cam_xyz[0]), float(ptz.cam_xyz[1]), float(ptz.cam_xyz[2])
    dx = float(target_xyz[0]) - cam_x
    dy = float(target_xyz[1]) - cam_y
    r_horiz = float(np.hypot(dx, dy))
    if r_horiz < 1.0:
        fx, fy = float(np.cos(ptz.yaw_rad)), float(np.sin(ptz.yaw_rad))
        r_horiz = 500.0
    else:
        fx, fy = dx / r_horiz, dy / r_horiz
    rx, ry = -fy, fx

    # Strictly behind the target so mountains frame the drone without occluding foreground
    d_start = max(1.18 * r_horiz, r_horiz + 120.0)
    d_end = max(1.95 * r_horiz, r_horiz + 900.0)
    half_w = max(320.0, 0.55 * r_horiz)

    n = max(int(crag_count), 1)
    dist_along = rng.uniform(d_start, d_end, size=n)
    lat = rng.uniform(-half_w, half_w, size=n)

    mx = cam_x + dist_along * fx + lat * rx
    my = cam_y + dist_along * fy + lat * ry
    # Sink base 18 m into slope so steep ridge footings never float above ground
    mz = np.asarray(ground.at(mx, my), dtype=np.float64) - 18.0

    proto_indices = rng.choice(3, size=n, p=(0.40, 0.35, 0.25)).astype(np.int32)
    sx = rng.uniform(0.95, 2.30, size=n)
    sy = sx * rng.uniform(0.75, 1.35, size=n)
    # Canonical 100 m prototype -> 120..360 m jagged peaks rising well behind the drone
    sz = rng.uniform(1.20, 3.60, size=n)

    summit_z = mz + 100.0 * sz
    horiz_d = np.maximum(np.hypot(mx - cam_x, my - cam_y), 1.0)
    peak_elev_deg = float(np.degrees(np.max(np.arctan2(summit_z - cam_z, horiz_d))))

    return MountainLayout(
        positions_xyz=np.stack([mx, my, mz], axis=-1).astype(np.float32),
        proto_indices=proto_indices,
        scales_xyz=np.stack([sx, sy, sz], axis=-1).astype(np.float32),
        yaw_rad=rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float32),
        d_start_m=d_start,
        d_end_m=d_end,
        peak_elev_deg=peak_elev_deg,
    )


# --- Function 3: step_ptz --------------------------------------------------------------


def step_ptz(
    ptz: PTZState,
    target_xyz: Sequence[float],
    dt_s: float,
    *,
    rng: np.random.Generator | None = None,
) -> PTZState:
    """Slew camera pan/tilt toward `target_xyz` with rate limit, first-order lag, and wind jitter."""
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")
    rng = np.random.default_rng() if rng is None else rng

    want_yaw, want_pitch, _ = look_angles(ptz.cam_xyz, target_xyz)
    err_yaw = _wrap_pi(want_yaw - ptz.yaw_rad)
    err_pitch = want_pitch - ptz.pitch_rad

    tau = max(ptz.tau_lag_s, dt_s)
    rate_yaw = float(np.clip(err_yaw / tau, -ptz.max_rate_rad_s, ptz.max_rate_rad_s))
    rate_pitch = float(np.clip(err_pitch / tau, -ptz.max_rate_rad_s, ptz.max_rate_rad_s))

    jy, jp = (
        rng.normal(0.0, ptz.jitter_rad, size=2) if ptz.jitter_rad > 0.0 else (0.0, 0.0)
    )
    return ptz.with_angles(
        ptz.yaw_rad + rate_yaw * dt_s + float(jy),
        ptz.pitch_rad + rate_pitch * dt_s + float(jp),
    )


# --- Function 4: render_rig_frame ------------------------------------------------------


def _rotate_body_offset(
    offset_xyz: np.ndarray, yaw_rad: float, pitch_rad: float, roll_rad: float
) -> np.ndarray:
    """Rotate a local actor offset `(dx, dy, dz)` into world Z-up coordinates."""
    cy, sy = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    cp, sp = float(np.cos(pitch_rad)), float(np.sin(pitch_rad))
    cr, sr = float(np.cos(roll_rad)), float(np.sin(roll_rad))

    x, y, z = float(offset_xyz[0]), float(offset_xyz[1]), float(offset_xyz[2])
    # Roll around local X, pitch around local Y, yaw around world Z
    y1, z1 = cr * y - sr * z, sr * y + cr * z
    x2, z2 = cp * x + sp * z1, -sp * x + cp * z1
    x3, y3 = cy * x2 - sy * y1, sy * x2 + cy * y1
    return np.array([x3, y3, z2], dtype=np.float64)


def _apply_eo_daylight_haze(
    raw_rgb: np.ndarray,
    *,
    ptz: PTZState,
    actors: Sequence[RigActor],
    visibility_m: float,
) -> np.ndarray:
    """Apply Beer-Lambert daylight range haze via a 256-entry uint8 LUT (zero float32 RAM spike)."""
    if actors:
        _, _, slant_m = look_angles(ptz.cam_xyz, actors[0].xyz)
    else:
        slant_m = 800.0
    beta_eo = 0.55 * beam_extinction(max(visibility_m, 500.0))
    tau = float(np.clip(np.exp(-beta_eo * min(slant_m, 4500.0)), 0.45, 0.98))
    ramp = np.arange(256, dtype=np.float32)
    out = np.empty_like(raw_rgb)
    for ch, haze_val in enumerate((186.0, 210.0, 236.0)):
        blended = (tau * ramp + (1.0 - tau) * haze_val) / 255.0
        curved = np.clip(0.5 + 1.04 * (blended - 0.5), 0.0, 1.0)
        lut = np.round(255.0 * curved).astype(np.uint8)
        out[..., ch] = lut[raw_rgb[..., ch]]
    return out


def render_rig_frame(
    backend: RigBackend,
    *,
    ptz: PTZState,
    eo_optics: Optics,
    ir_optics: Optics,
    actors: Sequence[RigActor],
    sun: SunState,
    visibility_m: float = 20_000.0,
    netd_k: float = 0.050,
    fpn: np.ndarray | None = None,
    enable_shimmer: bool = True,
    sky_thermal_offset_k: np.ndarray | None = None,
    psf_sigma_px: float = 0.65,
    apply_eo_haze: bool = True,
    return_temp: bool = True,
    rng: np.random.Generator | None = None,
) -> RigFrame:
    """Read split EO/IR AOVs, project each actor's 3D +K hotspots (B2), and run `compose_ir` (A1)."""
    rng = np.random.default_rng() if rng is None else rng

    regular_rgb, _ = backend.read_eo(ptz, eo_optics, actors, EO_AOVS)
    eo_rgb = (
        _apply_eo_daylight_haze(regular_rgb, ptz=ptz, actors=actors, visibility_m=visibility_m)
        if apply_eo_haze
        else regular_rgb.copy()
    )
    seg, normals, depth_m, ir_boxes = backend.read_ir(ptz, ir_optics, actors, IR_AOVS)

    materials: dict[int, ThermalMaterial] = dict(DEFAULT_MATERIALS)
    spots_2d: list[Hotspot2D] = []
    for actor in actors:
        materials[actor.effective_seg_id] = actor.asset.base_material
        proj_ctr = project_world_to_pixel(ptz, ir_optics, actor.xyz)
        if proj_ctr is None:
            continue
        _, _, ctr_depth_m = proj_ctr
        scale = float(ir_optics.focal_px) / max(ctr_depth_m, 1.0)
        base_xyz = np.asarray(actor.xyz, dtype=np.float64)
        for spot in actor.asset.hotspots:
            world_off = _rotate_body_offset(
                spot.offset_m(actor.span_m), actor.yaw_rad, actor.pitch_rad, actor.roll_rad
            )
            proj_spot = project_world_to_pixel(ptz, ir_optics, base_xyz + world_off)
            if proj_spot is None:
                continue
            su_px, sv_px, _ = proj_spot
            spots_2d.append(
                Hotspot2D(
                    u_px=su_px,
                    v_px=sv_px,
                    radius_px=float(max(spot.radius_m(actor.span_m) * scale, 0.85)),
                    delta_t_k=spot.delta_t_k,
                    seg_id=actor.effective_seg_id,
                    epsilon=spot.epsilon,
                )
            )

    ir_res = compose_ir(
        seg,
        normals,
        depth_m,
        sun=sun,
        materials=materials,
        hotspots=spots_2d,
        visibility_m=visibility_m,
        netd_k=netd_k,
        fpn=fpn,
        focal_mm=ir_optics.focal_mm,
        enable_shimmer=enable_shimmer,
        sky_thermal_offset_k=sky_thermal_offset_k,
        psf_sigma_px=psf_sigma_px,
        rng=rng,
        debug=return_temp,
    )
    if return_temp:
        ir_u8, ir_temp_k = ir_res
    else:
        ir_u8 = ir_res
        ir_temp_k = np.empty((0, 0), dtype=np.float32)

    in_crop = False
    for _, _, cx, cy, w, h in ir_boxes:
        if remap_box(cx, cy, w, h, window=ir_optics.window) is not None:
            in_crop = True
            break

    return RigFrame(
        eo_rgb=eo_rgb,
        ir_u8=ir_u8,
        ir_temp_k=ir_temp_k,
        boxes=ir_boxes,
        in_crop=in_crop,
        regular_rgb=regular_rgb,
    )


# --- Local Synthetic Backend (runs without Isaac Sim for tests and smoke previews) -----


def _srgb_u8(linear_rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    arr = np.clip(np.asarray(linear_rgb, dtype=np.float32), 0.0, 1.0)
    srgb = np.round(255.0 * np.power(arr, 1.0 / 2.2)).astype(np.int32)
    return int(srgb[0]), int(srgb[1]), int(srgb[2])


class SyntheticRigBackend:
    """Software AOV rasterizer over `GroundZ` that implements `RigBackend` without `pxr`."""

    def __init__(self, ground: GroundZ, *, horizon_frac: float = 0.46) -> None:
        self.ground = ground
        self.horizon_frac = horizon_frac
        self._forest_layout: ForestLayout | None = None
        self._mountain_layout: MountainLayout | None = None

    def configure_forest(self, layout: ForestLayout | None) -> None:
        """Attach or clear a 3D forest layout for the current clip."""
        self._forest_layout = layout

    def configure_mountains(self, layout: MountainLayout | None) -> None:
        """Attach or clear a 3D mountain crag backdrop for the current clip."""
        self._mountain_layout = layout

    def _draw_synthetic_mountains_eo(self, rgb: np.ndarray, ptz: PTZState, optics: Optics) -> None:
        if self._mountain_layout is None:
            return
        h, w = optics.height_px, optics.width_px
        layout = self._mountain_layout
        projected: list[tuple[float, int, int, int, int, int]] = []
        for i in range(len(layout.positions_xyz)):
            base = layout.positions_xyz[i]
            peak_h = 100.0 * float(layout.scales_xyz[i, 2])
            peak_w = 110.0 * float(layout.scales_xyz[i, 0])
            p_base = project_world_to_pixel(ptz, optics, base)
            if p_base is None:
                continue
            u_px, v_base, d_m = p_base
            h_px = max(int(round(peak_h * optics.focal_px / d_m)), 6)
            w_px = max(int(round(peak_w * optics.focal_px / d_m)), 8)
            x_c = int(round(u_px))
            y_bot = int(round(v_base))
            if x_c + w_px < 0 or x_c - w_px >= w or y_bot < 0 or y_bot - h_px >= h:
                continue
            projected.append((d_m, x_c, y_bot, w_px, h_px, int(layout.proto_indices[i])))
        projected.sort(key=lambda item: item[0], reverse=True)

        lit_colors = (
            np.array([148, 140, 128], dtype=np.uint8),  # grey limestone
            np.array([162, 146, 122], dtype=np.uint8),  # warm sandstone ridge
            np.array([124, 122, 118], dtype=np.uint8),  # slate massif
        )
        shadow_colors = (
            np.array([86, 86, 88], dtype=np.uint8),
            np.array([96, 88, 78], dtype=np.uint8),
            np.array([72, 74, 78], dtype=np.uint8),
        )
        for _, x_c, y_bot, w_px, h_px, proto in projected:
            y1 = max(y_bot - h_px, 0)
            y2 = min(y_bot + 1, h)
            lit = lit_colors[proto % len(lit_colors)]
            shd = shadow_colors[proto % len(shadow_colors)]
            half_w = max(w_px // 2, 2)
            for row in range(y1, y2):
                frac = (row - (y_bot - h_px)) / max(h_px, 1)
                span = max(int(round(half_w * (0.08 + 0.92 * frac))), 1)
                cx1, cx2 = max(x_c - span, 0), min(x_c + span + 1, w)
                mid = int(np.clip(x_c, cx1, cx2))
                if mid > cx1:
                    rgb[row, cx1:mid] = lit
                if cx2 > mid:
                    rgb[row, mid:cx2] = shd

    def _draw_synthetic_mountains_ir(
        self, seg: np.ndarray, normals: np.ndarray, depth: np.ndarray, ptz: PTZState, optics: Optics
    ) -> None:
        if self._mountain_layout is None:
            return
        h, w = optics.height_px, optics.width_px
        layout = self._mountain_layout
        projected: list[tuple[float, int, int, int, int]] = []
        for i in range(len(layout.positions_xyz)):
            base = layout.positions_xyz[i]
            peak_h = 100.0 * float(layout.scales_xyz[i, 2])
            peak_w = 110.0 * float(layout.scales_xyz[i, 0])
            p_base = project_world_to_pixel(ptz, optics, base)
            if p_base is None:
                continue
            u_px, v_base, d_m = p_base
            h_px = max(int(round(peak_h * optics.focal_px / d_m)), 4)
            w_px = max(int(round(peak_w * optics.focal_px / d_m)), 6)
            x_c = int(round(u_px))
            y_bot = int(round(v_base))
            if x_c + w_px < 0 or x_c - w_px >= w or y_bot < 0 or y_bot - h_px >= h:
                continue
            projected.append((d_m, x_c, y_bot, w_px, h_px))
        projected.sort(key=lambda item: item[0], reverse=True)
        for d_m, x_c, y_bot, w_px, h_px in projected:
            y1 = max(y_bot - h_px, 0)
            y2 = min(y_bot + 1, h)
            half_w = max(w_px // 2, 2)
            for row in range(y1, y2):
                frac = (row - (y_bot - h_px)) / max(h_px, 1)
                span = max(int(round(half_w * (0.08 + 0.92 * frac))), 1)
                cx1, cx2 = max(x_c - span, 0), min(x_c + span + 1, w)
                mid = int(np.clip(x_c, cx1, cx2))
                if cx2 > cx1:
                    seg[row, cx1:cx2] = SEG_GROUND
                    depth[row, cx1:cx2] = np.minimum(depth[row, cx1:cx2], float(d_m))
                if mid > cx1:
                    normals[row, cx1:mid] = (0.55, 0.25, 0.79)
                if cx2 > mid:
                    normals[row, mid:cx2] = (-0.55, -0.25, 0.79)

    def _draw_synthetic_forest_eo(self, rgb: np.ndarray, ptz: PTZState, optics: Optics) -> None:
        if self._forest_layout is None:
            return
        h, w = optics.height_px, optics.width_px
        layout = self._forest_layout
        # Draw trees back-to-front so closer canopies overlap distant ones
        projected: list[tuple[float, int, int, int, int, int]] = []
        for i in range(len(layout.positions_xyz)):
            base = layout.positions_xyz[i]
            tree_h = 12.0 * float(layout.scales_xyz[i, 2])
            tree_w = 5.4 * float(layout.scales_xyz[i, 0])
            p_base = project_world_to_pixel(ptz, optics, base)
            if p_base is None:
                continue
            u_px, v_base, d_m = p_base
            h_px = max(int(round(tree_h * optics.focal_px / d_m)), 3)
            w_px = max(int(round(tree_w * optics.focal_px / d_m)), 2)
            x_c = int(round(u_px))
            y_bot = int(round(v_base))
            if x_c + w_px < 0 or x_c - w_px >= w or y_bot < 0 or y_bot - h_px >= h:
                continue
            projected.append((d_m, x_c, y_bot, w_px, h_px, int(layout.proto_indices[i])))
        projected.sort(key=lambda item: item[0], reverse=True)

        canopy_colors = (
            np.array([34, 62, 32], dtype=np.uint8),   # pine
            np.array([40, 68, 38], dtype=np.uint8),   # cypress
            np.array([56, 78, 40], dtype=np.uint8),   # broadleaf
        )
        bark_color = np.array([76, 56, 38], dtype=np.uint8)
        for _, x_c, y_bot, w_px, h_px, proto in projected:
            # Trunk
            tw = max(w_px // 5, 1)
            th = max(h_px // 3, 1)
            tx1, tx2 = max(x_c - tw, 0), min(x_c + tw + 1, w)
            ty1, ty2 = max(y_bot - th, 0), min(y_bot + 1, h)
            if tx2 > tx1 and ty2 > ty1:
                rgb[ty1:ty2, tx1:tx2] = bark_color
            # Tapered canopy
            cy1, cy2 = max(y_bot - h_px, 0), min(y_bot - th + 1, h)
            if cy2 <= cy1:
                continue
            col = canopy_colors[proto % len(canopy_colors)]
            half_w = max(w_px // 2, 1)
            for row in range(cy1, cy2):
                frac = (row - (y_bot - h_px)) / max(h_px - th, 1)
                span = max(int(round(half_w * (0.25 + 0.85 * frac))), 1)
                cx1, cx2 = max(x_c - span, 0), min(x_c + span + 1, w)
                if cx2 > cx1:
                    rgb[row, cx1:cx2] = col

    def _draw_synthetic_forest_ir(
        self, seg: np.ndarray, normals: np.ndarray, depth: np.ndarray, ptz: PTZState, optics: Optics
    ) -> None:
        if self._forest_layout is None:
            return
        h, w = optics.height_px, optics.width_px
        layout = self._forest_layout
        projected: list[tuple[float, int, int, int, int]] = []
        for i in range(len(layout.positions_xyz)):
            base = layout.positions_xyz[i]
            tree_h = 12.0 * float(layout.scales_xyz[i, 2])
            tree_w = 5.4 * float(layout.scales_xyz[i, 0])
            p_base = project_world_to_pixel(ptz, optics, base)
            if p_base is None:
                continue
            u_px, v_base, d_m = p_base
            h_px = max(int(round(tree_h * optics.focal_px / d_m)), 2)
            w_px = max(int(round(tree_w * optics.focal_px / d_m)), 2)
            x_c = int(round(u_px))
            y_bot = int(round(v_base))
            if x_c + w_px < 0 or x_c - w_px >= w or y_bot < 0 or y_bot - h_px >= h:
                continue
            projected.append((d_m, x_c, y_bot, w_px, h_px))
        projected.sort(key=lambda item: item[0], reverse=True)
        for d_m, x_c, y_bot, w_px, h_px in projected:
            cy1, cy2 = max(y_bot - h_px, 0), min(y_bot + 1, h)
            cx1, cx2 = max(x_c - max(w_px // 2, 1), 0), min(x_c + max(w_px // 2, 1) + 1, w)
            if cy2 > cy1 and cx2 > cx1:
                seg[cy1:cy2, cx1:cx2] = SEG_GROUND
                depth[cy1:cy2, cx1:cx2] = np.minimum(depth[cy1:cy2, cx1:cx2], float(d_m))
                normals[cy1:cy2, cx1:cx2] = (0.25, -0.35, 0.88)

    def _rasterize_actors(
        self, ptz: PTZState, optics: Optics, actors: Sequence[RigActor]
    ) -> list[tuple[RigActor, int, int, int, int, float]]:
        placed = []
        for actor in actors:
            proj = project_world_to_pixel(ptz, optics, actor.xyz)
            if proj is None:
                continue
            u_px, v_px, depth_m = proj
            span_px = max(float(actor.span_m) * optics.focal_px / depth_m, 2.0)
            half_w = max(int(round(0.5 * span_px)), 1)
            half_h = max(int(round(0.35 * span_px)), 1)
            x1 = int(np.clip(round(u_px) - half_w, 0, optics.width_px))
            x2 = int(np.clip(round(u_px) + half_w + 1, 0, optics.width_px))
            y1 = int(np.clip(round(v_px) - half_h, 0, optics.height_px))
            y2 = int(np.clip(round(v_px) + half_h + 1, 0, optics.height_px))
            if x2 > x1 and y2 > y1:
                placed.append((actor, x1, y1, x2, y2, depth_m))
        return placed

    @staticmethod
    def _actor_silhouette_masks(
        actor: RigActor, x1: int, y1: int, x2: int, y2: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build a shaped `(body_mask, bomb_mask)` inside `[y1:y2, x1:x2]` instead of a flat square."""
        bh, bw = y2 - y1, x2 - x1
        if bw < 6 or bh < 5:
            return np.ones((bh, bw), dtype=bool), np.zeros((bh, bw), dtype=bool)

        yy = np.linspace(-1.0, 1.0, bh, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, bw, dtype=np.float32)[None, :]

        if actor.asset.class_name == "quad":
            # Central fuselage + 4 diagonal arms + 4 rotor pods + under-slung warhead
            fuselage = (xx * xx) / (0.28 ** 2) + (yy * yy) / (0.24 ** 2) <= 1.0
            arm1 = np.abs(yy - 0.65 * xx) <= 0.14
            arm2 = np.abs(yy + 0.65 * xx) <= 0.14
            arms = (arm1 | arm2) & (np.abs(xx) <= 0.86) & (np.abs(yy) <= 0.72)
            rotors = np.zeros((bh, bw), dtype=bool)
            for rx, ry in ((-0.72, -0.46), (0.72, -0.46), (-0.72, 0.46), (0.72, 0.46)):
                rotors |= ((xx - rx) ** 2) / (0.24 ** 2) + ((yy - ry) ** 2) / (0.16 ** 2) <= 1.0
            bomb = ((xx ** 2) / (0.34 ** 2) + ((yy - 0.36) ** 2) / (0.17 ** 2) <= 1.0)
            return (fuselage | arms | rotors | bomb), bomb

        if actor.asset.class_name == "bird":
            # Swept gull/raptor wing arch + compact torso
            torso = (xx ** 2) / (0.18 ** 2) + (yy ** 2) / (0.32 ** 2) <= 1.0
            wing_curve = -0.25 * np.abs(xx) + 0.20 * (xx ** 2)
            wings = (np.abs(yy - wing_curve) <= 0.20 * (1.05 - 0.55 * np.abs(xx))) & (np.abs(xx) <= 0.96)
            return (torso | wings), np.zeros((bh, bw), dtype=bool)

        oval = (xx ** 2) + (yy ** 2) <= 1.0
        return oval, np.zeros((bh, bw), dtype=bool)

    @staticmethod
    def _boxes_from_placed(
        placed: Sequence[tuple[RigActor, int, int, int, int, float]], optics: Optics
    ) -> list[tuple[int, int, float, float, float, float]]:
        boxes = []
        for actor, x1, y1, x2, y2, _ in placed:
            cx = ((x1 + x2) / 2.0) / optics.width_px
            cy = ((y1 + y2) / 2.0) / optics.height_px
            w = (x2 - x1) / optics.width_px
            h = (y2 - y1) / optics.height_px
            boxes.append((actor.track_id, actor.asset.class_id, cx, cy, w, h))
        return boxes

    def read_eo(
        self, ptz: PTZState, optics: Optics, actors: Sequence[RigActor], aovs: tuple[str, ...]
    ) -> tuple[np.ndarray, list[tuple[int, int, float, float, float, float]]]:
        assert aovs == EO_AOVS
        h, w = optics.height_px, optics.width_px
        horizon = int(np.clip(round(h * (self.horizon_frac + 0.25 * ptz.pitch_rad)), 1, h - 1))

        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        # Daytime sky gradient: deep clear blue overhead -> bright atmospheric blue at horizon
        sky_t = np.linspace(0.0, 1.0, horizon, dtype=np.float32)[:, None, None]
        sky_zenith = np.array([68.0, 134.0, 218.0], dtype=np.float32)
        sky_horiz = np.array([188.0, 216.0, 242.0], dtype=np.float32)
        rgb[:horizon] = np.round((1.0 - sky_t) * sky_zenith + sky_t * sky_horiz).astype(np.uint8)

        # Galilee limestone ridges -> olive earth -> green wadi floor
        gnd_rows = max(h - horizon, 1)
        gnd_t = np.linspace(0.0, 1.0, gnd_rows, dtype=np.float32)[:, None, None]
        ridge_tan = np.array([168.0, 156.0, 132.0], dtype=np.float32)
        olive_earth = np.array([112.0, 106.0, 74.0], dtype=np.float32)
        rgb[horizon:] = np.round((1.0 - gnd_t) * ridge_tan + gnd_t * olive_earth).astype(np.uint8)
        self._draw_synthetic_mountains_eo(rgb, ptz, optics)
        self._draw_synthetic_forest_eo(rgb, ptz, optics)

        placed = self._rasterize_actors(ptz, optics, actors)
        sand_u8 = _srgb_u8(BOMB_SAND_RGB)
        for actor, x1, y1, x2, y2, _ in placed:
            body_mask, bomb_mask = self._actor_silhouette_masks(actor, x1, y1, x2, y2)
            if actor.asset.class_name == "bird":
                body_lin = BIRD_BODY_PALETTE.get(actor.body_color, BIRD_BODY_PALETTE["dark_plumage"])
            else:
                body_lin = DRONE_BODY_PALETTE.get(actor.body_color, DRONE_BODY_PALETTE["black"])
            patch = rgb[y1:y2, x1:x2]
            patch[body_mask] = _srgb_u8(body_lin)
            patch[bomb_mask] = sand_u8
        return rgb, self._boxes_from_placed(placed, optics)

    def read_ir(
        self, ptz: PTZState, optics: Optics, actors: Sequence[RigActor], aovs: tuple[str, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, float, float, float, float]]]:
        assert aovs == IR_AOVS
        h, w = optics.height_px, optics.width_px
        horizon = int(np.clip(round(h * (self.horizon_frac + 0.25 * ptz.pitch_rad)), 1, h - 1))

        seg = np.full((h, w), SEG_SKY, dtype=np.int32)
        seg[horizon:] = SEG_GROUND
        normals = np.zeros((h, w, 3), dtype=np.float32)
        normals[..., 2] = 0.94
        normals[horizon:, :, 1] = np.linspace(0.0, 0.34, h - horizon, dtype=np.float32)[:, None]
        depth = np.full((h, w), np.inf, dtype=np.float32)
        depth[horizon:] = np.linspace(4800.0, 600.0, h - horizon, dtype=np.float32)[:, None]
        self._draw_synthetic_mountains_ir(seg, normals, depth, ptz, optics)
        self._draw_synthetic_forest_ir(seg, normals, depth, ptz, optics)

        placed = self._rasterize_actors(ptz, optics, actors)
        for actor, x1, y1, x2, y2, d_m in placed:
            body_mask, _ = self._actor_silhouette_masks(actor, x1, y1, x2, y2)
            seg_patch = seg[y1:y2, x1:x2]
            dep_patch = depth[y1:y2, x1:x2]
            nrm_patch = normals[y1:y2, x1:x2]
            seg_patch[body_mask] = actor.effective_seg_id
            dep_patch[body_mask] = d_m
            nrm_patch[body_mask] = (0.0, 0.0, 1.0)
        return seg, normals, depth, self._boxes_from_placed(placed, optics)


# --- Isaac Sim / Omniverse Replicator GPU Backend --------------------------------------


class IsaacReplicatorBackend:
    """Hardware-raytraced Omniverse Replicator backend (requires a running `SimulationApp`)."""

    SKY_DEPTH_CUTOFF_M = 11_500.0

    def __init__(self, ground: GroundZ, cfg: DatagenConfig) -> None:
        import omni.kit.app
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

        from app.datagen.terrain_builder import DEFAULT_USD, export_terrain_usd

        self._kit_app = omni.kit.app.get_app()
        self._rep = rep
        self._Gf = Gf
        self._Sdf = Sdf
        self._Usd = Usd
        self._UsdGeom = UsdGeom
        self._UsdShade = UsdShade
        self._Vt = Vt
        self.ground = ground
        self.cfg = cfg

        # Prevent RTX auto-exposure histogram from washing out daytime blue sky & dark drones to gray.
        try:
            import carb.settings

            settings = carb.settings.get_settings()
            settings.set("/rtx/post/histogram/enabled", False)
            settings.set("/rtx/post/aa/op", 3)
        except Exception:
            pass

        if not DEFAULT_USD.exists():
            export_terrain_usd(ground, DEFAULT_USD, visual_stride=2, collider_stride=8)

        ctx = omni.usd.get_context()
        ctx.new_stage()
        self.stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)

        self.stage.DefinePrim("/World", "Xform")
        self.stage.DefinePrim("/World/Materials", "Scope")
        self.stage.DefinePrim("/World/Targets", "Xform")
        self.stage.DefinePrim("/World/Rig", "Xform")

        terrain_prim = self.stage.DefinePrim("/World/Terrain", "Xform")
        terrain_prim.GetReferences().AddReference(DEFAULT_USD.as_posix())

        # Hide decimated ColliderMesh so it never z-fights with VisualMesh in viewport or EO renders.
        for desc in Usd.PrimRange(terrain_prim):
            if desc.GetName() == "ColliderMesh":
                UsdGeom.Imageable(desc).MakeInvisible()

        # Bind vertex-color UsdPreviewSurface onto terrain so VisualMesh never renders clay-gray.
        terrain_mat = self._create_vertex_color_material(
            "/World/Materials/TerrainVertexColorMat", roughness=0.88, emissive=False
        )
        UsdShade.MaterialBindingAPI.Apply(terrain_prim).Bind(
            terrain_mat, UsdShade.Tokens.strongerThanDescendants
        )

        # Light-blue daytime equirectangular DomeLight (visible sky + ambient daylight, zero shadow blocking,
        # infinite depth in IR distance_to_image_plane).
        sky_tex = self._ensure_daytime_sky_texture()
        sky_dome = UsdLux.DomeLight.Define(self.stage, Sdf.Path("/World/SkyDome"))
        sky_dome.CreateIntensityAttr(1000.0)
        sky_dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
        sky_dome.CreateTextureFileAttr(Sdf.AssetPath(sky_tex.as_posix()))
        sky_dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        # Rotate DomeLight +90 deg around X so Y-up equirectangular zenith maps to world +Z up.
        UsdGeom.Xformable(sky_dome.GetPrim()).AddRotateXOp().Set(90.0)

        sun_light = UsdLux.DistantLight.Define(self.stage, Sdf.Path("/World/SunLight"))
        sun_light.CreateIntensityAttr(2400.0)
        sun_light.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.92))
        sun_light.CreateAngleAttr(0.8)
        sun_xf = UsdGeom.Xformable(sun_light.GetPrim())
        sun_xf.AddRotateXYZOp().Set(Gf.Vec3f(-42.0, 0.0, 35.0))

        # Pre-build tactical drone, bomb, bird & camera-rig materials
        self._body_materials: dict[str, object] = {}
        for cname, rgb_lin in DRONE_BODY_PALETTE.items():
            self._body_materials[cname] = self._create_solid_material(
                f"/World/Materials/Drone_{cname}", rgb_lin, roughness=0.55, metallic=0.12
            )
        for cname, rgb_lin in BIRD_BODY_PALETTE.items():
            self._body_materials[cname] = self._create_solid_material(
                f"/World/Materials/Bird_{cname}", rgb_lin, roughness=0.72, metallic=0.02
            )
        self._bomb_sand_mat = self._create_solid_material(
            "/World/Materials/Bomb_sand", BOMB_SAND_RGB, roughness=0.66, metallic=0.05
        )
        self._rig_marker_mat = self._create_solid_material(
            "/World/Materials/RigHousing", (0.85, 0.35, 0.08), roughness=0.45, metallic=0.30
        )

        self.eo_cam = UsdGeom.Camera.Define(self.stage, Sdf.Path("/World/Rig/EOCamera"))
        self.ir_cam = UsdGeom.Camera.Define(self.stage, Sdf.Path("/World/Rig/IRCamera"))
        self.eo_cam.CreateClippingRangeAttr(Gf.Vec2f(0.5, float(cfg.far_clip_m)))
        self.ir_cam.CreateClippingRangeAttr(Gf.Vec2f(0.5, float(cfg.far_clip_m)))
        self._eo_cam_op = UsdGeom.Xformable(self.eo_cam.GetPrim()).AddTransformOp()
        self._ir_cam_op = UsdGeom.Xformable(self.ir_cam.GetPrim()).AddTransformOp()

        eo_res = cfg.native_res("eo")
        ir_res = cfg.native_res("ir")
        self.eo_rp = rep.create.render_product("/World/Rig/EOCamera", eo_res)
        self.ir_rp = rep.create.render_product("/World/Rig/IRCamera", ir_res)

        self.eo_rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self.eo_rgb_annot.attach([self.eo_rp])

        self.ir_depth_annot = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        self.ir_norm_annot = rep.AnnotatorRegistry.get_annotator("normals")
        self.ir_id_annot = rep.AnnotatorRegistry.get_annotator(
            "instance_id_segmentation", init_params={"colorize": False}
        )
        self.ir_depth_annot.attach([self.ir_rp])
        self.ir_norm_annot.attach([self.ir_rp])
        self.ir_id_annot.attach([self.ir_rp])

        self._actor_state: dict[int, tuple[str, str]] = {}
        self._actor_ops: dict[int, object] = {}
        self._eo_optics: Optics | None = None
        self._ir_optics: Optics | None = None
        self._last_step_key: tuple | None = None
        self._forest_instancer = self._init_forest_instancer()
        self._mountain_instancer = self._init_mountain_instancer()

    def _init_forest_instancer(self):
        """Create 3 lightweight Z-up USD tree prototypes + one PointInstancer (0 cost when empty)."""
        Gf, Sdf, UsdGeom, UsdShade, Vt = self._Gf, self._Sdf, self._UsdGeom, self._UsdShade, self._Vt

        bark_mat = self._create_solid_material(
            "/World/Materials/TreeBark", (0.14, 0.09, 0.05), roughness=0.92, metallic=0.0
        )
        pine_mat = self._create_solid_material(
            "/World/Materials/TreePine", (0.045, 0.115, 0.042), roughness=0.88, metallic=0.0
        )
        cypress_mat = self._create_solid_material(
            "/World/Materials/TreeCypress", (0.055, 0.130, 0.052), roughness=0.86, metallic=0.0
        )
        broadleaf_mat = self._create_solid_material(
            "/World/Materials/TreeBroadleaf", (0.095, 0.165, 0.058), roughness=0.84, metallic=0.0
        )

        self.stage.DefinePrim("/World/Forest", "Xform")
        self.stage.DefinePrim("/World/Forest/Prototypes", "Scope")

        def _bind(prim, mat) -> None:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants)

        # Prototype 0: Pine (trunk + 3 stacked cones, canonical 12 m height)
        p0_path = Sdf.Path("/World/Forest/Prototypes/Pine")
        self.stage.DefinePrim(p0_path, "Xform")
        trunk0 = UsdGeom.Cylinder.Define(self.stage, p0_path.AppendChild("Trunk"))
        trunk0.CreateAxisAttr(UsdGeom.Tokens.z)
        trunk0.CreateRadiusAttr(0.32)
        trunk0.CreateHeightAttr(4.5)
        UsdGeom.Xformable(trunk0.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 2.25))
        _bind(trunk0.GetPrim(), bark_mat)
        for idx, (rad, h_m, z_c) in enumerate(((2.9, 4.8, 5.6), (2.2, 4.2, 8.2), (1.4, 3.6, 10.4))):
            cone = UsdGeom.Cone.Define(self.stage, p0_path.AppendChild(f"Crown_{idx}"))
            cone.CreateAxisAttr(UsdGeom.Tokens.z)
            cone.CreateRadiusAttr(rad)
            cone.CreateHeightAttr(h_m)
            UsdGeom.Xformable(cone.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, z_c))
            _bind(cone.GetPrim(), pine_mat)

        # Prototype 1: Mediterranean Cypress (slender tall spire, canonical 12 m height)
        p1_path = Sdf.Path("/World/Forest/Prototypes/Cypress")
        self.stage.DefinePrim(p1_path, "Xform")
        trunk1 = UsdGeom.Cylinder.Define(self.stage, p1_path.AppendChild("Trunk"))
        trunk1.CreateAxisAttr(UsdGeom.Tokens.z)
        trunk1.CreateRadiusAttr(0.26)
        trunk1.CreateHeightAttr(2.8)
        UsdGeom.Xformable(trunk1.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.4))
        _bind(trunk1.GetPrim(), bark_mat)
        spire = UsdGeom.Cone.Define(self.stage, p1_path.AppendChild("Crown"))
        spire.CreateAxisAttr(UsdGeom.Tokens.z)
        spire.CreateRadiusAttr(1.45)
        spire.CreateHeightAttr(10.0)
        UsdGeom.Xformable(spire.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 7.2))
        _bind(spire.GetPrim(), cypress_mat)

        # Prototype 2: Broadleaf / Olive Oak (trunk + 3 overlapping canopy spheres, canonical 12 m height)
        p2_path = Sdf.Path("/World/Forest/Prototypes/Broadleaf")
        self.stage.DefinePrim(p2_path, "Xform")
        trunk2 = UsdGeom.Cylinder.Define(self.stage, p2_path.AppendChild("Trunk"))
        trunk2.CreateAxisAttr(UsdGeom.Tokens.z)
        trunk2.CreateRadiusAttr(0.38)
        trunk2.CreateHeightAttr(4.8)
        UsdGeom.Xformable(trunk2.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 2.4))
        _bind(trunk2.GetPrim(), bark_mat)
        for idx, (rad, off) in enumerate(((2.6, (0.0, 0.0, 8.2)), (2.1, (1.4, 0.8, 7.6)), (2.0, (-1.3, -0.9, 7.8)))):
            sph = UsdGeom.Sphere.Define(self.stage, p2_path.AppendChild(f"Crown_{idx}"))
            sph.CreateRadiusAttr(rad)
            UsdGeom.Xformable(sph.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*off))
            _bind(sph.GetPrim(), broadleaf_mat)

        instancer = UsdGeom.PointInstancer.Define(self.stage, Sdf.Path("/World/Forest/TreeInstancer"))
        instancer.CreatePrototypesRel().SetTargets([p0_path, p1_path, p2_path])
        instancer.CreateProtoIndicesAttr(Vt.IntArray([]))
        instancer.CreatePositionsAttr(Vt.Vec3fArray([]))
        instancer.CreateOrientationsAttr(Vt.QuathArray([]))
        instancer.CreateScalesAttr(Vt.Vec3fArray([]))
        return instancer

    def configure_forest(self, layout: ForestLayout | None) -> None:
        """Populate or clear the GPU PointInstancer trees for the current clip."""
        Gf, Vt = self._Gf, self._Vt
        if layout is None or len(layout.positions_xyz) == 0:
            self._forest_instancer.GetProtoIndicesAttr().Set(Vt.IntArray([]))
            self._forest_instancer.GetPositionsAttr().Set(Vt.Vec3fArray([]))
            self._forest_instancer.GetOrientationsAttr().Set(Vt.QuathArray([]))
            self._forest_instancer.GetScalesAttr().Set(Vt.Vec3fArray([]))
        else:
            indices = Vt.IntArray([int(i) for i in layout.proto_indices])
            positions = Vt.Vec3fArray(
                [Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in layout.positions_xyz]
            )
            half_yaw = 0.5 * layout.yaw_rad
            orientations = Vt.QuathArray(
                [Gf.Quath(float(np.cos(a)), 0.0, 0.0, float(np.sin(a))) for a in half_yaw]
            )
            scales = Vt.Vec3fArray(
                [Gf.Vec3f(float(s[0]), float(s[1]), float(s[2])) for s in layout.scales_xyz]
            )
            self._forest_instancer.GetProtoIndicesAttr().Set(indices)
            self._forest_instancer.GetPositionsAttr().Set(positions)
            self._forest_instancer.GetOrientationsAttr().Set(orientations)
            self._forest_instancer.GetScalesAttr().Set(scales)
        self._last_step_key = None

    def _init_mountain_instancer(self):
        """Create 3 jagged faceted Z-up rock-peak prototypes + one PointInstancer (0 cost when empty)."""
        Gf, Sdf, UsdGeom, UsdShade, Vt = self._Gf, self._Sdf, self._UsdGeom, self._UsdShade, self._Vt

        limestone_mat = self._create_solid_material(
            "/World/Materials/MountainLimestone", (0.40, 0.37, 0.32), roughness=0.94, metallic=0.0
        )
        sandstone_mat = self._create_solid_material(
            "/World/Materials/MountainSandstone", (0.44, 0.36, 0.27), roughness=0.92, metallic=0.0
        )
        slate_mat = self._create_solid_material(
            "/World/Materials/MountainSlate", (0.26, 0.27, 0.29), roughness=0.90, metallic=0.02
        )

        self.stage.DefinePrim("/World/Mountains", "Xform")
        self.stage.DefinePrim("/World/Mountains/Prototypes", "Scope")

        def _build_crag_mesh(
            prim_path,
            *,
            base_radii: tuple[float, ...],
            mid_radii: tuple[float, ...],
            mid_z: float,
            apex_xyz: tuple[float, float, float],
            mat,
        ) -> None:
            m = len(base_radii)
            angles = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False)
            pts: list = []
            # Base ring [0..m-1]
            for ang, r in zip(angles, base_radii):
                pts.append(Gf.Vec3f(float(r * np.cos(ang)), float(r * np.sin(ang)), 0.0))
            # Mid shoulder ring [m..2m-1] (slight angular twist for natural rocky creases)
            for ang, r in zip(angles + 0.18, mid_radii):
                pts.append(Gf.Vec3f(float(r * np.cos(ang)), float(r * np.sin(ang)), float(mid_z)))
            # Apex [2m]
            pts.append(Gf.Vec3f(float(apex_xyz[0]), float(apex_xyz[1]), float(apex_xyz[2])))

            apex_idx = 2 * m
            face_counts: list[int] = []
            face_indices: list[int] = []
            for i in range(m):
                j = (i + 1) % m
                # Lower wall: 2 CCW triangles (outward normals)
                face_counts.extend([3, 3])
                face_indices.extend([i, j, m + j, i, m + j, m + i])
                # Upper summit slope: CCW triangle to apex
                face_counts.append(3)
                face_indices.extend([m + i, m + j, apex_idx])

            mesh = UsdGeom.Mesh.Define(self.stage, prim_path)
            mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray(face_counts))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(face_indices))
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
                mat, UsdShade.Tokens.strongerThanDescendants
            )

        # Prototype 0: Tall jagged spire peak (canonical 100 m height)
        p0 = Sdf.Path("/World/Mountains/Prototypes/SpirePeak")
        _build_crag_mesh(
            p0,
            base_radii=(58.0, 44.0, 62.0, 48.0, 55.0, 42.0, 50.0),
            mid_radii=(30.0, 22.0, 34.0, 24.0, 28.0, 20.0, 26.0),
            mid_z=54.0,
            apex_xyz=(6.0, -4.0, 100.0),
            mat=limestone_mat,
        )

        # Prototype 1: Broad asymmetric ridge wall (canonical 100 m height)
        p1 = Sdf.Path("/World/Mountains/Prototypes/RidgeWall")
        _build_crag_mesh(
            p1,
            base_radii=(82.0, 52.0, 42.0, 76.0, 84.0, 54.0, 45.0),
            mid_radii=(52.0, 32.0, 24.0, 48.0, 54.0, 30.0, 26.0),
            mid_z=62.0,
            apex_xyz=(-12.0, 8.0, 100.0),
            mat=sandstone_mat,
        )

        # Prototype 2: Steep slate cliff massif (canonical 100 m height)
        p2 = Sdf.Path("/World/Mountains/Prototypes/CliffMassif")
        _build_crag_mesh(
            p2,
            base_radii=(66.0, 60.0, 48.0, 68.0, 52.0, 64.0, 46.0),
            mid_radii=(44.0, 38.0, 28.0, 42.0, 32.0, 40.0, 30.0),
            mid_z=68.0,
            apex_xyz=(4.0, 10.0, 100.0),
            mat=slate_mat,
        )

        instancer = UsdGeom.PointInstancer.Define(self.stage, Sdf.Path("/World/Mountains/CragInstancer"))
        instancer.CreatePrototypesRel().SetTargets([p0, p1, p2])
        instancer.CreateProtoIndicesAttr(Vt.IntArray([]))
        instancer.CreatePositionsAttr(Vt.Vec3fArray([]))
        instancer.CreateOrientationsAttr(Vt.QuathArray([]))
        instancer.CreateScalesAttr(Vt.Vec3fArray([]))
        return instancer

    def configure_mountains(self, layout: MountainLayout | None) -> None:
        """Populate or clear the GPU PointInstancer mountain crags for the current clip."""
        Gf, Vt = self._Gf, self._Vt
        if layout is None or len(layout.positions_xyz) == 0:
            self._mountain_instancer.GetProtoIndicesAttr().Set(Vt.IntArray([]))
            self._mountain_instancer.GetPositionsAttr().Set(Vt.Vec3fArray([]))
            self._mountain_instancer.GetOrientationsAttr().Set(Vt.QuathArray([]))
            self._mountain_instancer.GetScalesAttr().Set(Vt.Vec3fArray([]))
        else:
            indices = Vt.IntArray([int(i) for i in layout.proto_indices])
            positions = Vt.Vec3fArray(
                [Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in layout.positions_xyz]
            )
            half_yaw = 0.5 * layout.yaw_rad
            orientations = Vt.QuathArray(
                [Gf.Quath(float(np.cos(a)), 0.0, 0.0, float(np.sin(a))) for a in half_yaw]
            )
            scales = Vt.Vec3fArray(
                [Gf.Vec3f(float(s[0]), float(s[1]), float(s[2])) for s in layout.scales_xyz]
            )
            self._mountain_instancer.GetProtoIndicesAttr().Set(indices)
            self._mountain_instancer.GetPositionsAttr().Set(positions)
            self._mountain_instancer.GetOrientationsAttr().Set(orientations)
            self._mountain_instancer.GetScalesAttr().Set(scales)
        self._last_step_key = None

    @staticmethod
    def _ensure_daytime_sky_texture():
        """Generate a 360-deg light-blue daytime sky gradient PNG for UsdLux.DomeLight."""
        from pathlib import Path

        from imageio.v3 import imwrite

        sky_path = Path(__file__).resolve().parent / "assets" / "daytime_sky_equirect.png"
        if sky_path.exists():
            return sky_path

        h, w = 128, 256
        # Row 0 = zenith (+90 deg), row h/2 = horizon (0 deg), row h-1 = nadir (-90 deg)
        lat = np.linspace(0.5 * np.pi, -0.5 * np.pi, h, dtype=np.float32)
        zenith = np.array([105.0, 175.0, 245.0], dtype=np.float32)   # clear light-blue sky
        horizon = np.array([196.0, 224.0, 248.0], dtype=np.float32)  # bright pale-blue horizon
        ground_bounce = np.array([150.0, 148.0, 132.0], dtype=np.float32)

        img = np.zeros((h, w, 3), dtype=np.uint8)
        for i, ang in enumerate(lat):
            s = float(np.sin(ang))
            if s >= 0.0:
                t = float(np.clip(1.0 - s ** 0.55, 0.0, 1.0))
                col = (1.0 - t) * zenith + t * horizon
            else:
                t = float(np.clip(-s / 0.45, 0.0, 1.0))
                col = (1.0 - t) * horizon + t * ground_bounce
            img[i, :] = np.clip(np.round(col), 0, 255).astype(np.uint8)

        sky_path.parent.mkdir(parents=True, exist_ok=True)
        imwrite(sky_path, img)
        return sky_path

    def _create_solid_material(
        self, mat_path: str, rgb_lin: tuple[float, float, float], *, roughness: float, metallic: float
    ):
        Gf, Sdf, UsdShade = self._Gf, self._Sdf, self._UsdShade
        mat = UsdShade.Material.Define(self.stage, Sdf.Path(mat_path))
        shader = UsdShade.Shader.Define(self.stage, Sdf.Path(f"{mat_path}/Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(float(rgb_lin[0]), float(rgb_lin[1]), float(rgb_lin[2]))
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    def _create_vertex_color_material(self, mat_path: str, *, roughness: float, emissive: bool):
        Gf, Sdf, UsdShade = self._Gf, self._Sdf, self._UsdShade
        mat = UsdShade.Material.Define(self.stage, Sdf.Path(mat_path))
        shader = UsdShade.Shader.Define(self.stage, Sdf.Path(f"{mat_path}/Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        reader = UsdShade.Shader.Define(self.stage, Sdf.Path(f"{mat_path}/PrimvarReader"))
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
        reader.CreateInput("fallback", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.45, 0.55, 0.72))

        if emissive:
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                reader.ConnectableAPI(), "result"
            )
        else:
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                reader.ConnectableAPI(), "result"
            )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    def _normalize_and_color_model(self, actor_prim, actor: RigActor) -> None:
        """Auto-orient Y-up->Z-up, normalize to 1.0 m unit span, and apply tactical + sand bomb colors."""
        Gf, Sdf, Usd, UsdGeom, UsdShade = self._Gf, self._Sdf, self._Usd, self._UsdGeom, self._UsdShade
        model_path = f"{actor_prim.GetPath().pathString}/Model"
        model_prim = self.stage.DefinePrim(model_path, "Xform")
        usd_file = actor.asset.usd_path()
        if not usd_file.exists():
            raise FileNotFoundError(
                f"USD mesh not found for {actor.asset.slug}: {usd_file} "
                "(run temp/convertor.py to convert meshes to .usd)"
            )
        model_prim.GetReferences().AddReference(usd_file.as_posix())

        # Measure native bounding box and align Y-up Sketchfab imports to world Z-up
        purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=False)
        box = bbox_cache.ComputeLocalBound(model_prim).ComputeAlignedRange()
        if not box.IsEmpty():
            lo, hi = box.GetMin(), box.GetMax()
            dx, dy, dz = float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])
            rot_x_deg = 90.0 if dy < 0.72 * min(dx, dz) else 0.0
            if rot_x_deg > 0.0:
                # After +90 deg X rotation: (x, y, z) -> (x, -z, y)
                ctr = Gf.Vec3d(
                    0.5 * (lo[0] + hi[0]),
                    -0.5 * (lo[2] + hi[2]),
                    0.5 * (lo[1] + hi[1]),
                )
                max_span = max(dx, dy, dz, 1e-4)
            else:
                ctr = 0.5 * (lo + hi)
                max_span = max(dx, dy, dz, 1e-4)

            inv_s = 1.0 / max_span
            m_norm = Gf.Matrix4d(1.0)
            if rot_x_deg > 0.0:
                m_rot = Gf.Matrix4d(1.0)
                m_rot.SetRotate(Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), rot_x_deg))
                m_norm = m_norm * m_rot
            m_tr = Gf.Matrix4d(1.0)
            m_tr.SetTranslate(Gf.Vec3d(-ctr[0], -ctr[1], -ctr[2]))
            m_sc = Gf.Matrix4d(1.0)
            m_sc.SetScale(Gf.Vec3d(inv_s, inv_s, inv_s))
            UsdGeom.Xformable(model_prim).AddTransformOp().Set(m_norm * m_tr * m_sc)

        # Traverse descendants: color warhead/bomb parts sand, and drone/bird body with tactical palette
        body_mat = self._body_materials.get(
            actor.body_color,
            self._body_materials["dark_plumage" if actor.asset.class_name == "bird" else "black"],
        )
        found_bomb_part = False
        for desc in Usd.PrimRange(model_prim):
            path_l = desc.GetPath().pathString.lower()
            name_l = desc.GetName().lower()
            bound_name = ""
            if desc.HasAPI(UsdShade.MaterialBindingAPI):
                rel = UsdShade.MaterialBindingAPI(desc).GetDirectBindingRel()
                targets = rel.GetTargets()
                if targets:
                    bound_name = str(targets[0]).lower()
            combined = f"{name_l} {path_l} {bound_name}"
            if any(tok in combined for tok in BOMB_PART_KEYWORDS):
                UsdShade.MaterialBindingAPI.Apply(desc).Bind(
                    self._bomb_sand_mat, UsdShade.Tokens.strongerThanDescendants
                )
                found_bomb_part = True
            elif desc.IsA(UsdGeom.Gprim):
                UsdShade.MaterialBindingAPI.Apply(desc).Bind(
                    body_mat, UsdShade.Tokens.strongerThanDescendants
                )

        # For fused single-mesh combat quads without a separate warhead prim, attach an under-slung sand bomb
        if actor.asset.class_name == "quad" and not found_bomb_part:
            bomb_root = f"{actor_prim.GetPath().pathString}/PayloadBomb"
            self.stage.DefinePrim(bomb_root, "Xform")
            cyl = UsdGeom.Cylinder.Define(self.stage, Sdf.Path(f"{bomb_root}/Body"))
            cyl.CreateRadiusAttr(0.042)
            cyl.CreateHeightAttr(0.24)
            cyl.CreateAxisAttr(UsdGeom.Tokens.x)
            UsdGeom.Xformable(cyl.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(-0.02, 0.0, -0.065))

            cone = UsdGeom.Cone.Define(self.stage, Sdf.Path(f"{bomb_root}/WarheadNose"))
            cone.CreateRadiusAttr(0.048)
            cone.CreateHeightAttr(0.11)
            cone.CreateAxisAttr(UsdGeom.Tokens.x)
            UsdGeom.Xformable(cone.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.14, 0.0, -0.065))

            UsdShade.MaterialBindingAPI.Apply(self.stage.GetPrimAtPath(bomb_root)).Bind(
                self._bomb_sand_mat, UsdShade.Tokens.strongerThanDescendants
            )

    def _sync_camera(self, cam, xform_op, ptz: PTZState, optics: Optics) -> None:
        Gf = self._Gf
        cam.GetHorizontalApertureAttr().Set(float(optics.sensor_width_mm))
        cam.GetFocalLengthAttr().Set(float(optics.focal_mm))

        # USD camera looks down -Z with +Y up. Row-vector composition: rotate X(90+pitch), then Z(yaw-90).
        # IMPORTANT: use SetTranslateOnly() — SetTranslate() in Pixar Gf resets the rotation block to identity!
        rot_x = Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), 90.0 + float(np.degrees(ptz.pitch_rad)))
        rot_z = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), float(np.degrees(ptz.yaw_rad)) - 90.0)
        mat = Gf.Matrix4d(1.0)
        mat.SetRotate(rot_x * rot_z)
        mat.SetTranslateOnly(Gf.Vec3d(*[float(v) for v in ptz.cam_xyz]))
        xform_op.Set(mat)

    def _sync_actors(self, actors: Sequence[RigActor]) -> None:
        Gf, UsdGeom = self._Gf, self._UsdGeom
        active_ids = {a.track_id for a in actors}

        # Remove stale actor prims from previous clips or larger flocks
        for tid in list(self._actor_state):
            if tid not in active_ids:
                self.stage.RemovePrim(f"/World/Targets/Actor_{tid}")
                self._actor_state.pop(tid, None)
                self._actor_ops.pop(tid, None)

        for actor in actors:
            prim_path = f"/World/Targets/Actor_{actor.track_id}"
            want_sig = (actor.asset.slug, actor.body_color)
            if self._actor_state.get(actor.track_id) != want_sig:
                if self.stage.GetPrimAtPath(prim_path).IsValid():
                    self.stage.RemovePrim(prim_path)
                prim = self.stage.DefinePrim(prim_path, "Xform")
                self._normalize_and_color_model(prim, actor)
                self._actor_ops[actor.track_id] = UsdGeom.Xformable(prim).AddTransformOp()
                self._actor_state[actor.track_id] = want_sig

            # Compose per-frame world matrix: scale(span_m) -> roll(X) -> pitch(Y) -> yaw(Z) -> translate(xyz)
            s = float(actor.span_m)
            m_scale = Gf.Matrix4d(1.0)
            m_scale.SetScale(Gf.Vec3d(s, s, s))

            rot = (
                Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), float(np.degrees(actor.roll_rad)))
                * Gf.Rotation(Gf.Vec3d(0.0, 1.0, 0.0), float(np.degrees(actor.pitch_rad)))
                * Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), float(np.degrees(actor.yaw_rad)))
            )
            m_pose = Gf.Matrix4d(1.0)
            m_pose.SetRotate(rot)
            m_pose.SetTranslateOnly(Gf.Vec3d(*[float(v) for v in actor.xyz]))
            self._actor_ops[actor.track_id].Set(m_scale * m_pose)

    def setup_inspect_scene(
        self,
        ptz: PTZState,
        eo_optics: Optics,
        ir_optics: Optics,
        actors: Sequence[RigActor],
    ) -> None:
        """Populate the full colored scene + visible camera tower + side-view camera for free-fly GUI inspection."""
        Gf, Sdf, UsdGeom, UsdShade = self._Gf, self._Sdf, self._UsdGeom, self._UsdShade
        self._eo_optics = eo_optics
        self._ir_optics = ir_optics
        self._sync_camera(self.eo_cam, self._eo_cam_op, ptz, eo_optics)
        self._sync_camera(self.ir_cam, self._ir_cam_op, ptz, ir_optics)
        self._sync_actors(actors)

        # Visible orange camera rig housing & mast at ptz.cam_xyz so you can spot the camera tower while free-flying
        rig_vis = self.stage.DefinePrim("/World/Rig/TowerMarker", "Xform")
        box = UsdGeom.Cube.Define(self.stage, Sdf.Path("/World/Rig/TowerMarker/CameraBody"))
        box.CreateSizeAttr(0.8)
        UsdGeom.Xformable(box.GetPrim()).AddTranslateOp().Set(
            Gf.Vec3d(ptz.cam_xyz[0], ptz.cam_xyz[1], ptz.cam_xyz[2] - 0.8)
        )
        mast = UsdGeom.Cylinder.Define(self.stage, Sdf.Path("/World/Rig/TowerMarker/Mast"))
        mast.CreateRadiusAttr(0.18)
        mast.CreateHeightAttr(20.0)
        mast.CreateAxisAttr(UsdGeom.Tokens.z)
        UsdGeom.Xformable(mast.GetPrim()).AddTranslateOp().Set(
            Gf.Vec3d(ptz.cam_xyz[0], ptz.cam_xyz[1], ptz.cam_xyz[2] - 11.0)
        )
        UsdShade.MaterialBindingAPI.Apply(rig_vis).Bind(
            self._rig_marker_mat, UsdShade.Tokens.strongerThanDescendants
        )

        # Add a side-view camera aimed straight at the primary drone so you see its colored body + sand bomb from the side
        if actors:
            lead = actors[0]
            lx, ly, lz = lead.xyz
            side_dist = max(2.8 * float(lead.span_m), 2.2)
            # Place side camera perpendicular to drone yaw, slightly elevated
            side_yaw = lead.yaw_rad + 0.55 * np.pi
            sx = lx + side_dist * float(np.cos(side_yaw))
            sy = ly + side_dist * float(np.sin(side_yaw))
            sz = lz + 0.45 * float(lead.span_m)
            look_y, look_p, _ = look_angles((sx, sy, sz), (lx, ly, lz))

            side_cam = UsdGeom.Camera.Define(self.stage, Sdf.Path("/World/Rig/SideViewCamera"))
            side_cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, float(self.cfg.far_clip_m)))
            side_cam.GetHorizontalApertureAttr().Set(36.0)
            side_cam.GetFocalLengthAttr().Set(35.0)
            rot_x = Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), 90.0 + float(np.degrees(look_p)))
            rot_z = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), float(np.degrees(look_y)) - 90.0)
            m_side = Gf.Matrix4d(1.0)
            m_side.SetRotate(rot_x * rot_z)
            m_side.SetTranslateOnly(Gf.Vec3d(sx, sy, sz))
            UsdGeom.Xformable(side_cam.GetPrim()).AddTransformOp().Set(m_side)

            # Aim the interactive Isaac Sim GUI viewport at SideViewCamera so free-fly starts right next to the drone
            try:
                from omni.kit.viewport.utility import get_active_viewport

                vp = get_active_viewport()
                if vp is not None:
                    vp.set_active_camera("/World/Rig/SideViewCamera")
            except Exception:
                pass

        for _ in range(6):
            self._kit_app.update()

    def _step_if_needed(
        self, ptz: PTZState, eo_optics: Optics, ir_optics: Optics, actors: Sequence[RigActor]
    ) -> None:
        key = (
            ptz.cam_xyz,
            ptz.yaw_rad,
            ptz.pitch_rad,
            eo_optics.focal_mm,
            ir_optics.focal_mm,
            tuple(
                (a.track_id, a.asset.slug, a.body_color, a.xyz, a.yaw_rad, a.pitch_rad, a.roll_rad)
                for a in actors
            ),
        )
        if key == self._last_step_key:
            return
        self._sync_camera(self.eo_cam, self._eo_cam_op, ptz, eo_optics)
        self._sync_camera(self.ir_cam, self._ir_cam_op, ptz, ir_optics)
        self._sync_actors(actors)
        n_updates = 6 if self._last_step_key is None else 2
        for _ in range(n_updates):
            self._kit_app.update()
        self._last_step_key = key

    def read_eo(
        self, ptz: PTZState, optics: Optics, actors: Sequence[RigActor], aovs: tuple[str, ...]
    ) -> tuple[np.ndarray, list[tuple[int, int, float, float, float, float]]]:
        assert aovs == EO_AOVS
        self._eo_optics = optics
        self._step_if_needed(ptz, optics, self._ir_optics or optics, actors)
        raw = self.eo_rgb_annot.get_data()
        arr = np.asarray(raw["data"] if isinstance(raw, dict) else raw)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            if np.issubdtype(arr.dtype, np.floating):
                rgb = np.clip(arr[..., :3] * 255.0, 0, 255).astype(np.uint8)
            else:
                rgb = arr[..., :3].astype(np.uint8)
        else:
            rgb = np.zeros((optics.height_px, optics.width_px, 3), dtype=np.uint8)
        placed = SyntheticRigBackend(self.ground)._rasterize_actors(ptz, optics, actors)
        return rgb, SyntheticRigBackend._boxes_from_placed(placed, optics)

    def read_ir(
        self, ptz: PTZState, optics: Optics, actors: Sequence[RigActor], aovs: tuple[str, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, float, float, float, float]]]:
        assert aovs == IR_AOVS
        self._ir_optics = optics
        self._step_if_needed(ptz, self._eo_optics or optics, optics, actors)
        h, w = optics.height_px, optics.width_px

        raw_d = self.ir_depth_annot.get_data()
        raw_depth = np.asarray(raw_d["data"] if isinstance(raw_d, dict) else raw_d, dtype=np.float32)
        if raw_depth.shape[:2] == (h, w):
            depth = raw_depth.reshape(h, w).copy()
        else:
            depth = np.full((h, w), np.inf, dtype=np.float32)

        raw_n = self.ir_norm_annot.get_data()
        raw_norm = np.asarray(raw_n["data"] if isinstance(raw_n, dict) else raw_n, dtype=np.float32)
        if raw_norm.ndim == 3 and raw_norm.shape[:2] == (h, w) and raw_norm.shape[2] >= 3:
            normals = raw_norm[..., :3].copy()
        else:
            normals = np.zeros((h, w, 3), dtype=np.float32)
            normals[..., 2] = 1.0

        # SkySphere sits at 10,500 m -> anything >= 9,000 m or non-finite is cold sky
        is_sky = (~np.isfinite(depth)) | (depth >= self.SKY_DEPTH_CUTOFF_M) | (depth <= 0.0)
        depth[is_sky] = np.inf
        seg = np.where(is_sky, SEG_SKY, SEG_GROUND).astype(np.int32)

        # Lock 1: Replicator instance_id_segmentation maps every 3D mesh Gprim path directly
        id_out = self.ir_id_annot.get_data()
        id_arr = None
        id_to_labels: dict = {}
        if isinstance(id_out, dict):
            id_arr = np.asarray(id_out.get("data"))
            id_to_labels = id_out.get("info", {}).get("idToLabels", {}) or {}
        elif id_out is not None:
            id_arr = np.asarray(id_out)

        id_2d = id_arr.reshape(h, w) if (id_arr is not None and id_arr.shape[:2] == (h, w)) else None

        boxes: list[tuple[int, int, float, float, float, float]] = []
        for actor in actors:
            proj = project_world_to_pixel(ptz, optics, actor.xyz)
            if proj is None:
                continue
            u_px, v_px, d_m = proj
            span_px = max(float(actor.span_m) * optics.focal_px / d_m, 2.0)

            actor_mask = np.zeros((h, w), dtype=bool)
            prim_prefix = f"/World/Targets/Actor_{actor.track_id}/"
            prim_exact = f"/World/Targets/Actor_{actor.track_id}"
            if id_2d is not None and id_to_labels:
                for k, path_val in id_to_labels.items():
                    p_str = str(path_val)
                    if prim_prefix in p_str or p_str.endswith(prim_exact):
                        try:
                            actor_mask |= id_2d == int(k)
                        except (TypeError, ValueError):
                            pass

            # Lock 2: 3D raytraced depth silhouette around projected target (catches sub-meshes)
            pad = max(int(round(0.85 * span_px)), 3)
            wx1 = int(np.clip(round(u_px) - pad, 0, w))
            wx2 = int(np.clip(round(u_px) + pad + 1, 0, w))
            wy1 = int(np.clip(round(v_px) - pad, 0, h))
            wy2 = int(np.clip(round(v_px) + pad + 1, 0, h))
            if wx2 > wx1 and wy2 > wy1:
                win_d = depth[wy1:wy2, wx1:wx2]
                depth_tol = max(4.0, 2.5 * float(actor.span_m))
                depth_hit = np.isfinite(win_d) & (np.abs(win_d - d_m) <= depth_tol)
                actor_mask[wy1:wy2, wx1:wx2] |= depth_hit

            if actor_mask.any():
                seg[actor_mask] = actor.effective_seg_id
                ys, xs = np.nonzero(actor_mask)
                bx1, bx2 = int(xs.min()), int(xs.max()) + 1
                by1, by2 = int(ys.min()), int(ys.max()) + 1
            else:
                # Only if sub-pixel at extreme range (4-5 km), stamp minimal shaped silhouette, never a big box
                half_w = max(int(round(0.5 * min(span_px, 4.0))), 1)
                half_h = max(int(round(0.35 * min(span_px, 4.0))), 1)
                bx1 = int(np.clip(round(u_px) - half_w, 0, w))
                bx2 = int(np.clip(round(u_px) + half_w + 1, 0, w))
                by1 = int(np.clip(round(v_px) - half_h, 0, h))
                by2 = int(np.clip(round(v_px) + half_h + 1, 0, h))
                if bx2 > bx1 and by2 > by1:
                    body_m, _ = SyntheticRigBackend._actor_silhouette_masks(actor, bx1, by1, bx2, by2)
                    seg[by1:by2, bx1:bx2][body_m] = actor.effective_seg_id
                    depth[by1:by2, bx1:bx2][body_m] = d_m

            if bx2 > bx1 and by2 > by1:
                boxes.append(
                    (
                        actor.track_id,
                        actor.asset.class_id,
                        ((bx1 + bx2) / 2.0) / w,
                        ((by1 + by2) / 2.0) / h,
                        (bx2 - bx1) / w,
                        (by2 - by1) / h,
                    )
                )

        return seg, normals, depth, boxes


# --- Demo CLI --------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a Milestone B3 dual-camera rig smoke demo.")
    parser.add_argument("--demo", action="store_true", help="render a 10-frame EO/IR rig demo")
    parser.add_argument("--out", default="/tmp/rig_demo.png")
    args = parser.parse_args()

    if not args.demo:
        parser.error("pass --demo to run the local smoke test")

    cfg = DatagenConfig(sensor_tier="tier1")
    eo_opt = camera_optics(cfg, "eo", focal_mm=80.0)
    ir_opt = camera_optics(cfg, "ir", focal_mm=80.0)

    z = np.full((64, 64), 120.0, dtype=np.float32)
    ground = GroundZ(z=z, half_extent_m=5000.0)
    ptz = PTZState(cam_xyz=(0.0, 0.0, 140.0), yaw_rad=0.0, pitch_rad=0.04)

    rng = np.random.default_rng(7)
    spawn = spawn_in_frustum(ground, ptz, ir_opt, bucket_m=(300.0, 800.0), bg_mode="sky", rng=rng)
    asset = load_catalog()["meshy_tail_fiber_fpv"]
    backend = SyntheticRigBackend(ground)

    pos = np.array(spawn.xyz, dtype=np.float64)
    vel = np.array([-8.0, 14.0, 1.5], dtype=np.float64)
    dt_s = 1.0 / cfg.fps
    in_crop_count = 0
    last_frame: RigFrame | None = None

    for step in range(10):
        actor = RigActor(track_id=1, asset=asset, span_m=0.75, xyz=(float(pos[0]), float(pos[1]), float(pos[2])))
        last_frame = render_rig_frame(
            backend,
            ptz=ptz,
            eo_optics=eo_opt,
            ir_optics=ir_opt,
            actors=(actor,),
            sun=SunState(elevation_deg=25.0),
            rng=rng,
        )
        in_crop_count += int(last_frame.in_crop)
        pos = pos + vel * dt_s
        ptz = step_ptz(ptz, pos, dt_s, rng=rng)

    assert last_frame is not None
    from imageio.v3 import imwrite

    imwrite(args.out, last_frame.ir_u8)
    print(
        f"wrote {args.out}  ir_shape={last_frame.ir_u8.shape}  "
        f"eo_shape={last_frame.eo_rgb.shape}  "
        f"spawn_dist={spawn.distance_m:.1f} m  agl={spawn.agl_m:.1f} m  "
        f"in_crop={in_crop_count}/10  peak_T={last_frame.ir_temp_k.max():.2f} K"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
