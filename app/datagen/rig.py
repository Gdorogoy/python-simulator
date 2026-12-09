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
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from app.datagen.assets import AssetThermalConfig, load_catalog, project_hotspots
from app.datagen.config import EO_AOVS, IR_AOVS, DatagenConfig
from app.datagen.export_yolo import CropWindow, crop_origin, remap_box
from app.datagen.ir_composite import (
    DEFAULT_MATERIALS,
    SEG_GROUND,
    SEG_SKY,
    SEG_TREE,
    SEG_TREE_TRUNK,
    Hotspot2D,
    SunState,
    ThermalMaterial,
    beam_extinction,
    compose_ir,
)
from app.datagen.terrain_builder import GroundZ

DEFAULT_SENSOR_WIDTH_MM: dict[str, float] = {"eo": 12.8, "ir": 10.88}

# Two-tier fixed surveillance sector optics (plan.md §3.2/§3.3):
#   - tier1 (close/mid 300-2000 m): wide 53.13 deg HFOV (5 km wide at 5 km depth, 1x zoom)
#   - tier2 (confirmation 300-5000 m): 25x zoomed 2.29 deg HFOV (~200 m wide at 5 km depth)
SECTOR_DEPTH_M: float = 5000.0
SECTOR_WIDTH_M: float = 5000.0
SECTOR_HEIGHT_M: float = 1000.0
SECTOR_HFOV_RAD: float = float(2.0 * np.arctan((0.5 * SECTOR_WIDTH_M) / SECTOR_DEPTH_M))
SECTOR_HFOV_DEG: float = float(np.degrees(SECTOR_HFOV_RAD))
TIER_ZOOM_FACTOR: dict[str, float] = {"tier1": 1.0, "tier2": 25.0}


def sector_focal_mm(modality: str, sensor_tier: str = "tier1") -> float:
    """Focal length (mm) for `modality` and `sensor_tier`.

    `tier1` gives exact 53.13 deg wide HFOV (`12.8 mm` EO / `10.88 mm` IR);
    `tier2` applies `25x` optical zoom (`320.0 mm` EO / `272.0 mm` IR, `2.29 deg` HFOV) for 300-5000 m confirmation.
    """
    sw_mm = DEFAULT_SENSOR_WIDTH_MM[modality]
    zoom = TIER_ZOOM_FACTOR.get(sensor_tier, 1.0)
    return float((sw_mm / (2.0 * np.tan(0.5 * SECTOR_HFOV_RAD))) * zoom)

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


TREE_MESH_DIR = Path(__file__).resolve().parent / "assets_v2" / "meshes" / "trees"
TREE_HEIGHT_RANGE_M: tuple[float, float] = (5.0, 15.0)


@dataclass(frozen=True)
class ForestLayout:
    """Real-scale (5-15 m) trees placed behind the drone or around its launch point."""

    positions_xyz: np.ndarray   # (N, 3) float32 world meters (tree base snapped to terrain)
    proto_indices: np.ndarray   # (N,) int32 prototype index (wrapped mod loaded prototypes)
    scales_xyz: np.ndarray      # (N, 3) float32 (sx, sy, sz) relative to canonical 1.0 m height
    yaw_rad: np.ndarray         # (N,) float32 rotation around +Z
    start_frac: float           # d_start_m / r_horiz relative to drone start distance
    d_start_m: float            # horizontal meters from camera to nearest tree
    d_end_m: float              # horizontal meters from camera to farthest tree
    n_rows: int = 3             # 2-3 for 'row' pattern, 0 for 'scattered'
    pattern: str = "row"        # "row" (tight overlapping rows) | "scattered" (splattered clusters)
    placement: str = "behind"   # "behind" (backdrop behind drone) | "emerge" (drone flies from them)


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
    boxes: list[tuple[int, int, float, float, float, float]]  # (track_id, class_id, cx, cy, w, h) in IR raster
    in_crop: bool                                           # primary target inside IR train crop
    regular_rgb: np.ndarray | None = None                   # (H_eo, W_eo, 3) uint8 raw camera view
    eo_boxes: list[tuple[int, int, float, float, float, float]] | None = None  # exact 16:9 EO raster boxes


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
    max_agl_m: float | None = None,
    crop_margin: float = 0.35,
    use_full_fov: bool = False,
    rng: np.random.Generator | None = None,
) -> SpawnPoint:
    """Spawn a target at `bucket_m` inside the camera frustum (full wide sector or central crop) and AGL bounds."""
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
    half_x = crop_margin * (optics.fov_x_rad if use_full_fov else optics.crop_fov_rad)
    half_y = crop_margin * (optics.fov_y_rad if use_full_fov else optics.crop_fov_rad)
    d_yaw = float(rng.uniform(-half_x, half_x))

    if bg_mode == "sky":
        d_pitch = float(rng.uniform(0.05 * half_y, half_y))
    elif bg_mode == "ground":
        d_pitch = float(rng.uniform(-half_y, -0.05 * half_y))
    elif bg_mode == "forest":
        d_pitch = float(rng.uniform(-0.35 * half_y, 0.15 * half_y))
    elif bg_mode == "mountains":
        d_pitch = float(rng.uniform(-0.25 * half_y, 0.25 * half_y))
    else:
        d_pitch = float(rng.uniform(-0.25 * half_y, 0.25 * half_y))

    ray_yaw = ptz.yaw_rad + d_yaw
    ray_pitch = ptz.pitch_rad + d_pitch
    horiz_m = r_m * float(np.cos(ray_pitch))

    x = float(ptz.cam_xyz[0]) + horiz_m * float(np.cos(ray_yaw))
    y = float(ptz.cam_xyz[1]) + horiz_m * float(np.sin(ray_yaw))
    z_ray = float(ptz.cam_xyz[2]) + r_m * float(np.sin(ray_pitch))
    z_gnd = float(ground.at(x, y))
    z = max(z_gnd + float(min_agl_m), z_ray)
    if max_agl_m is not None:
        z = min(z, z_gnd + float(max_agl_m))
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
    placement: str = "behind",
    pattern: str | None = None,
    tree_height_range_m: tuple[float, float] = TREE_HEIGHT_RANGE_M,
    n_rows: int | None = None,
    tree_count: int | None = None,
) -> ForestLayout:
    """Place real-size (5-15 m) trees behind the drone ('behind') or around its launch ('emerge').

    Supports two natural arrangements:
      - ``pattern="row"``: tight close-packed 2-3 staggered rows right across the view (dense backdrop).
      - ``pattern="scattered"``: trees splattered organically here and there in loose clumps + solo trees.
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

    eff_placement = "emerge" if placement == "emerge" else "behind"
    eff_pattern = pattern if pattern in ("row", "scattered") else ("row" if rng.random() < 0.5 else "scattered")

    if eff_placement == "behind":
        # Strictly behind the drone so the drone flies cleanly in front of / above the trees
        d_start = r_horiz + float(rng.uniform(8.0, 22.0))
    else:
        # Drone starts right at/within the front edge of the trees and flies out toward the camera
        d_start = max(r_horiz - float(rng.uniform(4.0, 10.0)), 40.0)

    half_w = float(np.clip(0.18 * r_horiz, 45.0, 160.0))
    dist_list: list[float] = []
    lat_list: list[float] = []

    if eff_pattern == "row":
        rows = int(rng.integers(2, 4)) if n_rows is None else max(int(n_rows), 2)
        row_spacing = float(rng.uniform(5.5, 9.0))
        col_spacing = float(rng.uniform(4.5, 7.5))
        cols = np.arange(-half_w, half_w + 1e-6, col_spacing, dtype=np.float64)
        for r_idx in range(rows):
            stagger = 0.5 * col_spacing if (r_idx % 2 == 1) else 0.0
            row_d = d_start + r_idx * row_spacing
            for c_lat in cols:
                d_j = max(row_d + float(rng.uniform(-1.2, 1.2)), d_start)
                l_j = float(c_lat) + stagger + float(rng.uniform(-1.2, 1.2))
                dist_list.append(d_j)
                lat_list.append(l_j)
    else:
        # Splattered naturally here and there: loose sub-clumps + solo scattered trees behind the drone
        rows = 0
        depth_span = float(rng.uniform(60.0, 140.0))
        n_clumps = int(rng.integers(8, 15))
        for _ in range(n_clumps):
            cd = d_start + float(rng.uniform(0.0, depth_span))
            cl = float(rng.uniform(-half_w, half_w))
            k = int(rng.integers(3, 8))
            for _ in range(k):
                dist_list.append(max(cd + float(rng.normal(0.0, 6.0)), d_start))
                lat_list.append(cl + float(rng.normal(0.0, 7.0)))
        n_solo = int(rng.integers(25, 50))
        for _ in range(n_solo):
            dist_list.append(d_start + float(rng.uniform(0.0, depth_span)))
            lat_list.append(float(rng.uniform(-half_w * 1.15, half_w * 1.15)))

    dist_along = np.asarray(dist_list, dtype=np.float64)
    lat = np.asarray(lat_list, dtype=np.float64)
    if tree_count is not None and len(dist_along) > int(tree_count):
        keep = rng.choice(len(dist_along), size=max(int(tree_count), 1), replace=False)
        dist_along = dist_along[keep]
        lat = lat[keep]

    n = len(dist_along)
    tx = cam_x + dist_along * fx + lat * rx
    ty = cam_y + dist_along * fy + lat * ry
    tz = np.asarray(ground.at(tx, ty), dtype=np.float64)  # exact terrain height (root origin = tree base)

    lo_h, hi_h = float(tree_height_range_m[0]), float(tree_height_range_m[1])
    sz = rng.uniform(lo_h, hi_h, size=n)  # uniform root scale only (5..15 m tall, never non-uniform)

    proto_indices = rng.integers(0, 12, size=n, dtype=np.int32)
    positions_xyz = np.stack([tx, ty, tz], axis=-1).astype(np.float32)
    scales_xyz = np.stack([sz, sz, sz], axis=-1).astype(np.float32)
    yaw_rad = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float32)
    d_min = float(np.min(dist_along))

    return ForestLayout(
        positions_xyz=positions_xyz,
        proto_indices=proto_indices,
        scales_xyz=scales_xyz,
        yaw_rad=yaw_rad,
        start_frac=d_min / max(r_horiz, 1.0),
        d_start_m=d_min,
        d_end_m=float(np.max(dist_along)),
        n_rows=rows,
        pattern=eff_pattern,
        placement=eff_placement,
    )


def sample_inbound_forest_layout(
    ground: GroundZ,
    ptz: PTZState,
    target_xyz: Sequence[float],
    *,
    rng: np.random.Generator | None = None,
    tree_count: int | None = None,
    height_range_m: tuple[float, float] = (5.0, 15.0),
    depth_range_m: tuple[float, float] = (20.0, 200.0),
) -> ForestLayout:
    """Place 20-60 real trees (5-15 m tall) in natural clusters at 20-200 m depth.

    Trunks touch the ground (`z = ground - 0.15 m`); a narrow corridor along the foreground
    camera-to-drone ray stays open so the approaching drone stays unobstructed.
    """
    rng = np.random.default_rng() if rng is None else rng
    cam_x, cam_y = float(ptz.cam_xyz[0]), float(ptz.cam_xyz[1])
    fx, fy = float(np.cos(ptz.yaw_rad)), float(np.sin(ptz.yaw_rad))
    rx, ry = -fy, fx

    dx_t = float(target_xyz[0]) - cam_x
    dy_t = float(target_xyz[1]) - cam_y
    r_target = max(float(np.hypot(dx_t, dy_t)), 60.0)
    lat_target = dx_t * rx + dy_t * ry

    n_trees = int(rng.integers(28, 56)) if tree_count is None else int(np.clip(tree_count, 20, 60))
    d_lo, d_hi = float(depth_range_m[0]), float(depth_range_m[1])
    n_clusters = int(rng.integers(4, 8))

    dist_list: list[float] = []
    lat_list: list[float] = []
    # Build natural clusters at varied depths 20-200 m across the camera's 40-70 deg cone
    cluster_depths = np.linspace(d_lo + 8.0, d_hi - 10.0, n_clusters) + rng.uniform(-6.0, 6.0, size=n_clusters)
    for ci, cd in enumerate(cluster_depths):
        cd = float(np.clip(cd, d_lo, d_hi))
        max_lat = 0.48 * cd
        # Alternate left/right clusters in foreground; full width behind the drone
        if cd < r_target:
            side = -1.0 if (ci % 2 == 0) else 1.0
            cl = side * float(rng.uniform(max(10.0, 0.16 * cd), max(16.0, 0.44 * cd)))
        else:
            cl = float(rng.uniform(-max_lat, max_lat))
        k = max(n_trees // n_clusters, 3)
        for _ in range(k):
            if len(dist_list) >= n_trees:
                break
            td = float(np.clip(cd + rng.normal(0.0, 7.5), d_lo, d_hi))
            tl = float(np.clip(cl + rng.normal(0.0, 7.0), -0.52 * td, 0.52 * td))
            # Keep narrow foreground sightline lane clear in front of drone
            if td < r_target - 4.0 and abs(tl - lat_target * (td / r_target)) < 8.5:
                tl += 10.0 if tl >= 0.0 else -10.0
            dist_list.append(td)
            lat_list.append(tl)

    while len(dist_list) < n_trees:
        td = float(rng.uniform(d_lo, d_hi))
        tl = float(rng.uniform(-0.48 * td, 0.48 * td))
        if td < r_target - 4.0 and abs(tl - lat_target * (td / r_target)) < 8.5:
            tl += 10.0 if tl >= 0.0 else -10.0
        dist_list.append(td)
        lat_list.append(tl)

    dist_along = np.asarray(dist_list[:n_trees], dtype=np.float64)
    lat = np.asarray(lat_list[:n_trees], dtype=np.float64)
    tx = cam_x + dist_along * fx + lat * rx
    ty = cam_y + dist_along * fy + lat * ry
    # Exact terrain height at (x, y) — root origin == tree base
    tz = np.asarray(ground.at(tx, ty), dtype=np.float64)

    # Strictly uniform scale on tree root only (5-15 m tall, never non-uniform)
    sz = rng.uniform(float(height_range_m[0]), float(height_range_m[1]), size=n_trees)

    return ForestLayout(
        positions_xyz=np.stack([tx, ty, tz], axis=-1).astype(np.float32),
        proto_indices=rng.integers(0, 12, size=n_trees, dtype=np.int32),
        scales_xyz=np.stack([sz, sz, sz], axis=-1).astype(np.float32),
        yaw_rad=rng.uniform(0.0, 2.0 * np.pi, size=n_trees).astype(np.float32),
        start_frac=float(np.min(dist_along)) / r_target,
        d_start_m=float(np.min(dist_along)),
        d_end_m=float(np.max(dist_along)),
        n_rows=0,
        pattern="clusters",
        placement="inbound",
    )


def sample_mountain_layout(
    ground: GroundZ,
    ptz: PTZState,
    target_xyz: Sequence[float],
    *,
    rng: np.random.Generator | None = None,
    crag_count: int = 64,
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

    # Strictly behind the target (+210 m buffer > max scaled crag radius ~193 m so no rock swallows the drone)
    d_start = max(1.22 * r_horiz, r_horiz + 210.0)
    d_end = max(1.95 * r_horiz, d_start + 700.0)
    half_w = max(0.58 * d_start, 400.0)

    n = max(int(crag_count), 1)
    dist_along = rng.uniform(d_start, d_end, size=n)
    # Concentrate ~35% of peaks near the optical axis so narrow 25x (2.29 deg) Tier 2 views
    # always frame rocky ridges behind the drone, while the rest span the wide 53 deg horizon.
    n_center = min(n, max(n // 3, 6))
    lat_center = rng.uniform(-0.08 * d_start, 0.08 * d_start, size=n_center)
    lat_wide = rng.uniform(-half_w, half_w, size=n - n_center)
    lat = np.concatenate([lat_center, lat_wide])

    mx = cam_x + dist_along * fx + lat * rx
    my = cam_y + dist_along * fy + lat * ry
    # Sink base into slope (and never above the camera-to-target sightline so narrow tele lenses
    # always see the cliff face rather than looking underneath a high ridge footing).
    dz_ray = float(target_xyz[2]) - cam_z
    z_ray = cam_z + (dist_along / max(r_horiz, 1.0)) * dz_ray
    mz = np.minimum(np.asarray(ground.at(mx, my), dtype=np.float64) - 18.0, z_ray - 30.0)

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
    for ch, haze_val in enumerate((132.0, 180.0, 236.0)):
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
    ground_thermal_offset_k: np.ndarray | None = None,
    canopy_noise_sigma_k: float = 2.0,
    psf_sigma_px: float = 0.65,
    apply_eo_haze: bool = True,
    return_temp: bool = True,
    rng: np.random.Generator | None = None,
) -> RigFrame:
    """Read split EO/IR AOVs, project each actor's 3D +K hotspots (B2), and run `compose_ir` (A1)."""
    rng = np.random.default_rng() if rng is None else rng

    regular_rgb, eo_boxes = backend.read_eo(ptz, eo_optics, actors, EO_AOVS)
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
        ground_thermal_offset_k=ground_thermal_offset_k,
        canopy_noise_sigma_k=canopy_noise_sigma_k,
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
        eo_boxes=eo_boxes,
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
            tree_h = float(layout.scales_xyz[i, 2])
            tree_w = 0.75 * float(layout.scales_xyz[i, 0])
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
            # Ground shadow directly beneath canopy base
            sh_rx = max(int(round(0.45 * w_px)), 2)
            sh_ry = max(int(round(0.10 * h_px)), 1)
            sy1, sy2 = max(y_bot - sh_ry, 0), min(y_bot + sh_ry + 1, h)
            sx1, sx2 = max(x_c - sh_rx, 0), min(x_c + sh_rx + 1, w)
            if sy2 > sy1 and sx2 > sx1:
                yy, xx = np.ogrid[sy1:sy2, sx1:sx2]
                ell = ((xx - x_c) / max(sh_rx, 1.0)) ** 2 + ((yy - y_bot) / max(sh_ry, 1.0)) ** 2 <= 1.0
                patch = rgb[sy1:sy2, sx1:sx2]
                patch[ell] = (patch[ell].astype(np.float32) * 0.55).astype(np.uint8)
            # Trunk extends cleanly INTO the lower canopy (zero sky gap)
            tw = max(w_px // 12, 1)
            th_trunk = max(int(round(0.45 * h_px)), 2)
            th_canopy_bot = max(int(round(0.28 * h_px)), 1)
            tx1, tx2 = max(x_c - tw, 0), min(x_c + tw + 1, w)
            ty1, ty2 = max(y_bot - th_trunk, 0), min(y_bot + 1, h)
            if tx2 > tx1 and ty2 > ty1:
                rgb[ty1:ty2, tx1:tx2] = bark_color
            # Tapered canopy overlapping top of trunk
            cy1, cy2 = max(y_bot - h_px, 0), min(y_bot - th_canopy_bot + 1, h)
            if cy2 <= cy1:
                continue
            col = canopy_colors[proto % len(canopy_colors)]
            half_w = max(w_px // 2, 1)
            for row in range(cy1, cy2):
                frac = (row - (y_bot - h_px)) / max(h_px - th_canopy_bot, 1)
                span = max(int(round(half_w * (0.20 + 0.85 * frac))), 1)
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
            tree_h = float(layout.scales_xyz[i, 2])
            tree_w = 0.75 * float(layout.scales_xyz[i, 0])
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
            th = max(h_px // 3, 1)
            tw = max(w_px // 12, 1)
            # Tapered canopy (mid-grey with per-leaf noise)
            cy1, cy2 = max(y_bot - h_px, 0), min(y_bot - th + 1, h)
            half_w = max(w_px // 2, 1)
            for row in range(cy1, cy2):
                frac = (row - (y_bot - h_px)) / max(h_px - th, 1)
                span = max(int(round(half_w * (0.20 + 0.85 * frac))), 1)
                cx1, cx2 = max(x_c - span, 0), min(x_c + span + 1, w)
                if cx2 > cx1:
                    seg[row, cx1:cx2] = SEG_TREE
                    depth[row, cx1:cx2] = np.minimum(depth[row, cx1:cx2], float(d_m))
                    normals[row, cx1:cx2] = (0.25, -0.35, 0.88)
            # Trunk (slightly warmer than canopy)
            ty1, ty2 = max(y_bot - th, 0), min(y_bot + 1, h)
            tx1, tx2 = max(x_c - tw, 0), min(x_c + tw + 1, w)
            if ty2 > ty1 and tx2 > tx1:
                seg[ty1:ty2, tx1:tx2] = SEG_TREE_TRUNK
                depth[ty1:ty2, tx1:tx2] = np.minimum(depth[ty1:ty2, tx1:tx2], float(d_m))
                normals[ty1:ty2, tx1:tx2] = (0.15, -0.20, 0.96)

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
        # Clear blue daytime sky gradient (always vivid sky blue overhead through horizon)
        sky_t = np.linspace(0.0, 1.0, horizon, dtype=np.float32)[:, None, None]
        sky_zenith = np.array([42.0, 114.0, 226.0], dtype=np.float32)
        sky_horiz = np.array([96.0, 168.0, 240.0], dtype=np.float32)
        rgb[:horizon] = np.round((1.0 - sky_t) * sky_zenith + sky_t * sky_horiz).astype(np.uint8)

        # Textured grass/dirt ground plane (perspective-scaled olive grass & dirt patches, never flat)
        gnd_rows = max(h - horizon, 1)
        gnd_t = np.linspace(0.0, 1.0, gnd_rows, dtype=np.float32)[:, None]
        ridge_tan = np.array([148.0, 140.0, 108.0], dtype=np.float32)
        olive_grass = np.array([86.0, 104.0, 62.0], dtype=np.float32)
        dirt_brown = np.array([124.0, 106.0, 76.0], dtype=np.float32)
        u_grid = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        inv_z = 1.0 / (0.04 + gnd_t)
        wx = u_grid * inv_z * 3.5 + float(np.cos(ptz.yaw_rad))
        wy = inv_z * 3.5 + float(np.sin(ptz.yaw_rad))
        patch = 0.5 + 0.5 * (
            0.55 * np.sin(wx * 2.7 + wy * 1.9) * np.cos(wx * 1.3 - wy * 2.4)
            + 0.45 * np.sin(wx * 7.1 - wy * 5.3)
        )
        base_gnd = (1.0 - gnd_t[..., None]) * ridge_tan + gnd_t[..., None] * olive_grass
        textured = (1.0 - 0.42 * patch[..., None]) * base_gnd + (0.42 * patch[..., None]) * dirt_brown
        rgb[horizon:] = np.clip(np.round(textured), 0, 255).astype(np.uint8)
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

        # Always-blue daytime equirectangular DomeLight (never washed-out white or grey-beige,
        # infinite depth in IR distance_to_image_plane).
        sky_tex = self._ensure_daytime_sky_texture()
        sky_dome = UsdLux.DomeLight.Define(self.stage, Sdf.Path("/World/SkyDome"))
        sky_dome.CreateIntensityAttr(650.0)
        sky_dome.CreateColorAttr(Gf.Vec3f(0.58, 0.80, 1.0))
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
        # Tick Kit after new_stage() + camera creation so OmniGraph initializes cleanly before Replicator
        self._kit_app.update()
        self.eo_rp = rep.create.render_product("/World/Rig/EOCamera", eo_res)
        self.ir_rp = rep.create.render_product("/World/Rig/IRCamera", ir_res)
        self._kit_app.update()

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
        self._cleaned_usd_paths: set[str] = set()
        self._eo_optics: Optics | None = None
        self._ir_optics: Optics | None = None
        self._last_step_key: tuple | None = None
        self._near_ground_mat = self._create_ground_texture_material()
        self._near_ground_mesh = None
        self._tree_asset_specs: list[tuple[Path, float, float]] = self._init_tree_assets()
        self._active_tree_count: int = 0
        self._mountain_instancer = self._init_mountain_instancer()

    @staticmethod
    def _ensure_ground_texture() -> Path:
        """Generate a seamless 512x512 grass/dirt/pebble albedo PNG for textured near-ground parallax."""
        from imageio.v3 import imwrite

        tex_path = Path(__file__).resolve().parent / "assets" / "terrain_grass_dirt.png"
        if tex_path.exists():
            return tex_path

        size = 512
        rng = np.random.default_rng(2026)
        grid = np.linspace(0.0, 2.0 * np.pi, size, endpoint=False, dtype=np.float32)
        yy, xx = np.meshgrid(grid, grid, indexing="ij")
        # Multi-frequency tileable organic grass/dirt blotches
        f = np.zeros((size, size), dtype=np.float32)
        for freq, amp in ((2.0, 0.35), (5.0, 0.28), (11.0, 0.20), (23.0, 0.12), (47.0, 0.05)):
            ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
            f += amp * (0.5 + 0.5 * np.sin(freq * xx + ph1) * np.cos(freq * yy + ph2))
        grain = rng.normal(0.0, 0.06, size=(size, size)).astype(np.float32)
        t = np.clip(f + grain, 0.0, 1.0)[..., None]

        grass = np.array([76.0, 98.0, 52.0], dtype=np.float32)
        dirt = np.array([134.0, 114.0, 82.0], dtype=np.float32)
        img = np.clip(np.round((1.0 - t) * grass + t * dirt), 0, 255).astype(np.uint8)
        tex_path.parent.mkdir(parents=True, exist_ok=True)
        imwrite(tex_path, img)
        return tex_path

    def _create_ground_texture_material(self):
        """Create a UsdPreviewSurface material bound to `terrain_grass_dirt.png` via `st` UVs."""
        Gf, Sdf, UsdShade = self._Gf, self._Sdf, self._UsdShade
        tex_path = self._ensure_ground_texture()
        mat_path = "/World/Materials/NearGroundGrassDirt"
        mat = UsdShade.Material.Define(self.stage, Sdf.Path(mat_path))
        shader = UsdShade.Shader.Define(self.stage, Sdf.Path(f"{mat_path}/Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.94)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)

        st_reader = UsdShade.Shader.Define(self.stage, Sdf.Path(f"{mat_path}/STReader"))
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

        tex = UsdShade.Shader.Define(self.stage, Sdf.Path(f"{mat_path}/DiffuseTex"))
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(tex_path.as_posix()))
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")

        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.ConnectableAPI(), "rgb"
        )
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    def configure_near_ground(self, cam_xyz: Sequence[float], yaw_rad: float) -> None:
        """Place a high-res textured grass/dirt mesh with slight height noise across 0-240 m foreground."""
        Gf, Sdf, UsdGeom, UsdShade, Vt = self._Gf, self._Sdf, self._UsdGeom, self._UsdShade, self._Vt
        nx, ny = 64, 64
        fx, fy = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
        rx, ry = -fy, fx
        cx, cy = float(cam_xyz[0]), float(cam_xyz[1])

        u_dist = np.linspace(-20.0, 240.0, ny, dtype=np.float64)
        v_lat = np.linspace(-150.0, 150.0, nx, dtype=np.float64)
        uu, vv = np.meshgrid(u_dist, v_lat, indexing="ij")
        wx = cx + uu * fx + vv * rx
        wy = cy + uu * fy + vv * ry
        # Gentle height micro-noise (+/- 0.10 m) over terrain so trees stay within 0.2 m of surface
        noise_z = 0.06 * np.sin(wx * 0.28) * np.cos(wy * 0.24) + 0.04 * np.sin(wx * 0.71 - wy * 0.63)
        wz = np.asarray(self.ground.at(wx, wy), dtype=np.float64) + 0.03 + noise_z

        pts = Vt.Vec3fArray(
            [Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in zip(wx.ravel(), wy.ravel(), wz.ravel())]
        )
        uvs = Vt.Vec2fArray(
            [Gf.Vec2f(float(u / 10.0), float(v / 10.0)) for u, v in zip(uu.ravel(), vv.ravel())]
        )

        prim_path = Sdf.Path("/World/Terrain/NearGroundPatch")
        if self._near_ground_mesh is None:
            mesh = UsdGeom.Mesh.Define(self.stage, prim_path)
            counts: list[int] = []
            indices: list[int] = []
            for j in range(ny - 1):
                for i in range(nx - 1):
                    v00 = j * nx + i
                    v10 = v00 + 1
                    v01 = (j + 1) * nx + i
                    v11 = v01 + 1
                    counts.extend([3, 3])
                    indices.extend([v00, v10, v11, v00, v11, v01])
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            pv_api = UsdGeom.PrimvarsAPI(mesh.GetPrim())
            st_pv = pv_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st_pv.Set(uvs)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
                self._near_ground_mat, UsdShade.Tokens.strongerThanDescendants
            )
            self._near_ground_mesh = mesh
        self._near_ground_mesh.GetPointsAttr().Set(pts)
        self._last_step_key = None

    def _extract_paired_trees_from_usdz(self, usdz_path: Path) -> list[tuple[Path, float, float]]:
        """Bake paired (Trunk + Canopy) trees from a multi-tree USDZ into clean Z-up 1.0 m single-tree USDs.

        Fixes all multi-tree pack bugs at the source:
          - Pairs each `structure_*` trunk with its matching `foliage_*` canopy (never splits trunk/canopy).
          - Extracts embedded leaf/bark PNG/JPG textures and binds UsdPreviewSurface with alpha opacityThreshold.
          - Strips conflicting child xformOp:transform offsets (zero child transforms; origin at tree base z=0).
          - Normalizes both trunk and canopy with ONE shared uniform scale to 1.0 m height, Z-up, metersPerUnit=1.0.
        """
        import json as _json
        import zipfile

        Gf, Sdf, Usd, UsdGeom, UsdShade, Vt = (
            self._Gf,
            self._Sdf,
            self._Usd,
            self._UsdGeom,
            self._UsdShade,
            self._Vt,
        )

        split_dir = usdz_path.parent / "split"
        manifest_path = split_dir / "manifest.json"
        if manifest_path.exists():
            try:
                manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
                cached = [
                    (split_dir / e["file"], float(e["native_height_m"]), float(e["meters_per_unit"]))
                    for e in manifest.get("trees", [])
                ]
                if cached and all(p.exists() for p, _, _ in cached):
                    return cached
            except Exception:
                pass

        split_dir.mkdir(parents=True, exist_ok=True)
        # 1. Extract all image textures (bark .jpg + leaf alpha .png) from USDZ archive
        with zipfile.ZipFile(usdz_path, "r") as zf:
            for name in zf.namelist():
                if name.lower().endswith((".png", ".jpg", ".jpeg")):
                    dst = split_dir / name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.exists():
                        dst.write_bytes(zf.read(name))

        src_stage = Usd.Stage.Open(usdz_path.as_posix())
        if src_stage is None:
            return []
        src_up = UsdGeom.GetStageUpAxis(src_stage)
        xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

        # Collect material -> texture file mappings from /scene/Materials
        mat_textures: dict[str, dict[str, str]] = {}
        for prim in src_stage.Traverse():
            if not prim.IsA(UsdShade.Material):
                continue
            mname = prim.GetName()
            tex_map: dict[str, str] = {}
            for desc in Usd.PrimRange(prim):
                if desc.IsA(UsdShade.Shader):
                    sh = UsdShade.Shader(desc)
                    f_in = sh.GetInput("file")
                    if f_in and f_in.Get():
                        asset_rel = str(f_in.Get().path)
                        sname = desc.GetName().lower()
                        if "base" in sname or "diffuse" in sname or "albedo" in sname:
                            tex_map["base"] = asset_rel
                        elif "rough" in sname:
                            tex_map["rough"] = asset_rel
                        elif "norm" in sname:
                            tex_map["normal"] = asset_rel
                        elif "base" not in tex_map:
                            tex_map["base"] = asset_rel
            if tex_map:
                mat_textures[mname] = tex_map

        # Locate group containing paired structure_* and foliage_* children
        trunk_nodes: list[tuple[object, np.ndarray, object]] = []
        canopy_nodes: list[tuple[object, np.ndarray, object]] = []
        for prim in src_stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            path_l = prim.GetPath().pathString.lower()
            if "plane" in path_l or "ground" in path_l:
                continue
            # Identify owning tree-part xform (direct ancestor named structure_* or foliage_*)
            owner = prim.GetParent()
            while owner and owner.GetParent() and owner.GetName().lower().startswith("object_"):
                owner = owner.GetParent()
            oname = owner.GetName().lower() if owner else ""
            mat_w = xf_cache.GetLocalToWorldTransform(prim)
            pts_attr = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if not pts_attr:
                continue
            pts_w = np.array([list(mat_w.Transform(Gf.Vec3d(p))) for p in pts_attr], dtype=np.float64)
            if src_up == UsdGeom.Tokens.y:
                # Y-up -> Z-up: (x, y, z)_yup -> (x, -z, y)_zup
                pts_zup = np.column_stack([pts_w[:, 0], -pts_w[:, 2], pts_w[:, 1]])
            else:
                pts_zup = pts_w
            base_xy = np.array([0.5 * (pts_zup[:, 0].min() + pts_zup[:, 0].max()), 0.5 * (pts_zup[:, 1].min() + pts_zup[:, 1].max())])
            if any(tok in oname for tok in ("foliage", "canopy", "leaf", "leaves", "crown")):
                canopy_nodes.append((prim, pts_zup, base_xy))
            elif any(tok in oname for tok in ("structure", "trunk", "bark", "stem", "wood")):
                trunk_nodes.append((prim, pts_zup, base_xy))

        # Pair each canopy with its closest matching trunk (same XZ footprint)
        paired: list[tuple[tuple, tuple]] = []
        used_trunks: set[int] = set()
        for c_item in canopy_nodes:
            c_xy = c_item[2]
            best_ti = -1
            best_d = 1e9
            for ti, t_item in enumerate(trunk_nodes):
                if ti in used_trunks:
                    continue
                d = float(np.linalg.norm(c_xy - t_item[2]))
                if d < best_d:
                    best_d = d
                    best_ti = ti
            if best_ti >= 0:
                used_trunks.add(best_ti)
                paired.append((trunk_nodes[best_ti], c_item))

        def _bound_mat_name(mesh_prim) -> str:
            if mesh_prim.HasAPI(UsdShade.MaterialBindingAPI):
                t = UsdShade.MaterialBindingAPI(mesh_prim).GetDirectBindingRel().GetTargets()
                if t:
                    return Path(str(t[0])).name
            return ""

        def _make_tex_mat(dst_stage, mat_path: str, tex_info: dict[str, str], *, is_foliage: bool):
            mat = UsdShade.Material.Define(dst_stage, Sdf.Path(mat_path))
            sh = UsdShade.Shader.Define(dst_stage, Sdf.Path(f"{mat_path}/Shader"))
            sh.CreateIdAttr("UsdPreviewSurface")
            uv = UsdShade.Shader.Define(dst_stage, Sdf.Path(f"{mat_path}/UVReader"))
            uv.CreateIdAttr("UsdPrimvarReader_float2")
            uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st0")

            base_rel = tex_info.get("base")
            if base_rel:
                tex = UsdShade.Shader.Define(dst_stage, Sdf.Path(f"{mat_path}/DiffuseTex"))
                tex.CreateIdAttr("UsdUVTexture")
                tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(base_rel))
                tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
                tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
                tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
                sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
                if is_foliage:
                    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), "a")
                    sh.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.45)
            else:
                rgb_fb = Gf.Vec3f(0.06, 0.14, 0.05) if is_foliage else Gf.Vec3f(0.16, 0.10, 0.06)
                sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb_fb)

            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.75 if is_foliage else 0.90)
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            return mat

        specs: list[tuple[Path, float, float]] = []
        manifest_entries: list[dict] = []
        for idx, ((t_prim, t_pts, _), (c_prim, c_pts, _)) in enumerate(paired):
            # Shared base origin = trunk base XY center, combined min Z; ONE shared uniform scale -> height = 1.0 m
            all_pts = np.vstack([t_pts, c_pts])
            z_min = float(all_pts[:, 2].min())
            z_max = float(all_pts[:, 2].max())
            h_raw = max(z_max - z_min, 1e-4)
            # Base XY center from lowest 10% of trunk vertices (exact trunk ground contact)
            low_mask = t_pts[:, 2] <= (t_pts[:, 2].min() + 0.10 * h_raw)
            base_xy = t_pts[low_mask, :2].mean(axis=0) if np.any(low_mask) else t_pts[:, :2].mean(axis=0)
            origin = np.array([base_xy[0], base_xy[1], z_min], dtype=np.float64)
            inv_h = 1.0 / h_raw

            out_file = split_dir / f"tree_{idx}.usdc"
            dst_stage = Usd.Stage.CreateNew(out_file.as_posix())
            UsdGeom.SetStageUpAxis(dst_stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(dst_stage, 1.0)
            root_prim = dst_stage.DefinePrim("/Tree", "Xform")
            dst_stage.SetDefaultPrim(root_prim)
            dst_stage.DefinePrim("/Tree/Materials", "Scope")

            def _copy_mesh(src_prim, pts_zup: np.ndarray, dst_path: str, mat, *, double_sided: bool) -> None:
                src_m = UsdGeom.Mesh(src_prim)
                dst_m = UsdGeom.Mesh.Define(dst_stage, Sdf.Path(dst_path))
                norm_pts = (pts_zup - origin[None, :]) * inv_h
                dst_m.CreatePointsAttr(
                    Vt.Vec3fArray([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in norm_pts])
                )
                fvc = src_m.GetFaceVertexCountsAttr().Get()
                fvi = src_m.GetFaceVertexIndicesAttr().Get()
                if fvc:
                    dst_m.CreateFaceVertexCountsAttr(fvc)
                if fvi:
                    dst_m.CreateFaceVertexIndicesAttr(fvi)
                dst_m.CreateDoubleSidedAttr(bool(double_sided))
                dst_m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                mn = norm_pts.min(axis=0)
                mx = norm_pts.max(axis=0)
                dst_m.CreateExtentAttr(
                    Vt.Vec3fArray([Gf.Vec3f(float(mn[0]), float(mn[1]), float(mn[2])), Gf.Vec3f(float(mx[0]), float(mx[1]), float(mx[2]))])
                )
                # Preserve UV coordinates (`st0`) for bark & leaf PNG textures
                src_pv = UsdGeom.PrimvarsAPI(src_prim)
                dst_pv = UsdGeom.PrimvarsAPI(dst_m.GetPrim())
                for uv_name in ("st0", "st"):
                    pv = src_pv.GetPrimvar(uv_name)
                    if pv and pv.HasValue():
                        vals = pv.Get()
                        if vals:
                            new_pv = dst_pv.CreatePrimvar(
                                "st0", Sdf.ValueTypeNames.TexCoord2fArray, pv.GetInterpolation()
                            )
                            new_pv.Set(vals)
                            break
                UsdShade.MaterialBindingAPI.Apply(dst_m.GetPrim()).Bind(
                    mat, UsdShade.Tokens.strongerThanDescendants
                )

            bark_mat = _make_tex_mat(
                dst_stage, "/Tree/Materials/Bark", mat_textures.get(_bound_mat_name(t_prim), {}), is_foliage=False
            )
            leaf_mat = _make_tex_mat(
                dst_stage, "/Tree/Materials/Foliage", mat_textures.get(_bound_mat_name(c_prim), {}), is_foliage=True
            )
            _copy_mesh(t_prim, t_pts, "/Tree/Trunk", bark_mat, double_sided=False)
            _copy_mesh(c_prim, c_pts, "/Tree/Canopy", leaf_mat, double_sided=True)
            dst_stage.GetRootLayer().Save()

            specs.append((out_file, 1.0, 1.0))
            manifest_entries.append({"file": out_file.name, "native_height_m": 1.0, "meters_per_unit": 1.0})

        manifest_path.write_text(_json.dumps({"trees": manifest_entries}, indent=2) + "\n", encoding="utf-8")
        return specs

    def _init_tree_assets(self) -> list[tuple[Path, float, float]]:
        """Discover ready single-tree USDs (or bake paired Trunk+Canopy USDs from mountain_trees.usdz)."""
        Usd, UsdGeom = self._Usd, self._UsdGeom
        self.stage.DefinePrim("/World/Forest", "Xform")
        specs: list[tuple[Path, float, float]] = []

        if TREE_MESH_DIR.exists():
            # Prefer ready single-tree USD assets (e.g. Omniverse vegetation) placed directly in TREE_MESH_DIR
            standalone: list[Path] = []
            for ext in ("*.usd", "*.usda", "*.usdc"):
                standalone.extend(sorted(TREE_MESH_DIR.glob(ext)))
            for usd_p in standalone:
                try:
                    st = Usd.Stage.Open(usd_p.as_posix())
                    if st is None:
                        continue
                    mpu = float(UsdGeom.GetStageMetersPerUnit(st)) or 1.0
                    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
                    root = st.GetDefaultPrim() or st.GetPseudoRoot()
                    rng = bc.ComputeWorldBound(root).ComputeAlignedRange()
                    if rng.IsEmpty():
                        continue
                    up = UsdGeom.GetStageUpAxis(st)
                    h_axis = 1 if up == UsdGeom.Tokens.y else 2
                    h_native = max(float(rng.GetMax()[h_axis] - rng.GetMin()[h_axis]), 1e-4)
                    specs.append((usd_p, h_native, mpu))
                except Exception:
                    continue

            if not specs:
                for usdz_p in sorted(TREE_MESH_DIR.glob("*.usdz")):
                    specs.extend(self._extract_paired_trees_from_usdz(usdz_p))

        if specs:
            print(
                f"[forest] ready {len(specs)} single-root textured tree asset(s) from {TREE_MESH_DIR}",
                flush=True,
            )
        else:
            print(
                f"[forest] WARNING: no tree USD assets in {TREE_MESH_DIR}; building fallback textured single-root trees.",
                flush=True,
            )
        return specs

    def _define_fallback_tree(self, tree_path) -> None:
        """Clean single-root fallback tree (1.0 m tall, Z-up, zero sky gap between canopy and trunk)."""
        Gf, UsdGeom, UsdShade = self._Gf, self._UsdGeom, self._UsdShade
        bark_mat = self._create_solid_material(
            "/World/Materials/FallbackTreeBark", (0.16, 0.10, 0.06), roughness=0.92, metallic=0.0
        )
        leaf_mat = self._create_solid_material(
            "/World/Materials/FallbackTreeFoliage", (0.06, 0.15, 0.05), roughness=0.84, metallic=0.0
        )
        # Trunk cylinder from z=0.0 to z=0.55 (baked vertices -> zero child xformOps)
        trunk = UsdGeom.Mesh.Define(self.stage, tree_path.AppendChild("Trunk"))
        angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        pts_t = [Gf.Vec3f(float(0.045 * np.cos(a)), float(0.045 * np.sin(a)), 0.0) for a in angles]
        pts_t += [Gf.Vec3f(float(0.030 * np.cos(a)), float(0.030 * np.sin(a)), 0.55) for a in angles]
        fvc_t, fvi_t = [], []
        for k in range(8):
            kn = (k + 1) % 8
            fvc_t.append(4)
            fvi_t.extend([k, kn, 8 + kn, 8 + k])
        trunk.CreatePointsAttr(self._Vt.Vec3fArray(pts_t))
        trunk.CreateFaceVertexCountsAttr(self._Vt.IntArray(fvc_t))
        trunk.CreateFaceVertexIndicesAttr(self._Vt.IntArray(fvi_t))
        UsdShade.MaterialBindingAPI.Apply(trunk.GetPrim()).Bind(bark_mat, UsdShade.Tokens.strongerThanDescendants)

        # Canopy cone from z=0.28 to z=1.00 (overlaps trunk [0.28..0.55] -> zero sky gap, zero child xformOps)
        canopy = UsdGeom.Mesh.Define(self.stage, tree_path.AppendChild("Canopy"))
        pts_c = [Gf.Vec3f(float(0.32 * np.cos(a)), float(0.32 * np.sin(a)), 0.28) for a in angles]
        pts_c.append(Gf.Vec3f(0.0, 0.0, 1.00))
        fvc_c, fvi_c = [], []
        for k in range(8):
            kn = (k + 1) % 8
            fvc_c.append(3)
            fvi_c.extend([k, kn, 8])
        canopy.CreatePointsAttr(self._Vt.Vec3fArray(pts_c))
        canopy.CreateFaceVertexCountsAttr(self._Vt.IntArray(fvc_c))
        canopy.CreateFaceVertexIndicesAttr(self._Vt.IntArray(fvi_c))
        canopy.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(canopy.GetPrim()).Bind(leaf_mat, UsdShade.Tokens.strongerThanDescendants)

    def configure_forest(self, layout: ForestLayout | None) -> None:
        """Place one Xform root per tree AFTER terrain is final, with ONE uniform scale on root only."""
        Gf, Sdf, UsdGeom = self._Gf, self._Sdf, self._UsdGeom

        # Clear any previous tree prims cleanly
        forest_prim = self.stage.GetPrimAtPath("/World/Forest")
        if forest_prim.IsValid():
            for child in list(forest_prim.GetChildren()):
                self.stage.RemovePrim(child.GetPath())

        if layout is None or len(layout.positions_xyz) == 0:
            self._active_tree_count = 0
            self._last_step_key = None
            return

        stage_mpu = float(UsdGeom.GetStageMetersPerUnit(self.stage)) or 1.0
        n_assets = len(self._tree_asset_specs)

        for i in range(len(layout.positions_xyz)):
            p = layout.positions_xyz[i]
            target_h_m = float(layout.scales_xyz[i, 2])
            yaw_deg = float(np.degrees(layout.yaw_rad[i]))
            t_path = Sdf.Path(f"/World/Forest/Tree_{i:03d}")
            t_prim = self.stage.DefinePrim(t_path, "Xform")

            if n_assets > 0:
                asset_path, native_h, asset_mpu = self._tree_asset_specs[int(layout.proto_indices[i]) % n_assets]
                t_prim.GetReferences().AddReference(asset_path.as_posix())
                unit_ratio = asset_mpu / stage_mpu
                uniform_s = target_h_m / max(native_h * unit_ratio, 1e-4)
            else:
                self._define_fallback_tree(t_path)
                uniform_s = target_h_m

            # Root ONLY: translate(x, y, terrain_z) -> rotateZ(yaw) -> ONE uniform scale(s, s, s)
            xf = UsdGeom.Xformable(t_prim)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
            xf.AddRotateZOp().Set(yaw_deg)
            xf.AddScaleOp().Set(Gf.Vec3f(uniform_s, uniform_s, uniform_s))

        self._active_tree_count = len(layout.positions_xyz)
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
        """Generate a 360-deg always-blue clear sky PNG for UsdLux.DomeLight (no grey/white blowout)."""
        from pathlib import Path

        from imageio.v3 import imwrite

        sky_path = Path(__file__).resolve().parent / "assets" / "daytime_sky_blue_equirect.png"
        if sky_path.exists():
            return sky_path

        h, w = 128, 256
        # Row 0 = zenith (+90 deg), row h/2 = horizon (0 deg), row h-1 = nadir (-90 deg)
        lat = np.linspace(0.5 * np.pi, -0.5 * np.pi, h, dtype=np.float32)
        zenith = np.array([30.0, 102.0, 224.0], dtype=np.float32)    # crisp clear blue zenith
        horizon = np.array([76.0, 152.0, 236.0], dtype=np.float32)   # bright blue horizon (never white)
        lower = np.array([62.0, 138.0, 224.0], dtype=np.float32)     # blue below horizon (never grey/beige)

        img = np.zeros((h, w, 3), dtype=np.uint8)
        for i, ang in enumerate(lat):
            s = float(np.sin(ang))
            if s >= 0.0:
                t = float(np.clip(1.0 - s ** 0.55, 0.0, 1.0))
                col = (1.0 - t) * zenith + t * horizon
            else:
                t = float(np.clip(-s / 0.45, 0.0, 1.0))
                col = (1.0 - t) * horizon + t * lower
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

    def _strip_self_reference_cycles(self, usd_file: Path) -> None:
        """Remove any self-referencing arcs (e.g. `flying_seagull.usd` </World> -> </World>) in memory."""
        key = usd_file.as_posix()
        if key in self._cleaned_usd_paths:
            return
        self._cleaned_usd_paths.add(key)
        layer = self._Sdf.Layer.FindOrOpen(key)
        if layer is None:
            return
        fname_l = usd_file.name.lower()

        def _is_self_arc(arc) -> bool:
            ap = (getattr(arc, "assetPath", "") or "").strip()
            return (not ap) or (Path(ap).name.lower() == fname_l)

        # Strip self-sublayers if present
        sub_kept = [p for p in list(layer.subLayerPaths) if Path(p).name.lower() != fname_l]
        if len(sub_kept) != len(layer.subLayerPaths):
            layer.subLayerPaths[:] = sub_kept

        def _clean_list_proxy(proxy) -> None:
            # Pixar USD list-op proxies return Python list COPIES for `.prependedItems` etc.;
            # you must assign via `setattr(proxy, bucket, kept)`, NOT mutate a slice `[:]`.
            for bucket in ("explicitItems", "prependedItems", "appendedItems", "addedItems"):
                items = list(getattr(proxy, bucket, ()))
                if not items:
                    continue
                kept = [r for r in items if not _is_self_arc(r)]
                if len(kept) != len(items):
                    setattr(proxy, bucket, kept)

        def _clean_spec(spec) -> None:
            if spec.hasReferences:
                _clean_list_proxy(spec.referenceList)
            if spec.hasPayloads:
                _clean_list_proxy(spec.payloadList)
            for child in list(spec.nameChildren.values()):
                _clean_spec(child)

        for root in list(layer.rootPrims.values()):
            _clean_spec(root)

    def _normalize_and_color_model(self, actor_prim, actor: RigActor) -> None:
        """Auto-orient Y-up->Z-up, normalize actual mesh geometry to 1.0 m span, and apply tactical colors."""
        Gf, Sdf, Usd, UsdGeom, UsdShade = self._Gf, self._Sdf, self._Usd, self._UsdGeom, self._UsdShade
        model_path = f"{actor_prim.GetPath().pathString}/Model"
        model_prim = self.stage.DefinePrim(model_path, "Xform")
        raw_prim = self.stage.DefinePrim(f"{model_path}/Raw", "Xform")
        usd_file = actor.asset.usd_path()
        if not usd_file.exists():
            raise FileNotFoundError(
                f"USD mesh not found for {actor.asset.slug}: {usd_file} "
                "(run temp/convertor.py to convert meshes to .usd)"
            )
        self._strip_self_reference_cycles(usd_file)
        raw_prim.GetReferences().AddReference(usd_file.as_posix())

        # Measure ONLY actual rendered Gprim meshes (ignores stray Sketchfab cameras/lights/helpers
        # that otherwise inflate max_span and shrink the real drone mesh to a few pixels).
        purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=False)
        box = Gf.Range3d()
        model_inv = UsdGeom.Xformable(model_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
        for desc in Usd.PrimRange(raw_prim):
            if desc.IsA(UsdGeom.Gprim):
                wb = bbox_cache.ComputeWorldBound(desc)
                lb = wb.Transform(model_inv).ComputeAlignedRange()
                if not lb.IsEmpty():
                    box.UnionWith(lb)
        if box.IsEmpty():
            box = bbox_cache.ComputeLocalBound(raw_prim).ComputeAlignedRange()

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
            xf = UsdGeom.Xformable(model_prim)
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(m_norm * m_tr * m_sc)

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
        # Match USD verticalAperture to the exact pixel aspect ratio; leaving USD's 15.2908 mm default
        # makes Omniverse expand the FOV by ~2.1x on 16:9 EO and ~1.76x on 5:4 IR, shrinking targets
        # and breaking project_world_to_pixel() alignment.
        vert_aperture_mm = float(optics.sensor_width_mm) * (float(optics.height_px) / float(optics.width_px))
        cam.GetHorizontalApertureAttr().Set(float(optics.sensor_width_mm))
        cam.GetVerticalApertureAttr().Set(vert_aperture_mm)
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
            side_cam.GetVerticalApertureAttr().Set(20.25)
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

        # Tag /World/Forest prims: bark/trunk -> SEG_TREE_TRUNK (warmer), canopy -> SEG_TREE (mid-grey + noise)
        if id_2d is not None and id_to_labels:
            for k, path_val in id_to_labels.items():
                p_str = str(path_val)
                if "/World/Forest" in p_str:
                    p_low = p_str.lower()
                    tag = SEG_TREE_TRUNK if ("trunk" in p_low or "bark" in p_low) else SEG_TREE
                    try:
                        seg[id_2d == int(k)] = tag
                    except (TypeError, ValueError):
                        pass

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
                # Only stamp fallback if camera sightline is NOT blocked by closer terrain/rock
                ci_x = int(np.clip(round(u_px), 0, w - 1))
                ci_y = int(np.clip(round(v_px), 0, h - 1))
                center_depth = float(depth[ci_y, ci_x])
                occluded_by_fg = np.isfinite(center_depth) and (center_depth < d_m - max(8.0, 2.5 * float(actor.span_m)))
                if occluded_by_fg:
                    continue
                # Fallback projection silhouette when raytraced mask missed (keep true optical span_px)
                half_w = max(int(round(0.5 * span_px)), 1)
                half_h = max(int(round(0.35 * span_px)), 1)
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
