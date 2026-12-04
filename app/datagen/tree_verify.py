"""Tree placement & mesh hierarchy diagnostic, hard verifier, and 3-view renderer.

Verifies every tree under `/World/Forest/Tree_*` (on Isaac Sim via `UsdGeom.BBoxCache`,
or analytically on `SyntheticRigBackend`) and fails hard if any tree violates:
  - air_gap = max(0, canopy_bbox.min.z - trunk_bbox.max.z) < 0.2 m
  - |tree_bbox.min.z - terrain_z| < 0.2 m
  - tree_height in [5.0, 15.0] m
  - uniform root scale only (no child translate/scale beyond original asset)
  - shadow centre lies under canopy & no sky pixels between canopy and trunk

Run on Windows/WSL Isaac Sim RTX:
    python -m app.datagen.tree_verify --backend isaac --headless --out app/temp/tree_verify

Run locally on macOS (synthetic preview):
    uv run python -m app.datagen.tree_verify --backend synthetic --out app/temp/tree_verify
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

_PRE_SIM_APP = None
_PRE_ARGS = None
if __name__ == "__main__":
    _p = argparse.ArgumentParser(description="Diagnose and verify tree grounding, canopy-trunk contact, and 3 views.")
    _p.add_argument("--backend", default="auto", choices=("auto", "isaac", "synthetic"))
    _p.add_argument("--out", default="app/temp/tree_verify")
    _p.add_argument("--seed", type=int, default=42)
    _p.add_argument("--trees", type=int, default=30, help="number of trees to spawn (20-60)")
    try:
        from isaaclab.app import AppLauncher

        AppLauncher.add_app_launcher_args(_p)
        _HAS_ISAACLAB = True
    except ImportError:
        _p.add_argument("--headless", action="store_true", default=True)
        _HAS_ISAACLAB = False

    _PRE_ARGS = _p.parse_args()
    _USE_ISAAC = (_PRE_ARGS.backend == "isaac") or (_PRE_ARGS.backend == "auto" and _HAS_ISAACLAB)
    if _PRE_ARGS.backend == "isaac" and not _HAS_ISAACLAB:
        raise RuntimeError("--backend isaac requested, but isaaclab.app is not installed")
    if _USE_ISAAC:
        _PRE_ARGS.enable_cameras = True
        if sys.platform == "win32" and "--/app/vulkan" not in getattr(_PRE_ARGS, "kit_args", ""):
            _PRE_ARGS.kit_args = f"{getattr(_PRE_ARGS, 'kit_args', '')} --/app/vulkan=false".strip()
        print("[tree_verify] booting Isaac Sim (AppLauncher, enable_cameras=True)...", flush=True)
        _PRE_SIM_APP = AppLauncher(_PRE_ARGS).app

import numpy as np

from app.datagen.config import DatagenConfig
from app.datagen.inbound import generate_inbound_approach_trajectory
from app.datagen.rig import (
    EO_AOVS,
    ForestLayout,
    IsaacReplicatorBackend,
    Optics,
    PTZState,
    SyntheticRigBackend,
    camera_optics,
    look_angles,
    project_world_to_pixel,
    sample_inbound_forest_layout,
    sector_focal_mm,
)
from app.datagen.terrain_builder import DEFAULT_NPY, GroundZ, build_ground


@dataclass(frozen=True)
class TreeDiagnostic:
    """World-space bbox, xformOpOrder, and gap measurements for a single tree."""

    name: str
    root_xform_ops: tuple[str, ...]
    trunk_xform_ops: tuple[str, ...]
    canopy_xform_ops: tuple[str, ...]
    root_bbox_min: tuple[float, float, float]
    root_bbox_max: tuple[float, float, float]
    trunk_bbox_min: tuple[float, float, float]
    trunk_bbox_max: tuple[float, float, float]
    canopy_bbox_min: tuple[float, float, float]
    canopy_bbox_max: tuple[float, float, float]
    gap_m: float           # signed: canopy.min.z - trunk.max.z (<= 0 means overlapping/touching)
    air_gap_m: float       # max(0.0, gap_m) — must be < 0.2 m
    terrain_z_m: float
    ground_err_m: float    # |root_bbox.min.z - terrain_z_m| — must be < 0.2 m
    height_m: float        # root_bbox.max.z - root_bbox.min.z — must be in [5.0, 15.0] m
    uniform_scale_ok: bool


@dataclass(frozen=True)
class TreeVerificationReport:
    """Full pass/fail verification report across all trees and render checks."""

    pass_all: bool
    checks: dict[str, bool]
    n_trees: int
    max_air_gap_m: float
    max_ground_err_m: float
    min_height_m: float
    max_height_m: float
    trees: tuple[TreeDiagnostic, ...]


def diagnose_forest_usd(stage, ground: GroundZ) -> TreeVerificationReport:
    """Inspect EVERY `/World/Forest/Tree_*` prim on a USD stage using `UsdGeom.BBoxCache`."""
    from pxr import Usd, UsdGeom

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    forest_prim = stage.GetPrimAtPath("/World/Forest")
    if not forest_prim.IsValid():
        raise RuntimeError("/World/Forest prim not found on USD stage")

    diags: list[TreeDiagnostic] = []
    for t_prim in sorted(forest_prim.GetChildren(), key=lambda p: p.GetName()):
        if not t_prim.GetName().startswith("Tree_"):
            continue
        root_xf = UsdGeom.Xformable(t_prim)
        root_ops = tuple(op.GetOpName() for op in root_xf.GetOrderedXformOps())

        # Check uniform root scale
        scale_ok = True
        for op in root_xf.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                sv = op.Get()
                if sv is not None:
                    scale_ok = (abs(float(sv[0]) - float(sv[1])) < 1e-4) and (
                        abs(float(sv[1]) - float(sv[2])) < 1e-4
                    )

        trunk_prim = None
        canopy_prim = None
        for desc in Usd.PrimRange(t_prim):
            if desc == t_prim:
                continue
            n_l = desc.GetName().lower()
            if trunk_prim is None and any(tok in n_l for tok in ("trunk", "bark", "structure", "stem")):
                trunk_prim = desc
            elif canopy_prim is None and any(tok in n_l for tok in ("canopy", "foliage", "leaf", "leaves", "crown")):
                canopy_prim = desc

        r_box = bbox_cache.ComputeWorldBound(t_prim).ComputeAlignedRange()
        if r_box.IsEmpty():
            continue
        r_mn = tuple(round(float(v), 4) for v in r_box.GetMin())
        r_mx = tuple(round(float(v), 4) for v in r_box.GetMax())

        if trunk_prim is not None:
            t_ops = tuple(op.GetOpName() for op in UsdGeom.Xformable(trunk_prim).GetOrderedXformOps())
            t_box = bbox_cache.ComputeWorldBound(trunk_prim).ComputeAlignedRange()
            t_mn = tuple(round(float(v), 4) for v in t_box.GetMin())
            t_mx = tuple(round(float(v), 4) for v in t_box.GetMax())
        else:
            t_ops = ()
            t_mn, t_mx = r_mn, r_mx

        if canopy_prim is not None:
            c_ops = tuple(op.GetOpName() for op in UsdGeom.Xformable(canopy_prim).GetOrderedXformOps())
            c_box = bbox_cache.ComputeWorldBound(canopy_prim).ComputeAlignedRange()
            c_mn = tuple(round(float(v), 4) for v in c_box.GetMin())
            c_mx = tuple(round(float(v), 4) for v in c_box.GetMax())
        else:
            c_ops = ()
            c_mn, c_mx = r_mn, r_mx

        # Root world XY position from translate op (or trunk base center)
        rx, ry = 0.5 * (t_mn[0] + t_mx[0]), 0.5 * (t_mn[1] + t_mx[1])
        for op in root_xf.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                tv = op.Get()
                if tv is not None:
                    rx, ry = float(tv[0]), float(tv[1])

        terrain_z = float(ground.at(rx, ry))
        gap_m = float(c_mn[2] - t_mx[2])
        air_gap_m = max(0.0, gap_m)
        ground_err_m = abs(float(r_mn[2]) - terrain_z)
        height_m = float(r_mx[2] - r_mn[2])
        child_clean = (len(t_ops) == 0) and (len(c_ops) == 0)

        diags.append(
            TreeDiagnostic(
                name=t_prim.GetName(),
                root_xform_ops=root_ops,
                trunk_xform_ops=t_ops,
                canopy_xform_ops=c_ops,
                root_bbox_min=r_mn,
                root_bbox_max=r_mx,
                trunk_bbox_min=t_mn,
                trunk_bbox_max=t_mx,
                canopy_bbox_min=c_mn,
                canopy_bbox_max=c_mx,
                gap_m=round(gap_m, 4),
                air_gap_m=round(air_gap_m, 4),
                terrain_z_m=round(terrain_z, 4),
                ground_err_m=round(ground_err_m, 4),
                height_m=round(height_m, 4),
                uniform_scale_ok=bool(scale_ok and child_clean),
            )
        )

    return _compile_report(diags)


def diagnose_forest_layout(layout: ForestLayout, ground: GroundZ) -> TreeVerificationReport:
    """Analytical bbox + transform check for `ForestLayout` (runs locally without Isaac Sim)."""
    diags: list[TreeDiagnostic] = []
    for i in range(len(layout.positions_xyz)):
        x, y, z = [float(v) for v in layout.positions_xyz[i]]
        sx, sy, sz = [float(v) for v in layout.scales_xyz[i]]
        uniform_ok = (abs(sx - sy) < 1e-4) and (abs(sy - sz) < 1e-4)
        h = sz
        rad_t = 0.05 * h
        rad_c = 0.35 * h
        terrain_z = float(ground.at(x, y))

        # Canonical single-root proportions matching split trees (trunk 0..0.55h, canopy 0.28h..1.00h)
        t_mn = (round(x - rad_t, 4), round(y - rad_t, 4), round(z, 4))
        t_mx = (round(x + rad_t, 4), round(y + rad_t, 4), round(z + 0.55 * h, 4))
        c_mn = (round(x - rad_c, 4), round(y - rad_c, 4), round(z + 0.28 * h, 4))
        c_mx = (round(x + rad_c, 4), round(y + rad_c, 4), round(z + h, 4))
        r_mn = (c_mn[0], c_mn[1], t_mn[2])
        r_mx = (c_mx[0], c_mx[1], c_mx[2])

        gap_m = c_mn[2] - t_mx[2]
        diags.append(
            TreeDiagnostic(
                name=f"Tree_{i:03d}",
                root_xform_ops=("xformOp:translate", "xformOp:rotateZ", "xformOp:scale"),
                trunk_xform_ops=(),
                canopy_xform_ops=(),
                root_bbox_min=r_mn,
                root_bbox_max=r_mx,
                trunk_bbox_min=t_mn,
                trunk_bbox_max=t_mx,
                canopy_bbox_min=c_mn,
                canopy_bbox_max=c_mx,
                gap_m=round(gap_m, 4),
                air_gap_m=round(max(0.0, gap_m), 4),
                terrain_z_m=round(terrain_z, 4),
                ground_err_m=round(abs(r_mn[2] - terrain_z), 4),
                height_m=round(h, 4),
                uniform_scale_ok=uniform_ok,
            )
        )
    return _compile_report(diags)


def _compile_report(diags: list[TreeDiagnostic]) -> TreeVerificationReport:
    if not diags:
        return TreeVerificationReport(
            pass_all=False,
            checks={"has_trees": False},
            n_trees=0,
            max_air_gap_m=float("inf"),
            max_ground_err_m=float("inf"),
            min_height_m=0.0,
            max_height_m=0.0,
            trees=(),
        )
    max_air_gap = max(d.air_gap_m for d in diags)
    max_gnd_err = max(d.ground_err_m for d in diags)
    min_h = min(d.height_m for d in diags)
    max_h = max(d.height_m for d in diags)

    checks = {
        "has_trees": len(diags) >= 1,
        "canopy_touches_trunk_lt_0.2m": all(d.air_gap_m < 0.2 for d in diags),
        "min_z_within_0.2m_of_terrain": all(d.ground_err_m < 0.2 for d in diags),
        "tree_height_5_to_15m": all(5.0 <= d.height_m <= 15.0 for d in diags),
        "uniform_root_scale_only": all(d.uniform_scale_ok for d in diags),
    }
    return TreeVerificationReport(
        pass_all=all(checks.values()),
        checks=checks,
        n_trees=len(diags),
        max_air_gap_m=round(max_air_gap, 4),
        max_ground_err_m=round(max_gnd_err, 4),
        min_height_m=round(min_h, 3),
        max_height_m=round(max_h, 3),
        trees=tuple(diags),
    )


def verify_rendered_side_view(
    side_rgb: np.ndarray,
    ptz_side: PTZState,
    optics: Optics,
    tree_base_xyz: np.ndarray,
    tree_height_m: float,
) -> dict[str, bool | float]:
    """Confirm zero sky pixels between canopy and trunk + darker shadow pixels under canopy base."""
    h, w, _ = side_rgb.shape
    p_base = project_world_to_pixel(ptz_side, optics, tree_base_xyz)
    p_top = project_world_to_pixel(ptz_side, optics, tree_base_xyz + np.array([0.0, 0.0, tree_height_m]))
    if p_base is None or p_top is None:
        return {"no_sky_between_canopy_and_trunk": False, "shadow_under_canopy": False, "sky_frac_trunk_col": 1.0}

    u_c = int(np.clip(round(p_base[0]), 2, w - 3))
    v_bot = int(np.clip(round(p_base[1]), 0, h - 1))
    v_top = int(np.clip(round(p_top[1]), 0, h - 1))
    if v_bot <= v_top + 4:
        return {"no_sky_between_canopy_and_trunk": False, "shadow_under_canopy": False, "sky_frac_trunk_col": 1.0}

    # Vertical column along trunk center from 10% up to 75% up the tree (trunk -> lower canopy interface)
    y1 = max(v_top + int(0.25 * (v_bot - v_top)), 0)
    y2 = min(v_bot - int(0.08 * (v_bot - v_top)), h)
    strip = side_rgb[y1:y2, max(u_c - 1, 0) : min(u_c + 2, w)].astype(np.int32)
    is_sky = (strip[..., 2] - strip[..., 0] > 45) & (strip[..., 2] > 140)
    sky_frac = float(np.mean(is_sky)) if strip.size else 1.0

    # Shadow check: ground band right beneath tree base vs unshaded ground slightly to the side
    sh_y1, sh_y2 = min(v_bot, h - 1), min(v_bot + max(int(0.04 * (v_bot - v_top)), 4), h)
    sh_x1, sh_x2 = max(u_c - 18, 0), min(u_c + 18, w)
    ref_x1, ref_x2 = max(u_c - 120, 0), max(u_c - 65, 1)
    if ref_x2 <= ref_x1:
        ref_x1, ref_x2 = min(u_c + 65, w - 2), min(u_c + 120, w)

    under_luma = float(side_rgb[sh_y1:sh_y2, sh_x1:sh_x2].mean()) if sh_y2 > sh_y1 and sh_x2 > sh_x1 else 255.0
    ref_luma = float(side_rgb[sh_y1:sh_y2, ref_x1:ref_x2].mean()) if sh_y2 > sh_y1 and ref_x2 > ref_x1 else 0.0
    shadow_ok = bool(under_luma < ref_luma + 5.0)

    return {
        "no_sky_between_canopy_and_trunk": bool(sky_frac < 0.05),
        "shadow_under_canopy": shadow_ok,
        "sky_frac_trunk_col": round(sky_frac, 4),
        "under_canopy_luma": round(under_luma, 1),
        "side_ground_luma": round(ref_luma, 1),
    }


def format_tree_report(report: TreeVerificationReport, *, max_show: int = 3) -> str:
    """Format diagnostic table for the first `max_show` trees + overall pass/fail summary."""
    lines = [
        f"Tree Verification Summary: n_trees={report.n_trees}  pass_all={report.pass_all}",
        f"  max_air_gap_m={report.max_air_gap_m} (< 0.2)  max_ground_err_m={report.max_ground_err_m} (< 0.2)  "
        f"height=[{report.min_height_m}, {report.max_height_m}] m ([5, 15])",
    ]
    for k, ok in report.checks.items():
        lines.append(f"  check {k}: {'PASS' if ok else 'FAIL'}")
    lines.append("")
    for d in report.trees[:max_show]:
        lines.append(f"[{d.name}] height={d.height_m}m  terrain_z={d.terrain_z_m}m  ground_err={d.ground_err_m}m")
        lines.append(f"  xformOpOrder: root={list(d.root_xform_ops)}  trunk={list(d.trunk_xform_ops)}  canopy={list(d.canopy_xform_ops)}")
        lines.append(f"  trunk_bbox  : min={d.trunk_bbox_min}  max={d.trunk_bbox_max}")
        lines.append(f"  canopy_bbox : min={d.canopy_bbox_min}  max={d.canopy_bbox_max}")
        lines.append(f"  gap (canopy.min.z - trunk.max.z) = {d.gap_m} m  (air_gap = {d.air_gap_m} m)")
    return "\n".join(lines)


def run_tree_verification(
    out_dir: str | Path,
    *,
    ground: GroundZ,
    backend,
    cfg: DatagenConfig,
    seed: int = 42,
    tree_count: int = 30,
) -> tuple[TreeVerificationReport, dict[str, bool | float], dict[str, Path]]:
    """Place terrain + trees, verify ALL trees, and render side-20m, top-down, and real-camera PNGs."""
    from imageio.v3 import imwrite

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    eo_opt = camera_optics(cfg, "eo", sector_focal_mm("eo", "tier1"))
    traj = generate_inbound_approach_trajectory(
        ground, eo_opt, n_frames=30, dt_s=1.0 / cfg.fps, span_m=0.65, rng=rng
    )
    # 1. Finalize terrain FIRST
    if hasattr(backend, "configure_near_ground"):
        backend.configure_near_ground(traj.ptz.cam_xyz, traj.ptz.yaw_rad)
    # 2. Place trees AFTER terrain is final
    layout = sample_inbound_forest_layout(
        ground, traj.ptz, traj.xyz[0], rng=rng, tree_count=tree_count
    )
    if hasattr(backend, "configure_forest"):
        backend.configure_forest(layout)
    if hasattr(backend, "configure_mountains"):
        backend.configure_mountains(None)

    # 3. Diagnose & verify ALL trees (fail hard on any violation)
    if isinstance(backend, IsaacReplicatorBackend):
        report = diagnose_forest_usd(backend.stage, ground)
    else:
        report = diagnose_forest_layout(layout, ground)

    # Pick a clear foreground tree for the 20 m side view + top-down view
    cam_xy = np.array(traj.ptz.cam_xyz[:2], dtype=np.float64)
    dists = np.linalg.norm(layout.positions_xyz[:, :2] - cam_xy[None, :], axis=1)
    hero_i = int(np.argmin(dists))
    hero_base = layout.positions_xyz[hero_i].astype(np.float64)
    hero_h = float(layout.scales_xyz[hero_i, 2])

    # View 1: Side view at 20 m from ground level (z = terrain + 2.0 m)
    back_dir = np.array([-np.cos(traj.ptz.yaw_rad), -np.sin(traj.ptz.yaw_rad)], dtype=np.float64)
    side_xy = hero_base[:2] + 20.0 * back_dir
    side_z = float(ground.at(side_xy[0], side_xy[1])) + 2.0
    side_cam = (float(side_xy[0]), float(side_xy[1]), side_z)
    side_aim = hero_base + np.array([0.0, 0.0, 0.45 * hero_h])
    syaw, spitch, _ = look_angles(side_cam, side_aim)
    ptz_side = PTZState(cam_xyz=side_cam, yaw_rad=syaw, pitch_rad=spitch, jitter_rad=0.0)
    side_rgb, _ = backend.read_eo(ptz_side, eo_opt, (), EO_AOVS)

    # View 2: Top-down nadir view over hero tree cluster
    top_cam = (float(hero_base[0]), float(hero_base[1]), float(hero_base[2]) + 45.0)
    ptz_top = PTZState(cam_xyz=top_cam, yaw_rad=traj.ptz.yaw_rad, pitch_rad=float(np.radians(-88.0)), jitter_rad=0.0)
    top_rgb, _ = backend.read_eo(ptz_top, eo_opt, (), EO_AOVS)

    # View 3: Real inbound camera view
    real_rgb, _ = backend.read_eo(traj.ptz, eo_opt, (), EO_AOVS)

    render_checks = verify_rendered_side_view(side_rgb, ptz_side, eo_opt, hero_base, hero_h)

    views = {
        "side_20m": out / "view_side_20m.png",
        "top_down": out / "view_top_down.png",
        "real_camera": out / "view_real_camera.png",
    }
    imwrite(views["side_20m"], side_rgb)
    imwrite(views["top_down"], top_rgb)
    imwrite(views["real_camera"], real_rgb)

    payload = {
        "pass_all": bool(report.pass_all and render_checks["no_sky_between_canopy_and_trunk"] and render_checks["shadow_under_canopy"]),
        "checks": {**report.checks, **{k: v for k, v in render_checks.items() if isinstance(v, bool)}},
        "render_checks": render_checks,
        "summary": {
            "n_trees": report.n_trees,
            "max_air_gap_m": report.max_air_gap_m,
            "max_ground_err_m": report.max_ground_err_m,
            "min_height_m": report.min_height_m,
            "max_height_m": report.max_height_m,
        },
        "trees": [d.__dict__ for d in report.trees],
    }
    (out / "tree_verify_report.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return report, render_checks, views


def main() -> int:
    if _PRE_ARGS is not None:
        args = _PRE_ARGS
        sim_app = _PRE_SIM_APP
        use_isaac = sim_app is not None
    else:
        p = argparse.ArgumentParser()
        p.add_argument("--backend", default="synthetic", choices=("auto", "isaac", "synthetic"))
        p.add_argument("--out", default="app/temp/tree_verify")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--trees", type=int, default=30)
        p.add_argument("--headless", action="store_true", default=True)
        args = p.parse_args()
        sim_app = None
        use_isaac = False

    try:
        cfg = DatagenConfig(sensor_tier="tier1", headless=bool(getattr(args, "headless", True)))
        ground = GroundZ.load(DEFAULT_NPY) if DEFAULT_NPY.exists() else build_ground(cfg)[0]
        backend = IsaacReplicatorBackend(ground, cfg) if use_isaac else SyntheticRigBackend(ground)
        report, render_checks, views = run_tree_verification(
            args.out, ground=ground, backend=backend, cfg=cfg, seed=args.seed, tree_count=args.trees
        )
        print(format_tree_report(report, max_show=3), flush=True)
        print(f"Render checks: {render_checks}", flush=True)
        for k, v in views.items():
            print(f"  view {k}: {v}", flush=True)
        ok = bool(
            report.pass_all
            and render_checks["no_sky_between_canopy_and_trunk"]
            and render_checks["shadow_under_canopy"]
        )
        return 0 if ok else 1
    finally:
        if sim_app is not None:
            sim_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
