"""Declarative JSON drone movement profiles with bounded basis functions (`movements.json`).

Every curve is parameterized on normalized clip time ``u = t / T in [0, 1]`` and bounded
to ``[0, 1]`` (or ``[-1, 1]`` for ``sin``) so ``log(0)``, ``1/0``, and ``x^2`` never blow up.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.datagen.terrain_builder import GroundZ

DEFAULT_MOVEMENTS_JSON = Path(__file__).resolve().parent / "movements.json"
VALID_MOVEMENT_TYPES = ("linear", "log", "x2", "sin", "inverse")
VALID_LOCK_AXES = ("x", "y", "z")


def _normalize_lock_axes(raw: object) -> tuple[str, ...]:
    """Validate and canonicalize an axis-lock spec into a sorted tuple in ('x', 'y', 'z') order."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        items = [ch.lower() for ch in raw if ch.strip() and ch not in (",", " ")]
    elif isinstance(raw, (list, tuple, set)):
        items = [str(ax).strip().lower() for ax in raw]
    else:
        raise ValueError(f"invalid lock_axes specification: {raw!r}")
    seen: set[str] = set()
    for ax in items:
        if ax not in VALID_LOCK_AXES:
            raise ValueError(f"unknown lock axis {ax!r}; expected one of {VALID_LOCK_AXES}")
        seen.add(ax)
    if len(seen) >= 3:
        raise ValueError("lock_axes cannot lock all three axes ('x', 'y', 'z') simultaneously")
    return tuple(ax for ax in VALID_LOCK_AXES if ax in seen)


@dataclass(frozen=True)
class BumpSpec:
    """One localized Gaussian vertical/lateral bump along normalized time ``u in [0, 1]``."""

    u_center: float
    dz_m: float
    d_lat_m: float
    width: float


@dataclass(frozen=True)
class MovementPlan:
    """Sampled concrete parameters for one clip's flight trajectory."""

    name: str
    movement_type: str
    speed_band: str
    base_speed_mps: float
    heading_rad: float
    dz_m: float
    d_lat_m: float
    k: float
    cycles: float
    phase_rad: float
    bumps: tuple[BumpSpec, ...]
    non_linear_act: dict[str, float | str]
    lock_axes: tuple[str, ...] = ()


def load_movement_profiles(path: str | Path = DEFAULT_MOVEMENTS_JSON) -> list[dict]:
    """Load and validate flight profile definitions from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    profiles = data.get("profiles", [])
    if not profiles:
        raise ValueError(f"no movement profiles found in {path}")
    for p in profiles:
        mtype = p["movement_type"]
        if mtype not in VALID_MOVEMENT_TYPES:
            raise ValueError(f"unknown movement_type {mtype!r} in {p.get('name')}")
        if "lock_axes" in p:
            _normalize_lock_axes(p["lock_axes"])
        if "lock_axes_choices" in p:
            choices = p["lock_axes_choices"]
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"lock_axes_choices must be a non-empty list in {p.get('name')}")
            for choice in choices:
                _normalize_lock_axes(choice)
    return profiles


def _rand_range(rng: np.random.Generator, lo_hi: list[float] | tuple[float, float] | float) -> float:
    if isinstance(lo_hi, (int, float)):
        return float(lo_hi)
    return float(rng.uniform(float(lo_hi[0]), float(lo_hi[1])))


def sample_movement_plan(
    rng: np.random.Generator,
    *,
    profiles: list[dict] | None = None,
    profile_name: str | None = None,
    speed_scale: float = 1.0,
    lock_axes: tuple[str, ...] | list[str] | str | None = None,
) -> MovementPlan:
    """Sample one concrete `MovementPlan` (randomized coef, bumps, lock_axes, and non-linear action)."""
    profs = load_movement_profiles() if profiles is None else profiles
    if profile_name is not None:
        matches = [p for p in profs if p["name"] == profile_name]
        if not matches:
            raise KeyError(f"unknown movement profile {profile_name!r}")
        prof = matches[0]
    else:
        weights = np.array([float(p.get("weight", 1.0)) for p in profs], dtype=np.float64)
        weights /= weights.sum()
        prof = profs[int(rng.choice(len(profs), p=weights))]

    coef = prof.get("coef", {})
    bumps = tuple(
        BumpSpec(
            u_center=_rand_range(rng, b["u_range"]),
            dz_m=_rand_range(rng, b["dz_m"]) * speed_scale,
            d_lat_m=_rand_range(rng, b["d_lat_m"]) * speed_scale,
            width=max(_rand_range(rng, b["width"]), 0.02),
        )
        for b in prof.get("bumps", [])
    )

    nl_raw = prof.get("non_linear_act", {"type": "none"})
    nl_act: dict[str, float | str] = {"type": str(nl_raw.get("type", "none"))}
    for key, val in nl_raw.items():
        if key == "type":
            continue
        if isinstance(val, (list, tuple)) and len(val) == 2:
            sampled = _rand_range(rng, val)
            if key in ("dive_m", "pullup_m"):
                sampled *= speed_scale
            nl_act[key] = sampled
        else:
            nl_act[key] = float(val) if isinstance(val, (int, float)) else str(val)
    if nl_act["type"] == "sharp_turn":
        sign = -1.0 if rng.random() < 0.5 else 1.0
        nl_act["turn_deg"] = sign * abs(float(nl_act.get("turn_deg", 60.0)))

    if lock_axes is not None:
        chosen_lock = _normalize_lock_axes(lock_axes)
    elif "lock_axes_choices" in prof:
        choices = prof["lock_axes_choices"]
        chosen_lock = _normalize_lock_axes(choices[int(rng.integers(0, len(choices)))])
    else:
        chosen_lock = _normalize_lock_axes(prof.get("lock_axes", ()))

    return MovementPlan(
        name=str(prof["name"]),
        movement_type=str(prof["movement_type"]),
        speed_band=str(prof.get("speed_band", "cruise")),
        base_speed_mps=_rand_range(rng, prof["speed_mps"]) * speed_scale,
        heading_rad=float(rng.uniform(-np.pi, np.pi)),
        dz_m=_rand_range(rng, coef.get("dz_m", [0.0, 0.0])) * speed_scale,
        d_lat_m=_rand_range(rng, coef.get("d_lat_m", [0.0, 0.0])) * speed_scale,
        k=max(_rand_range(rng, coef.get("k", [4.0, 4.0])), 0.1),
        cycles=_rand_range(rng, coef.get("cycles", [1.0, 1.0])),
        phase_rad=_rand_range(rng, coef.get("phase_rad", [0.0, 0.0])),
        bumps=bumps,
        non_linear_act=nl_act,
        lock_axes=chosen_lock,
    )


def eval_bounded_basis(movement_type: str, u: np.ndarray, *, k: float = 6.0, cycles: float = 1.5, phase_rad: float = 0.0) -> np.ndarray:
    """Evaluate a bounded curve on ``u in [0, 1]`` (output in ``[0, 1]``, or ``[-1, 1]`` for ``sin``)."""
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    if movement_type == "linear":
        return u
    if movement_type == "log":
        return np.log1p(k * u) / np.log1p(k)
    if movement_type == "x2":
        return ((1.0 + k * u) ** 2 - 1.0) / ((1.0 + k) ** 2 - 1.0)
    if movement_type == "inverse":
        return (1.0 - 1.0 / (1.0 + k * u)) / (1.0 - 1.0 / (1.0 + k))
    if movement_type == "sin":
        return np.sin(2.0 * np.pi * cycles * u + phase_rad) - np.sin(phase_rad)
    raise ValueError(f"unknown movement_type {movement_type!r}")


def evaluate_trajectory(
    plan: MovementPlan,
    start_xyz: tuple[float, float, float] | np.ndarray,
    ground: GroundZ,
    *,
    n_frames: int,
    dt_s: float,
    min_agl_m: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ``(xyz, yaw_rad, pitch_rad, roll_rad)`` over ``n_frames`` with ``AGL >= min_agl_m``."""
    u = np.linspace(0.0, 1.0, n_frames, dtype=np.float64) if n_frames > 1 else np.zeros(1, dtype=np.float64)
    dur_s = max((n_frames - 1) * dt_s, dt_s)
    lock_set = set(_normalize_lock_axes(plan.lock_axes))
    lock_x = "x" in lock_set
    lock_y = "y" in lock_set
    lock_z = "z" in lock_set

    # 1. Speed, heading & bounded basis along u
    speed = np.full(n_frames, plan.base_speed_mps, dtype=np.float64)
    nl_type = str(plan.non_linear_act.get("type", "none"))
    u_trig = float(plan.non_linear_act.get("trigger_u", 0.5))
    nl_w = max(float(plan.non_linear_act.get("width", 0.06)), 0.02)
    basis = eval_bounded_basis(plan.movement_type, u, k=plan.k, cycles=plan.cycles, phase_rad=plan.phase_rad)

    if nl_type == "burst":
        mult = float(plan.non_linear_act.get("speed_mult", 1.5))
        gate = 0.5 * (1.0 + np.tanh((u - u_trig) / nl_w))
        speed = speed * (1.0 + (mult - 1.0) * gate)

    # 2. Horizontal path respecting locked axes
    x0, y0, z0 = float(start_xyz[0]), float(start_xyz[1]), float(start_xyz[2])
    if lock_x and lock_y:
        # Pure vertical takeoff / descent / hover-climb (x and y stay fixed)
        base_heading = plan.heading_rad
        x = np.full(n_frames, x0, dtype=np.float64)
        y = np.full(n_frames, y0, dtype=np.float64)
    elif lock_x:
        # Moves in Y-Z plane (or 1D along Y if z is also locked); x stays strictly constant
        dir_y = 1.0 if np.sin(plan.heading_rad) >= 0.0 else -1.0
        base_heading = 0.5 * np.pi if dir_y > 0.0 else -0.5 * np.pi
        x = np.full(n_frames, x0, dtype=np.float64)
        if lock_z and plan.movement_type in ("log", "x2", "inverse"):
            y = y0 + dir_y * (plan.base_speed_mps * dur_s) * basis
        else:
            vy = dir_y * speed
            y = np.empty(n_frames, dtype=np.float64)
            y[0] = y0
            for i in range(1, n_frames):
                y[i] = y[i - 1] + 0.5 * (vy[i - 1] + vy[i]) * dt_s
    elif lock_y:
        # Moves in X-Z plane (or 1D along X if z is also locked); y stays strictly constant
        dir_x = 1.0 if np.cos(plan.heading_rad) >= 0.0 else -1.0
        base_heading = 0.0 if dir_x > 0.0 else np.pi
        y = np.full(n_frames, y0, dtype=np.float64)
        if lock_z and plan.movement_type in ("log", "x2", "inverse"):
            x = x0 + dir_x * (plan.base_speed_mps * dur_s) * basis
        else:
            vx = dir_x * speed
            x = np.empty(n_frames, dtype=np.float64)
            x[0] = x0
            for i in range(1, n_frames):
                x[i] = x[i - 1] + 0.5 * (vx[i - 1] + vx[i]) * dt_s
    else:
        # Free horizontal plane (free 3D, or altitude-hold cruise when lock_z=True)
        base_heading = plan.heading_rad
        heading = np.full(n_frames, base_heading, dtype=np.float64)
        if nl_type == "sharp_turn":
            turn_rad = np.radians(float(plan.non_linear_act.get("turn_deg", 60.0)))
            gate = 0.5 * (1.0 + np.tanh((u - u_trig) / nl_w))
            heading = heading + turn_rad * gate

        vx = speed * np.cos(heading)
        vy = speed * np.sin(heading)
        x = np.empty(n_frames, dtype=np.float64)
        y = np.empty(n_frames, dtype=np.float64)
        x[0] = x0
        y[0] = y0
        for i in range(1, n_frames):
            x[i] = x[i - 1] + 0.5 * (vx[i - 1] + vx[i]) * dt_s
            y[i] = y[i - 1] + 0.5 * (vy[i - 1] + vy[i]) * dt_s

        lat_offset = plan.d_lat_m * basis
        for b in plan.bumps:
            pulse = np.exp(-0.5 * ((u - b.u_center) / b.width) ** 2)
            lat_offset = lat_offset + b.d_lat_m * pulse
        nx, ny = -float(np.sin(base_heading)), float(np.cos(base_heading))
        x = x + lat_offset * nx
        y = y + lat_offset * ny

    # 3. Vertical path respecting lock_z and terrain clearance (AGL >= min_agl_m)
    gnd_z = np.asarray(ground.at(x, y), dtype=np.float64)
    if lock_z:
        z_const = max(z0, float(np.max(gnd_z)) + float(min_agl_m))
        z = np.full(n_frames, z_const, dtype=np.float64)
    else:
        z = z0 + plan.dz_m * basis
        for b in plan.bumps:
            pulse = np.exp(-0.5 * ((u - b.u_center) / b.width) ** 2)
            z = z + b.dz_m * pulse
        if nl_type == "dive_pullup":
            dive_m = float(plan.non_linear_act.get("dive_m", 25.0))
            pullup_m = float(plan.non_linear_act.get("pullup_m", 20.0))
            dive_pulse = np.exp(-0.5 * ((u - u_trig) / nl_w) ** 2)
            pull_gate = 0.5 * (1.0 + np.tanh((u - (u_trig + 1.4 * nl_w)) / nl_w))
            z = z - dive_m * dive_pulse + pullup_m * pull_gate
        z = np.maximum(z, gnd_z + float(min_agl_m))

    xyz = np.stack([x, y, z], axis=-1)

    # 4. Derive 3D attitude (yaw, pitch, roll) safely even when hovering/climbing vertically
    if n_frames >= 2:
        vel = np.gradient(xyz, dt_s, axis=0)
        h_spd = np.hypot(vel[:, 0], vel[:, 1])
        moving = h_spd >= 0.2
        yaw_rad = np.full(n_frames, base_heading, dtype=np.float64)
        yaw_rad[moving] = np.arctan2(vel[moving, 1], vel[moving, 0])
        pitch_rad = np.zeros(n_frames, dtype=np.float64)
        pitch_rad[moving] = -np.radians(np.clip(h_spd[moving] * 0.55, 4.0, 24.0)) + np.clip(
            np.arctan2(vel[moving, 2], np.maximum(h_spd[moving], 1.0)) * 0.35, -0.25, 0.25
        )
        yaw_rate = np.gradient(np.unwrap(yaw_rad), dt_s)
        roll_rad = np.where(moving, np.clip(yaw_rate * 0.45, -0.65, 0.65), 0.0)
    else:
        yaw_rad = np.array([base_heading], dtype=np.float64)
        pitch_rad = np.array([0.0 if (lock_x and lock_y) else -0.15], dtype=np.float64)
        roll_rad = np.zeros(1, dtype=np.float64)

    return xyz, yaw_rad, pitch_rad, roll_rad
