"""Thread-safe Lattice-style C2 world state and simulation engine."""

from __future__ import annotations

import math
import random
import threading
import time
from pathlib import Path
from typing import Any

import yaml

DEFAULT_SITE_PATH = Path(__file__).with_name("site.yaml")


def _wrap_deg(angle: float) -> float:
    return ((angle + 180.0) % 360.0) - 180.0


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def forward_from_yaw_pitch(yaw_deg: float, pitch_deg: float) -> tuple[float, float, float]:
    """Unit forward vector in z-up ENU meters (yaw=0 -> +X, yaw=90 -> +Y)."""
    yr = math.radians(yaw_deg)
    pr = math.radians(pitch_deg)
    cp = math.cos(pr)
    return (cp * math.cos(yr), cp * math.sin(yr), math.sin(pr))


def yaw_pitch_from_vec(dx: float, dy: float, dz: float) -> tuple[float, float]:
    """Yaw and pitch in degrees pointing along (dx, dy, dz)."""
    horiz = math.hypot(dx, dy)
    yaw_deg = math.degrees(math.atan2(dy, dx)) if horiz > 1e-6 else 0.0
    pitch_deg = math.degrees(math.atan2(dz, max(horiz, 1e-6)))
    return yaw_deg, pitch_deg


def _dist3(a: list[float], b: list[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _slew_angle(cur: float, target: float, max_delta: float) -> float:
    diff = _wrap_deg(target - cur)
    if abs(diff) <= max_delta:
        return _wrap_deg(target)
    return _wrap_deg(cur + math.copysign(max_delta, diff))


class LatticeWorld:
    """Central Entity Store + simulation ticker for the Lattice C2 web demo."""

    def __init__(self, site_path: str | Path | None = None, *, start_loop: bool = True) -> None:
        self.site_path = Path(site_path) if site_path is not None else DEFAULT_SITE_PATH
        self._lock = threading.RLock()
        self._rng = random.Random(42)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.raw_yaml = ""
        self.config: dict[str, Any] = {}
        self.site_meta: dict[str, Any] = {}
        self.base: dict[str, Any] = {}
        self.cameras: dict[str, dict[str, Any]] = {}
        self.drones: dict[str, dict[str, Any]] = {}
        self.threats: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []

        self.tick = 0
        self.sim_time = 0.0
        self.paused = False
        self.speed = 1.0
        self.auto_spawn_threats = True
        self.auto_intercept = False
        self.max_threats = 3
        self.spawn_interval_s = 14.0
        self.tick_hz = 20

        self._next_threat_seq = 1
        self._next_event_seq = 1
        self._spawn_timer = 0.0
        self._reported_detections: set[tuple[str, str]] = set()

        self.reset(reload_yaml=True)
        if start_loop:
            self.start()

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, name="lattice-c2-sim", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def _run_loop(self) -> None:
        dt_target = 1.0 / max(1, int(self.tick_hz))
        last = time.monotonic()
        while not self._stop_event.is_set():
            now = time.monotonic()
            dt = min(0.1, max(0.0, now - last))
            last = now
            if dt > 0.0:
                self.step(dt)
            elapsed = time.monotonic() - now
            sleep_for = max(0.005, dt_target - elapsed)
            self._stop_event.wait(sleep_for)

    # ------------------------------------------------------------------ reset & config
    def get_raw_config(self) -> dict[str, str]:
        with self._lock:
            return {"path": str(self.site_path), "yaml": self.raw_yaml}

    def reset(self, reload_yaml: bool = True) -> dict[str, Any]:
        with self._lock:
            if reload_yaml or not self.config:
                self.raw_yaml = self.site_path.read_text(encoding="utf-8")
                self.config = yaml.safe_load(self.raw_yaml) or {}

            site = self.config.get("site", {})
            self.site_meta = {
                "name": site.get("name", "Alpha Sector Base"),
                "origin_enu": list(site.get("origin_enu", [0.0, 0.0, 0.0])),
                "defense_rings_m": list(site.get("defense_rings_m", [150, 350, 600])),
                "terrain_size_m": float(site.get("terrain_size_m", 1600)),
                "config_path": str(self.site_path.name),
            }

            base_cfg = self.config.get("base", {})
            self.base = {
                "id": base_cfg.get("id", "base-01"),
                "kind": "base",
                "label": base_cfg.get("label", "HQ Command"),
                "status": "online",
                "pos": [float(v) for v in base_cfg.get("pos", [0.0, 0.0, 0.0])],
                "vel": [0.0, 0.0, 0.0],
                "yaw_deg": 0.0,
                "pitch_deg": 0.0,
                "roll_deg": 0.0,
                "meta": {
                    "tower_height_m": float(base_cfg.get("tower_height_m", 18.0)),
                },
            }

            self.cameras = {}
            for cam_cfg in self.config.get("cameras", []):
                cid = str(cam_cfg["id"])
                yaw = float(cam_cfg.get("yaw_deg", 0.0))
                pitch = float(cam_cfg.get("pitch_deg", 5.0))
                self.cameras[cid] = {
                    "id": cid,
                    "kind": "camera",
                    "label": cam_cfg.get("label", cid.upper()),
                    "status": "scanning",
                    "pos": [float(v) for v in cam_cfg.get("pos", [0.0, 0.0, 15.0])],
                    "vel": [0.0, 0.0, 0.0],
                    "yaw_deg": yaw,
                    "pitch_deg": pitch,
                    "roll_deg": 0.0,
                    "meta": {
                        "tier": str(cam_cfg.get("tier", "tier1")),
                        "station": str(cam_cfg.get("station", cid)),
                        "base_yaw_deg": yaw,
                        "base_pitch_deg": pitch,
                        "fov_deg": float(cam_cfg.get("fov_deg", 50.0)),
                        "range_m": float(cam_cfg.get("range_m", 650.0)),
                        "sensor_type": str(cam_cfg.get("sensor_type", "EO")),
                        "slew_mode": str(cam_cfg.get("slew_mode", "auto_track")),
                        "detecting_ids": [],
                    },
                }

            self.drones = {}
            for d_cfg in self.config.get("drones", []):
                did = str(d_cfg["id"])
                pad = [float(v) for v in d_cfg.get("pad_pos", [0.0, 0.0, 0.5])]
                role = str(d_cfg.get("role", "interceptor"))
                is_patrol = role == "patrol"
                patrol_r = float(d_cfg.get("patrol_radius_m", 210.0))
                patrol_alt = float(d_cfg.get("patrol_alt_m", 58.0))
                start_pos = [patrol_r, 0.0, patrol_alt] if is_patrol else list(pad)
                self.drones[did] = {
                    "id": did,
                    "kind": "drone",
                    "label": d_cfg.get("label", did.upper()),
                    "status": "patrol" if is_patrol else "ready",
                    "pos": start_pos,
                    "vel": [0.0, 0.0, 0.0],
                    "yaw_deg": 90.0 if is_patrol else 0.0,
                    "pitch_deg": 0.0,
                    "roll_deg": 0.0,
                    "meta": {
                        "role": role,
                        "pad_pos": pad,
                        "patrol_radius_m": patrol_r,
                        "patrol_alt_m": patrol_alt,
                        "patrol_angle": 0.0,
                        "max_speed_mps": float(d_cfg.get("max_speed_mps", 36.0)),
                        "fov_deg": float(d_cfg.get("fov_deg", 72.0)),
                        "model": str(d_cfg.get("model", "acro_1000_1500_40ms")),
                        "battery_pct": 100.0,
                        "assigned_threat_id": None,
                        "trail": [],
                        "trail_timer": 0.0,
                    },
                }

            demo = self.config.get("demo", {})
            self.auto_spawn_threats = bool(demo.get("auto_spawn_threats", True))
            self.auto_intercept = bool(demo.get("auto_intercept", False))
            self.max_threats = int(demo.get("max_threats", 3))
            self.spawn_interval_s = float(demo.get("spawn_interval_s", 14.0))
            self.tick_hz = int(demo.get("tick_hz", 20))

            self.threats = {}
            self.events = []
            self.tick = 0
            self.sim_time = 0.0
            self.paused = False
            self.speed = 1.0
            self._next_threat_seq = 1
            self._next_event_seq = 1
            self._spawn_timer = 0.0
            self._reported_detections.clear()

            self._log_event("info", f"Site '{self.site_meta['name']}' initialized from {self.site_path.name}.")
            # Spawn an initial North stereo-corridor threat so detections + POV feeds are immediately active.
            self.spawn_threat(threat_class="quad", bearing_deg=86.0, distance_m=540.0, altitude_m=75.0)
            self._update_camera_detections(dt=0.0)
            return self.get_snapshot()

    def _log_event(self, level: str, message: str) -> None:
        evt = {
            "id": f"evt-{self._next_event_seq}",
            "t": round(self.sim_time, 1),
            "level": level,
            "message": message,
        }
        self._next_event_seq += 1
        self.events.insert(0, evt)
        if len(self.events) > 30:
            del self.events[30:]

    # ------------------------------------------------------------------ simulation step
    def step(self, dt: float) -> None:
        with self._lock:
            if self.paused or dt <= 0.0:
                return
            eff_dt = min(0.25, dt * self.speed)
            self.tick += 1
            self.sim_time += eff_dt
            self._spawn_timer += eff_dt

            self._step_threats(eff_dt)
            self._update_camera_detections(eff_dt)
            self._step_drones(eff_dt)

            if self.auto_spawn_threats and len(self.threats) < self.max_threats and self._spawn_timer >= self.spawn_interval_s:
                self._spawn_timer = 0.0
                self.spawn_threat()

            if self.auto_intercept:
                self._run_auto_intercept()

    def _step_threats(self, dt: float) -> None:
        base_target = [self.base["pos"][0], self.base["pos"][1], 12.0]
        to_remove: list[str] = []

        for tid, t in self.threats.items():
            pos = t["pos"]
            dx = base_target[0] - pos[0]
            dy = base_target[1] - pos[1]
            dz = base_target[2] - pos[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist < 12.0:
                self._log_event("alert", f"{t['label']} breached inner base perimeter!")
                to_remove.append(tid)
                continue

            spd = float(t["meta"]["speed_mps"])
            ux, uy, uz = dx / dist, dy / dist, dz / dist
            # Gentle sinusoidal lateral weave
            phase = float(t["meta"]["weave_phase"]) + self.sim_time * 0.7
            px, py = -uy, ux
            weave = math.sin(phase) * 0.28
            vx = (ux + px * weave) * spd
            vy = (uy + py * weave) * spd
            vz = uz * spd

            pos[0] += vx * dt
            pos[1] += vy * dt
            pos[2] = max(6.0, pos[2] + vz * dt)
            t["vel"] = [vx, vy, vz]
            yaw, pitch = yaw_pitch_from_vec(vx, vy, vz)
            t["yaw_deg"] = yaw
            t["pitch_deg"] = pitch
            t["roll_deg"] = _clamp(-weave * 35.0, -25.0, 25.0)
            t["meta"]["dist_to_base_m"] = round(dist, 1)

            t["meta"]["trail_timer"] += dt
            if t["meta"]["trail_timer"] >= 0.35:
                t["meta"]["trail_timer"] = 0.0
                trail = t["meta"]["trail"]
                trail.append([round(pos[0], 2), round(pos[1], 2), round(pos[2], 2)])
                if len(trail) > 40:
                    trail.pop(0)

        for tid in to_remove:
            self._remove_threat(tid)

    def _remove_threat(self, tid: str) -> None:
        self.threats.pop(tid, None)
        self._reported_detections = {pair for pair in self._reported_detections if pair[1] != tid}
        for d in self.drones.values():
            if d["meta"]["assigned_threat_id"] == tid:
                d["meta"]["assigned_threat_id"] = None
                if d["status"] == "intercepting":
                    d["status"] = "rtb"

    def _evaluate_single_camera(self, cid: str, cam: dict[str, Any]) -> str | None:
        cpos = cam["pos"]
        fx, fy, fz = forward_from_yaw_pitch(cam["yaw_deg"], cam["pitch_deg"])
        half_cone_rad = math.radians(cam["meta"]["fov_deg"] * 0.62)
        max_range = cam["meta"]["range_m"]

        detecting: list[str] = []
        closest_tid: str | None = None
        closest_dist = float("inf")

        for tid, t in self.threats.items():
            tpos = t["pos"]
            dx, dy, dz = tpos[0] - cpos[0], tpos[1] - cpos[1], tpos[2] - cpos[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist <= 1e-3 or dist > max_range:
                continue
            dot = _clamp((dx * fx + dy * fy + dz * fz) / dist, -1.0, 1.0)
            angle = math.acos(dot)
            if angle <= half_cone_rad:
                detecting.append(tid)
                t["meta"]["detected_by"].append(cid)
                conf = round(_clamp(1.0 - 0.28 * (dist / max_range), 0.68, 0.98), 2)
                if conf > t["meta"]["confidence"]:
                    t["meta"]["confidence"] = conf
                if dist < closest_dist:
                    closest_dist = dist
                    closest_tid = tid
                if (cid, tid) not in self._reported_detections:
                    self._reported_detections.add((cid, tid))
                    self._log_event("warn", f"{cam['label']} acquired {t['label']} ({int(dist)}m).")

        cam["meta"]["detecting_ids"] = detecting
        cam["status"] = "tracking" if detecting else "scanning"
        return closest_tid

    def _slew_camera_toward(self, cam: dict[str, Any], target_pos: list[float], dt: float, *, max_yaw_rate: float = 55.0) -> None:
        cpos = cam["pos"]
        base_yaw = cam["meta"]["base_yaw_deg"]
        tyaw, tpitch = yaw_pitch_from_vec(target_pos[0] - cpos[0], target_pos[1] - cpos[1], target_pos[2] - cpos[2])
        yaw_offset = _clamp(_wrap_deg(tyaw - base_yaw), -65.0, 65.0)
        target_yaw = _wrap_deg(base_yaw + yaw_offset)
        target_pitch = _clamp(tpitch, -20.0, 50.0)
        if dt <= 0.0:
            cam["yaw_deg"] = target_yaw
            cam["pitch_deg"] = target_pitch
        else:
            cam["yaw_deg"] = _slew_angle(cam["yaw_deg"], target_yaw, max_yaw_rate * dt)
            cam["pitch_deg"] = _slew_angle(cam["pitch_deg"], target_pitch, 45.0 * dt)

    def _update_camera_detections(self, dt: float) -> None:
        for t in self.threats.values():
            t["meta"]["detected_by"] = []
            t["meta"]["confidence"] = 0.0

        tier1_cams = [(cid, cam) for cid, cam in self.cameras.items() if cam["meta"].get("tier", "tier1") == "tier1"]
        tier2_cams = [(cid, cam) for cid, cam in self.cameras.items() if cam["meta"].get("tier", "tier1") != "tier1"]

        tier1_detected_tids: set[str] = set()
        for cid, cam in tier1_cams:
            closest_tid = self._evaluate_single_camera(cid, cam)
            tier1_detected_tids.update(cam["meta"]["detecting_ids"])
            if dt > 0.0 and cam["meta"]["slew_mode"] == "auto_track":
                if closest_tid is not None:
                    self._slew_camera_toward(cam, self.threats[closest_tid]["pos"], dt)
                else:
                    cam["yaw_deg"] = _slew_angle(cam["yaw_deg"], cam["meta"]["base_yaw_deg"], 25.0 * dt)
                    cam["pitch_deg"] = _slew_angle(cam["pitch_deg"], cam["meta"]["base_pitch_deg"], 20.0 * dt)

        for cid, cam in tier2_cams:
            closest_tid = self._evaluate_single_camera(cid, cam)
            if cam["meta"]["slew_mode"] == "auto_track":
                cue_tid = closest_tid
                if cue_tid is None and tier1_detected_tids:
                    cpos = cam["pos"]
                    max_range = cam["meta"]["range_m"]
                    in_range = [
                        (tid, _dist3(cpos, self.threats[tid]["pos"]))
                        for tid in tier1_detected_tids
                        if tid in self.threats and _dist3(cpos, self.threats[tid]["pos"]) <= max_range
                    ]
                    if in_range:
                        in_range.sort(key=lambda item: item[1])
                        cue_tid = in_range[0][0]
                if cue_tid is not None:
                    self._slew_camera_toward(cam, self.threats[cue_tid]["pos"], dt, max_yaw_rate=75.0)
                    if dt <= 0.0:
                        self._evaluate_single_camera(cid, cam)
                elif dt > 0.0:
                    cam["yaw_deg"] = _slew_angle(cam["yaw_deg"], cam["meta"]["base_yaw_deg"], 25.0 * dt)
                    cam["pitch_deg"] = _slew_angle(cam["pitch_deg"], cam["meta"]["base_pitch_deg"], 20.0 * dt)

    def _step_drones(self, dt: float) -> None:
        for did, d in self.drones.items():
            meta = d["meta"]
            pos = d["pos"]
            status = d["status"]

            if status == "ready":
                pad = meta["pad_pos"]
                pos[0], pos[1], pos[2] = pad[0], pad[1], pad[2]
                d["vel"] = [0.0, 0.0, 0.0]
                d["pitch_deg"] = 0.0
                d["roll_deg"] = 0.0
                meta["battery_pct"] = min(100.0, meta["battery_pct"] + 4.0 * dt)
                continue

            if status == "patrol":
                r = meta["patrol_radius_m"]
                alt = meta["patrol_alt_m"]
                spd = meta["max_speed_mps"]
                omega = spd / max(20.0, r)
                meta["patrol_angle"] += omega * dt
                ang = meta["patrol_angle"]
                nx = r * math.cos(ang)
                ny = r * math.sin(ang)
                nz = alt + 3.0 * math.sin(ang * 2.0)
                vx = (nx - pos[0]) / dt
                vy = (ny - pos[1]) / dt
                vz = (nz - pos[2]) / dt
                pos[0], pos[1], pos[2] = nx, ny, nz
                d["vel"] = [vx, vy, vz]
                yaw, pitch = yaw_pitch_from_vec(vx, vy, vz)
                d["yaw_deg"] = yaw
                d["pitch_deg"] = _clamp(pitch, -15.0, 15.0)
                d["roll_deg"] = -14.0
                meta["battery_pct"] = max(25.0, meta["battery_pct"] - 0.12 * dt)

            elif status == "intercepting":
                tid = meta["assigned_threat_id"]
                t = self.threats.get(tid) if tid else None
                if t is None:
                    d["status"] = "rtb"
                    meta["assigned_threat_id"] = None
                    continue

                tp = t["pos"]
                tv = t["vel"]
                dist = _dist3(pos, tp)
                if dist < 8.0:
                    self._log_event("good", f"{d['label']} neutralized {t['label']} at {int(_dist3(pos, self.base['pos']))}m!")
                    self._remove_threat(tid)
                    d["status"] = "rtb"
                    meta["assigned_threat_id"] = None
                    continue

                spd = meta["max_speed_mps"]
                lead_t = _clamp(dist / max(spd, 1.0), 0.0, 1.5)
                aim = [tp[0] + tv[0] * lead_t, tp[1] + tv[1] * lead_t, max(8.0, tp[2] + tv[2] * lead_t)]
                dx, dy, dz = aim[0] - pos[0], aim[1] - pos[1], aim[2] - pos[2]
                aim_dist = max(1e-3, math.sqrt(dx * dx + dy * dy + dz * dz))
                vx, vy, vz = (dx / aim_dist) * spd, (dy / aim_dist) * spd, (dz / aim_dist) * spd
                pos[0] += vx * dt
                pos[1] += vy * dt
                pos[2] = max(2.0, pos[2] + vz * dt)
                d["vel"] = [vx, vy, vz]
                yaw, pitch = yaw_pitch_from_vec(vx, vy, vz)
                yaw_err = _wrap_deg(yaw - d["yaw_deg"])
                d["yaw_deg"] = yaw
                d["pitch_deg"] = _clamp(pitch - 12.0, -35.0, 25.0)
                d["roll_deg"] = _clamp(-yaw_err * 0.6, -28.0, 28.0)
                meta["battery_pct"] = max(10.0, meta["battery_pct"] - 0.35 * dt)

            elif status == "rtb":
                pad = meta["pad_pos"]
                dx, dy, dz = pad[0] - pos[0], pad[1] - pos[1], pad[2] - pos[2]
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist < 3.0:
                    pos[0], pos[1], pos[2] = pad[0], pad[1], pad[2]
                    d["vel"] = [0.0, 0.0, 0.0]
                    d["status"] = "patrol" if meta["role"] == "patrol" else "ready"
                    d["pitch_deg"] = 0.0
                    d["roll_deg"] = 0.0
                    meta["trail"] = []
                    self._log_event("info", f"{d['label']} returned to base.")
                    continue
                spd = min(meta["max_speed_mps"] * 0.72, max(8.0, dist * 1.4))
                vx, vy, vz = (dx / dist) * spd, (dy / dist) * spd, (dz / dist) * spd
                pos[0] += vx * dt
                pos[1] += vy * dt
                pos[2] = max(pad[2], pos[2] + vz * dt)
                d["vel"] = [vx, vy, vz]
                yaw, pitch = yaw_pitch_from_vec(vx, vy, vz)
                d["yaw_deg"] = yaw
                d["pitch_deg"] = _clamp(pitch, -20.0, 20.0)
                d["roll_deg"] = 0.0

            meta["trail_timer"] += dt
            if meta["trail_timer"] >= 0.25:
                meta["trail_timer"] = 0.0
                meta["trail"].append([round(pos[0], 2), round(pos[1], 2), round(pos[2], 2)])
                if len(meta["trail"]) > 45:
                    meta["trail"].pop(0)

    def _run_auto_intercept(self) -> None:
        assigned = {d["meta"]["assigned_threat_id"] for d in self.drones.values() if d["meta"]["assigned_threat_id"]}
        for tid, t in list(self.threats.items()):
            if tid in assigned or not t["meta"]["detected_by"]:
                continue
            try:
                self.dispatch_drone(None, tid)
                assigned.add(tid)
            except ValueError:
                break

    # ------------------------------------------------------------------ operator commands
    def spawn_threat(
        self,
        *,
        threat_class: str | None = None,
        bearing_deg: float | None = None,
        distance_m: float | None = None,
        altitude_m: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            tid = f"threat-{self._next_threat_seq:02d}"
            self._next_threat_seq += 1

            cls = threat_class if threat_class in ("quad", "fixed_wing") else self._rng.choice(["quad", "fixed_wing"])
            bearing = float(bearing_deg) if bearing_deg is not None else self._rng.uniform(55.0, 125.0)
            dist = float(distance_m) if distance_m is not None else self._rng.uniform(540.0, 720.0)
            alt = float(altitude_m) if altitude_m is not None else self._rng.uniform(48.0, 105.0)
            spd = 22.0 if cls == "fixed_wing" else 15.5

            br = math.radians(bearing)
            px = dist * math.cos(br)
            py = dist * math.sin(br)
            yaw, pitch = yaw_pitch_from_vec(-px, -py, 12.0 - alt)

            threat = {
                "id": tid,
                "kind": "threat",
                "label": f"{'WING' if cls == 'fixed_wing' else 'BOGEY'}-{self._next_threat_seq - 1:02d}",
                "status": "inbound",
                "pos": [px, py, alt],
                "vel": [0.0, 0.0, 0.0],
                "yaw_deg": yaw,
                "pitch_deg": pitch,
                "roll_deg": 0.0,
                "meta": {
                    "threat_class": cls,
                    "speed_mps": spd,
                    "weave_phase": self._rng.uniform(0.0, math.tau),
                    "detected_by": [],
                    "confidence": 0.0,
                    "dist_to_base_m": round(dist, 1),
                    "trail": [[round(px, 2), round(py, 2), round(alt, 2)]],
                    "trail_timer": 0.0,
                },
            }
            self.threats[tid] = threat
            self._log_event("alert", f"Inbound {threat['label']} ({cls}) detected on perimeter at {int(dist)}m.")
            self._update_camera_detections(dt=0.0)
            return threat

    def dispatch_drone(self, drone_id: str | None, threat_id: str) -> dict[str, Any]:
        with self._lock:
            threat = self.threats.get(threat_id)
            if threat is None:
                raise KeyError(f"Unknown threat: {threat_id}")

            drone: dict[str, Any] | None = None
            if drone_id:
                drone = self.drones.get(drone_id)
                if drone is None:
                    raise KeyError(f"Unknown drone: {drone_id}")
            else:
                candidates = [
                    d for d in self.drones.values()
                    if d["status"] in ("ready", "patrol")
                ]
                if not candidates:
                    raise ValueError("No ready or patrol drones available for dispatch.")
                candidates.sort(
                    key=lambda d: (
                        0 if d["meta"]["role"] == "interceptor" else 1,
                        0 if d["status"] == "ready" else 1,
                        _dist3(d["pos"], threat["pos"]),
                    )
                )
                drone = candidates[0]

            drone["status"] = "intercepting"
            drone["meta"]["assigned_threat_id"] = threat_id
            drone["meta"]["trail"] = [[round(v, 2) for v in drone["pos"]]]
            self._log_event("info", f"Dispatched {drone['label']} to intercept {threat['label']}.")
            return drone

    def recall_drone(self, drone_id: str) -> dict[str, Any]:
        with self._lock:
            drone = self.drones.get(drone_id)
            if drone is None:
                raise KeyError(f"Unknown drone: {drone_id}")
            drone["meta"]["assigned_threat_id"] = None
            if drone["status"] != "ready":
                drone["status"] = "rtb"
                self._log_event("info", f"Recalled {drone['label']} to base.")
            return drone

    def set_camera(
        self,
        camera_id: str,
        *,
        yaw_deg: float | None = None,
        pitch_deg: float | None = None,
        slew_mode: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            cam = self.cameras.get(camera_id)
            if cam is None:
                raise KeyError(f"Unknown camera: {camera_id}")
            if slew_mode is not None:
                if slew_mode not in ("auto_track", "manual"):
                    raise ValueError(f"Invalid slew_mode: {slew_mode}")
                cam["meta"]["slew_mode"] = slew_mode
            if yaw_deg is not None:
                cam["yaw_deg"] = _wrap_deg(float(yaw_deg))
            if pitch_deg is not None:
                cam["pitch_deg"] = _clamp(float(pitch_deg), -35.0, 60.0)
            self._update_camera_detections(dt=0.0)
            return cam

    def set_controls(
        self,
        *,
        paused: bool | None = None,
        speed: float | None = None,
        auto_intercept: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if paused is not None:
                self.paused = bool(paused)
            if speed is not None:
                self.speed = _clamp(float(speed), 0.25, 4.0)
            if auto_intercept is not None:
                self.auto_intercept = bool(auto_intercept)
                self._log_event("info", f"Auto-intercept {'ENABLED' if self.auto_intercept else 'DISABLED'}.")
            return self.get_snapshot()

    # ------------------------------------------------------------------ serialization
    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            entities: list[dict[str, Any]] = []
            base_id = self.base["id"]

            entities.append({
                "id": base_id,
                "kind": "base",
                "label": self.base["label"],
                "status": self.base["status"],
                "pos": [round(v, 2) for v in self.base["pos"]],
                "vel": [0.0, 0.0, 0.0],
                "yaw_deg": 0.0,
                "pitch_deg": 0.0,
                "roll_deg": 0.0,
                "links": list(self.cameras.keys()) + list(self.drones.keys()),
                "meta": dict(self.base["meta"]),
            })

            for cam in self.cameras.values():
                links = [base_id] + list(cam["meta"]["detecting_ids"])
                entities.append({
                    "id": cam["id"],
                    "kind": "camera",
                    "label": cam["label"],
                    "status": cam["status"],
                    "pos": [round(v, 2) for v in cam["pos"]],
                    "vel": [0.0, 0.0, 0.0],
                    "yaw_deg": round(cam["yaw_deg"], 2),
                    "pitch_deg": round(cam["pitch_deg"], 2),
                    "roll_deg": 0.0,
                    "links": links,
                    "meta": {
                        "tier": cam["meta"]["tier"],
                        "station": cam["meta"]["station"],
                        "fov_deg": cam["meta"]["fov_deg"],
                        "range_m": cam["meta"]["range_m"],
                        "sensor_type": cam["meta"]["sensor_type"],
                        "slew_mode": cam["meta"]["slew_mode"],
                        "detecting_ids": list(cam["meta"]["detecting_ids"]),
                    },
                })

            for d in self.drones.values():
                links = [base_id]
                if d["meta"]["assigned_threat_id"]:
                    links.append(d["meta"]["assigned_threat_id"])
                entities.append({
                    "id": d["id"],
                    "kind": "drone",
                    "label": d["label"],
                    "status": d["status"],
                    "pos": [round(v, 2) for v in d["pos"]],
                    "vel": [round(v, 2) for v in d["vel"]],
                    "yaw_deg": round(d["yaw_deg"], 2),
                    "pitch_deg": round(d["pitch_deg"], 2),
                    "roll_deg": round(d["roll_deg"], 2),
                    "links": links,
                    "meta": {
                        "role": d["meta"]["role"],
                        "pad_pos": list(d["meta"]["pad_pos"]),
                        "max_speed_mps": d["meta"]["max_speed_mps"],
                        "fov_deg": d["meta"]["fov_deg"],
                        "model": d["meta"]["model"],
                        "battery_pct": round(d["meta"]["battery_pct"], 1),
                        "assigned_threat_id": d["meta"]["assigned_threat_id"],
                        "trail": list(d["meta"]["trail"]),
                    },
                })

            for t in self.threats.values():
                stations_seeing = {
                    self.cameras[c]["meta"]["station"]
                    for c in t["meta"]["detected_by"]
                    if c in self.cameras
                }
                entities.append({
                    "id": t["id"],
                    "kind": "threat",
                    "label": t["label"],
                    "status": t["status"],
                    "pos": [round(v, 2) for v in t["pos"]],
                    "vel": [round(v, 2) for v in t["vel"]],
                    "yaw_deg": round(t["yaw_deg"], 2),
                    "pitch_deg": round(t["pitch_deg"], 2),
                    "roll_deg": round(t["roll_deg"], 2),
                    "links": list(t["meta"]["detected_by"]),
                    "meta": {
                        "threat_class": t["meta"]["threat_class"],
                        "speed_mps": t["meta"]["speed_mps"],
                        "detected_by": list(t["meta"]["detected_by"]),
                        "triangulated": len(stations_seeing) >= 2,
                        "confidence": t["meta"]["confidence"],
                        "dist_to_base_m": t["meta"]["dist_to_base_m"],
                        "trail": list(t["meta"]["trail"]),
                    },
                })

            return {
                "tick": self.tick,
                "sim_time": round(self.sim_time, 2),
                "paused": self.paused,
                "speed": self.speed,
                "auto_intercept": self.auto_intercept,
                "site": dict(self.site_meta),
                "entities": entities,
                "events": list(self.events),
            }
