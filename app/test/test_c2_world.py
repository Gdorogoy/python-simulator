"""Unit and API tests for the Lattice C2 world engine and FastAPI endpoints."""

from __future__ import annotations

import math

from fastapi.testclient import TestClient

from app.c2.world import LatticeWorld
from app.guidance.serve_run import app, c2_world


def _entity(snapshot: dict, entity_id: str) -> dict:
    for ent in snapshot["entities"]:
        if ent["id"] == entity_id:
            return ent
    raise KeyError(entity_id)


def test_lattice_world_loads_site_yaml():
    world = LatticeWorld(start_loop=False)
    snap = world.get_snapshot()

    kinds = {}
    for ent in snap["entities"]:
        kinds[ent["kind"]] = kinds.get(ent["kind"], 0) + 1

    assert kinds["base"] == 1
    assert kinds["camera"] == 4
    assert kinds["drone"] == 3
    assert kinds["threat"] == 1
    assert snap["site"]["name"] == "Alpha Sector Base"
    assert _entity(snap, "drone-03")["status"] == "patrol"

    t1_w = _entity(snap, "cam-t1-w")
    t1_e = _entity(snap, "cam-t1-e")
    t2_w = _entity(snap, "cam-t2-w")
    t2_e = _entity(snap, "cam-t2-e")

    assert math.hypot(t1_e["pos"][0] - t1_w["pos"][0], t1_e["pos"][1] - t1_w["pos"][1]) == 150.0
    assert math.hypot(t2_e["pos"][0] - t2_w["pos"][0], t2_e["pos"][1] - t2_w["pos"][1]) == 150.0
    assert t1_w["pos"][:2] == t2_w["pos"][:2]
    assert t1_e["pos"][:2] == t2_e["pos"][:2]
    assert t1_w["yaw_deg"] == t1_e["yaw_deg"] == 90.0


def test_camera_fov_detects_inbound_threat():
    world = LatticeWorld(start_loop=False)
    threat = world.spawn_threat(threat_class="quad", bearing_deg=90.0, distance_m=420.0, altitude_m=60.0)
    for _ in range(20):
        world.step(0.05)
    snap = world.get_snapshot()

    cam_t1_w = _entity(snap, "cam-t1-w")
    cam_t1_e = _entity(snap, "cam-t1-e")
    cam_t2_w = _entity(snap, "cam-t2-w")
    threat_ent = _entity(snap, threat["id"])

    assert threat["id"] in cam_t1_w["meta"]["detecting_ids"]
    assert threat["id"] in cam_t1_e["meta"]["detecting_ids"]
    assert threat["id"] in cam_t2_w["meta"]["detecting_ids"]
    assert "cam-t1-w" in threat_ent["meta"]["detected_by"]
    assert threat_ent["meta"]["triangulated"] is True
    assert threat_ent["meta"]["confidence"] > 0.7


def test_drone_dispatch_intercept_and_rtb():
    world = LatticeWorld(start_loop=False)
    threat = world.spawn_threat(threat_class="quad", bearing_deg=75.0, distance_m=220.0, altitude_m=45.0)
    world.dispatch_drone("drone-01", threat["id"])

    # Step up to 20s of sim time at 20Hz
    neutralized = False
    for _ in range(400):
        world.step(0.05)
        snap = world.get_snapshot()
        ids = {e["id"] for e in snap["entities"]}
        if threat["id"] not in ids:
            neutralized = True
            break

    assert neutralized
    drone = _entity(world.get_snapshot(), "drone-01")
    assert drone["status"] in ("rtb", "ready")

    # Step further until drone lands back on pad
    for _ in range(400):
        world.step(0.05)
        if _entity(world.get_snapshot(), "drone-01")["status"] == "ready":
            break
    assert _entity(world.get_snapshot(), "drone-01")["status"] == "ready"


def test_c2_fastapi_endpoints_and_static_assets():
    c2_world.set_controls(paused=True)
    c2_world.reset(reload_yaml=True)
    c2_world.set_controls(paused=True)

    with TestClient(app) as client:
        r_state = client.get("/api/c2/state")
        assert r_state.status_code == 200
        assert len(r_state.json()["entities"]) >= 9

        r_cfg = client.get("/api/c2/config")
        assert r_cfg.status_code == 200
        assert "Alpha Sector Base" in r_cfg.json()["yaml"]

        r_spawn = client.post("/api/c2/spawn_threat", json={"threat_class": "fixed_wing", "bearing_deg": 90, "distance_m": 450, "altitude_m": 60})
        assert r_spawn.status_code == 200
        tid = r_spawn.json()["threat"]["id"]

        r_disp = client.post("/api/c2/dispatch", json={"drone_id": "drone-02", "threat_id": tid})
        assert r_disp.status_code == 200
        assert r_disp.json()["drone"]["status"] == "intercepting"

        r_rec = client.post("/api/c2/recall", json={"drone_id": "drone-02"})
        assert r_rec.status_code == 200
        assert r_rec.json()["drone"]["status"] == "rtb"

        r_cam = client.post("/api/c2/camera", json={"camera_id": "cam-t2-e", "slew_mode": "manual", "yaw_deg": 82.0})
        assert r_cam.status_code == 200
        assert r_cam.json()["camera"]["yaw_deg"] == 82.0

        r_ctrl = client.post("/api/c2/control", json={"paused": False, "speed": 2.0, "auto_intercept": True})
        assert r_ctrl.status_code == 200
        assert r_ctrl.json()["speed"] == 2.0
        assert r_ctrl.json()["auto_intercept"] is True

        r_reset = client.post("/api/c2/reset")
        assert r_reset.status_code == 200

        # Static web assets
        assert client.get("/").status_code == 200
        assert client.get("/js/c2/LatticeScene.js").status_code == 200
        assert client.get("/js/tabs/LatticeTab.js").status_code == 200

    c2_world.stop()
