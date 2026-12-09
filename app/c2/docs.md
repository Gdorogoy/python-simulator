# c2

## Purpose
Lattice-style 3D Command & Control (C2) digital twin. It decouples **world state** (`Entity` registry + 20 Hz simulation/telemetry) from **hardware or simulator backends** using a single `site.yaml` deployment manifest, so the same 3D tactical map, POV switcher, and pinned sensor feeds work in simulation and on deployed hardware.

## Files

| File / Path | Role |
|---|---|
| `app/c2/__init__.py` | Package export (`LatticeWorld`). |
| `app/c2/site.yaml` | Single-file site deployment manifest (`site`, `base`, `cameras`, `drones`, `demo`). |
| `app/c2/world.py` | Thread-safe `LatticeWorld` entity store, 20 Hz background ticker, dual-tier stereo camera cueing, and drone intercept/RTB state machine. |
| `app/guidance/serve_run.py` | Exposes `/api/c2/*` REST + 20 Hz SSE endpoints backed by `c2_world`. |
| `app/guidance/web/js/c2/LatticeScene.js` | Three.js 3D tactical map (`MapControls`, FOV cones, links, `RTS`/`Chase`/`POV` camera, single-context scissored PiP + 2D AR HUD). |
| `app/guidance/web/js/tabs/LatticeTab.js` | React C2 console: connected assets tree, live event log, up to 4 pinned PiP feeds, entity inspector, and `site.yaml` viewer. |
| `app/test/test_c2_world.py` | Unit + FastAPI `TestClient` tests for `site.yaml`, stereo detection/cueing, intercept/RTB, and `/api/c2/*` endpoints. |

## Site Configuration (`site.yaml`)
Deploying to a new site only requires editing `site.yaml`:
- `site`: `name`, `origin_enu`, `defense_rings_m` (`[150, 350, 600]`), `terrain_size_m` (`1600`).
- `base`: `id` (`base-01`), `label`, `pos` (`[0, 0, 0]`), `tower_height_m`.
- `cameras[]`: `id`, `label`, `tier` (`tier1` | `tier2`), `station`, `pos`, `yaw_deg`, `pitch_deg`, `fov_deg`, `range_m`, `sensor_type` (`IR` | `EO`), `slew_mode` (`manual` | `auto_track`).
- `drones[]`: `id`, `label`, `role` (`interceptor` | `patrol`), `pad_pos`, `max_speed_mps`, `fov_deg`, `model` (checkpoint/ONNX name), plus `patrol_radius_m` / `patrol_alt_m` for patrol units.
- `demo`: `auto_spawn_threats`, `auto_intercept`, `max_threats`, `spawn_interval_s`, `tick_hz`.

Default demo layout uses a **2-station stereo dual-tier rig** separated by **150 m** (`WEST-TOWER` at `[-75, 110]` and `EAST-TOWER` at `[75, 110]`), both facing North (`yaw_deg: 90°`):
- **Tier 1 Wide (`cam-t1-w`, `cam-t1-e`)**: `53°` FOV IR (`z = 16.0m`), fixed sector watch (`slew_mode: manual`).
- **Tier 2 PTZ (`cam-t2-w`, `cam-t2-e`)**: `14°` narrow-FOV EO (`z = 18.2m`), co-located on the same two towers (`slew_mode: auto_track`).

## World Mechanics & Coordinate Contract
- **Shared ENU z-up convention**: `forward_from_yaw_pitch(yaw_deg, pitch_deg)` returns `(cos(p)*cos(y), cos(p)*sin(y), sin(p))` with `yaw=0` along `+X` and `yaw=90` along `+Y`. Both `world.py` and `LatticeScene.js` use this exact convention.
- **Two-pass camera detection**: Pass 1 evaluates `tier1` wide cameras and collects `tier1_detected_tids`. Pass 2 evaluates `tier2` PTZ cameras and cues `auto_track` Tier 2 gimbals onto Tier-1-detected targets within `range_m` (clamped within `±65°` of `base_yaw_deg`). Threats seen by `>= 2` stations set `triangulated: true` (`STEREO LOCK`).
- **Drone state machine**: `ready` / `patrol` -> `intercepting` (lead pursuit, neutralizes threat at `< 8.0m`) -> `rtb` (returns to `pad_pos` within `3.0m`) -> `ready` / `patrol`.

## API & Streaming (`app/guidance/serve_run.py`)

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/c2/state` | `GET` | Current world snapshot (`tick`, `sim_time`, `site`, `entities`, `events`). |
| `/api/c2/stream` | `GET` | 20 Hz Server-Sent Events (SSE) stream of world snapshots. |
| `/api/c2/config` | `GET` | Raw `site.yaml` path and text. |
| `/api/c2/spawn_threat` | `POST` | Spawn a `quad` or `fixed_wing` threat (defaults to North stereo corridor `55°–125°`). |
| `/api/c2/dispatch` | `POST` | Dispatch `drone_id` (or nearest available interceptor) to `threat_id`. |
| `/api/c2/recall` | `POST` | Recall `drone_id` to `rtb`. |
| `/api/c2/camera` | `POST` | Set `yaw_deg`, `pitch_deg`, or `slew_mode` (`auto_track` / `manual`) on `camera_id`. |
| `/api/c2/control` | `POST` | Update `paused`, `speed` (`0.25..4.0`), or `auto_intercept`. |
| `/api/c2/reset` | `POST` | Reload `site.yaml` and reset world state. |

## 3D Tactical UI & Deployment Path
- **RTS controls**: `MapControls` (`LMB` pan, `RMB` orbit, scroll zoom, `WASD`/Arrows pan, `Q/E` rotate, `H` reset to base overview, `Esc` exit POV/Chase).
- **Multi-view pinning**: Up to 4 pinned sensor/drone cards render inside **one WebGL context** using `renderer.setScissor()` / `setViewport()` over transparent `.c2-pip-viewport` cutouts, with overlaid 2D `<canvas>` AR HUDs (IR tint, crosshair, projected 3D->2D threat boxes).
- **Production deployment path**:
  1. Swap `LatticeWorld`'s sim step for a `RealAdapter` ingesting MAVLink telemetry and RTSP camera metadata into the same entity schema.
  2. Route real EO/IR video through **MediaMTX** (RTSP -> WebRTC `<video>`) while keeping the 2D AR `<canvas>` overlay.
  3. Wire `app/vision/pipeline.py` detections into threat tracks and `stable_models/*.onnx` via ONNX Runtime for guidance.
  4. Package `c2-core`, `mediamtx`, and static UI in `docker-compose.yml` mounting `site.yaml` and `models/`.

## Gotchas
- **Single WebGL context only**: Never create extra `WebGLRenderer` instances for PiP tiles (browsers cap active WebGL contexts at ~8); use `setScissor` on the single main canvas.
- **SSE instead of WebSockets**: `websockets` is not installed in `pyproject.toml`; `/api/c2/stream` uses Starlette `StreamingResponse` (`text/event-stream`).
- **Running tests**: `pytest` is not in `.venv` by default; run the C2 suite directly with:
  ```bash
  uv run python -c "import app.test.test_c2_world as t; t.test_lattice_world_loads_site_yaml(); t.test_camera_fov_detects_inbound_threat(); t.test_drone_dispatch_intercept_and_rtb(); t.test_c2_fastapi_endpoints_and_static_assets(); print('ALL 4 C2 TESTS PASSED')"
  ```
