# Autonomous Counter-UAS Suite

End-to-end counter-drone stack: custom rigid-body quadcopter physics, dual-tier EO/IR vision detection & track identification, PPO interception policies trained in NVIDIA Isaac Lab, and Anduril's Lattice-style 3D C2 map.

![Lattice C2 3D Tactical Map](app/c2/demo.png)

```text
Dual-Tier Stereo Cameras (Up to 3.5km) ──► YOLO IR Detector ──► Track Identifier ──► Lattice 3D C2 ──► RL Interceptor (ONNX/.pt)
```

---

## The 3 Models (How & Why)

1. **IR Vision Detector** ([`app/vision/detector.py`](app/vision/detector.py), [`pipeline.py`](app/vision/pipeline.py))
   - **How:** 1024 px YOLO11s on a 3-channel temporal IR triplet (`[t-2dt, t-dt, t]`, `dt = 0.10 s`), fused with frame-diff motion detection and a Kalman tracker.
   - **Why:** At 1–3.5 km a drone is only a few bright pixels; stacking 3 temporal frames lets YOLO learn motion + appearance together without train/serve skew, while motion fusion and Kalman coasting recover missed single-frame detections.

2. **Track Identifier** ([`app/vision/identifier.py`](app/vision/identifier.py))
   - **How:** Observes each tracked target over a rolling 2–5 s window, extracts 12 polarity-safe kinematic, thermal, flock, and YOLO-vote features, and classifies `quad` vs `bird` via L2-regularized logistic regression.
   - **Why:** Single-frame shape cannot separate small drones from birds at 1.2–3.5 km; multi-second flight behavior (straightness, vertical bobbing, wing-flap aspect-ratio jitter, flocking, thermal contrast) distinguishes them reliably.

3. **RL Guidance & Interception** ([`app/guidance/`](app/guidance/docs.md), [`app/training/`](app/training/docs.md), `stable_models/`)
   - **How:** PPO Actor-Critic (`64×4` Tanh MLP, `.pt` + `.onnx`) trained on 8,192 parallel Isaac Lab envs over custom rotor/drag/torque physics. Two flight modes: **Acro** (single-pass full leg, thrust + body rates, in future interceptor variant) and **Angle** (single-pass full leg,PID based,in future evader variant).
   - **Why:** Classical PID/LoS takes 45–85 s and struggles with aggressive terminal braking or evasive targets; PPO warm-started from PID demos (BC + DAgger + decaying distillation) cuts 1000–1500 m intercept time to **35.1 s** at **37.1 m/s**.

---

## Released Guidance Checkpoints (`stable_models/`)

| Model | Mode & Task | Eval Hit Rate |
|---|---|---|
| `acro_1000_1500_40ms` | Acro: single-pass 1000–1500 m, 1 m hit radius, `height` obs (35.1 s avg) | **96.6%** |
| `angle_600_40ms_non_evader` | Angle: 400–600 m spawn, 60–160 m handoff, up to 40 m/s | **96.4%** |
| `angle_1000_1500_non_evader` | Angle: single-pass 1000–1500 m, 85° tilt cap, `height` obs | **95.0%** |
| `handoff_v3_150_250_30_50_18ms` | Angle: 150–250 m spawn, 3–50 m handoff, up to 18 m/s | **95.0%** |
| `handoff_v5_3_50m_18` | Angle: terminal handoff stage (3–50 m), up to 18 m/s | **91.0%** |
| `anlge_evader_600_40ms` | Angle: 600–800 m spawn, 100–250 m handoff, 1 evading threat of 5 | **84.6%** |

---

## Quick Start

```bash
uv sync
uv run uvicorn app.guidance.serve_run:app --port 8000
```

Open **http://localhost:8000** for **Home**, **Lattice C2** (3D RTS map + 150 m stereo dual-tier cameras + POV pinning), **Drone Policy Viewer**, and **Vision Video Viewer**.

```bash
# CLI policy replay & eval
uv run python -m app.guidance.record_run stable_models/handoff_v3_150_250_30_50_18ms/best.pt --two-phase --distance 200 --switch-dist 30 --cruise-speed 18 --evaluate --n-scenarios 50

# Physics & C2 checks
uv run python -c "from app.test.test_config import test; test()"
uv run python -c "import app.test.test_c2_world as t; t.test_lattice_world_loads_site_yaml(); t.test_camera_fov_detects_inbound_threat(); t.test_drone_dispatch_intercept_and_rtb(); t.test_c2_fastapi_endpoints_and_static_assets(); print('OK')"
```

---

## Environments & Training

| Environment | Python | Used For |
|---|---|---|
| **`uv` (`.venv`)** | 3.12 | Web UI, Lattice C2, vision pipeline, replay/eval, BC, tests |
| **Isaac Lab (`<isaac-python>`)** | 3.11 | GPU RL training (8,192 envs), synthetic EO/IR datagen, DAgger, MLflow UI |

- **RL training & flags**: see [`app/training/rtl-handoff.md`](app/training/rtl-handoff.md), [`app/training/docs.md`](app/training/docs.md), and [`logs_guide.md`](logs_guide.md).
- **MLflow UI**: `<isaac-python> -m mlflow ui --backend-store-uri sqlite:///mlflow_isaac.db` (`http://localhost:5000`).

---

## Repository Layout

Start with [`app/docs.md`](app/docs.md); each module has its own `docs.md`:

```text
app/
  c2/                Lattice 3D C2 digital twin (site.yaml manifest, 20 Hz world, stereo cueing)
  vision/            IR YOLO11s detector, motion fusion, Kalman tracker, Stage-4 identifier
  datagen/           Isaac synthetic EO/IR dataset generator, thermal compositor, 2-tier rig
  dynamics/          Quadcopter physics (numpy oracle + batched torch mirror)
  control/           PID teacher, closed-form gain tuning, BC / DAgger, two-phase handoff
  guidance/          ActorCritic + PPO, replay/recording, FastAPI + React/Three.js web viewer
  training/          Isaac Lab Angle & Acro trainers + bucket/eval diagnostics
  reward_functions/  Angle (qv2/rc) and Acro (v1–v4) rewards + shared termination geometry
  environmental/     Numpy Gymnasium & Isaac Lab environments, threats
  navigation/        Standalone Kalman state estimator
  test/              Physics, reward, vision, and C2 tests
stable_models/       Released .pt / .onnx checkpoints, configs, and plots
scripts/             Numpy <-> torch / Isaac parity diff-tests
```

---

## Current Limitations
- RL guidance policies observe the **exact** target position (wiring `app/vision/` + `app/navigation/` closed-loop into policy obs is pending).
- Acro v4 cruises at ~38 m/s (below the 52.1 m/s airframe limit) because terminal reward does not yet pay for pass speed.
- Wind and mass randomization exist in physics but are disabled by default.
