# Chapter 01: System Overview, Architecture Tour & Project Roadmap

_Project: `python-simulator` | Commit: `f76633b766bd` | Analyzed files: `190`_

## First-Principles System Architecture & Dual-Loop Mental Model

### Why This Simulator Exists
Building an autonomous counter-UAS interceptor requires solving two tightly coupled problems that normally fail if developed in isolation:
1. **Control & Guidance Loop (RL + Classical PID/PN)**: Given noisy estimates of target position/velocity and ego state, compute motor thrust and angular rates (`roll, pitch, yaw, throttle`) at `60-120 Hz` to intercept an evading 3D target under wind, drag, latency, and sensor noise.
2. **IR Vision Perception Loop (Motion + YOLO + Tracker + Stage 4 Identifier)**: Given raw 16-bit/8-bit thermal video frames at `10-30 Hz` where targets at `1.2-3.5 km` are only `3-15 px` across, detect, stabilize, track, and classify `quad` vs `bird` vs `large_uav` vs `decoy` without mid-flight label flicker.

### Dual-Loop Dataflow
```text
  [Isaac Sim / USD Meshes + Thermal Radiance]
                     |
                     v (synthetic IR clips + GT bboxes)
  +----------------------------------------------------------+
  | VISION PIPELINE (10-30 Hz)                               |
  |  Frame t -> ORB+RANSAC Homography -> 3-Frame Min-Diff    |
  |          -> YOLO11s IR Detector                          |
  |          -> Weighted Fusion + Wake Suppression           |
  |          -> Cascaded Hungarian Kalman Tracker + EMA      |
  |          -> Stage 4 TrackIdentifier (12 kinematic/IR     |
  |             features, 2-5 s evidence window)             |
  +----------------------------------------------------------+
                     | target LOS / track state
                     v
  +----------------------------------------------------------+
  | GUIDANCE, CONTROL & RL LOOP (60-120 Hz)                  |
  |  Observation + Domain Randomization -> SAC/PPO or PID+PN |
  |  -> 6-DOF Quadrotor Dynamics (drag, wind, motor lag)     |
  |  -> Dense Intercept Reward Shaping -> Action             |
  +----------------------------------------------------------+
```

### Cross-Project Design Principles You Can Reuse Anywhere
- **Config-as-Single-Source-of-Truth**: Hyperparameters (`VisionConfig`, environment configs, physics constants) live in typed dataclasses/configs, never scattered magic numbers.
- **Temporal Evidence Separation**: Never ask a single-frame detector to solve a multi-frame identity problem. Let frame detectors propose candidates; let temporal trackers and trajectory classifiers make high-stakes identity decisions.
- **Domain Randomization & Curriculum**: Train control policies across randomized mass, drag, wind, sensor latency, and target maneuvers; train vision across range buckets (`300-800m`, `800-1200m`, `1200-2000m`, `2000-3500m`) and weather/polarity inversion.


---

## Architectural Layers Summary (9 Layers, 1,220 Nodes, 3,249 Edges)

| Layer ID | Name | Nodes | Containers | Purpose |
| --- | --- | --- | --- | --- |
| `layer:vision-pipeline` | Vision Pipeline | 13 | 3 | IR-only 1024x1024 object detection, ego-motion blob extraction, fusion, Kalman tracking, Stage 4 track identification, and evaluation services. |
| `layer:datagen-synthetic` | Synthetic Datagen | 18 | 4 | Synthetic EO/IR Counter-UAS dataset generation pipeline, 10 km terrain/USD scene construction, thermal LWIR compositing, PTZ camera rigs, and flight profiles. |
| `layer:dynamics-physics` | Dynamics & Physics | 11 | 3 | Quadrotor airframe models, rotor mixing, aerodynamic drag, NumPy/PyTorch angle and acro flight physics engines, and Kalman state estimation. |
| `layer:rl-environments-rewards` | RL Environments & Rewards | 18 | 3 | Gymnasium and vectorized Isaac Lab quadrotor RL environments, adversarial threat/runner agents, perception stubs, and angle/acro reward shaping. |
| `layer:control-guidance` | Control & Guidance | 29 | 5 | Classical PID and LOS velocity controllers, gain tuning, BC/DAgger imitation learning, core PPO ActorCritic training, ONNX export, and FastAPI viewer backend. |
| `layer:web-ui` | Web Viewer UI | 23 | 4 | Buildless React/HTM and Three.js single-page web application for 3D flight trajectory inspection, force telemetry, and vision bounding-box evaluation. |
| `layer:training-workflows` | Training & Workflows | 21 | 4 | Isaac Lab angle/acro RL training entry points, distance-bucket curricula, CI runner profiles, artifact collectors, and NumPy/Torch parity scripts. |
| `layer:tests` | Test Suite | 39 | 4 | Unit, differential, and physics validation test suites covering quadrotor dynamics, rewards, controllers, RL trainers, synthetic datagen, and vision. |
| `layer:docs-config` | Docs, CI & Root Config | 18 | 4 | Repository manifests, GitHub Actions CI workflow, top-level documentation, future architecture roadmaps, captured diagnostic logs, and root metadata. |


---

## Architecture Guided Tour (10 Steps from Knowledge Graph)

### Step 1: Project Overview & Dual-Pipeline Architecture

Start here to see how python-simulator pairs custom quadcopter rigid-body physics and GPU-parallel Isaac Lab RL interception with an end-to-end synthetic EO/IR Counter-UAS vision stack and web viewer. README.md outlines the two-phase midcourse-to-terminal guidance flow, released checkpoints, dual Python environments (uv 3.12 vs. Isaac Lab 3.11), and quick-start commands.

Key components: `README.md` (README.md)

### Step 2: Quadcopter Rigid-Body Physics

Explore the foundational quadrotor airframe model and physics engine shared across NumPy and PyTorch simulators. drone.py defines quadrotor geometry and simulation state dataclasses, drone_params.py centralizes physical constants and angle/acro action bounds, and angle_style_methods.py implements rotor mixing, motor lag, aerodynamic drag, wind, and Euler integration.

Key components: `drone.py`, `drone_params.py`, `angle_style_methods.py`

### Step 3: PID Teacher & Closed-Form Tuning

See how classical flight control serves as both baseline and imitation teacher for RL policies. pid.py implements the cascaded position-attitude PID controller, tune_pid.py derives closed-form pole-placement gains per target distance without search, and two_phase.py pairs a midcourse PID or CarrotController with an RL policy at handoff.

Key components: `tune_pid.py`, `pid.py`, `two_phase.py`

### Step 4: RL Environments & Reward Shaping

Inspect the vectorized GPU simulation environment and reward contracts that shape interception behavior. base_drone_env_isaac.py ports the quadrotor environment to Isaac Lab DirectRLEnv with angle/acro modes and adversarial threats, while rewards.py and acro_reward_v4.py define curriculum-scaled progress, speed-profile, cross-track, and swept-hit rewards.

Key components: `base_drone_env_isaac.py`, `rewards.py`, `acro_reward_v4.py`

### Step 5: Isaac Lab PPO Training & Workflows

Follow the training loop from core policy optimization to GPU-scale curriculum runs and CI execution. train.py provides the shared ActorCritic network, GAE, and PPO loop; angle_rtl_train_isaac.py and acro_rtl_train_isaac.py add teacher distillation, distance buckets, and handoff staging; and workflow.py builds headless runner commands from CI profiles.

Key components: `acro_rtl_train_isaac.py`, `angle_rtl_train_isaac.py`, `train.py`, `workflow.py`

### Step 6: Synthetic EO/IR Datagen

Transition to the Counter-UAS perception stack, starting with synthetic thermal and electro-optical dataset generation. config.py pins sensor tiers, range buckets, and resolution contracts; rig.py implements dual-pass EO/IR camera optics, frustum spawning, and PTZ gimbal tracking; and generate.py orchestrates stratified clip generation into MP4, NPZ, and YOLO outputs.

Key components: `config.py`, `rig.py`, `generate.py`

### Step 7: IR Temporal YOLO Dataset & Detector

Learn how raw synthetic IR clips are prepared for 1024x1024 object detection. vision/config.py defines 3-channel temporal frame encoding and polarity inversion, dataset.py exports range-filtered YOLO splits, train_yolo.py enforces IR-safe augmentations with MLflow logging, and detector.py wraps Ultralytics YOLO with a temporal ring buffer.

Key components: `config.py`, `dataset.py`, `train_yolo.py`, `detector.py`

### Step 8: Motion Fusion, Kalman Tracker & Stage 4 Track ID

Trace the multi-stage inference pipeline that turns single-frame detections into stabilized drone-vs-bird track classifications. motion.py extracts ego-motion-compensated IR blobs, fusion.py merges YOLO predictions with motion while suppressing wakes, tracker.py associates objects via Kalman/IoU tracking with class hysteresis, identifier.py classifies 2-5 s tracks, and pipeline.py orchestrates all stages.

Key components: `motion.py`, `fusion.py`, `tracker.py`, `identifier.py`, `pipeline.py`

### Step 9: Bucket Evaluation & BBox Overlay

See how vision models and motion baselines are benchmarked and rendered for visual inspection. eval_buckets.py scores clips across distance buckets with >=75% frame-hit pass gating and confusion matrices, clip_service.py manages clip discovery and background datagen/eval jobs, and bbox_drawer.py computes IoU metrics and renders annotated MP4 overlays.

Key components: `eval_buckets.py`, `clip_service.py`, `bbox_drawer.py`

### Step 10: FastAPI Server & Web Viewer UI

Finish at the interactive browser workspace uniting both flight guidance and vision evaluation. serve_run.py exposes FastAPI endpoints for NumPy policy rollouts and vision clip/eval jobs, App.js manages the buildless React/HTM shell across Home, Angle, Acro, and Vision tabs, VisionTab.js provides clip browsing and bbox playback, and VisionEvalPanel.js launches and polls batch vision evaluations.

Key components: `serve_run.py`, `App.js`, `VisionTab.js`, `VisionEvalPanel.js`

---

## Core Project & Future Architecture Docs

### Source Doc: `README.md`

# python-simulator: quadcopter interception with RL

## Update

- The acro policy now flies the full 1000-1500 m leg in one pass: 0.966 hit rate, 35.1 s (PID 85s , LoS 45s) 37.1 m/s avg on hit, and `--buckets` now trains 100-200 / 500-800 / 1000-1500 m slices with a distance-scaled reward clock.
- Reference notes live in `app/<folder>/docs.md` and `logs_guide.md`.

- starting to teach the drones on not relaying on 2-phase but rather fly from 0 → target.
- angle has 2 version: 1 for interceptor based on LoS chasing him , 1 w/o (evader & non_evader)

- updates that were applied on acro : new reward functions (v3 & v4) adding penalty for non-optimal path and not using enough speed.

A quadcopter has to **hit a target**: get within 1 m of it. The drone flies on custom rigid-body physics, a
classical PID controller acts as both teacher and baseline, and PPO policies are trained on thousands of drones in
parallel in **NVIDIA Isaac Lab**.

The deployed system is **two-phase**:

1. a controller flies the long midcourse leg at cruise speed;
2. at the **handoff point**, a learned policy takes over for the terminal phase: braking, aiming, hitting, and turning
   around if it missed.

```
spawn ──── PID / carrot cruise (≤ 18 m/s) ────► handoff (3-50 m out) ── RL policy ──► hit (< 0.25 m)
```

## Highlights

- **Own physics engine** (`app/dynamics`): rotor thrust and torque, mixer inversion, motor lag, drag, wind,
  gyroscopic coupling. A numpy reference implementation plus a batched torch mirror, diff-tested to 1e-9.
- **Closed-form PID tuning**: pole placement per target distance, with no search.
- **Imitation pipeline**: PID demonstrations -> behaviour cloning -> DAgger.
- **RTL trainer**: PPO with a decaying PID-teacher distillation loss, an eval-driven teacher guard, phased unfreezing
  and a realistic controller->policy handoff stage. Runs on 8192 envs on one GPU.
- **Acro trainer**: a single-pass policy for 250-1500 m legs, thrust + body-rate actions, rewards v1-v4 on a shared
  per-step scaling contract.
- **Web viewer** to fly any checkpoint (two-phase, plus an acro eval tab) and inspect the 3D trajectory, plus **MLflow** for
  every run.

## Results (released models in `stable_models/`)

| Model                           | Task                                                                                                        | Eval hit rate |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------- | ------------- |
| `handoff_v3_150_250_30_50_18ms` | Two-phase: 150-250 m spawn (can be any dist 150-250 is base), handoff at 3-50 m, up to 18 m/s, `height` obs | **0.95**      |
| `handoff_v5_3_50m_18`           | Handoff stage at 3-50 m, up to 18 m/s (no long leg)                                                         | 0.91          |
| `acro_1000_1500_40ms`           | Acro: one pass over 1000-1500 m, no handoff, 1 m hit radius, no tilt cap, `height` obs                      | **0.966**     |
| `acro_1000_1500_40ms_unstable`  | Same stage after the 25-chunk constant-LR fine-tune; kept to document the failure (peaks 0.960, ends 0.758) | 0.960         |
| `angle_1000_1500_non_evader`    | Angle: one pass over 1000-1500m , no handoff , 1m hit radius , 85 deg tilt cap , `heigth` obs               | 0.95          |
| `angle_600_40ms_non_evader`     | Handoff 60-160 m from a 400-600 m spawn, up to 40 m/s, no threats                                           | 0.964         |
| `anlge_evader_600_40ms`         | Handoff 100-250 m from a 600-800 m spawn, up to 45 m/s, 1 active threat of 5                                | 0.846         |
| `3_10m_v2_res01`                | Earlier PID-residual policy, 3-10 m from rest                                                               | grade 0.92    |
| `3_30m_v1_res01`                | Earlier PID-residual policy, 3-30 m from rest                                                               | grade 0.85    |

Hit rates are the trainer's deterministic in-Isaac evaluation on fresh random targets (`BEST.json`); grades are the
older composite score (`SOLID.json`). The two acro rows are the v4 speed run: 35.1 s and 37.1 m/s mean over the leg,
against a 52.1 m/s airframe limit; the `_unstable` copy is the failed fine-tune, not a candidate to deploy. The angle
rows use `height` obs and the rc reward in the two-phase setup. The `3_10m` / `3_30m` folders predate
`run_config.json` and ship without it.

## Repository layout

```
app/
  dynamics/          physics engine (numpy oracle + torch mirror), angle + acro plants
  environmental/     numpy Gymnasium env + Isaac Lab env, threats, perception
  control/           PID, gain tuning, demos / BC / DAgger, two-phase agent, LOS guidance
  reward_functions/  angle qv2 / rc, acro v1-v4, shared per-leg contract
  guidance/          ActorCritic + PPO, replay/recording, web viewer, plots
  training/          angle_rtl_train_isaac.py, acro_rtl_train_isaac.py + eval tools
  navigation/        Kalman estimator (standalone)
  test/              physics, reward, LOS, threat and checkpoint tests
guide/               the intuition guide, 7 chapters read as a book
stable_models/       released checkpoints (best.pt, .onnx, metrics, plots)
scripts/             numpy <-> torch/Isaac parity tests
future/              roadmap notes
logs_guide.md        how to read the trainer's console line
deprecated/          retired trainers, rewards and migration scripts
```

Every `app/<folder>/docs.md` explains that folder's design, gotchas and history. Start with [`app/docs.md`](app/docs.md).
The trainer's full guide is [`app/training/rtl-handoff.md`](app/training/rtl-handoff.md).

## Requirements

The project uses **two Python environments**:

| Environment          | Python | Used for                                                                                           |
| -------------------- | ------ | -------------------------------------------------------------------------------------------------- |
| **uv env** (`.venv`) | 3.12   | Web viewer, replay/recording, BC, tests, plots. No Isaac needed.                                   |
| **Isaac Lab venv**   | 3.11   | Anything that simulates in Isaac: demo collection, DAgger, training, the MLflow UI for Isaac runs. |

- **uv env:** install [uv](https://docs.astral.sh/uv/), then run `uv sync` in the repo root. PyTorch comes from the
  CUDA 13.0 index configured in `pyproject.toml`.
- **Isaac Lab:** Isaac Sim + Isaac Lab (developed on Isaac Lab 2.3.2, Windows, RTX GPU). Install `mlflow` into that
  venv too. Call the venv's `python.exe` directly; `isaaclab.bat -p` can pick the wrong interpreter.

The commands below write that interpreter as `<isaac-python>`. On the development machine it's
`E:\Isaac\env_isaaclab\Scripts\python.exe`, or `/mnt/e/Isaac/env_isaaclab/Scripts/python.exe` from WSL.

**Always run commands from the repository root.** Modules import as `app.*`.

## Quick start (no Isaac needed)

```bash
uv sync
uv run python -c "from app.test.test_config import test; test()"     # physics sanity: 7/7 checks
uv run uvicorn app.guidance.serve_run:app --port 8000                  # web viewer
```

Open **http://localhost:8000**.

## Web viewer

The viewer flies a checkpoint **deterministically in the numpy simulator**, with no Isaac needed. Start it with
`uv run uvicorn app.guidance.serve_run:app --port 8000`. The server lists every `.pt` under `runs/` and
`app/control/`, with `best.pt` first. To make a released model selectable, copy its **whole folder** so its
`run_config.json` comes along:

```bash
mkdir -p runs && cp -r stable_models/handoff_v3_150_250_30_50_18ms runs/
```

| Tab           | What it does                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Two-phase** | The PID / carrot cruise flies to the switch distance, then the checkpoint takes over. Pick a listed checkpoint, or **Upload .pt** (an upload has no `run_config.json`, so it is treated as a `full`-mode model). Set the target distance, switch distance, cruise speed (use the run's `--max-speed`) and handoff speed. **Run & play in 3D** gives an interactive replay (orbit, zoom, scrub, follow); **Run test batch** gives the hit rate over N random scenarios.                                                        |
| **Acro eval** | Scores an acro checkpoint the way the trainer's eval does (clean start from rest, deterministic, first episode, per-distance budget) in the numpy plant: hit / out of bounds / tilt / hover / timeout, per scenario and per distance. **Fly one episode & play in 3D** gives the same interactive replay as the two-phase tab. Start "as trained" launches the drone with the run's spawn speed (what the trainer's eval does), "from rest" starts at rest. Use it to check that the viewer plant agrees with the Isaac eval. |

Keep the switch distance inside the range the model was trained on (3-50 m for the released handoff models). The observation
mode (`full`/`height`) is read from the `run_config.json` next to the checkpoint. Without one, a `height` model would
be replayed with the wrong inputs. Videos and summaries
are written to `recordings/`. The viewer is a local dev tool: it has no authentication, and each request blocks until
the episode is done.

The same functionality is available from the command line:

```bash
uv run python -m app.guidance.record_run stable_models/handoff_v3_150_250_30_50_18ms/best.pt \
    --two-phase --distance 200 --switch-dist 30 --cruise-speed 18 --evaluate --n-scenarios 50
uv run python -m app.guidance.record_run runs/<acro run>/best.pt --acro --n-scenarios 75 --distance-low 3 --distance-high 5
```

## MLflow

Isaac training runs log to `mlflow_isaac.db` in the repo root. Open the UI with the **Isaac venv's** mlflow: the db
schema matches that mlflow version.

```bash
<isaac-python> -m mlflow ui --backend-store-uri sqlite:///mlflow_isaac.db
```

Then open **http://localhost:5000**. Older numpy-side runs (deprecated trainers) are in `mlflow.db`; open it with
`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Training pipeline

Steps 1-3 build the warm-start policy. Step 4 is the real training. Pretrained outputs of steps 1-3 are already
committed (`app/control/pretrained_bc.pt`, `pretrained_bc_dagger.pt`), so you can start at step 4.

```bash
# 1. PID demonstrations (Isaac, batched)
<isaac-python> -u app/control/collect_demo_isaac.py --headless --num_envs 4096 \
    --n_target_rows 2000000 --distance-low 3 --distance-high 10 \
    --save-path app/control/demonstrations_isaac.npz

# 2. Behaviour cloning (uv env)
uv run python -m app.control.pretrain_bc --demo-path app/control/demonstrations_isaac.npz \
    --out-path app/control/pretrained_bc.pt

# 3. DAgger refinement (Isaac)
<isaac-python> -u app/control/dagger_isaac.py --headless --num_envs 4096 --n_rounds 5 \
    --rows_per_round 500000 --distance-low 3 --distance-high 10 \
    --checkpoint-path app/control/pretrained_bc.pt \
    --demo-path app/control/demonstrations_isaac.npz \
    --out-path app/control/pretrained_bc_dagger.pt

# 4. RTL training with the handoff stage (Isaac)
<isaac-python> -u app/training/angle_rtl_train_isaac.py --headless \
    --num_envs 8192 --handoff --max-speed 18 \
    --distance-low 3 --distance-high 50 \
    --spawn-dist-low 150 --spawn-dist-high 250 \
    --obs-position-mode height \
    --bc-checkpoint stable_models/handoff_v3_150_250_30_50_18ms/best.pt \
    --distill-start 0.25 --distill-end 0.05 --init-std 0.1 --warmup-chunks 8 \
    --checkpoint-dir runs/<new_run_name>
```

Outputs go to `runs/<new_run_name>/`: `best.pt`, `latest_full.pt` (the full training state; there is no `--resume`
flag), `model_*.pt/.onnx`, `metrics.csv`, `run_config.json`, plots. Runs also log to MLflow. `runs/` is never
committed. Copy a good run into `stable_models/` to release it.

**Sizing a run.** One PPO update ("chunk") uses `256 x num_envs` samples, and `--total_timesteps` (default 128M) counts
samples across all envs. At 8192 envs that is about 61 updates. Chunk-based settings (warmup, eval cadence, teacher
decay) don't scale with `num_envs`, so double `--total_timesteps` when you double `num_envs` to keep the same number of
updates.

Run `--help` on any script for every flag. The trainer's flags and logs are explained in
[`app/training/rtl-handoff.md`](app/training/rtl-handoff.md).

### Acro runs (single pass, no handoff)

The acro policy flies the whole leg itself: no cruise controller, no switch distance. The stages lengthen the leg:
250-500 m (s1, s2), 500-1000 m (s3), 1000-1500 m (s4). The exact commands are in `commands.txt`; the reward versions
(`--reward v1` to `v4`) and the flags are in [`app/training/docs.md`](app/training/docs.md), and every console field is
explained in [`logs_guide.md`](logs_guide.md). The v4 run hit 0.966 at 35.1 s with a 37.1 m/s mean, 1.0 m/s faster
than the tuned reward-v3 run. It converges at a ~38 m/s cruise with thrust saturation at only 5-7%, so the ceiling is
the reward (a hit pays the same at any pass speed), not the plant. A 25-chunk constant-LR fine-tune made it slower,
which confirms it: the next lever is a terminal `v_hit` term, not more training. Add `--buckets` to train on the
100-200 / 500-800 / 1000-1500 m distribution with a distance-scaled time clock; the eval stays on
`--distance-low/high` and logs a per-bucket split (`eval_hit_d0..d2`).

## Tests

```bash
uv run python -c "from app.test.test_config import test; test()"   # physics/config validation
uv run pytest app/test --ignore=app/test/test_config.py              # reward / LOS / threat / checkpoint unit tests
uv run python scripts/isaac_lab/diff_test_physics.py                 # torch physics == numpy oracle
uv run python scripts/isaac_lab/diff_test_pid.py                     # torch PID == numpy PID
<isaac-python> -u scripts/isaac_lab/diff_test_trajectory.py --headless --num_steps 100   # PhysX vs oracle
```

## Known limitations

- The policy observes the **exact** target position. A noisy server-feed / camera estimator is planned
  (`app/environmental/perception.py` is the starting point, `app/navigation` the estimator).
- The handoff rewards are path-independent, so handoff policies may climb before approaching
  (`app/reward_functions/docs.md`). The acro v4 reward adds an explicit path term.
- The acro policy cruises at ~38 m/s, below the 52.1 m/s airframe limit: nothing in v4 pays for the pass speed
  (`app/reward_functions/docs.md`).
- Wind and mass randomisation exist but are disabled.

### Source Doc: `app/docs.md`

# app

The project package. Each folder has its own `docs.md` with purpose, files, core design and gotchas.

| Folder | Role |
|---|---|
| `dynamics/` | Physics engine: airframe parameters (`drone_params.py`), true state, numpy integrators (angle and acro style) and their batched torch mirrors. |
| `environmental/` | RL environments: numpy Gymnasium env (replay/eval), Isaac Lab env (training, angle and acro gym ids), chasing-drone model. |
| `control/` | PID controller, closed-form gain tuning, demonstrations / BC / DAgger, and the two-phase PID->RL agent. |
| `reward_functions/` | Rewards: `angle_reward_qv2`, `angle_reward_rc` (threats, zone hold), `acro_reward_v1`, and the shared termination geometry. |
| `guidance/` | Policy network and PPO core, checkpoint replay and recording, web viewer, plots, ONNX export. |
| `training/` | Trainers (`angle_rtl_train_isaac.py` for the angle drone, `acro_rtl_train_isaac.py` for the acro drone), evaluation pairs and diagnostics. |
| `navigation/` | Kalman state estimator (standalone, not yet wired into observations). |
| `test/` | Physics/config validation suite plus pytest unit tests for the rewards, threats and checkpoint loading. |

## Data flow

```
dynamics  <--  environmental (numpy + Isaac)  <--  reward_functions
                    |                    \
                    v                     v
              control (PID teacher)    guidance (ActorCritic, PPO)
                    \                     /
                     training (angle_rtl_train_isaac / acro_rtl_train_isaac) --> runs/<dir>/best.pt
                                                        |
                              guidance/record_run + serve_run (replay in the numpy env)
```

Two rules hold everywhere:
- Only `dynamics` changes the true state.
- The numpy implementations (`dynamics/angle_style_methods.py`, `control/pid.py`) are the reference. The torch / Isaac versions
  are diff-tested against them (`scripts/`).

### Source Doc: `future/plan.md`

## Revised design

**1. One Isaac env, two drones, two models.**
- **Bodies per env:** one `evader` and one `threat`, both with the full rotor model. One env class hosts them.
- **Per-drone state:** the env today has one `_acro` flag, one rate controller and one set of rotor state. I'd move that into a small per-drone object: style (angle or acro), rotor state, controller and perception.
- **Learner and driver:** `learner_role` picks which drone the trainer controls. The other drone gets its actions from a **driver** inside `_pre_physics_step`, the same place the threat drones are driven now.
- **Observation per role:** each role builds its own observation, so a frozen policy driver can compute its own inputs. The trainer only receives the learner's.

**2. Training stages.**
- **Stage 1:** each role trains against a dummy.
  - The evader trains against the LOS threat, as now.
  - The acro threat trains against a scripted evader. That dummy doesn't exist yet.
- **Stage 2:** each role trains against a weaker checkpoint of the other. The driver loads a frozen policy from a pool of older checkpoints.

**3. Perception: placeholders only, torch, no numpy.**
- **Interface:** `estimate(observer, observed) -> (pos, known, source)`.
- **Stub:** the placeholder returns the truth with `source = FOV`. Priority (FOV, then base, then prediction) is a documented slot, with no filter written.
- **No numpy twin:** the viewer therefore can't use a numpy env for these runs. Playback would come from tracks recorded out of Isaac. That's a later decision.

**4. Jam.**
- **Injection:** the env overwrites the target coordinates with something like `(0,0,0)` or a random far point, for a random span of time, in random envs.
- **Detector:** a plain rule in torch. If the target estimate jumps by more than a threshold in one step, the jam flag goes to 1.
- **Threshold:** the drone moves at most about 1 m per 60 Hz step, so anything above roughly 20 m can only be a jam.
- **Autonomous mode:** the target slot holds the last good value (placeholder for prediction), and the mode flag goes to 1.

**5. Allies.**
- **Entries:** each ally is `[x, y, z, alive, id]`, self-reported with the true position.
- **1v1:** capacity is 0 for now, so the section is zero-width and nothing changes.
- **Later:** raising the capacity just adds columns.

**6. Observation with fixed-capacity sections.**
```
angle: [23 base][2 timer][threat slot: pos3 + known1 + source][ally x A: 5 each][flags: link, jam, autonomous]
acro : [23 base, target = assigned evader's estimate][ally x A][flags]
```
This is the same one-time conversion as before, with the loader column map.

**7. Kill rule:** when a threat takes down its target, it disappears from the sim.

## Order of work
1. Perception stubs and the jam rule, in torch, with tests.
2. The layout conversion and the loader column map (it also fixes the timer-column mismatch).
3. Move per-drone state into the per-drone object; the existing angle behaviour must not change.
4. The driver interface: scripted LOS, scripted evader, frozen policy.
5. The acro threat role against the scripted evader.
6. Stage 2: the checkpoint pool.

### Source Doc: `future/roadmap.md`

# Pursuit–Evasion Roadmap

| | |
|---|---|
| **Status** | Draft v0.2, planning |
| **Created** | 2026-11-01 |
| **Scope** | Chaser and evader policy development, from the current baseline to multi-agent racing |
| **Owner** | Georgiy Dorogoy |

---

## 1. Objective

Deliver chaser and evader policies that both operate in the following regime:

| Parameter | Target |
|---|---|
| Engagement distance | ~300 m |
| Agent speed | 35 m/s |
| Disturbances | Wind, mass variation |
| Formats | 1v1 racing and many-vs-many |

## 2. Workstreams

### 2.1 Chaser

| ID | Item | Description |
|---|---|---|
| C1 | Slowing-down fix | Retrain with the evader as teacher, or fine-tune the current policy to remove the slowing behaviour. The choice depends on the root cause. |
| C2 | Speed curriculum | Train against the evader at 15 → 25 → 35 → 40 m/s (or the corresponding max speed). The evader is passed as the `7*k` observation block. At 40 m/s the evader starts moving only after the model takes over the flight. |
| C3 | Range expansion | Model-piloted distance of at least 250–400 m. Ideal: 500–750 m. |
| C4 | Randomization | Wind and mass. |

### 2.2 Evader

| ID | Item | Description |
|---|---|---|
| E1 | Speed curriculum | Train against the chaser at 15 → 25 → 35 → 40 m/s (or the corresponding max speed). The chaser starts moving only after the model takes over the flight. Chaser spawn distance: `U(33% of the model range, 99%)`. |
| E2 | Multi-chaser training | One evader vs N chasers. |
| E3 | Range expansion | Extend the operating range, in step with C3. |
| E4 | Randomization | Wind and mass. |

## 3. Phases

| Phase | Goal | Items | Exit criterion |
|---|---|---|---|
| **P0** | Chaser baseline repaired | C1 | Chaser holds speed through the pursuit. Metric and threshold to be defined. |
| **P1** | Low-speed co-development | C2 (15 → 25 m/s), E1 (15 → 25 m/s) | Both policies pass the success metric at 25 m/s. |
| **P2** | High-speed regime | C2 and E1 (35 → 40 m/s) | Both policies pass the success metric at 35 m/s. |
| **P3** | Range and disturbances | C3, C4, E3, E4 | Policies hold at 300 m or more with wind and mass randomization. |
| **P4** | Multi-agent | E2, then many-vs-many | Final dual goal met (section 1). |

Phase order is proposed and open to revision.

## 4. Dependencies

```
C1 ──> C2 ──> E1 ──> P2 ──> P3 ──> P4
                 └──> E2 ─────────────┘
```

The chaser needs a moving evader, and the evader needs a competent chaser. P1 is therefore a joint stage.

## 5. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Policy drift after unfreezing (seen in earlier PPO runs) | Regression between stages | Anchoring to a teacher; checkpoint gating between stages |
| Teacher invalid at long range | Bad distillation signal | Verify the teacher at each new range before distilling |
| Observation layout does not scale to N agents | Retraining from scratch | Fix `k` with padding and masks; decide before E2 |
| Curriculum co-adaptation (one side overfits to the other) | Brittle policies | Alternate freezes; evaluate against held-out opponents |
| 40 m/s not reachable with current drone parameters | Stage cannot be completed | Confirm the achievable max speed before P2 |

## 6. Open decisions

1. **C1 approach:** retrain with evader as teacher, or fine-tune. Requires a root-cause check first.
2. **Training order:** which side leads in P1, and whether training is joint or alternating.
3. **Multi-agent observation:** how `7*k` extends to N chasers and many-vs-many.
4. **Long-range teacher:** whether 500–750 m needs new PID/LOS gains.
5. **Wind model:** constant, gusts or turbulence, and whether the policy observes it.
6. **Mass range:** bounds, and whether the teacher is retuned for it.
7. **Success metrics:** per-stage definition, and the threshold to advance.

## 7. Change log

| Date | Change |
|---|---|
| 2026-11-01 | Initial roadmap created from planning notes |

### Source Doc: `future/mlops_pipeline.md`

# Future Plan: MLOps CI / CT / Video Archive CD Pipeline

Status: Planned (not yet implemented).

## Purpose

Automate code verification, guarded GPU dataset generation, and remote clip inspection across the two-machine setup (Mac development laptop + self-hosted Windows RTX 5060 Ti PC), while learning practical solo-developer MLOps without heavy infrastructure (no Docker, Kubernetes, Airflow, or DVC).

---

## Architecture Overview

```mermaid
flowchart TD
    PUSH["git push from Mac"] --> CI["CI: GitHub ubuntu-latest (~45s)\nRun all 276 pytest tests + test_config.py\nPrint exact failing test table to Job Summary"]
    CI -->|Fail| FIX["Inspect exact failing test & diff"]
    CI -->|Pass| READY["Branch verified"]

    DISPATCH["Manual Dispatch: ct_datagen.yml\n(total_clips=m, canary_clips=5)"] --> CANARY
    subgraph CT["CT: Self-Hosted Windows RTX 5060 Ti"]
        CANARY["Stage 1: Generate 5 canary clips"] --> GATE["Stage 2: validate_dataset.py\n- EO/IR pixel std & motion\n- in_crop_ratio >= 0.75\n- valid YOLO boxes & files"]
        GATE -->|Fail| STOP["Abort early + save validation_report.json"]
        GATE -->|Pass| CHUNKS["Stage 3: Resumable chunks 5 -> m/m\n(--start-idx / --resume)\nLog dataset_manifest.json to MLflow"]
    end

    CHUNKS --> DISK["Windows GPU Disk: datasets/<run_id>/"]
    DISK --> ARCHIVE["CD: FastAPI Video Archive\n127.0.0.1:8765 (read-only)"]
    ARCHIVE -->|"SSH -L 8765 or Tailscale\n(never raw router NAT)"| MAC["Mac Browser: 3-up player\nregular / EO / IR + filters + stats"]
```

---

## 1. CI — Full Test Suite with Clear Failure Reporting

- **Where it runs:** Free GitHub-hosted `ubuntu-latest` on every push (`main`, `dev`, `vision-sys`) and pull request. Never occupies the Windows GPU runner.
- **What it runs:** All 276+ tests in `app/test/` (currently runs in ~10.8 seconds locally) plus `app/test/test_config.py`.
- **Fast Linux install:** Override `torch` to the CPU wheel in CI so `uv` does not download the ~2.5 GB `pytorch-cu130` CUDA wheel on GitHub's CPU runner.
- **Readable failure output:** Run `pytest` with `-ra --tb=short --junitxml=pytest-report.xml`, then parse the XML in an `if: always()` step that writes a Markdown summary into `$GITHUB_STEP_SUMMARY` showing total passed/failed counts and the exact failing test IDs, file paths, and assertion errors at the top of the GitHub Actions page.
- **Prerequisite fixes before enabling CI:** Resolve the 4 tests currently failing on `vision-sys`:
  1. `app/test/test_assets.py::test_all_15_custom_jsons_exist_and_cover_all_four_classes` (stale after `.usd` migration in `assets_v2`).
  2. `app/test/test_assets.py::test_class_thermal_hierarchy_matches_spec` (stale hotspot count vs `CLASS_THERMAL_DEFAULTS["quad"]`).
  3. `app/test/test_threats_layout.py::test_chaser_is_a_drone_that_waits_then_closes_in`.
  4. `app/test/test_threats_layout.py::test_released_chaser_catches_an_idle_drone_through_the_env`.

**Planned files:**
- `.github/workflows/ci.yml`
- `app/test/test_mlops_gates.py`

---

## 2. CT — Datagen Canary Gate (`5` -> `m/m`) + Keep RL Training As-Is

### RL Training (`main.yml`)
- Kept **unchanged**. Existing `.github/workflows/main.yml`, `app/workflow/workflow.py`, and `app/workflow/collect_results.py` continue to dispatch `acro` / `angle` training on the Windows self-hosted runner as today.

### Synthetic Dataset Generation (`ct_datagen.yml`)
Runs on the `self-hosted` Windows RTX 5060 Ti PC via manual `workflow_dispatch` (`total_clips=m`, `canary_clips=5`, `chunk_size=50`, `run_name`):

1. **Stage 1 — 5-Clip Canary:** Generate clips `0..4` using `app/datagen/generate.py --backend isaac`.
2. **Stage 2 — Automated Data Quality Gate (`app/workflow/validate_dataset.py`):**
   - Verify every clip folder has `regular.mp4`, `eo.mp4`, `ir.mp4`, `labels.npz`, `metadata.json`, and `labels/frame_*.txt`.
   - Sample 3 frames from `eo.mp4` and `ir.mp4` and assert non-zero pixel variance (`std > min_std`, catches blank/white/gray renders) and frame-to-frame diff `> 0` (catches frozen camera/target).
   - Verify `in_crop_ratio >= 0.75` and valid finite `[0, 1]` YOLO bounding boxes.
   - Because 5 clips may not hit every class/range bucket randomly, sparse class/bucket coverage produces a warning during canary rather than a false failure.
   - Write `validation_report.json` (`pass_gate: true|false`) and abort immediately with exit code `1` if any clip fails.
3. **Stage 3 — Resumable Chunked Generation (`5` -> `m/m`):**
   - Add `--start-idx` and `--resume` flags to `app/datagen/generate.py` so completed clips are skipped automatically.
   - Generate remaining clips in chunks of `50` until `m/m` is reached. A Windows/Isaac crash at clip `320/500` resumes from `320` instead of restarting from `0`.
4. **Stage 4 — Dataset Lineage in MLflow:**
   - Run `validate_dataset.py` across the full `m/m` dataset, write `dataset_manifest.json` (git SHA, clip count, class/movement/bucket breakdown, pass rate), and log params, metrics, and the manifest to the existing `mlflow_isaac.db`.

**Planned files:**
- `app/workflow/validate_dataset.py`
- `app/workflow/datagen_pipeline.py`
- `.github/workflows/ct_datagen.yml`
- Small updates to `app/datagen/generate.py` (`--start-idx`, `--resume`, and `-movflags +faststart` in `_StreamVideoWriter` for instant browser seeking).

---

## 3. CD — Local Video Archive Web App over Port Forwarding

Instead of copying multi-gigabyte `.mp4` datasets to GitHub Actions (10 GB artifact cap) or syncing them to the Mac SSD, keep generated datasets on the Windows GPU PC where YOLO training runs, and browse them on demand through a lightweight web app.

- **Server (`app/workflow/video_archive.py`):** Read-only FastAPI + Uvicorn app (both are already installed in `.venv` via `mlflow`) serving an embedded single-page HTML/JS viewer with zero frontend build step.
- **Safe streaming & seeking:** Serve `.mp4` files using Starlette `FileResponse` (native HTTP `206 Partial Content` byte-range requests) with strict path-traversal protection confined to `--root <datasets_dir>`. Combined with `-movflags +faststart`, videos start and scrub immediately over the network.
- **Security rule (critical):** Never expose the server via public home-router NAT port forwarding (`0.0.0.0` on a public IP). Bind strictly to localhost (`--host 127.0.0.1 --port 8765`) or a private Tailscale IP and access from Mac via:
  - **SSH local port forward:** `ssh -N -L 8765:127.0.0.1:8765 <win-user>@<win-host>` -> open `http://localhost:8765`
  - **Or Tailscale:** bind to the Windows Tailscale IP -> open `http://<win-tailscale-ip>:8765`
- **Archive UI features:**
  - Dataset run picker showing clip counts and `PASS` / `FAIL` status from `validation_report.json`.
  - Filter clips by `class_name` (`quad` / `bird`), `movement_type` (`linear` / `log` / `x2` / `sin` / `inverse`), range bucket, or `FAIL only`.
  - Synchronized 3-up playback (`regular.mp4` | `eo.mp4` | `ir.mp4`) with play/pause-all, playback speed (`0.25x` / `0.5x` / `1x`), and a metadata card (`in_crop_ratio`, range, focal length, movement profile, validation flags).

**Planned files:**
- `app/workflow/video_archive.py`
- `app/test/test_video_archive.py`

---

## Suggested Implementation Order (When Ready)

1. **Phase 1 (~1.5 h):** Fix the 4 failing tests -> add `.github/workflows/ci.yml` -> build `app/workflow/validate_dataset.py` + `app/test/test_mlops_gates.py`.
2. **Phase 2 (~1.5 h):** Add `--start-idx`, `--resume`, and `+faststart` to `app/datagen/generate.py` -> build `app/workflow/datagen_pipeline.py` + `.github/workflows/ct_datagen.yml`.
3. **Phase 3 (~1.0 h):** Build `app/workflow/video_archive.py` + `app/test/test_video_archive.py` and verify 3-up playback from Mac over SSH tunnel / Tailscale.

---

## Layer Catalog: Docs, CI & Root Config (`layer:docs-config`)

Repository manifests, GitHub Actions CI workflow, top-level documentation, future architecture roadmaps, captured diagnostic logs, and root metadata.

### Feature Containers

- **Project Packaging & CI Config**: `pyproject.toml` (pyproject.toml), `.python-version`, `main.yml` (.github/workflows/main.yml), `settings.local.json` (.claude/settings.local.json), `.DS_Store`, `.DS_Store`
- **Project & App Documentation**: `README.md` (README.md), `__init__.py`, `docs.md` (app/docs.md), `commands.txt` (commands.txt), `logs_guide.md` (logs_guide.md)
- **Future Architecture & Roadmaps**: `mlops_pipeline.md` (future/mlops_pipeline.md), `plan.md` (future/plan.md), `roadmap.md` (future/roadmap.md)
- **Captured Run Logs & Scratch**: `err.tx`, `err.txt` (err.txt), `logserr.txt` (logserr.txt), `cmd.txt` (tmp/cmd.txt)

### Files in `layer:docs-config` (18 files)

#### `.DS_Store`

- **Complexity**: `simple` | **Tags**: metadata, macos, filesystem
- **Summary**: macOS Finder directory metadata file at the repository root, skipped as binary during structural extraction.
- **Lesson Overview**: macOS Finder directory metadata file at the repository root, skipped as binary during structural extraction.

#### `.claude/settings.local.json`

- **Contained Symbols**:
  - `settings.local.json` (`config`): Local Claude Code permission configuration allowing inline Python execution via bash.
- **Lesson Overview**: Local Claude Code permission configuration allowing inline Python execution via bash.

#### `.github/workflows/main.yml`

- **Contained Symbols**:
  - `main.yml` (`pipeline`): GitHub Actions CI/CD workflow running on a self-hosted GPU runner to sync code, execute acro/angle drone training simulations via app/workflow/workflow.py, collect run outputs, and upload artifacts.
  - `Sync code to Windows project folder` (`step` [L42-L48]): Synchronizes the checked-out repository to the local Windows workspace path via rsync while preserving existing runs/, stable_models/, and .git directories.
  - `Run simulation` (`step` [L51-L54]): Invokes app/workflow/workflow.py in the synced workspace with the selected training profile (acro or angle) and optional custom command override.
  - `Collect training results` (`step` [L57-L60]): Resolves the latest run directory via workflow.py --print-run-dir and aggregates outputs using app/workflow/collect_results.py before artifact upload.
- **Lesson Overview**: GitHub Actions CI/CD workflow running on a self-hosted GPU runner to sync code, execute acro/angle drone training simulations via app/workflow/workflow.py, collect run outputs, and upload artifacts.

#### `.python-version`

- **Complexity**: `simple` | **Tags**: configuration, python-version, toolchain
- **Summary**: Pins the project Python interpreter version to 3.12 for uv and pyenv environments.
- **Outgoing Dependencies**: configures -> `__init__.py`
- **Lesson Overview**: Pins the project Python interpreter version to 3.12 for uv and pyenv environments.

#### `README.md`

- **Contained Symbols**:
  - `README.md` (`document`): Primary project documentation covering two-phase and acro quadcopter interception RL architecture, released model benchmarks, repository layout, dual-environment setup, web viewer, MLflow, and training commands.
- **Lesson Overview**: Entry guide for python-simulator outlining the two-phase and single-pass quadcopter interception architectures, released checkpoints, dual Python environments, and core test/training commands.
- **Detailed Line-by-Line Lesson**:
  - **Two-Phase Guidance & Core Highlights (L1-L39)**: Introduces the 1 m target interception task and the two-phase deployment flow: a PID/carrot midcourse controller cruises to a handoff distance (3-50 m), where an RL policy takes over for terminal braking, aiming, and recovery. Highlights the shared NumPy/PyTorch physics engine, closed-form PID tuning, DAgger imitation, GPU-parallel Isaac Lab PPO trainers, and the web viewer.
  - **Released Checkpoints & Benchmark Results (L40-L59)**: Tabulates released checkpoints in stable_models/ across two-phase handoff, single-pass acro (1000-1500 m at 0.966 hit rate), and angle evader/non-evader tasks. Notes that hit rates come from deterministic in-Isaac evaluations (BEST.json) and explains how observation modes (full vs. height) are tied to run_config.json.
  - **Repository Layout & Dual Python Environments (L60-L111)**: Maps the app/ modules (dynamics, environmental, control, reward_functions, guidance, training, navigation, test) and distinguishes the two required environments: a Python 3.12 uv venv for local tests, BC, and the viewer, and a Python 3.11 Isaac Lab venv for GPU simulation and training.
  - **Web Viewer, MLflow & Training Pipeline (L112-L210)**: Documents launching the deterministic NumPy web viewer (Two-phase and Acro eval tabs), inspecting Isaac runs in MLflow (mlflow_isaac.db), running the 4-stage imitation-to-RTL pipeline, and configuring single-pass acro stages with rewards v1-v4 and --buckets.
  - **Verification Tests & Known Limitations (L211-L229)**: Lists physics sanity checks, pytest unit suites, and NumPy-vs-Torch/PhysX differential tests, followed by current limitations including exact target observations, path-independent handoff rewards, sub-limit acro cruise speeds, and disabled wind/mass randomization.

#### `app/.DS_Store`

- **Complexity**: `simple` | **Tags**: metadata, macos, filesystem
- **Summary**: macOS Finder directory metadata file inside the app package, skipped as binary during structural extraction.
- **Lesson Overview**: macOS Finder directory metadata file inside the app package, skipped as binary during structural extraction.

#### `app/__init__.py`

- **Complexity**: `simple` | **Tags**: entry-point, package-marker, python
- **Summary**: Empty package marker establishing app as the root Python package for the simulator and RL suite.
- **Used By**: `.python-version` (configures); `docs.md` (app/docs.md) (documents)
- **Lesson Overview**: Empty package marker establishing app as the root Python package for the simulator and RL suite.

#### `app/docs.md`

- **Contained Symbols**:
  - `docs.md` (`document`): Top-level architecture overview of the app package, summarizing its eight subpackages and the simulation-to-training data flow.
- **Lesson Overview**: Top-level architecture overview of the app package, summarizing its eight subpackages and the simulation-to-training data flow.

#### `commands.txt`

- **Contained Symbols**:
  - `commands.txt` (`document`): Developer command cheat sheet listing CLI invocations for launching the web viewer, MLflow UI, GitHub Actions workflows, Isaac Sim datagen, and YOLO vision training and tests.
- **Lesson Overview**: Developer command cheat sheet listing CLI invocations for launching the web viewer, MLflow UI, GitHub Actions workflows, Isaac Sim datagen, and YOLO vision training and tests.

#### `err.tx`

- **Complexity**: `complex` | **Tags**: error-log, isaac-sim, datagen, debugging
- **Summary**: Captured Isaac Sim Kit startup log and Python traceback showing a replicator annotator attachment TypeError in the synthetic data generation pipeline.
- **Outgoing Dependencies**: related -> `generate.py`; related -> `rig.py`
- **Lesson Overview**: Captured Isaac Sim Kit startup log and Python traceback showing a replicator annotator attachment TypeError in the synthetic data generation pipeline.

#### `err.txt`

- **Contained Symbols**:
  - `err.txt` (`document`): Captured Windows Isaac Sim crash and error log from running app.datagen.generate, recording an h5py DLL load failure during isaaclab_tasks startup and a ValueError in sample_clip_spec.
- **Lesson Overview**: Captured Windows Isaac Sim crash and error log from running app.datagen.generate, recording an h5py DLL load failure during isaaclab_tasks startup and a ValueError in sample_clip_spec.

#### `future/mlops_pipeline.md`

- **Contained Symbols**:
  - `mlops_pipeline.md` (`document`): Planned MLOps architecture defining GitHub Actions CI testing, canary-gated resumable synthetic dataset generation (CT) on a self-hosted GPU runner, and a localhost FastAPI video archive viewer (CD). Covers prerequisite test fixes, MLflow lineage tracking, and secure SSH/Tailscale access.
- **Lesson Overview**: Planned MLOps architecture defining GitHub Actions CI testing, canary-gated resumable synthetic dataset generation (CT) on a self-hosted GPU runner, and a localhost FastAPI video archive viewer (CD). Covers prerequisite test fixes, MLflow lineage tracking, and secure SSH/Tailscale access.

#### `future/plan.md`

- **Contained Symbols**:
  - `plan.md` (`document`): Revised two-drone Isaac environment design introducing per-drone state objects, role-based learner/driver control, torch perception stubs, jam detection, and fixed-capacity observation layouts. Outlines a six-step implementation order from perception and jam stubs through checkpoint-pool self-play.
- **Lesson Overview**: Revised two-drone Isaac environment design introducing per-drone state objects, role-based learner/driver control, torch perception stubs, jam detection, and fixed-capacity observation layouts. Outlines a six-step implementation order from perception and jam stubs through checkpoint-pool self-play.

#### `future/roadmap.md`

- **Contained Symbols**:
  - `roadmap.md` (`document`): Draft pursuit-evasion roadmap targeting 300 m, 35 m/s chaser and evader policies across 1v1 and many-vs-many engagements with wind and mass randomization. Organizes chaser (C1-C4) and evader (E1-E4) workstreams into five phases (P0-P4) with dependencies, risks, and open decisions.
- **Lesson Overview**: Draft pursuit-evasion roadmap targeting 300 m, 35 m/s chaser and evader policies across 1v1 and many-vs-many engagements with wind and mass randomization. Organizes chaser (C1-C4) and evader (E1-E4) workstreams into five phases (P0-P4) with dependencies, risks, and open decisions.

#### `logs_guide.md`

- **Contained Symbols**:
  - `logs_guide.md` (`document`): Reference guide explaining acro reward v3/v4 console progress lines, eval chunk summaries, metrics.csv columns, failure diagnostics, and tuning levers for high-speed interception runs.
- **Lesson Overview**: Reference guide explaining acro reward v3/v4 console progress lines, eval chunk summaries, metrics.csv columns, failure diagnostics, and tuning levers for high-speed interception runs.

#### `logserr.txt`

- **Contained Symbols**:
  - `logserr.txt` (`document`): Captured Windows Isaac Sim benchmark run log for app.datagen.generate showing an h5py DLL import error in isaaclab_tasks alongside IsaacReplicatorBackend synthetic data performance warnings.
- **Lesson Overview**: Captured Windows Isaac Sim benchmark run log for app.datagen.generate showing an h5py DLL import error in isaaclab_tasks alongside IsaacReplicatorBackend synthetic data performance warnings.

#### `pyproject.toml`

- **Contained Symbols**:
  - `pyproject.toml` (`config`): Python project manifest defining package metadata, Python >=3.12 runtime dependencies (PyTorch, Gymnasium, MLflow, ONNX, OpenCV, Ultralytics), and the PyTorch CUDA 13.0 uv package index.
- **Lesson Overview**: Python project manifest defining package metadata, Python >=3.12 runtime dependencies (PyTorch, Gymnasium, MLflow, ONNX, OpenCV, Ultralytics), and the PyTorch CUDA 13.0 uv package index.

#### `tmp/cmd.txt`

- **Contained Symbols**:
  - `cmd.txt` (`document`): Saved CLI training command for angle_rtl_train_isaac.py configuring a 1000-1500 m distance run with rc reward, height observation mode, policy distillation, and threat evasion flags.
- **Lesson Overview**: Saved CLI training command for angle_rtl_train_isaac.py configuring a 1000-1500 m distance run with rc reward, height observation mode, policy distillation, and threat evasion flags.