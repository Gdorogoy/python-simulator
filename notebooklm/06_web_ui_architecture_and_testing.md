# Chapter 06: Web UI Architecture, Visualization & Testing

_Project: `python-simulator` | Commit: `f76633b766bd` | Analyzed files: `190`_

## First-Principles Web UI Architecture, Replay & Verification Engineering

### 1. Frontend-Backend Contract (FastAPI / React + Vite)
- **Simulation & Vision Web Viewer**: Streams simulation telemetry, live/cached clip evaluations, bucket rollups, and Stage 4 track overlays (`VisionTab.js`, `App.js`).
- **UI Stability Lesson (Static Viewport + TDZ Guard)**:
  - Never resize or reflow the video container when new bounding boxes appear (causes layout jump); keep a fixed aspect-ratio canvas overlay.
  - Watch JavaScript Temporal Dead Zone (TDZ) `ReferenceError: Cannot access 'X' before initialization` when `const` defaults are referenced in hooks/props declared earlier in the file.

### 2. Synthetic Clip Test Harness & Verification Patterns
- **Deterministic Synthetic Tests (`app/test/test_vision_pipeline.py`)**: Instead of running slow neural weights in CI, inject mock/glitch detectors (`_GlitchYoloModel`) over synthetic `cv2.VideoWriter` IR videos to deterministically test:
  - Ghost cancellation in 3-frame motion detection,
  - Wake suppression (`len(preds[fi]) == 1` with zero phantom `track_id=2`),
  - Class flicker immunity (`ClassStabilizer` ignoring 2-3 frame glitches),
  - Stage 4 `TrackIdentifier` feature extraction and `>= 75%` clip pass gates.
- **Reusable Pattern**: Separating pure-math/tracking logic from heavy weights via dependency injection (`YoloIRDetector(cfg, model=mock)`) lets you run full pipeline integration tests in `< 2 s` on CPU.


---

## Test Suite Documentation

### Source Doc: `app/test/docs.md`

# test

## Purpose
Physics and configuration validation for a `QuadConfig`. Run it before training and after any change to the airframe
numbers. Each check targets a bug this project has actually hit: unit mismatches, mixer inversion, yaw/body-frame
mix-ups, and NaN from a bad hover equilibrium.

## Run
```bash
uv run python -c "from app.test.test_config import test; test()"
```
Prints PASS/WARN/FAIL per check and ends with `RESULT: 7/7 checks passed`.

## Checks (`test_config.py`)

| Check | What it catches |
|---|---|
| `check_static_fields` | Non-physical mass, inertia, arm length or rotor fields (warns outside typical small-quad ranges). |
| `check_mixer_invertibility` | A near-singular mixer. It uses the **condition number**, not the determinant: `k_f`/`k_m` are about 1e-7, so the determinant is tiny even for a healthy matrix. |
| `check_hover_equilibrium` | Hover rpm outside 10-90% of max. |
| `check_mixer_roundtrip` | `mixer(mixer_inversion(cmd)) != cmd`. |
| `check_hover_stability` | 2 s of pure hover must stay put. This is the test that would have caught the "falls before motors spin up" bug. |
| `check_step_response` | A small constant roll torque must give a bounded roll, with no NaN or blow-up. |
| `check_saturation` | Enough rotor headroom above hover. |

`test_configuration(config)` runs them all and returns `True` only if every check passes. `test()` runs them on the
project's standard config.

## Unit tests (pytest)
Pure torch / numpy, no Isaac needed: `uv run pytest app/test --ignore=app/test/test_config.py` (140 tests). `test_config.py` is
not a pytest file: pytest collects its `test_configuration(config)` helper and errors on the missing `config` fixture.

| File | What it pins down |
|---|---|
| `test_rc_terminals.py` | `record_run._RCTerminalChecker`, the numpy twin of `compute_reward_rc`: zone dwell (3 steps at 60 Hz) then the post-hit window, dwell reset on leaving the zone, tilt mapped to the trainer's roll bucket, crash in the post-hit window still scoring a Hit, hover, OOB radius/floor, the zone-timer progress, and quaternion tilt. Also the acro hit rule: first step inside, swept crossing between two samples, no swept test on the reset step, crash beats hit, and the trained rule unchanged. |
| `test_tilt_cone.py` | `app/control/tilt.py`: numpy and torch agree, a diagonal saturates the cone (not 1.41x the cap at the box's corner), an off-diagonal keeps its heading, inside the cone nothing changes, and the numpy PID / torch teacher both use it. |
| `test_workflow_profiles.py` | `app/workflow`: every profile's script exists and every flag is a real trainer flag, `build_cmd` handles dict/list/bool/None, `--set` typing, distinct run dirs, and `collect_results` copying out of the run folder (and failing loudly when it is missing). |
| `test_rc_reward.py` | `compute_reward_rc`: closing and retreat, the potential telescopes, hover and timeout, zone entry then hold, the post-hit window, caught beats hit, attitude limits, zone-timer features, per-axis progress, the line-of-sight term and its bands. |
| `test_acro_reward.py` | `compute_acro_reward`: quaternion tilt, tilt zones, no limit at 180 deg, faster hits pay more, the away penalty's grace, the braking penalty's zone and direction (and that it ignores attitude). |
| `test_acro_reward_v2.py` | `compute_los_term` (acro v2): aligned / sideways / away cost, slow and gated = 0, `los_k 0` off, `cos` mode, unknown override refused. |
| `test_reward_v3.py` | acro v3: the brake-limited target-speed profile and its cap, the crossing speed (`speed_end_speed`) and that it charges the final creep, the speed term paying exactly `speed_leg` per leg / tracking / sideways / away / near-target braking / gate / 0 = off, the cross-track term (saturates at `line_ref`, overshoot along the line is free), the soft attitude ramp to the hard cap and the "180 deg + no margin" no-op, `time_bonus_budget_s` accepted, unknown override refused, and `install_acro_reward_v3` end-to-end on a fake env (charges the slow env only, reset hook, `rew_*` and the `lat`/`short` diagnostics). |
| `test_reward_v4.py` | acro v4: `segment_min_dist` on the step segment, the swept hit (crossing between two samples counts, point-only does not, a reset step cannot, `zone_time > 0` still needs sampled time inside), cross-track per METRE (same total at any speed, linear to `line_ref`), the `line_lead_s` look-ahead (drifting off the line is charged, a stationary offset is not), the terminal path bonus (full straight, half at half slack, 0 at slack / beyond / without a hit / with `path_leg` 0), v4 defaults and overrides, and `install_acro_reward_v4` on a fake env (forces `line_leg` 0, per-metre charge, reset odometer, `r_path` on a swept hit, `rew_path` / `train_hit_speed`). |
| `test_reward_proportion.py` | `proportion.py`: `N(D)` at the 55 m/s limit and its clamps, per-step terms total one leg at 250/500/1000/1500 m, terminals are the leg values, miss at the radius edge, attempt beats giving up, `0 = off`, `auto_scale=False` unchanged, overrides. |
| `test_distance_buckets.py` | `distance_buckets.py`: the default `--buckets` spec parses to the three weighted ranges, optional weights and whitespace, `none`/`off`/`0`/empty disable it, malformed specs are refused, the summary normalises weights, and the time-bonus clock is `distance / speed` clamped to the leg window (0 speed = keep the fixed clock). |
| `test_threats_layout.py` | `layout_from_obs_dim` (23 + 7K [+2]), the sphere spawn shell and speed range, the numpy threat env's observation size and release wait. |
| `test_carrot_pursuit.py` | `CarrotController`: flies straight on the spawn line, steers back toward the target when off it. |
| `test_widen_checkpoint.py` | `load_bc_checkpoint`: a narrower checkpoint loads into a wider model (zero-padded inputs); a wider one is refused. |

---

## Layer Catalog: Web Viewer UI (`layer:web-ui`)

Buildless React/HTM and Three.js single-page web application for 3D flight trajectory inspection, force telemetry, and vision bounding-box evaluation.

### Feature Containers

- **App Shell & Shared Utilities**: `index.html`, `styles.css`, `main.js`, `App.js`, `html.js`, `api.js`, `hooks.js`, `format.js`, `storage.js`
- **Workspace Tabs & Home**: `HomeScreen.js`, `AngleTab.js`, `AcroTab.js`, `VisionTab.js`
- **3D Flight Player & Telemetry UI**: `PlayerScene.js`, `Player.js`, `ForcePanel.js`, `EvalResults.js`, `ChasersCard.js`, `CheckpointCard.js`, `HandoffFields.js`, `ui.js`
- **Vision Viewer & Evaluation Panels**: `VideoBBoxPlayer.js`, `VisionEvalPanel.js`

### Files in `layer:web-ui` (23 files)

#### `app/guidance/web/index.html`

- **Complexity**: `simple` | **Tags**: html, entry-point, web-viewer
- **Summary**: Single-page HTML entry point for the Drone Suite Policy & Vision Viewer, configuring CDN import maps for React, htm, and Three.js with no build step.
- **Outgoing Dependencies**: depends_on -> `styles.css`; depends_on -> `main.js`
- **Used By**: `docs.md` (app/guidance/docs.md) (documents); `styles.css` (related)
- **Lesson Overview**: Single-page HTML entry point for the Drone Suite Policy & Vision Viewer, configuring CDN import maps for React, htm, and Three.js with no build step.

#### `app/guidance/web/js/App.js`

- **Complexity**: `moderate` | **Tags**: component, entry-point, navigation, ui
- **Summary**: Root React/HTM application shell managing navigation between Home, Angle, Acro, and Vision views along with persisted tab state and resource counts.
- **Outgoing Dependencies**: exports -> `App` (app/guidance/web/js/App.js); imports -> `api.js`; imports -> `HomeScreen.js`; imports -> `hooks.js`; imports -> `html.js`; imports -> `AcroTab.js`; imports -> `AngleTab.js`; imports -> `VisionTab.js`
- **Used By**: `main.js` (imports)
- **Contained Symbols**:
  - `App` (`function` [L20-L79]): Top-level React component coordinating view switching, checkpoint listing, vision clip count fetching, and tab rendering.
- **Lesson Overview**: Top-level buildless React/HTM shell that coordinates navigation between the Home launcher, Drone Policy Viewer, and Vision Video Viewer.
- **Detailed Line-by-Line Lesson**:
  - **Persistent Workspace State & Initial Clip Count (L20-L35)**: Persists the active workspace view and policy sub-tab via `useStoredState`, lazily marks `visionMounted` on first visit, and fetches checkpoints plus the initial `/api/vision/clips` count for the Home screen.
  - **Top Bar & Multi-Workspace Persistent Mounting (L37-L79)**: Renders the top navigation bar and toggles panels with `hidden` rather than unmounting, keeping 3D flight replays, Angle/Acro tabs, and running vision/datagen jobs intact across view switches.

#### `app/guidance/web/js/api.js`

- **Complexity**: `simple` | **Tags**: utility, api-client, http
- **Summary**: Provides lightweight fetch wrappers (`getJson` and `postForm`) for querying and submitting form data to the guidance web backend API.
- **Outgoing Dependencies**: exports -> `getJson` (app/guidance/web/js/api.js); exports -> `postForm` (app/guidance/web/js/api.js)
- **Used By**: `App.js` (imports); `VideoBBoxPlayer.js` (imports); `VisionEvalPanel.js` (imports); `hooks.js` (imports); `AcroTab.js` (imports); `AngleTab.js` (imports); `VisionTab.js` (imports)
- **Contained Symbols**:
  - `getJson` (`function` [L3-L6]): Fetches a JSON payload from the given API URL using the browser Fetch API.
  - `postForm` (`function` [L10-L22]): Submits a FormData payload via HTTP POST to the specified endpoint and parses the JSON response.
- **Lesson Overview**: Provides lightweight fetch wrappers (`getJson` and `postForm`) for querying and submitting form data to the guidance web backend API.

#### `app/guidance/web/js/components/ChasersCard.js`

- **Complexity**: `moderate` | **Tags**: component, hook, threat-config, ui
- **Summary**: Manages pursuer/chaser threat configuration state, FormData serialization, and form UI controls for guidance evaluation runs.
- **Outgoing Dependencies**: exports -> `useChasers` (app/guidance/web/js/components/ChasersCard.js); exports -> `addChaserFields` (app/guidance/web/js/components/ChasersCard.js); exports -> `ChasersCard` (app/guidance/web/js/components/ChasersCard.js); imports -> `ui.js`; imports -> `hooks.js`; imports -> `html.js`
- **Used By**: `AcroTab.js` (imports); `AngleTab.js` (imports)
- **Contained Symbols**:
  - `useChasers` (`function` [L20-L42]): Custom React hook persisting chaser threat count, speed, spawn geometry, and release parameters in localStorage.
  - `addChaserFields` (`function` [L44-L62]): Appends all chaser configuration fields from hook state into a FormData object for simulation requests.
  - `ChasersCard` (`function` [L64-L118]): Renders the collapsible card UI for configuring chaser threat spawns, speeds, geometry weights, and evasion parameters.
- **Lesson Overview**: Manages pursuer/chaser threat configuration state, FormData serialization, and form UI controls for guidance evaluation runs.

#### `app/guidance/web/js/components/CheckpointCard.js`

- **Complexity**: `simple` | **Tags**: component, ui, checkpoint
- **Summary**: UI card component for selecting a trained policy checkpoint from a list or specifying a custom checkpoint path.
- **Outgoing Dependencies**: exports -> `CheckpointCard` (app/guidance/web/js/components/CheckpointCard.js); imports -> `ui.js`; imports -> `html.js`
- **Used By**: `AcroTab.js` (imports); `AngleTab.js` (imports)
- **Contained Symbols**:
  - `CheckpointCard` (`function` [L7-L25]): Renders checkpoint dropdown and file path input controls bound to a checkpoint choice state object.
- **Lesson Overview**: UI card component for selecting a trained policy checkpoint from a list or specifying a custom checkpoint path.

#### `app/guidance/web/js/components/EvalResults.js`

- **Complexity**: `moderate` | **Tags**: component, evaluation, telemetry, ui
- **Summary**: Displays single-flight evaluation telemetry with an embedded 3D Player and aggregated multi-scenario batch evaluation metrics.
- **Outgoing Dependencies**: exports -> `FlightResult` (app/guidance/web/js/components/EvalResults.js); exports -> `BatchResult` (app/guidance/web/js/components/EvalResults.js); imports -> `Player.js`; imports -> `ui.js`; imports -> `format.js`; imports -> `html.js`
- **Used By**: `AcroTab.js` (imports); `AngleTab.js` (imports)
- **Contained Symbols**:
  - `FlightResult` (`function` [L11-L32]): Renders single-flight evaluation KPIs, verdict status, log output, and the interactive 3D trajectory Player.
  - `BatchResult` (`function` [L50-L82]): Renders aggregated batch evaluation summary counts, pass-rate verdict, scenario breakdown table, and logs.
- **Lesson Overview**: Displays single-flight evaluation telemetry with an embedded 3D Player and aggregated multi-scenario batch evaluation metrics.

#### `app/guidance/web/js/components/ForcePanel.js`

- **Complexity**: `moderate` | **Tags**: component, telemetry, dynamics, ui
- **Summary**: Displays real-time quadrotor dynamics telemetry including per-rotor forces, net thrust/torque, and attitude rate limit checks.
- **Outgoing Dependencies**: exports -> `ForcePanel` (app/guidance/web/js/components/ForcePanel.js); imports -> `format.js`; imports -> `html.js`; imports -> `PlayerScene.js`
- **Used By**: `Player.js` (imports)
- **Contained Symbols**:
  - `ForcePanel` (`function` [L25-L79]): Renders rotor force bars, total thrust/torque magnitudes, and color-coded attitude/rate saturation readouts.
- **Lesson Overview**: Displays real-time quadrotor dynamics telemetry including per-rotor forces, net thrust/torque, and attitude rate limit checks.

#### `app/guidance/web/js/components/HandoffFields.js`

- **Complexity**: `simple` | **Tags**: component, form-controls, handoff, ui
- **Summary**: Provides toggle and parameter input components for configuring two-phase guidance handoff thresholds and flight limits.
- **Outgoing Dependencies**: exports -> `HandoffToggle` (app/guidance/web/js/components/HandoffFields.js); exports -> `HandoffFields` (app/guidance/web/js/components/HandoffFields.js); imports -> `ui.js`; imports -> `html.js`
- **Used By**: `AcroTab.js` (imports); `AngleTab.js` (imports)
- **Contained Symbols**:
  - `HandoffToggle` (`function` [L9-L15]): Renders a segmented control toggling two-phase handoff mode on or off.
  - `HandoffFields` (`function` [L20-L42]): Renders numeric inputs for handoff switch distance, cruise speed, lateral offset, and tilt limits.
- **Lesson Overview**: Provides toggle and parameter input components for configuring two-phase guidance handoff thresholds and flight limits.

#### `app/guidance/web/js/components/HomeScreen.js`

- **Complexity**: `simple` | **Tags**: component, navigation, landing-page, ui
- **Summary**: Landing screen component presenting workspace cards to navigate to Policy Evaluation or Vision Detection views.
- **Outgoing Dependencies**: exports -> `HomeScreen` (app/guidance/web/js/components/HomeScreen.js); imports -> `html.js`
- **Used By**: `App.js` (imports)
- **Contained Symbols**:
  - `HomeScreen` (`function` [L5-L37]): Renders the home screen layout with action buttons to open policy or vision evaluation workspaces.
- **Lesson Overview**: Landing screen component presenting workspace cards to navigate to Policy Evaluation or Vision Detection views.

#### `app/guidance/web/js/components/Player.js`

- **Complexity**: `complex` | **Tags**: component, visualization, 3d-player, telemetry
- **Summary**: Interactive 3D trajectory player wrapping PlayerScene with transport controls, keyboard shortcuts, camera presets, timeline scrubbing, and HUD overlays.
- **Outgoing Dependencies**: exports -> `Player` (app/guidance/web/js/components/Player.js); imports -> `ForcePanel.js`; imports -> `ui.js`; imports -> `html.js`; imports -> `PlayerScene.js`
- **Used By**: `EvalResults.js` (imports)
- **Contained Symbols**:
  - `Player` (`function` [L26-L242]): Manages the Three.js scene lifecycle, animation loop, pointer-scrubbed distance/speed chart, keyboard bindings, and HUD state.
- **Lesson Overview**: Interactive 3D trajectory player wrapping PlayerScene with transport controls, keyboard shortcuts, camera presets, timeline scrubbing, and HUD overlays.

#### `app/guidance/web/js/components/VideoBBoxPlayer.js`

- **Complexity**: `complex` | **Tags**: component, video-player, bounding-box, vision
- **Summary**: Frame-synchronized HTML5 video player with canvas bounding-box overlays comparing ground-truth and policy detections, plus clip export controls.
- **Outgoing Dependencies**: exports -> `VideoBBoxPlayer` (app/guidance/web/js/components/VideoBBoxPlayer.js); imports -> `api.js`; imports -> `ui.js`; imports -> `hooks.js`; imports -> `html.js`
- **Used By**: `VisionTab.js` (imports)
- **Contained Symbols**:
  - `containedVideoRect` (`function` [L14-L23]): Computes the letterboxed display rectangle of an object-fit-contained video element inside its container.
  - `VideoBBoxPlayer` (`function` [L25-L398]): Renders synchronized video playback, canvas bbox overlays, per-frame IoU metrics, keyboard stepping, and annotated video export.
- **Lesson Overview**: Frame-synchronized HTML5 video player with canvas bounding-box overlays comparing ground-truth and policy detections, plus clip export controls.

#### `app/guidance/web/js/components/VisionEvalPanel.js`

- **Complexity**: `complex` | **Tags**: component, vision, evaluation, ui
- **Summary**: UI panel for launching, polling, canceling, and inspecting batch vision detector/identifier evaluation runs and per-clip results.
- **Outgoing Dependencies**: exports -> `VisionEvalPanel` (app/guidance/web/js/components/VisionEvalPanel.js); imports -> `api.js`; imports -> `ui.js`; imports -> `hooks.js`; imports -> `html.js`
- **Used By**: `VisionTab.js` (imports)
- **Contained Symbols**:
  - `VisionEvalPanel` (`function` [L17-L419]): Manages vision evaluation job submission, background polling, past-run selection, metric tables, and clip cleanup actions.
- **Lesson Overview**: React panel for launching, monitoring, inspecting, and cleaning up stratified per-bucket vision policy evaluations against the `>= 75%` frame-accuracy gate.
- **Detailed Line-by-Line Lesson**:
  - **Eval Configuration State & Run Polling (L17-L116)**: Persists sensor tier, clips-per-bucket, backend, policy mode, weights, Stage 4 identifier, and thresholds; computes planned clip counts; and polls `/api/vision/eval/runs/<id>` every 1.5 s when resuming an active run.
  - **Starting, Cancelling & Cleaning Up Eval Jobs (L118-L210)**: Posts `/api/vision/eval/start` with live generation/evaluation progress updates, cancels in-flight jobs, and invokes `delete_clips` either to free disk space while preserving scorecards or delete an entire run.
  - **Eval Launch Form & Saved Runs List (L218-L318)**: Renders the parameter form with live planned-clip summary and lists historical/active eval runs with pass-rate badges, disk footprint, and status indicators.
  - **Scorecard KPIs, Bucket Table, Confusion Matrix & Clip Breakdown (L320-L419)**: Displays overall pass/accuracy/FP-per-min/switch KPIs, per-range-bucket breakdown, GT-vs-Pred confusion matrix, per-clip table with `Inspect` buttons that jump straight into `VisionTab`, and collapsible run logs.

#### `app/guidance/web/js/components/ui.js`

- **Complexity**: `moderate` | **Tags**: component, ui-library, design-system
- **Summary**: Shared library of reusable React/HTM UI primitives including cards, form inputs, KPI tiles, status banners, key-value lists, and data tables.
- **Outgoing Dependencies**: exports -> `Card` (app/guidance/web/js/components/ui.js); exports -> `NumberField` (app/guidance/web/js/components/ui.js); exports -> `SelectField` (app/guidance/web/js/components/ui.js); exports -> `Toggle` (app/guidance/web/js/components/ui.js); exports -> `Segmented` (app/guidance/web/js/components/ui.js); exports -> `Chips` (app/guidance/web/js/components/ui.js); exports -> `Status` (app/guidance/web/js/components/ui.js); exports -> `Kpi` (app/guidance/web/js/components/ui.js); exports -> `Verdict` (app/guidance/web/js/components/ui.js); exports -> `Collapsible` (app/guidance/web/js/components/ui.js); exports -> `TextBlock` (app/guidance/web/js/components/ui.js); exports -> `KeyValues` (app/guidance/web/js/components/ui.js); exports -> `SummaryActions` (app/guidance/web/js/components/ui.js); exports -> `DataTable` (app/guidance/web/js/components/ui.js); imports -> `format.js`
- **Used By**: `ChasersCard.js` (imports); `CheckpointCard.js` (imports); `EvalResults.js` (imports); `HandoffFields.js` (imports); `Player.js` (imports); `VideoBBoxPlayer.js` (imports); `VisionEvalPanel.js` (imports); `AcroTab.js` (imports); `AngleTab.js` (imports); `VisionTab.js` (imports)
- **Contained Symbols**:
  - `Card` (`function` [L6-L8]): Renders a titled section card container with optional header actions.
  - `NumberField` (`function` [L11-L17]): Renders a labeled numeric input field with optional hint text.
  - `SelectField` (`function` [L20-L28]): Renders a labeled dropdown select control populated from option items.
  - `Toggle` (`function` [L31-L39]): Renders a labeled checkbox toggle switch with optional hint text.
  - `Segmented` (`function` [L42-L48]): Renders a segmented button group for mutually exclusive option selection.
  - `Chips` (`function` [L51-L56]): Renders a clickable row of preset chip buttons.
  - `Status` (`function` [L59-L65]): Renders a status indicator bar reflecting idle, running, success, or error states.
  - `Kpi` (`function` [L68-L76]): Renders a key performance indicator tile with optional percentage or decimal formatting.
  - `Verdict` (`function` [L79-L82]): Renders a pass/fail verdict badge with semantic tone styling.
  - `Collapsible` (`function` [L84-L86]): Renders a native details/summary collapsible container.
  - `TextBlock` (`function` [L88-L90]): Renders a preformatted scrollable text block for logs or command output.
  - `KeyValues` (`function` [L93-L103]): Renders an object of key-value pairs as a formatted definition table.
  - `SummaryActions` (`function` [L106-L122]): Renders clipboard copy and JSON download action buttons for evaluation summaries.
  - `DataTable` (`function` [L125-L136]): Renders a configurable data table from column definitions and row objects.
- **Lesson Overview**: Shared library of reusable React/HTM UI primitives including cards, form inputs, KPI tiles, status banners, key-value lists, and data tables.

#### `app/guidance/web/js/format.js`

- **Complexity**: `simple` | **Tags**: utility, formatting, numbers
- **Summary**: Numeric formatting utilities for rendering fixed-precision numbers and percentage strings in the UI.
- **Outgoing Dependencies**: exports -> `fmt` (app/guidance/web/js/format.js); exports -> `percent` (app/guidance/web/js/format.js)
- **Used By**: `EvalResults.js` (imports); `ForcePanel.js` (imports); `ui.js` (imports)
- **Contained Symbols**:
  - `fmt` (`function` [L4-L7]): Formats a numeric value to a fixed number of decimal places, returning a fallback dash for invalid numbers.
  - `percent` (`function` [L10-L12]): Formats a part-to-total ratio as a percentage string.
- **Lesson Overview**: Numeric formatting utilities for rendering fixed-precision numbers and percentage strings in the UI.

#### `app/guidance/web/js/hooks.js`

- **Complexity**: `moderate` | **Tags**: hook, state-management, api-client
- **Summary**: Custom React hooks and FormData builders for persisted form state, async job execution, checkpoint loading, and handoff settings.
- **Outgoing Dependencies**: exports -> `useStoredState` (app/guidance/web/js/hooks.js); exports -> `useRunner` (app/guidance/web/js/hooks.js); exports -> `useCheckpointList` (app/guidance/web/js/hooks.js); exports -> `useCheckpointChoice` (app/guidance/web/js/hooks.js); exports -> `useHandoffForm` (app/guidance/web/js/hooks.js); exports -> `addHandoffFields` (app/guidance/web/js/hooks.js); imports -> `api.js`; imports -> `storage.js`
- **Used By**: `App.js` (imports); `ChasersCard.js` (imports); `VideoBBoxPlayer.js` (imports); `VisionEvalPanel.js` (imports); `AcroTab.js` (imports); `AngleTab.js` (imports); `VisionTab.js` (imports)
- **Contained Symbols**:
  - `useStoredState` (`function` [L7-L14]): React hook wrapping useState with localStorage persistence via the store helper.
  - `useRunner` (`function` [L20-L43]): React hook tracking busy state, elapsed timer updates, and error status around async simulation requests.
  - `useCheckpointList` (`function` [L46-L54]): React hook fetching the available model checkpoints list from `/api/checkpoints` on mount.
  - `useCheckpointChoice` (`function` [L62-L92]): React hook managing selected/uploaded checkpoint state, fetching checkpoint metadata, and appending checkpoint fields to FormData.
  - `useHandoffForm` (`function` [L97-L111]): React hook managing persisted form fields for two-phase guidance handoff configuration.
  - `addHandoffFields` (`function` [L114-L123]): Serializes two-phase handoff configuration fields from form state into a FormData instance.
- **Lesson Overview**: Custom React hooks and FormData builders for persisted form state, async job execution, checkpoint loading, and handoff settings.

#### `app/guidance/web/js/html.js`

- **Complexity**: `simple` | **Tags**: utility, templating, react
- **Summary**: Binds the `htm` tagged template library to `React.createElement` to enable buildless JSX-like templates across web components.
- **Used By**: `App.js` (imports); `ChasersCard.js` (imports); `CheckpointCard.js` (imports); `EvalResults.js` (imports); `ForcePanel.js` (imports); `HandoffFields.js` (imports); `HomeScreen.js` (imports); `Player.js` (imports); `VideoBBoxPlayer.js` (imports); `VisionEvalPanel.js` (imports); `ui.js` (imports); `main.js` (imports); `AcroTab.js` (imports); `AngleTab.js` (imports); `VisionTab.js` (imports)
- **Lesson Overview**: Binds the `htm` tagged template library to `React.createElement` to enable buildless JSX-like templates across web components.

#### `app/guidance/web/js/main.js`

- **Complexity**: `simple` | **Tags**: entry-point, react, bootstrap
- **Summary**: Frontend browser entry point that mounts the root `App` component into the DOM `#root` container.
- **Outgoing Dependencies**: imports -> `App.js`; imports -> `html.js`
- **Used By**: `index.html` (depends_on)
- **Lesson Overview**: Frontend browser entry point that mounts the root `App` component into the DOM `#root` container.

#### `app/guidance/web/js/player/PlayerScene.js`

- **Complexity**: `complex` | **Tags**: visualization, threejs, 3d-scene, simulation
- **Summary**: Three.js 3D scene renderer and 2D telemetry chart drawer visualizing drone flights, rotor forces, targets, and chasers.
- **Outgoing Dependencies**: exports -> `PlayerScene` (app/guidance/web/js/player/PlayerScene.js)
- **Used By**: `ForcePanel.js` (imports); `Player.js` (imports)
- **Contained Symbols**:
  - `PlayerScene` (`class` [L47-L629]): Encapsulates the Three.js WebGL scene, quadrotor mesh, force/velocity vectors, camera chase modes, and timeline chart rendering.
- **Lesson Overview**: Three.js 3D scene renderer and 2D telemetry chart drawer visualizing drone flights, rotor forces, targets, and chasers.

#### `app/guidance/web/js/storage.js`

- **Complexity**: `simple` | **Tags**: utility, storage, persistence
- **Summary**: Safe JSON wrapper around browser `localStorage` with key prefixing (`dpv.`) and fallback handling for restricted storage.
- **Used By**: `hooks.js` (imports)
- **Lesson Overview**: Safe JSON wrapper around browser `localStorage` with key prefixing (`dpv.`) and fallback handling for restricted storage.

#### `app/guidance/web/js/tabs/AcroTab.js`

- **Complexity**: `moderate` | **Tags**: component, tab, acro-policy, evaluation
- **Summary**: Workspace tab for configuring and executing single-flight and batch evaluations of Acro-mode RL guidance policies.
- **Outgoing Dependencies**: exports -> `AcroTab` (app/guidance/web/js/tabs/AcroTab.js); imports -> `api.js`; imports -> `ChasersCard.js`; imports -> `CheckpointCard.js`; imports -> `EvalResults.js`; imports -> `HandoffFields.js`; imports -> `ui.js`; imports -> `hooks.js`; imports -> `html.js`
- **Used By**: `App.js` (imports)
- **Contained Symbols**:
  - `describeCheckpoint` (`function` [L34-L45]): Formats Acro checkpoint metadata such as training step, distance range, and speed limits into a summary string.
  - `AcroTab` (`function` [L47-L158]): Renders the Acro evaluation tab with checkpoint sync, runner target speeds, presets, and flight/batch triggers.
- **Lesson Overview**: Workspace tab for configuring and executing single-flight and batch evaluations of Acro-mode RL guidance policies.

#### `app/guidance/web/js/tabs/AngleTab.js`

- **Complexity**: `moderate` | **Tags**: component, tab, angle-policy, evaluation
- **Summary**: Workspace tab for configuring and evaluating Angle-mode guidance policies, recentering options, chasers, and handoff scenarios.
- **Outgoing Dependencies**: exports -> `AngleTab` (app/guidance/web/js/tabs/AngleTab.js); imports -> `api.js`; imports -> `ChasersCard.js`; imports -> `CheckpointCard.js`; imports -> `EvalResults.js`; imports -> `HandoffFields.js`; imports -> `ui.js`; imports -> `hooks.js`; imports -> `html.js`
- **Used By**: `App.js` (imports)
- **Contained Symbols**:
  - `describeCheckpoint` (`function` [L34-L46]): Formats Angle-mode checkpoint metadata including threat counts, geometry weights, and training ranges for display.
  - `AngleTab` (`function` [L61-L196]): Renders the Angle evaluation tab syncing checkpoint defaults with handoff, chaser, and recentering controls.
- **Lesson Overview**: Workspace tab for configuring and evaluating Angle-mode guidance policies, recentering options, chasers, and handoff scenarios.

#### `app/guidance/web/js/tabs/VisionTab.js`

- **Complexity**: `complex` | **Tags**: component, tab, vision, dataset
- **Summary**: Workspace tab for browsing synthetic vision clips, generating new datasets, inspecting bbox overlays, and running vision evaluations.
- **Outgoing Dependencies**: exports -> `VisionTab` (app/guidance/web/js/tabs/VisionTab.js); imports -> `api.js`; imports -> `VideoBBoxPlayer.js`; imports -> `VisionEvalPanel.js`; imports -> `ui.js`; imports -> `hooks.js`; imports -> `html.js`
- **Used By**: `App.js` (imports)
- **Contained Symbols**:
  - `VisionTab` (`function` [L37-L501]): Coordinates clip filtering, random sampling, overlay inference requests, synthetic data generation jobs, and sub-tab switching.
- **Lesson Overview**: Implements the Vision Video Viewer & Datagen workspace, pairing clip browsing, faceted filtering, and live BBox overlay playback with custom clip generation and bucket evaluation.
- **Detailed Line-by-Line Lesson**:
  - **Workspace State, Defaults & Clip Scanning (L13-L123)**: Auto-selects preferred `ir_500`/`best.pt` weights and `identifier.json` models, manages persisted filter/overlay/datagen states, scans workspace clip roots via `/api/vision/clips`, and triggers Random-10 stratified sampling.
  - **Faceted Clip Filtering & Overlay Fetching (L126-L219)**: Computes tier, terrain, range-bucket, and class filters dynamically via `useMemo`, keeps a valid clip and video stream selected, and fetches `/api/vision/overlay` with race-safe cancellation whenever settings change.
  - **Background Datagen Polling & Eval-to-Viewer Handoff (L221-L316)**: Submits `/api/vision/generate` jobs with 1.5 s polling and cancellation, handles `onInspectEvalClip` handoffs from `VisionEvalPanel` by loading the eval folder and settings into `ir.mp4` playback, and builds a live CLI preview.
  - **Sub-Tab Routing, Custom Generator Form & Clip Browser UI (L318-L501)**: Switches between `View Policy` and `Eval Policy` (`VisionEvalPanel`), renders the collapsible custom clip generator with live log tailing, policy selector controls, scrollable clip list, and `VideoBBoxPlayer`.

#### `app/guidance/web/styles.css`

- **Complexity**: `complex` | **Tags**: css, styling, web-viewer
- **Summary**: Stylesheet for the Drone Suite web viewer defining light/dark CSS variables, form/table layouts, 3D player HUD, and vision bbox/evaluation panels.
- **Outgoing Dependencies**: related -> `index.html`
- **Used By**: `index.html` (depends_on)
- **Lesson Overview**: Stylesheet for the Drone Suite web viewer defining light/dark CSS variables, form/table layouts, 3D player HUD, and vision bbox/evaluation panels.

## Layer Catalog: Test Suite (`layer:tests`)

Unit, differential, and physics validation test suites covering quadrotor dynamics, rewards, controllers, RL trainers, synthetic datagen, and vision.

### Feature Containers

- **Reward & Terminal Tests**: `test_acro_reward.py`, `test_acro_reward_v2.py`, `test_reward_v3.py`, `test_reward_v4.py`, `test_rc_reward.py`, `test_rc_terminals.py`, `test_reward_proportion.py`, `test_angle_buckets.py`, `test_angle_hit_radius.py`
- **Trainer, Control & Physics Tests**: `__init__.py`, `docs.md` (app/test/docs.md), `test_config.py`, `test_carrot_pursuit.py`, `test_los_np.py`, `test_tilt_cone.py`, `test_sim_compare_angle_acro.py`, `test_acro_teacher_flags.py`, `test_angle_teacher_flags.py`, `test_distance_buckets.py`, `test_threats_layout.py`, `test_widen_checkpoint.py`, `test_workflow_profiles.py`
- **Datagen & Terrain Tests**: `test_datagen_config.py`, `test_assets.py`, `test_export_yolo.py`, `test_forest.py`, `test_generate.py`, `test_inbound.py`, `test_ir_composite.py`, `test_mountains.py`, `test_movements.py`, `test_rig.py`, `test_sector_camera.py`, `test_terrain_builder.py`
- **Vision Stack Tests**: `test_vision_dataset.py`, `test_vision_detector.py`, `test_vision_identifier.py`, `test_vision_pipeline.py`, `test_vision_viewer.py`

### Files in `layer:tests` (39 files)

#### `app/test/__init__.py`

- **Complexity**: `simple` | **Tags**: package-marker, test, python
- **Summary**: Empty package marker for the app.test physics validation and pytest unit test suite.
- **Used By**: `docs.md` (app/test/docs.md) (documents)
- **Lesson Overview**: Empty package marker for the app.test physics validation and pytest unit test suite.

#### `app/test/docs.md`

- **Contained Symbols**:
  - `docs.md` (`document`): Documents the physics/configuration validation suite in test_config.py and the pytest unit test modules covering rewards, controls, workflows, and threats.
- **Lesson Overview**: Documents the physics/configuration validation suite in test_config.py and the pytest unit test modules covering rewards, controls, workflows, and threats.

#### `app/test/test_acro_reward.py`

- **Complexity**: `moderate` | **Tags**: test, unit-test, acro-reward, reward-function
- **Summary**: Unit tests for acro_reward_v1 verifying quaternion tilt zones, braking penalties, away grace periods, and consecutive zone dwell.
- **Outgoing Dependencies**: imports -> `acro_reward_v1.py`; exports -> `_quat_about_x` (app/test/test_acro_reward.py); exports -> `_run` (app/test/test_acro_reward.py); exports -> `test_tilt_from_quat_matches_rotation` (app/test/test_acro_reward.py); exports -> `test_tilt_zones` (app/test/test_acro_reward.py); exports -> `test_no_limit_at_180` (app/test/test_acro_reward.py); exports -> `test_fast_hit_pays_more` (app/test/test_acro_reward.py); exports -> `test_away_penalty_only_after_grace` (app/test/test_acro_reward.py); exports -> `test_braking_penalty_zone_and_direction` (app/test/test_acro_reward.py); exports -> `test_braking_penalty_ignores_attitude` (app/test/test_acro_reward.py); exports -> `_zone` (app/test/test_acro_reward.py); exports -> `test_zone_time_needs_consecutive_steps_inside` (app/test/test_acro_reward.py); exports -> `test_zone_time_zero_is_the_first_step_inside` (app/test/test_acro_reward.py)
- **Used By**: `acro_reward_v1.py` (tested_by); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `_quat_about_x` (`function` [L8-L10]): Constructs a unit wxyz quaternion tensor for an x-axis rotation in degrees.
  - `_run` (`function` [L13-L21]): Invokes compute_acro_reward for a single test environment with configurable tilt, distance, and speed.
  - `test_tilt_from_quat_matches_rotation` (`function` [L24-L26]): Unit test verifying that tilt from quat matches rotation.
  - `test_tilt_zones` (`function` [L29-L34]): Unit test verifying that tilt zones.
  - `test_no_limit_at_180` (`function` [L37-L39]): Unit test verifying that no limit at 180.
  - `test_fast_hit_pays_more` (`function` [L42-L45]): Unit test verifying that fast hit pays more.
  - `test_away_penalty_only_after_grace` (`function` [L48-L51]): Unit test verifying that away penalty only after grace.
  - `test_braking_penalty_zone_and_direction` (`function` [L54-L64]): Unit test verifying that braking penalty zone and direction.
  - `test_braking_penalty_ignores_attitude` (`function` [L67-L70]): Unit test verifying that braking penalty ignores attitude.
  - `_zone` (`function` [L73-L81]): Calls compute_acro_reward to test consecutive zone-dwell step counting.
  - `test_zone_time_needs_consecutive_steps_inside` (`function` [L84-L86]): Unit test verifying that zone time needs consecutive steps inside.
  - `test_zone_time_zero_is_the_first_step_inside` (`function` [L89-L93]): Unit test verifying that zone time zero is the first step inside.
- **Lesson Overview**: Unit tests for acro_reward_v1 verifying quaternion tilt zones, braking penalties, away grace periods, and consecutive zone dwell.

#### `app/test/test_acro_reward_v2.py`

- **Complexity**: `moderate` | **Tags**: test, unit-test, acro-reward, shaping
- **Summary**: Unit tests for acro_reward_v2 verifying LOS penalty bands, progress/axis terms, missed-pass detection, and closing-speed shaping.
- **Outgoing Dependencies**: imports -> `acro_reward_v2.py`; exports -> `_los` (app/test/test_acro_reward_v2.py); exports -> `test_aligned_pays_the_flat_cost` (app/test/test_acro_reward_v2.py); exports -> `test_sideways_costs_double_and_away_five_times` (app/test/test_acro_reward_v2.py); exports -> `test_slow_is_free_and_gate_switches_it_off` (app/test/test_acro_reward_v2.py); exports -> `test_los_k_zero_is_off_and_cos_mode_rewards_alignment` (app/test/test_acro_reward_v2.py); exports -> `test_unknown_override_is_refused` (app/test/test_acro_reward_v2.py); exports -> `_progress` (app/test/test_acro_reward_v2.py); exports -> `test_progress_pays_closing_and_retreating_is_weighted_by_lambda` (app/test/test_acro_reward_v2.py); exports -> `test_progress_axis_term_punishes_drifting_off_an_aligned_axis` (app/test/test_acro_reward_v2.py); exports -> `_fly` (app/test/test_acro_reward_v2.py); exports -> `test_fly_by_costs_its_closest_distance_once` (app/test/test_acro_reward_v2.py); exports -> `test_two_laps_two_passes_and_far_pass_does_not_count` (app/test/test_acro_reward_v2.py); exports -> `test_slow_wobble_and_inactive_are_free` (app/test/test_acro_reward_v2.py); exports -> `_vc` (app/test/test_acro_reward_v2.py)
- **Used By**: `acro_reward_v2.py` (tested_by); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `_los` (`function` [L6-L9]): Evaluates compute_los_term on a single environment with override kwargs.
  - `test_aligned_pays_the_flat_cost` (`function` [L12-L13]): Unit test verifying that aligned pays the flat cost.
  - `test_sideways_costs_double_and_away_five_times` (`function` [L16-L18]): Unit test verifying that sideways costs double and away five times.
  - `test_slow_is_free_and_gate_switches_it_off` (`function` [L21-L24]): Unit test verifying that slow is free and gate switches it off.
  - `test_los_k_zero_is_off_and_cos_mode_rewards_alignment` (`function` [L27-L30]): Unit test verifying that los k zero is off and cos mode rewards alignment.
  - `test_unknown_override_is_refused` (`function` [L33-L38]): Unit test verifying that unknown override is refused.
  - `_progress` (`function` [L41-L44]): Evaluates compute_progress_terms on a single environment with override kwargs.
  - `test_progress_pays_closing_and_retreating_is_weighted_by_lambda` (`function` [L47-L51]): Unit test verifying that progress pays closing and retreating is weighted by lambda.
  - `test_progress_axis_term_punishes_drifting_off_an_aligned_axis` (`function` [L54-L57]): Unit test verifying that progress axis term punishes drifting off an aligned axis.
  - `_fly` (`function` [L60-L72]): Runs update_pass_state across a sequence of distances and returns total miss penalty and pass count.
  - `test_fly_by_costs_its_closest_distance_once` (`function` [L75-L78]): Unit test verifying that fly by costs its closest distance once.
  - `test_two_laps_two_passes_and_far_pass_does_not_count` (`function` [L81-L85]): Unit test verifying that two laps two passes and far pass does not count.
  - `test_slow_wobble_and_inactive_are_free` (`function` [L88-L92]): Unit test verifying that slow wobble and inactive are free.
  - `_vc` (`function` [L95-L98]): Evaluates compute_closing_speed_term on a single environment with override kwargs.
  - `test_closing_speed_is_off_by_default` (`function` [L101-L102]): Unit test verifying that closing speed is off by default.
  - `test_closing_speed_is_linear_in_speed_toward_the_target` (`function` [L105-L108]): Unit test verifying that closing speed is linear in speed toward the target.
  - `test_closing_speed_away_costs_lambda_and_gates` (`function` [L111-L114]): Unit test verifying that closing speed away costs lambda and gates.
- **Lesson Overview**: Unit tests for acro_reward_v2 verifying LOS penalty bands, progress/axis terms, missed-pass detection, and closing-speed shaping.

#### `app/test/test_acro_teacher_flags.py`

- **Complexity**: `moderate` | **Tags**: test, cli-validation, acro-trainer, teacher-policy
- **Summary**: Tests the acro trainer's unified --teacher CLI choices, checkpoint-bound style detection, PID teacher presence, and early argument validation.
- **Outgoing Dependencies**: imports -> `__init__.py`; imports -> `acro_rtl_train_isaac.py`
- **Used By**: `acro_rtl_train_isaac.py` (tested_by)
- **Contained Symbols**:
  - `_choices` (`function` [L24-L27]): Extracts the --teacher CLI option tuple from acro_rtl_train_isaac.py source text for flag assertions.
  - `test_teacher_choices_are_none_policy_los_pid` (`function` [L30-L31]): Verifies that --teacher accepts exactly the four modes none, policy, los, and pid.
  - `test_auto_checkpoint_and_acro_modes_are_gone` (`function` [L34-L37]): Asserts that legacy auto, checkpoint, and acro teacher mode strings were removed from the acro trainer.
  - `test_policy_mode_detects_the_style_from_the_checkpoint_bounds` (`function` [L40-L44]): Checks that teacher_style and make_policy_teacher detect acro vs angle actors from checkpoint bounds.
  - `test_policy_mode_needs_a_checkpoint` (`function` [L47-L49]): Checks that validate_teacher_args enforces providing --teacher-checkpoint when --teacher policy is selected.
  - `test_pid_teacher_exists_and_converts_to_acro_units` (`function` [L52-L56]): Verifies PidAcroTeacher converts angle torques to acro units and resets integrators across episode boundaries.
  - `test_acro_profile_uses_the_unified_policy_mode` (`function` [L59-L61]): Asserts workflow profiles reference the unified --teacher policy flag instead of the removed acro mode.
  - `_env` (`function` [L71-L72]): Constructs a minimal mock environment namespace exposing acro single_action_space bounds for unit tests.
  - `test_teacher_style_reads_the_checkpoint_bounds` (`function` [L79-L82]): Parametrized test confirming teacher_style classifies acro and angle checkpoints from saved action bounds.
  - `test_teacher_style_assumes_angle_when_the_file_stores_no_bounds` (`function` [L85-L88]): Verifies teacher_style defaults to angle when a checkpoint lacks complete action_low and action_high bounds.
  - `test_validate_teacher_args_rejects_policy_without_checkpoint` (`function` [L91-L96]): Asserts validate_teacher_args raises SystemExit when policy mode lacks a checkpoint while permitting other modes.
- **Lesson Overview**: Tests the acro trainer's unified --teacher CLI choices, checkpoint-bound style detection, PID teacher presence, and early argument validation.

#### `app/test/test_angle_buckets.py`

- **Complexity**: `moderate` | **Tags**: test, unit-test, distance-buckets, angle-mode
- **Summary**: Tests distance-bucket CLI parsing, distance-scaled time-bonus clocks, and hit bonus scaling across angle_reward_rc and angle_reward_qv2.
- **Outgoing Dependencies**: imports -> `angle_reward_qv2.py`; imports -> `angle_reward_rc.py`; imports -> `proportion.py`; imports -> `__init__.py`; imports -> `angle_rtl_train_isaac.py`; imports -> `distance_buckets.py`; exports -> `_args` (app/test/test_angle_buckets.py); exports -> `test_buckets_flag_parses_specs_like_acro` (app/test/test_angle_buckets.py); exports -> `test_buckets_switch_the_bonus_to_a_distance_clock` (app/test/test_angle_buckets.py); exports -> `test_an_explicit_clock_or_bonus_in_the_json_wins` (app/test/test_angle_buckets.py); exports -> `test_a_fixed_budget_is_replaced_by_the_distance_clock` (app/test/test_angle_buckets.py); exports -> `test_apply_bucket_clock_leaves_other_keys_alone` (app/test/test_angle_buckets.py); exports -> `test_time_bonus_frac_counts_down_the_per_episode_budget` (app/test/test_angle_buckets.py); exports -> `test_time_bonus_frac_is_off_without_a_speed` (app/test/test_angle_buckets.py); exports -> `test_rc_hit_pays_the_bonus_scaled_by_the_clock` (app/test/test_angle_buckets.py)
- **Used By**: `angle_rtl_train_isaac.py` (tested_by); `distance_buckets.py` (tested_by); `angle_reward_qv2.py` (tested_by); `angle_reward_rc.py` (tested_by); `proportion.py` (tested_by)
- **Contained Symbols**:
  - `_args` (`function` [L18-L19]): Constructs a SimpleNamespace stub mimicking CLI arguments for angle bucket helpers.
  - `test_buckets_flag_parses_specs_like_acro` (`function` [L24-L28]): Unit test verifying that buckets flag parses specs like acro.
  - `test_buckets_switch_the_bonus_to_a_distance_clock` (`function` [L33-L36]): Unit test verifying that buckets switch the bonus to a distance clock.
  - `test_an_explicit_clock_or_bonus_in_the_json_wins` (`function` [L39-L41]): Unit test verifying that an explicit clock or bonus in the json wins.
  - `test_a_fixed_budget_is_replaced_by_the_distance_clock` (`function` [L44-L45]): Unit test verifying that a fixed budget is replaced by the distance clock.
  - `test_apply_bucket_clock_leaves_other_keys_alone` (`function` [L48-L50]): Unit test verifying that apply bucket clock leaves other keys alone.
  - `test_time_bonus_frac_counts_down_the_per_episode_budget` (`function` [L53-L59]): Unit test verifying that time bonus frac counts down the per episode budget.
  - `test_time_bonus_frac_is_off_without_a_speed` (`function` [L62-L65]): Unit test verifying that time bonus frac is off without a speed.
  - `test_rc_hit_pays_the_bonus_scaled_by_the_clock` (`function` [L70-L87]): Unit test verifying that rc hit pays the bonus scaled by the clock.
  - `test_qv2_hit_pays_the_bonus_scaled_by_the_clock` (`function` [L90-L104]): Unit test verifying that qv2 hit pays the bonus scaled by the clock.
- **Lesson Overview**: Tests distance-bucket CLI parsing, distance-scaled time-bonus clocks, and hit bonus scaling across angle_reward_rc and angle_reward_qv2.

#### `app/test/test_angle_hit_radius.py`

- **Complexity**: `simple` | **Tags**: test, cli-validation, angle-trainer, reward-config
- **Summary**: Tests the angle trainer's --hit-radius CLI flag mapping to reward-specific config keys, override precedence, and non-positive radius rejection.
- **Outgoing Dependencies**: imports -> `__init__.py`; imports -> `angle_rtl_train_isaac.py`
- **Used By**: `angle_rtl_train_isaac.py` (tested_by)
- **Contained Symbols**:
  - `_args` (`function` [L18-L19]): Builds a minimal SimpleNamespace carrying reward and hit_radius fields for angle trainer tests.
  - `test_flag_exists_and_defaults_to_none` (`function` [L22-L26]): Verifies build_parser accepts --hit-radius and its --hit-zone alias and defaults to None.
  - `test_maps_to_each_rewards_own_key` (`function` [L29-L31]): Asserts apply_hit_radius maps --hit-radius to hit_radius for rc and hit_threshold for qv2.
  - `test_reward_json_wins_over_the_flag` (`function` [L34-L36]): Verifies explicit hit radius keys in --reward-json take precedence over the --hit-radius CLI flag.
  - `test_other_json_keys_are_kept` (`function` [L39-L40]): Verifies apply_hit_radius preserves unrelated keys already present in reward overrides.
  - `test_non_positive_radius_is_rejected` (`function` [L43-L47]): Asserts apply_hit_radius exits with SystemExit when given zero or negative radius values.
  - `test_the_mapped_keys_are_real_config_fields` (`function` [L50-L56]): Checks that HIT_RADIUS_KEY entries match real fields on RewardRCConfig and RewardQV2Config.
  - `test_legacy_plot_no_longer_requires_hit_threshold` (`function` [L59-L61]): Verifies angle_rtl_train_isaac.py safely reads hit_threshold via getattr so rc rewards do not crash plotting.
- **Lesson Overview**: Tests the angle trainer's --hit-radius CLI flag mapping to reward-specific config keys, override precedence, and non-positive radius rejection.

#### `app/test/test_angle_teacher_flags.py`

- **Complexity**: `simple` | **Tags**: test, cli-flags, distillation
- **Summary**: Unit tests verifying the angle trainer's --teacher and --teacher-checkpoint CLI flags and ensuring --teacher none disables distillation.
- **Outgoing Dependencies**: exports -> `test_teacher_choices_are_none_policy_los_pid` (app/test/test_angle_teacher_flags.py); exports -> `test_teacher_checkpoint_replaced_anchor_checkpoint` (app/test/test_angle_teacher_flags.py); exports -> `test_none_teacher_really_disables_distillation` (app/test/test_angle_teacher_flags.py); exports -> `test_policy_teacher_reads_the_teacher_checkpoint` (app/test/test_angle_teacher_flags.py); depends_on -> `angle_rtl_train_isaac.py`
- **Used By**: `angle_rtl_train_isaac.py` (tested_by)
- **Contained Symbols**:
  - `test_teacher_choices_are_none_policy_los_pid` (`function` [L15-L18]): Asserts that --teacher in angle_rtl_train_isaac.py accepts exactly none, policy, los, and pid.
  - `test_teacher_checkpoint_replaced_anchor_checkpoint` (`function` [L21-L24]): Asserts that --teacher-checkpoint is present and legacy anchor_checkpoint flag names are absent from angle_rtl_train_isaac.py.
  - `test_none_teacher_really_disables_distillation` (`function` [L27-L33]): Verifies that --teacher none short-circuits anchor loading and zeroes out distillation and PID-imitation coefficients.
  - `test_policy_teacher_reads_the_teacher_checkpoint` (`function` [L36-L37]): Asserts that policy teacher mode falls back cleanly from teacher_checkpoint to bc_checkpoint_path.
- **Lesson Overview**: Unit tests verifying the angle trainer's --teacher and --teacher-checkpoint CLI flags and ensuring --teacher none disables distillation.

#### `app/test/test_assets.py`

- **Complexity**: `moderate` | **Tags**: test, datagen, thermal-assets, validation
- **Summary**: Tests the 15-model asset thermal catalog, class thermal hierarchy, hotspot mesh masking, and distance-scaled 2D hotspot projection.
- **Outgoing Dependencies**: imports -> `assets.py`; imports -> `config.py`; imports -> `ir_composite.py`
- **Used By**: `assets.py` (tested_by); `docs.md` (app/datagen/docs.md) (documents); `mlops_pipeline.md` (future/mlops_pipeline.md) (documents)
- **Contained Symbols**:
  - `catalog` (`function` [L25-L26]): Pytest fixture providing shared setup (`catalog`) for test_assets tests.
  - `test_all_15_custom_jsons_exist_and_cover_all_four_classes` (`function` [L29-L37]): Verifies that all 15 custom jsons exist and cover all four classes.
  - `test_larger_k_shines_brighter_in_ir` (`function` [L40-L59]): Verifies that larger k shines brighter in ir.
  - `test_hotspots_never_bleed_outside_the_mesh_mask` (`function` [L62-L79]): Verifies that hotspots never bleed outside the mesh mask.
  - `test_class_thermal_hierarchy_matches_spec` (`function` [L82-L90]): Verifies that class thermal hierarchy matches spec.
  - `test_project_hotspots_scales_with_span_and_distance` (`function` [L93-L101]): Verifies that project hotspots scales with span and distance.
- **Lesson Overview**: Tests the 15-model asset thermal catalog, class thermal hierarchy, hotspot mesh masking, and distance-scaled 2D hotspot projection.

#### `app/test/test_carrot_pursuit.py`

- **Complexity**: `simple` | **Tags**: test, carrot-pursuit, controller, guidance
- **Summary**: Unit tests verifying CarrotController flies straight along the target line and steers back toward it when offset.
- **Outgoing Dependencies**: exports -> `vec` (app/test/test_carrot_pursuit.py); exports -> `state` (app/test/test_carrot_pursuit.py); exports -> `controller` (app/test/test_carrot_pursuit.py); exports -> `test_on_the_line_still_flies_straight_along_it` (app/test/test_carrot_pursuit.py); exports -> `test_off_the_line_steers_back_toward_the_target` (app/test/test_carrot_pursuit.py); imports -> `two_phase.py`
- **Used By**: `two_phase.py` (tested_by); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `vec` (`function` [L6-L7]): Creates a 3D SimpleNamespace vector fixture for carrot-pursuit tests.
  - `state` (`function` [L10-L12]): Builds a minimal quadrotor state fixture with position, velocity, and identity orientation.
  - `controller` (`function` [L15-L18]): Instantiates a CarrotController configured with loaded gains for unit tests.
  - `test_on_the_line_still_flies_straight_along_it` (`function` [L21-L25]): Asserts CarrotController commands motion straight along the line when the drone has zero cross-track error.
  - `test_off_the_line_steers_back_toward_the_target` (`function` [L28-L33]): Asserts CarrotController steers laterally back toward the target corridor when offset from the line.
- **Lesson Overview**: Unit tests verifying CarrotController flies straight along the target line and steers back toward it when offset.

#### `app/test/test_config.py`

- **Complexity**: `complex` | **Tags**: test, physics, validation, quadrotor
- **Summary**: Physics and QuadConfig validation suite checking mixer invertibility, hover equilibrium, step response, and rotor saturation.
- **Outgoing Dependencies**: exports -> `check_static_fields` (app/test/test_config.py); exports -> `check_mixer_invertibility` (app/test/test_config.py); exports -> `check_hover_equilibrium` (app/test/test_config.py); exports -> `check_mixer_roundtrip` (app/test/test_config.py); exports -> `check_hover_stability` (app/test/test_config.py); exports -> `check_step_response` (app/test/test_config.py); exports -> `check_saturation` (app/test/test_config.py); exports -> `test_configuration` (app/test/test_config.py); exports -> `test` (app/test/test_config.py); imports -> `__init__.py`; imports -> `angle_style_methods.py`; imports -> `drone.py`; imports -> `drone_params.py`
- **Used By**: `angle_style_methods.py` (tested_by); `drone.py` (tested_by); `drone_params.py` (tested_by); `README.md` (README.md) (documents); `pyproject.toml` (pyproject.toml) (configures); `mlops_pipeline.md` (future/mlops_pipeline.md) (documents); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `_pass` (`function` [L13-L14]): Prints a formatted PASS status line for a configuration check.
  - `_fail` (`function` [L17-L18]): Prints a formatted FAIL status line with failure details for a configuration check.
  - `_warn` (`function` [L21-L22]): Prints a formatted WARN status line with diagnostic details for a configuration check.
  - `check_static_fields` (`function` [L27-L75]): Validates positivity and physical consistency of QuadConfig mass, inertia, arm length, thrust, and rotor constants.
  - `check_mixer_invertibility` (`function` [L78-L98]): Verifies that the rotor allocation mixer matrix is full-rank and well-conditioned.
  - `check_hover_equilibrium` (`function` [L101-L116]): Checks that mixer_inversion at hover thrust produces valid rotor RPMs matching theoretical equilibrium.
  - `check_mixer_roundtrip` (`function` [L119-L145]): Verifies mixer_inversion followed by mixer reconstructs the desired thrust and torque commands.
  - `check_hover_stability` (`function` [L148-L187]): Simulates 2 seconds of open-loop hover and verifies minimal vertical drift and zero angular divergence.
  - `check_step_response` (`function` [L190-L226]): Applies a small constant roll torque step and checks that roll response remains bounded and correctly signed.
  - `check_saturation` (`function` [L229-L244]): Confirms hover RPM leaves sufficient actuator headroom below max_rpm.
  - `test_configuration` (`function` [L249-L286]): Runs the full suite of physics and equilibrium checks against a QuadConfig instance.
  - `test` (`function` [L292-L302]): Pytest entry point running test_configuration on the default QuadConfig and asserting all checks pass.
- **Lesson Overview**: Physics and QuadConfig validation suite checking mixer invertibility, hover equilibrium, step response, and rotor saturation.

#### `app/test/test_datagen_config.py`

- **Complexity**: `moderate` | **Tags**: test, datagen, configuration, validation
- **Summary**: Verifies pinned DatagenConfig invariants including tier frame rates, range buckets, shutter limits, crop bounds, and AOV separation.
- **Outgoing Dependencies**: imports -> `config.py`
- **Used By**: `config.py` (tested_by); `implementation_guide.md` (app/datagen/implementation_guide.md) (documents); `plan.md` (app/datagen/plan.md) (documents)
- **Contained Symbols**:
  - `test_frames_per_clip_follow_tier_fps` (`function` [L23-L25]): Verifies that frames per clip follow tier fps.
  - `test_tier_range_bounds` (`function` [L28-L30]): Verifies that tier range bounds.
  - `test_buckets_contiguous_and_cover_the_band` (`function` [L33-L37]): Verifies that buckets contiguous and cover the band.
  - `test_bucket_weights_match_buckets_and_sum_to_one` (`function` [L40-L42]): Verifies that bucket weights match buckets and sum to one.
  - `test_clip_counts_per_bucket_are_whole_clips` (`function` [L45-L48]): Verifies that clip counts per bucket are whole clips.
  - `test_train_crop_fits_native_without_upscaling` (`function` [L51-L57]): Verifies that train crop fits native without upscaling.
  - `test_heavy_aovs_only_on_the_ir_camera` (`function` [L60-L66]): Verifies that heavy aovs only on the ir camera.
  - `test_class_ids_dense_and_complete` (`function` [L69-L71]): Verifies that class ids dense and complete.
  - `test_quad_span_matches_the_threat_band` (`function` [L74-L76]): Verifies that quad span matches the threat band.
  - `test_background_mix_not_shared_between_instances` (`function` [L79-L88]): Verifies that background mix not shared between instances.
  - `test_shutter_never_exceeds_frame_period` (`function` [L91-L95]): Verifies that shutter never exceeds frame period.
  - `test_shutter_inside_frame_period_is_kept` (`function` [L98-L100]): Verifies that shutter inside frame period is kept.
  - `test_unknown_tier_rejected` (`function` [L103-L105]): Verifies that unknown tier rejected.
  - `test_inverted_shutter_range_rejected` (`function` [L108-L110]): Verifies that inverted shutter range rejected.
- **Lesson Overview**: Verifies pinned DatagenConfig invariants including tier frame rates, range buckets, shutter limits, crop bounds, and AOV separation.

#### `app/test/test_distance_buckets.py`

- **Complexity**: `simple` | **Tags**: test, curriculum, distance-buckets, time-budget
- **Summary**: Tests parsing, weight normalization, validation, and per-episode time-bonus budget calculation for distance curriculum buckets.
- **Outgoing Dependencies**: imports -> `distance_buckets.py`
- **Used By**: `distance_buckets.py` (tested_by); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `test_default_buckets_parse_to_three_ranges` (`function` [L11-L16]): Verifies DEFAULT_BUCKETS parses into the three expected distance ranges and sampling weights.
  - `test_parse_buckets_accepts_optional_weights_and_whitespace` (`function` [L19-L23]): Verifies parse_buckets handles whitespace, omitted weights defaulting to 1.0, and disabled specifications.
  - `test_parse_buckets_rejects_bad_items` (`function` [L26-L32]): Asserts parse_buckets raises ValueError on invalid ranges, non-positive weights, and malformed tokens.
  - `test_describe_buckets_normalises_weights` (`function` [L35-L36]): Verifies describe_buckets formats human-readable percentage summaries from unnormalized weights.
  - `test_time_bonus_budget_follows_distance_and_clamps` (`function` [L39-L43]): Checks time_bonus_budget_s scales distance by speed, clamps to [min_s, max_s], and returns None when speed <= 0.
- **Lesson Overview**: Tests parsing, weight normalization, validation, and per-episode time-bonus budget calculation for distance curriculum buckets.

#### `app/test/test_export_yolo.py`

- **Complexity**: `moderate` | **Tags**: test, datagen, yolo-export, validation
- **Summary**: Tests YOLO crop origin tables, native-to-crop box remapping, edge clipping, drop reason accounting, and deterministic file output.
- **Outgoing Dependencies**: imports -> `config.py`; imports -> `export_yolo.py`
- **Used By**: `export_yolo.py` (tested_by); `docs.md` (app/datagen/docs.md) (documents)
- **Contained Symbols**:
  - `_window` (`function` [L34-L35]): Pytest fixture providing shared setup (`_window`) for test_export_yolo tests.
  - `_cfg` (`function` [L38-L39]): Pytest fixture providing shared setup (`_cfg`) for test_export_yolo tests.
  - `_labels` (`function` [L42-L47]): Pytest fixture providing shared setup (`_labels`) for test_export_yolo tests.
  - `test_crop_origin_matches_the_pinned_table` (`function` [L51-L52]): Verifies that crop origin matches the pinned table.
  - `test_crop_origin_refuses_an_upscale` (`function` [L55-L57]): Verifies that crop origin refuses an upscale.
  - `test_crop_origin_refuses_a_half_pixel_margin` (`function` [L60-L62]): Verifies that crop origin refuses a half pixel margin.
  - `test_crop_origin_rejects_non_positive_crop` (`function` [L65-L67]): Verifies that crop origin rejects non positive crop.
  - `test_centre_box_stays_at_the_centre` (`function` [L71-L81]): Verifies that centre box stays at the centre.
  - `test_round_trip_returns_the_original_box` (`function` [L84-L94]): Verifies that round trip returns the original box.
  - `test_box_cut_by_the_crop_edge_is_recentred_on_what_survives` (`function` [L97-L103]): Verifies that box cut by the crop edge is recentred on what survives.
  - `test_centre_outside_the_crop_is_dropped` (`function` [L106-L110]): Verifies that centre outside the crop is dropped.
  - `test_centre_exactly_on_the_far_edge_is_outside` (`function` [L113-L118]): Verifies that centre exactly on the far edge is outside.
  - `test_box_under_two_pixels_is_dropped` (`function` [L121-L125]): Verifies that box under two pixels is dropped.
  - `test_zero_size_and_nan_are_invalid` (`function` [L128-L131]): Verifies that zero size and nan are invalid.
  - `test_nothing_is_dropped_when_every_box_fits` (`function` [L134-L139]): Verifies that nothing is dropped when every box fits.
  - `test_boxes_are_written_in_yolo_text_format` (`function` [L142-L150]): Verifies that boxes are written in yolo text format.
  - `test_frames_without_boxes_get_empty_files` (`function` [L153-L159]): Verifies that frames without boxes get empty files.
  - `test_dropped_boxes_are_counted_by_reason` (`function` [L162-L170]): Verifies that dropped boxes are counted by reason.
  - `test_npz_file_and_column_mapping_agree` (`function` [L173-L187]): Verifies that npz file and column mapping agree.
  - `test_output_is_deterministic` (`function` [L190-L196]): Verifies that output is deterministic.
  - `test_frame_beyond_n_frames_is_rejected` (`function` [L199-L202]): Verifies that frame beyond n frames is rejected.
  - `test_native_pixels_matches_the_normalised_box` (`function` [L205-L208]): Verifies that native pixels matches the normalised box.
- **Lesson Overview**: Tests YOLO crop origin tables, native-to-crop box remapping, edge clipping, drop reason accounting, and deterministic file output.

#### `app/test/test_forest.py`

- **Complexity**: `complex` | **Tags**: test, datagen, forest-background, validation
- **Summary**: Tests the 20% forest background share, behind/emerge tree placement patterns, canopy thermal contrast, and streamed forest metadata.
- **Outgoing Dependencies**: imports -> `assets.py`; imports -> `config.py`; imports -> `generate.py`; imports -> `rig.py`; imports -> `terrain_builder.py`
- **Used By**: `rig.py` (tested_by); `generate.py` (tested_by); `docs.md` (app/datagen/docs.md) (documents)
- **Contained Symbols**:
  - `terrain` (`function` [L29-L30]): Pytest fixture providing shared setup (`terrain`) for test_forest tests.
  - `test_background_mix_includes_equal_forest_share` (`function` [L33-L37]): Verifies that background mix includes equal forest share.
  - `test_forest_placement_and_patterns_behind_or_emerge` (`function` [L42-L69]): Verifies that forest placement and patterns behind or emerge.
  - `test_daytime_sky_equirect_is_always_blue` (`function` [L72-L82]): Verifies that daytime sky equirect is always blue.
  - `test_forest_behind_and_emerge_trajectories_and_crop` (`function` [L86-L126]): Verifies that forest behind and emerge trajectories and crop.
  - `test_synthetic_backend_renders_and_clears_forest_trees` (`function` [L129-L162]): Verifies that synthetic backend renders and clears forest trees.
  - `test_stream_clip_to_disk_writes_forest_metadata` (`function` [L165-L193]): Verifies that stream clip to disk writes forest metadata.
  - `test_tree_thermal_signature_is_cooler_than_drone_and_sunlit_rock` (`function` [L196-L243]): Verifies that tree thermal signature is cooler than drone and sunlit rock.
- **Lesson Overview**: Tests the 20% forest background share, behind/emerge tree placement patterns, canopy thermal contrast, and streamed forest metadata.

#### `app/test/test_generate.py`

- **Complexity**: `moderate` | **Tags**: test, datagen, clip-generator, validation
- **Summary**: Tests stratified clip sampling, 95% crop containment simulation, track feature extraction, clip bundle writing, sharding, and pilot audits.
- **Outgoing Dependencies**: imports -> `assets.py`; imports -> `config.py`; imports -> `generate.py`; imports -> `rig.py`; imports -> `terrain_builder.py`
- **Used By**: `generate.py` (tested_by); `docs.md` (app/datagen/docs.md) (documents)
- **Contained Symbols**:
  - `flat_ground` (`function` [L27-L28]): Pytest fixture providing shared setup (`flat_ground`) for test_generate tests.
  - `catalog` (`function` [L32-L33]): Pytest fixture providing shared setup (`catalog`) for test_generate tests.
  - `test_sample_clip_spec_stratifies_range_buckets_and_assigns_sector_split` (`function` [L36-L44]): Verifies that sample clip spec stratifies range buckets and assigns sector split.
  - `test_simulate_clip_frames_enforces_95_percent_crop_containment` (`function` [L47-L58]): Verifies that simulate clip frames enforces 95 percent crop containment.
  - `test_compute_track_features_captures_motion_and_hotspots` (`function` [L61-L80]): Verifies that compute track features captures motion and hotspots.
  - `test_write_clip_bundle_creates_all_deliverables_on_disk` (`function` [L83-L117]): Verifies that write clip bundle creates all deliverables on disk.
  - `test_parse_shard_and_sharded_dataset_generation` (`function` [L120-L140]): Verifies that parse shard and sharded dataset generation.
  - `test_milestone_d_benchmark_and_pilot_audit` (`function` [L143-L170]): Verifies that milestone d benchmark and pilot audit.
  - `test_approach_los_under_30_deg_and_bird_flocks_1_to_15` (`function` [L173-L182]): Verifies that approach los under 30 deg and bird flocks 1 to 15.
- **Lesson Overview**: Tests stratified clip sampling, 95% crop containment simulation, track feature extraction, clip bundle writing, sharding, and pilot audits.

#### `app/test/test_inbound.py`

- **Complexity**: `complex` | **Tags**: test, datagen, inbound-trajectory, validation
- **Summary**: Tests inbound drone approach trajectory gates, failure rejection on flyby/misalignment, IR canopy/ground texturing, and tree grounding verification.
- **Outgoing Dependencies**: imports -> `config.py`; imports -> `generate.py`; imports -> `inbound.py`; imports -> `ir_composite.py`; imports -> `rig.py`; imports -> `terrain_builder.py`; depends_on -> `tree_verify.py`
- **Used By**: `inbound.py` (tested_by); `tree_verify.py` (tested_by)
- **Contained Symbols**:
  - `_flat_ground` (`function` [L37-L39]): Pytest fixture providing shared setup (`_flat_ground`) for test_inbound tests.
  - `test_inbound_trajectory_passes_all_gates` (`function` [L43-L68]): Verifies that inbound trajectory passes all gates.
  - `test_verify_inbound_rejects_sideways_flyby` (`function` [L71-L86]): Verifies that verify inbound rejects sideways flyby.
  - `test_verify_inbound_rejects_roll_and_yaw_misalignment` (`function` [L89-L111]): Verifies that verify inbound rejects roll and yaw misalignment.
  - `test_inbound_forest_layout_constraints` (`function` [L114-L140]): Verifies that inbound forest layout constraints.
  - `test_ir_canopy_noise_trunk_warmth_and_ground_texture` (`function` [L143-L180]): Verifies that ir canopy noise trunk warmth and ground texture.
  - `test_render_inbound_verified_clip_end_to_end` (`function` [L183-L208]): Verifies that render inbound verified clip end to end.
  - `test_tree_verification_passes_clean_layout_and_rejects_broken` (`function` [L211-L237]): Verifies that tree verification passes clean layout and rejects broken.
- **Lesson Overview**: Tests inbound drone approach trajectory gates, failure rejection on flyby/misalignment, IR canopy/ground texturing, and tree grounding verification.

#### `app/test/test_ir_composite.py`

- **Complexity**: `moderate` | **Tags**: test, datagen, ir-compositor, validation
- **Summary**: Tests core LWIR compositor claims including thermal contrast, dawn crossover, NETD/FPN noise, fixed-gain white-hot mapping, shimmer, and visibility extinction.
- **Outgoing Dependencies**: imports -> `ir_composite.py`
- **Used By**: `ir_composite.py` (tested_by)
- **Contained Symbols**:
  - `_compose` (`function` [L24-L36]): Pytest fixture providing shared setup (`_compose`) for test_ir_composite tests.
  - `test_output_shape_and_dtype` (`function` [L39-L45]): Verifies that output shape and dtype.
  - `test_rotor_reads_brighter_than_bird_torso` (`function` [L48-L54]): Verifies that rotor reads brighter than bird torso.
  - `test_sky_is_colder_than_sunlit_ground` (`function` [L57-L60]): Verifies that sky is colder than sunlit ground.
  - `test_thermal_crossover_at_dawn` (`function` [L63-L68]): Verifies that thermal crossover at dawn.
  - `test_netd_lands_in_the_temperature_domain` (`function` [L71-L77]): Verifies that netd lands in the temperature domain.
  - `test_fpn_is_applied_once_not_per_frame` (`function` [L80-L94]): Verifies that fpn is applied once not per frame.
  - `test_same_seed_is_identical_and_other_seed_differs` (`function` [L97-L102]): Verifies that same seed is identical and other seed differs.
  - `test_fixed_gain_no_auto_agc` (`function` [L105-L111]): Verifies that fixed gain no auto agc.
  - `test_shimmer_only_above_300mm_focal` (`function` [L114-L119]): Verifies that shimmer only above 300mm focal.
  - `test_extinction_scales_with_visibility` (`function` [L122-L125]): Verifies that extinction scales with visibility.
  - `test_shape_mismatch_rejected` (`function` [L128-L131]): Verifies that shape mismatch rejected.
  - `test_default_material_table_covers_the_demo_scene` (`function` [L134-L139]): Verifies that default material table covers the demo scene.
- **Lesson Overview**: Tests core LWIR compositor claims including thermal contrast, dawn crossover, NETD/FPN noise, fixed-gain white-hot mapping, shimmer, and visibility extinction.

#### `app/test/test_los_np.py`

- **Complexity**: `simple` | **Tags**: test, los-controller, differential-test, control
- **Summary**: Differential tests verifying the NumPy LOS controller matches the PyTorch LOS controller and enforces isotropic tilt clamping.
- **Outgoing Dependencies**: exports -> `test_velocity_to_action_matches_torch` (app/test/test_los_np.py); exports -> `test_tilt_clamp_is_isotropic` (app/test/test_los_np.py); exports -> `test_chase_and_hold_match_torch` (app/test/test_los_np.py); imports -> `__init__.py`; imports -> `los.py`; imports -> `los_np.py`
- **Used By**: `los.py` (tested_by); `los_np.py` (tested_by)
- **Contained Symbols**:
  - `_case` (`function` [L10-L14]): Generates randomized batched position, velocity, and target tensors in both NumPy and PyTorch formats.
  - `test_velocity_to_action_matches_torch` (`function` [L17-L26]): Verifies NumPy velocity_to_action matches the PyTorch implementation across random states.
  - `test_tilt_clamp_is_isotropic` (`function` [L29-L43]): Checks that velocity_to_action enforces isotropic circular tilt clamping on diagonal velocity errors.
  - `test_chase_and_hold_match_torch` (`function` [L46-L52]): Verifies NumPy chase_velocity and hold_velocity outputs agree with their PyTorch counterparts.
- **Lesson Overview**: Differential tests verifying the NumPy LOS controller matches the PyTorch LOS controller and enforces isotropic tilt clamping.

#### `app/test/test_mountains.py`

- **Complexity**: `moderate` | **Tags**: test, datagen, mountain-background, validation
- **Summary**: Tests the 20% mountain background share, behind-target crag placement, valley-to-peak crop containment, and mountain clip metadata.
- **Outgoing Dependencies**: imports -> `assets.py`; imports -> `config.py`; imports -> `generate.py`; imports -> `ir_composite.py`; imports -> `rig.py`; imports -> `terrain_builder.py`
- **Used By**: `rig.py` (tested_by); `generate.py` (tested_by); `docs.md` (app/datagen/docs.md) (documents)
- **Contained Symbols**:
  - `terrain` (`function` [L32-L33]): Pytest fixture providing shared setup (`terrain`) for test_mountains tests.
  - `test_background_mix_is_equal_20_percent_five_way` (`function` [L36-L45]): Verifies that background mix is equal 20 percent five way.
  - `test_mountain_crags_spawn_strictly_behind_drone` (`function` [L48-L62]): Verifies that mountain crags spawn strictly behind drone.
  - `test_mountains_valley_to_peak_crop_containment_at_30fps` (`function` [L65-L103]): Verifies that mountains valley to peak crop containment at 30fps.
  - `test_synthetic_backend_renders_and_clears_mountains` (`function` [L106-L135]): Verifies that synthetic backend renders and clears mountains.
  - `test_stream_clip_to_disk_writes_mountain_metadata` (`function` [L138-L167]): Verifies that stream clip to disk writes mountain metadata.
- **Lesson Overview**: Tests the 20% mountain background share, behind-target crag placement, valley-to-peak crop containment, and mountain clip metadata.

#### `app/test/test_movements.py`

- **Complexity**: `moderate` | **Tags**: test, datagen, trajectories, validation
- **Summary**: Tests bounded movement basis functions, profile loading, axis-locked trajectories, 30 fps crop containment, and inbound line-of-sight angles.
- **Outgoing Dependencies**: imports -> `config.py`; imports -> `generate.py`; imports -> `movements.py`; imports -> `rig.py`; imports -> `terrain_builder.py`
- **Used By**: `movements.py` (tested_by); `generate.py` (tested_by); `docs.md` (app/datagen/docs.md) (documents)
- **Contained Symbols**:
  - `terrain` (`function` [L21-L22]): Pytest fixture providing shared setup (`terrain`) for test_movements tests.
  - `test_all_movement_basis_curves_stay_bounded` (`function` [L25-L35]): Verifies that all movement basis curves stay bounded.
  - `test_bumps_in_movements_json_are_softened` (`function` [L38-L44]): Verifies that bumps in movements json are softened.
  - `test_every_json_profile_evaluates_cleanly_at_30fps` (`function` [L48-L62]): Verifies that every json profile evaluates cleanly at 30fps.
  - `test_axis_locked_trajectories_keep_locked_axes_constant` (`function` [L76-L102]): Verifies that axis locked trajectories keep locked axes constant.
  - `test_planar_log_climb_draws_log_curve_in_yz_plane` (`function` [L105-L127]): Verifies that planar log climb draws log curve in yz plane.
  - `test_invalid_lock_axes_rejected` (`function` [L130-L135]): Verifies that invalid lock axes rejected.
  - `test_30fps_tier2_crop_containment_across_all_buckets_and_terrain` (`function` [L138-L174]): Verifies that 30fps tier2 crop containment across all buckets and terrain.
  - `test_all_clips_fly_toward_camera_within_0_to_30_deg_los` (`function` [L177-L211]): Verifies that all clips fly toward camera within 0 to 30 deg los.
- **Lesson Overview**: Tests bounded movement basis functions, profile loading, axis-locked trajectories, 30 fps crop containment, and inbound line-of-sight angles.

#### `app/test/test_rc_reward.py`

- **Complexity**: `moderate` | **Tags**: test, unit-test, angle-reward, zone-dwell
- **Summary**: Unit tests for angle_reward_rc covering closing potential, zone dwell hits, post-hit windows, threat interception, and smoothstep LOS bands.
- **Outgoing Dependencies**: imports -> `angle_reward_rc.py`; exports -> `run` (app/test/test_rc_reward.py); exports -> `test_closing_and_retreat` (app/test/test_rc_reward.py); exports -> `test_potential_telescopes` (app/test/test_rc_reward.py); exports -> `test_hover_and_timeout` (app/test/test_rc_reward.py); exports -> `test_zone_entry_then_hold_hit` (app/test/test_rc_reward.py); exports -> `test_post_hit_window` (app/test/test_rc_reward.py); exports -> `test_intercepted_beats_hit` (app/test/test_rc_reward.py); exports -> `test_attitude_limits` (app/test/test_rc_reward.py); exports -> `test_zone_timer_features` (app/test/test_rc_reward.py); exports -> `test_axis_progress` (app/test/test_rc_reward.py); exports -> `test_los_term` (app/test/test_rc_reward.py); exports -> `_smoothstep_ref` (app/test/test_rc_reward.py); exports -> `los_penalty` (app/test/test_rc_reward.py); exports -> `test_los_penalty_bands` (app/test/test_rc_reward.py)
- **Used By**: `angle_reward_rc.py` (tested_by); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `run` (`function` [L10-L20]): Invokes compute_reward_rc on a single test environment with configurable kinematics and flags.
  - `test_closing_and_retreat` (`function` [L23-L27]): Unit test verifying that closing and retreat.
  - `test_potential_telescopes` (`function` [L30-L33]): Unit test verifying that potential telescopes.
  - `test_hover_and_timeout` (`function` [L36-L41]): Unit test verifying that hover and timeout.
  - `test_zone_entry_then_hold_hit` (`function` [L44-L54]): Unit test verifying that zone entry then hold hit.
  - `test_post_hit_window` (`function` [L57-L76]): Unit test verifying that post hit window.
  - `test_intercepted_beats_hit` (`function` [L79-L83]): Unit test verifying that intercepted beats hit.
  - `test_attitude_limits` (`function` [L86-L91]): Unit test verifying that attitude limits.
  - `test_zone_timer_features` (`function` [L94-L101]): Unit test verifying that zone timer features.
  - `test_axis_progress` (`function` [L104-L122]): Unit test verifying that axis progress.
  - `test_los_term` (`function` [L125-L142]): Unit test verifying that los term.
  - `_smoothstep_ref` (`function` [L145-L147]): Reference scalar smoothstep implementation used to verify angle_reward_rc LOS band interpolation.
  - `los_penalty` (`function` [L150-L161]): Computes the isolated LOS penalty contribution from compute_reward_rc at a given velocity angle and speed.
  - `test_los_penalty_bands` (`function` [L164-L175]): Unit test verifying that los penalty bands.
- **Lesson Overview**: Unit tests for angle_reward_rc covering closing potential, zone dwell hits, post-hit windows, threat interception, and smoothstep LOS bands.

#### `app/test/test_rc_terminals.py`

- **Complexity**: `moderate` | **Tags**: test, parity-test, terminal-check, angle-reward
- **Summary**: Verifies parity between record_run._RCTerminalChecker and angle_reward_rc/acro_reward_v1 terminal hit, dwell, tilt, hover, and OOB rules.
- **Outgoing Dependencies**: imports -> `record_run.py`; imports -> `angle_reward_rc.py`; exports -> `_step` (app/test/test_rc_terminals.py); exports -> `test_dwell_hit_then_post_hit_window` (app/test/test_rc_terminals.py); exports -> `test_dwell_resets_when_leaving_the_zone` (app/test/test_rc_terminals.py); exports -> `test_zero_post_hit_window_ends_on_the_hit` (app/test/test_rc_terminals.py); exports -> `test_tilt_maps_to_the_trainers_roll_bucket` (app/test/test_rc_terminals.py); exports -> `test_crash_during_the_post_hit_window_keeps_the_hit_scored` (app/test/test_rc_terminals.py); exports -> `test_hover_terminates_after_the_limit` (app/test/test_rc_terminals.py); exports -> `test_oob_uses_the_trained_radius_and_floor` (app/test/test_rc_terminals.py); exports -> `test_zone_timer_progress_uses_the_trained_radius` (app/test/test_rc_terminals.py); exports -> `test_tilt_from_quat` (app/test/test_rc_terminals.py); exports -> `test_segment_min_dist` (app/test/test_rc_terminals.py); exports -> `test_acro_rule_counts_the_first_step_inside` (app/test/test_rc_terminals.py); exports -> `test_acro_rule_counts_a_swept_crossing` (app/test/test_rc_terminals.py)
- **Used By**: `record_run.py` (tested_by); `angle_reward_rc.py` (tested_by); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `_step` (`function` [L20-L22]): Advances _RCTerminalChecker by one policy step with supplied kinematics and position.
  - `test_dwell_hit_then_post_hit_window` (`function` [L25-L35]): Unit test verifying that dwell hit then post hit window.
  - `test_dwell_resets_when_leaving_the_zone` (`function` [L38-L46]): Unit test verifying that dwell resets when leaving the zone.
  - `test_zero_post_hit_window_ends_on_the_hit` (`function` [L49-L55]): Unit test verifying that zero post hit window ends on the hit.
  - `test_tilt_maps_to_the_trainers_roll_bucket` (`function` [L58-L69]): Unit test verifying that tilt maps to the trainers roll bucket.
  - `test_crash_during_the_post_hit_window_keeps_the_hit_scored` (`function` [L72-L79]): Unit test verifying that crash during the post hit window keeps the hit scored.
  - `test_hover_terminates_after_the_limit` (`function` [L82-L87]): Unit test verifying that hover terminates after the limit.
  - `test_oob_uses_the_trained_radius_and_floor` (`function` [L90-L98]): Unit test verifying that oob uses the trained radius and floor.
  - `test_zone_timer_progress_uses_the_trained_radius` (`function` [L101-L108]): Unit test verifying that zone timer progress uses the trained radius.
  - `test_tilt_from_quat` (`function` [L111-L114]): Unit test verifying that tilt from quat.
  - `test_segment_min_dist` (`function` [L117-L120]): Unit test verifying that segment min dist.
  - `test_acro_rule_counts_the_first_step_inside` (`function` [L123-L131]): Unit test verifying that acro rule counts the first step inside.
  - `test_acro_rule_counts_a_swept_crossing` (`function` [L134-L142]): Unit test verifying that acro rule counts a swept crossing.
  - `test_acro_rule_skips_the_swept_test_on_the_first_step` (`function` [L145-L150]): Unit test verifying that acro rule skips the swept test on the first step.
  - `test_acro_rule_crash_beats_a_hit_on_the_same_step` (`function` [L153-L158]): Unit test verifying that acro rule crash beats a hit on the same step.
  - `test_trained_rule_still_needs_the_dwell` (`function` [L161-L165]): Unit test verifying that trained rule still needs the dwell.
- **Lesson Overview**: Verifies parity between record_run._RCTerminalChecker and angle_reward_rc/acro_reward_v1 terminal hit, dwell, tilt, hover, and OOB rules.

#### `app/test/test_reward_proportion.py`

- **Complexity**: `moderate` | **Tags**: test, unit-test, reward-scaling, proportion
- **Summary**: Verifies per-leg reward scaling invariants in proportion.py across acro and angle configs while keeping pure compute functions untouched.
- **Outgoing Dependencies**: imports -> `acro_reward_v1.py`; imports -> `acro_reward_v2.py`; imports -> `angle_reward_qv2.py`; imports -> `angle_reward_rc.py`; imports -> `proportion.py`; exports -> `_close` (app/test/test_reward_proportion.py); exports -> `test_leg_steps_is_the_physical_flight_time` (app/test/test_reward_proportion.py); exports -> `test_leg_steps_clamps_both_ends` (app/test/test_reward_proportion.py); exports -> `test_per_step_terms_total_one_leg_at_any_distance` (app/test/test_reward_proportion.py); exports -> `test_terminals_are_paid_once_so_they_are_the_leg_value` (app/test/test_reward_proportion.py); exports -> `test_miss_costs_the_leg_value_at_the_edge_of_the_radius` (app/test/test_reward_proportion.py); exports -> `test_attempt_beats_giving_up_by_default` (app/test/test_reward_proportion.py); exports -> `test_zero_means_off_and_stays_off` (app/test/test_reward_proportion.py); exports -> `test_auto_scale_false_returns_the_config_untouched` (app/test/test_reward_proportion.py); exports -> `test_from_overrides_accepts_the_new_fields` (app/test/test_reward_proportion.py)
- **Used By**: `acro_reward_v1.py` (tested_by); `acro_reward_v2.py` (tested_by); `angle_reward_qv2.py` (tested_by); `angle_reward_rc.py` (tested_by); `proportion.py` (tested_by); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `_close` (`function` [L15-L16]): Asserts two numeric values match within tolerance.
  - `test_leg_steps_is_the_physical_flight_time` (`function` [L19-L25]): Unit test verifying that leg steps is the physical flight time.
  - `test_leg_steps_clamps_both_ends` (`function` [L28-L35]): Unit test verifying that leg steps clamps both ends.
  - `test_per_step_terms_total_one_leg_at_any_distance` (`function` [L38-L48]): Unit test verifying that per step terms total one leg at any distance.
  - `test_terminals_are_paid_once_so_they_are_the_leg_value` (`function` [L51-L61]): Unit test verifying that terminals are paid once so they are the leg value.
  - `test_miss_costs_the_leg_value_at_the_edge_of_the_radius` (`function` [L64-L68]): Unit test verifying that miss costs the leg value at the edge of the radius.
  - `test_attempt_beats_giving_up_by_default` (`function` [L71-L80]): Unit test verifying that attempt beats giving up by default.
  - `test_zero_means_off_and_stays_off` (`function` [L83-L89]): Unit test verifying that zero means off and stays off.
  - `test_auto_scale_false_returns_the_config_untouched` (`function` [L92-L97]): Unit test verifying that auto scale false returns the config untouched.
  - `test_from_overrides_accepts_the_new_fields` (`function` [L100-L104]): Unit test verifying that from overrides accepts the new fields.
  - `test_fill_accepts_scalars_and_per_env_tensors` (`function` [L107-L112]): Unit test verifying that fill accepts scalars and per env tensors.
  - `test_compute_functions_stay_pure` (`function` [L115-L124]): Unit test verifying that compute functions stay pure.
  - `run_all` (`function` [L127-L132]): Runs all test_* functions defined in test_reward_proportion.py sequentially without requiring pytest.
- **Lesson Overview**: Verifies per-leg reward scaling invariants in proportion.py across acro and angle configs while keeping pure compute functions untouched.

#### `app/test/test_reward_v3.py`

- **Complexity**: `moderate` | **Tags**: test, unit-test, acro-reward, speed-profile
- **Summary**: Unit and fake-env installer tests for acro_reward_v3 covering speed profiles, line-of-sight speed shortfall, cross-track, and attitude ramps.
- **Outgoing Dependencies**: imports -> `acro_reward_v3.py`; exports -> `_close` (app/test/test_reward_v3.py); exports -> `_cfg` (app/test/test_reward_v3.py); exports -> `test_profile_is_brake_limited_and_capped_at_the_target` (app/test/test_reward_v3.py); exports -> `test_profile_defaults_are_physically_flyable` (app/test/test_reward_v3.py); exports -> `test_profile_can_brake_to_a_crossing_speed_not_a_stop` (app/test/test_reward_v3.py); exports -> `_speed` (app/test/test_reward_v3.py); exports -> `test_speed_charges_the_full_leg_when_standing_still` (app/test/test_reward_v3.py); exports -> `test_speed_is_paid_off_by_flying_at_the_target` (app/test/test_reward_v3.py); exports -> `test_speed_only_counts_the_line_of_sight_component` (app/test/test_reward_v3.py); exports -> `test_speed_brakes_near_the_target` (app/test/test_reward_v3.py); exports -> `test_speed_end_speed_charges_the_final_creep` (app/test/test_reward_v3.py); exports -> `test_speed_gate_and_off_switch` (app/test/test_reward_v3.py); exports -> `test_speed_is_per_env_and_one_dimensional` (app/test/test_reward_v3.py); exports -> `_line` (app/test/test_reward_v3.py)
- **Used By**: `acro_reward_v3.py` (tested_by); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `_close` (`function` [L13-L14]): Asserts two numeric values match within tolerance.
  - `_cfg` (`function` [L17-L18]): Creates an acro reward config instance from keyword overrides.
  - `test_profile_is_brake_limited_and_capped_at_the_target` (`function` [L23-L28]): Unit test verifying that profile is brake limited and capped at the target.
  - `test_profile_defaults_are_physically_flyable` (`function` [L31-L34]): Unit test verifying that profile defaults are physically flyable.
  - `test_profile_can_brake_to_a_crossing_speed_not_a_stop` (`function` [L37-L45]): Unit test verifying that profile can brake to a crossing speed not a stop.
  - `_speed` (`function` [L50-L55]): Evaluates compute_speed_track_term on a single test environment.
  - `test_speed_charges_the_full_leg_when_standing_still` (`function` [L58-L63]): Unit test verifying that speed charges the full leg when standing still.
  - `test_speed_is_paid_off_by_flying_at_the_target` (`function` [L66-L70]): Unit test verifying that speed is paid off by flying at the target.
  - `test_speed_only_counts_the_line_of_sight_component` (`function` [L73-L77]): Unit test verifying that speed only counts the line of sight component.
  - `test_speed_brakes_near_the_target` (`function` [L80-L84]): Unit test verifying that speed brakes near the target.
  - `test_speed_end_speed_charges_the_final_creep` (`function` [L87-L95]): Unit test verifying that speed end speed charges the final creep.
  - `test_speed_gate_and_off_switch` (`function` [L98-L101]): Unit test verifying that speed gate and off switch.
  - `test_speed_is_per_env_and_one_dimensional` (`function` [L104-L112]): Unit test verifying that speed is per env and one dimensional.
  - `_line` (`function` [L117-L120]): Evaluates compute_line_term on a single test environment.
  - `test_line_is_off_by_default_and_free_on_the_line` (`function` [L123-L126]): Unit test verifying that line is off by default and free on the line.
  - `test_line_charges_cross_track_and_saturates_at_line_ref` (`function` [L129-L133]): Unit test verifying that line charges cross track and saturates at line ref.
  - `test_line_counts_only_the_perpendicular_offset` (`function` [L136-L145]): Unit test verifying that line counts only the perpendicular offset.
  - `_att` (`function` [L150-L151]): Evaluates compute_attitude_term at a specified tilt angle in degrees.
  - `test_attitude_is_off_by_default_and_below_the_soft_angle` (`function` [L154-L157]): Unit test verifying that attitude is off by default and below the soft angle.
  - `test_attitude_ramps_from_soft_to_the_hard_cap` (`function` [L160-L169]): Unit test verifying that attitude ramps from soft to the hard cap.
  - `test_overrides_accept_every_new_field` (`function` [L174-L180]): Unit test verifying that overrides accept every new field.
  - `test_unknown_override_is_refused` (`function` [L183-L188]): Unit test verifying that unknown override is refused.
  - `_fake_env` (`function` [L193-L216]): Builds a lightweight SimpleNamespace mock of an Isaac Lab environment for testing reward installers.
  - `test_installer_runs_and_charges_the_slow_env_only` (`function` [L219-L238]): Unit test verifying that installer runs and charges the slow env only.
  - `test_stats_include_the_three_new_keys` (`function` [L241-L252]): Unit test verifying that stats include the three new keys.
  - `run_all` (`function` [L255-L259]): Runs all test_* functions defined in test_reward_v3.py sequentially without requiring pytest.
- **Lesson Overview**: Unit and fake-env installer tests for acro_reward_v3 covering speed profiles, line-of-sight speed shortfall, cross-track, and attitude ramps.

#### `app/test/test_reward_v4.py`

- **Complexity**: `moderate` | **Tags**: test, unit-test, acro-reward, path-shaping
- **Summary**: Unit and fake-env installer tests for acro_reward_v4 covering swept hit detection, per-metre look-ahead cross-track, and path straightness bonuses.
- **Outgoing Dependencies**: imports -> `acro_reward_v1.py`; imports -> `acro_reward_v4.py`; exports -> `_close` (app/test/test_reward_v4.py); exports -> `_cfg` (app/test/test_reward_v4.py); exports -> `_hit` (app/test/test_reward_v4.py); exports -> `test_segment_min_dist_is_the_closest_point_on_the_step` (app/test/test_reward_v4.py); exports -> `test_swept_hit_scores_a_sphere_crossed_between_two_samples` (app/test/test_reward_v4.py); exports -> `test_swept_hit_is_ignored_on_the_first_step_after_a_reset` (app/test/test_reward_v4.py); exports -> `test_swept_hit_respects_the_zone_timer_when_asked` (app/test/test_reward_v4.py); exports -> `_line` (app/test/test_reward_v4.py); exports -> `test_line_path_is_off_by_default_and_free_on_the_line` (app/test/test_reward_v4.py); exports -> `test_line_path_pays_the_same_for_the_same_detour_at_any_speed` (app/test/test_reward_v4.py); exports -> `test_line_path_is_per_metre_not_per_step` (app/test/test_reward_v4.py); exports -> `test_line_lead_charges_drifting_off_the_line_before_the_offset_exists` (app/test/test_reward_v4.py); exports -> `_bonus` (app/test/test_reward_v4.py)
- **Used By**: `acro_reward_v1.py` (tested_by); `acro_reward_v4.py` (tested_by); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `_close` (`function` [L12-L13]): Asserts two numeric values match within tolerance.
  - `_cfg` (`function` [L16-L17]): Creates an acro reward config instance from keyword overrides.
  - `_hit` (`function` [L22-L36]): Runs one step of compute_acro_reward to test point vs. swept hit detection.
  - `test_segment_min_dist_is_the_closest_point_on_the_step` (`function` [L39-L43]): Unit test verifying that segment min dist is the closest point on the step.
  - `test_swept_hit_scores_a_sphere_crossed_between_two_samples` (`function` [L46-L51]): Unit test verifying that swept hit scores a sphere crossed between two samples.
  - `test_swept_hit_is_ignored_on_the_first_step_after_a_reset` (`function` [L54-L58]): Unit test verifying that swept hit is ignored on the first step after a reset.
  - `test_swept_hit_respects_the_zone_timer_when_asked` (`function` [L61-L73]): Unit test verifying that swept hit respects the zone timer when asked.
  - `_line` (`function` [L78-L84]): Evaluates compute_line_path_term on a single test environment.
  - `test_line_path_is_off_by_default_and_free_on_the_line` (`function` [L87-L90]): Unit test verifying that line path is off by default and free on the line.
  - `test_line_path_pays_the_same_for_the_same_detour_at_any_speed` (`function` [L93-L101]): Unit test verifying that line path pays the same for the same detour at any speed.
  - `test_line_path_is_per_metre_not_per_step` (`function` [L104-L110]): Unit test verifying that line path is per metre not per step.
  - `test_line_lead_charges_drifting_off_the_line_before_the_offset_exists` (`function` [L113-L123]): Unit test verifying that line lead charges drifting off the line before the offset exists.
  - `_bonus` (`function` [L128-L131]): Evaluates compute_path_bonus for a given path length, start distance, and slack config.
  - `test_path_cost_makes_attempting_versus_giving_up_explicit` (`function` [L134-L138]): Unit test verifying that path cost makes attempting versus giving up explicit.
  - `test_path_bonus_is_full_on_the_straight_line_and_zero_at_slack` (`function` [L141-L148]): Unit test verifying that path bonus is full on the straight line and zero at slack.
  - `test_path_ratio_is_one_for_the_straight_line` (`function` [L151-L154]): Unit test verifying that path ratio is one for the straight line.
  - `test_v4_defaults_turn_the_new_fixes_on_and_keep_v3_basics` (`function` [L159-L163]): Unit test verifying that v4 defaults turn the new fixes on and keep v3 basics.
  - `test_overrides_accept_every_new_field_and_refuse_unknown_ones` (`function` [L166-L173]): Unit test verifying that overrides accept every new field and refuse unknown ones.
  - `_fake_env` (`function` [L178-L199]): Builds a lightweight SimpleNamespace mock of an Isaac Lab environment for testing reward installers.
  - `test_installer_charges_the_detour_per_metre_and_forces_line_leg_off` (`function` [L202-L222]): Unit test verifying that installer charges the detour per metre and forces line leg off.
  - `test_installer_pays_the_path_bonus_on_a_swept_hit` (`function` [L225-L242]): Unit test verifying that installer pays the path bonus on a swept hit.
  - `run_all` (`function` [L245-L249]): Runs all test_* functions defined in test_reward_v4.py sequentially without requiring pytest.
- **Lesson Overview**: Unit and fake-env installer tests for acro_reward_v4 covering swept hit detection, per-metre look-ahead cross-track, and path straightness bonuses.

#### `app/test/test_rig.py`

- **Complexity**: `moderate` | **Tags**: test, datagen, camera-rig, validation
- **Summary**: Tests camera optics FOV/iFOV scaling, frustum spawning above AGL, PTZ slew rate limits, and dual-pass hotspot rendering.
- **Outgoing Dependencies**: imports -> `assets.py`; imports -> `config.py`; imports -> `export_yolo.py`; imports -> `ir_composite.py`; imports -> `rig.py`; imports -> `terrain_builder.py`
- **Used By**: `rig.py` (tested_by); `docs.md` (app/datagen/docs.md) (documents)
- **Contained Symbols**:
  - `flat_ground` (`function` [L25-L26]): Pytest fixture providing shared setup (`flat_ground`) for test_rig tests.
  - `catalog` (`function` [L30-L31]): Pytest fixture providing shared setup (`catalog`) for test_rig tests.
  - `test_camera_optics_zoom_narrows_fov_and_ifov` (`function` [L34-L44]): Verifies that camera optics zoom narrows fov and ifov.
  - `test_camera_optics_rejects_non_positive_focal` (`function` [L47-L50]): Verifies that camera optics rejects non positive focal.
  - `test_spawn_in_frustum_lands_inside_crop_window_and_above_min_agl` (`function` [L54-L68]): Verifies that spawn in frustum lands inside crop window and above min agl.
  - `test_step_ptz_slews_toward_target_within_rate_limit` (`function` [L71-L88]): Verifies that step ptz slews toward target within rate limit.
  - `test_render_rig_frame_applies_plus_k_hotspots_and_keeps_box_in_crop` (`function` [L91-L135]): Verifies that render rig frame applies plus k hotspots and keeps box in crop.
- **Lesson Overview**: Tests camera optics FOV/iFOV scaling, frustum spawning above AGL, PTZ slew rate limits, and dual-pass hotspot rendering.

#### `app/test/test_sector_camera.py`

- **Complexity**: `moderate` | **Tags**: test, datagen, sector-camera, validation
- **Summary**: Tests Tier 1 wide sector vs. Tier 2 25x zoomed optics, off-center ceiling spawning, and dual full/cropped clip streaming.
- **Outgoing Dependencies**: imports -> `assets.py`; imports -> `config.py`; imports -> `generate.py`; imports -> `rig.py`; imports -> `terrain_builder.py`
- **Used By**: `rig.py` (tested_by); `generate.py` (tested_by); `docs.md` (app/datagen/docs.md) (documents)
- **Contained Symbols**:
  - `terrain` (`function` [L25-L26]): Pytest fixture providing shared setup (`terrain`) for test_sector_camera tests.
  - `test_tier1_wide_sector_and_tier2_zoomed_optics` (`function` [L29-L46]): Verifies that tier1 wide sector and tier2 zoomed optics.
  - `test_fixed_sector_camera_spawns_off_center_and_respects_1000m_ceiling` (`function` [L49-L67]): Verifies that fixed sector camera spawns off center and respects 1000m ceiling.
  - `test_stream_clip_to_disk_writes_both_full_wide_and_cropped_outputs` (`function` [L70-L101]): Verifies that stream clip to disk writes both full wide and cropped outputs.
- **Lesson Overview**: Tests Tier 1 wide sector vs. Tier 2 25x zoomed optics, off-center ceiling spawning, and dual full/cropped clip streaming.

#### `app/test/test_sim_compare_angle_acro.py`

- **Complexity**: `complex` | **Tags**: test, benchmark, angle-control, acro-control
- **Summary**: Simulation comparison suite and CLI benchmark comparing angle and acro quadrotors flown by the NumPy LOS teacher.
- **Outgoing Dependencies**: exports -> `build_parser` (app/test/test_sim_compare_angle_acro.py); exports -> `config_from_args` (app/test/test_sim_compare_angle_acro.py); exports -> `quad_config` (app/test/test_sim_compare_angle_acro.py); exports -> `angle_bounds` (app/test/test_sim_compare_angle_acro.py); exports -> `euler` (app/test/test_sim_compare_angle_acro.py); exports -> `attitude_gains` (app/test/test_sim_compare_angle_acro.py); exports -> `initial_state` (app/test/test_sim_compare_angle_acro.py); exports -> `fly` (app/test/test_sim_compare_angle_acro.py); exports -> `col` (app/test/test_sim_compare_angle_acro.py); exports -> `summarize` (app/test/test_sim_compare_angle_acro.py); exports -> `write_outputs` (app/test/test_sim_compare_angle_acro.py); exports -> `plot` (app/test/test_sim_compare_angle_acro.py); exports -> `sweep` (app/test/test_sim_compare_angle_acro.py); exports -> `run` (app/test/test_sim_compare_angle_acro.py); exports -> `test_angle_drone_hits_with_los_teacher` (app/test/test_sim_compare_angle_acro.py)
- **Used By**: `los_np.py` (tested_by); `acro_style_methods.py` (tested_by); `angle_style_methods.py` (tested_by); `drone.py` (tested_by); `drone_params.py` (tested_by)
- **Contained Symbols**:
  - `SimConfig` (`class` [L46-L106]): Dataclass holding geometry, controller gains, acro limits, and output options for angle-vs-acro flight comparisons.
  - `build_parser` (`function` [L109-L128]): Constructs the CLI argument parser for angle-vs-acro simulation comparisons and parameter sweeps.
  - `config_from_args` (`function` [L131-L137]): Populates a SimConfig dataclass from parsed CLI arguments.
  - `quad_config` (`function` [L142-L144]): Creates a QuadConfig instance using parameters from SimConfig.
  - `angle_bounds` (`function` [L147-L150]): Computes thrust and attitude command bounds for the angle-mode drone.
  - `euler` (`function` [L153-L155]): Extracts XYZ Euler roll, pitch, and yaw angles in degrees from a QuadState.
  - `attitude_gains` (`function` [L158-L167]): Computes attitude PD gains scaled to match the acro rate-loop natural frequency and damping.
  - `initial_state` (`function` [L170-L186]): Creates an initial QuadState at hover RPM positioned and oriented according to SimConfig.
  - `fly` (`function` [L191-L299]): Simulates a complete angle or acro flight guided by the LOS teacher and logs per-step telemetry.
  - `col` (`function` [L304-L305]): Extracts a named column from flight step rows as a NumPy array.
  - `summarize` (`function` [L308-L328]): Computes aggregate outcome, time-to-hit, peak tilt, peak rate, and saturation metrics for a flight.
  - `write_outputs` (`function` [L331-L353]): Exports per-step flight CSVs, summary JSON, and comparison plots to the configured output directory.
  - `plot` (`function` [L356-L448]): Generates multi-panel comparison plots of distance, speed, tilt, rates, thrust, and rotor RPMs for angle vs acro flights.
  - `sweep` (`function` [L453-L501]): Sweeps all drone variants over a grid of initial distances and yaw alignments and exports sweep.csv.
  - `run` (`function` [L504-L507]): Runs a single angle-vs-acro comparison flight and writes outputs.
  - `_quiet` (`function` [L512-L514]): Builds a SimConfig with console printing and file writing disabled for pytest runs.
  - `test_angle_drone_hits_with_los_teacher` (`function` [L517-L519]): Asserts the angle drone hits the target when flown by the NumPy LOS teacher.
  - `test_acro_with_lifted_limits_matches_angle_closely` (`function` [L522-L526]): Asserts acro flight with lifted rate and torque limits closely tracks angle-drone distance and timing.
  - `test_all_logged_values_finite` (`function` [L529-L534]): Verifies all logged flight telemetry columns remain finite across angle and acro runs.
  - `test_sweep_runs_and_angle_hits_when_aligned` (`function` [L537-L540]): Verifies parameter sweep execution and confirms aligned angle flights hit the target.
- **Lesson Overview**: Simulation comparison suite and CLI benchmark comparing angle and acro quadrotors flown by the NumPy LOS teacher.

#### `app/test/test_terrain_builder.py`

- **Complexity**: `moderate` | **Tags**: test, datagen, terrain, validation
- **Summary**: Tests heightmap determinism, relief bounds, bilinear GroundZ queries, wadi carving, terracing, biome classification, and USD mesh export.
- **Outgoing Dependencies**: imports -> `terrain_builder.py`
- **Used By**: `terrain_builder.py` (tested_by); `docs.md` (app/datagen/docs.md) (documents)
- **Contained Symbols**:
  - `full_map` (`function` [L29-L30]): Pytest fixture providing shared setup (`full_map`) for test_terrain_builder tests.
  - `test_shape_and_dtype` (`function` [L33-L37]): Verifies that shape and dtype.
  - `test_relief_is_pinned_to_zero_and_850` (`function` [L40-L43]): Verifies that relief is pinned to zero and 850.
  - `test_no_nan_or_inf` (`function` [L46-L48]): Verifies that no nan or inf.
  - `test_same_seed_is_identical_and_other_seed_differs` (`function` [L51-L56]): Verifies that same seed is identical and other seed differs.
  - `test_default_config_builds_the_spec_grid` (`function` [L59-L63]): Verifies that default config builds the spec grid.
  - `test_spacing_and_extent_follow_the_grid` (`function` [L66-L69]): Verifies that spacing and extent follow the grid.
  - `test_at_matches_hand_computed_bilinear` (`function` [L72-L76]): Verifies that at matches hand computed bilinear.
  - `test_at_is_exact_on_a_plane` (`function` [L79-L85]): Verifies that at is exact on a plane.
  - `test_at_clamps_outside_the_grid` (`function` [L88-L91]): Verifies that at clamps outside the grid.
  - `test_at_accepts_arrays` (`function` [L94-L99]): Verifies that at accepts arrays.
  - `test_agl_is_positive_above_and_negative_below` (`function` [L102-L105]): Verifies that agl is positive above and negative below.
  - `test_save_and_load_round_trip` (`function` [L108-L119]): Verifies that save and load round trip.
  - `test_terrace_quantises_mid_slopes_only` (`function` [L122-L129]): Verifies that terrace quantises mid slopes only.
  - `test_wadi_is_the_lowest_ground` (`function` [L132-L143]): Verifies that wadi is the lowest ground.
  - `test_lattice_is_reproducible_and_in_range` (`function` [L146-L150]): Verifies that lattice is reproducible and in range.
  - `test_too_small_grid_is_rejected` (`function` [L153-L155]): Verifies that too small grid is rejected.
  - `test_hillshade_is_uint8_and_flat_ground_is_bright` (`function` [L158-L163]): Verifies that hillshade is uint8 and flat ground is bright.
  - `test_triangulate_grid_counts_and_decimation` (`function` [L166-L179]): Verifies that triangulate grid counts and decimation.
  - `test_classify_biomes_separates_wadi_earth_and_rock` (`function` [L182-L190]): Verifies that classify biomes separates wadi earth and rock.
  - `test_export_terrain_usd_writes_visual_and_collider_meshes` (`function` [L193-L203]): Verifies that export terrain usd writes visual and collider meshes.
  - `test_export_terrain_usd_rejects_finer_collider_than_visual` (`function` [L206-L209]): Verifies that export terrain usd rejects finer collider than visual.
- **Lesson Overview**: Tests heightmap determinism, relief bounds, bilinear GroundZ queries, wadi carving, terracing, biome classification, and USD mesh export.

#### `app/test/test_threats_layout.py`

- **Complexity**: `moderate` | **Tags**: test, threats, observation, multi-agent
- **Summary**: Unit tests verifying threat observation layout inference, sphere spawn geometry, base clearance, and handoff release latching.
- **Outgoing Dependencies**: exports -> `test_layout_from_obs_dim` (app/test/test_threats_layout.py); exports -> `test_sphere_spawn_shell_and_speed_range` (app/test/test_threats_layout.py); exports -> `test_env_obs_size_with_timer_and_release_wait` (app/test/test_threats_layout.py); exports -> `test_base_spawn_clearance_and_ring` (app/test/test_threats_layout.py); exports -> `test_release_range_and_latch` (app/test/test_threats_layout.py); imports -> `threats.py`; imports -> `rewards.py`
- **Used By**: `threats.py` (tested_by); `rewards.py` (tested_by); `mlops_pipeline.md` (future/mlops_pipeline.md) (documents); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `test_layout_from_obs_dim` (`function` [L7-L17]): Verifies layout_from_obs_dim correctly decodes threat slots and zone-timer flags across observation dimensions.
  - `test_sphere_spawn_shell_and_speed_range` (`function` [L20-L33]): Tests that sphere-mode threats spawn inside the expected distance shell with valid initial speeds.
  - `test_env_obs_size_with_timer_and_release_wait` (`function` [L36-L46]): Verifies ThreatDroneEnv observation dimensionality with timer features and delayed threat release.
  - `test_base_spawn_clearance_and_ring` (`function` [L49-L58]): Checks that base-mode threats respect minimum clearance and ring geometry constraints.
  - `test_release_range_and_latch` (`function` [L61-L75]): Verifies threat release triggers at the configured range and latches once released.
- **Lesson Overview**: Unit tests verifying threat observation layout inference, sphere spawn geometry, base clearance, and handoff release latching.

#### `app/test/test_tilt_cone.py`

- **Complexity**: `moderate` | **Tags**: test, tilt-cone, pid, differential-test
- **Summary**: Unit tests confirming isotropic tilt-cone clamping agreement between NumPy, PyTorch, and both PID controllers.
- **Outgoing Dependencies**: exports -> `test_numpy_and_torch_agree` (app/test/test_tilt_cone.py); exports -> `test_diagonal_saturates_the_cone_not_each_axis` (app/test/test_tilt_cone.py); exports -> `test_off_diagonal_direction_is_preserved` (app/test/test_tilt_cone.py); exports -> `test_inside_the_cone_nothing_changes` (app/test/test_tilt_cone.py); exports -> `test_numpy_pid_uses_the_cone` (app/test/test_tilt_cone.py); exports -> `test_torch_pid_uses_the_cone` (app/test/test_tilt_cone.py); imports -> `__init__.py`; imports -> `pid.py`; imports -> `tilt.py`; imports -> `torch_pid.py`; imports -> `drone.py`
- **Used By**: `pid.py` (tested_by); `tilt.py` (tested_by); `torch_pid.py` (tested_by); `drone.py` (tested_by); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `test_numpy_and_torch_agree` (`function` [L18-L23]): Asserts tilt_cone_np and tilt_cone_torch produce identical clamped roll/pitch commands.
  - `test_diagonal_saturates_the_cone_not_each_axis` (`function` [L26-L32]): Verifies diagonal roll/pitch commands saturate on the circular tilt cone rather than independent axis boxes.
  - `test_off_diagonal_direction_is_preserved` (`function` [L35-L40]): Verifies tilt-cone clamping preserves the ratio between roll and pitch components.
  - `test_inside_the_cone_nothing_changes` (`function` [L43-L45]): Asserts commands inside the tilt cone radius pass through unmodified.
  - `_state` (`function` [L48-L51]): Builds a minimal tilted QuadState fixture for PID tilt-cone tests.
  - `test_numpy_pid_uses_the_cone` (`function` [L54-L61]): Verifies NumPy PIDController enforces isotropic circular tilt clamping.
  - `test_torch_pid_uses_the_cone` (`function` [L64-L74]): Verifies PyTorch TorchPIDController enforces isotropic circular tilt clamping.
- **Lesson Overview**: Unit tests confirming isotropic tilt-cone clamping agreement between NumPy, PyTorch, and both PID controllers.

#### `app/test/test_vision_dataset.py`

- **Complexity**: `complex` | **Tags**: test, vision, dataset, ir-imaging
- **Summary**: Unit tests verifying VisionConfig schemas, 3-channel IR temporal frame construction, polarity inversion, and YOLO dataset export.
- **Outgoing Dependencies**: imports -> `config.py`; imports -> `config.py`; imports -> `dataset.py`
- **Used By**: `config.py` (tested_by); `dataset.py` (tested_by); `commands.txt` (commands.txt) (documents)
- **Contained Symbols**:
  - `_make_ir_clip` (`function` [L17-L63]): Test helper creating a synthetic IR clip directory with frames, labels, and metadata.
  - `test_vision_config_schema_and_temporal_lags` (`function` [L66-L82]): Tests VisionConfig defaults, class counts, and temporal lag/stride computation.
  - `test_build_ir_3ch_frame_modes_on_512_input` (`function` [L85-L108]): Tests 3-channel IR frame stacking modes and upscaling from 512x512 inputs.
  - `test_export_yolo_dataset_end_to_end_with_range_filter_and_sector_split` (`function` [L111-L179]): Tests end-to-end YOLO dataset export with range filtering and sector-based splits.
  - `test_invert_ir_frame_preserves_diff_channels_and_flips_polarity` (`function` [L182-L194]): Tests that IR polarity inversion flips raw intensity while preserving signed difference channels.
  - `test_export_with_invert_augment_and_invert_existing_idempotent` (`function` [L197-L242]): Tests black-hot augmentation during export and idempotent dataset inversion.
- **Lesson Overview**: Unit tests verifying VisionConfig schemas, 3-channel IR temporal frame construction, polarity inversion, and YOLO dataset export.

#### `app/test/test_vision_detector.py`

- **Complexity**: `moderate` | **Tags**: test, vision, yolo, detector
- **Summary**: Unit tests verifying IR-safe YOLO training arguments, run_config serialization, and YoloIRDetector ring-buffer inference.
- **Outgoing Dependencies**: imports -> `config.py`; imports -> `detector.py`; imports -> `train_yolo.py`
- **Used By**: `config.py` (tested_by); `detector.py` (tested_by); `train_yolo.py` (tested_by); `commands.txt` (commands.txt) (documents)
- **Contained Symbols**:
  - `_FakeBoxes` (`class` [L16-L23]): Test double mimicking Ultralytics YOLO detection boxes tensor attributes.
  - `_FakeYoloModel` (`class` [L31-L46]): Test double simulating Ultralytics YOLO model predict calls.
  - `test_build_train_kwargs_enforces_ir_safe_augmentations` (`function` [L49-L57]): Tests that YOLO training kwargs disable RGB-only augmentations for IR imagery.
  - `test_save_and_load_run_config_round_trip` (`function` [L60-L77]): Tests round-trip persistence and loading of YOLO run_config.json metadata.
  - `test_yolo_ir_detector_ring_buffer_and_video_prediction` (`function` [L80-L105]): Tests YoloIRDetector temporal ring-buffer stepping and full-video prediction.
- **Lesson Overview**: Unit tests verifying IR-safe YOLO training arguments, run_config serialization, and YoloIRDetector ring-buffer inference.

#### `app/test/test_vision_identifier.py`

- **Complexity**: `complex` | **Tags**: test, vision, identifier, evaluation
- **Summary**: Unit tests verifying thermal contrast polarity invariance, TrackFeatureExtractor kinematics, TrackIdentifier fitting, and bucket evaluation.
- **Outgoing Dependencies**: imports -> `bbox_drawer.py`; imports -> `config.py`; imports -> `detector.py`; imports -> `eval_buckets.py`; imports -> `identifier.py`; imports -> `pipeline.py`; imports -> `tracker.py`
- **Used By**: `identifier.py` (tested_by); `eval_buckets.py` (tested_by); `pipeline.py` (tested_by)
- **Contained Symbols**:
  - `_make_track` (`function` [L31-L56]): Test helper constructing synthetic TrackState sequences for identifier tests.
  - `test_thermal_contrast_is_polarity_invariant_between_white_hot_and_black_hot` (`function` [L59-L80]): Tests polarity invariance of thermal contrast extraction across white-hot and black-hot frames.
  - `test_feature_extractor_ready_gate_and_kinematic_separation` (`function` [L83-L110]): Tests TrackFeatureExtractor minimum-duration readiness gating and kinematic separation.
  - `test_track_identifier_physics_flock_soft_and_fit_save_load` (`function` [L113-L164]): Tests TrackIdentifier physics/flock scoring and model fit/save/load persistence.
  - `test_vision_pipeline_classifies_motion_only_track_after_min_window` (`function` [L179-L200]): Tests VisionPipeline track classification using motion-only detections after the minimum window.
  - `test_evaluate_clip_75_percent_gate_and_bucket_summary` (`function` [L203-L253]): Tests clip evaluation 75% pass threshold and bucket summary aggregation.
- **Lesson Overview**: Unit tests verifying thermal contrast polarity invariance, TrackFeatureExtractor kinematics, TrackIdentifier fitting, and bucket evaluation.

#### `app/test/test_vision_pipeline.py`

- **Complexity**: `complex` | **Tags**: test, vision, pipeline, tracking
- **Summary**: Unit tests verifying detection fusion, Kalman tracking, ClassStabilizer hysteresis, feature caching, and full VisionPipeline execution.
- **Outgoing Dependencies**: imports -> `bbox_drawer.py`; imports -> `config.py`; imports -> `detector.py`; imports -> `fusion.py`; imports -> `identifier.py`; imports -> `pipeline.py`; imports -> `tracker.py`
- **Used By**: `fusion.py` (tested_by); `tracker.py` (tested_by); `pipeline.py` (tested_by); `identifier.py` (tested_by)
- **Contained Symbols**:
  - `test_class_stabilizer_kills_glitches_and_allows_sustained_override` (`function` [L26-L49]): Tests ClassStabilizer EMA/hysteresis suppression of brief glitches and sustained class switches.
  - `test_fuse_detections_promotes_weak_moving_and_keeps_hovering_yolo` (`function` [L52-L70]): Tests detection fusion promotion of moving targets and preservation of hovering YOLO boxes.
  - `test_kalman_tracker_links_fast_tiny_target_and_coasts_through_occlusion` (`function` [L73-L107]): Tests KalmanTrackManager association on fast tiny targets and coasting through occlusion.
  - `_GlitchFakeBoxes` (`class` [L110-L117]): Test double mimicking YOLO boxes with transient class misclassifications.
  - `_GlitchYoloModel` (`class` [L125-L143]): Test double simulating YOLO predictions with midflight class glitches.
  - `test_vision_pipeline_eliminates_midflight_class_flicker` (`function` [L146-L164]): Tests end-to-end VisionPipeline suppression of midflight class label flicker.
  - `test_pipeline_stage4_stabilizer_suppresses_boundary_flicker` (`function` [L167-L214]): Tests Stage 4 identifier integration with ClassStabilizer to suppress boundary flicker.
  - `test_turn_rate_rms_uses_exact_elapsed_time_across_hover_gap` (`function` [L217-L239]): Tests exact elapsed-time handling when computing turn-rate RMS across hover gaps.
  - `test_identifier_feature_cache_roundtrip_and_from_cache_training` (`function` [L242-L275]): Tests feature cache save/load round-trip and cached TrackIdentifier training.
  - `test_fuse_detections_suppresses_trailing_motion_wake` (`function` [L278-L290]): Tests fusion gate suppression of trailing motion wakes behind detected targets.
- **Lesson Overview**: Unit tests verifying detection fusion, Kalman tracking, ClassStabilizer hysteresis, feature caching, and full VisionPipeline execution.

#### `app/test/test_vision_viewer.py`

- **Complexity**: `moderate` | **Tags**: test, vision, viewer, bbox
- **Summary**: Unit tests verifying bounding-box IoU metrics, motion policy evaluation, MP4 overlay rendering, workspace path safety, and eval job management.
- **Outgoing Dependencies**: imports -> `bbox_drawer.py`; imports -> `clip_service.py`; imports -> `config.py`; imports -> `eval_buckets.py`
- **Used By**: `bbox_drawer.py` (tested_by); `clip_service.py` (tested_by); `eval_buckets.py` (tested_by); `commands.txt` (commands.txt) (documents)
- **Contained Symbols**:
  - `_make_fake_clip` (`function` [L28-L64]): Test helper creating a synthetic datagen clip with video, labels, and metadata.
  - `test_box_iou_and_policy_vs_truth_metrics` (`function` [L67-L87]): Tests bounding-box IoU calculation and policy-vs-truth precision/recall metrics.
  - `test_load_truth_run_motion_policy_and_render_mp4` (`function` [L90-L117]): Tests loading ground truth, running motion policy, and rendering annotated MP4 output.
  - `test_load_saved_policy_predictions_json` (`function` [L120-L128]): Tests loading pre-saved policy prediction bounding boxes from JSON.
  - `test_stratified_sample_spreads_across_buckets` (`function` [L131-L145]): Tests stratified clip sampling across distance buckets.
  - `test_resolve_workspace_path_blocks_escape` (`function` [L148-L150]): Tests workspace path resolution rejection of directory-traversal escapes.
  - `test_buckets_for_tier_counts` (`function` [L153-L155]): Tests bucket count mapping for vision evaluation tiers.
  - `test_eval_bucket_job_manager_delete_clips_and_safety` (`function` [L158-L191]): Tests EvalBucketJobManager clip deletion and safety guards against invalid run paths.
  - `test_evaluate_clip_yolo_with_stub_detector` (`function` [L194-L221]): Tests YOLO clip evaluation using a stubbed detector.
  - `test_resolve_identifier_arg_handles_off_and_auto` (`function` [L224-L228]): Tests identifier argument resolution for 'off' and 'auto' modes.
- **Lesson Overview**: Unit tests verifying bounding-box IoU metrics, motion policy evaluation, MP4 overlay rendering, workspace path safety, and eval job management.

#### `app/test/test_widen_checkpoint.py`

- **Complexity**: `simple` | **Tags**: test, checkpoint-loading, actor-critic, regression
- **Summary**: Tests loading narrower-observation ActorCritic checkpoints into wider-observation models while rejecting checkpoints wider than the target model.
- **Outgoing Dependencies**: imports -> `train.py`
- **Used By**: `train.py` (tested_by); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `test_narrow_checkpoint_loads_into_wider_model` (`function` [L8-L19]): Verifies load_bc_checkpoint preserves identical outputs when widening an ActorCritic checkpoint with extra zero-initialized inputs.
  - `test_wider_checkpoint_into_narrower_model_is_refused` (`function` [L22-L30]): Asserts load_bc_checkpoint raises ValueError when loading a wider checkpoint into a narrower ActorCritic model.
- **Lesson Overview**: Tests loading narrower-observation ActorCritic checkpoints into wider-observation models while rejecting checkpoints wider than the target model.

#### `app/test/test_workflow_profiles.py`

- **Complexity**: `moderate` | **Tags**: test, workflow, cli-validation, pytest
- **Summary**: Pytest suite validating that workflow training profiles match trainer CLI flags and that workflow command builders and artifact collection behave as expected.
- **Outgoing Dependencies**: imports -> `__init__.py`; imports -> `collect_results.py`; imports -> `profiles.py`; imports -> `workflow.py`; exports -> `test_profile_script_exists` (app/test/test_workflow_profiles.py); exports -> `test_profile_flags_exist_in_the_trainer` (app/test/test_workflow_profiles.py); exports -> `test_build_cmd_expands_every_value_type` (app/test/test_workflow_profiles.py); exports -> `test_command_text_accepts_the_forms_copied_from_the_runner` (app/test/test_workflow_profiles.py); exports -> `test_command_text_tolerates_a_trailing_continuation` (app/test/test_workflow_profiles.py); exports -> `test_ensure_headless_adds_the_flag_only_when_missing` (app/test/test_workflow_profiles.py); exports -> `test_dry_run_of_a_pasted_command_is_headless_and_keeps_its_flags` (app/test/test_workflow_profiles.py); exports -> `test_command_run_dir_reads_checkpoint_dir_or_falls_back_to_the_profile` (app/test/test_workflow_profiles.py); exports -> `test_print_run_dir_follows_a_pasted_command` (app/test/test_workflow_profiles.py); exports -> `test_overrides_accept_the_flag_with_or_without_dashes` (app/test/test_workflow_profiles.py); exports -> `test_each_profile_has_its_own_run_dir` (app/test/test_workflow_profiles.py)
- **Used By**: `collect_results.py` (tested_by); `profiles.py` (tested_by); `workflow.py` (tested_by); `docs.md` (app/test/docs.md) (documents)
- **Contained Symbols**:
  - `_trainer_flags` (`function` [L14-L16]): Extracts long CLI option names from a profile's target trainer script via regex for flag validation.
  - `test_profile_script_exists` (`function` [L20-L22]): Verifies every registered workflow profile references an existing trainer script file and a checkpoint directory under runs/.
  - `test_profile_flags_exist_in_the_trainer` (`function` [L26-L29]): Checks that every parameter flag defined in a workflow profile exists in its trainer script parser aside from --headless.
  - `test_build_cmd_expands_every_value_type` (`function` [L32-L41]): Tests that build_cmd converts booleans, scalars, tuples, and dictionaries into the expected CLI token list.
  - `test_command_text_accepts_the_forms_copied_from_the_runner` (`function` [L44-L57]): Verifies command_argv normalizes bare scripts, -u prefixes, explicit Python executables, cd chains, and uv run commands.
  - `test_command_text_tolerates_a_trailing_continuation` (`function` [L60-L69]): Ensures command_argv strips multiline backslash continuations and dangling trailing backslashes before shlex splitting.
  - `test_ensure_headless_adds_the_flag_only_when_missing` (`function` [L72-L74]): Tests that ensure_headless appends --headless only when the flag is absent from the argv list.
  - `test_dry_run_of_a_pasted_command_is_headless_and_keeps_its_flags` (`function` [L77-L83]): Verifies workflow.main in dry-run mode preserves pasted command flags, injects --headless, and prints the run directory.
  - `test_command_run_dir_reads_checkpoint_dir_or_falls_back_to_the_profile` (`function` [L86-L91]): Checks command_run_dir extracts --checkpoint-dir in both split and equals forms or defaults to the profile directory.
  - `test_print_run_dir_follows_a_pasted_command` (`function` [L94-L97]): Tests that workflow.main with --print-run-dir outputs the checkpoint directory extracted from a pasted --command.
  - `test_overrides_accept_the_flag_with_or_without_dashes` (`function` [L100-L105]): Validates normalize_flag dash prefixing and parse_value JSON-first coercion for integers, booleans, and raw strings.
  - `test_each_profile_has_its_own_run_dir` (`function` [L108-L109]): Asserts that every training profile maps to a unique checkpoint directory.
  - `test_collect_results_copies_the_run_files` (`function` [L112-L126]): Tests resolving a run folder and copying expected metrics, metadata, and model checkpoints to the output directory.
  - `test_collect_results_missing_run_dir_is_an_error` (`function` [L129-L131]): Verifies resolve_src_dir raises FileNotFoundError when the target run directory does not exist.
  - `test_get_profile_rejects_unknown_names` (`function` [L134-L136]): Confirms get_profile raises KeyError when queried with an unregistered profile name.
- **Lesson Overview**: Pytest suite validating that workflow training profiles match trainer CLI flags and that workflow command builders and artifact collection behave as expected.