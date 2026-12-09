"""Export the Understand-Anything knowledge graph, code lessons, docs, and
first-principles math/algorithm primers into a NotebookLM-ready study pack.

Usage:
    uv run python scripts/export_notebooklm_pack.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
UA_DIR = ROOT / ".ua"
OUT_DIR = ROOT / "notebooklm"


def _read_text(rel_path: str) -> str:
    """Read a workspace text file safely with UTF-8 replacement."""
    path = ROOT / rel_path
    if not path.exists():
        return f"_File not found: `{rel_path}`_"
    return path.read_text(encoding="utf-8", errors="replace").strip()


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file from disk."""
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


class KnowledgePackIndex:
    """In-memory index over .ua/knowledge-graph.json and .ua/code-lessons.json."""

    def __init__(self, kg: dict[str, Any], lessons: dict[str, Any]) -> None:
        self.kg = kg
        self.lessons_by_file: dict[str, dict[str, Any]] = lessons.get("files", {})
        self.nodes_by_id: dict[str, dict[str, Any]] = {
            n["id"]: n for n in kg.get("nodes", [])
        }
        self.layers_by_id: dict[str, dict[str, Any]] = {
            layer["id"]: layer for layer in kg.get("layers", [])
        }
        self.nodes_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for node in kg.get("nodes", []):
            fp = node.get("filePath")
            if fp:
                self.nodes_by_file[fp].append(node)

        self.out_edges: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.in_edges: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for edge in kg.get("edges", []):
            self.out_edges[edge["source"]].append(edge)
            self.in_edges[edge["target"]].append(edge)

    def _node_label(self, node_id: str) -> str:
        node = self.nodes_by_id.get(node_id)
        if not node:
            return f"`{node_id}`"
        fp = node.get("filePath")
        if fp and node.get("type") != "file":
            return f"`{node['name']}` ({fp})"
        return f"`{node['name']}`"

    def render_tour(self) -> str:
        """Render the 10-step architecture tour from knowledge-graph.json."""
        lines = ["## Architecture Guided Tour (10 Steps from Knowledge Graph)", ""]
        for step in sorted(self.kg.get("tour", []), key=lambda s: s.get("order", 0)):
            order = step.get("order", "?")
            title = step.get("title", "Untitled Step")
            desc = step.get("description", "").strip()
            node_labels = [self._node_label(nid) for nid in step.get("nodeIds", [])]
            lines.append(f"### Step {order}: {title}")
            if desc:
                lines.append("")
                lines.append(desc)
            if node_labels:
                lines.append("")
                lines.append("Key components: " + ", ".join(node_labels))
            lines.append("")
        return "\n".join(lines).strip()

    def render_layer_inventory_table(self) -> str:
        """Render a high-level summary of all 9 architectural layers."""
        lines = [
            "## Architectural Layers Summary (9 Layers, 1,220 Nodes, 3,249 Edges)",
            "",
            "| Layer ID | Name | Nodes | Containers | Purpose |",
            "| --- | --- | --- | --- | --- |",
        ]
        for layer in self.kg.get("layers", []):
            lid = layer["id"]
            name = layer["name"].replace("|", "/")
            count = len(layer.get("nodeIds", []))
            containers = len(layer.get("containerLabels", []))
            desc = layer.get("description", "").replace("\n", " ").replace("|", "/")
            lines.append(f"| `{lid}` | {name} | {count} | {containers} | {desc} |")
        lines.append("")
        return "\n".join(lines)

    def render_layers(self, layer_ids: list[str]) -> str:
        """Render full file-by-file catalog, symbols, edges, and lessons for layers."""
        out: list[str] = []
        for lid in layer_ids:
            layer = self.layers_by_id.get(lid)
            if not layer:
                out.append(f"## Missing Layer: `{lid}`\n")
                continue

            out.append(f"## Layer Catalog: {layer['name']} (`{lid}`)")
            out.append("")
            if layer.get("description"):
                out.append(layer["description"].strip())
                out.append("")

            # Container breakdown
            containers = layer.get("containerLabels", [])
            if containers:
                out.append("### Feature Containers")
                out.append("")
                for c in containers:
                    cname = c.get("name", "Unnamed")
                    c_nodes = [self._node_label(nid) for nid in c.get("nodeIds", [])[:18]]
                    extra = max(0, len(c.get("nodeIds", [])) - 18)
                    suffix = f" (+{extra} more)" if extra else ""
                    out.append(f"- **{cname}**: " + ", ".join(c_nodes) + suffix)
                out.append("")

            # Collect unique filePaths in this layer
            file_paths_ordered: list[str] = []
            seen_fp: set[str] = set()
            orphan_nodes: list[dict[str, Any]] = []
            for nid in layer.get("nodeIds", []):
                node = self.nodes_by_id.get(nid)
                if not node:
                    continue
                fp = node.get("filePath")
                if fp:
                    if fp not in seen_fp:
                        seen_fp.add(fp)
                        file_paths_ordered.append(fp)
                else:
                    orphan_nodes.append(node)

            out.append(f"### Files in `{lid}` ({len(file_paths_ordered)} files)")
            out.append("")

            for fp in sorted(file_paths_ordered):
                out.extend(self._render_file_block(fp))

            if orphan_nodes:
                out.append("### Non-File Concept / Resource Nodes")
                out.append("")
                for node in orphan_nodes:
                    out.append(
                        f"- **{node['name']}** (`{node.get('type', 'node')}`, "
                        f"complexity `{node.get('complexity', 'n/a')}`): {node.get('summary', '').strip()}"
                    )
                out.append("")

        return "\n".join(out).strip()

    def _render_file_block(self, fp: str) -> list[str]:
        lines: list[str] = [f"#### `{fp}`", ""]
        nodes = self.nodes_by_file.get(fp, [])
        file_nodes = [n for n in nodes if n.get("type") == "file"]
        symbol_nodes = [n for n in nodes if n.get("type") != "file"]

        if file_nodes:
            fn = file_nodes[0]
            tags = ", ".join(fn.get("tags", [])) or "none"
            lines.append(
                f"- **Complexity**: `{fn.get('complexity', 'n/a')}` | **Tags**: {tags}"
            )
            if fn.get("summary"):
                lines.append(f"- **Summary**: {fn['summary'].strip()}")
            if fn.get("languageNotes"):
                lines.append(f"- **Language / Implementation Notes**: {fn['languageNotes'].strip()}")

            # Edges on the file node
            outs = self.out_edges.get(fn["id"], [])
            ins = self.in_edges.get(fn["id"], [])
            if outs:
                deps = []
                for e in outs:
                    if e.get("type") == "contains":
                        continue
                    deps.append(f"{e.get('type', 'rel')} -> {self._node_label(e['target'])}")
                if deps:
                    lines.append("- **Outgoing Dependencies**: " + "; ".join(deps[:15]))
            if ins:
                refs = []
                for e in ins:
                    if e.get("type") == "contains":
                        continue
                    refs.append(f"{self._node_label(e['source'])} ({e.get('type', 'rel')})")
                if refs:
                    lines.append("- **Used By**: " + "; ".join(refs[:15]))

        if symbol_nodes:
            lines.append("- **Contained Symbols**:")
            for sym in sorted(
                symbol_nodes,
                key=lambda s: (s.get("lineRange") or [0, 0])[0],
            ):
                lr = sym.get("lineRange")
                lr_str = f" [L{lr[0]}-L{lr[1]}]" if lr and len(lr) == 2 else ""
                lines.append(
                    f"  - `{sym['name']}` (`{sym.get('type', 'symbol')}`{lr_str}): "
                    f"{sym.get('summary', '').strip()}"
                )

        # Code lessons
        lesson = self.lessons_by_file.get(fp)
        if lesson:
            if lesson.get("overview"):
                lines.append(f"- **Lesson Overview**: {lesson['overview'].strip()}")
            sections = lesson.get("sections", [])
            if sections:
                lines.append("- **Detailed Line-by-Line Lesson**:")
                for sec in sections:
                    slr = sec.get("lineRange")
                    slr_str = f" (L{slr[0]}-L{slr[1]})" if slr and len(slr) == 2 else ""
                    lines.append(
                        f"  - **{sec.get('title', 'Section')}{slr_str}**: "
                        f"{sec.get('explanation', '').strip()}"
                    )

        lines.append("")
        return lines


def _inline_docs(title: str, rel_paths: list[str]) -> str:
    parts = [f"## {title}", ""]
    for rp in rel_paths:
        parts.append(f"### Source Doc: `{rp}`")
        parts.append("")
        parts.append(_read_text(rp))
        parts.append("")
    return "\n".join(parts).strip()


# ---------------------------------------------------------------------------
# First-Principles Math, Algorithm, and Cross-Project Intuition Primers
# ---------------------------------------------------------------------------

PRIMER_CH1 = """## First-Principles System Architecture & Dual-Loop Mental Model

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
"""

PRIMER_CH2 = """## First-Principles Physics, 6-DOF Dynamics, Guidance & Control Math

### 1. Rigid-Body 6-DOF Quadrotor Equations of Motion
A quadrotor in 3D inertial (NED or ENU) frame `I` and body frame `B` obeys Newton-Euler equations:

- **Translational dynamics**:
  ```text
  m * a_I = R_IB * [0, 0, T_total]^T + F_gravity + F_drag + F_wind
  ```
  where `R_IB` is the `3x3` rotation matrix (derived from unit quaternion `q = [w, x, y, z]` or Euler angles `phi, theta, psi`), `T_total = sum(T_i)` is total rotor thrust, and quadratic aerodynamic drag is:
  ```text
  F_drag = -0.5 * rho * C_d * A * ||v_rel|| * v_rel,   v_rel = v_ego - v_wind
  ```
  **Intuition**: Linear drag (`-k * v`) underestimates high-speed braking during terminal dives; quadratic drag (`~ ||v|| * v`) captures terminal velocity and energy bleed accurately.

- **Rotational dynamics**:
  ```text
  J * omega_dot = tau_motors - omega x (J * omega) + tau_gyro
  ```
  where `J = diag(J_xx, J_yy, J_zz)` is the inertia tensor and `omega = [p, q, r]^T` are body angular rates.

- **Quaternion kinematics** (avoids gimbal lock at 90 deg pitch during aggressive intercepts):
  ```text
  q_dot = 0.5 * q (x) [0, p, q, r]^T
  ```
  Always re-normalize `q <- q / ||q||` after every RK4 / Euler integration step to prevent numerical drift from turning rotation matrices non-orthogonal.

- **First-order motor lag**:
  Real ESCs/rotors cannot jump thrust instantaneously:
  ```text
  omega_motor[k+1] = omega_motor[k] + (dt / tau_m) * (omega_cmd - omega_motor[k])
  ```
  Even a `20-40 ms` motor time constant `tau_m` causes severe phase lag and oscillation if ignored during RL sim-to-real transfer.

### 2. Classical PID vs. Proportional Navigation (PN) Guidance
- **PID Attitude / Rate / Position Loop**:
  ```text
  u(t) = K_p * e(t) + K_i * integral(e) dt + K_d * de_filtered/dt
  ```
  **Critical engineering details**:
  1. **Derivative on measurement** (`-K_d * d(y)/dt`) instead of `d(e)/dt` prevents derivative kick when the setpoint steps.
  2. **Anti-windup** (clamping or back-calculation) stops the integral term from saturating when actuators hit physical limits (`0 <= T <= T_max`).
  3. **Cascaded loops**: Outer position/velocity loop runs slower and outputs desired tilt/thrust; inner rate loop runs faster (`>= 100 Hz`) to track body rates.

- **Proportional Navigation (PN / Augmented PN)**:
  Let `R = p_target - p_ego` be the line-of-sight (LOS) vector, `V_rel = v_target - v_ego`, and closing speed `V_c = -dot(R, V_rel) / ||R||`.
  The LOS angular rate vector is:
  ```text
  lambda_dot = (R x V_rel) / ||R||^2
  ```
  Pure / True PN commands lateral acceleration proportional to LOS rotation rate:
  ```text
  a_cmd = N * V_c * (lambda_dot x u_los)   (typically N in [3.0, 5.0])
  ```
  **Intuition**: If LOS rate `lambda_dot == 0` and `V_c > 0`, you are on a **constant-bearing collision course**. PN drives `lambda_dot -> 0` rather than chasing the target's tail (pure pursuit), which wastes energy and overshoots against crossing targets.

### 3. Failure Modes & Cross-Project Reusable Patterns
- **Failure mode: Integrator windup during target handoff** -> Clamp integral state whenever thrust/angle saturates.
- **Failure mode: Gimbal lock in aggressive climbs** -> Store orientation as unit quaternion `q`, only convert to Euler for human logging.
- **Reusable pattern**: First-order actuator lag + semi-implicit Euler/RK4 + quaternion integration is a universal template for any drone, rover, or rocket simulator.
"""

PRIMER_CH3 = """## First-Principles RL Environments, Reward Shaping & Training Algorithms

### 1. MDP Formulation for 3D Intercept
An intercept task is a continuous-state, continuous-action Markov Decision Process `(S, A, P, R, gamma)`:
- **State `s_t`**: Relative target position/velocity in body frame (so policy is invariant to absolute world coordinates!), ego attitude (sin/cos or quaternion/rotation matrix), body rates, previous action (for smoothness), and optionally target range/closing speed.
- **Action `a_t in [-1, 1]^4`**: Mapped to `[roll_rate_cmd, pitch_rate_cmd, yaw_rate_cmd, thrust_cmd]` or `[roll, pitch, yaw_rate, collective_thrust]`.
- **Discount factor `gamma` (e.g., `0.99`)**: Defines effective horizon `~ 1 / (1 - gamma) = 100` steps. Too small `gamma` makes the agent myopic (dives early, misses); too large slows credit assignment.

### 2. Dense Reward Shaping Without Reward Hacking
Sparse terminal rewards (`+100` on hit, `0` otherwise) fail in 3D continuous control because random exploration almost never hits a `0.5 m` sphere from `500 m` away. We shape the reward using **potential-based and progress terms**:
1. **Range-reduction / closing potential**:
   ```text
   r_close = k_close * (d_{t-1} - d_t)   or   k_vc * dot(u_los, v_ego - v_target)
   ```
   Using `Phi(s_t) - Phi(s_{t-1})` preserves the optimal policy (Ng et al. potential-based shaping theorem) and prevents hovering near the target to farm distance bonuses!
2. **LOS alignment / heading bonus**: Penalizes or rewards `dot(camera_axis, u_los)` so the interceptor keeps the target inside its IR sensor FOV.
3. **Control effort & jerk penalty**: `-k_u * ||a_t||^2 - k_du * ||a_t - a_{t-1}||^2` prevents bang-bang chattering.
4. **Time step penalty**: `-c_time` encourages fast intercepts rather than loitering.
5. **Terminal hit / crash bonus**: Large `+R_hit` when `d < r_hit`, `-R_crash` on ground impact.

### 3. Why SAC & PPO Work Here (and Key Math)
- **PPO (On-Policy Actor-Critic)**: Clips policy ratio `r_t(theta) = pi_theta(a|s) / pi_old(a|s)` inside `[1 - eps, 1 + eps]` so a bad batch cannot destroy the policy. Easy to parallelize across vector environments, great with GAE (`lambda ~ 0.95`).
- **SAC (Off-Policy Maximum Entropy RL)**: Maximizes `E[sum R_t + alpha * H(pi(.|s_t))]`. Replay buffer reuses rare near-miss trajectories 10-50x more sample-efficiently than PPO, and automatic entropy temperature `alpha` prevents premature collapse to suboptimal pursuit curves.

### 4. Curriculum, Domain Randomization & Sim-to-Real Handoff
- **Curriculum**: Start with slow/stationary close targets (`50-150 m`), then progressively unlock faster evasive maneuvers, wind gusts, and longer initial ranges (`300-1500 m`).
- **Domain Randomization**: Randomize mass (`+-15%`), inertia, motor `tau_m`, wind vector, observation noise, and `1-3` frames of action latency every episode so the policy learns an adaptive feedback strategy rather than memorizing one nominal physics model.
- **RTL / Handoff (`rtl-handoff.md`)**: When target is lost or battery/miss occurs, transition cleanly from terminal RL guidance to safe Return-To-Launch or loiter controller.

### 5. Failure Modes & Cross-Project Patterns
- **Reward hacking**: If `r_dist = +1 / (1 + d)` is given per step without a time penalty, the drone parks at `d = 0.6 m` forever to farm reward instead of hitting! Fix: use delta-distance `d_{t-1} - d_t` plus step penalty.
- **Observation scaling mismatch**: Always normalize observations to roughly `[-1, 1]` or running mean/std (`VecNormalize`); unnormalized `range = 1500` alongside `ang_vel = 0.2` cripples neural net gradients.
"""

PRIMER_CH4 = """## First-Principles Synthetic Data Generation & Thermal IR Physics

### 1. Why Real IR Datasets Alone Fail for Counter-UAS
At `1.2 - 3.5 km`, a small quadcopter (`0.4 - 0.8 m` span) subtends:
```text
pixel_size ~ (span_m / range_m) * focal_length_px
```
With a `640-1024 px` thermal sensor (`FOV ~ 20-40 deg`), at `2500 m` a `0.5 m` quad is only `~ 2 - 5 pixels` wide! Labeling tiny sub-10px blobs by hand is noisy and inconsistent. Synthetic generation gives exact 3D-to-2D projected bounding boxes, range buckets, occlusion flags, and kinematic ground truth.

### 2. Radiometric Thermal Physics (Planck -> Emissivity -> Sensor)
A thermal camera does not measure temperature directly; it measures **radiance**:
```text
L_sensor = epsilon * L_bb(T_surface) + (1 - epsilon) * L_ambient + L_path(range)
```
where:
- **Emissivity `epsilon in [0, 1]`**: Bare brushed aluminum/carbon arms have lower emissivity (`~0.2-0.7`, reflecting cold sky), whereas hot brushless motors, ESCs, and battery packs have high emissivity (`~0.92-0.96`) and `Delta_T ~ +12 to +24 K` above ambient. Birds have feathered insulation (`epsilon ~ 0.98`, `Delta_T ~ +6 to +10 K` concentrated at torso/head).
- **Atmospheric transmission & path radiance**: Over `1-3.5 km`, Beer-Lambert attenuation `tau(R) = exp(-beta_atm * R)` reduces target contrast against the background sky/horizon, making SNR drop sharply with range.
- **Sensor PSF & AGC / Polarity Inversion**: Optical blur (Airy disk / Gaussian PSF) spreads a `1.5 px` hotspot into a `3-5 px` blob, and automatic gain control (AGC) + White-Hot / Black-Hot polarity flips grayscale contrast (`240` on `35` vs `15` on `220`). Doubling the training set via polarity inversion (`255 - img`) makes the detector polarity-invariant.

### 3. Range-Bucketed Dataset Design & Anti-Leakage Splitting
- **Buckets**: `300-800m`, `800-1200m`, `1200-2000m`, `2000-3500m`. Evaluating aggregate mAP hides failure at `2-3.5 km` because large close-up targets dominate precision/recall!
- **Split by CLIP, NEVER by FRAME**: Adjacent frames in a 30 fps clip are `99%` identical. Splitting frames randomly across train/val causes massive data leakage (`val_mAP ~ 0.99` while real generalization fails). Always split by `clip_id` (and ideally scene/asset seed).

### 4. Failure Modes & Cross-Project Patterns
- **Domain gap from clean synthetic backgrounds**: Real skies have clouds, horizon clutter, lens vignette, and fixed-pattern sensor noise (FPN). Add synthetic clouds, sensor readout noise, and polarity inversion.
- **Reusable pattern**: Stratified `clip_id`-level splitting + explicit distance/difficulty buckets is mandatory for any video detection benchmark (autonomous driving, robotics, medical video).
"""

PRIMER_CH5 = """## First-Principles IR Vision Pipeline: All 9 Algorithms, Math & Intuition

This chapter covers the complete multi-stage detection, tracking, and track-level identification architecture in `app/vision/` (using `VisionConfig` defaults from `app/vision/config.py`, plus the trained `runs/detect/runs/vision/ir_500_v1/weights/best.pt` and `identifier.json` models).

---

### Algorithm 1: Camera Motion Compensation (ORB + RANSAC Homography)
- **File**: `app/vision/motion.py` (`align_prev_frame`)
- **Problem**: If the camera pans/tilts (`v_cam != 0`), background clouds and trees move in image coordinates, causing naive frame-differencing to light up the entire sky.
- **Math**:
  1. Detect up to `nfeatures` ORB keypoints in `I_{t-1}` and `I_t`.
  2. Match binary descriptors with Hamming distance (`BFMatcher`, ratio/top matches).
  3. Fit a `3x3` projective homography `H` via **RANSAC** (`cv2.findHomography(..., cv2.RANSAC)`), which tolerates outlier moving foreground targets because `>90%` of pixels belong to the static background.
  4. Warp `I_{t-1}` into `I_t`'s coordinate frame: `I'_{t-1}(x) = I_{t-1}(H^{-1} x)`.
- **Intuition & Reuse**: Works whenever background occupies most of the frame and scene depth is large (aerial, maritime, security cameras).

### Algorithm 2: 3-Frame Temporal Difference (Ghost Cancellation)
- **File**: `app/vision/motion.py` (`IRMotionDetector`)
- **Problem**: A single 2-frame difference `|I_t - I_{t-1}|` lights up **two** blobs for one moving drone: where the drone **is now** (`t`) and the uncovered background where it **used to be** (`t-1`) — the classic "double-exposure ghost"!
- **Math**:
  Compute two aligned differences (using frames separated by `temporal_dt_s = 0.10 s`):
  ```text
  D_1 = |I_t - I'_{t-1}|
  D_2 = |I_t - I'_{t-2}|
  M_t = min(D_1, D_2)   (element-wise pixel minimum)
  ```
- **Worked Trace**:
  Suppose a bright drone (`240`) moves right on a dark sky (`35`):
  - At `x_old` (where it was at `t-1`): `I_t = 35`, `I'_{t-1} = 240`, `I'_{t-2} = 35` -> `D_1 = 205`, `D_2 = 0` -> `min(205, 0) = 0`! **Ghost cancelled!**
  - At `x_now` (where it is at `t`): `I_t = 240`, `I'_{t-1} = 35`, `I'_{t-2} = 35` -> `D_1 = 205`, `D_2 = 205` -> `min(205, 205) = 205`! **True current position survives!**
- **Failure Mode**: If the target moves slower than `1 px` per `temporal_dt_s`, `I_t` overlaps `I'_{t-1}` and `M_t` shrinks (compensated by YOLO). Threshold `M_t` + morphological open/close -> connected components -> normalized motion boxes.

### Algorithm 3: Sub-Sampled / Multi-Threshold YOLO11s Detector
- **File**: `app/vision/detector.py`, `app/vision/config.py`
- **Idea**: Run YOLO11s (`img_size=1024`) with a low candidate threshold `yolo_conf_low = 0.10` so distant `3-6 px` targets aren't discarded before temporal fusion, while high-confidence hits (`>= yolo_conf_high = 0.45`) can stand alone.
- **Training note**: On `ir_500_v1` (60 epochs), YOLO11s achieved `all P=0.944, R=0.818, mAP50=0.842`, `quad P=0.953, R=0.978, mAP50=0.972`, `bird P=0.935, R=0.659, mAP50=0.711`. Birds are harder per-frame (`R=0.659`) because small distant birds look like tiny gray blobs—which is why Stage 4 exists!

### Algorithm 4: Weighted Sensor Fusion & Wake Suppression
- **File**: `app/vision/fusion.py` (`fuse_detections`, `_claim_wake`)
- **Math**:
  Pair YOLO boxes `Y` and Motion boxes `M` via greedy/IoU + center-distance matching (`iou_thresh = 0.25`):
  ```text
  S_fused = (1 - fusion_alpha) * p_Y + fusion_alpha * p_M   (fusion_alpha = 0.40)
  ```
  Wait: why `0.60 * p_Y + 0.40 * p_M`? Because YOLO provides semantic class + tight box (`60%`), while Motion catches cold/tiny moving blobs (`40%`). A detection is kept if `S_fused >= confirm_thresh` (`0.50`) or single-sensor `p_Y >= yolo_conf_high`.
- **Wake Suppression (`_claim_wake`)**:
  Even with 3-frame min-diff, video compression (`mp4v`) ringing and slight motion blur can leave residual motion fragments behind a fast-moving box. `_claim_wake` suppresses unmatched motion boxes lying within `max(1.6 * max(w, h), 0.035)` normalized units of a matched YOLO/fused box so they don't spawn phantom `track_id=2` trailing tracks!

### Algorithm 5: Cascaded Hungarian Association + Alpha-Beta Kalman Tracker
- **File**: `app/vision/tracker.py` (`KalmanTrackManager`, `TrackState`)
- **Why Cascaded Matching?**
  If you match all detections to all tracks in one cost matrix, a noisy unconfirmed motion blip can steal a confirmed drone's track. Instead:
  1. **Predict** each track's state `(cx, cy)` forward by `dt * (vx, vy)`.
  2. **Stage A (Semantic / Confirmed)**: Solve linear assignment (`scipy.optimize.linear_sum_assignment` — Hungarian algorithm) between existing tracks and detections with class compatibility + distance gate (`track_match_dist_norm = 0.06`).
  3. **Stage B (Motion / Remaining)**: Match remaining unmatched detections to remaining tracks by pure spatial distance.
  4. **Alpha-Beta State Update**:
     ```text
     r = z_t - x_pred
     x_new = x_pred + alpha * r
     v_new = v_pred + (beta / dt) * r
     ```
  5. **Lifecycle (`tentative -> confirmed -> coasting -> deleted`)**:
     - Needs `hits >= track_min_hits` (`3` frames) to become `confirmed` (suppresses 1-frame noise).
     - Survives up to `coast_max_s = 2.0 s` without detections (`coasting`) before deletion, preserving `track_id` through brief clouds/occlusions.

### Algorithm 6: Hysteresis Class Stabilizer (EMA + Margin + Streak)
- **File**: `app/vision/tracker.py` (`ClassStabilizer`)
- **Problem**: Single-frame YOLO flips `quad -> bird -> quad -> bird` mid-flight whenever aspect ratio or background noise twitches.
- **Math**:
  Maintain a probability vector `P_t` over classes:
  ```text
  P_t = (1 - beta) * P_{t-1} + beta * p_obs     (beta = 0.20, so 80% memory, 20% new evidence)
  ```
  Suppose current locked label is `c_lock`. A switch to `c_new != c_lock` ONLY happens if **both**:
  1. **Margin gate**: `P_t[c_new] >= P_t[c_lock] + class_switch_margin` (`+0.20`), AND
  2. **Streak gate**: Condition (1) holds for `class_switch_streak = 5` consecutive frames!
- **Intuition**: Even if YOLO is 100% wrong for 2 frames (`0.20` weight each), `P_t` barely nudges and the `5`-frame streak resets to `0` as soon as YOLO recovers. Zero mid-flight flicker!

### Algorithm 7: Stage 4 Track-Level Feature Extractor (12 Kinematic & Radiometric Features)
- **File**: `app/vision/identifier.py` (`TrackFeatureExtractor`, `IDENTIFIER_FEATURE_NAMES`)
- **Core Idea**: Instead of classifying a single `8x8 px` frame, wait `2.0 - 5.0 s` (`id_min_window_s = 2.0`, `id_max_window_s = 5.0`) to accumulate a trajectory + thermal history, then extract **12 physics-grounded features**:
  1. `yolo_quad_vote`, `yolo_bird_vote`: Time-averaged YOLO confidence votes per track.
  2. `flock_neighbors_mean`: Mean number of peer tracks within `id_flock_radius_norm = 0.15` (birds often flock; solo intercept/recon quads rarely fly in tight 5-target flocks).
  3. `speed_median`, `speed_cv`: Median image-plane speed and coefficient of variation (`std / mean`). Birds flap/glide/gust (higher `speed_cv`); quads cruise smoothly.
  4. `turn_rate_rms`, `path_straightness`: RMS heading change rate and `net_displacement / total_path_length in [0, 1]`.
  5. `vert_bob_rms`: Vertical oscillation RMS around smoothed trajectory (flapping wingbeat / bobbing signature).
  6. `aspect_ratio_cv`: Variation of `w / h` over time (flapping wings oscillate bounding box aspect ratio).
  7. `box_size_px_median`: Median pixel scale.
  8. `thermal_contrast_abs`, `thermal_contrast_cv`: Radiometric SNR against local background ring:
     ```text
     contrast = max(|p95 - bg|, |p05 - bg|) / (bg_spread + 1.0)
     ```
     **Why `max(|p95 - bg|, |p05 - bg|)`?** Using both `p95` (95th percentile) and `p05` (5th percentile) handles **both White-Hot and Black-Hot IR polarities** automatically, while dividing by `bg_spread + 1.0` normalizes for sensor gain/contrast!

### Algorithm 8: Balanced L2 Logistic Regression TrackIdentifier
- **File**: `app/vision/identifier.py` (`TrackIdentifier`)
- **Math**:
  Standardize features `z = (x - mu) / sigma`, then predict `P(quad | z) = sigmoid(w^T z + b)` trained with L-BFGS / gradient descent minimizing class-balanced binary cross-entropy + L2 weight decay `0.5 * lambda * ||w||^2`.
- **Why Logistic Regression instead of a deep MLP?**
  - **Interpretable weights** (we can literally read the model's brain: on `ir_500_v1`, `train_acc=1.0` on 1,358 tracks, `val_acc=0.9685` on 222 tracks with `quad 106/106`, `bird 109/116`, weights `yolo_quad_vote=+3.262`, `yolo_bird_vote=-3.056`, `flock_neighbors_mean=-1.576`, `thermal_contrast_abs=+0.631`).
  - **Tiny & fast**: Sub-millisecond inference, immune to overfitting on ~1k tracks, zero GPU dependency.
- **Stage 4 Integration (`app/vision/pipeline.py`)**: Once a track has `>= id_min_window_s` (`2.0 s`), `TrackIdentifier` emits a calibrated class probability into a per-track Stage 4 `ClassStabilizer` (`source="stage4"`).

### Algorithm 9: Per-Clip `>= 75%` Pass-Gate Bucket Evaluator
- **File**: `app/vision/eval_buckets.py` (`evaluate_clip`, `evaluate_clips_by_bucket`)
- **Why Frame Accuracy Lies**: If a 30-frame clip has 10 background bird frames and 20 target frames, frame-level accuracy weights clips unevenly and hides mid-flight label flips.
- **Clip Pass-Gate Rule**: A clip passes only if `correct_frames / eval_frames >= clip_pass_frame_frac` (`0.75`), reported separately across all 4 range buckets (`300-800m`, `800-1200m`, `1200-2000m`, `2000-3500m`).
"""

PRIMER_CH6 = """## First-Principles Web UI Architecture, Replay & Verification Engineering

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
"""


def build_chapters(idx: KnowledgePackIndex, kg: dict[str, Any]) -> dict[str, str]:
    """Generate the 6 deep-study markdown chapters + README.md."""
    proj = kg.get("project", {})
    header_meta = (
        f"_Project: `{proj.get('name', 'python-simulator')}` | "
        f"Commit: `{proj.get('gitCommitHash', 'unknown')[:12]}` | "
        f"Analyzed files: `{len(idx.lessons_by_file)}`_\n\n"
    )

    ch1 = (
        "# Chapter 01: System Overview, Architecture Tour & Project Roadmap\n\n"
        + header_meta
        + PRIMER_CH1
        + "\n\n---\n\n"
        + idx.render_layer_inventory_table()
        + "\n\n---\n\n"
        + idx.render_tour()
        + "\n\n---\n\n"
        + _inline_docs(
            "Core Project & Future Architecture Docs",
            [
                "README.md",
                "app/docs.md",
                "future/plan.md",
                "future/roadmap.md",
                "future/mlops_pipeline.md",
            ],
        )
        + "\n\n---\n\n"
        + idx.render_layers(["layer:docs-config"])
    )

    ch2 = (
        "# Chapter 02: Physics, 6-DOF Dynamics, Guidance & Control Math\n\n"
        + header_meta
        + PRIMER_CH2
        + "\n\n---\n\n"
        + _inline_docs(
            "Authoritative Dynamics, Guidance, Navigation & Control Docs",
            [
                "app/dynamics/docs.md",
                "app/control/docs.md",
                "app/control/pid_and_reward_math.md",
                "app/guidance/docs.md",
                "app/navigation/docs.md",
                "app/environmental/docs.md",
            ],
        )
        + "\n\n---\n\n"
        + idx.render_layers(["layer:dynamics-physics", "layer:control-guidance"])
    )

    ch3 = (
        "# Chapter 03: RL Environments, Reward Shaping & Training Workflows\n\n"
        + header_meta
        + PRIMER_CH3
        + "\n\n---\n\n"
        + _inline_docs(
            "Authoritative RL Reward, Training, Workflow & RTL Handoff Docs",
            [
                "app/reward_functions/docs.md",
                "app/training/docs.md",
                "app/training/rtl-handoff.md",
                "app/workflow/docs.md",
            ],
        )
        + "\n\n---\n\n"
        + idx.render_layers(["layer:rl-environments-rewards", "layer:training-workflows"])
    )

    ch4 = (
        "# Chapter 04: Synthetic Data Generation & Thermal IR Physics\n\n"
        + header_meta
        + PRIMER_CH4
        + "\n\n---\n\n"
        + _inline_docs(
            "Authoritative Datagen & Isaac Sim Thermal Modeling Docs",
            [
                "app/datagen/docs.md",
                "app/datagen/plan.md",
                "app/datagen/implementation_guide.md",
                "app/datagen/isaac_catchup.md",
                "app/datagen/sketchfab_models.md",
            ],
        )
        + "\n\n---\n\n"
        + idx.render_layers(["layer:datagen-synthetic"])
    )

    ch5 = (
        "# Chapter 05: IR Vision Pipeline — Math, Algorithms & Cross-Project Intuition\n\n"
        + header_meta
        + PRIMER_CH5
        + "\n\n---\n\n"
        + idx.render_layers(["layer:vision-pipeline"])
    )

    ch6 = (
        "# Chapter 06: Web UI Architecture, Visualization & Testing\n\n"
        + header_meta
        + PRIMER_CH6
        + "\n\n---\n\n"
        + _inline_docs("Test Suite Documentation", ["app/test/docs.md"])
        + "\n\n---\n\n"
        + idx.render_layers(["layer:web-ui", "layer:tests"])
    )

    readme = """# NotebookLM Deep-Study Pack (`python-simulator`)

This folder is auto-generated from `.ua/knowledge-graph.json` (`1,220` nodes, `3,249` edges, `9` layers, `10` tour steps), `.ua/code-lessons.json` (`190` files), existing project docs, and first-principles math/algorithm primers.

## Chapters (Upload All 6 `.md` Files to NotebookLM)

1. `01_system_overview_and_tour.md` — Dual-loop architecture, 10-step tour, 9-layer map, roadmap & MLOps docs.
2. `02_physics_and_control_math.md` — 6-DOF rigid-body dynamics, quaternions, motor lag, PID anti-windup, Proportional Navigation, wind/drag.
3. `03_rl_envs_rewards_and_training.md` — MDP formulation, potential-based reward shaping, SAC/PPO intuition, curriculum, RTL handoff.
4. `04_synthetic_datagen_and_ir_physics.md` — Radiometric IR physics (Planck/emissivity/atmospheric attenuation), range buckets, anti-leakage clip splits.
5. `05_ir_vision_pipeline_math_and_algos.md` — All 9 vision algorithms (ORB+RANSAC, 3-frame min-diff, YOLO11s, fusion + wake suppression, cascaded Hungarian Kalman, hysteresis EMA, Stage 4 12-feature TrackIdentifier, logistic regression, 75% clip pass-gate).
6. `06_web_ui_architecture_and_testing.md` — React/FastAPI web viewer, static viewport UX, deterministic mock-detector test patterns.

## How to Refresh After Code Changes

```bash
uv run python scripts/export_notebooklm_pack.py
```

## Copy-Pasteable NotebookLM Prompts

### Prompt 1 — Deep Slide Deck (Architecture + Math + Cross-Project Patterns)
> Build a technical slide deck teaching the algorithms and math in these 6 chapters from first principles. Include: (1) the dual-loop interceptor architecture, (2) 6-DOF quadrotor & Proportional Navigation equations, (3) dense intercept reward shaping without reward hacking, (4) all 9 IR vision algorithms with worked examples (especially 3-frame ghost cancellation, wake suppression, hysteresis EMA, and the 12-feature Stage 4 TrackIdentifier), and (5) a final slide of reusable patterns for other robotics/CV projects.

### Prompt 2 — Hard Intuition & Debugging Quiz
> Generate a 15-question hard engineering quiz (with detailed answer key citing the exact equations and files) testing deep intuition rather than memorization. Include failure-mode scenarios: why 2-frame differencing creates ghosts, how `_claim_wake` prevents phantom `track_id=2`, why `max(|p95 - bg|, |p05 - bg|)` works for inverted IR polarity, why per-frame splitting leaks data, and why `1/(1+d)` reward causes hovering instead of interception.
"""

    return {
        "README.md": readme,
        "01_system_overview_and_tour.md": ch1,
        "02_physics_and_control_math.md": ch2,
        "03_rl_envs_rewards_and_training.md": ch3,
        "04_synthetic_datagen_and_ir_physics.md": ch4,
        "05_ir_vision_pipeline_math_and_algos.md": ch5,
        "06_web_ui_architecture_and_testing.md": ch6,
    }


def main() -> None:
    kg = _load_json(UA_DIR / "knowledge-graph.json")
    lessons = _load_json(UA_DIR / "code-lessons.json")
    idx = KnowledgePackIndex(kg, lessons)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chapters = build_chapters(idx, kg)

    print(f"[export_notebooklm_pack] writing {len(chapters)} files to {OUT_DIR}/")
    for filename, content in chapters.items():
        out_path = OUT_DIR / filename
        out_path.write_text(content, encoding="utf-8")
        kb = len(content.encode("utf-8")) / 1024.0
        print(f"  - {filename:<38} {kb:7.1f} KB")


if __name__ == "__main__":
    main()
