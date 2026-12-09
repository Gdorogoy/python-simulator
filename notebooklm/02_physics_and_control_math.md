# Chapter 02: Physics, 6-DOF Dynamics, Guidance & Control Math

_Project: `python-simulator` | Commit: `f76633b766bd` | Analyzed files: `190`_

## First-Principles Physics, 6-DOF Dynamics, Guidance & Control Math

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


---

## Authoritative Dynamics, Guidance, Navigation & Control Docs

### Source Doc: `app/dynamics/docs.md`

# dynamics

## Purpose
The physics engine. Holds the drone's physical description and the only code allowed to change its true state.
Everything else (envs, controllers, policies) reads that state or sends commands into it.

## Files

| File | What it holds |
|---|---|
| `drone_params.py` | The single source of the airframe numbers (mass, inertia, arm, max rpm, motor lag, drag) and the angle-style action bounds. Every plant, PID and tuner reads it, so numpy and Isaac cannot drift apart. Changing a value means retraining. |
| `drone.py` | Data types: `Vector3D`, `Quaternion`, `RotorConfig`, `QuadConfig`, `QuadState`, and the builders `create_quad_rotors`, `create_quad_config`, `create_initial_state`. |
| `angle_style_methods.py` | Numpy physics, one drone at a time. This is the reference ("oracle") implementation. |
| `angle_style_torch_methods.py` | Batched torch mirror of `angle_style_methods.py` used by the Isaac env. It has no Isaac imports, so it can be tested without Isaac Sim. |
| `acro_style_methods.py` | Acro-style plant: `RateController` (body-rate loop) and `acro_timestamp_update`. Numpy reference. |
| `acro_style_torch_methods.py` | Batched `TorchRateController`, the torch mirror of `acro_style_methods.py`. |

## Core model
- Per rotor: thrust `F_i = k_f * w_i^2` along body z, and reaction torque `M_i = k_m * w_i^2 * spin_dir`.
- **Mixer.** The 4x4 matrix `M` maps the four rotor thrusts to `[thrust, roll, pitch, yaw]`. It is invertible, so a
  command from the policy or the PID turns into four rotor speeds through `mixer_inversion`. A combination the
  rotors cannot produce gives `w^2 < 0`, which is clipped to 0.
- **Motor lag.** Each rotor moves toward its target speed with time constant `motor_tau`, so speed can't jump.
- **Rotation.** The numpy oracle integrates `w_dot = tau / I` per axis and does **not** model the gyroscopic term
  `w x (I w)`. In Isaac, the forces and torques are handed to PhysX, which integrates the full rigid body and does include
  it. That is one reason `diff_test_trajectory.py` shows some divergence, and why the rate loop's `gyro_ff` is off for the
  numpy plant.
- **Airframe numbers** (`drone_params.py`): 1.5 kg, inertia (0.02, 0.02, 0.04) kg m^2, 0.22 m arms, motor lag 0.05 s,
  drag coefficient 0.5 on 0.05 m^2 (about 5 N at 18 m/s, a top speed of roughly 50 m/s at full thrust).
- **Angle action bounds** (`drone_params.angle_action_bounds`): thrust delta from -1x hover (zero thrust) to +2x hover
  (3x weight in total), roll/pitch torque +-1.5 N m, yaw torque +-0.5 N m. These are design limits, not the rotor maximum.
- **Hover balance.** `k_f` is solved so that 4 rotors at `hover_rpm_fraction * max_rpm` exactly cancel gravity.
- `timestamp_update` is the per-tick integrator: action -> mixer inversion -> motor lag -> forces and torques
  (thrust, drag, wind, gravity) -> new `QuadState`.

## Drone styles
Both styles share the same airframe, mixer, motor lag and integrator. They differ only in what the action means.

| Style | Action | Loop |
|---|---|---|
| **angle** (original) | `[thrust_delta, roll_torque, pitch_torque, yaw_torque]` | state -> angle error (PID, outside the plant) -> torque -> `mixer_inversion` -> motor lag -> `timestamp_update` |
| **acro** | `[thrust_delta, p_des, q_des, r_des]` body rates | state -> rate setpoint -> `RateController` (inside the plant, every physics tick) -> torque -> `mixer_inversion` -> motor lag -> `timestamp_update` |

- The acro loop never reads an attitude angle, so there is no tilt clamp and no Euler singularity in the loop: a
  `2*pi` rad/s roll for 1 s is one clean flip (`scripts/isaac_lab/diff_test_acro.py`).
- **Rate gains** come from pole placement on the motor lag, with no search: the closed loop is
  `kp / (motor_tau s^2 + s + kp)`, so `kp = 1 / (4 zeta^2 motor_tau)` (10.2 1/s at `zeta=0.7`, `motor_tau=0.05`).
- **Torque clip** is `TORQUE_MARGIN` (0.5) times the hover torque authority, which leaves headroom for collective
  thrust. Yaw authority is only about 0.29 N*m (`k_m` is 2% of `k_f`), so a large `r_des` saturates.
- `MAX_BODY_RATE` = (6, 6, 3) rad/s sets the acro action bounds.
- In Isaac, the rate loop runs in `_apply_action` (each of the `decimation` substeps, at 240 Hz) on
  `root_ang_vel_b`, so it is faster than the 60 Hz policy. Use `Isaac-Acro-Drone-Direct-v0` / `AcroDroneEnvIsaacCfg`,
  or `BaseDroneEnv(..., drone_style="acro")`.
- A policy is tied to its style: the same four action numbers mean torques for angle and rates for acro, so an angle checkpoint cannot be run
  or scored on the acro plant, or the other way round (why, and how the evals differ: `training/docs.md` "Angle vs acro").
- `gyro_ff` adds `w x (I w)` feedforward. The numpy integrator does not model that term, so it is off by default.

## Edge cases / gotchas
- **Orientation update.** `angular_velocity` is in the body frame (p, q, r), so the per-tick rotation composes on
  the right: `current_rot * delta_rot`. Composing on the left is only correct for a world-frame rate, and it
  diverges as soon as the drone isn't level.
- **Drag** is forced to zero below 0.01 m/s to avoid dividing by a near-zero speed. Both implementations do this.
- **Quaternions over Euler angles.** At pitch = 90 deg, roll and yaw become the same axis (gimbal lock).
  Quaternions have no such singularity.

## Torch mirror
- `angle_style_torch_methods.py` must match `angle_style_methods.py` exactly (the files were renamed from `torch_methods.py` /
  `methods.py` when the acro style was added). `scripts/isaac_lab/diff_test_physics.py` checks this in
  float64. The env runs float32.
- Frames: torque and angular velocity are in the body frame, and linear force and velocity are in the world frame.
  The caller (`base_drone_env_isaac.py`) rotates into whatever frame Isaac's wrench API expects.
- Rotor geometry and coefficients are plain `(4,)` tensors shared by all envs. Every env uses the same
  `QuadConfig`: there is no per-env domain randomization (mass and wind sampling exist but are disabled).

## Depends on
`numpy`, `scipy` (`Rotation`), `torch`. No other `app` package.

### Source Doc: `app/control/docs.md`

# control

## Purpose
The classical controllers and the imitation-learning pipeline built on them. The PID has three jobs:
- **teacher** for behaviour cloning and DAgger;
- **baseline** that RL is scored against;
- **midcourse pilot** in the two-phase system, flying the drone until the RL policy takes over.

## Files

| File | What it holds |
|---|---|
| `pid.py` | `PIDController`: cascaded position -> attitude P(I)D (numpy, one drone). |
| `tilt.py` | `tilt_cone_np` / `tilt_cone_torch`: the one isotropic tilt-cone clamp (`|roll, pitch| <= tan(max_tilt)`) used by the PID, the teacher, the carrot and LOS. |
| `torch_pid.py` | `TorchPIDController`: batched mirror with per-env gains, plus `assign_gains_by_distance`. |
| `los.py` / `los_np.py` | Line-of-sight velocity controller: `velocity_to_action` (shared by the LOS teacher and the threat/runner drones) and `chase_velocity` / `hold_velocity`. The two files are identical maths (torch / numpy); `test_los_np.py` diffs them. |
| `tune_pid.py` | Closed-form gains per distance -> `best_pid_gains_per_dist.json` and `best_pid_gains.json`. |
| `step_budget.py` | `steps_for_dist`: episode step budget per distance. |
| `collect_demonstrations.py` | PID (obs, action) datasets (numpy and batched Isaac). |
| `collect_demo_isaac.py` | CLI: pipeline step 1, collect demonstrations in Isaac. |
| `pretrain_bc.py` | Behaviour cloning on a demo dataset (pipeline step 2). |
| `dagger.py` / `dagger_isaac.py` | DAgger refinement (library and Isaac CLI, pipeline step 3). |
| `two_phase.py` | `CarrotController` + `TwoPhaseAgent`: PID cruise, then RL handoff (used by the viewer and `record_run`). |
| `verify_pid.py` | Scores the PID on the fixed evaluation matrix used for RL checkpoints. |
| `best_pid_gains_per_dist.json` | Gains for 3/10/20/30/50/100/150/250 m (generated). |
| `best_pid_gains.json` | The 50 m entry, used as `BaseDroneEnv`'s default teacher (generated). |
| `pretrained_bc.pt`, `pretrained_bc_dagger.pt` | BC and DAgger checkpoints (64 hidden x 4 layers). |
| `pid_and_reward_math.md` | Longer derivations. |

## PID
- **Outer loop:** `accel_cmd = kp_pos * err - kd_pos * vel`. The x/y acceleration becomes a desired tilt (`accel / g`,
  scaled isotropically onto the tilt cone `|roll, pitch| <= tan(max_tilt_rad)` by `tilt.py`; one definition shared by
  the numpy PID, the torch teacher, the carrot and LOS). z drives thrust directly.
- The world-frame x/y acceleration is rotated by **-yaw** into the drone's heading frame before mapping to roll and
  pitch. Without this, the mapping is only correct at yaw = 0.
- **Inner loops:** roll, pitch and yaw torque from the attitude error and rate.
- The output is **clipped to the env's action bounds**. `pretrain_bc` maps labels through `atanh` into raw pre-tanh
  space, so an unclipped label would turn into a huge target, not the command the env would actually apply.
- The `ki_*` knobs exist but default to 0.

## PID tuning (`tune_pid.py`)
There is no search: the gains come from pole placement on the real plant (`create_quad_config` numbers).
- **Position loop** (a mass-normalised double integrator): `kp = wn^2`, `kd = 2 * zeta * wn`.
  `wn` comes from the settle-time budget `steps_for_dist(d) * dt * SETTLE_TIME_FRACTION`, using
  `ln(d / HIT_THRESHOLD)` time constants. The usual "4 / (zeta * wn)" rule only gets the error down to 2% of `d`,
  which is 5 m of slack at 250 m. With the fixed 4, the 250 m case ended at 0.073 m, just short of target.
- **Attitude and yaw loops** use the same identity with inertia (`kp = I * wn^2`). They are set to a fixed multiple
  of the position bandwidth (cascade separation). The yaw multiple is lower because yaw authority comes from
  `k_m`, which is only 2% of `k_f`.
- **One gain set per distance.** `max_tilt_rad` caps the commanded tilt, so gains tight enough for 3 m saturate
  and overshoot at 250 m, and loose ones are too slow up close. The 20 m and 30 m entries were added because
  without them nearest-neighbour lookup snapped all of 10-30 m to the 10 m gains.
- **Generic gains** (`best_pid_gains.json`) are the middle of the ladder (50 m), the least-bad single compromise.
- `calibrate_approach_milestone_budget()` measures the tuned PID's best `reward_func` total, with the step penalty
  forced to 0 so the current budget constant doesn't feed into its own measurement. Copy the result into
  `rewards.APPROACH_MILESTONE_BUDGET` by hand.

## LOS velocity controller (`los.py` / `los_np.py`)
- `v_des` comes from the caller: the braking profile for the LOS teacher, full speed for a chaser. The loop is
  `a_cmd = cruise_gain * (v_des - vel)`; `a_cmd_xy` is rotated by -yaw into the heading frame and mapped to
  `roll = -a_y / g`, `pitch = a_x / g`; thrust compensates the bank (`/ cos(tilt)`).
- **The tilt clamp is isotropic, and shared.** `app/control/tilt.py` (`tilt_cone_np` / `tilt_cone_torch`) scales the
  `(roll, pitch)` vector so that `|roll, pitch| <= tan(max_tilt)`, i.e. the total tilt `atan(|a_xy| / g)` is the cap.
  The older form clipped roll and pitch **per axis** to `max_tilt`, so on a diagonal target one axis saturated first, the
  commanded direction rotated, and the teacher bowed (~90 m on a 30 deg azimuth) or left the bounds. The diagonal now gets
  the same tilt budget as a cardinal direction, and the direction is preserved. `max_tilt` is in **radians**. LOS was the
  first user of the cone; the numpy PID, the torch PID teacher (BC labels), the carrot (`two_phase.py`,
  `angle_rtl_train_isaac._carrot_action`) now call the same helper, so the limit cannot drift between controllers.
- `chase_velocity` has no braking profile and no lead; it points at `rel` and applies `speed_cap`. The tilt clamp is
  the airframe's limit, not a chaser setting.

## Imitation pipeline
1. **Demonstrations:** the PID flies; each (obs, action) pair is recorded. The start position is jittered so the
   dataset also contains corrective, off-path states. Directions cover single, pair and triple axes ("omni"), not
   only the 6 cardinal directions.
2. **BC:** actions map into raw pre-tanh space and are scored with Gaussian NLL, so large-magnitude dimensions don't
   dominate. Optional per-sample weights are supported.
3. **DAgger:** the policy flies, the PID labels the states it visits, the data is aggregated and retrained.

## DAgger
- **Recency weighting.** A pair from `k` rounds ago is kept with probability, and weighted in the loss by,
  `RECENCY_DECAY ** k` (0.85). Recent corrections dominate, while round-0 PID data fades but never disappears.
  The buffer is capped (`AGG_BUFFER_CAP_PAIRS`).
- **Numpy `dagger()`** subsamples every distance to the smallest distance's row count, because long episodes would
  otherwise dominate the loss. Jitter scales with distance (`min(0.75, 0.25 * d)`) and covers all 3 axes.
- **Isaac `dagger_base_drone_isaac()`** has no per-distance balancing. It resets the env **once**, not every
  round: a per-round reset made `hit_rate` read near zero regardless of policy quality
  (`info/PROJECT_DEFENSE_GUIDE.md` Part 8.5.1).
- `max_steps` must be passed per distance. The env default (15k) would silently truncate 100-250 m episodes, which
  need 25k-62.5k steps.

## Two-phase agent (`two_phase.py`)
- **Midcourse.** `CarrotController` (the default) is a numpy port of `angle_rtl_train_isaac`'s carrot controller. It
  tracks velocity on a trapezoid profile: ramp up to `cruise_speed`, cruise, and ramp down to `handoff_speed` by
  `switch_dist`. It holds altitude on the target z. With `cruise_speed=None`
  it uses the old analytic position-hold PID, with gains solved for the exact distance. That mode arrives at
  about 0.5-1 m/s, a state training never produced.
- **Pure pursuit.** The commanded direction is recomputed every step from the drone to the target, and progress on the
  profile is the distance already covered (`total - remaining`). On the spawn->target line this equals the old fixed-line
  controller, so short flights are unchanged. Off the line it steers the sideways error out. The old version aimed along
  the fixed spawn line with velocity feedback only, so any steady sideways drift (1-2 m/s with drag) piled up over a long
  flight: at 1500 m the drone ended 250 m off the line, never came within `switch_dist`, never handed off, and flew on at
  `handoff_speed` until out of bounds. The same case now hits (peak about 120 m off the line, then steered back in).
  `angle_rtl_train_isaac._carrot_action` still has the fixed-line form; training stays under ~250 m where the drift is small.
- **Tilt compensation differs.** The numpy `CarrotController` adds `hover * (1/cos(tilt) - 1)` to the thrust so a banked drone
  keeps its altitude. Its comment says the Isaac `_carrot_action` has the same line, but it does not (2026-10-24): the Isaac leg
  uses the plain `kp_pos * z_err - kd_pos * vz` hold. Expect the Isaac leg to sag a little more in altitude at large tilt.
- **Handoff.** Inside `switch_dist`, only the model acts. Velocity is **snapped** to the trained handoff speed
  along the line to the target, and the observation is rebuilt. That is why `record_run` logs exactly
  `speed = handoff_speed, lateral = 0` at takeover.
- `recentre_z` applies to `full`-mode policies only: after the switch, the policy sees its position relative to
  the handoff point, with z mapped down to `recentre_z` when the handoff is higher. It is ignored in `height` mode.
- Keep `switch_dist` inside the distance range the checkpoint was trained on.
- `MIN_GAIN_DIST` floors the distance used to solve the gains, because `log(d / HIT_THRESHOLD)` breaks below it.
  The real target is never moved.

## Edge cases / gotchas
- `tune_pid.py` solves for 0.05 m precision, which is tighter than the 0.25 m hit radius.
- `collect_demonstrations_base_drone_isaac` uses one episode length for every env. That is fine up to about
  50-60 m; longer distances get truncated.
- Regenerate in order after re-tuning: `tune_pid` -> demonstrations -> BC -> DAgger.

## Depends on
`numpy`, `scipy`, `torch`. Internally: `dynamics`, `environmental`, `reward_functions.rewards`, `guidance.train`
(`ActorCritic`), `training.eval_matrix`.

### Source Doc: `app/control/pid_and_reward_math.md`

# PID gains and reward budget: the math

Two separate derivations that feed into each other: `tune_pid.py` computes
PID gains per distance by closed-form pole-placement (no search), and
`rewards.py`'s `reward_func` uses that *same* tuned PID to measure its own
`APPROACH_MILESTONE_BUDGET` constant. Both are worked through below with the
actual numbers currently in the repo, so this doc goes stale the moment
either file's constants change -- it's a snapshot of *how* to recompute
them, not a promise the numbers below still match `git diff`.

## Part 1 -- PID gains (`app/control/tune_pid.py`)

### The plant

`PIDController.compute_action` treats the position loop's output directly
as commanded acceleration:

```
accel_cmd = kp_pos * pos_err - kd_pos * vel
```

and maps it to a tilt angle (`accel_cmd / g`, clamped to `max_tilt_rad`).
Treated as mass-normalized, that's a plain double integrator
(`pos'' = accel_cmd`), so standard 2nd-order pole placement applies
directly:

```
kp_pos = wn_pos**2
kd_pos = 2 * zeta_pos * wn_pos
```

The attitude (roll/pitch) and yaw loops obey the same identity, but through
`I * angular_accel = torque` instead (`angular_acceleration()` in
`dynamics/angle_style_methods.py` divides net torque by inertia per axis):

```
kp_att = I_xx * wn_att**2      kd_att = 2 * zeta_att * wn_att * I_xx
kp_yaw = I_zz * wn_yaw**2      kd_yaw = 2 * zeta_yaw * wn_yaw * I_zz
```

### Choosing `wn_pos`: settling time, not the generic 2%-band rule

The naive rule of thumb "settling time `t_s = 4 / (zeta * wn)`" targets the
error decaying to **2% of the initial error** -- e.g. 5m of slack left over
at `dist=250m`. That's nowhere near this controller's actual target: reach
`HIT_THRESHOLD = 0.05m`, regardless of how far `dist` is. Modeling the
closed-loop error envelope as `error(t) ~= dist * exp(-zeta * wn * t)` (valid
for a near-critically-damped 2nd-order system) and solving
`error(settle_time) = HIT_THRESHOLD` for `wn` instead:

```
wn_pos = ln(dist / HIT_THRESHOLD) / (zeta_pos * settle_time)
```

where `settle_time = steps_for_dist(dist) * DT * SETTLE_TIME_FRACTION` --
half of the per-distance step budget (`SETTLE_TIME_FRACTION = 0.5`), leaving
the other half as margin for jitter/off-axis approach/imitation noise rather
than tuning to the exact deadline.

The number of time-constants this needs **grows with distance** --
`ln(3/0.05) ~= 4.1` at 3m vs `ln(250/0.05) ~= 8.5` at 250m -- which is why
the old fixed "4" constant under-budgeted `wn` at long range (verified: at
250m it landed at 0.073m, just short of the 0.05m target, right at the step
budget).

### Inner-loop bandwidth separation

Roll/pitch and yaw both run at a fixed multiple of `wn_pos` (cascade-control
rule: an inner loop has to track its setpoint much faster than the outer
loop moves it, or the two fight each other):

```
wn_att = BANDWIDTH_SEP_ATT * wn_pos     (BANDWIDTH_SEP_ATT = 5.0)
wn_yaw = BANDWIDTH_SEP_YAW * wn_pos     (BANDWIDTH_SEP_YAW = 2.0)
```

Yaw's multiplier is deliberately smaller: yaw torque authority comes from
`k_m = kf_km_ratio * k_f` (`create_quad_rotors`), only 2% of the thrust
coefficient, so demanding the same bandwidth as roll/pitch would need torque
the rotors can't actually deliver without saturating `max_rpm`.

### Worked example -- `dist = 3m`

Constants: `G = 9.81`, `MAX_TILT_RAD = 0.3`, `HIT_THRESHOLD = 0.05`,
`I_xx = I_yy = 0.02`, `I_zz = 0.04` (from `create_quad_config(mass=1.5,
inertia=(0.02,0.02,0.04), ...)`), `zeta_pos = zeta_att = 0.85`,
`zeta_yaw = 0.9`, `DT = 1/240`.

```
steps_for_dist(3)  = max(1800, int(750*3/3))  = 1800
settle_time         = 1800 * (1/240) * 0.5     = 3.75 s
wn_pos               = ln(3/0.05) / (0.85*3.75) = 4.0943 / 3.1875 = 1.2846 rad/s

kp_pos = 1.2846**2                     = 1.6502
kd_pos = 2*0.85*1.2846                 = 2.1838

wn_att = 5.0 * 1.2846                  = 6.4230
kp_att = 0.02 * 6.4230**2              = 0.8251
kd_att = 2*0.85*6.4230*0.02            = 0.2184

wn_yaw = 2.0 * 1.2846                  = 2.5692
kp_yaw = 0.04 * 2.5692**2              = 0.2640
kd_yaw = 2*0.9*2.5692*0.04             = 0.1850

saturation_ratio = kp_pos*3 / (9.81*0.3) = 4.9506 / 2.943 = 1.68
```

`saturation_ratio > 1` means the position loop commands more tilt than
`max_tilt_rad` at the initial (full-distance) error -- it starts saturated
and coasts at max tilt before desaturating on approach. Expected and fine at
short range; `compute_gains_for_distance()` prints it per distance so a run
that saturates unexpectedly hard is easy to spot.

The same formulas at every distance in `DISTANCES = (3, 10, 50, 100, 150,
250)` produce `best_pid_gains_per_dist.json`; the middle entry (currently
50m) is also written to `best_pid_gains.json` as the one generic fallback
gain set `BaseDroneEnv`'s own default `pid_teacher` loads.

`verify_gains()` then runs each derived gain set through the real sim (every
axis, a couple of target yaws) purely as a sanity check -- it's diagnostic
logging to catch a derivation bug, not a search: nothing about the gains
themselves is adjusted based on the result.

## Part 2 -- reward budget (`app/reward_functions/rewards.py`)

### The pieces of `reward_func`

```
reward_func(env):
    terminal_checks -> oob / attitude-ROLL / attitude-PITCH penalties (summed, can co-occur)
    hit_target(dist) -> HIT_REWARD if dist < HIT_THRESHOLD            (currently 50)
    phi-shaping:  phi(now) - phi(prev)   where phi = -L1_dist / start_dist
    step_penalty: -(TARGET_FRACTION * APPROACH_MILESTONE_BUDGET) / steps_for_dist(start_dist)
    milestone_bonus: one-time 10 / 15 / 20 at 25% / 50% / 75% progress toward the target
```

`HIT_REWARD`, `TARGET_FRACTION`, and the milestone fractions/bonuses are
picked, not derived -- `HIT_REWARD` specifically had to be *small enough*
that it doesn't dominate PPO's advantage estimates (see the comment next to
it in `rewards.py`: 1000 was ~100-1000x every other term and wrecked
training; 50 keeps it in the same order of magnitude as the milestones).
`APPROACH_MILESTONE_BUDGET`, unlike those, **is measured**, not picked.

**The shaping term is deliberately `phi_now - phi_prev`, not
`GAMMA * phi_now - phi_prev`.** Using PPO's own `GAMMA<1` here looks natural
(it's the textbook potential-based-shaping formula `F = γΦ(s')-Φ(s)`) but
leaves a residual `(GAMMA-1)*phi_now` every step even when nothing moves --
and since `phi` is always ≤0, that residual is *positive*. Confirmed by
hand: with `GAMMA=0.97` a drone commanded to do nothing at a 3m axis-aligned
target earned **+0.013 reward every step** (`(1-0.97)*1.0 - step_penalty`),
~+23 over a full 1800-step non-progressing episode -- nearly half of
`HIT_REWARD`, entirely undoing `step_penalty`'s purpose. Plain
`phi_now - phi_prev` is exactly the per-step *change* in distance-to-target:
zero when nothing changes, positive only on real progress -- reconfirmed by
hand after the fix: the same idle drone now earns exactly `step_penalty`
(negative) every step, nothing more.

### What `APPROACH_MILESTONE_BUDGET` means and how it's measured

The idea: `step_penalty` should cost the episode a *fraction*
(`TARGET_FRACTION = 0.25`) of the best reward a controller could realistically
earn on this task -- not an arbitrary constant. "The best reward a
controller could realistically earn" is operationalized as: run the tuned
PID (the same gains from Part 1) through the real `reward_func`, with
`step_penalty` itself forced to zero (so the measurement isn't contaminated
by the very quantity it's used to derive), and take the max cumulative
reward observed. That's `calibrate_approach_milestone_budget()` in
`tune_pid.py`:

```
for dist in (3, 10):
    for a few random directions/yaws at that distance:
        run the tuned PID for one full episode against reward_func
        (APPROACH_MILESTONE_BUDGET patched to 0.0 for the duration)
        keep the max cumulative reward seen
```

`APPROACH_MILESTONE_BUDGET` = that max. It is **not** applied automatically
-- rerun the function and hand-copy the printed number into `rewards.py`
whenever `HIT_REWARD`, the milestone bonuses, `best_pid_gains_per_dist.json`,
or the shaping formula itself change. (The zero-patch is one subtle part:
`reward_func` reads `APPROACH_MILESTONE_BUDGET` as a live module constant,
so measuring "the max reward, budget included" while the CURRENT --
possibly stale -- budget is still driving `step_penalty` would contaminate
the number being derived. Confirmed by hand: skipping the patch measured
21.56 instead of the correct 122.18 at the time, a 5.7x error, entirely from
stale `step_penalty` eating into the measurement.)

### Worked example, current constants

`HIT_REWARD = 50`, `APPROACH_MILESTONE_BUDGET = 96.72` (measured, hit bonus
included, step_penalty excluded, measured *after* the `phi_now - phi_prev`
fix above -- the earlier 122.18 was measured under the buggy
`GAMMA*phi_now - phi_prev` formula, which also inflated the PID's own
measured trajectory reward via the same standing-still residual, just less
severely since the PID is actually moving), `TARGET_FRACTION = 0.25`:

```
step_penalty(dist=3)  = -(0.25 * 96.72) / steps_for_dist(3)   = -24.18 / 1800 = -0.0134 / step
step_penalty(dist=10) = -(0.25 * 96.72) / steps_for_dist(10)  = -24.18 / 2500 = -0.0097 / step
```

So a full, un-terminated episode at 3m "spends" at most
`0.25 * 96.72 = 24.18` total reward on time pressure (that's the point of
`TARGET_FRACTION`: it's the fraction of the measured max reward the episode
is allowed to lose purely to elapsed time, spread evenly over the step
budget) -- against a max achievable reward of `96.72` (phi-shaping +
milestones + hit), or `46.72` if it never hits at all (no `HIT_REWARD`, just
milestones + shaping). Milestones alone (`10 + 15 + 20 = 45`) are worth
almost as much as the hit bonus (`50`) precisely because `HIT_REWARD` was
deliberately shrunk into their range rather than dwarfing them.

### Recalibrating after a future change

```python
from app.control.tune_pid import calibrate_approach_milestone_budget
budget = calibrate_approach_milestone_budget(distances=(3, 10))
print(budget)  # hand-copy into rewards.APPROACH_MILESTONE_BUDGET
```

### Source Doc: `app/guidance/docs.md`

# guidance

## Purpose
The learning side and the tools for looking at its results. It holds:
- the policy network and the PPO core;
- checkpoint replay and recording, with the local web viewer;
- training plots, ONNX export, and MLflow helpers.

## Files

| File | What it holds |
|---|---|
| `train.py` | `ActorCritic`, `RolloutBuffer`, `compute_gae`, `ppo_update`, single/vec/Isaac PPO loops, critic warm-up, `load_bc_checkpoint`. |
| `record_run.py` | Replays a checkpoint in the numpy env (two-phase mp4 / evaluation) and evaluates acro checkpoints (`evaluate_acro`). |
| `serve_run.py` | FastAPI app behind the web viewer: endpoints plus the static page. |
| `dyn_track.py` | `DynRecorder`: per-frame rotor thrusts (made / wanted), torques, drag, net force and drone-to-target angles for the 3D player's side panel and vectors. |
| `web/` | The viewer page: a small React app made of plain `.js` files (no build step). See "Web viewer" below. |
| `plotting.py` | Every training/eval plot (`plot_training_run`, grad-norm views, eval matrix, DAgger, per-worker). |
| `export_onnx.py` | `.pt` -> `.onnx`, with the architecture inferred from tensor shapes. |
| `mlflow_utils.py` | `start_run`, `log_params_safe`, `log_metrics_safe`. |
| `utils.py` | `compute_grade`: one scalar score per checkpoint. |

## ActorCritic
- **Trunk:** `num_hidden_layers` Linear layers with Tanh, width `hidden`. Production uses 64 x 4. It has an
  `actor_mean` head, a state-independent `actor_log_std`, and a `critic_head`.
- **std** is bounded: `log_std = min + (max - min) * (tanh(p) + 1) / 2`.
- **Actions** are sampled in raw space, squashed with tanh, and rescaled into `[action_low, action_high]`. These are
  buffers, so they're saved in the checkpoint. `log_prob` includes the tanh + affine change-of-variables correction,
  so it's the density of the action the env actually receives.
- `detach_critic` stops value gradients from reaching the trunk. It's a runtime flag and isn't saved.
- `load_bc_checkpoint` matches `shared.*` Linear layers **by position**, because an inserted Dropout layer shifts
  the raw Sequential indices. It raises an error on a real shape mismatch.

## PPO
- `ppo_update` returns the last epoch's averaged stats (policy/value/entropy loss, approx_kl, grad_norm,
  early_stopped). Two extras, both off by default: PPO2-style value clipping (`value_clip_eps`) and teacher
  distillation (`distill_target_actions`, `distill_coef`), which adds `coef * MSE(student, teacher)`.
- **Truncation bootstrap.** A time-limit cutoff isn't a real terminal state. The missing future value is added to
  the reward using `terminal_observation`, because envs auto-reset before returning, so `next_obs` already belongs
  to the next episode.
- `isaac_ppo_train` reuses the same network, GAE and update with GPU rollouts. Pass the previous call's `final_obs`
  as `initial_obs`: resetting on every call corrupts reward-shaping state and randomises `episode_length_buf`
  (`info/PROJECT_DEFENSE_GUIDE.md` Part 8.5.1). `skip_update` collects rollouts with no update at all, for a
  "settle" period. Freezing with `requires_grad` can't do this, because backward fails with every parameter frozen.
- `adaptive_kl_lr_step` (rl_games style) shrinks the lr when `approx_kl > 2 * target` and grows it when
  `approx_kl < target / 2`.
- `warmup_critic` / `isaac_warmup_critic` train only the critic while the actor is frozen. A BC-loaded actor
  starts with a random critic, and untrained-critic advantage noise can wreck a good warm start.

## record_run
- Replays a checkpoint **deterministically** (mean action) in the numpy `BaseDroneEnv`, with no Isaac needed, and
  renders a matplotlib 3D mp4 (at most 360 frames, 24 fps).
- The architecture is inferred from the checkpoint's tensor shapes, so any training script's `.pt` loads.
  `latest_full.pt` (from `angle_rtl_train_isaac`) contains the critic and optimizer and is not an inference checkpoint.
- Modes:

```bash
python -m app.guidance.record_run ckpt.pt --two-phase --distance 200 --switch-dist 20 --cruise-speed 18   # mp4
python -m app.guidance.record_run ckpt.pt --two-phase --evaluate --n-scenarios 50 --distance 200 [--action-repeat 4] [--hit-radius 1.0] [--hit-rule trained|acro]
python -m app.guidance.record_run acro_ckpt.pt --acro --n-scenarios 75 --distance-low 3 --distance-high 5 [--action-repeat 4] [--start auto|rest]
```

- The viewer picks the plant from the checkpoint (angle or acro), because a policy only means something on the plant it was trained on
  (`training/docs.md` "Angle vs acro"). The Two-phase tab is for angle checkpoints and the Acro eval tab for acro ones; both have the
  handoff option (below). The CLI `--two-phase` is angle only.
- **`--acro` / `evaluate_acro`** scores an acro checkpoint like the trainer's `isaac_eval`: clean start from rest at (0, 0, 5), random
  direction and yaw, deterministic `tanh(mean)`, first episode only, per-distance budget (`steps_for_dist`). Endings are hit /
  oob / tilt / hover / timeout with the `AcroRewardConfig` thresholds (tilt crash at `--tilt-limit` + 30 deg), not the numpy
  reward's roll 65 / pitch 80 deg crash. `--action-repeat` is how many 240 Hz physics steps each action is held: Isaac trains at
  60 Hz (4), the numpy env steps once per call (1 = a 240 Hz policy). `--start auto` (default) launches the drone toward the target at
  the run's `--spawn-speed-low/high` read from `run_config.json` (the trainer applies that to its eval too, so a run trained with it
  is scored launched); `--start rest` forces a start from rest. Note that at 16-35 m/s one policy step moves 0.27-0.58 m, so a pass
  through the 0.25 m hit sphere can step over it. The style is read from `run_config.json` (`tilt_limit` key =
  acro), then from the saved action bounds. Acro checkpoints saved before the bounds fix carry torque-style bounds (+-0.5
  rad/s); they are evaluated with the bounds they were trained with.

- **Handoff or just the model (web viewer, both tabs).** Each tab has a "Handoff" checkbox, and the Angle tab pre-sets it from the
  selected run's `run_config.json` (`handoff`). Off = the policy flies from the spawn point by itself. On = a scripted carrot controller flies from the spawn distance to the handoff point, then the policy takes over:
  - Angle (Two-phase tab): target distance = spawn distance, switch distance = handoff point, cruise speed = max speed, handoff speed,
    plus "sideways speed" (fraction of the handoff speed, random, like the trainer's `--lateral-frac`) and "tilt at handoff" (random
    roll/pitch within +-deg, `--handoff-tilt-deg`). Both default to 0 (the old behaviour: velocity along the line, attitude untouched)
    and are pre-set from `run_config.json` for a checkpoint trained with `--handoff`. Off sends `switch_dist = distance + 1` and
    no cruise speed, so the controller never runs.
  - Acro (Acro eval tab): the same form as the angle tab (pick/upload checkpoint, target distance, switch distance, cruise speed,
    handoff speed (blank = cruise / 2), sideways fraction, tilt, test runs, seed, presets), plus acro-only tilt limit, policy rate and
    the launch "Start" used when handoff is off. Distances are single values (the batch varies direction and yaw, like the angle batch).
    The controller starts from rest at the target distance; its torque is turned into a rate command with `cmd = w + tau/(I*kp)`
    (the trainer's `angle_to_acro`). Hover (stall) is counted and closest approach measured only after the takeover; the time budget
    is that of the spawn distance. The player colours the two phases.
  - The takeover snap itself is `app/control/two_phase.snap_handoff_state`, shared by both.
- **Two-phase** flags: `--handoff-speed` (default cruise/2), `--recentre-z` (full-mode policies only).
- With `trace_every > 0`, two-phase runs log one line per simulated second: phase, distance, speed, closing and
  lateral speed, tilt, and action. The final line carries a closest-approach summary, and `info["diag"]` holds the
  same numbers. This separates a near-miss from a parked policy or one that never arrives.
- `MAX_STEPS_CAP` is a wall-clock safety cap: `steps_for_dist(5000 m)`, about 1.25M steps. A 5 km episode takes
  minutes of real time.

## Web viewer (`serve_run.py` + `web/`)
- Run with `uv run uvicorn app.guidance.serve_run:app --port 8000` and open http://localhost:8000.
- The page is `web/index.html` plus plain ES-module files (React and htm come from a CDN through the importmap in `index.html`, so there is
  nothing to install or build; it needs internet on first load). Layout of `web/js/`:

  | File | What it holds |
  |---|---|
  | `main.js`, `App.js` | Mounts the app; title, the two tabs (both stay mounted so results survive a tab switch). |
  | `tabs/AngleTab.js`, `tabs/AcroTab.js` | One file per tab: its defaults, presets, drone-specific fields (angle: re-centring; acro: tilt limit, policy rate, start) and how the form becomes a request. The page layout is the same for both. |
  | `components/HandoffFields.js`, `CheckpointCard.js` | The scenario fields (incl. hit zone radius) and the checkpoint picker that both tabs share. |
  | `components/ChasersCard.js` | The "Chasing drones" card. The acro tab shows it switched off (the acro env has no chasers yet). |
  | `components/EvalResults.js` | The single-flight and batch result views shared by both tabs: same outcome counters (hit, attitude crash, intercepted, out of bounds, hover, timeout), same per-scenario table (a cell the env cannot fill shows `-`). |
  | `components/ui.js` | Small widgets: Card, NumberField, Kpi, DataTable, Status ... |
  | `components/Player.js` | Play bar, camera buttons and options of the 3D replay. The HUD label says "RL policy" when the frame is policy-flown; otherwise the controller's name (`meta.controller`, default "controller"). A track whose `phase` is all policy (a run with no handoff) always says "RL policy". Before 2026-11-09 the label was hardcoded "PID" for every non-policy frame, so acro runs showed PID. |
  | `player/PlayerScene.js` | The three.js scene itself (drone, paths, camera, chart); no React inside. |
  | `hooks.js` | `useStoredState` (remembers a value), `useRunner` (busy/error status), `useCheckpointChoice`, `useHandoffForm`. |
  | `api.js`, `storage.js`, `format.js`, `html.js` | fetch helpers, localStorage wrapper, number formatting, the `html` template tag. |

  Edit a file and refresh the browser; the server reads them from disk on every request. A new tab = a new file in `tabs/` plus one line in `App.js`.
- `serve_run.py` is organised as: settings, checkpoint helpers, the form-field classes (`CheckpointChoice`, `TwoPhaseSettings`, `AcroSettings`),
  the endpoints, and the static mount. The endpoints are plain `def` (FastAPI runs them in worker threads), and the settings classes turn the
  form into the arguments of `record_run.py`'s functions, including the "handoff off = just the model" rule.
- It is a local dev tool: no authentication, and synchronous (a request blocks while the episode runs).
- Checkpoints are listed from `runs/` and `app/control/` (`best.pt` first, then newest). Anything else, including
  `stable_models/`, can be **uploaded** from the page.
- API:

| Endpoint | What it does |
|---|---|
| `GET /api/checkpoints` | List of checkpoints. |
| `GET /api/checkpoint_info` | Stored run config for a checkpoint. |
| `POST /api/acro/evaluate` | Acro checkpoint scored like `isaac_eval` (form, same fields as `/api/two_phase/evaluate` plus `tilt_limit_deg`, `action_repeat`, `start`; `.pt` upload allowed). |
| `POST /api/acro/trajectory` | One acro flight as per-frame pose data for the 3D player (form, same fields as `/api/two_phase/trajectory` plus the acro ones). |
| `POST /api/two_phase/record` | Two-phase mp4. |
| `POST /api/two_phase/trajectory` | Two-phase 3D trajectory data. |
| `POST /api/two_phase/evaluate` | Two-phase stats. |

- **Geometry spawn** (angle tab): `threat_spawn=geometry` plus `threat_w_head_on / threat_w_tail`, `threat_reaction_s`,
  `threat_tail_lo/hi`, `threat_jitter` (the trainer's `--threat-geometry-weights` etc.; pre-filled from the run). The numpy
  `Threats.spawn_at_handoff` is called every step while the policy flies and acts once; before it the chasers are parked 300 m up and the track's
  `threat_dist` reads 10000. Hand copy of the Isaac `_spawn_geometry`: keep them in sync.
- **Chasing drones** (angle tab): the three `/api/two_phase/*` endpoints also take `threats` (how many chasers are on, 0 = none),
  `threat_speed` and `threat_speed_min` (commanded chase speed; each chaser draws its cap from U(speed_min, speed)),
  `threat_spawn` (`uniform` or `base`), `threat_spread` / `threat_spawn_min` (uniform: shell around the base), `threat_buffer` (base:
  clearance between neighbouring bodies), `threat_radius` (collision sphere of the run, empty = the drone's own body),
  `threat_release_lo` / `threat_release_hi` (the trainer's `--threat-release-after`: fraction of the handoff distance the drone has
  covered when a chaser is released, drawn per chaser) and `threat_max_tilt_deg` (`--los-max-tilt-deg`). Defaults as in the trainer; the
  page pre-sets them from the run's config. The slot count comes from the checkpoint
  (observation = 23 + 7 per slot, plus 2 when it was trained with the rc zone timer; `layout_from_obs_dim` tells the two apart and
  the numpy env then feeds in_zone and zone seconds / zone_time, using hit_radius and zone_time from run_config.json), so asking
  for more chasers than slots is a 400. Each chaser is a drone with the learner's own physics (`timestamp_update`), flown by the
  limit-LOS controller (`control/los_np.py`, the numpy twin of `control/los.py`): straight at the drone at its speed cap, no other chase
  limit. It hovers where it spawned until the policy has taken over AND the drone has covered its release fraction; one within the
  catch radius (the run's `reward_qv2.intercept_radius`, else 0.25 m, swept per tick) ends the flight as `Intercepted`. The viewer has
  no contact: a chaser does not bounce off the drone or other chasers, `threat_radius` only sizes the drawn body and the base spacing.
  The track carries `threat_radius`; the 3D player draws each chaser in its slot colour (the Isaac palette).
- **Hit zone** (angle tab): `/api/two_phase/*` take `hit_radius` (m, empty = the run's own radius). For a `--reward rc` checkpoint
  (run_config.json `reward == "rc"`) a Hit is scored by the selected hit rule (next bullet); the flight then keeps going for
  `post_hit_steps` (6) more policy steps (a crash in that window still counts as a Hit, as `isaac_eval` keeps the first outcome). The
  3D player draws the zone sphere at the effective radius and the logs, distance plot and batch summary use it. It does not change what
  the model sees: a checkpoint trained with the zone timer keeps the `hit_radius` / `zone_time` from its run_config.json for those two
  inputs. Checkpoints without an rc run config keep the old instant rule (`rewards.reward_func` ends the flight the moment the drone is
  inside `env.hit_radius`, empty = 0.25 m).
- **Hit rule** (angle tab, rc checkpoints): the "Hit rule" selector has two settings.
  - `trained` = the run's own rule: a Hit needs the drone to stay inside the zone for the run's `zone_time` (0.05 s = 3 consecutive
    60 Hz policy steps). This is exactly what `isaac_eval` scored, so batch numbers stay comparable to `eval_hit` / `eval_roll`.
  - `acro` (the tab's default) = the acro eval's rule: the first policy step inside the radius is a Hit, and a pass through the sphere
    between two policy samples also counts (the straight-segment test from `acro_reward_v1.segment_min_dist`, which was added because
    one 60 Hz step at speed can jump over the sphere). This is a viewer override, not what the rc checkpoint trained with; batch numbers
    then mean "reached the target", not the trained metric. The zone-timer observation always keeps the trained radius/time.
  The CLI exposes the same choice as `--hit-rule trained|acro` (default `trained` for the CLI, so scripted batches stay faithful).
- **Attitude limits** (angle tab): the numpy env ends a flight as `attitude-ROLL` / `attitude-PITCH` past a roll / pitch limit. It takes them from the run (`run_config.json` -> `reward_qv2.roll_limit_deg` / `pitch_limit_deg`; `--reward rc` runs often set 360 = off), else the numpy reward's own 65 / 80 deg. Before this, a run trained with the limits off still ended at 65 deg in the viewer.
- **rc endings** (angle tab, `--reward rc` checkpoints): the old numpy `reward_func` terminals are switched off (`hit_radius = -1`,
  attitude 360 deg, `oob_radius = inf`) because they would fire every 240 Hz step with the wrong rules. `_RCTerminalChecker` in
  `record_run.py` is the numpy twin of `angle_reward_rc.compute_reward_rc` and judges once per policy step instead:
  - **tilt**: angle between body-z and world-up (from the quaternion) above `tilt_limit_deg`; isaac_eval buckets it as `roll`, so the
    viewer reports `attitude-ROLL` (the batch's `attitude` total). Roll/pitch limits are separate and usually 360 (off).
  - **hover**: `hover_limit_s` seconds (after `hover_grace_s`) with distance > hit radius and speed < `stall_speed`, outside the zone.
  - **oob**: position outside `max(oob_min_radius, oob_start_dist_mult * start distance)`, z < 0, or NaN.
  - **timeout**: the per-distance budget `steps_for_dist(distance)`, rounded up to a whole number of policy steps.
  All thresholds come from the run (`/api/checkpoint_info` returns them as `rc_*` so the page can show them). The batch totals now
  include `hover`, and each scenario carries `tilt_max_deg`, `time_s`, `mean_speed`, `policy_steps`, `hit_step` and
  `post_hit_end_reason`.
- **Policy rate** (angle tab, both drone styles): Isaac evaluates at 60 Hz (`decimation = 4`), so each policy action is held for 4
  physics steps by default. The page's "Policy rate" selector also offers 240 Hz (1 step) for comparison; the timer inputs and every rc
  terminal advance per policy step either way. A batch and a single flight use the same rate.
- **Target yaw**: like the trainer's reset, each angle flight draws the target yaw uniformly from [-pi, pi]. A batch varies direction
  and yaw per scenario. Distances are still one chosen value per batch; training's eval samples U(distance_low, distance_high).
- **Line of sight** (every `/trajectory`, angle and acro; acro reads `los_*` from the run's `acro_reward`, else acro v2 defaults): `track` gains `los_deg` (angle between the velocity and the direction to the
  target; 0 = straight at it, 90 = sideways, 180 = away), `los_reward` (the rc reward's line-of-sight term, `-los_k * m(angle)` by default, 0 below `los_min_speed`,
  per 60 Hz policy step), `los_reward_sum` (running total, each 240 Hz sim step counts a quarter) and `los_meta` (`k`, `min_speed`, `mode`,
  from the run's `reward_qv2` in run_config.json, else the rc defaults, so older checkpoints show what the term would pay). The
  player HUD shows them. Only the line-of-sight term is shown; the numpy env's own step reward is still the old `reward_func`.
- **Forces panel**: every `/trajectory` result (angle and acro) carries `track.dyn` (per frame) and `track.dyn_meta`. The player draws a
  coloured arrow per rotor (made thrust; a pale arrow for what the commanded action asks of it, red and pointing down when the mixer asks for a
  push the rotor cannot make), whole-drone vectors (thrust, wanted thrust, weight, drag, net force) and two arcs at the drone: thrust axis to the
  target line (yellow-green) and velocity to the target line (blue). The side panel lists the same numbers, how close each command is to its
  bound (`AT LIMIT`), and the angles. "Wanted" is the action pushed through the mixer with the state at that frame.
  The trajectory's `track` gains `threats` (per-frame chaser positions) and `threat_dist`; batches report a `caught` total.
  `/api/checkpoint_info` returns `num_threats`/`active_threats`/`threat_*` so the page pre-fills them. Model: `app/environmental/threats.py`.
- **Moving target (acro `--runner` runs).** `threats.Runner` is the numpy twin of the Isaac runner. It hovers on the target until the policy
  takes over (at the handoff, or at the first step), then flees from the drone at its cap, already moving, never below `runner_min_alt`.
  `_acro_episode` makes it the target, appends the 3 runner inputs (target velocity - drone velocity, `/ VEL_SCALE`), and ends a flight
  as `escape` once the runner is farther than the escape radius from its own spawn point (`Runner.escaped()`). The player draws that sphere. It uses the Isaac episode cap instead of the per-distance budget, and the trainer's out-of-bounds
  bound. The run is detected from `run_config.json` (`runner`), or from a 26-input checkpoint. The Acro tab shows a "Moving target" card,
  pre-filled from `/api/checkpoint_info` (`runner`, `runner_speed`, `runner_speed_min`, `runner_escape_dist`; empty = the run's value).
  The track gains `target` (position per frame): the player moves the hit sphere and beacon along it and draws its path. Batches count
  `escape`. The Acro tab's hit-radius field now reaches the server (`AcroSettings.hit_radius`); it used to be dropped.

- Videos and JSON summaries go to `recordings/` (gitignored). For security, a picked checkpoint path must be one of
  the listed ones.

## Plots
- `plot_training_run` draws `training_error`, `policy_std`, `distance_distribution`, `success_and_outcomes` and
  `vs_pid_baseline`. The PID line is the PID on the **same target pairs**: a high RL line next to a low PID line
  means the task is solvable and the gap is the policy's.
- The 3D grad-norm "landscape" is an interpolated surface. Only the drawn path is real data.
- Sustained-checkpoint ranking accepts a checkpoint only if its trailing window passes both the average and the
  minimum grade. This filters out lucky spikes.

## MLflow
- The store is `MLFLOW_TRACKING_URI`, or `sqlite:///mlflow.db` if that's unset. Isaac runs write
  `mlflow_isaac.db`; see the README.
- When several processes first touch a fresh sqlite store, they race to create the schema. Create the experiment
  once before starting workers.

## Depends on
`torch`, `numpy`, `matplotlib`, `imageio[ffmpeg]`, `mlflow`, `onnx`, `fastapi` and `uvicorn` (viewer only).
Internally: `environmental`, `control` (`two_phase`, `step_budget`), `reward_functions.rewards`, `training.eval_matrix`.

### Source Doc: `app/navigation/docs.md`

# navigation

## Purpose
State estimation. It reads the true state from `dynamics` (read-only) and produces an estimate with sensor noise,
delay and drift added. This is a one-way transform; it never updates the physics.

**Status:** standalone. It is **not** wired into either env's observation yet: the policy currently sees the exact
state and the exact target vector. It is the starting point for the planned server-feed and camera target estimator
(see `info/alt_model.md` section 4.2).

## Files

| File | What it holds |
|---|---|
| `kalmans.py` | Linear Kalman filter and a self-test (`test()`, `calc_diff`). |

## Model
- State `[x, y, z, vx, vy, vz]` with a constant-velocity motion model `F`. Only position is measured (`H` is 3x6).
- `Q` and `R` are scalar process and measurement noise, expanded to identity matrices.
- There is no control input (`B`, `u`): RL actions aren't known accelerations here.

## Run
```bash
uv run python -m app.navigation.kalmans
```
Prints estimated vs true state and the per-component error.

### Source Doc: `app/environmental/docs.md`

# environmental

## Purpose
Turns the physics in `dynamics` into RL environments. There are two implementations of the same task: a numpy
Gymnasium env (single drone, CPU, used for replay, evaluation and the web viewer) and an Isaac Lab env (thousands
of drones on the GPU, used for training).

## Files

| File | What it holds |
|---|---|
| `base_drone_env.py` | `BaseDroneEnv` (Gymnasium id `base_drone_env_v0`), `build_observation`, observation scales. The numpy reference. |
| `base_drone_env_isaac.py` | `BaseDroneEnvIsaac` (DirectRLEnv). Two gym ids: `Isaac-Base-Drone-Direct-v0` (angle, `BaseDroneEnvIsaacCfg`) and `Isaac-Acro-Drone-Direct-v0` (acro, `AcroDroneEnvIsaacCfg`). Also the threat drones. Importable only inside the Isaac venv. |
| `subproc_vec_base_drone_env.py` | `SubprocVecBaseDroneEnv`: runs N numpy envs across worker processes. |
| `enviorment.py` | `sample_wind_conditions` (wind vector, mass scale). |
| `threats.py` | Numpy copy of the Isaac chasing drones for the web viewer: `Threats` (each chaser a `QuadState` stepped with `timestamp_update`, flown by the numpy limit-LOS `control/los_np.py`, per-threat release latch, uniform / base spawn; and the 7-per-slot observation) and `ThreatDroneEnv` (`BaseDroneEnv` that appends them to the observation and ends the episode `Intercepted`). |

## Core

**Observation (23 dims, same layout in both envs):**

| Slice | Content | Scaling |
|---|---|---|
| 0:3 | position, depends on the position mode | symlog, `POS_SCALE = 15` |
| 3:6 | linear velocity (world) | `/ VEL_SCALE` (10 m/s): plain normalisation, not a speed cap |
| 6:10 | orientation quaternion (x, y, z, w) | raw |
| 10:13 | angular velocity (body) | `/ ANG_VEL_SCALE` (20) |
| 13:17 | rotor rpm | `/ MAX_RPM` |
| 17:20 | vector to target | symlog, `DIST_SCALE = 15` |
| 20 | distance to target | symlog |
| 21:23 | sin/cos of yaw error | sin/cos, so the +-pi wrap is continuous |

**Extra inputs (Isaac, angle trainer):** `7 * K` threat numbers when `cfg.max_threats = K`, then 2 zone-timer numbers when
`cfg.timer_obs` (the rc reward). They are always appended after the 23, never inserted, so older checkpoints still load.

**Action:** angle style `[thrust delta around hover, roll, pitch, yaw torque]`; acro style `[thrust delta, p, q, r]` (body
rates). In both, the env adds hover thrust back on. Bounds come from `dynamics/drone_params.py`.

**Timing:** physics at 240 Hz. The Isaac env uses `decimation = 4`, so the policy runs at 60 Hz. An episode lasts
at most `MAX_POLICY_STEPS * PHYSICS_DT` = 62.5 s.

**Reward:** injected. The numpy env takes `custom_reward(env)`. The Isaac env's `_compute_dones_and_reward` is
replaced per instance by `install_reward_qv1/qv2` (see `reward_functions/docs.md`).

## Position modes
- `"full"` gives obs[0:3] = symlog(x, y, z). The policy can see where in the world it is. A policy trained with the
  handoff near the origin breaks when the handoff happens 200+ m away (measured: 3/24 hits vs 24/24).
- `"height"` gives obs[0:3] = (0, 0, symlog(clip(z, 0, 30 m))). There is no absolute horizontal position, and
  "30 m up" looks the same as "200 m up". The rest of the observation is already relative or body-frame. The
  layout is unchanged, so a `full` checkpoint still loads.
- The mode must match between training (Isaac) and replay (numpy). It is stored in `run_config.json` as
  `obs_position_mode`.

## Isaac env specifics
- **Spawn and targets:** use `set_target_pairs` (a fixed pool) or `set_target_distance_range` (a fresh target each
  reset: uniform direction and random yaw). Underground directions are mirrored upward, so the 0.5 m floor clamp
  never changes the distance.
- **`set_target_distance_buckets`** replaces the single uniform distance with a weighted distance curriculum
  (`[(100, 200, 0.25), (500, 800, 0.35), (1000, 1500, 0.40)]`): one range is drawn per reset, then a uniform
  distance inside it. It overrides `set_target_distance_range` while set; `None` restores the uniform sampler.
  `_bucket_id` records the drawn bucket per env (`-1` = uniform). Used by the acro trainer's `--buckets`; the
  angle trainer keeps its single range.
- **`set_spawn_speed_range`** spawns the drone already moving toward its target, simulating a PID handoff. A policy
  trained only from rest never sees the cruise-speed state a real handoff leaves it in.
- **Action space** must be an explicit bounded `Box`. A bare int creates an unbounded Box, and `ActorCritic`'s tanh
  rescale then produces NaN on the first action.
- **Robot asset** is a procedural `RigidObject` (cuboid), not an Articulation. Its size is chosen so its
  uniform-density inertia ratio matches `QuadConfig`. See `info/PROJECT_DEFENSE_GUIDE.md` Part 8.2 for the
  mass-override bug chain that led to this.
- `_get_rewards` stores the observation in `extras["terminal_observation"]` before `_reset_idx` overwrites it, so
  truncated episodes bootstrap from the true final state.

## Edge cases / gotchas
- **Action bounds are a design limit, not physics** (`drone_params.py`). Roll/pitch torque is +-1.5 N*m (was 0.5): with
  0.02 kg*m^2 inertia that is 75 rad/s^2, and the rotors could deliver about 4-5 N*m. Yaw stays +-0.5 N*m (about 0.3 N*m is
  physically reachable at hover). Thrust delta runs from -1x to +2x hover, so up to 3x weight in total (altitude can be held up
  to about 70 deg of tilt).
- **Wind and mass randomization exist but are disabled:** `reset()` sets `wind = 0` and `mass_scale = 1`.
- `render_mode` is accepted but ignored. The PyBullet GUI was removed, and the visual paths are Isaac Sim and the
  web viewer (`guidance/serve_run.py`).
- `reset()` keeps a `target_pos` that was set directly on the env if none is passed.

## SubprocVecBaseDroneEnv
- Uses `spawn`, not `fork`, because the main process has already initialised CUDA, and forking after that is unsafe.
- Reward closures can't be pickled, so each worker rebuilds its envs from plain data: a module-level
  `reward_fn_factory(p, **kwargs)`, a param dict, and target pairs.
- Each episode's PID teacher is swapped to the per-distance gain set (`best_pid_gains_per_dist.json`). One generic
  gain set is a much worse teacher across 3-250 m (for example kp_pos 1.65 at 3 m vs 0.23 at 30 m in the current file).
- `step_with_pid_actions` returns the PID action for the pre-step state, used for imitation pairs.
  `get_target_positions` returns a live snapshot of each env's target, start distance and current distance.
- Always call `close()`. Garbage collection does not stop the worker processes.

## Depends on
`gymnasium`, `numpy`, `scipy`, `torch`, Isaac Lab (Isaac env only). Internally: `dynamics`, `control.pid`,
`reward_functions.rewards`.

## Threats and allies (Isaac env)

`cfg.max_threats = K` allocates K threat DRONES up front: one `RigidObject` per slot (`Threat0..`, a different colour each, the drone
is red), cloned into every env. `threat_pos_w`, `threat_vel_w` (shape `(N,K,3)`) mirror the simulated bodies each step, and
`threat_alive` masks the unused slots; empty `allied_*` arrays are reserved for later.

A threat flies the drone's own physics: the same rotor model (`motor_lag`, `mixer_inversion`, drag, wind) stepped every substep
in `_apply_threat_forces`, with an angle-style action from `_step_threats` once per policy step. The controller is the limit-LOS in
`control/los.py`: `v_des = speed_cap * unit(drone - threat)`, then the same velocity -> tilt/thrust maths the LOS teacher uses.
The speed cap (`set_threats(max_speed, min_speed)`, drawn per threat) is the only limit; the tilt clamp is the airframe's
(`set_threat_gains(gains_by_dist, max_tilt)` must be called before stepping; it takes the short-range PID attitude gains).
A waiting or parked threat hovers on a hold point with the same controller.

`cfg.threat_radius`: `None` = the threat body is the drone's own cuboid; a number = a collision sphere of that radius (m), with the
drone's mass and inertia copied onto it (`_sync_threat_bodies`). Threats collide with the drone and with each other.

`set_threats(active, max_speed, min_speed, spawn_z, spread, spawn, spawn_min, release_frac, release_frac_range, buffer, policy)`:
- `spawn="uniform"` (alias `"sphere"`): each threat at a random point of the ball `spawn_min..spread` around the target, uniform
  in volume (`r = (lo^3 + (hi^3 - lo^3) u)^(1/3)`), mirrored above the ground.
- `spawn="geometry"` (`geometry_weights`, `reaction_s`, `tail_gap`, `jitter`): nothing exists until the handoff. The step after the
  model takes over (the first step when there is no handoff stage) `_spawn_geometry` puts every active chaser relative to the DRONE, already
  moving, and releases it at once (the release fraction is ignored). Per chaser, drawn with weights (head-on, tail):
  head-on = ahead along the drone's velocity at `max(20 m, reaction_s * (drone speed + chaser cap))`, +-`jitter` m off the line, flying back at its cap; tail =
  `U(tail_gap)` m behind, flying forward at its cap. Positions are kept 1 m above the ground. `_threat_geom` (N, K) holds each
  chaser's geometry (0 head-on / 1 tail, -1 = none) and `GEOM_NAMES` the names; the trainer's eval reports hit / caught per geometry (the first chaser's).
  Before the spawn `threat_alive` is False, so the observation shows no chaser. The first policy step after the handoff is flown without one.
- `spawn="base"`: all from one point, the target at `spawn_z` height. Slot 0 on it, slots 1..K-1 on a horizontal ring (random
  rotation per env) of radius `rho = max(g, g / (2 sin(pi/m)))`, `g = 2 r_body + buffer`, `m = K-1`, so every pair is at least
  `g` apart.
- Release: a threat waits until the policy-flown drone has `release_frac` of the handoff distance LEFT (latched, per threat).
  `release_frac_range=(lo, hi)` draws it per threat and episode; `(0.01, 0.67)` = released between 33% and 99% of the way after the
  handoff (the trainer's `--threat-release-after 0.33 0.99`).
- `policy(env)` -> `(N,K,3)` desired velocity replaces the chase (still speed-limited); a trained interceptor can plug in here.

Spawn is lazy, after the handoff wrapper has placed the drone. Slots beyond `active` are parked 300 m above their env, hovering.

Observation: `23 + 7*K`. The 7 per slot (relative position symlog, relative velocity, alive flag) are appended AFTER the 23
base inputs and sorted nearest-first, dead slots all zero. Appending is what lets 23-input checkpoints load
(`load_bc_checkpoint` zero-pads the first layer). Allocate the maximum K you will use and raise `active` per stage.

## Observation layouts

`n` = opponent slots, `k` = ally slots (the angle drone's and the acro drone's `n` and `k` are unrelated). The planned layouts are written
for many v many: `n` is how many opposing drones one drone can track, `k` how many friendly ones. **1v1 is the same layout with `n = 1`
and `k = 0`** (the ally section then has zero width), so growing to 3v3 or 1 v many means raising `n` / `k` only. Slots are fixed capacity:
an unused or lost slot is all zeros. The plan behind the planned layouts is in `future/plan.md`; **only the two "today" tables are
implemented.**

### The 23 base inputs (`_get_observations`, the same for the angle and the acro drone)

| Idx | Count | Input | Scaling | Note |
|---|---|---|---|---|
| 0-2 | 3 | own position x, y, z | symlog (`POS_SCALE`) | `obs_position_mode=height`: x, y zero, z clipped to `HEIGHT_CLIP` |
| 3-5 | 3 | own linear velocity (world) | `/ VEL_SCALE` | |
| 6-9 | 4 | attitude quaternion (x, y, z, w) | none | Isaac's (w, x, y, z) reordered to scipy's order |
| 10-12 | 3 | body angular velocity | `/ ANG_VEL_SCALE` | |
| 13-16 | 4 | rotor speeds | `/ OBS_MAX_RPM` | |
| 17-19 | 3 | target position relative to the drone | symlog (`DIST_SCALE`) | target-dependent |
| 20 | 1 | distance to the target | symlog (`DIST_SCALE`) | target-dependent |
| 21-22 | 2 | yaw error to the target's desired yaw (sin, cos) | none | target-dependent |

Inputs 17-22 are the only ones that depend on the target; a jam or an autonomous mode would hold exactly these six.

### Today, angle drone: `23 + 7K + 2`

| Section | Size | Content |
|---|---|---|
| Base | 23 | table above |
| Threat slot x K | 7 each | relative position (symlog) 3, relative velocity 3, alive 1; sorted nearest-first, dead slots zero |
| Timer (`--reward rc`, off with `--no-timer-obs`) | 2 | inside the hit radius now (0/1), consecutive in-zone steps / steps needed for the hit (0..1) |

### Today, acro drone: `23`

| Section | Size | Content |
|---|---|---|
| Base | 23 | table above; one static target, no threat or ally inputs |

### Planned, angle drone (evader): `25 + 4n + 5k + 3`

n = threats it can track, k = other evaders. 1v1: n=1, k=0 -> 32. Example 2 evaders v 3 threats: n=3, k=1 -> 25 + 12 + 5 + 3 = 45.

| Section | Size | Content |
|---|---|---|
| Base | 23 | table above |
| Timer | 2 | as today, kept so existing checkpoints stay valid |
| Opponent slot x n (threats) | 4 each | estimated position x, y, z + status (known / alive) |
| Ally slot x k (other evaders) | 5 each | x, y, z, status (alive / lost), id; the allies report their own true position |
| Flags | 3 | link up, jammed, autonomous (see below) |

### Planned, acro drone (threat): `23 + 4n + 5k + 3`

n = evaders it can track (the assigned target is one of them, and also fills base inputs 17-22), k = other threats. 1v1: n=1, k=0 -> 30.
Example 3 threats v 2 evaders: n=2, k=2 -> 23 + 8 + 10 + 3 = 44.

| Section | Size | Content |
|---|---|---|
| Base | 23 | table above, with 17-22 = the assigned evader's estimate instead of a fixed target (the yaw error 21-22 is a placeholder) |
| Opponent slot x n (evaders) | 4 each | estimated position x, y, z + status |
| Ally slot x k (other threats) | 5 each | x, y, z, status, id |
| Flags | 3 | link up, jammed, autonomous (see below) |

Flags (last section, so more slots never shift them): `link up` = the base link works now; `jammed` = the jump detector fired (the target block changed by more than a threshold, ~20 m, in one step); `autonomous` = the drone is in autonomous mode (jammed, or the link down longer than T seconds, decided by an env rule; the six target inputs 17-22 are then held). Moving the timer behind the threat slots and widening the layout needs
the loader column map: an existing 25-input checkpoint (23 + timer) keeps columns 0-22, its timer goes to 23-24, and the new columns
start at zero (today `load_bc_checkpoint` only zero-pads at the end, which puts the old timer weights on threat slot 0).

### The numpy viewer env and v2

The web viewer flies the numpy twin (`threats.py` `ThreatDroneEnv`), not Isaac. It builds the v2 layout when the checkpoint's `run_config.json`
says `obs_layout: v2` (`record_run._v2_layout_for` reads `num_threats` / `num_allies`; the timer is whatever fills the remaining 2 inputs).
`Threats.observation_v2`, `ThreatDroneEnv.set_layout_v2` and the constants at the top of `threats.py` copy `base_drone_env_isaac._opponent_obs`,
`_ally_obs` and `perception.py` (perception is a placeholder, so status = alive and the flags are always `[1, 0, 0]`). **Any change to the
Isaac layout has to be copied there by hand.**

---

## Layer Catalog: Dynamics & Physics (`layer:dynamics-physics`)

Quadrotor airframe models, rotor mixing, aerodynamic drag, NumPy/PyTorch angle and acro flight physics engines, and Kalman state estimation.

### Feature Containers

- **Airframe Parameters & Docs**: `__init__.py`, `drone.py`, `drone_params.py`, `docs.md` (app/dynamics/docs.md)
- **NumPy & PyTorch Flight Physics**: `angle_style_methods.py`, `angle_style_torch_methods.py`, `acro_style_methods.py`, `acro_style_torch_methods.py`
- **Kalman Navigation Estimator**: `__init__.py`, `docs.md` (app/navigation/docs.md), `kalmans.py`

### Files in `layer:dynamics-physics` (11 files)

#### `app/dynamics/__init__.py`

- **Complexity**: `simple` | **Tags**: entry-point, package-init, dynamics
- **Summary**: Marks app/dynamics as a Python package encapsulating drone airframe models and NumPy/PyTorch physics integrators.
- **Used By**: `tune_pid.py` (imports); `base_drone_env.py` (imports); `base_drone_env_isaac.py` (imports); `threats.py` (imports); `test_config.py` (imports); `test_sim_compare_angle_acro.py` (imports); `diff_test_acro.py` (imports); `diff_test_physics.py` (imports); `diff_test_trajectory.py` (imports)
- **Lesson Overview**: Marks app/dynamics as a Python package encapsulating drone airframe models and NumPy/PyTorch physics integrators.

#### `app/dynamics/acro_style_methods.py`

- **Complexity**: `moderate` | **Tags**: dynamics, acro-control, rate-controller, numpy, tested
- **Summary**: Implements the NumPy acro-style body-rate controller and plant step function mapping thrust and rate setpoints to physics updates.
- **Outgoing Dependencies**: exports -> `rate_kp_from_plant` (app/dynamics/acro_style_methods.py); exports -> `hover_torque_authority` (app/dynamics/acro_style_methods.py); exports -> `RateController` (app/dynamics/acro_style_methods.py); exports -> `acro_timestamp_update` (app/dynamics/acro_style_methods.py); imports -> `angle_style_methods.py`; imports -> `drone.py`; tested_by -> `test_sim_compare_angle_acro.py`
- **Used By**: `acro_style_torch_methods.py` (imports); `base_drone_env.py` (imports); `base_drone_env_isaac.py` (imports); `test_sim_compare_angle_acro.py` (imports); `diff_test_acro.py` (imports); `docs.md` (app/dynamics/docs.md) (documents); `README.md` (scripts/README.md) (related)
- **Contained Symbols**:
  - `rate_kp_from_plant` (`function` [L21-L27]): Derives the proportional body-rate loop gain kp analytically from motor lag motor_tau and damping ratio zeta.
  - `hover_torque_authority` (`function` [L30-L37]): Computes per-axis torque authority at hover thrust when total thrust is shifted to one side of the quadrotor.
  - `RateController` (`class` [L40-L70]): NumPy body-rate PI controller computing inertia-scaled torques from rate errors with optional gyroscopic feedforward and torque clipping.
  - `acro_timestamp_update` (`function` [L73-L78]): Advances QuadState by one physics tick from an acro action [thrust, p_des, q_des, r_des] via RateController and timestamp_update.
- **Lesson Overview**: Implements the NumPy acro-style body-rate controller and plant step function mapping thrust and rate setpoints to physics updates.

#### `app/dynamics/acro_style_torch_methods.py`

- **Complexity**: `simple` | **Tags**: dynamics, acro-control, rate-controller, torch
- **Summary**: Batched PyTorch mirror of the acro-style body-rate controller and hover torque authority calculation.
- **Outgoing Dependencies**: exports -> `hover_torque_authority` (app/dynamics/acro_style_torch_methods.py); exports -> `TorchRateController` (app/dynamics/acro_style_torch_methods.py); imports -> `acro_style_methods.py`; imports -> `angle_style_torch_methods.py`
- **Used By**: `base_drone_env_isaac.py` (imports); `diff_test_acro.py` (imports); `docs.md` (app/dynamics/docs.md) (documents); `README.md` (scripts/README.md) (related)
- **Contained Symbols**:
  - `hover_torque_authority` (`function` [L11-L21]): Computes per-axis hover torque authority on PyTorch tensors from QuadConfigTorch rotor geometry and coefficients.
  - `TorchRateController` (`class` [L24-L54]): Batched PyTorch body-rate PI controller mirroring RateController across parallel simulation environments.
- **Lesson Overview**: Batched PyTorch mirror of the acro-style body-rate controller and hover torque authority calculation.

#### `app/dynamics/angle_style_methods.py`

- **Complexity**: `moderate` | **Tags**: dynamics, physics, integrator, numpy, tested
- **Summary**: NumPy quadrotor physics engine implementing forward/inverse rotor mixing, motor lag, thrust/torque forces, aerodynamic drag, wind, and Euler integration.
- **Outgoing Dependencies**: exports -> `mixer` (app/dynamics/angle_style_methods.py); exports -> `mixer_inversion` (app/dynamics/angle_style_methods.py); exports -> `motor_lag` (app/dynamics/angle_style_methods.py); exports -> `thrust` (app/dynamics/angle_style_methods.py); exports -> `torque` (app/dynamics/angle_style_methods.py); exports -> `net_combining_thrust` (app/dynamics/angle_style_methods.py); exports -> `net_combining_torque` (app/dynamics/angle_style_methods.py); exports -> `angular_acceleration` (app/dynamics/angle_style_methods.py); exports -> `update_angular_velocity` (app/dynamics/angle_style_methods.py); exports -> `drag_force` (app/dynamics/angle_style_methods.py); exports -> `wind` (app/dynamics/angle_style_methods.py); exports -> `timestamp_update` (app/dynamics/angle_style_methods.py); imports -> `drone.py`; imports -> `drone_params.py`; tested_by -> `test_config.py`
- **Used By**: `acro_style_methods.py` (imports); `base_drone_env.py` (imports); `threats.py` (imports); `test_config.py` (imports); `test_sim_compare_angle_acro.py` (imports); `diff_test_acro.py` (imports); `diff_test_physics.py` (imports); `diff_test_trajectory.py` (imports); `docs.md` (app/docs.md) (documents); `docs.md` (app/dynamics/docs.md) (documents); `README.md` (scripts/README.md) (related)
- **Contained Symbols**:
  - `mixer` (`function` [L9-L24]): Maps squared rotor speeds to net [thrust, roll, pitch, yaw] using the quadrotor mixer matrix.
  - `mixer_inversion` (`function` [L28-L45]): Inverts the mixer matrix to compute non-negative target rotor speeds from desired [thrust, roll, pitch, yaw] commands.
  - `motor_lag` (`function` [L48-L51]): Applies a first-order exponential lag step toward target rotor speed using motor_tau.
  - `thrust` (`function` [L56-L58]): Computes individual rotor thrust along body z as k_f * w_i^2.
  - `torque` (`function` [L62-L64]): Computes individual rotor reaction torque about body z as k_m * w_i^2 * spin_dir_i.
  - `net_combining_thrust` (`function` [L69-L74]): Sums thrust generated by all four rotors into total body-z thrust.
  - `net_combining_torque` (`function` [L76-L86]): Combines rotor moment-arm cross products and reaction torques into net 3D body torque.
  - `angular_acceleration` (`function` [L89-L93]): Divides net body torque by principal inertia components to produce angular acceleration.
  - `update_angular_velocity` (`function` [L97-L100]): Integrates body angular velocity forward over dt given angular acceleration.
  - `drag_force` (`function` [L105-L114]): Computes quadratic aerodynamic drag opposing velocity above a 0.01 m/s threshold.
  - `wind` (`function` [L118-L123]): Computes linear wind disturbance force scaled by drone mass and k_wind_coeff.
  - `timestamp_update` (`function` [L128-L188]): Advances QuadState by one physics tick given [thrust, roll, pitch, yaw] action and wind vector via mixer inversion, motor lag, forces, and quaternion integration.
- **Lesson Overview**: Implements the NumPy reference rigid-body quadcopter physics engine, covering rotor mixing, first-order motor lag, aerodynamic drag, wind, and per-tick Euler integration.
- **Detailed Line-by-Line Lesson**:
  - **Forward & Inverse Rotor Mixers (L8-L46)**: mixer multiplies squared rotor speeds by the 4x4 allocation matrix M to compute net [thrust, roll, pitch, yaw]. mixer_inversion inverts M on desired wrench commands, clips negative squared speeds to zero, and takes square roots to produce physically realizable target rotor speeds.
  - **Motor Lag, Forces & Aerodynamics (L47-L123)**: Implements first-order rotor spin-up/down (motor_lag), per-rotor thrust and reaction torque aggregation (net_combining_thrust, net_combining_torque), inertia-divided angular acceleration, quadratic drag_force (deadbanded below 0.01 m/s), and linear wind forces.
  - **Per-Tick Rigid-Body Integrator (L128-L188)**: timestamp_update maps an rl_action through mixer_inversion and motor_lag, transforms body-frame thrust to world frame, sums drag, wind, and gravity to integrate linear velocity and position, integrates body angular rates, and right-composes the body-frame rotation increment onto the state quaternion.

#### `app/dynamics/angle_style_torch_methods.py`

- **Complexity**: `moderate` | **Tags**: dynamics, physics, torch, mixer
- **Summary**: Batched PyTorch mirror of the NumPy quadrotor physics helpers for GPU-parallel simulation without Isaac Lab dependencies.
- **Outgoing Dependencies**: exports -> `QuadConfigTorch` (app/dynamics/angle_style_torch_methods.py); exports -> `build_quad_config` (app/dynamics/angle_style_torch_methods.py); exports -> `mixer_inversion` (app/dynamics/angle_style_torch_methods.py); exports -> `motor_lag` (app/dynamics/angle_style_torch_methods.py); exports -> `net_combining_thrust` (app/dynamics/angle_style_torch_methods.py); exports -> `net_combining_torque` (app/dynamics/angle_style_torch_methods.py); exports -> `drag_force` (app/dynamics/angle_style_torch_methods.py); exports -> `wind_force` (app/dynamics/angle_style_torch_methods.py)
- **Used By**: `acro_style_torch_methods.py` (imports); `base_drone_env_isaac.py` (imports); `diff_test_acro.py` (imports); `diff_test_physics.py` (imports); `diff_test_trajectory.py` (imports); `docs.md` (app/dynamics/docs.md) (documents); `README.md` (scripts/README.md) (related)
- **Contained Symbols**:
  - `QuadConfigTorch` (`class` [L11-L22]): Dataclass storing tensorized quadrotor inertia, rotor geometry, thrust/torque coefficients, motor lag, and precomputed inverse mixer.
  - `build_quad_config` (`function` [L25-L70]): Constructs a QuadConfigTorch dataclass with X-quad rotor positions, calibrated thrust/torque constants, and inverted mixer matrix.
  - `mixer_inversion` (`function` [L73-L77]): Solves batched target rotor speeds from desired [thrust, roll, pitch, yaw] tensors via precomputed mixer_inv.
  - `motor_lag` (`function` [L80-L83]): Computes batched first-order rotor speed lag step in PyTorch.
  - `net_combining_thrust` (`function` [L86-L88]): Computes net body-z thrust per environment from batched rotor speed tensors.
  - `net_combining_torque` (`function` [L91-L97]): Computes batched 3D body torques from rotor moment arms and spin reaction torques.
  - `drag_force` (`function` [L100-L105]): Computes batched quadratic aerodynamic drag opposing velocity above 0.01 m/s in PyTorch.
  - `wind_force` (`function` [L108-L110]): Computes batched linear wind force tensors scaled by mass and k_wind_coeff.
- **Lesson Overview**: Batched PyTorch mirror of the NumPy quadrotor physics helpers for GPU-parallel simulation without Isaac Lab dependencies.

#### `app/dynamics/docs.md`

- **Contained Symbols**:
  - `docs.md` (`document`): Documents the quadrotor physics engine, detailing airframe parameters, mixer inversion, motor lag, angle vs. acro styles, and torch mirrors.
- **Lesson Overview**: Documents the quadrotor physics engine, detailing airframe parameters, mixer inversion, motor lag, angle vs. acro styles, and torch mirrors.

#### `app/dynamics/drone.py`

- **Complexity**: `moderate` | **Tags**: data-model, dynamics, factory, quadrotor, tested
- **Summary**: Defines core quadrotor geometry, airframe configuration, and simulation state dataclasses along with factory builders.
- **Outgoing Dependencies**: exports -> `Vector3D` (app/dynamics/drone.py); exports -> `Quaternion` (app/dynamics/drone.py); exports -> `RotorConfig` (app/dynamics/drone.py); exports -> `QuadConfig` (app/dynamics/drone.py); exports -> `QuadState` (app/dynamics/drone.py); exports -> `create_quad_rotors` (app/dynamics/drone.py); exports -> `create_quad_config` (app/dynamics/drone.py); exports -> `create_initial_state` (app/dynamics/drone.py); tested_by -> `test_config.py`; tested_by -> `test_sim_compare_angle_acro.py`; tested_by -> `test_tilt_cone.py`
- **Used By**: `tune_pid.py` (imports); `two_phase.py` (imports); `acro_style_methods.py` (imports); `angle_style_methods.py` (imports); `base_drone_env.py` (imports); `threats.py` (imports); `record_run.py` (imports); `test_config.py` (imports); `test_sim_compare_angle_acro.py` (imports); `test_tilt_cone.py` (imports); `diff_test_acro.py` (imports); `diff_test_physics.py` (imports); `diff_test_pid.py` (imports); `diff_test_trajectory.py` (imports); `docs.md` (app/dynamics/docs.md) (documents)
- **Contained Symbols**:
  - `Vector3D` (`class` [L8-L11]): 3D vector dataclass holding x, y, z float components.
  - `Quaternion` (`class` [L15-L19]): Orientation quaternion dataclass storing x, y, z, w components.
  - `RotorConfig` (`class` [L23-L29]): Static per-rotor configuration dataclass specifying mount position, spin direction, thrust/torque constants, max RPM, and motor lag.
  - `QuadConfig` (`class` [L33-L38]): Static airframe dataclass holding mass, inertia, arm length, drag coefficient, and four RotorConfig instances.
  - `QuadState` (`class` [L42-L47]): Dynamic simulation state dataclass capturing position, linear velocity, quaternion orientation, body angular rates, and rotor RPMs.
  - `create_quad_rotors` (`function` [L52-L85]): Generates four X-configuration RotorConfig instances with alternating spin directions and hover-calibrated thrust/torque coefficients.
  - `create_quad_config` (`function` [L91-L118]): Builds a complete QuadConfig from physical airframe parameters and generated X-quad rotors.
  - `create_initial_state` (`function` [L123-L135]): Creates an initial QuadState at a given position with zero angular velocity, zero rotor RPMs, and default level rest state.
- **Lesson Overview**: Defines the quadcopter geometry, rotor configuration, and per-tick state dataclasses along with factory helpers shared as the structural contract for the simulator.
- **Detailed Line-by-Line Lesson**:
  - **Geometry, Rotor & State Dataclasses (L7-L48)**: Defines Vector3D, Quaternion, RotorConfig (relative position, spin direction, thrust/torque constants k_f/k_m, max_rpm, and motor_tau), QuadConfig (mass, inertia tuple, arm length, drag coefficient, and 4 rotors), and QuadState holding dynamic pose, linear/body-angular velocities, and per-rotor RPMs.
  - **X-Layout Rotor & Config Factories (L52-L119)**: create_quad_rotors places four rotors at 45, 135, 225, and 315 degrees with alternating [1, -1, 1, -1] spin directions to cancel hover yaw torque, and solves k_f so hover_rpm_fraction * max_rpm balances gravity. create_quad_config combines those rotors with airframe inertia and drag into a QuadConfig.
  - **Initial State Constructor (L123-L135)**: create_initial_state builds a QuadState at the requested position with default zero linear and angular velocities, an identity quaternion (0, 0, 0, 1), and zeroed rotor RPMs.

#### `app/dynamics/drone_params.py`

- **Complexity**: `simple` | **Tags**: config, dynamics, constants, action-bounds, tested
- **Summary**: Centralizes physical airframe constants, aerodynamic drag parameters, and angle/acro action bounds shared across NumPy and Isaac simulators.
- **Outgoing Dependencies**: exports -> `hover_thrust` (app/dynamics/drone_params.py); exports -> `angle_action_bounds` (app/dynamics/drone_params.py); exports -> `acro_thrust_bounds` (app/dynamics/drone_params.py); tested_by -> `test_config.py`; tested_by -> `test_sim_compare_angle_acro.py`
- **Used By**: `pid.py` (imports); `torch_pid.py` (imports); `tune_pid.py` (imports); `two_phase.py` (imports); `angle_style_methods.py` (imports); `base_drone_env.py` (imports); `base_drone_env_isaac.py` (imports); `threats.py` (imports); `dyn_track.py` (imports); `test_config.py` (imports); `test_sim_compare_angle_acro.py` (imports); `docs.md` (app/dynamics/docs.md) (documents)
- **Contained Symbols**:
  - `hover_thrust` (`function` [L38-L39]): Returns the nominal hover thrust (mass * GRAVITY) in Newtons.
  - `angle_action_bounds` (`function` [L42-L46]): Returns lower and upper 4-element action bound tuples for angle-style [thrust_delta, roll, pitch, yaw] control.
  - `acro_thrust_bounds` (`function` [L49-L52]): Returns the (low, high) thrust-delta bounds for acro-style control.
- **Lesson Overview**: Centralizes physical airframe constants, aerodynamic drag properties, and action space bounds so the NumPy oracle, Isaac Lab environment, controllers, and viewer stay synchronized.
- **Detailed Line-by-Line Lesson**:
  - **Airframe & Aerodynamic Constants (L11-L25)**: Pins the 1.5 kg X-quad parameters (MASS, INERTIA, ARM_LENGTH, MAX_RPM, MOTOR_TAU, GRAVITY) and bluff-body aerodynamic constants (DRAG_COEFF = 0.5, CROSS_SEC_AREA = 0.05, AIR_DENS = 1.225) that establish realistic drag forces and terminal speed.
  - **Angle & Acro Action Bounds (L26-L52)**: Defines THRUST_UP_FACTOR (2.0, yielding 3x weight max thrust), MAX_TORQUE_ROLL_PITCH (1.5 N m), and MAX_TORQUE_YAW (0.5 N m). Exports hover_thrust(), angle_action_bounds(), and acro_thrust_bounds() so training and replay environments share identical action normalization limits.

#### `app/navigation/__init__.py`

- **Complexity**: `simple` | **Tags**: package-marker, navigation, python
- **Summary**: Empty package marker for the app.navigation state estimation subpackage.
- **Used By**: `docs.md` (app/navigation/docs.md) (documents)
- **Lesson Overview**: Empty package marker for the app.navigation state estimation subpackage.

#### `app/navigation/docs.md`

- **Contained Symbols**:
  - `docs.md` (`document`): Documents the standalone constant-velocity Kalman state estimator and notes that it is not yet wired into RL environment observations.
- **Lesson Overview**: Documents the standalone constant-velocity Kalman state estimator and notes that it is not yet wired into RL environment observations.

#### `app/navigation/kalmans.py`

- **Complexity**: `moderate` | **Tags**: navigation, kalman-filter, state-estimation
- **Summary**: Implements a 6-state constant-velocity linear Kalman filter estimating 3D position and velocity from noisy position measurements, plus a standalone CLI self-test.
- **Outgoing Dependencies**: exports -> `Kalman` (app/navigation/kalmans.py); exports -> `test` (app/navigation/kalmans.py); exports -> `calc_diff` (app/navigation/kalmans.py)
- **Used By**: `docs.md` (app/navigation/docs.md) (documents)
- **Contained Symbols**:
  - `Kalman` (`class` [L7-L119]): Linear Kalman filter tracking 3D position and velocity state vectors under a constant-velocity motion model with position-only observations.
  - `test` (`function` [L122-L142]): Runs a 20-step synthetic constant-velocity simulation with Gaussian position noise and prints Kalman filter estimation errors.
  - `calc_diff` (`function` [L148-L162]): Computes per-component relative error, accuracy ratio, and absolute error between expected and estimated 6D state vectors.
- **Lesson Overview**: Implements a 6-state constant-velocity linear Kalman filter estimating 3D position and velocity from noisy position measurements, plus a standalone CLI self-test.

## Layer Catalog: Control & Guidance (`layer:control-guidance`)

Classical PID and LOS velocity controllers, gain tuning, BC/DAgger imitation learning, core PPO ActorCritic training, ONNX export, and FastAPI viewer backend.

### Feature Containers

- **Classical PID & LOS Controllers**: `__init__.py`, `pid.py`, `torch_pid.py`, `los.py`, `los_np.py`, `tilt.py`, `two_phase.py`, `step_budget.py`, `docs.md` (app/control/docs.md)
- **Gain Tuning & Calibration**: `best_pid_gains.json` (app/control/best_pid_gains.json), `best_pid_gains_per_dist.json` (app/control/best_pid_gains_per_dist.json), `tune_pid.py`, `verify_pid.py`, `pid_and_reward_math.md` (app/control/pid_and_reward_math.md)
- **Imitation Learning & DAgger**: `collect_demonstrations.py`, `collect_demo_isaac.py`, `dagger.py`, `dagger_isaac.py`, `pretrain_bc.py`
- **PPO Policy Training & Export**: `__init__.py`, `train.py`, `export_onnx.py`, `mlflow_utils.py`, `docs.md` (app/guidance/docs.md)
- **Replay, Diagnostics & Viewer Backend**: `serve_run.py`, `record_run.py`, `dyn_track.py`, `plotting.py`, `utils.py`

### Files in `layer:control-guidance` (29 files)

#### `app/control/__init__.py`

- **Complexity**: `simple` | **Tags**: entry-point, package-init, control
- **Summary**: Marks app/control as a Python package housing quadrotor controllers, demonstration collectors, and DAgger pipelines.
- **Used By**: `test_los_np.py` (imports); `test_tilt_cone.py` (imports)
- **Lesson Overview**: Marks app/control as a Python package housing quadrotor controllers, demonstration collectors, and DAgger pipelines.

#### `app/control/best_pid_gains.json`

- **Contained Symbols**:
  - `best_pid_gains.json` (`config`): Default tuned cascaded PID gains (kp_pos, kd_pos, kp_att, kd_att, kp_yaw, kd_yaw, max_tilt_rad) for quadcopter position and attitude control.
- **Lesson Overview**: Default tuned cascaded PID gains (kp_pos, kd_pos, kp_att, kd_att, kp_yaw, kd_yaw, max_tilt_rad) for quadcopter position and attitude control.

#### `app/control/best_pid_gains_per_dist.json`

- **Contained Symbols**:
  - `best_pid_gains_per_dist.json` (`config`): Distance-indexed lookup table (3 m to 250 m) of closed-form PID gains for multi-range interception legs.
- **Lesson Overview**: Distance-indexed lookup table (3 m to 250 m) of closed-form PID gains for multi-range interception legs.

#### `app/control/collect_demo_isaac.py`

- **Complexity**: `simple` | **Tags**: entry-point, cli, isaac-lab, imitation-learning
- **Summary**: CLI launcher that boots Isaac Lab and runs batched GPU PID demonstration collection into an NPZ dataset.
- **Outgoing Dependencies**: exports -> `main` (app/control/collect_demo_isaac.py); imports -> `collect_demonstrations.py`; imports -> `base_drone_env_isaac.py`
- **Used By**: `README.md` (README.md) (documents)
- **Contained Symbols**:
  - `main` (`function` [L37-L50]): Instantiates the Isaac-Base-Drone-Direct-v0 environment, loads per-distance PID gains, and collects batched demonstrations before closing.
- **Lesson Overview**: CLI launcher that boots Isaac Lab and runs batched GPU PID demonstration collection into an NPZ dataset.

#### `app/control/collect_demonstrations.py`

- **Complexity**: `moderate` | **Tags**: data-collection, imitation-learning, pid-control, simulation
- **Summary**: Collects PID state-action demonstration datasets for behavior cloning across axis-aligned, omnidirectional, and batched Isaac environments.
- **Outgoing Dependencies**: exports -> `_nearest_gain_key` (app/control/collect_demonstrations.py); exports -> `collect_demonstrations` (app/control/collect_demonstrations.py); exports -> `sample_full_sphere_target` (app/control/collect_demonstrations.py); exports -> `collect_demonstrations_omni` (app/control/collect_demonstrations.py); exports -> `collect_demonstrations_base_drone_isaac` (app/control/collect_demonstrations.py); imports -> `pid.py`; imports -> `tune_pid.py`; imports -> `base_drone_env.py`; imports -> `rewards.py`; imports -> `eval_matrix.py`
- **Used By**: `collect_demo_isaac.py` (imports); `dagger.py` (imports)
- **Contained Symbols**:
  - `_nearest_gain_key` (`function` [L19-L22]): Selects the gain dictionary key closest to a continuously sampled target distance.
  - `collect_demonstrations` (`function` [L25-L68]): Rolls out PID episodes over axis-aligned evaluation pairs with start-position jitter and saves observation-action pairs to NPZ.
  - `sample_full_sphere_target` (`function` [L71-L80]): Samples a 3D target point at a given distance in a uniform random direction, returning None if below ground.
  - `collect_demonstrations_omni` (`function` [L83-L131]): Collects omnidirectional PID demonstrations using uniformly sampled distances, random 3D targets, and random target yaws.
  - `collect_demonstrations_base_drone_isaac` (`function` [L134-L208]): Runs vectorized GPU demonstration collection on an Isaac Lab drone environment using TorchPIDController and periodic target pool refreshes.
- **Lesson Overview**: Collects PID state-action demonstration datasets for behavior cloning across axis-aligned, omnidirectional, and batched Isaac environments.

#### `app/control/dagger.py`

- **Complexity**: `complex` | **Tags**: dagger, imitation-learning, training, pid-control
- **Summary**: Implements Dataset Aggregation (DAgger) loops with recency-weighted buffer eviction to refine behavior-cloned policies using PID teacher labels.
- **Outgoing Dependencies**: exports -> `_make_env` (app/control/dagger.py); exports -> `_policy_action` (app/control/dagger.py); exports -> `dagger` (app/control/dagger.py); exports -> `dagger_base_drone_isaac` (app/control/dagger.py); imports -> `collect_demonstrations.py`; imports -> `pid.py`; imports -> `pretrain_bc.py`; imports -> `tune_pid.py`; imports -> `base_drone_env.py`; imports -> `plotting.py`; imports -> `train.py`; imports -> `rewards.py`; imports -> `eval_matrix.py`
- **Used By**: `dagger_isaac.py` (imports)
- **Contained Symbols**:
  - `_make_env` (`function` [L23-L25]): Constructs a BaseDroneEnv instance with reward_func and a per-distance maximum step limit.
  - `_policy_action` (`function` [L28-L33]): Runs deterministic forward inference on an ActorCritic policy for a single NumPy observation.
  - `dagger` (`function` [L36-L154]): Executes multi-round NumPy DAgger over a distance curriculum, balancing per-distance samples, retraining via BC, and plotting round history.
  - `dagger_base_drone_isaac` (`function` [L161-L297]): Runs batched on-policy DAgger in an Isaac Lab environment, labeling policy-driven rollouts with TorchPIDController and retraining via BC.
- **Lesson Overview**: Implements Dataset Aggregation (DAgger) loops with recency-weighted buffer eviction to refine behavior-cloned policies using PID teacher labels.

#### `app/control/dagger_isaac.py`

- **Complexity**: `simple` | **Tags**: entry-point, cli, isaac-lab, dagger
- **Summary**: CLI launcher that initializes Isaac Lab and runs batched on-policy DAgger training on BaseDroneEnvIsaac.
- **Outgoing Dependencies**: exports -> `main` (app/control/dagger_isaac.py); imports -> `dagger.py`; imports -> `base_drone_env_isaac.py`
- **Used By**: `README.md` (README.md) (documents)
- **Contained Symbols**:
  - `main` (`function` [L42-L57]): Creates the Isaac-Base-Drone-Direct-v0 environment, loads per-distance PID gains, and invokes dagger_base_drone_isaac.
- **Lesson Overview**: CLI launcher that initializes Isaac Lab and runs batched on-policy DAgger training on BaseDroneEnvIsaac.

#### `app/control/docs.md`

- **Contained Symbols**:
  - `docs.md` (`document`): Architecture and gotchas documentation for PID control, closed-form gain tuning, LOS velocity guidance, imitation learning, DAgger, and two-phase agents.
- **Lesson Overview**: Architecture and gotchas documentation for PID control, closed-form gain tuning, LOS velocity guidance, imitation learning, DAgger, and two-phase agents.

#### `app/control/los.py`

- **Complexity**: `simple` | **Tags**: controller, los-guidance, torch, velocity-control, tested
- **Summary**: Batched PyTorch line-of-sight velocity controller shared by the LOS teacher and Isaac drone threats.
- **Outgoing Dependencies**: exports -> `velocity_to_action` (app/control/los.py); exports -> `chase_velocity` (app/control/los.py); exports -> `hold_velocity` (app/control/los.py); imports -> `tilt.py`; imports -> `torch_pid.py`; tested_by -> `test_los_np.py`
- **Used By**: `base_drone_env_isaac.py` (imports); `test_los_np.py` (imports); `angle_rtl_train_isaac.py` (imports); `logs_guide.md` (logs_guide.md) (documents); `plan.md` (future/plan.md) (documents); `roadmap.md` (future/roadmap.md) (documents)
- **Contained Symbols**:
  - `velocity_to_action` (`function` [L22-L40]): Converts a desired world velocity into batched angle-style thrust and attitude torque commands using an isotropic tilt cone.
  - `chase_velocity` (`function` [L43-L47]): Computes full-speed pursuit velocity directed straight toward the target, capped at speed_cap.
  - `hold_velocity` (`function` [L50-L53]): Computes speed-limited proportional position-hold velocity toward a relative offset.
- **Lesson Overview**: Batched PyTorch line-of-sight velocity controller shared by the LOS teacher and Isaac drone threats.

#### `app/control/los_np.py`

- **Complexity**: `simple` | **Tags**: controller, los-guidance, numpy, velocity-control, tested
- **Summary**: NumPy mirror of the batched LOS velocity controller used by CPU simulations and the web viewer without PyTorch.
- **Outgoing Dependencies**: exports -> `wrap_angle` (app/control/los_np.py); exports -> `velocity_to_action` (app/control/los_np.py); exports -> `chase_velocity` (app/control/los_np.py); exports -> `hold_velocity` (app/control/los_np.py); imports -> `tilt.py`; tested_by -> `test_los_np.py`; tested_by -> `test_sim_compare_angle_acro.py`
- **Used By**: `threats.py` (imports); `test_los_np.py` (imports); `test_sim_compare_angle_acro.py` (imports); `docs.md` (app/environmental/docs.md) (documents)
- **Contained Symbols**:
  - `wrap_angle` (`function` [L16-L17]): Wraps an angle in radians into the [-pi, pi) interval.
  - `velocity_to_action` (`function` [L20-L37]): Converts desired world velocity arrays into NumPy angle-style thrust and torque actions clamped to the isotropic tilt cone.
  - `chase_velocity` (`function` [L40-L42]): Computes pure-pursuit NumPy velocity vectors directed at the target at speed_cap.
  - `hold_velocity` (`function` [L45-L48]): Computes speed-limited proportional position-hold velocity vectors in NumPy.
- **Lesson Overview**: NumPy mirror of the batched LOS velocity controller used by CPU simulations and the web viewer without PyTorch.

#### `app/control/pid.py`

- **Complexity**: `moderate` | **Tags**: controller, pid-control, numpy, flight-control, tested
- **Summary**: Cascaded NumPy PID controller mapping drone state and target position/yaw to bounded thrust and attitude torque commands.
- **Outgoing Dependencies**: exports -> `wrap_angle` (app/control/pid.py); exports -> `PIDController` (app/control/pid.py); imports -> `tilt.py`; imports -> `drone_params.py`; tested_by -> `test_tilt_cone.py`
- **Used By**: `collect_demonstrations.py` (imports); `dagger.py` (imports); `tune_pid.py` (imports); `two_phase.py` (imports); `verify_pid.py` (imports); `base_drone_env.py` (imports); `test_tilt_cone.py` (imports); `diff_test_pid.py` (imports); `roadmap.md` (future/roadmap.md) (documents); `docs.md` (app/docs.md) (documents); `subproc_vec_base_drone_env.py` (depends_on); `README.md` (scripts/README.md) (related)
- **Contained Symbols**:
  - `wrap_angle` (`function` [L10-L13]): Wraps an angle in radians into [-pi, pi) to avoid yaw error wraparound discontinuities.
  - `PIDController` (`class` [L16-L100]): Dual-loop NumPy PID controller with outer position/velocity acceleration loop, tilt-cone clamping, and inner attitude/yaw torque loop.
- **Lesson Overview**: Implements the cascaded NumPy PIDController that translates drone state and target position/yaw into bounded angle-style thrust and torque commands.
- **Detailed Line-by-Line Lesson**:
  - **Angle Wrapping & Controller State (L10-L55)**: wrap_angle normalizes yaw errors into (-pi, pi] to avoid +/-pi wraparound jumps. PIDController.__init__ and reset() configure outer/inner PID gains, anti-windup integral clamps, and action clipping bounds aligned with drone_params.angle_action_bounds().
  - **Cascaded Position & Attitude Control (L56-L100)**: compute_action calculates desired world acceleration from position error, rotates XY acceleration by -yaw into the drone's heading frame, maps it through tilt_cone_np to bounded roll/pitch targets, computes PD/PID roll, pitch, yaw torques and vertical thrust delta, and clips to env bounds.

#### `app/control/pid_and_reward_math.md`

- **Contained Symbols**:
  - `pid_and_reward_math.md` (`document`): Mathematical derivation of pole-placement PID gains and approach milestone reward budgets with worked examples.
- **Lesson Overview**: Mathematical derivation of pole-placement PID gains and approach milestone reward budgets with worked examples.

#### `app/control/pretrain_bc.py`

- **Complexity**: `moderate` | **Tags**: behavior-cloning, imitation-learning, pretraining, pytorch
- **Summary**: Trains an ActorCritic policy via behavior cloning on recorded or aggregated (obs, action) demonstrations using pre-tanh Gaussian NLL loss.
- **Outgoing Dependencies**: imports -> `train.py`
- **Used By**: `dagger.py` (imports); `base_training_isaac.py` (imports); `README.md` (README.md) (documents); `pyproject.toml` (pyproject.toml) (configures)
- **Contained Symbols**:
  - `pretrain_behavior_cloning` (`function` [L8-L61]): Optimizes an ActorCritic policy with AdamW using optional per-sample weights and Gaussian NLL in pre-tanh action space.
- **Lesson Overview**: Trains an ActorCritic policy via behavior cloning on recorded or aggregated (obs, action) demonstrations using pre-tanh Gaussian NLL loss.

#### `app/control/step_budget.py`

- **Complexity**: `simple` | **Tags**: control, step-budget, utility, timing
- **Summary**: Computes distance-scaled physics episode step budgets for settling-time PID tuning and step-penalty scaling.
- **Outgoing Dependencies**: exports -> `steps_for_dist` (app/control/step_budget.py)
- **Used By**: `tune_pid.py` (imports); `record_run.py` (imports); `rewards.py` (imports); `base_training_isaac.py` (imports); `acro_reward_v1.py` (imports); `proportion.py` (imports); `rtl-handoff.md` (app/training/rtl-handoff.md) (documents)
- **Contained Symbols**:
  - `steps_for_dist` (`function` [L10-L12]): Computes the 240 Hz physics episode step budget from target distance, floored at MIN_STEPS for settling.
- **Lesson Overview**: Computes distance-scaled physics episode step budgets for settling-time PID tuning and step-penalty scaling.

#### `app/control/tilt.py`

- **Complexity**: `simple` | **Tags**: utility, flight-control, math, clamp, tested
- **Summary**: Defines isotropic tilt-cone clamping helpers in both NumPy and PyTorch shared across all angle-mode controllers.
- **Outgoing Dependencies**: exports -> `tilt_cone_np` (app/control/tilt.py); exports -> `tilt_cone_torch` (app/control/tilt.py); tested_by -> `test_tilt_cone.py`
- **Used By**: `los.py` (imports); `los_np.py` (imports); `pid.py` (imports); `torch_pid.py` (imports); `two_phase.py` (imports); `test_tilt_cone.py` (imports); `angle_rtl_train_isaac.py` (imports)
- **Contained Symbols**:
  - `tilt_cone_np` (`function` [L16-L22]): Scales raw NumPy roll and pitch commands onto the circular tilt cone |(roll, pitch)| <= tan(max_tilt) while preserving direction.
  - `tilt_cone_torch` (`function` [L25-L32]): Scales batched PyTorch roll and pitch tensors onto the circular tilt cone while preserving commanded acceleration direction.
- **Lesson Overview**: Defines isotropic tilt-cone clamping helpers in both NumPy and PyTorch shared across all angle-mode controllers.

#### `app/control/torch_pid.py`

- **Complexity**: `moderate` | **Tags**: controller, pid-control, torch, flight-control, tested
- **Summary**: Batched PyTorch mirror of PIDController supporting per-environment gains and distance-based gain assignment.
- **Outgoing Dependencies**: exports -> `wrap_angle` (app/control/torch_pid.py); exports -> `TorchPIDController` (app/control/torch_pid.py); exports -> `assign_gains_by_distance` (app/control/torch_pid.py); imports -> `tilt.py`; imports -> `drone_params.py`; tested_by -> `test_tilt_cone.py`
- **Used By**: `los.py` (imports); `test_tilt_cone.py` (imports); `diff_test_pid.py` (imports); `base_training_isaac.py` (imports); `rtl-handoff.md` (app/training/rtl-handoff.md) (documents); `README.md` (scripts/README.md) (related)
- **Contained Symbols**:
  - `wrap_angle` (`function` [L15-L17]): Wraps a PyTorch angle tensor into [-pi, pi) matching pid.wrap_angle.
  - `TorchPIDController` (`class` [L20-L113]): Vectorized GPU/CPU PID controller mirroring PIDController with per-environment gain tensors, integral windup clamping, and selective resets.
  - `assign_gains_by_distance` (`function` [L116-L126]): Assigns each environment in a TorchPIDController the gain set whose distance key is nearest its start_dist.
- **Lesson Overview**: Batched PyTorch mirror of PIDController supporting per-environment gains and distance-based gain assignment.

#### `app/control/tune_pid.py`

- **Complexity**: `moderate` | **Tags**: pid-tuning, control-theory, calibration, evaluation
- **Summary**: Computes closed-form pole-placement PID gains per target distance, verifies them in simulation, and calibrates reward budgets.
- **Outgoing Dependencies**: exports -> `compute_gains_for_distance` (app/control/tune_pid.py); exports -> `_make_verify_env` (app/control/tune_pid.py); exports -> `verify_gains` (app/control/tune_pid.py); exports -> `measure_max_episode_reward` (app/control/tune_pid.py); exports -> `calibrate_approach_milestone_budget` (app/control/tune_pid.py); imports -> `pid.py`; imports -> `step_budget.py`; imports -> `__init__.py`; imports -> `drone.py`; imports -> `drone_params.py`; imports -> `base_drone_env.py`; imports -> `rewards.py`; imports -> `eval_matrix.py`
- **Used By**: `collect_demonstrations.py` (imports); `dagger.py` (imports); `two_phase.py` (imports); `verify_pid.py` (imports); `best_pid_gains.json` (app/control/best_pid_gains.json) (configures); `best_pid_gains_per_dist.json` (app/control/best_pid_gains_per_dist.json) (configures)
- **Contained Symbols**:
  - `compute_gains_for_distance` (`function` [L44-L70]): Solves analytical position, attitude, and yaw PID gains for a given distance via bandwidth-separated pole placement.
  - `_make_verify_env` (`function` [L73-L75]): Creates a BaseDroneEnv without default PID gains for evaluating newly solved gains.
  - `verify_gains` (`function` [L78-L95]): Evaluates a PID gain set across all three axes and multiple target yaws, returning the worst-case hit rate.
  - `measure_max_episode_reward` (`function` [L98-L109]): Runs a single PID rollout in BaseDroneEnv and returns its cumulative episode reward.
  - `calibrate_approach_milestone_budget` (`function` [L112-L142]): Measures peak tuned-PID episode reward across omnidirectional episodes to calibrate the approach milestone budget.
- **Lesson Overview**: Computes closed-form pole-placement PID gains across a ladder of target distances without search, verifies them in BaseDroneEnv, and calibrates reward milestone budgets.
- **Detailed Line-by-Line Lesson**:
  - **Loop-Shaping Constants & Distance Ladder (L14-L42)**: Configures the target DISTANCES tuple (3 to 250 m), MAX_TILT_RAD (0.3), target settling precision (HIT_THRESHOLD = 0.05 m), near-critical damping ratios (ZETA_POS/ATT/YAW), and inner-loop bandwidth separation factors (5x for roll/pitch, 2x for yaw).
  - **Closed-Form Pole-Placement Gain Solver (L44-L71)**: compute_gains_for_distance solves the outer-loop natural frequency wn_pos from exponential decay over half the distance's step budget, derives kp/kd for position, attitude, and yaw using airframe inertias, and computes saturation_ratio to flag initial max-tilt saturation.
  - **Sim Verification & Milestone Calibration (L73-L143)**: verify_gains runs the derived PID across 3D axes and multiple target yaws via run_eval_matrix, while calibrate_approach_milestone_budget measures the tuned PID's peak cumulative reward (with step penalties zeroed) to set rewards.APPROACH_MILESTONE_BUDGET.
  - **Per-Distance & Generic Gain Export (L145-L169)**: Iterates over DISTANCES to log wn_pos, saturation diagnostics, and worst-case hit rates, then writes best_pid_gains_per_dist.json alongside a median-distance generic best_pid_gains.json.

#### `app/control/two_phase.py`

- **Complexity**: `moderate` | **Tags**: controller, two-phase, carrot-pursuit, inference, tested
- **Summary**: Implements long-range two-phase guidance where a PID or trapezoid-speed CarrotController flies midcourse before handing off to an RL policy.
- **Outgoing Dependencies**: exports -> `load_gains_by_dist` (app/control/two_phase.py); exports -> `_nearest_gains` (app/control/two_phase.py); exports -> `gains_for_distance` (app/control/two_phase.py); exports -> `snap_handoff_state` (app/control/two_phase.py); exports -> `CarrotController` (app/control/two_phase.py); exports -> `TwoPhaseAgent` (app/control/two_phase.py); imports -> `pid.py`; imports -> `tilt.py`; imports -> `tune_pid.py`; imports -> `drone.py`; imports -> `drone_params.py`; imports -> `base_drone_env.py`; tested_by -> `test_carrot_pursuit.py`
- **Used By**: `record_run.py` (imports); `test_carrot_pursuit.py` (imports); `docs.md` (app/control/docs.md) (documents); `docs.md` (app/guidance/docs.md) (documents); `rtl-handoff.md` (app/training/rtl-handoff.md) (documents)
- **Contained Symbols**:
  - `load_gains_by_dist` (`function` [L22-L25]): Loads the per-distance PID gains JSON table from disk.
  - `_nearest_gains` (`function` [L28-L30]): Returns the key and gain dictionary from gains_by_dist closest to the requested distance.
  - `gains_for_distance` (`function` [L33-L38]): Computes analytical PID gains for an arbitrary distance clamped to MIN_GAIN_DIST along with a diagnostic label.
  - `snap_handoff_state` (`function` [L41-L61]): Snaps drone velocity and optionally orientation at the cruise-to-RL handoff to match the training handoff distribution.
  - `CarrotController` (`class` [L64-L132]): NumPy pure-pursuit midcourse controller following a trapezoidal speed profile from cruise_speed down to handoff_speed.
  - `TwoPhaseAgent` (`class` [L135-L216]): Stateful agent managing midcourse PID or CarrotController flight and switching to an RL policy once distance drops below switch_dist.
- **Lesson Overview**: Provides the two-phase midcourse-to-terminal agent (TwoPhaseAgent) and CarrotController that fly long approach legs before handing control over to an RL policy at switch_dist.
- **Detailed Line-by-Line Lesson**:
  - **Gain Lookup & Handoff State Perturbation (L17-L62)**: Loads per-distance JSON tables or solves analytic gains beyond 250 m via gains_for_distance. snap_handoff_state mirrors training handoffs by setting drone velocity to the target handoff speed plus optional random lateral velocity and roll/pitch tilt.
  - **Trapezoid-Profile Midcourse CarrotController (L64-L133)**: CarrotController plans a distance-indexed acceleration, cruise, and braking speed profile toward handoff_speed, aims via pure pursuit along the live drone-to-target vector, adds tilt-loss thrust compensation (1 / cos(roll)cos(pitch) - 1), and outputs clipped angle actions.
  - **TwoPhaseAgent Lifecycle & Phase Handoff (L135-L216)**: TwoPhaseAgent initializes PID or CarrotController on reset(), switches from PID to RL once prev_distance <= switch_dist, optionally applies snap_handoff_state and recentre_z observation shifting, and evaluates the deterministic PyTorch policy for the terminal leg.

#### `app/control/verify_pid.py`

- **Complexity**: `simple` | **Tags**: verification, evaluation, pid-control, plotting
- **Summary**: Standalone verification script that evaluates saved per-distance PID gains across the full distance ladder and generates evaluation plots.
- **Outgoing Dependencies**: exports -> `_make_env` (app/control/verify_pid.py); imports -> `pid.py`; imports -> `tune_pid.py`; imports -> `base_drone_env.py`; imports -> `plotting.py`; imports -> `rewards.py`; imports -> `eval_matrix.py`
- **Contained Symbols**:
  - `_make_env` (`function` [L11-L13]): Creates a BaseDroneEnv configured with reward_func and a specified step budget.
- **Lesson Overview**: Standalone verification script that evaluates saved per-distance PID gains across the full distance ladder and generates evaluation plots.

#### `app/guidance/__init__.py`

- **Complexity**: `simple` | **Tags**: package-marker, guidance, python
- **Summary**: Empty package marker for the app.guidance PPO training, replay, export, and web viewer subpackage.
- **Used By**: `docs.md` (app/guidance/docs.md) (documents)
- **Lesson Overview**: Empty package marker for the app.guidance PPO training, replay, export, and web viewer subpackage.

#### `app/guidance/docs.md`

- **Contained Symbols**:
  - `docs.md` (`document`): Documents the guidance package: ActorCritic architecture, PPO loop, checkpoint replay and evaluation in record_run, FastAPI web viewer, plotting, and ONNX export.
- **Lesson Overview**: Documents the guidance package: ActorCritic architecture, PPO loop, checkpoint replay and evaluation in record_run, FastAPI web viewer, plotting, and ONNX export.

#### `app/guidance/dyn_track.py`

- **Complexity**: `moderate` | **Tags**: diagnostics, telemetry, physics, visualization
- **Summary**: Records per-step rotor speeds, actions, and kinematics during NumPy episodes and computes vectorized physics diagnostics for the 3D viewer.
- **Outgoing Dependencies**: exports -> `DynRecorder` (app/guidance/dyn_track.py); imports -> `drone_params.py`
- **Used By**: `record_run.py` (imports); `docs.md` (app/guidance/docs.md) (documents)
- **Contained Symbols**:
  - `_angle` (`function` [L15-L21]): Computes pairwise angles in degrees between row vectors, returning NaN where either vector is near zero.
  - `_clean` (`function` [L24-L29]): Rounds a NumPy array to JSON-serializable lists while converting NaN entries to None.
  - `DynRecorder` (`class` [L32-L154]): Captures raw per-step rotor RPMs, actions, and velocities and computes vectorized thrust, torque, and saturation telemetry for 3D replay.
- **Lesson Overview**: Records per-step rotor speeds, actions, and kinematics during NumPy episodes and computes vectorized physics diagnostics for the 3D viewer.

#### `app/guidance/export_onnx.py`

- **Complexity**: `moderate` | **Tags**: onnx-export, inference, model-serialization, deployment
- **Summary**: Infers ActorCritic network dimensions from a saved state dict and exports trained checkpoints or live models to ONNX.
- **Outgoing Dependencies**: imports -> `train.py`
- **Used By**: `base_training_isaac.py` (imports); `docs.md` (app/guidance/docs.md) (documents)
- **Contained Symbols**:
  - `infer_architecture` (`function` [L13-L24]): Reads shared linear layer and actor head weights from a state dict to infer obs_dim, hidden width, layer count, and action_dim.
  - `build_model_from_state_dict` (`function` [L27-L36]): Constructs an ActorCritic model matching an inferred checkpoint architecture, loads weights, and switches it to eval mode.
  - `export_onnx_model` (`function` [L39-L55]): Exports an in-memory ActorCritic model with dynamic batch axes to an ONNX file using a dummy zero observation.
  - `export_onnx_checkpoint` (`function` [L58-L68]): Loads a PyTorch checkpoint on CPU and exports it to an ONNX file alongside the checkpoint or at a specified output path.
- **Lesson Overview**: Infers ActorCritic network dimensions from a saved state dict and exports trained checkpoints or live models to ONNX.

#### `app/guidance/mlflow_utils.py`

- **Complexity**: `simple` | **Tags**: mlflow, experiment-tracking, logging, utility
- **Summary**: Provides thin MLflow wrappers for initializing experiment runs and safely logging parameters and numeric metrics.
- **Used By**: `base_training_isaac.py` (imports); `docs.md` (app/guidance/docs.md) (documents)
- **Contained Symbols**:
  - `start_run` (`function` [L5-L7]): Selects the target MLflow experiment and starts a tracked run with optional name and tags.
  - `log_params_safe` (`function` [L10-L13]): Stringifies and truncates parameter values to 250 characters before logging them to MLflow.
  - `log_metrics_safe` (`function` [L16-L21]): Filters a metrics dictionary to numeric non-null values, casts them to float, and logs them to MLflow at a given step.
- **Lesson Overview**: Provides thin MLflow wrappers for initializing experiment runs and safely logging parameters and numeric metrics.

#### `app/guidance/plotting.py`

- **Complexity**: `complex` | **Tags**: plotting, visualization, metrics, evaluation
- **Summary**: Generates training curves, gradient-norm surfaces, PID baselines, DAgger histories, and evaluation-matrix comparison plots.
- **Outgoing Dependencies**: exports -> `compute_pid_baseline` (app/guidance/plotting.py); exports -> `plot_training_run` (app/guidance/plotting.py); exports -> `plot_grad_norm` (app/guidance/plotting.py); exports -> `plot_grad_norm_3d` (app/guidance/plotting.py); exports -> `plot_time_to_hit` (app/guidance/plotting.py); exports -> `plot_eval_matrix_distance` (app/guidance/plotting.py); exports -> `plot_eval_matrix_pairs` (app/guidance/plotting.py); exports -> `plot_dagger_history` (app/guidance/plotting.py); exports -> `plot_worker_metrics` (app/guidance/plotting.py)
- **Used By**: `dagger.py` (imports); `verify_pid.py` (imports); `base_training_isaac.py` (imports); `docs.md` (app/guidance/docs.md) (documents)
- **Contained Symbols**:
  - `_read_csv` (`function` [L11-L13]): Reads a CSV metrics file into a list of row dictionaries.
  - `compute_pid_baseline` (`function` [L17-L118]): Evaluates a tuned PIDController across deterministic evaluation pairs to establish reward and hit-rate baselines.
  - `_hit_ratios` (`function` [L126-L127]): Computes per-row episode hit ratios from logged hit counts and diagnostic episode totals.
  - `_streak_windows` (`function` [L130-L144]): Finds contiguous index intervals where a metric remains at or above a threshold for a minimum run length.
  - `_shade_streak_windows` (`function` [L147-L156]): Highlights sustained high-hit-rate streak windows as shaded spans on a matplotlib axis.
  - `plot_training_run` (`function` [L160-L281]): Generates multi-panel training diagnostics plots from metrics.csv with optional PID baseline reference lines.
  - `plot_grad_norm` (`function` [L284-L306]): Plots gradient norms over training timesteps and shades the critic-warmup phase.
  - `plot_grad_norm_3d` (`function` [L309-L378]): Renders an interpolated 3D surface of gradient norm over training timesteps and a selected metric axis.
  - `plot_time_to_hit` (`function` [L381-L409]): Plots average time-to-hit across training timesteps for successful episodes.
  - `_print_suitable_weights` (`function` [L412-L460]): Identifies and prints top checkpoints whose trailing sustained hit grades meet configured thresholds.
  - `plot_eval_matrix_distance` (`function` [L464-L485]): Plots task distance versus mean final distance across multiple evaluated policies or controllers.
  - `plot_eval_matrix_pairs` (`function` [L488-L511]): Plots grouped bar charts of final distances across individual start-target evaluation pairs.
  - `plot_dagger_history` (`function` [L515-L543]): Plots DAgger sample counts and hit rates across training iterations.
  - `plot_worker_metrics` (`function` [L546-L580]): Plots per-worker target and live distance trajectories from distributed training snapshots.
- **Lesson Overview**: Generates training curves, gradient-norm surfaces, PID baselines, DAgger histories, and evaluation-matrix comparison plots.

#### `app/guidance/record_run.py`

- **Complexity**: `complex` | **Tags**: evaluation, replay, two-phase, visualization, tested
- **Summary**: Replays and evaluates two-phase angle and acro ActorCritic checkpoints in the NumPy simulator, rendering MP4 videos, plots, and 3D tracks.
- **Outgoing Dependencies**: exports -> `find_latest_checkpoint` (app/guidance/record_run.py); exports -> `load_model_for_inference` (app/guidance/record_run.py); exports -> `sample_target_at_distance` (app/guidance/record_run.py); exports -> `rc_config_for` (app/guidance/record_run.py); exports -> `run_episode_two_phase` (app/guidance/record_run.py); exports -> `render_dist_plot` (app/guidance/record_run.py); exports -> `record_checkpoint_two_phase` (app/guidance/record_run.py); exports -> `trajectory_two_phase` (app/guidance/record_run.py); exports -> `evaluate_two_phase` (app/guidance/record_run.py); exports -> `render_mp4` (app/guidance/record_run.py); exports -> `trajectory_acro` (app/guidance/record_run.py); exports -> `evaluate_acro` (app/guidance/record_run.py); imports -> `step_budget.py`; imports -> `two_phase.py`; imports -> `drone.py`
- **Used By**: `serve_run.py` (imports); `test_rc_terminals.py` (imports); `README.md` (README.md) (documents); `pyproject.toml` (pyproject.toml) (configures); `docs.md` (app/docs.md) (documents); `docs.md` (app/guidance/docs.md) (documents); `rtl-handoff.md` (app/training/rtl-handoff.md) (documents)
- **Contained Symbols**:
  - `find_latest_checkpoint` (`function` [L42-L48]): Finds the newest .pt checkpoint file across candidate checkpoint directories.
  - `load_model_for_inference` (`function` [L51-L69]): Instantiates an ActorCritic network inferred from checkpoint tensor shapes and loads its weights for evaluation.
  - `sample_target_at_distance` (`function` [L72-L82]): Samples a target position at an exact 3D distance above ground with randomized elevation and azimuth.
  - `_fmt_elapsed` (`function` [L90-L95]): Formats elapsed wall-clock time since a start timestamp as [HH:MM:SS.mmm].
  - `_episode_kin` (`function` [L98-L108]): Computes scalar speed, target-closing speed, and lateral speed from the environment's current quadrotor state.
  - `_tilt_deg` (`function` [L111-L114]): Computes the drone body tilt angle in degrees from world up using the environment state quaternion.
  - `_intercept_radius_for` (`function` [L117-L123]): Reads the trained intercept radius from the run_config.json adjacent to a checkpoint.
  - `_attitude_limits_for` (`function` [L126-L135]): Reads trained roll and pitch attitude limits from the run_config.json adjacent to a checkpoint.
  - `_zone_for` (`function` [L138-L146]): Extracts the RC reward hit radius and dwell zone duration from a checkpoint's run_config.json.
  - `rc_config_for` (`function` [L149-L161]): Builds a RewardRCConfig from a checkpoint's run_config.json when the run used the RC reward.
  - `_tilt_from_quat_deg` (`function` [L164-L172]): Calculates the body-z tilt angle in degrees relative to world up from a (w, x, y, z) quaternion.
  - `_segment_min_dist` (`function` [L175-L183]): Computes the minimum distance from the origin to the line segment between two relative position vectors.
  - `_RCTerminalChecker` (`class` [L186-L301]): Stateful terminal condition evaluator mirroring the RC reward's dwell-hit, post-hit window, attitude, hover, and OOB rules.
  - `_v2_layout_for` (`function` [L304-L319]): Reads v2 observation layout parameters (threat slots, zone timer flag, ally slots) for a checkpoint.
  - `_two_phase_hit_radius` (`function` [L322-L326]): Determines the active intercept hit radius for a two-phase evaluation environment.
  - `_two_phase_rules` (`function` [L329-L342]): Returns a dictionary of hit, dwell, OOB, and tilt termination rules for UI display and 3D playback.
  - `_make_two_phase_env` (`function` [L345-L397]): Constructs and configures a BaseDroneEnv or ThreatDroneEnv matching an angle checkpoint's training setup.
  - `_los_cfg_for` (`function` [L400-L411]): Reads line-of-sight teacher settings from an angle checkpoint's run_config.json.
  - `_threats_meta` (`function` [L414-L423]): Summarizes chasing threat configuration metadata for UI display.
  - `run_episode_two_phase` (`function` [L426-L670]): Executes one two-phase evaluation episode using CarrotController handoff to an ActorCritic policy with optional threats and track recording.
  - `_smoothstep_np` (`function` [L679-L681]): Evaluates a cubic Hermite smoothstep interpolation in NumPy.
  - `_build_track` (`function` [L684-L732]): Formats downsampled per-frame poses, phases, threat tracks, and dynamics telemetry for the 3D browser player.
  - `render_dist_plot` (`function` [L735-L765]): Renders a two-panel distance-to-target and speed time-series PNG plot for a recorded episode.
  - `_set_episode_budget` (`function` [L768-L782]): Sets environment max_steps from the distance step budget scaled by action repeat.
  - `record_checkpoint_two_phase` (`function` [L785-L834]): Runs one two-phase checkpoint episode and writes MP4 trajectory and distance-plot media files.
  - `trajectory_two_phase` (`function` [L837-L874]): Runs one two-phase episode without writing video files and returns episode statistics plus 3D track data.
  - `evaluate_two_phase` (`function` [L877-L974]): Evaluates a two-phase angle checkpoint across N randomized scenarios and aggregates outcome statistics.
  - `_position_mode_for` (`function` [L977-L985]): Reads the observation position_mode ('full' or 'height') from a checkpoint's run_config.json.
  - `_drone_style_for` (`function` [L988-L1002]): Determines whether a checkpoint was trained for 'angle' or 'acro' drone dynamics.
  - `_make_eval_env` (`function` [L1005-L1011]): Creates a BaseDroneEnv configured with the checkpoint's drone style and position mode.
  - `_trained_range_note` (`function` [L1014-L1032]): Generates a diagnostic note warning when evaluation distance or switch distance falls outside the trained range.
  - `render_mp4` (`function` [L1036-L1086]): Renders an annotated 3D quadrotor trajectory and distance-vs-time video to MP4.
  - `_fmt_vec` (`function` [L1089-L1090]): Formats a 3D numeric vector as a fixed-precision bracketed string.
  - `_classify_outcome` (`function` [L1093-L1103]): Maps an episode termination reason string into a canonical outcome bucket (hit, crash, oob, attitude, or timeout).
  - `_spawn_speed_range_for` (`function` [L1106-L1120]): Extracts the trained initial spawn speed range for acro evaluation episodes.
  - `_acro_overrides` (`function` [L1123-L1138]): Builds AcroRewardConfig parameter overrides for acro evaluation runs.
  - `_acro_los_cfg_for` (`function` [L1141-L1152]): Reads line-of-sight settings from an acro run's run_config.json.
  - `_acro_near_for` (`function` [L1155-L1163]): Reads the near-miss radius and dwell limit from an acro run's configuration.
  - `_model_obs_dim` (`function` [L1169-L1171]): Reads the expected input observation dimension from an ActorCritic model's first layer.
  - `_acro_runner_for` (`function` [L1174-L1194]): Extracts fleeing Runner configuration parameters for an acro checkpoint evaluation.
  - `_make_runner` (`function` [L1197-L1201]): Instantiates a Runner target object from a runner configuration dictionary.
  - `_carrot_rate_action` (`function` [L1204-L1210]): Converts a CarrotController torque command into an acro [thrust, body-rate] action.
  - `_roll_pitch_deg` (`function` [L1213-L1217]): Computes ZYX Euler roll and pitch angles in degrees from a quaternion for logging.
  - `_acro_episode` (`function` [L1224-L1382]): Simulates one acro evaluation episode in the NumPy plant with optional handoff, moving runner, and swept-hit checking.
  - `_handoff_cfg` (`function` [L1385-L1389]): Packages acro handoff speed, lateral fraction, tilt, and RNG settings into a configuration dictionary.
  - `_make_acro_env` (`function` [L1392-L1394]): Creates an acro-mode BaseDroneEnv configured with the checkpoint's position mode.
  - `trajectory_acro` (`function` [L1397-L1443]): Runs a single acro evaluation episode and returns statistics alongside a 3D player track.
  - `evaluate_acro` (`function` [L1449-L1525]): Evaluates an acro checkpoint across N randomized scenarios in the NumPy plant and summarizes outcome metrics.
  - `_parse_args` (`function` [L1528-L1566]): Parses command-line flags for checkpoint replay, video recording, and batch evaluation.
- **Lesson Overview**: Replays and evaluates two-phase angle and acro ActorCritic checkpoints in the NumPy simulator, rendering MP4 videos, plots, and 3D tracks.

#### `app/guidance/serve_run.py`

- **Complexity**: `complex` | **Tags**: api-handler, entry-point, fastapi, vision-viewer, guidance
- **Summary**: FastAPI server providing checkpoint management, 3D trajectory/evaluation endpoints for two-phase and acro guidance, and vision clip/eval job APIs.
- **Outgoing Dependencies**: exports -> `CheckpointChoice` (app/guidance/serve_run.py); exports -> `TwoPhaseSettings` (app/guidance/serve_run.py); exports -> `ThreatSettings` (app/guidance/serve_run.py); exports -> `AcroSettings` (app/guidance/serve_run.py); exports -> `list_checkpoints` (app/guidance/serve_run.py); exports -> `is_listed_checkpoint` (app/guidance/serve_run.py); exports -> `save_upload` (app/guidance/serve_run.py); exports -> `save_summary` (app/guidance/serve_run.py); exports -> `read_run_config` (app/guidance/serve_run.py); exports -> `api_checkpoints` (app/guidance/serve_run.py); exports -> `api_checkpoint_info` (app/guidance/serve_run.py); exports -> `api_two_phase_trajectory` (app/guidance/serve_run.py); exports -> `api_two_phase_evaluate` (app/guidance/serve_run.py); exports -> `api_two_phase_record` (app/guidance/serve_run.py); exports -> `api_acro_trajectory` (app/guidance/serve_run.py)
- **Used By**: `README.md` (README.md) (documents); `commands.txt` (commands.txt) (documents); `pyproject.toml` (pyproject.toml) (configures); `docs.md` (app/docs.md) (documents); `docs.md` (app/guidance/docs.md) (documents); `rtl-handoff.md` (app/training/rtl-handoff.md) (documents)
- **Contained Symbols**:
  - `list_checkpoints` (`function` [L68-L75]): Lists available policy checkpoint files discovered under configured search directories.
  - `is_listed_checkpoint` (`function` [L78-L81]): Checks whether a given path resolves to one of the listed checkpoints.
  - `save_upload` (`function` [L84-L90]): Persists an uploaded checkpoint file to a temporary workspace path with a UUID filename.
  - `save_summary` (`function` [L93-L98]): Writes an evaluation summary text payload to a temporary file and returns its token.
  - `read_run_config` (`function` [L101-L108]): Loads the run_config.json metadata associated with a checkpoint directory if present.
  - `CheckpointChoice` (`class` [L114-L129]): FastAPI dependency resolving either a listed checkpoint path or an uploaded checkpoint file.
  - `TwoPhaseSettings` (`class` [L132-L181]): Form parameter bundle configuring two-phase guidance simulation and handoff settings.
  - `ThreatSettings` (`class` [L184-L236]): Form parameter bundle configuring threat chaser spawn counts, ranges, and kinematics.
  - `AcroSettings` (`class` [L239-L293]): Form parameter bundle configuring acro-mode guidance simulation and handoff settings.
  - `api_checkpoints` (`function` [L306-L307]): GET endpoint returning discovered policy checkpoints.
  - `api_checkpoint_info` (`function` [L311-L371]): POST endpoint inspecting a checkpoint's observation layout, run config, and default parameters.
  - `api_two_phase_trajectory` (`function` [L376-L385]): POST endpoint simulating and returning a single 3D two-phase guidance trajectory.
  - `api_two_phase_evaluate` (`function` [L389-L401]): POST endpoint running batch scenario evaluation for a two-phase guidance checkpoint.
  - `api_two_phase_record` (`function` [L405-L418]): POST endpoint recording a two-phase guidance simulation run and returning metrics/artifacts.
  - `api_acro_trajectory` (`function` [L423-L430]): POST endpoint simulating and returning a single 3D acro-mode guidance trajectory.
  - `api_acro_evaluate` (`function` [L434-L450]): POST endpoint running batch scenario evaluation for an acro-mode guidance checkpoint.
  - `api_vision_clips` (`function` [L455-L463]): GET endpoint listing discovered vision clips, weights, identifier models, and Isaac Python availability.
  - `api_vision_sample` (`function` [L467-L475]): GET endpoint returning a stratified sample of vision clips across range tiers.
  - `api_vision_video` (`function` [L479-L490]): GET endpoint streaming a requested clip video file from the workspace.
  - `api_vision_overlay` (`function` [L494-L519]): POST endpoint generating truth-vs-policy bounding-box overlays and metrics for a clip.
  - `api_vision_export_bbox` (`function` [L523-L550]): POST endpoint exporting an annotated MP4 bounding-box comparison video for a clip.
  - `api_vision_generate` (`function` [L554-L580]): POST endpoint launching a background datagen clip generation job.
  - `api_vision_jobs` (`function` [L584-L585]): GET endpoint listing all tracked background datagen jobs.
  - `api_vision_job_status` (`function` [L589-L593]): GET endpoint returning status and logs for a specific datagen job.
  - `api_vision_job_cancel` (`function` [L597-L601]): POST endpoint cancelling a running background datagen job.
  - `api_vision_eval_start` (`function` [L605-L643]): POST endpoint starting a background bucketed vision evaluation run.
  - `api_vision_eval_runs` (`function` [L647-L648]): GET endpoint listing active and historical vision bucket-evaluation runs.
  - `api_vision_eval_status` (`function` [L652-L659]): GET endpoint returning status and summary metrics for a bucket-evaluation run.
  - `api_vision_eval_cancel` (`function` [L663-L667]): POST endpoint cancelling a running vision bucket-evaluation job.
  - `api_vision_eval_delete_clips` (`function` [L671-L677]): POST endpoint deleting generated clips from a completed bucket-evaluation run.
  - `no_cache_web` (`function` [L686-L690]): HTTP middleware disabling browser caching for static web assets.
- **Lesson Overview**: FastAPI application serving both the 3D NumPy guidance policy evaluator and the Vision Video Viewer / bucket-eval API alongside the static React frontend.
- **Detailed Line-by-Line Lesson**:
  - **App Setup, Checkpoint Helpers & Upload Handling (L50-L108)**: Configures `recordings/` and `uploaded_weights/`, instantiates `DatagenJobManager` and `EvalBucketJobManager`, and provides checkpoint listing (prioritizing `best.pt` and excluding `latest_full.pt`), upload saving, and `run_config.json` loading.
  - **Validated Form Dependencies for Angle, Threats & Acro (L114-L302)**: Defines FastAPI `Depends()` classes (`CheckpointChoice`, `TwoPhaseSettings`, `ThreatSettings`, `AcroSettings`) that validate form inputs and convert UI toggles—such as disabling handoff or mapping `--threat-release-after`—into `record_run.py` arguments.
  - **Guidance Simulation & Batch Evaluation Endpoints (L305-L450)**: Exposes `/api/checkpoints`, `/api/checkpoint_info` (inspecting training `run_config.json` and RC reward metadata), and synchronous `/api/two_phase/*` and `/api/acro/*` trajectory, evaluation, and video recording endpoints.
  - **Vision Clip, Overlay, Datagen & Bucket-Eval Endpoints (L453-L677)**: Delegates `/api/vision/*` routes to `clip_service.py` for clip listing, stratified sampling, HTTP-Range MP4 streaming, Truth-vs-Policy overlays, annotated MP4 export, and async datagen/eval job lifecycle management.
  - **No-Cache Middleware & Static Frontend Mount (L685-L693)**: Injects `Cache-Control: no-store` so ES module edits apply on refresh and mounts `app/guidance/web` at `/` after all API routes.

#### `app/guidance/train.py`

- **Complexity**: `complex` | **Tags**: ppo, actor-critic, reinforcement-learning, training-loop, tested
- **Summary**: Defines the core ActorCritic policy/value network, checkpoint widening loader, GAE computation, and PPO training and critic warmup loops for single, vectorized, and Isaac environments.
- **Outgoing Dependencies**: imports -> `config.py`; tested_by -> `test_widen_checkpoint.py`
- **Used By**: `dagger.py` (imports); `record_run.py` (imports); `pretrain_bc.py` (imports); `export_onnx.py` (imports); `test_widen_checkpoint.py` (imports); `acro_rtl_train_isaac.py` (imports); `angle_rtl_train_isaac.py` (imports); `base_training_isaac.py` (imports); `diagnostics.py` (imports); `docs.md` (app/guidance/docs.md) (documents); `rtl-handoff.md` (app/training/rtl-handoff.md) (documents)
- **Contained Symbols**:
  - `cosine_lr` (`function` [L16-L19]): Computes a cosine-decayed learning rate between base_lr and base_lr * min_ratio over normalized progress.
  - `ActorCritic` (`class` [L21-L83]): PyTorch actor-critic network with a shared MLP trunk, Gaussian action head rescaled via tanh to env bounds, and a linear state-value head.
  - `load_bc_checkpoint` (`function` [L86-L112]): Loads a BC or DAgger checkpoint by positionally remapping shared linear layers and zero-padding extra observation input columns when widening.
  - `RolloutBuffer` (`class` [L115-L133]): Pre-allocated GPU/CPU tensor buffer storing single-environment rollout observations, actions, log probabilities, rewards, values, and done flags.
  - `compute_gae` (`function` [L136-L150]): Computes Generalized Advantage Estimation (GAE) backward across rollout steps for 1D or batched 2D environment tensors.
  - `ppo_update` (`function` [L153-L232]): Performs multi-epoch minibatch PPO actor-critic updates with optional value clipping, KL early stopping, and teacher action distillation.
  - `ppo_train` (`function` [L235-L315]): Runs single-environment PPO rollout collection and policy updates for a given timestep budget.
  - `vec_ppo_train` (`function` [L318-L410]): Runs lockstep PPO training across a vectorized numpy environment using batched forward passes.
  - `warmup_critic` (`function` [L413-L465]): Freezes actor parameters and trains only the value head over rollout chunks with a cosine-decayed learning rate.
  - `evaluate` (`function` [L468-L484]): Evaluates an ActorCritic policy deterministically across n_episodes and returns mean episode reward and length.
  - `adaptive_kl_lr_step` (`function` [L489-L498]): Adjusts optimizer learning rate multiplicatively when approximate KL diverges above 2x or falls below 0.5x target_kl.
  - `isaac_ppo_train` (`function` [L501-L610]): Executes vectorized PPO rollout collection and updates directly on an Isaac DirectRLEnv with optional teacher distillation and adaptive KL learning rate.
  - `isaac_warmup_critic` (`function` [L613-L679]): Performs critic-only value-head warmup on an Isaac DirectRLEnv while keeping actor weights frozen.
- **Lesson Overview**: Provides the shared PyTorch `ActorCritic` policy/value architecture, GAE advantage estimation, and PPO training loops used across single-env NumPy, vectorized NumPy, and Isaac Lab GPU environments. Also handles BC checkpoint loading with observation widening and critic-only warm-up routines.
- **Detailed Line-by-Line Lesson**:
  - **ActorCritic Network & BC Checkpoint Loader (L21-L112)**: `ActorCritic` combines a shared `Tanh` MLP trunk (with ReLU output activation), Gaussian `actor_mean`/`actor_log_std` head with `tanh` + affine action rescaling, and `critic_head`. `load_bc_checkpoint()` remaps `shared.*` linear indices across optional dropout layers and zero-pads input weights when loading narrower checkpoints.
  - **RolloutBuffer, GAE & Core PPO Update (L115-L232)**: `RolloutBuffer` stores transitions for single-env rollouts, `compute_gae()` computes generalized advantage estimates across `(steps,)` or `(steps, num_envs)` tensors, and `ppo_update()` runs minibatch PPO epochs with optional value clipping, teacher action distillation, gradient norm clipping, and `target_kl` early stopping.
  - **NumPy Single-Env & Vectorized PPO Loops (L235-L410)**: `ppo_train()` and `vec_ppo_train()` execute on-policy rollouts against NumPy/Gymnasium environments, bootstrap future values on truncated time-limit episodes from `terminal_observation`, track completed episode rewards, and invoke `ppo_update()`.
  - **Critic Warm-Up & Deterministic Evaluation (L413-L484)**: `warmup_critic()` freezes the actor and trains `critic_head` over cosine-decayed learning rate rounds to stabilize value predictions before joint PPO updates. `evaluate()` rolls out deterministic `scale_action(mean)` actions to measure hit success rate.
  - **Isaac-Native GPU PPO & Critic Warm-Up (L489-L679)**: `isaac_ppo_train()` adapts vectorized PPO for Isaac `DirectRLEnv` GPU tensors with optional `adaptive_kl_lr_step()` and on-the-fly `distill_teacher_fn` querying, while `isaac_warmup_critic()` mirrors critic-only warm-up directly on GPU rollout tensors.

#### `app/guidance/utils.py`

- **Complexity**: `moderate` | **Tags**: evaluation, grading, telemetry, utility
- **Summary**: Computes scalar checkpoint grading metrics and averages recent drone telemetry states for evaluation reporting.
- **Used By**: `base_training_isaac.py` (imports); `docs.md` (app/guidance/docs.md) (documents)
- **Contained Symbols**:
  - `compute_grade` (`function` [L4-L23]): Combines success rate with normalized final distance, hit time, and gradient-norm penalties into a scalar checkpoint grade.
  - `calc_drone_state` (`function` [L26-L98]): Averages position, velocity, orientation quaternion, and rotor RPMs across the most recent n drone state snapshots.
- **Lesson Overview**: Computes scalar checkpoint grading metrics and averages recent drone telemetry states for evaluation reporting.