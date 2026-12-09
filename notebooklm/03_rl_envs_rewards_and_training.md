# Chapter 03: RL Environments, Reward Shaping & Training Workflows

_Project: `python-simulator` | Commit: `f76633b766bd` | Analyzed files: `190`_

## First-Principles RL Environments, Reward Shaping & Training Algorithms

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


---

## Authoritative RL Reward, Training, Workflow & RTL Handoff Docs

### Source Doc: `app/reward_functions/docs.md`

# reward_functions

## Purpose
Every reward the project trains or evaluates with. The angle trainer's default is **qv2** (`--reward qv2`); the recent
angle runs (for example `angle_los_fixed_v5_15_50`) use **rc** (`--reward rc`). The acro trainer defaults to **acro_v1**;
the 1000-1500 m speed runs use **acro_v3** (`--reward v3`, v1 + rc progress/LOS + the speed / cross-track / attitude
terms) or **acro_v4** (`--reward v4`, v3 + the swept hit test, cross-track per metre with look-ahead, and the terminal
straightness bonus). `rewards.py` still
provides the shared termination geometry (hit radius, roll/pitch limits, out-of-bounds radius) and the numpy
`reward_func` used by the numpy env for replay and evaluation.

## Files

| File | What it holds | Used by |
|---|---|---|
| `angle_reward_qv2.py` | **Current reward.** qv1 plus a stall ("miss and hover") penalty and termination. | `training/angle_rtl_train_isaac.py` |
| `angle_reward_rc.py` | **Remote-controlled drone reward** for the angle drone with threats (interceptors): log-potential closing, +45 hit inside 0.75 m (then 30 more steps of flight), -15 caught / crash, hover + timeout penalties. Select with `--reward rc`. | `training/angle_rtl_train_isaac.py` |
| `acro_reward_v1.py` | **Acro reward.** qv2's task terms with a quaternion tilt limit that is widened stage by stage. | `training/acro_rtl_train_isaac.py` |
| `acro_reward_v2.py` | **Acro v2.** v1 plus the angle rc progress terms and the line-of-sight penalty (see "acro_v2"). | `training/acro_rtl_train_isaac.py` (`--reward v2`) |
| `acro_reward_v3.py` | **Acro v3.** v2 plus the terms that pay for speed and a straight line: brake-limited target-speed tracking, cross-track, soft attitude wall (see "acro_v3"). | `training/acro_rtl_train_isaac.py` (`--reward v3`) |
| `acro_reward_v4.py` | **Acro v4.** v3 plus the swept hit test, cross-track charged per METRE with a look-ahead, and the terminal straightness bonus (see "acro_v4"). | `training/acro_rtl_train_isaac.py` (`--reward v4`) |
| `proportion.py` | **Per-leg normalisation** shared by every reward (`auto_scale`): one leg = one unit of reward at any distance. See "Reward proportions" below. | the `install_*` functions in the reward modules |
| `rewards.py` | Termination constants, numpy `reward_func`, and the older `RewardConfig` / `make_reward_fn` curriculum. | numpy env, Isaac env defaults, eval |

The previous reward, qv1, now lives in `deprecated/reward_functions/reward_qv1.py`; qv2 is a standalone copy of
it plus the stall terms, so its design is still documented below. The qv rewards are pure torch, so the maths can be unit-tested without Isaac. Only `install_reward_qv*()` touches
Isaac: it replaces `_compute_dones_and_reward` **on one env instance**, so the env class and other scripts are
unaffected.

```python
from app.reward_functions.angle_reward_qv2 import RewardQV2Config, install_reward_qv2, pop_reward_stats
install_reward_qv2(env.unwrapped, RewardQV2Config())
...
stats = pop_reward_stats(env.unwrapped)   # python floats accumulated since the last pop, one GPU sync
```

## Reward proportions (per-leg normalisation)
**Why.** Every absolute reward number (`c_step` 0.002, `r_hit` 10, `r_crash` 7, ...) was tuned on one curriculum
stage and silently changes meaning on another. A 250 m leg and a 1500 m leg paid the same `r_hit` and `r_crash`, so a
crash was 6x cheaper in "per-metre" terms on the long leg, while the step cost either dominated (long leg, ~50 for a
hit's worth of flying) or vanished (short leg). That is one reason `train_hit` plateaued around 0.78 with ~15 % of
episodes ending far from the target: the reward told the policy that giving up was cheap. `RewardProportionMixin`
(`proportion.py`) defines every reward in per-leg units instead, and the `install_*` glue derives the absolute fields
from the live leg length, so the same config is meaningful at 250 m or 1500 m.

**One leg = one unit.** `reference_speed` is the physical limit of the acro drone (55 m/s), so

    N(D) = clamp(D / (reference_speed * dt), min_leg_s / dt, max_leg_s / dt)      # steps in one leg

- a **per-step** coefficient becomes `*_leg / N`, so a term that pays its coefficient on every step of a flown leg
  totals exactly `*_leg`;
- a **terminal / one-off** term becomes the `*_leg` value itself, because it is paid once;
- a coefficient that is **0 stays 0** ("0 = off"), so optional shaping terms are never switched on by the scaling;
- `k_miss` is per metre: `k_miss = miss_leg / miss_radius`, so a pass at the edge of `miss_radius` costs `miss_leg`
  and a perfect pass costs nothing.

`D` is the policy's own leg: the handoff distance `h` in `--handoff` mode, else the start distance. It is read every
env step from the env, so a mixed-distance run gets per-env coefficients. `auto_scale=False` returns the config
untouched (the old absolute numbers), for reproducing old runs.

Because `N` is the flight time at the **physical limit** (55 m/s), the step cost only breaks even for a near-limit
approach: at 1500 m `N = 1636` steps ≈ 27 s, so a 30 s run already pays 3 steps' worth of extra living cost per second.
The `min_leg_s` floor keeps short legs from getting an impossibly tight budget (250 m would be 4.5 s at the limit; it is
scored against 7.5 s of settling time instead).

**The time bonus and its clock.** `r_time_bonus` is paid on a hit, scaled by the fraction of its budget
left. With `auto_scale` that budget is `N`, which no real flight beats (the drone starts at rest, so a 1250 m leg takes
~2500 steps against `N = 1364`) — `time_left` clamps to 0 and the bonus was **always 0**. Two fields replace the clock:

- `time_bonus_budget_s`: one fixed clock for every episode (e.g. 62.5, the episode cap). A hit at 30 s pays ~52 % of
  `r_time_bonus`, a hit at the cap pays 0.
- `time_bonus_speed`: a **distance-dependent** clock, `budget_s = clamp(start_distance / time_bonus_speed, min_leg_s,
  max_leg_s)`, recomputed per episode. Use it with a distance curriculum: a fixed clock saturates at short range (a
  150 m hit pays nearly the full bonus however it flies). `time_bonus_speed = 30` reproduces a fixed 40 s at ~1200 m
  and gives a 150 m leg 7.5 s (the floor). It takes priority over `time_bonus_budget_s`.

Default 0 / 0 keeps the per-leg budget (the old behaviour), so nothing changes unless you opt in.

**Defaults.** Per-step accruals: `step_leg` 5, `hover_accrual_leg` 5, `away_leg` 3, `decel_leg` 3, `tumble_leg` 2,
`tilt_leg` 5, `progress_leg` 10, `closing_leg` 15, `axis_leg` 15, `los_leg` 3, `close_speed_leg` 10. One-off
terminals: `hit_leg` 50, `hover_leg` 45, `crash_leg` 45, `timeout_leg` 45, `escape_leg` 45, `near_leg` 45,
`intercepted_leg` 45, `zone_entry_leg` 7, `path_leg` 0, `miss_leg` 30. Acro v3 only: `speed_leg` 25 (on), `line_leg` 0
and `attitude_leg` 0 (off until enabled). Acro v4: `line_path_leg` 0, `line_lead_s` 0, `path_slack` 0.10 (with
`path_leg` 0 = off). Leg window: `reference_speed` 55 m/s, `min_leg_s` 7.5
(settling floor, same as `step_budget.MIN_EPISODE_SECONDS`), `max_leg_s` 62.5 (the default episode). Time-bonus clock:
`time_bonus_budget_s` 0 (fixed seconds) and `time_bonus_speed` 0 (distance-dependent, m/s; takes priority) — both off.

**Why `c_step` is there.** `c_step` is the **per-step living cost**, not a terminal, so it is the one term that has to
be divided by `N`: flying the whole leg costs `step_leg` (5) whatever the distance. Without it a policy can park/loiter
for free and the only cost of a timeout is the timeout terminal; with it, arriving sooner is strictly better and a
slow lap is paid for in proportion to its length. It also sets the "failed attempt" price together with `miss_leg`.

**Attempt beats giving up.** A hit pays `hit_leg` (50). A failed attempt costs `step_leg + miss_leg` (5 + 30 = 35).
Every give-up ending costs more than a failed attempt (`hover`, `timeout`, `crash`, `near_miss`, `caught`, `escape` all
45), and a hit beats parking (50 > 45). `install_acro_reward` warns if an override breaks either rule.

**Where it is applied.** Only the `install_*` glue (`install_acro_reward`, `install_acro_reward_v2`,
`install_acro_reward_v3`, `install_acro_reward_v4`, `install_reward_rc`, `install_reward_qv2`) resolves the config, once per env step. The pure
`compute_*` functions keep using the fields exactly as given, which is what the unit tests call — `auto_scale` is
deliberately inert there. The acro time bonus (`r_time_bonus * time_left_frac`) is measured against `N` when
`auto_scale` is on, instead of the old `steps_for_dist` budget (which was about 1 m/s and made a normal approach score
`time_left ≈ 0.95`); `time_bonus_budget_s` replaces `N` with a fixed clock, because `N` is unreachable in practice,
and `time_bonus_speed` replaces it with a per-episode `start_distance / speed` clock for a distance curriculum.

Because the absolute fields are derived, when `auto_scale=True` the `*_leg` fields win and the old absolute fields
(`c_step`, `r_hit`, `r_crash`, `r_hover`, `r_timeout`, `los_k`, ...) are ignored — set a leg field instead. To turn a
single term off, set its absolute field to 0 (the scaling preserves it). Example:

```json
{"auto_scale": true, "reference_speed": 55.0, "hit_leg": 55.0, "hover_leg": 50.0,
 "crash_leg": 50.0, "timeout_leg": 50.0, "step_leg": 6.0, "miss_leg": 30.0}
```

`to_dict()` / `run_config.json` still record the fields as configured (the leg totals), not the per-env resolved
values; a viewer that wants the exact per-step pay should resolve them with `proportion.resolve_proportion(cfg, dist, dt)`.
Tests: `app/test/test_reward_proportion.py`.


## qv1 (base design, inherited by qv2)
**Why it exists.** With the old `reward_func`, a policy that parks 0.3-0.5 m from the target and times out was
barely punished (about -0.2 discounted). Meanwhile, moving near the target was punished about 60x more than
approaching was rewarded. PPO drifted from "hit" toward "stop and hover", and the hit rate decayed chunk by chunk.

Terms (per policy step, 60 Hz):

| Term | Value | Notes |
|---|---|---|
| hit | `+r_hit` (10), terminal | `dist < HIT_THRESHOLD` (0.25 m). Dominant on purpose: the task is only "hit". |
| progress | `k * (log1p(prev/eps) - log1p(dist/eps))` | Potential difference **without gamma**. The gamma-scaled form pays for standing still near the target. `log1p` makes the last 0.3 m worth as much as the first metres. Total progress available from 10 m is about 5.3, less than `r_hit`. |
| step | `-c_step` | Living cost: arriving sooner is better and hovering is worse. There is no speed or stability penalty near the target, because that is what taught the old policy to stop. |
| timeout | `-r_timeout`, once | Timeouts are treated as true terminals (the trainer does not bootstrap them), so never hitting has a real cost. |
| crash | `-r_crash`, terminal | Out of bounds / underground / NaN / roll > 65 deg / pitch > 80 deg (same geometry as `rewards.py`). |
| tumble | `-min(c_tumble * abs(w)^2, cap)` | Tiny. Discourages spinning without limiting agility. |
| tilt | `-c_tilt * relu(tilt - tilt_soft)^2` | Soft wall before the 65/80 deg cliff, so there is a gradient before termination. |

If a crash and a hit happen on the same step, the crash wins.

## qv2
**Observed failure it fixes.** Handed off at 4-7 m/s, the policy overshot, braked, then parked 0.91 m from the
target with zero action and zero speed for 180 s. That parked state was a fixed point, and qv1 didn't punish it
enough.

Added on top of qv1:
- **stalled** means `dist > hit_threshold and speed < stall_speed (0.3 m/s)`. It is based on state, not action:
  a zero action is a legitimate brake.
- After `hover_grace_s` (1 s) stalled, there is a cost of `-c_hover` per step. After `hover_limit_s` (3 s), the
  episode terminates with `-r_hover`. `r_hover` (5) is deliberately larger than `r_crash`: parking must be worse
  than gambling on a fast approach.
- The counter resets as soon as the drone moves. Brake-and-return is never punished, and moving away from the
  target isn't either, because the drone must be free to turn around after an overshoot.
- In the handoff stage, steps flown by the controller (`_handed_off == False`) never count as stalled.
- A hover termination is a true terminal (no bootstrap), like a crash or a hit.
- **Time bonus** (`r_time_bonus`, default 0 = off): extra on the hit, scaled by the fraction of the per-episode budget left
  (`proportion.time_bonus_frac`); the clock comes from `time_bonus_speed` (distance / speed) or `time_bonus_budget_s`.
  This is what the trainer's `--buckets` switches on (30 m/s, bonus 5).

**Known limitation.** Progress is potential-based, so its total depends only on the start and end distance, not
on the path. A detour such as climbing first and then diving costs only step cost and discounting. That is why
handoff policies can climb before approaching.

**auto_scale.** The numbers above are the `auto_scale=False` values. By default `install_reward_qv2` derives them from
the per-leg totals (hit 50, crash/hover/timeout 45, step 5 per leg, ...); see "Reward proportions".

## reward_func (rewards.py)
- A flat potential-based reward (Ng et al.), with phi = negative L1 distance divided by `start_dist`. Every knob is
  a module constant.
- `HIT_REWARD` was 1000, about 100-1000x every other term. That produced heavy-tailed advantages that blew up KL
  and collapsed training, so it is now 50.
- Milestone bonuses (+10/+15/+20 at 25/50/75% progress) are calibrated with `APPROACH_MILESTONE_BUDGET`, which was
  measured with the tuned PID. Recalibrate with `control.tune_pid.calibrate_approach_milestone_budget()` if the
  gains or the reward change.
- Anti-oscillation zone terms inside 1 m and 0.5 m are derived in `info/PROJECT_DEFENSE_GUIDE.md` Part 2.4.1.
- `terminal_checks` reports **every** condition that tripped on a step, not only the first one. `reward_func`
  passes a distance-scaled out-of-bounds radius, because a fixed 30 m sphere makes targets beyond about 10 m
  unreachable.
- `GAMMA` (0.97) is exported so the PPO gamma in `training/config.py` can't drift from the shaping gamma.

## rc (remote-controlled drone, with threats)

Per step, in this order: terminal checks (tilt > 60 deg, roll > 85, pitch > 120, out of bounds, NaN: -15) -> caught by a
threat (swept closest approach <= 0.25 m: -15, beats a hit) -> closing -> step cost -> hover/timeout -> hit (< 0.75 m of the
base for `zone_time`: +45 in total, 7 on entry and 38 on completion) -> post-hit window. The reward is the sum.

- **Closing** (`closing_mode`): `potential` (default) is `k*(ln(prev+eps) - ln(dist+eps))`, which sums to `k*ln(d0/d_end)` and
  cannot be farmed by dithering. `log_step` is the per-step `ln1p` form; it is concave, so many small steps pay more than one
  fast move. Retreating is weighted by `closing_lambda`.
- **Per-axis progress** (`axis_k`, default 0.5; 0 = off): the same log potential on each component of `target - drone` separately,
  `axis_k * sum_i (ln(|prev_i|+eps) - ln(|now_i|+eps))`. Closing speed along one axis pays on its own, an axis that is already
  lined up is punished for drifting off it, and out-and-back on an axis nets zero. Retreating is weighted by `closing_lambda`.
  It adds to the scalar closing term (`closing_k` 2); `--reward-json '{"axis_k": 0}'` gives the old closing-only reward.
- **Line of sight** (`los_mode`, default `penalty`; `los_k` 0.02; 0 = off): the drone pays `-los_k * m(angle)` on each step it flies
  faster than `los_min_speed` (0.5 m/s), where `angle` is between its velocity and the direction to the target.
  `m = 1 + S(35, 90, angle) + 3 * S(90, 135, angle)`, with `S(a, b, x) = t*t*(3 - 2t)` and `t = clamp((x - a) / (b - a), 0, 1)`:
  m is 1 aligned up to 35 deg, 2 sideways (90 deg), 5 from 135 deg on, with no jumps between them. Aligned flight costs
  `-0.02` per step (-1.2/s at 60 steps/s), straight away `-0.10` (-6/s).
  Gated: only once the policy has taken over (`_handed_off`), and only while `dist > 0.5 x` the distance at handoff (`_handoff_h`,
  falling back to `start_dist`). Zero after the hit and on death, like the other progress terms.
  `los_mode: cos` keeps the old `+los_k * cos(angle)`, which pays every aligned step and made the policy dawdle at the target.
  Logged inside `r_progress`.
- **Post-hit window** (`post_hit_steps`, default 30 = 0.5 s; 0 = end on the hit as before): the hit is scored once, then the episode
  keeps running for that many more policy steps and ends as a success. Inside the window closing, axis, los, the step cost, hover and
  timeout are all off (the drone is flying away from the target, which they would punish and teach it to stop at the target again),
  so the reward there is 0. Crash, out of bounds and being caught still end it with their usual penalty (-15 and the step cost),
  and the trainer's eval still counts the flight as a hit because it takes the first outcome per env. The policy gets no "already hit"
  input, so past the target it only learns to stay flyable. State lives on the env (`_hit_done`, `_post_hit`, zeroed in `_reset_idx`).
  The numpy viewer env still ends the flight at the hit.
- **Hover:** outside the hit radius and slower than 0.5 m/s for 1 s costs -0.05/step; 2.5 s (`hover_limit_s`) ends the episode
  at -20 (worse than a crash on purpose). Timeout costs -10. Stalls only count after the handoff.
- **Zone hold:** the hit needs `zone_time` consecutive seconds inside `hit_radius` (default 5/60 s = 5 policy steps; the recent
  runs set 0.0167 s = 1 step). The trainer's `--reward` help text still says "+30 hit"; the code default is `r_hit` 45 in total.
- **Time bonus** (`r_time_bonus`, default 0 = off; clock via `time_bonus_speed` / `time_bonus_budget_s`): extra paid on the hit,
  scaled by the fraction of the per-episode budget still left (`proportion.time_bonus_frac`). The trainer's `--buckets` sets
  `time_bonus_speed` 30 m/s and `r_time_bonus` 5, so the budget is that episode's own `start_distance / 30 m/s` clamped to
  7.5-62.5 s (150 m -> 7.5 s floor, 1200 m -> 40 s). With no clock set the fallback is the per-distance eval budget
  (`steps_for_dist`), which no real flight beats, so the bonus is ~max on every hit -- fine for one fixed distance, useless
  under a curriculum.
- **Threats:** read from `env.nearest_threat_rel()`, the swept closest approach during the step (two drones closing at 36 m/s
  move 0.6 m per 60 Hz step and would tunnel through a point check).
- Training stats reuse qv2's accumulators, so the trainer's logging is unchanged; `train_caught_rate` is new.

**auto_scale.** The numbers above are the `auto_scale=False` values. By default `install_reward_rc` derives them from
the per-leg totals: a completed hit pays `hit_leg` (50) in total (7 at zone entry + 43 at completion), a crash or a
catch costs 45, the per-step terms are divided by `N`; see "Reward proportions".

## Drone styles (angle vs acro)
The rewards work unchanged on both styles (`dynamics/docs.md` "Drone styles"), but some terms assume angle-style:
- **Tilt termination.** `terminal_checks` / qv1's crash term end the episode at roll > 65 deg or pitch > 80 deg,
  and qv1's soft `tilt` term pushes back before that. For an acro drone that makes every flip a crash, so acro uses
  `acro_v1` instead, which measures tilt from the quaternion (no gimbal singularity).
- **Imitation term.** `reward_func`'s `imitation_coef` term compares the action with `env.pid_teacher`, which
  outputs torques. In acro mode the numpy env has no teacher (`pid_teacher=None`), so that term can't be used
  until a rate-output PID exists. The qv rewards have no imitation term.
- The `tumble` term (`c_tumble * |w|^2`, cap 0.05) costs about 0.018 per step at a 6 rad/s roll, which is paid
  on every step of a flip. Lower `c_tumble` if an acro policy refuses to spin.


## acro_v1 (acro-style drone)
qv2's hit / progress / step / timeout / crash / stall terms, with the roll/pitch cliffs replaced by a tilt limit.
Install with `install_acro_reward(env.unwrapped, AcroRewardConfig(...))`, read stats with `pop_acro_stats`, change the
limit with `set_tilt_limit`.

| Term | Value | Notes |
|---|---|---|
| tilt measure | `arccos(1 - 2(qx^2 + qy^2))` | Angle between body-z and world-up, from the quaternion. No Euler singularity, so 120 deg means 120 deg. |
| tilt (soft) | `-c_tilt * relu(tilt - L)^2` | `L = tilt_limit_deg` (default 120). Nothing below L. |
| tilt (hard) | crash `-r_crash`, terminal | At `L + tilt_hard_margin_deg` (default 30). Never trips once that reaches 180 deg. |
| hit | `r_hit + r_time_bonus * time_left_frac` | Faster hits pay more. This is what makes acro worth having. |
| tumble | `-min(c_tumble * abs(w)^2, cap)` | Same as qv2. Lower `c_tumble` as L grows if the policy refuses to spin. |
| braking | `-c_decel * relu(prev_speed - speed - deadband)` per step | Only inside the zone `dist < decel_zone_frac * ref` (default 0.33; `ref` is the handoff distance `h` in `--handoff` mode, else the start distance, so 10 m gives a 3.3 m zone), only while closing on the target, and only for speed that is LOST (a drop of 10 m/s costs about `10 * c_decel` = 1 at the default 0.1; accelerating and being slow are free; the deadband is 0.05 m/s per step). After an overshoot braking is free, so the drone can turn around. Attitude is not limited by this term. It cannot stop the drone braking *before* the zone; watch `train_near_speed` and the eval miss speed. |
| hit zone | `hit_threshold` (default 0.25 m) for `zone_time` s | The hit is scored once the drone has been inside `hit_threshold` for `zone_time` seconds in a row (policy steps; default 0 = the first step inside; rc uses 5/60 s). The count resets the moment it leaves the zone and on every env reset. Flags: `--hit-radius` (alias `--hit-zone`), `--zone-time`, or `--reward-json`. The viewer's acro plant uses the run's values from `run_config.json`. |
| away | `-c_away` per step | While distance > `away_factor` (1.3) x start distance for more than `away_grace_s` (2 s). Stops the moment the drone is back inside. |

**Progress is per axis.** `(k/3) * sum over x,y,z of (log1p(|prev_err_i|/eps) - log1p(|err_i|/eps))`, with `err` = target - position.
Each axis keeps its own steep log gradient, so a small sideways or altitude error is rewarded for shrinking even when another axis
dominates the distance (qv2's Euclidean form is blind to it). `k/3` per axis keeps the total from 10 m below `r_hit`. Example
(error [3.0, 0.3, 0] -> [2.9, 0.2, 0]): Euclidean +0.062, per-axis +0.108.

Why a soft penalty with a hard cap, not termination at L: terminating on the limit teaches the policy that dying early is
cheap, and it gives no gradient before the wall.

**Crash must cost more than stalling.** With qv2's values (`r_crash` 5, `c_hover` 0.05, `r_hover` 5) a stalled drone pays
about 11 in total, while flying off and crashing out of bounds pays about 7. A policy that cannot hit yet then learns to
turn away sharply and leave (observed: OOB rate 0.33 -> 0.93 while the hover rate fell 0.65 -> 0.06). acro_v1 therefore
started with `r_crash` 20 and `c_hover` 0.01 (full stall cost about 6). With `--handoff` that left parking much cheaper than the crash, and the
policy learned to park (hover endings 1 % -> 10 % while the eval stayed flat), so `r_hover` is now 18.8: a full stall costs
`r_hover + c_hover * 120 steps` = 20.0, **the same as a crash**. `install_acro_reward` prints a warning only if
`r_crash < r_hover + c_hover * stalled_steps` (the stall costs more than a crash, which pushes the policy to fly off instead).
With `auto_scale` (the default) these absolute numbers are derived from the per-leg totals and the rule becomes
`give_up_leg > step_leg + miss_leg`; see "Reward proportions". Set `auto_scale: false` to use the numbers above verbatim.

**Tilt limit.** `L` is widened stage by stage (120 -> 140 -> 160 -> 180 deg). The reward changes with L, so the critic has to
be re-fit after each change. How a stage is run and when to move on is in the training docs. A policy can reach a high hit
rate by flying slowly, so judge it by hit time as well (`time_left_frac` in the hit term is what pays for speed).

New stats (`rew_decel` is the per-step braking penalty): `train_tilt_rate` (replaces roll/pitch), `train_mean_tilt_deg`, `train_max_tilt_deg`,
`train_over_limit_frac` (steps above L: shows whether the policy uses the extra tilt). The stall counter is
`env._acro_stall` (qv2 uses `_qv2_stall`).

`install_acro_reward` also wraps `env._reset_idx` to keep the episode age: a full reset records `_acro_age_off`, so the
reward's age is `episode_length_buf - _acro_age_off`, and the first, deliberately shortened episode is marked `_acro_partial`
(a timeout there is not penalised and not counted). `zero_acro_clock` clears all of this.

## acro_v2 (acro_v1 with the angle rc progress terms + line-of-sight penalty)
`acro_reward_v2.py`: `install_acro_reward_v2(env.unwrapped, AcroRewardV2Config(...))`. It installs v1, then adds one part,
`los`, on top of the v1 reward, the episode sums and `rew_los`. Everything else (hit, braking, tilt, hover, away) is v1.
v1's own progress term is replaced (`progress_k` 0) by the rc ones, same formulas and defaults, summed into `rew_progress`: the
total-distance closing `closing_k` (2) * (ln(prev+eps) - ln(dist+eps)), and the per-axis term `axis_k` (0.5) * sum over x, y, z of
(ln(|prev_rel|+eps) - ln(|rel|+eps)); a negative value (moving away, on an axis or overall) is multiplied by `closing_lambda` (1).
The term is the one from the angle **rc** reward (`angle_reward_rc.py`; qv2 has no LOS term), same formula and defaults:
`-los_k * m(angle)` per step (`los_k` 0.02), `angle` = velocity vs the direction to the target, `m = los_aligned` (1) up to
`los_a` (35 deg), +1 by `los_b` (90 deg, smoothstep), +`los_far` (3) more by `los_c` (135 deg), so aligned costs 0.02, sideways
0.04 and straight away 0.10 per step. Zero below `los_min_speed` (0.5 m/s), zero on the ending step, and gated: only after the
handoff and only while `dist > los_gate_frac (0.5) * distance at handoff`. `los_mode "cos"` pays `+los_k * cos` instead;
`los_k 0` gives exactly v1. Select it with `acro_rtl_train_isaac.py --reward v2`; tune with `--reward-json '{"los_k": 0.05}'`.

### Anti-loop terms (A: missed pass, B: near-miss timer)
Why: a trained policy can settle into a stable back-and-forth line that passes ~2.5 m beside the target every ~7 s until
the timeout. The closing and per-axis terms are differences of logs, so they cancel over each lap; hover never fires
(speed > 0.3 m/s); the LOS term is small. The loop is a zero-risk ~0 reward, so PPO keeps it. Both terms below act only
after the takeover (`_handed_off`, or `_prefix_left <= 0`), and never on a step v1 already ended.

- **A, missed pass** (`update_pass_state`). Per env: `approaching` turns on when the closing speed (from the same
  positions as the progress terms) is above `+pass_speed_eps` (0.5 m/s); `d_min` tracks the closest distance since then.
  When the closing speed drops below `-pass_speed_eps` the pass is over: if `d_min < miss_radius` (15 m) it costs
  `-k_miss * d_min` (`k_miss` 1.0) once. A pass at 2.5 m costs 2.5, at 1.2 m costs 1.2, so the penalty gets smaller as
  the miss gets smaller. A hit ends the episode before the pass fires, so hits pay nothing. The deadband keeps a slow
  wobble from counting. `k_miss 0` = off. Stats: `rew_miss`, `train_passes_per_ep`.
- **B, near-miss timer.** `_v2_near` counts the steps inside `near_radius` (15 m) since the takeover, in TOTAL, not
  consecutive (a loop that dips out of the radius each lap still adds up). At `near_limit_s` (6 s) the episode ends with
  `-r_near` (5.0, kept below `r_crash` so crashing is never the cheaper way out). A normal braking approach from 15 m takes
  ~3 s. Not on the timeout step. Reported as `extras["term_reasons"]["near_miss"]` (v1 always puts a zeros tensor there),
  eval outcome `near_miss` (code 6 in `acro_rtl_train_isaac.EVAL_CODES`), stats `rew_near`, `train_near_miss_rate`.
  `near_limit_s 0` = off.

- **Closing speed (linear, off by default)**: `closing_speed_k * v_toward / closing_speed_ref` per policy step, where `v_toward`
  is the drone's own velocity along the line to the target (a runner's motion does not count, the policy cannot change it).
  Flying away costs `closing_lambda` times that. Only after the takeover, and only while `dist > closing_speed_min_dist`.
  Why: the log closing term pays `closing_k * v / dist`, almost nothing far away, and a hit 30 s away is invisible to the critic
  at gamma 0.99-0.995 (horizon 1/(1-gamma) steps = 1.7-3 s at 60 Hz), so nothing else rewards flying faster. Logged as `rew_vclose`.
  It is linear in `v_toward`, though, so its per-leg total does not depend on the speed at all (see "acro_v3" for the term that does).
  Start with `{"closing_speed_k": 0.02, "closing_speed_ref": 20}`; too large and it trades hits for speed (fly-bys), which `k_miss` pays for.

Tune with e.g. `--reward-json '{"miss_leg": 40.0, "near_limit_s": 8.0}'` (with `auto_scale`, the `*_leg` fields win;
setting `k_miss` / `r_near` to 0 still switches the term off). Tests: `app/test/test_acro_reward_v2.py`.

The absolute numbers in this section are the `auto_scale=False` values; by default `install_acro_reward_v2` derives
them from the per-leg totals (hit 50, crash/hover/timeout 45, near-miss 45, miss 30 at the radius edge, step 5 per
leg). See "Reward proportions".

## acro_v3 (acro_v2 with the speed and straight-line terms)
`acro_reward_v3.py`: `install_acro_reward_v3(env.unwrapped, AcroRewardV3Config(...))`, select with
`acro_rtl_train_isaac.py --reward v3`. It installs v2 and adds three parts on top of its reward, episode sums and
statistics (`rew_speed`, `rew_line`, `rew_att`, plus `train_mean_lateral_m` / `train_speed_short_frac`; the per-step
values and the two physical diagnostics also print as `spd=` / `line=` / `lat=` / `short=` in the console line).
Everything else is v2 unchanged.

**Why v2 could not make the policy fast.** Every shaping term in v1/v2 is the integral of a function of position, so it
pays for the *path* and not the *pace*. The log potentials (`closing_k`, `axis_k`, `progress_k`) telescope to a log of
the distances, and the linear closing-speed term is explicit about it:

    sum_t closing_speed_k * v_toward / closing_speed_ref  =  close_speed_leg * reference_speed / closing_speed_ref

A 26 m/s flight and a 50 m/s flight over the same path earn exactly the same `vclose`. Measured on the 1000-1500 m run:
`rew_vclose` +0.0118/step against `rew_step` -0.0037/step, i.e. doubling the cruise paid ~8 units per leg while a crash
cost 45 and the hit (50) sat ~2500 steps away (`0.995 ** 2500 ≈ 3e-6`). Flying at 26 m/s was the risk-optimal choice.

A per-step reward can only pay for speed in three ways, and v3 uses all of them: the constant living cost (`c_step`,
already in v1), a **non-linear function of speed** (below), and the terminal bonus (`r_hit` + `r_time_bonus`, which
needs `time_bonus_budget_s > 0` to be non-zero — see "Reward proportions"). There is deliberately **no `dv/dt` bonus**:
a reward for accelerating pays for oscillating, and the target-speed profile already pays for getting up to speed.

- **Speed, `r_speed`.** The target is the LOS teacher's brake-limited profile with a non-zero touchdown speed,
  `v* = clamp(sqrt(speed_end_speed^2 + 2 * speed_accel * dist), speed_end_speed, speed_target)`: fast while far,
  braking to `speed_end_speed` at the target. The term is

      -(speed_leg / N) * clamp((v* - v_toward) / speed_target, 0, 1)     per step, 0 where not active or dist <= speed_min_dist

  where `v_toward` is the velocity along the line of sight. So it charges for being slow, clamps at one leg's worth when
  flying away, and pays nothing for flying sideways: **speed and straightness in one term**. It is a *lower* bound:
  flying faster than `v*` is never punished. `speed_leg 25` costs ~12 units per leg at a 26 m/s cruise and ~2.5 at
  45 m/s, on top of `step_leg` 5. Defaults `speed_target` 50 (the airframe cap is ~52 m/s at ~70 deg tilt, full thrust;
  55 is not reachable), `speed_accel` 16 m/s², `speed_end_speed` 0.
  `speed_end_speed` matters at the *end*: with 0 the profile allows ~0 m/s from ~80 m out, so nothing charges the final
  creep and the policy is free to arrive at walking pace. Set it to the speed you want at the hit sphere (20-25 m/s):
  at 50 m/s that brakes over the last ~63 m and a 5 m/s creep costs `speed_leg * 15/50` per leg instead of ~0. It costs
  no accuracy — the miss distance is set by the straightness of the path hundreds of metres earlier.
- **Cross-track, `r_line`** (off by default). `-(line_leg / N) * clamp(lateral / line_ref, 0, 1)`, where `lateral` is the
  distance from the straight line through the drone's position on the leg's **first policy step** and the target. It
  charges a curved-but-fast approach that the speed term cannot see (a sideways detour flown at 50 m/s earns full
  `r_speed`). Captured lazily on the first policy step after a reset (cleared in a chained `_reset_idx`), so it works
  with `--handoff` and a moving runner target. Defaults `line_leg` 0 (off), `line_ref` 50 m.
  **`line_ref` is a saturation, not just a scale**: the term is linear in `lateral` up to `line_ref` metres and *flat*
  beyond it, so any offset larger than `line_ref` has no gradient and is not worth correcting. The first reward-v3
  run used `line_ref 50`, `line_leg 8`; its `rew_line` was only -0.0038/step, small next to the speed term, and the
  tuned run still averaged ~33 m of cross-track. The terminal aim was never 33 m off (v4 later measured `perp` p50
  0.49 m), so read this as a midcourse bow, not a parallel pass. Set `line_ref` above every offset you want corrected
  (150-300 m at 1000-1500 m legs) and size `line_leg` relative to the hit (a 150 m offset should cost about as much
  as one leg's pay).
- **Soft attitude wall, `r_att`** (off by default). `-(attitude_leg / N) * clamp((tilt - attitude_soft_deg) /
  (tilt_limit_deg + tilt_hard_margin_deg - attitude_soft_deg), 0, 1)`. With `tilt_limit_deg 180` the policy flew an
  eval max tilt of 100 deg (inverted) for free; with `attitude_soft_deg 85` and `tilt_limit_deg 80 + margin 45` the
  ~70 deg max-thrust cruise is free and the 100-125 deg regime is charged. `attitude_leg 0` (off) by default.

**Reading the two diagnostics.** `train_mean_lateral_m` is the mean cross-track offset in metres (independent of
`line_ref` / `line_leg`; a flight mean, not the terminal offset), and `train_speed_short_frac` is the mean shortfall as
a fraction of `speed_target` (0 = tracking the profile, 1 = standing still or flying away). The tuned reward-v3 run
(`..._v3`) ended at **33.2 m / 0.313** (best-hit checkpoint: 40.6 m / 0.292), which is what "not the optimal path, and
slow" looks like in numbers: a bowed path through the midcourse, converging only near the target, not a 33 m parallel
pass. `short` falling without `lat` means the speed term is winning by flying a longer path, so `line_leg` has to go up.

Recommended starting point for a 1000-1500 m speed run: `{"speed_target": 50, "speed_accel": 16, "speed_end_speed": 22,
"speed_leg": 50, "line_leg": 30, "line_ref": 150, "attitude_soft_deg": 85, "attitude_leg": 8, "los_leg": 25,
"step_leg": 8, "miss_leg": 30, "time_bonus_budget_s": 62.5, "r_time_bonus": 20}` with `--tilt-limit 80 --tilt-margin 45`;
watch `eval_hit_time_s` (want it falling) and keep `eval_hit` within ~0.03. A failed attempt (`step_leg + miss_leg`) must
stay below every give-up terminal (45), so raise `miss_leg` only with that in mind. If hits drop, lower `speed_leg`
before touching `line_leg`. Tests: `app/test/test_reward_v3.py`.

## acro_v4 (acro_v3 with the swept hit, per-metre cross-track and the path bonus)
`acro_reward_v4.py`: `install_acro_reward_v4(env.unwrapped, AcroRewardV4Config(...))`, select with
`acro_rtl_train_isaac.py --reward v4`. It installs v3 and adds four fixes. The first reward-v3 speed run (`..._v2`) is
the evidence for all four: `eval_hit` 0.954, `eval_hit_time_s` 38.3 s, mean speed 34.1 m/s, max tilt 74.5 deg,
`eval_min_dist_p90` 0.984 m; the tuned run (`..._v3`) reached 0.958 / 36.3 s / 36.1 m/s but still averaged 33 m of
cross-track and 0.31 short. The 0.95 hit rate came from a bowed path that converged late and grazed the *sampled*
sphere — not a straight run at 50 m/s.

**1. The hit test punished speed.** `compute_acro_reward` decided the hit from the point distance at the 60 Hz sample.
At 50 m/s one step is 0.83 m, so a 1 m sphere is a 1.2-2.4 sample window; flying faster made the hit *less* likely even
on a perfect path. `hit_swept` (a v1 config field, default False there, True in v4) tests the whole segment
`prev_err -> err` and uses the closest point to the target. It is disabled when `prev_speed < 0` (the first step after
a reset has a stale previous position) and it cannot satisfy `zone_time > 0`: a swept crossing is one step long, so
**keep `zone_time` 0 for a speed run**. The old sampled hit remains the gate for the zone timer.

**2. Cross-track was charged per STEP, not per metre.** A per-step penalty is discounted by flying faster, the exact
opposite of what a speed run needs. `line_path_leg` charges the metres flown:

    -(line_path_leg / ref_dist) * clamp(lateral_lead / line_ref, 0, 1) * |v| * dt

Summed over a leg of length `ref_dist` at `line_ref` off the line, it is exactly `line_path_leg`, at 20 or at 50 m/s.
`ref_dist` is the live leg length the rest of the reward uses (the handoff distance `h` in `--handoff`, else the start
distance). `line_leg` (v3, per step) is **forced to 0** with a warning: keeping both would pay the same detour twice
and the per-step half would still reward speeding up. `line_path_leg` is still a per-LEG total (`proportion.py`
contract), not an absolute per-step number; `line_ref` is still a saturation, so set it above any offset you want
corrected (150-300 m at 1000-1500 m legs).

**3. Cross-track had no derivative.** `line` was a P term on position, so being exactly on the line but drifting off it
cost nothing this step, and the correction at 50 m/s (there is no lift margin at ~70 deg tilt) is expensive later.
`line_lead_s > 0` scores the offset the velocity is heading for, `cross_track(rel - vel * lead_s, rel0)`: on the line
and moving 50 m/s sideways, `lead 0.5` sees a 25 m offset immediately. It is the same term, evaluated ahead; it does
not change a stationary offset. `0` = off.

**4. Nothing terminal scored the path.** `closing_k` / `progress_k` telescope to a constant, so a straight hit and a
5 % longer path paid the same. `r_path_bonus` (auto-scaled from the new `path_leg` in `proportion.py`) is paid once on
a hit:

    r_path_bonus * clamp(1 - (path_len / |rel0| - 1) / path_slack, 0, 1)

`path_len` is the metres flown since the first policy step (the `_v4_path` odometer, reset with the episode),
`|rel0|` is the straight-line distance to the target on that same step. Full bonus on the optimal line, half at
`path_slack / 2` extra path, 0 once the path is `path_slack` (default 0.10 = 10 %) longer. It is non-negative, so it
cannot make a hit worse than a failed attempt; it only separates "hit straight" from "hit after a detour".
`path_leg` 0 = off; with `auto_scale=False`, `r_path_bonus` is the absolute value.

**LOS teacher: isotropic tilt clamp.** `velocity_to_action` used `clip(roll, +-max_tilt)` and the same for pitch, i.e.
two axes each up to `max_tilt`. On a diagonal target the pitch axis saturated first, the commanded direction rotated,
and the teacher bowed out ~90 m on a 30 deg azimuth (and went out of bounds in 2.2 s at 60 m/s). It now scales the
`(roll, pitch)` vector to the cone `|roll, pitch| <= tan(max_tilt)`, so the total tilt is the cap, the direction is
preserved, and a 45 deg diagonal gets the same tilt budget as a cardinal one. The same change is in
`los_np.velocity_to_action` (`test_los_np.py` diffs the two). **Distil with `--distill-end 0`**: holding 0.02 from a
v3 checkpoint re-imposes its bowed behaviour on the student.

**Diagnostics.** `train_perp_miss_m` is the mean perpendicular distance from the target to the velocity line
(`|rel x vel| / |vel|`); `train_hit_speed` is the mean speed on the hit step; `isaac_eval` reports
`eval_perp_miss_mean/p50/p90` (the perp at the closest sample) and `eval_hit_speed`, printed as `perp=` / `hitv=`.
`rew_line` is now the per-metre term and `rew_path` the terminal bonus; both are in the plot and the console line.
A large `perp` with a large `min_dist` means a parallel fly-by; a small `perp` with a large `min_dist` means the drone
stopped short. Both must fall for the path to be straight and fast.

Recommended starting point for a 1000-1500 m run (v3's numbers plus the new levers):
`{"speed_target": 50, "speed_accel": 16, "speed_end_speed": 22, "speed_leg": 50, "line_path_leg": 30,
"line_ref": 150, "line_lead_s": 0.5, "path_leg": 30, "path_slack": 0.10, "attitude_soft_deg": 85,
"attitude_leg": 8, "los_leg": 25, "step_leg": 8, "miss_leg": 30, "time_bonus_budget_s": 62.5,
"r_time_bonus": 20}` with `--tilt-limit 80 --tilt-margin 45 --reward v4`. Watch `eval_hit` stay within ~0.03 of v3,
`eval_hit_time_s` fall toward ~30 s, `eval_perp_miss_mean` fall below ~2 m and `eval_hit_speed` rise toward 45-47 m/s
(the episode mean; a perfect 50 m/s cruise cannot read 50 there, because the mean includes the spool-up from rest).
If hits drop, lower `speed_leg` before `line_path_leg`; raising `line_path_leg` alone gives the LOS@35 failure mode
("straight but slow"), so pace must keep coming from `speed_leg` / `time_bonus_budget_s`. Tests:
`app/test/test_reward_v4.py`.

**First full run (`runs/acro_speed_s4_1000_1500_v4`, 300 M steps, 8192 envs).** Best chunk 105: `eval_hit` 0.966,
`eval_hit_time_s` 35.1 s, mean speed 37.1 m/s, max tilt 72.8 deg, min_dist p50/p90 0.840/0.980 m, perp p50/p90
0.49/0.89 m. Final chunk 142: 0.953, 34.5 s, 37.5 m/s, 75.1 deg, 0.845/0.985 m, 0.52/0.92 m. Against the tuned
reward-v3 run (0.958 / 36.3 s / 36.1 m/s) that is +0.007 hit, -1.2 s, +1.0 m/s; against the first reward-v3 run
(0.954 / 38.3 s / 34.1 m/s) it is +3.0 m/s and -3.2 s. The four v4 fixes did their job on the path (final mean lateral
33.2 -> 28.1 m, `perp` p50 0.49 m), but the speed stopped well short of `speed_target 50`. The run is **converged, not
under-trained** (actor LR at the `3e-6` floor, `kl 0.0017`, `clip_frac` 0.4 %, 5 epochs per chunk) and **not
thrust-bound** (`sat_frac_d0` 0.074; a level 38 m/s cruise is ~56 deg tilt and 0.40 thrust, 50 m/s is ~69 deg and
0.89, and 52.1 m/s is 70.5 deg and 1.00). At gamma 0.995 the whole 38->50 speed stream is only ~2.3 units of discounted
value, while 2.8-4.1 % of eval episodes already end in a tilt crash, so the policy sits at a risk/accuracy optimum. The
next experiment is the fine-tune card in `guide/05_rewards.md` (runnable command included): from `best.pt`, constant
`lr_actor 1e-4` (`--lr-min-ratio 1.0`), `speed_leg` 75, `time_bonus_budget_s` 40, no teacher/distillation (the teacher
is at 36 m/s), 25 chunks. If hits drop, centre the pass with `line_path_leg` 60-90 and `line_lead_s` 0.8; if the mean
plateaus at ~40-42 m/s, use a 42->46->50 speed-target curriculum or `step_leg` 8->10.
`eval_mean_speed` is the per-step mean over the episode, so the ramp from rest caps it: a perfect 50 m/s cruise reads
~45-47 there, and 52 m/s reads ~47-48. `train_hit_speed` (`hitv`) is the hit-step speed; `eval_hit_speed` is the
episode mean over hit episodes. Do not lower the drag to chase 55 m/s: 0.0153 is the physical lumped value and the
3 mg thrust bound gives 52.1 m/s; raise `THRUST_UP_FACTOR` to ~2.3 and retrain from the teacher / scratch (the old
checkpoint's thrust bounds no longer match) if a faster airframe is wanted.

## Retired rewards
Moved to `deprecated/reward_functions/` (see `deprecated/README.md`). Nothing outside `deprecated/` imports them.

| File | What it was | Replaced by |
|---|---|---|
| `reward_qv1.py` | Previous training reward; qv2 is a standalone copy plus the stall terms. | `angle_reward_qv2.py` |
| `phase1_rewards.py` | Phase 1.0-1.3 curriculum: single-axis approach rewards built on `rewards.RewardConfig`. | `angle_reward_qv2.py` |

## Depends on
`numpy`, `scipy`, `torch`. Isaac Lab only inside `install_reward_qv*`.

### Source Doc: `app/training/docs.md`

# training

## Purpose
Training entry points and the evaluation plumbing around them. **The current trainer is `angle_rtl_train_isaac.py`.**
`rtl-handoff.md` is its full guide: model, PPO phases, PID teacher, reward, handoff stage, how to read the logs, and run
history.

## Files

| File | What it holds |
|---|---|
| `angle_rtl_train_isaac.py` | **Main trainer.** PPO with a separate critic, PID-teacher distillation with an adaptive guard, phased unfreezing, the controller->policy handoff stage, in-Isaac eval, MLflow and plots. |
| `acro_rtl_train_isaac.py` | **Acro trainer.** DAgger-BC from a teacher (the LOS controller by default, or a frozen angle-style policy), then PPO + fading distillation with `acro_reward_v1`. Same console line as the angle trainer. |
| `distance_buckets.py` | Pure helpers for the acro trainer's `--buckets`: parse `lo-hi:weight` specs, summarise them, and size the distance-dependent time-bonus clock (`distance / speed`, clamped to the leg window). |
| `rtl-handoff.md` | Guide for the trainer above. |
| `base_training_isaac.py` | Earlier Isaac stage trainer (`train()`, PID-residual mode). The RTL trainer still imports its imitation stage, kinematics helper and JSON metric log. `train()` itself is only used by `deprecated/training/train_isaac.py`. |
| `config.py` | Shared PPO / imitation hyperparameters (`PARAMS`, imitation and entropy constants). |
| `diagnostics.py` | `diagnose_with_model` / `diagnose_with_pid`: outcome counts on fixed pairs in the numpy env. |
| `eval_matrix.py` | Target-pair builders (axis, omni lattice, random omni, uniform range) and `run_eval_matrix`. |

## Concepts
- **Step:** one policy decision. The policy runs at 60 Hz, with 4 physics substeps at 240 Hz.
- **Chunk:** `--num-steps-per-chunk` (256) steps of **every** env, followed by one PPO update. One chunk is
  `256 * num_envs` samples. Episodes don't line up with chunk boundaries.
- **`--total_timesteps`** counts samples across all envs. With 8192 envs, the default 128M gives about 61 chunks. Every
  chunk-count setting (warmup, eval cadence, decay) does **not** scale with `num_envs`.
- **Phases** (`PHASES`): `settle` (rollout only) -> `critic_warmup` (actor frozen) -> `head_only` (actor head + log_std)
  -> `full`.

## Running
See the README "Training" section for the exact commands. Every run writes `runs/<checkpoint-dir>/` (`best.pt`,
`latest_full.pt` for resume, `model_<steps>.pt` / `.onnx`, `metrics.csv`, `run_config.json`, plots) and logs to the
MLflow store `mlflow_isaac.db`.

Useful flags (all have `--help` text):

| Flag | What it does |
|---|---|
| `--handoff`, `--max-speed`, `--spawn-dist-low/high` | Handoff stage: speed buckets, and the carrot leg flown from spawn. |
| `--distance-low/high` | The policy's own range: handoff distance `h`, and the eval range when a curriculum is on. |
| `--buckets [SPEC]` | Distance curriculum (both trainers): pass alone for `100-200:0.25,500-800:0.35,1000-1500:0.40`, or give `lo-hi:weight,...`. Also switches the hit time bonus to a per-episode clock (`start_distance / 30 m/s`, `r_time_bonus` 5) and leaves the eval on `--distance-low/high`. Ignored with `--handoff`. See "Distance buckets". |
| `--obs-position-mode {full,height}` | `height` removes absolute x/y. Use it for new runs. |
| `--bc-checkpoint`, `--teacher-checkpoint` | Start weights, and the frozen actor used as the `--teacher policy` teacher. |
| `--distill-start/end/decay-chunks`, `--guard-*` | Teacher-loss schedule and the eval-driven guard that boosts it. |
| `--settle/warmup/head-chunks`, `--lr-actor/critic` | Phase lengths and learning rates. |
| `--eval-every`, `--eval-burnin`, `--pid-eval-every` | In-Isaac evaluation cadence. |
| `--handoff` (acro) + `--spawn-dist-low/high`, `--max-speed`, `--lateral-frac`, `--handoff-tilt-deg`, `--teacher-accel`, `--leg-max-elev-deg`, `--no-recenter` | Two-stage episodes, same flags and meaning as the angle trainer: a carrot-chase controller flies from the spawn point (spawn-dist from the target) to the handoff point ~ U(`--distance-low`, `--distance-high`) from the target, then the acro policy takes over with a random sideways velocity and tilt. See "Handoff mode" in the acro section. |
| `--handoff-speed` (acro) | Staggered start on the trainer's full resets: random point on the spawn->target line (0-70% of the leg), moving toward the target at U(0, X) m/s; default 1.0, 0 = from rest. Eval is never staggered. |
| `--desync-steps` (acro) | Optional window after the reset in which each env is force-reset once at a random step (data discarded). Default 0 = off. |
| `--reward {qv2,rc}`, `--reward-json` | Pick the angle reward; override any field of its config (`RewardQV2Config` / `RewardRCConfig`), from a file or inline JSON. |
| `--hit-radius`, `--hit-zone` | Hit zone radius in metres, whichever name the chosen reward uses: `rc` -> `hit_radius` (default 0.75 m), `qv2` -> `hit_threshold` (default 0.25 m). An explicit key in `--reward-json` wins. The interceptor's catch radius is separate: `rc`'s `intercept_radius` (0.25 m), JSON only. |
| `--teacher {none,policy,los,pid}`, `--teacher-checkpoint`, `--los-*`, `--teacher-bc-*`, `--scratch` | Who labels the distillation loss (`none` = no distillation, PPO alone), the frozen actor for `policy`, the LOS controller's settings, and the supervised teacher-BC stage before PPO. |
| `--weight-decay` | AdamW weight decay for every optimiser (default `config.WEIGHT_DECAY` = 1e-4). |

## Reading the training logs
Standalone copy: [`logs_guide.md`](../../logs_guide.md) (repo root). Keep the two in sync.

Each chunk writes one progress line (plus eval lines on eval chunks) to the console and one row to `metrics.csv` /
`metrics.json` / MLflow. The console is the quick view; the CSV is the same numbers, one column per key.

**The progress line** (one per chunk, `[rtl]` prefix):
```
[rtl] 12/143 full          train_hit=0.93 (base 0.71) eval=0.95 [b0/b1/b2 0.99/0.94/0.88] caught=0.000 pid=0.97
      timeout=0.02 hover=0.01 cut=0.01 hit_all=0.90 stall=0.00 agree=0.08 spd=-0.010 line=-0.004 lat=6.2m
      short=0.12 perp=1.4m path=+0.003 hitv=44.1 d_coef=0.010 kl=0.012 vloss=0.42 ev=0.71 1800 steps/s
```
- `train_hit` — hits / **finished** training episodes, a windowed average. It is optimistic when the policy stops
  finishing episodes: the few that end are the easy ones. `hit_all` — hits / (finished + `cut`), i.e. the shortened
  first episode after each reset counted as a miss. Use `hit_all` when `cut` is not ~0.
- `cut` — first episodes whose randomly shortened clock ran out; they are not in `train_hit`'s denominator.
  `timeout`, `hover`, `escape`, ... — how the finished ones ended (`oob`, `tilt`, `near_miss` are CSV columns).
- `eval` — deterministic eval hit rate (first episode per env, `tanh(mean)` action). `b0/b1/b2` — the same split by
  takeover-speed bucket (handoff runs only); read it as "can it still hit when it takes over fast?".
  `evalnoisy` (CSV only) is the same eval with training noise: a large gap means the policy relies on its noise.
- `pid` — the teacher flying alone (no policy); a policy below it is worse than its own teacher.
- `stall` — fraction of steps in the near-target window at < `diag_stall_speed`; `agree` — teacher/student action MAE
  (lower = closer to the teacher); `d_coef` — effective distillation coefficient.
- PPO health: `kl` (0.005-0.03 is healthy), `vloss` (should fall, not oscillate), `ev` (explained variance of the
  critic: close to 1 is good, negative means it is worse than predicting the mean), `steps/s`.
- **v3/v4 shaping:** `spd` = `rew_speed` per step (negative = paying the speed shortfall), `line` = `rew_line`,
  `lat` = `train_mean_lateral_m` (metres off the straight line), `short` = `train_speed_short_frac` (0 = on the target
  profile, 1 = standing still / flying away). **v4 adds** `perp` = `train_perp_miss_m` (metres from the target to the
  velocity line: how parallel the approach is), `path` = `rew_path` per step (the terminal straightness bonus), and
  `hitv` = `train_hit_speed` (mean speed on the hit step).

**Eval chunks** add two or three lines:
```
[rtl]   eval endings: hit=0.950 caught=0.000 hover=0.010 oob=0.020 tilt=0.010 timeout=0.005 near_miss=0.005 escape=0.000 unfinished=0.000
[rtl]   closest approach: perpendicular miss mean 1.40 m (p50 1.10, p90 2.70) | hit-flight mean speed 44.1 m/s
```
`eval endings` is the outcome split; `crash by bucket` splits oob+tilt by takeover speed. The closest-approach line
(v4) separates the two failure shapes: **large `perp`** = flew past on a parallel line; **small `perp` + large
`min_dist`** = stopped short. `eval_ho_*` (handoff check) is the state at takeover, before the perturbation: if its
distance/speed errors are large, the scenario is broken, not the policy.

**`metrics.csv`.** The console keys are columns directly (`train_*`, `eval_*`, `rew_*`); one row per chunk. The ones
to watch over time: `eval_hit` / `success_rate` (same number), `eval_hit_time_s` (mean time of the hits: the pace
metric), `eval_mean_speed`, `eval_min_dist_p10/p50/p90` (sampled centre distance), `eval_perp_miss_mean/p50/p90` and
`eval_hit_speed` (v4), `train_mean_lateral_m`, `train_speed_short_frac`, `train_perp_miss_m`, `train_hit_speed`,
`rew_*` (per-step contribution of each reward part) and `best_eval_hit`. `summary.png` plots hit rate, endings, tilt
and the reward parts.

**How to judge a v4 speed run, in order.** 1) `eval_hit` must stay within ~0.03 of the tuned reward-v3 run (0.958; if
it drops, the reward is charging too much: lower `speed_leg` first). 2) `eval_hit_time_s` must fall (36.3 s -> ~30 s at
1000-1500 m). 3) `lat` must fall without `short` rising, and `perp` must stay low (the reward-v3 failure was a ~33 m
mean cross-track, a bow, with `short 0.31`; v4's `perp` p50 is ~0.5 m, so the terminal aim was already good).
4) `eval_hit_speed` must rise toward 45-47 m/s (the eval mean includes the spool-up from rest) and `hitv` from ~30.
`hitv` is the hit-*step* speed, ~7 m/s below the flight mean because `speed_end_speed 22` asks for a slow pass.
If `short` falls but `lat`/`perp` do not, the speed term is being paid by flying a longer path: raise
`line_path_leg`, not `line_leg`.

**`best.pt` is speed-blind.** It is chosen by `score = eval_hit - 1e-4 * eval_hit_time_s`: a 35 s time difference is
worth only 0.0035 of hit rate. A checkpoint 0.5-2 m/s faster with 1 % fewer hits is not kept (the v4 run: final was
0.46 m/s faster than best, 1.3 % lower hit, so `best.pt` is the slower one). For a speed run, evaluate the final
`model_<steps>.pt` too (`latest_full.pt` holds the optimiser and cannot be loaded for inference), or change the score
to include speed.

## Angle vs acro: why the evals are separate
The two trainers share the observation (23 numbers, same builder, same symlog scaling), the 60 Hz policy rate (decimation 4), the hit
radius (0.25 m), the per-distance time budget (`steps_for_dist`) and the network shape (23 -> 4). Everything else that an eval
depends on differs, so an angle policy cannot be scored by the acro eval, or the other way round. Nothing complains when you try:
the dimensions match, and the result is silently meaningless.

**1. The same four numbers mean different things.**

| | angle | acro |
|---|---|---|
| Action | `[thrust_delta, tau_x, tau_y, tau_z]` torques | `[thrust_delta, p, q, r]` body rates |
| Bounds (saved in the checkpoint as `action_low/high`) | thrust -14.7..+29.4 N, torque +-1.5, +-1.5, +-0.5 N*m (older checkpoints: thrust +-14.7, torque +-0.5) | thrust -14.7..+29.4 N, rate +-6, +-6, +-3 rad/s |
| What the plant does with it | `mixer_inversion` of `[thrust, torque]` once per policy step | a rate controller runs every physics substep (240 Hz) on the live body rate, then `mixer_inversion` |
| Env / gym id | `Isaac-Base-Drone-Direct-v0` | `Isaac-Acro-Drone-Direct-v0` (`AcroDroneEnvIsaacCfg`, `drone_style="acro"`) |

Run an angle policy on the acro plant and its torque-sized outputs (+-0.5) are read as rates: 0.5 rad/s at most, so the drone barely
tilts. Run an acro policy on the angle plant and its rate-sized outputs (up to 6) are clipped to +-0.5 N*m: every output
saturates and the drone spins. Both fly, neither is the policy that was trained. The env clamps actions to **its own** bounds, so
the policy's `scale_action` and the env must agree on them.

**2. The eval is fed different things.**

| | angle `isaac_eval` | acro `isaac_eval` |
|---|---|---|
| Start | the handoff stage: a PID / carrot controller flies the spawn leg, then the policy takes over at a sampled speed, with a random sideways velocity and tilt snapped in (`install_handoff_stage`) | clean start from rest at the spawn point, or launched toward the target at `--spawn-speed-*` (that applies to the eval too) |
| Who flies | controller until `_handed_off`, then the policy | the policy from step 0 |
| Baseline | a PID run on the same envs (`use_pid=True`) | none; with a teacher it can fly the converted labels (`teacher=`) |
| Endings read from `extras["term_reasons"]` | `hit`, `hover`, `oob`, `attitude_roll`, `attitude_pitch` | `hit`, `hover`, `oob`, `attitude_tilt`, `near_miss` (acro_v2 near-miss timer; always False with v1) |
| Extra per-step data | handoff state (`_handed_off`, `_prefix_left`, `_handoff_h`) | `extras["acro_step"]` (dist, speed, tilt) |
| Attitude rule | Euler roll > 65 deg or pitch > 80 deg is a crash | quaternion tilt from vertical > limit + margin (120 + 30 deg): a flip is allowed |
| Reward / stats module | `angle_reward_qv2` | `acro_reward_v1` |
| Extra stats | per speed bucket hit/crash, handoff distance/speed/tilt error | closest approach, final distance and speed of misses, tilt, over-limit fraction |

The two evals read different keys from the env (`attitude_roll` vs `attitude_tilt`, `_handed_off` vs `acro_step`) and from the reward
that is installed on it, so the wrong combination raises a `KeyError` / `AttributeError` instead of a score. The Euler roll/pitch
rule cannot be reused on acro anyway: a deliberate flip passes 90 deg of roll and would always count as a crash.

**3. The checkpoint tells you which one it is.** `action_high[1]` is at most 1.5 for angle (0.5 in older checkpoints), 6 for
acro; the viewer splits at `record_run.ACRO_MIN_RATE_BOUND` = 3. Acro checkpoints trained before the
bounds fix (v4, v5 and their `bc_best.pt`) carry +-0.5 instead; for those, the `run_config.json` next to the checkpoint decides (only the
acro trainer writes a `tilt_limit` key). The web viewer uses the same rule to choose the plant; an acro checkpoint
shown on the angle plant cannot reproduce the trainer's score, for the reason in point 1 (before this rule, v4/v5 were misread as angle).

**4. The one place the styles are bridged** is the BC label: `AngleTeacher` turns an angle torque into a rate command
(`cmd = w + tau / (I * kp)`), which is only approximate (see the acro trainer section). That makes an angle policy a *teacher*
for an acro student. It does not make it a drone that can fly in the acro env.

**Where each one is evaluated**

| Policy | In Isaac | In the viewer (numpy plant) |
|---|---|---|
| angle | `angle_rtl_train_isaac.py` `isaac_eval` (handoff stage) | Two-phase tab |
| acro | `acro_rtl_train_isaac.py` `isaac_eval` | Acro eval tab (`record_run --acro`) |

**Not built: both styles in one Isaac sim.** Flying an angle drone and an acro drone in the same simulation needs the plant pulled out of the
env into a per-drone class (the env keeps one `_acro` flag, one set of rotor / controller state and one action-bounds pair), a second robot in the scene,
a multi-agent env (or a frozen opponent run inside the step), and per-drone observations whose target is the other drone. The
checkpoints, observation layout and 60 Hz timing would not change. Without an opponent-velocity input a policy can only chase
the other drone's current position.

## acro_rtl_train_isaac
Trainer for `Isaac-Acro-Drone-Direct-v0`. It reuses the PPO update, phases and logging of the angle trainer: the task is
"reach a target at U(distance-low, distance-high) m" (or from the `--buckets` curriculum), optionally behind the same
handoff stage (`--handoff`).

**Teacher (`--teacher none | policy | los | pid`, the angle trainer's vocabulary).** `policy` = the frozen `--teacher-checkpoint`.
The checkpoint's own action bounds pick the loader (2026-11-18): bounds equal to this env's acro rate bounds -> `AcroTeacher`, whose output
`[thrust_delta, p, q, r]` is already in this env's units, so the labels are used as-is; any other bounds (or a file that stores none) ->
`AngleTeacher`, an angle-style policy whose torques `angle_to_acro` turns into rates. This used to be two modes, `checkpoint` (angle) and
`acro` (acro): naming the wrong one converted an acro file as if it held angle torques, and the teacher flew at 0 %.
With `--teacher policy` and no `--bc-checkpoint`, the student starts as an exact copy of an acro teacher (head kept).
`los` = `LosTeacher`: the angle trainer's line-of-sight controller (`make_los_label`) produces an angle-style action
`[thrust_delta, tau_x, tau_y, tau_z]`, and `angle_to_acro` turns it into a rate command with the same first-substep torque.
`pid` = `PidAcroTeacher`: the angle trainer's per-distance PID, converted the same way; it is stateful, so it is reset at every
episode end. Its labels are not speed-faded (acro has no `--distill-fade-speed`), so use it mainly as a `--teacher-check-only`
baseline rather than a long distillation teacher. `none` (default) = no teacher at all: no `TEACHER CHECK`, no DAgger-BC, no distillation.
With the LOS teacher and no `--bc-checkpoint`, the student starts as a hover policy and runs 6 BC chunks by default.
Flags: `--los-stop-speed`, `--los-max-tilt-deg` (0 < cap <= 90 unless `--teacher-accel` is given), `--teacher-cruise-gain`,
`--teacher-accel`, `--max-speed`. `--pid-eval-every` flies the teacher alone every N chunks; that result is the `pid=` field of the
console line (with `--teacher pid` it is a real PID baseline).

**Console output.** The per-chunk lines use the angle trainer's `[rtl]` format (see `rtl-handoff.md` section 9): one progress line, plus
`eval endings` and `handoff check` lines on eval chunks. Differences: `tilt=` replaces `roll=`/`pitch=` in the endings, `caught` is always
0 (no chasers), and `pid=` is the teacher alone. Every line uses the `[rtl]` prefix, and with a teacher the start-up prints the angle
trainer's `TEACHER CHECK` (the teacher flying the policy's part), `teacher flight` and a few `trace` lines, then exits if
`--teacher-check-only` is set; the `N chunks` banner ends with the reward config. The old `episodes:` / `reward/step:` / noisy-eval prints are gone from the console; the
same numbers are still in `metrics.csv` and MLflow (`rew_*`, `train_*`, `evalnoisy_*`). On `--reward v3` / `v4` the
progress line also carries `spd=` / `line=` / `lat=` / `short=` (speed-profile cost, cross-track cost, metres off the
line, speed shortfall fraction), and on `v4` `perp=` / `path=` / `hitv=` (perpendicular miss, path bonus, hit-step speed);
see "Reading the training logs" above.

**Stages (run by hand).**
1. *Stage 1*: the LOS teacher (`--teacher los`), or `--teacher policy --teacher-checkpoint <actor .pt>`, in which case the student starts from the teacher's
   trunk (same 23 -> 4 network). DAgger-BC runs first (up to `--bc-chunks`, default 6), then the usual PPO phases with a fading distillation term.
   BC aggregates every labelled state in a buffer (`--bc-buffer`), so states the student drifts into are kept (default cap 10M pairs, 250k per chunk).
   The teacher flies a fraction of the envs (`--bc-beta-start`) that decays to 0 over `--bc-beta-chunks` (default 4); after that the
   student flies alone and BC keeps training on its own mistakes. A deterministic eval runs every `--bc-eval-every`
   chunks; the best student is kept (`bc_best.pt`) and restored before PPO, and BC ends early at `--bc-target-hit`.
2. *Later stages*, `--bc-checkpoint <previous best.pt>` and a wider `--tilt-limit`, no teacher. The critic is fresh, so the
   critic warm-up runs again. Raise `--init-std` / `--ent-coef` per stage to re-open exploration.
3. `--stop-hit 0.9` ends a stage once eval hit stays >= 0.9 for `--stop-patience` evals and prints the next command.

**Handoff mode (`--handoff`).** Without it, an episode is the whole flight from the spawn point (from rest, or launched with `--spawn-speed-*`).
With it, the acro trainer uses the angle trainer's `install_handoff_stage` unchanged, so an episode has two stages: a scripted carrot-chase
controller flies the spawn leg (`--spawn-dist-low/high` from the target) with the trapezoid speed profile down to a handoff point
~ U(`--distance-low`, `--distance-high`) from the target, at a speed sampled from the buckets 10-25 % / 25-75 % / 75-100 % of `--max-speed`;
control then passes to the policy, with a random sideways velocity (<= `--lateral-frac` of the speed) and tilt (<= `--handoff-tilt-deg`) snapped in.
`--distance-*` is the *policy's* range, not the spawn range. What is acro-specific:
- The carrot controller outputs angle-style torques. `controller_action` turns them into rate commands with `angle_to_acro` (the same
  `cmd = w + tau/(I*kp)` conversion the teacher uses, now a shared function), so the leg is flown through the real acro plant.
- `collect_rollout` and `isaac_eval` let the controller fly while `_handed_off` is False. Those steps get `pm = 0` (no policy gradient); the
  handoff snap patches the observation of the envs that just took over. The eval records the real distance, speed and tilt at the takeover
  (`eval_ho_*`), hit / crash rate per takeover-speed bucket (`eval_hit_b0..2`, `eval_crash_b0..2`, `eval_n_b0..2`, in `metrics.csv`), and counts closest approach only after it.
  Pick `--max-speed` so the scenario is winnable: the sideways velocity (<= `--lateral-frac` of the speed) is about 0.3 * h at arrival whatever the speed, and the time to correct it is h / speed, so for h = 3-5 m and lateral 0.3 the top bucket must stay near 8 m/s (at 35 m/s the 26-35 m/s bucket hit 0.25 with 71 % crashes, at 8 m/s every bucket hit about 0.9).
- The staggered start comes from the handoff stage (random time along the leg), so `install_stagger` / `--handoff-speed` are not used.
- Hit time includes the controller leg. The eval start is the clean spawn point, so it is not comparable with from-rest or launched evals.
Checked in Isaac with a 15-chunk, 256-env smoke run only (wiring, not performance): all 256 eval envs reached the takeover point (distance error
+0.02 m, takeover speed about 9 m/s) and training, eval and the summary ran to the end.

**Distance buckets (`--buckets`, 2026-11-12).** `--buckets` with no value samples each training episode's spawn distance from
`100-200:0.25, 500-800:0.35, 1000-1500:0.40` instead of U(`--distance-low`, `--distance-high`). An explicit spec overrides it
(`--buckets "200-400:0.5,800-1200:0.5"`); omitting the flag (or `--buckets none`) keeps the single uniform range. Weights are
normalised and the distance is uniform inside a range. The sampler is in the shared env
(`base_drone_env_isaac.set_target_distance_buckets`, `_reset_idx`), not in an acro subclass, because there is one Isaac env class
and both trainers use it (`drone_style` only changes the plant); the *default* lives in the acro trainer, so the angle trainer
gets no curriculum unless it opts in. `_bucket_id` records each running episode's bucket (used by the eval and available to any
reward). `--distance-low/high` stay the eval range, so every eval still measures the long-range skill.
- The per-leg reward needs no change: `proportion.resolve_proportion` computes `leg = clamp(start_distance / 55, min_leg_s,
  max_leg_s)` once per episode, so each bucket rescales its own per-step costs. Consequence: the 100-200 m bucket hits the 7.5 s
  floor, so its per-step terms are ~2.5x stronger per second of flight than the 1000-1500 m bucket. That is the per-leg contract
  working, but the short bucket is not "the same task, shorter" — judge the buckets separately, never by the aggregate alone.
- `--buckets` also turns on the distance-dependent time bonus (`proportion.time_bonus_speed = 30`, unless `--reward-json`
  sets `time_bonus_speed`; a fixed `time_bonus_budget_s` in the JSON is replaced, with a printed note): `budget =
  clamp(start_distance / 30, min_leg_s, max_leg_s) s`, so a 150 m hit is
  scored against ~7.5 s and a 1200 m hit against 40 s (the v4 fixed clock). A fixed `time_bonus_budget_s` would pay nearly the
  full bonus on every short episode and leave no pace gradient there.
- Eval runs one extra deterministic pass on the training buckets (after the normal `--distance-low/high` pass and the noisy pass)
  and logs `eval_hit_d0..d2`, `eval_crash_d0..d2`, `eval_n_d0..d2`; the console prints
  `distance buckets (training distribution): d0 hit ... crash ... (n=...)`. `eval_hit` / `success_rate` stay on the eval range.
- `run_name` carries `_bk<N>` instead of the distance pair. Ignored with `--handoff` (the handoff stage sets every episode's
  distance), with a printed note.

*Angle trainer (2026-11-19).* `--buckets` now exists there too, with the same spec parser, the same `--handoff` guard and the
same clock rule (`time_bonus_speed` 30, `r_time_bonus` 5, unless `--reward-json` sets them) — the bonus itself lives in the
angle rewards: `RewardRCConfig.r_time_bonus` / `RewardQV2Config.r_time_bonus`, paid on the hit scaled by the fraction of the
budget left. Differences: the eval is always pinned to U(`--distance-low`, `--distance-high`) (`isaac_eval` clears
`_dist_buckets` for the reset and restores it), and there is no extra per-bucket eval pass, so no `eval_hit_d0..d2` rows.

**Teacher conversion.** The angle actor outputs `[thrust_delta, tau_x, tau_y, tau_z]`; the acro action is
`[thrust_delta, p, q, r]`. The rate loop outputs `I * kp * (cmd - w)`, so `cmd = w + tau / (I * kp)` reproduces the
teacher's first-substep torque. It is approximate: the rate error shrinks over the 4 substeps, so the real torque is
somewhat lower. Labels are taken on states the student visits, and are clamped to the acro bounds (6, 6, 3 rad/s).

**Gotchas.**
- A checkpoint from the angle style carries angle action bounds in its `action_low/high` buffers; the trainer overwrites
  them with the acro env's bounds after loading. **Bug fixed:** `ActorCritic` registered the bounds with `torch.as_tensor(numpy)`,
  which shares memory, so loading a checkpoint wrote its +-0.5 into the env's `single_action_space` arrays and the overwrite then
  copied them onto themselves. Every acro run that started from a checkpoint (`--teacher-checkpoint` or `--bc-checkpoint`: v4, v5,
  their `bc_best.pt`) therefore trained and saved with rate bounds of +-0.5 rad/s instead of 6, 6, 3 (thrust was fine); the env
  still clamped at 6, so the policy simply could not command more than 0.5 rad/s, and the BC student executed labels 12x weaker than
  the teacher's. Runs from scratch (`acro_c0`) were not affected. `--bc-checkpoint` now stops with an error when the checkpoint's
  bounds differ from the env's; `--keep-ckpt-bounds` continues such a checkpoint with its own scale.
- `--init-std` is in tanh-normalised space; the maximum is `exp(--log-std-max)` = 0.135.
- **Metrics CSV lock (fixed 2026-11-09).** `RunLog.add` (shared with the angle trainer) rewrites `metrics.csv` through a `.tmp`
  file and `os.replace`. On Windows that raises `PermissionError` while another program holds the CSV open (Excel, an IDE
  viewer, the web viewer), and the run died with it. Now it retries 10 times with a growing pause, and if the file is still
  locked it prints `WARNING ... locked by another program` and skips that write; rows stay in memory and the next chunk
  writes them all. Other OS errors print a warning and the run continues. Checkpoints are saved before the log write, so a
  lock never loses a model. Close the CSV in other programs while training to keep the log complete.
- Eval is deterministic, first episode per env, with a per-distance time budget. It also reports the mean of each
  episode's maximum tilt and the fraction of episodes that exceeded the limit.
- Outputs are the same as the angle trainer (`best.pt`, `model_*.pt/.onnx`, `metrics.csv`, `run_config.json`,
  `summary.json`, `summary.png`) plus `bc_best.pt` after the BC stage (the best BC student by deterministic eval hit).
  Best checkpoint = highest eval hit, ties broken toward faster hits.
- LOS teacher smoke test (512 envs, handoff 30-50 m, max speed 20, tilt cap 60): ran end to end with no NaN; the teacher flying alone
  hit only 0.22 with braking on (`--los-stop-speed 0.5`, 78 % timeouts). Check the teacher-alone line before a long run.

Example (stage 1):
```bash
/mnt/e/Isaac/env_isaaclab/Scripts/python.exe -u app/training/acro_rtl_train_isaac.py --headless \
      --num_envs 8192 --distance-low 3 --distance-high 50 --obs-position-mode height --tilt-limit 120 \
      --teacher policy --teacher-checkpoint stable_models/handoff_v5_3_50m_18/best.pt \
      --checkpoint-dir runs/acro_s1_L120_3_50m --init-std 0.07 --warmup-chunks 8 --stop-hit 0.9
```

### Fine-tuning a checkpoint (speed runs)

`--bc-checkpoint <run>/best.pt` loads the weights and sets `bc_chunks` to 0, so there is no DAgger stage; with no
`--teacher`, the default `none` means nothing distils back toward the teacher. That is
the mode for a targeted fine-tune: one reward change, 20-30 chunks, same env. The worked example (1000-1500 m,
v4 reward, constant LR) is "The fine-tune card" in `guide/05_rewards.md`.

Three flag traps:
- `--total_timesteps` and `--num_envs` use **underscores**; `--num-steps-per-chunk` uses **dashes**.
- The LR cosine floor is `--lr-min-ratio`; `1.0` is a constant LR. `--lr-ramp-chunks 0` removes the ramp.
- `--settle-chunks` + `--warmup-chunks` (actor frozen) and `--head-chunks` (trunk frozen) are counted in chunks.
  The defaults 2 + 8 + 8 would spend 18 of a 25-chunk run with a partly frozen network.

Non-default values the speed runs rely on (parser default in brackets): `--gamma 0.995` (0.99), `--lam 1.0`
(0.95), `--ent-coef 0.001` (0.0), `--log-std-max -1.5` (-2.0), `--desync-steps 256` (0). Each changes the
algorithm, not just the reward. (`--guard-gain 1` is also in those runs, but it only scales the distillation boost,
so it is inert without a teacher.) Rebuild a command by copying the previous run's `run_config.json`, not from
memory.

### Moving target (`--runner`)

The target becomes a **runner**: a drone with the learner's physics (its own `Runner` body, a sphere of `--hit-radius` with no collision)
flown by the shared LOS maths (`app/control/los.py`) in reverse. It hovers on the target point while the handoff controller flies, and
at the handoff it is released **already moving** straight away from the drone at its cap `U(--runner-speed-min, --runner-speed)`. It
never flees below `--runner-min-alt` (default 2 m). After that `_desired_pos_w` follows the runner body, so the observation, the reward,
the teacher and the hit check all chase it.

- **Win / loss.** It counts as a hit inside `--hit-radius`, as usual. If the **runner** leaves the sphere of radius `--runner-escape-dist`
  (default 100 m) around its **own spawn point**, the episode ends as `escape` with `-r_escape`. The spawn point is the target point it
  hovered on, e.g. spawned at (0, 50, 150) with radius 100: escaped once it is 100 m from there. The drone's position does not matter.
  `r_escape` defaults to 7 = `r_crash`, so letting it escape is never cheaper than crashing. It is an eval code and a train rate
  (`train_escape_rate`, `rew_escape`).
- **Inputs.** +3, appended last: the target's velocity relative to the drone, `/ VEL_SCALE`. A 23-input checkpoint loads with these
  columns at zero weight.
- **Rewards.** acro v1 and v2 progress, closing and missed-pass terms use the target's position from the **previous** step
  (`_prev_target_w`), so they measure the true change of distance. The out-of-bounds radius becomes at least `|spawn| + escape radius + handoff distance`.
- **LOS teacher.** It brakes in the target's frame: `v_des = v_runner + profile(rel)`, capped at `--max-speed`. Without the runner
  velocity, the braking profile would settle where `sqrt(2 a d) = v_runner` and trail the runner forever.
- **Eval budget.** With a runner the per-distance budget is replaced by the full episode length; the eval ends on hit, crash, escape or
  the episode cap.

Teacher check (LOS, 256 envs, handoff 20-50 m, runner 4-8 m/s, hit radius 1 m): hit 0.58 with v2 defaults, where the rest are
`near_miss` (the 6 s timer cuts off a second pass); hit 0.69 with `near_limit_s 0`, where the rest are timeouts. A pure-flee runner
sidesteps the last metre, so the LOS teacher overshoots and has to come round again. Consider `{"near_limit_s": 0}` or a longer timer
for runner stages.

## Threats and the rc reward (angle trainer)

`--reward rc` swaps qv2 for `angle_reward_rc` (see reward_functions/docs.md). `--num-threats K` allocates K threat slots and widens
the observation to `23 + 7K`; `--active-threats` (default K) switches them on; each threat is a real drone (own body, the drone's rotor
physics) flown by the limit-LOS controller, `--threat-speed/--threat-speed-min` its speed cap, `--threat-radius` its collision sphere. Existing checkpoints load unchanged through `--bc-checkpoint`: a narrower checkpoint is
zero-padded on its first layer and the frozen acro teacher reads only `obs[:, :23]`. Eval reports a new `caught` outcome.
Example: `--reward rc --num-threats 5 --active-threats 1 --bc-checkpoint runs/<old>/best.pt`, then raise `--active-threats`.

**Threat geometry (`--threat-spawn geometry`).** Chasers are not placed around the base at the start of the episode; they appear at the
handoff relative to the drone and start chasing at once: head-on (ahead, coming at it) or tail (behind, chasing).
`--threat-geometry-weights H T` (default `1 1`) draws each chaser's geometry; `--threat-reaction-s` (1.5) makes the head-on
spawn at least that many seconds of closing time ahead (and at least 20 m) so a dodge is possible; `--threat-tail-gap LO HI` (15 40) m
behind, `--threat-jitter` (2) m off the line for head-on. `--threat-release-after` and
`--threat-spawn-min/max` are ignored. The eval prints `by geometry: head-on n=.. h=.. c=.. ... | tail .. | none ..` and logs
`eval_{n,hit,caught,att,oob,timeout,hover}_g0..2` (g0 head-on, g1 tail, g2 no chaser; the geometry is the first chaser's); the train
line and the metrics CSV use `train_{...}_{headon,tail,none}`. There is no parallel geometry: a chaser spawned beside the drone either
caught it in the first ~0.05 s or flew off across its track, so it taught nothing. Raise the chaser
speed run by run (`--threat-speed`; `--threat-speed-min` keeps part of the old speed), continuing from the previous `best.pt`.

**Threat spawn, speed and release.** `--threat-spawn uniform` (alias `sphere`, default): every episode each threat is drawn at a
random point between `--threat-spawn-min` (default 15) and `--threat-spawn-max` (alias `--threat-spread`, default 30) metres from
the base, uniform in volume. `--threat-spawn base`: all start at the base (3 m high), slot 0 on it, the others on a ring with
`--threat-buffer` (default 0.5 m) clearance between bodies so they do not spawn inside each other. Speed cap per threat from
U(`--threat-speed-min`, `--threat-speed`); without `--threat-speed-min` it is fixed. It is the only chase limit (the airframe tilt
clamp is `--los-max-tilt-deg`). A threat hovers until the policy flies AND the drone has covered a fraction U(LO, HI) of the distance
it had left at the handoff (`--threat-release-after LO HI`, default `0.33 0.99`; equal values = fixed), then chases.
`--threat-release-frac F` is the old fixed form (fraction still LEFT) and replaces it. `--threat-radius R` makes each threat body a
sphere of R metres (default: the drone's own body). The `[rtl]` progress line shows `caught=` (eval caught rate, carried between
eval chunks like `eval=`).

**Zone timer inputs.** With `--reward rc` the observation gets 2 more numbers after the threat slots, `23 + 7K + 2`: `in_zone`
(inside `hit_radius` now) and `zone_count / limit_steps_hit` (0..1, the hold clock; the hit fires at 1). Older checkpoints
still load (zero-padded at the end). `--no-timer-obs` keeps the old size. The numpy viewer (`slots_from_obs_dim`) does not
know these inputs yet, so it refuses a checkpoint trained with them.

## Method reference: angle_rtl_train_isaac.py
Every function and class of the angle trainer, in file order: what it does in plain words, then pseudocode. Formulas with
symbols are in `rtl-handoff.md` section 16; this section explains the code flow. `obs` is always the 23-dim observation,
`a` the 4-dim action `[thrust_delta, tau_x, tau_y, tau_z]`, "normalised" means mapped to [-1, 1].

### Model
**`RTLActorCritic`**: an `ActorCritic` (actor trunk `shared` + `actor_mean` head + learned `actor_log_std`) with a second,
separate critic MLP `value_net`. The inherited `critic_head` is dead weight.
```
forward(obs):
    features = relu(shared(obs))
    return actor_mean(features), effective_std(), value_net(obs)      # critic sees obs directly, not the actor features
effective_std():  exp( log_min + 0.5*(log_max-log_min)*(tanh(p)+1) )  # p = actor_log_std; std is boxed to [0.030, 0.135]
actor_state_dict(): every weight except value_net.*                   # what best.pt / model_*.pt contain
actor_params():  shared + actor_mean + actor_log_std                  # optimiser group "trunk"+"head"
critic_params(): value_net
```
Plain words: the critic is separate so that (a) value-loss gradients never reshape the actor's features and (b) the
critic can learn alone while the actor is frozen. The std box stops exploration from collapsing to zero or exploding.

**`set_initial_std(model, std)`**: sets `actor_log_std` so that `effective_std()` equals `std` (clamped into the box).
```
target = clamp(log(std), log_min+1e-3, log_max-1e-3)
p = atanh( clamp(2*(target-log_min)/(log_max-log_min) - 1, -0.999, 0.999) )     # invert the squashing
actor_log_std.fill_(p)
```
Called after imitation/BC because BC against a deterministic teacher drives std to its floor; PPO needs noise to explore.

**`log_prob_raw(model, mean, std, raw)`**: log-probability of the action actually sent to the env. The env action is
`low + (tanh(raw)+1)/2*(high-low)`, so the Gaussian density of `raw` needs the change-of-variables term.
```
logp = sum_k( -(raw-mean)^2/(2 std^2) - log std - 0.5*log(2*pi) )
logp -= sum_k( log( half_range * (1 - tanh(raw)^2) + 1e-6 ) )
```
The rollout and the update both use this function, so the PPO ratio compares like with like.

**`gaussian_entropy(std)`**: `sum_k(0.5 + 0.5*log(2*pi) + log std_k)`. Used for the optional entropy bonus (`--ent-coef`, 0 by default).

### Teachers
**`PidTeacher`**: a batched per-distance PID that labels the states the *student* is in (DAgger-style).
```
__init__:  build a TorchPIDController for all envs; stack the per-distance gain rows from best_pid_gains_per_dist.json into a table
reset(env_ids):
    for each env: pick the table row whose key distance is nearest to env._start_dist      # vectorised argmin
    write those gains into the PID; reset its integrators
label():
    read pos, vel, ang_vel, roll/pitch/yaw, target from the Isaac state
    a = pid.compute_action(...)                      # raw env-unit action
    return clamp( 2*(a-low)/(high-low) - 1, -1, 1 )  # normalised like tanh(mean)
```
It is queried every step, even when its action is not flown, so its integrators stay in step with the drone.

**`make_los_label(env, teacher, max_speed, accel, cruise_gain, stop_speed, max_tilt)`** (`--teacher los`): a scripted controller that
flies the straight line of sight. It returns a function `obs -> label in [-1, 1]` (the obs argument is ignored; the state is read from
the sim).
```
accel  = given, else 0.5*g*tan(max_tilt)           # refuses max_tilt > 90 deg: tan < 0 would make every label NaN
v_cmd  = clamp(sqrt(2*accel*dist), stop_speed .. max_speed)      # braking-limited speed; stop_speed >= max_speed = never brake
accel_cmd = cruise_gain * (unit_to_target*v_cmd - vel)           # velocity tracking on all 3 axes
thrust = hover*(1 + accel_z/g)/cos(tilt) - hover ; des_roll/pitch = clamp(accel_body/g, +-max_tilt)
torques from the SHORT-range PID attitude gains ; normalise with teacher.low/high
```

**`load_anchor(args, env, device, teacher)`**: picks the distillation label source from `--teacher` (`resolve_teacher`, which
returns the mode verbatim -- there is no `auto`): `none` -> `None` with the distill coefficient forced to 0, `pid` -> `None`
(use the PID's labels, speed-faded), `los` -> `make_los_label(...)`, `policy` -> a frozen previous actor (`--teacher-checkpoint`,
else `--bc-checkpoint`) returning `tanh(mean)`. Non-PID teachers get no speed fade (weight 1).

**Teacher check and teacher BC (in `run`).** With a non-PID teacher, `run` first flies the teacher alone through the handoff
(`isaac_eval(..., actor=anchor)`) and prints `TEACHER CHECK` (endings), `teacher flight` (speed, closest approach p10/p50/p90) and a
few `trace` lines; under 50 % hits it warns. `--teacher-check-only` stops there. Then `--teacher-bc-chunks` chunks of supervised DAgger:
the teacher flies a fraction beta of the envs (1 -> 0 over 70 % of the chunks), all policy-flown states are labelled, the buffer is
aggregated (cap 4M) and the actor regresses `tanh(mean)` onto the labels with AdamW at `--teacher-bc-lr`. A single non-finite label
makes the loss NaN and the weights NaN on the first step, so check the teacher first (see `rtl-handoff.md` section 20).

### Handoff stage
**`install_handoff_stage(u, ...)`**: monkey-patches the env so every episode starts like a real controller-to-policy
handoff. It wraps `u._reset_idx` and adds `_refresh_handoff`, `_handoff_snap_obs` and (spawn-leg mode) `_carrot_action`.
Full detail and history: `rtl-handoff.md` sections 7, 15, 19.

*Wrapped `_reset_idx(env_ids)`*
```
orig_reset(env_ids)                                     # the env's own spawn + random target
h      = U(dist_low, dist_high)                          # distance LEFT when the policy takes over
spawn  = max(U(spawn_low, spawn_high), h + 0.5)          # spawn-leg mode: PID always flies >= 0.5 m
L      = spawn - h                                       # leg length (legacy mode: U(prefix_low, prefix_high))
unit   = direction spawn -> target, elevation clamped to [-(z-0.5)/total, sin(leg_max_elev)]
if recenter: shift the spawn back so the HANDOFF POINT lands at x=y=0     # observation holds absolute x,y
target = spawn + unit*(h + L), z >= 0.5
speed  = bucket(10-25% / 25-75% / 75-100% of max_speed, probs .2/.4/.4)
spawn-leg mode:  spawn at rest + level; plan the trapezoid profile (ramp up, cruise, ramp down to `speed`)
                 with a = 0.5*g*tan(max_tilt); store vpeak, d_up, d_cruise, unit; set a fallback timer
                 staggered full reset (training only): start at a random TIME along the leg, already moving
legacy mode:     spawn already moving at `speed` + random lateral velocity + random roll/pitch; timer = L/speed
write pose + velocity into the sim; handed_off = False
```
*`_refresh_handoff()`*: after every env step, latch `_handed_off = True` for an env if the real distance to target <= its h,
or the drone has flown the whole planned leg along the line, or the fallback timer ran out. Once latched it stays latched
until the episode ends.
```
handed |= (timer <= 0)
if spawn-leg mode: handed |= (dist_to_target <= h) | (progress_along_line >= L)
```
*`_handoff_snap_obs(obs, ids)`*: at the handoff step, overwrite the real velocity (toward target at the bucket speed plus a
random sideways part) and attitude (random roll/pitch up to `--handoff-tilt-deg`), and patch the same numbers into `obs` so
the policy sees a consistent state. This is the "imperfect real handoff".
```
vel  = unit_to_target*speed + random_perpendicular*(lateral_frac*speed*U(0,1))
quat = from_euler(U(-tilt,tilt), U(-tilt,tilt), 0)
write vel, quat to sim
obs[3:6]=vel/VEL_SCALE ; obs[6:10]=quat(x,y,z,w) ; obs[10:13]=0 ; obs[21:23]=sin/cos(yaw_err)
```
*`_carrot_action(...)`* (spawn-leg mode): the scripted controller that flies the leg. A position-tracking PID would brake
near any target, so instead it tracks a *velocity profile* along the line.
```
s      = distance flown along the line (read from position)
v_cmd  = sqrt(2 a s) | vpeak | sqrt(max(vpeak^2 - 2a(s - d_up - d_cruise), v_h^2))      # ramp / cruise / ramp down, >= 0.1
gains  = nearest per-distance PID gain row for the live remaining distance (re-picked every step)
accel_xy = cruise_gain*(unit_xy*v_cmd - vel_xy)                      # velocity tracking
thrust_delta = kp_pos*z_err - kd_pos*vel_z                           # altitude hold
des_roll/pitch = clamp(accel_body / g, +-max_tilt)                   # accel -> tilt
torques = kp_att*(des - angle) - kd_att*ang_vel ; yaw torque to desired yaw
return clamp([thrust_delta, tau_x, tau_y, tau_z], action bounds)
```

### Evaluation
**`isaac_eval(env, model, teacher, steps, use_pid=False)`**: deterministic score of the real task on freshly reset envs.
Only each env's FIRST episode counts. `use_pid=True` flies the whole episode with the PID (baseline).
```
obs = env.reset(); zero episode counters; reset teacher + stall counters
budget[env] = steps_for_dist(start_dist) / 4                       # per-distance time budget in policy steps
for i in range(steps):
    a_student = scale_action(mean)                                 # no noise
    a = PID action if use_pid
        else where(env not handed off yet, carrot/PID action, a_student)       # controller flies the leg
    env.step(a); refresh handoff; at the handoff step record real distance/speed/tilt, then apply the snap
    code = hit | hover | oob | roll | pitch | timeout (first reason wins)
    outcome[env] = code the first time it is non-zero; budget exhausted -> timeout
    stop early when every env has an outcome
return fractions per outcome, per-speed-bucket hit/crash, and the "handoff check" statistics
```

### Rollout, advantages, update
**`collect_rollout(env, model, teacher, obs, num_steps, gamma, bootstrap_timeouts, ep_ret, anchor)`**: one chunk of
on-policy data.
```
for t in range(num_steps):
    mean, std, value = model(obs)
    raw = mean + std*noise ; logp = log_prob_raw(raw) ; a_student = scale_action(raw)
    pid_label = teacher.label()                                    # always queried
    teach     = anchor(obs) if anchor else pid_label               # label for the distillation loss
    if handoff stage:
        ctrl = not handed_off                                      # controller still flies this env
        a = where(ctrl, controller action, a_student) ; pm = (not ctrl)   # pm=0 -> no policy gradient on this step
    obs', r, terminated, truncated = env.step(a)
    refresh handoff; apply the handoff snap to envs that just handed off
    if bootstrap_timeouts: r += gamma*V(terminal_obs) for time-limit-only endings
    store (obs, raw, logp, r, value, done, teach, pm) ; track episode returns ; reset the teacher for ended envs
return batch (+ last_value = V(last obs)), stats
```
`done = terminated | truncated`. Timeouts are real terminals unless `--bootstrap-timeouts`.

**`compute_gae`** (in `app/guidance/train.py`): backwards sweep `delta_t = r_t + gamma*V_{t+1}*(1-d_t) - V_t`,
`A_t = delta_t + gamma*lambda*(1-d_t)*A_{t+1}`, `R_t = A_t + V_t`. `done` cuts the chain at episode ends.

**`explained_variance(pred, target)`**: `1 - Var(target-pred)/Var(target)`; NaN when the target has no variance. Computed on
the rollout's *old* values vs the returns, so it measures the critic before this update.

**`ppo_distill_update(...)`**: the learning step.
```
adv, ret = compute_gae(...) ; adv_n = normalise(adv)
flatten batch to T*N samples ; mb = n // num_minibatches
repeat `epochs` times (warmup_epochs when only the critic trains):
    shuffle ; for each minibatch:
        mean, std, v = model(obs) ; value_loss = mean((v-ret)^2)
        loss = vf_coef*value_loss                                   # only if train_critic
        if train_actor:
            ratio   = exp(log_prob_raw(raw) - logp_old)
            pg      = mean over pm==1 of -min(ratio*adv_n, clip(ratio,1-eps,1+eps)*adv_n)
            distill = mean( tw * mean_k (tanh(mean)-teach)^2 )
            loss   += pg - ent_coef*entropy + distill_coef*distill
        backward ; clip actor grads and critic grads separately to max_grad_norm ; optimiser step
    if mean KL of this epoch > 1.5*target_kl: stop early
return averaged losses, approx_kl, clip_frac, grad norms, epochs_run, explained_var, ...
```
With `train_actor=False` (critic warmup) the actor gets no gradient at all and the actor-side stats are NaN.

**`teacher_weight(obs, fade_speed, vel_scale)`**: per-sample weight `clamp(1 - speed/fade_speed, 0, 1)`, with the speed read back
from `obs[3:6]*VEL_SCALE`. A hover PID commands braking at speed, which fights "hit the target", so the teacher fades out
as the drone gets fast. Not used with an anchor (weight 1).

**`teacher_agreement(model, batch)`**: diagnostic only. Deterministic student action vs the stored teacher label on the rollout
states, in chunks of 262144 rows: mean absolute gap per action dimension (`agree_mae*`), fraction of saturated outputs
(`|tanh| > 0.98`, `sat_frac*`), and the mean absolute teacher label.

### Schedules and phases
```
phase_of(chunk): settle (chunk < settle) -> critic_warmup -> head_only -> full
apply_phase(model, phase):
    trunk.requires_grad  = (phase == full)
    head + log_std       = phase in (head_only, full)
    critic               = phase != settle
cosine_factor(progress, min_ratio) = min_ratio + (1-min_ratio)*0.5*(1+cos(pi*progress))   # LR decay for actor groups
distill_scheduled(idx, start, end, decay_chunks) = start + (end-start)*min(1, idx/decay_chunks)   # idx counts actor-trainable chunks
```

### Logging helpers
`_py(v)` converts numpy/torch scalars to plain Python for CSV/JSON. `RunLog.add(row)` keeps all rows in memory and rewrites
`metrics.csv` with the union of all keys, so a metric that exists only in some phases never breaks the file. `plot_summary`
draws the 3x2 `summary.png` (hit rate, episode endings, teacher agreement, lingering, reward components, optimisation).
`steps_str(sps)` formats steps/s.

### Setup helpers
**`load_student(args, env, device)`**: builds an `RTLActorCritic` with the checkpoint's architecture; if `--bc-checkpoint` exists,
loads the actor weights (the critic stays fresh); otherwise the student is random and an imitation stage is forced.

**`_run_imitation_stage_isaac`** (in `base_training_isaac.py`): the on-policy DAgger stage that runs before PPO when there is no
checkpoint (or `--imitation-fraction > 0`).
```
loop for `steps_per_env` steps:
    student acts deterministically ; PID labels the same states ; store (obs, pid_action)
    every `retrain_every` steps: add the block to the aggregate (older blocks down-weighted by RECENCY_DECAY^age,
                                 subsampled when over the cap) and retrain the actor by weighted BC (MSE)
```

### `run(env, args)`: the main loop
```
1  install reward_qv2 or reward_rc (+ threats) ; set obs-position mode ; clear target pairs ; set target distance range
2  load per-distance PID gains ; install handoff stage (--handoff) or constant-speed spawn
3  model = load_student ; imitation stage if needed ; set_initial_std
4  AdamW optimiser: groups trunk / head (lr_actor) and critic (lr_critic) ; PidTeacher ; anchor = load_anchor ; MLflow run ; run_config.json
5  non-PID teacher: TEACHER CHECK ; staggered full reset ; teacher.reset ; optional teacher-BC stage ; drop stats from reset/imitation
6  for chunk in range(n_chunks):
       phase = phase_of(chunk) ; apply_phase ; per-group LR = base * cosine (actor groups) * ramp-up since unfreeze
       coef_eff = min(distill_max, distill_scheduled * boost) while the actor trains, else 0
       batch = collect_rollout(...) ; tw = 1 (anchor) or teacher_weight(obs) ; agree = teacher_agreement
       if phase != settle: upd = ppo_distill_update(...)
       every eval_every chunks: isaac_eval (+ PID baseline every pid_eval_every) ; reset envs (staggered) ;
                                 burn in --eval-burnin noisy steps and discard them
       guard: untouched policy's eval sets the bar `best_ma`; at eval chunks
              eval < best_ma - margin -> boost *= gain (cap)   else best_ma = max(best_ma, eval), boost = max(1, 0.9*boost)
       abort if train hit rate (chunks with enough finished episodes) stays below --abort-hit-rate for the window
       save model_<steps>.pt/.onnx + latest_full.pt ; best.pt = highest eval hit (only while the actor trains)
       log row to CSV / JSON / MLflow ; print the console lines ; abort on non-finite losses
7  write summary.json, summary.png, legacy plots ; close MLflow
```
**`main()`** parses args, starts the Isaac app (`AppLauncher`), registers and creates `Isaac-Base-Drone-Direct-v0`, runs `run`,
prints the traceback before shutdown (Kit can hard-exit and swallow it), and closes the env.

## Method reference: acro_rtl_train_isaac.py
Every function and class of the acro trainer, in file order. It reuses from the angle trainer: `RTLActorCritic`, `RunLog`,
`apply_phase`, `phase_of`, `cosine_factor`, `distill_scheduled`, `log_prob_raw`, `ppo_distill_update`, `set_initial_std`,
`teacher_agreement`, `_py`, `steps_str` (see the section above). The reward is `acro_reward_v1.py` (see
`app/reward_functions/docs.md`). Action is `[thrust_delta, p, q, r]` (body rates in rad/s), 23-dim observation.

**`AngleTeacher(path, env, device)`**: a frozen angle-style policy used as the teacher for the acro student.
```
__init__:  infer the architecture from the checkpoint ; assert obs/action dims match the env ;
           load into a plain ActorCritic (dropout 0) ; freeze all parameters
label(obs):
    a = scale_action(mean(obs))                               # angle action: [thrust_delta, tau_x, tau_y, tau_z]
    w = current body angular velocity
    cmd = w + a[1:4] / (inertia * kp)                         # the rate loop outputs I*kp*(cmd-w), so this reproduces tau
    act = clamp([a[0], cmd], acro bounds)
    return normalise(act) in [-1, 1], act in acro units
```
Approximations: only the first physics substep's torque matches (the rate error shrinks over the 4 substeps); the rate loop
clips torque to its feasible limit and the label is clamped to the acro rate bounds, so very large teacher torques are
under-represented; the thrust delta is passed through unchanged (both styles use +-hover thrust).

**`angle_to_acro(u, a, low, high)` / `controller_action(env, u, low, high)`**: the torque -> rate conversion (shared by `AngleTeacher.label` and the handoff leg) and the
acro action the carrot controller wants right now (full batch).

**`collect_rollout(env, model, teacher, obs, num_steps, gamma, bootstrap_timeouts, ep_ret, beta=0)`**: one chunk of data. In `--handoff` mode the
controller's action replaces the policy's for envs not yet handed off (`pm = 0`), and the takeover snap is applied after the step.
```
for t in range(num_steps):
    mean, std, value = model(obs) ; raw = mean + std*noise ; logp = log_prob_raw(raw) ; a = scale_action(raw)
    pm = 1
    if teacher:
        label, a_teacher = teacher.label(obs) ; store label                       # label for every visited state
        if beta > 0: use_t = rand(N) < beta ; a = where(use_t, a_teacher, a) ; pm = (not use_t)   # DAgger mixing
    env.step(a) ; optional timeout bootstrap ; store (obs, raw, logp, r, value, done, pm) ; track returns
return batch, last obs, {ep_return_mean, teacher_step_frac}
```
`beta > 0` is used only in the BC stage; PPO chunks always run with `beta = 0`, so `pm = 1` everywhere there. If `beta` were
used in PPO, the teacher-flown steps would still enter GAE, and their rewards would leak into the neighbouring student
advantages.

**`install_stagger(u, speed)`**: wraps the env's `_reset_idx`. When `u._stagger_next` is set and the reset is a full one, every
env is moved to a random point 0-70% along the spawn->target line, moving toward the target at U(0, `--handoff-speed`) m/s.
Partial and eval resets are untouched.

**`reset_and_desync(env, model, teacher, args, ep_ret)`**: fresh reset after an eval (which resets every env). The env itself
staggers `episode_length_buf` on a full reset, so envs time out at different steps; this function keeps that stagger (an
earlier version zeroed the counter, which put every env in lock-step and made the train stats saw-tooth every eval).
It sets `u._stagger_next` around the reset: each env then begins at a random point on the spawn->target line
(0 to 70% of the way), already moving toward the target at U(0, `--handoff-speed`) m/s (default 1.0; 0 = from rest), like the
angle trainer's staggered full reset. Eval resets are never staggered. It clears the stall/away counters, optionally burns in
`--eval-burnin` noisy steps (default 0, discarded), and optionally runs a `--desync-steps` window (default 0 = off, discarded)
in which every env is force-reset once at a random step, which spreads episode *starts* further. Finally it clears the return tracker and the reward statistics. A timeout in the first, shortened episode is handled by
the reward (see `reward_functions/docs.md`, acro_v1). `isaac_eval` calls `zero_acro_clock` so it scores true first episodes.

**`DaggerBuffer(cap)`**: the "D" in DAgger.
```
add(batch, per_chunk):  pick a random per_chunk subset of this chunk's (obs, teacher label) pairs and append
                        while total > cap and more than 1 chunk: drop the oldest chunk
```
States the student reached by drifting stay in the set, so later updates cannot forget them.

**`bc_train(model, optimizer, buf, steps, minibatch)`**: supervised regression on the aggregate.
```
obs, label = concatenate all chunks
repeat `steps` times: idx = random minibatch ; loss = mean( (tanh(mean(obs[idx])) - label[idx])^2 ) ; clip grad 1.0 ; step
return (mean loss, per-dimension loss [thrust, p, q, r])
```
Only `tanh(mean)` is trained (log_std receives no gradient), so exploration noise is untouched.

**`isaac_eval(env, model, steps, tilt_limit_deg, noisy=False, teacher=None)`**: like the angle eval, without a handoff or PID baseline. With a `teacher` it flies the teacher's converted labels instead (the teacher-alone baseline printed before BC).
```
reset envs, zero counters ; budget[env] = steps_for_dist(start_dist)/4 policy steps
for i in range(steps):
    a = scale_action(mean)  (or mean + std*noise when noisy=True)
    env.step(a) ; read pre-reset values from extras["acro_step"] (dist, speed, tilt) for envs still alive
    track closest approach, last distance, mean speed, max tilt
    outcome = first of hit | hover | oob | tilt | timeout ; budget used up -> timeout
return outcome fractions, hit_time_s, tilt_max_mean_deg, over_limit_frac,
       for non-hits: mean closest approach, mean final distance, mean speed
```
`noisy=True` evaluates the policy with its training noise, to tell a policy that needs its noise from one that does not.

**`plot_summary(rows, out_path)`**: 2x2 `summary.png`: hit rates (train and eval), how episodes end, tilt statistics, reward
components per step.

**`load_student(args, env, teacher, device)`**: builds the acro student.
```
src = --bc-checkpoint if that file exists else (the teacher checkpoint if a teacher is given) else None
if src: take the architecture from it ; load the actor weights ; always overwrite action_low/high with THIS env's bounds
if src is the teacher: zero the actor head (tanh(0) = middle of every range = hover) and keep the trunk features
if no src: zero the actor head ; trunk stays random ; the student starts as a hover policy
critic is always fresh
```
A `--bc-checkpoint` path that does not exist stops the run with an error.

**`build_parser()`**: flags are grouped as: task (`--distance-*`, `--obs-position-mode`, `--spawn-speed-*`, `--episode-s`),
hit zone (`--hit-radius R` / `--hit-zone R` = `--reward-json '{"hit_threshold": R}'`, default 0.25 m, plus `--zone-time T` s inside it before the hit counts, default 0; the viewer / `record_run --acro` read it back from `run_config.json`, `--hit-radius` overrides), tilt curriculum (`--tilt-limit`, `--tilt-margin`, `--reward {v1,v2,v3,v4}` (v2 adds the rc LOS penalty, v3 the speed-profile / cross-track / attitude terms, v4 the swept hit / per-metre cross-track with lead / path bonus), `--reward-json`), weights (`--teacher-checkpoint`, `--bc-checkpoint`),
BC stage (`--bc-*`), phases, PPO, distillation + guard, abort / stage gate (`--stop-hit`), staggered start (`--handoff-speed`,
`--desync-steps`), eval and output.

**`run(env, args)`**
```
Setup
  install acro reward (tilt limit, margin, overrides) ; optional shorter episodes ; obs mode ; target distance range
  teacher = LosTeacher | AngleTeacher | None (--teacher) ; model = load_student
  bc_chunks = --bc-chunks, or 6 with a teacher and no --bc-checkpoint, else 0

Stage A: DAgger-BC (only if bc_chunks > 0)
  buf = DaggerBuffer ; set_initial_std ; AdamW on actor params
  for c in range(bc_chunks):
      beta = bc_beta_start * max(0, 1 - c/bc_beta_chunks)          # fraction of envs the TEACHER flies; decays to 0
      batch = collect_rollout(beta) ; buf.add(batch) ; loss = bc_train(buf)
      every bc_eval_every chunks: ev = isaac_eval (student alone) ; keep the best student (bc_best.pt) ;
                                  reset_and_desync
      stop early once beta == 0 and the best eval hit >= --bc-target-hit
  restore the best student's actor weights ; reset envs ; clear stats

Stage B: PPO + fading distillation (same shape as the angle loop)
  set_initial_std ; optimiser AdamW with groups trunk / head / critic
  for chunk in range(n_chunks):
      phase = settle -> critic_warmup -> head_only -> full ; per-group LR (cosine + ramp)
      coef_eff = min(distill_max, distill_scheduled * boost) while the actor trains AND a teacher exists
      batch = collect_rollout(beta=0) ; tw = 1 ; stats = pop_acro_stats ; agree = teacher_agreement
      if phase != settle: ppo_distill_update(...)
      every eval_every chunks: deterministic eval + noisy eval (+ teacher alone every pid_eval_every) ; reset_and_desync
      guard (teacher runs only): same rule as the angle trainer, driven by eval hit
      windowed success: pool the last chunks until >= --success-window finished episodes
      abort on low train hit (if enabled) ; stop the stage when eval hit >= --stop-hit for --stop-patience evals
      save model_<steps>.pt/.onnx, latest_full.pt ; best.pt = highest eval hit (ties -> faster hits)
      log row to CSV / JSON / MLflow ; [rtl] console lines (same layout as the angle trainer)
  write summary.json and summary.png
```
Stage workflow: stage 1 uses the LOS teacher (or `--teacher-checkpoint`); later stages use `--bc-checkpoint <previous best.pt>`, a wider
`--tilt-limit`, no teacher, and a re-opened `--init-std`.

**`LosTeacher(env, gains_by_dist, args)`**: builds a `PidTeacher` only for its short-range gain table and angle-bounds PID, and calls
`make_los_label` with a stand-in teacher whose `low/high` are the ANGLE bounds (the acro env's own bounds are rates). `label(obs)`
denormalises the angle label, converts it with `angle_to_acro`, and returns (normalised acro label, acro action), the same interface
as `AngleTeacher`.

**`main()`**: parses args, starts the Isaac app, creates `Isaac-Acro-Drone-Direct-v0`, runs `run`, prints the traceback before
shutdown, closes the env.

## base_training_isaac
These notes describe `train()`, the earlier stage trainer.
- **Imitation -> critic warmup -> PPO**, in one call on a pre-built env. `IMITATION_FRACTION` is 0.08; it was 0.15,
  which is 19.2M steps of pure imitation at 128M.
- **`actor_log_std` is reset after imitation.** BC's Gaussian NLL against a deterministic teacher drives std to the
  floor. Resetting only after loading the checkpoint didn't survive the on-policy imitation stage, which collapsed it
  again. `tanh(0)` puts std at the midpoint of its range, where PPO still has gradient.
- **PID-residual mode** (`residual_scale > 0`, `PidResidualEnv`): `env_action = pid + residual_scale * policy`. A policy
  that outputs about 0 *is* the PID, so PPO starts at PID performance, and drift and exploration are bounded by the
  scale. `actor_mean` is zeroed unless `residual_resume` is set, because a direct-policy head used as a correction would
  double the PID. Imitation is skipped.
- **Floors, not fractions.** `MIN_WARMUP_CHUNKS = 16` was raised from 8 after a run still collapsed post-unfreeze.
  `MIN_IMITATION_RETRAIN_ROUNDS = 8` keeps a large `num_envs` from shrinking the retrain rounds.
- **Schedules.** `training_progress_at` is 0 through warmup, then 0 -> 1 over PPO only. Previously, entropy hit its
  floor about 10 chunks into warmup and the LR had decayed 14% before unfreeze. The LR is flat through warmup and then
  cosine over the *full* warmup+PPO span: a training-only cosine ran about 45% higher LR mid-run and drifted more (mean
  grade 0.648 vs 0.731 over chunks 12-40).
- **Soft reset.** When the trailing grade drops `RESET_DEGRADE_MARGIN` below the best, the weights blend back toward the
  best checkpoint and the optimizer is reinitialised. That is followed by `RESET_WARMUP_CHUNKS` of critic-only training.
  A margin of 0.25 fired 4 resets in `base_training_isaac_3_10_v1`, each recovering only to 0.75-0.83 while pulling the
  critic back. 0.4 makes it a collapse-only safety net.
- **Promotion gate.** `SOLID_WINDOW` consecutive chunks, all at index `>= SOLID_MIN_CHUNK` (40, which counts warmup),
  must average at least `SOLID_GRADE` with none below the window minimum. The gate then writes `SOLID.json`. The index
  floor stops a checkpoint that is just the imitation policy (about 0.95 grade) from being promoted as if PPO had
  produced it.
- `N_DIAGNOSTIC_EPISODES = 30` here, because 10 was noisy enough to false-trigger the soft reset.

## config.py
- `PARAMS['dropout']` **must stay 0.** PPO's ratio and KL need old and new log-probs from the *same* deterministic
  function. With dropout on, every forward pass draws a new mask, and one run showed approx_kl of about 29 during
  critic warmup, while the actor was frozen and couldn't move at all.
- `gamma` comes from `rewards.GAMMA`, because potential-based shaping is only policy-invariant if the shaping gamma
  equals the PPO gamma.

## diagnostics / eval_matrix
- Outcome keys are the reward functions' exact reason strings (`"Hit"`). Compound reasons (`"attitude-ROLL+attitude-PITCH"`)
  are split, and each part is credited separately. `+` is also not allowed in MLflow metric names.
- `diagnose_with_pid` swaps in per-distance gains when `gains_by_dist` is given. One fixed gain set would understate
  the PID ceiling.
- `build_uniform_omni_eval_pairs` draws the distance once and only re-draws the **direction** when the target would be
  underground. Re-drawing both under-samples the far end of the range, because underground directions are more likely
  at long distances.
- The omni lattice scales each axis offset by `d / sqrt(len(axes))`, so the total distance is exactly `d`. The random
  omni builder covers skewed directions the lattice never produces.

## Depends on
`torch`, `numpy`, `mlflow`, Isaac Lab (trainers only). Internally: every other `app` package.

### Source Doc: `app/training/rtl-handoff.md`

# RTL handoff training: full guide

Covers the drone "hit the target" project as it stands: the model, PPO, the PID teacher (RTL), the reward (qv2),
the controller-to-policy handoff stage, evaluation, how to read the logs, what each run taught us, and the plan.
Numbers quoted as "default" are the script defaults at the time of writing (`app/training/angle_rtl_train_isaac.py`);
check `--help` if in doubt.

---

## 1. The big picture

**Task:** a drone must hit a target (come within **0.25 m**). The final system is **two-phase**:

1. A **controller** (PID) flies the long, boring part (most of the distance).
2. At a **handoff point** the **learned policy** (a neural net) takes over and does the last stretch:
   braking/aiming at speed and hitting. If it misses, it must **turn around and come back**.

**Why two-phase and not one network for 2 km:** a straight cruise is already solved by a controller. Training a
network over long distances is expensive (long episodes, almost no learning signal in straight flight, observation
scales tuned for tens of metres) and risks being worse at it. The policy only needs to be good at the terminal phase.
Speed is dominated by the cruise leg, so the lever for speed is a **fast cruise controller that doesn't brake early**,
plus a handoff distance chosen from physics (braking distance is about v^2 / (2a)).

**Files that matter**

| File | What it is |
|---|---|
| `app/training/angle_rtl_train_isaac.py` | the training script (PPO + PID teacher + handoff stage + Isaac eval) |
| `app/reward_functions/angle_reward_qv2.py` | the reward (qv1 + miss-and-hover penalty/termination) |
| `deprecated/reward_functions/reward_qv1.py` | the previous reward (deprecated, kept for reference) |
| `app/guidance/train.py` | `ActorCritic`, `compute_gae`, checkpoint loading |
| `app/environmental/base_drone_env_isaac.py` | the Isaac env (`_reset_idx`, observations, actions) |
| `app/control/torch_pid.py`, `app/control/two_phase.py` | batched PID (the teacher) and the two-phase deployment agent |
| `app/guidance/record_run.py` | replay tool; runs in the **numpy** `BaseDroneEnv`, NOT Isaac, old reward |

---

## 2. Vocabulary (the things that got mixed up)

- **Step:** one policy decision. The policy runs at 60 Hz; each step the sim advances 4 physics substeps (240 Hz).
- **Episode:** one run, from spawn until it ends (hit, crash, hover-termination, or timeout).
- **Chunk:** a fixed number of steps per env (default 256) across ALL envs in parallel, followed by one PPO update.
  A chunk is NOT a set of episodes: episodes do not line up with chunk boundaries and may span several chunks.
- **Env / num_envs:** thousands of drones simulated in parallel on the GPU. One chunk = steps x num_envs samples.
- **Rollout:** the data collected in one chunk (observations, actions, rewards, log-probs, values).
- **Actor / policy:** the network that picks actions. **Critic / value function:** predicts expected future reward.
- **Return:** discounted sum of future rewards. **Advantage:** how much better an action was than expected.
- **Teacher / student:** teacher = PID; student = the network.
- **Distillation:** transferring the teacher's behaviour to the student (here with an extra loss term).
- **Handoff:** the moment control passes from the controller to the policy.
- **Prefix:** the first metres of a training episode flown by the PID (the policy "observes the controller").
- **Bucket:** a speed range used to sample the spawn speed (b0, b1, b2 in the logs).

---

## 3. The model

**Observation (23 numbers):** position (symlog scaled), velocity / 10 m/s, orientation quaternion, angular velocity,
rotor speeds, vector to target (symlog), distance (symlog), sin/cos of yaw error.
Note: it contains **absolute position**. That is a future problem (see section 13).

**Action (4 numbers):** a thrust delta and 3 torques, clamped to the env limits.

**`ActorCritic` (`app/guidance/train.py`)**
- `shared`: a small MLP (default 4 layers, 64 wide, tanh) giving features.
- `actor_mean`: a linear layer on those features -> the mean of the action distribution.
- `actor_log_std`: a learned parameter -> the noise size. It is squashed between a min and a max
  (the script uses log-std in [-3.5, -2.0], i.e. std about 0.030 to 0.135).
- The raw action goes through **tanh** and is rescaled into `[action_low, action_high]`. Reasons: the output is always
  inside the allowed motor range (the policy cannot command impossible values), and the change of variables is
  accounted for in the log-probability.

**`RTLActorCritic`** adds a **separate critic network** (`value_net`, default 2 layers x 128).
- Why separate: the value loss then never changes the actor's features, and the critic can train alone while the
  actor is frozen (critic warmup). The BC checkpoint also has no critic at all.
- The inherited `critic_head` is unused.

**Mean vs std**
- During rollouts the action is `mean + std * noise` (exploration). Larger std = more exploration (and higher entropy).
- At evaluation / deployment you use the **mean** only (deterministic).
- `--init-std` is the **starting noise size**. It is NOT an entropy value. (`--ent-coef` is the separate weight on an
  entropy bonus; default 0, so nothing makes the noise grow by itself.)

**What is saved in `best.pt` / `model_*.pt`:** the actor only (shared layers, mean head, log-std). NOT the critic and NOT
the optimizer. `latest_full.pt` has everything but the loader flag `--bc-checkpoint` cannot read it.
Consequence: a new run from `best.pt` needs **critic warmup again**, with a fresh optimizer.

---

## 4. PPO in plain words

PPO = collect experience with the current policy, then improve the policy a little using that experience.

**One chunk:**
1. Run the current policy in all envs for N steps (with noise). Store everything.
2. Compute **advantages** with GAE (below).
3. Do several passes (epochs) over the data in minibatches, updating actor and critic.
4. Throw the data away and repeat with the new policy (on-policy).

**Actor loss:** make actions with positive advantage more likely, and negative ones less likely, but only within a
**clip** (`--clip-eps`). **Critic loss:** regress the value prediction toward the actual discounted return.
The critic is NOT a grader: the reward comes from the environment. It predicts expected future reward from a state,
and the advantage is "what really happened minus what the critic expected".

**Why several passes over the same data:** experience is expensive. **What stops it going too far:** the clip (and an
early stop when the measured KL gets too large). Without it the policy would move away from the one that collected the
data and the old data would stop being valid.

**GAE (`compute_gae`):** a hit comes many steps after the actions that caused it. Raw per-step rewards would only
credit the last action. GAE spreads credit backwards using `gamma` (discount) and `lambda` (bias/variance trade-off),
computed backwards in time.

**`done`:** cuts the chain at an episode boundary, so value and advantage do not leak from one episode into the next.
**Timeouts are treated as real terminals** in this script (no bootstrap), so "never hitting" has a real cost and the
timeout penalty actually matters. (`--bootstrap-timeouts` restores the usual time-limit bootstrap.)

**Advantage normalisation:** advantages are normalised per batch so the update size does not depend on the reward scale.

**Reading the PPO numbers in the log**
- `kl` / `clip_frac`: how much the policy moved in the update. Large = unstable. Early stop kicks in above the limit.
- `vloss`, `ev` (explained variance): how well the critic predicts returns. `ev` near 1 = good critic, near 0 = useless.
- `agree`: mean gap between student action and teacher action.

---

## 5. RTL: teacher-student with phases

RTL here = start from a pretrained student, keep a PID teacher as an anchor, and unfreeze the network in stages.

**Three sources of knowledge in the final policy**
1. **Start weights:** the BC/DAgger clone of the PID, or a previous run's `best.pt` (`--bc-checkpoint`).
2. **Teacher distillation during training:** every step the PID is asked what it would do in the state the student is
   in. That is a label. The actor loss gets `distill_coef * mean( weight * (tanh(mean) - teacher_action)^2 )`.
   The student always flies. The PID only really controls the drone in the **handoff prefix**.
3. **The policy's own reward-driven experience** (PPO).

**Distillation weight**
- `--distill-start` -> `--distill-end`: the coefficient decays linearly over `--distill-decay-chunks`
  (counted in chunks where the actor trains). High = follow the PID strongly. Low = mostly RL.
- Per-sample weight fades with speed (`--distill-fade-speed`, default 6 m/s): at high speed a hover PID commands
  **braking**, which fights "hit the target", so the teacher is ignored there.
- **Guard:** if the training hit rate falls a margin below its recent best, the coefficient is multiplied up (capped);
  otherwise the boost decays. Sensible when the teacher is good.
  **It can backfire when the teacher is worse than the student** (the PID gets ~0.65, the student ~0.9): it drags
  the student toward the PID's braking and parking. In the 3-30 m run the boost reached its max.

**Danger of a strong anchor for too long:** the student can't beat the teacher and inherits its flaws.

**Phases (by chunk)**

| Phase | What happens |
|---|---|
| settle | rollouts only, no updates. Measures the untouched start policy. |
| critic_warmup | actor FROZEN (still acts and collects data); only the critic learns. Needed because the critic has never been trained, and PPO with a random critic produces garbage advantages. |
| head_only | the action head and log-std train; the trunk stays frozen. |
| full | everything trains. |

Each newly unfrozen group gets a learning-rate ramp. `--warmup-chunks` (default 16) controls the critic phase. With a
good loaded actor, about 8 is enough; check that `ev` is above ~0.9.

**"Transfer"** in this setup is the initialisation (from BC or a previous best) and the teacher distillation.
It is not something that "happens every chunk": within a run, each chunk is simply continued training.

---

## 6. The reward (reward_qv2)

Per policy step:

| Term | Meaning |
|---|---|
| hit | +10, terminal, distance < 0.25 m |
| progress | `k * (log1p(prev_dist/eps) - log1p(dist/eps))`, potential difference (not gamma scaled) |
| step | small constant cost per step, so arriving sooner is better and hovering is worse than hitting |
| timeout | -3 one-off on the truncation step (a true terminal) |
| crash | -5 terminal: out of bounds, underground, NaN, roll > 65 deg, pitch > 80 deg |
| tumble | small penalty on angular velocity squared (capped) |
| tilt | soft wall in front of the roll/pitch limits |
| **hover (new)** | stalled = off-target (dist > hit radius) AND speed < 0.3 m/s. After 1 s of continuous stall: -0.05 per step. After 3 s: terminate with -5. |

**Why the hover rule exists:** the policy overshot, braked, and parked ~0.9 m from the target with zero action and
zero speed for minutes. Nothing punished it enough.

**Why a state check, not an action check:** a zero action is also a legitimate brake or hover in mid-flight.
"Slow and not on the target" is the real symptom. The counter resets as soon as the drone moves, so
**brake-and-return is free; only parking is punished.** Moving away from the target is NOT punished (the drone
must be free to turn around).

**Why progress is a potential difference:** the sum telescopes. Going back and forth between two distances gains
nothing, so there is no loop to farm. Paying "reward for being close" every step can be farmed by hovering.

Hits beat the other terms on purpose (progress available from 10 m is about 5; hit is 10). Hard terminations take
priority over a same-step hit.

Note the incentive: a parked drone (-5 plus the per-step hover cost) is worse than a crash (-5). It should never be
chosen deliberately. If it still parks, it is because it is stuck, not because it is rewarded.

---

## 7. The handoff stage (`--handoff`)

Every training episode starts the way a real handoff leaves the drone, not from rest.

- **Speed:** `frac * --max-speed` with frac drawn from buckets: 10-25% (20% of episodes), 25-75% (40%),
  75-100% (40%).
- **Velocity:** toward the target plus a random sideways component (up to `--lateral-frac` of the speed), and a random
  roll/pitch (up to `--handoff-tilt-deg`). A real handoff carried ~1.8 m/s lateral and +-20 deg tilt.
- **Distance:** the remaining distance at handoff is drawn from U(`--distance-low`, `--distance-high`). The target is
  placed that far plus the prefix length from the spawn. The PID covers a bit less than the nominal prefix (it brakes),
  so the real handoff is slightly farther than drawn.
- **Prefix:** the PID teacher flies the first 2-5 m at that speed (`--prefix-low/high`), then the policy takes over.
- **Why the prefix steps are masked from the policy gradient:** PPO compares the new and old probability of an
  action. Controller-chosen actions were not sampled from the policy, so those probabilities mean nothing. The critic
  still learns from them because it only needs states and returns.

**Deployment mismatch to remember:** in training the prefix is flown by the braking hover PID. If deployment uses a
different controller (e.g. a cruise controller), the policy sees a different handoff than it trained on. The prefix
controller should be the deployment controller.

**Speed vs distance (physics):** at high speed the policy needs room to brake. With 35 m/s and 3-10 m to go there is
under a second, so it is unwinnable (even the PID fails). Pick `--max-speed` and the handoff distance together.
Braking distance is about v^2 / (2a).

---

## 8. Evaluation

**Where:** inside Isaac only (`isaac_eval`). The old numpy `BaseDroneEnv` evaluation was removed. (The replay tool
`record_run.py` still uses the numpy env and the OLD reward: it is not a test of qv2 or the Isaac policy.)

**How:** reset ALL envs, run the deterministic policy (mean action), and score each env's FIRST episode.
- Each episode has its own **time budget from its start distance** (`steps_for_dist`: about 1 s per metre, 7.5 s floor).
  Running out of time = `timeout` (counted as a failure).
- `--eval-steps` is an optional hard cap (0 = none).
- Outcomes: hit, hover, oob, roll, pitch, timeout, unfinished. Plus hit and crash rate per speed bucket (b0/b1/b2).
- The PID baseline runs the same way every `--pid-eval-every` chunks.
- `best.pt` is the checkpoint with the highest eval hit rate (only on eval chunks).
- Eval runs every `--eval-every` chunks (default 5).

**The burn-in:** after an eval all envs are in lock-step. Without correction, the next chunk contains only fast-ending
episodes (e.g. hit 0.98 / hover 0 / hit time 3 s instead of 0.91 / 0.07 / 5 s) and produces spikes. So after each eval
the script runs `--eval-burnin` noisy steps (default 600) and discards them, plus it zeroes the episode counter.
**A full `env.reset()` randomises each env's elapsed-time counter**, which made fake early timeouts. That is fixed.

---

## 9. Reading the console line

```
[rtl] 59/61 full  train_hit=0.903 (base 0.851) eval=0.77 [b0/b1/b2 ...] pid=0.24 timeout=0.000 hover=0.028 stall=0.010 agree=0.125 d_coef=0.130 kl=0.0013 vloss=0.32 ev=0.95 183k step/s
[rtl]   eval endings: hit=0.765 hover=0.006 oob=0.022 roll=0.030 pitch=0.005 timeout=0.000 unfinished=0.172 | crash by bucket 0.04/0.03/0.09
```

| Field | Meaning |
|---|---|
| `59/61` | chunk number / total chunks |
| phase | settle / critic_warmup / head_only / full |
| `train_hit` | of the episodes that ENDED in this chunk, the share that hit. Noisy policy, training envs. Unfinished episodes are not counted. |
| `base` | average `train_hit` during critic warmup, i.e. the untouched start policy |
| `eval` | hit rate of the deterministic policy on freshly reset envs (first episode each) |
| `[b0/b1/b2]` | eval hit rate per speed bucket (slow / medium / fast) |
| `caught` | eval share caught by a chasing drone (`--reward rc` with threats; 0 otherwise), carried between eval chunks like `eval` |
| `pid` | the PID baseline in the same eval (acro trainer: the teacher flying alone) |
| `timeout`, `hover` | share of training episodes ended by timeout / hover termination |
| `stall` | share of steps spent 0.25-0.75 m from the target, nearly stopped (diagnostic) |
| `agree` | mean student-teacher action gap |
| `d_coef` | current effective distillation weight (schedule x guard boost) |
| `kl`, `vloss`, `ev` | PPO / critic health |

**Why `train_hit` and `eval` differ:** different denominators and conditions. `train_hit` ignores unfinished episodes
and uses the noisy policy. `eval` counts unfinished as non-hits (before the per-distance budget, this was ~17%).
Rule: compute "hit among finished" = hit / (1 - unfinished) to compare them. Also compare `timeout`, then
noisy vs deterministic, then how the envs were reset.

---

## 10. What each run taught us (history)

1. **Parking at 0.91 m** (first test): the policy overshot, braked, and sat there with zero action. -> added qv2's hover
   rule, and the handoff stage.
2. **35 m/s with 3-10 m** (`rtl_handoff_v1_3_10`): train hit stuck at about 0.40, out-of-bounds 45%. The smoke test
   showed crash rate by bucket 0 / ~0.6 / ~0.9 and the PID only ~0.2: the fast buckets are physically unwinnable at that
   distance. -> lower max speed (12-18 m/s) or longer handoff distance.
3. **Spikes in the graphs:** caused by the eval reset (synchronised envs), see section 8. Fixed with the burn-in.
4. **Fake timeouts after eval:** the full reset randomised the elapsed-time counter. Fixed.
5. **3-30 m run from the 3-10 m `best.pt`:** eval fell from about 0.77 to 0.67 over training and hover rose from 11% to
   20%. It was NOT reward hacking: mean return fell too. Likely causes: extrapolating from a 3-10 m policy to 3-30 m
   (hover 11% at chunk 0 already), exploration std at its floor (0.03) so a parked policy cannot learn to leave, and the
   anchor decaying. `best.pt` was effectively the starting policy. -> use wider std, a higher anchor floor, and widen the
   distance range in stages.
6. **Replay parking at 1.4 m / 3.5 m:** came from `record_run`, which has no hover termination and uses the old reward.
   The likely reasons are an out-of-distribution state (handoff slower than anything seen in training) or a gap between
   the numpy sim and Isaac. Still to be tested by replaying the same checkpoint inside Isaac.
7. **Unfinished 17% in eval:** the fixed 600-step cutoff was too short for long distances. Now per-distance budgets.

---

## 11. Common hyperparameters and what they mean

| Flag | Role |
|---|---|
| `--max-speed` | 100% of the spawn speed distribution (m/s). Must be survivable at the chosen distance. |
| `--distance-low/high` | remaining distance at handoff |
| `--init-std` | starting exploration noise (action space), clamped to the log-std range |
| `--distill-start/end/decay-chunks` | teacher anchor weight schedule |
| `--distill-fade-speed` | speed above which the teacher is ignored |
| `--warmup-chunks`, `--head-chunks`, `--settle-chunks` | phase lengths |
| `--lr-actor`, `--lr-critic` | learning rates (actor much smaller) |
| `--bc-checkpoint` | actor weights to start from (BC or a previous best) |
| `--eval-every`, `--eval-burnin`, `--eval-steps`, `--pid-eval-every` | evaluation behaviour |
| `--num_envs`, `--total_timesteps` | with more envs each chunk is bigger, so the same total gives fewer updates |

**Starting a new run from `best.pt` is fine-tuning** (warm start). Take care with: selection bias (the checkpoint that
looks best on a noisy eval is biased upward; keep a held-out test), drift (re-check the older ranges), and the fact
that restarting is only useful if eval actually improves (compare to the chunk-0 eval).

Example (start from a previous best at a harder setting):
```
python -u app/training/angle_rtl_train_isaac.py --headless --num_envs 8192 --handoff --max-speed 18 \
    --distance-low 3 --distance-high 50 --checkpoint-dir runs/<NEW_NAME> \
    --distill-start 0.25 --distill-end 0.1 --init-std 0.1 \
    --bc-checkpoint runs/<previous>/best.pt --warmup-chunks 8
```
Use a NEW checkpoint dir each time; reusing one overwrites metrics and weights.

---

## 12. Quick answers to the self-check (corrected)

1. Separate critic = its own layers, value loss never changes the actor's features; lets the critic train while the actor is frozen.
2. Mean = chosen action (used at eval); std = exploration noise size.
3. tanh keeps actions inside the motor range (and needs the log-prob correction); it is not mainly about gradient explosion.
4. `best.pt` = actor only. New run => critic warmup + fresh optimizer.
5. Actor loss: raise probability of positive-advantage actions (clipped). Critic loss: regress to the actual return.
6. Several passes reuse expensive data; the clip / KL stop keeps the policy near the one that collected it.
7. GAE spreads delayed credit back over earlier actions.
8. `done` cuts value/advantage across episode boundaries; timeouts are real terminals so never-hitting has a cost.
9. The PID labels the student's states each step (distillation); it only flies the handoff prefix.
10. Start weights + PID distillation + own RL experience.
11. A strong anchor caps the student at the teacher's level and copies its flaws.
12. Hover rule: state-based because zero action is also a valid brake.
13. Potential difference: no farmable loop.
14. Speed distribution and distance (plus lateral velocity and tilt).
15. Eval is deterministic, on freshly reset envs; train is noisy; the reset caused synchronised episodes, hence spikes.
16. Check `unfinished`/`timeout` share, then noisy vs deterministic, then the reset.

---

## 13. Plan / known gaps

- **Cruise controller + speed-gated handoff.** Replace the braking hover PID with a speed-holding controller (e.g. a
  carrot target) and hand off only when `dist <= switch_dist` AND `v_min <= speed <= v_max`. Use the same controller
  as the training prefix.
- **Low-speed bucket (0-10%, including standstill)** as a safety net. Not yet added.
- **Post-pass / overshoot starts** so the policy trains the turn-around after a miss. Not yet added.
- **Recovery metric:** of episodes that miss on the first pass, how many hit later, and how long it takes.
- **Isaac replay of a checkpoint** from a chosen handoff state, to separate "policy gap" from "numpy-sim gap".
- **Resume flag** (`--resume latest_full.pt`) to continue a run exactly (critic, optimizer, chunk counter). Not yet added.
- **Distance curriculum:** widen the range in stages (e.g. 3-10, then 3-20, then 3-30/50), each from the previous best.
- **Absolute position in the observation is a problem** for far handoffs and for a camera drone. Make the observation
  target-relative (bearing, range, own velocity and attitude) and re-centre states.
- **Camera plan:** CNN detects the target -> bearing (accurate at any range); stereo range only when close (error
  grows with distance squared); a tracker/filter fuses these with own position and velocity into a target estimate with
  an uncertainty and a "visible" flag (keeps predicting after the target leaves the view). The RL policy sees the
  estimate, not pixels. Train with noise matching the sensors (bearing noise, range noise growing with distance,
  1-3 frames of latency, dropouts).

---

## 14. Self-quiz (answer without looking)

1. What is the difference between a step, an episode, and a chunk? What is `train_hit` computed over?
2. Which parts of the model are saved in `best.pt`? What does a new run from it have to relearn?
3. What does the critic predict, and how does PPO use it?
4. What does GAE do and what does `done` do inside it?
5. Who controls the drone in a training episode, step by step? Where does the teacher's action go?
6. When is a strong teacher anchor good, and when bad?
7. Why is the hover check based on state and not on the action?
8. Why is progress a potential difference?
9. Why are prefix steps masked from the policy gradient but not from the critic?
10. Why can `train_hit` and `eval` differ even when nothing is wrong?

---

## 15. Updates after this guide was first written (2026-10-05)

These supersede the older descriptions of the handoff stage in sections 7 and 8. Full detail and numbers: `PROJECT_DEFENSE_GUIDE.md`
Part 14. Proposed next version: `alt_model.md`.

- **Spawn-leg mode** (`--spawn-dist-low/high`): the drone spawns at rest and a scripted carrot-chase controller flies a ramp -> cruise ->
  ramp-down profile along the line. The legacy short-prefix mode is used when those flags are omitted.
- **Handoff distance** `h` is drawn from the model's range (`--distance-low/high`), not from the spawn range.
- **Handoff trigger is position-based**: real distance <= h, or the whole planned leg has been flown along the line, with a generous
  fallback timer. Once handed off, an env stays handed off. (The timer-only trigger handed off 20.6 m too far on average.)
- **Ramp acceleration** `--teacher-accel` defaults to `0.5 * g * tan(max_tilt)` (~1.52 m/s^2), not 3.0 (the physical limit).
- **Leg elevation clamp** `--leg-max-elev-deg` (default 15): downward legs would end underground; steep climbs crawl.
- **Re-centring** (on by default, `--no-recenter` disables): the spawn is shifted back so the *handoff point* is at x=y=0, because the
  observation contains absolute position. Same start policy: eval 0.09 without it, 0.82 with it (150-250 m spawn).
- **Handoff perturbation** also patches the observation (velocity, quaternion, angular velocity, yaw error), not only the velocity.
- **Eval** now has per-distance time budgets (`--eval-steps` is only an optional cap), a post-eval burn-in (`--eval-burnin`), zeroes
  `episode_length_buf` after a full reset, and prints a **`handoff check`** line (real distance/speed at handoff vs the sampled h/bucket).
- **Staggered starts (final form, 2026-10-05).** In training, every *full* reset (the initial one and the one after each eval) starts each env at a
  random point of its controller leg, **uniform in time** (not in distance), already moving at the profile speed there (`u._stagger_next`). Eval does not
  stagger (it must score true first episodes from the spawn point). History: a first version staggered by *distance*; because the drone covers ground fast while
  cruising, most envs then had little time left and ended (and restarted) together, and since every eval resets all envs (every 5 chunks) the saw-tooth in
  episodes-ended-per-chunk (2465, 1878, 1097, 444, 257, then 2359 ...) came straight back. Time-uniform removes it (episodes ended per chunk stayed 32-97 across
  three evals in the smoke test).
- **Guard (changed):** it is now driven by the **eval hit rate**, not the chunk-level `train_hit`. The untouched start policy's eval (settle chunk) sets the bar
  (`best_eval_hit` in `metrics.csv`, formerly `best_train_hit_ma3`); at each eval chunk, if eval < best - `--guard-margin` the boost is multiplied (cap
  `--guard-boost-max`), otherwise it decays x0.9 and the bar rises with new bests. `--guard-min-episodes` (default 4 % of envs, min 50) only gates the baseline and the abort
  check now; chunks with no finished episode report NaN rates.
- **`--teacher-checkpoint PATH` (new):** a frozen copy of those actor weights is the distillation teacher INSTEAD of the PID (label = `tanh(mean)`, no speed fade).
  The PID is still queried each step (integrators, the legacy short prefix leg, and the PID baseline in eval). At the start `agree` is 0.000 (student = anchor).
  Scale note and a measured result: a frozen-best anchor stays close to the student (`agree` ~0.01 -> squared error ~1e-4), so its loss is tiny next to the old PID-era
  loss (`agree` ~0.3). I expected the weak weight to be "almost no constraint" and therefore too weak; **the test showed the opposite** (1024 envs, 150-250 m spawn, 23 chunks,
  start policy = anchor = `v5_3_50_18ms/best.pt`, one seed each, eval = first episodes on fresh envs, so +-1.2 points):

  | anchor weight (effective) | eval hit: start -> end | eval hover: start -> end | `agree` at the end |
  |---|---|---|---|
  | `--distill-start 0.25 --distill-end 0.1` (~0.2) | 0.787 -> **0.832** | 0.179 -> 0.130 | 0.014 |
  | `--distill-start 20 --distill-end 5` (capped by `--distill-max 5.0` to a flat 5.0) | 0.793 -> 0.764 | 0.167 -> 0.207 | 0.007 |

  The strong anchor held the student at its starting behaviour (including the start policy's ~17 % hover) and RL could not improve it; the weak one let RL fix part of it. Keep the
  weak weight for the frozen-best anchor. Caveat: one seed, 23 short chunks; confirm on the full-size run.
- **Deployment must re-centre the position too (measured 2026-10-06).** The training re-centring (handoff point at x=y=0) is part of what the policy was trained on.
  Replaying the new `best.pt` in the numpy two-phase tool with the raw absolute position gave 9 % hits (75 scenarios, 250 m spawn, switch 40 m; first thrust action saturated at ~14, 41 % roll/pitch
  crashes, 37 % parked); the same checkpoint on the same 24 scenarios with `pos' = pos - pos_handoff + (0,0,20)` gave **24/24** hits (3/24 stock). Caveats: numpy
  simulator, one seed, z0=20 untuned; 3 of 75 stock episodes were PID-leg out-of-bounds at 1-3 m target altitude (a separate problem). The structural fix is a target-relative observation (`alt_model.md` 4.2).
  - **Implemented (2026-10-06, later the same day).** The option described above had not actually landed in the code; it now has. What re-centring is: training does
    not steer the drone through x=y=0, it only *places the spawn* so that the straight controller leg reaches distance h at x=y=0. At deployment the same thing is
    done as a coordinate shift (a "mapper"): at the handoff step, `P0` = the drone's position; from then on the policy's `obs[0:3]` is `symlog(pos - offset)` with
    `offset = (P0.x, P0.y, max(0, P0.z - z0))`. So x,y read 0 at the handoff, and z is lowered to z0 **only if the handoff is higher than z0**. This differs from the
    measured formula above (`+ (0,0,20)`, i.e. always z = 20 at the handoff): a handoff at 3 m altitude would read as 20 m there, hiding the ground. Velocity,
    attitude and the vector to the target are unchanged by a shift, so nothing else in the observation is touched. The drone still flies (and is drawn) in real coordinates.
  - Where: `TwoPhaseAgent(..., recentre_z=z0)` (`app/control/two_phase.py`; ignored when the env is in `height` mode); `recentre_z` on `record_checkpoint_two_phase`,
    `trajectory_two_phase`, `evaluate_two_phase`; `python app/guidance/record_run.py CKPT --two-phase --evaluate --distance 250 --switch-dist 40 --recentre-z 20`
    (run with `PYTHONPATH=.`); the viewer option (section 17). The "rl takes over" log line shows the offset used.
  - Re-measured with this implementation: `v3_2p_..._3_50m/best.pt` (`full` mode), 250 m, switch 40 m, seed 0, **8 scenarios**: stock **2/8** hits (2 attitude, 4 timeouts),
    re-centred (z0 = 20) **8/8**.
- **Still open:** no `--resume` (critic + optimizer); no held-out set for checkpoint selection; the handoff-state pool, target-relative observation and time-to-hit reward are design only (`alt_model.md`).

---

## 16. Formula sheet

Added 2026-10-05 because several formulas were only described in words (and the distillation cap `--distill-max` was not written down anywhere).
The PPO background is also derived in `PROJECT_DEFENSE_GUIDE.md` Part 0.4; the potential-shaping proof is in 0.7.

Notation: `s` = state/observation, `a` = env action, `mu`, `sigma` = actor mean and std, `eps` = noise, `r` reward, `d` done flag, `V` critic, `g` = 9.81.

**1. Action and its probability** (`ActorCritic.scale_action`, `log_prob_raw`)
```
sigma      = exp( log_std_min + 0.5 * (log_std_max - log_std_min) * (tanh(p) + 1) )     p = learned parameter; range [-3.5, -2.0] -> sigma in [0.030, 0.135]
raw        = mu + sigma * eps ,   eps ~ N(0, 1)                                             (eval: raw = mu)
a          = low + (tanh(raw) + 1)/2 * (high - low)                                         (squash into the allowed range)
log pi(a)  = sum_k [ -(raw_k - mu_k)^2 / (2 sigma_k^2) - log sigma_k - 0.5 log(2 pi) ]
             - sum_k log( 0.5 (high_k - low_k) (1 - tanh(raw_k)^2) + 1e-6 )                (change of variables for the tanh + rescale)
entropy    = sum_k ( 0.5 + 0.5 log(2 pi) + log sigma_k )
```

**2. Advantage and return** (`compute_gae`; gamma 0.99, lambda 0.95)
```
delta_t = r_t + gamma * V(s_{t+1}) * (1 - d_t) - V(s_t)
A_t     = delta_t + gamma * lambda * (1 - d_t) * A_{t+1}          (computed backwards in time; d_t cuts the chain at an episode end)
R_t     = A_t + V(s_t)
A_hat   = (A - mean(A)) / (std(A) + 1e-8)                          (normalised per batch)
```

**3. The loss** (`ppo_distill_update`)
```
rho        = exp( log pi_new(a|s) - log pi_old(a|s) )
pg_each    = -min( rho * A_hat , clip(rho, 1-eps_c, 1+eps_c) * A_hat )                (eps_c = --clip-eps, 0.2)
L_pg       = sum( pg_each * pm ) / max(sum(pm), 1)                                    pm = 1 if the POLICY chose the action, 0 for controller-flown steps
L_v        = mean( (V(s) - R)^2 )
L_distill  = mean( tw * mean_k ( tanh(mu_k) - a_teacher_k )^2 )                      a_teacher in [-1, 1]
L          = L_pg + vf_coef * L_v - ent_coef * entropy + coef_eff * L_distill
approx KL  = mean( (rho - 1) - log rho )        explained variance = 1 - Var(R - V) / Var(R)
```
In critic warmup only `vf_coef * L_v` is used (the actor receives no gradient).

**4. Teacher label and distillation weight** (`PidTeacher.label`, `distill_scheduled`, the loop)
```
a_teacher   = clamp( 2 (a_pid - low)/(high - low) - 1 , -1, 1 )                       (PID)   or   tanh(mu_frozen)   (--teacher-checkpoint)
tw          = clamp( 1 - speed / --distill-fade-speed , 0, 1 )                         (PID teacher; speed read from the observation)   tw = 1   (anchor)
ds          = start + (end - start) * min(1, idx / decay_chunks)                       idx = number of chunks in which the actor was trainable
coef_eff    = min( --distill-max , ds * boost )     while the actor trains,  0 otherwise      <- the CAP: --distill-start 20 with the default --distill-max 5 acts as 5.0
```
**Guard** (at eval chunks only): `best` is set by the untouched start policy's eval. If `eval < best - margin`: `boost <- min(--guard-boost-max, boost * --guard-gain)`; else `best <- max(best, eval)`, `boost <- max(1, 0.9 * boost)`.

**5. Reward** (`reward_qv2`, per policy step)
```
progress = k * ( log(1 + d_prev/e) - log(1 + d/e) )         k = 2, e = 0.5 (potential difference; sums telescope)
step = -0.002 ; hit = +10 (d < 0.25) ; crash = -5 ; timeout = -3 ; tumble = -min(5e-4 |omega|^2, 0.05) ; tilt = -2 * relu(max(|roll|,|pitch|) - 0.8)^2
stalled_t = [ d > 0.25 ] and [ speed < 0.3 ] and handed_off          c_t = (c_{t-1} + 1) * stalled_t
hover     : -0.05 per step while c_t > grace (1 s) ;  terminate with -5 when c_t >= limit (3 s)
```

**6. Controller leg** (`install_handoff_stage`, `_carrot_action`; `L` = leg length = spawn_dist - h, `v_h` = bucket speed)
```
a_ramp   = 0.5 * g * tan(max_tilt) = 0.5 * 9.81 * tan(0.3) = 1.52 m/s^2                (default --teacher-accel; the physical limit is g*tan(0.3) = 3.04)
v_peak   = min( v_max , sqrt( a_ramp * L + 0.5 * v_h^2 ) )
d_up     = v_peak^2 / (2 a_ramp)         d_down = (v_peak^2 - v_h^2) / (2 a_ramp)       d_cruise = max(0, L - d_up - d_down)
t_up     = v_peak / a_ramp               t_cruise = d_cruise / v_peak                   t_down = (v_peak - v_h) / a_ramp
v_cmd(s) = sqrt(2 a_ramp s)                                  s < d_up
           v_peak                                            d_up <= s < d_up + d_cruise
           sqrt( max( v_peak^2 - 2 a_ramp (s - d_up - d_cruise) , v_h^2 ) )          after that           (s = distance flown along the line, read from the drone's position)
accel_xy = gain * ( u_xy * v_cmd - v_xy )                    (velocity tracking, gain = --teacher-cruise-gain)
fallback timer = 2.5 * (t_up + t_cruise + t_down) + 10 s
braking distance of any approach: d = v^2 / (2 a)
```
**Staggered start** (training full resets): `tau ~ U(0, t_up + t_cruise + t_down)`; then
`s0 = 0.5 a tau^2, v0 = a tau` (ramp-up), `s0 = d_up + v_peak (tau - t_up), v0 = v_peak` (cruise), `s0 = d_up + d_cruise + v_peak w - 0.5 a w^2, v0 = max(v_peak - a w, v_h)` with `w = tau - t_up - t_cruise` (ramp-down).

**7. Geometry and handoff**
```
handoff distance  h ~ U(--distance-low, --distance-high)         leg  L = spawn_dist - h ,  spawn_dist ~ U(--spawn-dist-low, --spawn-dist-high), at least h + 0.5
line direction    u = (u_xy, u_z) ,  u_z clamped to [ -(z_spawn - 0.5)/D , sin(--leg-max-elev-deg) ]   (D = h + L ; target stays above 0.5 m), then u_xy rescaled to keep |u| = 1
re-centre         x_spawn,xy = -u_xy * L      (so the handoff POINT is at x = y = 0)
handed_off  <=  [ |x_target - x| <= h ]  OR  [ (x - x_spawn) . u >= L ]  OR  [ timer <= 0 ]        (latched until the episode ends)
speed bucket      speed = frac * v_max ;  frac ~ U(0.10, 0.25) w.p. 0.2 ; U(0.25, 0.75) w.p. 0.4 ; U(0.75, 1.0) w.p. 0.4
handoff error     d_actual - h   and   speed_actual - bucket speed   (both logged in `handoff check`, before the random perturbation)
```

**8. Evaluation**
```
episode budget (physics steps at 240 Hz) = max(1800, floor(750 * d_start / 3)) ;  policy steps = that / 4      (steps_for_dist; ~1 s per metre, 7.5 s floor)
hit among finished = hit / (1 - unfinished)            e.g. 0.765 / (1 - 0.172) = 0.924
teacher normalisation of the PID action, observation scale VEL_SCALE = 10 m/s (obs[3:6] = velocity / 10)
```

---

## 17. The web viewer (2026-10-06)

`uv run uvicorn app.guidance.serve_run:app --port 8000` -> http://localhost:8000. The page is the small React app in `app/guidance/web/` (plain `.js` files, no build; they are read on every request).
- **Tabs:** *Two-phase* (default), *Single policy*, *Rank checkpoints*.
- **Two-phase tab:** pick any checkpoint the server lists (`best.pt` files first, `latest_full.pt` hidden) or upload one; target distance, switch distance, cruise / handoff
  speed, test runs, seed; presets; and the **"Re-centre the position input at the handoff"** option (`recentre_z`, altitude cap default 20 m) described in section 15.
  Picking a checkpoint from an `angle_rtl_train_isaac.py` run reads its `run_config.json` (`GET /api/checkpoint_info`) and shows the trained range, max speed, spawn leg and
  **position input mode**. The re-centre box sets itself: **on** for a `full`-mode run that used a spawn leg with re-centring (`recenter` true, the default), **off** for a run
  that did not re-centre, **disabled** for a `height`-mode run (nothing to re-centre). An uploaded `.pt` has no `run_config.json`, so the box is left as you set it.
- **"Run & play in 3D"** (replaced the mp4 player, 2026-10-06): runs one episode and plays it back in a three.js scene in the page (three.js 0.160 from cdn.jsdelivr.net,
  so the page needs internet access). The scene is z-up, the same frame as the simulator, and uses real world coordinates (re-centring only changes what the policy is fed).
  - **Camera:** drag = orbit, right-drag = pan, wheel = zoom toward the cursor. Modes: *Orbit* (free), *Follow* (the camera keeps its offset and travels with the drone),
    *Chase* (behind the drone along its velocity). One-shot views: *Fit*, *Top*, *Side*.
  - **Playback:** play/pause, step one frame back/forward, jump to start/end, loop, speed 0.1x-64x (defaults to whatever makes the replay ~30 s), a timeline slider, and a
    distance (log scale) + speed chart under the scene that you can click or drag to seek; the policy-phase part of the chart is shaded and "RL takes over" is marked.
  - **Keys:** Space play/pause, Left/Right step (Shift = 10 frames), Home/End, F follow, C chase, R fit, + / - speed. Double-click the scene = play/pause.
  - **Scene:** the drone model uses the simulator's real orientation (white nose = body +x), blue during the controller leg and orange once the policy flies; the trail is
    coloured the same way (plus an optional faint full path); velocity arrow, optional dashed line to the target, a drop line + shadow to the ground; the target is drawn at its
    true hit radius plus a wireframe marker that keeps a constant on-screen size so it can be found from far away; the faint green sphere is the switch distance; the grey
    marker is the start. The drone and markers are scaled up with camera distance so they stay visible when zoomed out.
  - **HUD:** phase (PID / RL policy), sim time, simulator step, distance, speed, and the outcome once the end is reached. Details and the timestamped log are under the player.
- **Batch:** "Run test batch (no video)" is unchanged: hit / roll-pitch crash / out-of-bounds / timeout cards (and how many timeouts were parked < 1 m), a per-scenario
  table, the summary text with a copy button, and the timestamped log.
- **Single policy / Rank tabs:** unchanged (the single-policy tab still renders an mp4).
- **API:**
  - `/api/two_phase/trajectory` (new): same form fields as `/api/two_phase/record`, no mp4/png. Returns the episode stats plus `track`: per-frame `pos`, `quat` (x,y,z,w),
    `phase` (0 controller / 1 policy), `dist`, `speed`, the simulator `steps` each frame came from, and the frame `dt`. Downsampled to <= 3000 frames (first and last step
    always kept); a 60 m episode is ~0.3 MB of JSON and ~2 s. Built from `run_episode_two_phase(..., track=True)` via `trajectory_two_phase` in `record_run.py`.
  - `/api/two_phase/record`, `/api/two_phase/trajectory` and `/api/two_phase/evaluate` take either an uploaded `file` or a listed `checkpoint` path (any other path is
    rejected) plus an optional `recentre_z`; record and trajectory return `recentre_z` and `position_mode`.
  - `/api/checkpoint_info` also returns `obs_position_mode` and `recentred` (spawn-leg run with `recenter` on).
- **Python changes need a server restart** (uvicorn is not started with `--reload`); the HTML is re-read on every request.
- **Not yet:** the viewer replays the *numpy* simulator, not Isaac. Recording the real Isaac eval (`isaac_eval`) and playing it here is planned, not built.

---

## 18. Observation position mode `height` (option C, 2026-10-06)

`--obs-position-mode height` (default `full` = the original). It changes only `obs[0:3]` (same 23-dim layout, so `full`-mode checkpoints still load):

| mode | `obs[0:3]` | consequence |
|---|---|---|
| `full` | `symlog(x, y, z)` of the absolute position | the policy can see where in the world it is; a handoff 200 m from the origin is out of range (needs `recentre_z` at deployment) |
| `height` | `(0, 0, symlog(clip(z, 0, 30 m)))` | no absolute horizontal position at all, altitude clipped at 30 m ("30 m up" = "200 m up"); nothing to re-centre anywhere |

Where it is implemented: `build_observation(..., position_mode)` / `BaseDroneEnv(position_mode=)` (numpy), `BaseDroneEnvIsaac.set_obs_position_mode()` (Isaac), recorded in `run_config.json` as
`obs_position_mode`; `record_run.py` reads it from the `run_config.json` next to a checkpoint (`_position_mode_for`) and builds the numpy env in the same mode. `TwoPhaseAgent.recentre_z` is ignored in
`height` mode, and the viewer shows the mode and does not turn on re-centring for such a checkpoint.

**Measured (1024 envs, 150-250 m spawn, start = `rtl_handoff_v2_2p_150_250_3_50m/best.pt`, which was trained in `full` mode; chunk-0 Isaac eval, ~+-1 point):**

| observation | eval hit | eval hover |
|---|---|---|
| `full` (as trained) | 0.875 (best checkpoint) / 0.80-0.85 typical | 0.11-0.16 |
| `height`, no training at all | **0.935** | **0.036** |

**Numpy replay parity** (same 24 scenarios as the re-centring test, 250 m / switch 40 m, seed 0, same checkpoint, no `recentre_z`): `height` mode **24/24 hits** (stock `full` replay: 3/24; `full` + `recentre_z=20`: 24/24).
A short run after that (10 chunks, `--obs-position-mode height`, frozen-best anchor 0.25 -> 0.1) held eval at 0.89-0.93 (too short to conclude more).
So removing the absolute x/y inputs did not hurt the existing policy, it helped. Retrain command: add `--obs-position-mode height`; a `full`-mode `best.pt` is a valid `--bc-checkpoint` / `--teacher-checkpoint`.
Caveat on the anchor: it is fed the same `height` observation as the student, so it anchors to the start policy *as it behaves in that mode*.

---

## 19. Implementation notes (moved from code comments, 2026-10-06)

Details of `install_handoff_stage` / `collect_rollout` / the main loop in `angle_rtl_train_isaac.py` that used to live in comments.

**Handoff trigger.** Control passes to the policy as soon as the drone's **real** distance to the target is `<= h`, where
`h ~ U(dist_low, dist_high)`. That is the policy's own range, not the spawn range, so a BC checkpoint trained on that
range stays in-distribution regardless of how far the drone spawned. There is a second trigger, for when the drone flew
the whole planned leg along the line without entering the `h` sphere (small `h` plus cross-track error). `_prefix_left`
is only a fallback timer, so a drone that can't keep up isn't flown forever. Once handed off, an env stays handed off
until its episode ends; an overshoot does not give control back to the controller. Controller steps have `pm == 0` and
are excluded from the policy gradient.

**Legacy mode (no `--spawn-dist-*`).** A short prefix leg `U(prefix_low, prefix_high)`. The drone spawns already moving
at the bucket speed with a random tilt, the position-tracking PID flies the whole leg, and there is no velocity snap.

**Carrot leg (spawn-leg mode).**
- The drone spawns at rest and level. The real position-tracking PID brakes hard near *any* target, so over a long leg
  its speed overshoots and then collapses well before `h`. Instead, the carrot controller tracks a velocity profile
  along the straight spawn->target line: `accel = cruise_gain * (v_cmd(s) - vel)`, where `s` is read back from the
  drone's own position. The hover PID's `kd_pos` would fight a sustained cruise. Altitude is a position hold on the
  target z.
- **Ramp acceleration** is planned at half the tilt limit, `0.5 * g * tan(max_tilt)`. The old 3.0 m/s^2 sat right at
  the limit: the drone fell behind the profile, and the timer-based handoff fired 20-60 m too far out at a much lower
  speed than planned.
- **Gains are re-picked every step** from the live remaining distance (nearest key in `best_pid_gains_per_dist.json`).
  A fixed close-range gain set fed a long pursuit error overdrove the attitude loop into roll crashes, worse at higher
  speed.
- **Leg elevation is clamped** to `[-(spawn_z - 0.5) / L, +leg_max_elev_deg]`. A long leg aimed downward used to end
  underground. The floor clamp then moved the target off the planned line, and the drone flew into the ground. Steep
  climbs crawl, because altitude is only a position hold.
- **Re-centring (full mode).** The spawn is shifted back along the line so the handoff **point** lands at x = y = 0.
  Without this, a 150-250 m leg hands off 100-250 m from the origin, which is outside anything the policy saw: eval hit
  0.56 with a 50-80 m spawn vs 0.09 with 150-250 m. Not needed in `height` mode.
- **Fallback timer** comes from the ramp, cruise and ramp times, not `prefix_m / (handoff_speed * dt)`. Most of the leg
  is flown near `vpeak`, so that formula overestimated low-speed buckets and left the carrot frozen at the handoff point.
- **Handoff snap.** Tracking lags a little, so at the handoff step velocity and attitude are forced to the sampled
  bucket speed (direction to target plus a random lateral component and tilt: the "imperfect real handoff"). Position
  is untouched. The next observation is patched in place: velocity, quaternion, angular velocity (zeroed), yaw-error
  terms. `record_run`'s two-phase agent does the same snap.

**Staggered start.** On full resets in training only, each env starts at a random point of its leg, **uniform in time**,
already moving at the profile speed. Without this, a ~23 s leg spans about 5 chunks and episodes end in waves: chunks
with no finished episode (shown as `train_hit = 0.000`) alternate with chunks where nearly all finish. That fooled the
guard into boosting the PID anchor to its cap, and starved PPO of policy-phase data in 4 chunks out of 5. A
distance-uniform start brought the waves back, because the drone covers ground fast while cruising. Eval never
staggers.

**Eval burn-in.** An eval resets every env, which puts them in lock-step again. The next chunk would then contain only
fast-ending episodes (hit 0.98 / hover 0 / hit time 3 s, against a true 0.91 / 0.07 / 5 s): the spikes after each eval.
`--eval-burnin` runs the noisy policy with the data discarded until the episodes are desynchronised.

**Guard inputs.** Chunks with fewer than `--guard-min-episodes` finished episodes are ignored. The teacher guard is
driven by the **eval** hit rate (deterministic, fresh envs, first episodes, so unbiased), never by the chunk-level
`train_hit`, and is judged only at eval chunks.

**Eval.** Per-episode time budget from the start distance (`steps_for_dist`). Only each env's first episode counts, so
fast-ending episodes aren't over-counted. `use_pid=True` flies the whole episode with the PID as the baseline. The env
must be reset again before training continues.

**Shutdown.** The traceback is printed before `SimulationApp.close()`, because Kit can hard-exit during shutdown and
swallow it.

---

## 20. Updates (2026-10-24)

These supersede older statements in sections 5, 6 and 9 where they differ.

- **Teacher is no longer always the PID.** `--teacher {none,policy,los,pid}`. `los` is a scripted line-of-sight controller
  (`make_los_label`): fly straight at the target at `min(max_speed, sqrt(2 * accel * dist))`, braking down to `--los-stop-speed`.
  `none` (default) = no distillation at all. The PID still flies the handoff leg and the `pid=` baseline.
- **Teacher check first.** With a non-PID teacher, the run flies the teacher alone through the handoff and prints `TEACHER CHECK`
  before any training. Under 50 % hits it warns: distilling from a teacher that cannot hit cannot work.
- **Teacher BC** (`--teacher-bc-chunks`, `--scratch`): supervised DAgger onto the teacher before PPO, which is much faster than
  the KL-limited pull inside PPO when the student starts random.
- **Reward rc** (`--reward rc`, `angle_reward_rc.py`) is what the recent runs use: log-potential closing plus per-axis progress,
  a line-of-sight penalty, a zone hold for the hit, a post-hit window, chasing drones (`--num-threats`), and the `caught` outcome.
- **Optimiser.** Every optimiser is AdamW with `--weight-decay` (default 1e-4), including the teacher-BC loop.
- **NaN incident (`angle_los_fixed_v5_15_50`).** The run used `--los-max-tilt-deg 180`. The braking accel is `0.5 * g * tan(cap)`,
  and `tan(180 deg)` is about -1.2e-16, so `sqrt(2 * accel * dist)` was NaN and every teacher label was NaN. The first teacher-BC
  step then turned the shared layers into NaN, and every checkpoint of the run (from 2M steps on) was NaN. The viewer showed it as
  "Found zero norm quaternions" (the NaN action broke the orientation update). `make_los_label` now refuses a cap above 90 deg
  unless `--teacher-accel` is given. At exactly 90 deg `tan` is huge but finite, so the teacher simply never brakes.
- **Acro trainer** uses the same teacher (`LosTeacher`, labels converted to body rates) and the same console line; see
  `docs.md` "acro_rtl_train_isaac".

### Source Doc: `app/workflow/docs.md`

# Workflow (GitHub Actions)

`.github/workflows/main.yml` runs the training on the self-hosted Windows/WSL runner. The Python side is split in three:

| File | What it does |
|---|---|
| `profiles.py` | One entry per drone style: `script` (trainer), `params` (its CLI flags), `checkpoint_dir` (the run folder). Add a mode by adding an entry. |
| `workflow.py` | Builds and runs the profile's command with the runner's Isaac python. `--profile acro\|angle`, `--set flag=value` for one-off changes, `--command "..."` to run a whole pasted command, `--dry-run`, `--print-run-dir`, `--list`. |
| `collect_results.py` | Copies `BEST/best`, `metrics.csv`, `run_config.json`, `summary.*` and the newest `.pt`/`.onnx` out of the run folder into the CI workspace (uploaded as an artifact). Same `--profile`, or `--run-dir`. |

```bash
python3 app/workflow/workflow.py --list
python3 app/workflow/workflow.py --profile acro --dry-run
python3 app/workflow/workflow.py --profile angle --set num_envs=4096 --set total_timesteps=10000000
python3 app/workflow/workflow.py --profile angle --command "-u app/training/angle_rtl_train_isaac.py --headless --num_envs 8192 ..."
python3 app/workflow/collect_results.py --profile angle
```

From the GitHub CLI, the whole command is one `command` input:

```bash
gh workflow run main.yml -f profile=angle \
  -f command="-u app/training/angle_rtl_train_isaac.py --headless --num_envs 8192 --checkpoint-dir runs/my_run ..."
```

- `--command` runs a trainer command pasted as one string instead of the profile's `params`. The interpreter at the
  front is optional: `-u app/training/...` gets `$ISAAC_PYTHON` prepended, a full `/mnt/e/.../python.exe -u ...` is used
  as pasted, and `uv run app/training/...` works too. Backslash-newline continuations and a leading `cd ... &&` are
  tolerated. `--set` cannot be combined with `--command` (edit the pasted command instead).
- In CI the `command` input is passed to `workflow.py --command`. The collect step runs `--print-run-dir`, which reads
  the command's `--checkpoint-dir` (or falls back to the profile's dir), so the artifact comes from the folder the run
  actually wrote.
- `workflow.py` and `collect_results.py` read the run folder from the **same profile** when no command is given, so they
  cannot drift.
- The `angle` profile is only a fallback (its run dir, `--from-rest`, `--headless`); the real flags are the pasted
  command's. Edit a profile in `profiles.py`, or override one value with `--set` when running without `--command`; the
  printed command shows the full settings.
- Values are typed: `dict` becomes a JSON flag (`--reward-json`), a `list`/tuple spreads over one token per item
  (`--threat-geometry-weights 1.0 0.0`), `True` is a bare flag, `False`/`None` is dropped (set a flag with `--set`).
- Runner paths are env-overridable: `ISAAC_PYTHON` (default `/mnt/e/Isaac/env_isaaclab/Scripts/python.exe`) and
  `WIN_PROJECT` (default the Windows project folder).
- The CI picks the profile from the `workflow_dispatch` input (`profile`, defaulting to `acro` on push) and the optional
  `command` input; pushes only trigger the job when the head commit message contains `[train-drone]`.
- `stable_models/` and `runs/` are **not** synced to the runner: the warm-start checkpoints a profile names must already
  exist in the runner's project folder.

---

## Layer Catalog: RL Environments & Rewards (`layer:rl-environments-rewards`)

Gymnasium and vectorized Isaac Lab quadrotor RL environments, adversarial threat/runner agents, perception stubs, and angle/acro reward shaping.

### Feature Containers

- **Quadrotor RL Environments**: `__init__.py`, `base_drone_env.py`, `base_drone_env_isaac.py`, `subproc_vec_base_drone_env.py`, `enviorment.py`, `perception.py`, `threats.py`, `docs.md` (app/environmental/docs.md)
- **Acro Mode Rewards**: `acro_reward_v1.py`, `acro_reward_v2.py`, `acro_reward_v3.py`, `acro_reward_v4.py`
- **Angle Rewards & Normalization**: `__init__.py`, `angle_reward_qv2.py`, `angle_reward_rc.py`, `proportion.py`, `rewards.py`, `docs.md` (app/reward_functions/docs.md)

### Files in `layer:rl-environments-rewards` (18 files)

#### `app/environmental/__init__.py`

- **Complexity**: `simple` | **Tags**: package-marker, environments, python
- **Summary**: Empty package marker for the app.environmental Gymnasium and Isaac Lab RL environments.
- **Used By**: `docs.md` (app/environmental/docs.md) (documents)
- **Lesson Overview**: Empty package marker for the app.environmental Gymnasium and Isaac Lab RL environments.

#### `app/environmental/base_drone_env.py`

- **Complexity**: `complex` | **Tags**: environment, gymnasium, quadrotor, simulation
- **Summary**: Gymnasium quadrotor environment (base_drone_env_v0) supporting angle and acro flight styles, symlog observations, and PID teacher integration.
- **Outgoing Dependencies**: exports -> `build_observation` (app/environmental/base_drone_env.py); exports -> `my_check_env` (app/environmental/base_drone_env.py); exports -> `my_test` (app/environmental/base_drone_env.py); exports -> `BaseDroneEnv` (app/environmental/base_drone_env.py); imports -> `pid.py`; imports -> `__init__.py`; imports -> `acro_style_methods.py`; imports -> `angle_style_methods.py`; imports -> `drone.py`; imports -> `drone_params.py`; imports -> `enviorment.py`; imports -> `rewards.py`
- **Used By**: `collect_demonstrations.py` (imports); `dagger.py` (imports); `tune_pid.py` (imports); `two_phase.py` (imports); `verify_pid.py` (imports); `base_drone_env_isaac.py` (imports); `threats.py` (imports); `record_run.py` (imports); `angle_rtl_train_isaac.py` (imports); `base_training_isaac.py` (imports); `docs.md` (app/environmental/docs.md) (documents); `subproc_vec_base_drone_env.py` (depends_on); `rtl-handoff.md` (app/training/rtl-handoff.md) (documents)
- **Contained Symbols**:
  - `_symlog_scale` (`function` [L39-L45]): Applies symmetric log scaling that stays linear near zero and grows logarithmically beyond linthresh.
  - `build_observation` (`function` [L48-L76]): Builds the 23-element normalized observation vector from quadrotor state, target pose, and position mode.
  - `BaseDroneEnv` (`class` [L84-L257]): Gymnasium environment simulating angle-mode and acro-mode quadrotor flight with PID teacher support and customizable rewards.
  - `my_check_env` (`function` [L260-L274]): Validates BaseDroneEnv compliance using Gymnasium's check_env utility.
  - `my_test` (`function` [L278-L291]): Runs a short rollout loop on BaseDroneEnv to verify reset and step execution.
- **Lesson Overview**: Gymnasium quadrotor environment (base_drone_env_v0) supporting angle and acro flight styles, symlog observations, and PID teacher integration.

#### `app/environmental/base_drone_env_isaac.py`

- **Complexity**: `complex` | **Tags**: environment, isaac-lab, vectorized-env, quadrotor
- **Summary**: Vectorized Isaac Lab DirectRLEnv port of BaseDroneEnv supporting angle/acro control, chasing threats, fleeing runners, and v1/v2 observations.
- **Outgoing Dependencies**: exports -> `BaseDroneEnvIsaacCfg` (app/environmental/base_drone_env_isaac.py); exports -> `BaseDroneEnvIsaac` (app/environmental/base_drone_env_isaac.py); imports -> `los.py`; imports -> `__init__.py`; imports -> `acro_style_methods.py`; imports -> `acro_style_torch_methods.py`; imports -> `angle_style_torch_methods.py`; imports -> `drone_params.py`; imports -> `base_drone_env.py`; imports -> `perception.py`; imports -> `angle_reward_rc.py`; imports -> `rewards.py`
- **Used By**: `collect_demo_isaac.py` (imports); `dagger_isaac.py` (imports); `diff_test_trajectory.py` (imports); `plan.md` (app/datagen/plan.md) (related); `plan.md` (future/plan.md) (documents); `docs.md` (app/environmental/docs.md) (documents); `rtl-handoff.md` (app/training/rtl-handoff.md) (documents)
- **Contained Symbols**:
  - `_symlog` (`function` [L84-L89]): Applies PyTorch symmetric log scaling matching the NumPy _symlog_scale observation transform.
  - `BaseDroneEnvIsaacCfg` (`class` [L104-L181]): Isaac Lab @configclass configuration defining physics timing, spaces, terrain, quadrotor rigid body, and multi-agent observation flags.
  - `BaseDroneEnvIsaac` (`class` [L193-L1195]): Vectorized Isaac Lab DirectRLEnv simulating parallel quadrotors, chasing threats, fleeing runners, and v1/v2 observations.
- **Lesson Overview**: Implements the GPU-parallel Isaac Lab DirectRLEnv (BaseDroneEnvIsaac) supporting both angle and acro flight modes, adversarial interceptor threats, and fleeing runner targets.
- **Detailed Line-by-Line Lesson**:
  - **Env Configs & Gym Registrations (L103-L191)**: BaseDroneEnvIsaacCfg and AcroDroneEnvIsaacCfg configure 240 Hz PhysX stepping (decimation = 4 for 60 Hz control), bounded Box action spaces, 23-dim base observations, optional threat/ally/runner/timer extensions, and match gym.register calls at lines 1198-1210.
  - **Scene Setup & Adversarial Threat Drones (L193-L722)**: Initializes the batched Torch quad config, optional TorchRateController for acro mode, and PhysX threat bodies. Manages uniform, base-ring, and geometry-relative threat spawns, distance-fraction release gating, LOS pursuit with rotor physics, swept closest-approach checks (nearest_threat_rel), and v1/v2 threat/ally observation builders.
  - **Moving Runner Target Simulation (L724-L848)**: When cfg.runner is enabled, spawns a non-colliding runner drone hovering on the target until handoff, then flies it straight away from the pursuer above min_alt using the shared rotor model while updating _desired_pos_w and checking runner_escaped().
  - **Physics Stepping & Observation Vector Assembly (L851-L947)**: _pre_physics_step and _apply_action map angle torque or acro body-rate commands through mixer_inversion and motor_lag, rotate world drag/wind into body frame, and apply PhysX wrenches. _get_observations constructs the 23-dim base vector (full or height symlog pos) and appends threat/v2/timer/runner features.
  - **Rewards, Resets & Distance Curriculum (L948-L1181)**: _compute_dones_and_reward ports rewards.reward_func to batched PyTorch tensors; _reset_idx supports target pair pools, uniform distance ranges, weighted _dist_buckets curricula, spawn speed injection, and staggered initial episode clocks.

#### `app/environmental/docs.md`

- **Contained Symbols**:
  - `docs.md` (`document`): Documents the numpy and Isaac Lab drone RL environments, covering observation layouts, position modes, distance curricula, threats, and SubprocVecBaseDroneEnv.
- **Lesson Overview**: Documents the numpy and Isaac Lab drone RL environments, covering observation layouts, position modes, distance curricula, threats, and SubprocVecBaseDroneEnv.

#### `app/environmental/enviorment.py`

- **Complexity**: `simple` | **Tags**: environment, randomization, wind, utility
- **Summary**: Provides ambient wind vector and mass-scale randomization for the NumPy quadrotor environment.
- **Outgoing Dependencies**: exports -> `sample_wind_conditions` (app/environmental/enviorment.py)
- **Used By**: `base_drone_env.py` (imports); `docs.md` (app/environmental/docs.md) (documents)
- **Contained Symbols**:
  - `sample_wind_conditions` (`function` [L4-L8]): Samples a random 3D wind vector and drone mass scaling factor from a NumPy RNG.
- **Lesson Overview**: Provides ambient wind vector and mass-scale randomization for the NumPy quadrotor environment.

#### `app/environmental/perception.py`

- **Complexity**: `simple` | **Tags**: perception, observation, placeholder, multi-agent
- **Summary**: Defines placeholder perception interfaces and v2 observation feature constants for opponent estimation, target jump detection, and link mode flags.
- **Outgoing Dependencies**: exports -> `estimate_opponents` (app/environmental/perception.py); exports -> `jump_detected` (app/environmental/perception.py); exports -> `mode_flags` (app/environmental/perception.py)
- **Used By**: `base_drone_env_isaac.py` (imports); `README.md` (README.md) (documents); `plan.md` (future/plan.md) (documents)
- **Contained Symbols**:
  - `estimate_opponents` (`function` [L21-L24]): Placeholder perception function returning true opponent world positions, alive masks, and FOV source IDs.
  - `jump_detected` (`function` [L27-L29]): Detects target estimate jumps exceeding a distance threshold within a single policy step.
  - `mode_flags` (`function` [L32-L36]): Returns placeholder communication and autonomy flags indicating an active, unjammed base link.
- **Lesson Overview**: Defines placeholder perception interfaces and v2 observation feature constants for opponent estimation, target jump detection, and link mode flags.

#### `app/environmental/subproc_vec_base_drone_env.py`

- **Complexity**: `moderate` | **Tags**: environments, multiprocessing, vectorized-env
- **Summary**: Spawn-based multiprocess vectorized wrapper around BaseDroneEnv with per-episode distance-matched PID teacher selection for CPU evaluation and imitation.
- **Language / Implementation Notes**: Uses spawn multiprocessing context to remain CUDA-safe and lazily imports env/PID modules inside worker processes.
- **Outgoing Dependencies**: exports -> `_select_pid_teacher` (app/environmental/subproc_vec_base_drone_env.py); exports -> `_worker_main` (app/environmental/subproc_vec_base_drone_env.py); exports -> `SubprocVecBaseDroneEnv` (app/environmental/subproc_vec_base_drone_env.py); depends_on -> `pid.py`; depends_on -> `base_drone_env.py`
- **Used By**: `docs.md` (app/environmental/docs.md) (documents)
- **Contained Symbols**:
  - `_select_pid_teacher` (`function` [L13-L19]): Selects the PID gain preset closest to the episode start distance and assigns a new PIDController to env.pid_teacher.
  - `_worker_main` (`function` [L22-L96]): Worker process loop managing a slice of BaseDroneEnv instances over a multiprocessing pipe for reset, step, PID action rollout, target snapshot, and close commands.
  - `SubprocVecBaseDroneEnv` (`class` [L99-L196]): Vectorized environment client that spawns worker processes and aggregates batched resets, steps, PID teacher actions, and target positions.
- **Lesson Overview**: Spawn-based multiprocess vectorized wrapper around BaseDroneEnv with per-episode distance-matched PID teacher selection for CPU evaluation and imitation.

#### `app/environmental/threats.py`

- **Complexity**: `complex` | **Tags**: environment, threats, multi-agent, quadrotor, tested
- **Summary**: Implements NumPy chasing threat drones, fleeing runner targets, and ThreatDroneEnv matching the Isaac Lab multi-agent simulator.
- **Outgoing Dependencies**: exports -> `layout_from_obs_dim` (app/environmental/threats.py); exports -> `slots_from_obs_dim` (app/environmental/threats.py); exports -> `default_gains` (app/environmental/threats.py); exports -> `Threats` (app/environmental/threats.py); exports -> `ThreatDroneEnv` (app/environmental/threats.py); exports -> `Runner` (app/environmental/threats.py); imports -> `los_np.py`; imports -> `__init__.py`; imports -> `angle_style_methods.py`; imports -> `drone.py`; imports -> `drone_params.py`; imports -> `base_drone_env.py`; tested_by -> `test_threats_layout.py`
- **Used By**: `record_run.py` (imports); `test_threats_layout.py` (imports); `plan.md` (future/plan.md) (documents); `roadmap.md` (future/roadmap.md) (documents); `docs.md` (app/environmental/docs.md) (documents)
- **Contained Symbols**:
  - `layout_from_obs_dim` (`function` [L39-L48]): Infers the number of threat slots and presence of a zone timer from a checkpoint's observation dimension.
  - `slots_from_obs_dim` (`function` [L51-L53]): Extracts the number of threat observation slots encoded in a checkpoint's input size.
  - `default_gains` (`function` [L56-L63]): Loads short-range PID attitude gains used to fly chasing threat drones.
  - `Threats` (`class` [L66-L333]): Simulates up to K chasing quadrotor threat drones in NumPy, including spawning, handoff release, LOS pursuit, and threat observations.
  - `ThreatDroneEnv` (`class` [L336-L430]): BaseDroneEnv subclass that steps chasing threat drones and appends threat and zone-timer features to observations.
  - `Runner` (`class` [L436-L521]): NumPy simulation of a fleeing target drone with delayed release, LOS evasion control, and escape detection.
- **Lesson Overview**: Implements NumPy chasing threat drones, fleeing runner targets, and ThreatDroneEnv matching the Isaac Lab multi-agent simulator.

#### `app/reward_functions/__init__.py`

- **Complexity**: `simple` | **Tags**: package-marker, reward-functions, python
- **Summary**: Empty package marker for the app.reward_functions RL reward definitions and per-leg scaling subpackage.
- **Used By**: `docs.md` (app/reward_functions/docs.md) (documents)
- **Lesson Overview**: Empty package marker for the app.reward_functions RL reward definitions and per-leg scaling subpackage.

#### `app/reward_functions/acro_reward_v1.py`

- **Complexity**: `complex` | **Tags**: reward-function, acro-mode, isaac-lab, rl-training, tested
- **Summary**: Implements the v1 Isaac acro-drone reward with quaternion tilt limits, braking zone penalties, swept hit detection, and GPU stat accumulation.
- **Outgoing Dependencies**: imports -> `step_budget.py`; imports -> `proportion.py`; imports -> `rewards.py`; exports -> `AcroRewardConfig` (app/reward_functions/acro_reward_v1.py); exports -> `AcroRewardOut` (app/reward_functions/acro_reward_v1.py); exports -> `tilt_from_quat` (app/reward_functions/acro_reward_v1.py); exports -> `potential` (app/reward_functions/acro_reward_v1.py); exports -> `segment_min_dist` (app/reward_functions/acro_reward_v1.py); exports -> `compute_acro_reward` (app/reward_functions/acro_reward_v1.py); exports -> `zero_acro_clock` (app/reward_functions/acro_reward_v1.py); exports -> `set_tilt_limit` (app/reward_functions/acro_reward_v1.py); exports -> `_new_acc` (app/reward_functions/acro_reward_v1.py); exports -> `pop_acro_stats` (app/reward_functions/acro_reward_v1.py); exports -> `install_acro_reward` (app/reward_functions/acro_reward_v1.py); tested_by -> `test_acro_reward.py`
- **Used By**: `acro_reward_v2.py` (imports); `acro_reward_v3.py` (imports); `test_acro_reward.py` (imports); `test_reward_proportion.py` (imports); `test_reward_v4.py` (imports); `docs.md` (app/reward_functions/docs.md) (documents)
- **Contained Symbols**:
  - `AcroRewardConfig` (`class` [L19-L72]): Dataclass configuring v1 acro reward weights, tilt curriculum limits, braking zones, and stall/away thresholds with override validation.
  - `AcroRewardOut` (`class` [L75-L84]): NamedTuple holding computed v1 acro reward tensors, termination flags, tilt angles, and per-term reward breakdown.
  - `tilt_from_quat` (`function` [L87-L90]): Computes body-z tilt angle in radians from world-frame wxyz quaternions without Euler singularities.
  - `potential` (`function` [L93-L94]): Computes log1p distance potential used for per-axis progress shaping.
  - `segment_min_dist` (`function` [L97-L105]): Computes closest distance from the origin to the swept step segment between previous and current relative error vectors.
  - `compute_acro_reward` (`function` [L108-L177]): Pure tensor function computing v1 acro step rewards, braking/tilt/tumble/away penalties, and hit/crash/hover/escape terminations.
  - `zero_acro_clock` (`function` [L180-L187]): Resets episode length and acro reward counters on an unwrapped environment before evaluation episodes.
  - `set_tilt_limit` (`function` [L190-L194]): Updates the live soft tilt limit and optional hard crash margin on an installed acro reward environment.
  - `_new_acc` (`function` [L211-L212]): Allocates zero-initialized scalar GPU accumulator tensors for all acro training statistics keys.
  - `pop_acro_stats` (`function` [L215-L266]): Synchronizes, computes, and resets chunk-level acro training metrics and reward component averages as Python floats.
  - `install_acro_reward` (`function` [L269-L450]): Wraps an unwrapped Isaac environment's reset and reward computation hooks to execute v1 acro reward logic and logging.
- **Lesson Overview**: Implements the v1 Isaac acro-drone reward with quaternion tilt limits, braking zone penalties, swept hit detection, and GPU stat accumulation.

#### `app/reward_functions/acro_reward_v2.py`

- **Complexity**: `moderate` | **Tags**: reward-function, acro-mode, shaping, isaac-lab, tested
- **Summary**: Extends acro reward v1 with line-of-sight velocity penalties, closing/per-axis log progress, missed-pass detection, and near-miss termination.
- **Outgoing Dependencies**: imports -> `acro_reward_v1.py`; imports -> `angle_reward_rc.py`; imports -> `proportion.py`; exports -> `AcroRewardV2Config` (app/reward_functions/acro_reward_v2.py); exports -> `compute_los_term` (app/reward_functions/acro_reward_v2.py); exports -> `compute_progress_terms` (app/reward_functions/acro_reward_v2.py); exports -> `compute_closing_speed_term` (app/reward_functions/acro_reward_v2.py); exports -> `update_pass_state` (app/reward_functions/acro_reward_v2.py); exports -> `install_acro_reward_v2` (app/reward_functions/acro_reward_v2.py); tested_by -> `test_acro_reward_v2.py`; tested_by -> `test_reward_proportion.py`
- **Used By**: `acro_reward_v3.py` (imports); `test_acro_reward_v2.py` (imports); `test_reward_proportion.py` (imports); `docs.md` (app/reward_functions/docs.md) (documents)
- **Contained Symbols**:
  - `AcroRewardV2Config` (`class` [L23-L72]): Extends AcroRewardConfig with closing/axis progress weights, linear closing-speed terms, LOS penalty bands, and pass/near-miss parameters.
  - `compute_los_term` (`function` [L75-L90]): Computes line-of-sight velocity alignment penalty or cosine bonus gated by minimum speed and optional distance mask.
  - `compute_progress_terms` (`function` [L93-L100]): Computes log-distance closing and per-axis progress rewards with asymmetric retreating penalty scaling.
  - `compute_closing_speed_term` (`function` [L103-L113]): Computes linear reward proportional to drone velocity along the line of sight toward the target.
  - `update_pass_state` (`function` [L116-L129]): Tracks minimum approach distance and emits a one-time fly-by miss penalty when an active approach reverses.
  - `install_acro_reward_v2` (`function` [L132-L223]): Chains v2 progress, LOS, missed-pass, and near-miss termination logic onto an unwrapped environment after installing v1.
- **Lesson Overview**: Extends acro reward v1 with line-of-sight velocity penalties, closing/per-axis log progress, missed-pass detection, and near-miss termination.

#### `app/reward_functions/acro_reward_v3.py`

- **Complexity**: `moderate` | **Tags**: reward-function, acro-mode, speed-profile, isaac-lab, tested
- **Summary**: Extends acro reward v2 with brake-limited target speed tracking, cross-track line penalties, and a soft attitude ramp.
- **Outgoing Dependencies**: imports -> `acro_reward_v1.py`; imports -> `acro_reward_v2.py`; imports -> `proportion.py`; exports -> `AcroRewardV3Config` (app/reward_functions/acro_reward_v3.py); exports -> `speed_profile` (app/reward_functions/acro_reward_v3.py); exports -> `speed_shortfall` (app/reward_functions/acro_reward_v3.py); exports -> `compute_speed_track_term` (app/reward_functions/acro_reward_v3.py); exports -> `cross_track` (app/reward_functions/acro_reward_v3.py); exports -> `compute_line_term` (app/reward_functions/acro_reward_v3.py); exports -> `compute_attitude_term` (app/reward_functions/acro_reward_v3.py); exports -> `install_acro_reward_v3` (app/reward_functions/acro_reward_v3.py); tested_by -> `test_reward_v3.py`
- **Used By**: `acro_reward_v4.py` (imports); `test_reward_v3.py` (imports); `logs_guide.md` (logs_guide.md) (documents); `docs.md` (app/reward_functions/docs.md) (documents)
- **Contained Symbols**:
  - `AcroRewardV3Config` (`class` [L46-L75]): Extends AcroRewardV2Config with brake-limited speed profile parameters, cross-track line penalties, and soft attitude ramp settings.
  - `speed_profile` (`function` [L78-L85]): Computes the brake-limited target speed profile at a given distance, clamped between end speed and cruise target.
  - `speed_shortfall` (`function` [L88-L94]): Computes normalized line-of-sight velocity deficit below the brake-limited target speed profile.
  - `compute_speed_track_term` (`function` [L97-L109]): Computes per-step speed-tracking penalty scaled by per-leg budget for falling short of the target speed profile.
  - `cross_track` (`function` [L112-L117]): Computes perpendicular distance from the current relative position vector to the episode's initial straight-line direction.
  - `compute_line_term` (`function` [L120-L129]): Computes per-step cross-track penalty normalized by line reference distance and leg step count.
  - `compute_attitude_term` (`function` [L132-L140]): Computes linear per-step attitude penalty ramping from the soft tilt angle up to the hard tilt limit.
  - `install_acro_reward_v3` (`function` [L143-L216]): Installs v2 and layers v3 speed-tracking, cross-track, attitude terms, and physical diagnostics onto the environment.
- **Lesson Overview**: Extends acro reward v2 with brake-limited target speed tracking, cross-track line penalties, and a soft attitude ramp.

#### `app/reward_functions/acro_reward_v4.py`

- **Complexity**: `moderate` | **Tags**: reward-function, acro-mode, path-shaping, isaac-lab, tested
- **Summary**: Extends acro reward v3 with swept hit defaults, per-metre look-ahead cross-track penalties, and a terminal path straightness bonus.
- **Outgoing Dependencies**: imports -> `acro_reward_v3.py`; imports -> `proportion.py`; exports -> `AcroRewardV4Config` (app/reward_functions/acro_reward_v4.py); exports -> `cross_track_lead` (app/reward_functions/acro_reward_v4.py); exports -> `compute_line_path_term` (app/reward_functions/acro_reward_v4.py); exports -> `path_ratio` (app/reward_functions/acro_reward_v4.py); exports -> `compute_path_bonus` (app/reward_functions/acro_reward_v4.py); exports -> `install_acro_reward_v4` (app/reward_functions/acro_reward_v4.py); tested_by -> `test_reward_v4.py`
- **Used By**: `test_reward_v4.py` (imports); `logs_guide.md` (logs_guide.md) (documents); `docs.md` (app/reward_functions/docs.md) (documents)
- **Contained Symbols**:
  - `AcroRewardV4Config` (`class` [L40-L58]): Extends AcroRewardV3Config to enable swept hit detection, per-metre look-ahead cross-track penalties, and terminal path straightness bonuses.
  - `cross_track_lead` (`function` [L61-L67]): Computes predicted cross-track error lead_s seconds ahead along current velocity for derivative lateral shaping.
  - `compute_line_path_term` (`function` [L70-L85]): Computes per-metre look-ahead cross-track penalty scaled by step distance flown so detour costs stay speed-invariant.
  - `path_ratio` (`function` [L88-L91]): Computes the straight-line-to-flown-path ratio clamped to [0, 1] as a path efficiency metric.
  - `compute_path_bonus` (`function` [L94-L104]): Computes the terminal hit bonus scaled by path straightness relative to allowed path_slack.
  - `install_acro_reward_v4` (`function` [L107-L169]): Installs v3 with line_leg disabled and layers per-metre cross-track penalties, path odometer tracking, and terminal path bonuses.
- **Lesson Overview**: Extends Acro reward v3 with swept hit detection, per-metre look-ahead cross-track penalties, and a terminal path-straightness bonus to drive fast, straight-line trajectories.
- **Detailed Line-by-Line Lesson**:
  - **V4 Configuration & Speed-Bug Fixes (L39-L59)**: AcroRewardV4Config extends AcroRewardV3Config with hit_swept (segment-sphere intersection so high speed does not skip hits), line_path_leg, line_lead_s, r_path_bonus, and path_slack (0.10), parsed strictly via from_overrides().
  - **Look-Ahead Cross-Track & Straightness Bonus (L61-L105)**: cross_track_lead projects position lead_s seconds ahead along velocity to penalize incipient drift. compute_line_path_term charges lateral error per metre flown rather than per step, and compute_path_bonus pays a one-off hit reward scaled down to zero at path_slack extra path length.
  - **Isaac Environment Wrapper & Path Odometer (L107-L169)**: install_acro_reward_v4 zeroes v3's per-step line_leg, wraps _reset_idx to clear the _v4_path odometer, and wraps _compute_dones_and_reward to integrate metres flown while the policy controls the drone and add line + bonus to _cached_reward and telemetry accumulators.

#### `app/reward_functions/angle_reward_qv2.py`

- **Complexity**: `complex` | **Tags**: reward-function, angle-mode, isaac-lab, rl-training, tested
- **Summary**: Implements the qv2 angle-mode Isaac reward combining log-potential progress, attitude cliffs, stall-hover termination, and chaser-bucket stats.
- **Outgoing Dependencies**: imports -> `proportion.py`; imports -> `rewards.py`; exports -> `RewardQV2Config` (app/reward_functions/angle_reward_qv2.py); exports -> `RewardOut` (app/reward_functions/angle_reward_qv2.py); exports -> `potential` (app/reward_functions/angle_reward_qv2.py); exports -> `compute_reward_qv2` (app/reward_functions/angle_reward_qv2.py); exports -> `_new_acc` (app/reward_functions/angle_reward_qv2.py); exports -> `pop_reward_stats` (app/reward_functions/angle_reward_qv2.py); exports -> `install_reward_qv2` (app/reward_functions/angle_reward_qv2.py); tested_by -> `test_angle_buckets.py`; tested_by -> `test_reward_proportion.py`
- **Used By**: `test_angle_buckets.py` (imports); `test_reward_proportion.py` (imports); `angle_reward_rc.py` (depends_on); `docs.md` (app/reward_functions/docs.md) (documents); `rtl-handoff.md` (app/training/rtl-handoff.md) (documents)
- **Contained Symbols**:
  - `RewardQV2Config` (`class` [L22-L61]): Dataclass configuring qv2 angle reward weights, Euler attitude cliffs, stall-hover limits, and diagnostic stall zones.
  - `RewardOut` (`class` [L64-L72]): NamedTuple returning qv2 reward totals, crash/hit/hover termination masks, and per-component reward tensors.
  - `potential` (`function` [L75-L76]): Computes log1p distance potential used by qv2 progress shaping.
  - `compute_reward_qv2` (`function` [L79-L120]): Pure tensor function computing qv2 angle-mode rewards, Euler roll/pitch crash checks, and stall-hover termination.
  - `_new_acc` (`function` [L137-L138]): Allocates zero-initialized scalar GPU statistic accumulators including per-chaser-geometry bucket counters.
  - `pop_reward_stats` (`function` [L141-L180]): Synchronizes, aggregates, and resets chunk-level angle training and per-bucket metrics as Python floats.
  - `install_reward_qv2` (`function` [L183-L269]): Wraps an unwrapped Isaac environment to evaluate qv2 rewards, track stall counters, and accumulate training stats.
- **Lesson Overview**: Implements the qv2 angle-mode Isaac reward combining log-potential progress, attitude cliffs, stall-hover termination, and chaser-bucket stats.

#### `app/reward_functions/angle_reward_rc.py`

- **Complexity**: `complex` | **Tags**: reward-function, angle-mode, zone-dwell, isaac-lab, tested
- **Summary**: Implements the RC angle-mode reward with zone dwell timing, post-hit flight windows, threat interception penalties, and smoothstep LOS shaping.
- **Language / Implementation Notes**: Dynamically imports _new_acc from angle_reward_qv2 inside install_reward_rc to share GPU statistic accumulators with the angle trainer.
- **Outgoing Dependencies**: imports -> `proportion.py`; exports -> `RewardRCConfig` (app/reward_functions/angle_reward_rc.py); exports -> `RewardRCOut` (app/reward_functions/angle_reward_rc.py); exports -> `zone_timer_features` (app/reward_functions/angle_reward_rc.py); exports -> `_smoothstep` (app/reward_functions/angle_reward_rc.py); exports -> `tilt_from_quat` (app/reward_functions/angle_reward_rc.py); exports -> `compute_reward_rc` (app/reward_functions/angle_reward_rc.py); exports -> `install_reward_rc` (app/reward_functions/angle_reward_rc.py); depends_on -> `angle_reward_qv2.py`; tested_by -> `test_angle_buckets.py`; tested_by -> `test_rc_reward.py`; tested_by -> `test_rc_terminals.py`; tested_by -> `test_reward_proportion.py`
- **Used By**: `base_drone_env_isaac.py` (imports); `acro_reward_v2.py` (imports); `test_angle_buckets.py` (imports); `test_rc_reward.py` (imports); `test_rc_terminals.py` (imports); `test_reward_proportion.py` (imports); `docs.md` (app/reward_functions/docs.md) (documents); `rtl-handoff.md` (app/training/rtl-handoff.md) (documents); `cmd.txt` (tmp/cmd.txt) (related)
- **Contained Symbols**:
  - `RewardRCConfig` (`class` [L26-L88]): Dataclass configuring RC angle reward limits, closing/LOS terms, zone dwell duration, post-hit steps, and threat interception penalties.
  - `zone_timer_features` (`function` [L94-L99]): Builds normalized 2D observation features indicating current zone membership and consecutive dwell progress toward a hit.
  - `RewardRCOut` (`class` [L102-L112]): NamedTuple returning RC reward totals, interception/crash/hit/hover termination masks, and named component tensors.
  - `_smoothstep` (`function` [L115-L118]): Evaluates cubic Hermite smoothstep interpolation clamped between thresholds a and b.
  - `tilt_from_quat` (`function` [L121-L124]): Computes body-z tilt angle in radians from wxyz quaternions.
  - `compute_reward_rc` (`function` [L127-L232]): Pure tensor function computing RC angle-mode rewards with zone entry/dwell hits, post-hit windows, LOS penalties, and threat interception.
  - `install_reward_rc` (`function` [L239-L378]): Wraps an unwrapped Isaac environment to execute RC reward computation, zone/post-hit tracking, and qv2-compatible stats logging.
- **Lesson Overview**: Implements the RC angle-mode reward with zone dwell timing, post-hit flight windows, threat interception penalties, and smoothstep LOS shaping.

#### `app/reward_functions/docs.md`

- **Contained Symbols**:
  - `docs.md` (`document`): Comprehensive reference for angle (qv2, rc) and acro (v1-v4) reward functions, per-leg normalization via proportion.py, and shared termination geometry.
- **Lesson Overview**: Comprehensive reference for angle (qv2, rc) and acro (v1-v4) reward functions, per-leg normalization via proportion.py, and shared termination geometry.

#### `app/reward_functions/proportion.py`

- **Complexity**: `moderate` | **Tags**: reward-scaling, curriculum, mixin, utility, tested
- **Summary**: Provides per-leg reward normalization so per-step accruals and terminal penalties stay invariant across curriculum distances.
- **Language / Implementation Notes**: Uses a dataclass mixin and dataclasses.replace to rescale scalar or per-environment tensor coefficients.
- **Outgoing Dependencies**: imports -> `step_budget.py`; exports -> `RewardProportionMixin` (app/reward_functions/proportion.py); exports -> `_is_zero` (app/reward_functions/proportion.py); exports -> `_fill` (app/reward_functions/proportion.py); exports -> `_col` (app/reward_functions/proportion.py); exports -> `leg_steps` (app/reward_functions/proportion.py); exports -> `resolve_proportion` (app/reward_functions/proportion.py); exports -> `time_bonus_frac` (app/reward_functions/proportion.py); tested_by -> `test_angle_buckets.py`; tested_by -> `test_reward_proportion.py`
- **Used By**: `acro_reward_v1.py` (imports); `acro_reward_v2.py` (imports); `acro_reward_v3.py` (imports); `acro_reward_v4.py` (imports); `angle_reward_qv2.py` (imports); `angle_reward_rc.py` (imports); `test_angle_buckets.py` (imports); `test_reward_proportion.py` (imports); `docs.md` (app/reward_functions/docs.md) (documents)
- **Contained Symbols**:
  - `RewardProportionMixin` (`class` [L35-L75]): Mixin dataclass defining reference speed, leg time bounds, time-bonus clocks, and per-leg reward totals shared by all reward configs.
  - `_is_zero` (`function` [L105-L108]): Checks whether a non-tensor scalar reward parameter equals zero without triggering GPU synchronization.
  - `_fill` (`function` [L111-L115]): Broadcasts a scalar or passes through a per-environment tensor matching the shape and device of dist.
  - `_col` (`function` [L118-L120]): Unsqueezes a 1D per-environment tensor to (N, 1) for elementwise multiplication against (N, 3) vectors.
  - `leg_steps` (`function` [L123-L132]): Computes clamped policy steps per leg from distance, reference speed, and step dt for scalars or tensors.
  - `resolve_proportion` (`function` [L135-L159]): Returns a copy of a reward config with per-step and terminal fields rescaled to one unit per leg at ref_dist.
  - `time_bonus_frac` (`function` [L162-L179]): Computes remaining episode time-bonus fraction in [0, 1] using distance-speed, fixed, or step-budget clocks.
- **Lesson Overview**: Provides per-leg reward normalization so per-step accruals and terminal penalties stay invariant across curriculum distances.

#### `app/reward_functions/rewards.py`

- **Complexity**: `complex` | **Tags**: reward-function, curriculum, termination, rl, tested
- **Summary**: Defines RewardConfig, curriculum-chained hover/approach reward functions, milestone bonuses, and hard-failure terminal checks.
- **Outgoing Dependencies**: exports -> `chain_reward_fns` (app/reward_functions/rewards.py); exports -> `base_reward_fn` (app/reward_functions/rewards.py); exports -> `make_reward_fn` (app/reward_functions/rewards.py); exports -> `terminal_checks` (app/reward_functions/rewards.py); exports -> `hit_target` (app/reward_functions/rewards.py); exports -> `milestone_bonus` (app/reward_functions/rewards.py); exports -> `reward_func` (app/reward_functions/rewards.py); exports -> `RewardConfig` (app/reward_functions/rewards.py); imports -> `step_budget.py`; tested_by -> `test_threats_layout.py`
- **Used By**: `collect_demonstrations.py` (imports); `dagger.py` (imports); `tune_pid.py` (imports); `verify_pid.py` (imports); `base_drone_env.py` (imports); `base_drone_env_isaac.py` (imports); `record_run.py` (imports); `test_threats_layout.py` (imports); `base_training_isaac.py` (imports); `config.py` (imports); `acro_reward_v1.py` (imports); `angle_reward_qv2.py` (imports); `pid_and_reward_math.md` (app/control/pid_and_reward_math.md) (documents); `docs.md` (app/reward_functions/docs.md) (documents)
- **Contained Symbols**:
  - `RewardConfig` (`class` [L8-L67]): Configuration object storing reward weights, thresholds, penalties, and curriculum stage durations for drone approach tasks.
  - `_kinematics` (`function` [L74-L85]): Extracts position, velocity, angular velocity, Euler attitude angles, and target distance from BaseDroneEnv.
  - `_check_hit` (`function` [L88-L92]): Returns the hit reward termination tuple if target distance is below cfg.hit_threshold.
  - `_terminal_checks` (`function` [L95-L109]): Checks out-of-bounds, drift, ground collision, and attitude-limit failures for curriculum reward functions.
  - `chain_reward_fns` (`function` [L112-L124]): Composes a list of (reward_fn, step_duration) curriculum stages into a single stateful reward callable.
  - `base_reward_fn` (`function` [L127-L188]): Computes shaped hover and approach reward combining distance reduction, zone bonuses, attitude penalties, and hit detection.
  - `make_reward_fn` (`function` [L191-L232]): Constructs a curriculum-chained reward function covering optional phase-0, imitation, and base stages.
  - `terminal_checks` (`function` [L264-L280]): Evaluates all hard-failure termination conditions and returns the cumulative penalty and failure reasons.
  - `hit_target` (`function` [L283-L284]): Returns True when target distance is strictly less than HIT_THRESHOLD.
  - `milestone_bonus` (`function` [L287-L295]): Awards one-time fractional approach milestone bonuses tracked per episode.
  - `reward_func` (`function` [L298-L347]): Standalone reward function combining progress shaping, milestone bonuses, attitude penalties, and hit/failure termination.
- **Lesson Overview**: Defines the NumPy reward functions for BaseDroneEnv, spanning configurable imitation/hover curriculum stages and the flat potential-based reward_func mirrored in Isaac Lab.
- **Detailed Line-by-Line Lesson**:
  - **RewardConfig, Kinematics & Terminal Checks (L8-L125)**: RewardConfig holds shaping weights, zone radii, and attitude/OOB caps. _kinematics extracts state vectors and target distance, _check_hit and _terminal_checks enforce hit and hard-failure boundaries, and chain_reward_fns sequences multi-stage reward functions.
  - **Curriculum Base & Imitation Stage (L127-L233)**: base_reward_fn blends outer-zone approach progress with inner-zone stability/position penalties and terminates on moving_away_streak >= streak_cap. make_reward_fn optionally prepends phase_imitation_fn to penalize normalized action deviation from env.pid_teacher.
  - **Flat Potential-Based reward_func (L235-L348)**: reward_func checks OOB/tilt failures and hit_radius, computes an un-discounted L1 potential difference (phi_now - phi_prev), subtracts a distance-budgeted step penalty calibrated via APPROACH_MILESTONE_BUDGET, awards one-time progress milestones, and penalizes high speed/tilt or exiting inner/outer zones.

## Layer Catalog: Training & Workflows (`layer:training-workflows`)

Isaac Lab angle/acro RL training entry points, distance-bucket curricula, CI runner profiles, artifact collectors, and NumPy/Torch parity scripts.

### Feature Containers

- **Isaac Lab RL Trainers**: `__init__.py`, `acro_rtl_train_isaac.py`, `angle_rtl_train_isaac.py`, `base_training_isaac.py`, `config.py`
- **Curriculum, Evaluation & Docs**: `distance_buckets.py`, `diagnostics.py`, `eval_matrix.py`, `docs.md` (app/training/docs.md), `rtl-handoff.md` (app/training/rtl-handoff.md)
- **CI Runner Profiles & Collection**: `__init__.py`, `profiles.py`, `workflow.py`, `collect_results.py`, `docs.md` (app/workflow/docs.md)
- **Parity & Sweep Scripts**: `README.md` (scripts/README.md), `diff_test_acro.py`, `diff_test_physics.py`, `diff_test_pid.py`, `diff_test_trajectory.py`, `teacher_sweep.sh`

### Files in `layer:training-workflows` (21 files)

#### `app/training/__init__.py`

- **Complexity**: `simple` | **Tags**: package-init, barrel, training
- **Summary**: Package marker initializing the app.training module namespace.
- **Used By**: `test_acro_teacher_flags.py` (imports); `test_angle_hit_radius.py` (imports); `test_angle_buckets.py` (imports); `docs.md` (app/training/docs.md) (documents)
- **Lesson Overview**: Package marker initializing the app.training module namespace.

#### `app/training/acro_rtl_train_isaac.py`

- **Complexity**: `complex` | **Tags**: acro-control, dagger, ppo, isaac-lab, tested
- **Summary**: Trains an acro-rate drone policy in Isaac Lab using DAgger behavior cloning and PPO with distillation from policy, LOS, or PID teachers.
- **Outgoing Dependencies**: imports -> `train.py`; imports -> `angle_rtl_train_isaac.py`; imports -> `config.py`; imports -> `distance_buckets.py`; tested_by -> `test_acro_teacher_flags.py`
- **Used By**: `test_acro_teacher_flags.py` (imports); `README.md` (README.md) (documents); `logs_guide.md` (logs_guide.md) (documents); `docs.md` (app/docs.md) (documents); `docs.md` (app/training/docs.md) (documents); `rtl-handoff.md` (app/training/rtl-handoff.md) (documents)
- **Contained Symbols**:
  - `AngleTeacher` (`class` [L42-L82]): Wraps a frozen angle-style ActorCritic policy and converts its torque commands into equivalent first-substep acro body-rate labels.
  - `AcroTeacher` (`class` [L85-L116]): Wraps a frozen acro-style ActorCritic policy matching environment rate bounds to supply direct DAgger supervision labels.
  - `LosTeacher` (`class` [L119-L142]): Adapts the angle trainer's line-of-sight braking controller into an acro-rate teacher via angle_to_acro.
  - `angle_to_acro` (`function` [L145-L150]): Converts angle-style torque actions to clamped acro body-rate commands matching the first-substep rate-loop torque.
  - `PidAcroTeacher` (`class` [L153-L178]): Wraps the batched per-distance PID teacher and converts its angle-style outputs into clamped acro body-rate labels.
  - `teacher_style` (`function` [L181-L194]): Inspects saved checkpoint action_low/action_high tensors to classify a frozen policy checkpoint as acro or angle.
  - `make_policy_teacher` (`function` [L197-L203]): Instantiates either AcroTeacher or AngleTeacher based on the checkpoint bounds detected by teacher_style.
  - `validate_teacher_args` (`function` [L206-L211]): Rejects --teacher policy without --teacher-checkpoint before Isaac Lab initialization.
  - `reset_teacher` (`function` [L214-L217]): Resets per-episode integrator state on stateful PID teachers for terminated environment IDs.
  - `controller_action` (`function` [L220-L224]): Computes the handoff carrot-chase scripted controller action converted into clamped acro rate commands.
  - `collect_rollout` (`function` [L230-L291]): Collects an on-policy Isaac rollout chunk with optional DAgger teacher action mixing and returns PPO batch tensors and episode stats.
  - `install_stagger` (`function` [L294-L318]): Wraps environment resets to stagger initial episode lengths across environments and desynchronize episode terminations.
  - `reset_and_desync` (`function` [L321-L350]): Performs a full post-eval environment reset while preserving staggered episode clocks and resetting teacher/handoff state.
  - `DaggerBuffer` (`class` [L353-L376]): Reservoir-capped replay buffer aggregating (observation, teacher_label) pairs across DAgger behavior cloning rounds.
  - `bc_train` (`function` [L379-L394]): Trains an actor policy for a fixed number of minibatches on MSE between tanh(mean) and aggregated DaggerBuffer labels.
  - `isaac_eval` (`function` [L400-L570]): Evaluates the acro policy or teacher deterministically or noisily across parallel Isaac environments and distance buckets.
  - `plot_summary` (`function` [L575-L606]): Generates a multi-panel PNG training summary showing eval outcomes, tilt-failure rate, return, and policy std over chunks.
  - `load_student` (`function` [L611-L672]): Initializes an RTLActorCritic or ActorCritic student policy from a BC/PPO checkpoint or teacher architecture and widens inputs if needed.
  - `build_parser` (`function` [L677-L826]): Builds the argparse CLI parser configuring acro training rewards, curriculum buckets, teacher distillation, and runner options.
  - `run` (`function` [L829-L1281]): Executes the full acro DAgger-BC and PPO+distillation training loop with evaluation, checkpointing, and summary plotting.
  - `main` (`function` [L1284-L1317]): CLI entry point parsing arguments, launching Isaac Lab SimulationApp, configuring the acro environment, and invoking run().
- **Lesson Overview**: Trains acro-style ([thrust_delta, p, q, r]) interception policies in Isaac Lab using optional DAgger-BC from angle/acro/LOS/PID teachers followed by phased PPO, distillation guarding, and ONNX export.
- **Detailed Line-by-Line Lesson**:
  - **Teacher Adapters & Torque-to-Rate Conversion (L42-L225)**: angle_to_acro maps angle-style torques into body-rate commands matching the first-substep torque (w + tau / (I * kp)). AngleTeacher, AcroTeacher, LosTeacher, PidAcroTeacher, and make_policy_teacher detect checkpoint bounds and supply unified DAgger/distillation labels.
  - **Rollouts, Desync Resets & DAgger BC (L229-L395)**: collect_rollout steps vectorized envs with optional DAgger beta mixing, carrot-controller handoffs, and timeout value bootstrapping. install_stagger and reset_and_desync break lock-step episode waves, while DaggerBuffer and bc_train fit MSE imitation updates.
  - **Deterministic & Bucketed Evaluation (L399-L571)**: isaac_eval scores first episodes under per-distance step budgets, breaking down hit/hover/oob/tilt/near_miss/escape rates, handoff error percentiles, speed/distance curriculum buckets, and perpendicular closest-approach miss distances.
  - **Student Initialization & CLI Parser (L611-L827)**: load_student builds RTLActorCritic, validates or adapts bounds when loading --bc-checkpoint or --teacher-checkpoint trunks (zeroing the actor head to hover on style transfers), and build_parser exposes reward versions (v1-v4), --buckets, --handoff, --runner, and PPO flags.
  - **Phased Training Loop, Guard & Logging (L829-L1321)**: run configures rewards, handoff/runner/stagger hooks, runs optional teacher checks and DAgger-BC (bc_best.pt), then steps through settle, critic_warmup, head_only, and full PPO phases with cosine LR decay, eval-driven distillation boosting, CSV/MLflow logging, ONNX export, and BEST.json/summary.png outputs.

#### `app/training/angle_rtl_train_isaac.py`

- **Complexity**: `complex` | **Tags**: angle-control, rtl-handoff, ppo, isaac-lab, tested
- **Summary**: Trains an angle-style RTL handoff policy in Isaac Lab using PPO, teacher distillation, curriculum distance buckets, and controller-to-policy handoff staging.
- **Outgoing Dependencies**: imports -> `los.py`; imports -> `tilt.py`; imports -> `base_drone_env.py`; imports -> `train.py`; imports -> `config.py`; imports -> `distance_buckets.py`; tested_by -> `test_angle_hit_radius.py`; tested_by -> `test_angle_buckets.py`; tested_by -> `test_angle_teacher_flags.py`
- **Used By**: `test_angle_hit_radius.py` (imports); `acro_rtl_train_isaac.py` (imports); `test_angle_buckets.py` (imports); `README.md` (README.md) (documents); `docs.md` (app/docs.md) (documents); `test_angle_teacher_flags.py` (depends_on); `docs.md` (app/training/docs.md) (documents); `rtl-handoff.md` (app/training/rtl-handoff.md) (documents); `docs.md` (app/workflow/docs.md) (related); `teacher_sweep.sh` (depends_on); `cmd.txt` (tmp/cmd.txt) (related)
- **Contained Symbols**:
  - `RTLActorCritic` (`class` [L37-L72]): Extends ActorCritic with a dedicated critic MLP so value updates do not perturb shared actor trunk features.
  - `set_initial_std` (`function` [L75-L82]): Sets actor_log_std parameter values to match a requested initial action standard deviation clamped within model bounds.
  - `log_prob_raw` (`function` [L85-L91]): Computes Gaussian log-probability with tanh and affine rescaling Jacobian correction matching ActorCritic.get_action_and_value.
  - `gaussian_entropy` (`function` [L94-L95]): Computes differential entropy of a diagonal Gaussian policy from its standard deviation tensor.
  - `PidTeacher` (`class` [L102-L139]): Batched stateful PID teacher selecting per-distance gains via vectorized table lookup to generate normalized DAgger action labels.
  - `make_los_label` (`function` [L142-L183]): Creates a braking-limited line-of-sight velocity-tracking teacher callable returning normalized angle-style action labels.
  - `install_handoff_stage` (`function` [L192-L426]): Wraps environment resets and steps to simulate a mid-flight controller-to-policy handoff with carrot-chase prefixes and spawn staging.
  - `isaac_eval` (`function` [L435-L594]): Runs deterministic evaluation of a policy, custom actor callable, or PID baseline across parallel Isaac environments.
  - `collect_rollout` (`function` [L600-L679]): Collects an on-policy Isaac rollout chunk with optional anchor-teacher action mixing and per-step distillation targets.
  - `explained_variance` (`function` [L682-L684]): Computes explained variance R^2 between value predictions and empirical returns for critic diagnostics.
  - `ppo_distill_update` (`function` [L687-L763]): Updates actor and critic networks using clipped PPO, GAE, KL early stopping, and speed-weighted teacher distillation loss.
  - `teacher_weight` (`function` [L766-L772]): Computes speed-dependent distillation weights in [0, 1] that fade teacher supervision as drone velocity approaches fade_speed.
  - `teacher_agreement` (`function` [L776-L793]): Measures mean-squared error and mean absolute error between deterministic student outputs and teacher labels.
  - `phase_of` (`function` [L798-L805]): Maps the current training chunk index to the active schedule phase (settle, critic_warmup, head_only, or full).
  - `apply_phase` (`function` [L808-L818]): Enables or freezes actor and critic parameter gradients on an RTLActorCritic model according to the active training phase.
  - `cosine_factor` (`function` [L821-L822]): Computes a cosine decay multiplier from 1.0 down to min_ratio over progress in [0, 1].
  - `distill_scheduled` (`function` [L825-L826]): Linearly anneals the distillation coefficient from start to end across decay_chunks iterations.
  - `_py` (`function` [L831-L836]): Converts numpy or torch scalars into native Python primitives for CSV and JSON serialization.
  - `RunLog` (`class` [L839-L872]): Accumulates training metrics in memory and rewrites a CSV log dynamically expanding columns for phase-specific metrics.
  - `plot_summary` (`function` [L875-L927]): Plots eval success, distance, critic explained variance, PPO losses, and std trajectories to a multi-panel PNG.
  - `build_parser` (`function` [L932-L1138]): Builds the CLI argument parser for angle RTL training, reward overrides, handoff staging, distillation, and threat modeling.
  - `resolve_teacher` (`function` [L1141-L1143]): Returns the explicitly configured teacher mode without implicit fallbacks.
  - `load_anchor` (`function` [L1146-L1183]): Loads a frozen checkpoint or LOS teacher callable returning normalized labels in [-1, 1] for distillation.
  - `load_student` (`function` [L1186-L1209]): Builds the RTLActorCritic student network and optionally initializes actor weights from a BC or PPO checkpoint.
  - `apply_bucket_clock` (`function` [L1220-L1230]): Enables per-episode distance-scaled time-bonus budgets in reward overrides when distance buckets are active.
  - `apply_hit_radius` (`function` [L1233-L1243]): Maps the --hit-radius CLI argument to the active reward's native threshold field while respecting explicit --reward-json values.
  - `configure_env` (`function` [L1246-L1336]): Applies reward selection, threat setup, observation mode, curriculum buckets, and handoff wrappers to an Isaac environment.
  - `run` (`function` [L1339-L1706]): Executes phased angle-control PPO and distillation training with periodic evals, checkpointing, and summary plotting.
  - `steps_str` (`function` [L1709-L1710]): Formats throughput in steps per second as a compact k/M human-readable string.
  - `make_env_cfg` (`function` [L1713-L1730]): Constructs the Isaac environment configuration with threat slots, observation layout, and zone timers shared by training and evaluation.
  - `main` (`function` [L1733-L1769]): CLI entry point parsing arguments, booting Isaac Lab SimulationApp, building and configuring the angle environment, and running training.
- **Lesson Overview**: Implements the Isaac Lab PPO trainer for angle-mode interception with teacher distillation (PID, frozen policy, or braking-limited LOS) and controller-to-policy handoff staging. Coordinates multi-phase training (`settle`, `critic_warmup`, `head_only`, `full`), DAgger-style teacher BC warmup, distance buckets, and evaluation/checkpointing.
- **Detailed Line-by-Line Lesson**:
  - **RTLActorCritic & Action Density Helpers (L37-L95)**: `RTLActorCritic` subclasses `ActorCritic` with an independent `value_net` MLP so critic updates never interfere with the actor trunk, while `actor_state_dict()` exports plain `ActorCritic`-compatible weights. `set_initial_std()`, `log_prob_raw()`, and `gaussian_entropy()` handle bounded `tanh`-squashed Gaussian action densities and exploration tuning.
  - **PidTeacher & LOS Braking Teacher (L102-L183)**: `PidTeacher` wraps `TorchPIDController` with vectorized per-start-distance gain table lookups to query DAgger-style PID labels on student-visited states. `make_los_label()` computes straight-line-of-sight braking velocity commands (`min(max_speed, sqrt(2*accel*dist))`, target-frame-adjusted for moving runners) and converts them to normalized actions via `velocity_to_action()`.
  - **Controller-to-Policy Handoff Stage (L192-L426)**: `install_handoff_stage()` wraps `env._reset_idx`, adds `_refresh_handoff()`, `_handoff_snap_obs()`, and `_carrot_action()` so episodes start with a carrot-chase PID flying a trapezoidal speed profile to a sampled handoff distance before transferring control—with optional lateral velocity and tilt perturbations—to the RL policy.
  - **Rollout Collection & PPO Distillation Update (L599-L763)**: `collect_rollout()` steps all GPU envs in lockstep, tracks `pm` masks so controller-flown prefix steps receive zero policy gradient, and collects teacher labels and timeout bootstraps. `ppo_distill_update()` computes GAE returns and optimizes clipped PPO plus teacher MSE distillation (`distill_coef`) and value loss across minibatches with KL early stopping.
  - **Environment Configuration & Training Loop (L1246-L1706)**: `configure_env()` installs `rc` or `qv2` rewards, threat chasers, distance buckets, and the handoff stage. `run()` executes optional imitation and DAgger BC pretraining, schedules phased parameter unfreezing and learning rates, applies the eval-based teacher-anchor guard, logs metrics to CSV/JSON/MLflow, and saves `best.pt` and ONNX exports.
  - **Env Config Builder & CLI Entrypoint (L1713-L1769)**: `make_env_cfg()` builds the `Isaac-Base-Drone-Direct-v0` config with `v1` or `v2` observation layouts, threat slots, and timer observations (shared with the web viewer's Isaac worker), while `main()` parses arguments, launches `AppLauncher`, runs training, and closes the simulation cleanly.

#### `app/training/base_training_isaac.py`

- **Complexity**: `complex` | **Tags**: isaac-lab, ppo, imitation-learning, training-pipeline
- **Summary**: Orchestrates fixed-range Isaac Lab training stages combining PID imitation, critic warmup, PPO updates, soft checkpoint resets, diagnostics, and ONNX/MLflow export.
- **Outgoing Dependencies**: imports -> `pretrain_bc.py`; imports -> `step_budget.py`; imports -> `torch_pid.py`; imports -> `base_drone_env.py`; imports -> `export_onnx.py`; imports -> `mlflow_utils.py`; imports -> `plotting.py`; imports -> `train.py`; imports -> `utils.py`; imports -> `rewards.py`; imports -> `config.py`; imports -> `diagnostics.py`; imports -> `eval_matrix.py`
- **Used By**: `roadmap.md` (future/roadmap.md) (documents); `docs.md` (app/training/docs.md) (documents)
- **Contained Symbols**:
  - `training_progress_at` (`function` [L71-L73]): Computes normalized [0, 1] progress across the post-warmup PPO stage.
  - `scheduled_lr` (`function` [L76-L81]): Maintains a flat base learning rate during critic warmup and decays via cosine_lr afterward.
  - `entropy_coef_at` (`function` [L84-L88]): Linearly anneals the PPO entropy bonus coefficient from start to end after critic warmup.
  - `_select_pid_teacher_isaac` (`function` [L91-L92]): Assigns distance-appropriate PID gains to a batched TorchPIDController for specified Isaac env IDs.
  - `_read_kinematics` (`function` [L95-L103]): Extracts local position, linear velocity, body angular velocity, Euler angles, and target position tensors from an Isaac environment.
  - `PidResidualEnv` (`class` [L106-L141]): Environment wrapper that adds scaled policy residual actions on top of a live per-distance TorchPIDController baseline.
  - `_run_imitation_stage_isaac` (`function` [L144-L213]): Collects on-policy student rollouts labeled by TorchPIDController and periodically retrains the policy with recency-weighted behavior cloning.
  - `_soft_reset_toward_checkpoint` (`function` [L216-L224]): Blends model parameters toward a saved best checkpoint and resets optimizer state to recover from training collapse.
  - `_append_csv_row` (`function` [L227-L234]): Appends a dictionary row to a CSV file, writing the header row automatically on creation.
  - `_append_json_row` (`function` [L240-L254]): Appends metric values per run key into a shared JSON history file.
  - `train` (`function` [L257-L600]): Runs a full fixed-range Isaac training stage with PID imitation, PPO chunks, deterministic diagnostics, soft resets, ONNX export, and MLflow logging.
- **Lesson Overview**: Orchestrates fixed-range Isaac Lab training stages combining PID imitation, critic warmup, PPO updates, soft checkpoint resets, diagnostics, and ONNX/MLflow export.

#### `app/training/config.py`

- **Complexity**: `simple` | **Tags**: configuration, hyperparameters, ppo, imitation-learning
- **Summary**: Centralizes shared PPO, imitation learning, schedule, and architecture hyperparameters for Isaac Lab trainers.
- **Outgoing Dependencies**: imports -> `rewards.py`
- **Used By**: `train.py` (imports); `acro_rtl_train_isaac.py` (imports); `angle_rtl_train_isaac.py` (imports); `base_training_isaac.py` (imports); `plan.md` (app/datagen/plan.md) (related); `docs.md` (app/training/docs.md) (documents)
- **Lesson Overview**: Centralizes shared PPO, imitation learning, schedule, and architecture hyperparameters for Isaac Lab trainers.

#### `app/training/diagnostics.py`

- **Complexity**: `moderate` | **Tags**: diagnostics, evaluation, rollout, pid-baseline
- **Summary**: Runs deterministic rollout diagnostics in the numpy drone environment to count episode outcomes and timing for trained models and PID teachers.
- **Outgoing Dependencies**: imports -> `train.py`
- **Used By**: `base_training_isaac.py` (imports); `docs.md` (app/training/docs.md) (documents)
- **Contained Symbols**:
  - `_run_diagnostic_episodes` (`function` [L8-L54]): Executes deterministic rollout episodes on a numpy drone environment and aggregates termination counts, final distances, and hit times.
  - `diagnose_with_model` (`function` [L57-L78]): Evaluates a trained ActorCritic policy (or PID+residual policy) deterministically across n_episodes diagnostic runs.
  - `diagnose_with_pid` (`function` [L81-L95]): Evaluates the PID teacher baseline across diagnostic episodes to establish the reference performance ceiling.
- **Lesson Overview**: Runs deterministic rollout diagnostics in the numpy drone environment to count episode outcomes and timing for trained models and PID teachers.

#### `app/training/distance_buckets.py`

- **Complexity**: `moderate` | **Tags**: curriculum, distance-buckets, time-budget, utility, tested
- **Summary**: Parses weighted --buckets curriculum strings, formats bucket summaries, and computes distance-scaled time-bonus budgets.
- **Outgoing Dependencies**: tested_by -> `test_distance_buckets.py`; tested_by -> `test_angle_buckets.py`
- **Used By**: `test_distance_buckets.py` (imports); `acro_rtl_train_isaac.py` (imports); `angle_rtl_train_isaac.py` (imports); `test_angle_buckets.py` (imports); `docs.md` (app/training/docs.md) (documents)
- **Contained Symbols**:
  - `parse_buckets` (`function` [L19-L49]): Parses a comma-separated 'lo-hi:weight' curriculum specification into validated (lo, hi, weight) tuples or returns None when disabled.
  - `describe_buckets` (`function` [L52-L55]): Formats parsed distance buckets into a one-line percentage breakdown string for training logs.
  - `time_bonus_budget_s` (`function` [L58-L67]): Calculates a per-episode time-bonus clock as distance / speed clamped to [min_s, max_s], or None if speed <= 0.
- **Lesson Overview**: Parses weighted --buckets curriculum strings, formats bucket summaries, and computes distance-scaled time-bonus budgets.

#### `app/training/docs.md`

- **Contained Symbols**:
  - `docs.md` (`document`): Detailed training guide and method reference for angle_rtl_train_isaac.py, acro_rtl_train_isaac.py, distance buckets, handoff stages, and training log metrics.
- **Lesson Overview**: Detailed training guide and method reference for angle_rtl_train_isaac.py, acro_rtl_train_isaac.py, distance buckets, handoff stages, and training log metrics.

#### `app/training/eval_matrix.py`

- **Complexity**: `moderate` | **Tags**: evaluation, benchmark, matrix, rl
- **Summary**: Provides deterministic and omnidirectional start-target evaluation pair builders and policy/PID rollout scoring.
- **Outgoing Dependencies**: exports -> `build_eval_pairs` (app/training/eval_matrix.py); exports -> `build_omni_eval_pairs` (app/training/eval_matrix.py); exports -> `build_random_omni_eval_pairs` (app/training/eval_matrix.py); exports -> `build_uniform_omni_eval_pairs` (app/training/eval_matrix.py); exports -> `make_model_action_fn` (app/training/eval_matrix.py); exports -> `make_pid_action_fn` (app/training/eval_matrix.py); exports -> `run_eval_matrix` (app/training/eval_matrix.py)
- **Used By**: `collect_demonstrations.py` (imports); `dagger.py` (imports); `tune_pid.py` (imports); `verify_pid.py` (imports); `base_training_isaac.py` (imports); `docs.md` (app/training/docs.md) (documents)
- **Contained Symbols**:
  - `build_eval_pairs` (`function` [L11-L29]): Builds deterministic (start, target, yaw) evaluation triples along positive and negative coordinate axes per distance.
  - `build_omni_eval_pairs` (`function` [L36-L58]): Generates deterministic evaluation triples covering all 26 single-, pair-, and triple-axis 3D directions per distance.
  - `build_random_omni_eval_pairs` (`function` [L61-L84]): Samples n_per_distance uniformly distributed 3D direction evaluation triples per distance.
  - `build_uniform_omni_eval_pairs` (`function` [L87-L108]): Samples evaluation triples with uniform 3D directions and uniform distances in [low, high].
  - `make_model_action_fn` (`function` [L111-L119]): Creates a deterministic mean-action callback wrapping an ActorCritic policy for matrix evaluation.
  - `make_pid_action_fn` (`function` [L122-L126]): Creates an action callback wrapping a PIDController for evaluation matrix rollouts.
  - `run_eval_matrix` (`function` [L129-L169]): Executes an action callback across all evaluation triples and returns per-pair hit rates, distances, and step counts.
- **Lesson Overview**: Provides deterministic and omnidirectional start-target evaluation pair builders and policy/PID rollout scoring.

#### `app/training/rtl-handoff.md`

- **Contained Symbols**:
  - `rtl-handoff.md` (`document`): Comprehensive 20-section technical guide covering PPO training, teacher-student distillation, reward shaping, controller-to-policy handoff, Isaac evaluation, observation position modes, and the 3D web viewer.
- **Lesson Overview**: Comprehensive 20-section technical guide covering PPO training, teacher-student distillation, reward shaping, controller-to-policy handoff, Isaac evaluation, observation position modes, and the 3D web viewer.

#### `app/workflow/__init__.py`

- **Complexity**: `simple` | **Tags**: package-marker, workflow, python-package
- **Summary**: Empty package marker defining the app.workflow Python package for CI runner profiles and artifact collection.
- **Used By**: `test_workflow_profiles.py` (imports)
- **Lesson Overview**: Empty package marker defining the app.workflow Python package for CI runner profiles and artifact collection.

#### `app/workflow/collect_results.py`

- **Complexity**: `moderate` | **Tags**: cli, artifact-collection, ci-cd, workflow, tested
- **Summary**: CLI tool that copies finished training run artifacts, metrics, and newest model checkpoints from the Windows project directory into the CI workspace.
- **Outgoing Dependencies**: imports -> `profiles.py`; tested_by -> `test_workflow_profiles.py`; exports -> `newest_files` (app/workflow/collect_results.py); exports -> `resolve_src_dir` (app/workflow/collect_results.py); exports -> `collect` (app/workflow/collect_results.py); exports -> `main` (app/workflow/collect_results.py)
- **Used By**: `test_workflow_profiles.py` (imports); `main.yml` (.github/workflows/main.yml) (triggers); `mlops_pipeline.md` (future/mlops_pipeline.md) (documents); `docs.md` (app/workflow/docs.md) (documents)
- **Contained Symbols**:
  - `newest_files` (`function` [L70-L78]): Returns up to count most recently modified files matching a given extension in a folder while excluding specified filenames.
  - `resolve_src_dir` (`function` [L81-L94]): Resolves the source run directory under the Windows project root, falling back to the newest timestamped subfolder if run files are nested.
  - `collect` (`function` [L97-L116]): Gathers canonical run summary files plus the two newest .pt and .onnx checkpoints and copies them to dst_dir unless dry_run is set.
  - `main` (`function` [L119-L165]): CLI entry point that parses profile or run-dir options, resolves the source folder, and copies or previews collected run artifacts.
- **Lesson Overview**: CLI tool that copies finished training run artifacts, metrics, and newest model checkpoints from the Windows project directory into the CI workspace.

#### `app/workflow/docs.md`

- **Contained Symbols**:
  - `docs.md` (`document`): Documentation for the GitHub Actions CI training workflow detailing how profiles, command overrides, environment paths, and artifact collection work on the self-hosted runner.
- **Lesson Overview**: Documentation for the GitHub Actions CI training workflow detailing how profiles, command overrides, environment paths, and artifact collection work on the self-hosted runner.

#### `app/workflow/profiles.py`

- **Complexity**: `complex` | **Tags**: config, training-profiles, curriculum, workflow, tested
- **Summary**: Registry of training profiles, reward dictionaries, runner environment paths, and multi-stage ground-start curriculum definitions for acro and angle trainers.
- **Outgoing Dependencies**: tested_by -> `test_workflow_profiles.py`; exports -> `profile_names` (app/workflow/profiles.py); exports -> `get_profile` (app/workflow/profiles.py)
- **Used By**: `test_workflow_profiles.py` (imports); `collect_results.py` (imports); `workflow.py` (imports); `docs.md` (app/workflow/docs.md) (documents)
- **Contained Symbols**:
  - `_angle_ground_profile` (`function` [L142-L228]): Constructs a full angle-mode ground-start curriculum stage profile combining distance/speed targets, RC2 reward overrides, PPO hyperparameters, and distillation settings.
  - `profile_names` (`function` [L321-L322]): Returns a sorted list of all registered training profile names.
  - `get_profile` (`function` [L325-L328]): Looks up a training profile configuration dictionary by name, raising KeyError with valid options if unknown.
- **Lesson Overview**: Registry of training profiles, reward dictionaries, runner environment paths, and multi-stage ground-start curriculum definitions for acro and angle trainers.

#### `app/workflow/workflow.py`

- **Complexity**: `moderate` | **Tags**: entry-point, cli, ci-cd, runner, tested
- **Summary**: CLI launcher invoked by CI workflows to build trainer commands from profiles with --set overrides or normalize pasted runner commands with --headless enforcement.
- **Outgoing Dependencies**: imports -> `profiles.py`; tested_by -> `test_workflow_profiles.py`; exports -> `normalize_flag` (app/workflow/workflow.py); exports -> `parse_value` (app/workflow/workflow.py); exports -> `build_cmd` (app/workflow/workflow.py); exports -> `command_argv` (app/workflow/workflow.py); exports -> `command_run_dir` (app/workflow/workflow.py); exports -> `ensure_headless` (app/workflow/workflow.py); exports -> `main` (app/workflow/workflow.py)
- **Used By**: `test_workflow_profiles.py` (imports); `main.yml` (.github/workflows/main.yml) (triggers); `mlops_pipeline.md` (future/mlops_pipeline.md) (documents); `docs.md` (app/workflow/docs.md) (documents)
- **Contained Symbols**:
  - `normalize_flag` (`function` [L32-L33]): Prepends double dashes to a CLI flag name when not already present.
  - `parse_value` (`function` [L36-L40]): Parses an override value string as JSON when valid, falling back to the raw string otherwise.
  - `build_cmd` (`function` [L43-L62]): Builds the full Isaac Python trainer argv list for a profile while applying overrides and serializing booleans, dicts, and sequences.
  - `command_argv` (`function` [L65-L88]): Parses a pasted single-string trainer command into argv tokens, handling line continuations, chained cd prefixes, uv run wrappers, and optional interpreter prefixes.
  - `command_run_dir` (`function` [L91-L98]): Extracts the --checkpoint-dir value from a command argv list or falls back to the selected profile's checkpoint_dir.
  - `ensure_headless` (`function` [L101-L104]): Appends --headless to a command argv list when missing so Isaac Sim runs without a display.
  - `main` (`function` [L107-L159]): CLI entry point supporting profile listing, --set overrides, pasted --command execution, --print-run-dir, and --dry-run previewing.
- **Lesson Overview**: Builds and executes headless Isaac Lab training commands from named CI profiles in `app/workflow/profiles.py` or pasted runner command strings. Supports `--set` overrides, `--dry-run` inspection, `--print-run-dir` queries for CI artifact collection, and automatic `--headless` injection.
- **Detailed Line-by-Line Lesson**:
  - **Profile Flag Formatting & Command Builder (L32-L62)**: `normalize_flag()`, `parse_value()`, and `build_cmd()` resolve a profile from `app.workflow.profiles`, apply `--set` JSON/string overrides, and serialize booleans, dicts, lists, and scalars into a full `isaac_python -u <script>` argv list.
  - **Pasted Command Parsing & Headless Guard (L65-L104)**: `command_argv()` normalizes multi-line pasted runner commands (stripping `cd ... &&` prefixes and `uv run`, prepending `isaac_python` when omitted), `command_run_dir()` extracts `--checkpoint-dir` or falls back to the profile directory, and `ensure_headless()` appends `--headless` for display-free runners.
  - **CLI Argument Handling & Subprocess Execution (L107-L159)**: `main()` handles `--list`, `--set` override parsing, mutual-exclusion checks between `--set` and `--command`, `--print-run-dir`, `--dry-run`, and finally launches the training subprocess and returns its exit code.

#### `scripts/README.md`

- **Contained Symbols**:
  - `README.md` (`document`): Reference guide for the parity test scripts comparing numpy reference dynamics and PID/rate controllers against batched PyTorch and Isaac Sim implementations, plus the LOS teacher sweep.
- **Lesson Overview**: Reference guide for the parity test scripts comparing numpy reference dynamics and PID/rate controllers against batched PyTorch and Isaac Sim implementations, plus the LOS teacher sweep.

#### `scripts/isaac_lab/diff_test_acro.py`

- **Complexity**: `moderate` | **Tags**: differential-test, acro-control, isaac-lab, validation
- **Summary**: Differential test script comparing TorchRateController against NumPy RateController and verifying a closed-loop flip maneuver.
- **Outgoing Dependencies**: exports -> `check` (scripts/isaac_lab/diff_test_acro.py); imports -> `__init__.py`; imports -> `acro_style_methods.py`; imports -> `acro_style_torch_methods.py`; imports -> `angle_style_methods.py`; imports -> `angle_style_torch_methods.py`; imports -> `drone.py`
- **Used By**: `docs.md` (app/dynamics/docs.md) (documents); `README.md` (scripts/README.md) (documents)
- **Contained Symbols**:
  - `check` (`function` [L36-L41]): Compares a NumPy array and PyTorch tensor and records pass/fail within numerical tolerance.
- **Lesson Overview**: Differential test script comparing TorchRateController against NumPy RateController and verifying a closed-loop flip maneuver.

#### `scripts/isaac_lab/diff_test_physics.py`

- **Complexity**: `moderate` | **Tags**: differential-test, physics, isaac-lab, validation
- **Summary**: Differential test script comparing PyTorch quadrotor physics methods against the NumPy oracle across randomized inputs.
- **Outgoing Dependencies**: exports -> `check` (scripts/isaac_lab/diff_test_physics.py); imports -> `__init__.py`; imports -> `angle_style_methods.py`; imports -> `angle_style_torch_methods.py`; imports -> `drone.py`
- **Used By**: `README.md` (README.md) (documents); `docs.md` (app/dynamics/docs.md) (documents); `README.md` (scripts/README.md) (documents)
- **Contained Symbols**:
  - `check` (`function` [L38-L46]): Asserts numerical agreement between NumPy and PyTorch physics function outputs.
- **Lesson Overview**: Differential test script comparing PyTorch quadrotor physics methods against the NumPy oracle across randomized inputs.

#### `scripts/isaac_lab/diff_test_pid.py`

- **Complexity**: `moderate` | **Tags**: differential-test, pid, isaac-lab, validation
- **Summary**: Differential test script verifying TorchPIDController outputs match the NumPy PIDController across randomized states.
- **Outgoing Dependencies**: exports -> `check` (scripts/isaac_lab/diff_test_pid.py); imports -> `pid.py`; imports -> `torch_pid.py`; imports -> `drone.py`
- **Used By**: `README.md` (README.md) (documents); `README.md` (scripts/README.md) (documents)
- **Contained Symbols**:
  - `check` (`function` [L30-L37]): Asserts numerical agreement between NumPy PIDController and TorchPIDController outputs.
- **Lesson Overview**: Differential test script verifying TorchPIDController outputs match the NumPy PIDController across randomized states.

#### `scripts/isaac_lab/diff_test_trajectory.py`

- **Complexity**: `moderate` | **Tags**: differential-test, trajectory, isaac-lab, validation
- **Summary**: Trajectory parity script running identical actions through the NumPy oracle and Isaac Lab BaseDroneEnvIsaac to measure state divergence.
- **Outgoing Dependencies**: exports -> `main` (scripts/isaac_lab/diff_test_trajectory.py); imports -> `__init__.py`; imports -> `angle_style_methods.py`; imports -> `angle_style_torch_methods.py`; imports -> `drone.py`; imports -> `base_drone_env_isaac.py`
- **Used By**: `README.md` (README.md) (documents); `docs.md` (app/dynamics/docs.md) (documents); `README.md` (scripts/README.md) (documents)
- **Contained Symbols**:
  - `main` (`function` [L42-L124]): Runs an identical action sequence in BaseDroneEnvIsaac and the NumPy oracle and reports per-step state divergence.
- **Lesson Overview**: Trajectory parity script running identical actions through the NumPy oracle and Isaac Lab BaseDroneEnvIsaac to measure state divergence.

#### `scripts/teacher_sweep.sh`

- **Complexity**: `simple` | **Tags**: script, sweep, teacher-check, isaac-sim
- **Summary**: Shell script that sweeps (cruise_gain, stop_speed) pairs by invoking the angle RTL trainer in --teacher-check-only mode with the LOS teacher through handoff.
- **Outgoing Dependencies**: depends_on -> `angle_rtl_train_isaac.py`
- **Used By**: `README.md` (scripts/README.md) (documents)
- **Lesson Overview**: Shell script that sweeps (cruise_gain, stop_speed) pairs by invoking the angle RTL trainer in --teacher-check-only mode with the LOS teacher through handoff.