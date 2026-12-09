# NotebookLM Deep-Study Pack (`python-simulator`)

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
