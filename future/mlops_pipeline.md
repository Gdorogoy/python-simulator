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
