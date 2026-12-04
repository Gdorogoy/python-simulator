# Isaac Sim + USD + Replicator Quick Catch-Up

How `app/datagen/` boots Isaac Sim, loads the 10 km terrain, places/colors 3D drones and birds, aims cameras, and renders `regular.mp4`, `eo.mp4`, and `ir.mp4`.

---

## Architecture

```
[1. AppLauncher]  boots Omniverse Kit + GPU renderer (D3D12/Vulkan) BEFORE omni.*/pxr imports
        |
        v
[2. USD Stage]    in-memory 3D scene tree (everything is a "Prim" at a path like /World/...)
   |-- /World/Terrain              (10km mesh referenced from map_10km.usda + vertex-color shader)
   |-- /World/SkyDome + SunLight   (360 deg blue sky DomeLight + DistantLight sun)
   |-- /World/Targets/Actor_1      (normalized .usd mesh + tactical/sand UsdPreviewSurface)
   '-- /World/Rig/EOCamera, IRCam  (USD Cameras with aperture, focal length, persistent XformOp)
        |
        v
[3. Replicator]   attaches offscreen GPU RenderProducts + Annotators to each USD Camera
   |-- EOCamera -> rgb
   '-- IRCamera -> distance_to_image_plane, normals, instance_id_segmentation
        |
        v
[4. Frame Loop]   XformOp.Set(mat) -> kit_app.update() -> annot.get_data() -> CUDA compose_ir()
```

---

## Toy World (Concrete Numbers)

- **World:** Z-up (`+Z` = sky, `+X` = East, `+Y` = North), `1 unit = 1 meter`.
- **Terrain:** flat `10 m x 10 m` tile at `z = 0 m`.
- **Camera:** sitting at `(0, 0, 5)`, looking straight East (`yaw = 0 deg`, `pitch = 0 deg`).
- **Drone:** raw Sketchfab mesh exported **Y-up** and `5 m` wide, placed at `(10, 0, 5)` (`10 m` in front of the camera), target size `span_m = 0.5 m`.

---

## The 5-Step Isaac Sim Pipeline

### Step 1: Boot Kit First (`AppLauncher`)

- **How naive code fails:** Putting `from pxr import Usd` or `import omni.replicator.core` at the top of a script crashes with `ModuleNotFoundError`. Omniverse Kit only adds its extension DLLs/Python paths when `AppLauncher` starts.
- **What actually happens:** `AppLauncher(args)` starts the C++ Kit runtime, loads extensions (`omni.usd`, `omni.hydra.rtx`, `omni.replicator.core`), and initializes the GPU device (`enable_cameras=True` turns on offscreen RTX rendering; `--/app/vulkan=false` selects D3D12 on Windows).
- **In repo:** `app/datagen/generate.py` (lines 29-62).

### Step 2: USD Stage, Terrain Loading & Lighting

- **How naive code fails:**
  1. Writing `primvars:displayColor` on a terrain mesh without a shader makes RTX ignore the colors and render flat clay-gray.
  2. Enclosing the scene in an opaque `SkySphere` mesh blocks `DistantLight`, because directional sunlight comes from infinity.
- **What actually happens:** A USD **Stage** is a filesystem-like tree of **Prims**. `AddReference("map_10km.usda")` mounts the baked 10 km mesh onto `/World/Terrain` without copying data. Binding a `UsdPreviewSurface` connected to `UsdPrimvarReader_float3("displayColor")` tells RTX to shade the mesh using its vertex biome colors. `UsdLux.DomeLight` with a 360-deg equirectangular sky PNG draws the light-blue sky, illuminates ambient surfaces, casts zero shadows, and returns `inf` depth for sky pixels.
- **In repo:** `app/datagen/rig.py` (lines 674-718), `app/datagen/terrain_builder.py` (lines 482-538).

### Step 3: Object Placing, Modeling & Coloring

- **How naive code fails:**
  1. Sketchfab `.usd`/`.glb` assets have random raw scales (`0.3 m` to `19 m`) and are Y-up, so a drone spawns 7x too large or tilted sideways.
  2. Calling `AddTransformOp()` inside the frame loop fails after Frame 0 because `xformOp:transform` already exists; calling `mat.SetTranslate(xyz)` wipes `mat.SetRotate(rot)` back to identity.
- **Transform math (Toy World):**
  - Measure raw mesh via `UsdGeom.BBoxCache`: `dx = 5, dy = 1, dz = 5`. Since `dy < 0.72 * min(dx, dz)`, it is Y-up -> rotate `+90 deg` around X (`(x, y, z) -> (x, -z, y)`).
  - Normalize to `1.0 m` unit span: `inv_s = 1 / max(5, 1, 5) = 0.20`. Center at `(0, 0, 0)` on child prim `Actor_1/Model`.
  - On parent prim `Actor_1`, create `AddTransformOp()` **once**, and each frame call `.Set(m_scale * m_pose)` where `m_scale = Scale(0.5)` and `m_pose` uses `SetRotate(rot)` + `SetTranslateOnly(10, 0, 5)`.
  - Every model is now exact `0.5 m` tip-to-tip, upright in Z-up, and moves cleanly every frame.
- **Coloring sub-parts:** `Usd.PrimRange(model_prim)` walks every child mesh. Any prim/material matching bomb keywords (`mork`, `rpg`, `bomb`, `warhead`) gets `Bomb_sand` bound with `strongerThanDescendants`; every other `UsdGeom.Gprim` gets the tactical body shader (`black`, `grey`, `military_green`).
- **In repo:** `app/datagen/rig.py` (lines 854-979).

### Step 4: Camera Viewing & Optics Math

- **How naive code fails:** An unrotated USD camera looks straight down `-Z` (into the floor), with `+Y` up and `+X` right. Rotating only yaw spins you in circles staring at the dirt.
- **Aim rotation (row-vector `v * M`):**
  - `rot_x = RotateX(90 + pitch)`: at `pitch = 0`, local forward `(0, 0, -1)` swings up to `(0, +1, 0)` (North) and local up `(0, 1, 0)` becomes `(0, 0, +1)` (World `+Z` up).
  - `rot_z = RotateZ(yaw - 90)`: at `yaw = 0`, `(0, +1, 0)` rotates `-90 deg` to `(+1, 0, 0)` (East -> aimed straight at `(10, 0, 5)`).
  - Set `mat.SetRotate(rot_x * rot_z)` then `mat.SetTranslateOnly(0, 0, 5)`.
- **Pixel size from lens optics:**
  - Formula: `focal_px = width_px * (focal_mm / sensor_width_mm)`, `span_px = span_m * focal_px / depth_m`.
  - Example: `width_px = 640`, `sensor_width_mm = 10.88`, `focal_mm = 100` -> `focal_px = 640 * 100 / 10.88 = 5882 px`.
  - Toy drone (`0.5 m`) at `10 m`: `span_px = 0.5 * 5882 / 10 = 294 px`. Same drone at `500 m`: `span_px = 0.5 * 5882 / 500 = 5.9 px`.
  - `HorizontalAperture` (`sensor_width_mm`) and `FocalLength` (`focal_mm`) on the USD `Camera` directly control how big the drone appears in pixels.
- **In repo:** `app/datagen/rig.py` (lines 197-240, 934-943).

### Step 5: Replicator Render Loop & IR Synthesis

- **How naive code fails:**
  1. Reading `annot.get_data()` without calling `kit_app.update()` returns empty or stale frames because RTX hasn't rendered the new poses.
  2. Isaac Sim only simulates visible light — there is no built-in LWIR thermal camera.
- **What actually happens:**
  1. `rep.create.render_product(cam_path, (W, H))` allocates an offscreen GPU render target.
  2. `rep.AnnotatorRegistry.get_annotator(name).attach([rp])` taps into the RTX G-buffer: `rgb` on EO; `distance_to_image_plane`, `normals`, and `instance_id_segmentation` on IR.
  3. Each frame: update `XformOp.Set(...)` -> call `kit_app.update()` (2 ticks lets RTX flush the new pose) -> call `get_data()`.
  4. `instance_id_segmentation` returns `{id: "/World/Targets/Actor_1/..."}` — zero schema setup needed — giving the exact 3D mesh pixel mask for `compose_ir()` on CUDA.
- **In repo:** `app/datagen/rig.py` (lines 720-740, 1046-1135).

---

## Abstract Framework Skeleton (Mandatory Isaac / USD / Replicator Hooks)

```python
# 1. Boot Kit BEFORE any omni.* or pxr.* imports
from isaaclab.app import AppLauncher
sim_app = AppLauncher({"headless": True, "enable_cameras": True}).app

# 2. Import USD & Replicator AFTER AppLauncher
import omni.kit.app, omni.usd, omni.replicator.core as rep
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

kit_app = omni.kit.app.get_app()
ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

# 3. Load external USD mesh + bind material + light
prim = stage.DefinePrim("/World/Asset", "Xform")
prim.GetReferences().AddReference("path/to/model.usd")            # mount .usd
xform_op = UsdGeom.Xformable(prim).AddTransformOp()               # create ONCE
UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
UsdLux.DomeLight.Define(stage, Sdf.Path("/World/Sky"))

# 4. Define camera + Replicator render product + annotator
cam = UsdGeom.Camera.Define(stage, Sdf.Path("/World/Cam"))
cam.CreateClippingRangeAttr(Gf.Vec2f(0.5, 12000.0))
cam_op = UsdGeom.Xformable(cam.GetPrim()).AddTransformOp()        # create ONCE
rp = rep.create.render_product("/World/Cam", (W, H))
annot = rep.AnnotatorRegistry.get_annotator("rgb")                # or distance_to_image_plane / normals / instance_id_segmentation
annot.attach([rp])

# 5. Per-frame update loop (NEVER call AddTransformOp or SetTranslate after SetRotate)
mat = Gf.Matrix4d(1.0)
mat.SetRotate(rot)
mat.SetTranslateOnly(Gf.Vec3d(x, y, z))
cam_op.Set(mat)
kit_app.update()                                                  # tick RTX
frame = annot.get_data()                                          # read buffer

sim_app.close()
```

---

## Bounded & Axis-Locked Drone Movements (`movements.json` + `movements.py`)

Every flight curve is evaluated on **normalized clip progress** `u = t / T` in `[0, 1]`, where **`t`** is the current time in the clip and **`T`** is the full clip duration (`u = 0.0` at frame 0, `u = 1.0` at the last frame). Each curve `f(u)` is bounded to `[0, 1]` (or `[-2, 2]` for `sin`) before scaling by `dz_m` / `d_lat_m` — so `log(0)`, `1/0`, and `x^2` never blow up regardless of FPS or clip length.

### Bounded Basis Functions (`eval_bounded_basis`)

1. **`linear`:** `f(u) = u`
2. **`log`:** `f(u) = log(1 + k * u) / log(1 + k)` — steep climb at `u = 0`, flattens toward `1`.
   - *Trace (`k = 3`, `z0 = 20 m`, `dz = 20 m`):* `u = 0.0 -> 20.0 m`, `u = 0.25 -> 28.1 m`, `u = 0.50 -> 33.2 m`, `u = 1.0 -> 40.0 m`.
3. **`x2`:** `f(u) = ((1 + k * u)^2 - 1) / ((1 + k)^2 - 1)` — slow start, accelerates smoothly to `1.0`.
4. **`inverse`:** `f(u) = (1 - 1 / (1 + k * u)) / (1 - 1 / (1 + k))` — no `1/0` singularity; fast initial surge then levels off.
5. **`sin`:** `f(u) = sin(2 * pi * cycles * u + phase) - sin(phase)` — bounded in `[-2, 2]`, starts at `0`.

### Axis-Locked Realistic Flight Modes (`lock_axes` / `lock_axes_choices`)

Profiles in `movements.json` mix **~58% free 3D flights** with **~42% axis-locked flights** (logged in `metadata.json` under `lock_axes`) so clips match real Counter-UAS motion:

| `lock_axes` | Free Axes | Real Flight Meaning | Example Profile |
| :--- | :--- | :--- | :--- |
| `[]` | `X, Y, Z` | Free 3D flight + maneuvers | `log_climb`, `quad_accelerate`, `sin_weave`, `sharp_dive_pullup` |
| `["x"]` or `["y"]` | `Y-Z` or `X-Z` | Planar curve — draws exact `z(y) = z0 + dz * f_log((y-y0)/L)` graph | `planar_log_climb` |
| `["z"]` | `X-Y` | **Altitude-hold cruise** (flat `z`, curved horizontal path) | `altitude_hold_curve` |
| `["x", "y"]` | `Z` | **Vertical takeoff / climb** in place (`yaw` held steady, `pitch = roll = 0`) | `vertical_takeoff_log` |
| `["x", "z"]` or `["y", "z"]` | `Y` or `X` | **Straight 1D level flyby** along corridor | `straight_level_flyby` |

### Softened `bumps`, `non_linear_act` & Safety Clamps

- **`bumps` (50% softer):** Smooth Gaussian wind/pilot nudges `dz * exp(-0.5 * ((u - u_center) / width)^2)` capped to `1.0-4.0 m` with wider `width = 0.07..0.14` so bumps never overpower the base curve or look like teleports.
- **`non_linear_act`:** Smooth `tanh((u - trigger_u) / width)` gates for `burst` (speed jump), `dive_pullup` (Gaussian dive + `tanh` pull-up), and `sharp_turn` (heading snap `35..95 deg`).
- **Attitude & ground safety:** `yaw`, `pitch`, and `roll` are derived from trajectory velocity (`evaluate_trajectory()`), holding `yaw = base_heading` and `pitch = roll = 0` whenever horizontal speed `< 0.2 m/s` (prevents `arctan2(0, 0)` spin on vertical climbs). Every frame is clamped to `AGL >= 15 m` (for locked `z`, `z_const = max(z0, max(ground_z) + 15 m)` so altitude stays strictly flat).
- **Crop gate (`generate.py`):** `_plan_clip_trajectory()` verifies `in_crop_ratio >= 0.75` analytically before rendering any GPU frames.

---

## Fixed Two-Tier Surveillance Camera (`tier1` Wide vs `tier2` Zoomed) & Dual Outputs

- **Two-tier optics & range split (`rig.py` + `generate.py`):**
  - **`tier1` (`60 fps`, close/mid `300 - 2,000 m`):** Wide **`53.13 deg` HFOV** (`1x` zoom, `12.8 mm` EO / `10.88 mm` IR) covering the full `[5000 x 5000 x 1000 m]` sector across buckets `300-800`, `800-1200`, `1200-2000 m`.
  - **`tier2` (`30 fps`, long-range `2,000 - 5,000 m`):** **`8x` zoomed `7.15 deg` HFOV** (`102.4 mm` EO / `87.04 mm` IR, ~`625 m` wide at `5 km`) across buckets `2000-3500`, `3500-5000 m` so distant targets still resolve clearly.
- **Fixed camera (no midpoint re-aiming):** Both tiers stay locked on their sector orientation; drones spawn anywhere across the frame (top-left, right, upper-center, strictly `AGL <= 1000 m`) and fly inward toward the camera (`0 - 30 deg` LOS, `cos(30) >= 0.87` closing component, no parallel flybys). Birds spawn in natural V/cluster flocks of **`1 - 15`** birds.
- **Streamlined 3-video outputs per clip (`generate.py`):**
  1. **Full frame RGB/EO:** `regular_full.mp4`, `eo_full.mp4` + `labels_full/frame_XXXX.txt`.
  2. **Cropped IR tile (`512x512`):** `ir.mp4` + `labels/frame_XXXX.txt` (static target-centered tile, zero resize and zero camera shake).

---

## Forest & Mountain Backgrounds (`20%` Equal 5-Way Split via `UsdGeom.PointInstancer`)

`background_mix` in `config.py` is split equally across 5 modes: **`sky` 20% / `horizon` 20% / `ground` 20% / `forest` 20% / `mountains` 20%**.

### Forest (`20%`) & Approach Angle (`0 - 30 deg` Toward Camera)

- **Approach angle (`generate.py`):** Every clip flies **toward the camera** within a **`0 - 30 deg`** LOS angle difference (`approach_los_deg` logged in `metadata.json`, `sharp_turn` suppressed, no parallel/sideways flybys).
- **Behind-drone / emerge placement (`sample_forest_layout()` in `rig.py`):** Trees are real **`5 - 15 m`** tall snapped/sunk `0.15 m` into `ground.at(x, y)` in two 50/50 placements and two 50/50 patterns:
  1. **`behind` (50%):** Trees spawn strictly behind the drone (`+8..22 m` past drone start) so the drone flies in front of / just above the tree backdrop.
  2. **`emerge` (50%):** Drone starts right at the `6..14 m` treetops and climbs out toward the camera.
  3. **`row` (50%):** `2` or `3` staggered rows (`4.5-7.5 m` spacing) forming a dense tree wall.
  4. **`scattered` (50%):** Loose natural clumps + solo trees splattered organically across the hillside behind the drone.
- **Real Sketchfab tree meshes:** `IsaacReplicatorBackend._init_forest_instancer()` loads [mountain_trees.usdz](file:///Users/egormac/Documents/skynet/python-simulator/app/datagen/assets_v2/meshes/trees/mountain_trees.usdz), auto-splits the multi-tree pack into individual prototypes (`pine`, `juniper`, `aspen`), grounds each at `z = 0`, and normalizes height to `1.0 m`. In IR, `/World/Forest` prims map to **`SEG_TREE = 2`** (`-1.5..+2.5 K`, cooler than rock and far cooler than the `+14..+38 K` drone).
- **Always-blue sky:** `daytime_sky_blue_equirect.png` (`UsdLux.DomeLight` at `intensity = 650`, blue tint `(0.58, 0.80, 1.0)`) stays clear sky blue from zenith to nadir.

### Mountains (`20%`)

- **Valley-to-peak framing (`generate.py`):** Unlike other modes (which place the camera on a high hill via `argmax`), `mountains` places the camera in a **valley (`argmin`)** and probes 16 azimuths at `1.8-2.8 km` to aim directly into the tallest Galilee ridge behind the drone.
- **Jagged rock crag instancer (`rig.py`):** `IsaacReplicatorBackend` builds 3 faceted Z-up rocky peak `UsdGeom.Mesh` prototypes (`/World/Mountains/Prototypes/{SpirePeak,RidgeWall,CliffMassif}`, canonical `100 m` height in limestone, sandstone, and slate) inside `/World/Mountains/CragInstancer`. `sample_mountain_layout()` places ~48 crags strictly **behind the drone** (`1.18x..1.95x` range, bases sunk `18 m` into slopes so they never float) and logs `mountain_peak_elev_deg` in `metadata.json`. Emptied on non-mountain clips (`0` GPU cost).

---

## Verified Inbound Drone-Toward-Camera Mode (`inbound.py` + `--verify-inbound`)

Close-range inbound verification enforces all real-footage Counter-UAS geometry and rendering checks and fails hard if any check fails:

1. **Flight geometry (`inbound.py`):**
   - Fixed level camera (`roll == 0`, `pitch in [0, 10] deg`, `HFOV in [40, 70] deg` via `tier1` `53.13 deg` wide optics).
   - Drone spawns at `R0 = 80 - 150 m`, lateral offset `<= 15 deg` off camera axis, velocity aimed at camera + `0 - 5 m` offset (`alpha in [0, 30] deg`, closing speed `|v|*cos(alpha) in [3, 10] m/s`, range strictly decreasing, bearing rate `< 3 deg/s`).
   - Drone body yaw tracks velocity (`< 15 deg` error) with `5 - 15 deg` forward nose-down pitch and subtle wobble.
2. **Clustered real trees + textured parallax ground (`rig.py`, `ir_composite.py`):**
   - `sample_inbound_forest_layout()`: `20 - 60` real Sketchfab trees (`5 - 15 m` tall) in clusters across `20 - 200 m` depth with trunks grounded at `z = ground - 0.15 m`.
   - `configure_near_ground()`: `64x64` height-noise displaced foreground mesh (`0 - 240 m`) textured with `terrain_grass_dirt.png` for visible ground parallax.
   - IR signatures: cold sky (`SEG_SKY`), textured grass/dirt ground (`make_ground_thermal_field()`), mid-grey canopy with per-leaf noise (`SEG_TREE = 2`, `sigma = 2.0 K`), slightly warmer trunks (`SEG_TREE_TRUNK = 3`), hot drone (`+14..+35 K`).
3. **Hard per-frame verification & frame extraction (`generate.py --verify-inbound`):**
   - Logs per-frame `inbound_metrics.csv` + summary `inbound_metrics.json`, aborts non-zero if any of the 10 checks fail, renders RGB (`regular_full.mp4`) + IR (`ir_full.mp4`), and extracts `verify_frames/{rgb,ir}_{000,050,100}.png`.
