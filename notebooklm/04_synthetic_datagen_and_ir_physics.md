# Chapter 04: Synthetic Data Generation & Thermal IR Physics

_Project: `python-simulator` | Commit: `f76633b766bd` | Analyzed files: `190`_

## First-Principles Synthetic Data Generation & Thermal IR Physics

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


---

## Authoritative Datagen & Isaac Sim Thermal Modeling Docs

### Source Doc: `app/datagen/docs.md`

# Datagen Implementation Notes

What to write, in what order, and how each piece is proven. The specification these notes build
against lives in `plan.md` (Part 2); the milestone gates live in `plan.md` (Part 1); the physics
derivations live in `implementation_guide.md`.

Generated artefacts go to `app/datagen/assets/` (`ground_z.npy`, `map_10km.usda`, `defog_lut.npz`).

---

## Current Vision System Flow (updated per milestone)

```
[A3 + B1 terrain_builder.py]                 [B2 assets.py]
   ground_z.npy  +  map_10km.usda               15 .glb meshes + 15 .json (+K hotspots)
         |                |                                   |
         v                v                                   v
+-------------------------------------------------------------------------------+
| [B3 rig.py: Camera Rig, Frustum Spawner & Rate-Limited PTZ]                   |
|   camera_optics() -> spawn_in_frustum() -> step_ptz() -> render_rig_frame()   |
+-------------------------------------------------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------------------------+
| [C1 + C2 generate.py: Dataset Clip Runner, 95 % Crop Check & Track Features]  |
|   1. sample_clip_spec()       -> stratified bucket (300..5000 m) & 50/20/15/15|
|   2. simulate_clip_frames()   -> retries if in_crop_ratio < 0.95              |
|   3. compute_track_features() -> speed, bob, flap_hz, hotspot count           |
|   4. write_clip_bundle()      -> eo.mp4, ir.mp4, labels.npz, metadata.json    |
|                                  + [A2 export_yolo.py] -> labels/frame_XXXX   |
+-------------------------------------------------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------------------------+
| [D1 + D2 generate.py --benchmark: Throughput & Stratified Pilot Gate]         |
|   1. benchmark_throughput() -> times 1 clip -> fps, 2k pilot h, 20k full h    |
|   2. audit_bucket_spans()   -> checks rendered px width vs optical formula    |
|   3. pilot_report()         -> verifies 5-bucket balance & writes report.json |
+-------------------------------------------------------------------------------+
```

- **Milestone A1** — Thermal IR frame synthesis (`ir_composite.py`)
- **Milestone A2** — Native-to-crop YOLO label mapper (`export_yolo.py`)
- **Milestone A3** — Terrain heightmap generation (`terrain_builder.py`)
- **Milestone B1** — Terrain 3D mesh & biome USD export (`terrain_builder.py`)
- **Milestone B2** — Sketchfab downloader & `+K` hotspot applier (`assets.py`)
- **Milestone B3** — Camera rig, frustum spawn & PTZ tracker (`rig.py`)
- **Milestone C** — Dataset clip runner, `>= 95 %` crop check & track features (`generate.py`)
- **Milestone D** — Throughput benchmark & stratified pilot gate (`generate.py --benchmark`)

---

## Milestone A — local modules (no Isaac)

Three modules, none of which import Isaac, all runnable in the uv env. Gate for the milestone:
`uv run pytest` green **and** one synthetic IR frame you can look at.

---

## Milestone A1 — Thermal IR frame synthesis (`ir_composite.py`)

You are not rendering heat, you are computing it. The renderer supplies four geometry buffers and
heat is a function of them.

**Inputs**

| Argument | Shape / type | Source |
| --- | --- | --- |
| `aovs["instance_segmentation"]` | `(H, W)` int | IR render product |
| `aovs["normals"]` | `(H, W, 3)` float | IR render product |
| `aovs["distance_to_image_plane"]` | `(H, W)` float, metres | IR render product |
| `aovs["motion_vectors"]` | `(H, W, 2)` float | IR render product |
| `cfg` | `DatagenConfig` | `config.py` |
| `sun` | `{elevation_deg, azimuth_deg, t_amb_k}` | per-clip lighting sample |
| `materials` | `{instance_id: (epsilon, delta_t_k)}` | `assets.py` table |
| `rng` | `np.random.Generator` | seeded per clip |

**Output:** `ir_u8` `(H, W)` uint8, plus `ir_temp` `(H, W)` float32 when `debug=True`.

**Order of operations — do not reorder.**

```
1. background    cos_inc  = clip(dot(n_hat, sun_dir), 0, 1)
                 t_bg     = t_amb + dT_solar(elevation) * cos_inc + dT_inertia(material)

2. targets       for each instance id:  t[seg == id] = t_amb + delta_t_k

3. attenuation   beta = 3.912 / visibility_m
                 tau  = exp(-beta * depth)
t    = tau * (epsilon * t + (1 - epsilon) * t_amb) + (1 - tau) * t_amb
                 # emitted + reflected-ambient, then the air path

4. sensor noise  t += N(0, netd_k^2) + fpn      fpn fixed per clip, not per frame

5. display map   u8 = round(255 * clip((t - t_min) / (t_max - t_min), 0, 1)^gamma)

6. shimmer       only if focal_mm >= 300: whole-frame warp of u8
```

**Why this order**

- Noise in step 4, not step 5. Noise added to the 8-bit image scales with brightness, so the
  bright target gets noisier than the sky. In kelvin, 50 mK is 50 mK everywhere.
- Fixed gain in step 5. Real cameras auto-gain per scene, which normalises target-vs-background
  contrast; do that here and class cues change clip to clip.
- Step 1 is what produces the dawn/dusk crossover. At zero sun elevation the solar term vanishes
  and rock converges on air temperature, so no special case is needed.

**Invariants**

- Noise is added in kelvin, never after the 8-bit mapping.
- Masks are consumed at IR resolution only (`plan.md` §3.5).
- Internal dtype float32; only the final buffer is uint8.

**Acceptance tests** — synthetic 5-actor fixture: quad, fixed-wing, decoy, bird, empty sky.

1. Output shape `(H, W)` and dtype uint8.
2. A rotor pixel is brighter than a bird-torso pixel (`+35 K` vs `+12 K`).
3. Sky is darker than sunlit ground at `elevation_deg = 55`.
4. At `elevation_deg = 0`, `|t_rock - t_air| < 2 K` (thermal crossover).
5. Noise std in the temperature domain is within 20 % of `netd_k`.
6. Same seed gives bit-identical output; a different seed differs.

### Concepts this module covers (plain language)

- **Temperature vs. brightness.** A thermal camera does not measure "hot" or "cold", it measures
  incoming infrared energy (radiance). Radiance grows roughly with `T^4`, so small temperature
  differences at 300 K are still easily visible. We compute in kelvin because that is the physical
  quantity; the 0-255 image is produced only at the very end.
- **Emissivity, `epsilon`.** No real surface is a perfect radiator. A matte black motor bell emits
  nearly everything it has (`epsilon = 0.95`); polished metal emits little. Whatever a surface does
  not emit, it reflects from its surroundings.
- **The `(1 - epsilon)` term.** This is why the formula has two parts: `epsilon * T` is what the
  surface emits, `(1 - epsilon) * T_amb` is the room it reflects. Without that second part, a rock
  at air temperature would read 8 % colder than the air, which is wrong — and the dawn crossover
  test fails.
- **Solar heating and the crossover.** A sunlit face warms by `cos(angle to the sun)` times the sun
  elevation. At dawn and dusk the elevation term goes to zero, so rock, wadi floor and air all
  converge on the same temperature. That single line is the whole thermal-crossover feature.
- **Beer-Lambert extinction.** Air absorbs and scatters IR along the path: `tau = exp(-beta * d)`.
  `beta = 3.912 / visibility` means "if visibility is 20 km, a target at 20 km is 2 % visible".
  This is why a 4 km drone is dimmer than a 500 m drone even at the same temperature.
- **NETD (noise equivalent temperature difference).** The smallest temperature change the sensor can
  see, here 50 mK. Sensor noise is modelled as a Gaussian of that width — added in kelvin, so it is
  equally strong on the cold sky and on the white-hot rotor.
- **FPN (fixed-pattern noise).** Every pixel has a small permanent offset of its own, like a dirty
  lens. It is constant for the whole clip, not refreshed per frame, which is exactly how real
  microbolometers behave.
- **Fixed gain vs. AGC.** Real thermal cameras constantly rescale the image so the scene fills
  0-255 (auto-gain). That makes a dim target look the same as a bright one. We pin `t_min`, `t_max`
  and `gamma` for the whole run, so "brighter pixel" always means "hotter object" — the class cue
  survives.
- **White-hot mapping.** `u8 = 255 * clip((T - t_min) / (t_max - t_min), 0, 1) ^ gamma`. Hue is not
  information here: white = hot, black = cold, nothing else. `gamma < 1` lifts the dark end so cold
  background texture stays visible.
- **Why the sky is special-cased.** The depth buffer returns infinity for sky, so `tau = 0` and the
  formula would return air temperature — a bright grey sky. Real clear sky is much colder than the
  air, so sky pixels get `t_amb - 20 K` directly. This is a modelling choice, not physics.


---

## Milestone A2 — Native-to-crop YOLO label mapper (`export_yolo.py`)

Turns one ground-truth table per clip into one plain-text snapshot per frame. It touches no
pixels, detects nothing and tracks nothing: every row is converted independently, and the only
thing linking frames is `track_id`, which is dropped on the way out.

**Why it exists.** `labels.npz` stores boxes as fractions of the *native* raster (1920x1080,
1280x1024). Training images are a centred square crop, so Ultralytics has to be told where the
object is **on that crop**. Every box is rewritten against the crop's origin and size.

**Input:** `labels.npz` (`frame, class_id, cx, cy, w, h, track_id, occluded`), `cfg`, modality.
**Output:** `<clip>/labels/frame_XXXX.txt`, one line per box:

```
class_id cx cy w h
```

Five fields, space-separated, no header, no commas, six decimals. A frame with no boxes gets a
zero-byte file: Ultralytics distinguishes a missing label file from an empty one.

### The crop window

The crop is centred, so its top-left corner is half of what gets cut away:

```
ox = (W - C) / 2
oy = (H - C) / 2
```

| Sensor | Native `W x H` | Crop `C` | `ox` | `oy` |
| --- | --- | --- | --- | --- |
| Tier 1 EO | 1920 x 1080 | 1024 | 448 | 28 |
| Tier 1 IR | 640 x 512 | 512 | 64 | 0 |
| Tier 2 EO | 2560 x 1440 | 1024 | 768 | 208 |
| Tier 2 IR | 1280 x 1024 | 1024 | 128 | 0 |

Every margin is even, so the crop never lands on a half pixel. `crop_origin()` raises rather than
rounding if that ever stops being true — a half-pixel shift moves every box forever, and no
downstream test would ever name it.

### The transform

```
cx' = (cx * W - ox) / C
cy' = (cy * H - oy) / C
w'  = (w  * W)     / C
h'  = (h  * H)     / C
```

That is the whole mapping: subtract where the crop starts, divide by how big it is. No rotation,
no perspective, no resampling — one offset and one scale per axis, which makes it exactly
invertible.

**No resize.** Every pixel keeps its original angular size, so `mrad/px` is unchanged and the
pixel-size arithmetic in `plan.md` §5.1 still describes the training image. A 4 px drone stays
4 px because they are the same pixels, not because anything was scaled.

**The centre is the fixed point.** Put `cx = 0.5` in: `(0.5 * W - (W - C)/2) / C = 0.5` for every
sensor. That is the invariant the tests check, and it is what catches any sign or offset error.

**The fraction is not fixed.** `w' = w * W / C` and `W > C`, so the box's *share* of the image
grows even though its pixel width does not. `0.040` of 1280 is 51.2 px; 51.2 / 1024 = `0.050`.

### Worked example — Tier 2 IR

```
native 1280x1024, crop 1024, ox 128, oy 0
quad at cx 0.240, cy 0.510, w 0.040, h 0.038

cx: 0.240 * 1280 = 307.2 px -> (307.2 - 128) / 1024 = 0.175000
cy: 0.510 * 1024 = 522.2 px -> (522.2 -   0) / 1024 = 0.510000
w : 0.040 * 1280 =  51.2 px ->  51.2 / 1024        = 0.050000
h : 0.038 * 1024 =  38.9 px ->  38.9 / 1024        = 0.038000

written line:  0 0.175000 0.510000 0.050000 0.038000
```

`cy` and `h` pass through untouched because the IR raster is already 1024 tall, so `oy = 0` and
`H = C`.

### Drop rules, in this order

1. **invalid** — non-finite, zero or negative size.
2. **outside** — the box *centre* falls outside the crop rectangle.
3. **too_small** — after clipping, the visible box is under `2 px` on either axis.

Order matters. The centre decides membership *before* clipping, because a box whose middle is
outside the crop describes an object the training image does not really contain. The size test
runs *after* clipping, because clipping is what removes pixels: a box clipped to a 1.5 px sliver
is label noise, not a small object.

**The recentring rule.** Clipping changes which pixels exist, so the label must describe the box
that survived, not the box that was rendered:

```
Tier 1 EO, ox 448, box cx 0.240 w 0.040
  native   422.4 .. 499.2   (76.8 px wide, 25.6 px left of the crop)
  clipped  448.0 .. 499.2   (51.2 px wide)
  cx'      (473.6 - 448) / 1024 = 0.025
  w'       51.2 / 1024          = 0.050

unclipped it would have been cx' 0.0125, w' 0.075 — both describe pixels that were thrown away.
```

**Every drop is counted.** Three counters per clip, printed to stdout, so a 20 % loss rate cannot
go unnoticed:

```
000123  tier2/ir  180 frames
  boxes in        184
  written         181
  dropped outside   2
  dropped < 2 px    1
```

### One owner for the crop origin

`crop_origin()` is imported by the pixel crop in `generate.py`; neither stage recomputes
`(W - C) / 2`. Two copies of that formula can disagree by one pixel, and the result is valid
files, valid images, and every box silently misaligned — visible only as unexplained recall loss
after training.

### Acceptance tests

25 tests in `app/test/test_export_yolo.py`:

- origin table matches all four sensors; upscale, half-pixel and non-positive crops are rejected
- `(0.5, 0.5)` stays `(0.5, 0.5)` for all four sensors (centre invariance)
- round trip: remap then invert returns the original box to `1e-12`
- edge clipping recentres on the visible extent and uses only surviving pixels
- centre outside, and centre exactly on the far edge, are dropped and counted
- sub-2 px and non-finite boxes are dropped and counted
- text format: five fields, six decimals, trailing newline, integer class id
- frames with no boxes get zero-byte files; frames absent from the npz still get files
- npz path and column mapping produce byte-identical output; output is deterministic
- frame index beyond `n_frames` is rejected

### Concepts this module covers (plain language)

- **Normalised coordinates.** A YOLO box is stored as fractions of the image, `cx = 0.5` means
  "middle". That is why the same label works at 640 px and 2560 px.
- **The transform is affine.** Moving from the full frame to the crop is one scale plus one offset
  per axis. No rotation, no perspective — so the same four numbers describe it exactly, and it is
  invertible.
- **Why crop and not resize.** Cropping keeps each pixel's field of view, so "a 0.45 m drone is 4 px"
  stays true. Resizing averages pixels, changes that number, and makes the size rules in `plan.md`
  §5.1 meaningless.
- **Why the fraction grows while the pixel count does not.** The object still covers 51 pixels,
  but the ruler it is measured against shrank from 1280 to 1024, so its share went from 4 % to 5 %.
  Same object, different denominator.
- **Why boxes get dropped.** A box whose centre falls outside the crop describes pixels that no
  longer exist in the training image. Keeping it teaches the model to detect things it cannot see.
  The same rule kills boxes below 2 px, because their centre is noise.
- **Why clipping needs a second centre.** YOLO's `cx, cy` are the centre of the box *as drawn*.
  Once the crop deletes part of the box, the drawn box is smaller and its centre moves. Copying the
  original centre would place the box off to one side of the pixels it claims.

---

## Milestone A3 — Terrain heightmap generation (`terrain_builder.py`)

Builds the ground once, bakes it to disk, and answers "how high is the ground here" with an array
lookup. The USD export stays in Milestone B because it needs `pxr`; this half is pure NumPy and
runs anywhere.

**Why baked, not per clip:** regenerating terrain costs seconds per clip and is the main
throughput killer (`plan.md` §1.2.1). Per-clip variation is sector, lighting and scatter — not
geology.

**Output:** `app/datagen/assets/ground_z.npy` `(1000, 1000)` float32 metres, plus
`ground_z.json` (sidecar with the extent, so `load()` cannot guess wrong) and a stats printout.

### Pipeline, in order

```
1. ridged multifractal   6 octaves, lambda_0 4096 m, lacunarity 2, gain 0.5
2. N-S ridge             one dominant crest, meandering +/-1.5 km, amplification only
3. eastern plateau       smooth uplift on the +x half
4. wadi carve            domain-warped centreline, 20-60 m deep
5. terracing             20-38 deg mid-slopes, step 8-15 m, floors and cliffs untouched
6. rescale               floor 0 m, peaks 850 m
```

### 1. The noise

Everything is built from one primitive: smooth value noise on a 256 x 256 lattice.

```
value(x, y) = bilerp( lattice[floor(x), floor(y)] ... ,
                    smoothstep(frac(x)), smoothstep(frac(y)) )

smoothstep(t) = t*t*(3 - 2*t)
```

`floor` gives the cell, `frac` gives the position inside it, `smoothstep` makes the blend flat at
both ends so octaves do not show grid seams. The lattice wraps every 256 cells — invisible,
because the lowest frequency used is 4096 m and the map is 10 km.

### 2. Ridged multifractal

```
n_o     = value(x / lambda_o, y / lambda_o)      lambda_o = 4096 / 2^o
ridge_o = (1 - |2*n_o - 1|)^2
z       = sum over o of  gain^o * ridge_o * weight_o
weight  = clip(2*ridge_o, 0, 1)
```

`1 - |n|` turns smooth noise into sharp creases: wherever the noise crosses its midpoint, the
absolute value has a corner, and the corner becomes a ridgeline. Squaring sharpens the crest.
The `weight` feedback halves detail inside valleys, so ridges read as ridges instead of uniform
rubble.

Six octaves give detail from 4096 m down to 128 m:

```
o:        0     1     2     3     4     5
lambda: 4096  2048  1024   512   256   128   metres
gain:   1.00  0.50  0.25  0.13  0.06  0.03
```

### 3. Ridge, plateau

```
crest_x(y) = 1500*sin(2*pi*y / 11000) + 500*noise(y)
crest      = exp(-0.5 * ((x - crest_x) / 1400)^2)
plateau    = smoothstep((x - 250) / 4500)

z = z * (1 + 0.85*crest) + 0.30*850*plateau
```

This is what makes one north-south limestone ridge dominate instead of the map being uniform
noise, and lifts the east side into the terraced plateau described in §1.2.1.

### 4. Wadi carve

Two valleys. The centreline is a slow sine (period 2.6 x half-extent) plus a low-frequency warp
in both axes, so it meanders instead of being a clean curve:

```
centre = offset + 900*sin(2*pi*y / 13000 + phase)
warp   = 300 * (2*value(x/4500, y/4500) - 1)
d      = x - centre + warp

z -= depth * exp(-0.5*(d/sigma)^2) + 0.35*depth * exp(-0.5*(d/(4*sigma))^2)
```

`depth` is drawn in `20..60 m` and `sigma` in `80..160 m`. The narrow Gaussian is the channel; the
broad one (4x sigma, 35 % of the depth) guarantees the wadi band is the lowest ground on the map,
so the `0 m` end of the rescale lands on the valley floor rather than on a random dip.

### 5. Terracing

Only mid-slopes are quantised — cliffs stay cliffs and floors stay flat:

```
slope = degrees(arctan(hypot(dz/dx, dz/dy)))

alpha = smoothstep((slope - 20) / 4) * (1 - smoothstep((slope - 34) / 4))
z     = z + alpha * (floor(z / step) * step - z)
```

`alpha` is a raised-cosine window: `0` below 20 deg, `1` between 24 and 34 deg, `0` again above
38 deg. `step` is drawn once per map in `8..15 m`. On Mediterranean hillsides the terraces are
agricultural, and they matter here because they create flat facets that catch the sun at
different angles — realistic thermal clutter at 1-3 km.

### 6. Rescale

```
z = relief_min + (z - z.min()) * (relief_max - relief_min) / (z.max() - z.min())
```

Two passes: one before the wadi (so the carve has something in metres to cut), one at the end
(so the final relief is exactly `0..850 m` regardless of what the terraces did to the extremes).

### Lookup

```
fx = clip((x + half_extent) / spacing, 0, nx - 1)
fy = clip((y + half_extent) / spacing, 0, ny - 1)

h = (1-tx)(1-ty)*z[iy,   ix  ] + tx(1-ty)*z[iy,   ix+1]
  + (1-tx) ty  *z[iy+1, ix  ] + tx ty  *z[iy+1, ix+1]

agl(x, y, z) = z - h
```

**Why bilinear and not nearest:** the grid spacing is ~10 m. Nearest-neighbour snaps to one
vertex, so the returned height can be off by half a cell — about 5 m — and drones fly at 15 m AGL.
That is a 33 % error on the quantity every spawn and collision check uses.

Outside the grid, coordinates clamp to the nearest edge. The world is pinned to +/-5 km, so a
query outside it is a bug upstream, not a case to interpolate.

### Numbers from the actual build

```
shape            1000 x 1000   float32
spacing          10.0103 m     (1000 vertices over 10 km; the extent is pinned, so spacing follows)
relief           0.0 .. 850.0 m
terrace step     10.86 m
wadis            40.5 m deep / 156 m sigma, 58.0 m deep / 105 m sigma
slope p50 / p95  12.1 / 28.9 deg
mid-slope share  19.7 %         (the band the terraces act on)
build time       0.46 s
```

1000 vertices over 10 km is 10.01 m, not exactly 10. The extent is the pinned quantity and the
spacing is derived, so the grid stays inside the world bounds.

### Acceptance tests

17 tests in `app/test/test_terrain_builder.py`:

- shape, dtype, `min == 0`, `max == 850` within 1 m, no NaN or inf
- same seed identical, different seed different
- default `DatagenConfig` gives `(1000, 1000)` and ~10 m spacing
- `at()` matches a hand-computed bilinear value on a 3x3 patch
- `at()` reproduces a tilted plane exactly, and accepts arrays
- `at()` clamps outside the grid; `agl()` positive above and negative below
- save/load round trip keeps the array and the extent
- `_terrace` snaps mid-slopes to multiples of the step and leaves flat ground untouched
- `_carve_wadis` cuts at least 20 m and leaves most of the map untouched
- lattice is reproducible and inside `[0, 1]`; a 4-vertex grid is rejected
- hillshade is uint8 and flat ground has one shading value

### Concepts this module covers (plain language)

- **Noise as a building block.** `value(x, y)` returns a smooth pseudo-random number, the same
  number every time for the same point. Everything else is that function, stacked and reshaped.
- **Octaves / fBm.** Add several copies of the noise at doubling frequency and halving amplitude.
  Low octaves make continents, high octaves make rubble. That sum is "fractal Brownian motion".
- **The ridged trick.** Ordinary noise peaks are rounded. Taking `1 - |noise|` turns the
  zero-crossings into sharp creases, which is what limestone ridges look like. Squaring sharpens
  the crest further.
- **Domain warping.** Instead of drawing a straight valley, offset the sampling coordinates by
  another noise field. The valley then wanders. Same idea as bending a photo before sampling it.
- **Quantisation = terracing.** `floor(z / step) * step` snaps elevation to flat steps. Blend it
  in only on mid-slopes, or you get stairs on the cliffs too.
- **Bilinear interpolation.** A heightmap is samples at grid points, so asking "what is the ground
  height here" needs interpolation between four neighbours. Nearest-neighbour rounds to the
  closest vertex: at 10 m spacing that is up to 5 m of error, which matters for a drone at 15 m
  AGL. Bilinear weights the four corners by distance and is exact for a flat surface.
- **Baking beats recomputing.** Generate once, save the grid to disk, load it read-only
  afterwards. Every later stage gets a free `O(1)` lookup instead of a raycast or a regeneration.

---

## Milestone A gate

```bash
uv run pytest app/test/ -q
python -m app.datagen.ir_composite --demo --out /tmp/ir_demo.png
python -m app.datagen.export_yolo --demo
python -m app.datagen.terrain_builder --demo --out /tmp/terrain_demo.png
```

Pass condition: tests green, the quad reads white-hot with merged hotspots at range while the
bird reads as a dim uniform blob, the YOLO demo reports the expected drops, and the hillshade
shows one dominant N-S ridge with a wadi band and terraced mid-slopes.

---

## Milestone B1 — Terrain 3D mesh & biome USD export (`terrain_builder.py`)

Without B1, Isaac Sim only has a flat spreadsheet of numbers (`ground_z.npy`) and nothing 3D to
put under the camera. B1 turns that height table into the 3D Galilee mountain stage
(`app/datagen/assets/map_10km.usda`) that the EO camera renders and that gives the IR camera its
ground `normals` and `depth_m` buffers.

### What `(row, col)` means in `ground_z.npy`

`ground_z.npy` is a `1000 x 1000` spreadsheet of heights:

1. **`col` (`0..999`) = how many 10 m steps East (`x`):** `col = 0` is `-5000 m` (West),
   `col = 500` is `0 m` (centre), `col = 999` is `+5000 m` (East).
2. **`row` (`0..999`) = how many 10 m steps North (`y`):** `row = 0` is `-5000 m` (South),
   `row = 999` is `+5000 m` (North).
3. **`ground_z[row, col]` = the height `z` in metres at that spot:**

```
             col=0 (West)     col=1 (+10 m)    col=2 (+20 m)
row=0 (South)   120 m            125 m            140 m
row=1 (+10 m)   118 m            130 m            155 m
```

So cell `(row=1, col=2)` becomes the 3D point `(x = -4980, y = -4990, z = 155)`.

### How the height array becomes a 3D mesh (`map_10km.usda`)

1. **Turn every array cell `(row, col)` into a 3D point `(x, y, z)`:**
   ```
   x = -5000 + col * 10.01
   y = -5000 + row * 10.01
   z = ground_z[row, col]
   ```
2. **Connect every `2 x 2` square of points into 2 triangles:**
   ```
   v00 (row, col) ------ v10 (row, col+1)
         |             /        |
         |           /          |
   v01 (row+1,col) ----- v11 (row+1,col+1)

   triangle 1 = (v00, v10, v11)
   triangle 2 = (v00, v11, v01)
   ```
3. **Write those points + triangles into `map_10km.usda`:**
   - `VisualMesh` uses the fine grid with vertex normals and biome RGB colors.
   - `ColliderMesh` uses a decimated stride (`PhysicsCollisionAPI`) so PhysX collision is `16x`
     faster.

### How rocky, earth, and wadi zones get applied automatically

Height `z` and slope angle `slope_deg` classify every vertex without hand-painting:

| Zone | Rule from `ground_z.npy` | EO look (RGB vertex color) | IR behavior (`epsilon`, `inertia_k`) |
| --- | --- | --- | --- |
| **1. Bare limestone rock (`2`)** | `slope > 28 deg` or `z > 500 m` | Pale grey-tan cliff rock | Holds daytime heat (`inertia +8 K`, `eps 0.90`) |
| **2. Terraced earth & scrub (`1`)** | `10..28 deg` mid-slopes | Olive-brown soil & scrub | Medium warmth (`inertia +4 K`, `eps 0.94`) |
| **3. Wadi floor & vegetation (`0`)** | `z < 120 m` and `slope < 12 deg` | Dark green-brown valley floor | Coolest zone (`inertia +1 K`, `eps 0.96`) |

### The 3 functions added in B1 (with 4-5 line pseudocode)

#### 1. `triangulate_grid(ground, stride=1)`
Turns the 2D height array (`ground.z`) into 3D vertex coordinates, triangle indices, and surface
normals:

```python
z_sub = ground.z[::stride, ::stride]
x, y  = meshgrid(linspace(-5000, 5000, cols), linspace(-5000, 5000, rows))
points = stack([x, y, z_sub], axis=-1).reshape(-1, 3)
# split each (row, col) grid square into 2 triangles: (v00,v10,v11) and (v00,v11,v01)
faces  = stack([v00, v10, v11, v00, v11, v01], axis=-1).reshape(-1, 3)
```

#### 2. `classify_biomes(ground, stride=1)`
Assigns rock (`2`), terraced earth (`1`), or wadi floor (`0`) to every vertex and computes lit RGB
colors:

```python
slope = _slope_deg(ground.z, ground.spacing_m)
is_rock = (slope > 28.0) | (ground.z > 500.0)
is_wadi = (ground.z < 120.0) & (slope < 12.0) & (~is_rock)
biome   = where(is_rock, 2, where(is_wadi, 0, 1))  # 2=rock, 1=earth, 0=wadi
rgb     = BIOME_PALETTE[biome] * (0.35 + 0.65 * hillshade(ground.z, spacing)[..., None] / 255.0)
```

#### 3. `export_terrain_usd(ground, out_path, visual_stride=1, collider_stride=4)`
Writes both `/World/Terrain/VisualMesh` and `/World/Terrain/ColliderMesh` into
`app/datagen/assets/map_10km.usda`:

```python
v_pts, v_faces, v_norms = triangulate_grid(ground, stride=visual_stride)
c_pts, c_faces, _       = triangulate_grid(ground, stride=collider_stride)
_, v_rgb                = classify_biomes(ground, stride=visual_stride)
write_usd_stage(out_path, visual=(v_pts, v_faces, v_norms, v_rgb), collider=(c_pts, c_faces))
return out_path
```

### How to view the 3D mesh

```bash
uv run python -m app.datagen.terrain_builder --export-usd
open app/datagen/assets/map_10km.usda
uv run python -m app.datagen.terrain_builder --demo --out /tmp/terrain_biome_demo.png
```

- **macOS QuickLook:** `open app/datagen/assets/map_10km.usda` (or press `Spacebar` in Finder)
  spins and zooms the 3D mountain mesh directly.
- **Blender:** `File -> Import -> Universal Scene Description (.usd / .usda)`.
- **2D biome map:** `/tmp/terrain_biome_demo.png` shows the limestone rock ridges (`15.9 %`),
  terraced earth (`79.9 %`), and wadi floor (`4.2 %`).

### Acceptance tests

4 new tests in `app/test/test_terrain_builder.py` (21 total):

- `triangulate_grid()` produces exact vertex/triangle counts and `stride=4` cuts triangles by `16x`
- `classify_biomes()` separates all 3 zones (`BIOME_WADI`, `BIOME_EARTH`, `BIOME_ROCK`) with RGB in `[0, 1]`
- `export_terrain_usd()` writes valid `#usda 1.0` with `VisualMesh`, `ColliderMesh`, `PhysicsCollisionAPI`, and `primvars:displayColor`
- `export_terrain_usd()` rejects `collider_stride < visual_stride`

### Concepts this module covers (plain language)

- **Triangulation of a grid.** A 3D renderer draws triangles, not height tables. Every `2 x 2`
  square of adjacent `(row, col)` cells is cut diagonally into 2 triangles.
- **Visual mesh vs. collider mesh.** The camera needs fine triangles so distant ridgelines do not
  look blocky. Physics collision only checks whether a drone hit the mountain, so taking every 4th
  point cuts the triangle count by `4 x 4 = 16x` with negligible height error.
- **Procedural biome splatting.** Instead of painting textures by hand, height and slope angle
  decide whether a point is cliff rock, terraced soil, or valley floor.

---

## Milestone B2 — Sketchfab downloader & `+K` hotspot applier (`assets.py`)

Every 3D model in `app/datagen/assets/meshes/<class_name>/<slug>.json` defines **one dark base
temperature** (`base_material.delta_t_k`) for the whole mesh, plus a list of **3D local hotspot
positions** (`offset_norm = [dx, dy, dz]` in unit-span coordinates `[-0.5, +0.5]`) and their
temperature boost `delta_t_k` (`+K`).

Larger `delta_t_k` in the JSON raises the surface kelvin at that position before Beer-Lambert
attenuation and White-Hot mapping, so that spot shines brighter in the processed IR image — with
zero Blender mesh splitting required.

### JSON structure (`app/datagen/assets/meshes/<class_name>/<slug>.json`)

```json
{
  "slug": "meshy_tail_fiber_fpv",
  "name": "[Meshy] Tail FPV Optic Fibre Drone",
  "class_name": "quad",
  "class_id": 0,
  "sketchfab_uid": "0f037de4489b4c6eaae3edc4d9ae23b2",
  "mesh_file": "meshy_tail_fiber_fpv.glb",
  "span_range_m": [0.45, 1.0],
  "base_material": { "seg_id": 111, "epsilon": 0.86, "delta_t_k": 2.0 },
  "hotspots": [
    { "name": "motor_fl", "offset_norm": [ 0.32,  0.32, 0.02], "radius_norm": 0.08, "delta_t_k": 33.0, "epsilon": 0.95 },
    { "name": "motor_fr", "offset_norm": [ 0.32, -0.32, 0.02], "radius_norm": 0.08, "delta_t_k": 33.0, "epsilon": 0.95 },
    { "name": "motor_rl", "offset_norm": [-0.32,  0.32, 0.02], "radius_norm": 0.08, "delta_t_k": 33.0, "epsilon": 0.95 },
    { "name": "motor_rr", "offset_norm": [-0.32, -0.32, 0.02], "radius_norm": 0.08, "delta_t_k": 33.0, "epsilon": 0.95 },
    { "name": "battery_esc", "offset_norm": [0.0, 0.0, 0.03], "radius_norm": 0.10, "delta_t_k": 11.0, "epsilon": 0.92 }
  ]
}
```

### The projection + stamping math

```
1. scale to span_m     (dx, dy, dz) = offset_norm * span_m
                       r_m          = radius_norm * span_m

2. project to 2D IR    u_px = u_center + (dy_rot * focal_px) / depth_m
                       v_px = v_center - (dz_rot * focal_px) / depth_m
                       r_px = max((r_m * focal_px) / depth_m, 0.75)

3. stamp in kelvin     mask      = (seg == base_seg_id)
                       d2        = (u - u_px)^2 + (v - v_px)^2
                       t[mask]  += delta_t_k * exp(-0.5 * d2 / r_px^2)
```

Because step 3 only indexes `t[mask]`, a hotspot never leaks outside the mesh silhouette onto the
sky or ground.

### All 15 generated model configs on disk

| Class | Count | Files in `app/datagen/assets/meshes/<class>/` | Base `+K` | Peak `+K` |
| --- | --- | --- | --- | --- |
| `quad` | 8 | `fpv_drone_5part`, `fpv_kamikaze_lowpoly`, `combat_fpv_rpg7`, `meshy_tail_fiber_fpv`, `rodin_long_fiber_fpv`, `fpv_drone_lod_3k`, `vampire_babayaga` (6-motor hex), `fpv_dron_nonstop` | `+2.0..2.5 K` | `+35.0..37.0 K` |
| `fixed_wing` | 4 | `lancet_zala52_lowpoly`, `lancet_detailed`, `leleka_100` (tail pusher), `orlan_10` (nose engine) | `+2.0 K` | `+60.0 K` |
| `decoy` | 1 | `decoy_balloon_reflector` (zero hotspots) | `+8.0 K` | `+8.0 K` |
| `bird` | 2 | `bird_flying_lowpoly`, `flying_seagull` (`2-6 Hz` flap) | `+1.0 K` | `+12.0 K` |

### Sketchfab `.glb` downloader via API token

Sketchfab's `v3/models/<uid>/download` endpoint requires a free account API token (`HTTP 401`
without it). Copy your token from `https://sketchfab.com/settings/password` and run the download
command below; it pulls the Sketchfab `.glb` archives into `app/datagen/assets/meshes/<class>/`
next to each `<slug>.json`. Curated model table and URLs live in `app/datagen/sketchfab_models.md`.

### Commands

```bash
uv run python -m app.datagen.assets --download --token <YOUR_SKETCHFAB_API_TOKEN>
```

### Acceptance tests

5 tests in `app/test/test_assets.py`:

- all 15 custom JSONs exist on disk and match `CLASS_IDS` + `SPAN_RANGES_M`
- increasing `delta_t_k` (`+K`) in a model's JSON makes the processed IR pixel strictly brighter
- hotspots are clamped to `seg == base_seg_id` and never bleed onto sky or ground pixels
- thermal peak hierarchy holds: fixed-wing (`+60 K`) > quad (`+35 K`) > bird (`+12 K`) > decoy (`+8 K`)
- `project_hotspots()` scales pixel spread linearly with `1 / depth_m` and clamps `radius_px >= 0.75`

### Concepts this module covers (plain language)

- **Why stamp `+K` by position instead of splitting 3D meshes.** Many downloaded models (especially
  AI-generated ones like `[Meshy]` and `[Rodin]`) are a single fused mesh where the motors and
  frame share one surface. Defining hotspots as 3D points `(dx, dy, dz)` with a `+K` boost lets any
  single-piece mesh work out of the box without opening Blender.
- **Unit-span coordinates (`offset_norm`).** Hotspot coordinates are stored for a `1.0 m` object
  (`-0.5` to `+0.5`). Multiplying by `span_m` at spawn time moves the 4 motor hotspots to the exact
  arm tips whether the quad is `0.45 m` or `1.00 m`.
- **Why hotspots cannot bleed onto the sky.** The Gaussian heat bump is added only to pixels where
  `seg == base_seg_id`. Even if `radius_px` is wider than a thin carbon arm, sky and ground pixels
  around the arm are untouched.
- **Why `+K` is added before Beer-Lambert, not after.** Adding `+K` to the surface temperature means
  atmospheric fog (`tau = exp(-beta * d)`) dims the hotspot naturally with distance, and White-Hot
  maps the attenuated kelvin into `0..255` brightness.

---

## Milestone B3 — Camera rig, frustum spawn & PTZ tracker (`rig.py`)

Without B3, we have the mountain map (B1), the drone meshes + `+K` hotspots (B2), the IR compositor
(A1), and the YOLO label mapper (A2), but nothing that places the drone inside the camera's view,
slews the camera across frames, and connects the render buffers to A1 and A2. B3 is that glue.

### The 4 functions coded in B3 (with 4-5 line pseudocode)

#### 1. `camera_optics(cfg, modality, focal_mm)`
Computes the lens field of view (`fov_x_rad`, `fov_y_rad`), pixel focal length (`focal_px`),
angular pixel size (`ifov_mrad`), and crop-window FOV from the tier resolution and zoom lens:

```python
width_px, height_px = cfg.native_res(modality)
fov_x_rad = 2.0 * arctan(sensor_width_mm / (2.0 * focal_mm))
focal_px  = (width_px / 2.0) / tan(fov_x_rad / 2.0)
ifov_mrad = 1000.0 * fov_x_rad / width_px
return Optics(width_px, height_px, fov_x_rad, fov_y_rad, focal_px, ifov_mrad)
```

#### 2. `spawn_in_frustum(ground, ptz, optics, bucket_m, bg_mode="sky")`
Places the target inside the central `70 %` of the training-crop view cone at a distance `r_m` in
`bucket_m` (`300..5000 m`), and clamps altitude at least `15 m` above `ground.at(x, y)`:

```python
r_m = rng.uniform(bucket_m[0], bucket_m[1])
d_yaw, d_pitch = rng.uniform(-0.35 * optics.crop_fov_rad, +0.35 * optics.crop_fov_rad)
x, y  = ptz.cam_xyz[:2] + r_m * cos(ptz.pitch + d_pitch) * unit_vec(ptz.yaw + d_yaw)
z_ray = ptz.cam_xyz[2]  + r_m * sin(ptz.pitch + d_pitch)
z     = max(ground.at(x, y) + 15.0, z_ray)
```

#### 3. `step_ptz(ptz, target_xyz, dt_s, rng)`
Slews the camera pan/tilt toward the moving target with a real gimbal's max angular speed
(`max_rate_rad_s`), servo lag (`tau_lag_s`), and wind/tripod jitter:

```python
want_yaw, want_pitch, _ = look_angles(ptz.cam_xyz, target_xyz)
err_yaw  = wrap_pi(want_yaw - ptz.yaw_rad)
rate_yaw = clip(err_yaw / ptz.tau_lag_s, -ptz.max_rate_rad_s, +ptz.max_rate_rad_s)
jitter   = rng.normal(0.0, ptz.jitter_rad, size=2)
return ptz.with_angles(ptz.yaw_rad + rate_yaw * dt_s + jitter[0], ...)
```

#### 4. `render_rig_frame(backend, ptz=, eo_optics=, ir_optics=, actors=, sun=, rng=)`
Reads the split AOVs (`EO_AOVS` on EO, `IR_AOVS` on IR), projects each actor's 3D `+K` hotspots via
B2 (`project_hotspots`), runs A1 (`compose_ir`), and checks whether the target stayed inside the
training crop window (`in_crop`):

```python
eo_rgb, _                     = backend.read_eo(ptz, eo_optics, actors, EO_AOVS)
seg, normals, depth_m, boxes  = backend.read_ir(ptz, ir_optics, actors, IR_AOVS)
spots_2d = [s for a in actors for s in project_hotspots(a.asset, span_m=a.span_m, ...)]
ir_u8, ir_temp_k = compose_ir(seg, normals, depth_m, sun=sun, hotspots=spots_2d, debug=True)
return RigFrame(eo_rgb, ir_u8, ir_temp_k, boxes, in_crop)
```

### Demo command

```bash
uv run python -m app.datagen.rig --demo --out /tmp/rig_demo.png
```

Runs a 10-frame smoke clip over `GroundZ` with a moving `meshy_tail_fiber_fpv` quadcopter in the
`300-800 m` bucket, slewing the PTZ camera each step and verifying `in_crop = 10/10`.

### Acceptance tests

9 tests in `app/test/test_rig.py`:

- zooming (`focal_mm` increase) narrows `fov_x_rad` and `ifov_mrad` and increases `focal_px`
- non-positive `focal_mm` is rejected
- `spawn_in_frustum()` places the target inside the training crop window and `>= 15 m` AGL across all 5 range buckets (`300-5000 m`)
- `step_ptz()` slews toward the target while obeying `max_rate_rad_s * dt_s`
- `render_rig_frame()` requests `EO_AOVS` on EO and `IR_AOVS` on IR, keeps the target inside the crop window, and makes a quad (`+35 K` hotspots) hotter and brighter in IR than a passive decoy (`+8 K`)

### Concepts this module covers (plain language)

- **IFOV (`ifov_mrad`).** The angle covered by a single pixel, in milliradians (`1 mrad` = `1 m` at
  `1 km`). Zooming in makes `ifov_mrad` smaller, so the same `0.45 m` drone covers more pixels.
- **Frustum cone spawning.** If you spawned a drone at a random `(x, y, z)` on a `10 km x 10 km`
  map, a narrow zoom lens (`0.3 deg` FOV) would miss it `99.99 %` of the time. Instead, we shoot a
  ray out of the camera lens at distance `r_m` (`300..5000 m`) inside the central `70 %` of the crop
  window and place the drone there.
- **Why PTZ has servo lag and speed limits.** A real pan-tilt turret cannot teleport to face the
  drone instantaneously. Dividing the angle error by `tau_lag_s` and clamping to `max_rate_rad_s`
  makes fast close-range drones lead the crosshair slightly, while `jitter_rad` adds tripod/wind
  vibration.
- **Why AOVs are split (`EO_AOVS` vs `IR_AOVS`).** The EO camera renders at up to `2560x1440` and
  only needs `rgb` + boxes. The heavy geometry buffers (`instance_segmentation`, `normals`,
  `distance_to_image_plane`) are requested only on the smaller IR camera (`640x512` or `1280x1024`),
  cutting GPU-to-CPU memory readback by `~5x`.

---

## Milestone C — Dataset clip runner, `>= 95 %` crop check & track features (`generate.py`)

Turns the single-frame B3 rig into the unattended dataset generator (`C1` clip runner + sharding,
`C2` `>= 95 %` crop-containment gate + §5.2 temporal track features).

### The 4 functions coded in C (with 4-5 line pseudocode)

#### 1. `sample_clip_spec(clip_idx, cfg, catalog)`
Stratifies across the 5 range buckets (`300..5000 m`), samples the target class (`quad 50 %`,
`fixed_wing 20 %`, `decoy 15 %`, `bird 15 %`), model, wingspan `span_m`, sun elevation, visibility,
and assigns the `70 / 15 / 15` train/val/test split by terrain sector:

```python
bucket_m   = RANGE_BUCKETS_M[clip_idx % len(RANGE_BUCKETS_M)]
class_name = rng.choice(["quad", "fixed_wing", "decoy", "bird"], p=[0.50, 0.20, 0.15, 0.15])
asset      = rng.choice([a for a in catalog.values() if a.class_name == class_name])
span_m     = rng.uniform(*asset.span_range_m)
return ClipSpec(clip_idx, bucket_m, asset, span_m, bg_mode, sun, visibility_m, split=...)
```

#### 2. `simulate_clip_frames(spec, cfg, ground, backend, n_frames)`
Spawns the target(s) via `spawn_in_frustum()`, steps 3D motion + `step_ptz()` + `render_rig_frame()`
for `n_frames`, and regenerates with a tighter frustum margin if `in_crop_ratio < 0.95`:

```python
for attempt in range(max_attempts):
    frames, track_xyz = run_trajectory(spec, cfg, ground, backend, n_frames, attempt)
    in_crop_ratio = mean([f.in_crop for f in frames])
    if in_crop_ratio >= 0.95:
        return frames, track_xyz, in_crop_ratio, attempt + 1
```

#### 3. `compute_track_features(spec, frames, track_xyz, dt_s)`
Computes the §5.2 temporal and thermal-hotspot track features (`median_speed_mps`, `p90_speed_mps`,
`vertical_bob_amp_m`, `flap_hz`, `aspect_ratio_var`, `ir_hotspot_count`, `trajectory_curvature`):

```python
vel    = diff(track_xyz, axis=0) / dt_s
speeds = linalg.norm(vel, axis=1)
ar_var = var([w / max(h, 1e-6) for f in frames for _, _, _, _, w, h in f.boxes[:1]])
return {"median_speed_mps": median(speeds), "p90_speed_mps": percentile(speeds, 90),
        "flap_hz": spec.flap_hz, "ir_hotspot_count": len(spec.asset.hotspots), ...}
```

#### 4. `write_clip_bundle(clip_dir, spec=, cfg=, frames=, track_features=, in_crop_ratio=)`
Cuts the centred square training crop using `crop_origin()` (never resizing), writes `eo.mp4`,
`ir.mp4`, `labels.npz`, `metadata.json`, and calls `export_clip()` to write
`labels/frame_XXXX.txt`:

```python
eo_crops = [crop_square(f.eo_rgb, eo_ox, eo_oy, eo_crop_px) for f in frames]
ir_crops = [crop_square(f.ir_u8,  ir_ox, ir_oy, ir_crop_px) for f in frames]
write_video(clip_dir / "eo.mp4", eo_crops, cfg.fps); write_video(clip_dir / "ir.mp4", ir_crops, cfg.fps)
savez(clip_dir / "labels.npz", ...); write_json(clip_dir / "metadata.json", ...)
return export_clip(npz_cols, cfg=cfg, modality="ir", out_dir=clip_dir, n_frames=len(frames))
```

### Commands

```bash
uv run python -m app.datagen.generate --sensor tier2 --clips 5 --duration 0.5 --headless --out /tmp/datagen_smoke
uv run python -m app.datagen.generate --sensor tier2 --clips 50 --duration 8 --headless --shard 1/1
```

### Acceptance tests

5 tests in `app/test/test_generate.py`:

- `sample_clip_spec()` stratifies across all 5 `RANGE_BUCKETS_M` and assigns sector-based `train/val/test` splits
- `simulate_clip_frames()` enforces `in_crop_ratio >= 0.95`
- `compute_track_features()` outputs all 8 temporal & hotspot keys with `p90_speed_mps >= median_speed_mps > 0`
- `write_clip_bundle()` writes `eo.mp4`, `ir.mp4`, `labels.npz`, `metadata.json`, and `labels/frame_XXXX.txt`
- `parse_shard()` and `generate_dataset(..., shard="1/2")` partition clip indices across workers without overlap

### Concepts this module covers (plain language)

- **Why the `>= 95 %` crop-containment gate exists.** The camera renders at `16:9` (`1920x1080` or
  `2560x1440`), while training cuts out the central square (`1024x1024`). If a fast target drifts
  into the outer side strips for half the clip, half the training frames would have no visible
  target. Rejecting and retrying any trajectory below `95 %` guarantees every clip keeps the target
  inside the training square.
- **Why split `70 / 15 / 15` by terrain sector instead of by clip.** Two clips filmed over the same
  hilltop share the exact same background rocks and ridges. Splitting by `sector_id` guarantees the
  validation and test sets test on unseen terrain sectors rather than memorized rocks.
- **Why track features live in `metadata.json`.** At `2-5 km`, a drone and a bird are both `1-7 px`
  blobs in a single frame. Their motion across frames (`speed`, `2-6 Hz` wing-flap bob, trajectory
  curvature) and IR hotspot count separate them when a single frame cannot.

---

## Milestone D — Throughput benchmark & stratified pilot gate (`generate.py --benchmark`)

Measures real `fps` on one clip, computes the exact runtime hours for the `2,000`-clip pilot and
`20,000`-clip full dataset, and audits per-bucket pixel spans and `>= 95 %` crop containment.

### Where to run what (Mac vs. Isaac GPU PC)

1. **Mac (`uv run python -m app.datagen.generate --benchmark`):** runs the pipeline end-to-end with
   `SyntheticRigBackend` in seconds to verify bucket balance, crop math, and `pilot_report.json`.
2. **Isaac GPU PC (`/mnt/e/Isaac/env_isaaclab/Scripts/python.exe -m app.datagen.generate ...`):**
   runs the raytraced 3D `.glb` meshes + `map_10km.usda` on the NVIDIA GPU to measure the real GPU
   `N` fps and generate the `2,000` / `20,000` clip dataset.

### The 3 functions added in D (with 4-5 line pseudocode)

#### 1. `benchmark_throughput(cfg, out_root=, n_frames=250)` (D1)
Times one full clip and computes wall-clock GPU-hours for `2,000` and `20,000` clips:

```python
t0 = perf_counter()
generate_dataset(cfg=cfg, clips=1, duration_s=n_frames / cfg.fps, out_root=out_root)
fps_measured = n_frames / (perf_counter() - t0)
pilot_hours  = (2_000  * avg_frames) / (fps_measured * 3600.0)
full_hours   = (20_000 * avg_frames) / (fps_measured * 3600.0)
```

#### 2. `audit_bucket_spans(results, cfg)` (D1/D2 gate)
Checks each clip's rendered IR bounding-box pixel width against the optical formula
`expected_px = (span_m / mid_range_m) * focal_px`:

```python
for r in results:
    measured_px = median(load_labels(r.clip_dir / "labels.npz")["w"]) * ir_width_px
    expected_px = max((r.spec.span_m / mean(r.spec.bucket_m)) * ir_opt.focal_px, 2.0)
    ratio       = measured_px / expected_px
    in_bounds   = (0.35 <= ratio <= 2.8) and (r.in_crop_ratio >= 0.95)
```

#### 3. `pilot_report(out_root)` (D2)
Audits all generated clips on disk, checks 5-bucket balance and `min_in_crop_ratio >= 0.95`, and
writes `pilot_report.json`:

```python
metas = [json.loads(p.read_text()) for p in sorted(out_root.glob("clip_*/metadata.json"))]
bucket_counts = Counter(f"{int(m['bucket_m'][0])}-{int(m['bucket_m'][1])}m" for m in metas)
class_counts  = Counter(m["class_name"] for m in metas)
min_in_crop   = min(m["in_crop_ratio"] for m in metas)
return {"clips": len(metas), "bucket_counts": bucket_counts, "pass_gate": min_in_crop >= 0.95}
```

### Command

```bash
uv run python -m app.datagen.generate --benchmark --bench-frames 30 --clips 5 --duration 0.2 --out /tmp/datagen_d_bench
```

---

## Declarative Drone Movements (`movements.json` + `movements.py`)

Quadcopter clip trajectories are defined in `app/datagen/movements.json` (v2) and evaluated analytically by `app/datagen/movements.py` before GPU rendering (`_plan_clip_trajectory()` enforces `in_crop_ratio >= 0.75`).

- **Normalized clip progress:** Every curve evaluates on `u = t / T in [0, 1]` (`t` = current clip time, `T` = total clip duration). Basis curves (`linear`, `log`, `x2`, `inverse`, `sin`) map `u -> [0, 1]` (or `[-2, 2]` for `sin`) before scaling by `dz_m` and `d_lat_m`.
- **Axis locking (`lock_axes` / `lock_axes_choices`):** Supports all 7 non-degenerate subsets of `("x", "y", "z")`:
  - `[]`: Free 3D flight (~58% weight across 7 profiles).
  - `["x"]` / `["y"]`: Planar `Y-Z` or `X-Z` trajectory (`planar_log_climb` draws a clean `log` graph in the unlocked vertical plane).
  - `["z"]`: Altitude-hold horizontal curve (`altitude_hold_curve`, strictly constant `z = max(z0, max(ground_z) + 15 m)`).
  - `["x", "y"]`: Pure vertical takeoff/climb (`vertical_takeoff_log`, holds `yaw` steady with `pitch = roll = 0`).
  - `["x", "z"]` / `["y", "z"]`: Straight 1D level corridor flyby (`straight_level_flyby`).
- **Softened Gaussian bumps & `non_linear_act`:** Bump amplitudes are capped to `<= 4.0 m` (`width = 0.07..0.14`) so perturbations feel like wind/pilot corrections without overwhelming the underlying function. Smooth `tanh` gates drive `burst`, `dive_pullup`, and `sharp_turn`.
- **Metadata & tests:** Each clip's `metadata.json` records `movement_name`, `movement_type`, and `lock_axes`. Verified at 30 fps across all profiles, buckets, and lock modes in `app/test/test_movements.py`.

---

## Fixed Two-Tier Surveillance Camera (`tier1` Wide vs `tier2` Zoomed) & Dual Outputs

- **Two-tier optics & ranges (`rig.py` + `generate.py`):**
  - `tier1` (`60 fps`, `300 - 2,000 m`): wide `53.13 deg` HFOV (`12.8 mm` EO / `10.88 mm` IR, full `5 km` width at `5 km`).
  - `tier2` (`30 fps`, `300 - 3,500 m` active; `3,500 - 5,000 m` deferred): `25x` zoomed `2.29 deg` HFOV (`320.0 mm` EO / `272.0 mm` IR).
    - *Decision (`3500-5000 m` dropped for v1):* At `3.5-5 km` targets collapse to `~2x2 px` and waste compute before a working pipeline exists. With a `40 m/s` interceptor, `3.5 km` still leaves `~150 s` against typical `15-20 m/s` FPV drones and `~100 s` against fast `30-40 m/s` edge cases; extending range past `3.5 km` is deferred to a later iteration.
  - Altitude stays strictly within `[min_agl, 1000 m]` AGL.
- **Fixed framing (`generate.py`):** Camera stays locked on its sector (no midpoint re-aiming); targets spawn across the full frame (`use_full_fov=True`) and fly inward `0-75 deg` toward the camera.
- **Both full & cropped outputs (`generate.py` + `export_yolo.py`):** Each clip writes full videos (`regular_full.mp4`, `eo_full.mp4`, `ir_full.mp4`, `labels_full/`) AND static target-centered square crops (`regular.mp4`, `eo.mp4`, `ir.mp4`, `labels/`). Verified in `app/test/test_sector_camera.py`.

---

## Forest & Mountain Backgrounds (`background_mix` 20% Each)

`DatagenConfig.background_mix` splits clips equally across 5 modes: `sky`, `horizon`, `ground`, `forest`, and `mountains` (`0.20` each).

- **Forest (`sample_forest_layout()` + `configure_forest()`) & `0-75 deg` approach:** Every clip flies toward the camera within a `0-75 deg` LOS angle difference (`approach_los_deg` in `metadata.json`; no side-only view). In `forest` clips, `1.0 - 2.5 m` Sketchfab trees from `app/datagen/assets_v2/meshes/trees/mountain_trees.usdz` (auto-split into individual normalized Z-up prototypes, tagged `SEG_TREE = 2` at `-1.5..+2.5 K` in IR) spawn either strictly **behind** the drone (`50%`) or at its **emerge** launch edge (`50%`), arranged in **tight 2-3 staggered rows** (`50%`) or **scattered clumps** (`50%`). Verified in `app/test/test_forest.py` and `app/test/test_movements.py`.
- **Mountains (`sample_mountain_layout()` + `configure_mountains()`):** Camera is placed in a low valley (`argmin`) and aimed toward the highest distant ridge (`1.8-2.8 km`). ~48 faceted Z-up rock peaks (`SpirePeak`, `RidgeWall`, `CliffMassif` in `/World/Mountains/CragInstancer`) spawn strictly behind the drone (`1.18x..1.95x` range, bases sunk `18 m` into terrain) so sunlit/shadowed rock walls fill both EO and IR backgrounds without blocking foreground. Logs `mountain_peak_elev_deg` in `metadata.json` and is verified in `app/test/test_mountains.py`.

### Source Doc: `app/datagen/plan.md`

# Datagen Plan: Milestones + Specification

This file is the overall structure for `app/datagen/`: the order of work first, then the
pinned specification it builds against. Implementation notes (what to write, in what order,
and how it is tested) live in `docs.md`.

---

## Part 1 — Milestones

**Purpose:** the overall structure for building `app/datagen/`. The spec is Part 2 of this file; the math
derivations are in `implementation_guide.md`; this file is the order of work and the gates.

**Definition of "done" for the whole project:** this command works and produces usable clips.

```bash
python -m app.datagen.generate --sensor tier2 --clips 50 --duration 8 --headless
```

---

## Current state

| Item | Status |
| --- | --- |
| Spec (Part 2, issues #9–#14 answered) | done, commit `05050f0` |
| `config.py` + 13 tests | done |
| `implementation_guide.md` (physics/math) | done |
| Milestone A modules | A1 `ir_composite` + A2 `export_yolo` + A3 `terrain_builder` done (54 tests); gate green |
| Milestone B1 terrain USD | done: `map_10km.usda` (`VisualMesh` + biome vertex colors + `16x` decimated `ColliderMesh`, 4 tests) |
| Milestone B2 `assets.py` | done: 15 per-model `+K` hotspot JSONs + `+K` applier + Sketchfab `.glb` downloader (`15/15 .glb` on disk, 5 tests) |
| Milestone B3 `rig.py` | done: `camera_optics`, `spawn_in_frustum`, `step_ptz`, `render_rig_frame` (9 tests) |
| Milestone C `generate.py` | done: `sample_clip_spec`, `simulate_clip_frames` (`>=95 %` crop gate), `compute_track_features`, `write_clip_bundle` (5 tests) |
| Milestone D (`--benchmark`) | code done: `benchmark_throughput`, `audit_bucket_spans`, `pilot_report` (1 test); run on Isaac GPU box to fill real GPU `N` fps |
| All 6 code modules | **6 of 6 written** (`config`, `ir_composite`, `export_yolo`, `terrain_builder`, `assets`, `rig`, `generate` — 91 tests green) |

---

## Milestone A — local modules, no Isaac

Runs on any machine. Total 4–6 h.

| # | Module | Task | Est. |
| --- | --- | --- | --- |
| A1 | `ir_composite.py` | temperature model, Beer–Lambert, NETD + FPN, White-Hot map | 2–3 h |
| A2 | `export_yolo.py` | `labels.npz` → per-frame `.txt`, native → crop remap | 30 min |
| A3 | `terrain_builder.py` (heightmap half) | ridged multifractal + wadis + terraces → `ground_z.npy` + bilinear lookup | 1–2 h |

**Gate:** `uv run pytest` green, and a synthetic IR PNG shows a white-hot drone against a cold bird.

**Why first:** A1 is the issue #9 blocker and the only piece whose quality cannot be verified by
reading code. A2 and A3 are small and remove later contention.

---

## Milestone B — Isaac smoke test

Needs the Isaac box. ≈1 day.

| # | Task | Depends on |
| --- | --- | --- |
| B1 | terrain USD export (`map_10km.usda` + biome colors + decimated collider) (**done**) | A3 |
| B2 | `assets.py` — 15 per-model `+K` hotspot JSONs + `+K` applier + Sketchfab `.glb` downloader (**done**) | A1 |
| B3 | `rig.py` — 2 render products, AOV split, frustum spawn cone, rate-limited PTZ (**done**) | A1, B2 |

**Note:** the repo contains no drone assets. `base_drone_env_isaac.py` spawns a single `CuboidCfg`
box with no separable parts, so `assets.py` is new work. At 1–7 px the parts merge into one blob
anyway, so primitives suffice; detailed meshes only matter for the `300–800 m` bucket.

**Gate:** one 5 s clip on disk — `eo.mp4`, `ir.mp4`, `labels.npz`, `metadata.json` — with the
target actually visible.

---

## Milestone C — the runner ("clips freely")

≈1 day.

| # | Task |
| --- | --- |
| C1 | `generate.py` — CLI, `--shard i/n`, stratified bucket sampler, per-clip dirs (**done**) |
| C2 | crop-containment check (regenerate below 95 %), track features for #11 (**done**) |

**Gate:** `--clips 20` runs unattended and yields 20 valid clips.

---

## Milestone D — measure, then pilot

| # | Task | Output |
| --- | --- | --- |
| D1 | time one 250-frame clip (`benchmark_throughput` coded) | `N` fps → fills §7.1 |
| D2 | 2,000-clip stratified pilot (`audit_bucket_spans` + `pilot_report` coded) | quality decision before 20k |

**Gate:** measured fps, per-bucket pixel spans match the §5.1 formulas, IR frames pass eyeball review.

---

## Milestone E — scale

| # | Task |
| --- | --- |
| E1 | 20,000 clips, sharded across GPUs |
| E2 | export YOLO labels, train, report per-bucket recall + per-track accuracy |

**Gate:** synthetic-vs-real delta on the held-out set is small enough to ship.

---

## Blockers

| # | Blocker | Blocks | Fix |
| --- | --- | --- | --- |
| 1 | SSH to the Isaac box | B1, B3 | working on user side |
| 2 | GPU + CPU core count unknown | D1, E1 | one command on the box |
| 3 | Replicator AOV availability on the installed Isaac version | B3 | 5-line check on the box |
| 4 | Sketchfab `.glb` files (needs free Sketchfab API token) | B3 mesh loading | `python -m app.datagen.assets --download --token <TOKEN>` |
| 5 | Real held-out clips not collected | E2 | start collecting now, takes weeks |

---

## Part 2 — Specification

Synthetic EO/IR dataset for border Counter-UAS detection. Goal: clips that match real
camera physics (optics, SNR, motion).

**Two-tier camera setup this is calibrated to:**

| Tier   | Role                    | Slant range   |
| ------ | ----------------------- | ------------- |
| Tier 1 | Close / mid tracker     | `300 m – 2 km`  |
| Tier 2 | Heavy-duty PTZ searcher | `2 km – 5 km` |

<!-- fix(#12): the "where the original spec and the project notes disagree, the project notes win"
     clause is gone — the project notes are not in the repo and nothing in this file was ever
     marked as reconciled. Every pinned figure now lives in §0.1. -->

---

## 0. Non-negotiables

- Every clip is `5–10 s` long.
- Every clip is rendered on the **same map** — only spawn position, sector, lighting, and
  scatter change between clips.
- All geometry stays inside `X, Y ∈ [-5000, +5000] m`, `Z ∈ [0, 3000] m`.
- Terrain is pre-built **once**, never rebuilt per clip (per-clip rebuild costs several
  seconds per clip and is the main throughput killer).
- Every clip ships with machine-readable ground truth — no `.mp4`-only runs.
- Temporal motion (`5–10 s`) is what makes `2–5 km` classification solvable; never emit
  single-frame samples for the long-range tier.
- <!-- fix(#11): carrying motion in the data is not enough — something has to consume it. -->
  Motion must be _consumed_ by the track-level stage in §5.2, not merely present in the pixels.

### 0.1 Reconciled values

Single source of truth. If a figure anywhere else in this document disagrees with this
table, the table wins.

<!-- fix(#12): new section, replaces the out-of-repo "project notes" rule. -->

| Item              | Value                                               | Source           |
| ----------------- | --------------------------------------------------- | ---------------- |
| Quad size band    | `0.45–1.0 m` tip-to-tip incl. propellers            | project decision |
| Tier 1 frame rate | `60 Hz` → `300–600` frames/clip                     | §3.2             |
| Tier 2 frame rate | `30 Hz` → `150–300` frames/clip                     | §3.3             |
| Shutter law       | `exposure ≤ 1 / fps` (clamped, never violated)      | §3.1             |
| Tier 1 slant range | `300 m – 2 km` (300–800 m feeds the close bucket)  | §3.2             |
| Range buckets     | `300–800 \| 800–1200 \| 1200–2000 \| 2000–3500 \| 3500–5000 m` | §5.3             |
| Class ids         | `0 quad, 3 bird` (`1 fixed_wing, 2 decoy` deferred for future) | §5.1             |
| Label sharing     | one label set serves EO and IR                      | §5.1             |
| Terrain           | one prebuilt `10×10 km` map, no per-clip rebuild    | §1.2             |
| Terrain variants  | none — sector + lighting randomisation only         | §8               |
| Training input    | square centre crop per sensor: EO `1024²`, Tier 1 IR `512²`, Tier 2 IR `1024²` — never resized | §3.5 |
| AOV split         | heavy AOVs on the IR camera only; EO gets `rgb` + boxes | §3.5 |
| IR source         | composited from AOVs, not a second render pass      | §3.6             |
| Dataset size      | `20,000` clips, `0.20` per range bucket             | §5.3             |

---

## 1. World & Terrain

### 1.1 Map bounds & resolution

| Parameter            | Spec / Range                                            | Why it matters                                                                                                                                           |
| -------------------- | ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Map bounds**       | `X, Y ∈ [-5000, +5000] m`, `Z ∈ [0, 3000] m`            | Centered at origin to avoid `float32` jitter; `3000 m` ceiling covers high-altitude glide approaches.                                                    |
| **Grid resolution**  | `1000 × 1000` vertices (`10 m` spacing)                 | Keeps PhysX/raycast collision fast while giving crisp ridgelines at up to `5 km` slant range.                                                            |
| **Elevation relief** | `0 m` (wadi floor) → `850 m` (ridge peaks)              | Mimics Galilee / southern Lebanon limestone topography so targets appear against **both sky and cluttered ground**.                                      |
| **Static landmarks** | `4–8` ridge-top compounds / towers / roads **per clip** | Anchors realistic background thermal clutter (concrete retains heat into dusk/night).                                                                    |
| **Dynamic scatter**  | `UsdGeom.PointInstancer` (trees, scrub, rocks)          | Instanced per sector — e.g. `5,000–20,000` olive/pine bushes & boulders in a single draw call. **No collision** — airborne clips never touch the ground. |

`10 m` spacing is deliberate: IR is `640 px` at best and needs far less geometric detail
than EO, so `1000 × 1000` is already oversampled for the thermal tier while staying cheap
for PhysX. Do not raise it for IR-quality reasons.

### 1.2 Pre-generation strategy

Do **not** regenerate terrain per clip. Build the map once and reuse it:

- Generate **one** `10 km × 10 km` map with distinct regional zones — rocky ridge,
  terraced valley, wadi, open plateau.
- <!-- fix(#12): terrain variants are dropped, not "optional if needed later" — the open
       item in §8 is now closed. Randomisation per clip is sector + lighting + scatter only. -->
  No terrain variants. Variety comes from per-clip sector, lighting state and dynamic
  scatter, all of which reuse the same baked map.
- Randomize **per clip**: sector coordinates, sun/lighting state, dynamic scatter
  placement and density.

### 1.2.1 Terrain recipe

<!-- fix(#12): §1.1 gave parameters and a geography to imitate but no method; this is the
     actual recipe terrain_builder.py implements. -->

| Step            | Method                                                                                                      | Params                                                              |
| --------------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| Base relief     | multi-octave **ridged multifractal** noise                                                                  | `6` octaves, lacunarity `2.0`, gain `0.5`, base wavelength `4096 m` |
| Layout          | one dominant N–S limestone ridge, terraced plateau east, wadi floor along the centreline                    | peaks `600–850 m`, floor `0–40 m`                                   |
| Wadis           | **domain-warped spline channels** carved into the valley floor                                              | spline warp amplitude `±120 m`, channel depth `20–60 m`             |
| Terraces        | subtle quantization along mid-slopes (`20–38°`)                                                             | step `8–15 m`, applied only above the wadi floor                    |
| Erosion         | optional hydraulic pass, baked once (never per clip)                                                        | dropped if a full build exceeds `5 min`                             |
| Materials       | slope- and elevation-blended PBR: exposed limestone on steep faces, dry Mediterranean scrub/soil in valleys | `4` pairs (limestone, terra rossa, dry scrub, concrete)             |
| LWIR emissivity | per-material constant consumed by the IR compositor (§3.6)                                                  | limestone `0.92`, soil `0.95`, scrub `0.90`, concrete `0.88`        |
| Scatter         | instanced olive/pine (2 LODs) + boulders, no collision                                                      | `5,000–20,000` per sector                                           |
| Landmarks       | `4–8` per clip drawn from a prebuilt kit of `6` (compound, tower, road)                                     | —                                                                   |

Output is a single watertight USD triangle mesh (`map_10km.usd`) with vertex normals, UVs
and a **decimated** `UsdPhysics.CollisionAPI` collider — not the render mesh at ~2 M
triangles, which PhysX would chew on for no reason since airborne clips never land. The
same build writes `ground_z.npy` (§1.3).

### 1.3 Heightmap cache

`terrain_builder.py` also writes `ground_z.npy` — a `1000 × 1000` NumPy heightmap — so
ground-clearance and AGL checks are `O(1)` lookups instead of raycasts during generation.
Lookups are **bilinear**, not nearest-neighbour: at `10 m` grid spacing a nearest lookup
quantises clearance by up to `5 m`, which matters for a drone at `15 m` AGL.

<!-- fix(#12): interpolation rule added — nearest-neighbour would have silently quantised AGL. -->

---

## 2. Entities

Four classes. Each needs distinct **3D geometry, kinematics, and thermal contrast** so
YOLO/tracking learns real discriminative features at both `800 m–2 km` and `2 km–5 km`.

| Class             | Variants & scale                                                                                                                                                               | Speed & flight profile                                                                                              | EO / IR signature                                                                                                                                                                                                                                           |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Quad (Threat)** | <!-- fix(#10): narrowed from 0.25–1.5 m to the actual threat band. --> `0.45–0.70 m` (typical fiber-optic FPV), `0.70–1.0 m` (large), measured **tip-to-tip incl. propellers** | `5–50 m/s`; hover, dash, max-speed run, sharp banked turns, deep/terminal dive, terrain-following at `15–300 m` AGL | **EO:** dark matte frame, spinning rotor blur disks, optional strobes.<br>**IR:** rotors and mid-body are **white-hot**, everything else dark. At `<1.5 km` the 4 motor/rotor hotspots resolve individually; at `2–5 km` they merge into a single hot blob. |
| **Fixed-wing**    | `1.2–2.5 m` wingspan, delta / pusher                                                                                                                                           | `20–60 m/s`; smooth shallow-bank sweeps, constant-descent dive                                                      | **EO:** high-aspect wing silhouette.<br>**IR:** dark wings, **bright exhaust** (single rear motor/exhaust hotspot), semi-bright nose, cold wingtips.                                                                                                        |
| **Decoy**         | `0.5–1.5 m` wingspan balloon/debris, `0.2–0.4 m` bird-sized units; `1–15` per scene                                                                                            | `0–15 m/s`; wind drift, free-floating, road-bound vehicles                                                          | **IR:** bright point at center, darkening outward. Prevents false positives on slow wind-blown objects and hot vehicle engines near the horizon.                                                                                                            |
| **Bird**          | `0.25–1.0 m` span; single, or flock of `3–15`                                                                                                                                  | `5–10 m/s`; cyclic sinusoidal vertical bobbing, wing-flap animation `2–6 Hz`, thermal soaring circles               | **EO:** articulated wing-flap cycles, organic silhouette.<br>**IR:** slightly bright overall — uniform warm torso core, cooler flapping wings (pulsing thermal area), **no localized motor spikes**.                                                        |

Fiber-optic FPV specifics: the tether spool and line are physical, but the line is only
resolvable below ~`800 m`, so it belongs to the Tier 1 close-tracker tier only, if at all.
<!-- fix(#10): tether modelling is an open decision, recorded rather than assumed. -->

**Class-separation rule:** the discriminative cues are (a) hotspot count/location,
(b) wing articulation, (c) speed band, (d) vertical motion signature.
<!-- fix(#10): "two cues or regenerate" rejected nearly every long-range clip, because a
     0.45 m quad is ~1.7 px at 5 km in Tier 2 IR and shows one merged blob. The rule now
     degrades instead of rejecting, and the temporal cues are explicitly carried to §5.2. -->

If a render cannot show at least two of these at the target range, the clip is regenerated —
**except** in the long-range regime, where a single merged hot blob counts as cue (a) in
degraded form and cue (c)/(d) are recovered from the track (§5.2) instead of from one frame.

---

## 3. Camera Rig, Modalities & Clip Structure

A single static frame cannot separate a distant drone from a bird at `2–5 km`. **Temporal
motion over `5–10 s` plus calibrated optics** is what makes the task solvable.

### 3.1 Clip format

<!-- fix(#12): "25–50 Hz → 125–500 frames" was four different answers in one line. Rates are
     now pinned per tier, frame count is derived, and the shutter is clamped by the frame period. -->

- **Length:** `5.0–10.0 s`.
- **Frame rate, by tier:** Tier 1 `60 Hz` → `300–600` frames; Tier 2 `30 Hz` → `150–300` frames.
  `frames = round(duration × fps_tier)` is _derived_, never configured separately, so duration
  and rate cannot drift apart.
- **Shutter law:** exposure must satisfy `exposure ≤ 1 / fps`. The sampled shutter is clamped to
  the frame period (a `1/25 s` exposure is impossible inside a `1/60 s` frame).
- **Both modalities per clip:** EO (RGB) and IR (LWIR `8–14 µm`), temporally aligned — one frame
  index, so a single label set serves both (§5.1).
- **Optional high-rate capture** (`240 Hz`, off by default): close-range rotor-detail clips only,
  never a dataset-wide rate. It multiplies frames per clip by 8 and forces per-clip label storage
  (§5); enable it only after §7.1's measured throughput supports it.

### 3.2 Tier 1 — Close / Mid Tracker (`300 m – 2 km`)

Hardware reference: **Vision Datum iVaster640LWPro FL100mm** (shutterless).

|                       | Spec                                                                                                                                                            |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **EO (RGB)**          | Paired, co-aligned to IR. `1920×1080 @ 60 Hz`, `~4.4°–15°` FOV.                                                                                                 |
| **IR (LWIR 8–14 µm)** | `640×512 @ 60 Hz`, `12 µm` pitch (`7.68 × 6.144 mm` sensor), **`100 mm` fixed lens**, `4.40° × 3.52°` FOV, `0.12 mrad/px`, `NETD ≤ 50 mK`, `1–4×` digital zoom. |
| **Slant range**       | `300 m – 2,000 m` (the `300–800 m` band feeds the close bucket; optics unchanged).                                                                              |
| **Mount / gimbal**    | Agile gimbal or airborne interceptor mount; `0.03°` wind / airframe jitter.                                                                                     |
| **Notes**             | Zero NUC shutter freeze (shutterless) — do not simulate a calibration shutter.                                                                                  |

<!-- fix(#12): 50 Hz → 60 Hz, matching the drone-mounted gimbal class. -->

### 3.3 Tier 2 — Long-Range Searcher (`2 km – 5 km`)

Hardware reference: **HZSoar Heavy-Duty Long-Range Thermal PTZ** (60 kg, 10 km LRF).

|                       | Spec                                                                                                                                                                                             |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **EO (RGB)**          | `2560×1440 @ 30 Hz`, `1/1.8"` CMOS, **`10–1200 mm` 120× zoom** (`38.4°` wide scan → `0.34°` narrow ID), optical defog + EIS.                                                                     |
| **IR (LWIR 8–14 µm)** | `1280×1024 @ 30 Hz`, `12 µm` pitch (`15.36 × 12.288 mm` sensor), **`25–225 mm` continuous zoom** (`34.2°` wide scan → `3.91° × 3.13°` narrow tele, `0.053 mrad/px` at `225 mm`), `NETD ≤ 50 mK`. |
| **Slant range**       | `2,000 m – 5,000 m`.                                                                                                                                                                             |
| **Mount**             | Ridge-tower mounted, `5–20 m` AGL.                                                                                                                                                               |
| **PTZ dynamics**      | Harmonic drive: `0.003°` pan / `0.001°` tilt precision, `0.05°–150°/s` slew.                                                                                                                     |
| **Behavior**          | Simulates patrol scan → zoom-in handoff, plus a `1 m`-accurate LRF range readout.                                                                                                                |

<!-- fix(#12): dropped the 2688×1520@30 alternative (one pinned raster per tier) and pinned IR
     at 30 Hz instead of "25–50". -->

**Search coverage.** The searcher covers ground by _scanning_, not by framing faster: the PTZ
walks a raster of sub-FOV cells inside its wide FOV with a per-cell dwell, e.g. a `6×4` grid at
`80 ms` dwell. Coverage per second comes from slew rate and cell size, not from frame rate —
raising fps on a static FOV buys nothing.
<!-- fix(#14): this is what "the searcher needs to be faster" actually means — a scan/dwell
     model, not a 240 Hz sensor. Hardware of this class does not run 1280×1024 LWIR at 240 Hz. -->

Both tiers: **far clipping plane `12,000 m`**.

### 3.4 Spawn cone (critical for narrow FOVs)

At `3.91°–4.40°` narrow HFOV, spawning targets uniformly across a `10 × 10 km` map leaves
**99 % of frames empty**. Instead:

1. Sample slant range `R ∈ [300, 2000] m` (Tier 1) or `R ∈ [2000, 5000] m` (Tier 2).
2. Spawn the target **inside or entering** the camera's forward cone, with a
   crossing / approaching velocity vector.
3. Drive the PTZ with a realistic **rate-limited PID tracker**, including occasional
   scan-sweep misses and re-acquisition (so the model sees partial/absent detections,
   not a perfectly centered target every frame).

### 3.5 Render path (pinned)

<!-- fix(#12): "resolution given per tier, render path not pinned" — pinned. Resolution is the
     physics, so it is never reduced; zoom is a crop; training input is a crop, never a resize. -->

Exactly one render pass per clip, at the native resolution of the active tier:

1. One `rep.create.render_product` per camera — `1920×1080` + `640×512` (Tier 1),
   `2560×1440` + `1280×1024` (Tier 2).
2. AOVs, split so the heavy buffers render only where they are needed:

   | Camera | AOVs |
   | --- | --- |
   | EO | `rgb`, `bounding_box_2d_tight`, `camera_params` |
   | IR | `instance_segmentation`, `normals`, `distance_to_image_plane`, `motion_vectors`, `bounding_box_2d_tight`, `camera_params` |

   <!-- fix(#14): the IR composite consumes masks/normals/depth at IR resolution. Requesting them
        at 2560×1440 costs 5× the pixels and 5× the GPU→CPU readback for zero extra information. -->
   Nothing in §3.6 needs EO-resolution masks, so the heavy AOVs are never requested on the EO
   camera. `bounding_box_2d_tight` and `camera_params` are per-object and per-camera metadata, not
   rasters — they cost next to nothing.
3. **EO** frames are `rgb` as rendered. **IR** frames are composited in NumPy from the AOVs
   (§3.6). There is no second render pass and no resampling between modalities.
4. **Zoom is a crop, not a resolution change.** Optical zoom changes the requested FOV at render
   time (it is a real lens); digital zoom crops the native raster. Both are recorded per frame in
   `metadata.json`.
5. **Training input** is a centre crop, square, sized per sensor — never a resize:

   | Sensor | Native | Train crop |
   | --- | --- | --- |
   | Tier 1 EO | `1920×1080` | `1024×1024` |
   | Tier 1 IR | `640×512` | `512×512` |
   | Tier 2 EO | `2560×1440` | `1024×1024` |
   | Tier 2 IR | `1280×1024` | `1024×1024` |

   <!-- fix(#14): one global 1024² crop was impossible for Tier 1 IR — 640×512 is smaller than
        1024², so "crop to 1024" silently meant upscaling, which is the resize the rule bans. -->
   Cropping preserves `mrad/px`, so the pixel-size arithmetic in §2/§5.1 still holds; resizing
   would not. The 16:9 rasters keep only their central region, which is why §5.1 requires the
   target to stay inside the crop.

### 3.6 IR (LWIR) compositing

<!-- fix(#9): Isaac Sim has no thermal/LWIR camera and no white-hot mode. IR is produced by
     compositing the AOVs against a per-part emissivity table, not by filtering the RGB image —
     filtering RGB would make a sunlit airframe or a white sky read as white-hot. -->

Isaac Sim renders visible light only, so IR is synthesised rather than rendered:

1. **Per-part emissivity.** Every mesh part carries an emissivity/elevated-temperature attribute
   (rotor bells and battery hot, airframe cold, exhaust hot on fixed-wings, wing membranes warm
   on birds). Values come from the same table as §1.2.1 for the ground and from `assets.py` for
   vehicles.
2. **Mask, don't filter.** The part list is resolved through `instance_segmentation` masks, so
   only genuinely hot parts emit. `normals` gives the ground/sky thermal background (sun-baked
   rock vs cooler wadi floor, with the dawn/dusk crossover term driven by sun elevation), and
   `distance_to_image_plane` applies atmospheric transmittance.
3. **Noise happens in temperature space.** NETD (`≤ 50 mK`), fixed-pattern noise and the
   drone-to-sensor gain are applied _before_ the display mapping, then the result is mapped to
   `8-bit` gray with a fixed-gain white-hot curve (stated gamma, clipped saturation). Fixed gain,
   no per-frame AGC: auto-gain would normalise target-vs-background contrast and destroy the
   absolute thermal cues the classes depend on.
4. **Motion blur from `motion_vectors`**, applied per-part so rotor disks blur and the merged
   blob at `2–5 km` integrates the right amount of energy.

This also means IR is free of RGB-specific artifacts (compression, EIS warping), which is correct
— the two sensors are physically different chains.

---

## 4. Environment, Weather & Lighting Randomization

| Variable                    | Randomization range                                                                                                                                                       | Effect on EO & IR                                                                                                                                       |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Time of day / low light** | Dawn, harsh midday sun, golden hour, dusk, night (`0.0005 Lux` color / `0.0001 Lux` B&W IR-cut mode)                                                                      | Sun elevation, long ridge shadows, EO day/night B&W switchover, and **thermal crossover** (ground rock and air equalize at dawn/dusk).                  |
| **Atmospheric visibility**  | Clear (`20 km`), dusty/haze (`3–8 km`), light fog (with and without **optical defog** contrast curve)                                                                     | Exponential distance fog / scattering degrades EO contrast past `1.5–2 km`, forcing the model onto LWIR (`8–14 µm`) cues.                               |
| **Background contrast**     | Sky `40 %`, horizon line `30 %`, ground clutter `30 %`                                                                                                                    | Horizon-line and ground-clutter clips at `2–5 km` are the hardest cases — **explicitly oversample them**.                                               |
| **Sensor imperfections**    | Motion blur (`1/fps – 1/1000 s` shutter, clamp per §3.1), rolling shutter / compression, `≤ 50 mK` NETD thermal noise, FPN, digital zoom (`1–4×` / `1–8×`) crop artifacts | Prevents memorizing razor-sharp synthetic pixels, especially on sub-10-pixel distant targets.                                                           |
| **Heat shimmer**            | <!-- fix(#12): was fog-only. Whole-frame screen-space UV refraction from a 2D noise field; amplitude ∝ focal length and ground–air ΔT; off below `300 mm` focal. -->      | Distorts the whole frame, background included. Applied per object it would fake target motion and corrupt boxes, `track_id` and §5.2's motion features. |
| **Wind / platform jitter**  | Camera transform only: `0.03°` airframe jitter (Tier 1), harmonic-drive micro-jitter (Tier 2), amplitude scaled by wind                                                   | Camera-level, never object-level — jittering the target fakes kinematics the labels then contradict.                                                    |
| **Defog curve**             | Tier 2 EO only, `256`-point contrast LUT at `app/datagen/defog_lut.npz` (generated by the Tier 2 EO calibration, §8); file hash recorded in `metadata.json`               | Keeps across-run validation comparable instead of re-tuning defog per run.                                                                              |

**Transmittance.** One `β` per clip, derived from the sampled visibility, applied as `e^(-βd)`:
in Isaac for EO and, using the depth AOV, in the IR compositor for IR. The same `β` and the
scattering/absorption split are written to `metadata.json` so the two modalities stay physically
consistent.
<!-- fix(#12): "atmospherics limited to exponential fog, no shimmer/turbulence/scattering" —
     shimmer and platform jitter added, and the extinction term is now shared between EO and IR. -->

---

## 5. Ground-Truth Output Per Clip

Never ship `.mp4`-only. Every run writes a self-contained clip directory:

```
clips/<clip_id>/
  eo.mp4            # H.264 high bitrate, native EO res (1920×1080 or 2560×1440)
  ir.mp4            # H.264 high bitrate, native IR res (640×512 or 1280×1024)
  labels.npz        # arrays: frame, class_id, cx, cy, w, h, track_id, occluded
  metadata.json
```

<!-- fix(#14): one .txt per frame was 5M+ files at the pinned rates and 17M+ at 240 Hz. Labels
     live in one .npz per clip; `export_yolo.py` materialises per-frame .txt for Ultralytics
     when a training run actually needs it. -->

- **`labels.npz`** — columnar, one file per clip: `frame, class_id, cx, cy, w, h, track_id,
occluded`. Normalised `cx cy w h`. Empty arrays mean no labelled target in that frame.
  `export_yolo.py` (§7) converts to the conventional `labels/<frame>.txt` layout on demand.
- **`metadata.json`** — per clip and per frame:
  - camera preset: `ivaster_fl100` | `hzsoar_ptz`
  - active focal length (`mm`), digital zoom factor
  - simulated LRF slant range (`m`)
  - per-frame 3D world position, groundspeed, aspect angle, occlusion `%`
  - per-frame `track_state` (`active` | `lost` | `reacquired`) and `track_id`
  - weather + lighting tags, `β`, defog LUT hash
  - `unlabeled_targets`: targets too small to supervise (§5.1)

Range buckets are part of the schema so validation metrics can be sliced exactly:

```
300–800 m | 800–1200 m | 1200–2000 m | 2000–3500 m | 3500–5000 m
```

### 5.1 Class ids and label rules

<!-- fix(#12): the doc specified "class_id" but never mapped it — two implementers would have
     produced silently mislabelled datasets. -->

| id  | class        | size band                                |
| --- | ------------ | ---------------------------------------- |
| 0   | `quad`       | `0.45–1.0 m` tip-to-tip incl. propellers |
| 1   | `fixed_wing` | `1.2–2.5 m` span                         |
| 2   | `decoy`      | `0.2–1.5 m`                              |
| 3   | `bird`       | `0.25–1.0 m` span                        |

- **One label set, both modalities.** EO and IR share frame index, boxes and `track_id`; only
  appearance differs.
- **Boxes are tight to the rendered silhouette** (`bounding_box_2d_tight`), never padded.
- **Minimum box `2×2 px` in IR.** <!-- fix(#10) --> Below that the target is recorded under
  `metadata.json:unlabeled_targets` and excluded from `labels.npz`: a 1 px box is label noise, and
  its class comes from EO at zoom instead (a 0.45 m quad is ~39 px at `1200 mm`).
- **Occlusion shrinks the box, it does not erase it.** Write the visible extent plus
  `occlusion_pct` in `metadata.json`.
- **The train crop must contain the target.** <!-- fix(#14) --> Because the 16:9 rasters are
  cropped to a square (§3.5), a target near the frame edge would be cut out of the training
  sample while still labelled in the full frame. The crop window is centred on the frame and the
  clip is regenerated if the target leaves that window in more than `5 %` of frames; the window
  rectangle is recorded per clip in `metadata.json`.
- **An empty label set is only legal** during a PTZ scan-miss window or at `occlusion_pct ≥ 80`.
  Any other empty frame is a generation bug — regenerate the clip.

### 5.2 Track-level features (temporal)

<!-- fix(#11): the spec argued motion is the discriminator at 2–5 km, but YOLO is per-frame and
     ByteTrack/BoT-SORT only link boxes — nothing consumed the temporal signal. -->

A track-level stage consumes the whole track instead of one frame:

- **Per-track features**, aggregated from `metadata.json`: median and `p90` groundspeed, vertical
  bob amplitude and dominant frequency, flap-rate estimate (`2–6 Hz`, birds only), aspect-ratio
  variance, IR hotspot count and area (from `instance_segmentation`), trajectory curvature,
  range rate, and track lifetime.
- **Classifier**: a small model (MLP or gradient-boosted trees) over those aggregates → class +
  confidence per track. Cheap, debuggable, and it needs no new labels — the per-frame metadata is
  already a superset of what it eats.
- **`track_id` policy**: an id survives occlusion and re-acquisition for up to `2 s`; beyond that
  it is a new id. `track_state` is written per frame so the policy is auditable.
- **Evaluation is per track**, not per frame, for the `2–5 km` buckets — that is the metric the
  dataset exists to move.

### 5.3 Dataset composition, split and validation

<!-- fix(#13): no clip counts, no class balance, no split, and no way to tell whether synthetic
     clips look real. -->

| Item                 | Value                                                                                                    |
| -------------------- | -------------------------------------------------------------------------------------------------------- |
| Total clips          | `20,000`                                                                                                 |
| Per range bucket     | `0.20` each = `4,000` per bucket (`300–800`, `800–1200`, `1200–2000`, `2000–3500`, `3500–5000 m`)         |
| Class mix per bucket | `quad 75 %`, `bird 25 %` (`fixed_wing` and `decoy` deferred; decoys will be added in the future) |
| Background mix       | `sky 40 %`, `horizon 30 %`, `ground clutter 30 %` — hard cases oversampled inside the long buckets       |
| Split                | `70 / 15 / 15` **by terrain sector**, never by clip: adjacent clips from one sector would leak           |
| Real held-out set    | `200–500` real clips, same optics, never trained on                                                      |
| Reported metrics     | per-bucket recall and precision at a fixed false-alarm rate, plus per-track accuracy (§5.2)              |

Sim-to-real is **measured, not assumed**: report the per-bucket recall delta between the real
held-out set and the synthetic val split, and treat a large Tier 2 IR delta as a signal to revisit
§3.6's compositing rather than to add more domain randomisation.

---

## 6. `DatagenConfig`

<!-- fix(#12): the inline sketch is deleted. It duplicated the class, carried a mutable default
     that raised at import, and would drift from code the moment either changed. -->

The config lives in `app/datagen/config.py` — imported, never copied, the same rule as
`app/training/config.py`. Facts that are easy to get wrong are derived properties rather than
fields: `fps` (per tier), `frames_per_clip` (`duration × fps`), `shutter_max_s` (`1 / fps`),
`range_m` (per tier). `app/test/test_datagen_config.py` guards the fps derivation, the shutter law
and the bucket contiguity that this document previously only asserted in prose.

---

## 7. Build Order (`app/datagen/`)

1. **`config.py`** — the dataclass plus the pinned constants (fps per tier, range buckets, class
   ids). Imported by everything below; no Isaac dependency, so it is unit-testable in the uv env.
2. **`terrain_builder.py`** — offline script implementing §1.2.1. Writes `map_10km.usd` (render
   mesh + decimated collider) and `ground_z.npy`. Run once, not per clip.
3. **`assets.py`** — builds/loads drone USDs with thermal attributes on motor bells and battery;
   procedural articulated bird USD with wings driven by a sine wave in the step loop; decoy +
   fixed-wing assets.
4. **`rig.py`** — spawns Tier 1 (`ivaster_fl100`) and Tier 2 (`hzsoar_ptz`) camera rigs via
   `omni.replicator.core` render products, requests the §3.5 AOV set, implements the §3.3 scan
   model, far clip `12,000 m`.
5. **`ir_composite.py`** — the §3.6 compositor: part emissivity → temperature → NETD/FPN →
   white-hot mapping. Pure NumPy, testable against the spike frames.
6. **`generate.py`** — CLI entrypoint:
   `--sensor tier1|tier2 --clips 50 --duration 6 --headless`.
   Steps physics/kinematics and writes `eo.mp4`, `ir.mp4`, `labels.npz`, `metadata.json`.
7. **`export_yolo.py`** — materialises per-frame `.txt` labels from `labels.npz` for Ultralytics.

### 7.1 Compute budget

<!-- fix(#14): no render-time estimate existed. The rule is: measure one clip before quoting a
     total, and never render two resolutions per clip for one dataset. -->

- **Measure first.** Time one `250`-frame clip end to end on the Isaac box and record wall-clock
  fps. Every number below is derived from that measurement, not assumed.
- **Frames to render:** at the pinned `60 Hz` / `30 Hz`, `20,000` clips average ~`340` frames →
  roughly `6.8 M` frames. At measured `N` fps the wall clock is `6.8e6 / N` seconds.
- **Storage:** mp4 at ~`3 Mbps` is ~`4 MB` per modality per `10 s` clip → ~`150 GB` for the full
  set. Raw PNG frames would be `~9 TB`; don't.
- **Do not render two resolutions.** The lower resolution is derivable from the native frame, so a
  second render is pure cost. `1024×1024` is a centre crop applied offline (§3.5).
- **Reuse boundary:** the Isaac _environment_ is reused; the datagen code is new. Nothing in
  `app/` currently uses Replicator, and `app/datagen/` starts from `config.py`.

---

## 8. Open Items

Resolved:

- **Terrain variants** — dropped. One baked map plus per-clip sector, lighting and scatter
  randomisation (§1.2).
- **`track_id` policy** — pinned in §5.2: survives up to `2 s` of occlusion, new id after.

Still open:

- **Tier 2 defog curve values** — the mechanism is pinned (§4: a `256`-point LUT at
  `app/datagen/defog_lut.npz`, hash recorded per run), but the curve itself is not generated yet,
  and until it is, Tier 2 EO is rendered with defog **off** rather than with an improvised curve.
- **Fiber-optic tether** — model the spool/line for Tier 1 close-range clips, or explicitly
  exclude it? Currently unresolvable past ~`800 m`, so it is an asset-authoring decision (§2).
- **IR compositing validation** — §3.6 must be checked against real LWIR frames of a small
  multirotor before the full run; this is the spike that gates `assets.py` and `ir_composite.py`.

---

## 9. Fix map

Which change in this document answers which issue. Every inline change is also tagged
`<!-- fix(#n): ... -->`, so `grep -n 'fix(#' app/datagen/plan.md` lists them in file order.

| Change | Fixes | Section |
| --- | --- | --- |
| IR composited from AOVs + per-part emissivity, no thermal AOV assumed | #9 | §3.6 |
| Quad narrowed to `0.45–1.0 m` tip-to-tip; micro/heavy dropped | #10 | §2, §0.1 |
| `2×2 px` minimum IR box; sub-pixel targets go to `unlabeled_targets` | #10 | §5.1 |
| "Two cues or regenerate" relaxed to a degraded-cue rule at long range | #10 | §2 |
| Track-level feature list, small classifier, per-track evaluation | #11 | §5.2 |
| `track_id` survives `2 s` of occlusion, then a new id | #11, #12 | §5.2, §8 |
| Reconciled-values table replaces the unverifiable "project notes win" rule | #12 | §0.1 |
| `DatagenConfig` extracted to `config.py`; mutable default fixed | #12 | §6, `config.py` |
| Frame rate pinned per tier (`60 / 30 Hz`) + `shutter ≤ 1/fps` law | #12 | §3.1, §0.1 |
| Render path pinned: one native pass, zoom is a crop, per-sensor square train crop | #12, #14 | §3.5 |
| AOV split: heavy buffers on the IR camera only (≈5× less readback) | #14 | §3.5 |
| Train crop must contain the target (regenerate beyond 5 % of frames) | #14 | §5.1 |
| Terrain recipe: ridged multifractal, wadis, decimated collider, emissivity | #12 | §1.2.1 |
| Heat shimmer, camera-level wind jitter, shared `β`, defog LUT | #12 | §4 |
| Class-id table, label sharing, occlusion and empty-frame rules | #12 | §5.1 |
| Range buckets incl. the `300–800 m` close bucket | #13, #12 | §0.1, §5.3 |
| `20,000` clips, `0.20` per bucket, class mix | #13 | §5.3, `config.py` |
| `70 / 15 / 15` split by terrain sector, not by clip | #13 | §5.3 |
| Real held-out set + measured sim-to-real delta | #13 | §5.3 |
| Compute budget, one native render, per-clip `.npz` labels | #14 | §7.1, §5 |

### Source Doc: `app/datagen/implementation_guide.md`

# Datagen Implementation Guide: Foundations, Formulas & Commands

**State:** `app/datagen/config.py` and `app/datagen/plan.md` are committed (`05050f0`). No
implementation files exist yet. This guide covers the physics, math and 1–4 formulas/commands
needed to build each remaining module in `app/datagen/`.

**Format note:** all formulas are plain ASCII inside fenced blocks, so they render identically in
a terminal, VS Code, GitHub and Obsidian. Variable names match the Python code you will write
(`t_amb`, `sigma_netd`, `ifov`), so the formula is also a naming spec.

---

## 0. The three unconditional truths

Lock these in first. Every formula below is a consequence of one of them.

1. **Every synthetic image is a 2D array of numbers derived from 3D geometry.**
   EO is `(H, W, 3)` reflected light. IR is `(H, W)` emitted heat. Isaac Sim simulates visible
   light only, so **every IR frame here is computed from Isaac's geometry masks plus a heat
   equation in NumPy** — it is never rendered.

2. **Every zoom, resolution and crop rule reduces to one invariant: angle per pixel.**
   ```
   ifov = pixel_pitch / focal_length        [radians per pixel]
   metres_covered_by_one_pixel = R * ifov   [R = slant range]
   ```
   Resizing an image averages neighbouring pixels, which changes `ifov`. Cropping cuts the outer
   margins and leaves `ifov` untouched — which is why §3.5 crops and never resizes.

3. **Throughput is decided at the GPU→CPU boundary.**
   One frame of heavy AOVs at 2560×1440 is ~200 MB copied across PCIe. At 6.8 M frames that is
   the dominant cost, not the shading. So: never request an AOV larger than its consumer needs,
   and never run CPU math on the render thread.

### Dependency map

```
[Truth 1: IR = masks + heat math] ---> ir_composite.py
                                  |--> terrain_builder.py   (heightmap + ground_z.npy)
                                  '--> assets.py            (part temperature table)

[Truth 2: ifov = pitch / focal, invariant under crop]
                                  |--> rig.py               (optics, spawn cone, PTZ)
                                  '--> export_yolo.py       (native -> crop coordinate remap)

[Truth 3: GPU->CPU boundary is the bottleneck]
                                  |--> rig.py               (AOVs: heavy ones on IR camera only)
                                  '--> generate.py          (sharding, worker pool, encoding)
```

---

## Module 1 — `app/datagen/terrain_builder.py`

**Why.** Rebuilding a 10×10 km mesh per clip costs 3–5 s × 20,000 clips ≈ 25 h of wasted CPU.
Raycast AGL checks are also slow. So: build the map once, export `map_10km.usd`, and save a
1000×1000 elevation grid to `ground_z.npy` for O(1) altitude lookups.

**The four formulas.**

1. Ridged multifractal — sharp limestone crests instead of rounded hills:

```
z_ridge(x, y) = SUM over k = 0..5 of  w^k * (1 - |n(x * 2^k / lambda_0, y * 2^k / lambda_0)|)^2

    lambda_0 = 4096 m       base wavelength
    w        = 0.5          gain per octave
    n(.)     = simplex/perlin noise in [-1, 1]
    |.|      makes the zero crossings sharp ridges
```

2. Domain-warped wadi — a straight valley reads as fake, so the centreline follows noise:

```
x_c(y)   = A * n(y / lambda_w)                                    A = 120 m

z_wadi(x, y) = z_ridge(x, y) - D * exp( -(x - x_c(y))^2 / (2 * sigma_w^2) )

    D        = 20..60 m     channel depth
    sigma_w  = channel half-width
```

3. Terrace quantisation on mid-slopes (20°..38°) — reads as Mediterranean terracing:

```
z_terrace = (1 - alpha) * z_wadi + alpha * step_h * floor(z_wadi / step_h)

    step_h = 8..15 m
    alpha  = 0 below 20 deg slope, 1 above 38 deg, ramped between
```

4. Bilinear heightmap lookup — nearest-neighbour quantises AGL by up to 5 m, which matters for a
   drone at 15 m AGL:

```
u = (x + 5000) / 10        v = (y + 5000) / 10
i = floor(u)   s = u - i   j = floor(v)   t = v - j

z_ground(x, y) = (1-s)*(1-t) * Z[i,   j  ]
               +      s *(1-t) * Z[i+1, j  ]
               + (1-s)*     t  * Z[i,   j+1]
               +      s *    t  * Z[i+1, j+1]
```

**Build commands.**

```bash
python -m app.datagen.terrain_builder --octaves 6 --wavelength 4096 --terraces
# writes app/datagen/ground_z.npy + app/datagen/map_10km.usd (USD export needs Isaac's pxr)
```

---

## Module 2 — `app/datagen/assets.py`

**Why.** At 2–5 km a 0.45 m quad and a 0.5 m bird are both 1.7–4 px. Shape cannot separate them.
Two things survive at that scale: **where the heat is concentrated**, and **how the object moves
over 5–10 s**.

**The three formulas.**

1. Per-part thermal table — what the IR compositor reads:

```
epsilon_rotor      = 0.95    delta_t_rotor      = +35 K
epsilon_frame      = 0.85    delta_t_frame      = +2  K
epsilon_bird_core  = 0.98    delta_t_bird_core  = +12 K
epsilon_bird_wing  = 0.98    delta_t_bird_wing  = 0  K   (cooler, pulsing)

t_part = t_amb + delta_t_part
```

2. Bird kinematics — sinusoidal bobbing with the wing flap lagging by 90°:

```
z(t)   = z_0 + A_z * sin(2 * pi * f * t)          f = 2..6 Hz
phi(t) = phi_max * cos(2 * pi * f * t)            A_z = vertical bob amplitude
```

3. Apparent pixel span — this is what the 2×2 px rule measures:

```
N_px = S / (R * ifov)

    S = 0.45..1.0 m   tip-to-tip incl. propellers
    if N_px < 2 in IR -> metadata["unlabeled_targets"], not labels.npz
```

**Sanity check you can run by hand:** 0.45 m at 5 km on Tier 2 IR
(`ifov = 0.0533 mrad`) gives `0.45 / (5000 × 0.0000533) ≈ 1.7 px`. At 2 km it is 4.2 px. That is
the whole reason behind the degraded-cue rule in §2.

---

## Module 3 — `app/datagen/rig.py`

**Why.** A 3.9°–4.4° FOV aimed at a 10×10 km map sees empty sky ~99 % of the time if targets spawn
uniformly. And heavy AOVs on the EO camera waste ~5× the readback.

**The four formulas / rules.**

1. Optics — derive FOV from sensor geometry, never hardcode it:

```
sensor_w_mm = N_x * pitch_um / 1000
hfov        = 2 * atan( sensor_w_mm / (2 * f_mm) )
ifov        = pitch_um / f_mm                     # um/mm -> mrad

Tier 1 IR: 12/100 = 0.12   mrad/px
Tier 2 IR: 12/225 = 0.0533 mrad/px
```

2. Frustum-cone spawn — sample inside the cone, then clamp altitude:

```
p_target(0) = p_cam + R * R_rot(d_az, d_el) * u_hat

    R            ~ U(R_min, R_max)
    d_az, d_el   ~ U(-0.6 * fov, +0.6 * fov)
    AGL          = z_target - z_ground(x, y)   clamped to [15, 300] m
```

3. Rate-limited PTZ — the camera cannot teleport to the target:

```
psi_dot = clip(Kp * psi_err + Kd * psi_err_dot, -w_max, +w_max)
psi_cam = quantize(psi) + eta_wind(t)

    w_max   = 150 deg/s
    quantize= 0.003 deg pan / 0.001 deg tilt   (harmonic drive)
    eta_wind= camera-only jitter, never applied to the target
```

4. AOV split — the throughput rule from Truth 3:

```python
rp_eo = rep.create.render_product(cam_eo_path, cfg.native_res("eo"))
for name in EO_AOVS:          # rgb, bounding_box_2d_tight, camera_params
    rep.annotators.get(name).attach([rp_eo])

rp_ir = rep.create.render_product(cam_ir_path, cfg.native_res("ir"))
for name in IR_AOVS:          # seg, normals, depth, motion_vectors, boxes, camera_params
    rep.annotators.get(name).attach([rp_ir])
```

---

## Module 4 — `app/datagen/ir_composite.py`

**Why.** This is issue #9. You cannot make IR by inverting the RGB image: a white cold airframe is
bright in RGB and dark in IR, a matte-black hot motor is dark in RGB and white-hot in IR. So the
thermal signal is built in **temperature space** from geometry AOVs, noise is added there, and only
then is it mapped to 8-bit.

**The four formulas.**

1. Background temperature — solar heating plus the dawn/dusk crossover:

```
cos_inc  = max(0, dot(n_hat(u,v), s_hat))
t_bg(u,v) = t_amb
          + delta_t_solar(alpha_sun) * cos_inc
          + delta_t_inertia(material_id(u,v))

    alpha_sun = sun elevation
    at alpha_sun ~ 0 (dawn/dusk) delta_t_solar -> 0, so rock == air (thermal crossover)
```

2. Per-part radiance + Beer–Lambert transmittance:

```
beta          = 3.912 / V_vis                V_vis = 3000..20000 m
tau(u,v)      = exp(-beta * d(u,v))          d from distance_to_image_plane

t_scene(u,v)  = t_bg where no target, t_amb + delta_t_part inside mask M_k
t_sensor(u,v) = tau * (epsilon * t_scene + (1 - epsilon) * t_amb)
              + (1 - tau) * t_atm
```

3. Sensor noise in temperature space — before display mapping, never after:

```
t_noisy = t_sensor + N(0, sigma_netd^2) + fpn(u, v)

    sigma_netd = 0.050 K   (NETD <= 50 mK)
    fpn        = static per-pixel offset, fixed per clip
```

4. Fixed-gain White-Hot mapping — no per-frame AGC, or absolute contrast cues vanish:

```
I = round( 255 * clip( (t_noisy - t_min) / (t_max - t_min), 0, 1 )^gamma )

    t_min, t_max, gamma fixed for a run
```

**Heat shimmer** is a whole-frame 2D warp, applied to the composite so target and background move
together:

```
u' = u + du(u, v, t)      v' = v + dv(u, v, t)
amplitude ~ focal_length * (t_ground - t_air)   , disabled below 300 mm focal
```

---

## Module 5 — `app/datagen/generate.py`

**Why.** 6.8 M frames cannot be composited and encoded synchronously on the render thread, and a
2 px dot at 4 km is only classifiable from its motion.

**The four rules / formulas.**

1. Shutter law and frame count — derived, never configured:

```
t_shutter = min(t_sampled, 1 / fps)
n_frames  = round(duration_s * fps)

    fps 60 (Tier 1) -> 300..600 frames per clip
    fps 30 (Tier 2) -> 150..300 frames per clip
```

2. Square centre crop + containment check (§3.5, §5.1):

```
C  = cfg.train_crop_px(modality)        # 512 (Tier 1 IR) or 1024 (EO, Tier 2 IR)
x0 = (W - C) // 2                       y0 = (H - C) // 2

inside_ratio = n_inside / n_visible
if inside_ratio < 0.95: discard and regenerate the clip
```

3. Track features — the answer to issue #11, computed over one track:

```
speed_med = median(||v(t)||)        speed_p90 = p90(||v(t)||)
f_peak    = argmax over f in [1, 10] Hz of |FFT(z_tilde)(f)|
kappa     = median( ||v x a|| / ||v||^3 )
track_id survives an occlusion gap <= 2.0 s
```

4. Sharded CLI — one process per GPU, N cameras per process:

```bash
# pilot: 2,000 stratified clips (400 per bucket) to measure N fps
python -m app.datagen.generate --sensor tier1 --clips 1000 --shard 0/2 --headless
python -m app.datagen.generate --sensor tier2 --clips 1000 --shard 1/2 --headless

# anything that does not need Isaac
uv run pytest app/test/test_datagen_config.py -q
```

---

## Module 6 — `app/datagen/export_yolo.py`

**Why.** 6.8 M individual `.txt` files exhaust inodes and kill disk I/O. Store one `labels.npz` per
clip (20,000 files) and materialise Ultralytics `.txt` only when a training run needs it.

**The coordinate remap** — native raster `(W, H)` → square crop `(C, C)`:

```
c_x' = ( c_x * W - (W - C) / 2 ) / C
c_y' = ( c_y * H - (H - C) / 2 ) / C
w'   = ( w   * W ) / C
h'   = ( h   * H ) / C
```

```python
data = np.load(clip_dir / "labels.npz")   # frame, class_id, cx, cy, w, h, track_id, occluded
# remap as above, then emit labels/frame_XXXX.txt per frame
```

**Check:** a box at `c_x = 0.5, c_y = 0.5` must land at `0.5, 0.5` after the remap for any `W, H, C`.
That is a one-line unit test worth writing first.

---

## Build order and what blocks what

| # | Module | Needs Isaac? | Blocks |
| --- | --- | --- | --- |
| 1 | `ir_composite.py` | no — NumPy only | #9, `assets.py` tuning |
| 2 | `terrain_builder.py` (heightmap half) | no (USD export: yes) | `rig.py` |
| 3 | `export_yolo.py` | no | training loader |
| 4 | `assets.py` | yes | `rig.py` |
| 5 | `rig.py` | yes | `generate.py` |
| 6 | `generate.py` | yes | the 20k run |

Start at 1: it is the issue #9 blocker, it is testable with synthetic masks on any machine, and it
is the only piece whose quality cannot be verified by reading code.

### Source Doc: `app/datagen/isaac_catchup.md`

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

### Source Doc: `app/datagen/sketchfab_models.md`

# Curated Sketchfab Models for `app/datagen/` (Milestone B2)

Source collection inspected:
`https://sketchfab.com/bearatcn/collections/04939948b70145d6bc3309e51f64bf5f-12f0d5568c1445adbbdda198f67aae66`
(68 models total; items 1–17 and 23–29 are drones, items 18–68 are mechs/robots/props and skipped).

---

## 1. Technical Rule for Thermal Compositing (`ir_composite.py`)

`ir_composite.py` requires distinct instance/part masks for:
- **Hotspots:** `SEG_QUAD_ROTOR` (`+35 K`, `epsilon = 0.95`) or `SEG_FIXED_WING_EXHAUST` (`+60 K`, `epsilon = 0.95`)
- **Cool body:** `SEG_QUAD_FRAME` (`+2 K`, `epsilon = 0.85`)
- **Bird parts:** `SEG_BIRD_CORE` (`+12 K`) vs `SEG_BIRD_WING` (`+1 K`)

When importing external Sketchfab meshes into `assets.py`:
1. **Multi-object CAD/Blender models** (e.g., `92152c31...` with 5 separate objects) map their 4 rotor sub-meshes directly to `SEG_QUAD_ROTOR` and the body to `SEG_QUAD_FRAME`.
2. **Single-mesh AI models** (`[Meshy]`, `[Rodin]`, `[Krea.AI]`) are fused into 1 mesh. For these, `assets.py` uses the mesh as `SEG_QUAD_FRAME` for EO visual fidelity and overlays 4 small procedural motor-bell cylinders at the arm tips tagged `SEG_QUAD_ROTOR` so the IR hotspots stay physically accurate.

---

## 2. Class 0 — `quad` (`0.45–1.0 m` tip-to-tip incl. propellers)

All picks below are from `bearatcn`'s collection and are **free to download** under Creative Commons licenses.

| Priority | Name | UID | Faces | License | Topology / Notes | URL |
| --- | --- | --- | --- | --- | --- | --- |
| **1 (Primary)** | **FPV Drone** | `92152c31ec9a4a87b2a0478bd114d293` | `27,946` | CC-BY | **5 separate objects** (frame + 4 rotors). Cleanest direct mapping to `SEG_QUAD_FRAME` + `SEG_QUAD_ROTOR`. | https://sketchfab.com/3d-models/fpv-drone-92152c31ec9a4a87b2a0478bd114d293 |
| **2 (Combat FPV)** | **FPV kamikaze drone Low-poly** | `87f5bbb5b08641b782bc084ddd4082a7` | `24,460` | CC-BY | Blender 4.3 model with removable under-slung anti-tank warhead and top battery. | https://sketchfab.com/3d-models/fpv-kamikaze-drone-low-poly-87f5bbb5b08641b782bc084ddd4082a7 |
| **3 (Close EO `300–800 m`)** | **Combat FPV drone** | `df640a20c2af49a6af7c371b2d49d51f` | `39,716` | CC-BY | Improvised combat FPV with RPG-7 warhead and nose wire trigger; strong close-range visual detail. | https://sketchfab.com/3d-models/combat-fpv-drone-df640a20c2af49a6af7c371b2d49d51f |
| **4 (Fiber-optic spool)** | **[Meshy] Tail FPV Optic Fibre Drone** | `0f037de4489b4c6eaae3edc4d9ae23b2` | `24,015` | CC-BY | Single AI mesh with prominent rear fiber-optic guidance spool (`plan.md` §2 threat band). Overlay 4 procedural motor hotspots for IR. | https://sketchfab.com/3d-models/meshy-tail-fpv-optic-fibre-drone-0f037de4489b4c6eaae3edc4d9ae23b2 |
| **5 (Fiber-optic spool alt)** | **[Rodin] Long FPV Optic Fibre Drone** | `b7ca3ae3f8294752bcab959fb3b756b4` | `38,354` | CC-BY | Single AI mesh, elongated fiber-optic spool + dropper frame. | https://sketchfab.com/3d-models/rodin-long-fpv-optic-fibre-drone-b7ca3ae3f8294752bcab959fb3b756b4 |
| **6 (Distant LOD `2–5 km`)** | **Fpv Drone (Low-poly)** | `30f38473936b4b0b96642b28304e98f5` | `3,234` | CC-BY | Ultra-lightweight (`3.2k` faces); ideal at `2000–5000 m` where the drone subtends `1–7 px`. | https://sketchfab.com/3d-models/fpv-drone-30f38473936b4b0b96642b28304e98f5 |
| **7 (Large `1.0 m` bound)** | **Vampire UAV (BabaYaga)** | `f49e65781b32465c86841617e82fcae7` | `16,254` | CC-BY-NC-SA | Heavy multirotor for the `1.0 m` upper end of the quad span band. | https://sketchfab.com/3d-models/vampire-uav-babayaga-f49e65781b32465c86841617e82fcae7 |
| **8 (Commercial quad)** | **FPV-dron_NonStop** | `c75dea6e3ae441ac87f292efb17f5bae` | `24,713` | CC-BY | Handcrafted 4K textures, standard 7–10 inch FPV silhouette. | https://sketchfab.com/3d-models/fpv-dron-nonstop-c75dea6e3ae441ac87f292efb17f5bae |

---

## 3. Class 1 — `fixed_wing` (`1.2–2.5 m` span, `+60 K` exhaust)

Found via Sketchfab downloadable search to match the `1.2–2.5 m` tactical/loitering wingspan band:

| Priority | Name | UID | Faces | License | Notes | URL |
| --- | --- | --- | --- | --- | --- | --- |
| **1 (Distant LOD)** | **Lancet Zala-52 (Low-poly)** | `e6bbd4ae1c3543339160317fb111b502` | `1,201` | CC-BY | Cruciform X-wing loitering munition (`~1.6 m` span), fast raytracing. | https://sketchfab.com/3d-models/none-e6bbd4ae1c3543339160317fb111b502 |
| **2 (Close EO)** | **Lancet** | `311f824410b840cf8da15f951b791e01` | `14,716` | CC-BY | Detailed X-wing silhouette for `300–1200 m`. | https://sketchfab.com/3d-models/none-311f824410b840cf8da15f951b791e01 |
| **3 (Recon wing `2.0 m`)** | **DeViRo Leleka-100 Fixed-wing UAV** | `ac9fafc59bbe4991820bf21a3f3b1d17` | `35,830` | CC-BY | Classic high-wing recon UAV (`~2.0 m` span). | https://sketchfab.com/3d-models/none-ac9fafc59bbe4991820bf21a3f3b1d17 |
| **4 (Recon wing `2.5 m`)** | **Orlan-10** | `e2efb223c1814b7291818a9a7b4e80c5` | `37,636` | CC-BY | Nose engine/exhaust (`+60 K` hotspot) + high-wing fuselage. | https://sketchfab.com/3d-models/none-e2efb223c1814b7291818a9a7b4e80c5 |

---

## 4. Class 3 — `bird` (`0.25–1.0 m` span, `2–6 Hz` flap, flocks of `1–15`)

| Priority | Name | UID | Faces | Animations | Notes | URL |
| --- | --- | --- | --- | --- | --- | --- |
| **1 (Flock LOD)** | **Bird Flying Animation** | `61e8ff53d4e845d5b0aeaaf39b5869ef` | `174` | `1` flap cycle | Only 174 faces — 15-bird flock costs `<3,000` faces total; flap speed scales to `2–6 Hz`. | https://sketchfab.com/3d-models/none-61e8ff53d4e845d5b0aeaaf39b5869ef |
| **2 (Close EO)** | **Flying Seagull** | `07dde3ea7d9048588d3c4edfd37ac20d` | `1,182` | `3` cycles | `~0.9 m` wingspan, good silhouette for `300–800 m`. | https://sketchfab.com/3d-models/none-07dde3ea7d9048588d3c4edfd37ac20d |

---

## 5. Class 2 — `decoy` (`0.2–1.5 m`, `+8 K`, clusters of `1–15`)

- Decoys (balloons, corner-reflector gliders, styrofoam dummy wings) are best spawned procedurally or by re-skinning the low-poly `Lancet Zala-52` (`1,201` faces) / sphere-cone primitives with a **single uniform material (`SEG_DECOY`, `+8 K`, no `+35 K`/`+60 K` motor hotspot)**.

---

## Layer Catalog: Synthetic Datagen (`layer:datagen-synthetic`)

Synthetic EO/IR Counter-UAS dataset generation pipeline, 10 km terrain/USD scene construction, thermal LWIR compositing, PTZ camera rigs, and flight profiles.

### Feature Containers

- **Pipeline Orchestration & Config**: `.DS_Store`, `__init__.py`, `config.py`, `generate.py`, `export_yolo.py`
- **Scene, Terrain & Thermal IR Synthesis**: `terrain_builder.py`, `assets.py`, `ir_composite.py`, `rig.py`, `tree_verify.py`
- **Flight Profiles & Inbound Gates**: `movements.json` (app/datagen/movements.json), `movements.py`, `inbound.py`
- **Datagen Architecture & Specs**: `docs.md` (app/datagen/docs.md), `implementation_guide.md` (app/datagen/implementation_guide.md), `isaac_catchup.md` (app/datagen/isaac_catchup.md), `plan.md` (app/datagen/plan.md), `sketchfab_models.md` (app/datagen/sketchfab_models.md)

### Files in `layer:datagen-synthetic` (18 files)

#### `app/datagen/.DS_Store`

- **Complexity**: `simple` | **Tags**: metadata, macos, filesystem
- **Summary**: macOS Finder directory metadata file inside app/datagen, skipped as binary during structural extraction.
- **Lesson Overview**: macOS Finder directory metadata file inside app/datagen, skipped as binary during structural extraction.

#### `app/datagen/__init__.py`

- **Complexity**: `simple` | **Tags**: package-marker, datagen, python
- **Summary**: Empty package marker for the app.datagen synthetic EO/IR dataset generation subpackage.
- **Lesson Overview**: Empty package marker for the app.datagen synthetic EO/IR dataset generation subpackage.

#### `app/datagen/assets.py`

- **Complexity**: `complex` | **Tags**: datagen, thermal-assets, hotspot-projection, sketchfab, tested
- **Summary**: Manages 3D target asset thermal configurations, 3D-to-2D +K hotspot projection onto IR frames, and Sketchfab mesh/tree downloading.
- **Outgoing Dependencies**: imports -> `config.py`; imports -> `ir_composite.py`; tested_by -> `test_assets.py`
- **Used By**: `generate.py` (imports); `rig.py` (imports); `test_assets.py` (imports); `test_forest.py` (imports); `test_generate.py` (imports); `test_mountains.py` (imports); `test_rig.py` (imports); `test_sector_camera.py` (imports); `docs.md` (app/datagen/docs.md) (documents); `implementation_guide.md` (app/datagen/implementation_guide.md) (documents); `plan.md` (app/datagen/plan.md) (documents); `sketchfab_models.md` (app/datagen/sketchfab_models.md) (documents)
- **Contained Symbols**:
  - `Hotspot3D` (`class` [L89-L113]): Dataclass representing a normalized 3D thermal hotspot on a unit-span mesh that converts to metric offsets and radii.
  - `AssetThermalConfig` (`class` [L117-L202]): Configuration dataclass pairing a target mesh asset with its base emissivity, temperature delta, flap frequency, and 3D hotspots.
  - `load_catalog` (`function` [L205-L212]): Scans the mesh asset directory for USD models and returns a slug-keyed catalog of AssetThermalConfig instances.
  - `project_hotspots` (`function` [L215-L252]): Projects an asset's 3D +K hotspots into 2D IR pixel coordinates and Gaussian radii scaled by span, depth, and focal length.
  - `download_sketchfab_model` (`function` [L255-L289]): Downloads and extracts a target 3D mesh archive from the Sketchfab v3 download API using an authentication token.
  - `download_mountain_trees` (`function` [L292-L329]): Downloads and extracts the Mountain Trees Sketchfab asset pack into the tree meshes directory.
  - `main` (`function` [L332-L355]): CLI entry point for listing the asset catalog or downloading target and tree meshes from Sketchfab.
- **Lesson Overview**: Manages 3D target asset thermal configurations, 3D-to-2D +K hotspot projection onto IR frames, and Sketchfab mesh/tree downloading.

#### `app/datagen/config.py`

- **Complexity**: `moderate` | **Tags**: configuration, datagen, sensor-tiers, data-model, tested
- **Summary**: Defines DatagenConfig and canonical dataset constants (sensor tiers, range buckets, native/crop resolutions, AOV splits, and class IDs).
- **Outgoing Dependencies**: tested_by -> `test_datagen_config.py`
- **Used By**: `assets.py` (imports); `generate.py` (imports); `rig.py` (imports); `tree_verify.py` (imports); `test_assets.py` (imports); `test_datagen_config.py` (imports); `test_export_yolo.py` (imports); `test_forest.py` (imports); `test_generate.py` (imports); `test_inbound.py` (imports); `test_mountains.py` (imports); `test_movements.py` (imports); `test_rig.py` (imports); `test_sector_camera.py` (imports); `test_vision_dataset.py` (imports)
- **Contained Symbols**:
  - `DatagenConfig` (`class` [L68-L151]): Central dataclass defining world dimensions, clip duration, sensor tier, background mix, atmospheric/sensor noise parameters, and derived optics/FPS properties.
- **Lesson Overview**: Serves as the single source of truth for synthetic EO/IR dataset generation constants and `DatagenConfig` defaults. Pins sensor tier frame rates, contiguous range buckets, native sensor resolutions, center training crops, and split EO/IR AOV contracts.
- **Detailed Line-by-Line Lesson**:
  - **Sensor Tiers, Range Buckets & AOV Contracts (L10-L65)**: Defines `FPS_BY_TIER` (`tier1` 60 fps, `tier2` 30 fps), contiguous `RANGE_BUCKETS_M` from 300 m to 5000 m with `BUCKET_WEIGHTS`, `CLASS_IDS`, `NATIVE_RES` vs. `TRAIN_CROP_PX` (keeping mrad/px without upscaling), and `EO_AOVS`/`IR_AOVS` to avoid costly readbacks.
  - **DatagenConfig Fields & Validation (L67-L121)**: The `DatagenConfig` dataclass holds terrain bounds, clip duration, sensor tier and range caps, background mix probabilities, visibility, NETD noise, shutter bounds, and output flags, with `__post_init__()` validating `sensor_tier` and positive ordered `shutter_s`.
  - **Derived Sensor & Frame-Rate Properties (L123-L151)**: Properties and helpers compute `fps`, `shutter_max_s` (`1.0 / fps`), `frames_per_clip`, tier-specific `range_m`, `native_res()`, `train_crop_px()`, and `effective_shutter_s()` clamped to one frame period.

#### `app/datagen/docs.md`

- **Contained Symbols**:
  - `docs.md` (`document`): Milestone-by-milestone implementation notes for the synthetic EO/IR Counter-UAS datagen pipeline, covering thermal IR compositing, terrain USD export, Sketchfab hotspots, PTZ camera rigs, clip generation, benchmarking, declarative movements, and forest/mountain backgrounds.
- **Lesson Overview**: Milestone-by-milestone implementation notes for the synthetic EO/IR Counter-UAS datagen pipeline, covering thermal IR compositing, terrain USD export, Sketchfab hotspots, PTZ camera rigs, clip generation, benchmarking, declarative movements, and forest/mountain backgrounds.

#### `app/datagen/export_yolo.py`

- **Complexity**: `complex` | **Tags**: datagen, yolo-export, bounding-box, crop-math, tested
- **Summary**: Remaps native-raster bounding boxes into centered square training crops and exports per-frame YOLO text label files with drop-reason tracking.
- **Outgoing Dependencies**: tested_by -> `test_export_yolo.py`
- **Used By**: `generate.py` (imports); `rig.py` (imports); `test_export_yolo.py` (imports); `test_rig.py` (imports); `docs.md` (app/datagen/docs.md) (documents); `implementation_guide.md` (app/datagen/implementation_guide.md) (documents); `plan.md` (app/datagen/plan.md) (documents)
- **Contained Symbols**:
  - `CropWindow` (`class` [L47-L59]): Immutable geometry descriptor holding native raster dimensions, centered crop size, and top-left crop pixel origin.
  - `crop_origin` (`function` [L62-L82]): Computes the exact integer top-left (ox, oy) pixel origin for a centered square crop without rounding drift.
  - `native_pixels` (`function` [L85-L94]): Converts normalized native bounding-box coordinates into pixel bounding edges within a CropWindow.
  - `_remap_with_reason` (`function` [L97-L123]): Remaps a native normalized box to centered-crop coordinates while returning the drop reason when clipped or too small.
  - `remap_box` (`function` [L126-L137]): Remaps one native-coordinate bounding box into crop-normalized YOLO coordinates, returning None if dropped.
  - `ExportStats` (`class` [L141-L162]): Counters tracking processed frames, kept boxes, and boxes dropped due to outside-crop, sub-2px size, or invalid geometry.
  - `load_labels` (`function` [L165-L174]): Loads bounding-box label columns from a labels.npz path, column mapping, or NumPy structured array.
  - `export_clip` (`function` [L177-L252]): Writes per-frame cropped-coordinate YOLO .txt label files from native labels and returns ExportStats.
  - `export_clip_full` (`function` [L255-L319]): Writes per-frame full native-resolution YOLO .txt label files without cropping and returns ExportStats.
  - `_demo_fixture` (`function` [L325-L342]): Creates a synthetic four-actor label fixture covering kept, clipped, outside, and too-small remapping outcomes.
  - `main` (`function` [L345-L392]): CLI entry point for running the YOLO export demo or converting a saved labels.npz file to text labels.
- **Lesson Overview**: Remaps native-raster bounding boxes into centered square training crops and exports per-frame YOLO text label files with drop-reason tracking.

#### `app/datagen/generate.py`

- **Complexity**: `complex` | **Tags**: datagen, pipeline, clip-generator, entry-point, tested
- **Summary**: Orchestrates stratified synthetic EO/IR clip generation, trajectory planning, streaming MP4/NPZ/YOLO output, throughput benchmarking, and pilot auditing.
- **Outgoing Dependencies**: imports -> `assets.py`; imports -> `config.py`; imports -> `export_yolo.py`; imports -> `inbound.py`; imports -> `ir_composite.py`; imports -> `movements.py`; imports -> `rig.py`; imports -> `terrain_builder.py`; tested_by -> `test_forest.py`; tested_by -> `test_generate.py`; tested_by -> `test_mountains.py`; tested_by -> `test_movements.py`; tested_by -> `test_sector_camera.py`
- **Used By**: `test_forest.py` (imports); `test_generate.py` (imports); `test_inbound.py` (imports); `test_mountains.py` (imports); `test_movements.py` (imports); `test_sector_camera.py` (imports); `commands.txt` (commands.txt) (documents); `err.txt` (err.txt) (related); `logserr.txt` (logserr.txt) (related); `movements.json` (app/datagen/movements.json) (configures); `docs.md` (app/datagen/docs.md) (documents); `implementation_guide.md` (app/datagen/implementation_guide.md) (documents); `isaac_catchup.md` (app/datagen/isaac_catchup.md) (documents); `plan.md` (app/datagen/plan.md) (documents); `mlops_pipeline.md` (future/mlops_pipeline.md) (documents)
- **Contained Symbols**:
  - `ClipSpec` (`class` [L123-L148]): Immutable specification capturing all sampled parameters for a single synthetic clip including tier, range bucket, asset, background, and movement plan.
  - `ClipResult` (`class` [L152-L161]): Summary dataclass returned after simulating and writing a clip, including directory, containment ratio, and track features.
  - `_sector_split` (`function` [L167-L174]): Deterministically assigns a terrain sector ID to train, val, or test splits (70/15/15) to prevent spatial leakage.
  - `tier_range_buckets` (`function` [L177-L181]): Filters RANGE_BUCKETS_M to the active sensor tier's maximum operational range.
  - `_focal_for_bucket` (`function` [L184-L187]): Selects the EO focal length in millimeters for a given sensor tier and range bucket.
  - `_target_tile_window` (`function` [L190-L198]): Computes a static square CropWindow centered on the target's projected pixel position and clamped inside the wide raster.
  - `sample_clip_spec` (`function` [L201-L293]): Samples a stratified ClipSpec across range buckets, target classes, assets, lighting, weather, background mode, and movement profiles.
  - `_sample_flock_offsets` (`function` [L299-L334]): Generates 3D V-formation or cluster offsets for multi-bird decoy flocks.
  - `_class_velocity_mps` (`function` [L337-L348]): Samples realistic flight speed in meters per second based on target class.
  - `simulate_clip_frames` (`function` [L351-L510]): Simulates target and PTZ trajectories over a clip, retrying until crop containment meets the minimum threshold.
  - `compute_track_features` (`function` [L516-L558]): Computes per-track temporal kinematics, flap frequency, aspect variance, and peak thermal delta features for downstream stages.
  - `crop_square` (`function` [L564-L566]): Slices a centered square crop from a frame using crop_origin without any resizing.
  - `_write_mp4_or_npz` (`function` [L569-L578]): Writes a sequence of frames to an MP4 file or falls back to NPZ if video encoding is unavailable.
  - `write_clip_bundle` (`function` [L581-L694]): Persists cropped EO/IR/regular videos, labels.npz, metadata.json, and YOLO text labels for a simulated clip.
  - `parse_shard` (`function` [L700-L712]): Parses a multi-GPU shard specification string like '1/4' into a zero-based index and total shard count.
  - `_StreamVideoWriter` (`class` [L715-L743]): Streaming MP4 video writer wrapper that encodes uint8 frames incrementally via imageio/ffmpeg without buffering clips in memory.
  - `has_terrain_los` (`function` [L746-L764]): Checks along sampled ray points whether the camera-to-target line of sight clears the terrain heightmap by a minimum margin.
  - `_min_los_lift_m` (`function` [L767-L792]): Computes the minimum upward altitude lift needed for every trajectory point to maintain terrain line of sight.
  - `_plan_clip_trajectory` (`function` [L795-L1029]): Analytically evaluates candidate movement trajectories and PTZ states before rendering until crop containment and terrain clearance pass.
  - `stream_clip_to_disk` (`function` [L1032-L1292]): Configures scene backdrops, plans trajectories, and streams both full wide and cropped EO/IR/regular videos plus labels directly to disk.
  - `render_inbound_verified_clip` (`function` [L1295-L1463]): Renders a close-range inbound approach clip, enforces inbound geometric verification, writes logs, and extracts 0/50/100% key frames.
  - `generate_dataset` (`function` [L1466-L1514]): Generates a sharded dataset of stratified clips by streaming each clip to disk and returning all ClipResults.
  - `BenchmarkReport` (`class` [L1521-L1530]): Dataclass summarizing measured rendering FPS and projected GPU hours for 2,000-clip pilot and 20,000-clip full datasets.
  - `benchmark_throughput` (`function` [L1533-L1572]): Measures rendering throughput on a benchmark clip and projects total GPU hours for 2k and 20k clip runs.
  - `audit_bucket_spans` (`function` [L1575-L1599]): Audits rendered IR bounding-box widths against optical projection expectations across range buckets.
  - `pilot_report` (`function` [L1602-L1627]): Aggregates on-disk clip metadata to verify range bucket balance, class distribution, and crop containment rates.
  - `_normalize_out_path` (`function` [L1630-L1635]): Translates WSL /mnt/<drive> paths into Windows paths when running under Windows Python.
  - `main` (`function` [L1638-L1831]): CLI entry point supporting dataset generation, benchmarking, Isaac inspection GUI, and inbound verification.
- **Lesson Overview**: Orchestrates stratified synthetic EO/IR dataset generation across range buckets, target classes, backgrounds, and multi-GPU shards. Plans target/PTZ trajectories, streams video bundles and YOLO/NPZ labels to disk with bounded memory, and provides D1/D2 throughput benchmarks and pilot audits.
- **Detailed Line-by-Line Lesson**:
  - **Isaac Bootstrapping, ClipSpec & ClipResult (L27-L162)**: Handles early `AppLauncher` initialization when running with `--backend isaac`/`auto` and defines `ClipSpec` (stratified bucket, asset, flock size, movement profile, lighting, sector split) and `ClipResult` output summaries.
  - **Stratified Spec Sampling & Flock/Velocity Helpers (L201-L348)**: `sample_clip_spec()` balances range buckets, samples `quad` vs. `bird` classes, movement plans, sun state, and deterministic sector splits (`_sector_split()`), while `_sample_flock_offsets()` and `_class_velocity_mps()` build V/cluster formations and class speed bands.
  - **In-Memory Clip Simulation & Track Features (L351-L558)**: `simulate_clip_frames()` mounts the camera on elevated terrain, retries trajectories up to `max_attempts` with tighter spawn margins to satisfy `MIN_CROP_CONTAINMENT`, and `compute_track_features()` extracts speed, curvature, vertical bob, aspect variance, and thermal metadata.
  - **Clip Bundle & Low-RAM Streaming Writer (L581-L694)**: `write_clip_bundle()` saves `regular_full.mp4`, `eo_full.mp4`, center-cropped `ir.mp4`, `labels.npz`, YOLO `.txt` labels, and `metadata.json` from buffered frames.
  - **Streaming Disk Pipeline (L1032-L1188)**: `stream_clip_to_disk()` plans the trajectory, configures near-ground, forest, and mountain backdrops on the backend, locks a static target-centered tile crop, and streams `regular_full.mp4`, `eo_full.mp4`, and cropped `ir.mp4` frame-by-frame at flat RAM.
  - **Dataset Runner, Benchmarks & CLI (L1466-L1831)**: `generate_dataset()` loops over sharded clip indices, `benchmark_throughput()` and `audit_bucket_spans()`/`pilot_report()` validate D1 GPU-hour projections and D2 pixel-scale/crop gates, and `main()` exposes generation, `--benchmark`, `--verify-inbound`, and `--inspect` modes.

#### `app/datagen/implementation_guide.md`

- **Contained Symbols**:
  - `implementation_guide.md` (`document`): Physics, optical, and mathematical foundations guide defining the formulas, dependency map, build order, and CLI commands for the core datagen modules from terrain generation through YOLO export.
- **Lesson Overview**: Physics, optical, and mathematical foundations guide defining the formulas, dependency map, build order, and CLI commands for the core datagen modules from terrain generation through YOLO export.

#### `app/datagen/inbound.py`

- **Complexity**: `complex` | **Tags**: datagen, inbound-trajectory, verification, geometry, tested
- **Summary**: Generates close-range inbound drone-toward-camera trajectories and enforces six strict per-frame geometric verification gates.
- **Outgoing Dependencies**: imports -> `rig.py`; imports -> `terrain_builder.py`; tested_by -> `test_inbound.py`
- **Used By**: `generate.py` (imports); `tree_verify.py` (imports); `test_inbound.py` (imports); `isaac_catchup.md` (app/datagen/isaac_catchup.md) (documents)
- **Contained Symbols**:
  - `InboundTrajectory` (`class` [L26-L36]): Dataclass storing a verified close-range inbound drone trajectory, body attitude angles, and fixed camera pose.
  - `InboundVerificationReport` (`class` [L40-L46]): Dataclass holding boolean pass/fail gates, aggregate summary metrics, and per-frame measurements for an inbound clip.
  - `_wrap_pi` (`function` [L49-L50]): Wraps angles in radians into the [-pi, pi) interval.
  - `generate_inbound_approach_trajectory` (`function` [L53-L215]): Samples a fixed level camera pose and a close-range drone trajectory flying toward the camera within approach LOS and speed bounds.
  - `verify_inbound_clip` (`function` [L218-L318]): Evaluates per-frame range monotonicity, pixel-size growth, LOS angle, bearing rate, body yaw alignment, and camera roll against strict gates.
  - `write_verification_logs` (`function` [L321-L337]): Serializes an InboundVerificationReport to inbound_metrics.json and inbound_metrics.csv.
  - `extract_key_frames` (`function` [L340-L362]): Extracts start, midpoint, and end frames from RGB and IR videos as PNG images for visual inspection.
  - `format_metrics_table` (`function` [L365-L386]): Formats an InboundVerificationReport into a human-readable Markdown summary table.
- **Lesson Overview**: Generates close-range inbound drone-toward-camera trajectories and enforces six strict per-frame geometric verification gates.

#### `app/datagen/ir_composite.py`

- **Complexity**: `complex` | **Tags**: datagen, ir-compositor, thermal-physics, cuda, tested
- **Summary**: Synthesizes physically grounded LWIR thermal frames from geometry AOVs using solar heating, +K hotspots, Beer-Lambert extinction, NETD/FPN noise, and white-hot mapping.
- **Outgoing Dependencies**: tested_by -> `test_ir_composite.py`
- **Used By**: `assets.py` (imports); `generate.py` (imports); `rig.py` (imports); `test_assets.py` (imports); `test_inbound.py` (imports); `test_ir_composite.py` (imports); `test_mountains.py` (imports); `test_rig.py` (imports); `docs.md` (app/datagen/docs.md) (documents); `implementation_guide.md` (app/datagen/implementation_guide.md) (documents); `isaac_catchup.md` (app/datagen/isaac_catchup.md) (documents); `plan.md` (app/datagen/plan.md) (documents); `sketchfab_models.md` (app/datagen/sketchfab_models.md) (documents)
- **Contained Symbols**:
  - `ThermalMaterial` (`class` [L50-L55]): Dataclass defining LWIR emissivity, temperature offset above ambient, and thermal inertia for a semantic segment.
  - `Hotspot2D` (`class` [L59-L67]): Dataclass describing a projected 2D Gaussian +K thermal hotspot stamped onto a target segmentation mask.
  - `SunState` (`class` [L71-L86]): Dataclass representing sun elevation, azimuth, and ambient temperature with helpers for sun direction and solar heating weight.
  - `WhiteHot` (`class` [L90-L99]): Fixed-gain temperature-to-uint8 display mapping parameters without per-frame auto-gain normalization.
  - `beam_extinction` (`function` [L115-L119]): Computes the Beer-Lambert atmospheric extinction coefficient from meteorological visibility distance.
  - `make_fpn` (`function` [L122-L124]): Generates constant per-pixel fixed-pattern sensor noise in kelvin for a clip.
  - `_material_fields` (`function` [L127-L141]): Maps segmentation IDs to dense per-pixel emissivity, delta-T, and thermal inertia arrays.
  - `apply_hotspots` (`function` [L144-L175]): Stamps projected 2D +K Gaussian hotspots onto matching target masks in kelvin.
  - `make_sky_thermal_field` (`function` [L178-L204]): Generates a smooth zenith-to-horizon sky thermal gradient with multi-scale cloud wisps.
  - `make_ground_thermal_field` (`function` [L207-L226]): Generates zero-mean multi-scale ground thermal texture to avoid uniform flat terrain in IR.
  - `_compose_ir_cuda` (`function` [L229-L343]): Executes thermal frame synthesis on PyTorch CUDA for low-latency rendering without large CPU buffers.
  - `compose_ir` (`function` [L346-L458]): Synthesizes an 8-bit white-hot IR image (and optional kelvin map) from segmentation, normals, depth, sun, and sensor noise.
  - `white_hot` (`function` [L461-L465]): Applies fixed-gain gamma-corrected white-hot quantization from kelvin temperatures to uint8 grayscale.
  - `apply_heat_shimmer` (`function` [L468-L489]): Applies full-frame refractive heat shimmer distortion when focal length exceeds 300 mm.
  - `make_synthetic_scene` (`function` [L494-L521]): Generates a synthetic 5-actor geometry scene (segmentation, normals, depth) for standalone testing.
  - `main` (`function` [L524-L559]): CLI entry point to render a demo synthetic IR frame to disk.
- **Lesson Overview**: Synthesizes physically grounded LWIR thermal frames from geometry AOVs using solar heating, +K hotspots, Beer-Lambert extinction, NETD/FPN noise, and white-hot mapping.

#### `app/datagen/isaac_catchup.md`

- **Contained Symbols**:
  - `isaac_catchup.md` (`document`): Technical reference explaining how the datagen pipeline boots Omniverse Kit via AppLauncher, constructs USD stages with 10 km terrain and Sketchfab assets, captures Replicator AOVs for IR synthesis, and executes bounded movement, forest/mountain, and inbound verification modes.
- **Lesson Overview**: Technical reference explaining how the datagen pipeline boots Omniverse Kit via AppLauncher, constructs USD stages with 10 km terrain and Sketchfab assets, captures Replicator AOVs for IR synthesis, and executes bounded movement, forest/mountain, and inbound verification modes.

#### `app/datagen/movements.json`

- **Contained Symbols**:
  - `movements.json` (`config`): Version 2 declarative flight profile configuration defining 11 weighted drone trajectory presets with bounded basis curves, axis-locking constraints, speed bands, Gaussian bumps, and non-linear maneuver activations.
- **Lesson Overview**: Version 2 declarative flight profile configuration defining 11 weighted drone trajectory presets with bounded basis curves, axis-locking constraints, speed bands, Gaussian bumps, and non-linear maneuver activations.

#### `app/datagen/movements.py`

- **Complexity**: `complex` | **Tags**: datagen, trajectories, movement-profiles, kinematics, tested
- **Summary**: Loads declarative JSON drone flight profiles and evaluates bounded basis trajectories with Gaussian bumps, axis locking, and terrain AGL clamping.
- **Outgoing Dependencies**: imports -> `terrain_builder.py`; tested_by -> `test_movements.py`
- **Used By**: `generate.py` (imports); `test_movements.py` (imports); `movements.json` (app/datagen/movements.json) (configures); `docs.md` (app/datagen/docs.md) (documents); `isaac_catchup.md` (app/datagen/isaac_catchup.md) (documents)
- **Contained Symbols**:
  - `_normalize_lock_axes` (`function` [L22-L39]): Validates and canonicalizes axis-locking inputs into a sorted tuple while rejecting locking all three axes.
  - `BumpSpec` (`class` [L43-L49]): Dataclass specifying a localized Gaussian vertical and lateral excursion along normalized clip time.
  - `MovementPlan` (`class` [L53-L68]): Dataclass holding concrete sampled trajectory parameters, basis coefficients, bumps, and locked axes for a clip.
  - `load_movement_profiles` (`function` [L71-L89]): Loads, validates, and softens movement profile definitions from movements.json.
  - `_rand_range` (`function` [L92-L95]): Samples a uniform random scalar within a [lo, hi] interval.
  - `sample_movement_plan` (`function` [L98-L167]): Samples a concrete MovementPlan from loaded profiles with randomized speed, heading, basis parameters, bumps, and axis locks.
  - `eval_bounded_basis` (`function` [L170-L183]): Evaluates bounded basis functions (linear, log, quadratic, sinusoidal, inverse) on normalized time u in [0, 1].
  - `evaluate_trajectory` (`function` [L186-L313]): Evaluates 3D world positions and body yaw/pitch/roll angles over N frames while enforcing minimum terrain AGL clearance.
- **Lesson Overview**: Loads declarative JSON drone flight profiles and evaluates bounded basis trajectories with Gaussian bumps, axis locking, and terrain AGL clamping.

#### `app/datagen/plan.md`

- **Contained Symbols**:
  - `plan.md` (`document`): Master project plan and pinned technical specification for the synthetic EO/IR Counter-UAS dataset, detailing Milestones A through E, terrain/entity specs, two-tier camera optics, IR compositing, and ground-truth label schemas.
- **Lesson Overview**: Master project plan and pinned technical specification for the synthetic EO/IR Counter-UAS dataset, detailing Milestones A through E, terrain/entity specs, two-tier camera optics, IR compositing, and ground-truth label schemas.

#### `app/datagen/rig.py`

- **Complexity**: `complex` | **Tags**: datagen, camera-rig, isaac-sim, rendering, tested
- **Summary**: Implements the dual-pass EO/IR camera rig, frustum spawner, rate-limited PTZ gimbal controller, background layouts, and both synthetic and Isaac Replicator backends.
- **Outgoing Dependencies**: imports -> `assets.py`; imports -> `config.py`; imports -> `export_yolo.py`; imports -> `ir_composite.py`; imports -> `terrain_builder.py`; tested_by -> `test_forest.py`; tested_by -> `test_mountains.py`; tested_by -> `test_rig.py`; tested_by -> `test_sector_camera.py`
- **Used By**: `generate.py` (imports); `inbound.py` (imports); `tree_verify.py` (imports); `test_forest.py` (imports); `test_generate.py` (imports); `test_inbound.py` (imports); `test_mountains.py` (imports); `test_movements.py` (imports); `test_rig.py` (imports); `test_sector_camera.py` (imports); `docs.md` (app/datagen/docs.md) (documents); `implementation_guide.md` (app/datagen/implementation_guide.md) (documents); `isaac_catchup.md` (app/datagen/isaac_catchup.md) (documents); `plan.md` (app/datagen/plan.md) (documents); `err.tx` (related)
- **Contained Symbols**:
  - `sector_focal_mm` (`function` [L55-L63]): Computes EO or IR focal length in millimeters for tier1 wide sector (53.13 deg) or tier2 25x zoomed surveillance.
  - `Optics` (`class` [L93-L118]): Dataclass encapsulating camera resolution, crop window, focal length, field of view, and instantaneous FOV in mrad.
  - `PTZState` (`class` [L122-L141]): Dataclass representing camera 3D position, pan/tilt angles, gimbal slew rate limit, first-order lag, and wind jitter.
  - `SpawnPoint` (`class` [L145-L153]): Dataclass storing a sampled world spawn coordinate, slant range, AGL height, angular offsets, and background mode.
  - `ForestLayout` (`class` [L161-L173]): Dataclass holding 3D positions, prototype indices, uniform scales, and pattern metadata for spawned forest trees.
  - `MountainLayout` (`class` [L177-L186]): Dataclass holding 3D positions, prototype indices, and scales for jagged mountain crags placed behind the target.
  - `RigActor` (`class` [L190-L205]): Dataclass representing an active target actor's pose, thermal config, span, body color, and effective segmentation ID.
  - `RigFrame` (`class` [L209-L218]): Dataclass bundling rendered unfiltered regular RGB, hazed EO RGB, 8-bit IR, optional kelvin map, and EO/IR bounding boxes.
  - `RigBackend` (`class` [L221-L230]): Protocol interface defining read_eo and read_ir methods implemented by SyntheticRigBackend and IsaacReplicatorBackend.
  - `_wrap_pi` (`function` [L236-L237]): Wraps an angle in radians to the [-pi, pi) range.
  - `look_angles` (`function` [L240-L253]): Computes pan yaw, pitch elevation, and slant range from a camera position to a 3D target point.
  - `project_world_to_pixel` (`function` [L256-L281]): Projects a 3D world point through camera pose and Optics intrinsics to pixel coordinates and depth.
  - `camera_optics` (`function` [L287-L325]): Constructs an Optics instance from DatagenConfig, modality, focal length, and sensor width.
  - `spawn_in_frustum` (`function` [L331-L392]): Samples a target SpawnPoint inside the camera frustum or training crop cone within range bucket and AGL constraints.
  - `sample_forest_layout` (`function` [L395-L501]): Generates a ForestLayout of 5-15 m trees in 'behind' or 'emerge' configurations grounded on terrain.
  - `sample_inbound_forest_layout` (`function` [L504-L587]): Generates a dense 20-60 tree ForestLayout in natural clusters for close-range inbound scenes.
  - `sample_mountain_layout` (`function` [L590-L651]): Samples jagged rocky mountain crag placements strictly behind the target along the camera line of sight.
  - `step_ptz` (`function` [L657-L683]): Updates camera PTZ yaw and pitch toward a target subject to gimbal slew rate limits, lag, and wind jitter.
  - `_rotate_body_offset` (`function` [L689-L702]): Rotates a local actor body offset vector into world Z-up coordinates by yaw, pitch, and roll.
  - `_apply_eo_daylight_haze` (`function` [L705-L726]): Applies range-dependent Beer-Lambert daylight atmospheric haze to EO RGB frames via a fast uint8 LUT.
  - `render_rig_frame` (`function` [L729-L828]): Renders one dual-modality frame via RigBackend, projects +K hotspots, synthesizes LWIR, and evaluates crop containment.
  - `_srgb_u8` (`function` [L834-L837]): Converts linear [0, 1] RGB arrays into gamma-encoded uint8 sRGB.
  - `SyntheticRigBackend` (`class` [L840-L1195]): Pure-NumPy software AOV rasterizer over GroundZ implementing RigBackend with synthetic terrain, trees, mountains, and actors.
  - `IsaacReplicatorBackend` (`class` [L1201-L2445]): Hardware-raytraced Omniverse Isaac Sim Replicator backend implementing RigBackend with USD scene, trees, mountains, and AOV readers.
  - `main` (`function` [L2451-L2504]): CLI demo entry point rendering a sample synthetic dual-modality camera frame.
- **Lesson Overview**: Implements the dual-camera EO/IR rig optics, frustum target spawning, rate-limited PTZ gimbal tracking, and both local (`SyntheticRigBackend`) and GPU (`IsaacReplicatorBackend`) rendering backends. Projects 3D thermal hotspots into 2D and passes split AOVs through `compose_ir()` to produce synchronized EO, raw RGB, and IR frames.
- **Detailed Line-by-Line Lesson**:
  - **Sector Optics Constants & Rig Dataclasses (L42-L230)**: Defines `sector_focal_mm()` for 1x `tier1` wide surveillance vs. 25x `tier2` confirmation zoom, tactical palettes, and core immutable dataclasses (`Optics`, `PTZState`, `SpawnPoint`, `ForestLayout`, `MountainLayout`, `RigActor`, `RigFrame`) plus the `RigBackend` protocol.
  - **Optics Geometry & Frustum Spawning (L287-L392)**: `camera_optics()` derives horizontal/vertical FOVs, `focal_px`, `ifov_mrad`, and training crop geometry, while `spawn_in_frustum()` places targets within a distance bucket and crop cone with background-mode pitch biases and AGL clamping.
  - **PTZ Slewing & Dual-Pass Rig Rendering (L657-L828)**: `step_ptz()` slews pan/tilt toward the target under `max_rate_rad_s` and `tau_lag_s` lag. `render_rig_frame()` reads EO RGB (adding Beer-Lambert haze) and IR AOVs, projects each actor's 3D hotspots via `project_world_to_pixel()`, runs `compose_ir()`, and checks crop containment.
  - **Software SyntheticRigBackend Rasterizer (L840-L1196)**: `SyntheticRigBackend` implements `RigBackend` in pure NumPy/software over `GroundZ` (including synthetic mountain crags, forests, and actor silhouettes) so unit tests and previews run without Isaac Sim.
  - **IsaacReplicatorBackend GPU Stage & Render Products (L1201-L2446)**: `IsaacReplicatorBackend` constructs the USD terrain stage, daytime sky dome/sun lighting, body materials, and dual `EOCamera`/`IRCamera` render products attached to Replicator RGB, depth, normals, and instance ID annotators.
  - **Smoke Demo CLI (L2451-L2504)**: `main()` runs a 10-frame local smoke demo using `SyntheticRigBackend` and `step_ptz()`, writing the final IR frame to `--out` and printing crop containment and peak temperature diagnostics.

#### `app/datagen/sketchfab_models.md`

- **Contained Symbols**:
  - `sketchfab_models.md` (`document`): Curated catalog of CC-licensed Sketchfab 3D meshes for quadcopters, fixed-wing UAVs, birds, and decoys, paired with thermal segmentation rules for rotor and exhaust hotspots in IR compositing.
- **Lesson Overview**: Curated catalog of CC-licensed Sketchfab 3D meshes for quadcopters, fixed-wing UAVs, birds, and decoys, paired with thermal segmentation rules for rotor and exhaust hotspots in IR compositing.

#### `app/datagen/terrain_builder.py`

- **Complexity**: `complex` | **Tags**: datagen, terrain, heightmap, usd-export, tested
- **Summary**: Procedurally builds the 10 km x 10 km limestone heightmap with wadis and terracing, provides O(1) bilinear AGL lookups, and exports USD terrain meshes.
- **Outgoing Dependencies**: tested_by -> `test_terrain_builder.py`
- **Used By**: `generate.py` (imports); `inbound.py` (imports); `movements.py` (imports); `rig.py` (imports); `tree_verify.py` (imports); `test_forest.py` (imports); `test_generate.py` (imports); `test_inbound.py` (imports); `test_mountains.py` (imports); `test_movements.py` (imports); `test_rig.py` (imports); `test_sector_camera.py` (imports); `test_terrain_builder.py` (imports); `docs.md` (app/datagen/docs.md) (documents); `implementation_guide.md` (app/datagen/implementation_guide.md) (documents)
- **Contained Symbols**:
  - `_lattice` (`function` [L60-L63]): Generates a deterministic 2D random gradient/value lattice in [0, 1) from a seed.
  - `_value_noise` (`function` [L66-L91]): Evaluates smooth interpolated 2D value noise over fractional lattice coordinates.
  - `_smoothstep` (`function` [L94-L96]): Computes C1-continuous cubic Hermite smoothstep interpolation.
  - `ridged_multifractal` (`function` [L99-L129]): Synthesizes multi-octave ridged multifractal terrain noise for sharp limestone crests.
  - `_normalise` (`function` [L135-L139]): Linearly rescales a height array into [lo, hi] meters.
  - `_ridge_amplification` (`function` [L142-L149]): Adds a meandering north-south limestone ridge crest across the terrain grid.
  - `_carve_wadis` (`function` [L152-L188]): Carves domain-warped meandering wadi valleys into the heightmap.
  - `_slope_deg` (`function` [L191-L193]): Computes terrain slope magnitude in degrees from finite-difference height gradients.
  - `_terrace` (`function` [L196-L210]): Applies smooth step-terracing only on mid-slope bands while preserving flat floors and steep cliffs.
  - `build_heightmap` (`function` [L216-L279]): Constructs the full procedural heightmap array and metadata dictionary from grid resolution and relief parameters.
  - `GroundZ` (`class` [L283-L358]): Baked terrain heightmap container supporting O(1) bilinear ground elevation and AGL queries plus NPZ/JSON persistence.
  - `build_ground` (`function` [L361-L374]): Builds a GroundZ instance directly from DatagenConfig world parameters.
  - `hillshade` (`function` [L380-L396]): Computes a uint8 shaded relief map from height gradients and sun azimuth/elevation.
  - `triangulate_grid` (`function` [L402-L428]): Converts a GroundZ heightmap into 3D triangle mesh vertices, face indices, and smooth normals at a chosen stride.
  - `classify_biomes` (`function` [L431-L448]): Classifies terrain vertices into wadi, earth, and limestone rock biomes with vertex RGB shading.
  - `_fmt_vec3f` (`function` [L451-L453]): Formats a NumPy Nx3 array as a USD point3f/normal3f ASCII tuple list.
  - `export_terrain_usd` (`function` [L456-L555]): Exports separate visual and coarser collider triangle meshes for the terrain into a USDA stage.
  - `main` (`function` [L558-L613]): CLI entry point to build, save, export USD, or render a hillshade preview of the terrain map.
- **Lesson Overview**: Procedurally builds the 10 km x 10 km limestone heightmap with wadis and terracing, provides O(1) bilinear AGL lookups, and exports USD terrain meshes.

#### `app/datagen/tree_verify.py`

- **Complexity**: `complex` | **Tags**: datagen, forest-verification, usd-diagnostics, validation, tested
- **Summary**: Audits forest USD hierarchies and analytical layouts for ground contact, canopy-trunk gaps, uniform scaling, and multi-view rendered shadows.
- **Outgoing Dependencies**: imports -> `config.py`; imports -> `inbound.py`; imports -> `rig.py`; imports -> `terrain_builder.py`; tested_by -> `test_inbound.py`
- **Used By**: `test_inbound.py` (depends_on)
- **Contained Symbols**:
  - `TreeDiagnostic` (`class` [L75-L93]): Dataclass recording USD transforms, world bounding boxes, canopy-trunk air gap, ground error, height, and scale uniformity for one tree.
  - `TreeVerificationReport` (`class` [L97-L107]): Dataclass aggregating per-tree diagnostics and overall pass/fail checks across a spawned forest.
  - `diagnose_forest_usd` (`function` [L110-L209]): Inspects every /World/Forest/Tree_* prim in an open USD stage via UsdGeom.BBoxCache for grounding, gaps, and transform invariants.
  - `diagnose_forest_layout` (`function` [L212-L253]): Performs analytical bounding-box and uniform-scale checks on a ForestLayout without requiring Isaac Sim.
  - `_compile_report` (`function` [L256-L289]): Aggregates per-tree TreeDiagnostic records into a TreeVerificationReport against air-gap, grounding, and height thresholds.
  - `verify_rendered_side_view` (`function` [L292-L336]): Checks rendered 20 m side-view pixels to ensure canopy-trunk continuity (no sky gap) and darker shadow under the canopy.
  - `format_tree_report` (`function` [L339-L355]): Formats a TreeVerificationReport into a human-readable diagnostic summary table.
  - `run_tree_verification` (`function` [L358-L446]): Spawns terrain and forest trees on the selected backend, validates all tree invariants, and renders side, top-down, and camera views.
  - `main` (`function` [L449-L484]): CLI entry point for running forest grounding and visual verification on Isaac or synthetic backends.
- **Lesson Overview**: Audits forest USD hierarchies and analytical layouts for ground contact, canopy-trunk gaps, uniform scaling, and multi-view rendered shadows.