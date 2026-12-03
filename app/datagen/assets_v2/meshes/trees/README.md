# Tree Meshes for `forest` Background (`app/datagen/rig.py`)

Drop `.usd`, `.usdz`, `.usda`, `.usdc`, or `.glb` tree mesh files here. `IsaacReplicatorBackend._init_forest_instancer()` auto-discovers every file in this folder, auto-rotates Y-up to Z-up, grounds the base at `z = 0`, and normalizes height to `1.0 m` so `sample_forest_layout()` scales each tree to exact **`1.0 - 2.5 m`** in 2-3 dense rows.

## Recommended Sketchfab Pack

- **Mountain Trees** by Jagobo (`b914384f931d4b3585bd4f0bf48f0da3`)
- URL: https://sketchfab.com/3d-models/mountain-trees-b914384f931d4b3585bd4f0bf48f0da3

Download directly using your Sketchfab API token:
```bash
uv run python -m app.datagen.assets --download-trees --token <SKETCHFAB_API_TOKEN>
```
Or download `.usdz` / `.glb` manually from the Sketchfab page (or convert to `.usd` in Isaac Sim) and save it in this directory.
