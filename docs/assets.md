# Starter simulation assets

Download the [starter asset release](https://github.com/richardLi9903/DexGraspLab/releases/tag/assets-v0.1.0)
for the A2D robot, right-hand URDF, table and the original 15 collection objects.
Assets are Release attachments and stay outside Git history; Git LFS is not required.

## Download and extract

Run from the repository root:

```bash
mkdir -p .local/downloads
curl -fL --retry 3 \
  https://github.com/richardLi9903/DexGraspLab/releases/download/assets-v0.1.0/dexgrasplab-starter-assets-v0.1.0.tar.gz \
  -o .local/downloads/dexgrasplab-starter-assets-v0.1.0.tar.gz
curl -fL --retry 3 \
  https://github.com/richardLi9903/DexGraspLab/releases/download/assets-v0.1.0/SHA256SUMS \
  -o .local/downloads/SHA256SUMS
(cd .local/downloads && sha256sum -c SHA256SUMS)
tar -xzf .local/downloads/dexgrasplab-starter-assets-v0.1.0.tar.gz
```

The archive creates `assets/` with the paths expected by the code. It contains
the referenced USD layers, URDF files, meshes, materials and textures, plus a
file manifest. `OmniPBR.mdl` is supplied by Isaac Sim.

## Included objects

These indices match `src/dexgrasplab/sim/scenes/targets_catalog.json`:

| `--target-index` | Object |
|---:|---|
| 0 | A10V1 |
| 1 | A18V2 |
| 2 | A38V1 |
| 3 | A4V1 |
| 4 | A5V1 |
| 5 | A6V1 |
| 6 | B19V2 |
| 7 | B23V2 |
| 8 | B31V2 |
| 9 | C16V1 |
| 10 | C21V1 |
| 11 | C7V1 |
| 12 | E18V1 |
| 13 | F10V1 |
| 14 | F16V2 |

For example, select B19V2 with:

```bash
scripts/isaac_python.sh -m workflows.a2d_curobo.collect_inprocess \
  --target-index 6 --num-envs 1 --episodes 1 --max-attempts 8 --max-minutes 5
```

Geometry, texture resolution and the existing catalog scale of `1.6` are
unchanged. Inclusion means the asset is available, not that every object has a
successful grasp. Larger bottles or packages may exceed the current hand's
usable grasp width. A10V1 remains the default collection example.

## V30 and DGN assets

This starter release does **not** contain the DGN object set. The V30 training
roster and the multi-object showcase additionally require the assets listed in
`src/dexgrasplab/rl/data/dgn_train_manifest.json`, under
`assets/usd/rigid_objects/DGN_5k/`.

The V30 checkpoint and reset-pool metadata are included in Git. HDF5 datasets
and training logs remain separate. The asset files retain their original
content and distribution terms.
